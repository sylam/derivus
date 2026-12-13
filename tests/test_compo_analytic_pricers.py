"""A composite-currency barrier, one-touch and discrete Asian price on the COMPOSITE, through the
JSON contract and nothing else.

The payoff of a compo is written on S*X - the local asset at the cross into the payoff currency -
so the priced and MONITORED process is that product: spot at the cross, forward at the outright fx
forward, carry at the local carry plus the fx forward's own, vol at the composition of the two
legs. The local smile is read at the strike TRANSLATED by the fx forward, `K / F_X(T)` being the
local strike a payoff-currency strike on S*X is worth, so the moneyness is a local moneyness.

THE ORACLES ARE INDEPENDENT. In-out parity reads the barrier's two closed forms against
`pv_european_option`, a different pricer that already rebuilt its own composite forward; the
one-touch reads the textbook `erfc` pair written out here; the Asian reads the two-moment match
recomputed in python on the composite forward, vol and carry. The limit is the engine against
itself: an fx leg identically one with no vol and no correlation must reprice the Standard deal.

THE SPOT DATES. Every deal here carries its forward between spot dates, three business days on from
the base date and from each fixing (`Deal.spot_lag`), its fx conversion included, and the oracles
carry theirs the same way (`_spot_years`).

MEASURED. In-out parity against the composite European, flat local carry: worst 2.0e-15 relative
over the eight arms, against 221% on main. The whole conjunction: worst 8.9e-16, against 145%. The
one-touch already beyond the composite spot: exact, against a 47.6% miss. A live one-touch against
the textbook: worst 1.3e-15, against 126%. The Asian against its own moment
match: equal to the bit, against 333%. The unit-fx limit: bit-equal on all four arms, on both
trees. The monitored path: 0.5435 mean touch probability against 0.0000.

DEGENERACY CHECKLIST: r = 4% (USD) against 2% (EUR) against q = 1%, none zero and none equal; both
barrier directions and both option types on every parity; a skewed equity surface beside the flat
one; fx vol 15% and an implied correlation of -35% (authored +35% on the sorted pair, the deals
running USD -> EUR); and one run holding the whole conjunction at once.
"""
import json
import math
import os
import sys

# reference-derivus shadow-import guard (MEMORY): pin the package under test to THIS repo.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

import derivus
from derivus import spine, utils
from derivus.config import CustomJsonEncoder
from test_declared_defaults import printed
from test_option_settlement_json import lag

BASE = pd.Timestamp('2024-06-28')
EXPIRY = BASE + pd.DateOffset(years=1)
T = (EXPIRY - BASE).days / 365.0


def _spot_years(date, days=3):
    """The years a forward to `date` carries: from the base date's spot date to `date`'s, `days`
    business days on from each, an equity deal's three unless stated."""
    return ((date - BASE).days + lag(date, days) - lag(BASE, days)) / 365.0


T_SPOT = _spot_years(EXPIRY)
SPOT, R_USD, R_EUR, Q_EQ = 100.0, 0.04, 0.02, 0.01
VOL_ATM, SKEW = 0.25, 0.5           # sigma(m) = VOL_ATM + SKEW * (m - 1), m = spot / strike
FX_SPOT, FX_SIGMA, CORR = 1.25, 0.15, 0.35
RHO = -CORR                         # authored on the sorted pair, the deals run USD -> EUR
UNITS, CASH = 1000.0, 1000.0
STRIKE, UP, DOWN = 80.0, 92.0, 70.0                 # payoff-currency levels on S*X

#: the outright fx forward to expiry between spot dates, EUR per USD, and the composite spot it scales
FX_FWD = math.exp((R_EUR - R_USD) * T_SPOT) / FX_SPOT
CMP_SPOT = SPOT / FX_SPOT

RATES = {
    'FxRate.USD': {'Domestic_Currency': None, 'Interest_Rate': 'USD', 'Spot': 1.0},
    'FxRate.EUR': {'Domestic_Currency': None, 'Interest_Rate': 'EUR', 'Spot': FX_SPOT},
    'InterestRate.USD': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, R_USD], [5.0, R_USD]])},
    'InterestRate.EUR': {'Currency': 'EUR', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, R_EUR], [5.0, R_EUR]])}}


def _surface(atm, slope):
    """Three COLLINEAR moneyness nodes, constant in time - every interpolation is the same line."""
    return {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
            'Surface': utils.Curve([], [[m, t, atm + slope * (m - 1.0)]
                                        for m in (0.8, 1.0, 1.2) for t in (0.02, 2.0)])}


def _factors(skew=SKEW, q=Q_EQ, eq_vol=VOL_ATM, fx_vol=FX_SIGMA, corr=CORR, fx_skew=0.0):
    return dict(RATES, **{
        'EquityPrice.EQ': {'Spot': SPOT, 'Currency': 'USD', 'Interest_Rate': 'USD', 'Issuer': '',
                           'Respect_Default': 'No', 'Jump_Level': 0.0},
        'DividendRate.EQ': {'Currency': 'USD', 'Curve': utils.Curve([], [[0.0, q], [5.0, q]])},
        'EquityPriceVol.EQ': _surface(eq_vol, skew),
        'FXVol.EUR.USD': _surface(fx_vol, fx_skew),
        'Correlation.EquityPrice.EQ/FxRate.EUR.USD': {'Value': corr}})


def _one_factors():
    """The limit world: a second numeraire-priced currency whose cross with USD is identically one,
    with no fx vol and no correlation authored. The compo arithmetic must reduce to the Standard
    deal's on it."""
    return dict(_factors(), **{
        'FxRate.USDX': {'Domestic_Currency': None, 'Interest_Rate': 'USDX', 'Spot': 1.0},
        'InterestRate.USDX': {'Currency': 'USDX', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                              'Curve': utils.Curve([], [[0.0, R_USD], [5.0, R_USD]])},
        'FXVol.USD.USDX': _surface(0.0, 0.0)})


# --------------------------------------------------------------------------------------------
# the deals, one spelling each, Standard or Compo by the payoff currency they settle in
# --------------------------------------------------------------------------------------------
def _ccy(payoff):
    return ({'Payoff_Currency': 'USD', 'Discount_Rate': 'USD'} if payoff is None else
            {'Payoff_Currency': payoff, 'Discount_Rate': payoff, 'Payoff_Type': 'Compo'})


def _barrier(ref, barrier_type, barrier, option_type='Call', payoff='EUR', strike=STRIKE):
    return dict({
        'Object': 'EquityBarrierOption', 'Reference': ref, 'Currency': 'USD', 'Equity': 'EQ',
        'Dividends': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
        'Option_Type': option_type, 'Strike_Price': strike, 'Units': UNITS,
        'Expiry_Date': EXPIRY, 'Barrier_Type': barrier_type, 'Barrier_Price': barrier,
        'Cash_Rebate': 0.0, 'Barrier_Dates': [],
        'Barrier_Monitoring_Frequency': pd.DateOffset(days=0)}, **_ccy(payoff))


def _vanilla(ref, option_type='Call', payoff='EUR', strike=STRIKE):
    return dict({
        'Object': 'EquityOptionDeal', 'Reference': ref, 'Currency': 'USD', 'Equity': 'EQ',
        'Dividends': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
        'Option_Type': option_type, 'Strike_Price': strike, 'Units': UNITS,
        'Expiry_Date': EXPIRY}, **_ccy(payoff))


def _one_touch(ref, direction, barrier, payoff='EUR'):
    return dict({
        'Object': 'EquityOneTouchOption', 'Reference': ref, 'Currency': 'USD', 'Equity': 'EQ',
        'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Cash_Payoff': CASH,
        'Barrier_Type': direction, 'Barrier_Price': barrier, 'Payment_Timing': 'Expiry',
        'Expiry_Date': EXPIRY, 'Barrier_Dates': [],
        'Barrier_Monitoring_Frequency': pd.DateOffset(days=0)}, **_ccy(payoff))


SAMPLES = [BASE + pd.DateOffset(months=m) for m in (3, 6, 9, 12)]


def _asian(ref, option_type='Call', payoff='EUR', strike=STRIKE):
    return dict({
        'Object': 'EquityDiscreteExplicitAsianOption', 'Reference': ref, 'Currency': 'USD',
        'Equity': 'EQ', 'Dividends': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
        'Option_Type': option_type, 'Strike_Price': strike, 'Units': UNITS,
        'Expiry_Date': EXPIRY, 'Is_Digital': 'No',
        'Sampling_Data': [[d, 1.0] for d in SAMPLES]}, **_ccy(payoff))


#: a seasoned swaplet's and leg's start, the share printed at 97 dollars and the euro at 1.25, 0.8
#: euros a dollar
SEASONED, KNOWN_FX = BASE - pd.DateOffset(months=1), 0.8
SEASONED_PRINTS = dict(printed('EquityPrice.EQ', (SEASONED, 97.0)), **printed('FxRate.EUR', (SEASONED, 1.25)))


def _forward(ref, payoff='EUR', strike=STRIKE):
    return dict({
        'Object': 'EquityForwardDeal', 'Reference': ref, 'Currency': 'USD', 'Equity': 'EQ',
        'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Forward_Price': strike, 'Units': UNITS,
        'Maturity_Date': EXPIRY}, **_ccy(payoff))


def _swaplet(start, end):
    """One price-return swaplet on `UNITS` shares paid at its end; a seasoned one's start fixed at
    its `Fixings` prints."""
    return {'Start_Date': start, 'End_Date': end, 'Payment_Date': end, 'Amount': UNITS,
            'Start_Multiplier': 1.0, 'End_Multiplier': 1.0, 'Dividend_Multiplier': 0.0,
            'Quanto_FX_Rate': 0.0}


def _swap(ref, items, payoff='EUR'):
    """The swaplet list's `Currency` is the swap's own, the equity's being its factor's."""
    deal = dict({'Object': 'EquitySwapletListDeal', 'Reference': ref, 'Equity_Currency': 'USD',
                 'Equity': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
                 'Amount_Type': 'Shares', 'Cashflows': {'Items': items}}, **_ccy(payoff))
    deal['Currency'] = deal.pop('Payoff_Currency')
    return deal


def _leg(ref, payoff='EUR'):
    return dict({
        'Object': 'EquitySwapLeg', 'Reference': ref, 'Currency': 'USD', 'Equity_Currency': 'USD',
        'Equity': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Effective_Date': SEASONED,
        'Maturity_Date': EXPIRY, 'Payment_Frequency': pd.DateOffset(months=13),
        'Principal_Fixed_Variable': 'Variable', 'Units': UNITS,
        'Include_Dividends': 'No', 'Known_Dividends': None}, **_ccy(payoff))


# --------------------------------------------------------------------------------------------
# the harness
# --------------------------------------------------------------------------------------------
def _job(deals, factors, calc=None, models=None, currency='EUR'):
    # reported in EUR, the compo deals' own payoff currency, so a reported value IS its price
    market = {'System Parameters': {'Base_Currency': 'USD', 'Base_Date': BASE},
              'Valuation Configuration': {}, 'Price Factors': factors}
    if models:
        market['Price Models'] = models
        market['Model Configuration'] = {'.ModelParams': {
            'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel', 'FxRate': 'GBMAssetPriceModel'},
            'modelfilters': {}}}
    return {'Calc': {
        'Calculation': dict({'Object': 'BaseValuation', 'Base_Date': BASE,
                             'Currency': currency, 'MCMC_Simulations': 1},
                            **(calc or {})),
        'Deals': {'Reference': 'compo',
                  'Deals': {'Children': [{'Instrument': {'.Deal': d}} for d in deals]}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': market}}}


def _run(job):
    cx = derivus.Context()
    cx.load_json((json.dumps(job, cls=CustomJsonEncoder), 'compo'))
    _, out = cx.run_job()
    return out


def _mtm(out, ref):
    rows = out['Results']['mtm']
    return float(rows[rows['Reference'] == ref]['Value'].iloc[0])


# --------------------------------------------------------------------------------------------
# the oracles
# --------------------------------------------------------------------------------------------
def _local_sigma(level, skew=SKEW, atm=VOL_ATM):
    """The local surface at the TRANSLATED level: the moneyness is the local spot over the local
    strike `K / F_X(T)`, which is the local spot times the fx forward over K."""
    return atm + skew * (SPOT * FX_FWD / level - 1.0)


def _compo_sigma(level, **kwargs):
    s = _local_sigma(level, **kwargs)
    return math.sqrt(s * s + 2.0 * RHO * s * FX_SIGMA + FX_SIGMA * FX_SIGMA)


def _one_touch_closed(barrier, up, spot, carry, sigma, rate):
    """The textbook one-touch paying at EXPIRY, written from `erfc` and sharing nothing with the
    engine's flattened algebra."""
    mu = carry / sigma - 0.5 * sigma
    x = math.log(barrier / spot) / sigma
    # BARRIER_UP is -1 in the engine's enumeration, and that is the sign this erfc pair carries
    root, scale = math.sqrt(T), 0.7071067811865476 * (-1.0 if up else 1.0)
    return CASH * math.exp(-rate * T) * 0.5 * (
        math.erfc(scale * (mu * root - x / root)) +
        math.exp(2.0 * mu * x) * math.erfc(scale * (-mu * root - x / root)))


def _moment_matched(weights, taus, carry, sigma, spot):
    """`pv_discrete_asian_option`'s two-moment match, recomputed here: `carry` and `sigma` are one
    number for every sample or one per sample."""
    ft = np.array(weights) * np.exp(np.multiply(carry, taus))
    m1 = ft.sum()
    product = ft * np.exp(np.array(taus) * sigma * sigma)
    running = np.concatenate([[0.0], np.cumsum(product[:-1])])
    m2 = float((ft * (product + 2.0 * running)).sum())
    return m1 * spot, math.sqrt(math.log(m2) - 2.0 * math.log(m1))


def _black(forward, strike, sd, call):
    d1 = math.log(forward / strike) / sd + 0.5 * sd
    phi = 1.0 if call else -1.0
    ndtr = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return phi * (forward * ndtr(phi * d1) - strike * ndtr(phi * (d1 - sd)))


# --------------------------------------------------------------------------------------------
# 1. in-out parity against the composite European
# --------------------------------------------------------------------------------------------
PARITY = [(ud, barrier, option_type, skew)
          for ud, barrier in (('Up', UP), ('Down', DOWN))
          for option_type in ('Call', 'Put')
          for skew in (0.0, SKEW)]


@pytest.mark.parametrize('ud,barrier,option_type,skew', PARITY,
                         ids=['%s-%s-%s' % (u, o, 'skew' if s else 'flat')
                              for u, _, o, s in PARITY])
def test_a_composite_knock_in_plus_its_knock_out_is_the_composite_european(
        ud, barrier, option_type, skew):
    """The two closed forms of `pv_barrier_option` must add up to `pv_european_option`'s composite
    price, on a flat surface and on a skewed one. Both pricers rebuild the composite themselves and
    neither shares a line with the other; on main the barrier keeps the LOCAL spot and forward and
    the sum misses by the whole fx translation.

    The local carry is flat here so the vanilla's spot dates are the identity and the reading is
    float64 round-off; measured worst 2.0e-15 relative.

    Killing mutation: the barrier's composite carry without the fx forward's own.
    """
    factors = _factors(skew=skew, q=R_USD)
    deals = [_barrier('KI', '%s_And_In' % ud, barrier, option_type),
             _barrier('KO', '%s_And_Out' % ud, barrier, option_type),
             _vanilla('EUR_VANILLA', option_type)]
    out = _run(_job(deals, factors))
    ki, ko, eur = _mtm(out, 'KI'), _mtm(out, 'KO'), _mtm(out, 'EUR_VANILLA')
    assert abs(ki + ko - eur) / abs(eur) < 1e-12, (ki, ko, eur)


@pytest.mark.parametrize('skew', [SKEW, 0.0], ids=['skew', 'flat'])
def test_a_knocked_in_discrete_composite_barrier_is_the_composite_european(skew):
    """A down-and-in monitored quarterly with its barrier far above the composite spot knocks in at
    its first observation on every path, so the deal IS the vanilla its EXPIRY READ prices - the
    local smile at the translated strike `K / F_X(T)`, as the composite European reads it. Measured
    equal to 2.2e-16 on the skewed surface, where the untranslated read missed by 45% on the call
    and 36% on the put; bit for bit on the flat one. The local carry is flat, as above.

    Killing mutation: the discrete barrier's expiry read at the untranslated strike (`compo_strike`
    dropped from its moneyness).
    """
    observed = [BASE + pd.DateOffset(months=3 * k) for k in range(1, 5)]
    deals = [dict(_barrier('KI' + kind[0], 'Down_And_In', 1000.0, kind), Barrier_Dates=observed)
             for kind in ('Call', 'Put')]
    deals += [_vanilla('V' + kind[0], kind) for kind in ('Call', 'Put')]
    out = _run(_job(deals, _factors(skew=skew, q=R_USD)))
    for kind in 'CP':
        assert _mtm(out, 'KI' + kind) == pytest.approx(_mtm(out, 'V' + kind), rel=1e-12), kind


def test_a_composite_barrier_s_strip_reads_the_local_smile_at_the_translated_strike():
    """A down-and-in and a down-and-out put on S*X observed once, at expiry, read their strip and
    their expiry vol at the one tenor, both at the local strike `K / F_X(T)`: on the skewed smile
    each prices as on a flat local surface at `_local_sigma(K)` - to the bit, where the strip read
    at the composite spot over the payoff strike missed by 0.7% and 2.1%.

    Killing mutation: the payoff-currency strike read untranslated (`compo_strike` returning the
    level).
    """
    deals = [dict(_barrier(kind, kind, DOWN, 'Put'), Barrier_Dates=[EXPIRY])
             for kind in ('Down_And_In', 'Down_And_Out')]
    skewed = _run(_job(deals, _factors(q=R_USD)))
    flat = _run(_job(deals, _factors(skew=0.0, eq_vol=_local_sigma(STRIKE), q=R_USD)))
    for kind in ('Down_And_In', 'Down_And_Out'):
        assert _mtm(skewed, kind) == pytest.approx(_mtm(flat, kind), rel=1e-12), kind


@pytest.mark.parametrize('skew', [SKEW, 0.0], ids=['skew', 'flat'])
def test_a_one_coupon_composite_autocall_is_the_composite_europeans_that_make_it(skew):
    """A 5% coupon if S*X closes at or above 1.1 K is the composite digital call there; a put
    barrier at 90% of the strike adds a loss of (K - S*X) / K below it, a composite put at 0.9 K on
    Units / K and a composite digital put paying 0.1 Units - each Black on S*X's forward at
    `_compo_sigma`, the local smile read at the level over F_X(T). Both strips read the LOCAL smile
    at the local spot, each strike over its fixing's fx forward, the put leg's vol the product's
    as the path's is: equal to 1.1e-15, where the composite read missed by 1.9% and 10% on the skew.

    Either strip read at the composite spot over the payoff strike, or the put strip's vol left the
    local asset's (3.9% on the flat smile), fails here too.

    Killing mutation: the composite variance's cross term taken with the wrong sign.
    """
    autocall = dict({'Object': 'QEDI_CustomAutoCallSwap', 'Currency': 'USD', 'Equity': 'EQ',
                     'Dividends': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
                     'Option_Type': 'Call', 'Strike_Price': STRIKE, 'Expiry_Date': EXPIRY,
                     'Units': UNITS, 'Price_Fixing': [EXPIRY],
                     'Autocall_Coupons': [[EXPIRY, 0.05]], 'Autocall_Thresholds': [[EXPIRY, 1.1]]},
                    **_ccy('EUR'))
    out = _run(_job([dict(autocall, Reference='COUPON', Barrier=0.0, Barrier_Dates=[]),
                     dict(autocall, Reference='PUT', Barrier=0.9, Barrier_Dates=[EXPIRY])],
                    _factors(skew=skew, q=R_USD)))
    forward, discount = CMP_SPOT * math.exp((R_EUR - R_USD) * T_SPOT), math.exp(-R_EUR * T)

    def black(level, call):
        """Black's undiscounted price at `level`, and its exercise probability."""
        sd = _compo_sigma(level, skew=skew) * math.sqrt(T)
        z = (math.log(forward / level) / sd - 0.5 * sd) * (1.0 if call else -1.0)
        return _black(forward, level, sd, call), 0.5 * math.erfc(-z / math.sqrt(2.0))

    coupon = 0.05 * UNITS * discount * black(1.1 * STRIKE, True)[1]
    put, below = black(0.9 * STRIKE, False)
    assert _mtm(out, 'COUPON') == pytest.approx(coupon, rel=1e-12)
    assert _mtm(out, 'PUT') == pytest.approx(
        coupon - discount * UNITS * (put / STRIKE + 0.1 * below), rel=1e-12)


def test_the_whole_conjunction_parities_against_the_composite_european():
    """One run holding every live quantity at once: a non-zero local carry against two non-zero and
    different rates, the skewed surface, a live fx vol and a live correlation, both barrier
    directions and both option types. The barrier and the vanilla carry between the same spot
    dates, the Friday base's five calendar days on and the Saturday expiry's four, so the parity is
    float64 round-off: measured worst 8.9e-16 relative, where the barrier carried to the expiry
    misses by 4.7e-4.

    Killing mutation: the composite process left on the local spot.
    """
    factors = _factors()
    deals = []
    for ud, barrier in (('Up', UP), ('Down', DOWN)):
        for option_type in ('Call', 'Put'):
            tag = '%s%s' % (ud[0], option_type[0])
            deals += [_barrier('KI' + tag, '%s_And_In' % ud, barrier, option_type),
                      _barrier('KO' + tag, '%s_And_Out' % ud, barrier, option_type)]
    deals.append(_vanilla('VC', 'Call'))
    deals.append(_vanilla('VP', 'Put'))
    out = _run(_job(deals, factors))
    for ud, _ in (('Up', UP), ('Down', DOWN)):
        for option_type in ('Call', 'Put'):
            tag = '%s%s' % (ud[0], option_type[0])
            got = _mtm(out, 'KI' + tag) + _mtm(out, 'KO' + tag)
            ref = _mtm(out, 'V' + option_type[0])
            assert abs(got - ref) / abs(ref) < 1e-12, (tag, got, ref)


# --------------------------------------------------------------------------------------------
# 2. the one-touch
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('direction,barrier', [('Down', CMP_SPOT * 1.001), ('Up', CMP_SPOT * 0.999)],
                         ids=['down', 'up'])
def test_a_one_touch_reads_its_crossing_on_the_composite_spot(direction, barrier):
    """A barrier placed just BEYOND the composite spot and far short of the local one has already
    been touched, so the deal is a certain claim on its cash payoff and worth exactly the discounted
    nominal - no vol, no smile, no closed form in it. On main the crossing test reads the local spot
    of 100: the Down arm never touches a barrier near 80 and misses by 47.6%, and the Up arm sits
    beyond the same barrier for the wrong reason.

    There is no no-touch deal to complete the partition with; this is the same statement read at the
    end where the touch probability is one.

    Killing mutation: the composite process left on the local spot.
    """
    out = _run(_job([_one_touch('OT', direction, barrier)], _factors()))
    ref = CASH * math.exp(-R_EUR * T)
    assert abs(_mtm(out, 'OT') - ref) / ref < 1e-12, (_mtm(out, 'OT'), ref)


@pytest.mark.parametrize('direction,barrier,up', [('Up', UP, True), ('Down', DOWN, False)],
                         ids=['up', 'down'])
def test_a_live_one_touch_is_the_textbook_closed_form_on_the_composite(direction, barrier, up):
    """A live barrier against the textbook `erfc` pair evaluated on the composite spot, the
    composite carry and the composite vol read at the TRANSLATED barrier - the whole composite
    spelling in one number. Measured worst 1.6e-15 relative.

    Killing mutation: the composite variance's cross term taken with the wrong sign.
    """
    out = _run(_job([_one_touch('OT', direction, barrier)], _factors()))
    ref = _one_touch_closed(barrier, up, CMP_SPOT, (R_EUR - Q_EQ) * T_SPOT / T, _compo_sigma(barrier), R_EUR)
    assert abs(_mtm(out, 'OT') - ref) / ref < 1e-9, (_mtm(out, 'OT'), ref)


# --------------------------------------------------------------------------------------------
# 3. the limit: an fx leg identically one is the Standard deal
# --------------------------------------------------------------------------------------------
#: the limit world settles in USD, where the deal's own scale is the local spot of 100
STRIKE_L, UP_L, DOWN_L = 100.0, 115.0, 85.0

LIMIT = [('barrier-up', _barrier('C', 'Up_And_Out', UP_L, strike=STRIKE_L)),
         ('barrier-down', _barrier('C', 'Down_And_In', DOWN_L, 'Put', strike=STRIKE_L)),
         ('one-touch', _one_touch('C', 'Up', UP_L)),
         ('asian', _asian('C', strike=STRIKE_L)),
         ('forward', _forward('C', strike=STRIKE_L))]


@pytest.mark.parametrize('name,deal', LIMIT, ids=[n for n, _ in LIMIT])
def test_a_composite_on_a_unit_fx_leg_prices_the_standard_deal(name, deal):
    """All three pricers: with the payoff currency's cross identically one, its curve the local
    one's and neither fx vol nor correlation authored, every composite quantity is a multiplication
    by one or an addition of zero and the deal must reprice its Standard twin. The composite vol
    passes through `sqrt(v*v + 0 + 0)`, the one step that is not the identity by construction;
    measured equal to the bit on every arm.

    Killing mutation: the composite vol taken without its square root.
    """
    compo = dict(deal, Reference='CMP', Payoff_Currency='USDX', Discount_Rate='USDX',
                 Payoff_Type='Compo')
    plain = dict(deal, Reference='STD', Payoff_Currency='USD', Discount_Rate='USD')
    plain.pop('Payoff_Type', None)
    out = _run(_job([compo, plain], _one_factors()))
    assert _mtm(out, 'CMP') == _mtm(out, 'STD'), (name, _mtm(out, 'CMP'), _mtm(out, 'STD'))


# --------------------------------------------------------------------------------------------
# 4. the discrete Asian
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('fx_skew', [0.0, 0.2], ids=['flat-fx', 'smiled-fx'])
@pytest.mark.parametrize('option_type', ['Call', 'Put'])
def test_the_composite_asian_moment_matches_on_the_composite(option_type, fx_skew):
    """The future half of the average against the same two-moment match recomputed here, on the
    composite spot, the composite carry per sample and the composite vol - every sample's forward
    is `S*X`'s. Measured equal to the bit on both option types, and on an fx surface smiled about
    its 15% at the money, which the composite vol reads at moneyness one.

    A ratio surface's at-the-money read at moneyness zero - the 0.8 node's 11% - misses by 3.2%.

    Killing mutation: the composite variance's cross term taken with the wrong sign.
    """
    factors = _factors(fx_skew=fx_skew)
    out = _run(_job([_asian('AS', option_type)], factors))
    taus = np.array([(d - BASE).days / 365.0 for d in SAMPLES])
    carry = (R_EUR - Q_EQ) * np.array([_spot_years(d) for d in SAMPLES]) / taus
    forward, sd = _moment_matched([0.25] * 4, taus, carry, _compo_sigma(STRIKE), CMP_SPOT)
    ref = UNITS * _black(forward, STRIKE, sd, option_type == 'Call') * math.exp(-R_EUR * T)
    assert abs(_mtm(out, 'AS') - ref) / abs(ref) < 1e-9, (_mtm(out, 'AS'), ref)


#: zero rates and vols linear between three months and two years, and flat outside
SLOPE_T, SLOPE_R, SLOPE_V = [0.25, 2.0], [0.01, 0.08], [0.20, 0.35]


def test_on_a_sloped_curve_every_asian_sample_is_forwarded_to_its_own_date():
    """An equity and an FX Asian call and put on the quarterly samples, struck at the spot, on a
    USD curve rising from 1% at three months to 8% at two years against the flat 1% dividend and 2%
    EUR curve, on surfaces rising from 20% to 35% over the same tenors: each is the two-moment
    match recomputed here on every sample's own forward `S exp((r(t_i) - q) t_i)` and own vol
    `sigma(t_i)`, discounted at `r(T)`. Measured within 1.3e-14 relative.

    Killing mutation: every sample forwarded at the one carry to the expiry, `log(F(t,T)/S)/T`, 3%
    on the equity where its samples carry 0% to 3%: the equity call reads 5.1% over and its put
    4.9% under, the FX call 5.2% over and its put 4.8% under.
    """
    curve = utils.Curve([], [[0.0, 0.01], [0.25, 0.01], [2.0, 0.08], [5.0, 0.08]])
    surface = {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
               'Surface': utils.Curve([], [[m, t, v] for m in (0.8, 1.0, 1.2)
                                           for t, v in zip(SLOPE_T, SLOPE_V)])}
    factors = dict(_factors(), **{'InterestRate.USD': dict(RATES['InterestRate.USD'], Curve=curve),
                                  'EquityPriceVol.EQ': surface, 'FXVol.EUR.USD': surface})
    fx = {'Object': 'FXDiscreteExplicitAsianOption', 'Currency': 'USD', 'Underlying_Currency': 'EUR',
          'Discount_Rate': 'USD', 'FX_Volatility': 'EUR.USD', 'Buy_Sell': 'Buy',
          'Strike_Price': FX_SPOT, 'Underlying_Amount': UNITS, 'Expiry_Date': EXPIRY, 'Delivery_Date': EXPIRY,
          'Sampling_Data': [[d, 1.0] for d in SAMPLES]}
    kinds = ('Call', 'Put')
    out = _run(_job([_asian('EQ' + k, k, payoff=None, strike=SPOT) for k in kinds] +
                    [dict(fx, Reference='FX' + k, Option_Type=k) for k in kinds],
                    factors, currency='USD'))
    taus = np.array([(d - BASE).days / 365.0 for d in SAMPLES])
    sigma = np.interp(taus, SLOPE_T, SLOPE_V)
    discount = math.exp(-np.interp(T, SLOPE_T, SLOPE_R) * T)
    for name, spot, other, days in (('EQ', SPOT, Q_EQ, 3), ('FX', FX_SPOT, R_EUR, 2)):
        # each sample's log forward runs between its spot dates, read as a zero carry over its tenor
        start = lag(BASE, days) / 365.0
        end = start + np.array([_spot_years(d, days) for d in SAMPLES])
        carry = (np.interp(end, SLOPE_T, SLOPE_R) * end - np.interp(start, SLOPE_T, SLOPE_R) * start -
                 other * (end - start)) / taus
        forward, sd = _moment_matched([0.25] * 4, taus, carry, sigma, spot)
        for kind in kinds:
            expected = UNITS * _black(forward, spot, sd, kind == 'Call') * discount
            assert _mtm(out, name + kind) == pytest.approx(expected, rel=1e-12), (
                name + kind, _mtm(out, name + kind), expected)


# --------------------------------------------------------------------------------------------
# 5. the linear payoffs: a forward and a price-return swap are the forward calculation on S*X,
#    or on the carried forward
# --------------------------------------------------------------------------------------------
QUANTO_CARRY = -VOL_ATM * FX_SIGMA * RHO        # the quanto's carry, minus rho sigma_S sigma_X


def _eq_fwd(t):
    return SPOT * math.exp((R_USD - Q_EQ) * t)


def _fx_fwd(t):
    return math.exp((R_EUR - R_USD) * t) / FX_SPOT


def test_a_compo_and_a_quanto_forward_are_the_carried_forward_less_the_strike():
    """A forward paid in EUR through the option seam every equity option wires its payoff type on:
    under Compo it is `Units (F X_fwd - K)` on the EUR curve, the strike a EUR level on S*X; under
    Quanto `Units (F exp(-rho sigma_S sigma_X T) - K)`, the strike a USD level paid at one. Flat
    surfaces, so both are exact.

    Killing mutations: the fx forward left off the compo's forward (`s_adj`) - 22,589.12 against
    788.09; the quanto's carry dropped - 2,985.15 against 4,319.58.
    """
    deals = [_forward('CMP'), dict(_forward('QTO', strike=100.0), Payoff_Type='Quanto')]
    out = _run(_job(deals, _factors(skew=0.0)))
    compo = UNITS * (_eq_fwd(T_SPOT) * _fx_fwd(T_SPOT) - STRIKE) * math.exp(-R_EUR * T)
    quanto = UNITS * (_eq_fwd(T_SPOT) * math.exp(QUANTO_CARRY * T) - 100.0) * math.exp(-R_EUR * T)
    assert abs(_mtm(out, 'CMP') - compo) / abs(compo) < 1e-12, (_mtm(out, 'CMP'), compo)
    assert abs(_mtm(out, 'QTO') - quanto) / abs(quanto) < 1e-12, (_mtm(out, 'QTO'), quanto)


def test_a_compo_and_a_quanto_price_return_swap_are_their_forwards_at_each_end():
    """The swaplet list and the swap leg through the same seam, on `UNITS` shares: a swaplet with
    both ends ahead pays the difference of its two ends' forwards - each at its own fx forward
    under Compo, the quanto's drift over its own tenor under Quanto, every forward carried between
    the share's spot dates - a seasoned one its end's forward less the start's observed level, the
    share's print times the exchange rate's, and the leg paid in one period is that seasoned
    swaplet to the expiry. On the EUR curve, flat surfaces, exact.

    Killing mutations: the cross left off the spot the forwards grow from (`spot_scale`) - 247.76
    against 198.21 on the both-ahead swaplet; the `compo` pair not named, the observed start the
    share's print alone - -16,432.29 against 2,774.15 on the seasoned one; the carry left off the
    forwards, the fx forward's own under Compo and the quanto's under Quanto - 599.12 against
    198.21 on the both-ahead one.
    """
    t1, t2 = [(d - BASE).days / 365.0 for d in SAMPLES[:2]]
    s1, s2 = [_spot_years(d) for d in SAMPLES[:2]]
    ahead, seasoned = _swaplet(SAMPLES[0], SAMPLES[1]), _swaplet(SEASONED, SAMPLES[1])
    out = _run(_job([_swap('AHEAD', [ahead]), _swap('SEASONED', [seasoned]),
                     dict(_swap('QTO', [ahead]), Payoff_Type='Quanto'), _leg('LEG')],
                    dict(_factors(skew=0.0), **SEASONED_PRINTS)))
    df2 = math.exp(-R_EUR * t2)
    expected = {
        'AHEAD': UNITS * (_eq_fwd(s2) * _fx_fwd(s2) - _eq_fwd(s1) * _fx_fwd(s1)) * df2,
        'SEASONED': UNITS * (_eq_fwd(s2) * _fx_fwd(s2) - 97.0 * KNOWN_FX) * df2,
        'QTO': UNITS * (_eq_fwd(s2) * math.exp(QUANTO_CARRY * t2)
                        - _eq_fwd(s1) * math.exp(QUANTO_CARRY * t1)) * df2,
        'LEG': UNITS * (_eq_fwd(T_SPOT) * _fx_fwd(T_SPOT) - 97.0 * KNOWN_FX) * math.exp(-R_EUR * T)}
    for ref, value in expected.items():
        assert abs(_mtm(out, ref) - value) / abs(value) < 1e-12, (ref, _mtm(out, ref), value)


def test_a_quanto_discrete_barrier_is_the_local_barrier_on_the_quanto_carry():
    """A quanto is the local deal on the carry `-rho sigma_S sigma_X` bends, paid at one: the
    discretely monitored Up-and-In call at 90 and Down-and-Out put at 110 with a rebate, paid in
    EUR as Quanto, against the same two paid in USD as Standard off the same EUR curve on a world
    whose dividend yield absorbs that carry. Each monitored interval steps on the bent carry and
    reads the skewed local smile at the forward it carries, so the two are one program: measured
    bit for bit on the CPU, 18,844.02 and 3,190.36, where the unbent carry reads 5.3% and 4.8% off.
    Both worlds' share states `Settlement_Days` 0: the bent dividend carries between spot dates
    where the quanto's drift runs over the fixing's own time, so the two are one program only with
    no lag.

    Killing mutation: the quanto carry left off the barrier's strip (`carry_adj` not added).
    """
    observed = [BASE + pd.DateOffset(months=3 * k) for k in range(1, 5)]
    legs = [('KI', 'Up_And_In', 115.0, 'Call', 90.0, 0.0),
            ('KO', 'Down_And_Out', 85.0, 'Put', 110.0, 30.0)]
    quanto = [dict(_barrier(ref, kind, level, option, strike=strike), Payoff_Type='Quanto',
                   Barrier_Dates=observed, Cash_Rebate=rebate)
              for ref, kind, level, option, strike, rebate in legs]
    local = [dict(_barrier(ref, kind, level, option, payoff=None, strike=strike),
                  Discount_Rate='EUR', Barrier_Dates=observed, Cash_Rebate=rebate)
             for ref, kind, level, option, strike, rebate in legs]

    def unlagged(factors):
        return dict(factors, **{'EquityPrice.EQ': dict(factors['EquityPrice.EQ'], Settlement_Days=0)})

    out = _run(_job(quanto, unlagged(_factors())))
    bent = _run(_job(local, unlagged(_factors(q=Q_EQ - QUANTO_CARRY)), currency='USD'))
    for ref, *_ in legs:
        assert _mtm(out, ref) == _mtm(bent, ref), (ref, _mtm(out, ref), _mtm(bent, ref))


def test_a_compo_expired_before_the_base_date_is_refused_by_name():
    """Between its expiry and its settlement a European pays on what the expiry fixed: the equity's
    own `Fixings` print for a Standard or a Quanto payoff, which both mark at its intrinsic
    discounted, 11,998.03, and the product S*X for a Compo, which that print does not state - so
    the compo refuses by name.

    Killing mutation: the refusal dropped - the compo marks the local print's 11,998.03 as its
    composite's.
    """
    expiry = BASE - pd.offsets.BDay(1)
    deals = [dict(_vanilla(kind, strike=100.0), Payoff_Type=kind, Expiry_Date=expiry,
                  Settlement_Date=BASE + pd.offsets.BDay(1)) for kind in ('Standard', 'Quanto', 'Compo')]
    factors = dict(_factors(), **printed('EquityPrice.EQ', (expiry, 112.0)))
    out = _run(_job(deals[:2], factors))
    assert _mtm(out, 'Standard') == _mtm(out, 'Quanto') > 0.0, out['Results']['mtm']
    with pytest.raises(utils.UnpriceableSchedule, match='Compo: a compo expired before the base'):
        _run(_job(deals[2:], factors))


def test_a_seasoned_asian_whose_fixings_pass_the_strike_is_exercised_for_certain():
    """Two of four equal-weight fixings printed at 100 against a strike of 20: the realised half of
    the average alone passes the strike, so the call is worth its forward average less the strike
    whatever the vol, `D N (sum_rem w F + sum_fixed w S - K)`, and the put nothing: 78,968.93,
    where clamping the strike net of the realised average at 1e-5 priced the forward alone and
    missed by 29,404.36.

    Killing mutation: that strike clamped where the payoff reads it, not only where Black does.
    """
    month = lambda m: BASE + pd.DateOffset(months=m)
    samples = [[month(m), 1.0] for m in (-6, -3, 3, 6)]
    deals = [dict(_asian(ref, kind, payoff=None, strike=20.0), Sampling_Data=samples,
                  Expiry_Date=month(6)) for ref, kind in (('CALL', 'Call'), ('PUT', 'Put'))]
    factors = dict(_factors(), **printed('EquityPrice.EQ', (month(-6), 100.0), (month(-3), 100.0)))
    out = _run(_job(deals, factors, currency='USD'))
    forwards = sum(SPOT * math.exp((R_USD - Q_EQ) * _spot_years(month(m))) for m in (3, 6))
    ref = UNITS * math.exp(-R_USD * (month(6) - BASE).days / 365.0) * (
        0.25 * forwards + 0.25 * 200.0 - 20.0)
    assert _mtm(out, 'CALL') == pytest.approx(ref, rel=1e-12) and _mtm(out, 'PUT') == 0.0


def _legs(deals, factors):
    """`{(kind, index)}` the diary of `deals` asks a print for."""
    context = derivus.Context().load_json((json.dumps(_job(deals, factors), cls=CustomJsonEncoder), 'legs'))
    return {(row['kind'], row['index']) for row in spine.diary(context) if row['index']}


def test_a_seasoned_compo_asian_samples_the_share_s_print_times_the_exchange_rate_s():
    """A compo sample behind the base date is S*X on the day: the share's `Fixings` print in
    dollars over the euro's in dollars. Printed at 100 over 1.25 and 120 over 1.5, 80 euros each,
    against a strike of 20 euros, the call is exercised for certain, `D N (sum_rem w F + sum_fixed
    w S X - K)` on the composite forwards, and the put is worth nothing, to 1e-12; and its diary
    asks the share's and the euro's prints on every sample day.

    Killing mutations: the `compo` legs not named, each sample the share's print alone, 100 and
    120, which moves the call by 15,000 discounted; the exchange rate's leg at the wrong power,
    125 and 180.
    """
    month = lambda m: BASE + pd.DateOffset(months=m)
    deals = [dict(_asian(ref, kind, strike=20.0), Sampling_Data=[[month(m), 1.0] for m in (-6, -3, 3, 6)],
                  Expiry_Date=month(6)) for ref, kind in (('CALL', 'Call'), ('PUT', 'Put'))]
    factors = dict(_factors(), **printed('EquityPrice.EQ', (month(-6), 100.0), (month(-3), 120.0)),
                   **printed('FxRate.EUR', (month(-6), 1.25), (month(-3), 1.5)))
    out = _run(_job(deals, factors))
    forwards = sum(CMP_SPOT * math.exp((R_EUR - Q_EQ) * _spot_years(month(m))) for m in (3, 6))
    ref = UNITS * math.exp(-R_EUR * (month(6) - BASE).days / 365.0) * (
        0.25 * forwards + 0.25 * 160.0 - 20.0)
    assert _mtm(out, 'CALL') == pytest.approx(ref, rel=1e-12) and _mtm(out, 'PUT') == 0.0
    assert _legs(deals[:1], factors) == {('fixing', 'EquityPrice.EQ'), ('fixing', 'FxRate.EUR')}


def test_a_compo_barrier_folds_on_the_share_s_print_times_the_exchange_rate_s():
    """A compo barrier's level on a monitoring day is S*X, the share's print over the euro's: a
    down-and-out at 70 euros whose share printed 100 dollars on the base date, at 1.5 dollars a
    euro, 66.67 euros, has knocked out, and marks its rebate exactly; an up-and-in at 92 euros
    whose share printed 110 dollars at 1.1, 100 euros, is the composite vanilla it became, to the
    bit, and at 1.25, 88 euros, is not, whatever the share alone printed. Its diary asks the share's
    and the euro's prints on every monitoring day.

    Killing mutations: the `compo` legs not named, the knock-out alive at 100 and the knock-in at
    88 euros read 110 and knocked in; the exchange rate's leg at the wrong power, 150.
    """
    watched = [BASE + pd.DateOffset(months=3 * k) for k in range(1, 4)]
    past = BASE - pd.DateOffset(months=1)
    out = dict(_barrier('KO', 'Down_And_Out', DOWN), Cash_Rebate=40.0, Barrier_Dates=[BASE] + watched)
    knocked = _mtm(_run(_job([out], dict(_factors(), **printed('EquityPrice.EQ', (BASE, 100.0)),
                                         **printed('FxRate.EUR', (BASE, 1.5))))), 'KO')
    assert knocked == 40.0
    into = dict(_barrier('KI', 'Up_And_In', UP), Barrier_Dates=[past] + watched)
    vanilla = _mtm(_run(_job([_vanilla('KI')], _factors())), 'KI')
    for euro, crossed in ((1.1, True), (1.25, False)):
        factors = dict(_factors(), **printed('EquityPrice.EQ', (past, 110.0)), **printed('FxRate.EUR', (past, euro)))
        assert (_mtm(_run(_job([into], factors)), 'KI') == vanilla) is crossed, euro
    assert {('barrier', 'EquityPrice.EQ'), ('barrier', 'FxRate.EUR')} <= _legs([into], factors)


# --------------------------------------------------------------------------------------------
# 5. the monitored path: the crossing is decided on the composite
# --------------------------------------------------------------------------------------------
CMC = {'Object': 'CreditMonteCarlo', 'Time_grid': '0d 12m(1m)', 'Batch_Size': 2048,
       'Random_Seed': 1, 'Simulation_Batches': 1, 'Deflation_Interest_Rate': 'EUR'}
MC_BARRIER = 65.0                   # below the composite spot of 80, far below the local 100
#: the crossing on a bridge between grid dates, and on the monthly dates themselves
MONITORED = {
    'one-touch': _one_touch('OT', 'Down', MC_BARRIER),
    'watched monthly': dict(
        _barrier('KI', 'Down_And_In', MC_BARRIER, strike=1e-6), Object='EquityBarrierBinaryOption',
        Cash_Payoff=CASH, Units=1.0,
        Barrier_Dates=[BASE + pd.DateOffset(months=m) for m in range(1, 12)])}


@pytest.mark.parametrize('deal', list(MONITORED))
def test_the_monitored_path_crosses_on_the_composite_not_the_local_spot(deal):
    """A credit Monte Carlo whose equity walks at 1% and whose fx walks at 40%: the LOCAL spot of
    100 cannot reach a barrier of 65 on any path, and the composite spot of 80 reaches it on most.
    A one-touch paying at expiry reports `nominal * touched` on its last row and a knock-in binary
    watched monthly its cash where it knocked in, so the mean of that row IS the mean crossing
    probability the monitored path decided.

    Measured 0.5378 on the bridge and 0.4351 watched monthly, each against 0.0000 when the crossing
    reads the local spot, at 2048 paths and seed 1 on the CPU.

    Killing mutations: the composite process left on the local spot; the discrete barrier's
    crossing read off the local spot (`smile_spot`), which the watched one reads as zero.
    """
    factors = _factors(skew=0.0, eq_vol=0.01, fx_vol=0.40)
    models = {'GBMAssetPriceModel.EQ': {'Vol': 0.01, 'Drift': 0.0},
              'GBMAssetPriceModel.EUR': {'Vol': 0.40, 'Drift': 0.0}}
    out = _run(_job([MONITORED[deal]], factors, calc=CMC, models=models))
    profile = out['Results']['mtm']
    touched = float(np.asarray(profile.iloc[-1].values, dtype=float).mean()) / CASH
    assert touched > 0.2, touched
    local = _one_touch_closed(MC_BARRIER, False, SPOT, R_USD - Q_EQ, 0.01, R_EUR)
    assert local / CASH < 1e-6, local


# --------------------------------------------------------------------------------------------
# 6. discovery: the pair's vol and correlation are asked for only where the payoff crosses
# --------------------------------------------------------------------------------------------
def test_only_a_quanto_or_compo_payoff_asks_the_market_for_its_pair():
    """Three forwards on the USD equity, each paid in EUR and naming the equity's surface, on a
    market carrying neither the EUR/USD vol nor the equity's correlation with it: the Standard one
    reads neither and its want-list is empty, while the Quanto and the Compo want both, by name.

    Killing mutation: the `Payoff_Type` read dropped from the `EquityPrice` discovery rule - the
    Standard forward then wants the pair's vol and correlation it never reads, and a booking of it
    on this market is refused for want of them."""
    factors = {name: block for name, block in _factors().items()
               if name not in ('FXVol.EUR.USD', 'Correlation.EquityPrice.EQ/FxRate.EUR.USD')}
    pair = {'FXVol.EUR.USD', 'Correlation.EquityPrice.EQ/FxRate.EUR.USD'}
    for payoff_type, wanted in (('Standard', set()), ('Quanto', pair), ('Compo', pair)):
        cx = derivus.Context()
        cx.load_json((json.dumps(_job([dict(_forward('F'), Payoff_Type=payoff_type)], factors),
                                 cls=CustomJsonEncoder), 'compo'))
        assert set(cx.describe()['factors']['missing']) == wanted, payoff_type


# --------------------------------------------------------------------------------------------
# 7. a compo booked at the root is the book's value and its correlation's bump
# --------------------------------------------------------------------------------------------
def test_a_compo_booked_at_the_root_is_the_books_value_and_its_correlation_bump():
    """A compo call held at the root is the root row's value, and its `Correlation_Bump` its marks
    at 0.375 and 0.325 over 0.05. Killing mutation: the book summed over its structures alone."""
    deal = _vanilla('CV')
    out = _run(_job([deal], _factors(), calc={'Greeks': 'First'}))
    up, down = (_mtm(_run(_job([deal], _factors(corr=CORR + side))), 'CV')
                for side in (0.025, -0.025))
    assert out['Results']['mtm']['Value'].iloc[0] == _mtm(out, 'CV') != 0.0
    assert out['Results']['Correlation_Bump']['Gradient'].iloc[0] == pytest.approx(
        (up - down) / 0.05, rel=1e-9)


def test_a_scenario_moving_a_correlation_is_refused_and_one_restating_it_changes_nothing():
    """A compo call valued on scenarios: one stating its correlation at another value is refused by
    name, a correlation minting no leaf a scenario writes, and one restating it where it stands
    reports the base value. Killing mutation: the refusal dropped, the moved column the base value."""
    key = 'Correlation.EquityPrice.EQ/FxRate.EUR.USD'

    def valued(corr):
        return _run(_job([_vanilla('CV')], _factors(), calc={
            'Object': 'ScenarioValuation', 'Scenarios': [{key: {'Value': corr}}]}))['Results']['mtm']

    with pytest.raises(ValueError, match='a scenario moves ' + key):
        valued(0.8)
    rows = valued(CORR)
    row = rows[rows['Reference'] == 'CV'].iloc[0]
    assert row[0] == row['Value'] != 0.0
