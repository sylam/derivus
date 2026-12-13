"""Barrier state as a fold over fixings, end to end through the JSON contract and nothing else.

A discretely-monitored barrier deal carries the days it is watched in `Barrier_Dates`, and what a
day fixed at is the share's `Fixings` print for it. The engine folds the prints of the days on or
before the base date at COMPILE. Where a crossing leaves no decisions the deal is not priced
through a dead branch - it compiles as the deal it became, built as a document of that type.

WHY NOT A BRANCH IN THE PRICER. `pv_discrete_barrier_option` already carries one for the CVA outer
path (`torch.where(row_barrier_hit, hit_value, oss_result)`), and its `hit_value` leg is a SECOND
spelling of the same European the in-out-parity leg values. The two spellings shipped once
disagreeing and marked every already-hit row at +1432% of its value. A t0 crossing is a scalar
fact, not a per-scenario one, so it needs no branch at all - and the substitute reads the vanilla's
own pricer, which cannot disagree with itself.

THE ORACLES ARE DOCUMENTS. A knocked-in barrier's oracle is the plain `EquityOptionDeal` written
out longhand, and the gate is EQUALITY TO THE BIT rather than a tolerance: two documents that price
the same instrument through the same closed form have nothing to be near about. A knocked-out
barrier's oracle is arithmetic - the rebate is a certain cashflow on a date the fold names, so a
crossing dated ON the base date marks at exactly the rebate.

MEASURED, what the fold is worth on the document below (vanilla 10.664675, rebate 40, notional 1).
The knocked-in call reads 18.656964 unfolded against 10.664675 folded - **+74.9%** - and the
knocked-in Up-and-In reads 31.250790, **+193.0%**, the surplus being the never-knocked-in rebate leg
the deal stopped owning the day it knocked in. The knock-outs are worth exactly their 40.00 where
the unfolded document marks 30.980621 and 18.229263 of option value it no longer owns.

DEGENERACY CHECKLIST: both barrier directions and both knock directions, each priced crossed AND
uncrossed; a close exactly ON the level and one a tick the surviving side of it; a crossing dated ON
the base date and one strictly before it; the rebate live and dead; both deal types; r = 4% against
q = 2%, so the carry is 2% and neither rate is zero.

UNDER A CREDIT MONTE CARLO the same identities hold on the whole profile, and the unaffected
documents are asserted bit-identical there too. The grid is built from the ORIGINAL deal's dates
before the fold runs, so a folded document shares the vanilla's grid only where its monitoring dates
are all behind the base date - which is the shape those gates use.

OUT OF SCOPE HERE, and named: the CONTINUOUS barrier's history - a fold over daily `(low, high)`
bars, whose source is not yet a document - so the fold leaves a deal with no `Barrier_Dates` alone.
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
import torch
from scipy import stats

import derivus
from derivus import utils
from derivus.config import CustomJsonEncoder
from test_declared_defaults import printed
from test_option_settlement_json import lag

BASE = pd.Timestamp('2024-06-28')
SPOT, R_USD, Q_EQ, SIGMA = 100.0, 0.04, 0.02, 0.25
STRIKE, UNITS, REBATE = 100.0, 1.0, 40.0
EXPIRY_D = 365
BARRIER_UP, BARRIER_DOWN = 115.0, 90.0

FACTORS = {
    'FxRate.USD': {'Domestic_Currency': None, 'Interest_Rate': 'USD', 'Spot': 1.0},
    'InterestRate.USD': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, R_USD], [5.0, R_USD]])},
    'EquityPrice.EQ': {'Spot': SPOT, 'Currency': 'USD', 'Interest_Rate': 'USD',
                       'Issuer': '', 'Respect_Default': 'No', 'Jump_Level': 0.0},
    'DividendRate.EQ': {'Currency': 'USD', 'Floor': None,
                        'Curve': utils.Curve([], [[0.0, Q_EQ], [5.0, Q_EQ]])},
    'EquityPriceVol.EQ': {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
                          'Surface': utils.Curve([], [[m, t, SIGMA] for m in (0.6, 1.0, 1.4)
                                                      for t in (0.02, 2.0)])}}


def day(offset):
    return BASE + pd.DateOffset(days=offset)


#: monthly monitoring from three months BEFORE the base date to just short of expiry, so the
#: schedule straddles today: three resolved days and eleven still to come
PAST_DAYS = [-90, -60, -30]
FUTURE_DAYS = list(range(30, 331, 30))
MONITORED, FUTURE = [day(d) for d in PAST_DAYS + FUTURE_DAYS], [day(d) for d in FUTURE_DAYS]


def closes(observed_by_day=None, *also):
    """The share's `Fixings` prints of the past monitoring days, each `SPOT` unless
    `observed_by_day` says otherwise, and the `(day, close)` prints `also`."""
    observed_by_day = observed_by_day or {}
    return printed('EquityPrice.EQ', *[(day(d), observed_by_day.get(d, SPOT)) for d in PAST_DAYS], *also)


def barrier(barrier_type, monitoring, rebate=REBATE, reference='BR'):
    up = 'Up' in barrier_type
    return {'Object': 'EquityBarrierOption', 'Reference': reference, 'Currency': 'USD',
            'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'USD',
            'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
            'Strike_Price': STRIKE, 'Units': UNITS, 'Cash_Rebate': rebate,
            'Expiry_Date': day(EXPIRY_D), 'Barrier_Type': barrier_type,
            'Barrier_Price': BARRIER_UP if up else BARRIER_DOWN,
            'Barrier_Monitoring_Frequency': pd.DateOffset(days=0),
            'Barrier_Dates': monitoring}


def vanilla(reference='BR'):
    """The document a knocked-in call BECOMES, written out longhand."""
    return {'Object': 'EquityOptionDeal', 'Reference': reference, 'Currency': 'USD',
            'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'USD',
            'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
            'Strike_Price': STRIKE, 'Units': UNITS, 'Expiry_Date': day(EXPIRY_D)}


def job(deal, calc=None, prints=None):
    return {'Calc': {
        'Calculation': dict({'Object': 'BaseValuation', 'Base_Date': BASE, 'Currency': 'USD',
                             'MCMC_Simulations': 1024}, **(calc or {})),
        'Deals': {'Reference': 'fold',
                  'Deals': {'Children': [{'Instrument': {'.Deal': d}}
                                         for d in (deal if isinstance(deal, list) else [deal])]}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': {
            'System Parameters': {'Base_Currency': 'USD', 'Base_Date': BASE},
            'Valuation Configuration': {}, 'Price Factors': dict(FACTORS, **(prints or {}))}}}}


def run(deal, calc=None, prints=None):
    cx = derivus.Context()
    cx.load_json((json.dumps(job(deal, calc, prints), cls=CustomJsonEncoder), 'fold'))
    _, out = cx.run_job()
    return out


def mtm(deal, reference='BR', calc=None, prints=None):
    """One deal's own row. A deal that left no row was skipped or expired, and says so."""
    rows_out = run(deal, calc, prints)['Results']['mtm']
    own = rows_out[rows_out['Reference'] == reference]['Value']
    assert len(own) == 1, 'the deal left no row in Results: it was skipped, not priced'
    return float(own.iloc[0])


def no_row(deal, reference='BR', calc=None, prints=None):
    rows_out = run(deal, calc, prints)['Results']['mtm']
    return rows_out[rows_out['Reference'] == reference].empty


# --------------------------------------------------------------------------------------------
# the prints: what a missing one means on and before the base date, and one dated after it
# --------------------------------------------------------------------------------------------
def test_a_monitoring_date_by_the_base_date_with_no_print_refuses_by_name():
    """The absence of a fixing is not the absence of a hit. A monitoring date on or before the base
    date with no print filed is a schedule the engine has no verdict for, and walking past it
    silently prices the deal ALIVE on no evidence.

    FATAL rather than skipped: a refusal swallowed into `Deals Skipped` marks the trade at nothing
    on a job that reports success, which is the same silence in a different costume.

    Killing mutation: a monitoring date by the base date with no print walked past rather than
    refused.
    """
    for barrier_type in ('Down_And_In', 'Down_And_Out', 'Up_And_In', 'Up_And_Out'):
        for monitored, prints, offending in ((MONITORED, None, '2024-03-30'),
                                             ([BASE] + FUTURE, None, '2024-06-28'),
                                             ([BASE] + FUTURE, closes(), '2024-06-28')):
            with pytest.raises(Exception) as refusal:
                run(barrier(barrier_type, monitored), prints=prints)
            message = str(refusal.value)
            assert 'no print filed' in message, message
            assert offending in message, message                # the first offending day, by date
            assert 'Fixings.EquityPrice.EQ' in message, message  # the remedy names where to file it


def test_a_print_dated_after_the_base_date_is_nothing():
    """A day still to come has nothing to observe yet, so a print filed for it, one crossing the
    level, must not move a price. Priced to the BIT against the same schedule with no prints at
    all.

    Killing mutation: the fold reading a monitoring date after the base date.
    """
    for barrier_type in ('Down_And_In', 'Down_And_Out', 'Up_And_In', 'Up_And_Out'):
        crossing = 200.0 if 'Up' in barrier_type else 50.0
        ahead = mtm(barrier(barrier_type, FUTURE), prints=printed(
            'EquityPrice.EQ', *[(when, crossing) for when in FUTURE]))
        without = mtm(barrier(barrier_type, FUTURE))
        assert ahead == without, (barrier_type, ahead, without)
        assert abs(ahead) > 1.0, 'the fixture must have something to lose'


# --------------------------------------------------------------------------------------------
# the fold: what the deal became
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('barrier_type,crossing', [('Down_And_In', 85.0), ('Up_And_In', 120.0)])
def test_a_knocked_in_barrier_prices_as_the_vanilla_s_own_document(barrier_type, crossing):
    """A knock-in that has knocked in IS the vanilla, and prices through the vanilla's own pricer -
    so the two documents agree to the last bit rather than to a tolerance.

    The unfolded reading is quoted beside it: it is the number this gate exists to have stopped.

    Killing mutation: a crossed knock-in left the barrier it was rather than the vanilla it became.
    """
    knocked = mtm(barrier(barrier_type, MONITORED), prints=closes({-60: crossing}))
    plain = mtm(vanilla())
    assert knocked == plain, (barrier_type, knocked, plain)

    unfolded = mtm(barrier(barrier_type, MONITORED), prints=closes())   # nothing crossed - still a barrier
    assert abs(unfolded - plain) > 0.5 * abs(plain), (
        'the fold must be worth something: unfolded {:.4f} vs vanilla {:.4f}'.format(
            unfolded, plain))


@pytest.mark.parametrize('barrier_type,crossing', [('Down_And_Out', 85.0), ('Up_And_Out', 120.0)])
def test_a_knocked_out_barrier_pays_its_rebate_on_the_crossing_date(barrier_type, crossing):
    """A knock-out that has knocked out owes its rebate and nothing else. Dated ON the base date the
    cashflow is certain and undiscounted, so the mark is the rebate EXACTLY - arithmetic, not a
    tolerance - and it flips sign with `Buy_Sell` because a sold knock-out PAYS the rebate.

    Killing mutation: the folded rebate's `Amount` left unsigned by `Buy_Sell`.
    """
    today, prints = [BASE] + FUTURE, printed('EquityPrice.EQ', (BASE, crossing))
    assert mtm(barrier(barrier_type, today), prints=prints) == REBATE

    sold = dict(barrier(barrier_type, today), Buy_Sell='Sell')
    assert mtm(sold, prints=prints) == -REBATE

    no_rebate = barrier(barrier_type, today, rebate=0.0)
    assert mtm(no_rebate, prints=prints) == 0.0


def test_the_rebate_is_absolute_cash_and_the_vanilla_carries_the_units():
    """`Cash_Rebate` is the deal's cash, not per unit (`pv_discrete_barrier_option` divides it by the
    size to price it per unit), so a folded knock-out marks the rebate whatever `Units` says, while
    a folded knock-in carries `Units` into the vanilla it became. At Units = 1 the two conventions
    are indistinguishable, which is why every reading above needed this one beside it.

    Killing mutation: a crossed knock-in left the barrier it was rather than the vanilla it became.
    """
    units = 3.0
    today = printed('EquityPrice.EQ', (BASE, 85.0))
    assert mtm(dict(barrier('Down_And_Out', [BASE] + FUTURE), Units=units), prints=today) == REBATE
    knocked = mtm(dict(barrier('Down_And_In', MONITORED), Units=units), prints=closes({-60: 85.0}))
    plain = mtm(dict(vanilla(), Units=units))
    assert knocked == plain and knocked != mtm(vanilla()), (knocked, plain)


@pytest.mark.parametrize('barrier_type,crossing', [('Down_And_Out', 85.0), ('Up_And_Out', 120.0)])
def test_a_knock_out_whose_rebate_already_settled_leaves_no_mark(barrier_type, crossing):
    """A crossing STRICTLY before the base date paid its rebate then. What remains is a deal with
    no cashflow left, which is what expiry means - and the unfolded document, which would still be
    marking option value it does not own, is quoted against it.

    Killing mutation: the crossing test's direction swapped.
    """
    assert no_row(barrier(barrier_type, MONITORED), prints=closes({-60: crossing}))
    alive = mtm(barrier(barrier_type, MONITORED), prints=closes())
    assert abs(alive) > 1.0, ('the unfolded document marks {:.4f} of an option that '
                              'knocked out three months ago'.format(alive))


@pytest.mark.parametrize('barrier_type', ['Down_And_In', 'Down_And_Out', 'Up_And_In', 'Up_And_Out'])
def test_an_observed_close_that_does_not_cross_changes_nothing(barrier_type):
    """The other side of every corner above. A resolved day whose print did NOT cross leaves the
    deal the deal it was, and prices to the bit of the same document with those days deleted - the
    pricer's first monitored date is already past them either way.

    Killing mutation: the crossing test's direction swapped.
    """
    with_history = mtm(barrier(barrier_type, MONITORED), prints=closes())
    without = mtm(barrier(barrier_type, FUTURE))
    assert with_history == without, (barrier_type, with_history, without)


def test_a_spot_beyond_the_level_today_has_not_crossed_before_its_first_observation():
    """The base date is no observation: a knock-out whose level sits above today's spot is alive
    until its first watched date, 30 days on, and marks what surviving it is worth.

    Killing mutation: the block's observation read on a row not dated on it - exactly 0.
    """
    assert mtm(dict(barrier('Down_And_Out', FUTURE, rebate=0.0), Barrier_Price=SPOT + 1.0)) > 0.0


@pytest.mark.parametrize('barrier_type,level', [('Down_And_In', BARRIER_DOWN),
                                                ('Up_And_In', BARRIER_UP)])
def test_a_close_exactly_ON_the_level_has_crossed(barrier_type, level):
    """The crossing corner. Touching IS crossing on both sides, so a print landing exactly on the
    barrier resolves the deal - the same weak inequality the pricer's own survival test uses
    (`s < H` for Up, `s > H` for Down: equality does NOT survive).

    Killing mutation: the crossing test taken strictly, so a touch does not cross.
    """
    assert mtm(barrier(barrier_type, MONITORED), prints=closes({-60: level})) == mtm(vanilla())
    # and a print one tick the SURVIVING side of it does not
    inside = level * (1.0 - 1e-9) if 'Up' in barrier_type else level * (1.0 + 1e-9)
    assert mtm(barrier(barrier_type, MONITORED), prints=closes({-60: inside})) == mtm(
        barrier(barrier_type, MONITORED), prints=closes())


def test_a_folded_barrier_reports_the_vanilla_s_own_second_order_block():
    """A t0 crossing is DATA, so the sensitivity architecture is untouched by the fold - which is
    the whole reason a scalar fact must not become a pricer branch: the deal compiles as the
    vanilla it became and reports that vanilla's second-order block, to the bit.

    Killing mutation: a crossed knock-in left the barrier it was rather than the vanilla it became.
    """
    folded, plain = (run(deal, calc={'Greeks': 'All'}, prints=closes({-60: 85.0}))['Results'][
        'Greeks_Second'].values for deal in (barrier('Down_And_In', MONITORED), vanilla()))
    assert np.array_equal(folded, plain)


def test_the_digital_barrier_folds_to_its_own_vanilla():
    """`EquityBarrierBinaryOption` takes the same seam and lands on `EquityBinaryOption`, which is
    a different pricer from the one the non-digital lands on - so the substitute is chosen by the
    deal, not by the fold.

    Killing mutation: a crossed knock-in left the barrier it was rather than the vanilla it became.
    """
    cash = 250.0
    digital = {'Object': 'EquityBarrierBinaryOption', 'Reference': 'BR', 'Currency': 'USD',
               'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ',
               'Discount_Rate': 'USD', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
               'Option_Type': 'Call', 'Strike_Price': STRIKE, 'Cash_Payoff': cash,
               'Expiry_Date': day(EXPIRY_D), 'Settlement_Date': day(EXPIRY_D),
               'Barrier_Type': 'Down_And_In', 'Barrier_Price': BARRIER_DOWN,
               'Barrier_Dates': MONITORED}
    plain = {'Object': 'EquityBinaryOption', 'Reference': 'BR', 'Currency': 'USD',
             'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ',
             'Discount_Rate': 'USD', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
             'Option_Type': 'Call', 'Strike_Price': STRIKE, 'Payoff': cash,
             'Expiry_Date': day(EXPIRY_D), 'Settlement_Date': day(EXPIRY_D)}
    assert mtm(digital, prints=closes({-60: 85.0})) == mtm(plain)


# --------------------------------------------------------------------------------------------
# the same fold under a credit Monte Carlo: the substitute walks its own document's profile
# --------------------------------------------------------------------------------------------
CMC_CALC = {'Object': 'CreditMonteCarlo', 'Time_grid': '0d 12m(1m)', 'Batch_Size': 256,
            'Random_Seed': 1, 'Simulation_Batches': 1, 'Deflation_Interest_Rate': 'USD'}


def cmc_profile(deal, prints=None):
    """The deal's exposure profile (dates x scenarios) under a credit Monte Carlo on a GBM spot."""
    doc = job(deal, CMC_CALC, prints)
    market = doc['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Models'] = {'GBMAssetPriceModel.EQ': {'Vol': SIGMA, 'Drift': 0.0}}
    market['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'}, 'modelfilters': {}}}
    cx = derivus.Context()
    cx.load_json((json.dumps(doc, cls=CustomJsonEncoder), 'fold'))
    _, out = cx.run_job()
    return out['Results']['mtm']


def same_profile(a, b):
    return a.shape == b.shape and np.array_equal(a.values, b.values)


def rebate_cashflow(amount, payment_date, reference='BR'):
    """The document a knocked-out barrier BECOMES, written out longhand."""
    return {'Object': 'FixedCashflowDeal', 'Reference': reference, 'Currency': 'USD',
            'Discount_Rate': 'USD', 'Amount': amount, 'Payment_Date': payment_date}


@pytest.mark.parametrize('barrier_type,crossing', [('Down_And_In', 85.0), ('Up_And_In', 120.0)])
def test_a_knocked_in_barrier_walks_the_vanilla_s_own_exposure_profile(barrier_type, crossing):
    """The base-valuation identity on the grid a credit Monte Carlo walks: with every monitoring
    date behind the base date the folded document and the vanilla's own share one grid, one path
    set and one pricer, so the profile is the vanilla's to the bit.

    Killing mutation: a crossed knock-in left the barrier it was rather than the vanilla it became.
    """
    past_only = [day(d) for d in PAST_DAYS]
    folded = cmc_profile(barrier(barrier_type, past_only), closes({-60: crossing}))
    plain = cmc_profile(vanilla())
    assert same_profile(folded, plain), (folded.shape, plain.shape)
    assert np.isfinite(folded.values).all() and folded.values.std() > 0, 'a profile, not a constant'


@pytest.mark.parametrize('barrier_type,crossing', [('Down_And_Out', 85.0), ('Up_And_Out', 120.0)])
def test_a_knocked_out_barrier_walks_its_rebate_s_own_exposure_profile(barrier_type, crossing):
    """A knock-out crossed ON the base date is the `FixedCashflowDeal` paying its rebate today,
    written out longhand and run under the same credit Monte Carlo - to the bit.

    Each sits beside the same vanilla. Alone, a book whose only deal folded to a static cashflow
    while the factor the original discovered is still simulated does not frame under a credit
    Monte Carlo (a (1, 1) root against a (T, B) grid), which is outside this gate.

    Killing mutation: the crossing test's direction swapped.
    """
    today = [day(d) for d in PAST_DAYS] + [BASE]
    folded = cmc_profile([barrier(barrier_type, today), vanilla('V')], closes(None, (BASE, crossing)))
    plain = cmc_profile([rebate_cashflow(REBATE, BASE), vanilla('V')])
    assert same_profile(folded, plain), (folded.shape, plain.shape)
    assert not same_profile(folded, cmc_profile(vanilla('V'))), 'the rebate must be in the profile'


def call(at, strike):
    """Black's call at `strike` on SPOT, the 2% carry between the spot dates three business days on
    from `at` and from the expiry, discounted at 4% from `at` to expiry."""
    tau = (day(EXPIRY_D) - at).days / 365.0
    carried = tau + (lag(day(EXPIRY_D), 3) - lag(at, 3)) / 365.0
    forward, sd = SPOT * math.exp((R_USD - Q_EQ) * carried), SIGMA * math.sqrt(tau)
    if not tau:
        return max(forward - strike, 0.0)
    d1 = math.log(forward / strike) / sd + 0.5 * sd
    return math.exp(-R_USD * tau) * (forward * stats.norm.cdf(d1) - strike * stats.norm.cdf(d1 - sd))


def test_a_row_every_scenario_has_crossed_is_what_the_barrier_became():
    """An up barrier at 95 under a spot of 100 a GBM at zero vol holds there, on a monthly grid:
    every scenario crosses at the first monitoring date, so on every later row the barrier has
    resolved on every path - the pricer's already-hit rows, which skip the one-step-survival
    estimate. The knock-in struck at 90 is then the call it became, by hand on every path of every
    row from that date to expiry; the knock-out is its rebate on the crossing row and nothing after.

    Those rows reading the one-step-survival estimate instead still carry the knock-out leg on a
    row between monitoring dates.

    Killing mutation: the already-hit leg scaled by 1.01.
    """
    for barrier_type in ('Up_And_In', 'Up_And_Out'):
        doc = job(dict(barrier(barrier_type, FUTURE), Barrier_Price=95.0, Strike_Price=90.0),
                  dict(CMC_CALC, Time_grid='0d 1m(1m)'))
        market = doc['Calc']['MergeMarketData']['ExplicitMarketData']
        market['Price Models'] = {'GBMAssetPriceModel.EQ': {'Vol': 0.0, 'Drift': 0.0}}
        market['Model Configuration'] = {'.ModelParams': {
            'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'}, 'modelfilters': {}}}
        cx = derivus.Context()
        cx.load_json((json.dumps(doc, cls=CustomJsonEncoder), 'already_hit'))
        profile = derivus.run_cmc(cx.current_cfg, prec=torch.float64)[1]['Results']['mtm']
        resolved = profile[profile.index >= day(FUTURE_DAYS[0])]
        assert len(resolved) > len(FUTURE_DAYS) + 1, 'rows between the monitoring dates are the point'
        for at, row in resolved.iterrows():
            hand = call(at, 90.0) if 'In' in barrier_type else REBATE * (at == day(FUTURE_DAYS[0]))
            assert np.abs(row.values - hand).max() <= 1e-12 * max(hand, 1.0), (barrier_type, at, hand)


def test_an_already_hit_knock_in_at_the_money_is_worth_nothing_on_its_expiry_row():
    """The same world, the knock-in struck at the expiry forward: on the expiry row the call it
    became is its intrinsic, nothing, where the already-hit leg's standard deviation to expiry read
    1e-4 years of vol and the row carried 0.10 of time value on a forward of 102. Every earlier row
    is the call by hand.

    Killing mutation: the expiry row's standard deviation left at the clamp's 1e-4 years.
    """
    forward = SPOT * math.exp((R_USD - Q_EQ) * (EXPIRY_D + lag(day(EXPIRY_D), 3) - lag(BASE, 3)) / 365.0)
    doc = job(dict(barrier('Up_And_In', FUTURE), Barrier_Price=95.0, Strike_Price=forward),
              dict(CMC_CALC, Time_grid='0d 1m(1m)'))
    market = doc['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Models'] = {'GBMAssetPriceModel.EQ': {'Vol': 0.0, 'Drift': 0.0}}
    market['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'}, 'modelfilters': {}}}
    cx = derivus.Context()
    cx.load_json((json.dumps(doc, cls=CustomJsonEncoder), 'already_hit_atm'))
    profile = derivus.run_cmc(cx.current_cfg, prec=torch.float64)[1]['Results']['mtm']
    assert (profile.loc[day(EXPIRY_D)].values == 0.0).all(), 'the expiry row is the intrinsic, nothing'
    before = profile[(profile.index >= day(FUTURE_DAYS[0])) & (profile.index < day(EXPIRY_D))]
    for at, row in before.iterrows():
        hand = call(at, forward)
        assert np.abs(row.values - hand).max() <= 1e-12 * max(hand, 1.0), (at, hand)


@pytest.mark.parametrize('barrier_type', ['Down_And_In', 'Down_And_Out', 'Up_And_In', 'Up_And_Out'])
def test_an_unaffected_document_is_bit_identical_under_a_credit_monte_carlo(barrier_type):
    """The other half of the rule: a document the fold does not touch must not move. Past days
    whose prints did not cross walk the profile the schedule of the days to come alone walks, bit
    for bit.

    Killing mutation: the crossing test's direction swapped.
    """
    bare = cmc_profile(barrier(barrier_type, FUTURE))
    with_history = cmc_profile(barrier(barrier_type, MONITORED), closes())
    assert same_profile(bare, with_history), (bare.shape, with_history.shape)
    assert bare.values.std() > 0, 'the fixture must have something to lose'


def test_a_knock_in_s_rebate_far_beyond_its_level_is_its_survival_s_upper_tail():
    """A down-and-in call monitored once, at expiry, its level 7.5 standard deviations above the
    spot-date forward and its strike 12 above, so no draw reaches the strike: the base valuation is
    the rebate discounted from expiry times the survival `Phi(-7.5)`, within 1e-12 relative.

    Killing mutation: `oss_truncated_draw`'s upper survival read as `1 - norm_cdf(z)`, 1.4e-3 low.
    """
    sd = SIGMA * math.sqrt(EXPIRY_D / 365.0)
    forward = SPOT * math.exp((R_USD - Q_EQ) * (EXPIRY_D + lag(day(EXPIRY_D), 3) - lag(BASE, 3)) / 365.0)
    level = lambda z: forward * math.exp(z * sd - 0.5 * sd * sd)
    mark = mtm(dict(barrier('Down_And_In', [day(EXPIRY_D)]), Barrier_Price=level(7.5),
                    Strike_Price=level(12.0)))
    survival = REBATE * math.exp(-R_USD * EXPIRY_D / 365.0) * stats.norm.sf(7.5)
    assert abs(mark / survival - 1.0) <= 1e-12, (mark, survival)
