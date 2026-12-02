"""LogVar2FJ through the JSON contract: the limits, the calibration's rulings and the hex set.

Every gate is a real document over `tests/fixtures/data/logvar2fj_world.json` - a
synthetic index `INDEX_A` quoted in EUR on a USD book, a hand-authored skewed five-expiry ladder,
and a GBM sibling to correlate against. Nothing is mocked and nothing is patched; a fit IS run,
at `Paths` 2048 and a small `Max_Iterations`, and what is asserted is what a ruling fixed rather
than theta*.

THE FIXTURE-DEGENERACY CHECKLIST for the world, per axis:

  r, q          varied - EUR 3%->4%, USD 4.5%->5.5%, dividend 1.5%. Both curves slope, so an
                interval carry cannot be read off a raw zero rate.
  time rows     varied - four autocall fixings, and the credit grid `0d 3m(3m) 2y` reports
                thirteen scenario dates, twelve of them past the first.
  side          varied - `Buy` and `Sell` mirror in the GBM limit.
  option type   the autocall carries a `Put` at 70% of strike under its coupon ladder, and every
                fixing is a barrier date, so the downside leg is live (see gate 1).
  coupon        varied and non-zero - 2/4/6/8% on the four fixings.
  vol surface   TWO surfaces on purpose: the PRICING surface is flat at the GBM limit's own 20%,
                because gate 1 IS the flat limit and cannot be stated on any other; every FITTED
                gate reads the ladder, which carries 30 vol points of skew per unit of
                log-moneyness and a vol point of term slope a year.
  correlation   varied and non-zero - the quanto reads a marked equity/FX -0.35 and the credit
                gate a declared +0.30, each against its own zero control.
  netting sets  one, uncollateralised: the CVA objective is the root sum and a second set adds
                rows to the same tensor.
  the conjunction  gate 1 needs the LogVar2FJ arm AND the GBM arm on ONE document differing only
                in the `SpotModel` switch; gate 9 needs a LogVar2FJ OUTER process AND a declared
                correlation AND a scenario report, which is one run.
"""
import ast
import copy
import gc
import io
import json
import logging
import os
import re
import sys

# reference-derivus shadow-import guard (MEMORY): pin the package under test to THIS repo.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

import derivus as rf
from derivus import bootstrappers, schema, utils
from derivus.config import CustomJsonEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD = os.path.join(HERE, 'fixtures', 'data', 'logvar2fj_world.json')
HEX = os.path.join(HERE, 'fixtures', 'logvar2fj_hex.json')
PRIORS_OFF_FILE = os.path.join(HERE, 'fixtures', 'logvar2fj_priors_off.json')

with open(WORLD) as _handle:
    _W = json.load(_handle)['MarketData']

BASE = _W['System Parameters']['Base_Date']['.Timestamp']
FACTOR = 'LogVar2FJModelParameters.INDEX_A'
BLOCK = 'LogVar2FJModelPrices.INDEX_A'
#: the world's PRICING surface is flat at this vol, and the GBM limit's xi is its variance
XI = _W['Price Factors']['EquityPriceVol.INDEX_A.EUR']['Surface']['.Curve']['data'][0][2] ** 2
#: the four fixings and their coupons - the deal every base-valuation gate prices
FIXINGS = ['2024-12-27', '2025-06-27', '2025-12-26', '2026-06-26']
COUPONS = [0.02, 0.04, 0.06, 0.08]


def _autocall(**overrides):
    """The synthetic autocall: four quarterly-ish fixings, a coupon ladder and a 70% terminal put."""
    deal = {'Object': 'QEDI_CustomAutoCallSwap', 'Reference': 'AC1', 'MtM': '',
            'Currency': 'EUR', 'Payoff_Currency': 'EUR', 'Equity': 'INDEX_A',
            'Dividends': 'INDEX_A', 'Discount_Rate': 'EUR', 'Equity_Volatility': 'INDEX_A.EUR',
            'Buy_Sell': 'Buy', 'Option_Type': 'Put', 'Strike_Price': 100.0,
            'Expiry_Date': {'.Timestamp': FIXINGS[-1]}, 'Units': 10.0,
            'Settlement_Style': 'Cash', 'Option_On_Forward': 'No', 'Option_Style': 'European',
            'Barrier': 0.7, 'Payoff_Type': 'Standard',
            'Price_Fixing': [[{'.Timestamp': d}, 0.0] for d in FIXINGS],
            'Autocall_Coupons': [[{'.Timestamp': d}, c] for d, c in zip(FIXINGS, COUPONS)],
            'Autocall_Thresholds': [[{'.Timestamp': d}, 1.0] for d in FIXINGS],
            'Barrier_Dates': [{'.Timestamp': d} for d in FIXINGS], 'Autocall_Floating': []}
    deal.update(overrides)
    return deal


def _job(calc, deals=(), **sections):
    """THE ONE DOCUMENT SHAPE: the world file, one calculation, one book, and whatever sections a
    gate overrides on top of the file (`Price Factors` merges per factor key)."""
    return {'Calc': {
        'Calculation': calc,
        'MergeMarketData': {'MarketDataFile': WORLD, 'ExplicitMarketData': dict(sections)},
        'Deals': {'Reference': 'test',
                  'Deals': {'Children': list(deals)}}}}


def _base(greeks='No', paths=8192, **extra):
    return dict({'Object': 'BaseValuation', 'Base_Date': {'.Timestamp': BASE}, 'Currency': 'USD',
                 'Greeks': greeks, 'MCMC_Simulations': paths, 'Quasi_Seed': 1}, **extra)


def _curve(rows):
    return {'.Curve': {'meta': [], 'data': rows}}


#: THE GBM LIMIT factor - every lever at zero, a Gaussian residual and a flat xi at the pricing
#: surface's own variance. Authored here and not in the world file because a calibrated factor is a
#: RESULT: one sitting in the market data warm starts every fit that runs over it, and a Gaussian
#: one refuses to seed an NIG block by name.
GBM_LIMIT = {'Kappa_L': 0.5, 'Sigma_L': 0.0, 'Rho_L': 0.0, 'Kappa_S': 6.0,
             'Cap_A': 4.605170185988092, 'C_Min': 0.12,
             'Residual_Law': 'Gaussian', 'On_Guard': '', 'Skew_Gradient': '',
             'Stickiness_Band': 0.0, 'Xi_Curve': _curve([[0.0, XI], [5.0, XI]]),
             'Rho_S': _curve([[0.0, 0.0]]), 'Sigma_S': _curve([[0.0, 0.0]]),
             'Alpha': _curve([[0.0, 1.0]]), 'Beta': _curve([[0.0, 0.0]])}

#: A LIVE NIG factor: |Beta| < Alpha, |Beta+1| < Alpha, the conditioning share 0.94 over the 0.4
#: bound and c = 0.48 over C_Min. The limit's Gaussian residual leaves Alpha and Beta UNREAD, so
#: they carry no derivative and no reserve can be composed off them.
LIVE_NIG = {'Residual_Law': 'NIG', 'Sigma_L': 1.0, 'Rho_L': -0.4,
            'Rho_S': _curve([[0.0, -0.6]]), 'Sigma_S': _curve([[0.0, 2.4]]),
            'Alpha': _curve([[0.0, 8.0]]), 'Beta': _curve([[0.0, -2.0]])}


def _priced(spot_model='LogVar2FJ', factor=None, deal='QEDI_CustomAutoCallSwap', **sections):
    """The sections a PRICED document carries: the `SpotModel` switch the `deal` type reads and the
    LogVar2FJ factor it reads it off, varied."""
    return dict({
        'Valuation Configuration': {deal: {'SpotModel': spot_model, 'Steps_Per_Year': 252.0}},
        'Price Factors': dict({FACTOR: dict(GBM_LIMIT, **(factor or {}))},
                              **sections.pop('Price Factors', {}))}, **sections)


def _dumps(job):
    """The document on the wire - the engine's own encoder, so a written factor's Curves round
    trip back through the contract rather than through a repr."""
    return json.dumps(job, cls=CustomJsonEncoder)


def _run(job, name='lv', **options):
    cx = rf.Context()
    cx.load_json((_dumps(job), name + '.json'))
    return cx.run_job(**options)[1]


def _mtm(out, reference='AC1'):
    rows = out['Results']['mtm']
    return float(rows[rows['Reference'] == reference]['Value'].iloc[0])


def _peak(job, name):
    """(`_run`'s output, its device peak in MiB above what was allocated before it)."""
    # a run's graph can outlive refcounting in a reference cycle, so collect before the floor
    gc.collect()
    torch.cuda.empty_cache()
    floor = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = _run(job, name)
    return out, (torch.cuda.max_memory_allocated() - floor) / 2.0 ** 20


# ------------------------------------------------------------------------------------------
# 1  THE GBM LIMIT
# ------------------------------------------------------------------------------------------
def test_the_gbm_limit_reproduces_the_gbm_arm():
    """Every lever at zero with a Gaussian residual and a flat xi IS geometric Brownian motion.

    HOLDS 1e-12 relative (lane 1 measured 8.2e-16; this document reads 1.3e-16 on the Buy leg).
    The two runs differ in ONE character of the document - `SpotModel` - so the deal, the draws
    and the discounting are the same program, and the walk's own arithmetic is the whole of what
    is being compared.

    BOTH SIDES, because a mirrored sign is the cheapest thing a walk can get wrong and a Buy-only
    gate cannot see it.

    THE DEAL IS NOT A COUPON STRIP. Buy reads -0.5396: the coupon ladder alone is +0.2327 (measured
    at `Barrier` 0, where the pricer reads the identical number) and the barrier put -0.7723, so
    the SIGN is the put leg's and a fixture whose downside was dead could not produce it. It was
    dead: with `Barrier_Dates` empty the whole deal is its coupons, +0.2327, and every autocall
    gate here would have run on a payoff with no barrier in it.

    Killing mutation: the walk's idiosyncratic variance share off by a percent.
    """
    for side, sign in (('Buy', -1.0), ('Sell', +1.0)):
        deals = [{'Instrument': {'.Deal': _autocall(Buy_Sell=side)}}]
        lv = _mtm(_run(_job(_base(), deals, **_priced('LogVar2FJ')), 'lv_limit'))
        gbm = _mtm(_run(_job(_base(), deals, **_priced('None')), 'gbm_limit'))
        assert abs(lv - gbm) <= 1e-12 * abs(gbm), (side, lv, gbm)
        assert sign * gbm > 0.5, ('the put leg is not in the number', side, gbm)


# ------------------------------------------------------------------------------------------
# 7  THE QUANTO ARM
# ------------------------------------------------------------------------------------------
def test_the_quanto_loading_is_off_at_zero_correlation():
    """A quanto drift is `-rho_q sigma_FX sqrt(V_k delta_k)` per day, so at `rho_q = 0` the walk is
    the un-quantoed one BIT FOR BIT - `utils.LogVar2FJ.walk` adds a tensor of exact zeros.

    HOLDS 0 ULP (-0x1.f68b7d9f0e5d5p-2) against the SINGLE-CURRENCY TWIN - the same schedule paid
    in the same USD off the same EUR discount curve, which is the one document differing from the
    quanto in nothing but the measure change. Lane Q. The marked -0.35 moves the same deal to
    -0.4269, so the loading is live on this world and the gate is not reading a drift of zero
    twice.

    Killing mutation: the quanto loading dropped from the walk - the marked correlation moves
    nothing.
    """
    quanto = _autocall(Payoff_Type='Quanto', Payoff_Currency='USD')
    twin = _autocall(Currency='USD', Payoff_Currency='USD')
    zero = _priced(**{'Price Factors': {
        'Correlation.EquityPrice.INDEX_A.EUR/FxRate.EUR.USD': {'Value': 0.0}}})
    a = _mtm(_run(_job(_base(), [{'Instrument': {'.Deal': quanto}}], **zero), 'quanto_zero'))
    b = _mtm(_run(_job(_base(), [{'Instrument': {'.Deal': twin}}], **_priced()), 'quanto_twin'))
    marked = _mtm(_run(_job(_base(), [{'Instrument': {'.Deal': quanto}}], **_priced()),
                       'quanto_rho'))
    assert a.hex() == b.hex(), (a, b)
    assert abs(marked - a) > 0.01 * abs(a), ('the quanto loading is inert here', marked, a)


def test_the_quanto_gbm_limit_reproduces_the_gbm_quanto_deal():
    """The quanto document at the GBM limit against the GBM arm's own quanto carry.

    The walking arm reads the fx surface's ATM FORWARD strip on its own daily grid where the GBM
    arm reads ONE expiry ATM and calls it the whole deal's; on the FLAT fx surface this world
    carries the two are the same number. HOLDS 1e-12 relative (measured 7.6e-16).

    Killing mutation: the quanto loading's sign flipped.
    """
    deals = [{'Instrument': {'.Deal': _autocall(Payoff_Type='Quanto', Payoff_Currency='USD')}}]
    lv = _mtm(_run(_job(_base(), deals, **_priced('LogVar2FJ')), 'quanto_lv'))
    gbm = _mtm(_run(_job(_base(), deals, **_priced('None')), 'quanto_gbm'))
    assert abs(lv - gbm) <= 1e-12 * abs(gbm), (lv, gbm)


def test_a_reversion_past_single_precision_at_its_clock_refuses_at_load():
    """The walk exponentiates its reversion speeds across a checkpoint segment of 21 steps, each up
    to 1.5 trading days, cast to the job's dtype: `Kappa_S` 6 at `Steps_Per_Year` 1 decays by
    exp(189) across one, past float32's exp(88.72), and the factor refuses at load naming both
    speeds and the clock. At the default 252 it is exp(0.75) and the factor loads.

    Killing mutation: the guard dropped, the document priced.
    """
    sections = _priced(factor=dict(LIVE_NIG, Steps_Per_Year=1.0))
    sections['Valuation Configuration']['QEDI_CustomAutoCallSwap']['Steps_Per_Year'] = 1.0
    with pytest.raises(ValueError, match=r'Kappa_S 6 and Kappa_L 0.5 at Steps_Per_Year 1 decay by '
                                         r'exp\(189\) across one walk segment'):
        _run(_job(_base(paths=512), [{'Instrument': {'.Deal': _autocall()}}], **sections))
    assert np.isfinite(_mtm(_run(_job(_base(paths=512), [{'Instrument': {'.Deal': _autocall()}}],
                                      **_priced(factor=LIVE_NIG)))))


# ------------------------------------------------------------------------------------------
# 8  THE RESERVE IS COMPOSED AS DOCUMENTED
# ------------------------------------------------------------------------------------------
#: a reserve line a fit could have written, and a band wide enough that the reserve is not noise
SKEW_GRADIENT = '-0.0632095348,8.2032296200'
STICKINESS_BAND = 0.5


def test_the_skew_reserve_is_the_minimum_norm_contraction():
    """`Skew_Reserve` on the mtm frame is `|dPV/dDelta_skew| x Stickiness_Band`, and the parameter
    move behind a vol point of `Delta_skew` is the MINIMUM-NORM one.

    Composed here by hand off the factor's own `Skew_Gradient` and the reported first-order greeks
    - `|g . row| / (row . row) x band` - so the gate states the arithmetic rather than calling the
    engine's own helper. HOLDS to 1e-9 relative. The same LIVE NIG factor with its line blanked
    states no reserve, and the mtm frame carries no column for one - the difference between the two
    runs is the LINE and not the model.

    Killing mutation: the gradient row's norm taken as its 1-norm.
    """
    out = _run(_job(_base(greeks='First'), [{'Instrument': {'.Deal': _autocall()}}],
                    **_priced(factor=dict(LIVE_NIG, Skew_Gradient=SKEW_GRADIENT,
                                          Stickiness_Band=STICKINESS_BAND))), 'reserve')
    frame = out['Results']['Greeks_First']
    column = [c for c in frame.columns if c != 'Value'][0]
    lever = [float(frame.loc[[i for i in frame.index
                              if str(i[0]) == '%s.%s' % (FACTOR, name)][-1], column])
             for name in ('Beta', 'Rho_S')]
    row = [float(x) for x in SKEW_GRADIENT.split(',')]
    hand = abs(np.dot(lever, row) / np.dot(row, row)) * STICKINESS_BAND
    reported = float(out['Results']['mtm']['Skew_Reserve'].iloc[0])
    assert hand > 0.0, 'the reserve is being read where the deal has no skew sensitivity'
    assert abs(reported - hand) <= 1e-9 * hand, (reported, hand)
    blank = _run(_job(_base(greeks='First'), [{'Instrument': {'.Deal': _autocall()}}],
                      **_priced(factor=LIVE_NIG)), 'no_reserve')
    assert 'Skew_Reserve' not in blank['Results']['mtm'].columns


#: the four-leg reserve book: one autocall on one walk, two bought and two sold
LEGS = [('AC1', 'Buy'), ('AC2', 'Sell'), ('AC3', 'Buy'), ('AC4', 'Sell')]


def _legs(rows, line=True):
    """A `Greeks: First` valuation of the autocall `rows`, (reference, side) each, under the live
    NIG factor, its reserve line written or left blank."""
    factor = dict(LIVE_NIG, Skew_Gradient=SKEW_GRADIENT, Stickiness_Band=STICKINESS_BAND)
    return _job(_base(greeks='First'), [
        {'Instrument': {'.Deal': _autocall(Reference=reference, Buy_Sell=side)}}
        for reference, side in rows], **_priced(factor=factor if line else LIVE_NIG))


def test_the_reserve_is_per_deal_beside_the_portfolio():
    """Every deal's OWN `Skew_Reserve` on the mtm frame beside the portfolio's, on a four-deal
    book quoting two sides.

    The reserve is a band times a SENSITIVITY, so the portfolio is the deals CONTRACTED and its
    `|sum|` is at most their `sum |.|` - here exactly 0 against 5.29e-2, the four legs one autocall
    on one walk, two bought and two sold. And a deal's number is its own rather than a share of the
    portfolio's: AC1 reads the same 0x1.b16f585542728p-7 in this book as it does alone, where the
    one-deal book's portfolio row IS that deal's, bit for bit.

    Killing mutation: a deal's own reserve left unwritten.
    """
    def reserves(rows, name):
        frame = _run(_legs(rows), name)['Results']['mtm']
        return dict(zip(frame['Reference'], frame['Skew_Reserve']))

    book, alone = reserves(LEGS, 'four_deal'), reserves(LEGS[:1], 'one_deal')
    per = [book[reference] for reference, _ in LEGS]
    assert all(x > 0.0 for x in per), per
    assert abs(book['root']) <= sum(abs(x) for x in per), (book['root'], per)
    assert abs(book['root']) < 0.5 * sum(abs(x) for x in per), (book['root'], per)
    assert alone['root'].hex() == alone['AC1'].hex(), alone
    assert book['AC1'].hex() == alone['AC1'].hex(), (book['AC1'], alone['AC1'])


#: The bound on the four-leg book's peak with its line written over its peak with the line blank.
RESERVE_PEAK_RATIO = 3.0


@pytest.mark.card
def test_the_per_deal_sweep_runs_only_on_a_written_line_and_holds_no_tape():
    """A deal's own reserve is one reverse sweep per deal against every leaf, run only where a
    factor wrote a reserve line: the four-leg book with its line blank runs no sweep, and with it
    written peaks on the device within `RESERVE_PEAK_RATIO` of the blank book.

    Readings at 8,192 paths, float64: blank and written 87 MiB each, the blank book 151 as a
    process's first run; with the sweep pruned to the two leaves the written book peaks at 1,246.

    Killing mutations: the sweep pruned to the two leaves each line names - the peak ratio; the
    reserve line read off a factor that declares one - the blank book reports a sweep.
    """
    blank, blank_peak = _peak(_legs(LEGS, line=False), 'blank_book')
    written, peak = _peak(_legs(LEGS), 'written_book')
    assert 'Deal_Reserve_Time' not in blank['Stats'], 'the blank line ran the per-deal sweep'
    assert 'Deal_Reserve_Time' in written['Stats'], 'the written line ran no per-deal sweep'
    assert peak < RESERVE_PEAK_RATIO * blank_peak, 'written {:.1f} MiB, blank {:.1f}'.format(
        peak, blank_peak)


def test_a_logvar2fj_autocall_is_valued_on_its_own_walk_in_any_book():
    """A pricer's walk draws its daily shocks off generators keyed by `Quasi_Seed` and the
    segment, and its inner rows off the canonical block, so AC1 under a live NIG factor marks the
    same alone, after a sold autocall struck at 95 and before it, to the bit, at -0.840795.

    Killing mutations: the walk's key drawn off the plain generator - AC1 reads -0.778858 alone and
    -0.797431 after the sold autocall; the pseudo-random draw restored below 16 outer paths -
    -0.863776 alone, -0.846961 after it.
    """
    other = _autocall(Reference='AC2', Buy_Sell='Sell', Strike_Price=95.0)

    def mark(*deals):
        return _mtm(_run(_job(_base(), [{'Instrument': {'.Deal': deal}} for deal in deals],
                              **_priced(factor=LIVE_NIG)), 'booked'))

    alone = mark(_autocall())
    assert alone == mark(other, _autocall()) == mark(_autocall(), other)


# ------------------------------------------------------------------------------------------
# THE CALIBRATION HALF - one `Config.bootstrap` per gate, at `Paths` 2048 on the world's own
# five-expiry ladder. A fit IS run; what is asserted is what a ruling fixed, never theta*.
# ------------------------------------------------------------------------------------------
def _ladder(flat=False, rungs=None, atm=False, **declared):
    """The world's ladder with its instrument varied, optionally re-quoted FLAT, optionally cut
    to its first `rungs` expiries - a fit costs one inner pillar pass per ATM expiry per iterate
    over a walk as long as the last one, so a gate that is about a BRANCH takes the short ladder -
    and optionally cut to the ATM rung of each expiry, the middle of its three strikes, which is
    the ladder that quotes NO WINGS."""
    block = copy.deepcopy(_W['Market Prices'][BLOCK])
    quotes = block['instrument']['European_Options']
    if rungs:
        keep = sorted({row['Expiry_Date']['.Timestamp'] for row in quotes})[:rungs]
        quotes = [row for row in quotes if row['Expiry_Date']['.Timestamp'] in keep]
    if atm:
        by_expiry = {}
        for row in quotes:
            by_expiry.setdefault(row['Expiry_Date']['.Timestamp'], []).append(row)
        quotes = [sorted(rung, key=lambda row: row['Strike'])[len(rung) // 2]
                  for _, rung in sorted(by_expiry.items())]
    block['instrument']['European_Options'] = quotes
    if flat:
        for row in quotes:
            row['Quoted_Market_Value'] = XI ** 0.5
    block['instrument'].update(declared)
    return {'Market Prices': {BLOCK: block}}


def _fit(sections, name='fit'):
    """`(written factor, the INFO report)` - the report is half of what a calibration gate reads:
    a number can be right while the fit decided something else."""
    buf, root = io.StringIO(), logging.getLogger()
    handler, level = logging.StreamHandler(buf), root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        cx = rf.Context()
        cx.load_json((_dumps(_job(_base(), (), **sections)), name + '.json'))
        cx.bootstrap()
    finally:
        root.removeHandler(handler)
        root.setLevel(level)
    return cx.current_cfg.params['Price Factors'].get(FACTOR), buf.getvalue()


def _refused(sections, name):
    """The refusal a document earns, however it is delivered: a fit that raises out of
    `bootstrap` answers its message, and a FAMILY that cannot be constructed at all is caught and
    logged by `Config.bootstrap`, which leaves the factor unwritten. Either way the name is said."""
    try:
        factor, report = _fit(sections, name)
    except ValueError as failure:
        return str(failure)
    assert factor is None, 'the document was fitted, not refused'
    return report


def _report_floats(report, marker, where=None):
    """Every float after `marker` on the last report line carrying `where or marker`."""
    line = [ln for ln in report.splitlines() if (where or marker) in ln][-1]
    return [float(x) for x in re.findall(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?',
                                         line.split(marker, 1)[1])]


@pytest.fixture(scope='module')
def fitted():
    """ONE fit of the world's skewed ladder, shared by every gate that reads a clean one: 2048
    paths, `Max_Iterations` 20, 87 s on an idle RTX 3090 and 213 s with three lanes on it."""
    return _fit(_ladder(), 'ladder')


# ------------------------------------------------------------------------------------------
# 3  THE CALIBRATION'S CONTRACT
# ------------------------------------------------------------------------------------------
def test_the_fit_reprices_its_atm_strip_fits_its_wings_and_writes_every_field(fitted):
    """The xi strip is re-bootstrapped at every outer iterate, so theta* reprices the ATM term
    structure EXACTLY and is judged on the smile alone: 1e-10 relative premium per pillar, this
    ladder's five reading 8.0e-15, 8.6e-15, 1.2e-12, 1.8e-11 and 4.0e-11 - the Newton solve's own
    tolerance, not a fit residual.

    The smile it is JUDGED on is 15 quotes carrying 30 vol points of skew per unit of
    log-moneyness, fitted to 0.789 vol points RMSE unweighted against a bound of 1.0 - the same
    document read at its own seed is 3.247. What it WRITES is the contract the pricer reads, every
    declared field present, and each prior row's column norm over ONE quote row's is reported per
    coordinate and per stage - three tables on this ladder, the residual pair, the leverage pair and
    the joint polish.

    Killing mutation: the fit held to one evaluation a stage - the wings read at the seed.
    """
    misses = _report_floats(fitted[1], 'ATM misses')
    assert len(misses) == 5, misses
    assert max(abs(x) for x in misses) <= 1e-10, misses
    rmse = _report_floats(fitted[1], 'RMSE', 'vol points unweighted')[0]
    assert rmse <= 1.0, rmse
    factor = fitted[0]
    for name in ('Kappa_L', 'Sigma_L', 'Rho_L', 'Kappa_S', 'Cap_A', 'C_Min',
                 'Residual_Law', 'On_Guard', 'Skew_Gradient', 'Stickiness_Band'):
        assert name in factor, name
    for name in ('Xi_Curve', 'Rho_S', 'Beta', 'Sigma_S', 'Alpha'):
        assert factor[name].array.shape[1] == 2, name
    assert factor['Xi_Curve'].array.shape[0] == 5, 'one xi segment per ATM expiry'
    assert (factor['Xi_Curve'].array[:, 1] > 0.0).all(), 'xi is a variance'
    assert len(str(factor['Skew_Gradient']).split(',')) == 2, factor['Skew_Gradient']
    assert float(factor['Stickiness_Band']) > 0.0
    lines = [ln for ln in fitted[1].splitlines() if 'identification,' in ln]
    assert len(lines) == 3, lines
    assert all('singular values' in ln and 'column norms' in ln for ln in lines)
    assert sum('multiple of ONE quote row' in ln for ln in fitted[1].splitlines()) == 3
    assert all(isinstance(x, float) for rows in _prior_ratios(fitted[1]).values()
               for x in rows.values()), 'a wing-quoting ladder reaches every coordinate it fits'


@pytest.fixture(scope='module')
def silent_fit():
    """The same world, quoting the ATM rung of each expiry and NO WINGS - five quotes for four
    shape coordinates, and the xi strip reprices all five whatever the shape does."""
    return _fit(_ladder(atm=True), 'silent')


def test_a_ladder_with_no_wings_reads_its_skew_as_silent(silent_fit):
    """A prior row on a coordinate the quotes do not reach has no multiple of a quote to be
    outvoted by, so it is reported as the WORD and not as one over rounding.

    Measured on this ladder: every shape column is the inner Newton's residual - `Rho_S` 3.69e-15,
    `Beta` 1.82e-15, `Sigma_S` 1.60e-16 and `Alpha` 4.24e-17 at the polish, against 1.19e-02,
    4.73e-03, 8.41e-03 and 2.88e-05 with the wings quoted - which is 1e-13 of what their own prior
    rows carry, far under the `Jacobian_Rcond` 1e-3 that cuts the same matrix in the table above.
    The ratios there read 1.8e+13x, 2.1e+13x, 8.2e+13x and 1.1e+13x before this gate.

    Killing mutation: a silent coordinate printed as a multiple.
    """
    factor, report = silent_fit
    rows = _prior_ratios(report)['6 joint polish']
    assert set(rows) == {'Rho_S[0y]', 'Beta[0y]', 'Sigma_S[0y]', 'Alpha[0y]'}, rows
    assert all(ratio is None for ratio in rows.values()), rows
    guard = str(factor['On_Guard'])
    assert guard.count('quotes silent') == len(rows), guard
    printed = [float(x) for x in re.findall(r'([\d.]+(?:e[-+]\d+)?)x\b', report)]
    assert not [x for x in printed if x > bootstrappers.LVFit.PRIOR_RATIO], printed


# ------------------------------------------------------------------------------------------
# 5  THE ON-GUARD FLAG
# ------------------------------------------------------------------------------------------
def test_a_fit_forced_onto_a_box_names_it_and_the_mark_reports_it():
    """A parameter a BOX stopped is not a fitted one, so `On_Guard` names the box on the factor and
    `BaseValuation` reports it in `Stats` under the same key.

    Forced with `Sigma_S_Bounds` 0.5,0.6 - a vol-of-vol window this ladder cannot fit inside - on
    the two-rung ladder at `Paths` 512 and `Max_Iterations` 3: enough to land ON the edge, not
    enough to be a calibration. The flat ladder writes the flag blank.

    Killing mutation: the mark not reporting the factor's guard.
    """
    factor, _ = _fit(_ladder(rungs=2, Sigma_S_Bounds='0.5,0.6', Paths=512, Max_Iterations=3,
                             Stationary_Spread='Floor'), 'guarded')
    flag = str(factor['On_Guard'])
    assert flag.startswith('ON GUARD:') and 'Sigma_S' in flag, flag

    out = _run(_job(_base(), [{'Instrument': {'.Deal': _autocall()}}],
                    **_priced(factor=factor)), 'guarded_mark')
    assert out['Stats']['On_Guard'][FACTOR] == flag, out['Stats'].get('On_Guard')


# ------------------------------------------------------------------------------------------
# 4  THE PRIORS' RULINGS AS REFUSALS
#
# Each row is a declaration this family no longer reads, or reads and cannot use, and the name it
# must refuse under. No fit runs: every one of these raises out of `LVFit.__init__` or the family's
# own construction, before a quote is priced.
# ------------------------------------------------------------------------------------------
def _class_table(equity):
    """One class prior per underlying this family fits - a missing class refuses on its own, which
    is not the refusal a row here is about."""
    return ';'.join(['EquityPrice:%s' % equity] +
                    ['%s:0.0' % name for name in ('FxRate', 'CommodityPrice', 'FuturesPrice')])


REFUSALS = [
    ({'Beta_Prior_Defaults': _class_table(-22)}, 'Residual_Skew_Share_Defaults'),
    ({'Beta_Prior_Sd': 10.0}, 'Residual_Skew_Share_Sd'),
    ({'Stickiness_Prior': 0.3}, 'RESERVE LINE'),
    ({'Vanilla_Guard': 'Yes'}, 'no longer declares'),
    ({'Forward_Smile_Source': 'Prior'}, 'WITHDRAWN'),
    ({'Residual_Skew_Share_Defaults': _class_table(-0.9)}, 'conditioning bound'),
    ({'Sigma_S_Reference': 0.0}, 'Sigma_S_Reference'),
    ({'Leverage_Prior': -0.7, 'Leverage_Prior_SE': 0.0}, 'Leverage_Prior_SE'),
]


@pytest.mark.parametrize('declared,names', REFUSALS)
def test_a_withdrawn_declaration_refuses_by_name(declared, names):
    """A retired or unusable field REFUSES, naming itself and what replaced it - never carried past
    `declared_defaults` and read as a default nobody wrote.

    The eight rows are lane P2's and lane L2's rulings: the two beta priors that moved onto the
    SHARE beta/alpha, the two halves of the withdrawn forward view, `Forward_Smile_Source: Prior`
    itself, a skew share outside the conditioning bound the factor asserts at load, a
    `Sigma_S_Reference` that cannot scale the product row, and a standard error that divides a
    prior row by nothing.

    Killing mutation: each refusal softened to reading the declaration as a default.
    """
    assert names in _refused(_ladder(**declared), 'refuse')


def test_a_warm_start_off_a_retired_factor_refuses_by_name():
    """A written factor is a WARM START, read key by key off the names this model declares, so one
    written before a retirement has to refuse exactly as a declaration does, naming the retired key
    and what replaced it.

    Here the curve carries its Poisson-era spelling, `L_Curve` where the model now declares
    `Xi_Curve`. The refusal is the factor's own and runs on `previous` BEFORE the seed indexes it:
    read first, the same factor dies on a `KeyError` for the name it does not carry, which says
    neither which key is retired nor what replaced it.

    Killing mutation: the retired keys unread on a warm start.
    """
    previous = {name: value for name, value in dict(GBM_LIMIT, **LIVE_NIG).items()
                if name != 'Xi_Curve'}
    message = _refused(dict(_ladder(rungs=2), **{'Price Factors': {FACTOR: dict(
        previous, L_Curve=_curve([[0.0, -3.0]]))}}), 'retired_warm')
    assert FACTOR in message and 'L_Curve' in message, message[:400]
    assert 'Xi_Curve, the EXPECTED FORWARD VARIANCE' in message, message[:400]


def test_two_class_tables_disagreeing_in_sign_refuse():
    """`Leverage_Product_Defaults` is the row and `Leverage_Prior_Defaults` signs the seed, so a
    class whose two disagree would seed a fit AGAINST its own prior. Refused at construction, in
    the `Bootstrapper Configuration` block that declares them, before a quote is read.

    Killing mutation: the two tables' signs left uncompared.
    """
    assert 'disagree in SIGN' in _refused(
        dict(_ladder(), **{'Bootstrapper Configuration': {'LogVar2FJModelParameters': {
            'Prices': 'LogVar2FJModel', 'Leverage_Prior_Defaults': _class_table(-0.7),
            'Leverage_Product_Defaults': _class_table(1.9)}}}), 'sign')


# ------------------------------------------------------------------------------------------
# 2  THE NIG LIMIT, and 4's Refuse/Floor pair - one flat ladder fitted both ways
# ------------------------------------------------------------------------------------------
#: The flat ladder is small on purpose - the ATM pillar is solved EXACTLY at every iterate, so what
#: gate 2 reads does not depend on the outer search. `Log_Vol_Sd_Band` is DECLARED narrow because
#: this fit's stationary sd is 0.508 and the shipped 0.4-0.9 band would not bite: what the guard
#: gate is about is the Refuse/Floor branch, not where two iterations happen to land.
FLAT = dict(rungs=2, Paths=1024, Max_Iterations=2, Log_Vol_Sd_Band='0.70,0.90')


@pytest.fixture(scope='module')
def flat_fit():
    """The world's ladder re-quoted FLAT at 20%, fitted under `Stationary_Spread: Floor`."""
    return _fit(_ladder(flat=True, Stationary_Spread='Floor', **FLAT), 'flat')


def test_a_flat_surface_is_reproduced_floored_and_written_off_guard(flat_fit):
    """The NIG limit: a residual on a flat 20% ladder has to give the ATM back. The ATM pillar is
    solved in PREMIUM, so its miss converts at the quote's own `P/vega`, which for an at-the-forward
    option IS sigma: this ladder's rungs come back at 1e-15 to 1e-11 relative, 1e-12 vol points,
    held at 1e-5 because `Atm_Miss_Max` (1e-4 RELATIVE, 2e-5 vol points) refuses the fit above it.

    A stationary log-vol sd outside the band VIX options imply is a surface wanting vol dynamics
    that market does not price, and `Floor` TAKES the fit and names the bucket in the report. A
    fit no box is holding writes a blank `On_Guard`, so nothing priced off it inherits a warning it
    did not earn - the flat ladder wants no leverage.

    Killing mutation: `Floor` taking the fit without saying so.
    """
    misses = _report_floats(flat_fit[1], 'ATM misses')
    assert len(misses) == FLAT['rungs'], misses
    assert max(abs(x) for x in misses) * XI ** 0.5 <= 1e-5, misses
    assert 'FLOORED' in flat_fit[1] and 'stationary log-vol sd' in flat_fit[1]
    assert str(flat_fit[0]['On_Guard']) == '', flat_fit[0]['On_Guard']


def test_the_stationary_guard_refuses_the_same_surface_by_name():
    """The same document at `Stationary_Spread: Refuse` - the declared default - refuses instead,
    naming the bucket, its sd and the pair that produced it. Nothing is scaled either way: the
    guard is a READING of theta*.

    Killing mutation: `Refuse` taking the fit as `Floor` does."""
    message = _refused(_ladder(flat=True, Stationary_Spread='Refuse', **FLAT), 'flat_refuse')
    assert 'stationary log-vol sd' in message, message[:400]
    assert 'Set Stationary_Spread to Floor' in message, message[:400]


#: What a stage's line says when the evaluation budget, not a rule, ended it
STAGE_CAP = 'CAPPED at Max_Iterations'
#: A stage's line as `(stage, evaluations, the rule that ended it)`
STAGE_LINE = r'  stage (.+?): \d+ rows, (\d+) evaluations, residual \S+, ([^,]+), '


def _stage_rules(sections, name):
    """`(written factor, [(stage, evaluations, rule)])` off one fit of the flat ladder."""
    factor, report = _fit(_ladder(flat=True, Stationary_Spread='Floor', **sections), name)
    return factor, re.findall(STAGE_LINE, report)


def test_each_stage_names_the_rule_that_ended_it(flat_fit):
    """A stage's log line names the rule that ended it in the block's own words, each held here by
    its own cause on the flat two-rung ladder: `Tolerance` 0.1 alone stops every stage on
    Tolerance, `Step_Tolerance` 0.1 alone every stage on Step_Tolerance, both at once and the
    polish meets the two on one evaluation and names both, and `Max_Iterations` 2 caps all three
    at two evaluations. At `Max_Iterations` 26 stage 2 meets Tolerance on its 26th evaluation
    and says so, and stage 3 stops on scipy's own gradient test.

    `Quote_Sensitivity` refuses a fit whose last stage the budget stopped, its theta* being no
    stationary point, and only that: capped at 2 it is refused naming the polish, and at 22, where
    the polish meets Tolerance on its 22nd evaluation - an evaluation count would read the cap -
    the factor is written.

    Killing mutations: the gradient test's and Tolerance's labels swapped - every stage of the
    `Tolerance` 0.1 fit reads a flat gradient; both tolerances read as Tolerance alone.
    """
    for field, rule in (('Tolerance', 'stopped on Tolerance'),
                        ('Step_Tolerance', 'stopped on Step_Tolerance')):
        loose = _stage_rules(dict(FLAT, Max_Iterations=30, **{field: 0.1}), field)[1]
        assert len(loose) == 3 and {named for *_, named in loose} == {rule}, loose
    both = _stage_rules(dict(FLAT, Max_Iterations=30, Tolerance=0.1, Step_Tolerance=0.1),
                        'both')[1]
    assert both[-1] == ('6 joint polish', '2', 'stopped on Tolerance and Step_Tolerance'), both
    capped = [line[1:] for line in re.findall(STAGE_LINE, flat_fit[1])]
    assert capped == [(str(FLAT['Max_Iterations']), STAGE_CAP)] * 3, flat_fit[1]
    edge = _stage_rules(dict(FLAT, Max_Iterations=26), 'edge')[1]
    assert edge[:2] == [('2 (alpha, beta)', '26', 'stopped on Tolerance'),
                        ('3 (rho_s, sigma_s)', '8', 'stopped at a flat gradient')], edge
    refused = _refused(_ladder(flat=True, Stationary_Spread='Floor', Quote_Sensitivity='Yes',
                               **FLAT), 'capped_quotes')
    assert 'stage 6 joint polish stopped CAPPED at Max_Iterations=2' in refused, refused[:400]
    factor, last = _stage_rules(dict(FLAT, Max_Iterations=22, Quote_Sensitivity='Yes'),
                                'edge_quotes')
    assert factor is not None and last[-1] == ('6 joint polish', '22', 'stopped on Tolerance'), last


# ------------------------------------------------------------------------------------------
# 6  `Model_Priors: Off` IS THE VANILLA-ONLY OBJECTIVE
# ------------------------------------------------------------------------------------------
PRIORS_OFF = dict(rungs=2, Model_Priors='Off', Paths=2048, Max_Iterations=2,
                  Stationary_Spread='Floor')


def _floats_of(factor):
    """Every float a written factor holds, keyed by its own path - the scalars and each curve's
    knots and values, in hex, which is the only comparison that catches a one-ulp move."""
    out = {}
    for name, value in sorted(factor.items()):
        array = getattr(value, 'array', None)
        if array is not None:
            out.update({'%s[%d][%d]' % (name, i, j): float(x).hex()
                        for i, row in enumerate(array.tolist())
                        for j, x in enumerate(row)})
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value).hex()
    return out


def test_a_priors_off_fit_is_bit_identical_to_its_banked_reading():
    """`Model_Priors: Off` is the objective and the box the vanilla-only fit had - no leverage row,
    no shape floor, no class prior - and it is the switch every LogVar2FJ landing carries its
    bit-identity gate under.

    The banked reading is `tests/fixtures/logvar2fj_priors_off.json`: 20 floats of the written
    factor at `Paths` 2048 under `Pseudo`, hex for hex. A landing that moves this without moving
    the switch has changed the vanilla objective, whatever else it says it changed.

    BANKED ON AN RTX 3090, and the CPU reads the same twenty floats.

    Killing mutation: the stages' declared `Step_Tolerance` default moved off 1e-12.
    """
    factor, _ = _fit(_ladder(**PRIORS_OFF), 'priors_off')
    with open(PRIORS_OFF_FILE) as handle:
        banked = json.load(handle)
    read = _floats_of(factor)
    assert read == banked, {k: (v, banked.get(k)) for k, v in read.items()
                            if banked.get(k) != v}


def test_a_null_cap_fits_as_omitted_and_writes_the_corner():
    """`Cap_A` null is what omitting it means: the priors-off block stating it null writes the
    banked reading of the same block omitting it, hex for hex, its `Cap_A` among the 20 floats -
    the corner `LVFit.cap_level` reads off the fitted law, never null.

    Killing mutation: `cap_level` returning None for a null `Cap_A` again, the factor written
    unbounded."""
    factor, _ = _fit(_ladder(Cap_A=None, **PRIORS_OFF), 'cap_null')
    with open(PRIORS_OFF_FILE) as handle:
        assert _floats_of(factor) == json.load(handle), factor.get('Cap_A')


#: the priors-off ladder walking its vanillas on Sobol draws, so the fixed paths are quasi-random
SOBOL_WALK = dict(PRIORS_OFF, Paths=1024, Sampling='Sobol', Vanilla_Pricer='Walk')


def test_a_fit_walking_sobol_draws_is_scrambled_by_its_quasi_seed_alone():
    """Under `Sampling: Sobol` the fixed paths are quasi-random draws scrambled by the block's
    `Quasi_Seed` and by nothing else, `Random_Seed` seeding the pseudo-random stream alone: on the
    two-rung ladder walking its vanillas, stating the convention or `Random_Seed` 2 writes the
    factor omitting both writes, hex for hex, and `Quasi_Seed` 7 moves 7 of its 20
    floats, `Rho_S` from -0.765 to -0.666 and `Alpha` from 96.1 to 143.0.

    Killing mutations: the scramble read off `Random_Seed`, `Random_Seed` 2 moving `Alpha` from 260.8
    to 48.3; the scramble read off a constant, `Quasi_Seed` 7 moving nothing.
    """
    omitted = _floats_of(_fit(_ladder(**SOBOL_WALK), 'sobol')[0])
    for stated in ({'Quasi_Seed': schema.QUASI_SEED}, {'Random_Seed': 2}):
        assert _floats_of(_fit(_ladder(**SOBOL_WALK, **stated), 'sobol')[0]) == omitted, stated
    moved = _floats_of(_fit(_ladder(Quasi_Seed=7, **SOBOL_WALK), 'sobol')[0])
    assert sorted(key for key in moved if moved[key] != omitted[key]) == [
        'Alpha[0][1]', 'Beta[0][1]', 'Cap_A', 'Rho_S[0][1]', 'Sigma_S[0][1]', 'Xi_Curve[0][1]',
        'Xi_Curve[1][1]'], moved


# ------------------------------------------------------------------------------------------
# 1 (CVA) and 9  THE CREDIT GATES
# ------------------------------------------------------------------------------------------
#: the base date, then out past the deal
GRID = '0d 3m(3m) 2y'
OUTER_GBM = {'EquityPrice': 'GBMAssetPriceTSModelImplied', 'FxRate': 'GBMAssetPriceModel'}
OUTER_LV = {'EquityPrice': 'LogVar2FJImpliedSpotModel', 'FxRate': 'GBMAssetPriceModel'}
#: both names on the walking outer, so all FOUR of each name's sub-factor rows have a counterpart
OUTER_PAIR = dict(OUTER_LV, FxRate='LogVar2FJImpliedSpotModel')


def _credit(paths=4096, scenarios='No'):
    return {'Object': 'CreditMonteCarlo', 'Base_Date': {'.Timestamp': BASE}, 'Currency': 'USD',
            'Time_grid': GRID, 'Batch_Size': paths, 'Simulation_Batches': 1, 'Random_Seed': 1,
            'MCMC_Simulations': 1, 'Deflation_Interest_Rate': 'USD', 'Calc_Scenarios': scenarios,
            'Credit_Valuation_Adjustment': {
                'Calculate': 'Yes', 'Counterparty': 'CPTY', 'Deflate_Stochastically': 'No',
                'Stochastic_Hazard_Rates': 'No', 'Gradient': 'No', 'Hessian': 'No'}}


def _netted(deal):
    """The autocall under an uncollateralised netting set: a bare deal reports only its OWN reval
    dates, while a set reports every mtm date it spans, which is what gives the profile its rows."""
    return [{'Instrument': {'.Deal': {
        'Object': 'NettingCollateralSet', 'Reference': 'NS1', 'Netted': 'True',
        'Collateralized': 'False'}},
        'Children': [{'Instrument': {'.Deal': deal}}]}]


def _outer(models, spot_model='LogVar2FJ', factor=None, **extra):
    """A CREDIT document's sections: the scenario generator each factor type is simulated by, the
    implied GBM factor that generator reads, and the priced deal's own switch and factor."""
    sections = _priced(spot_model, factor, **extra)
    sections['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': models, 'modelfilters': {}}}
    sections['Price Factors']['GBMAssetPriceTSModelParameters.INDEX_A'] = {
        'Quanto_FX_Volatility': None, 'Quanto_FX_Correlation': 0.0,
        'Vol': _curve([[0.0027397, XI ** 0.5], [5.0, XI ** 0.5]])}
    return sections


def test_the_gbm_limit_holds_through_the_cva():
    """The limit again, on the CVA rather than the mark: the SAME scenario walk under the GBM
    term-structure outer, the pricer switched from GBM to the LogVar2FJ kit at its own limit.

    HOLDS one float32 ulp on `cva`, which is what the exposure is accumulated in. The book runs on
    this configuration - the GBM outer with the LogVar2FJ pricer - so the gate is on the pair the
    book uses and not on a research one.

    ITS RESOLUTION, measured on the CPU: `cva` 0.0012618 and its float32 ulp 1.2e-10, which catches
    a residual-clock error of 1e-4 relative at 650 ulps and one of 1e-6 at five - where the mark
    half above catches 1e-6 at 1.6e-6 relative. A harder CVA gate wants the exposure profile row by
    row.

    Killing mutation: the walk's idiosyncratic variance share a percent high - 0.0012543 against
    0.0012618.
    """
    both = [float(_run(_job(_credit(), _netted(_autocall()), **_outer(OUTER_GBM, spot_model)),
                       'cva_' + spot_model)['Results']['cva'])
            for spot_model in ('LogVar2FJ', 'None')]
    assert abs(both[0]) > 1e-6, ('the CVA is zero, so the gate compares nothing', both)
    assert abs(both[0] - both[1]) <= np.spacing(np.float32(both[1])), both


def _pair_reading(models, sections=None):
    """The mean over paths of each path's realised log-return correlation of the two simulated
    names, and the error of that mean.

    The paths are independent, so the sd of the per-path correlations over the root of their
    number is that mean's own error. Consecutive returns on one path share a log-variance state, so
    an iid error on `paths x intervals` would read far too small, and a correlation pooled over
    every path's returns is led by the high-variance paths, noisier than any per-path error says.
    """
    out = _run(_job(_credit(scenarios='All'), _netted(_autocall()),
                    **_outer(models, factor=LIVE_NIG, **(sections or {}))), 'corr')
    a, b = (np.diff(np.log(out['Results']['scenarios'][key].values), axis=1)
            for key in ('EquityPrice.INDEX_A', 'FxRate.EUR'))
    each = np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
    return float(each.mean()), float(each.std(ddof=1) / np.sqrt(len(each)))


def test_a_logvar2fj_equity_realises_the_rows_its_four_sub_factors_declare():
    """A LogVar2FJ name takes FOUR framework normals a step and answers four rows under the
    innovation's own key, so nothing in a step is private and a declared correlation is realised
    rather than diluted.

    The world declares the pair FOUR times under `LognormalDiffusionProcess` - the return row and
    the `.S`, `.L` and `.G` sub-factors, each +0.30 - and once more at -0.90 under
    `LogVar2FJSpotProcess`, which nothing answers. The realised correlation is POSITIVE either
    way, so the row that was read is the innovation's and the invented key is inert; the reading a
    document keyed on it gets is a silent zero.

    TWO ARMS, differing in the sibling's process alone. With the sibling on GBM only the RETURN row
    has a counterpart and the other three are inert: the return also carries the leverage and the
    mixer's own spread, so 0.30 realises **0.1380** here - 46% of it, because a row with no
    counterpart is not a row. With the sibling walking too all four rows are live and 0.30 realises
    **0.2223**, 74%, the two arms 10.7 path-level standard errors apart. Each is the mean over 48
    seeds of the per-path reading, whose seed-to-seed sd is 1.16 and 1.17 times the error one run
    states.

    The same experiment at a declared 0.60 over a two-year DAILY grid reads 0.0282 one row, 0.4833
    four rows, 0.7323 at variance rows 0.80 and a mixer row of 1.0, each within 0.003 of a truth
    simulated outside the engine on the same clock. This world's shares are higher than those daily
    ones because its intervals are a quarter, over which the days' mixers convolve.

    Killing mutation: the sub-factor rows' correlations dropped - the four-row arm reads 0.0718, its
    return rows alone.
    """
    four, se = _pair_reading(OUTER_PAIR, {'Price Factors': {
        'LogVar2FJModelParameters.EUR': dict(GBM_LIMIT, **LIVE_NIG)}})
    one, one_se = _pair_reading(OUTER_LV)
    assert one > 0.0 and four > 0.0, ('the invented key was read', one, four)
    assert abs(one - 0.1380) <= 3.0 * one_se, (one, one_se)
    assert abs(four - 0.2223) <= 3.0 * se, (four, se)
    assert four - one > 3.0 * np.hypot(se, one_se), (four, one, se, one_se)


#: each row a carried state is read at, `(row, the European's expiry three months on, seeds)`: four
#: weeks in, on `WORLD_FACTOR`'s first xi knot's own day, and a year in, where the slope of the EUR
#: curve moves a forward read off a held curve
TOWER_ROWS = {'4w': ('2024-07-26', '2024-10-28', 8), '1y': ('2025-06-28', '2025-09-29', 12)}


def _towered(strike, seed, tenor):
    """`(V_0, V_t)` over 16,384 antithetic outer paths of a European on INDEX_A struck at `strike`
    and expiring three months after the row `tenor` in, priced on the kit's walk in EUR under the
    LogVar2FJ outer on `WORLD_FACTOR`, the unmodelled curves rolled forward (`NoModel:
    RiskNeutral`): an Up-and-In every path crosses at its expiry is the kit's own vanilla."""
    row, expiry, _ = TOWER_ROWS[tenor]
    calc = dict(_credit(16384), Currency='EUR', Deflation_Interest_Rate='EUR',
                Time_grid='0d ' + tenor, Random_Seed=seed, Quasi_Seed=seed, MCMC_Simulations=2,
                Antithetic='Yes', NoModel='RiskNeutral',
                Credit_Valuation_Adjustment={'Calculate': 'No'})
    deal = _barrier(Reference='EU', Strike_Price=strike, Units=1.0,
                    Expiry_Date={'.Timestamp': expiry}, Barrier_Price=1e-6,
                    Barrier_Dates=[{'.Timestamp': expiry}])
    frame = _run(_job(calc, _netted(deal), **_outer(
        OUTER_LV, factor=WORLD_FACTOR, deal='EquityBarrierOption')), 'tower')['Results']['mtm']
    return frame.iloc[0].values, frame.loc[[d for d in frame.index if str(d)[:10] == row][0]].values


def test_a_row_started_from_the_carried_state_prices_the_outer_s_own_law():
    """The tower identity on a row the kit starts from the outer path's carried `(ell, s)`: the
    row's conditional law is the outer's own, so `E_0[D(0, t) V_t] = V_0` for a 3m European four
    weeks in, on `WORLD_FACTOR`'s first xi knot's own day, and a year in. The walk counts its rows
    in the parameter factor's years of 365 days, the knots', so on the knot's day it reads the
    bucket that knot starts, as the row priced from its state does. It holds in a run whose
    unmodelled curves roll forward: under the default `NoModel: Constant` a static curve is held in
    tenor, so on the world's sloped EUR curve the row's forward is short by
    `(f(t, T) - z(T - t))(T - t)`, which the at-the-money call reads and the strike-1e-4 call it is
    normalised by cannot.

    Read per seed as the ATM call's `E[V_t] / V_0` over a strike-1e-4 call's on the same antithetic
    paths, in which the discount and the outer's own martingale error cancel. Its error is the
    spread of the seeds' readings, which also covers the inner pricer's error common to every outer
    path (its uniforms are the canonical inner block, broadcast over the paths) that an error over
    the paths cannot see. HOLDS within 3 standard errors at each row, over 8 seeds of 16,384 paths
    four weeks in and 12 a year in.

    The row's level starts its Jensen term from the spread that state already holds, each factor's
    own at the node (`lv_spread`). Measured from zero at the row instead, the level forgets what
    remains of it, `E[h] = xi exp(D)` with `D < 0` at the fit's speeds.

    Killing mutations: the walk's rows counted in years of 365.25 days (the 4w row); the spread
    started from zero under a carried state; `NoModel` left at `Constant` (the 1y row).
    """
    readings = {}
    for tenor, (_, _, seeds) in TOWER_ROWS.items():
        towers = []
        for seed in range(1, seeds + 1):
            (atm0, atm), (fwd0, fwd) = _towered(100.0, seed, tenor), _towered(1e-4, seed, tenor)
            assert len(atm) == 16384 and atm.mean() > 1.0, (tenor, seed, len(atm), atm.mean())
            towers.append((atm.mean() / atm0.mean()) / (fwd.mean() / fwd0.mean()) - 1.0)
        readings[tenor] = np.mean(towers), np.std(towers, ddof=1) / np.sqrt(seeds)
    assert all(abs(tower) <= 3.0 * se for tower, se in readings.values()), readings


#: INDEX_A in dollars on the hedge fixture's own curve, beside its world
HEDGE_INDEX = {
    'EquityPrice.INDEX_A': {'Spot': 100.0, 'Currency': 'USD', 'Interest_Rate': 'USD-SOFR'},
    'EquityPriceVol.INDEX_A.USD': _W['Price Factors']['EquityPriceVol.INDEX_A.EUR'],
    # no dividend forward for two and a half weeks, then a steep one: a carry rolled forward from
    # a fork's own day 0 reads none of it
    'DividendRate.INDEX_A': {'Currency': 'USD', 'Curve': _curve(
        [[0.0027397, 0.0], [17.5 / 365.0, 0.0], [0.25, 0.2], [5.0, 0.2]])}}
#: xi flat three weeks, then up 8% a week, each step on one of the weekly grid's days: a week's fork
#: from its own day 0 reads none of the steps, and a fork starting or landing on a knot's day reads
#: the bucket that knot starts in its walk as in the row priced from its state
STEPPED_XI = _curve([[0.0, 0.04]] + [[(21 + 7 * k) / 365.0, 0.04 * 1.08 ** (k + 1)]
                                     for k in range(12)])
#: the fork days pooled into each reading, a fortnight in and two months in
HEDGE_WINDOWS = {'early': (0, 14), 'late': (56, 70)}


def _forked(caplog, seed, strike):
    """`{(day, landing day): (sum L_t, sum L_t1)}` over the outer paths of every fork a solve takes
    on a weekly grid, off its `FORK` debug lines: the hedge fixture with INDEX_A on the LogVar2FJ
    outer on `WORLD_FACTOR` over `STEPPED_XI`, the only liability a bought European on it expiring
    three months in (an Up-and-In every path crosses at expiry, the kit's vanilla) struck at
    `strike`, the unmodelled curves rolled forward, 32 antithetic outer paths of 32 draws a batch,
    the kit on 8 sims a path, the factor and the deal stepping 365 a year."""
    import test_action_space_and_artifact as solve
    cfg = solve._cfg(seed=seed, batch=64, inner=32)
    calc = cfg['Calc']['Calculation']
    calc.update(Time_Grid='0d 1w(1w)', NoModel='RiskNeutral', MCMC_Simulations=8, Quasi_Seed=seed,
                Antithetic='Yes')
    hp = calc['Hedging_Problem']
    hp['Randomize_Initial_State'] = 'No'
    hp['Solver'].update(T_Min=0, DiffV2_Fit_Iters=1, Training_Action_Grid_Levels_Per_Axis=3)
    # a European states no leg volume for the scale's formula to read
    hp['Objective']['Utility_Scale_Explicit'] = 1.0
    expiry = {'.Timestamp': '2026-07-10'}
    deal = _barrier(Currency='USD', Payoff_Currency='USD', Discount_Rate='USD-SOFR',
                    Equity_Volatility='INDEX_A.USD', Strike_Price=strike, Units=1.0,
                    Expiry_Date=expiry, Barrier_Price=1e-6, Barrier_Dates=[expiry])
    hp['Liabilities'] = {deal.pop('Object'): {deal.pop('Reference'): deal}}
    market = cfg['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors'].update(HEDGE_INDEX)
    market['Price Factors'][FACTOR] = dict(GBM_LIMIT, **dict(WORLD_FACTOR, Xi_Curve=STEPPED_XI),
                                           Steps_Per_Year=365.0)
    market['Valuation Configuration'] = dict(market.get('Valuation Configuration', {}),
                                             EquityBarrierOption={'SpotModel': 'LogVar2FJ',
                                                                  'Steps_Per_Year': 365.0})
    market['Model Configuration'] = {'.ModelParams': {'modelfilters': {}, 'modeldefaults': {
        'EquityPrice': 'LogVar2FJImpliedSpotModel', 'InterestRate': '', 'FxRate': ''}}}
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        cx = rf.Context()
        cx.load_json((_dumps(cfg), 'hedge_tower.json'))
        cx.run_job()
    sums = {}
    for record in caplog.records:
        if record.getMessage().startswith('FORK '):
            fork = ast.literal_eval(record.getMessage().split(' ', 2)[2])
            key = (fork['days'][0], fork['days'][-1])
            sums[key] = sums.get(key, 0.0) + np.array([np.sum(fork['L_t']), np.sum(fork['L_t1'])])
    return sums


def test_a_hedge_fork_prices_the_outer_s_own_law(caplog):
    """The tower identity inside a hedge fork of the LogVar2FJ outer: each outer path's fork at t
    walks the outer's own conditional law to its landing h a week on, from the path's `(ell, s)`,
    its curves read on the base calendar and its level continued from the spread the outer holds
    at t, and the kit prices the landing from the inner path's own state there, so
    `E[D(t, h) V_h | F_t] = V_t`.

    Read per fork as the at-the-money European's `sum L_h / sum L_t` over the outer paths, over the
    deep-in-the-money one's (strike 1e-4, the forward) on the same paths, in which the discount and
    the outer's own martingale error cancel; per seed the mean over the forks of a window, a
    fortnight in and two months in; and its error the spread of the eight seeds' readings, which
    also covers the kit's error common to the paths. The world's xi steps up 8% a week on the
    grid's own days from three weeks in, and its dividend forward from two and a half, so a fork's
    window reads what its own day 0 does not, and a fork starting or landing on a knot's day reads
    the bucket that knot starts in its walk, whose origin and rows count the parameter factor's
    years of 365 days, as in the row priced from its state. The world steps 365 a year, so each
    reader's steps, the walk's and the kit's, end on the knots. HOLDS within 3 standard errors in
    both windows.

    Killing mutations: the fork's walk building its level from rest at its own day; its curves
    read from its own day 0; its origin counted in years of 365.25 days, its rows in 365; its
    carry's static curve rolled forward from its own day; a fork's row priced from the state at
    the fork's node.
    """
    towers = {}
    for seed in range(1, 9):
        atm, fwd = (_forked(caplog, seed, strike) for strike in (100.0, 1e-4))
        assert atm.keys() == fwd.keys() and len(atm) >= 10, sorted(atm)
        for when, (first, last) in HEDGE_WINDOWS.items():
            towers.setdefault(when, []).append(np.mean([
                (atm[k][1] / atm[k][0]) / (fwd[k][1] / fwd[k][0]) - 1.0
                for k in atm if first <= k[0] <= last]))
    readings = {when: (np.mean(x), np.std(x, ddof=1) / np.sqrt(len(x)))
                for when, x in towers.items()}
    assert all(abs(m) <= 3.0 * se for m, se in readings.values()), readings


def test_a_hedge_fork_of_a_logvar2fj_fx_rate_runs():
    """The hedge fixture's training document in ZAR, the rand on the LogVar2FJ outer on
    `WORLD_FACTOR` and neither of its curves simulated: each fork republishes its walk's state and
    reads the outer's node series its seed carries as they stand, and the sweep reads a finite
    `V_0`.

    Killing mutation: the fork republishing the node series its seed carries as if a path, which a
    series of no batch axis refuses.
    """
    import test_action_space_and_artifact as solve
    cfg = solve._cfg(seed=7, batch=8, inner=4)
    cfg['Calc']['Calculation']['Currency'] = 'ZAR'
    cfg['Calc']['Calculation']['Hedging_Problem']['Randomize_Initial_State'] = 'No'
    market = cfg['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Model Configuration'] = {'.ModelParams': {'modelfilters': {}, 'modeldefaults': {
        'FxRate': 'LogVar2FJImpliedSpotModel', 'InterestRate': ''}}}
    market['Price Factors']['LogVar2FJModelParameters.ZAR'] = dict(GBM_LIMIT, **WORLD_FACTOR)
    assert np.isfinite(solve._v0(solve._run(cfg)))


def _carried_cva(gradient, deal=None, calc=None, **factor):
    """The `Results` of a credit Monte Carlo of `deal`, by default a bought 2y at-the-money European
    on INDEX_A (the kit's vanilla), under the LogVar2FJ outer on `WORLD_FACTOR` with `factor` over
    it: 64 outer paths of 128 inner, float64, the inner pricer replayed in the backward pass, and
    `calc` over the calculation."""
    calc = dict(_credit(64), MCMC_Simulations=128, Quasi_Seed=1234, Recompute_Inner_MC='Yes',
                **(calc or {}))
    calc['Credit_Valuation_Adjustment'] = dict(calc['Credit_Valuation_Adjustment'], Gradient=gradient)
    expiry = {'.Timestamp': FIXINGS[-1]}
    deal = deal or _barrier(Reference='EU', Expiry_Date=expiry, Barrier_Price=1e-6,
                            Barrier_Dates=[expiry])
    sections = _outer(OUTER_LV, factor=dict(WORLD_FACTOR, **factor), deal=deal['Object'])
    cx = rf.Context()
    cx.load_json((_dumps(_job(calc, _netted(deal), **sections)), 'carried_cva.json'))
    return cx.run_job(prec=torch.float64)[1]['Results']


def _cva_leaf(results, name):
    """The CVA's AAD in one factor parameter, summed over its leaves."""
    grad = results['grad_cva']['Gradient']
    return float(sum(grad.loc[i] for i in grad.index if str(i[0]) == name))


def test_the_cva_gradient_reaches_the_outer_walk_through_the_carried_state():
    """A pricer row started from the outer path's carried `(ell, s)` moves with every leaf the
    outer walk reads, so the CVA's derivative runs through that state into the walk. The document
    decides nothing on any print - the exposure is the European itself - so the AAD of the CVA in
    `Sigma_L` is the limit of its common-random-numbers central difference. HOLDS 1e-4 relative at
    a rung of 0.3% of the leaf: -0.6155797 against -0.6155791, 9.9e-7, in 7 s on the CPU.

    Killing mutations: the kit reading the carried series off `shared`, which the replay
    differentiates as a constant (-0.4403760, 28% off); the outer publishing its state detached
    (-0.3496475, 43% off).
    """
    aad = _cva_leaf(_carried_cva('Yes', Sigma_L=1.0), FACTOR + '.Sigma_L')
    up, down = (float(_carried_cva('No', Sigma_L=1.0 + h)['cva']) for h in (3e-3, -3e-3))
    crn = (up - down) / 6e-3
    assert abs(aad - crn) <= 1e-4 * abs(crn), (aad, crn, up, down)


def test_the_cva_gradient_of_an_autocall_is_its_frozen_decision_bump_off_the_correction():
    """AC1 decides on every print, so its CVA's derivative in `Sigma_S` is the derivative with its
    decisions frozen plus their flux across the trigger, the term the boundary correction
    estimates. Suppressed (`Boundary_AAD_Bandwidth` 1e-12, its kernel underflowing on every gap)
    the AAD is the frozen-decision derivative alone, through the carried state, the trigger's
    survival and the put into the outer walk, and the limit of a central common-random-numbers
    difference whose window holds no decision and no exposure kink. HOLDS 1e-5 relative at a rung
    of 0.001% of the leaf on `Random_Seed` 4: +1.98510277e-04, the bump 1.1e-10 off it, 0.003%
    3.2e-10 and 0.03% 3.5e-8, the O(h^2) of a clean window; nine seeds read 5e-11 to 1.1e-8 at
    this rung. In 7 s on the CPU.

    The rung is that narrow so another stream, a card's, is clean too: at 64 outer paths a
    decision or an exposure kink falls inside it, or the derivative is small enough for the rung's
    own O(h^2) to reach 1e-5 of it, on about one stream in two thousand.

    Killing mutations: the outer publishing its carried state detached, or the pricer reading it
    detached - the AAD reads +4.866e-05, 75% short; the trigger's survival detached - +2.127e-05,
    a term the European above does not carry and passes without.
    """
    rung, sigma = 1e-5, WORLD_FACTOR['Sigma_S']['.Curve']['data'][0][1]
    calc = {'Random_Seed': 4, 'Boundary_AAD_Bandwidth': 1e-12}
    aad = _cva_leaf(_carried_cva('Yes', _autocall(), calc), FACTOR + '.Sigma_S')
    up, down = (float(_carried_cva('No', _autocall(), calc, Sigma_S=_curve(
        [[0.0, sigma * (1.0 + h)]]))['cva']) for h in (rung, -rung))
    crn = (up - down) / (2.0 * rung * sigma)
    assert abs(aad - crn) <= 1e-5 * abs(crn), (aad, crn, up, down)


# ------------------------------------------------------------------------------------------
# 10  THE HEX SET
#
# The documents a LogVar2FJ landing must not move: the repo's own GBM Monte Carlo fixtures, valued
# and with their first-order frames, every reported float pinned in hex. The standing pack script
# runs the same list; this makes it red under `pytest` rather than only under a pack.
# ------------------------------------------------------------------------------------------
HEX_DOCUMENTS = [
    ('autocall_gbm', 'autocall_job.json', None),
    ('autocall_gbm_first', 'autocall_job.json', {'Greeks': 'First'}),
    ('tarf_gbm', 'fx_tarf_job.json', None),
    ('tarf_gbm_first', 'fx_tarf_job.json', {'Greeks': 'First'}),
    ('accumulator_gbm', 'fx_accumulator_job.json', None),
    ('accumulator_gbm_first', 'fx_accumulator_job.json', {'Greeks': 'First'}),
]
# NOT `hw2f_four_quote_job.json`, which the pack's list carries: its Hull-White fit costs 170 s on
# this card against 0.1-0.7 s for every row above, and the solver it shares with this family is
# already exercised by the fits here. It belongs in a campaign run.


def _document_hex(name, overrides=None):
    """Every float a banked document reports, keyed by its own frame, row and column."""
    cx = rf.Context()
    cx.load_json(os.path.join(HERE, 'fixtures', name))
    out = cx.run_job(overrides=overrides)[1]['Results']
    return {'%s|%s|%s' % (frame_name, index, column): float(value).hex()
            for frame_name, frame in out.items() if hasattr(frame, 'columns')
            for index, row in zip(frame.index, frame.values)
            for column, value in zip(frame.columns, row)
            if isinstance(value, (int, float, np.floating))
            and not isinstance(value, bool) and np.isfinite(value)}


@pytest.mark.card
@pytest.mark.parametrize('name,document,overrides', HEX_DOCUMENTS)
def test_a_banked_document_is_unmoved(name, document, overrides):
    """The repo's own GBM Monte Carlo documents, float for float against `logvar2fj_hex.json`.

    A LogVar2FJ landing shares `oss_uniforms`, `sim_spot_oss`, the three OSS pricers and
    `LeastSquaresSolve` with every one of these, so a change that reaches them moves a number HERE
    and nowhere in the LogVar2FJ gates above. The three `Greeks: First` rows are the reason the
    valuations alone are not enough: a wrong allocation telescopes to the right total, and the
    sensitivity frame is where it does not.

    BANKED ON AN RTX 3090, which is where a base valuation runs whenever CUDA is visible. The hex
    is the DEVICE's as much as the tree's.
    The TARF and the accumulator are one strip, 68.67158 against the closed-form strip's 68.6715.

    Killing mutation: the first fixing interval's carry read a part in ten thousand high.
    """
    with open(HEX) as handle:
        banked = json.load(handle)[name]
    read = _document_hex(document, overrides)
    assert read and read == banked, {k: (v, banked.get(k)) for k, v in read.items()
                                     if banked.get(k) != v}


# ------------------------------------------------------------------------------------------
# 11  THE FORWARD BLOCK IS THE IDENTIFICATION THE VANILLAS LACK
#
# A SELF-CONSISTENT SYNTHETIC WORLD. `WORLD_FACTOR` is a fit of the world's ladder whose residual
# pair was declared away from the shipped class priors, and `WORLD_VOLS` is that ladder re-quoted
# at the factor's OWN vanilla vols - so the factor reprices every quote to the digit and IS the
# vanilla objective's minimum. What is left to identify is exactly what the vanillas are flat in,
# and the targets are that same factor's own forward smiles, read off the family's own reader.
# ------------------------------------------------------------------------------------------
WORLD_FACTOR = {
    'Kappa_L': 0.5, 'Sigma_L': 1.0, 'Rho_L': -0.4, 'Kappa_S': 6.0,
    'Cap_A': 3.8329158963830388, 'C_Min': 0.12, 'Residual_Law': 'NIG',
    'Xi_Curve': _curve([[0.0, 0.04318756980713686], [0.07671232876712329, 0.04702934519853678],
                        [0.2493150684931507, 0.050895424812433816],
                        [0.4986301369863014, 0.05447323287603885],
                        [0.7479452054794521, 0.05807287748434197]]),
    'Rho_S': _curve([[0.0, -0.7939878539386854]]),
    'Beta': _curve([[0.0, -2.0308954107502926]]),
    'Sigma_S': _curve([[0.0, 2.0536372201266198]]),
    'Alpha': _curve([[0.0, 20.916694355454386]])}

#: the ladder's fifteen quotes in its own row order - `WORLD_FACTOR`'s own Black vols, three
#: strikes at each of the five expiries, so its vanilla residual is zero
WORLD_VOLS = [0.249167864, 0.20076712, 0.171814846, 0.2395575, 0.20249315, 0.167899304,
              0.233922591, 0.2049863, 0.177805689, 0.231699819, 0.20747945, 0.185184809,
              0.2311111, 0.2099726, 0.190858974]

#: A ONE-MONTH forward tenor at three start dates. Delta decides whether the residual is visible
#: at all: over a quarter or more its increment has aggregated to nearly Gaussian and the tilt a
#: forward smile carries is the leverage's, which is what the declared default windows measure.
WORLD_TENORS = '3m:1m,6m:1m,1y:1m'
ALPHA_PRIOR = 44.0


def _model_ladder(**declared):
    """The world's ladder re-quoted at `WORLD_FACTOR`'s own vanilla vols."""
    sections = _ladder(**declared)
    for row, vol in zip(sections['Market Prices'][BLOCK]['instrument']['European_Options'],
                        WORLD_VOLS):
        row['Quoted_Market_Value'] = vol
    return sections


def _smile_read(sections):
    """`{(T1, Delta): {strike: vol}}` - the family's own forward-smile reader at the factor
    `sections` carries, priced at that factor's parameters with no stage run."""
    cx = rf.Context()
    cx.load_json((_dumps(_job(_base(), (), **sections)), 'forward_read.json'))
    params = cx.current_cfg.params
    family = bootstrappers.construct_bootstrapper(
        'LogVar2FJModelParameters',
        params['Bootstrapper Configuration']['LogVar2FJModelParameters'])
    return family.forward_smiles(
        params['System Parameters'], params['Price Models'], params['Price Factors'],
        params['Price Factor Interpolation'],
        bootstrappers.market_prices_for(
            'LogVar2FJModelParameters', params['Market Prices']), cx.current_cfg.holidays)[BLOCK]


def _forward_rows(source, tenors=WORLD_TENORS):
    """`WORLD_FACTOR`'s own forward smiles at `tenors`, as `Forward_Smiles` rows.

    The family's own reader at a WRITTEN factor - no fit runs - which is the seat a reference
    model's rows take later: the same table and the same fields, a vol per window and strike.
    """
    smile = _smile_read(dict(_model_ladder(Forward_Tenors=tenors, Forward_Smile_Source=source),
                             **{'Price Factors': {FACTOR: WORLD_FACTOR}}))
    return [{'T1': T1, 'Delta': tenor, 'Strike': k, 'Target_Vol': smile[(T1, tenor)][k]}
            for T1, tenor in sorted(smile) for k in sorted(smile[(T1, tenor)])]


def _prior_ratios(report):
    """`{stage: {coordinate: quote rows}}` off every identification table the report printed, a
    coordinate the quotes are silent on reading `None` rather than a multiple."""
    out, lines = {}, report.splitlines()
    for line, below in zip(lines, lines[1:]):
        if 'identification, ' in line and 'multiple of ONE quote row' in below:
            out[line.split('identification, ')[1].split(':')[0]] = {
                name: None if value == 'silent' else float(value.rstrip('x')) for name, value in
                (pair.rsplit(' ', 1) for pair in below.split('RMS: ')[1].split(', '))}
    return out


def _lever(factor, name):
    return float(factor[name].array[0][1])


def test_the_forward_block_identifies_the_residual_pair_the_vanillas_leave_at_its_prior():
    """The same ladder fitted twice, cold from the class priors: the block OFF, and ON under
    `Reference` at `WORLD_FACTOR`'s own forward smiles. 32 s, the second fit pricing three forward
    windows at every iterate; neither binds at 20 iterations, so `Max_Iterations` is 20.

    Fifteen vanillas over five expiries do not identify `Alpha`, and the fit says so twice: it
    lands ON the class prior and reports the prior row at many times one quote row - `Alpha` 43.76
    against the 44 prior, its Jacobian column norm 6.8e-05 where the leverage's is 1.9e-02, and the
    prior rows 6.74x on `Alpha` and 4.34x on `Beta`. The ladder is the model's OWN, so this is not
    a fitting failure - there is nothing in a vanilla to read the residual's tail off.

    One month of forward-start smile at three start dates recovers the world's `Alpha` where
    the vanillas leave it at the prior, and conditions the flat direction the split lives in.

    Measured against the world's `Alpha` 20.92: the block OFF lands 43.76, ON under `Reference`
    20.27 - inside 4% of the world's, from a prior 2.1 times it. `Beta` goes from -13.50 to -4.78
    against the world's -2.03, four times closer and not reached: what the rows carry is the
    SHARE the smile sees, and at this ladder's resolution that is a direction, not a digit.

    The identification line reads it the same way. The prior rows fall from 6.74x to 2.35x on
    `Alpha` and 4.34x to 2.58x on `Beta`, and the polish's own table taken a SECOND time without
    the forward rows - same theta*, same ladder - reads its smallest singular value 0.0898 where
    the rows read 0.1997 and the `Alpha` column 2.7e-04 where the rows read 4.3e-04.

    And the source costs the spot fit nothing: the vanilla RMSE over the same fifteen quotes is
    0.337 vol points with the block off and 0.310 under `Reference` (0.180 under `Quotes`, the
    share-measure price of the same smiles, which lands `Alpha` at 28.01). The cumulative stage-5
    line is not read: this ladder declares one bucket, where stage 5 does not run.

    Killing mutation: the forward rows left out of the residual - `Alpha` stays at its prior.
    """
    off_factor, off_report = _fit(_model_ladder(Max_Iterations=20, Forward_Tenors=WORLD_TENORS),
                                  'fwd_off')
    assert abs(_lever(off_factor, 'Alpha') - ALPHA_PRIOR) <= 0.05 * ALPHA_PRIOR, off_factor['Alpha'].array
    without = _prior_ratios(off_report)
    assert without['6 joint polish']['Alpha[0y]'] > 4.0 and without['6 joint polish']['Beta[0y]'] > 3.0
    factor, report = _fit(_model_ladder(
        Max_Iterations=20, Forward_Tenors=WORLD_TENORS, Forward_Smile_Source='Reference',
        Forward_Smiles=_forward_rows('Reference')), 'fwd_reference')
    world = WORLD_FACTOR['Alpha']['.Curve']['data'][0][1]
    assert abs(_lever(factor, 'Alpha') - world) <= 0.15 * world, factor['Alpha'].array
    off = _lever(off_factor, 'Beta')
    beta = WORLD_FACTOR['Beta']['.Curve']['data'][0][1]
    assert abs(_lever(factor, 'Beta') - beta) < 0.5 * abs(off - beta), (factor['Beta'].array, off)
    rows = _prior_ratios(report)
    assert rows['6 joint polish']['Alpha[0y]'] < 0.6 * without['6 joint polish']['Alpha[0y]'], rows
    assert rows['6 joint polish']['Beta[0y]'] < 0.8 * without['6 joint polish']['Beta[0y]'], rows
    assert '6 joint polish, vanillas only' in report, 'the with/without table was not taken'
    rmse = [_report_floats(text, 'RMSE', 'vol points unweighted')[0] for text in (off_report, report)]
    assert rmse[1] <= 1.1 * rmse[0], rmse


#: A Gaussian factor off the GBM limit: leverage and vol-of-vol live on both factors
LIVE_GAUSSIAN = dict(GBM_LIMIT, Sigma_L=1.0, Rho_L=-0.4, Rho_S=_curve([[0.0, -0.6]]),
                     Sigma_S=_curve([[0.0, 2.4]]))


def _gaussian_limit_read(law, pricer, factor):
    """The world ladder's forward smile at `factor` under `law` and `pricer`, in window order."""
    smile = _smile_read(dict(_ladder(Residual_Law=law, Vanilla_Pricer=pricer, Paths=1024,
                                     Forward_Tenors=WORLD_TENORS),
                             **{'Price Factors': {FACTOR: factor}}))
    return [smile[window][k] for window in sorted(smile) for k in sorted(smile[window])]


def test_the_gaussian_law_is_the_nig_laws_limit_as_alpha_grows():
    """The Gaussian residual is the NIG one's limit at Beta 0 as Alpha grows, so the family's reader
    at a Gaussian factor with live levers is held against the same factor read under NIG, an oracle
    the Gaussian branches do not share, under each vanilla estimator - the quadrature solving the xi
    strip, the walk pricing every forward row. The worst forward-vol gap reads 1.1e-4 at Alpha 600
    and 5.7e-5 at 1200 by quadrature, 9.8e-5 and 5.1e-5 by the walk, falling as the mixer's spread
    over the fixed draws does; held at 5e-4 and a fall to 0.6 of it. So the walk-minus-quadrature
    gap is the same under either law, and the factor omitting the pair, as a Gaussian factor may,
    reads the same to the bit.

    Killing mutation: the quadrature's Gaussian node dropping the leverage functional - the xi strip
    reprices every ATM without it and the forward smile moves 8 vol points.
    """
    nig = lambda alpha: dict(LIVE_GAUSSIAN, Residual_Law='NIG', Alpha=_curve([[0.0, alpha]]),
                             Beta=_curve([[0.0, 0.0]]))
    gap = lambda a, b: max(abs(x - y) for x, y in zip(a, b))
    gauss, limit = {}, {}
    for pricer in ('Quadrature', 'Walk'):
        gauss[pricer] = _gaussian_limit_read('Gaussian', pricer, LIVE_GAUSSIAN)
        near, nearer = (_gaussian_limit_read('NIG', pricer, nig(alpha))
                        for alpha in (600.0, 1200.0))
        gaps = gap(gauss[pricer], near), gap(gauss[pricer], nearer)
        assert len(gauss[pricer]) == 9 and gaps[0] <= 5e-4 and gaps[1] <= 0.6 * gaps[0], (
            pricer, gaps)
        limit[pricer] = nearer
    between = [[w - q for w, q in zip(law['Walk'], law['Quadrature'])] for law in (gauss, limit)]
    assert gap(*between) <= 2.0 * 5e-4, between
    bare = {name: value for name, value in LIVE_GAUSSIAN.items() if name not in ('Alpha', 'Beta')}
    assert [vol.hex() for vol in _gaussian_limit_read('Gaussian', 'Quadrature', bare)] == [
        vol.hex() for vol in gauss['Quadrature']]


#: Settings a Gaussian block may state that its law does not read: the residual's priors and box
UNREAD = {'Residual_Skew_Share_Defaults': _class_table(-0.76),
          'Alpha_Prior_Defaults': 'EquityPrice:0.5; FxRate:44; CommodityPrice:44; FuturesPrice:44',
          'Alpha_Bounds': '-2.0,300.0'}


def test_a_gaussian_block_writes_the_same_factor_whatever_admissible_pair_settings_it_states():
    """A Gaussian residual reads no Alpha or Beta, so a Gaussian block stating another admissible
    skew-share prior, Alpha prior and Alpha box writes the same factor - every float, `On_Guard`
    and `Skew_Gradient` - and the same report, seconds aside, to the bit: no coordinate, warm
    start, prior row, penalty, guard, reserve line or report line reads the pair. Admissible: a
    setting outside its declared range is refused by name whatever the law reads. The Alpha
    prior of 0.5 is the edge of the residual's map, where the pair's own coordinate is not finite.
    The factor carries no Alpha or Beta, stage 2 does not run, and each later stage carries four
    rows fewer than the same block under NIG: the two residual prior rows, the shape floor and
    the conditioning-share penalty.

    Killing mutations: the conditioning-share penalty kept under the Gaussian law - a constant
    row that moves the residual every stage reports; the reserve line differentiating Beta
    whatever the law - `Skew_Gradient` reads NaN where the plain block reads 0.
    """
    ladder = dict(rungs=2, Max_Iterations=40, Stationary_Spread='Floor')
    read = [_fit(_ladder(Residual_Law='Gaussian', **dict(ladder, **declared)), 'unread')
            for declared in ({}, UNREAD)]
    masked = [re.sub(r'\d+\.\ds\b', 's', report) for _, report in read]
    assert _floats_of(read[0][0]) == _floats_of(read[1][0]) and masked[0] == masked[1], masked
    for name in ('On_Guard', 'Skew_Gradient'):
        assert read[0][0][name] == read[1][0][name], name
    assert 'Alpha' not in read[0][0] and 'Beta' not in read[0][0], list(read[0][0])
    assert '  stage 2 (alpha, beta): not run, Residual_Law Gaussian' in masked[0], masked[0]
    nig = _fit(_ladder(**ladder), 'unread_nig')[1]
    rows = [{tag: int(n) for tag, n in re.findall(r'  stage (.+?): (\d+) rows', text)}
            for text in (masked[0], nig)]
    assert {tag: rows[1][tag] - n for tag, n in rows[0].items()} == {
        '3 (rho_s, sigma_s)': 4, '6 joint polish': 4}, rows


def test_a_second_calendar_bucket_under_quadrature_refuses_saying_why_under_either_law():
    """The quadrature ties the leverage share to the clock by one ratio of means, exact where
    `Rho_S` holds one value, and under NIG prices the residual on one inverse-Gaussian mixer, so a
    second calendar bucket refuses under either law, naming what that law's quadrature needs: a
    Gaussian block, with no mixer, is told of the leverage share alone.

    Killing mutation: the refusal naming the mixer to a Gaussian block, which has none.
    """
    buckets = dict(rungs=2, Param_Buckets=[{'Tenor': 0.1}])
    said = {law: _refused(_ladder(Residual_Law=law, **buckets), 'buckets_' + law)
            for law in ('NIG', 'Gaussian')}
    assert all('ONE ratio of means, exact where Rho_S holds one value' in message
               and '2 calendar buckets (0y, 0.1y)' in message for message in said.values()), said
    assert 'mixer' in said['NIG'] and 'mixer' not in said['Gaussian'], said


#: `Fit_Mode: Bootstrap` on the world's ladder, its vanillas walked: each wing expiry a bucket
BOOTSTRAP = dict(Fit_Mode='Bootstrap', Vanilla_Pricer='Walk', Paths=1024, Max_Iterations=8,
                 Stationary_Spread='Floor', Idiosyncratic_Share='Floor')


def test_a_bootstrap_fit_writes_its_factor_and_its_reserve_line_under_either_law():
    """`Fit_Mode: Bootstrap` fits bucket k to expiry k's two wings given the buckets before it,
    freeing two levers its law reads and tying the rest to the bucket before: `Beta` and `Sigma_S`
    under NIG, `Rho_S` and `Alpha` carried; `Sigma_S` and `Rho_S` under Gaussian. Under either law
    it writes its factor on knots at the wing expiries, no guard held, repricing the ATM strip to
    1e-10 relative and the fifteen quotes to the Global fit's 1.0 vol point RMSE (0.704 NIG,
    0.536 Gaussian).

    It reads no declared forward window: its reserve line is the block-end window the default
    `6m:6m` lands on, 182 days into 182, and differentiates the last bucket's own coordinates, a
    tied `Rho_S` too. So `Skew_Gradient` is a central bump at 1e-3 of that lever on the written
    factor, read by the family's reader on the same window and draws: within 1e-5 relative, read
    at 3.9e-7 and 6.1e-7 on `Rho_S` and 3.2e-8 on NIG's `Beta`, the bump's own O(h^2). A forward
    source the block itself states still refuses by name. 35 s on the CPU.

    Killing mutations: a tie overwriting the coordinate the reserve line differentiates - NIG
    dies, `element 0 of tensors does not require grad`; a Bootstrap block reading the declared
    window - NIG's line reads -0.0412 and -6.832 against bumps of -0.0722 and -6.232 on its own;
    the Global-only refusal read off a reading's source - the reader is refused, told to set the
    None the block states; that refusal deleted - a stated source is refused for its strikes.
    """
    h = 1e-3
    for law in ('NIG', 'Gaussian'):
        factor, report = _fit(_ladder(Residual_Law=law, **BOOTSTRAP), 'bootstrap_' + law)
        assert max(abs(x) for x in _report_floats(report, 'ATM misses')) <= 1e-10, report
        assert _report_floats(report, 'RMSE', 'vol points unweighted')[0] <= 1.0, report
        assert str(factor['On_Guard']) == '', factor['On_Guard']
        knots = factor['Rho_S'].array[:, 0]
        assert knots.tolist() == factor['Xi_Curve'].array[:, 0].tolist() and knots.size == 5
        half = float(knots[3])
        window = _ladder(Residual_Law=law, Forward_Tenors='{!r}y:{!r}y'.format(half, half),
                         **BOOTSTRAP)

        def slope(name, by):
            rows = factor[name].array.tolist()
            rows[-1][1] += by
            smile = _smile_read(dict(window, **{'Price Factors': {
                FACTOR: dict(factor, **{name: _curve(rows)})}}))[(half, half)]
            return (smile[0.9] - smile[1.1]) / np.log(1.1 / 0.9)

        line = [float(x) for x in str(factor['Skew_Gradient']).split(',')]
        assert law == 'NIG' or line[0] == 0.0, line
        for name, entry in (('Beta', 0), ('Rho_S', 1)):
            if name in factor:
                bump = 100.0 * (slope(name, h) - slope(name, -h)) / (2.0 * h)
                assert abs(line[entry] - bump) <= 1e-5 * abs(bump), (law, name, line, bump)
    stated = [{'T1': 0.5, 'Delta': 0.5, 'Strike': 1.0, 'Target_Vol': 0.2}]
    for source in ('Quotes', 'Reference'):
        said = _refused(_ladder(Forward_Smile_Source=source, Forward_Smiles=stated, **BOOTSTRAP),
                        'bootstrap_' + source)
        assert 'Forward_Smile_Source {} is Global mode only'.format(source) in said, said[:400]


# ------------------------------------------------------------------------------------------
# 12  RISK IN QUOTE SPACE
# ------------------------------------------------------------------------------------------
#: the world's ladder cut to two expiries - six quotes, the shortest fit the switch needs: what it
#: is judged on is that the fit did not move, not where theta* landed
QUOTE_RISK = dict(rungs=2, Paths=1024, Stationary_Spread='Floor')


def _written(sections, name):
    """`(the written factor, the block's quote leaves or None)` - the leaves are published on the
    `Config`, and `_fit` keeps only the factor."""
    cx = rf.Context()
    cx.load_json((_dumps(_job(_base(), (), **sections)), name + '.json'))
    cx.bootstrap()
    return cx.current_cfg.params['Price Factors'][FACTOR], cx.current_cfg.quote_leaves.get(BLOCK)


def test_the_quote_switch_writes_the_same_factor_and_publishes_its_leaves():
    """`Quote_Sensitivity: Yes` ATTACHES the written parameters to the numbers quoted - it does not
    fit. Every residual measures against a market premium carrying its quote as a splice worth zero
    in the forward pass, so the same ladder fitted both ways writes the same factor: all seventeen
    fields, the twenty floats hex for hex and the three text ones. With the switch on the fit
    publishes one leaf per quote, carrying those quotes' own numbers, for `Calculation.factor_leaf`
    to splice onto its parameter leaf.

    THE KILLING MUTATION is the leaf minted on the FAMILY's device rather than the fit's: this
    ladder prices its vanillas by quadrature with no forward block, which runs on the HOST while
    the job runs on the card, so the splice inside `market()` dies on a device mismatch before a
    stage runs. On a CPU-only box the two devices coincide and the mutation is invisible.
    """
    ladder = _ladder(Quote_Sensitivity='Yes', **QUOTE_RISK)
    off, unattached = _written(_ladder(Quote_Sensitivity='No', **QUOTE_RISK), 'quote_off')
    on, published = _written(ladder, 'quote_on')
    assert unattached is None, 'the switch off attaches nothing'
    read, banked = _floats_of(on), _floats_of(off)
    assert list(on) == list(off) and len(read) == 20, (list(on), len(read))
    assert read == banked, {k: (v, banked.get(k)) for k, v in read.items() if banked.get(k) != v}
    for name in ('Residual_Law', 'On_Guard', 'Skew_Gradient'):
        assert on[name] == off[name], name
    descriptors, leaf = published
    quoted = [row['Quoted_Market_Value']
              for row in ladder['Market Prices'][BLOCK]['instrument']['European_Options']]
    assert len(descriptors) == leaf.numel() == len(quoted), (descriptors, leaf)
    assert leaf.requires_grad, 'a leaf nothing differentiates reports no dV/dq'
    assert sorted(float(x) for x in leaf) == sorted(quoted), (leaf, quoted)


# ------------------------------------------------------------------------------------------
# 13  A PREVIOUS FACTOR IS A WARM START, AND A WARM START IS THE POLISH
#
# No field declares it: either `Price Factors` already carries a fitted factor, in which case the
# state is at an answer and the basin is named, or it does not. The three gates are the two a desk
# meets - a re-fit on an unmoved market and a re-fit after a tick - and the refusal that says
# which previous factor is not a warm start at all.
# ------------------------------------------------------------------------------------------
def _moved(by=1.02):
    """The world's ladder with every quote moved - a day's market."""
    sections = _ladder()
    for row in sections['Market Prices'][BLOCK]['instrument']['European_Options']:
        row['Quoted_Market_Value'] *= by
    return sections


def _warm(sections, factor):
    """`sections` with a written factor in `Price Factors`, which IS the warm start."""
    return dict(sections, **{'Price Factors': {FACTOR: factor}})


def _stages(report):
    """`{stage: evaluations}` off the report's own per-stage line."""
    return {tag: int(n) for tag, n in
            re.findall(r'  stage (.+?): \d+ rows, (\d+) evaluations', report)}


def _distance(read, against):
    """`(worst relative move, its name)` over every float two written factors share."""
    read, against = _floats_of(read), _floats_of(against)
    return max((abs(float.fromhex(x) - float.fromhex(against[name]))
                / max(abs(float.fromhex(against[name])), 1e-12), name)
               for name, x in read.items())


@pytest.fixture(scope='module')
def warm_fits(fitted):
    """Three fits off `fitted`'s own cold answer: the same ladder again, and a ladder whose every
    quote moved +2% fitted both warm from the unmoved factor and cold."""
    factor, _ = fitted
    return {'warm': _fit(_warm(_ladder(), factor), 'warm'),
            'warm_moved': _fit(_warm(_moved(), factor), 'warm_moved'),
            'cold_moved': _fit(_moved(), 'cold_moved')}


def test_a_previous_factor_makes_the_fit_the_polish_alone(fitted, warm_fits):
    """The staged search is what finds the BASIN, and a fitted factor names it, so a fit that warm
    starts off one runs the joint polish from that state and nothing before it.

    Measured on the world's ladder: cold 45 evaluations over stages 2/3/6 as 20/5/20, the polish
    from its own answer ONE - the solver confirming the gradient it was handed - and every written
    float back within 2.0e-14 relative, so the polish is not a second opinion. The report says it
    once, and the `On_Guard` reading the cold fit earned is carried.

    KILLING MUTATION: the staged path taken despite the previous factor. Stage 2 reappears in the
    report and the count goes back to the cold 45.
    """
    cold, cold_report = fitted
    warm, report = warm_fits['warm']
    assert list(_stages(report)) == ['6 joint polish'], _stages(report)
    assert 'WARM START' in report, report[-2000:]
    assert sum(_stages(report).values()) <= 0.25 * sum(_stages(cold_report).values()), (
        _stages(report), _stages(cold_report))
    worst, name = _distance(warm, cold)
    assert worst <= 1e-12, (name, worst)
    assert warm['On_Guard'] == cold['On_Guard'], (warm['On_Guard'], cold['On_Guard'])


def test_a_days_move_is_a_polish_that_lands_where_cold_lands(warm_fits):
    """Every quote +2% is a day's market, and the polish from the UNMOVED factor has to land where
    a cold fit on the moved one lands - which is what says a re-marking is a polish and not a
    search.

    Measured: cold-moved 43 evaluations over 18/5/20 against the polish's 6, both reporting 0.742
    vol points of RMSE, and the parameters agreeing to 7.3e-4 relative at the worst. That worst is
    `Beta` - the residual skew fifteen vanillas do not identify, held by its prior row along a
    direction the quotes are nearly flat in, which is where two fits reaching one minimum from
    opposite sides differ most. `Sigma_S` reads 1.8e-4, `Alpha` 1.0e-4, `Rho_S` 9.2e-5 and the xi
    curve under 1.9e-5. Gated at 1e-3, a margin of 1.4x on the one parameter that earns it.

    The same 9.2e-5 on `Rho_S` STRADDLES A GUARD: `c` reads 0.169991 warm against 0.170115 cold,
    either side of the `C_Min + C_Margin` 0.17 the flag fires at, so the two runs disagree about
    `On_Guard` while agreeing about theta*. A guard is a reading of theta*, and this ladder sits on
    its margin.

    Killing mutation: the staged path taken despite the previous factor.
    """
    warm, warm_report = warm_fits['warm_moved']
    cold, cold_report = warm_fits['cold_moved']
    assert list(_stages(warm_report)) == ['6 joint polish'], _stages(warm_report)
    assert sum(_stages(warm_report).values()) <= 0.25 * sum(_stages(cold_report).values()), (
        _stages(warm_report), _stages(cold_report))
    worst, name = _distance(warm, cold)
    assert worst <= 1e-3, (name, worst)
    rmse = [_report_floats(report, 'RMSE', 'vol points unweighted')[0]
            for report in (warm_report, cold_report)]
    assert abs(rmse[0] - rmse[1]) <= 0.01, rmse


def test_a_warm_start_off_the_other_residual_law_refuses_by_name():
    """`Residual_Law: Gaussian` drops the mixer, so a factor carrying one and an NIG block are two
    models and neither seeds the other. Refused in the seed, before a stage runs, naming both laws.

    Killing mutation: the factor's law left unread - the Gaussian factor seeds the NIG block.
    """
    message = _refused(dict(_ladder(rungs=2), **{'Price Factors': {FACTOR: GBM_LIMIT}}), 'law_warm')
    assert 'Residual_Law Gaussian' in message, message[:400]
    assert 'neither seeds the other' in message, message[:400]


def test_a_warm_start_at_a_large_alpha_writes_it_back():
    """A warm start reads `Alpha` into the fit's unconstrained coordinate through the softplus
    inverse, whose `log(expm1(span))` overflows past a span of 709.78: off an NIG factor at Alpha
    1000, the box widened to carry it, the one-evaluation polish writes Alpha back at 1000 to 1e-12
    relative and reprices every ATM pillar.

    Killing mutation: the inverse taken as `log(expm1(span))` at any span - the coordinate is
    infinite and the fit refused, every ATM pillar NaN.
    """
    factor = dict(LIVE_GAUSSIAN, Residual_Law='NIG', Alpha=_curve([[0.0, 1000.0]]),
                  Beta=_curve([[0.0, 0.0]]))
    written, report = _fit(dict(_ladder(Max_Iterations=1, Stationary_Spread='Floor',
                                        Alpha_Bounds='-2.0,20000.0'),
                                **{'Price Factors': {FACTOR: factor}}), 'large_alpha')
    assert abs(_lever(written, 'Alpha') / 1000.0 - 1.0) <= 1e-12, written['Alpha'].array
    misses = _report_floats(report, 'ATM misses')
    assert len(misses) == 5 and max(abs(x) for x in misses) <= 1e-10, misses


# ------------------------------------------------------------------------------------------
# 14  THE DISCRETE BARRIER ON THE WALK
#
# `EquityBarrierOption` with `Barrier_Dates` takes the kit's interval law at every monitored date,
# its in-out-parity vanilla and its already-hit leg as the kit's European over the row's own walk.
# At the GBM limit each is the GBM arm's, on the same draws.
# ------------------------------------------------------------------------------------------
#: monthly monitoring to a six-month expiry
MONITORED = ['2024-07-29', '2024-08-28', '2024-09-27', '2024-10-28', '2024-11-27', '2024-12-27']


def _barrier(**overrides):
    """A discretely monitored barrier on INDEX_A, paid in the equity's own EUR."""
    deal = {'Object': 'EquityBarrierOption', 'Reference': 'BR', 'Currency': 'EUR',
            'Payoff_Currency': 'EUR', 'Equity': 'INDEX_A', 'Dividends': 'INDEX_A',
            'Discount_Rate': 'EUR', 'Equity_Volatility': 'INDEX_A.EUR', 'Buy_Sell': 'Buy',
            'Option_Type': 'Call', 'Strike_Price': 100.0, 'Units': 10.0,
            'Expiry_Date': {'.Timestamp': MONITORED[-1]}, 'Barrier_Type': 'Up_And_In',
            'Barrier_Price': 110.0, 'Barrier_Dates': [{'.Timestamp': d} for d in MONITORED]}
    deal.update(overrides)
    return deal


@pytest.mark.parametrize('overrides', [
    {}, {'Barrier_Type': 'Down_And_Out', 'Barrier_Price': 90.0, 'Option_Type': 'Put',
         'Buy_Sell': 'Sell', 'Cash_Rebate': 50.0}], ids=['up_and_in_call', 'down_and_out_put'])
def test_a_discrete_barrier_at_the_gbm_limit_is_the_gbm_barrier(overrides):
    """The one-step-survival barrier under `SpotModel: LogVar2FJ` at the GBM limit against the
    GBM arm on the same document, `SpotModel` the one character apart: every monitored interval
    steps on the kit's block law, and the knock-in's parity vanilla is the kit's European over
    the walk. HOLDS 1e-12 relative: on the CPU's draws the bought Up-and-In call reads 58.2203 at
    8.5e-16, the sold Down-and-Out put with a rebate of 50 reads -27.6101 at 0 ULP.

    Killing mutations: the kit's interval sd read one interval late - 5.2e-4 and 6.5e-4 off; the
    kit's parity vanilla discounted to the first fixing rather than the expiry - the knock-in
    1.5e-2 off.
    """
    deals = [{'Instrument': {'.Deal': _barrier(**overrides)}}]
    lv = _mtm(_run(_job(_base(), deals, **_priced(deal='EquityBarrierOption')), 'lv_barrier'), 'BR')
    gbm = _mtm(_run(_job(_base(), deals, **_priced('None', deal='EquityBarrierOption')),
                    'gbm_barrier'), 'BR')
    assert abs(lv - gbm) <= 1e-12 * abs(gbm), (lv, gbm)
    assert abs(gbm) > 10.0, ('the barrier leg is not in the number', gbm)


def _held_profile(spot_model, deal):
    """The deal's exposure profile in float64 under a credit Monte Carlo whose zero-vol GBM outer
    holds INDEX_A at its spot of 100 on every row."""
    calc = {'Object': 'CreditMonteCarlo', 'Base_Date': {'.Timestamp': BASE}, 'Currency': 'USD',
            'Time_grid': '0d 1m(1m)', 'Batch_Size': 8, 'Simulation_Batches': 1, 'Random_Seed': 1,
            'MCMC_Simulations': 64, 'Deflation_Interest_Rate': 'USD'}
    sections = _priced(spot_model, deal='EquityBarrierOption')
    sections['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'}, 'modelfilters': {}}}
    sections['Price Models'] = {'GBMAssetPriceModel.INDEX_A': {'Vol': 0.0, 'Drift': 0.0}}
    cx = rf.Context()
    cx.load_json((_dumps(_job(calc, [{'Instrument': {'.Deal': deal}}], **sections)), 'held.json'))
    return cx.run_job(prec=torch.float64)[1]['Results']['mtm']


def test_a_knock_in_every_scenario_has_crossed_is_the_european_on_its_own_walk():
    """An Up-and-In at 95 struck at 90 under a spot held at 100: every scenario crosses at the
    first monitoring date, so on every later row the barrier has resolved on every path and the
    deal IS its vanilla - under the kit the in-out-parity vanilla the row's own walk prices, run
    for that leg alone. At the GBM limit each such row is the GBM arm's Black row: HOLDS 1e-12
    relative on all ten rows, on the CPU's draws worst 2.4e-15, from 134.07 at the base date to
    the intrinsic on the expiry row, 100 EUR at the 1.1 cross.

    Killing mutation: the already-hit leg read off the knock-in's one-step-survival estimate
    rather than its vanilla - the two resolved rows between monitoring dates read 7.3e-3 and
    4.5e-2 off.
    """
    deal = _barrier(Barrier_Price=95.0, Strike_Price=90.0)
    lv, gbm = (_held_profile(model, deal) for model in ('LogVar2FJ', 'None'))
    resolved = gbm.index > MONITORED[0]
    assert resolved.sum() > len(MONITORED), 'rows between the monitoring dates are the point'
    assert lv.shape == gbm.shape and gbm.values.std() > 1.0, (lv.shape, gbm.shape)
    worst = np.abs(lv.values - gbm.values).max(axis=1) / np.abs(gbm.values).max(axis=1)
    assert worst.max() <= 1e-12, dict(zip(gbm.index, worst))


#: xi up 8% on each of ten weekly knots, every one a step end of a 77-day row stepping daily
WEEKLY_XI = _curve([[0.0, 0.04]] + [[7 * k / 365.0, 0.04 * 1.08 ** k] for k in range(1, 11)])


def test_a_step_starting_on_a_knot_reads_that_knot_s_bucket_in_single_precision():
    """A kit step that starts on a calendar knot reads the bucket that knot starts in a
    single-precision job as in a double one: the interval length the job hands the kit carries
    its dtype's rounding into every step end, and `utils.BUCKET_TOL` is wider than that. The world
    makes a misread visible: the GBM limit's variance is xi on every path, xi steps up 8% on each
    of ten weekly knots, and the factor and the deal step 365 a year, so each knot is a step end of
    the at-the-money European's 77 daily steps and a step read in the bucket before moves the mark.
    HOLDS 1e-6 relative, the mark in float32 against float64.

    Killing mutation: the bucket tolerance under single precision's resolution of a year fraction
    (1e-9).
    """
    # 77 days after BASE
    expiry = {'.Timestamp': '2024-09-13'}
    deal = _barrier(Reference='EU', Units=1.0, Expiry_Date=expiry, Barrier_Price=1e-6,
                    Barrier_Dates=[expiry])
    sections = _priced(factor={'Xi_Curve': WEEKLY_XI, 'Steps_Per_Year': 365.0},
                       deal='EquityBarrierOption')
    sections['Valuation Configuration']['EquityBarrierOption']['Steps_Per_Year'] = 365.0
    job = _job(_base(paths=16), [{'Instrument': {'.Deal': deal}}], **sections)
    single, double = (_mtm(_run(job, 'knot_step', prec=prec), 'EU')
                      for prec in (torch.float32, torch.float64))
    assert abs(single - double) <= 1e-6 * abs(double), (single, double)


# ------------------------------------------------------------------------------------------
# 15  THE MIXER'S ROOT
# ------------------------------------------------------------------------------------------
#: shapes lam/m from 1e-7 to 1e6 by half decades, and uniforms out to 1e-300 below a half and to the
#: last double under one above it; 0 and 1 themselves are read for finiteness alone
ROOT_SHAPES = 10.0 ** np.arange(-7.0, 6.5, 0.5)
ROOT_UNIFORMS = [1e-300, 1e-100, 1e-30, 1e-16, 1e-9, 1e-3, 0.25, 0.5, 0.75, 1.0 - 1e-3, 1.0 - 1e-9,
                 1.0 - 2.0 ** -40, 1.0 - 2.0 ** -53]


def test_the_mixers_root_reads_back_its_uniform_in_either_tail():
    """`utils.LogVar2FJ.ig_root` at unit mean over 27 shapes and 13 uniforms is finite everywhere,
    and its tail probability read at 40 digits gives back the uniform's own: within 1e-5 relative
    over the grid (worst 3.0e-6, at lam/m 1e-7 and u = 1 - 1e-9) and within 1e-9 at every shape over
    1e-3 (worst 3.1e-10, at lam/m 0.01 and u = 0.999). The tail read is the one the uniform lies in,
    ``F`` up to a half and ``1 - F`` above, so a far tail is judged in its own relative precision.
    The gate reads the primitive because no document reaches these tails: a pricer's mixer uniform
    stops at 2^-30 and an outer's at the 8 standard deviations its normal draws.

    Killing mutation: `IG_STEPS` 3 - the root reads 0.20 off over the grid and 1.7e-2 over 1e-3 (at
    4, 5.2e-3 and 4.6e-5). At 1 it reads 0.998 off here, and every live NIG mark in this module
    reads NaN through `ig_quantile`'s polish.
    """
    mpmath = pytest.importorskip('mpmath')   # the reference's digits; the module runs without it
    shape = torch.tensor(ROOT_SHAPES, dtype=torch.float64).repeat_interleave(len(ROOT_UNIFORMS) + 2)
    u = torch.tensor(ROOT_UNIFORMS + [0.0, 1.0], dtype=torch.float64).repeat(len(ROOT_SHAPES))
    x = utils.LogVar2FJ.ig_root(u, torch.ones_like(u), shape)
    assert torch.isfinite(x).all() and (x > 0.0).all(), x[~torch.isfinite(x) | (x <= 0.0)]
    misses = []
    with mpmath.workdps(40):
        for t, phi, v in zip(x.tolist(), shape.tolist(), u.tolist()):
            if 0.0 < v < 1.0:
                t, r = mpmath.mpf(t), mpmath.sqrt(phi / mpmath.mpf(t))
                F = mpmath.ncdf(r * (t - 1)) + mpmath.exp(2 * phi) * mpmath.ncdf(-r * (t + 1))
                tail, p = (1 - F, 1 - mpmath.mpf(v)) if v > 0.5 else (F, mpmath.mpf(v))
                misses.append((float(abs(tail / p - 1)), phi, v))
    assert max(misses)[0] <= 1e-5, max(misses)
    assert max(m for m in misses if m[1] >= 1e-3)[0] <= 1e-9, max(m for m in misses if m[1] >= 1e-3)


# ------------------------------------------------------------------------------------------
# 16  THE WALK'S DEVICE MEMORY
# ------------------------------------------------------------------------------------------
#: The bound on a year's monthly barrier's CVA gradient peak at 32 x 512, float32.
WALK_PEAK_MIB = 400.0


@pytest.mark.card
def test_a_checkpointed_walk_segment_holds_its_boundary_states_not_its_path():
    """A checkpointed segment of the walk keeps its two boundary states to the backward and not
    its path: the CVA gradient of a barrier monitored monthly for a year, priced on the walk under
    the GBM outer at 32 x 512, peaks on the device under `WALK_PEAK_MIB`.

    Readings: 224 MiB, 288 as a process's first run; with the end state a view, 547 and 611.

    Killing mutation: the walk's end state returned as a view of its path.
    """
    year = MONITORED + ['2025-01-27', '2025-02-27', '2025-03-27', '2025-04-28', '2025-05-27',
                        '2025-06-27']
    calc = dict(_credit(paths=32), MCMC_Simulations=512)
    calc['Credit_Valuation_Adjustment']['Gradient'] = 'Yes'
    deal = _barrier(Expiry_Date={'.Timestamp': year[-1]},
                    Barrier_Dates=[{'.Timestamp': d} for d in year])
    out, peak = _peak(_job(calc, _netted(deal), **_outer(
        OUTER_GBM, deal='EquityBarrierOption', factor=LIVE_NIG)), 'walk_peak')
    assert np.abs(out['Results']['grad_cva']['Gradient'].values).max() > 0.0, 'no gradient'
    assert peak < WALK_PEAK_MIB, 'peak {:.1f} MiB, bound {}'.format(peak, WALK_PEAK_MIB)

