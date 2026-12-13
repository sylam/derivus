"""FXAccumulatorOptionDeal end to end, through the JSON contract and nothing else.

THE FORM: a test is a job JSON run through the public surface (`Context.load_json` + `run_job`),
whose expected answer is decided BEFORE the run from a closed form this engine has no part in. No
`Config` is built by hand, no internal constructor imported, nothing patched.

The deal is authored to have a closed form: with the barrier out of reach an accumulator is a STRIP
OF EUROPEANS - long `Underlying_Amount` of the ITM side, short `LeverageNotional` of the OTM one at
each fixing, each paid at its own settlement date. So the value AND the FX delta are Black, and the
greek is checked as its own statement rather than for being finite.

The USD curve is STEEP with a knot at every tenor the deal reads, because a flat curve is a
degeneracy: the interval carry strip and the raw zero-rate gather agree wherever the curve is flat,
so a pricer differencing neither would pass. The reference reads the same curve with `numpy.interp`,
linear between knots as the engine's is, so it is exact at the spot dates the forwards carry
between too. Every constant is re-derived at import off the loaded document, so the
assertions follow `tests/fixtures/fx_accumulator_job.json` rather than a transcription of it.

TOLERANCES ARE MEASURED. The seed-to-seed spread of the reported value across five seeds is 0.210
at 16,384 inner paths, 0.148 at 65,536 and 0.059 at 262,144, so the gate runs at 262,144 and allows
1%, about five times the measured sd. The first draft ran at 16,384 and allowed 0.5% - INSIDE one
standard error - and passed on CPU by luck while failing on GPU, which is what produced the table.
"""
import json
import math
import os
import sys

# reference-derivus shadow-import guard (MEMORY): pin the package under test to THIS repo.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

import derivus as rf
import test_declared_defaults as book
from test_option_settlement_json import lag

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'fixtures', 'fx_accumulator_job.json')


def _template():
    with open(TEMPLATE) as f:
        return json.load(f)


def _deal_of(job):
    return job['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']


# every constant the reference needs is READ OUT OF THE DOCUMENT, so edit the template and the
# closed form follows it
_T = _template()
_D = _deal_of(_T)
_PF = _T['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']

BASE = _T['Calc']['Calculation']['Base_Date']['.Timestamp']
SIMS = _T['Calc']['Calculation']['MCMC_Simulations']
SPOT = _PF['FxRate.EUR']['Spot']
STRIKE = _D['Strike_Price']
N1, N2 = _D['Underlying_Amount'], _D['LeverageNotional']
USD_CURVE = _PF['InterestRate.USD']['Curve']['.Curve']['data']
Q_EUR = _PF['InterestRate.EUR']['Curve']['.Curve']['data'][0][1]
SIGMA = _PF['FXVol.EUR.USD']['Surface']['.Curve']['data'][0][2]
DAYS = 365.0
TOL = 1e-2


def _offset(stamp):
    import datetime
    d = datetime.date.fromisoformat(stamp)
    return (d - datetime.date.fromisoformat(BASE)).days


FIXINGS = [(_offset(r[0]['.Timestamp']), _offset(r[1]['.Timestamp']))
           for r in _D['Accumulator_ExpiryDates']]


def _r_usd(t):
    import numpy as _np
    ts, vs = zip(*USD_CURVE)
    return float(_np.interp(t, ts, vs))


def _log_carry(day):
    """The log forward to a fixing `day` days on: the USD curve less the EUR rate between the spot
    dates two business days on from the base date and from the fixing."""
    start, end = (d + lag(pd.Timestamp(BASE) + pd.Timedelta(days=d), 2) for d in (0, day))
    zero = lambda d: (_r_usd(d / DAYS) - Q_EUR) * d / DAYS
    return zero(end) - zero(start)


# --------------------------------------------------------------------------------------------
# the expectation, decided before the run - textbook Black, no engine code
# --------------------------------------------------------------------------------------------
def _ndtr(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _expected(spot=SPOT):
    """Value and dV/dspot of the strip of Europeans the deal degenerates to."""
    value = delta = 0.0
    for fix, settle in FIXINGS:
        t, ts = fix / DAYS, settle / DAYS
        fwd_factor = math.exp(_log_carry(fix))
        F = spot * fwd_factor
        sd = SIGMA * math.sqrt(t)
        D = math.exp(-_r_usd(ts) * ts)
        d1 = (math.log(F / STRIKE) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        call = F * _ndtr(d1) - STRIKE * _ndtr(d2)
        put = STRIKE * _ndtr(-d2) - F * _ndtr(-d1)
        value += D * (N1 * call - N2 * put)
        # dC/dF = N(d1), dP/dF = -N(-d1); dF/dspot is the forward factor
        delta += D * fwd_factor * (N1 * _ndtr(d1) - N2 * (-_ndtr(-d1)))
    return value, delta


EXPECTED_VALUE, EXPECTED_DELTA = _expected()


# --------------------------------------------------------------------------------------------
# the job document
# --------------------------------------------------------------------------------------------
def _job(greeks='No', prints=(), **deal_overrides):
    """The canonical document, varied: switch coverage is overrides on ONE template rather than a
    second hand-built document that can quietly stop resembling it, each `(day, level)` of `prints`
    filed as the euro's `Fixings` print."""
    job = _template()
    job['Calc']['Calculation']['Greeks'] = greeks
    _deal_of(job).update(deal_overrides)
    if prints:
        job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(
            book.printed('FxRate.EUR', *prints))
    return job


def _day(offset):
    import datetime
    return (datetime.date(2024, 6, 28) + datetime.timedelta(days=offset)).isoformat()


def _run(job, tmp_path, name='acc'):
    """JSON in, results out. `load_json` + `run_job` is the whole public surface."""
    path = os.path.join(str(tmp_path), f'{name}.json')
    with open(path, 'w') as f:
        json.dump(job, f, default=str)
    cx = rf.Context()
    cx.load_json(path)
    _, out = cx.run_job()
    return out


def _mtm(out, ref='ACC1'):
    rows = out['Results']['mtm']
    rows = rows[rows['Reference'] == ref]
    return float(rows['Value'].iloc[0])


# --------------------------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------------------------
def test_the_job_document_reports_the_expected_fx_delta(tmp_path):
    """The greek is a statement of its own and not a finiteness check: a strip of Europeans has a
    closed-form delta, so `dV/d(EUR.USD spot)` is known before the run. A value that is right with
    a delta that is wrong is the failure mode a price-only gate cannot see. The value is the whole
    framework, from the document to the number, against Black decided beforehand.

    Killing mutation: each fixing interval carrying its own tenor's zero rate, not the difference
    of cumulative integrals - on this steep curve the two differ by whole percent.
    """
    out = _run(_job(greeks='First'), tmp_path)
    assert abs(_mtm(out) - EXPECTED_VALUE) / abs(EXPECTED_VALUE) < TOL
    frame = out['Results']['Greeks_First']
    column = [c for c in frame.columns if c != 'Value'][0]
    index, = [i for i in frame.index if str(i[0]) == 'FxRate.EUR']
    delta = float(frame.loc[index, column])
    assert abs(delta - EXPECTED_DELTA) / abs(EXPECTED_DELTA) < 2e-2, (delta, EXPECTED_DELTA)


def test_the_declared_switches_flip_the_sign_they_should(tmp_path):
    """`Buy_Sell` and `Option_Type` are declared switches, exercised through the document: selling
    mirrors exactly, and a put on this strip is the ITM and OTM legs swapped.

    Killing mutation: the block's mark left unsigned by `Buy_Sell`.
    """
    buy = _mtm(_run(_job(), tmp_path, 'buy'))
    sell = _mtm(_run(_job(Buy_Sell='Sell'), tmp_path, 'sell'))
    assert abs(buy + sell) <= 1e-9 * abs(buy), (buy, sell)
    put = _mtm(_run(_job(Option_Type='Put', Barrier_Type='Down_And_Out',
                         Barrier_Price=0.01), tmp_path, 'put'))
    value = 0.0
    for fix, settle in FIXINGS:
        t, ts = fix / DAYS, settle / DAYS
        F = SPOT * math.exp(_log_carry(fix))
        sd = SIGMA * math.sqrt(t)
        d1 = (math.log(F / STRIKE) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        c = F * _ndtr(d1) - STRIKE * _ndtr(d2)
        p = STRIKE * _ndtr(-d2) - F * _ndtr(-d1)
        value += math.exp(-_r_usd(ts) * ts) * (N1 * p - N2 * c)
    assert abs(put - value) / abs(value) < 5e-3, (put, value)


def test_a_declared_consequence_is_refused_by_name(tmp_path):
    """`Barrier_Hit` has retired: a knock-out is a fold over the schedule, and a document that can
    both declare the consequence and record the fixing can disagree with itself.

    The refusal must be FATAL rather than a skip - a consequence-shaped document swallowed into
    `Deals Skipped` marks the trade at nothing on a job that reports success, which is the failure
    the flag's own last value ('Yes' with nothing recorded) would have produced silently.

    Killing mutation: the consequence refusal dropped, the declared field priced past.
    """
    for declared in ('Yes', 'No'):
        with pytest.raises(Exception) as refusal:
            _run(_job(Barrier_Hit=declared), tmp_path, 'consequence' + declared)
        message = str(refusal.value)
        assert 'Barrier_Hit' in message and 'CONSEQUENCE' in message, message
        assert 'Accumulator_ExpiryDates' in message, message


# --------------------------------------------------------------------------------------------
# the knock-out itself, against a law the engine has no part in
# --------------------------------------------------------------------------------------------
def _brute_force_ko(barrier, barrier_up, n_paths=400_000, seed=7):
    """`(value, standard error)` for exact-law GBM at the fixing dates with the indicator
    knock-out - the product the analytic survival truncation must reproduce."""
    import numpy as np
    rng = np.random.default_rng(seed)
    times = np.array([f / DAYS for f, _ in FIXINGS])
    settles = np.array([s / DAYS for _, s in FIXINGS])
    dt = np.diff(np.concatenate([[0.0], times]))
    z = rng.standard_normal((n_paths // 2, len(times)))
    z = np.concatenate([z, -z], axis=0)
    # the carry over each INTERVAL is a difference of cumulative integrals and not one tenor's rate
    # times the interval - on this steep curve the two differ by whole percent
    cum = np.array([_log_carry(f) for f, _ in FIXINGS])
    drift = np.diff(np.concatenate([[0.0], cum])) - 0.5 * SIGMA ** 2 * dt
    s = np.exp(np.log(SPOT) + np.cumsum(drift + SIGMA * np.sqrt(dt) * z, axis=1))
    survive = (s < barrier) if barrier_up else (s > barrier)
    alive_in = np.concatenate([np.ones((len(s), 1), dtype=bool),
                               np.cumprod(survive, axis=1)[:, :-1].astype(bool)], axis=1)
    pv = ((alive_in & survive) * (N1 * np.maximum(s - STRIKE, 0.0) -
                                  N2 * np.maximum(STRIKE - s, 0.0)) *
          np.exp(-np.array([_r_usd(x) for x in settles]) * settles)).sum(axis=1)
    return float(pv.mean()), float(pv.std() / math.sqrt(len(pv)))


import pytest


@pytest.mark.parametrize('barrier,up,btype', [(1.20, True, 'Up_And_Out'),
                                              (1.02, False, 'Down_And_Out')])
def test_the_knock_out_matches_an_exact_law_simulation(barrier, up, btype, tmp_path):
    """Both declared `Barrier_Type` values against an independent indicator simulation: the pricer
    integrates survival analytically and draws from the truncated law, the reference simulates and
    applies the indicator - the same product by two routes sharing no code.

    Killing mutation: the survival truncation taken on the knocked side of the barrier.
    """
    v = _mtm(_run(_job(Barrier_Type=btype, Barrier_Price=barrier), tmp_path, f'ko{barrier}'))
    ref, se = _brute_force_ko(barrier, up)
    assert abs(v - ref) < max(4.0 * se, 5e-3 * abs(ref)), (v, ref, se)


def test_an_observed_fixing_is_its_exact_payoff(tmp_path):
    """A document whose fixings are all in the past, settling later: no simulation is left and
    the value is arithmetic, so this asserts to 1e-9 rather than to a Monte Carlo tolerance.

    Killing mutation: an observed fixing paid off the row's spot rather than its print.
    """
    obs = [1.15, 1.08]
    job = _job(prints=[(_day(f), v) for (f, _), v in zip(FIXINGS, obs)])
    job['Calc']['Calculation']['Base_Date'] = {'.Timestamp': _day(200)}
    job['Calc']['MergeMarketData']['ExplicitMarketData'][
        'System Parameters']['Base_Date'] = {'.Timestamp': _day(200)}
    deal = job['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']
    deal['Accumulator_ExpiryDates'] = [
        [{'.Timestamp': _day(f)}, {'.Timestamp': _day(300 + i)}] for i, (f, _) in enumerate(FIXINGS)]
    v = _mtm(_run(job, tmp_path, 'observed'))
    ref = sum(math.exp(-_r_usd((300 + i - 200) / DAYS) * (300 + i - 200) / DAYS) *
              (N1 * max(x - STRIKE, 0.0) - N2 * max(STRIKE - x, 0.0))
              for i, x in enumerate(obs))
    assert abs(v - ref) <= 1e-9 * max(1.0, abs(ref)), (v, ref)


def test_a_settled_fixing_beyond_the_barrier_kills_the_deal(tmp_path):
    """Knock-out state carried in from before the base date is DATA, and now the ONLY thing that
    carries it: a settled fixing whose print breached ends the deal, with no flag beside
    it that could have said otherwise.

    Killing mutation: `Prefix_Breached` read as alive.
    """
    job = _job(Barrier_Price=1.14, prints=[(_day(-21), 1.15)])
    deal = job['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']
    deal['Accumulator_ExpiryDates'] = [
        [{'.Timestamp': _day(-21)}, {'.Timestamp': _day(-19)}]] + deal['Accumulator_ExpiryDates']
    assert _mtm(_run(job, tmp_path, 'breached')) == 0.0


def test_a_blank_barrier_is_refused_rather_than_priced_at_zero(tmp_path, caplog):
    """`Barrier_Price` declares no default: a deal leaving it blank is skipped by its compile,
    logged in the sentence naming the deal and the field, and one stating it at or below zero anyway
    is refused by the deal, which would otherwise survive NO fixing and price to a silent scalar
    zero, a whole trade vanishing from a book with no error; either is counted once, the template's
    own accumulator beside it priced. BOTH directions, because below zero a `Down_And_Out` is merely
    unbarriered and prices its full strip, so a one-direction fixture scores the hole harmless.

    Killing mutations: the run judging every deal's unstated fields (`Config.unstated()` whole in
    `Calculation.parameters`), which refuses the book; the compile's own judgement dropped, the
    blank skipped on the `TypeError` of `float(None)`; the positive-barrier refusal dropped, the
    negative priced.
    """
    for btype in ('Up_And_Out', 'Down_And_Out'):
        for barrier in (None, 0.0, -1.0):
            job = _template()
            job['Calc']['Deals']['Deals']['Children'].append({'Instrument': {'.Deal': dict(
                _deal_of(job), Reference='ACC2', Barrier_Type=btype, Barrier_Price=barrier)}})
            caplog.clear()
            out = _run(job, tmp_path, f'below{btype}{barrier}')
            rows = out['Results']['mtm']
            assert (out['Stats'].get('Deals Skipped'), rows[rows['Reference'] == 'ACC2'].empty) == (
                1, True) and _mtm(out) != 0.0, (btype, barrier, out['Stats'], rows)
            assert barrier is not None or 'FXAccumulatorOptionDeal ACC2 ACC2: Barrier_Price is required - ' \
                                          'Skipped' in caplog.messages, caplog.messages


def test_a_fixing_dated_today_follows_the_price_factor(tmp_path):
    """A fixing dated ON the base date reads the SIMULATED spot and not a level filed for it,
    which is what makes a sensitivity correct: bumping `FxRate.EUR` has to move that
    fixing's payoff and cannot if the fixing is a constant.

    A VALUE assertion cannot tell the two designs apart - the declared print and the current spot
    are the same number today - so the discriminating statement is the DELTA. One fixing today,
    struck in the money: the deal is worth `N1 * (S - K)` discounted and its spot delta is `N1 * D`
    exactly, where a constant fixing would report ZERO.

    Killing mutation: an observed fixing read detached, a constant level.
    """
    strike, settle_day = 1.05, 3                      # ITM: the OTM leg contributes nothing
    job = _job(greeks='First', Strike_Price=strike, Accumulator_ExpiryDates=[
        [{'.Timestamp': BASE}, {'.Timestamp': _day(settle_day)}]])
    out = _run(job, tmp_path, 'today')
    D = math.exp(-_r_usd(settle_day / DAYS) * settle_day / DAYS)

    value = _mtm(out)
    assert abs(value - N1 * (SPOT - strike) * D) < 1e-6, (value, N1 * (SPOT - strike) * D)

    frame = out['Results']['Greeks_First']
    column = [c for c in frame.columns if c != 'Value'][0]
    index, = [i for i in frame.index if str(i[0]) == 'FxRate.EUR']
    delta = float(frame.loc[index, column])
    assert abs(delta - N1 * D) < 1e-3 * N1 * D, (
        delta, N1 * D, 'the today-fixing does not follow the price factor, so a bump cannot '
                       'reach it and the reported delta is short that whole fixing')


def _long_lag_job(greeks='No', spot=None, sims=1 << 16):
    """The dead-branch document: settlements lag their fixings by MORE than the fixing spacing, so a
    knocked deal carries several fixed-but-unsettled payoffs - the pending head - through every
    reporting row between the knock and the last landing. A live barrier makes the latch fire on
    real paths, which routes those rows through the registration's dead branch."""
    job = _job(greeks=greeks, Barrier_Price=1.18, Accumulator_ExpiryDates=[
        [{'.Timestamp': _day(30 + 20 * i)}, {'.Timestamp': _day(30 + 20 * i + 45)}]
        for i in range(6)])
    job['Calc']['Calculation']['MCMC_Simulations'] = sims
    if spot is not None:
        job['Calc']['MergeMarketData']['ExplicitMarketData'][
            'Price Factors']['FxRate.EUR']['Spot'] = spot
    return job


def _cva_long_lag(gradient='No', spot=None):
    """The long-lag document as a credit Monte Carlo with CVA on: outer rows observe fixings, the
    latch registration carries real dead cells, and the boundary correction scores the knock jumps -
    the only place the dead branch is ever read."""
    job = _long_lag_job(spot=spot, sims=256)
    job['Calc']['Calculation'] = {
        'Object': 'CreditMonteCarlo', 'Base_Date': {'.Timestamp': BASE}, 'Currency': 'USD',
        'Time_grid': '0d 6m(10d)', 'Batch_Size': 1024, 'Simulation_Batches': 4,
        'Random_Seed': 1, 'MCMC_Simulations': 256, 'Deflation_Interest_Rate': 'USD',
        'Credit_Valuation_Adjustment': {
            'Calculate': 'Yes', 'Counterparty': 'CPTY', 'Deflate_Stochastically': 'No',
            'Stochastic_Hazard_Rates': 'No', 'Gradient': gradient}}
    market = job['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Models'] = {'GBMAssetPriceModel.EUR': {'Vol': SIGMA, 'Drift': 0.0}}
    market['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': {'FxRate': 'GBMAssetPriceModel'}, 'modelfilters': {}}}
    market['Price Factors']['SurvivalProb.CPTY'] = {
        'Recovery_Rate': 0.4,
        'Curve': {'.Curve': {'meta': [], 'data': [[0.0, 0.0], [10.0, 0.4]]}}}
    return job


def test_a_knocked_deal_still_carries_its_pending_settlements(tmp_path):
    """The dead branch is NOT zero: a knocked deal keeps the payoffs of fixings it survived whose
    settlements have not landed - the pending head - through every reporting row between the knock
    and the last landing, and only a gradient run reads those cells.

    The DISCRIMINATOR is the `ACCUMULATOR_LATCH` organ: the registration reconstructed at the
    booked flags against the engine's reported rows. With the head carried the residual is float
    roundoff while the head itself is material: head_max 444 on a 1600 profile scale (28%) and the
    residual 7.6e-8 relative, float32 roundoff, so the bound carries 13x.

    Killing mutation: the pending head dropped from the registration - the dead branch zeroed,
    which reconstructs 156 off, nearly 100,000x over the bound.
    """
    import io as _io
    import logging as _logging
    buf, root = _io.StringIO(), _logging.getLogger()
    handler, old = _logging.StreamHandler(buf), root.level
    root.addHandler(handler)
    root.setLevel(_logging.DEBUG)
    try:
        _run(_cva_long_lag(gradient='Yes'), tmp_path, 'aad')
    finally:
        root.removeHandler(handler)
        root.setLevel(old)
    organs = [ln for ln in buf.getvalue().splitlines() if 'ACCUMULATOR_LATCH' in ln]
    assert organs, 'the latch reconstruction logged nothing at DEBUG'
    parse = lambda ln, key: float(ln.split(key + '=')[1].split()[0])
    recon = max(parse(ln, 'recon_max') for ln in organs)
    head = max(parse(ln, 'head_max') for ln in organs)
    ledger = max(parse(ln, 'ledger_max') for ln in organs)
    scale = max(parse(ln, 'scale') for ln in organs)
    assert head > 1e-3 * scale, 'the document must carry a material pending head'
    assert recon < 1e-6 * scale, (recon, head, scale)
    assert ledger < 1e-6 * scale, (ledger, scale)


# --------------------------------------------------------------------------------------------
# THE RECIPROCAL AXIS. LogVar2FJ transports as a MEASURE CHANGE inside its walk
# (`utils.LogVar2FJ.walk`); the documents that read it - the GBM limit, both orientations of one
# accumulator, the TARF's refusal and one inverted credit MC - are read outside the suite.
# --------------------------------------------------------------------------------------------
