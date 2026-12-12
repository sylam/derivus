"""Unified `(index, date, source)` prints fold, calibration archive, and static `Fixings` factor.

Single prints, OHLC bars (`low`, `high`) and bulk print blobs (`file_prints`) all file as one
`fixing_observed` fact and fold through `Lifecycle._observe` into one `(index, date, source)` state,
resolved across sources by `fixings` policy order. `spine.archive` materialises that fold (layering
daily `official_close_declared` blobs) as a content-addressed table and Excel-indexed DataFrame for
`Config.load_archive_frame`.

In valuation and diary compilation, `spine.compiled_job` emits prints as static `Fixings.<index>`
price factors (`bind='value'`), leaving booked deal tables untouched so daily prints move
`values_hash` alone and leave `plan_hash` constant. `Deal.with_fixings` feeds all observed deal
types (including floating-rate `Known_Rates`, double Asians, equity swaps, inflation, and energy
deals), and `Diary._payment_rows` determines plain floating coupons once all their resets fix.
"""

import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import derivus
import test_declared_defaults as book
import test_position_scaling as scaling
from derivus import spine, utils
from derivus.calculation import Diary
from derivus.config import Config, CustomJsonEncoder
from derivus_spine import policy
from derivus_spine.genesis import init_home
from derivus_spine.log import SpineLog
from derivus_spine.projections import archive_at, fixings_at
from derivus_spine.verbs import declare_close

ACTOR = 'desk'


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fresh configured spine home with `DV_SPINE_HOME` and `DV_HOME` isolated."""
    root = tmp_path / 'spine'
    init_home(root, ACTOR)
    monkeypatch.setenv('DV_SPINE_HOME', str(root))
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'dv'))
    monkeypatch.setenv('DV_SPINE_ACTOR', ACTOR)
    return root


def _policy(home_path, sources):
    log = SpineLog(home_path)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': sources})
    finally:
        log.close()


def _mtm(job, reference):
    _, out = derivus.Context().load_json((json.dumps(job, cls=CustomJsonEncoder), 'job')).run_job()
    frame = out['Results']['mtm']
    return float(frame[frame['Reference'] == reference]['Value'].iloc[0])


def test_bulk_prints_bars_and_single_corrections_share_one_fold(home):
    """Bulk `file_prints` blobs, single `fixing_observed` prints, and OHLC `low`/`high` bars all
    file as `fixing_observed` and fold through one `(index, date, source)` state with identical
    `(effective_time, lsn)` supersession, source priority, and validation (`low <= value <= high`,
    positive prices).

    Killing mutations: `Lifecycle.apply` ignoring `'blob'` bodies; dropping `'low'`/`'high'` in
    `fixings_at`; skipping bar bounds or positive-price checks in `file_prints`.
    """
    _policy(home, {'EquityPrice.EQ': ['EXCHANGE', 'VENDOR'], 'FxRate.EUR': ['ECB']})
    ctx = derivus.Context()

    # Bulk filing from VENDOR with OHLC bars
    rec = ctx.file_prints('VENDOR', [
        {'index': 'EquityPrice.EQ', 'date': '2024-06-25', 'value': 101.0, 'low': 99.5, 'high': 103.0},
        {'index': 'EquityPrice.EQ', 'date': '2024-06-26', 'value': 102.0, 'low': 100.0, 'high': 104.5},
        {'index': 'FxRate.EUR', 'date': '2024-06-25', 'value': 1.24},
    ], effective_time='2024-06-26T17:00:00.000000Z')
    assert rec['event_type'] == 'fixing_observed'

    # Higher-priority EXCHANGE single print overrides VENDOR on 2024-06-26
    ctx.apply_lifecycle('fixing_observed', {
        'index': 'EquityPrice.EQ', 'date': '2024-06-26', 'source': 'EXCHANGE',
        'value': 102.5, 'low': 100.5, 'high': 105.0,
    }, effective_time='2024-06-26T17:30:00.000000Z')

    # Later bulk correction from VENDOR on 2024-06-25 supersedes the earlier VENDOR bar
    ctx.file_prints('VENDOR', [
        {'index': 'EquityPrice.EQ', 'date': '2024-06-25', 'value': 101.25, 'low': 99.75, 'high': 103.25},
    ], effective_time='2024-06-26T18:00:00.000000Z')

    # Backdated VENDOR print behind 18:00 must NOT supersede 101.25
    ctx.apply_lifecycle('fixing_observed', {
        'index': 'EquityPrice.EQ', 'date': '2024-06-25', 'source': 'VENDOR',
        'value': 98.0, 'low': 97.0, 'high': 99.0,
    }, effective_time='2024-06-26T17:15:00.000000Z')

    log = SpineLog(home)
    try:
        resolved = fixings_at(log, indices={'EquityPrice.EQ'})
        assert resolved[('EquityPrice.EQ', '2024-06-25')]['value'] == 101.25
        assert resolved[('EquityPrice.EQ', '2024-06-25')]['low'] == 99.75
        assert resolved[('EquityPrice.EQ', '2024-06-25')]['high'] == 103.25
        assert resolved[('EquityPrice.EQ', '2024-06-25')]['source'] == 'VENDOR'
        assert resolved[('EquityPrice.EQ', '2024-06-26')]['value'] == 102.5
        assert resolved[('EquityPrice.EQ', '2024-06-26')]['high'] == 105.0
        assert resolved[('EquityPrice.EQ', '2024-06-26')]['source'] == 'EXCHANGE'

        # Bars feed `utils.bars_touched` directly
        bars = [(resolved[('EquityPrice.EQ', d)]['low'], resolved[('EquityPrice.EQ', d)]['high'])
                for d in ('2024-06-25', '2024-06-26')]
        assert utils.bars_touched(bars, 104.75, barrier_up=True) is True
        assert utils.bars_touched(bars, 106.0, barrier_up=True) is False
    finally:
        log.close()

    # Invalid bar bounds and non-positive prices are refused before landing
    with pytest.raises(spine.SpineRefused):
        ctx.file_prints('VENDOR', [
            {'index': 'EquityPrice.EQ', 'date': '2024-06-27', 'value': 100.0, 'low': 101.0}])
    with pytest.raises(spine.SpineRefused):
        ctx.file_prints('VENDOR', [
            {'index': 'EquityPrice.EQ', 'date': '2024-06-27', 'value': 100.0, 'low': -1.0}])


def test_archive_materialises_prints_and_official_closes_into_calibration_frame(home):
    """`spine.archive` materialises the prints fold over a date window, layers daily
    `official_close_declared` blobs without overwriting higher-priority prints, produces a
    deterministic content hash, and loads straight into `Config.load_archive_frame`.

    Killing mutations: `archive_at` ignoring `official_close_declared` blobs, overwriting prints
    with closes, or returning non-Excel-int index rows.
    """
    _policy(home, {'EquityPrice.EQ': ['EXCHANGE']})
    ctx = derivus.Context()
    ctx.file_prints('EXCHANGE', [
        {'index': 'EquityPrice.EQ', 'date': '2024-06-25', 'value': 100.5, 'low': 99.0, 'high': 102.0},
        {'index': 'EquityPrice.EQ', 'date': '2024-06-26', 'value': 101.5},
    ])

    log = SpineLog(home)
    try:
        # Official close on 2024-06-26 adds FxRate.EUR while keeping EXCHANGE's EquityPrice.EQ print;
        # official close on 2024-06-27 grows the archive by one day with no vendor print file.
        close_26 = json.dumps({'EquityPrice.EQ': {'Spot': 999.0}, 'FxRate.EUR': {'Spot': 1.24}}).encode()
        close_27 = json.dumps({'EquityPrice.EQ': {'Spot': 103.0}, 'FxRate.EUR': {'Spot': 1.26}}).encode()
        declare_close(log, ACTOR, 'official', close_26, date='2024-06-26')
        declare_close(log, ACTOR, 'official', close_27, date='2024-06-27')
        direct = archive_at(log, from_date='2024-06-25', to_date='2024-06-27')
    finally:
        log.close()

    arch = spine.archive(from_date='2024-06-25', to_date='2024-06-27')
    assert arch['hash'] == direct['hash']
    assert arch['dates'] == ['2024-06-25', '2024-06-26', '2024-06-27']
    frame = arch['frame']
    d26 = (pd.Timestamp('2024-06-26') - utils.excel_offset).days
    d27 = (pd.Timestamp('2024-06-27') - utils.excel_offset).days
    # Prints win over official closes on the same cell; closes fill missing cells/days
    assert frame.loc[d26, 'EquityPrice.EQ'] == 101.5
    assert frame.loc[d26, 'FxRate.EUR'] == 1.24
    assert frame.loc[d27, 'EquityPrice.EQ'] == 103.0
    assert frame.loc[d27, 'FxRate.EUR'] == 1.26

    cfg = Config()
    cfg.load_archive_frame(frame)
    assert 'EquityPrice.EQ' in cfg.archive_columns
    assert 'EquityPrice.EQ,low' in cfg.archive_columns['EquityPrice.EQ']
    assert pd.api.types.is_numeric_dtype(cfg.archive.index)


def test_fixings_factor_keeps_plan_hash_constant_and_prices_all_families_bit_identical(home):
    """Static `Fixings.<index>` factors leave booked deals untouched, keep `plan_hash` constant
    across daily prints (moving `values_hash` alone), share one print across two deals on the same
    index, and match hand-typed inline fixings BIT-FOR-BIT across double Asian, equity swap,
    floating-rate swap, FRA, and floating cashflow list deals.

    Killing mutations: `Fixings.Values` missing `bind='value'` (moves `plan_hash`), or any family
    ignoring `Fixings.<index>` in `Deal.with_fixings`.
    """
    # 1. Constant plan_hash across Day 0 -> Day 1 -> Day 2 on a pair of deals sharing FxRate.EUR
    _policy(home, {'FxRate.EUR': ['ECB'], 'InterestRate.USD-PROJ': ['SOFR'], 'EquityPrice.EQ': ['EXCHANGE']})
    base_job = scaling.document(scaling.FAMILIES['fx'])
    dasn = next(n for _, n in derivus.schema.walk_job_deals(derivus.schema.job_children(base_job))
                if n['Instrument']['.Deal'].get('Object') == 'FXDiscreteExplicitDoubleAsianOption')
    past_day = pd.Timestamp(book.WORLD_BASE) - pd.DateOffset(days=10)
    past_iso = past_day.strftime('%Y-%m-%d')
    d_block = copy.deepcopy(dasn['Instrument']['.Deal'])
    d_block['Sampling_Data_1'] = [[{'.Timestamp': past_iso}, 0.0, 1.0]] + d_block['Sampling_Data_1']
    pair_job = copy.deepcopy(base_job)
    d_block2 = copy.deepcopy(d_block)
    d_block2['Reference'] = 'FXDASN_2'
    pair_job['Calc']['Deals']['Deals']['Children'] = [
        {'Instrument': {'.Deal': d_block}},
        {'Instrument': {'.Deal': d_block2}},
    ]

    compiled_0 = spine.compiled_job(pair_job)
    ctx_0 = derivus.Context().load_json((json.dumps(compiled_0), 'd0'))

    ctx = derivus.Context()
    ctx.apply_lifecycle('fixing_observed', {'index': 'FxRate.EUR', 'date': past_iso,
                                            'source': 'ECB', 'value': 1.28})
    compiled_1 = spine.compiled_job(pair_job)
    ctx_1 = derivus.Context().load_json((json.dumps(compiled_1), 'd1'))

    ctx.apply_lifecycle('fixing_observed', {'index': 'FxRate.EUR', 'date': past_iso,
                                            'source': 'ECB', 'value': 1.31})
    compiled_2 = spine.compiled_job(pair_job)
    ctx_2 = derivus.Context().load_json((json.dumps(compiled_2), 'd2'))

    assert ctx_0.plan_hash() == ctx_1.plan_hash() == ctx_2.plan_hash()
    assert len({ctx_0.values_hash(), ctx_1.values_hash(), ctx_2.values_hash()}) == 3

    # Both deals on FxRate.EUR agree identically with hand-typed 1.31
    hand_dasn = copy.deepcopy(pair_job)
    for node in hand_dasn['Calc']['Deals']['Deals']['Children']:
        node['Instrument']['.Deal']['Sampling_Data_1'][0][1] = 1.31
    assert _mtm(compiled_2, d_block['Reference']) == _mtm(hand_dasn, d_block['Reference'])
    assert _mtm(compiled_2, 'FXDASN_2') == _mtm(compiled_2, d_block['Reference'])

    # 2. Floating-rate SwapInterestDeal: Fixings.InterestRate.USD fills Known_Rates AND determines
    #    the fixed coupon in the Diary!
    rates_job = scaling.document(scaling.FAMILIES['rates'])
    swap_node = copy.deepcopy(next(
        n for _, n in derivus.schema.walk_job_deals(derivus.schema.job_children(rates_job))
        if n['Instrument']['.Deal'].get('Object') == 'SwapInterestDeal'))
    s_deal = swap_node['Instrument']['.Deal']
    s_ref = s_deal['Reference']
    # Season the swap by 1 month so its first reset fixed before BASE
    eff = pd.Timestamp(book.WORLD_BASE) - pd.DateOffset(months=1)
    s_deal['Effective_Date'] = {'.Timestamp': eff.strftime('%Y-%m-%d')}
    s_deal['Known_Rates'] = None
    swap_job = copy.deepcopy(rates_job)
    swap_job['Calc']['Deals']['Deals']['Children'] = [swap_node]

    # Before the fixing arrives: first floating payment is undetermined
    c_before = derivus.Context().load_json((json.dumps(spine.compiled_job(swap_job)), 'sb'))
    d_before = [r for r in spine.diary(c_before) if r['kind'] == Diary.PAYMENT and r['leg'] == 'FloatCashflows']
    assert d_before[0]['determined'] is False and d_before[0]['amount'] is None

    # File the fixing rate (6.25%) for the first reset date
    first_reset = min(r['due_date'] for r in spine.diary(c_before) if r['kind'] == Diary.FIXING)
    ctx.apply_lifecycle('fixing_observed', {'index': 'InterestRate.USD-PROJ', 'date': first_reset,
                                            'source': 'SOFR', 'value': 6.25})
    swap_compiled = spine.compiled_job(swap_job)

    # Bit-identical MTM against hand-authored Known_Rates
    swap_hand = copy.deepcopy(swap_job)
    swap_hand['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']['Known_Rates'] = {
        '.DateList': [[{'.Timestamp': first_reset}, 6.25]]}
    assert _mtm(swap_compiled, s_ref) == _mtm(swap_hand, s_ref)

    # First floating coupon is now DETERMINED with exact non-zero amount; later coupons stay undetermined
    c_after = derivus.Context().load_json((json.dumps(swap_compiled), 'sa'))
    d_after = [r for r in spine.diary(c_after) if r['kind'] == Diary.PAYMENT and r['leg'] == 'FloatCashflows']
    assert d_after[0]['determined'] is True and d_after[0]['amount'] is not None and d_after[0]['amount'] != 0.0
    assert any(r['determined'] is False for r in d_after[1:])
    exported = spine.export_settlements([d_after[0]], 'a' * 64, d_after[0]['due_date'])
    assert len(exported['rows']) == 1 and exported['rows'][0]['amount'] == pytest.approx(d_after[0]['amount'])


def _prints(day, value):
    """A `Fixings` factor block holding one print."""
    return {'Values': {'.DateList': [[{'.Timestamp': day.strftime('%Y-%m-%d')}, value]]}}


def test_a_print_sheet_returning_to_earlier_content_stands_again(home):
    """A bulk sheet is keyed as a single print is: filed twice running it is one fact, and filed
    again after a correction replaced it, it is a new fact over the correction and its levels
    stand again.

    Killing mutation: `verbs.apply_lifecycle` appending a sheet without `keyed`, so the writer
    coalesces the return onto the first filing and the correction stays in force.
    """
    _policy(home, {'EquityPrice.EQ': ['VENDOR']})
    ctx = derivus.Context()

    def file(value):
        return ctx.file_prints('VENDOR', [
            {'index': 'EquityPrice.EQ', 'date': '2024-06-25', 'value': value}])['lsn']

    def in_force():
        return spine.fixings(indices={'EquityPrice.EQ'})[('EquityPrice.EQ', '2024-06-25')]['value']

    first = file(101.0)
    assert file(101.0) == first, 'a sheet filed twice running is two facts'
    assert file(102.0) > first and in_force() == 102.0
    assert file(101.0) > first, 'the return to the first sheet was coalesced onto it'
    assert in_force() == 101.0


def test_a_print_is_the_price_an_equity_swap_leg_states_on_its_own_row():
    """An equity swap leg reads a `Fixings` print as the price typed on its `Equity_Known_Prices`
    row, bit for bit, and a print over a row the deal states replaces its price alone.

    Killing mutation: `Deal.with_fixings` writing the print as a row of one value, which the leg
    unpacks as a price and an FX rate, so it is skipped.
    """
    past = pd.Timestamp(book.WORLD_BASE) - pd.DateOffset(days=30)
    leg = dict(book.EQUITY_LEG, Effective_Date=past)

    def job(price=None, printed=None):
        deal = leg if price is None else dict(leg, Equity_Known_Prices={
            '.DateEqualList': [[{'.Timestamp': past.strftime('%Y-%m-%d')}, price, 1.0]]})
        document = json.loads(json.dumps(book.book([deal]), cls=CustomJsonEncoder))
        if printed is not None:
            document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
                'Fixings.EquityPrice.EQ'] = _prints(past, printed)
        return document

    typed = _mtm(job(price=100.0), leg['Reference'])
    assert _mtm(job(printed=100.0), leg['Reference']) == typed
    assert _mtm(job(price=90.0, printed=100.0), leg['Reference']) == typed
    assert _mtm(job(price=90.0), leg['Reference']) != typed


def test_a_barrier_a_print_knocks_in_announces_what_the_level_typed_on_it_does():
    """A discrete barrier option a `Fixings` print knocks in is the vanilla option it became, as
    where the level is typed on its own `Barrier_Dates` row: the same mark bit for bit and the
    same diary rows, its expiry and its payment.

    Killing mutation: `instruments.became` naming the copy `Deal.with_fixings` made as what it
    resolved from, so the diary finds no compile under the booked deal and announces one
    unreadable row.
    """
    past = pd.Timestamp(book.WORLD_BASE) - pd.DateOffset(days=10)
    family = scaling.FAMILIES['equity']
    deal = next(deal for deal in family.DEALS if deal['Reference'] == 'EQKO')

    def job(observed):
        return scaling.document(SimpleNamespace(
            DEALS=[dict(deal, Barrier_Type='Down_And_In', Barrier_Dates=[[past, observed]])],
            CONFIGURATION=family.CONFIGURATION, FACTORS=family.FACTORS))

    def announced(document):
        context = derivus.Context().load_json((json.dumps(document), 'knock'))
        return [(row['kind'], row['due_date'], row['state']) for row in spine.diary(context)]

    typed, printed = job(deal['Barrier_Price'] / 2), job('')
    printed['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'Fixings.EquityPrice.EQ'] = _prints(past, deal['Barrier_Price'] / 2)
    assert _mtm(printed, 'EQKO') == _mtm(typed, 'EQKO')
    assert {kind for kind, _, _ in announced(typed)} >= {Diary.EXPIRY, Diary.PAYMENT}
    assert announced(printed) == announced(typed)


B, E = book.WORLD_BASE, book.WORLD_EXPIRY
DAY, WEEK, MONTH, YEAR = (pd.DateOffset(days=1), pd.DateOffset(days=7), pd.DateOffset(months=1),
                          pd.DateOffset(years=1))
FIRST_ROW = ('Cashflows', 'Items', 0)

#: One row a field `Deal.with_fixings` fills: the trial `family`'s deal `reference` valued on `base`,
#: the `level` its `index` printed on `day`, the cells `{path: value}` stating it on the deal and
#: those leaving it unstated, and the refusal a deal fed no print raises where it must be stated.
FED = [
    # a week past its expiry and paid a month after it, the option's level is its expiry's print
    ('core', 'EQO', E + WEEK, 'EquityPrice.EQ', E, 90.0,
     {('Settlement_Date',): E + MONTH, ('Price_Fixing',): [[E, 90.0]]},
     {('Settlement_Date',): E + MONTH}, utils.UnpriceableSchedule),
    # a rate is printed in percent and typed as the wire spells a percent
    ('core', 'FRA', B + 4 * MONTH, 'InterestRate.USD-PROJ', B + 3 * MONTH, 5.1,
     {('Use_Known_Rate',): 'Yes', ('Known_Rate',): {'.Percent': 5.1}}, {}, None),
    ('core', 'FLOAT', E + MONTH, 'InterestRate.USD-PROJ', E, 5.1,
     {FIRST_ROW + ('Resets', 0, -2): 'Yes', FIRST_ROW + ('Resets', 0, -1): {'.Percent': 5.1}},
     {}, None),
    ('equity_swaps', 'EQSL', B, 'EquityPrice.EQ', B - MONTH, 97.0,
     {FIRST_ROW + ('Known_Start_Price',): 97.0}, {FIRST_ROW + ('Known_Start_Price',): 0.0}, None),
    ('rates', 'LINKER', B, 'InflationRate.INFL', B - YEAR, 104.0,
     {FIRST_ROW + ('Base_Reference_Value',): 104.0},
     {FIRST_ROW + ('Base_Reference_Value',): 0.0}, None),
    ('commodity', 'FUEL_FLOAT', B + 3 * MONTH, 'ReferencePrice.FUEL', B + 3 * MONTH - DAY, 83.5,
     {('Payments', 'Items', 0, 'Realized_Average'): 83.5}, {}, None),
    ('commodity', 'FUEL_OPT', B + 4 * MONTH + 2 * WEEK, 'ReferencePrice.FUEL', B + 4 * MONTH, 85.0,
     {('Realized_Average',): 85.0}, {}, None),
]


@pytest.mark.parametrize('fed', FED, ids=[fed[1] for fed in FED])
def test_a_print_is_the_level_a_deal_types_on_its_own_field(fed):
    """A `Fixings` print on or before the base date is the level typed on the deal's own field,
    bit for bit, for every kind `FED` holds: an option's expiry print, an FRA's known rate, a
    floating list's reset rate, a swaplet's start price, a linker's base index level, and an energy
    leg's and an energy option's realised average. And the print is read: the deal fed none marks
    off the market, or refuses by name where its level must be stated.

    Killing mutation: `Deal.with_fixings` dropping that type's branch, so the printed document
    reads as the unfed one: another mark, or the refusal.
    """
    family, reference, base, index, day, level, typed, unstated, refused = fed
    trial = scaling.FAMILIES[family]
    booked = next(deal for deal in trial.DEALS if deal['Reference'] == reference)

    def job(cells, printed=False):
        deal = copy.deepcopy(booked)
        for path, value in cells.items():
            held = deal
            for key in path[:-1]:
                held = held[key]
            held[path[-1]] = value
        document = scaling.document(SimpleNamespace(
            DEALS=[deal], CONFIGURATION=trial.CONFIGURATION, FACTORS=trial.FACTORS))
        market = document['Calc']['MergeMarketData']['ExplicitMarketData']
        document['Calc']['Calculation']['Base_Date'] = market['System Parameters']['Base_Date'] = {
            '.Timestamp': base.strftime('%Y-%m-%d')}
        if printed:
            market['Price Factors']['Fixings.' + index] = _prints(day, level)
        return document

    marked = _mtm(job(unstated, printed=True), reference)
    assert marked == _mtm(job(typed), reference)
    if refused:
        with pytest.raises(refused):
            _mtm(job(unstated), reference)
    else:
        assert _mtm(job(unstated), reference) != marked


def test_a_scenario_moving_a_print_is_refused_and_one_restating_it_changes_nothing():
    """An equity swap leg valued on scenarios: one stating its start print at another level is
    refused by name, a print minting no leaf a scenario writes, and one restating it where it
    stands reports the base value.

    Killing mutation: `Fixings.current_value` reading no print, so a moved print compares as the
    standing one and its column is the base value.
    """
    past = pd.Timestamp(book.WORLD_BASE) - pd.DateOffset(days=30)
    leg = dict(book.EQUITY_LEG, Effective_Date=past)

    def valued(level):
        document = json.loads(json.dumps(book.book([leg]), cls=CustomJsonEncoder))
        document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
            'Fixings.EquityPrice.EQ'] = _prints(past, 100.0)
        document['Calc']['Calculation'].update(Object='ScenarioValuation', Scenarios=[
            {'Fixings.EquityPrice.EQ': _prints(past, level)}])
        _, out = derivus.Context().load_json((json.dumps(document), 'job')).run_job()
        return out['Results']['mtm']

    with pytest.raises(ValueError, match='a scenario moves Fixings.EquityPrice.EQ'):
        valued(90.0)
    rows = valued(100.0)
    row = rows[rows['Reference'] == leg['Reference']].iloc[0]
    assert row[0] == row['Value'] != 0.0
