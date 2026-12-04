"""Is a quote a VALUE now, and is it one for every family by the same rule?

`Market Prices` used to be wholly plan-side, so a vol tick moved `plan_hash` and left `values_hash`
alone. The split is now `schema.MARKET_QUOTE_VALUES`: per quote row the mid, its two-way sides and
its `Timestamp` are values, and every other key of the row and everything on the block is
structure. One declaration, read by four call sites, and these gates hold them to it.

WHICH TABLE IS THE QUOTE TABLE is DERIVED rather than listed: `schema.MARKET_QUOTE_CONTAINERS`
holds a table when its row declares all four value keys, so a family joins the value plane by
DECLARING the columns rather than by being named somewhere.

The rule is applied UNIFORMLY. Three of the eight declared families have an EMPTY values half and
a tick on them is still a new plan - not an exemption per family, but what the one rule says about
a block whose rows declare no value keys, asserted here BY NAME so a family that later declares
them cannot arrive unpartitioned.

THE EMITTED HEADER IS ITS FAMILY'S DECLARATION, held here for EVERY family that authors a block
off a surface: `fx_surface_block` is inherited, so a field one family declares and another does not
is a line the header must not carry unconditionally - which is how a `KeyError` on the panel count
reached the family that inverts nothing.

THE LADDER IS THE BOOK'S DIAL. Its rungs, delta pillars, clock and contract floor are declared
fields read off the family's `Bootstrapper Configuration` entry, so a caller holding none emits the
declared ladder and one holding an entry emits the entry's - both held here, on the thin fixture
where the floor decides.

The projection DROPS the four keys where `partition_factor` shadows a value to `None`, which is the
tick guard's own ruling read back: a pillar that starts or stops being quoted two-sided is the same
node of the same plan.

ONE WIRE SPELLING PER TOKEN is the last section, where `.DateOffset` lands: `CustomJsonEncoder`
writes a STRING and `Config.parse_json` wanted a kwargs DICT, so a block this engine wrote could
not be read back by one of its own two decoders. Both read the string now.

Every block here is real: the ZAR strip `test_interest_rate_prices` authors, the CDS quotes
`test_credit_prices` authors, the breakevens `test_inflation_prices` authors, the USDZAR smile `derivus_bloomberg` normalises, and the option
ladder the engine EMITS off the surface that smile builds. The two families with no fixture are held to their own declarations, which is the
stronger statement: a family declaring no `Points` field has no block with a values half.
"""
import copy
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import pytest

import derivus
from derivus import bootstrappers, schema
from derivus.bootstrappers import LogVar2FJModelParameters
from derivus.config import Config, CustomJsonEncoder
from derivus.schema import update_market_quote

from rates_world import BASE as RATES_BASE
from test_interest_rate_prices import authored_world
from test_credit_prices import block as credit_block
from test_inflation_prices import block as inflation_block
from test_quote_propagation import BLOCK as ZAR_BLOCK, bootstrapped, market, run, with_deals
from test_service import (CLIENT, FACTORS, FX_OPTION, JSON, desk, desk_smile, dump,  # noqa: F401
                          fx_vol_quotes, job)
from test_declared_defaults import CALENDARS

FX_BLOCK = 'FXVolPrices.USD.ZAR'
LV_BLOCK = 'LogVar2FJModelPrices.ZAR'

#: `emit_market_prices`' own predicate, so a family arriving with no row below fails the first
#: gate rather than partitioning silently.
FAMILIES = {cls.__dict__['market_factor_type']: cls
            for cls in vars(bootstrappers).values()
            if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)
            and 'market_factor_type' in cls.__dict__}

#: Where each family's quotes live, BY NAME. Five of these tables carry the value plane; the other
#: three have an empty values half and stay wholly plan-side, which is the one rule and not three
#: exceptions to it.
QUOTE_CONTAINER = {'CSForwardPriceModelPrices': 'Energy_Futures_Options',
                   'FXVolPrices': 'Points',
                   'GBMAssetPriceTSModelPrices': None,
                   'HullWhite2FactorModelPrices': 'Instrument_Definitions',
                   'InflationRatePrices': 'Points',
                   'InterestRatePrices': 'Points',
                   'LogVar2FJModelPrices': 'European_Options',
                   'SurvivalProbPrices': 'Points'}

#: Spelled here rather than read off `schema.MARKET_QUOTE_CONTAINERS`: the derivation is what these
#: gates hold, so asking it which families it covers would be asking the answer to grade itself.
VALUE_PLANE = ('European_Options', 'Points')

_BLOCKS = {}


def canonical(obj):
    """The encoder every hash in the engine is taken through, so a round trip surviving it is
    byte-identical where it counts whatever order the keys came back in."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), cls=CustomJsonEncoder)


def loaded(market_prices, deals=None):
    """A `Context` over a real job carrying `market_prices`, posted as text and rebuilt by the
    decoder, so the blocks these gates hash are the ones a job holds."""
    document = job(sections={'Bootstrapper Configuration': {'FXVol': {}},
                             'Market Prices': market_prices})
    return derivus.Context().load_json((dump(document), 'partition'))


#: The families that author a block off a built surface, and so are held to `fx_surface_block`'s
#: declaration-driven header as well as to the partition.
SURFACE_FAMILIES = (LogVar2FJModelParameters,)


def family_blocks():
    """One REAL block per declared family, built once and handed out as a DEEP COPY - a cached live
    reference is a fixture the session can edit.

    Five come from fixtures the suite already builds. The other three have no fixture in this repo;
    what stands for them is their own declarations completed by `schema.declared_defaults`, which
    is the stronger statement: none declares a `Points` field, so no block of them can carry a
    values half.

    Each fixture's row count is asserted HERE, so one arriving empty fails at the source instead of
    turning a refusal gate vacuous - a row-count refusal over zero rows asserts nothing and passes.
    """
    if not _BLOCKS:
        market_prices, _, _ = authored_world('zar')
        _BLOCKS['InterestRatePrices'] = market_prices[ZAR_BLOCK]
        _BLOCKS['FXVolPrices'] = fx_vol_quotes()[FX_BLOCK]
        _BLOCKS['SurvivalProbPrices'] = credit_block(('Par_Spread', 'Upfront') * 2)
        _BLOCKS['InflationRatePrices'] = inflation_block()

        # the smile a desk posts, bootstrapped into the surface every ladder is authored off
        surface = loaded(desk_smile()).current_cfg
        surface.bootstrap()
        assert 'FXVol.USD.ZAR' in surface.params['Price Factors'], 'the surface did not build'
        for family in SURFACE_FAMILIES:
            _BLOCKS[family.market_factor_type] = family.fx_surface_block(
                'USD.ZAR', surface.params['Price Factors'], surface.params['System Parameters'],
                surface.params['Price Factor Interpolation'], surface.holidays)[1]

        # everything standing here came from a fixture; the three completed from declarations
        # carry an empty table by construction
        for name in sorted(_BLOCKS):
            assert len(_BLOCKS[name]['instrument'].get(QUOTE_CONTAINER[name]) or []) > 1, (
                '{}: the fixture reached this file with no quotes in {} - every gate below would '
                'be measuring an empty table'.format(name, QUOTE_CONTAINER[name]))

        for name, cls in FAMILIES.items():
            _BLOCKS.setdefault(name, {'instrument': schema.declared_defaults(cls, {})})
    return copy.deepcopy(_BLOCKS)


def test_the_ladder_is_the_entrys_and_the_contract_floor_is_a_declared_lever():
    """THE LADDER IS A DIAL A BOOK STATES. Handed no `Bootstrapper Configuration` entry
    `fx_surface_block` authors the family's DECLARED ladder; handed one it authors the entry's,
    the contract floor included.

    Measured on the thin FX fixture - two expiries, where the rungs collapse. At one delta pillar
    instead of the two LogVar2FJ declares, its fourteen rungs land on SIX distinct contracts: under
    the eight this family declares, which refuses BY NAME with both numbers in the message, and
    exactly the six the plain option family declares, which a book may state in the section and be
    fitted at.

    MUTANT: the floor read off the declaration rather than the entry leaves the second reading
    refusing; the ladder read off the declaration leaves the first emitting twenty-two rungs.

    Killing mutation: the book's ladder entry unread.
    """
    surface = loaded(fx_vol_quotes()).current_cfg
    surface.bootstrap()
    author = lambda section: LogVar2FJModelParameters.fx_surface_block(
        'USD.ZAR', surface.params['Price Factors'], surface.params['System Parameters'],
        surface.params['Price Factor Interpolation'], surface.holidays, None, section)

    full = author(None)[1]['instrument']['European_Options']
    assert len(full) == 22, 'no entry is the declared ladder: 6 ATM plus 4 wings at 2 pillars'

    thin = {'Wing_Pillars': '0.25'}
    with pytest.raises(ValueError, match='collapses onto 6 distinct contracts') as refused:
        author(thin)
    assert 'at least 8 distinct contracts' in str(refused.value), 'the floor is not in the refusal'

    rows = author(dict(thin, Minimum_Contracts=6))[1]['instrument']['European_Options']
    assert len(rows) == 14, 'the entry\'s one pillar, not the declared two'
    assert len({(row['Expiry_Date'], row['Strike']) for row in rows}) == 6


def test_the_surface_blocks_forward_is_the_priced_forward_at_every_pillar():
    """The forward a block authored off the surface is fitted at is the forward an `FXOptionDeal`
    on the pair is priced at in the same job: the rand at 7% against the dollar's 2%, carried
    between spot dates two Johannesburg days on from the base date and from each pillar, rolled
    onto a New York business day, so the Tuesday before Independence Day settles on the Friday.
    Read off deals deep in the money on a curve at zero, whose mark is the forward less the
    strike, to 1e-12. Each strike the block is authored at sits off that forward as it sits off
    the weekdays' one.

    Killing mutations: the fit counting Monday to Friday, the one-month pillar 1.4e-4 low; the
    block's strikes placed off the weekdays' forward, 1.4e-4 off it.
    """
    from derivus import run_baseval, utils

    flat = lambda rate: utils.Curve([], [[0.0, rate], [5.0, rate]])
    factors = dict(FACTORS, **{
        'InterestRate.ZAR': dict(FACTORS['InterestRate.ZAR'], Curve=flat(0.07)),
        'InterestRate.ZERO': dict(FACTORS['InterestRate.USD'], Curve=flat(0.0)),
        'FxRate.ZAR': dict(FACTORS['FxRate.ZAR'], Holiday_Calendar='Johannesburg'),
        'FxRate.USD': dict(FACTORS['FxRate.USD'], Holiday_Calendar='New York')})
    base = pd.Timestamp('2024-07-02')

    def world(deals):
        document = job(deals, factors, sections={
            'Bootstrapper Configuration': {'FXVol': {}}, 'Market Prices': desk_smile()}, Base_Date=base)
        document['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters']['Base_Date'] = base
        document['Calc']['CalendDataFile'] = CALENDARS
        return derivus.Context().load_json((dump(document), 'surface-forward')).current_cfg

    surface = world(())
    surface.bootstrap()
    # the weekdays' world: both names held as Locations of weekends alone
    plain_days = Config().parse_calendar_file(None, '<Calendars>{}</Calendars>'.format(''.join(
        '<Calendar Location="{}" Weekends="Saturday and Sunday" Holidays=""/>'.format(location)
        for location in ('Johannesburg', 'New York'))))
    (name, block), (_, weekdays) = (LogVar2FJModelParameters.fx_surface_block(
        'USD.ZAR', surface.params['Price Factors'], surface.params['System Parameters'],
        surface.params['Price Factor Interpolation'], calendars) for calendars in (surface.holidays, plain_days))
    instrument = block['instrument']
    expiries = sorted({row['Expiry_Date'] for row in instrument['European_Options']})
    config = world([dict(FX_OPTION, Reference=str(expiry.date()), Strike_Price=0.01,
                         Underlying_Amount=1.0, Discount_Rate='ZERO', Expiry_Date=expiry, Delivery_Date=expiry)
                    for expiry in expiries])
    config.bootstrap()
    params = config.params
    family = bootstrappers.construct_bootstrapper('LogVar2FJModelParameters', {})

    def forwards(calendars):
        resolved, spot, convention = LogVar2FJModelParameters.resolve_block(
            name, instrument, params['Price Factors'], params['Price Factor Interpolation'],
            params['System Parameters'], calendars)
        return {option['Expiry_Date']: forward for option, _, _, _, forward, _, _, _, _
                in family.prepare_quotes(params['System Parameters'], instrument, resolved, spot, convention)}

    fitted, plain = forwards(config.holidays), forwards(plain_days)
    assert fitted != plain, 'the holiday moved no forward'
    frame = run_baseval(config)[1]['Results']['mtm']
    for expiry in expiries:
        implied = float(frame[frame['Reference'] == str(expiry.date())]['Value'].iloc[0]) + 0.01
        assert fitted[expiry] == pytest.approx(implied, rel=1e-12), (expiry, fitted[expiry], implied)
    for row, other in zip(instrument['European_Options'], weekdays['instrument']['European_Options']):
        expiry = row['Expiry_Date']
        assert row['Strike'] / fitted[expiry] == pytest.approx(other['Strike'] / plain[expiry], rel=1e-14), row


# ---------------------------------------------------------------------------------------------
# The projection - one rule, every family, and its exact inverse
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('family', sorted(QUOTE_CONTAINER))
def test_every_family_partitions_by_the_one_rule_and_round_trips_exactly(family):
    """ROUND TRIP per family: `apply_market_values(*partition_market_price(b))` re-encodes
    byte-identically through the encoder `content_hash` takes every hash through.

    The second half is the UNIFORMITY claim, stated in each family's own table. A family whose
    quote row declares the four value keys has a values half with one entry per row; a family whose
    row does not has an EMPTY one, asserted BY NAME because "this family has no values half" is a
    statement about the rule rather than a gap in it. The enumeration is the engine's own, so
    neither a family growing a declared quote table nor one dropping it can pass silently.

    Killing mutation: value keys shadowed to None rather than dropped.
    """
    assert set(FAMILIES) == set(QUOTE_CONTAINER), (
        'a family arrived or left without this enumeration moving: {}'.format(
            set(FAMILIES) ^ set(QUOTE_CONTAINER)))
    container = QUOTE_CONTAINER[family]
    block = family_blocks()[family]
    structural, values = schema.partition_market_price(block)

    assert canonical(schema.apply_market_values(structural, values)) == canonical(block), (
        '{}: the partition is not invertible'.format(family))
    if container in VALUE_PLANE:
        assert schema.quote_rows(block['instrument'])[0] == container, (
            '{}: the partition found its quotes somewhere other than {}'.format(family, container))
        assert len(values) == len(block['instrument'][container]), (
            '{}: the values half does not line up row for row'.format(family))
        assert all('Quoted_Market_Value' in row for row in values), (
            '{}: a quoted row reached the values half without its mid'.format(family))
        assert not any(set(row) - set(schema.MARKET_QUOTE_VALUES) for row in values), (
            '{}: something structural is on the values side'.format(family))
        # a PARTITION, not two overlapping projections: every key on exactly one side of the line,
        # which is what makes the round trip above an identity rather than a merge
        assert all(set(row).isdisjoint(kept) and set(row) | set(kept) == set(point)
                   for row, kept, point in zip(values, structural['instrument'][container],
                                               block['instrument'][container])), (
            '{}: the two halves do not partition the row'.format(family))
    else:
        assert values == [], (
            '{}: quotes live in {}, whose row declares no value keys, so this family has no values '
            'half - and has one'.format(family, container))
        assert schema.quote_rows(block['instrument']) == (None, None), (
            '{}: {} reached the value plane without declaring the value columns'.format(
                family, container))
        assert canonical(structural) == canonical(block), (
            '{}: a wholly plan-side family lost something to the projection'.format(family))


def test_a_row_that_starts_being_quoted_two_sided_is_the_same_node_of_the_same_plan():
    """The divergence from `partition_factor`, as the property it buys. A price factor's key SET is
    structural - a value is shadowed to `None`, a field appearing costing a recompile - while a
    quote row's four value keys are DROPPED, because a pillar that starts being quoted two-sided is
    the same node of the same plan. So adding a `Quoted_Bid` leaves the structural half
    bit-identical and it is the values half that moves.

    Killing mutation: value keys shadowed to None rather than dropped.
    """
    block = copy.deepcopy(family_blocks()['FXVolPrices'])
    plain = schema.partition_market_price(block)

    two_way = copy.deepcopy(block)
    for point in two_way['instrument']['Points']:
        point['Quoted_Bid'] = point['Quoted_Market_Value'] - 0.002
        point['Quoted_Ask'] = point['Quoted_Market_Value'] + 0.002
    widened = schema.partition_market_price(two_way)

    assert canonical(widened[0]) == canonical(plain[0]), (
        'a pillar that started being quoted two-sided re-authored the plan')
    assert canonical(widened[1]) != canonical(plain[1]), 'the sides reached neither half'
    assert canonical(schema.apply_market_values(*widened)) == canonical(two_way)


def test_a_short_values_half_refuses_rather_than_dropping_the_rows_it_cannot_pair():
    """Row ORDER is the only thing pairing the two halves, so a values half of the wrong length is
    a block that would come back shorter than the one it was projected from, with quotes gone and
    nothing said. `quote_delta` refuses first for every live caller; this is the SEAM refusing, so
    silent row loss is unrepresentable rather than merely unreached. MUTANT: the bare
    `zip(instrument['Points'], values)` returns 11 Points from a 12-row block, no refusal anywhere.

    Killing mutation: a short values half zipped onto the rows.
    """
    block = family_blocks()['FXVolPrices']
    structural, values = schema.partition_market_price(block)
    assert len(values) > 1, 'this fixture cannot be shortened - nothing is being tested'

    with pytest.raises(ValueError) as refusal:
        schema.apply_market_values(structural, values[:-1])
    assert str(len(values)) in str(refusal.value) and str(len(values) - 1) in str(refusal.value), (
        'the refusal must name both lengths - a caller has no other way to find the row it lost')


# ---------------------------------------------------------------------------------------------
# Both directions: what moves `values_hash`, and what moves `plan_hash`
# ---------------------------------------------------------------------------------------------

def hashed():
    """One job carrying two families and two quote tables - a USDZAR smile in `Points` and
    the `LogVar2FJModelPrices` ladder in `European_Options` - so the same rule reaches two
    differently shaped blocks in one hash.

    The world states its own preconditions, because the gates below degrade to VACUOUS rather than
    red when it arrives empty: a row-count refusal over zero `Points` compares 0 against 0.
    """
    smile = desk_smile()
    context = loaded(dict(smile, **{LV_BLOCK: family_blocks()['LogVar2FJModelPrices']}))
    prices = context.current_cfg.params['Market Prices']

    assert len(prices[FX_BLOCK]['instrument']['Points']) == len(
        smile[FX_BLOCK]['instrument']['Points']) > 1, (
        'the loaded smile is not the smile that was posted - this world is contaminated')
    assert len(prices[LV_BLOCK]['instrument']['European_Options']) > 1, (
        'the option ladder arrived with no quotes - there is nothing to move either way')
    return context, prices


def moves(context, before, edit):
    """`(plan moved, values moved)` after `edit` - both hashes read the same way for every case."""
    edit()
    return context.plan_hash() != before[0], context.values_hash() != before[1]


def test_a_quote_tick_moves_the_values_hash_and_leaves_the_plan_bit_identical():
    """A mid and a bid each move `values_hash` alone and leave the plan bit-identical, and a
    `Timestamp` MOVES NEITHER: a market's identity is its numbers, so a row re-stamped at the same
    price is the same market and `values_hash` says so.

    The stamp is still a VALUE - `patch_market` moves it, the guard takes it as a tick, and the plan
    never sees it - so the case is a three-way statement rather than a two-way one, and it is the
    hash alone that stops reading the clock.

    DRIVEN OVER BOTH QUOTE TABLES, because the split is a rule about a declared row and not about a
    key called `Points` - and the `European_Options` mid is the one that used to be plan-side.

    Killing mutation: the stamp moved out of the values plane.
    """
    # what each fixture's first row ALREADY carries, so a case is known to be a MOVE or an ARRIVAL
    # rather than whichever it happened to be
    carried = {FX_BLOCK: {'Quoted_Market_Value', 'Timestamp'},
               LV_BLOCK: {'Quoted_Market_Value'}}
    for block, container in ((FX_BLOCK, 'Points'), (LV_BLOCK, 'European_Options')):
        for field, value, values_too in (('Quoted_Market_Value', 0.16, True),
                                         ('Quoted_Bid', 0.15, True),
                                         ('Timestamp', pd.Timestamp('2024-06-28 17:45'), False)):
            context, prices = hashed()
            before = (context.plan_hash(), context.values_hash())
            row = prices[block]['instrument'][container][0]
            assert (field in row) == (field in carried[block]), (
                'this fixture does not test what the case name says it does: {} {}'.format(
                    block, field))

            def edit():
                row[field] = value

            assert moves(context, before, edit) == (False, values_too), (
                '{}: {} did not land where the clock projection puts it'.format(block, field))
            assert (field in context.market_patch()[block][container][0]) is True, (
                '{}: {} left the values patch - a tick still moves it'.format(block, field))


@pytest.mark.parametrize('case,plan_too,values_too',
                         [('pillar', True, False), ('expiry', True, False), ('use', True, False),
                          ('weight', True, False), ('strike', True, False),
                          ('option quote', False, True), ('new row', True, True),
                          ('random seed', True, False), ('quasi seed', True, False)])
def test_re_authoring_a_quote_set_moves_the_plan(case, plan_too, values_too):
    """The same rule from the other end. A moved pillar or expiry, a moved STRIKE, a quote held out
    with `Use`, a row appended: each re-authors the instrument set the solve is posed over.
    `Weight` is the one worth having beside them - a number that is not a value, because the line is
    drawn at the DECLARED value columns rather than at whether a thing looks like a price.

    `option quote` is the case that flipped: a moved premium is a value on `European_Options`
    exactly as on `Points`, while the strike beside it stays a re-authoring.

    Appending a row moves BOTH, honestly: a new quote is a new node AND a number nobody had.

    A fit's two seeds sit on one side of the line together: its draws are part of what it is posed
    over, so `Random_Seed` and `Quasi_Seed` on its block each move the plan and no value.

    Killing mutation: the plan hash blind to Market Prices.
    """
    context, prices = hashed()
    before = (context.plan_hash(), context.values_hash())
    points = prices[FX_BLOCK]['instrument']['Points']
    ladder = prices[LV_BLOCK]['instrument']['European_Options']
    edits = {'pillar': lambda: points[1].__setitem__('Pillar', 0.1),
             'expiry': lambda: points[0].__setitem__('Expiry', 0.3),
             'use': lambda: points[0].__setitem__('Use', 'No'),
             'weight': lambda: ladder[0].__setitem__('Weight', 0.5),
             'strike': lambda: ladder[0].__setitem__('Strike', 19.0),
             'new row': lambda: points.append(dict(points[0])),
             'option quote': lambda: ladder[0].__setitem__('Quoted_Market_Value', 0.19),
             'random seed': lambda: prices[LV_BLOCK]['instrument'].__setitem__('Random_Seed', 7),
             'quasi seed': lambda: prices[LV_BLOCK]['instrument'].__setitem__('Quasi_Seed', 7)}

    assert moves(context, before, edits[case]) == (plan_too, values_too), (
        '{} did not land where the plan/values line puts it'.format(case))


def test_a_market_data_file_is_read_once_by_path_and_a_new_file_name_loads_anew(tmp_path):
    """A named market data file is read and hashed ONCE per resolved path on a context, and a new
    market is a new file name: loading `market_a.json` populates `context.parsed` and records its
    sha256 in `Stats['Files']`; a second load naming the same path reuses the cached parse without
    touching disk (even after the file is removed); pointing the job at `market_b.json` (ZAR spot
    18.5 to 19.5) moves `values_hash` alone and the cashflow's mark by 19.5 / 18.5; pointing at
    `market_c.json` (`Minimum_Contracts` 8 to 9) moves `plan_hash` alone; and each run names the
    sha256 of the file it read in `Stats['Files']`.

    Killing mutations: reading disk on every load (fails once `market_a.json` is unlinked before
    the second load); caching under a constant key (fails on `market_b.json` and `market_c.json`).
    """
    document = job()
    market = dict(document['Calc']['MergeMarketData']['ExplicitMarketData'], **{
        'Bootstrapper Configuration': {'LogVar2FJModelParameters': {'Minimum_Contracts': 8}}})
    base_text = dump({'MarketData': market})
    path_a = tmp_path / 'market_a.json'
    path_b = tmp_path / 'market_b.json'
    path_c = tmp_path / 'market_c.json'
    path_a.write_text(base_text, encoding='utf-8')
    path_b.write_text(base_text.replace('"Spot": 18.5', '"Spot": 19.5', 1), encoding='utf-8')
    path_c.write_text(base_text.replace('"Spot": 18.5', '"Spot": 19.5', 1).replace(
        '"Minimum_Contracts": 8', '"Minimum_Contracts": 9', 1), encoding='utf-8')
    digests = {path: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (path_a, path_b, path_c)}

    context, runs = derivus.Context(), []
    for idx, path in enumerate((path_a, path_a, path_b, path_c)):
        if idx == 1:
            path_a.unlink()
        document['Calc']['MergeMarketData'] = {'MarketDataFile': str(path),
                                               'ExplicitMarketData': {}}
        context.load_json((dump(document), 'file'))
        _, out = context.run_job()
        frame = out['Results']['mtm']
        runs.append((context.plan_hash(), context.values_hash(),
                     float(frame.loc[frame['Reference'] == 'CF1', 'Value'].iloc[0]),
                     out['Stats']['Files'], digests[path]))
    first, cached, spot, dial = runs
    assert cached == first
    assert spot[0] == first[0] and spot[1] != first[1]
    assert spot[2] / first[2] == pytest.approx(19.5 / 18.5, rel=1e-12)
    assert dial[0] != spot[0] and dial[1] == spot[1]
    assert [run[3] for run in runs] == [
        {'MarketDataFile': run[4], 'CalendDataFile': None} for run in runs]


# ---------------------------------------------------------------------------------------------
# The patch: delta semantics, and every refusal by name
# ---------------------------------------------------------------------------------------------

def patchable():
    context, prices = hashed()
    return context, prices[FX_BLOCK]['instrument']['Points']


def rows(points, **fields):
    """A `Points` patch naming `fields` on the FIRST row and nothing on the rest - the delta a
    streaming tick sends."""
    return {'Points': [dict(fields)] + [{} for _ in points[1:]]}


def test_a_quote_patch_replaces_what_it_names_and_keeps_what_it_omits():
    """DELTA semantics, the same a price factor's patch has: a named field replaces, an omitted one
    keeps its content. So one moved quote is a complete patch and a tick never resends the
    surface.

    Killing mutation: a patch row replacing what it omits."""
    context, points = patchable()
    was = copy.deepcopy(points[1])

    context.patch_market({FX_BLOCK: rows(points, Quoted_Market_Value=0.19, Quoted_Bid=0.188)})
    patched = context.current_cfg.params['Market Prices'][FX_BLOCK]['instrument']['Points']

    assert patched[0]['Quoted_Market_Value'] == 0.19 and patched[0]['Quoted_Bid'] == 0.188
    assert patched[0]['Timestamp'] == points[0]['Timestamp'], 'an omitted field did not keep'
    assert canonical(patched[1]) == canonical(was), 'an unnamed row moved'


def first_row(context):
    """Row zero of the patched block as it stands NOW: `patch_market` replaces the block rather than
    editing it, so a gate reading a row it captured earlier reads the old one."""
    return context.current_cfg.params['Market Prices'][FX_BLOCK]['instrument']['Points'][0]


def test_a_null_clears_a_two_way_side_and_refuses_on_the_mid():
    """`null` is what a source says "this pillar is no longer quoted two-sided" with, which the
    guard rules is a VALUE. So it clears a side or a `Timestamp` and refuses on
    `Quoted_Market_Value`: a mid is moved, never removed.

    Which keys those are is read off `schema.MARKET_QUOTE_REQUIRED` and every declared value key is
    driven through both readings, so the gate asserts the DECLARATION and not a copy of it. TWO
    MUTANTS: `quote_delta` back to a hand-named set dies on the clear branch, and a
    mis-declaration (`MARKET_QUOTE_REQUIRED` gaining `Quoted_Bid`) dies on the survival assertion.

    Killing mutation: the stamp moved out of the values plane.
    """
    seeds = {'Quoted_Market_Value': 0.19, 'Quoted_Bid': 0.188, 'Quoted_Ask': 0.192,
             'Timestamp': pd.Timestamp('2024-06-28 17:45')}
    assert set(seeds) == set(schema.MARKET_QUOTE_VALUES), (
        'a declared value key with no reading here: {}'.format(
            set(seeds) ^ set(schema.MARKET_QUOTE_VALUES)))
    assert set(schema.MARKET_QUOTE_REQUIRED) <= set(schema.MARKET_QUOTE_VALUES), (
        'a key declared required is not a value key at all')

    for field in schema.MARKET_QUOTE_VALUES:
        context, points = patchable()
        # seeded first, so a clear is a key LEAVING the row rather than an absence staying absent
        context.patch_market({FX_BLOCK: rows(points, **{field: seeds[field]})})
        assert first_row(context)[field] == seeds[field], '{}: the seed never landed'.format(field)

        if field in schema.MARKET_QUOTE_REQUIRED:
            with pytest.raises(ValueError, match='{} cannot be cleared'.format(field)):
                context.patch_market({FX_BLOCK: rows(points, **{field: None})})
            assert first_row(context)[field] == seeds[field], (
                '{}: the refused clear moved the row anyway'.format(field))
        else:
            context.patch_market({FX_BLOCK: rows(points, **{field: None})})
            assert field not in first_row(context), '{}: null did not clear it'.format(field)
            assert set(schema.MARKET_QUOTE_REQUIRED) <= set(first_row(context)), (
                '{}: clearing it took a required key with it'.format(field))

    # a side plus its stamp in ONE patch, the shape a source that stopped printing a spread sends
    context, points = patchable()
    context.patch_market({FX_BLOCK: rows(points, Quoted_Bid=0.13)})
    context.patch_market({FX_BLOCK: rows(points, Quoted_Bid=None, Timestamp=None)})
    cleared = first_row(context)

    assert 'Quoted_Bid' not in cleared and 'Timestamp' not in cleared
    assert 'Quoted_Market_Value' in cleared, 'clearing a side took the mid with it'


@pytest.mark.parametrize('field', ['Quoted_Bid', 'Quoted_Market_Value'])
def test_a_null_in_a_document_is_an_absence_and_the_values_plane_is_an_identity_over_it(field):
    """`patch_market(market_patch())` is the values-plane IDENTITY, and a `null` in the document is
    the shape that broke it both ways: read as a value present, `market_patch` published the null
    and `quote_delta` read it back as a CLEAR - so the round trip DROPPED a `Quoted_Bid` and moved
    `values_hash` for a no-op, and on a null MID raised against a patch it produced itself.

    A null is an ABSENCE on the values plane, stated once in `partition_market_price`: the values
    half skips it, and the row keeps it because a patch that does not name a field keeps that
    field's content. Both hashes stand.

    Killing mutation: a null read as a value present.
    """
    context, points = patchable()
    points[0][field] = None
    before = (context.plan_hash(), context.values_hash())

    emitted = context.market_patch()[FX_BLOCK]['Points'][0]
    assert field not in emitted, 'a null was published as a value the plane has to carry'

    context.patch_market(context.market_patch())
    landed = first_row(context)

    assert (context.plan_hash(), context.values_hash()) == before, (
        'the values-plane identity moved a hash')
    assert field in landed and landed[field] is None, (
        'a field the patch never named did not keep its content')
    assert canonical(landed) == canonical(points[0]), 'the identity re-authored the row'


def test_a_patch_that_changes_the_row_count_refuses_naming_both_lengths():
    """A quote added or dropped re-authors the instrument set, so it is a new plan and not a short
    patch - and the refusal says WHICH two lengths disagree, a caller streaming a surface having no
    other way to find the row it lost. The row count is asserted BEFORE the refusal is asked for:
    over an empty block this gate would compare zero against zero and pass.

    Killing mutation: a patch's row count unchecked.
    """
    context, points = patchable()
    assert len(points) > 1, 'a short patch over this block is not short - nothing is being refused'
    with pytest.raises(ValueError) as refusal:
        context.patch_market({FX_BLOCK: {'Points': [{} for _ in points[1:]]}})

    assert str(len(points)) in str(refusal.value) and str(len(points) - 1) in str(refusal.value)
    assert 'new plan' in str(refusal.value)


@pytest.mark.parametrize('patch,named', [({'Grid_Tolerance': 1e-6}, 'Grid_Tolerance'),
                                         ({'Points': [{'Pillar': 0.1}]}, 'Pillar'),
                                         ({'Points': [{'Use': 'No'}]}, 'Use')])
def test_a_structural_key_refuses_by_name(patch, named):
    """Every key that is not one of the four is structure, block-level and row-level alike, and the
    refusal names the KEY rather than the block: a caller sending a whole row back needs to know
    which field of it was the plan.

    Killing mutation: a structural row key patched as a value."""
    context, points = patchable()
    if 'Points' in patch:
        patch = {'Points': patch['Points'] + [{} for _ in points[1:]]}
    with pytest.raises(ValueError, match='{} is structural, not a value'.format(named)):
        context.patch_market({FX_BLOCK: patch})


def test_a_name_in_neither_section_refuses_naming_both():
    """`patch_market` spans two sections, so a name it cannot place says both - a caller that
    mistyped a factor and one that mistyped a quote block get the same message.

    Killing mutation: the refusal not naming the two sections."""
    context, _ = patchable()
    with pytest.raises(ValueError, match='neither a price factor nor a market price'):
        context.patch_market({'FXVolPrices.EUR.USD': {'Points': []}})


# ---------------------------------------------------------------------------------------------
# The guard and the partition are one declaration
# ---------------------------------------------------------------------------------------------

def test_the_tick_guard_and_the_partition_draw_the_same_line():
    """GUARD PARITY, both ways on one pair of doctored blocks: a value-only re-post passes the guard
    AND leaves the structural half identical, and a moved pillar refuses the guard AND moves it.
    `update_market_quote` wrote this split as a refusal and the partition is the same split as a
    projection; they read one tuple, and these are two statements that could disagree.

    THE TICKED BLOCK IS BUILT OFF THE DECLARATION, one mover per member, because a gate naming the
    fields by hand tests the fields it happens to name. On the hand-named version a misspelled
    `Timestamp` survived this file, `test_service` and `test_mcp` together - 118 passed with the
    guard reading a key nothing posts.

    Killing mutation: the stamp moved out of the values plane.
    """
    document = json.loads(dump(job()))
    quotes = json.loads(dump(fx_vol_quotes()))[FX_BLOCK]
    assert update_market_quote(document, FX_BLOCK, quotes) == 'installed'
    installed = copy.deepcopy(quotes)

    # through the real encoder: the guard compares WIRE forms, and a Timestamp reaches it as the
    # token a posted document carries rather than as an object
    later = json.loads(dump({'stamp': pd.Timestamp('2024-06-28 17:45')}))['stamp']
    # each mover takes the row's NEW mid, so the two-way straddles the mid it is quoted around
    movers = {'Quoted_Market_Value': lambda mid: mid,
              'Quoted_Bid': lambda mid: mid - 0.002,
              'Quoted_Ask': lambda mid: mid + 0.002,
              'Timestamp': lambda mid: later}
    assert set(movers) == set(schema.MARKET_QUOTE_VALUES), (
        'a declared value key this gate never moves: {}'.format(
            set(movers) ^ set(schema.MARKET_QUOTE_VALUES)))

    ticked = copy.deepcopy(quotes)
    for point in ticked['instrument']['Points']:
        ticked_mid = point['Quoted_Market_Value'] + 0.01
        point.update({field: mover(ticked_mid) for field, mover in movers.items()})
    assert all(was.get(field) != now.get(field) for field in schema.MARKET_QUOTE_VALUES
               for was, now in zip(installed['instrument']['Points'],
                                   ticked['instrument']['Points'])), (
        'a value field was posted back at the content it already held - the guard cannot see it')
    assert update_market_quote(document, FX_BLOCK, ticked) == 'updated'
    assert (canonical(schema.partition_market_price(ticked)[0]) ==
            canonical(schema.partition_market_price(installed)[0])), (
        'the guard took a tick the partition reads as a re-authoring')

    moved = copy.deepcopy(ticked)
    for point in moved['instrument']['Points']:
        point['Pillar'] = 0.1
    with pytest.raises(ValueError, match='structure differs'):
        update_market_quote(document, FX_BLOCK, moved)
    assert (canonical(schema.partition_market_price(moved)[0]) !=
            canonical(schema.partition_market_price(ticked)[0])), (
        'the guard refused a block the partition reads as the same plan')


# ---------------------------------------------------------------------------------------------
# What a quote patch does NOT do
# ---------------------------------------------------------------------------------------------

def test_a_patched_quote_reprices_nothing_and_says_so_in_the_hashes():
    """NO-BOOTSTRAP HONESTY: a quote patch moves the quotes and nothing else, so the price factors
    the last bootstrap wrote stand and a job that does not ride reports the same numbers to the bit.
    That is what `values_hash` is FOR - the board that moved is recorded, the marks that did not are
    the marks, and a patch that quietly re-bootstrapped would cost the tick the whole solve.

    Killing mutation: the plan hash carrying the quote values.
    """
    context = derivus.Context()
    context.current_cfg = with_deals(bootstrapped(market(False)))
    before = (context.plan_hash(), context.values_hash())
    curve = context.current_cfg.params['Price Factors']['InterestRate.ZAR-JIBAR-3M']['Curve']
    tables = canonical(run(with_deals(context.current_cfg))[1]['Results'])

    points = context.current_cfg.params['Market Prices'][ZAR_BLOCK]['instrument']['Points']
    context.patch_market({ZAR_BLOCK: {'Points': [
        {'Quoted_Market_Value': point['Quoted_Market_Value'] + 0.25} for point in points]}})

    assert context.plan_hash() == before[0], 'a moved quote moved the plan'
    assert context.values_hash() != before[1], 'a moved quote left the values hash alone'
    assert context.current_cfg.params['Price Factors'][
        'InterestRate.ZAR-JIBAR-3M']['Curve'] is curve, 'the patch re-bootstrapped'
    assert canonical(run(with_deals(context.current_cfg))[1]['Results']) == tables, (
        'the marks moved without a bootstrap or a ride between them')


def test_the_live_book_refuses_a_quote_as_a_values_patch(desk):
    """The one place the book is STRICTER than the engine. `patch_market` takes a quote because an
    EXECUTE that rides re-derives its curve from it, patch and consumer in one call; a live book has
    no such step, so a patched quote would leave price factors on disk standing against quotes they
    no longer solve. The values path refuses and names the path that does bootstrap.

    Killing mutation: the live book taking a quote as a values patch.
    """
    installed = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                            headers=JSON).json()
    assert installed['installed'] == [FX_BLOCK] and installed['written'] is True

    before = desk.read_bytes()
    refused = CLIENT.post('/book/market', content=dump(
        {'patch': {FX_BLOCK: {'Points': [{'Quoted_Market_Value': 0.2}]}}}), headers=JSON)

    assert refused.status_code == 422
    assert FX_BLOCK in refused.json()['detail']
    assert '`quotes`' in refused.json()['detail'], 'the refusal must name the remedy'
    assert desk.read_bytes() == before, 'the refused patch still touched the book'


# ---------------------------------------------------------------------------------------------
# One wire spelling of `.DateOffset`, and both decoders read it
# ---------------------------------------------------------------------------------------------

def offsets_in(node, path=''):
    """`[(path, value)]` for every `pd.DateOffset` in a decoded structure, in a stable order. Walked
    rather than named, the ZAR strip carrying its tenors inside authored `Deal` blocks several
    levels down. A `.DateOffset` the decoder left as a raw string or dict is collected as itself,
    which is what lets the type assertion below fail.
    """
    if isinstance(node, dict):
        if set(node) & {'.DateOffset'}:
            return [(path, node)]
        return [item for key in sorted(node) for item in offsets_in(node[key], path + '/' + key)]
    if isinstance(node, list):
        return [item for i, entry in enumerate(node)
                for item in offsets_in(entry, '{}[{}]'.format(path, i))]
    return [(path, node)] if isinstance(node, pd.DateOffset) else []


def test_one_dateoffset_wire_spelling_and_both_decoders_read_it(tmp_path):
    """`CustomJsonEncoder` writes `{'.DateOffset': '3M'}` and `Config.parse_json` did
    `DateOffset(**dct['.DateOffset'])`, which wants a kwargs dict - so a `MarketData.json` this
    engine WROTE could not be read back through `parse_json` at all.

    ONE SPELLING OF THE PARSE, not a second copy: `parse_json` routes the string through
    `Config.parse_period`, the expression `read_json` already used, so the two cannot drift again.
    The kwargs dict is still accepted; reading a spelling nobody writes is free.

    The block is the real ZAR strip, carrying 19 `.DateOffset` sites. Whole-block equality goes
    through `canonical` rather than `==` because `utils.DateList` defines no `__eq__`, so `==` over
    the structure compares decoded schedules by IDENTITY; the offsets themselves use `==`.

    Killing mutation: the decoder reading the kwargs spelling alone.
    """
    block = family_blocks()['InterestRatePrices']
    market = {'System Parameters': {'Base_Date': RATES_BASE, 'Base_Currency': 'ZAR'},
              'Price Factors': {}, 'Correlations': {},
              'Market Prices': {ZAR_BLOCK: block}}
    text = json.dumps({'MarketData': market, 'Version': ['JSONVersion', '22.05.30']},
                      cls=CustomJsonEncoder)
    assert '"' + '.DateOffset": "' in text, 'the encoder no longer writes the string form'
    assert '.DateOffset": {' not in text, 'the encoder writes a kwargs dict somewhere'

    path = tmp_path / 'MarketData.json'
    path.write_text(text, encoding='utf-8')
    parsed = Config()
    parsed.parse_json(str(path))
    read = Config().read_json((text, 'wire'))['MarketData']

    through_parse = offsets_in(parsed.params['Market Prices'])
    through_read = offsets_in(read['Market Prices'])
    assert len(through_parse) == text.count('.DateOffset') == 19, through_parse
    assert [where for where, _ in through_parse] == [where for where, _ in through_read]
    assert all(isinstance(value, pd.DateOffset) for _, value in through_parse), (
        'parse_json left a .DateOffset undecoded: {}'.format(
            [item for item in through_parse if not isinstance(item[1], pd.DateOffset)]))
    assert [value for _, value in through_parse] == [value for _, value in through_read]
    assert canonical(parsed.params['Market Prices']) == canonical(read['Market Prices'])
    assert canonical(parsed.params['Market Prices']) == canonical({ZAR_BLOCK: block}), (
        'the block did not survive its own encoder')


def test_the_kwargs_dict_still_reads_because_old_bytes_are_on_disk(tmp_path):
    """The legacy spelling keeps working and decodes to the SAME object the string does, which makes
    accepting both a compatibility statement rather than a second convention. Nothing in the tree
    writes it, so this arm is about bytes already on disk.

    A SEPARATE FINDING, OPEN: `CustomJsonEncoder` builds the string by walking `DateOffset.kwds`,
    whose key order for a MULTI-UNIT period is a set iteration and varies with the hash seed -
    `DateOffset(months=6, days=2)` encodes `'6M2D'` or `'2D6M'`. Both parse back to the same offset,
    so nothing reads wrong; what is not byte-stable across processes is `write_marketdata_json`'s
    output and any hash over such a block. Every offset the emitters write is single-unit, which is
    why no determinism gate has seen it. This gate asserts the set of parts, not their order.

    Killing mutation: the decoder reading the kwargs spelling alone."""
    legacy = json.dumps({'MarketData': {
        'System Parameters': {}, 'Price Factors': {}, 'Correlations': {},
        'Market Prices': {'legacy': {'instrument': {
            'Start': {'.DateOffset': {'years': 1}},
            'Tenor': {'.DateOffset': {'months': 6, 'days': 2}}}}}},
        'Version': ['JSONVersion', '22.05.30']})
    path = tmp_path / 'Legacy.json'
    path.write_text(legacy, encoding='utf-8')
    old = Config()
    old.parse_json(str(path))
    instrument = old.params['Market Prices']['legacy']['instrument']

    assert instrument['Start'] == pd.DateOffset(years=1)
    assert instrument['Tenor'] == pd.DateOffset(months=6, days=2)
    # the string form of the same two offsets, through the same decoder, is the same object
    written = json.dumps({'MarketData': {
        'System Parameters': {}, 'Price Factors': {}, 'Correlations': {},
        'Market Prices': {'legacy': {'instrument': instrument}}},
        'Version': ['JSONVersion', '22.05.30']}, cls=CustomJsonEncoder)
    assert '{".DateOffset": "1Y"}' in written, written
    assert json.loads(written)['MarketData']['Market Prices']['legacy']['instrument'][
        'Tenor']['.DateOffset'] in ('6M2D', '2D6M'), written
    again = tmp_path / 'Written.json'
    again.write_text(written, encoding='utf-8')
    new = Config()
    new.parse_json(str(again))
    assert new.params['Market Prices'] == old.params['Market Prices']
