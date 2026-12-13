"""A declared default is a convention or a placeholder, and the declaration says which.

`Deal.__init__` took the authored block verbatim, so a `fields` declaration's `default=` was
schema-only: a pricer reading an unauthored field BY NAME raised `KeyError` inside
`calc_dependencies`, the deal was logged and SKIPPED, and the job succeeded with the deal priced at
nothing. The seam is `schema.DealFields`, which `Deal.__init__` wraps the authored block in: a read
by name falls through to its class's `defaults` (`schema.deal_defaults`), and nothing else does.

WHICH DEFAULTS COMPLETE IS ON THE DECLARATION. `default=` says the declared value IS what
omission means - `Pay_Timing: End`, a null calendar - a CONVENTION, and those complete.
`shown=` declares a PLACEHOLDER: what a blank panel shows and nobody means by leaving it out.
Answering `FXBarrierOption.Strike_Price` 0.0 turns a schema-invalid block into a plausible wrong
number - 741.53 against the 78.93 the author meant - so a placeholder keeps its `KeyError`, and
`schema.validate_instrument` refuses it BY NAME at booking before a pricer ever reaches it.
A field declaring neither must be stated, so a field added later refuses rather than folds.

WHAT A DEFAULT DOES NOT DO IS ENTER THE PROGRAM. `get`, `in`, iteration, `len` and the JSON round
trip see exactly the authored keys, so `plan_hash`, the factor universe and a saved book are
byte-identical across every job document in the tree, hashes pinned below. That split is the
design: `field[key]` is the read that used to raise and the declaration answers it, while
`get(key, fallback)` is the READER's own statement of what an omitted field means. Seven equity
types branch on `'Payoff_Type' in self.field`, and a read of it must not make that True.

A DEFAULT IS CONVERTED, not copied. A declaration is authoring metadata - a blank Table is the
string `'null'`, a Period `'3M'`, a rate a whole number of percent - so `schema.engine_default`
converts each the way the loader converts that field's wire form. Uncoerced, `'0M'` reaches
`base_date + self.field[...]` as a str and the repair swaps one skip for another.

DEGENERACY CHECKLIST for the barrier gate: r = 4% against q = 2% (non-zero, r != q), both knock
directions and both option types, and the repaired reading compared against the furnished one
rather than against zero.
"""
import copy
import glob
import hashlib
import json
import logging
import math
import os
import sys

# reference-derivus shadow-import guard (MEMORY): pin the package under test to THIS repo.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import pytest

import derivus
import rates_world
from derivus import instruments, schema, spine, utils
from derivus.config import Config, CustomJsonEncoder
from derivus.instruments import construct_instrument

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, 'tests', 'fixtures')

BASE = pd.Timestamp('2024-06-28')
X0, R_USD, R_EUR, SIGMA = 1.25, 0.04, 0.02, 0.15
NOTIONAL, EXPIRY_D = 1000.0, 365

FACTORS = {
    'FxRate.USD': {'Domestic_Currency': None, 'Interest_Rate': 'USD', 'Spot': 1.0},
    'FxRate.EUR': {'Domestic_Currency': None, 'Interest_Rate': 'EUR', 'Spot': X0},
    'InterestRate.USD': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, R_USD], [5.0, R_USD]])},
    'InterestRate.EUR': {'Currency': 'EUR', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, R_EUR], [5.0, R_EUR]])},
    'FXVol.EUR.USD': {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
                      'Surface': utils.Curve([], [[m, t, SIGMA] for m in (0.6, 1.0, 1.4)
                                                  for t in (0.02, 2.0)])}}

#: The two fields `pv_barrier_option` asks for by name, in the WIRE form a document carries them.
#: Both are conventions, so an author omitting them is an author saying nothing.
FURNISHED = {'Barrier_Monitoring_Frequency': {'.DateOffset': '0M'}, 'Cash_Rebate': 0.0}

#: The twelve-type book below, on `rates_world`'s own date and curves plus a EUR leg and a surface.
WORLD_BASE = rates_world.BASE
WORLD_EXPIRY = WORLD_BASE + pd.DateOffset(years=1)
KNOTS, DISCOUNT, PROJECTION = [0.25, 1.0, 3.0, 5.0], [0.040] * 4, [0.045] * 4

#: A REAL holiday calendar, because a convention that names one is only tested against one: the
#: engine's own `.cal` file, and a location whose holidays move a rolled date off the weekday rule.
CALENDARS = os.path.join(FIXTURES, 'data', 'calendars.cal')
CALENDAR = 'Johannesburg'


def world(names=None):
    """`Price Factors` for the book: a USD discount and projection curve, a EUR leg crossed onto
    USD, one FX surface, an equity, and the two rate-vol spaces a cap and a swaption read. `names`
    files a currency's own curve as a book may: under the name it maps the currency to, its rate
    naming it there, or, where that is blank, under the currency's with none naming it; a share
    funding on it then names no curve."""
    factors = rates_world.market(
        'USD', {'USD': (KNOTS, DISCOUNT), 'USD-PROJ': (KNOTS, PROJECTION)}, 'USD')
    factors['FxRate.EUR'] = {'Domestic_Currency': None, 'Interest_Rate': 'EUR', 'Spot': X0}
    factors['InterestRate.EUR'] = {'Currency': 'EUR', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                                   'Curve': utils.Curve([], [[0.0, R_EUR], [5.0, R_EUR]])}
    factors['FXVol.EUR.USD'] = FACTORS['FXVol.EUR.USD']
    factors['EquityPrice.EQ'] = {'Issuer': None, 'Respect_Default': 'No', 'Jump_Level': 0.0,
                                 'Spot': 100.0, 'Interest_Rate': 'USD', 'Currency': 'USD'}
    factors['DividendRate.EQ'] = {'Floor': None, 'Currency': 'USD',
                                  'Curve': utils.Curve([], [[0.0, 0.01], [5.0, 0.01]])}
    factors['EquityPriceVol.EQ'] = {
        'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
        'Surface': utils.Curve([], [[m, t, SIGMA] for m in (0.6, 1.0, 1.4)
                                    for t in (0.02, 2.0, 5.0)])}
    surface = [(m, e, t, 0.20) for m in (-0.02, 0.0, 0.02)
               for e in (0.25, 1.0, 2.0, 5.0) for t in (1.0, 3.0, 5.0)]
    factors['InterestYieldVol.USD-PROJ'] = {
        'Property_Aliases': None, 'Distribution_Type': 'Lognormal', 'Shift': utils.Percent(0.0),
        'Surface': utils.Curve([], surface)}
    factors['InterestRateVol.USD-PROJ'] = {'Property_Aliases': None,
                                           'Surface': utils.Curve([], surface)}
    for currency, name in (names or {}).items():
        factors['InterestRate.' + (name or currency)] = factors.pop('InterestRate.' + currency)
        factors.update({key: dict(block, Interest_Rate=name if key.startswith('FxRate.') else '')
                        for key, block in factors.items() if block.get('Interest_Rate') == currency})
    return factors

#: `(Barrier_Type, barrier, strike, option type)` - both directions and both option types, each
#: barrier struck on the live side of its own axis.
BARRIERS = [('Down_And_Out', 1.12, 1.25, 'Call'), ('Down_And_In', 1.12, 1.25, 'Call'),
            ('Up_And_Out', 1.40, 1.30, 'Put'), ('Up_And_In', 1.40, 1.30, 'Put')]

#: The plan and the factor universe of every job document under `tests/fixtures`, as they read
#: BEFORE declared defaults reached a deal. `(plan_hash, resolved factors, missing factors)` - a
#: default entering the program moves the first and a default minting a factor moves the rest.
#: The hash is taken over `Correlations` in the nested form the file carries, which is the only
#: spelling of that section: a document declaring none hashes the same either way. Every pin
#: moved 2026-10-17 when the calendar entered the plan, empty for the four documents naming
#: none; the hash without it is each pin before, to the bit.
PINNED = {
    # re-pinned 2026-09-25, every document carrying a deal tree: `Tag_Titles` left the deals'
    # attributes and `Tags` every deal, keys no program read - the factor universes are unmoved and
    # the three documents priced here mark bit for bit
    # The autocall's fixings here, and the accumulator's and the TARF's rows below, are their dates
    # alone, none of them fixed: the universes are unmoved and the three documents mark bit for bit
    'autocall_job.json': (
        '1415d241423ed5e4b27f3f4266f9fef70845e2385df1cd3b43bf05554bc46d5a', 5, 0),
    # re-pinned 2026-09-22: the only plan a declared default has ever moved, and it moved by a
    # constructor no longer WRITING one. `NettingCollateralSet.__init__` used to `setdefault`
    # `Settlement_Period`, `Liquidation_Period` and `Opening_Balance` into the authored block,
    # which the plan hashes; the declaration says all three, so the block is four keys instead of
    # seven and the program is the same one. Measured both ways: 65,584 reported floats, 0
    # mismatches, and the factor universe unmoved at (6, 0).
    # The swap's samples are its days and weights, the two fixed ones' levels the `Fixings` factor
    # the universe adds
    'commodity_aps_world.json': (
        '922b0ba3c5fe60e2f5eaa110b309f568e7324669d5d5f4e16ace4331e559e380', 7, 0),
    # re-pinned 2026-09-03: the DOCUMENT changed, not the reading of it. `Barrier_Hit` retired -
    # the knock-out is a fold over the schedule - so the block lost a field and the plan is a
    # different program. The factor universe is untouched (5, 0) and the mark is bit-identical at
    # 62.428908447906807, which is the half of this pin that says nothing else moved
    'fx_accumulator_job.json': (
        '98713b33681a7fd972046e1ab363e6c7cd8de3d97af0e47993949acb66a097f7', 5, 0),
    'fx_tarf_job.json': (
        '7545f9978aaed19bd393901558ae42afd85e065751d99d3c18a4bad5a1233d67', 5, 0),
    # re-pinned 2026-11-04: the DOCUMENTS changed, losing keys no program read (an `Evaluator`
    # `Object`, eight undeclared `Objective` keys); the universes are unmoved
    # The energy legs here state no realised average, their samples all to come: the universes are
    # unmoved
    'platinum_hedge_shipping.json': (
        '0518a9a8b1dbbc5d251583945a16d3f5e69ad54c060db633f3e325e9a02ee24b', 2, 0),
    'policy_test_simulate_only.json': (
        '265fc76d1c7e3451233297cf3846db4eb9d08a5adbfc0378c0c11881d90f0f52', 2, 0),
}


def coupons(months, years=3):
    """Coupon dates from the option expiry out `years`, every `months` months."""
    dates = [WORLD_EXPIRY]
    while dates[-1] < WORLD_EXPIRY + pd.DateOffset(years=years):
        dates.append(WORLD_EXPIRY + pd.DateOffset(months=months * len(dates)))
    return dates


def fixed_items(rate, months=6, notional=1e6):
    """A fixed cashflow list, one item per coupon."""
    rows = []
    for start, end in zip(coupons(months)[:-1], coupons(months)[1:]):
        rows.append({
            'Payment_Date': end, 'Notional': notional, 'Rate': utils.Percent(rate),
            'Accrual_Start_Date': start, 'Accrual_End_Date': end, 'Accrual_Day_Count': 'ACT_365',
            'Accrual_Year_Fraction': utils.DayCount.accrual(
                start, (end - start).days, utils.DayCount.code('ACT_365')),
            'Fixed_Amount': 0.0, 'Discounted': 'No', 'FX_Reset_Date': None, 'Known_FX_Rate': 0.0})
    return rows


def float_items(months=3, notional=1e6):
    """A floating cashflow list, one reset spanning each coupon."""
    rows = []
    for start, end in zip(coupons(months)[:-1], coupons(months)[1:]):
        accrual = utils.DayCount.accrual(
            start, (end - start).days, utils.DayCount.code('ACT_365'))
        rows.append({
            'Payment_Date': end, 'Notional': notional, 'Accrual_Start_Date': start,
            'Accrual_End_Date': end, 'Accrual_Day_Count': 'ACT_365',
            'Accrual_Year_Fraction': accrual,
            'Resets': [[start, start, end, accrual]],
            'Margin': utils.Basis(0.0), 'Fixed_Amount': 0.0, 'FX_Reset_Date': None,
            'Known_FX_Rate': 0.0})
    return rows


def fx_leg(object_type, reference, **extra):
    """The block every FX option here shares - a EUR call on a USD book off one surface, delivered
    on the expiry it states where its type requires a delivery date."""
    block = dict({
        'Object': object_type, 'Reference': reference, 'Currency': 'USD',
        'Underlying_Currency': 'EUR', 'Discount_Rate': 'USD', 'FX_Volatility': 'EUR.USD',
        'Buy_Sell': 'Buy', 'Option_Type': 'Call', 'Strike_Price': 1.25,
        'Underlying_Amount': 1000.0}, **extra)
    delivery = schema.declared_fields(getattr(instruments, object_type)).get('Delivery_Date')
    return dict({'Delivery_Date': block['Expiry_Date']}, **block) if 'Expiry_Date' in block and (
        delivery and schema.required(delivery)) else block


#: The ten types gate 2 prices both ways, each AUTHORED IN FULL: `stripped` takes the conventions
#: back out and `furnished` writes them back in, and the two documents have to agree to the bit.
BOOK = [
    rates_world.par_swap('SWAP', 'USD', 'USD-PROJ', 'USD', 3, 4.5),
    rates_world.deposit('DEPO', 'USD', 'USD', 6, 4.2),
    rates_world.fra('FRA', 'USD', 'USD-PROJ', 'USD', 3, 6, 4.3),
    {'Object': 'SwaptionDeal', 'Reference': 'SWPT', 'Currency': 'USD', 'Discount_Rate': 'USD',
     'Forecast_Rate': 'USD-PROJ', 'Forecast_Rate_Volatility': 'USD-PROJ', 'Buy_Sell': 'Buy',
     'Payer_Receiver': 'Payer', 'Settlement_Style': 'Physical',
     'Option_Expiry_Date': WORLD_EXPIRY, 'Swap_Effective_Date': WORLD_EXPIRY,
     'Swap_Maturity_Date': WORLD_EXPIRY + pd.DateOffset(years=3), 'Settlement_Date': WORLD_EXPIRY,
     'Principal': 1e6, 'Swap_Rate': 4.5, 'Index_Tenor': pd.DateOffset(months=3),
     'Pay_Frequency': pd.DateOffset(months=6), 'Receive_Frequency': pd.DateOffset(months=3),
     'Children': [
         rates_world._cashflow_leg(
             'CFFixedInterestListDeal', 'SWPT_FIXED', 'USD', 'USD', 'Sell',
             {'Compounding': 'No', 'Items': fixed_items(4.5)}, Calendars=None, Rate_Currency=''),
         rates_world._cashflow_leg(
             'CFFloatingInterestListDeal', 'SWPT_FLOAT', 'USD', 'USD', 'Buy',
             {'Compounding_Method': 'None', 'Averaging_Method': 'Average_Rate', 'Properties': [],
              'Items': float_items()},
             Forecast_Rate='USD-PROJ', Rate_Adjustment_Method='None', Rate_Sticky_Month_End='Yes',
             Rate_Offset=0, Rate_Calendars=None, Accrual_Calendars=None,
             Forecast_Rate_Cap_Volatility='', Forecast_Rate_Swaption_Volatility='',
             Discount_Rate_Cap_Volatility='', Discount_Rate_Swaption_Volatility='')]},
    {'Object': 'CapDeal', 'Reference': 'CAP', 'Currency': 'USD', 'Discount_Rate': 'USD',
     'Forecast_Rate': 'USD-PROJ', 'Forecast_Rate_Volatility': 'USD-PROJ', 'Buy_Sell': 'Buy',
     'Effective_Date': WORLD_BASE, 'Maturity_Date': WORLD_BASE + pd.DateOffset(years=2),
     'Cap_Rate': 4.5, 'Principal': 1e6},
    fx_leg('FXOptionDeal', 'FXO', Expiry_Date=WORLD_EXPIRY),
    fx_leg('FXTARFOptionDeal', 'TARF', Expiry_Date=WORLD_EXPIRY, LeverageNotional=2000.0,
           TargetLevel=1e9, InvertedTarget=False,
           TARF_ExpiryDates=[[WORLD_EXPIRY - pd.DateOffset(months=3), WORLD_EXPIRY],
                             [WORLD_EXPIRY, WORLD_EXPIRY + pd.DateOffset(days=2)]]),
    fx_leg('FXAccumulatorOptionDeal', 'ACC', LeverageNotional=2000.0, Barrier_Type='Up_And_Out',
           Barrier_Price=5.0,
           Accumulator_ExpiryDates=[[WORLD_EXPIRY - pd.DateOffset(months=3), WORLD_EXPIRY],
                                    [WORLD_EXPIRY, WORLD_EXPIRY + pd.DateOffset(days=2)]]),
    fx_leg('FXBarrierOption', 'BARR', Expiry_Date=WORLD_EXPIRY, Barrier_Type='Down_And_Out',
           Barrier_Price=1.12),
    {'Object': 'NettingCollateralSet', 'Reference': 'NS', 'Netted': 'True',
     'Collateralized': 'False',
     'Children': [rates_world._cashflow_leg(
         'CFFixedInterestListDeal', 'NS_FIXED', 'USD', 'USD', 'Buy',
         {'Compounding': 'No', 'Items': fixed_items(4.5)}, Calendars=None, Rate_Currency='')]},
    # a deposit paying on a REAL calendar - the conventions that name one are only tested against
    # one, and this rolls its coupons on Johannesburg's own holidays
    dict(rates_world.deposit('DEPC', 'USD', 'USD', 12, 4.2),
         Accrual_Calendars=CALENDAR, Payment_Calendars=CALENDAR, Payment_Offset=2,
         Reference='DEPC'),
]

#: An equity swap leg accruing on a real calendar, three business days out - what `reset` reads
#: `Payment_Calendars` against, and the leg its dividend table is spelled three ways on.
EQUITY_LEG = {'Object': 'EquitySwapLeg', 'Reference': 'EQL', 'Currency': 'USD',
              'Discount_Rate': 'USD', 'Equity': 'EQ', 'Equity_Volatility': 'EQ',
              'Equity_Currency': 'USD', 'Buy_Sell': 'Buy', 'Effective_Date': WORLD_BASE,
              'Maturity_Date': WORLD_EXPIRY + pd.DateOffset(days=1), 'Units': 100.0,
              'Principal': 1e6, 'Accrual_Calendars': CALENDAR, 'Payment_Offset': 3}


def deal_classes():
    """Every constructible deal type, by name."""
    return sorted(
        (name, cls) for name, cls in vars(instruments).items()
        if isinstance(cls, type) and issubclass(cls, instruments.Deal) and getattr(cls, 'fields', None))


def declared(cls):
    """`{key: F}` for every field `cls` declares a default or a placeholder for, inherited
    declarations included."""
    return {f.name: f for group in (getattr(cls, 'fields', []) or []) for f in group.fields
            if schema.offered([f]).get(f.name) is not None}


def barrier_deal(barrier_type, barrier, strike, option_type, **extra):
    expiry = {'.Timestamp': (BASE + pd.DateOffset(days=EXPIRY_D)).strftime('%Y-%m-%d')}
    block = {'Object': 'FXBarrierOption', 'Reference': 'BR', 'Currency': 'USD',
             'Underlying_Currency': 'EUR', 'Payoff_Currency': 'USD', 'Discount_Rate': 'USD',
             'FX_Volatility': 'EUR.USD', 'Buy_Sell': 'Buy', 'Option_Type': option_type,
             'Strike_Price': strike, 'Barrier_Price': barrier, 'Barrier_Type': barrier_type,
             'Underlying_Amount': NOTIONAL,
             'Expiry_Date': expiry, 'Delivery_Date': expiry}
    block.update(extra)
    return block


def price(block):
    """One deal through the JSON contract; its own row of `Results['mtm']`, not the book total."""
    job = {'Calc': {
        'Calculation': {'Object': 'BaseValuation', 'Base_Date': BASE, 'Currency': 'USD',
                        'MCMC_Simulations': 1},
        'Deals': {'Reference': 'defaults',
                  'Deals': {'Children': [{'Instrument': {'.Deal': block}}]}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': {
            'System Parameters': {'Base_Currency': 'USD', 'Base_Date': BASE},
            'Valuation Configuration': {}, 'Price Factors': FACTORS}}}}
    cx = derivus.Context()
    cx.load_json((json.dumps(job, cls=CustomJsonEncoder), 'defaults'))
    _, out = cx.run_job()
    rows = out['Results']['mtm']
    own = rows[rows['Reference'] == 'BR']['Value']
    # a skipped deal leaves NO row of its own - the failure mode this gate exists for
    assert len(own) == 1, 'the deal left no row in Results: it was skipped, not priced'
    return float(own.iloc[0])


# --------------------------------------------------------------------------------------------
# the repair
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('barrier_type,barrier,strike,option_type', BARRIERS)
def test_a_barrier_omitting_the_two_declared_fields_prices_instead_of_skipping(
        barrier_type, barrier, strike, option_type):
    """`pv_barrier_option`'s own block, both ways: the declaration is what the author would have
    written, so the two readings agree to the bit and neither is zero. The monitoring frequency
    arrives in the loader's form - uncoerced, `'0M'` is a str and `base_date + str` the next skip.

    Killing mutations: no convention completed; a Period default handed over as its string."""
    furnished = price(barrier_deal(barrier_type, barrier, strike, option_type, **FURNISHED))
    omitted = price(barrier_deal(barrier_type, barrier, strike, option_type))
    assert omitted == furnished, (barrier_type, omitted, furnished)
    assert abs(furnished) > 1.0, 'the fixture must have something to lose'


# --------------------------------------------------------------------------------------------
# a default answers a read; it does not enter the program
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name,cls', deal_classes())
def test_a_default_answers_a_read_and_never_enters_the_program(name, cls):
    """The seam itself, over every deal type: a CONVENTION answers `field[key]`, a PLACEHOLDER
    still raises, and the dict holds only what was authored - which is what `plan_hash`,
    `get_fieldname` and the JSON round trip read. Read off `DealFields` rather than a constructed
    deal: 21 classes cannot be built from `Object` alone, by the same KeyError a placeholder
    deliberately keeps. A read never writes the key in, so the seven equity types branching on
    `'Payoff_Type' in self.field` stay off for a block that omits it.

    Killing mutation: every declared default completed, placeholders included.
    """
    block = {'Object': name}
    field = schema.DealFields(dict(block), cls)

    assert set(field) == set(block), 'a default entered the program'
    assert json.loads(json.dumps(field, cls=CustomJsonEncoder)).keys() == field.keys()

    answered = 0
    for key, declaration in declared(cls).items():
        if key in block:
            continue
        assert key not in field, '{}: a default answered a membership test'.format(key)
        assert field.get(key) is None, '{}: a default displaced a get() fallback'.format(key)
        if not schema.required(declaration):
            field[key]                                      # answers rather than raising
            answered += 1
        else:
            with pytest.raises(KeyError):
                field[key]

    assert set(field) == set(block), 'a read wrote the default into the block'
    assert answered == sum(1 for f in declared(cls).values() if not schema.required(f))

    with pytest.raises(KeyError):
        field['A_Field_No_Declaration_Names']


@pytest.mark.parametrize('name,cls', deal_classes())
def test_a_completed_default_is_the_deal_s_own(name, cls):
    """A completion is deep-copied per deal: `DateList.consume` mutates, and two deals of one type
    sharing a declaration's object would consume each other's fixings.

    Killing mutation: the class's own completion handed out."""
    one, two = (schema.DealFields({'Object': name}, cls) for _ in range(2))
    store = cls.defaults
    assert store, '{} declares no convention at all'.format(name)
    for key in store:
        assert one[key] is one[key], '{}: a read must be stable'.format(key)
        assert reading(one[key]) == reading(store[key]), \
            '{}: the completion is not the declaration'.format(key)
        if not isinstance(store[key], (int, float, str, bytes, bool)):
            # an immutable scalar may legitimately be interned; a container may not be shared
            assert one[key] is not store[key], '{}: the class store was handed out'.format(key)
            assert one[key] is not two[key], key


def test_no_declared_default_can_mint_a_price_factor():
    """Discovery reads the raw block through `get_fieldname`, which drops a blank - so a default
    landing on a factor-naming field has to BE blank, or a deal would name a curve nobody loaded.

    Killing mutation: the cap's `Discount_Rate_Volatility` convention declaring a surface."""
    minting = []
    for name, cls in deal_classes():
        defaults = cls.defaults
        for key in getattr(cls, 'factor_fields', {}) or {}:
            head = key[0] if isinstance(key, tuple) else key
            value = defaults.get(head)
            if isinstance(key, tuple):
                # a nested field is walked one level at a time and each level is dropped on falsy
                value = (value or {}).get(key[1]) if len(key) > 1 else value
            if value:
                minting.append('{}.{}={!r}'.format(name, key, value))
    assert not minting, minting


# --------------------------------------------------------------------------------------------
# the engine form of a declared default is the loader's own
# --------------------------------------------------------------------------------------------
def test_a_blank_table_reads_the_same_however_it_is_spelled():
    """A table left out completes to its tag's empty container, which an author also writes as
    `{".DateEqualList": []}` and a widget as `null`. An empty container is falsy, so a reader's
    `if self.field[<table>]` takes the blank arm on all three: the equity swap leg's dividend read
    prices the three spellings to the bit, and a leg stating a dividend compiles beside them.

    KILLING MUTATIONS: `__len__` removed from the containers, so an empty one is truthy; the
    `sum_range` call back to two of its three arguments, which skips the leg stating a dividend.
    """
    for blank in (utils.DateList({}), utils.DateEqualList([]), utils.CreditSupportList([])):
        assert not blank and len(blank) == 0
    assert utils.DateList({WORLD_BASE: 1.0}) and utils.CreditSupportList([[0, 1.0]])

    leg = dict(EQUITY_LEG, Reference='OMITTED', Payoff_Currency='USD')
    legs = [leg, dict(leg, Reference='NULL', Known_Dividends=None),
            dict(leg, Reference='EMPTY', Known_Dividends=utils.DateEqualList([])),
            dict(leg, Reference='STATED', Known_Dividends=utils.DateEqualList(
                [[WORLD_BASE - pd.DateOffset(days=10), 1.5]]))]
    valued, stats = marks(legs, printed('EquityPrice.EQ', (WORLD_BASE, 100.0)))
    assert 'Deals Skipped' not in stats, stats
    assert valued['OMITTED'] == valued['NULL'] == valued['EMPTY'] == valued['STATED']
    assert math.isfinite(float.fromhex(valued['NULL'])) and float.fromhex(valued['NULL']) != 0.0


def test_an_equity_swap_leg_reads_its_payoff_currency_start_price_and_known_dividends():
    """The trial's seasoned leg paid in one period, ten thousand shares struck at 97, USD at 4% for
    discount and repo:

    - a blank or omitted `Payoff_Currency` is the leg's own currency, to the bit of the stated one;
    - started on the base date with no print filed for it, it fixes at the spot and is worth
      Units S0 (1 - e^{-rT}), 39,210.56; started a month back with none, it refuses by name, under
      `Exclude_Deals_With_Missing_Market_Data` `No` as under `Yes`;
    - a dividend of 1.5 between its start and the base date, which the model's own dividends do not
      reach, joins the realised dividends and is carried at the repo rate to the end: on a repo of
      4.5% against the 4% it discounts at it adds Units x 1.5 e^{0.005 T}, 15,075.19; and an ended
      leg awaiting payment adds it at the payment's discount factor;
    - an ended leg awaiting payment is its realised move Units (S1 - S0) D(pay), 19,991.23: the
      model's dividends reach no interval already ended.

    Killing mutations: the payoff currency read raw; a fixing with no print read at nothing
    (`Deal.levels`), which prices the unpriced leg; either dividend site dropped; the dividend
    carried at the discount rate, 75.19 short; the ended interval read reversed, 53.12 short.
    """
    import trial_equity_swaps
    leg = dict(trial_equity_swaps.equity_leg('EQL', 'Variable'), Payment_Frequency=pd.DateOffset(years=2))
    end = WORLD_BASE - pd.DateOffset(days=2)
    ended = dict(leg, Reference='ENDED', Maturity_Date=end, Payment_Offset=5)
    fixed = printed('EquityPrice.EQ', (trial_equity_swaps.SEASONED, 97.0), (end, 99.0))
    dividend = utils.DateEqualList([[trial_equity_swaps.SEASONED + pd.DateOffset(days=10), 1.5]])
    legs = [leg, dict(leg, Reference='BLANK', Payoff_Currency=''),
            {k: v for k, v in dict(leg, Reference='OMITTED').items() if k != 'Payoff_Currency'},
            dict(leg, Reference='AT_BASE', Effective_Date=WORLD_BASE), ended,
            dict(ended, Reference='ENDED_DIVIDEND', Known_Dividends=dividend)]
    valued, stats = marks(legs, fixed)
    value = {reference: float.fromhex(mark) for reference, mark in valued.items()}
    assert 'Deals Skipped' not in stats and valued['EQL'] == valued['BLANK'] == valued['OMITTED']
    assert value['AT_BASE'] == pytest.approx(1e4 * 100.0 * -math.expm1(-0.04), rel=1e-14)
    repo, _ = marks([leg, dict(leg, Reference='DIVIDEND', Known_Dividends=dividend)], dict(fixed, **{
        'EquityPrice.EQ': dict(world()['EquityPrice.EQ'], Interest_Rate='USD-PROJ')}))
    carried = (leg['Maturity_Date'] - WORLD_BASE).days / 365.0
    assert float.fromhex(repo['DIVIDEND']) - float.fromhex(repo['EQL']) == pytest.approx(
        1e4 * 1.5 * math.exp(0.005 * carried), rel=1e-12)
    paid = (end + pd.offsets.BDay(5) - WORLD_BASE).days / 365.0
    assert value['ENDED_DIVIDEND'] - value['ENDED'] == pytest.approx(1e4 * 1.5 * math.exp(-0.04 * paid),
                                                                    rel=1e-12)
    assert value['ENDED'] == pytest.approx(1e4 * (99.0 - 97.0) * math.exp(-0.04 * paid), rel=1e-12)
    unpriced, refusal = dict(leg, Reference='UNPRICED'), ('UNPRICED: {:%Y-%m-%d} has fixed by the base date with no '
                                                          'print filed for it in Fixings.EquityPrice.EQ')
    for excluded in ('Yes', 'No'):
        with pytest.raises(utils.UnpriceableSchedule, match=refusal.format(trial_equity_swaps.SEASONED)):
            marks([unpriced], system={'Exclude_Deals_With_Missing_Market_Data': excluded})


def test_an_omitted_floating_margin_completes_to_the_basis_its_reader_takes():
    """The V2 autocall swap reads `Floating_Margin` as `.amount`, so it is declared a `Basis`: left
    out it completes to `Basis(0)` and prices to the bit as `{".Basis": 0}`, where a float 0.0
    skipped the deal, and the store publishes the Basis wire form. A stated 25bp moves the forecast
    leg by the hand margin `-Units 25e-4 sum_k a_k D(t_k)`, on the trial's terms with every trigger
    out of reach and the barrier out of reach too, and by the same amount with two price fixings a
    quarter, each payment discounted at its own date.

    KILLING MUTATIONS: the declaration back to a bare Float, which skips the omitted margin's deal;
    a payment read at its position among the strip's dates rather than its count among the
    payments, which the two fixings a quarter set apart.
    """
    import trial_equity_swaps as trial
    quarters = trial.QUARTERS
    v2 = {key: value for key, value in trial.DEALS[-1].items() if key != 'Floating_Margin'}
    v2.update(Reference='OMITTED', Autocall_Thresholds=[[date, 1000.0] for date in quarters],
              Barrier=1e-6, Barrier_Dates=[quarters[-1]])
    twice = dict(v2, Price_Fixing=[
        day for quarter in quarters for day in (quarter - pd.DateOffset(months=1), quarter)])
    valued, stats = marks([v2] + [
        dict(deal, Reference=name + suffix, Floating_Margin=utils.Basis(bp))
        for deal, suffix in ((v2, ''), (twice, '_TWICE'))
        for name, bp in (('ZERO', 0.0), ('MARGIN', 25.0))])
    assert 'Deals Skipped' not in stats and valued['OMITTED'] == valued['ZERO'], stats

    starts = [quarters[0] - pd.DateOffset(months=3)] + quarters[:-1]
    hand = -1e6 * 25e-4 * sum((end - start).days / 365.0 * math.exp(
        -0.04 * (end - WORLD_BASE).days / 365.0) for start, end in zip(starts, quarters))
    for suffix in ('', '_TWICE'):
        moved = float.fromhex(valued['MARGIN' + suffix]) - float.fromhex(valued['ZERO' + suffix])
        assert moved == pytest.approx(hand, rel=1e-12), (suffix, moved, hand)
    assert schema.mapping['Instrument']['sections']['QEDI_CustomSwap.Fields'][
        'Floating_Margin']['obj'] == 'Basis'


def test_a_stated_container_completes_the_conventions_its_children_declare():
    """A container the author states answers a read of a child it omits as the deal answers one of a
    field: a floating list whose `Cashflows` state no `Averaging_Method` or `Compounding_Method`,
    and a fixed list stating no `Compounding`, mark to the bit as stating `Average_Rate`, `None` and
    `No`, and the container still holds exactly the keys authored.

    Killing mutation: a stated container left uncompleted, the floating list's read of its
    averaging method raising and the deal skipped."""
    legs = {leg['Reference']: leg for deal in BOOK for leg in deal.get('Children', ())}
    stated = [dict(legs['SWPT_FLOAT'], Reference='FLOAT'), dict(legs['NS_FIXED'], Reference='FIXED')]
    omitted = [dict(leg, Cashflows={key: value for key, value in leg['Cashflows'].items() if key not in (
        'Averaging_Method', 'Compounding_Method', 'Compounding')}) for leg in stated]
    (lean, lean_stats), (full, full_stats) = marks(omitted), marks(stated)
    assert 'Deals Skipped' not in lean_stats and 'Deals Skipped' not in full_stats, lean_stats
    assert lean == full and {'FLOAT', 'FIXED'} <= set(lean), (lean, full)
    field = schema.DealFields(omitted[0], instruments.CFFloatingInterestListDeal)
    assert field['Cashflows']['Averaging_Method'] == 'Average_Rate'
    assert set(field['Cashflows']) == set(omitted[0]['Cashflows'])


def test_a_commodity_forward_omitting_its_forward_date_is_read_at_the_spot():
    """`Forward_Date` is a convention: left out, the forward is read at the spot and carried to its
    maturity, so on a zero-carry commodity the trial's forward validates and marks `Units S D(T)`,
    50 x 1,000 x e^-0.04; stated at the maturity it marks `Units F(T) D(T)` off the curve's 1,025.

    KILLING MUTATION: the date declared a placeholder (`shown=`), which refuses the omitted date at
    booking.
    """
    import trial_commodity as trial
    factors = dict(trial.FACTORS, **{
        'CommodityPrice.METAL': dict(trial.FACTORS['CommodityPrice.METAL'], Interest_Rate='ZERO'),
        'InterestRate.ZERO': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                              'Curve': utils.Curve([], [[0.0, 0.0], [5.0, 0.0]])}})
    spot = dict(trial.DEALS[0], Reference='SPOT')
    assert schema.validate_instrument(construct_instrument(dict(spot), {})) == []
    valued, _ = marks([spot, dict(spot, Reference='DATED', Forward_Date=WORLD_EXPIRY)], factors)
    discount = math.exp(-0.04 * (WORLD_EXPIRY - WORLD_BASE).days / 365.0)
    assert float.fromhex(valued['SPOT']) == pytest.approx(50.0 * 1000.0 * discount, rel=1e-14)
    assert float.fromhex(valued['DATED']) == pytest.approx(50.0 * 1025.0 * discount, rel=1e-14)


def test_an_equity_binary_settles_at_its_expiry_where_it_states_no_settlement_date():
    """`Settlement_Date` on an equity binary is a convention, the expiry its declared settlement
    falls back to: omitted, blank and stated at the expiry, the trial binary validates and marks
    one number, bit for bit.

    KILLING MUTATIONS: the date declared a placeholder (`shown=`), which names it at booking; the
    date read as `get('Settlement_Date', expiry)`, under which a blank one meets `'' - Timestamp`
    and the deal is skipped.
    """
    import trial_equity as trial
    binary = next(deal for deal in trial.DEALS if deal['Reference'] == 'EQBIN')
    assert 'Settlement_Date' not in binary
    assert schema.validate_instrument(construct_instrument(dict(binary), {})) == []
    valued, stats = marks([dict(binary, Reference='OMITTED'),
                           dict(binary, Reference='BLANK', Settlement_Date=''),
                           dict(binary, Reference='AT_EXPIRY', Settlement_Date=binary['Expiry_Date'])])
    assert 'Deals Skipped' not in stats, stats
    assert valued['OMITTED'] == valued['BLANK'] == valued['AT_EXPIRY'], valued
    assert math.isfinite(float.fromhex(valued['OMITTED'])) and float.fromhex(valued['OMITTED']) != 0.0


# --------------------------------------------------------------------------------------------
# nothing else moved
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('filename', sorted(PINNED))
def test_a_job_document_keeps_its_plan_hash_and_its_factor_universe(filename):
    """The HARD acceptance, per document: the program and the want-list are what they were, and a
    `Quasi_Seed` stated on its calculation moves neither hash, a seed being a replay coordinate of
    its own.

    Killing mutations: the conventions written into the block at construction; `Quasi_Seed` left in
    the plan, which moves every pin."""
    context = derivus.Context()
    context.load_json(os.path.join(FIXTURES, filename))
    universe = context.current_cfg.factor_universe()
    plan, resolved, missing = PINNED[filename]
    assert context.plan_hash() == plan
    assert (len(universe['resolved']), len(universe['missing'])) == (resolved, missing)
    with open(os.path.join(FIXTURES, filename)) as f:
        document = json.load(f)
    document['Calc']['Calculation']['Quasi_Seed'] = 7
    seeded = derivus.Context()
    seeded.load_json((json.dumps(document), filename))
    assert (seeded.plan_hash(), seeded.values_hash()) == (plan, context.values_hash())


def test_every_deal_in_every_job_document_holds_exactly_its_authored_block():
    """The invariant behind the pinned hashes, over every document in the tree that loads: the
    constructed deal's field dict IS the `.Deal` block the file carries. No constructor writes into
    it any more - `NettingCollateralSet` used to `setdefault` three keys the declaration now says.

    Killing mutation: the conventions written into the block at construction.
    """
    paths = sorted(glob.glob(os.path.join(FIXTURES, '*.json')) +
                   glob.glob(os.path.join(ROOT, 'data', '*', 'job_*.json')))
    checked = 0
    for path in paths:
        with open(path, 'rt', encoding='utf-8') as handle:
            raw = handle.read()
        if '".Deal"' not in raw:
            continue
        context = derivus.Context()
        context.load_json(path)
        authored = []
        stack = [json.loads(raw)]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if isinstance(node.get('.Deal'), dict):
                    authored.append(node['.Deal'])
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
        built = list(context.current_cfg.walk_deals())
        assert len(built) == len(authored), path
        wrote = [set(block) for block in authored]
        for deal in built:
            assert set(deal.field) in wrote, '{}: {} carries keys no author wrote - {}'.format(
                path, deal.field.get('Reference'), sorted(set(deal.field).difference(*wrote)))
            checked += 1
    assert checked, 'the sweep found no deals to check'


#: The fields of the SAME `FXBarrierOption` block whose declared default is a blank panel's value
#: and not the engine's meaning. Dropping one is a schema-INVALID document, and the value beside
#: each is what completing it would have priced.
NOT_COMPLETABLE = [('Barrier_Type', 6.3673278714), ('Buy_Sell', 78.9325214257),
                   ('Option_Type', 78.9325214257)]


@pytest.mark.parametrize('key,silent', NOT_COMPLETABLE, ids=[k for k, _ in NOT_COMPLETABLE])
def test_an_economic_field_is_refused_by_name_and_does_not_price(key, silent):
    """The seam's own hazard, gated at the booking rather than at the skip. `FXBarrierOption`'s
    direction and side are placeholders, so a blanket completion flips a Down_And_Out to its In at
    6.37, against 78.93 for the deal the author meant.
    The block is now REFUSED BY NAME before anything prices it, and a pricing run still leaves no
    row: a placeholder keeps its `KeyError` and the loader's skip is the last line, not the first.

    Killing mutation: every declared default completed, placeholders included.
    """
    block = barrier_deal('Down_And_Out', 1.12, 1.25, 'Call', **FURNISHED)
    del block[key]
    deal = construct_instrument(dict(block), {})
    assert '{} is not stated'.format(key) in schema.validate_instrument(deal)

    try:
        priced = price(block)
    except AssertionError:
        return                                              # skipped: no row of its own, as before
    assert priced != priced, (
        '{} was completed: the deal priced {!r} where the author meant {!r}'.format(
            key, priced, silent))


#: A forward settlement as a fixed cashflow list states it.
SETTLEMENT = {'Settlement_Date': pd.Timestamp('2025-01-02'), 'Settlement_Amount': 1.0e6,
              'Repo_Rate': 'USD-OIS', 'Settlement_Rate': 'USD-OIS'}


@pytest.mark.parametrize('key', sorted(SETTLEMENT))
def test_a_floating_list_refuses_every_settlement_field_by_name(key):
    """A floating list shares the cashflow-list group's forward-settlement fields and its pricer
    reads none of them: stated, each is refused at booking, so no curve it names is discovered.

    Killing mutation: the key dropped from `CFFloatingInterestListDeal.validate`."""
    import trial_rates
    block = trial_rates.float_list('FLOAT', 'Buy', [])
    assert schema.validate_instrument(construct_instrument(dict(block), {})) == []
    stated = dict(block, **{key: SETTLEMENT[key]})
    assert '{} is stated, and a floating cashflow list settles no forward'.format(key) in         schema.validate_instrument(construct_instrument(stated, {}))


#: Every type written on the FX option base, whose strike it declares.
FX_OPTIONS = sorted(deal_type for deal_type, sections in schema.mapping['Instrument']['types'].items()
                    if 'FXOptionBase.Fields' in sections)


@pytest.mark.parametrize('deal_type', FX_OPTIONS)
def test_an_fx_option_is_refused_a_strike_left_out(deal_type):
    """An FX strike is required: left out or stated null it is refused by name at booking on every
    FX option type, and a stated level books, zero included.

    Killing mutation: the strike declared with a 0.0 placeholder - one left out is not stated
    rather than required."""
    def said(**stated):
        block = dict({'Object': deal_type, 'Reference': 'K'}, **stated)
        return schema.validate_instrument(construct_instrument(block, {}))
    assert 'Strike_Price is required' in said()
    assert 'Strike_Price is required' in said(Strike_Price=None)
    for level in (0.0, 1.1):
        assert 'Strike_Price is required' not in said(Strike_Price=level)


#: Two types stacking the pricing block, each stated in full.
PRICED = [
    rates_world.par_swap('SWAP', 'USD', 'USD-PROJ', 'USD', 3, 4.5),
    {'Object': 'EquityForwardDeal', 'Reference': 'FWD', 'Currency': 'USD', 'Discount_Rate': 'USD',
     'Equity': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Units': 100.0,
     'Forward_Price': 95.0, 'Maturity_Date': WORLD_EXPIRY}]


@pytest.mark.parametrize('block', PRICED, ids=[block['Object'] for block in PRICED])
def test_a_deal_is_refused_a_blank_or_missing_currency(block):
    """A deal states the currency it is priced in: omitted, or stated blank as a front end
    round-trips a field left empty, it is refused by name at booking, and the same deal stating
    one books.

    Killing mutation: the pricing block's `Currency` declared with a blank placeholder, under which
    neither is refused as required."""
    def said(stated):
        return schema.validate_instrument(construct_instrument(dict(stated), {}))
    assert said(block) == []
    assert 'Currency is required' in said(dict(block, Currency=''))
    assert 'Currency is required' in said({k: v for k, v in block.items() if k != 'Currency'})


#: Two placeholders a front end round-trips blank, each on a deal stating its other terms: an
#: option's surface and a share's currency.
BLANKED = [
    ({'Object': 'EquityOptionDeal', 'Reference': 'OPT', 'Currency': 'USD', 'Discount_Rate': 'USD',
      'Equity': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
      'Strike_Price': 100.0, 'Units': 10.0, 'Expiry_Date': WORLD_EXPIRY}, 'Equity_Volatility'),
    ({'Object': 'EquityDeal', 'Reference': 'SHR', 'Currency': 'USD', 'Equity': 'EQ',
      'Buy_Sell': 'Buy', 'Units': 10.0, 'Investment_Horizon': WORLD_EXPIRY}, 'Currency')]


@pytest.mark.parametrize('block,key', BLANKED, ids=[block['Object'] for block, _ in BLANKED])
def test_a_placeholder_stated_blank_is_refused_by_name_and_does_not_price(block, key):
    """A placeholder stated as the blank a front end sends for an empty box states nothing: the
    deal is refused by name at booking and the run leaves it no row, while the same deal stating
    the field books clean and marks.

    Killing mutation: `schema.validate_block` taking a placeholder as unstated on `value is None`
    alone, under which the blank books clean and the run skips it."""
    def refused(stated):
        context = derivus.Context()
        context.load_json((json.dumps(book([stated]), cls=CustomJsonEncoder), 'blank'))
        return context.validate()['deals']

    reference, blank = block['Reference'], dict(block, **{key: ''})
    assert refused(block) == {} and reference in marks([block])[0]
    assert refused(blank) == {reference: ['{} is not stated'.format(key)]}
    assert reference not in marks([blank])[0]


def test_an_equity_option_omitting_its_surface_is_refused_by_name_and_does_not_price():
    """The option base's `Equity_Volatility` is a placeholder the option reads by name: omitted, it
    is refused by name at booking and the compile skips the option naming the field, leaving no row.

    Killing mutation: `EquityOptionDeal` reading its surface behind a `.get` again, under which the
    omitted option compiles to no surface and marks NaN."""
    block, key = BLANKED[0]
    omitted = {k: v for k, v in block.items() if k != key}
    assert '{} is not stated'.format(key) in schema.validate_instrument(
        construct_instrument(dict(omitted), {}))
    assert block['Reference'] not in marks([omitted])[0]


def test_a_share_omitting_its_currency_is_refused_by_name_and_the_want_list_walks_on():
    """`EquityDeal.reset` reads the share's `Currency` by name, so a share omitting it raised in the
    factor walk and `validate` died on `KeyError: 'Currency'`. The want-list walk leaves such a deal
    out, its declarations naming the field: `validate` answers by name, and the option booked after
    the share still reaches its surface.

    Killing mutation: the want-list walk re-raising a deal's `KeyError`, under which `validate`
    raises."""
    share, key = BLANKED[1]
    context = derivus.Context()
    context.load_json((json.dumps(book([{k: v for k, v in share.items() if k != key}, BLANKED[0][0]]),
                                  cls=CustomJsonEncoder), 'omitted'))
    assert context.validate() == {'deals': {'SHR': ['Currency is not stated']}, 'factors': [],
                                  'calculation': []}
    assert 'EquityPriceVol.EQ' in context.describe()['factors']['resolved']


def test_an_fx_option_offers_the_one_exercise_style_it_prices():
    """`FXOptionDeal` and `FXTARFOptionDeal` offer `Option_Style: European` alone, the style their
    pricers price, so a deal stating `American` is refused by name rather than priced as the
    European it would silently have been.

    Killing mutation: `American` offered again on either type."""
    for object_type, extra in (('FXOptionDeal', {}), ('FXTARFOptionDeal', {
            'LeverageNotional': 2000.0, 'TargetLevel': 1e9, 'InvertedTarget': False, 'Barrier': 1.1,
            'TARF_ExpiryDates': [[WORLD_EXPIRY, WORLD_EXPIRY + pd.DateOffset(days=2)]]})):
        context = derivus.Context()
        context.load_json((json.dumps(book([fx_leg(
            object_type, 'FXO', Expiry_Date=WORLD_EXPIRY, Option_Style='American', **extra)]),
            cls=CustomJsonEncoder), 'american'))
        assert context.validate()['deals'] == {
            'FXO': ["Option_Style is 'American', not one of European"]}, object_type


def validated(deals):
    """`Context.validate`'s messages per deal for a book of `deals`."""
    context = derivus.Context()
    context.load_json((json.dumps(book(deals), cls=CustomJsonEncoder), 'refused'))
    return context.validate()['deals']


def booked(document, body, tmp_path, monkeypatch):
    """The service's answer to one `/book/deals` request `body` on a live book of `document`."""
    from fastapi.testclient import TestClient
    from derivus import schema, service, spine

    monkeypatch.delenv('DV_SPINE_HOME', raising=False)
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    monkeypatch.setenv('DV_SPINE_ACTOR', 'desk')
    path = tmp_path / 'book.json'
    wire = json.loads(json.dumps(document, cls=CustomJsonEncoder))
    path.write_text(json.dumps(wire), newline='\n')
    service.BOOK = service.open_book(str(path))
    try:
        client = TestClient(service.app)
        book_id = service.book_name(wire)
        for idx, entry in enumerate(wire['Calc']['Deals']['Deals']['Children']):
            deal = entry['Instrument']['.Deal']
            if deal.get('Object') == 'NettingCollateralSet':
                ref = deal['Reference']
                cpty = (deal.get('Credit_Support_Amounts') or {}).get('Counterparty') or 'CPTY_' + ref
                terms = {k: v for k, v in deal.items() if k not in ('Children', 'Opening_Balance', 'Collateral_Assets')}
                terms.setdefault('Netted', 'True')
                terms.setdefault('Collateralized', 'False')
                client.post('/book/entities', json={'entity': cpty, 'name': cpty})
                client.post('/book/agreements', json={'agreement': ref, 'entity': cpty, 'kind': 'ISDA', 'terms': terms})
                for cidx, child in enumerate(entry.get('Children', ())):
                    spine.book(schema.instrument_of(child), 1.0, cpty, ref,
                               'SEED-{}-{}'.format(idx, cidx), actor_name='desk', book_name=book_id)
        if body.get('action', 'add') == 'add' and not (
                body.get('agreement') or body.get('parent_reference')):
            client.post('/book/entities', json={'entity': 'CPTY_DEF', 'name': 'CPTY_DEF'})
            client.post('/book/agreements', json={
                'agreement': 'NS_DEF', 'entity': 'CPTY_DEF', 'kind': 'ISDA',
                'terms': {'Object': 'NettingCollateralSet', 'Reference': 'NS_DEF',
                          'Netted': 'True', 'Collateralized': 'False',
                          'Credit_Support_Amounts': {'Counterparty': 'CPTY_DEF'}}})
            body = dict(body, agreement='NS_DEF', quantity=1.0, execution_reference='EXEC-DEF')
        service.BOOK.read()
        return client.post(
            '/book/deals', content=json.dumps(body, cls=CustomJsonEncoder),
            headers={'content-type': 'application/json'}).json()
    finally:
        service.BOOK = None


def test_a_netting_set_stating_it_is_not_netted_is_refused_by_name_and_a_run_says_so(
        tmp_path, caplog, monkeypatch):
    """The engine nets every set's deals, so `Netted` offers `True` alone: a set stating `False`
    is refused by name at validation and at booking. A run compiling it anyway, beside a swap
    stating half the index and one leaving its rate blank, says so in one line counting the two
    that state what the engine does not take and nothing of the blank one, and marks the book as
    it marks the one stating neither, to the bit.

    Killing mutations: `Netted` offering `False` again, under which validation and booking pass the
    set and the line counts one deal; `Calculation.parameters` saying nothing of refused terms;
    `schema.refused_terms` counting a field left out (`validate_instrument`), under which the line
    counts the blank swap and names three deals."""
    swap = rates_world.par_swap('SWAP', 'USD', 'USD-PROJ', 'USD', 3, 4.5)
    netted = {'Object': 'NettingCollateralSet', 'Reference': 'NS', 'Collateralized': 'False',
              'Children': [swap]}
    said = "Netted is 'False', not one of True"

    assert validated([dict(netted, Netted='False')]) == {'NS': [said]}
    outcome = booked(book([netted]), {
        'action': 'amend', 'deal_path': '0', 'fields': {'Netted': 'False'}}, tmp_path, monkeypatch)
    assert outcome['written'] is False and outcome['refused'] == [said]
    blank = dict(swap, Reference='BLANK', Swap_Rate='')
    plain = dict(netted, Children=[swap, dict(swap, Reference='HALF'), blank])
    stating = dict(plain, Netted='False', Children=[
        swap, dict(swap, Reference='HALF', Rate_Multiplier=0.5), blank])
    with caplog.at_level(logging.WARNING):
        assert marks([stating])[0] == marks([plain])[0]
    assert [record.getMessage() for record in caplog.records
            if 'the engine does not take' in record.getMessage()] == [
        '2 deals state terms the engine does not take, run as it reads them: '
        'NettingCollateralSet.Netted 1, SwapInterestDeal.Rate_Multiplier 1 (NS, HALF)']


def test_a_swap_stating_a_rate_multiplier_other_than_one_is_refused_by_name(tmp_path, monkeypatch):
    """The floating leg pays the index plus `Floating_Margin`, so a swap stating a multiple of the
    index other than one is refused by name at validation and at booking, and the full ticket
    stating one passes.

    Killing mutation: `SwapInterestDeal.validate` deleted, under which both pass the half-index
    swap."""
    swap = rates_world.par_swap('SWAP', 'USD', 'USD-PROJ', 'USD', 3, 4.5)
    half = dict(swap, Reference='HALF', Rate_Multiplier=0.5)
    said = ('Rate_Multiplier is 0.5, and the engine takes 1 alone: the floating leg pays the '
            'index plus Floating_Margin')

    assert validated([swap, half]) == {'HALF': [said]}
    outcome = booked(book([swap]), {'action': 'add', 'deal': half}, tmp_path, monkeypatch)
    assert outcome['written'] is False and outcome['refused'] == [said]


def test_an_option_stated_on_a_forward_is_refused_by_name(tmp_path, monkeypatch):
    """Every option is priced on spot, so `Option_On_Forward` offers `No` alone: an option stating
    `Yes` is refused by name at validation and at booking rather than priced as the option on spot
    it would silently have been.

    Killing mutation: `Yes` offered again, under which both pass it."""
    option = fx_leg('FXOptionDeal', 'FXO', Expiry_Date=WORLD_EXPIRY, Option_On_Forward='Yes')
    said = "Option_On_Forward is 'Yes', not one of No"

    assert validated([option]) == {'FXO': [said]}
    outcome = booked(book([]), {'action': 'add', 'deal': option}, tmp_path, monkeypatch)
    assert outcome['written'] is False and outcome['refused'] == [said]


def test_a_partial_time_barrier_paid_in_a_third_currency_reaches_its_rate():
    """A partial-time barrier on EUR/USD paid in sterling settles in sterling, so discovery reaches
    the pound's rate and its curve, as for every type declaring a `Payoff_Currency`; unreached, a
    collateralised set converting that settlement was skipped on `Cannot find FxRate.GBP`.

    Killing mutation: the barrier's `Payoff_Currency` declared without `factors=['FxRate']`, under
    which neither is discovered."""
    deal = fx_leg('FXPartialTimeBarrierOption', 'PKO', Expiry_Date=WORLD_EXPIRY, Payoff_Currency='GBP',
                  Barrier_Type='Down_And_Out', Barrier_Price=1.15,
                  Barrier_Limit_Date=WORLD_BASE + pd.DateOffset(months=6))
    job = book([deal])
    job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update({
        'FxRate.GBP': {'Domestic_Currency': None, 'Interest_Rate': 'GBP', 'Spot': 1.3},
        'InterestRate.GBP': dict(FACTORS['InterestRate.USD'], Currency='GBP')})
    context = derivus.Context()
    context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'sterling'))
    assert {'FxRate.GBP', 'InterestRate.GBP'} <= set(context.describe()['factors']['resolved'])


def test_a_calculation_omitting_a_blank_default_is_refused_unless_the_blank_means_none():
    """A calculation is completed before it is judged, so a placeholder declared blank completes to
    a blank that states nothing: a hedging run omitting its `Base_Date` is refused by name, and one
    omitting its `Calendar` or `Observed_Scenario`, whose blank means none, is judged clean.

    Killing mutations: `schema.validate_block` taking a placeholder as unstated on `value is None`
    alone, under which the block omitting its date is judged clean and `validate` dies in the factor
    walk on `KeyError: 'Base_Date'`; either of the two declared a placeholder (`shown=''`), under
    which omitting it is refused as not stated."""
    def refused(*omitted):
        with open(os.path.join(FIXTURES, 'policy_test_simulate_only.json')) as f:
            document = json.load(f)
        for key in omitted:
            document['Calc']['Calculation'].pop(key, None)
        context = derivus.Context()
        context.load_json((json.dumps(document), 'hedge'))
        return context.validate()['calculation']

    assert refused('Calendar', 'Observed_Scenario') == []
    assert refused('Base_Date') == ['Base_Date is not stated']


#: The three types whose equity surface only a compo or quanto reads, each stated in full, beside
#: what pays it in a currency other than the equity's: a forward's or a leg's Payoff_Currency, a
#: swaplet list's own Currency against its Equity_Currency.
CROSSED = [
    (PRICED[1], {'Payoff_Currency': 'EUR'}),
    (EQUITY_LEG, {'Payoff_Currency': 'EUR'}),
    ({'Object': 'EquitySwapletListDeal', 'Reference': 'EQSL', 'Currency': 'USD', 'Discount_Rate': 'USD',
      'Equity': 'EQ', 'Equity_Volatility': 'EQ', 'Equity_Currency': 'USD', 'Buy_Sell': 'Buy',
      'Amount_Type': 'Shares', 'Cashflows': {'Items': [{
          'Start_Date': WORLD_BASE, 'End_Date': WORLD_EXPIRY, 'Payment_Date': WORLD_EXPIRY, 'Amount': 1e4,
          'Start_Multiplier': 1.0, 'End_Multiplier': 1.0, 'Dividend_Multiplier': 0.0,
          'Quanto_FX_Rate': 0.0}]}},
     {'Currency': 'EUR'})]


@pytest.mark.parametrize('block,crossed', CROSSED, ids=[block['Object'] for block, _ in CROSSED])
def test_an_equity_surface_is_stated_by_a_compo_or_quanto_alone(block, crossed):
    """A deal stating no Equity_Volatility books with nothing to say, a Quanto in its own currency
    too; paid across a currency pair as a Quanto or a Compo it is refused by name, and books once it
    names the surface.

    Killing mutations: the surface declared a placeholder, under which the Standard deal is refused
    as not stated; the type's `validate()` removed, under which the crossed quanto books; the
    currency comparison dropped from it, under which the quanto in its own currency is refused."""
    def said(**stated):
        lean = {key: value for key, value in block.items() if key != 'Equity_Volatility'}
        return schema.validate_instrument(construct_instrument(dict(lean, **stated), {}))
    assert said() == []
    assert said(Payoff_Type='Quanto') == []
    for payoff_type in ('Quanto', 'Compo'):
        assert said(Payoff_Type=payoff_type, **crossed) == [
            'Equity_Volatility is not stated, and a {} payoff reads the pair\'s correlation off '
            'it'.format(payoff_type)]
        assert said(Payoff_Type=payoff_type, Equity_Volatility='EQ', **crossed) == []


@pytest.mark.parametrize('block,crossed', CROSSED, ids=[block['Object'] for block, _ in CROSSED])
def test_a_blank_equity_surface_is_no_surface_to_factor_discovery(block, crossed):
    """A Quanto paid across the pair stating a blank Equity_Volatility is refused by name at booking
    and reaches the factors of the same deal stating none; stating the surface adds it, the pair's
    correlation off it and the pair's FX surface.

    Killing mutation: discovery's `EquityPrice` condition reading `is not None` again, under which the
    blank surface names `Correlation.EquityPrice./FxRate.EUR.USD`, a factor with an empty token."""
    def read(**stated):
        lean = {key: value for key, value in block.items() if key != 'Equity_Volatility'}
        context = derivus.Context()
        context.load_json((json.dumps(
            book([dict(lean, Payoff_Type='Quanto', **crossed, **stated)]), cls=CustomJsonEncoder), 'surface'))
        factors = context.describe()['factors']
        return context.validate()['deals'], set(factors['resolved'] + factors['missing'])

    refused, blank = read(Equity_Volatility='')
    assert refused == {block['Reference']: [
        'Equity_Volatility is not stated, and a Quanto payoff reads the pair\'s correlation off it']}
    assert blank == read()[1]
    booked, named = read(Equity_Volatility='EQ')
    assert booked == {} and named - blank == {
        'EquityPriceVol.EQ', 'Correlation.EquityPrice.EQ/FxRate.EUR.USD', 'FXVol.EUR.USD'}


@pytest.mark.parametrize('reference,unread', [('SWPT', 'InterestRateVol'), ('CAP', 'InterestYieldVol')])
def test_a_rate_option_asks_the_market_for_the_one_space_it_reads(reference, unread):
    """The book's swaption reads its swaption space and its cap its caplet space: on a market
    without the other's, each misses no factor and resolves none of that type.

    Killing mutation: a volatility field declaring both types, the unread one reported missing."""
    job = book([next(deal for deal in BOOK if deal['Reference'] == reference)])
    del job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][unread + '.USD-PROJ']
    context = derivus.Context()
    context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'space'))
    factors = context.describe()['factors']
    assert not factors['missing'] and not any(name.startswith(unread) for name in factors['resolved'])


def test_a_blank_date_default_keeps_its_named_refusal():
    """`Expiry_Date` declares `''`, and a blank Date is not an absent one: completed, it reaches a
    date comparison as a `str` and the deal dies four layers down on
    `'<' not supported between instances of 'Timestamp' and 'str'` instead of naming the field.

    Killing mutation: every declared default completed, placeholders included."""
    block = barrier_deal('Down_And_Out', 1.12, 1.25, 'Call', **FURNISHED)
    del block['Expiry_Date']
    with pytest.raises(KeyError) as refusal:
        price(block)
    assert 'Expiry_Date' in str(refusal.value)


# --------------------------------------------------------------------------------------------
# a sparse document and a full one are ONE document
# --------------------------------------------------------------------------------------------
def reading(value):
    """The value a reader sees - a utils container by its rows, a scaled rate by its amount, a
    container by its children's. Two completions of one declaration are equal by this and not by
    identity."""
    if isinstance(value, dict):
        return {key: reading(child) for key, child in value.items()}
    return getattr(value, 'data', getattr(value, 'amount', value))


def furnished(block):
    """`block` with every CONVENTION its type declares written out at the declared value, legs
    included - the FULL document a sparse one has to price identically to."""
    cls = getattr(instruments, block['Object'])
    full = dict(cls.defaults, **{k: v for k, v in block.items() if k != 'Children'})
    if 'Children' in block:
        full['Children'] = [furnished(child) for child in block['Children']]
    return full


def stripped(block):
    """`block` with every convention it states AT the declared value removed - what an author who
    wrote only the terms would have posted. A stated value that DIFFERS stands, as does every
    placeholder whatever it carries."""
    declared = getattr(instruments, block['Object']).defaults
    out = {}
    for key, value in block.items():
        if key == 'Children':
            out[key] = [stripped(child) for child in value]
        elif key not in declared or reading(value) != reading(declared[key]):
            out[key] = value
    return out


def book(deals, names=None):
    """A base-valuation job document over `deals` on the world `names` files, in the wire form
    `Context.load_json` reads."""
    def node(deal):
        block = {key: value for key, value in deal.items() if key != 'Children'}
        out = {'Instrument': {'.Deal': block}}
        if deal.get('Children'):
            out['Children'] = [node(child) for child in deal['Children']]
        return out

    return {'Calc': {
        'Calculation': {'Object': 'BaseValuation', 'Base_Date': WORLD_BASE, 'Currency': 'USD',
                        'MCMC_Simulations': 1},
        'CalendDataFile': CALENDARS,
        'Deals': {'Reference': 'defaults',
                  'Deals': {'Children': [node(deal) for deal in deals]}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': {
            'System Parameters': {'Base_Currency': 'USD', 'Base_Date': WORLD_BASE},
            'Valuation Configuration': {}, 'Price Factors': world(names)}}}}


def printed(index, *rows):
    """`{'Fixings.<index>': block}`, the static factor filing each `(day, level)` of `rows`, in the
    wire form a document's `Price Factors` carries."""
    return {'Fixings.' + index: {'Values': {'.DateList': [
        [{'.Timestamp': pd.Timestamp(day).strftime('%Y-%m-%d')}, level] for day, level in rows]}}}


def marks(deals, factors=None, system=None, names=None):
    """`{reference: mark as hex}` for one document, `factors` beside the world `names` files and
    `system` beside its System Parameters, and the statistics the run reported."""
    job = book(deals, names)
    job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(factors or {})
    job['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters'].update(system or {})
    context = derivus.Context()
    context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'defaults'))
    _, answer = context.run_job()
    frame = answer['Results']['mtm']
    return ({str(reference): float(value).hex() for reference, value
             in zip(frame['Reference'], frame['Value'])}, answer['Stats'])


def simulated(deals, curves, factors=None, sigma=0.01, prec=None, system=None, models=None,
              names=None, **calculation):
    """A credit Monte Carlo over `deals` held under one netting set on the world `names` files, a
    Hull-White of volatility `sigma` on each of `curves` and `models` `{factor: (model, block)}`
    beside them, `system` beside the System Parameters, through the JSON contract and in the torch
    precision `prec` where one is given: `(calculation, output)`."""
    job = json.loads(json.dumps(book(deals, names), cls=CustomJsonEncoder))
    calc = job['Calc']
    calc['Calculation'] = dict({
        'Object': 'CreditMonteCarlo', 'Base_Date': calc['Calculation']['Base_Date'], 'Currency': 'USD',
        'Time_Grid': '0d 3m(3m)', 'Batch_Size': 256, 'Random_Seed': 1, 'DealLevel': True}, **calculation)
    calc['Deals']['Deals']['Children'] = [{'Instrument': {'.Deal': {
        'Object': 'NettingCollateralSet', 'Reference': 'NS', 'Netted': 'True',
        'Collateralized': 'False'}}, 'Children': calc['Deals']['Deals']['Children']}]
    market = calc['MergeMarketData']['ExplicitMarketData']
    market['System Parameters'].update(system or {})
    market['Price Factors'].update(json.loads(json.dumps(factors or {}, cls=CustomJsonEncoder)))
    market['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': {'InterestRate': 'HullWhite1FactorInterestRateModel'}, 'modelfilters': {}}}
    market['Price Models'] = {'HullWhite1FactorInterestRateModel.' + curve: {
        'Alpha': 0.05, 'Lambda': 0.0, 'Quanto_FX_Correlation': 0.0,
        'Quanto_FX_Volatility': {'.Curve': {'meta': [], 'data': [[0.0, 0.0], [10.0, 0.0]]}},
        'Sigma': {'.Curve': {'meta': [], 'data': [[0.0, sigma], [10.0, sigma]]}}}
        for curve in curves}
    for factor, (model, block) in (models or {}).items():
        kind, name = factor.split('.', 1)
        market['Model Configuration']['.ModelParams']['modelfilters'].setdefault(kind, []).append(
            [['ID', name], model])
        market['Price Models'][model + '.' + name] = json.loads(json.dumps(block, cls=CustomJsonEncoder))
    context = derivus.Context()
    context.load_json((json.dumps(job), 'simulated'))
    return context.run_job() if prec is None else derivus.run_cmc(context.current_cfg, prec=prec)


def test_a_document_stating_only_its_terms_prices_the_full_one_to_the_bit():
    """TEN TYPES, both ways. Every deal is authored in full, `stripped` takes out the conventions
    it states at the declared value and `furnished` writes every one of them back, and the two
    documents price bit-identically - a swap, a deposit, a FRA, a swaption over its two legs, a
    cap, an FX option, a TARF, an accumulator, a barrier and a netting set over a cashflow list.

    Both documents are checked to have priced: a completion that failed leaves NO row, which is the
    failure this whole seam exists to end, so a missing reference fails before the hexes are read.
    The swaption's own legs mark NaN by construction - they are priced by its `post_process`
    rather than on their own rows - so what those two hold here is the COMPILE, which is where a
    missing field has always shown up.

    Killing mutation: no convention completed.
    """
    def dropped(deal):
        return len(furnished(deal)) - len(stripped(deal)) + sum(
            dropped(child) for child in deal.get('Children', ()))

    lean, full = [stripped(deal) for deal in BOOK], [furnished(deal) for deal in BOOK]
    # the admin group's Product_Class convention among them, one on each of the fourteen deals
    assert sum(dropped(deal) for deal in BOOK) == 174

    lean_marks, lean_stats = marks(lean)
    full_marks, full_stats = marks(full)
    assert lean_stats.get('Deals Skipped', 0) == full_stats.get('Deals Skipped', 0) == 0
    assert set(lean_marks) == set(full_marks)
    assert {deal['Reference'] for deal in BOOK} <= set(lean_marks)
    assert lean_marks == full_marks, [key for key in lean_marks
                                      if lean_marks[key] != full_marks[key]]
    assert all(lean_marks[deal['Reference']] != float(0).hex() for deal in BOOK
               if deal['Object'] != 'NettingCollateralSet')


def blanked(block):
    """`block` stating only its terms, and every other convention its type declares a value for
    stated blank, legs included - what a front end posts back for a box nobody filled."""
    declared = getattr(instruments, block['Object']).defaults
    lean = stripped(block)
    out = dict({key: '' for key, value in declared.items() if schema.stated(value)}, **lean)
    if 'Children' in block:
        out['Children'] = [blanked(child) for child in block['Children']]
    return out


def test_a_deal_stating_a_convention_blank_prices_as_one_omitting_it_to_the_bit():
    """A convention stated blank reads as one left out (`schema.stated`), whatever a reader asks of
    it by name. The ten types of `BOOK` state only their terms, then every other convention their
    types declare a value for blank - a frequency, a day count, a timing, a rebate, a swaption's
    settlement style, a set's credit support terms, their legs' among them - and the two documents
    price bit-identically, every deal priced.

    Killing mutation: `DealFields.__getitem__` completing a convention stated null alone, which
    hands a pricer the blank: a blank frequency fails the whole job, a blank day count skips its
    deal, a blank rebate or settlement style marks it NaN and a blank FRA payment timing moves its
    mark by one percent.
    """
    lean, blank = [stripped(deal) for deal in BOOK], [blanked(deal) for deal in BOOK]

    def added(deal, thin):
        return len(set(deal) - set(thin)) + sum(
            added(*legs) for legs in zip(deal.get('Children', ()), thin.get('Children', ())))
    assert sum(added(deal, thin) for deal, thin in zip(blank, lean)) == 77

    lean_marks, lean_stats = marks(lean)
    blank_marks, blank_stats = marks(blank)
    assert lean_stats.get('Deals Skipped', 0) == blank_stats.get('Deals Skipped', 0) == 0
    assert {deal['Reference'] for deal in BOOK} <= set(lean_marks) == set(blank_marks)
    assert blank_marks == lean_marks, [key for key in lean_marks
                                       if lean_marks[key] != blank_marks[key]]


def test_a_read_with_a_fallback_takes_a_stated_zero_and_passes_over_a_blank():
    """`DealFields.read` answers what a deal states, else the convention its type declares, else the
    reader's fallback, judging both by `schema.stated` as a read by name does: a zero and a false
    are stated, a null and a blank fall through.

    Killing mutation: `read` falling through on truthiness, which reads an autocall stating its
    quanto rate 0.0 as the convention 1.0 and a stated false as the fallback."""
    autocall = instruments.QEDI_CustomAutoCallSwap
    assert schema.DealFields({'FixFXRate': 0.0}, autocall).read('FixFXRate') == 0.0
    assert [schema.DealFields(block, autocall).read('FixFXRate')
            for block in ({}, {'FixFXRate': None}, {'FixFXRate': ''})] == [1.0] * 3
    assert schema.DealFields({'Flag': False}, autocall).read('Flag', True) is False
    assert schema.DealFields({'Flag': ''}, autocall).read('Flag', True) is True


#: Every term an author states that a blank once read off another field
STATED = ('Discount_Rate', 'Pay_Discount_Rate', 'Receive_Discount_Rate', 'Forecast_Rate', 'Interest_Rate',
          'Pay_Interest_Rate', 'Receive_Interest_Rate', 'Reset_Date')
#: A deal of `BOOK` reading one of them, by the term
UNSTATED = {'Discount_Rate': 'FXO', 'Forecast_Rate': 'CAP', 'Interest_Rate': 'SWAP', 'Reset_Date': 'FRA'}


@pytest.mark.parametrize('key', STATED)
def test_validate_names_a_blank_term_on_every_type_declaring_it(key):
    """`validate` names `key` left out or written blank as required, on every deal type declaring
    it - read off the declarations, the alias `FXEuropeanOption` among them - and says nothing else
    of it.

    Killing mutation: `PRICING`'s `Discount_Rate` a convention again (`default=''` for its
    `shown=''`), every type declaring it there passing a blank over.
    """
    types = [name for name, cls in deal_classes() if key in schema.declared_fields(cls)]
    assert types
    for blank in ({}, {key: ''}):
        context = derivus.Context()
        context.load_json((json.dumps(book([dict({'Object': name, 'Reference': name}, **blank) for name in types]),
                                      cls=CustomJsonEncoder), 'blank'))
        said = context.validate()['deals']
        assert {name: [message for message in said.get(name, []) if message.split()[0] == key]
                for name in types} == {name: ['{} is required'.format(key)] for name in types}


@pytest.mark.parametrize('key', sorted(UNSTATED) + ['Currency'])
def test_a_deal_leaving_a_term_out_prices_nothing(key, caplog):
    """A base valuation prices no deal leaving `key` out - an FX option its discount curve, a cap its
    forecast curve, a swap its interest curve, a FRA its reset date, a swap its currency, which its
    dates read: the term is required, so its compile skips the deal before reading anything, counted
    once and logged in the sentence naming the deal and the term, the deposit beside it priced.

    Killing mutations: the run judging every deal's unstated fields (`Config.unstated()` whole in
    `Calculation.parameters`), which refuses the book; the compile's own judgement dropped, the deal
    skipped on the bare `KeyError` its compile raises reading the term; discovery raising the
    `KeyError` a leaf's dates meet on a term it leaves out, the run dying on the swap's currency.
    """
    deal = next(deal for deal in BOOK if deal['Reference'] == UNSTATED.get(key, 'SWAP'))
    caplog.set_level(logging.ERROR)
    marked, stats = marks([{name: value for name, value in deal.items() if name != key}, BOOK[1]])
    assert stats.get('Deals Skipped') == 1 and deal['Reference'] not in marked, (marked, stats)
    assert float.fromhex(marked[BOOK[1]['Reference']]) != 0.0, marked
    assert '{0} {1} {1}: {2} is required - Skipped'.format(deal['Object'], deal['Reference'], key) in [
        record.getMessage() for record in caplog.records]


def test_a_required_number_stated_zero_is_stated():
    """A required number stated as zero is stated: a EUR call struck at zero runs as a base
    valuation and is worth the euros it delivers, their spot discounted on the euro curve, while
    the same call leaving its strike out or stating it null is skipped by its compile and counted,
    valued nothing.

    Killing mutation: `schema.unstated` reading every falsy value as unstated (`not value`), under
    which the zero strike is skipped as the null one is."""
    deal = fx_leg('FXOptionDeal', 'FXO', Expiry_Date=WORLD_EXPIRY, Strike_Price=0.0)
    delivered = deal['Underlying_Amount'] * X0 * math.exp(
        -R_EUR * (WORLD_EXPIRY - WORLD_BASE).days / 365.0)
    assert float.fromhex(marks([deal])[0]['FXO']) == pytest.approx(delivered, rel=1e-12)
    for blank in ({'Strike_Price': None}, {}):
        marked, stats = marks([dict({key: value for key, value in deal.items() if key != 'Strike_Price'},
                                    **blank)])
        assert 'FXO' not in marked and stats.get('Deals Skipped') == 1, (marked, stats)


#: How a book may file each currency's own curve (`world`): under the currency's name with its
#: `FxRate` naming it, under it with none naming it, or under another name with nothing left under
#: the currency's, a share funding on it naming none.
BARE, UNNAMED, RENAMED = {'USD': 'USD', 'EUR': 'EUR'}, {'USD': '', 'EUR': ''}, {
    'USD': 'USD-OIS', 'EUR': 'EUR-ESTR'}


def named_curves(deal, names):
    """`deal`, legs included, naming each curve of a currency as `names` files it."""
    cls = getattr(instruments, deal['Object'])
    out = {}
    for key, value in deal.items():
        if key == 'Children':
            out[key] = [named_curves(child, names) for child in value]
        elif 'InterestRate' not in cls.factor_fields.get(key, ()) or value not in names:
            out[key] = value
        else:
            out[key] = names[value] or value
    return out


def test_a_blank_curve_is_its_currency_s_own_whatever_the_book_calls_it():
    """Every family's trial book (`tests/test_position_scaling.py`), and an equity knock-out its
    history knocked out today, each deal naming its curves as the book files them (`named_curves`)
    and the share and the commodity funding on their currency's own curve naming none, marks to the
    bit as the book stating them: on curves filed under their currencies' names, on the same curves
    with no `FxRate` naming them, and on curves filed under other names with nothing under a bare
    currency. The families reach every deal reading a share's or a commodity's curve, and every FX
    forward growing on its currency's own.

    Killing mutation: a share's or a commodity's blank `Interest_Rate` read as its currency's code,
    under which the renamed book skips every deal reading the curve (`Cannot find
    InterestRate.USD`).
    """
    import test_position_scaling as scaling
    import trial_equity

    knocked = dict(next(deal for deal in trial_equity.DEALS if deal['Reference'] == 'EQKO'),
                   Reference='EQKO_HIT', Barrier_Dates=[WORLD_BASE] + trial_equity.MONTHLY)
    for family, trial in scaling.FAMILIES.items():
        deals = trial.DEALS + [knocked] * (family == 'equity')
        # the knock-out's close today, 85 below its 90
        factors = dict(trial.FACTORS, **(printed('EquityPrice.EQ', (WORLD_BASE, 85.0)) if family == 'equity' else {}))
        # a commodity funding on its currency's own curve, stated in the book and blank beside it
        funded = {key: dict(block, Interest_Rate=block['Currency'])
                  for key, block in trial.FACTORS.items() if key.startswith('CommodityPrice.')}
        stated, _ = marks(deals, dict(factors, **funded))
        assert set(scaling.references(deals)) <= set(stated), family
        for names in (BARE, UNNAMED, RENAMED):
            blank, stats = marks([named_curves(deal, names) for deal in deals], dict(factors, **{
                key: dict(block, Interest_Rate='') for key, block in funded.items()}), names=names)
            assert stats.get('Deals Skipped', 0) == 0, (family, names, stats)
            assert blank == stated, (family, names, sorted(key for key in stated
                                                           if blank.get(key) != stated[key]))
        if family == 'equity':
            assert float.fromhex(stated['EQKO_HIT']) == 500.0, 'the knock-out is its rebate today'


def test_a_credit_monte_carlo_deflates_on_the_base_currency_s_own_curve_whatever_it_states():
    """A credit Monte Carlo on the renamed world over a euro cashflow alone, so no deal reads the
    dollar curve, deflated stochastically on the base currency's own, `USD-OIS`, which the base
    `FxRate` brings into the run. Stating `USD-PROJ` as its deflation curve reports the CVA, the
    FVA and the exposure of the job stating none, to the bit, both funding at `USD-PROJ` over the
    risk-free curve `USD-OIS`. The risk-free curve is read: stated as `USD-PROJ` the funding is a
    spread over itself, an FVA of exactly nil, as is a block stating no curve at all, its blank
    funding curves reading the risk-free one, the base currency's own. With no model on `USD-OIS`
    the stochastic deflation is refused naming it, whatever the job states. `validate` says nothing
    of a document stating a deflation curve, which no calculation declares, nor of a funding block
    naming neither funding curve.

    Killing mutations: the stated deflation curve read again, which deflates the CVA on `USD-PROJ`;
    the stated risk-free curve not read, the base currency's own in its place, which measures the
    funding spread of `USD-PROJ` over `USD-OIS`; the factor walk indexing a funding curve its block
    omits, under which `validate` dies on the key.
    """
    import trial_credit

    cashflow = {'Object': 'FixedCashflowDeal', 'Reference': 'CF', 'Currency': 'EUR', 'Discount_Rate': 'EUR-ESTR',
                'Amount': 1e6, 'Payment_Date': WORLD_EXPIRY}
    credit = {'Calculate': 'Yes', 'Counterparty': 'ISSUER_A', 'Deflate_Stochastically': 'Yes',
              'Stochastic_Hazard_Rates': 'No'}
    funding = {'Calculate': 'Yes', 'Counterparty': 'ISSUER_A', 'Deflate_Stochastically': 'Yes',
               'Funding_Cost_Interest_Curve': 'USD-PROJ',
               'Funding_Benefit_Interest_Curve': 'USD-PROJ'}

    def run(stated='', models=('USD-OIS', 'USD-PROJ'), **curves):
        """`Results` of the job stating `stated` as its deflation curve and `curves` over its
        funding block, which funds at `USD-PROJ` over `USD-OIS`."""
        _, out = simulated([cashflow], models, trial_credit.FACTORS, names=RENAMED,
                           Deflation_Interest_Rate=stated, Credit_Valuation_Adjustment=credit,
                           Funding_Valuation_Adjustment={**funding, 'Risk_Free_Curve': 'USD-OIS', **curves})
        return out['Results']

    neither, both = run(), run('USD-PROJ')
    assert [float(neither[key]) for key in ('cva', 'fva')] == [
        float(both[key]) for key in ('cva', 'fva')]
    assert neither['mtm'].equals(both['mtm']) and float(neither['cva']) > 0.0 != float(neither['fva'])
    assert float(run(Risk_Free_Curve='USD-PROJ')['fva']) == 0.0
    assert float(run(Risk_Free_Curve='', Funding_Cost_Interest_Curve='',
                     Funding_Benefit_Interest_Curve='')['fva']) == 0.0
    with pytest.raises(ValueError, match='Deflate_Stochastically is Yes but USD-OIS has no model'):
        run('USD-PROJ', models=('EUR-ESTR', 'USD-PROJ'))

    def judged(block):
        """What `validate` says of the calculation stating both keys over the funding block `block`."""
        job = json.loads(json.dumps(book([cashflow], RENAMED), cls=CustomJsonEncoder))
        job['Calc']['Calculation'] = dict(
            job['Calc']['Calculation'], Object='CreditMonteCarlo', Currency='USD',
            Deflation_Interest_Rate='USD-PROJ', Funding_Valuation_Adjustment=dict(block, Risk_Free_Curve='USD-PROJ'))
        context = derivus.Context()
        context.load_json((json.dumps(job), 'judged'))
        return context.validate()['calculation']

    assert judged(funding) == judged({'Calculate': 'Yes', 'Counterparty': 'ISSUER_A'}) == []


def test_a_hedging_run_asks_for_no_deflation_curve():
    """A hedging run reports no adjustment and so deflates nothing: the simulate-only fixture, run
    traced, never calls `CreditMonteCarlo.curve`. Killing mutation: `HedgeMonteCarlo.execute`
    reading the deflation curve once its factors are built - traced once.
    """
    from derivus.calculation import CreditMonteCarlo

    with open(os.path.join(FIXTURES, 'policy_test_simulate_only.json')) as handle:
        context = derivus.Context().load_json((handle.read(), 'hedge'))
    asked = []

    def traced(frame, event, arg):
        if event == 'call' and frame.f_code is CreditMonteCarlo.curve.__code__:
            asked.append(frame.f_back.f_code.co_name)
    sys.setprofile(traced)
    try:
        context.run_job()
    finally:
        sys.setprofile(None)
    assert asked == []


def test_an_adjustment_block_stated_in_part_reads_the_declared_default_of_each_child_it_omits(caplog):
    """A credit Monte Carlo on a dollar cashflow, a Hull-White on its deflation curve. An FVA block
    omitting `Deflate_Stochastically` reports the FVA of the block stating its declared `No` to the
    bit, not of `Yes`; one naming no counterparty asks for no survival curve; a CVA block stating
    only `Calculate` and `Counterparty`, with no model on the deflation curve (the hazard alone
    simulated, and not read), runs and reports the CVA of the block stated whole, to the bit.

    Killing mutations: the run completing its top level alone, a stated block's omitted child a
    `KeyError`; discovery reading the counterparty key's presence, a blank one a curve asked for;
    either declared `Deflate_Stochastically` back to `Yes`, that block's identity broken.
    """
    import trial_credit

    cashflow = {'Object': 'FixedCashflowDeal', 'Reference': 'CF', 'Currency': 'USD', 'Discount_Rate': 'USD',
                'Amount': 1e6, 'Payment_Date': WORLD_EXPIRY}
    funding = {'Calculate': 'Yes', 'Counterparty': 'ISSUER_A', 'Risk_Free_Curve': 'USD',
               'Funding_Cost_Interest_Curve': 'USD-PROJ', 'Funding_Benefit_Interest_Curve': 'USD'}
    credit = {'Calculate': 'Yes', 'Counterparty': 'ISSUER_A'}

    def run(result, curve='USD', **block):
        """`result` of the job stating `block`, a Hull-White on `curve`."""
        _, out = simulated([cashflow], (curve,), trial_credit.FACTORS, **block)
        return float(out['Results'][result])

    omitted, stated, stochastic = (run('fva', Funding_Valuation_Adjustment=dict(funding, **switch))
                                   for switch in ({}, {'Deflate_Stochastically': 'No'},
                                                  {'Deflate_Stochastically': 'Yes'}))
    assert omitted == stated != stochastic, (omitted, stated, stochastic)
    caplog.clear()
    run('fva', Funding_Valuation_Adjustment=dict(funding, Counterparty=''))
    assert 'SurvivalProb' not in caplog.text
    whole = dict(credit, Bank='', Deflate_Stochastically='No', Stochastic_Hazard_Rates='No',
                 Gradient='No', Hessian='No', CDS_Tenors=[])
    hazard = {'SurvivalProb.ISSUER_A': ('HWHazardRateModel', {'Alpha': 0.1, 'Lambda': 0.0, 'Sigma': 0.01})}
    partial = run('cva', 'USD-PROJ', models=hazard, Credit_Valuation_Adjustment=credit)
    assert partial == run('cva', 'USD-PROJ', models=hazard,
                          Credit_Valuation_Adjustment=whole) and partial > 0.0, partial


def test_a_cap_stated_by_its_terms_prices_its_caplets():
    """The book's cap - a million capped at 4.5% for two years, quarterly on USD-PROJ - and its
    floor twin, stated by their terms alone. By hand, each optionlet Black on its simple ACT/365
    forward off the flat 4.5% curve, 20% lognormal to its reset, paid on the USD discount:

        V = sum_k 1e6 a_k D(e_k) Black(F_k, 4.5%, 0.20 sqrt(s_k))

    6,016.17 capped and 5,528.87 floored. Under a credit Monte Carlo, in a netting set beside a
    swap that outlives them, each keeps its own dates and opens on that value.

    KILLING MUTATION: `finalize_dates` handing a cap stated by its terms its siblings' dates, as it
    hands a cap on its optionlet list its children's: the Monte Carlo prices it past its last
    caplet and skips it.
    """
    cap = next(deal for deal in BOOK if deal['Reference'] == 'CAP')
    floor = dict({key: value for key, value in cap.items() if key != 'Cap_Rate'},
                 Object='FloorDeal', Reference='FLOOR', Floor_Rate=cap['Cap_Rate'])
    dates = [WORLD_BASE + pd.DateOffset(months=3 * k) for k in range(9)]

    def black(sign):
        total = 0.0
        for start, end in zip(dates, dates[1:]):
            accrual = (end - start).days / 365.0
            forward, deviation = math.expm1(0.045 * accrual) / accrual, 0.20 * math.sqrt(
                (start - WORLD_BASE).days / 365.0)
            value = max(sign * (forward - 0.045), 0.0)
            if deviation:
                d1 = math.log(forward / 0.045) / deviation + deviation / 2
                value = sign * (
                    forward * 0.5 * math.erfc(-sign * d1 / math.sqrt(2.0))
                    - 0.045 * 0.5 * math.erfc(-sign * (d1 - deviation) / math.sqrt(2.0)))
            total += 1e6 * accrual * math.exp(-0.04 * (end - WORLD_BASE).days / 365.0) * value
        return total

    valued, _ = marks([cap, floor])
    assert float.fromhex(valued['CAP']) == pytest.approx(black(1.0), rel=1e-12)
    assert float.fromhex(valued['FLOOR']) == pytest.approx(black(-1.0), rel=1e-12)

    calc, _ = simulated([BOOK[0], cap, floor], ('USD', 'USD-PROJ'), Generate_Cashflows='No')
    opened = {deal.Instrument.field['Reference']: float(deal.Calc_res['Value'][0][0].mean())
              for deal in calc.netting_sets.deals() if (deal.Calc_res or {}).get('Value')}
    for reference in ('CAP', 'FLOOR'):
        assert reference in opened, 'the Monte Carlo skipped {}'.format(reference)
        assert opened[reference] == pytest.approx(float.fromhex(valued[reference]), rel=1e-5)


@pytest.mark.parametrize('kind', ['CapDeal', 'FloorDeal'])
def test_a_cap_on_its_optionlet_list_states_no_principal_or_known_rates(kind, caplog):
    """A cap or floor on its optionlet list is the list's sum, its own terms only what the list was
    generated from: seasoned seven months and stating neither a principal - a convention of a
    million - nor the rates its terms fixed at, it books with nothing to say, compiles no caplets
    of its own and so warns of no reset, and marks its list to the bit. The same terms booked
    alone are those caplets, and warn by name that the one fixed three months ago is fixed at 0%.

    Killing mutations: the principal declared a placeholder (`shown=`) - booking refuses the cap
    and the compile skips it with its whole list; the cap on its list compiling its own caplets
    again - it warns; an unstated past reset refused - the run fails."""
    import trial_rates
    held = trial_rates.optioned(kind, 'HELD', 2.0)
    bare = dict({key: value for key, value in held.items() if key != 'Principal'}, Reference='BARE',
                Effective_Date=WORLD_BASE - pd.DateOffset(months=7))
    bare['Children'] = [dict(child, Reference='BARE_LETS') for child in held['Children']]
    alone = dict({key: value for key, value in bare.items() if key != 'Children'}, Reference='ALONE')
    job = book([held, bare, alone])
    job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(trial_rates.FACTORS)
    context = derivus.Context()
    context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'lists'))
    assert context.validate()['deals'] == {}
    with caplog.at_level(logging.WARNING):
        _, answer = context.run_job()
    fixed = 'ALONE: {:%Y-%m-%d} has fixed by the base date'.format(WORLD_BASE - pd.DateOffset(months=3))
    assert caplog.text.count('the reset is fixed at 0%') == caplog.text.count(fixed) == 1
    frame = answer['Results']['mtm']
    valued = dict(zip(frame['Reference'], frame['Value']))
    assert valued['BARE'] == valued['BARE_LETS'] == valued['HELD'] != 0.0


def test_a_swaption_on_its_legs_compiles_no_swap_of_its_own():
    """A swaption prices its legs, its `Children`, and reads off its own terms only the option's
    market and the underlying's tenor. Written on a swap already running, its terms' floating leg
    reset before the base date; on its legs it compiles no such leg, so its diary announces no
    fixing or payment of a leg of its own, and marks as the book's swaption, whose legs it holds
    and whose underlying runs as many days. The same terms booked alone compile that leg, its
    fixing on the running swap's effective date announced.

    Killing mutation: the swaption on its legs compiling its own swap again - its diary announces
    that leg."""
    swaption = next(deal for deal in BOOK if deal['Reference'] == 'SWPT')
    early = pd.Timedelta(days=400)
    running = dict(swaption, Reference='RUNNING',
                   Swap_Effective_Date=swaption['Swap_Effective_Date'] - early,
                   Swap_Maturity_Date=swaption['Swap_Maturity_Date'] - early,
                   Children=[dict(leg, Reference='RUNNING_' + leg['Reference'])
                             for leg in swaption['Children']])
    alone = dict({key: value for key, value in running.items() if key != 'Children'},
                 Reference='ALONE')
    valued, stats = marks([swaption, running])
    assert 'Deals Skipped' not in stats and valued['RUNNING'] == valued['SWPT'] != float(0).hex()

    def own_legs(deals):
        context = derivus.Context().load_json((json.dumps(book(deals), cls=CustomJsonEncoder), 'swaption'))
        return {(row['reference'], row['leg'], row['due_date']) for row in spine.diary(context)
                if row['leg'] in ('FixedCashflows', 'FloatCashflows', 'FloatCashflows.Resets')}
    assert own_legs([swaption, running]) == set()
    assert ('ALONE', 'FloatCashflows.Resets', '{:%Y-%m-%d}'.format(running['Swap_Effective_Date'])) in own_legs(
        [alone])


def test_a_swap_on_its_legs_is_their_sum_and_compiles_no_legs_of_its_own(caplog):
    """A swap booked over its legs, its `Children`, prices each on its grid and marks their sum:
    over the swaption's fixed and floating lists, and over that floating list and one paying the
    discount curve, each marks under a base valuation the legs booked alone added, to the bit. Its
    terms are a swap seven months seasoned whose resets state no rate, the basis swap stating no
    Swap_Rate; on its legs it compiles no legs of its own, so neither warns of a reset nor misses the
    rate, while the same terms booked alone warn by name.

    Killing mutations: the children left unpriced, `post_process` returning nothing - the run fails
    at resolve; the swap on its legs compiling its own legs again - the seasoned one warns and the
    basis swap is skipped on its rate."""
    fixed, floating = next(deal for deal in BOOK if deal['Reference'] == 'SWPT')['Children']
    basis = dict(floating, Reference='BASIS', Forecast_Rate='USD', Buy_Sell='Sell')
    seasoned = dict(BOOK[0], Effective_Date=WORLD_BASE - pd.DateOffset(months=7),
                    Maturity_Date=WORLD_BASE + pd.DateOffset(months=29))
    pairs = {'FIXED_FLOAT': (fixed, floating), 'FLOAT_FLOAT': (floating, basis)}
    swaps = [dict(seasoned, Reference=name, Children=[
                 dict(leg, Reference='{}_{}'.format(name, leg['Reference'])) for leg in legs])
             for name, legs in pairs.items()]
    swaps[1].pop('Swap_Rate')
    with caplog.at_level(logging.WARNING):
        valued, stats = marks(swaps)
        alone, _ = marks([fixed, floating, basis, dict(seasoned, Reference='ALONE')])
    assert 'Deals Skipped' not in stats and 'Structs Skipped' not in stats
    for name, legs in pairs.items():
        assert float.fromhex(valued[name]) == sum(
            float.fromhex(alone[leg['Reference']]) for leg in legs) != 0.0
    assert [record.getMessage().split(':')[0] for record in caplog.records
            if record.getMessage().endswith('the reset is fixed at 0%')] == ['ALONE']


def test_a_swap_on_its_legs_revalues_on_their_days():
    """Under a credit Monte Carlo a swap on its legs revalues on their days, as a cap on its list
    does: its terms ending nineteen months before a fixed and a floating list on one quarterly
    schedule, the netting set holding it reports the exposure the set holding the legs alone
    reports, on every row and path to the bit, and no row past the terms' end is flat.

    Killing mutation: the swap keeping its own dates - its resets join the grid and its mark holds
    flat past its maturity."""
    fixed, floating = next(deal for deal in BOOK if deal['Reference'] == 'SWPT')['Children']
    fixed = dict(fixed, Cashflows={'Compounding': 'No', 'Items': fixed_items(4.5, months=3)})
    maturity = WORLD_BASE + pd.DateOffset(months=29)
    swap = dict(BOOK[0], Effective_Date=WORLD_BASE - pd.DateOffset(months=7), Maturity_Date=maturity,
                Children=[fixed, floating])
    exposure, legs = (simulated(deals, ('USD', 'USD-PROJ'), Generate_Cashflows='No')[1]['Results']['mtm']
                      for deals in ([swap], [fixed, floating]))
    assert exposure.equals(legs)
    past = exposure[exposure.index > maturity].mean(axis=1)
    assert len(past) > 1 and past.nunique() == len(past)


def test_a_convention_whose_fallback_is_another_field_still_means_its_declared_value():
    """THE ONE READER SHAPE A FLAG CANNOT FIX BY ITSELF. `dict.get` never reaches `__missing__`, so
    `self.field.get('Payment_Calendars', self.field['Accrual_Calendars'])` made an OMITTED key mean
    the accrual calendar and a STATED `''` mean Monday-to-Friday - two documents where the store
    now publishes one, `{"value": ""}`, stating no `required`.

    Read through the declaration instead (`self.field['Payment_Calendars'] or
    self.field['Accrual_Calendars']`) and the two are one document: the equity leg on the engine's
    own Johannesburg calendar, paying three business days out, marks to the bit omitted, blank and
    stated - a stated calendar is that calendar, the declaration a fallback and not a floor - and
    differently where neither calendar is stated.

    KILLING MUTATION: the `.get` fallback back. Omitted pays 2027-08-09 and a stated `''`
    2027-08-05 - four business days apart, and no message anywhere.
    """
    valued, stats = marks([dict(EQUITY_LEG, Reference='OMITTED'),
                           dict(EQUITY_LEG, Reference='BLANK', Payment_Calendars=''),
                           dict(EQUITY_LEG, Reference='STATED', Payment_Calendars=CALENDAR),
                           dict(EQUITY_LEG, Reference='NEITHER', Accrual_Calendars='',
                                Payment_Calendars='')])
    assert 'Deals Skipped' not in stats, stats
    assert valued['OMITTED'] == valued['BLANK'] == valued['STATED'] != valued['NEITHER'], valued


def test_a_location_stating_no_holidays_has_none(tmp_path):
    """A location whose `Holidays` is empty rolls on its weekends alone: between two locations that
    close on a Tuesday, the one stating nothing is open that day - as the shipped file's LBMA is,
    which states none after Santiago's 598. Read through `Config.parse_calendar_file`, the loader's
    own reading of a `CalendDataFile`.

    Killed by: the holidays read only where stated, the location before it lending its own - the
    Tuesday rolls to Wednesday and LBMA reads Santiago's."""
    path = tmp_path / 'three.cal'
    path.write_text('<Calendars>{}</Calendars>'.format(''.join(
        '<Calendar Location="{}" Weekends="Saturday and Sunday" Holidays="{}"/>'.format(name, days)
        for name, days in (('First', '2031-06-17|Closed'), ('Silent', ''), ('Last', '2031-06-17|Closed')))),
        encoding='utf-8')
    three, shipped = Config(), Config()
    three.parse_calendar_file(str(path))
    shipped.parse_calendar_file(CALENDARS)
    monday = pd.Timestamp('2031-06-16')
    assert [monday + three.holidays[name]['businessday'] for name in ('First', 'Silent', 'Last')] == [
        pd.Timestamp('2031-06-18'), pd.Timestamp('2031-06-17'), pd.Timestamp('2031-06-18')]
    assert three.holidays['Silent']['holidays'] == {} == shipped.holidays['LBMA']['holidays']
    assert shipped.holidays['Santiago']['holidays']


def test_the_calendar_a_job_names_is_in_its_plan_by_what_it_holds(tmp_path):
    """Two calendar files one holiday apart, loaded in turn on one context, are two plans: the
    holiday moved onto a one-year deposit's maturity rolls it a business day, 1,703.0561 against
    1,705.3663, 1.36e-3 of the mark. The first calendar again at a second path is the first plan
    and its mark to the bit, the values hash is one throughout, the calendar being no value, and
    each run names the sha256 of the calendar it read in `Stats['Files']`; a job naming no file
    reports None for both.

    Killing mutation: the calendar left out of `plan_hash` - one plan pricing 1.36e-3 apart."""
    deal = dict(rates_world.deposit('DEP', 'USD', 'USD', 12, 4.2), Accrual_Calendars='Synth',
                Payment_Calendars='Synth')
    context, runs = derivus.Context(), []
    for name, day in (('first.cal', '2027-08-05'), ('moved.cal', '2027-08-03'),
                      ('again.cal', '2027-08-05')):
        path = tmp_path / name
        path.write_text('<Calendars><Calendar Location="Synth" Weekends="Saturday and Sunday" '
                        'Holidays="{}|Closed"/></Calendars>'.format(day), encoding='utf-8')
        job = book([deal])
        job['Calc']['CalendDataFile'] = str(path)
        context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'calendar'))
        _, out = context.run_job()
        frame = out['Results']['mtm']
        assert out['Stats']['Files'] == {'MarketDataFile': None, 'CalendDataFile': hashlib.sha256(
            path.read_bytes()).hexdigest()}
        runs.append((context.plan_hash(), context.values_hash(),
                     float(frame.loc[frame['Reference'] == 'DEP', 'Value'].iloc[0])))
    (first, values, mark), (moved, _, rolled), again = runs
    assert moved != first and again == runs[0] and {run[1] for run in runs} == {values}
    assert (rolled - mark) / mark == pytest.approx(1.356e-3, rel=1e-3)

    job = book([rates_world.deposit('DEP', 'USD', 'USD', 12, 4.2)])
    del job['Calc']['CalendDataFile']
    _, out = derivus.Context().load_json((json.dumps(job, cls=CustomJsonEncoder), 'none')).run_job()
    assert out['Stats']['Files'] == {'MarketDataFile': None, 'CalendDataFile': None}


#: A calendar the job's calendar file does not hold: two of its locations stated in one field.
UNHELD = 'Toronto, New York'
EQUITY_OPTION = {'Object': 'EquityOptionDeal', 'Reference': 'EQO', 'Currency': 'USD', 'Equity': 'EQ',
                 'Discount_Rate': 'USD', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
                 'Option_Type': 'Call', 'Strike_Price': 100.0, 'Units': 10.0, 'Expiry_Date': WORLD_EXPIRY}
#: A collateralised set, which closes out on the calendar its `Calendars` names.
CLOSED_OUT = {'Object': 'NettingCollateralSet', 'Reference': 'CSA', 'Netted': 'True',
              'Collateralized': 'True', 'Agreement_Currency': 'USD', 'Balance_Currency': 'USD',
              'Liquidation_Period': 10.0, 'Settlement_Period': 0.0, 'Children': [{
                  'Object': 'FixedCashflowDeal', 'Reference': 'CF', 'Currency': 'USD', 'Discount_Rate': 'USD',
                  'Amount': 1e6, 'Payment_Date': WORLD_EXPIRY}]}
#: Every kind of field naming a calendar, each read at its own site.
CALENDAR_KINDS = ['fx_rate', 'share', 'forward_sample', 'schedule', 'index', 'reset', 'default_swap',
                  'basket', 'netting_set', 'calculation']


def calendar_job(kind, name=None):
    """A job document whose `kind` of field states the calendar `name`, omitting it where None: a
    base valuation over one deal, or the hedging fixture's simulation for a calculation's own."""
    import trial_commodity
    import trial_credit

    def on(block, key):
        return dict(block, **({} if name is None else {key: name}))

    if kind == 'calculation':
        job = json.load(open(os.path.join(FIXTURES, 'policy_test_simulate_only.json')))
        calc = {key: value for key, value in job['Calc']['Calculation'].items() if key != 'Calendar'}
        job['Calc'].update(CalendDataFile=CALENDARS, Calculation=dict(on(calc, 'Calendar'), Batch_Size=2))
        return job
    factors = dict(world(), **trial_credit.FACTORS, **trial_commodity.FACTORS)
    deal, factor, key = {
        'fx_rate': (fx_leg('FXOptionDeal', 'FXO', Expiry_Date=WORLD_EXPIRY), 'FxRate.EUR', 'Holiday_Calendar'),
        'share': (EQUITY_OPTION, 'EquityPrice.EQ', 'Holiday_Calendar'),
        'forward_sample': (next(deal for deal in trial_commodity.DEALS if deal['Reference'] == 'FUEL_FLOAT'),
                           'ForwardPriceSample.FUEL', 'Holiday_Calendar'),
        'schedule': (rates_world.deposit('DEP', 'USD', 'USD', 12, 4.2), None, 'Payment_Calendars'),
        'index': (BOOK[0], None, 'Index_Calendars'),
        'reset': (EQUITY_LEG, None, 'Reset_Calendars'),
        'default_swap': (trial_credit.DEALS[0], None, 'Calendars'),
        'basket': (trial_credit.DEALS[1], None, 'Calendars'),
        'netting_set': (CLOSED_OUT, None, 'Calendars')}[kind]
    if factor:
        factors[factor] = on(factors[factor], key)
    job = book([deal if factor else on(deal, key)])
    job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'] = factors
    return job


def answered(job):
    """`(marks as hexes, deals and structures skipped)` of a base valuation job, or `(the business
    day its clock steps on, 0)` of a hedging one, which skips nothing."""
    answer = derivus.Context().load_json((json.dumps(job, cls=CustomJsonEncoder), 'calendar')).run_job()[1]
    if not isinstance(answer, dict):
        return answer.bundle.business_day, 0
    return ([float(value).hex() for value in answer['Results']['mtm']['Value']],
            answer['Stats'].get('Deals Skipped', 0) + answer['Stats'].get('Structs Skipped', 0))


@pytest.mark.parametrize('kind', CALENDAR_KINDS)
def test_a_calendar_its_file_does_not_hold_fails_the_job_by_name(kind):
    """An FX rate's and a share's `Holiday_Calendar`, a forward price sample's, a deposit's payment
    calendar, a swap's index calendar, an equity leg's reset calendar, a default swap's and a
    basket's `Calendars`, a collateralised set's close-out `Calendars` and a hedging calculation's
    `Calendar`, each stating `Toronto, New York`, two locations of the calendar file in one field,
    fail the run naming it rather than pricing on a fallback calendar or skipping the deal; with no
    calendar file the job fails the same way.

    Killing mutation: any one site reading a name the file lacks as a blank - its kind prices."""
    job = calendar_job(kind, UNHELD)
    with pytest.raises(utils.UnpriceableSchedule, match="calendar 'Toronto, New York' is not a Location "
                                                        "of the job's calendar file: state one Location, or none"):
        answered(job)
    del job['Calc']['CalendDataFile']
    with pytest.raises(utils.UnpriceableSchedule, match='is not a Location of a calendar file the job names'):
        answered(job)


@pytest.mark.parametrize('kind', CALENDAR_KINDS)
def test_a_blank_calendar_keeps_its_convention_and_a_held_one_prices(kind):
    """The same jobs stating the field blank mark to the bit as omitting it, each site's own
    convention, and stating a location the file holds run, skipping nothing.

    Killing mutation: a blank refused as a name the file lacks - every blank job fails."""
    omitted, blank, held = (answered(calendar_job(kind, name)) for name in (None, '', CALENDAR))
    assert blank == omitted and omitted[1] == held[1] == 0, (blank, omitted, held)


def test_a_job_naming_no_calendar_file_holds_none_whatever_its_context_loaded_before(tmp_path):
    """On one context, a deposit paying on Johannesburg runs on a market data file and the calendar
    file; the same market data file then carries a job naming no calendar file, which runs where
    its deposit names no calendar and fails naming Johannesburg, the no-file refusal, where it does.

    Killing mutation: a job naming no calendar file keeping the calendars the first job left on
    the context's parse of the market data file - the third job prices on them."""
    path = tmp_path / 'market.json'
    path.write_text(json.dumps({'MarketData': book([])['Calc']['MergeMarketData']['ExplicitMarketData']},
                               cls=CustomJsonEncoder), encoding='utf-8')
    plain, context = rates_world.deposit('DEP', 'USD', 'USD', 12, 4.2), derivus.Context()

    def run(deal, calendar_file):
        job = book([deal])
        job['Calc']['MergeMarketData'] = {'MarketDataFile': str(path), 'ExplicitMarketData': {}}
        if not calendar_file:
            del job['Calc']['CalendDataFile']
        return context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'reused')).run_job()[1]

    run(dict(plain, Payment_Calendars=CALENDAR), True)
    out = run(plain, False)
    assert 'Deals Skipped' not in out['Stats'] and out['Stats']['Files']['CalendDataFile'] is None
    with pytest.raises(utils.UnpriceableSchedule, match="calendar 'Johannesburg' is not a Location of a "
                                                        'calendar file the job names'):
        run(dict(plain, Payment_Calendars=CALENDAR), False)


def wire_default(field):
    """One declared default in the WIRE form an author writes it, spelled here rather than read off
    `engine_default` - the whole point being that the two are different paths to one value.

    A Period is `{'.DateOffset': '3M'}`, a rate `{'.Percent': 0}`, a blank Table its own empty
    container, a container its children's; everything else is the literal a panel shows. A widget
    also writes a blank Table as JSON `null`, which the loader reads as `None` - a different value a
    reader takes alike.
    """
    value = field.offer
    if schema.holds(field):
        return {child.name: wire_default(child) for child in field.parts if child.name in value}
    if field.type in schema.TABLES and value == 'null':
        tag = {'DateList': '.DateList', 'DateEqualList': '.DateEqualList',
               'CreditSupportList': '.CreditSupportList'}.get(field.type)
        return {tag: []} if tag else []
    if field.type in ('Period', 'Percent', 'Basis'):
        return {'.DateOffset' if field.type == 'Period' else '.' + field.type: value}
    return copy.deepcopy(value)


#: Every type's sparse and full block, decoded ONCE through the engine's own JSON reader - a file
#: write per type would be 48 of them.
_DECODED = {}


def decoded_blocks():
    """`{type: (sparse, full)}` - the two documents as the LOADER hands them to a deal.

    The full block states every convention in `wire_default`'s spelling, which is what makes this
    gate say something: the left-hand side of the comparison comes from `engine_default` through
    `DealFields`, the right from the wire form through `Config.read_json`.
    """
    if not _DECODED:
        blocks = {}
        for name, cls in deal_classes():
            fields = schema.declared_fields(cls)
            conventions, offered = cls.defaults, schema.offered(fields.values())
            lean = {key: wire_default(field) if key in offered else 'X'
                    for key, field in fields.items() if key not in conventions}
            lean['Object'] = name
            blocks[name] = (lean, dict(
                {key: wire_default(fields[key]) for key in conventions}, **lean))
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_defaults_probe.json')
        document = book([block for pair in blocks.values() for block in pair])
        try:
            with open(path, 'wt', encoding='utf-8', newline='\n') as handle:
                json.dump(json.loads(json.dumps(document, cls=CustomJsonEncoder)), handle)
            read = Config().read_json(path)
        finally:
            if os.path.isfile(path):
                os.remove(path)
        walked = [node['Instrument'].payload for node in
                  read['Calc']['Deals']['Deals']['Children']]
        for i, name in enumerate(blocks):
            _DECODED[name] = (walked[2 * i], walked[2 * i + 1])
    return _DECODED


@pytest.mark.parametrize('name,cls', deal_classes())
def test_completion_is_identity_for_every_declared_type(name, cls):
    """PER TYPE, without a market: the sparse block states what must be stated, the full one states
    every convention TOO, in the wire form an author writes it, and both go through the engine's
    own JSON reader. The two then answer every declared key the SAME - the sparse one by
    completing from the declaration, the full one by carrying what the loader decoded. What differs
    is exactly the conventions: `in`, `len` and the JSON round trip see the authored keys and
    nothing else.

    Every Period declared reaches the pricer as `Config.parse_period` reads its wire form, and every
    blank Table as the empty container its tag names, never the four characters `'null'`.

    KILLING MUTATION: any spelling in `engine_default` that is not the loader's own - a Period
    handed over as its string, a blank Table as `'null'`.
    """
    lean, full = decoded_blocks()[name]
    fields = schema.declared_fields(cls)
    conventions = cls.defaults

    sparse, whole = schema.DealFields(lean, cls), schema.DealFields(full, cls)
    assert set(whole) - set(sparse) == set(conventions)
    assert len(whole) - len(sparse) == len(conventions)
    for key in fields:
        assert reading(sparse[key]) == reading(whole[key]), key
    assert set(sparse) == set(lean), 'a read entered the sparse block'
    round_trip = json.loads(json.dumps(sparse, cls=CustomJsonEncoder))
    assert set(round_trip) == set(lean)


# --------------------------------------------------------------------------------------------
# the store says which is which
# --------------------------------------------------------------------------------------------
def test_the_store_publishes_the_must_state_list():
    """What a host and a panel both ask: `required` is everything that MUST BE STATED - a field
    declaring no default, every placeholder among them - and the `value` of every other field is
    what leaving it out means. A placeholder keeps its declared `value`, which is what a blank panel
    shows; a field declaring neither has none to show.

    Killing mutation: a placeholder published without its `required` flag."""
    store = schema.mapping['Instrument']
    swap = {}
    for section in store['types']['SwapInterestDeal']:
        swap.update(store['sections'][section])
    assert sorted(key for key, meta in swap.items() if meta.get('required')) == [
        'Currency', 'Discount_Rate', 'Effective_Date', 'Interest_Rate', 'Maturity_Date', 'Object',
        'Pay_Rate_Type', 'Principal', 'Swap_Rate']
    assert swap['Swap_Rate']['value'] == 0.0 and swap['Object']['value'] == ''
    assert 'required' not in swap['Pay_Timing'] and swap['Pay_Timing']['value'] == 'End'


@pytest.mark.parametrize('name', sorted(schema.mapping['Calculation']['types']))
def test_a_calculation_publishes_required_what_a_block_naming_only_its_type_is_refused(name):
    """A calculation is completed before it is judged, so what it must state is a field declaring
    no default and a placeholder, `Base_Date` on every type: the store marks exactly the fields
    `validate` refuses a block stating only its `Object` for, so a host told the list states the
    date (`F.descriptor`).

    Killing mutation: `F.descriptor` marking `required` only a field declaring neither a default nor
    a placeholder, which marks no `Base_Date` while every type refuses a block omitting it."""
    job = book([])
    job['Calc']['Calculation'] = {'Object': name}
    context = derivus.Context()
    context.load_json((json.dumps(job, cls=CustomJsonEncoder), 'bare'))
    refused = [message.split()[0] for message in context.validate()['calculation']]
    published = schema.mapping['Calculation']['types'][name]
    assert 'Base_Date' in refused
    assert sorted(refused) == sorted(key for key, meta in published.items() if meta.get('required'))
