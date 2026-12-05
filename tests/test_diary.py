########################################################################
# Copyright (C)  Shuaib Osman (vretiel@gmail.com)
# This file is part of Derivus.
#
# Derivus is free for noncommercial use under the terms of the PolyForm
# Noncommercial License 1.0.0. You should have received a copy of the license
# along with Derivus. If not, see
# <https://polyformproject.org/licenses/noncommercial/1.0.0>.
#
# Derivus is distributed WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
########################################################################

"""The diary, the derived key and the settlement exporter, driven through the real compile.

THE DIARY IS THE COMPILE'S OWN SCHEDULE, and the gate that says so is arithmetic rather than
assertion by adjective: the same book is priced under a credit Monte Carlo with `Generate_Cashflows`
on and every payment the diary announces is required to equal the cashflow the run realized on that
day, in float64 where the engine's own accumulation order is the only difference left.

  * ONE WALK. `utils.walk_schedules` is what binds a deal's schedules and what the diary reads them
    at, so the leg names a settlement reference is built from cannot drift from the binding - pinned
    here against a two-leg swap's own legs.
  * ONE SPELLING OF A PAYMENT. The amount is `pricing.fixed_payments`, the line the pricer
    discounts, so a bond's principal, a compounded sub-period and a sold leg all agree with the
    engine's own realized cashflow to float64 rounding.
  * A NULL AMOUNT IS NEVER A ZERO. A floating leg is not determined until its resets fix, and the
    exporter refuses one BY NAME rather than instructing a payment of nothing.
  * THE KEY IS THE ROW'S OWN DATE: a book rolled PAST a coupon keeps every surviving row's key and
    loses only the row that was paid.
  * THE CLOSE CHECK IS THE CATCH-UP RULE as a read - a payment with no settlement transition
    against its key blocks the close, and filing one clears it.
  * THE DIARY NEVER RUNS ON THE POLL PATH: two asks over an unmoved book are one queued job, and a
    booking between them is a second.
"""
import json
import math
import os
import sys

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rates_world
import derivus
import test_position_scaling as trials
from derivus import instruments, schema, service, spine, utils
from derivus.calculation import Diary
from derivus.config import CustomJsonEncoder
from derivus_spine import SpineLog, capability, policy, vocabulary


ACTOR = 'subject-desk-one'
BASE = rates_world.BASE
NOTIONAL, QUOTE = 1_000_000.0, 7.0
JSON = {'content-type': 'application/json'}
CLIENT_SET = 'CLIENT_A'
CLIENT = TestClient(service.app)
CSA = {'.CreditSupportList': [[0.0, 0.0]]}

FACTORS = dict(rates_world.market('ZAR', {'ZAR': ([0.0, 5.0], [QUOTE / 100.0] * 2)}, 'ZAR'),
               **rates_world.market('USD', {'USD': ([0.0, 5.0], [0.02, 0.02])}, 'USD'))
HW1F = {'Alpha': 0.1, 'Lambda': 0.0, 'Quanto_FX_Correlation': 0.0,
        'Sigma': utils.Curve([], [[1.0 / 365.0, 0.01], [5.0, 0.01]]),
        'Quanto_FX_Volatility': utils.Curve([], [[1.0 / 365.0, 0.0], [5.0, 0.0]])}
COUPONS = [BASE + pd.DateOffset(months=months) for months in (6, 12, 18, 24)]


#: Every coupon is PAID two days after it accrues, so the accrual end and the payment day are
#: different columns of the same row and a diary reading the wrong one is caught rather than lucky.
LAG = pd.DateOffset(days=2)


def coupon(start, end, pay, principal=0.0):
    """One `CFFixedInterestListDeal` item: a rate coupon, and a principal repaid WITH it where one
    is named - the two cells of the row a bond's last coupon fills."""
    return {'Payment_Date': pay, 'Notional': NOTIONAL, 'Rate': utils.Percent(QUOTE),
            'Accrual_Start_Date': start, 'Accrual_End_Date': end, 'Accrual_Day_Count': 'ACT_365',
            'Fixed_Amount': principal, 'Discounted': 'No',
            'Accrual_Year_Fraction': utils.DayCount.accrual(
                start, (end - start).days, utils.DayCount.code('ACT_365')),
            'FX_Reset_Date': None, 'Known_FX_Rate': 0.0}


def cashflow_list(reference, items, compounding='No', buy='Buy'):
    return {'Object': 'CFFixedInterestListDeal', 'Reference': reference, 'Currency': 'ZAR',
            'Discount_Rate': 'ZAR', 'Buy_Sell': buy, 'Description': '', 'Settlement_Date': None,
            'Settlement_Amount': 0.0, 'Settlement_Style': 'Physical', 'Is_Defaultable': 'No',
            'Settlement_Amount_Is_Clean': 'Yes', 'Repo_Rate': '', 'Recovery_Rate': '',
            'Survival_Probability': '', 'Investment_Horizon': None, 'Issuer': '',
            'Settlement_Rate': '', 'Calendars': None, 'Rate_Currency': '',
            'Cashflows': {'Compounding': compounding, 'Items': items}}


def fixed_leg(reference='FIXLEG', principal=0.0, compounding='No', buy='Buy'):
    """A fixed cashflow list - four semi-annual coupons quoted by rate, every amount determined by
    the terms alone, which is what makes it comparable to a run's realized cashflows. `principal`
    is repaid on the row the last coupon sits on, which is what a bond does."""
    items = [coupon(start, end, end + LAG) for start, end in zip([BASE] + COUPONS[:-1], COUPONS)]
    items[-1]['Fixed_Amount'] = principal
    return cashflow_list(reference, items, compounding, buy)


def sub_period_leg(reference='SUBS', compounding='No'):
    """Two accrual sub-periods paying on ONE day - a quarterly-accrued, annually-paid coupon. The
    leg pays one payment on that day and the diary has one row to put it on."""
    return cashflow_list(reference, [coupon(start, end, COUPONS[1] + LAG) for start, end in
                                     ((BASE, COUPONS[0]), (COUPONS[0], COUPONS[1]))], compounding)


def swap(reference='SWAP1'):
    return rates_world.par_swap(reference, 'ZAR', 'ZAR', 'ZAR', 2, QUOTE)


def netting_set(reference, counterparty, deals=()):
    return {'Instrument': {'.Deal': {
        'Object': 'NettingCollateralSet', 'Reference': reference, 'Netted': 'True',
        'Collateralized': 'False', 'Agreement_Currency': 'ZAR', 'Balance_Currency': 'ZAR',
        'Funding_Rate': 'ZAR', 'Liquidation_Period': 0.0, 'Settlement_Period': 0.0,
        'Credit_Support_Amounts': {
            'Counterparty': counterparty, 'Received_Threshold': CSA, 'Posted_Threshold': CSA,
            'Independent_Amount': CSA, 'Minimum_Received': CSA, 'Minimum_Posted': CSA}}},
        'Children': [{'Instrument': {'.Deal': deal}} for deal in deals]}


EQUITY = {
    'EquityPrice.EQ': {'Spot': 100.0, 'Currency': 'ZAR', 'Interest_Rate': 'ZAR', 'Issuer': '',
                       'Respect_Default': 'No', 'Jump_Level': 0.0},
    'DividendRate.EQ': {'Currency': 'ZAR', 'Floor': None,
                        'Curve': utils.Curve([], [[0.0, 0.02], [5.0, 0.02]])},
    'EquityPriceVol.EQ': {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
                          'Surface': utils.Curve([], [[m, t, 0.25] for m in (0.6, 1.0, 1.4)
                                                      for t in (0.02, 2.0)])},
    'FXVol.USD.ZAR': {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
                      'Surface': utils.Curve([], [[m, t, 0.15] for m in (0.6, 1.0, 1.4)
                                                  for t in (0.02, 2.0)])}}

#: The day a monitoring row sits on, thirty days behind the book's own.
WATCHED = BASE - pd.DateOffset(days=30)

#: A barrier whose monitoring days sit behind the base date, and a physically settled option - the
#: two shapes whose monitoring and expiry days a reval-date ladder would announce as payments.
BARRIER = {'Object': 'EquityBarrierOption', 'Reference': 'BR', 'Currency': 'ZAR',
           'Payoff_Currency': 'ZAR', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'ZAR',
           'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
           'Strike_Price': 100.0, 'Units': 1.0, 'Cash_Rebate': 0.0, 'Barrier_Price': 115.0,
           'Expiry_Date': BASE + pd.DateOffset(days=365), 'Barrier_Type': 'Up_And_Out',
           'Barrier_Monitoring_Frequency': pd.DateOffset(days=0), 'Barrier_Dates': []}
FX_OPTION = {'Object': 'FXOptionDeal', 'Reference': 'FXO', 'Currency': 'ZAR',
             'Underlying_Currency': 'USD', 'Underlying_Amount': 1_000_000.0, 'Buy_Sell': 'Buy',
             'Option_Type': 'Call', 'Strike_Price': 1.0 / 18.5, 'Option_Style': 'European',
             'Settlement_Style': 'Physical', 'Discount_Rate': 'ZAR', 'FX_Volatility': 'USD.ZAR',
             'Expiry_Date': BASE + pd.DateOffset(days=60),
             'Trade_Date': None, 'Delivery_Date': BASE + pd.DateOffset(days=60), 'Structure_Reference': ''}
OPTION = {'Object': 'EquityOptionDeal', 'Reference': 'EQO', 'Currency': 'ZAR', 'Equity': 'EQ',
          'Dividends': 'EQ', 'Discount_Rate': 'ZAR', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
          'Option_Style': 'European', 'Option_On_Forward': 'No',
          'Option_Type': 'Call', 'Strike_Price': 100.0, 'Units': 1.0, 'Payoff_Type': 'Standard',
          'Settlement_Style': 'Physical', 'Payoff_Currency': 'ZAR',
          'Expiry_Date': BASE + pd.DateOffset(days=60)}


BARRIER_WATCHED = dict(BARRIER, Barrier_Dates=[[WATCHED, 108.5]])

#: A forward and an FX swap between the two currencies, each leg a settlement its date declares.
FX_FORWARD = {'Object': 'FXForwardDeal', 'Reference': 'FWD', 'Buy_Currency': 'USD',
              'Buy_Amount': 50_000.0, 'Buy_Discount_Rate': 'USD', 'Sell_Currency': 'ZAR',
              'Sell_Amount': NOTIONAL, 'Sell_Discount_Rate': 'ZAR', 'Settlement_Date': COUPONS[0]}
FX_SWAP = {'Object': 'FXSwapDeal', 'Reference': 'FXS', 'Near_Settlement_Date': COUPONS[0],
           'Far_Settlement_Date': COUPONS[1], 'Near_Buy_Far_Sell_Ccy': 'USD',
           'Near_Sell_Far_Buy_Ccy': 'ZAR', 'Near_Buy_Far_Sell_Discount_Rate': 'USD',
           'Near_Sell_Far_Buy_Discount_Rate': 'ZAR', 'Near_Buy_Amount': 50_000.0,
           'Near_Sell_Amount': NOTIONAL, 'Far_Buy_Amount': 1_010_000.0, 'Far_Sell_Amount': 50_000.0}

#: Protection on a name at 2% hazard, its premium quarterly on the 23rd month back from maturity,
#: the period already running when the book opens.
CDS = {'Object': 'DealDefaultSwap', 'Reference': 'CDS', 'Currency': 'ZAR', 'Discount_Rate': 'ZAR',
       'Name': 'ISSUER', 'Buy_Sell': 'Buy', 'Effective_Date': BASE - pd.DateOffset(months=1),
       'Maturity_Date': BASE + pd.DateOffset(months=23), 'Pay_Frequency': pd.DateOffset(months=3),
       'Pay_Rate': 1.0, 'Principal': NOTIONAL}
FACTORS['SurvivalProb.ISSUER'] = {'Recovery_Rate': 0.4,
                                  'Curve': utils.Curve([], [[0.0, 0.0], [10.0, 0.2]])}


def job(nodes, factors=None, book='diary-desk', **calculation):
    """A job document as the objects a market data file holds, with a Hull-White model declared so
    the same book runs as a credit Monte Carlo as well as a base valuation."""
    return {'Calc': {
        'Calculation': dict({'Object': 'BaseValuation', 'Base_Date': BASE, 'Currency': 'ZAR',
                             'MCMC_Simulations': 1}, **calculation),
        'Deals': {'Reference': book, 'Deals': {'Children': nodes}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': {
            'System Parameters': {'Base_Currency': 'ZAR', 'Base_Date': BASE},
            'Model Configuration': {'.ModelParams': {'modelfilters': {}, 'modeldefaults': {
                'InterestRate': 'HullWhite1FactorInterestRateModel'}}},
            'Price Models': {'HullWhite1FactorInterestRateModel.ZAR': dict(HW1F),
                             'HullWhite1FactorInterestRateModel.USD': dict(HW1F)},
            'Bootstrapper Configuration': {'InterestRate': {}},
            'Valuation Configuration': {}, 'Price Factors': factors or FACTORS}}}}


def dump(document):
    return json.dumps(document, cls=CustomJsonEncoder)


def node(deal):
    return {'Instrument': {'.Deal': deal}}


@pytest.fixture
def unrecorded(tmp_path, monkeypatch):
    """A desk with NO spine home, made explicit so a developer box carrying the variable cannot
    make this file lie."""
    monkeypatch.delenv('DV_SPINE_HOME', raising=False)
    monkeypatch.delenv('DV_SPINE_ACTOR', raising=False)
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    yield tmp_path


def serving(tmp_path, nodes, factors=None, book='diary-desk'):
    """The live book this gate serves, taken down by `closed` after it."""
    path = tmp_path / 'book.json'
    document = json.loads(dump(job(nodes, factors, book=book)))
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    if spine.configured():
        for idx, entry in enumerate(document['Calc']['Deals']['Deals']['Children']):
            deal = entry['Instrument']['.Deal']
            if deal.get('Object') == 'NettingCollateralSet':
                agreement = deal['Reference']
                counterparty = deal['Credit_Support_Amounts']['Counterparty']
                CLIENT.post('/book/entities',
                            content=dump({'entity': counterparty, 'name': counterparty}),
                            headers=JSON)
                CLIENT.post('/book/agreements', content=dump(
                    {'agreement': agreement, 'entity': counterparty, 'kind': 'ISDA 2002',
                     'terms': deal}), headers=JSON)
                for child_idx, child in enumerate(entry.get('Children', ())):
                    spine.book(schema.instrument_of(child), 1.0, counterparty, agreement,
                               'SERVE-{}-{}-{}'.format(book, idx, child_idx), actor_name=ACTOR,
                               book_name=book)
            else:
                CLIENT.post('/book/entities',
                            content=dump({'entity': 'CPTY_A', 'name': 'CPTY_A'}), headers=JSON)
                CLIENT.post('/book/agreements', content=dump(
                    {'agreement': CLIENT_SET, 'entity': 'CPTY_A', 'kind': 'ISDA 2002',
                     'terms': json.loads(dump(netting_set(CLIENT_SET, 'CPTY_A')))['Instrument']['.Deal']}),
                    headers=JSON)
                spine.book(schema.instrument_of(entry), 1.0, 'CPTY_A', CLIENT_SET,
                           'SERVE-{}-{}'.format(book, idx), actor_name=ACTOR, book_name=book)
        service.BOOK.read()
    return path


@pytest.fixture(autouse=True)
def closed():
    yield
    service.BOOK = None


def settle(home, key):
    """The settlement fact filed against one diary row.

    `Context.apply_lifecycle` files the three LIFECYCLE facts and refuses this one by name: a
    settlement is an operational fact rather than the holder's act, the world's observation or a
    ruling, so it is appended as itself.
    """
    log = SpineLog(home)
    try:
        return log.append('status_transition', {'subject': key, 'status': spine.SETTLED},
                          actor=ACTOR, book='diary-desk')
    finally:
        log.close()


def at(home, event_type=None):
    """The record's head, or the positions of one event type - what a gate asserts moved, or did
    not."""
    log = SpineLog(home)
    try:
        return (log.head()[0] if event_type is None else
                [frame['lsn'] for frame in log.frames() if frame['event_type'] == event_type])
    finally:
        log.close()


def diary_rows(**params):
    answer = CLIENT.get('/book/diary', params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()


def payments(rows):
    return [row for row in rows if row['kind'] == Diary.PAYMENT]


# --------------------------------------------------------------------------------------------
# The diary is the same schedule.

def realized(deal, tmp_path):
    """The book priced under a credit Monte Carlo with `Generate_Cashflows` on, in float64: what
    the engine says it actually paid, per currency and day."""
    run = dict(job([])['Calc']['Calculation'], Object='CreditMonteCarlo', Random_Seed=1,
               Batch_Size=32, Simulation_Batches=1, Time_grid='0d 24m(3m)',
               Deflation_Interest_Rate='ZAR', Generate_Cashflows='Yes')
    context = derivus.Context().load_json((dump(job([node(deal)], **run)), 'diary-cashflows'))
    _, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
    return {(currency, str(day.date())): float(frame.loc[day].iloc[0])
            for currency, frame in out['Results']['cashflows'].items() for day in frame.index}


@pytest.mark.parametrize('name,deal', [
    ('plain', fixed_leg('PLAIN')),
    ('a principal repaid with the last coupon', fixed_leg('BOND', principal=NOTIONAL)),
    ('two sub-periods on one pay day', sub_period_leg('SUBS')),
    ('two sub-periods COMPOUNDED', sub_period_leg('COMP', compounding='Yes')),
    ('sold', fixed_leg('SOLD', buy='Sell')),
    ('a forward', FX_FORWARD),
    ('an FX swap', FX_SWAP),
    ('protection bought', CDS),
    ('protection sold', dict(CDS, Reference='CDS_SOLD', Buy_Sell='Sell'))])
def test_every_payment_the_diary_announces_is_the_run_s_own_cashflow(name, deal, unrecorded,
                                                                     tmp_path):
    """GATE 5. The diary and the pricer spell a payment ONCE - `pricing.fixed_payments` - so the
    assertion is arithmetic on every shape a fixed leg comes in: a coupon carrying a rate AND a
    principal, two accrual sub-periods paying on one day, the same two compounded, and a sold leg;
    a forward's and an FX swap's legs, which their settlement dates DECLARE (`schema.Cash`) as
    their pricers book them through `cash_settle`, each in its own currency; and a default swap's
    premium, paid by the protection buyer and received by the seller. The engine's own realized
    cashflow and the diary's announced amount agree to float64 rounding.

    Killing mutation: the diary reading the leg's `Compounding` flag as off, two compounded
    sub-periods announced as their simple sum. A defect inside `pricing.fixed_payments` moves the
    diary and the run alike and is not this identity's to see.
    """
    serving(tmp_path, [node(deal)])
    rows = payments(diary_rows()['rows'])
    assert rows and all(row['determined'] for row in rows), 'a fixed leg determines every coupon'
    assert len({(row['currency'], row['due_date']) for row in rows}) == len(rows), \
        'one PAYMENT per pay day and currency'

    paid = realized(deal, tmp_path)
    announced = {(row['currency'], row['due_date']): row['amount'] for row in rows}
    assert set(paid) <= set(announced), (sorted(paid), sorted(announced))
    worst = max(abs(announced[day] - amount) for day, amount in paid.items())
    assert len(paid) == len(rows) and worst < 1e-9, (name, len(paid), len(rows), worst)


def test_the_diary_reads_the_legs_the_binding_binds(unrecorded, tmp_path):
    """The `leg` half of a derived key is a WALK ORDER, so it is pinned: a two-leg swap's schedules
    are reached at the names the binding reaches them at, and at no others.

    Killing mutation: `walk_schedules` recursing dict values without their keys, which renames
    every leg to the empty string and silently renumbers every settlement reference ever filed.
    """
    serving(tmp_path, [node(swap())])
    legs = {row['leg'] for row in diary_rows()['rows']}
    assert legs == {'FixedCashflows', 'FloatCashflows', 'FloatCashflows.Resets', Diary.EXPIRY_LEG}


def test_a_swap_compiles_the_compounding_its_fixed_leg_declares():
    """`Fixed_Compounding` is the swap's own field, so `calc_dependencies` writes it where every
    reader of the compiled swap finds it - the fixed pricer and `Diary._payment_rows` alike - rather
    than into a copy made at pricing time, which left the diary reading `False` whatever it said.

    KILLING MUTATION: the flag written into the pricing-time copy again; the compile carries none.
    """
    swaps = [node(dict(swap('SWAP_YES'), Fixed_Compounding='Yes')), node(swap('SWAP_NO'))]
    context = derivus.Context().load_json((dump(job(swaps)), 'compounding'))
    compiled = Diary(context.current_cfg)
    compiled.execute(dict(context.current_cfg.deals['Calculation'], Run_Date=str(BASE.date())))
    assert {deal.Instrument.field['Reference']: deal.Factor_dep.get('Compounding')
            for deal in compiled.netting_sets.deals()} == {'SWAP_YES': True, 'SWAP_NO': False}


# --------------------------------------------------------------------------------------------
# The derived key.

def test_a_derived_key_is_the_same_key_thirty_days_later(unrecorded, tmp_path):
    """GATE 6. The key is the row's OWN DATE and never its position, so a book rolled PAST a coupon
    keeps every surviving row's key on the payment it named and loses only the one that was paid.

    Killing mutation: the row's position in the schedule as the key's third input. A schedule drops
    the rows it has paid, so the positions renumber under the settlement references already filed -
    a transition settling February reads, after the roll, as settling August.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [fixed_leg()])])
    at_base = {row['key']: (row['leg'], row['kind'], row['due_date'])
               for row in diary_rows()['rows'] if row['key']}
    assert at_base, 'nothing was keyed - the record canonicaliser is not installed'
    first = str((COUPONS[0] + LAG).date())
    assert first in {shown[2] for shown in at_base.values()}

    moved = CLIENT.post('/book/date', content=dump(
        {'base_date': BASE + pd.DateOffset(months=7)}), headers=JSON)
    assert moved.status_code == 200, moved.text
    at_moved = {row['key']: (row['leg'], row['kind'], row['due_date'])
                for row in diary_rows()['rows'] if row['key']}

    assert len(at_moved) == len(at_base) - 1, 'the roll passed exactly one coupon'
    assert set(at_moved) < set(at_base), 'a surviving row was renamed by the roll'
    assert all(at_base[key] == at_moved[key] for key in at_moved), 'a key moved to another payment'
    gone = set(at_base) - set(at_moved)
    assert [at_base[key][2] for key in gone] == [first], 'the paid coupon is what left'


def test_a_derived_key_attaches_a_settlement_fact(recorded, tmp_path):
    """GATE 7. A cashflow key is 64 lowercase hex through the record's own canonicaliser, so a
    `status_transition` names one with NO new field kind - and the diary read after it shows the
    row settled.

    Killing mutation: the key built by string formatting rather than `canonical_bytes`, which
    changes under key order and stops passing `vocabulary.is_hash`.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET,
         'quantity': NOTIONAL, 'execution_reference': 'EXEC-DIARY-1'}), headers=JSON).json()
    assert booked['written'] is True, booked

    row = sorted(payments(diary_rows()['rows']), key=lambda found: found['due_date'])[0]
    assert vocabulary.is_hash(row['key']) and row['state'] == Diary.DUE
    assert row['key'] == spine.cashflow_key(
        row['instrument'], row['leg'], row['kind'], row['due_date'])

    settle(recorded, row['key'])
    after = {found['key']: found['state'] for found in diary_rows()['rows']}
    assert after[row['key']] == spine.SETTLED
    assert sum(1 for state in after.values() if state == spine.SETTLED) == 1


def test_two_live_deals_under_one_reference_are_two_instruments_each_settled_on_its_own_key(
        recorded, tmp_path):
    """A REFERENCE IS NOT AN IDENTITY. Two fixed legs booked under one `Reference` at 7% and 8%
    in one netting set are two instruments: a row carries its deal's `deal_path` and takes the
    instrument booked there, so the two coupons due on one day are two payments under two keys,
    each settled by its own transition, and the close names nothing unsettled once both are. A
    partial unwind, a second node of the 7% leg's terms, is that instrument and keys nothing new.

    Before the landing every row of both read `key: null`, the map keyed by reference naming
    neither, and the close named both unsettled for good. Killing mutation: the map keyed by
    reference again, every row `key: null`.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    eight = fixed_leg('TWIN')
    for item in eight['Cashflows']['Items']:
        item['Rate'] = utils.Percent(QUOTE + 1.0)

    def booked(deal, quantity, execution):
        answer = CLIENT.post('/book/deals', content=dump(
            {'action': 'add', 'deal': deal, 'parent_reference': CLIENT_SET, 'quantity': quantity,
             'execution_reference': execution}), headers=JSON).json()
        assert answer['written'] is True, answer

    booked(fixed_leg('TWIN'), 1.0, 'EXEC-TWIN-7')
    booked(eight, 1.0, 'EXEC-TWIN-8')
    rows = diary_rows()['rows']
    assert all(row['key'] for row in rows), [row for row in rows if not row['key']]
    assert {(row['reference'], row['deal_path']) for row in rows} == {
        ('TWIN', '0/0'), ('TWIN', '0/1')}
    day = str((COUPONS[0] + LAG).date())
    first = {row['deal_path']: row for row in payments(rows) if row['due_date'] == day}
    assert first['0/1']['amount'] == pytest.approx(first['0/0']['amount'] * (QUOTE + 1.0) / QUOTE)
    waiting = {row['key'] for row in first.values()}
    assert len(waiting) == 2, 'two instruments paying on one day share a key'

    booked(fixed_leg('TWIN'), -0.5, 'EXEC-TWIN-UNWIND')
    assert {(row['deal_path'], row['key']) for row in diary_rows()['rows']} == {
        (row['deal_path'], row['key']) for row in rows}, 'the unwind keyed a row of its own'

    after = str((COUPONS[0] + LAG + pd.DateOffset(days=1)).date())
    for path in ('0/0', '0/1'):
        verdict = CLIENT.get('/book/close/check', params={'date': after}).json()
        assert {row['key'] for row in verdict['unsettled']} == waiting, verdict['unsettled']
        settle(recorded, first[path]['key'])
        waiting.remove(first[path]['key'])
    assert CLIENT.get('/book/close/check', params={'date': after}).json()['unsettled'] == []


# --------------------------------------------------------------------------------------------
# What is not determined, and what the exporter will not say.

def test_a_floating_amount_is_null_and_the_exporter_refuses_it_by_name(unrecorded, tmp_path):
    """GATE 8. A floating leg's coupon is not determined until its resets fix, so its row carries
    `amount: null` and the exporter REFUSES it - a settlement file saying 0.0 is an instruction to
    pay nothing, which is a wrong payment rather than a missing one.

    A settlement file is struck FOR a day, so `due_before` has no default and a payment past it
    never travels: an exporter with no cutoff instructs the whole book.

    Killing mutations: the determined flag taken from the fixed amount rather than from whether the
    schedule has resets left to fix, which exports every floating coupon as a zero; the cutoff
    ignored, which settles a payment years early; a row naming no currency totalled anyway, which
    is money going nowhere; and that refusal screening payments alone, which totals a premium
    under none.
    """
    serving(tmp_path, [node(swap())])
    rows = payments(diary_rows()['rows'])
    floating = [row for row in rows if row['leg'] == 'FloatCashflows']
    fixed = [row for row in rows if row['leg'] == 'FixedCashflows']
    assert floating and fixed
    assert all(row['amount'] is None and row['determined'] is False for row in floating)
    assert all(row['amount'] is not None and row['determined'] is True for row in fixed)

    ever = '2099-01-01'
    with pytest.raises(ValueError) as refusal:
        spine.export_settlements(rows, 'a' * 64, ever)
    assert 'not determined' in str(refusal.value) and floating[0]['leg'] in str(refusal.value)

    exported = spine.export_settlements(fixed, 'a' * 64, ever)
    assert exported['values_hash'] == 'a' * 64 and len(exported['rows']) == len(fixed)
    assert exported['totals']['ZAR'] == pytest.approx(sum(row['amount'] for row in fixed))

    assert {row['kind'] for row in exported['rows']} == {Diary.PAYMENT}
    for kind in spine.SETTLES:
        with pytest.raises(ValueError) as unnamed:
            spine.export_settlements([dict(fixed[0], kind=kind, currency=None)], 'a' * 64, ever)
        assert 'no currency' in str(unnamed.value), kind

    cutoff = min(row['due_date'] for row in fixed)
    trimmed = spine.export_settlements(fixed, 'a' * 64, cutoff)
    assert [row['due_date'] for row in trimmed['rows']] == [cutoff], 'a later payment travelled'
    assert trimmed['due_before'] == cutoff
    assert spine.export_settlements(fixed, 'a' * 64, '1999-01-01')['rows'] == []


# --------------------------------------------------------------------------------------------
# The close check, and the poll path.

def test_the_close_check_is_the_catch_up_rule(recorded, tmp_path):
    """GATE 13. A close on a day is legal when every diary entry due on or before it that decides a
    value has its fact. A coupon with no settlement transition against its key holds nothing and
    is named unsettled; filing one clears it.

    Killing mutation: the unsettled rows left out of the verdict, which reads a payment the desk
    never settled as nothing owed.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET,
         'quantity': NOTIONAL, 'execution_reference': 'EXEC-CLOSE-1'}), headers=JSON).json()
    assert booked['written'] is True, booked

    day = str((COUPONS[0] + LAG + pd.DateOffset(days=1)).date())
    verdict = CLIENT.get('/book/close/check', params={'date': day}).json()
    assert (verdict['legal'], verdict['due'], verdict['outstanding']) == (True, 1, [])
    (unsettled,) = verdict['unsettled']
    assert unsettled['kind'] == Diary.PAYMENT
    assert unsettled['due_date'] == str((COUPONS[0] + LAG).date())

    settle(recorded, unsettled['key'])
    cleared = CLIENT.get('/book/close/check', params={'date': day}).json()
    assert cleared['legal'] is True and cleared['unsettled'] == []
    assert cleared['due'] == verdict['due'], 'the row is answered, not dropped'


def premium_booked(reference, **stated):
    """A fixed leg booked under the client's set through the service, with what `stated` says it
    was done at."""
    return CLIENT.post('/book/deals', content=dump(dict(
        {'action': 'add', 'deal': fixed_leg(reference), 'parent_reference': CLIENT_SET,
         'quantity': 2.0, 'execution_reference': 'EXEC-' + reference}, **stated)), headers=JSON)


def premiums(rows):
    return [row for row in rows if row['kind'] == spine.PREMIUM]


def test_a_premium_is_due_on_its_value_date_until_a_premium_settles_it_into_cash(recorded,
                                                                                 tmp_path):
    """A booking done at a price in dollars, settling two days on, is ONE `premium` row: the
    consideration from the bank's side - two units bought at 25,000 pay 50,000 - in the fill's own
    currency, due on its value date under the diary's key over the fill's instrument and execution
    reference. Not yet due on the trade day, the worklist lists it among the payments once the book
    stands on its day and the close of that day names it unsettled. Settled through
    `/book/transition` as a `premium`, it leaves the worklist and the close and `/book/cash`
    reads the movement on its value date and not before. A priced fill another book files on the
    same record announces nothing here.

    Killing mutations: the row not announced; the settlement's kind read as a payment; the fills
    of every book read as this one's, which announces the other book's premium here.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    day = str((BASE + pd.DateOffset(days=2)).date())
    booked = premium_booked('BOUGHT', price=25_000.0, price_currency='USD', value_date=day).json()
    assert booked['written'] is True, booked
    instrument = booked['recorded']['instrument']

    (row,) = premiums(diary_rows()['rows'])
    assert (row['reference'], row['leg'], row['instrument'], row['amount'], row['currency'],
            row['due_date'], row['state']) == (
        'BOUGHT', 'EXEC-BOUGHT', instrument, -50_000.0, 'USD', day, Diary.DUE)
    assert row['key'] == spine.cashflow_key(instrument, 'EXEC-BOUGHT', spine.PREMIUM, day)
    spine.book(json.loads(dump(fixed_leg('THEIRS'))), 2.0, 'CPTY_A', CLIENT_SET, 'EXEC-THEIRS',
               book_name='another-book', price=25_000.0, currency='ZAR', value_date=day)
    assert premiums(diary_rows()['rows']) == [row]
    assert CLIENT.get('/book/worklist').json()['payments'] == [], 'due before its value date'

    moved = CLIENT.post('/book/date', content=dump({'base_date': day}), headers=JSON)
    assert moved.status_code == 200, moved.text
    listed = CLIENT.get('/book/worklist').json()['payments']
    assert [(entry['kind'], entry['key'], entry['amount'], entry['currency'], entry['since'])
            for entry in listed] == [(spine.PREMIUM, row['key'], -50_000.0, 'USD', day)]
    verdict = CLIENT.get('/book/close/check', params={'date': day}).json()
    assert [(found['kind'], found['key']) for found in verdict['unsettled']] == [
        (spine.PREMIUM, row['key'])]

    settled = CLIENT.post('/book/transition', content=dump({
        'subject': row['key'], 'status': spine.SETTLED, 'actor': ACTOR, 'amount': -50_000.0,
        'asset': 'USD', 'kind': spine.PREMIUM, 'reference': 'PREM-1', 'value_date': day}),
        headers=JSON)
    assert settled.status_code == 200, settled.text
    assert CLIENT.get('/book/worklist').json()['payments'] == []
    assert CLIENT.get('/book/close/check', params={'date': day}).json()['unsettled'] == []
    assert premiums(diary_rows()['rows'])[0]['state'] == spine.SETTLED
    cash = CLIENT.get('/book/cash', params={'date': day}).json()
    assert [(entry['kind'], entry['subject'], entry['amount'], entry['asset'],
             entry['effective_time'][:10]) for entry in cash['movements']] == [
        (spine.PREMIUM, row['key'], -50_000.0, 'USD', day)]
    assert CLIENT.get('/book/cash', params={'date': str(BASE.date())}).json()['movements'] == []


def test_a_premium_with_no_value_date_is_due_on_no_day_and_one_with_no_price_is_none(recorded,
                                                                                    tmp_path):
    """A booking done at a price and stating no value date is announced in the book's own currency
    and due on NO day, the row saying why - never dated on the trade day or any other, so no close
    waits on it. A booking with no price, or done at nothing, moves no money and announces
    nothing, and another book's fill is that book's to announce. A value date with no price dates
    a consideration there is none of: refused by name, nothing filed and the file untouched.

    Killing mutations: an undated premium dated on the day it was booked; a row announced for a
    fill with no price, for one done at nothing or for another book's; a value date filed beside
    no price.
    """
    path = serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    other = json.loads(path.read_text())
    other['Calc']['Deals']['Reference'] = 'another-desk'
    path.write_text(json.dumps(other, indent=2), newline='\n')
    assert premium_booked('ELSEWHERE', price=5_000.0).json()['written'] is True
    path = serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    assert premium_booked('PRICED', price=10_000.0).json()['written'] is True
    assert premium_booked('FREE').json()['written'] is True
    assert premium_booked('ZERO', price=0.0, value_date=str(BASE.date())).json()['written'] is True

    rows = premiums(diary_rows()['rows'])
    assert [(row['reference'], row['amount'], row['currency'], row['due_date'], row['reason'])
            for row in rows] == [('PRICED', -20_000.0, 'ZAR', None, spine.UNDATED.format(
                'EXEC-PRICED'))]
    assert rows[0]['key'] == spine.cashflow_key(rows[0]['instrument'], 'EXEC-PRICED',
                                                spine.PREMIUM, None)
    for day in (str(BASE.date()), '2026-12-31'):
        assert CLIENT.get('/book/close/check', params={'date': day}).json()['legal'] is True, day
    assert CLIENT.get('/book/worklist').json()['payments'] == []

    head, before = at(recorded), path.read_bytes()
    refused = premium_booked('DATED', value_date=str(BASE.date()))
    assert refused.status_code == 422 and 'value_date' in refused.text \
        and 'states no price' in refused.text, refused.text
    assert at(recorded) == head and path.read_bytes() == before, 'a refused booking moved something'


def test_a_premium_keeps_its_fill_s_currency_when_the_book_s_is_restated(recorded, tmp_path):
    """A price stating no currency is in the book's reporting currency on the day it is booked,
    and the fill files that currency, so restating the book's currency later moves neither the
    premium the fill announces nor the currency the activity strip says its money in.

    Killing mutation: the fallback restored, a price in the book's own currency filed with none -
    which the record refuses, the booking written nowhere.
    """
    path = serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    assert premium_booked('RAND', price=10_000.0).json()['written'] is True
    restated = json.loads(path.read_text())
    restated['Calc']['Calculation']['Currency'] = 'USD'
    path.write_text(json.dumps(restated, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    (row,) = premiums(diary_rows()['rows'])
    assert (row['reference'], row['amount'], row['currency']) == ('RAND', -20_000.0, 'ZAR')
    (told,) = [row for row in CLIENT.get('/book/activity').json()['rows']
               if 'EXEC-RAND' in row['summary']]
    assert 'the bank pays the client 20,000 ZAR' in told['summary'], told


def test_a_price_in_a_currency_whose_rate_states_no_spot_yet_is_refused_by_name(recorded, tmp_path):
    """A rate installed and not yet valued states a spot of nothing, so a price in its currency
    cannot be crossed into the book's: the booking is refused by name, nothing filed and the file
    untouched.

    Killing mutation: `engine_spot` refusing only a rate the market carries no block for - the
    cross then answers a bare KeyError, a 500.
    """
    path = serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')],
                   dict(FACTORS, **{'FxRate.USD': dict(FACTORS['FxRate.USD'], Spot=0.0)}))
    head, before = at(recorded), path.read_bytes()
    refused = premium_booked('UNVALUED', price=25_000.0, price_currency='USD')
    assert refused.status_code == 422 and 'FxRate.USD states no spot yet' in refused.text, \
        refused.text
    assert at(recorded) == head and path.read_bytes() == before, 'a refused booking moved something'


def struck(home):
    """Four eyes over every booking, and the settlement file struck on `official`, which stands."""
    log = SpineLog(home)
    try:
        policy.declare(log, ACTOR, policy.TIERS_POLICY, {
            'tiers': [{'name': 'desk', 'four_eyes': True}],
            'designations': {'settlement_export': 'official'}})
    finally:
        log.close()
    assert CLIENT.post('/book/markets', json={'name': 'official'}).status_code == 200


def instructed(day):
    """The settlement file for `day`: `[(key, amount)]` and its totals."""
    exported = CLIENT.post('/book/settlements', json={'due_before': day})
    assert exported.status_code == 200, exported.text
    return ([(row['key'], row['amount']) for row in exported.json()['rows']],
            exported.json()['totals'])


def test_a_fill_moving_no_money_or_under_a_rejected_ticket_instructs_no_premium(recorded,
                                                                               tmp_path):
    """A PREMIUM IS MONEY A STANDING TRADE MOVES. Under four eyes a booking of no units at 25,000
    moves no money and announces no premium. A booking of two units at 25,000 announces 50,000
    while its ticket waits, and once the second seat rejects the ticket it instructs no payment:
    its row leaves the diary, and the worklist, the close of its value date and the settlement file
    struck for that day hold nothing.

    Killing mutations: a row for every fill stating a price, which announces 0.0 due on the value
    date and holds the close; the ticket's verdict not read, which keeps the rejected trade's 50,000
    in the settlement file.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    day = str(BASE.date())
    nothing = premium_booked('NIL', quantity=0.0, price=25_000.0, value_date=day).json()
    assert nothing['written'] is True, nothing
    assert premiums(diary_rows()['rows']) == []

    refused = premium_booked('REFUSED', price=25_000.0, value_date=day).json()
    assert [(row['reference'], row['amount']) for row in premiums(diary_rows()['rows'])] == [
        ('REFUSED', -50_000.0)]
    ruled = CLIENT.post('/book/reject', json={'ticket': refused['ticket'],
                                              'actor': 'subject-desk-two', 'reason': 'no limit'})
    assert ruled.status_code == 200 and ruled.json()['status'] == 'rejected', ruled.text
    assert premiums(diary_rows()['rows']) == []
    assert CLIENT.get('/book/worklist').json()['payments'] == []
    assert CLIENT.get('/book/close/check', params={'date': day}).json()['legal'] is True
    assert instructed(day) == ([], {})


def test_an_unpaid_premium_holds_no_close_and_is_carried_aged_and_shown_to_credit(recorded,
                                                                                 tmp_path):
    """MONEY NOBODY PAID IS CARRIED, AGED AND SHOWN. The client owes a premium of 100,000 rand and
    the bank one of 10,000, both due on the book's day and neither paid: the close of that day is
    legal, holds on nothing and names both unsettled at an age of 0, and is declared. The book
    rolled a day, the close of the next day names both at an age of 1, its worklist lists both,
    and its settlement file still instructs both; and the XVA view's row for the client's set
    carries the 100,000 rand the client owes a day overdue, the bank's own payment no part of it.

    Killing mutations: an unsettled payment holding the close again, which refuses the day; the
    age not counted, which reads 0 on the day after; the settlement file instructing only what
    falls due on its own day, which drops both on the next;
    the bank's own payments counted as overdue, 90,000; and the overdue left off the XVA view.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    day, after = str(BASE.date()), str((BASE + pd.DateOffset(days=1)).date())
    for reference, price in (('UNPAID', -50_000.0), ('OWING', 5_000.0)):
        assert premium_booked(reference, price=price, value_date=day).json()['written'] is True
    keys = {row['reference']: row['key'] for row in premiums(diary_rows()['rows'])}

    def unsettled(on):
        verdict = CLIENT.get('/book/close/check', params={'date': on}).json()
        assert (verdict['legal'], verdict['outstanding']) == (True, []), verdict
        return sorted((row['key'], row['outstanding'], row['age']) for row in verdict['unsettled'])

    assert unsettled(day) == sorted([(keys['UNPAID'], 100_000.0, 0),
                                     (keys['OWING'], -10_000.0, 0)])
    declared = CLIENT.post('/book/close', json={'date': day})
    assert declared.status_code == 200, declared.text

    moved = CLIENT.post('/book/date', content=dump({'base_date': after}), headers=JSON)
    assert moved.status_code == 200, moved.text
    assert unsettled(after) == sorted([(keys['UNPAID'], 100_000.0, 1),
                                       (keys['OWING'], -10_000.0, 1)])
    assert sorted(entry['key'] for entry in CLIENT.get('/book/worklist').json()['payments']) == \
        sorted(keys.values())
    assert instructed(after)[1] == {'ZAR': 90_000.0}
    (row,) = [row for row in CLIENT.get('/book/xva').json()['sets']
              if row['reference'] == CLIENT_SET]
    assert row['overdue'] == {'amounts': {'ZAR': 100_000.0}, 'days': 1}, row


def test_a_live_deal_s_unpaid_payment_stays_on_the_diary_after_its_day_until_it_is_settled(
        recorded, tmp_path):
    """NOTHING UNPAID DROPS OFF WHEN THE DAY ROLLS. A fixed leg's first coupon falls due on the
    book's day and nobody pays it; that day is closed. The book rolled past it twice, the compile
    no longer reads the coupon, and the diary still announces it under its own key and due date,
    named unsettled at an age of 2, instructed in the day's settlement file, listed on the
    worklist and shown overdue on the XVA view. Settled by a filing against that key it reads
    settled and leaves the file, and the next close carries it no further.

    Killing mutations: the close carrying nothing, under which the coupon is gone from the diary the
    day after it fell due; and the carried rows left unread by the diary.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-UNPAID'}), headers=JSON).json()
    assert booked['written'] is True, booked
    day = COUPONS[0] + LAG
    paid_on, later = str(day.date()), str((day + pd.DateOffset(days=2)).date())

    def dated(on):
        moved = CLIENT.post('/book/date', content=dump({'base_date': on}), headers=JSON)
        assert moved.status_code == 200, moved.text

    def coupon():
        return [row for row in payments(diary_rows()['rows']) if row['due_date'] == paid_on]

    dated(paid_on)
    (row,) = coupon()
    closed = CLIENT.post('/book/close', json={'date': paid_on})
    assert closed.status_code == 200, closed.text
    for on in (str((day + pd.DateOffset(days=1)).date()), later):
        dated(on)
    assert coupon() == [row], 'the unpaid coupon dropped off the diary'
    verdict = CLIENT.get('/book/close/check', params={'date': later}).json()
    assert [(found['key'], found['outstanding'], found['age']) for found in verdict['unsettled']
            ] == [(row['key'], row['amount'], 2)]
    assert instructed(later) == ([(row['key'], row['amount'])], {'ZAR': row['amount']})
    assert [entry['key'] for entry in CLIENT.get('/book/worklist').json()['payments']] == [
        row['key']]
    (credit,) = [found for found in CLIENT.get('/book/xva').json()['sets']
                 if found['reference'] == CLIENT_SET]
    assert credit['overdue'] == {'amounts': {'ZAR': row['amount']}, 'days': 2}, credit

    settle(recorded, row['key'])
    assert [found['state'] for found in coupon()] == [spine.SETTLED]
    assert instructed(later) == ([], {})
    assert CLIENT.post('/book/close', json={'date': later}).status_code == 200
    assert coupon() == [], 'the next close carried a settled row'


@pytest.mark.parametrize('closes', ['never', 'the day before', 'on business days'])
def test_a_roll_of_the_book_s_day_carries_what_it_leaves_unpaid(closes, recorded, tmp_path):
    """MONEY DUE NEVER LEAVES FOR WANT OF A CLOSE. A fixed leg's first coupon falls due and nobody
    pays it; the book's day rolls past it - on a desk that never closes, on one that closed the day
    before, and on one closing every business day whose roll passes over the coupon's day and the
    next, no close on either. The roll carries what the old day's diary left unpaid, as a close
    does, so the coupon stays on the diary under its own key, on the worklist and in the day's
    settlement file; a close on the new day carries it on, announced once; and settled, it reads
    settled on the diary and leaves the worklist and the file.

    Killing mutations: the roll filing no carry, under which the coupon is gone the day after; the
    roll's carry left unread, the latest close's alone read.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-ROLLED'}), headers=JSON).json()
    assert booked['written'] is True, booked
    day = COUPONS[0] + LAG
    due = str(day.date())

    def on(offset):
        return str((day + pd.DateOffset(days=offset)).date())

    def dated(to):
        moved = CLIENT.post('/book/date', content=dump({'base_date': to}), headers=JSON)
        assert moved.status_code == 200, moved.text

    def closed(to):
        assert CLIENT.post('/book/close', json={'date': to}).status_code == 200

    def coupon():
        return [row for row in payments(diary_rows()['rows']) if row['due_date'] == due]

    if closes != 'never':
        dated(on(-1))
        closed(on(-1))
    if closes != 'on business days':
        dated(due)
    (row,) = coupon()
    rolled_to = on(2) if closes == 'on business days' else on(1)
    dated(rolled_to)
    for _ in range(2):
        assert coupon() == [row], 'the unpaid coupon left the diary'
        assert [entry['key'] for entry in CLIENT.get('/book/worklist').json()['payments']] == [
            row['key']]
        assert instructed(rolled_to) == ([(row['key'], row['amount'])], {'ZAR': row['amount']})
        closed(rolled_to)

    settle(recorded, row['key'])
    assert [found['state'] for found in coupon()] == [spine.SETTLED]
    assert CLIENT.get('/book/worklist').json()['payments'] == []
    assert instructed(rolled_to) == ([], {})


def test_a_day_moved_by_hand_past_unpaid_money_is_named_and_holds_the_close(recorded, tmp_path,
                                                                             monkeypatch):
    """WHAT NOBODY CARRIED IS NAMED, AND NO CLOSE IS DECLARED OVER IT. A fixed leg's first coupon
    falls due and nobody pays it. The book file's day is edited outside the service, which carries
    nothing: on its first day, with nothing ever carried, nothing can be named; rolled through the
    service to the day before the coupon and then edited two days past it, the coupon leaves the
    diary, and the status's record block and the reconcile say the book's day, the day the record
    last carried to, the days never carried and what to do. The close check says the same sentence
    and is not legal, and a close on the moved day is refused in it with nothing filed - it would
    carry on from that day and never bring the coupon back. Set back and rolled forward through the
    service, nothing is named, the coupon is on the diary, the worklist and the day's settlement
    file again, and the close is declared. Edited two days on from there, over days nothing fell
    due on, nothing is named and the close is legal; on a desk keeping no record there is no record
    to name it against.

    Killing mutations: the gap unread (`behind` answering no `uncarried`), under which the coupon
    leaves every list with nobody told; the close declared over the gap (`book_close` reading no
    `uncarried`), which files a close the coupon is on no list of and silences the sentence; the
    gap read on its days alone (`uncarried` comparing no rows), which names days nothing was lost
    over and holds their close.
    """
    path = serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-HAND'}), headers=JSON).json()
    assert booked['written'] is True, booked
    first = spine.base_day(json.loads(path.read_text()))
    day = COUPONS[0] + LAG

    def on(offset):
        return str((day + pd.DateOffset(days=offset)).date())

    def by_hand(to):
        document = json.loads(path.read_text())
        calc = document['Calc']
        calc['Calculation']['Base_Date'] = calc['MergeMarketData']['ExplicitMarketData'][
            'System Parameters']['Base_Date'] = {'.Timestamp': to}
        path.write_text(json.dumps(document, indent=2), newline='\n')

    def dated(to):
        moved = CLIENT.post('/book/date', content=dump({'base_date': to}), headers=JSON)
        assert moved.status_code == 200, moved.text

    def named():
        return CLIENT.get('/book/status').json()['spine']['uncarried']

    def coupon():
        return [row for row in payments(diary_rows()['rows']) if row['due_date'] == on(0)]

    by_hand(on(2))
    assert named() is None, 'a first day with nothing carried named a gap'
    by_hand(first)
    dated(on(-1))
    assert named() is None and len(coupon()) == 1
    by_hand(on(2))
    assert coupon() == []
    gap = service.UNCARRIED.format(on(2), on(-2), on(-1), on(1))
    assert named() == gap
    head = CLIENT.get('/book/status').json()['spine']['head_lsn']
    for asked in (on(2), on(1)):
        verdict = CLIENT.get('/book/close/check', params={'date': asked}).json()
        assert (verdict['legal'], verdict['uncarried']) == (False, gap), verdict
        refused = CLIENT.post('/book/close', json={'date': asked})
        assert refused.status_code == 422 and gap in refused.json()['detail'], refused.text
    assert CLIENT.get('/book/status').json()['spine']['head_lsn'] == head, 'a refused close filed'
    assert named() == gap and coupon() == []
    dated(on(-1))
    dated(on(2))
    assert named() is None
    (row,) = coupon()
    assert [entry['key'] for entry in CLIENT.get('/book/worklist').json()['payments']] == [
        row['key']]
    assert instructed(on(2)) == ([(row['key'], row['amount'])], {'ZAR': row['amount']})
    verdict = CLIENT.get('/book/close/check', params={'date': on(2)}).json()
    assert (verdict['legal'], verdict['uncarried']) == (True, None), verdict
    assert CLIENT.post('/book/close', json={'date': on(2)}).status_code == 200
    assert named() is None and coupon() == [row]
    by_hand(on(4))
    assert named() is None, 'days nothing was lost over were named'
    assert CLIENT.get('/book/close/check', params={'date': on(4)}).json()['legal'] is True
    monkeypatch.delenv('DV_SPINE_HOME')
    assert CLIENT.get('/book/status').json()['spine'] is None


def test_a_hold_keeps_the_bank_s_payments_under_an_agreement_out_of_the_file_until_released(
        recorded, tmp_path):
    """A HOLD IS A FACT SOMEBODY FILES. Under the client's declared agreement the bank owes a
    premium of 50,000 rand and the client one of 20,000, both due on the book's day, and with no
    hold the file instructs both. A hold filed against the agreement with its reason takes the
    bank's 50,000 out of the file - listed apart under `held` with the reason, the day it stands
    from and the seat that filed it, out of the totals, and carried as `held` on its diary row and
    its worklist row, which every seat reading the book reads - while
    the client's 20,000 is instructed as ever; a second hold restates the reason; and the release
    puts the 50,000 back. The agreement's strip tells each hold and the release with its reason. A
    hold on an agreement nobody declared, a hold stating no reason and a release with no hold
    standing are each refused by name, nothing filed.

    Killing mutations: the file instructing what a hold stands over; the client's money held too,
    which drops the 20,000; the release not read, which keeps the 50,000 held; a release filed
    with no hold standing; the agreement not asked, which files a hold on paper nobody declared;
    and a hold's line on the strip under no agreement, or stating no reason; the hold read with no
    seat that filed it.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    for route, body in (('entities', {'entity': 'CPTY_A', 'name': 'Client A'}), (
            'agreements', {'agreement': CLIENT_SET, 'entity': 'CPTY_A', 'kind': 'ISDA 2002',
                           'terms': netting_set(CLIENT_SET, 'CPTY_A')['Instrument']['.Deal']})):
        declared = CLIENT.post('/book/' + route, content=dump(body), headers=JSON)
        assert declared.status_code == 200, declared.text
    day = str(BASE.date())
    for reference, price in (('PAID', 25_000.0), ('RECEIVED', -10_000.0)):
        assert premium_booked(reference, price=price, value_date=day).json()['written'] is True
    keys = {row['reference']: row['key'] for row in premiums(diary_rows()['rows'])}
    paid, received = (keys['PAID'], -50_000.0), (keys['RECEIVED'], 20_000.0)

    def filed(status, subject=CLIENT_SET, **said):
        return CLIENT.post('/book/transition', content=dump(dict(
            {'subject': subject, 'status': status, 'actor': ACTOR, 'value_date': day}, **said)),
            headers=JSON)

    def exported():
        answer = CLIENT.post('/book/settlements', json={'due_before': day})
        assert answer.status_code == 200, answer.text
        file = answer.json()
        return (sorted((row['key'], row['amount']) for row in file['rows']), file['totals'],
                [(row['key'], row['amount'], row['held']) for row in file['held']])

    assert exported() == (sorted([paid, received]), {'ZAR': -30_000.0}, [])
    for reason in ('the client disputes the confirmation', 'standing instructions are awaited'):
        assert filed('held', reason=reason).status_code == 200
        hold = {'reason': reason, 'since': day, 'by': ACTOR}
        assert exported() == ([received], {'ZAR': 20_000.0}, [paid + (hold,)])
    rows = {row['reference']: row for row in premiums(diary_rows()['rows'])}
    assert (rows['PAID'].get('held'), rows['RECEIVED'].get('held')) == (hold, None)
    assert sorted((entry['key'], entry.get('held')) for entry in CLIENT.get(
        '/book/worklist').json()['payments']) == sorted([(keys['PAID'], hold),
                                                         (keys['RECEIVED'], None)])

    assert filed('released', reason='the confirmation matched').status_code == 200
    assert exported() == (sorted([paid, received]), {'ZAR': -30_000.0}, [])
    assert [row['summary'] for row in CLIENT.get('/book/activity', params={
        'agreement': CLIENT_SET}).json()['rows'] if row['event_type'] == 'status_transition'] == [
        '{} {}: {}'.format(status, CLIENT_SET, reason) for status, reason in (
            ('held', 'the client disputes the confirmation'),
            ('held', 'standing instructions are awaited'),
            ('released', 'the confirmation matched'))], "the strip lost a hold's reason"
    head = at(recorded)
    for refused, said in ((filed('released', reason='again'), 'nothing to release'),
                          (filed('held'), 'reason is None'),
                          (filed('held', subject='CSA-NOBODY', reason='a dispute'),
                           'declare the agreement first')):
        assert refused.status_code == 422 and said in refused.json()['detail'], refused.text
    assert at(recorded) == head, 'a refused hold filed something'


def test_a_premium_settled_in_part_is_due_for_the_rest_and_money_compares_in_minor_units(
        recorded, tmp_path):
    """A SETTLEMENT IS COMPLETE WHEN THE MONEY DUE HAS MOVED. A premium of 100,000 rand received,
    settled with 60,000, reads `due` with 60,000 `settled` and 40,000 `outstanding`: the worklist,
    whose sentences state money in its currency's minor units grouped in thousands, lists the
    40,000 in a sentence naming both, the close of its day names it unsettled at 40,000,
    and the settlement file instructs 40,000. A second filing of 40,000 under its own reference
    settles it; that filing restated at 30,000 under the same reference replaces it, leaving
    10,000 outstanding; and a `settled` stating no amount then settles it whole. A premium of
    57,050.38202072487 rand is settled by a filing of 57,050.38, money comparing in cents.

    Killing mutations: the row's state read off the last filing's status alone, which reads the
    60,000 settled and nothing unsettled; the settlement file instructing the row's amount, 100,000
    again; a restated movement counted beside the one it restates, 130,000 settled; money compared
    as floats, which leaves the cents filing short; money deciding over a later `settled`
    stating no amount, which leaves 10,000 outstanding; and a sentence stating money as a raw
    float, 57050.38202072487 where it pays 57,050.38.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    day = str(BASE.date())
    for reference, price in (('OWED', -50_000.0), ('CENTS', -28_525.191010362435)):
        assert premium_booked(reference, price=price, value_date=day).json()['written'] is True
    rows = {row['reference']: row for row in premiums(diary_rows()['rows'])}
    assert (rows['OWED']['amount'], rows['CENTS']['amount']) == (100_000.0, 57_050.38202072487)
    owed = rows['OWED']['key']

    def filed(name, **moved):
        body = {'subject': rows[name]['key'], 'status': spine.SETTLED, 'actor': ACTOR}
        if moved:
            body.update(asset='ZAR', kind=spine.PREMIUM, value_date=day, **moved)
        answer = CLIENT.post('/book/transition', content=dump(body), headers=JSON)
        assert answer.status_code == 200, answer.text

    def read(name):
        (row,) = [row for row in premiums(diary_rows()['rows']) if row['reference'] == name]
        return row['state'], row.get('settled'), row.get('outstanding')

    assert sorted(entry['what'] for entry in CLIENT.get('/book/worklist').json()['payments']) == [
        "{}'s premium EXEC-{} on {}: the client pays the bank {} ZAR and no settlement is filed "
        'against it'.format(name, name, day, said)
        for name, said in (('CENTS', '57,050.38'), ('OWED', '100,000'))]
    filed('CENTS', amount=57_050.38, reference='CENTS-1')
    filed('OWED', amount=60_000.0, reference='OWED-1')
    assert (read('CENTS'), read('OWED')) == ((spine.SETTLED, None, None),
                                             (Diary.DUE, 60_000.0, 40_000.0))
    assert [(entry['key'], entry['amount'], entry['what']) for entry in
            CLIENT.get('/book/worklist').json()['payments']] == [(owed, 40_000.0, (
                "OWED's premium EXEC-OWED on {}: the client pays the bank 100,000 ZAR, 60,000 ZAR "
                'of it settled and 40,000 ZAR outstanding'.format(day)))]
    verdict = CLIENT.get('/book/close/check', params={'date': day}).json()
    assert [(row['key'], row['outstanding']) for row in verdict['unsettled']] == [
        (owed, 40_000.0)]
    assert instructed(day) == ([(owed, 40_000.0)], {'ZAR': 40_000.0})

    filed('OWED', amount=40_000.0, reference='OWED-2')
    assert read('OWED') == (spine.SETTLED, None, None)
    assert CLIENT.get('/book/close/check', params={'date': day}).json()['unsettled'] == []
    filed('OWED', amount=30_000.0, reference='OWED-2')
    assert read('OWED') == (Diary.DUE, 90_000.0, 10_000.0)
    assert instructed(day) == ([(owed, 10_000.0)], {'ZAR': 10_000.0})
    filed('OWED')
    assert read('OWED') == (spine.SETTLED, None, None) and instructed(day) == ([], {})


def test_a_payment_the_bank_owes_is_said_in_the_bank_s_words_with_no_sign():
    """WHO PAYS IS SAID, NOT SIGNED. A premium of 40,000 dollars the bank owes, 15,000 of it paid,
    waits as the bank paying the client 40,000 with 15,000 settled and 25,000 outstanding - the
    row's amounts, signed from the bank's side, never reaching the sentence as negatives.

    Killing mutation: the settled and outstanding money stated as the row signs it, which reads
    -15,000 settled and -25,000 outstanding.
    """
    row = {'kind': spine.PREMIUM, 'reference': 'PAID', 'leg': 'EXEC-PAID', 'currency': 'USD',
           'due_date': '2026-12-02', 'amount': -40_000.0}
    assert service.waiting_on(row) == (
        "PAID's premium EXEC-PAID on 2026-12-02: the bank pays the client 40,000 USD and no "
        'settlement is filed against it')
    assert service.waiting_on(dict(row, settled=-15_000.0, outstanding=-25_000.0)) == (
        "PAID's premium EXEC-PAID on 2026-12-02: the bank pays the client 40,000 USD, 15,000 USD "
        'of it settled and 25,000 USD outstanding')


def test_the_close_check_and_reconcile_are_a_404_on_a_box_that_records_nothing(unrecorded,
                                                                               tmp_path):
    """A box with no home has no record to check against, and says so rather than answering an
    empty diary as though every fact were in. The diary itself still reads: it is the book's own
    schedule and needs no record at all.

    Killing mutation: the close check reading the book without asking for a home.
    """
    serving(tmp_path, [node(fixed_leg())])
    assert CLIENT.get('/book/close/check', params={'date': '2030-01-01'}).status_code == 404
    assert CLIENT.get('/book/reconcile').status_code == 404
    assert diary_rows()['rows'], 'the diary is the book, not the record'


def test_a_print_nobody_ordered_a_source_for_leaves_the_read_standing(recorded, tmp_path):
    """A READ REFUSES NOTHING. An operations desk prints an index this book names nowhere and the
    `fixings` policy orders no source for; the diary and the close check answer, and a row whose
    own index is unresolved stands DUE with the reason on it rather than taking the verb down.

    Killing mutation: the read asking for every index the log holds prints of - `spine.fixings`
    with no `indices` - which raises the record's own refusal out of a GET as a 422.
    """
    serving(tmp_path, [node(fixed_leg()), node(swap())])
    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {'FxRate.ZAR': ['ECB']}})
        log.append('fixing_observed', {'index': 'FxRate.EUR', 'date': str(BASE.date()),
                                       'source': 'SARB', 'value': 0.92}, actor=ACTOR)
    finally:
        log.close()

    rows = diary_rows()['rows']
    unresolved = [row for row in rows if row['kind'] == Diary.FIXING and row['reason']]
    assert unresolved, 'the swap names InterestRate.ZAR and no policy orders it'
    assert all('InterestRate.ZAR' in row['reason'] for row in unresolved)
    assert all(row['source'] is None and row['state'] == Diary.DUE for row in unresolved)

    verdict = CLIENT.get('/book/close/check', params={'date': '2030-01-01'}).json()
    assert verdict['legal'] is False
    assert {row['key'] for row in unresolved} <= {row['key'] for row in verdict['outstanding']}


def test_a_monitoring_date_is_never_a_payment_and_a_declared_one_always_is(unrecorded, tmp_path):
    """`get_settlement_currencies()` is the REVAL-DATE accumulator - a barrier registers its
    monitoring days in it - so it is not a payment ladder and the diary never reads it as one. A
    deal with no schedule announces a payment only from the `(date, amount)` its TYPE declares.

    Killing mutations: the reval-date set emitted as a payment ladder, which makes a barrier's
    monitoring day a payment that blocks every close; and the declared payment dropped, which makes
    a `FixedCashflowDeal` - a plain bullet - vanish from the diary and from the close check.
    """
    watched = BASE - pd.DateOffset(days=30)
    barrier = dict(BARRIER, Barrier_Dates=[[watched, 108.5]])
    cash = {'Object': 'FixedCashflowDeal', 'Reference': 'CF1', 'Currency': 'ZAR',
            'Discount_Rate': 'ZAR', 'Calendars': None, 'Amount': NOTIONAL,
            'Payment_Date': COUPONS[0]}
    serving(tmp_path, [node(barrier), node(cash)], factors=dict(FACTORS, **EQUITY))

    rows = diary_rows()['rows']
    monitoring = [row for row in rows if row['due_date'] == str(watched.date())]
    assert {row['kind'] for row in monitoring} == {Diary.BARRIER, Diary.FIXING}, monitoring

    declared = {row['due_date']: row for row in payments(rows)
                if row['leg'] == Diary.SETTLEMENT}
    cash = declared[str(COUPONS[0].date())]
    assert cash['amount'] == NOTIONAL and cash['determined'] is True and cash['currency'] == 'ZAR'
    payoff = declared[str((BASE + pd.DateOffset(days=365)).date())]
    assert payoff['amount'] is None and payoff['determined'] is False, 'a payoff is not a field'
    assert set(declared) == {cash['due_date'], payoff['due_date']}
    assert not [row for row in payments(rows) if row['due_date'] == str(watched.date())]


#: The types announcing a fixing or a monitoring day under no index: each reads its fixings off its
#: own schedule, and a close passing on a print its mark ignores is a silent wrong number.
UNOBSERVED = {'FXDiscreteExplicitDoubleAsianOption', 'EquitySwapLeg', 'EquitySwapletListDeal',
              'YieldInflationCashflowListDeal', 'FloatingEnergyDeal', 'EnergySingleOption'}


def test_every_fixing_names_the_index_its_type_declares():
    """THE CENSUS. Every type's own `observes` is sound - the type declares the fields naming the
    index, whose factors include the family, a Table wide enough for the column a print fills, the
    fields electing at expiry, expiring and naming no index, and a table where it monitors - and
    over one deal of every type, the trial books, the types announcing a fixing or a monitoring day
    under no index are EXACTLY `UNOBSERVED`: a type gaining a declaration leaves it, and a new
    floating type cannot join it silently. Only a monitoring table announces barrier days, a 0.0 in
    it no close, and a Compo equity Asian, averaging S*X, names no index. An FX table names its
    pair's legs against the book's base, whose own rate is one: the other leg for a base-relative
    pair, at the power it enters the level at, and both for a cross - the base spelt as the fill
    hands it and as the diary does.

    Killing mutations: `FRADeal.observes` deleted, which puts the FRA back among the types naming
    no index; a declaration naming a field its type does not declare; every declared table read as
    a monitoring one; `unless` unread; a barrier row reading the autocall's 0.0 placeholder
    observed; the base's own leg named; a leg compared to the base as spelt.
    """
    for name, observes in schema.OBSERVES.items():
        fields = schema.declared_fields(getattr(instruments, name))
        factors, table = getattr(instruments, name).factor_fields, fields.get(observes.table)
        keys = observes.index if isinstance(observes.index, tuple) else (observes.index,)
        assert all(key in fields and observes.family in factors.get(key, ()) for key in keys), name
        assert observes.table is None or table is not None and table.type in schema.TABLES and len(
            table.parts) > observes.column, name
        assert {observes.elects, observes.expires, (observes.unless or [None])[0]} - {None} <= set(
            fields) and (observes.table or not observes.monitors), name
    asian = schema.OBSERVES['EquityDiscreteExplicitAsianOption']
    assert schema.index_named({'Equity': 'EQ'}, asian) == {'EquityPrice.EQ': 1}
    assert schema.index_named({'Equity': 'EQ', 'Payoff_Type': 'Compo'}, asian) == {}
    pair = schema.OBSERVES['FXAccumulatorOptionDeal']
    for underlying, currency, named in (('EUR', 'USD', {'FxRate.EUR': 1}),
                                        ('USD', 'EUR', {'FxRate.EUR': -1}),
                                        ('GBP', 'EUR', {'FxRate.GBP': 1, 'FxRate.EUR': -1})):
        fields = {'Underlying_Currency': underlying, 'Currency': currency}
        assert all(schema.index_named(fields, pair, base) == named
                   for base in ('USD', utils.check_rate_name('USD'))), fields
        assert schema.index_named(fields, pair) == {}, 'a pair read with no base'
    unnamed, barriers = set(), set()
    for family in trials.FAMILIES.values():
        document = trials.document(family)
        deals = {node['Instrument']['.Deal']['Reference']: node['Instrument']['.Deal']
                 for node in trials.nodes(document['Calc']['Deals']['Deals']['Children'])}
        context = derivus.Context()
        context.load_json((json.dumps(document), 'census'))
        for row in spine.diary(context):
            deal = deals.get(row['reference'], {})
            if row['kind'] in (Diary.FIXING, Diary.BARRIER) and row['index'] is None:
                unnamed.add(deal.get('Object'))
            if row['kind'] == Diary.BARRIER:
                barriers.add(deal.get('Object'))
                assert row['observed'] != 0.0 and (row['state'] == Diary.OBSERVED) == bool(
                    row['observed']), row
    assert unnamed == UNOBSERVED, sorted(unnamed ^ UNOBSERVED, key=str)
    assert barriers <= {name for name, observes in schema.OBSERVES.items() if observes.monitors}


def test_an_autocall_asks_for_prints_on_its_fixings_alone():
    """An autocall whose coupons pay three days after their fixings reads a print on each fixing
    day and none on a coupon day, so its diary asks for the equity's prints on the two fixing days
    alone, where its coupon and window schedules once asked on the coupon days too - prints no row
    of its table could take.

    Killing mutation: the compiled schedules announced on every day they carry.
    """
    import test_autocall_json as autocall
    coupons, fixings = ['2024-12-27', '2025-06-27'], ['2024-12-24', '2025-06-24']
    job = autocall._job(Expiry_Date={'.Timestamp': coupons[-1]},
                        Price_Fixing=[[{'.Timestamp': day}, 0.0] for day in fixings],
                        Autocall_Coupons=[[{'.Timestamp': day}, 0.04] for day in coupons],
                        Autocall_Thresholds=[[{'.Timestamp': day}, 1.0] for day in coupons])
    context = derivus.Context()
    context.load_json((json.dumps(job), 'autocall'))
    asked = [row for row in spine.diary(context) if row['kind'] == Diary.FIXING]
    assert {row['due_date'] for row in asked} == set(fixings), asked
    assert {row['index'] for row in asked} == {'EquityPrice.EQ'}


def wire(day):
    return {'.Timestamp': str(pd.Timestamp(day).date())}


def discounted(days):
    """The world's dollar discount factor `days` out: 4% flat, ACT/365."""
    return math.exp(-0.04 * days / 365.0)


#: A row of each type's own table fixed a month before the base date with the close the desk typed
#: on it, the print the record holds for that day, the terms it is traded on, and the mark's move per
#: unit of the level fixed by hand, discounted: an Asian's sample share, an FX fixing's whole move.
PAST, SETTLES = trials.B - pd.DateOffset(months=1), trials.B + pd.DateOffset(days=2)
FILLS = {
    'FXASN': ('fx', 'Sampling_Data', [wire(PAST), 1.20, 1.0], 1.23, {'Strike_Price': 0.01},
              1000.0 / 5 * discounted(365)),
    'EQASN': ('equity', 'Sampling_Data', [wire(PAST), 98.0, 1.0], 101.5, {'Strike_Price': 0.01},
              100.0 / 5 * discounted(365)),
    'METAL_APS': ('commodity', 'Sampling_Data', [wire(PAST), 1005.0, 1.0], 1012.5, {},
                  250.0 / 7 * discounted(189)),
    'FXEXT': ('fx', 'Extendable_ExpiryDates', [wire(PAST), wire(SETTLES), 1.27, None], 1.30, {},
              1000.0 * discounted(2)),
    'ACC': ('core', 'Accumulator_ExpiryDates', [wire(PAST), wire(SETTLES), 1.27], 1.30, {},
            1000.0 * discounted(2)),
    'ACC USD/EUR': ('core', 'Accumulator_ExpiryDates', [wire(PAST), wire(SETTLES), 0.79], 1.25,
                    {'Underlying_Currency': 'USD', 'Currency': 'EUR', 'Discount_Rate': 'EUR'},
                    # crossed into dollars at the euro's price today, 1.25 carried back two spot days
                    2000.0 * 1.25 * math.exp(-0.02 * 2 / 365.0) * math.exp(-(0.04 - 0.02) * 2 / 365.0)),
    'TARF': ('core', 'TARF_ExpiryDates', [wire(PAST), wire(SETTLES), 1.27], 1.30, {},
             1000.0 * discounted(2))}


def fill(key, printed, recorded):
    """`FILLS[key]`'s one-deal job, that job compiled with `printed` filed on the row's day under the
    index its type names against the book's dollars, the type's `observes` and `{index: power}`."""
    family, table, row, _, traded, _ = FILLS[key]
    job = trials.document(trials.FAMILIES[family])
    children = job['Calc']['Deals']['Deals']['Children']
    children[:] = [node for node in children
                   if node['Instrument']['.Deal']['Reference'] == key.split()[0]]
    deal = children[0]['Instrument']['.Deal']
    deal.update(traded, **{table: [row] + [other for other in deal[table] if other[0] != row[0]]})
    terms = schema.OBSERVES[deal['Object']]
    named = schema.index_named(deal, terms, 'USD')
    log = SpineLog(recorded)
    try:
        (index,) = named
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {index: ['EXCHANGE']}})
        log.append('fixing_observed', {'index': index, 'date': str(PAST.date()),
                                       'source': 'EXCHANGE', 'value': printed}, actor=ACTOR)
    finally:
        log.close()
    return job, spine.compiled_job(job), terms, named


@pytest.mark.parametrize('key', sorted(FILLS))
def test_a_print_fills_the_cell_its_type_declares_and_moves_the_mark_by_hand(key, recorded):
    """A FIXING THE RECORD HOLDS IS THE ONE THE MARK READS. A print filed under the index a type
    declares lands in the column it declares, over the close the desk typed there, and the mark
    moves by the hand amount: an Asian struck below its average, with samples to come, a sample's
    share of the move discounted to its payment; an accumulator's, an extendable's and a TARF's
    fixing - each a pair against the book's dollars, so one print - its whole move at its
    settlement, the TARF's strip walking on from the row's spot; and an accumulator on dollars
    settled in euros fixes one over the euro's print, 0.8 for 1.25, its leveraged leg's move
    crossed into dollars at the euro's price today.

    Killing mutations: each type's `observes` deleted, which the gate's own lookup of the
    declaration refuses; the TARF's strip walking on from the print, which moves it 113.94 where
    the cash moves 29.99; a pair's one print written as it stands, which fills 1.25.
    """
    _, table, row, printed, _, per_unit = FILLS[key]
    job, filled, terms, named = fill(key, printed, recorded)
    level = printed if min(named.values()) > 0 else 1.0 / printed
    cell = filled['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal'][table][0]
    assert cell[terms.column] == level, cell
    typed, read = (float.fromhex(trials.marks(document)[key.split()[0]])
                   for document in (job, filled))
    assert read - typed == pytest.approx(per_unit * (level - row[terms.column]), rel=1e-12)


#: The cross the desk closed at 1.15, GBP in EUR, as the two legs' prints in the book's dollars.
CROSS = {'FxRate.GBP': 1.40, 'FxRate.EUR': 1.40 / 1.15}

#: The pound and the rand beside the core book's euro, each a rate in its dollars.
LEGS = json.loads(dump({
    'FxRate.GBP': {'Domestic_Currency': None, 'Interest_Rate': 'GBP', 'Spot': 1.40},
    'FxRate.ZAR': {'Domestic_Currency': None, 'Interest_Rate': 'ZAR', 'Spot': 1.0 / 18.0},
    'InterestRate.GBP': {'Currency': 'GBP', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, 0.05], [5.0, 0.05]])},
    'InterestRate.ZAR': {'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, 0.07], [5.0, 0.07]])}}))


def test_a_cross_is_the_ratio_of_its_legs_prints_and_waits_for_both(recorded):
    """A CROSS IS THE RATIO OF THE TWO BASE-RELATIVE RATES THE ENGINE VALUES IT WITH. A EUR-settled
    accumulator on GBP in a dollar book fixes GBP in EUR, so on its table's days its diary asks for
    both legs, `FxRate.GBP` and `FxRate.EUR`, each row a key of its own, and the cell left empty a
    month back is GBP's print over EUR's, 1.40 / (1.40 / 1.15) = 1.15 - never the GBP/USD print.
    With that print filed and the euro's not, the cell stays empty and the euro's rows stay open;
    with both, each leg's row reads its own print and none the cross the cell holds.

    Killing mutations: the base dropped from the fill, which leaves the cell empty with both prints
    filed; a pair read as its first leg alone, which writes the GBP/USD 1.40 into the cell; the
    cross's legs filed under one leg each, which gives two rows one key; a leg's row reading the
    cell, which reads 1.15 as the pound's print.
    """
    job = trials.document(trials.FAMILIES['core'])
    children = job['Calc']['Deals']['Deals']['Children']
    children[:] = [node for node in children if node['Instrument']['.Deal']['Reference'] == 'ACC']
    deal = children[0]['Instrument']['.Deal']
    deal.update(Currency='EUR', Underlying_Currency='GBP', Discount_Rate='EUR',
                Accumulator_ExpiryDates=[[wire(PAST), wire(SETTLES), None]] +
                deal['Accumulator_ExpiryDates'])
    job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(LEGS)

    def asked(document):
        context = derivus.Context()
        context.load_json((json.dumps(document), 'cross'))
        return service.answered([row for row in spine.diary(context, {'0': 'ACC'}) if row[
            'kind'] == Diary.FIXING and row['due_date'] == str(PAST.date())])

    def filed(index):
        log = SpineLog(recorded)
        try:
            log.append('fixing_observed', {'index': index, 'date': str(PAST.date()),
                                           'source': 'EXCHANGE', 'value': CROSS[index]}, actor=ACTOR)
        finally:
            log.close()
        filled = spine.compiled_job(job)
        return filled, filled['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal'][
            'Accumulator_ExpiryDates'][0][2]

    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY,
                       {'sources': {index: ['EXCHANGE'] for index in CROSS}})
    finally:
        log.close()
    rows = asked(job)
    assert {row['index'] for row in rows} == set(CROSS) and len(
        {row['key'] for row in rows}) == len(rows) == 2, rows
    assert filed('FxRate.GBP')[1] is None
    assert {row['index'] for row in asked(job) if row['source'] is None} == {'FxRate.EUR'}
    filled, cell = filed('FxRate.EUR')
    assert cell == 1.40 / CROSS['FxRate.EUR'] == 1.15
    assert all(row['observed'] == CROSS[row['index']] for row in asked(filled)), asked(filled)


def test_a_divisor_printing_zero_fixes_no_level(recorded):
    """A PRINT OF 0.0 UNDER A LEVEL'S DIVISOR FIXES NOTHING. The accumulator on dollars settled in
    euros fixes one over `FxRate.EUR`: with 0.0 filed there, the plan's compile and the read's both
    answer, the cell holding the 0.79 the desk typed.

    Killing mutation: the guard removed, which divides by the print.
    """
    job, filled, _, _ = fill('ACC USD/EUR', 0.0, recorded)
    for compiled in (filled, spine.compiled_job(job, strict=False)):
        assert compiled['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal'][
            'Accumulator_ExpiryDates'][0][2] == 0.79


def test_an_fx_option_fixes_its_pair_at_expiry():
    """AN FX OPTION'S EXPIRY IS ITS PAIR'S LEVEL. The core book's FX option and binary reseated on
    USD/ZAR in the dollar book ask `FxRate.ZAR` alone at expiry, never the base's own rate, and on
    GBP/EUR both legs, each row under a key of its own.

    Killing mutation: either type's single field restored, which asks the rand pair `FxRate.USD`.
    """
    job = trials.document(trials.FAMILIES['core'])
    job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(LEGS)
    children = job['Calc']['Deals']['Deals']['Children']
    children[:] = [node(dict(deal, Reference=deal['Reference'] + pair, Underlying_Currency=pair[:3],
                             Currency=pair[3:], Discount_Rate=pair[3:]))
                   for deal in (each['Instrument']['.Deal'] for each in trials.nodes(children))
                   if deal['Reference'] in ('BIN', 'COLLAR_CALL') for pair in ('USDZAR', 'GBPEUR')]
    context = derivus.Context()
    context.load_json((json.dumps(job), 'pairs'))
    references = [each['Instrument']['.Deal']['Reference'] for each in children]
    rows = [row for row in spine.diary(context, {
        str(position): reference for position, reference in enumerate(references)})
        if row['kind'] == Diary.FIXING]
    for reference in references:
        asked = [row for row in rows if row['instrument'] == reference]
        assert {row['index'] for row in asked} == ({'FxRate.ZAR'} if 'ZAR' in reference else {
            'FxRate.GBP', 'FxRate.EUR'}) and len({row['key'] for row in asked}) == len(asked), asked


def declared(fixture, paid=None, base=None):
    """`(deal, payment rows)` for a fixture's one deal - `paid`, a row settled before the base date,
    put ahead of its schedule's where given, and the book standing at `base` where given."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures', fixture)) as f:
        document = json.load(f)
    block = document['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']
    for table in ('Accumulator_ExpiryDates', 'TARF_ExpiryDates'):
        if paid is not None and table in block:
            block[table].insert(0, paid)
    if base is not None:
        document['Calc']['Calculation']['Base_Date'] = json.loads(dump({'day': base}))['day']
    context = service.load(document)
    (deal,) = [node['Instrument'] for node in context.current_cfg.deals['Deals']['Children']]
    return deal, payments(spine.diary(context, {'0': 'f' * 64}))


@pytest.mark.parametrize('fixture,table,column', [
    ('fx_accumulator_job.json', 'Accumulator_ExpiryDates', 1),
    ('fx_tarf_job.json', 'TARF_ExpiryDates', 1),
    ('autocall_job.json', 'Autocall_Coupons', 0)])
def test_a_declared_column_is_a_payment_on_every_day_it_holds(fixture, table, column):
    """A DAY A TABLE DECLARES SETTLED IS A PAYMENT. An accumulator's and a TARF's settlement column
    and an autocall's coupon dates are what their pricers settle cash on, so the diary announces a
    payment on each from the base date on - open, the payoff deciding the amount - in the currency
    the type declares, where it once announced their fixings and expiry alone. A seasoned deal's
    paid day stays behind the base date, and one past its last day still waits on that day's
    settlement, the catch-up a close is held to.

    Killing mutations: a column's declaration unread; the base date not holding back a paid day; an
    expired deal announcing every day it ever settled.
    """
    deal, rows = declared(fixture)
    base = pd.Timestamp('2024-06-28')
    days = sorted(str(row[column].date()) for row in deal.field[table] if row[column] >= base)
    assert rows and sorted(row['due_date'] for row in rows) == days, (rows, days)
    currency = deal.field.get('Payoff_Currency') or deal.field['Currency']
    assert all(row['amount'] is None and row['currency'] == currency for row in rows), rows
    if column == 1:
        seasoned = declared(fixture, paid=[{'.Timestamp': '2024-05-17'},
                                           {'.Timestamp': '2024-05-21'}, 1.0])[1]
        assert sorted(row['due_date'] for row in seasoned) == days, 'the paid day announced'
        expired = declared(fixture, base=pd.Timestamp(days[-1]) + pd.DateOffset(days=17))[1]
        assert [row['due_date'] for row in expired] == days[-1:], 'past its last day'


@pytest.mark.parametrize('fixture,table', [('fx_tarf_job.json', 'TARF_ExpiryDates'),
                                           ('fx_accumulator_job.json', 'Accumulator_ExpiryDates')])
def test_a_rate_observed_once_on_a_day_is_one_fixing(fixture, table):
    """ONE RATE ON ONE DAY IS ONE THING TO DO. A TARF's and an accumulator's pricers carry a grid
    over their fixing and settlement days beside the fixings alone, both reset schedules observing
    the pair on each fixing day; the diary asks once per fixing still to settle, every row the
    fixings' own and counted as they count, where it once asked twice, the grid's rows stepping by
    two.

    Killing mutation: a day the fixings list not taken off the grid, which lists each fixing twice.
    """
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures', fixture)) as f:
        context = service.load(json.load(f))
    (deal,) = [node['Instrument'] for node in context.current_cfg.deals['Deals']['Children']]
    base = pd.Timestamp('2024-06-28')
    days = [str(row[0].date()) for row in sorted(deal.field[table], key=lambda row: row[0])
            if row[1] >= base]
    rows = [row for row in spine.diary(context, {'0': 'f' * 64}) if row['kind'] == Diary.FIXING]
    assert [(row['due_date'], row['schedule_index']) for row in sorted(
        rows, key=lambda row: row['due_date'])] == list(zip(days, range(len(days)))), rows
    assert len({(row['index'], row['leg']) for row in rows}) == 1, rows


def test_a_close_is_asked_for_a_day_and_nothing_else(recorded, tmp_path):
    """`?date=` is the only question this verb answers, so it is PARSED. A string compare answers
    `legal` for an empty string and for a garbage one, which is a wrong answer rather than a
    refusal; a date before the book's own is answered honestly.

    Killing mutation: the raw string compared against a row's `due_date`, under which `?date=`
    empty declares every close in the book legal.
    """
    serving(tmp_path, [node(fixed_leg())])
    for refused in ('', 'not-a-date', '2026', '2030-01-01T00:00:00', '2030/01/01'):
        answer = CLIENT.get('/book/close/check', params={'date': refused})
        assert answer.status_code == 422, (refused, answer.text)
        assert repr(refused) in answer.json()['detail'], refused

    early = CLIENT.get('/book/close/check', params={'date': '2020-01-01'}).json()
    assert early['legal'] is True and early['due'] == 0, 'nothing is due before the book begins'
    assert early['date'] == '2020-01-01'
    assert CLIENT.get('/book/close/check', params={'date': '2099-01-01'}).json()['due'] > 0


def test_an_expiry_that_vests_a_choice_blocks_a_close_until_somebody_elects(recorded, tmp_path):
    """An `expiry` row whose terms leave a choice in an actor's hands is outstanding until an
    `election` is filed against its instrument; one a fixing determines never blocks a close.

    Killing mutation: the close check ignoring `needs`, under which a physically settled option
    nobody exercised passes a close in silence.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')], factors=dict(FACTORS, **EQUITY))
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': OPTION, 'parent_reference': CLIENT_SET,
         'quantity': 1.0, 'execution_reference': 'EXEC-OPT'}), headers=JSON).json()
    assert booked['written'] is True, booked

    verdict = CLIENT.get('/book/close/check', params={'date': '2030-01-01'}).json()
    vests = [row for row in verdict['outstanding'] if row['needs'] == Diary.ELECTION]
    assert len(vests) == 1 and vests[0]['kind'] == Diary.EXPIRY
    assert verdict['legal'] is False

    derivus.Context().load_json((dump(job([])), 'elect')).apply_lifecycle(
        'election', {'instrument': vests[0]['instrument'], 'choice': 'exercise'})
    cleared = CLIENT.get('/book/close/check', params={'date': '2030-01-01'}).json()
    assert [row for row in cleared['outstanding'] if row['needs']] == []

    cash = diary_rows()['rows']
    settled = [row for row in cash if row['kind'] == Diary.EXPIRY and row['needs']]
    assert settled == [], 'the election answered every expiry that vested one'


def test_a_cash_settled_expiry_never_vests_a_choice(unrecorded, tmp_path):
    """The other half of `needs`: a cash-settled option's payoff is determined by its fixing, so
    its expiry leaves nobody a choice and never blocks a close.

    Killing mutation: every option's expiry vesting a choice whatever it settles in.
    """
    serving(tmp_path, [node(dict(OPTION, Reference='EQO_CASH', Settlement_Style='Cash'))],
            factors=dict(FACTORS, **EQUITY))
    rows = [row for row in diary_rows()['rows'] if row['kind'] == Diary.EXPIRY]
    assert rows and all(row['needs'] is None for row in rows)


def test_a_read_never_refuses_over_the_books_own_undeclared_index(recorded, tmp_path):
    """THE COMPILE HALF OF A READ REFUSES NOTHING EITHER. A desk that files fixings before it
    declares the order - or declares one index and not another - has a book whose OWN index the
    policy does not order. The plan path refuses that by name; the two read verbs answer, fill what
    the declared orders can fill, and put the reason on the rows that named it.

    Killing mutation: `DiaryJob` compiling through the strict fold, which raises the record's own
    refusal out of a GET and 500s both verbs on a book nothing is wrong with.
    """
    serving(tmp_path, [node(BARRIER_WATCHED)], factors=dict(FACTORS, **EQUITY))
    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {'FxRate.ZAR': ['ECB']}})
        log.append('fixing_observed', {'index': 'EquityPrice.EQ', 'date': str(WATCHED.date()),
                                       'source': 'EXCHANGE', 'value': 108.5}, actor=ACTOR)
    finally:
        log.close()

    answer = CLIENT.get('/book/diary')
    assert answer.status_code == 200, answer.text
    unresolved = [row for row in answer.json()['rows'] if row['reason']]
    assert unresolved and all('EquityPrice.EQ' in row['reason'] for row in unresolved)
    assert all(row['source'] is None for row in unresolved)

    verdict = CLIENT.get('/book/close/check', params={'date': '2099-01-01'})
    assert verdict.status_code == 200, verdict.text
    assert verdict.json()['legal'] is False
    assert {row['key'] for row in unresolved if row['kind'] == Diary.FIXING} <= {
        row['key'] for row in verdict.json()['outstanding']}

    # and the PLAN still refuses: strictness is what separates a plan from a read
    document, _ = service.BOOK.read()
    with pytest.raises(spine.SpineRefused):
        spine.compiled_job({'Calc': document['Calc']})


def test_a_diary_that_refused_runs_again_when_the_record_is_fixed(recorded, tmp_path):
    """SUCCESSES ONLY IN THE CACHE. A compile that failed for a reason OUTSIDE the book - here a
    monitoring day whose close the RECORD holds and no policy yet orders - is answered once; the
    next ask re-runs it, so a desk that declares the order is answered rather than refused again.

    Killing mutations: the stored `error` left in the result store, which the executor answers
    without re-enqueueing - the `/book/risk` discipline inverted, and the desk told the same thing
    until the file moves or the service restarts; and `forget` dropping any stored result rather
    than only an error, which recompiles the whole book on every ask and no reading would say so.
    """
    serving(tmp_path, [node(dict(BARRIER, Barrier_Dates=[[WATCHED, '']]))],
            factors=dict(FACTORS, **EQUITY))
    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {'FxRate.ZAR': ['ECB']}})
        log.append('fixing_observed', {'index': 'EquityPrice.EQ', 'date': str(WATCHED.date()),
                                       'source': 'EXCHANGE', 'value': 108.5}, actor=ACTOR)
    finally:
        log.close()

    before = service.BOOK.read()[1]
    refused = CLIENT.get('/book/diary')
    assert refused.status_code == 422, refused.text
    assert 'will not compile a diary' in refused.json()['detail']
    assert 'Observed close is blank' in refused.json()['detail']

    # the desk does exactly what the refusal instructs, in the RECORD - the file does not move
    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY,
                       {'sources': {'EquityPrice.EQ': ['EXCHANGE']}})
    finally:
        log.close()

    again = CLIENT.get('/book/diary')
    assert again.status_code == 200, again.text
    assert service.BOOK.read()[1] == before, 'the book file moved'
    assert [row for row in again.json()['rows'] if row['observed'] == 108.5],         'the record filled the close the refusal asked for'

    # SUCCESSES ONLY means only an error is forgotten: a done, a queued and a running result stand
    service.EXECUTOR.results.update({'DONE': {'status': 'done'}, 'QUEUED': {'status': 'queued'},
                                     'RUNNING': {'status': 'running'}, 'BAD': {'status': 'error'}})
    for name in ('DONE', 'QUEUED', 'RUNNING', 'BAD', 'NEVER-FILED'):
        service.EXECUTOR.forget(name)
    kept = {name: service.EXECUTOR.result(name) for name in
            ('DONE', 'QUEUED', 'RUNNING', 'BAD', 'NEVER-FILED')}
    assert [name for name, stored in kept.items() if stored is None] == ['BAD', 'NEVER-FILED']
    for name in ('DONE', 'QUEUED', 'RUNNING'):
        del service.EXECUTOR.results[name]


@pytest.mark.parametrize('option', [
    dict(OPTION, Settlement_Style='Cash'),
    dict({key: OPTION[key] for key in ('Currency', 'Equity', 'Dividends', 'Discount_Rate',
                                       'Equity_Volatility', 'Buy_Sell', 'Option_Type',
                                       'Strike_Price', 'Payoff_Currency', 'Expiry_Date')},
         Object='EquityBinaryOption', Reference='EQB', Payoff=10_000.0,
         Settlement_Date=OPTION['Expiry_Date'])],
    ids=['vanilla', 'binary'])
def test_an_option_waits_for_its_fixing_and_its_settlement(option, recorded, tmp_path):
    """A CLOSE DOES NOT PASS OVER AN UNOBSERVED PAYOFF. A cash-settled option alone in a book - a
    vanilla, or a binary paying cash - is due two things after its expiry - the underlying's print
    on the expiry day, and the settlement of the payoff that print decides - and the close check
    waits on the print and names the payoff unsettled until each has its fact.

    Killing mutations: the option announcing its expiry alone, under which the catch-up rule passes
    over a payoff nobody paid and nobody observed - for the binary, its own `observes` deleted; the
    settlement day read off the expiry before the type's own field, under which an FX option's
    `Delivery_Date` is ignored entirely.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')], factors=dict(FACTORS, **EQUITY))
    expiry = str((BASE + pd.DateOffset(days=60)).date())
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': option,
         'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-CASH'}), headers=JSON).json()
    assert booked['written'] is True, booked

    rows = {(row['kind'], row['due_date']): row for row in diary_rows()['rows']}
    assert (Diary.FIXING, expiry) in rows and (Diary.PAYMENT, expiry) in rows
    assert rows[(Diary.FIXING, expiry)]['index'] == 'EquityPrice.EQ'
    assert rows[(Diary.PAYMENT, expiry)]['amount'] is None
    assert rows[(Diary.EXPIRY, expiry)]['needs'] is None, 'cash settlement vests no choice'

    # the settlement day is the TYPE'S OWN field where it declares one, not the expiry
    serving(tmp_path, [node(FX_OPTION)], factors=dict(FACTORS, **EQUITY), book='fx-1')
    assert [(row['due_date'], row['currency']) for row in payments(diary_rows()['rows'])] == [
        (expiry, 'ZAR')], 'in its own currency, the payoff currency it states none of'
    delivery = str((BASE + pd.DateOffset(days=62)).date())
    serving(tmp_path, [node(dict(FX_OPTION, Delivery_Date=BASE + pd.DateOffset(days=62)))],
            factors=dict(FACTORS, **EQUITY), book='fx-2')
    paid = [row for row in payments(diary_rows()['rows'])]
    assert [row['due_date'] for row in paid] == [delivery], 'the payment stood on the expiry'
    assert [row['due_date'] for row in diary_rows()['rows']
            if row['kind'] == Diary.FIXING] == [expiry], 'the fixing is the expiry day'
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [option])],
            factors=dict(FACTORS, **EQUITY), book='opt-close')

    after = str((BASE + pd.DateOffset(days=61)).date())
    verdict = CLIENT.get('/book/close/check', params={'date': after}).json()
    assert verdict['legal'] is False
    assert [row['kind'] for row in verdict['outstanding']] == [Diary.FIXING]
    assert [row['kind'] for row in verdict['unsettled']] == [Diary.PAYMENT]

    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY,
                       {'sources': {'EquityPrice.EQ': ['EXCHANGE']}})
        log.append('fixing_observed', {'index': 'EquityPrice.EQ', 'date': expiry,
                                       'source': 'EXCHANGE', 'value': 133.0}, actor=ACTOR)
        log.append('status_transition',
                   {'subject': rows[(Diary.PAYMENT, expiry)]['key'], 'status': spine.SETTLED},
                   actor=ACTOR, book='diary-desk')
    finally:
        log.close()

    cleared = CLIENT.get('/book/close/check', params={'date': after}).json()
    assert cleared['legal'] is True and cleared['unsettled'] == [], cleared['outstanding']
    assert cleared['due'] == verdict['due'], 'the rows are answered, not dropped'


@pytest.mark.parametrize('name,deal', [
    ('an FX option settled in cash', 'FX_CASH'),
    ('an FX option settled physically', 'FX_PHYSICAL'),
    ('an equity option settled in cash', 'EQUITY_CASH')])
def test_an_option_that_expired_yesterday_still_blocks_the_close(name, deal, recorded, tmp_path):
    """NOTHING FALLS OFF THE DIARY BY EXPIRING. A deal the compile drops because its expiry is
    behind the base date is exactly the one a catch-up rule exists for - it fell due and nobody
    cleared it - so the dropped branch announces what the live one announces: the fixing its
    underlying owes and the settlement its type declares, both pure field reads.

    Killing mutation: the dropped branch emitting the expiry row alone, under which a cash-settled
    option that expired yesterday lets a close through with nothing outstanding at all.
    """
    yesterday = BASE - pd.DateOffset(days=1)
    expired = {'FX_CASH': dict(FX_OPTION, Expiry_Date=yesterday, Delivery_Date=yesterday,
                               Settlement_Style='Cash'),
               'FX_PHYSICAL': dict(FX_OPTION, Expiry_Date=yesterday, Delivery_Date=yesterday),
               'EQUITY_CASH': dict(OPTION, Expiry_Date=yesterday,
                                   Settlement_Style='Cash')}[deal]
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')], factors=dict(FACTORS, **EQUITY))
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': expired, 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-' + deal}), headers=JSON).json()
    assert booked['written'] is True, booked

    day = str(yesterday.date())
    rows = {(row['kind'], row['due_date']): row for row in diary_rows()['rows']}
    assert rows[(Diary.EXPIRY, day)]['state'] == Diary.EXPIRED
    assert (Diary.FIXING, day) in rows and (Diary.PAYMENT, day) in rows, sorted(rows)

    verdict = CLIENT.get('/book/close/check', params={'date': '2099-01-01'}).json()
    assert verdict['legal'] is False, name
    assert Diary.FIXING in {row['kind'] for row in verdict['outstanding']}
    assert [row['kind'] for row in verdict['unsettled']] == [Diary.PAYMENT]

    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY,
                       {'sources': {rows[(Diary.FIXING, day)]['index']: ['EXCHANGE']}})
        log.append('fixing_observed', {'index': rows[(Diary.FIXING, day)]['index'], 'date': day,
                                       'source': 'EXCHANGE', 'value': 18.0}, actor=ACTOR)
        log.append('status_transition',
                   {'subject': rows[(Diary.PAYMENT, day)]['key'], 'status': spine.SETTLED},
                   actor=ACTOR, book='diary-desk')
        if rows[(Diary.EXPIRY, day)]['needs']:
            log.append('election', {'instrument': rows[(Diary.EXPIRY, day)]['instrument'],
                                    'choice': 'exercise'}, actor=ACTOR, book='diary-desk')
    finally:
        log.close()

    cleared = CLIENT.get('/book/close/check', params={'date': '2099-01-01'}).json()
    assert cleared['legal'] is True and cleared['unsettled'] == [], (name, cleared['outstanding'])


#: An index autocall whose first coupon, half a year behind the book's date, printed exactly on its
#: trigger - the note called then - with a 70% put dated on both fixings.
CALLED = {'Object': 'QEDI_CustomAutoCallSwap', 'Reference': 'AC', 'Currency': 'ZAR',
          'Payoff_Currency': 'ZAR', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'ZAR',
          'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Strike_Price': 100.0, 'Units': 10.0,
          'Barrier': 0.7, 'Expiry_Date': BASE + pd.DateOffset(days=2),
          'Price_Fixing': [[BASE - pd.DateOffset(days=183), 100.0],
                           [BASE - pd.DateOffset(days=1), 60.0]],
          'Autocall_Coupons': [[BASE - pd.DateOffset(days=180), 0.04],
                               [BASE + pd.DateOffset(days=2), 0.04]],
          'Autocall_Thresholds': [[BASE - pd.DateOffset(days=180), 1.0],
                                  [BASE + pd.DateOffset(days=2), 1.0]],
          'Barrier_Dates': [BASE - pd.DateOffset(days=183), BASE - pd.DateOffset(days=1)]}


def test_an_autocall_a_past_print_called_is_expired_and_blocks_no_close(recorded, tmp_path):
    """A NOTE THAT CALLED IS EXPIRED, NOT UNREADABLE. The compile skips an autocall a past print
    called with `utils.InstrumentExpired`, the verdict it stamps on the deal, and the diary reads
    that verdict as it reads a last date behind the base date: the note announces its expiry,
    `expired`, no `unreadable` row stands, and a close on the book's own date is legal.

    Killing mutation: `Diary._expired` ignoring the compile's verdict - the note is one
    `unreadable` row, outstanding on every day.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [CALLED])],
            factors=dict(FACTORS, **EQUITY))
    rows = diary_rows()['rows']
    assert not [row for row in rows if row['kind'] == Diary.UNREADABLE], rows
    assert [row['state'] for row in rows if row['kind'] == Diary.EXPIRY] == [Diary.EXPIRED]
    verdict = CLIENT.get('/book/close/check', params={'date': str(BASE.date())}).json()
    assert verdict['legal'] is True and verdict['outstanding'] == [], verdict


def test_a_deal_the_compile_could_not_read_is_named_and_blocks_the_close(recorded, tmp_path):
    """A CLEAN BILL NOBODY EARNED IS WORSE THAN A REFUSAL. A deal skipped for a price factor the
    market data has no block for leaves no schedule, no expiry and no trace, so a close check that
    answered `legal` would be a verdict on a book the engine could not read.

    One `unreadable` row per such deal, carrying where it sits and the engine's own sentence, and
    outstanding on EVERY day - it has no date of its own. A barrier stating no `Barrier_Price`
    beside a monitoring row behind the base date is one too: the compile could not resolve its
    history, and its verdict stands.

    Killing mutations: the unreadable rows left out of the outstanding count, which is the clean
    bill again with the row rendered beside it; the diary resolving again the history of a deal
    the compile stamped a verdict on, which refuses the whole diary, 422 naming `'Barrier_Price'`.
    """
    serving(tmp_path, [node(dict(FX_OPTION, Reference='NOVOL'))], factors=FACTORS)
    rows = [row for row in diary_rows()['rows'] if row['kind'] == Diary.UNREADABLE]
    assert len(rows) == 1, diary_rows()['rows']
    assert rows[0]['deal_path'] == '0/0' and rows[0]['state'] == Diary.UNREADABLE
    assert rows[0]['due_date'] is None and rows[0]['amount'] is None and rows[0]['key'] is None
    assert 'NOVOL' in rows[0]['reason'] and 'FXOptionDeal' in rows[0]['reason']
    assert 'FXVol' in rows[0]['reason'], rows[0]['reason']

    verdict = CLIENT.get('/book/close/check', params={'date': '2020-01-01'}).json()
    assert verdict['legal'] is False, 'a day with nothing due was still not legal'
    assert [row['kind'] for row in verdict['outstanding']] == [Diary.UNREADABLE]

    unpriced = {key: value for key, value in BARRIER_WATCHED.items() if key != 'Barrier_Price'}
    serving(tmp_path, [node(dict(unpriced, Reference='NOPRICE'))],
            factors=dict(FACTORS, **EQUITY), book='diary-noprice')
    assert [(row['kind'], row['reference']) for row in diary_rows()['rows']] == [
        (Diary.UNREADABLE, 'NOPRICE')]


def test_a_barrier_its_history_knocked_in_is_read_as_the_vanilla_it_became(unrecorded, tmp_path):
    """A DEAL ITS HISTORY RESOLVED IS STILL ITS NODE. An up-and-in call whose monitoring row closed
    above its barrier compiles as the vanilla it became, a deal of its own (`became`), and the
    diary reads that vanilla at the barrier's path: its expiry fixing, its settlement and its
    expiry, each keyed, and no `unreadable` row.

    Killing mutation: the substitute not naming the deal it was resolved from, under which the
    barrier's node reads as one the compile could not read, its one row outstanding every day.
    """
    knocked = dict(BARRIER, Reference='KNOCKED', Barrier_Type='Up_And_In',
                   Barrier_Dates=[[WATCHED, 120.0]])
    serving(tmp_path, [node(knocked)], factors=dict(FACTORS, **EQUITY))
    rows = diary_rows()['rows']
    assert sorted(row['kind'] for row in rows) == [Diary.EXPIRY, Diary.FIXING, Diary.PAYMENT], rows
    assert all(row['deal_path'] == '0' and row['key'] for row in rows), rows


def test_a_barrier_its_prints_knocked_out_owes_its_rebate_and_nothing_after(recorded, tmp_path):
    """A DEAL THAT KNOCKED OUT HAS SETTLED WHAT IT OWES BUT ITS REBATE. A sold up-and-out call,
    booked under a client's set with its one monitoring row a month behind the book's date left
    blank, knocks out on the record's print of 120 against its 115 barrier, and compiles as the
    rebate it became: 2,500 rand the desk pays on the crossing day, behind the base date. The diary
    reads it as any deal past its last payment: the rebate due on that day at -2,500, the deal's
    expiry there, and nothing after - no `unreadable` row, and no fixing or payoff on the option's
    expiry a year out. A close the day after the crossing is legal and names the rebate alone
    unsettled; once `settle` files it nothing is unsettled on that day or on the option's expiry.

    Killing mutation: the diary judging a deal the compile left out by its booked terms rather than
    by what its history made it - the barrier is one `unreadable` row ('reading it again raised
    nothing'), outstanding on every day, and the close is never legal.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')], factors=dict(FACTORS, **EQUITY))
    crossed = str(WATCHED.date())
    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {'EquityPrice.EQ': [
            'EXCHANGE']}})
        log.append('fixing_observed', {'index': 'EquityPrice.EQ', 'date': crossed,
                                       'source': 'EXCHANGE', 'value': 120.0}, actor=ACTOR)
    finally:
        log.close()
    knocked = dict(BARRIER, Reference='OUT', Buy_Sell='Sell', Cash_Rebate=2_500.0,
                   Barrier_Dates=[[WATCHED]])
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': knocked, 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-OUT'}), headers=JSON).json()
    assert booked['written'] is True, booked

    rows = diary_rows()['rows']
    assert [(row['kind'], row['due_date'], row['state'], row['amount']) for row in rows] == [
        (Diary.EXPIRY, crossed, Diary.EXPIRED, None), (Diary.PAYMENT, crossed, Diary.DUE, -2_500.0)]
    rebate = rows[1]
    assert (rebate['currency'], rebate['deal_path'], rebate['netting_set']) == ('ZAR', '0/0',
                                                                                 CLIENT_SET)
    after, expiry = str((WATCHED + pd.DateOffset(days=1)).date()), str(BARRIER['Expiry_Date'].date())
    verdict = CLIENT.get('/book/close/check', params={'date': after}).json()
    assert verdict['legal'] is True and [row['key'] for row in verdict['unsettled']] == [
        rebate['key']]

    settle(recorded, rebate['key'])
    for day in (after, expiry):
        cleared = CLIENT.get('/book/close/check', params={'date': day}).json()
        assert (cleared['legal'], cleared['outstanding'], cleared['unsettled']) == (
            True, [], []), (day, cleared)


def test_a_book_saying_no_reads_as_one_saying_yes_and_its_valuation_keeps_the_deal(recorded, tmp_path):
    """THE SWITCH IS THE VALUATION'S. `Exclude_Deals_With_Missing_Market_Data: No` keeps a deal
    nobody can read in the valuation at zero; the diary READS the book, and its answer to such a
    deal is the `unreadable` row a close waits on. So that book answers the diary and the close
    check exactly as the same book saying `Yes` - the row filed, `legal: false` - while valuing it
    marks the deal at zero and counts it.

    Killing mutation: the deal the compile could not read dropped from the rows.
    """
    answers = {}
    serving(tmp_path, [node(dict(FX_OPTION, Reference='NOVOL'))], FACTORS)
    for seed, switch in ((2, 'Yes'), (3, 'No')):
        # a seed of its own: the diary's etag is the deals and the calculation, so the second
        # compile would otherwise be the first one's stored result
        document = job([node(dict(FX_OPTION, Reference='NOVOL'))], FACTORS, Quasi_Seed=seed)
        document['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters'][
            'Exclude_Deals_With_Missing_Market_Data'] = switch
        path = tmp_path / 'book.json'
        path.write_text(json.dumps(json.loads(dump(document)), indent=2), newline='\n')
        service.BOOK = service.Book(str(path))
        answers[switch] = (diary_rows()['rows'], CLIENT.get(
            '/book/close/check', params={'date': '2020-01-01'}).json())
    assert answers['No'] == answers['Yes']
    rows, verdict = answers['No']
    unreadable = [row for row in rows if row['kind'] == Diary.UNREADABLE]
    assert len(unreadable) == 1 and 'NOVOL' in unreadable[0]['reason'], rows
    assert verdict['legal'] is False
    assert [row['kind'] for row in verdict['outstanding']] == [Diary.UNREADABLE]

    context = derivus.Context()
    context.load_json((path.read_text(), 'valued'))
    _, valued = context.run_job()
    table = valued['Results']['mtm']
    assert valued['Stats'].get('Deals Skipped') == 1
    assert dict(zip(table['Reference'], table['Value']))['NOVOL'] == 0.0


def test_the_diary_never_runs_on_the_poll_path(unrecorded, tmp_path):
    """GATE 14. Two asks over an unmoved book are ONE compile: the result id is the etag's own, so
    the second submission would coalesce onto the first and the cache never reaches it. A booking
    between them moves the etag and queues a second.

    Killing mutations: the cache keyed on anything but what a COMPILE reads - a clock, which puts a
    deal setup over the whole market on every poll tick; and the market folded into the key, which
    throws the compile away on every beat of the cadence for rows that do not move.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [fixed_leg()])])
    first = diary_rows()
    second = diary_rows()
    assert first['result_id'] == second['result_id'] and first['etag'] == second['etag']
    assert first['as_of'] == second['as_of'], 'the second ask re-ran the compile'

    for spot in (18.75, 19.25):
        ticked = CLIENT.post('/book/market', content=dump(
            {'patch': {'FxRate.ZAR': {'Spot': spot}}}), headers=JSON)
        assert ticked.json()['written'] is True, ticked.text
        after = diary_rows()
        assert after['result_id'] == first['result_id'], 'a market tick threw the compile away'
        assert after['rows'] == first['rows'], 'a market tick moved a row'

    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg('SECOND'), 'parent_reference': CLIENT_SET}),
        headers=JSON).json()
    assert booked['written'] is True, booked
    third = diary_rows()
    assert third['result_id'] != first['result_id'] and third['etag'] != first['etag']
    assert len(payments(third['rows'])) == 2 * len(payments(first['rows']))


def test_a_diary_kept_for_a_book_is_never_served_once_its_text_or_its_record_moved(recorded,
                                                                                    tmp_path):
    """A DIARY IS KEPT BY THE BOOK'S TEXT AND WHERE THE RECORD STANDS, and served off neither once
    it moves. A fixed leg booked at one unit is read twice, the second read the first's; a fill
    halving it filed on the record alone, the book file untouched, reads every coupon at half; and
    the file edited by hand to hold a second leg reads that leg's coupons beside them.

    Killing mutations: the diary kept by the book's text alone, which serves the whole coupons
    after the record's fill; kept by where the record stands alone, which serves one leg after the
    edit.
    """
    path = serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-WHOLE'}), headers=JSON).json()
    assert booked['written'] is True, booked
    first = diary_rows()
    assert diary_rows() == first
    half = {row['key']: row['amount'] / 2.0 for row in payments(first['rows'])}

    spine.book(json.loads(dump(fixed_leg())), -0.5, 'CPTY_A', CLIENT_SET, 'EXEC-HALF',
               book_name='diary-desk')
    assert {row['key']: row['amount'] for row in payments(diary_rows()['rows'])} == \
        pytest.approx(half, rel=1e-12), 'a fill on the record went unread'

    edited = json.loads(path.read_text())
    later = json.loads(dump({'day': COUPONS[0] + pd.DateOffset(days=10)}))['day']
    edited['Calc']['Calculation']['Base_Date'] = edited['Calc']['MergeMarketData'][
        'ExplicitMarketData']['System Parameters']['Base_Date'] = later
    path.write_text(json.dumps(edited, indent=2), newline='\n')
    assert len(payments(diary_rows()['rows'])) == len(payments(first['rows'])) - 1, \
        'an edit of the book file went unread'


def test_a_fill_moving_a_net_moves_the_diary_and_the_settlement_file(recorded, tmp_path):
    """THE DIARY IS KEPT BY WHAT ITS COMPILE READS, the record's nets among it. A fixed leg booked
    at one unit and half unwound by a fill against its node leaves the book's deals as they were,
    and the diary and the settlement file read every coupon at half its amount.

    Killing mutation: the diary kept by the file's deals alone, which serves the whole coupons after
    the unwind.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A')])
    struck(recorded)
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET, 'quantity': 1.0,
         'execution_reference': 'EXEC-WHOLE'}), headers=JSON).json()
    assert booked['written'] is True, booked
    half = {row['key']: row['amount'] / 2.0 for row in payments(diary_rows()['rows'])}
    unwound = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': fixed_leg(), 'parent_reference': CLIENT_SET,
         'quantity': -0.5, 'execution_reference': 'EXEC-HALF'}), headers=JSON).json()
    assert unwound['written'] is True, unwound
    assert {row['key']: row['amount'] for row in payments(diary_rows()['rows'])} == \
        pytest.approx(half, rel=1e-12)
    assert dict(instructed('2099-01-01')[0]) == pytest.approx(half, rel=1e-12)


# --------------------------------------------------------------------------------------------
# The close, and the settlement file.

def test_a_close_is_declared_only_on_a_day_the_check_calls_legal(recorded, tmp_path):
    """THE CLOSE RUNS BEHIND THE CHECK. `POST /book/close` declares what `GET /book/close/check`
    answers, so a day the check calls illegal refuses HERE naming what it waits on and the head does
    not move - a close over a payoff nobody observed is a clean bill nobody earned. A legal day
    files the close over the book's own values vector, `market` defaulting to `official` and `date`
    to the book's own base date, and a SECOND close on one market supersedes the first rather than
    correcting it, the answer naming the position it stands over.

    THE VERDICT IS TAKEN OVER THE DOCUMENT THE CLOSE IS STRUCK ON - one read of the book, since a
    booking landing between two would make the verdict a statement about a book the close was never
    declared over - and its compile is queued under the CALLER'S seat, like the export's, so a close
    a seat is not scoped for costs the box nothing before it is refused.

    Killing mutations: the check called and its verdict not read, which declares a close over an
    unobserved expiry; the date compared as a string rather than parsed, here and in the writer's
    own day check, which calls `2024` legal and closes the book on it - either parse alone refuses
    every garbage day; the supersession read off the close just filed rather than off the fold,
    which reports every close as standing over itself; and the verdict's compile queued under the
    deployment's seat, which charges the box for a close it then refuses.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [dict(OPTION, Settlement_Style='Cash')])],
            factors=dict(FACTORS, **EQUITY))
    head = at(recorded)

    after = str((BASE + pd.DateOffset(days=61)).date())
    refused = CLIENT.post('/book/close', json={'date': after})
    assert refused.status_code == 422 and Diary.FIXING in refused.json()['detail'], refused.text
    for garbage in ('', '2024', 'not-a-day', '2024-06-28T16:30'):
        assert CLIENT.post('/book/close', json={'date': garbage}).status_code == 422, garbage
    assert at(recorded) == head, 'a refused close moved the record'

    standing = service.load(service.BOOK.read()[0])
    declared = CLIENT.post('/book/close', json={}).json()
    assert declared['date'] == str(BASE.date()) and declared['market'] == 'official'
    assert declared['values_hash'] == standing.values_hash()
    assert declared['supersedes_lsn'] is None and at(recorded) == head + 1, declared

    ticked = CLIENT.post('/book/market', content=dump({'patch': {'FxRate.ZAR': {'Spot': 19.5}}}),
                         headers=JSON)
    assert ticked.json()['written'] is True, ticked.text
    restated = CLIENT.post('/book/close', json={'date': str(BASE.date())}).json()
    assert restated['values_hash'] != declared['values_hash']
    assert restated['supersedes_lsn'] == declared['recorded']['lsn']
    assert at(recorded, 'official_close_declared') == [declared['recorded']['lsn'],
                                                       restated['recorded']['lsn']]

    # the compile the verdict is read off is the CALLER's job: a seat the document scopes for
    # nothing is refused at the queue, before the close is even a question
    log = SpineLog(recorded)
    try:
        blob = log.store.put(capability.canonical_document(
            {'grants': [{'subject': ACTOR, 'verb': v, 'book': '*'}
                        for v in ('admin', 'validate', 'mark')], 'read': []}))
        log.append('policy_declared', {'policy': capability.CAPABILITIES_POLICY, 'blob': blob},
                   actor=ACTOR, blob_refs=(blob,))
    finally:
        log.close()
    service.BOOK.diaries.entries.clear()
    stranger = CLIENT.post('/book/close', json={'actor': 'subject-nobody-at-all'})
    assert stranger.status_code == 422, stranger.text
    said = stranger.json()['detail']
    assert said.startswith('this seat does not declare the close: a seat holding mark over the '
                           'firm does'), said
    assert not service.BOOK.diaries.entries, 'the box compiled a diary for a close it then refused'


def test_a_close_refused_names_what_each_row_waits_on_and_the_seat_that_files_it(recorded,
                                                                                  tmp_path):
    """A refused close names what each outstanding row waits on in the sentence the worklist reads
    a payment by (`service.waiting_on`) - a deal nobody can read by its reference, its type and the
    engine's own reason, outstanding on every day - and the verb a seat holds to file what they
    wait on, the record's map in force: `book`, which amends a deal into one that reads. It names
    no tool and no leg a row does not have.

    THE SAME ROWS ARE A LIST. Beside it an option that expired yesterday owes its print, and under
    a capabilities policy the worklist's `outstanding` is the rows the book's day's check names, to
    the seat holding `book` and `mark` each waiting on it, and to a seat that only reads each
    beside the act its kind names and the grant that files it - the print `mark` over the firm,
    the amendment `book` over the book - counting none.

    Killing mutations: the refusal reading each row's `leg` and `due_date`, which names an
    unreadable deal "unreadable None on every day"; and an open item judged on its list's first
    act whatever its kind (`CLEARED_BY` unread), which tells a reader that a print amends the
    deal nobody can read.
    """
    serving(tmp_path, [node(dict(FX_OPTION, Reference='NOVOL'))], factors=FACTORS)
    head = at(recorded)
    refused = CLIENT.post('/book/close', json={'date': '2020-01-01'})
    said = refused.json()['detail']
    assert refused.status_code == 422 and 'NOVOL (FXOptionDeal)' in said and 'FXVol' in said, said
    assert 'A seat holding book files what they wait on' in said and 'None' not in said, said
    assert 'close_check' not in said and at(recorded) == head

    yesterday = BASE - pd.DateOffset(days=1)
    serving(tmp_path, [node(dict(FX_OPTION, Reference='NOVOL')), node(dict(
        FX_OPTION, Reference='FXP', Expiry_Date=yesterday, Delivery_Date=yesterday))],
        factors=FACTORS)
    reader = 'subject-diary-reader'
    log = SpineLog(recorded)
    try:
        blob = log.store.put(capability.canonical_document({'grants': [
            {'subject': ACTOR, 'verb': verb, 'book': '*'}
            for verb in ('admin', 'validate', 'book', 'mark')] + [
            {'subject': reader, 'verb': 'validate', 'book': '*'}], 'read': []}))
        log.append('policy_declared', {'policy': capability.CAPABILITIES_POLICY, 'blob': blob},
                   actor=ACTOR, blob_refs=(blob,))
    finally:
        log.close()
    checked = CLIENT.get('/book/close/check', params={'date': str(BASE.date())}).json()
    rows = sorted([(row['kind'], row['key'], row['due_date'], row['reference'])
                   for row in checked['outstanding']], key=repr)
    assert {Diary.FIXING, Diary.UNREADABLE} <= {kind for kind, *_ in rows}, rows

    def listed(seat):
        answer = CLIENT.get('/book/worklist', params={'actor': seat}).json()
        found = [(row['kind'], row['key'], row['since'], row['reference'], row['may'])
                 for row in answer['outstanding']]
        return answer['counts']['outstanding'], sorted((row[:4] for row in found), key=repr), {
            row[0]: row[4] for row in found}

    files = {Diary.FIXING: 'this seat does not record a fixing: a seat holding mark over the '
                           'firm does',
             Diary.EXPIRY: 'this seat does not elect at expiry: a seat holding book over '
                           'diary-desk does',
             Diary.UNREADABLE: 'this seat does not amend a trade: a seat holding book over '
                               'diary-desk does'}
    assert listed(ACTOR) == (len(rows), rows, dict.fromkeys({kind for kind, *_ in rows})), \
        'the close and the worklist count apart'
    assert listed(reader) == (0, rows, {kind: files[kind] for kind, *_ in rows}), \
        'a reader is not told which act files what the close waits on'


def test_the_settlement_file_is_struck_on_the_market_the_record_designates(recorded, tmp_path):
    """THE EXPORT NAMES NO MARKET AND CANNOT. Which board a settlement file is struck on is the one
    the `tiers` policy DESIGNATES for the export, read by name off the record, so a caller pointing
    the export at another market is unrepresentable rather than merely refused - the extra key is
    nothing to the verb. A home designating nothing, and a designation nothing stands under, both
    refuse at SUBMISSION, before a row is compiled, with the declaration that fixes it.

    What travels is the DIARY's own rows, exported by `export_settlements` off the resolved hash, so
    the verb composes and spells nothing: the answer is that function's, byte for byte, plus the
    market block and the count. An undetermined row refuses by name rather than instructing a
    payment of zero.

    NOTHING IS COMPILED BEHIND A REFUSAL. The designation is resolved before the diary is asked
    for, so an undesignated home is told what to declare without paying for a whole compile first -
    asserted on the executor's store rather than on the wording.

    THE COMPILE IS ADMITTED UNDER THE REQUEST'S SEAT, and BEFORE the cache is consulted: a warm
    cache reaches no queue, so a settlement file a desk instructs payments from would otherwise be
    a function of who asked first.

    Killing mutations: a `market` taken off the request, which lets a settlement file be struck on
    any board a caller can name; the designation read without resolving it, which strikes the file
    on a name nothing stands under; the designation resolved AFTER the compile, which makes an
    undesignated home pay for the whole diary; the compile queued under the deployment's seat; and
    admission asked only on a cache miss.
    """
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [fixed_leg()])])
    ever = '2099-01-01'
    stored = dict(service.EXECUTOR.results)

    undesignated = CLIENT.post('/book/settlements', json={'due_before': ever})
    assert undesignated.status_code == 422, undesignated.text
    for said in ('settlement_export', policy.DESIGNATIONS_SECTION, policy.TIERS_POLICY):
        assert said in undesignated.json()['detail'], said
    assert service.EXECUTOR.results == stored and not service.BOOK.diaries.entries, \
        'an undesignated home paid for the compile before it was told what to declare'

    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.TIERS_POLICY,
                       {'tiers': [{'name': 'desk', 'four_eyes': True}],
                        'designations': {'settlement_export': 'official'}})
    finally:
        log.close()
    unmarked = CLIENT.post('/book/settlements', json={'due_before': ever})
    assert unmarked.status_code == 422 and 'official' in unmarked.json()['detail'], unmarked.text
    assert CLIENT.post('/book/settlements', json={}).status_code == 422, 'due_before had a default'
    assert not service.BOOK.diaries.entries, 'a refused export compiled a diary'

    marked = CLIENT.post('/book/markets', json={'name': 'official'}).json()
    exported = CLIENT.post('/book/settlements',
                           json={'due_before': ever, 'market': 'dealer'}).json()
    assert exported['market'] == {'name': 'official', 'values_hash': marked['values_hash'],
                                  'lsn': marked['recorded']['lsn']}, 'a named market was resolved'

    direct = spine.export_settlements(diary_rows()['rows'], marked['values_hash'], ever)
    # `values_hash` is the exporter's own statement of the board; `market` is the record's, the
    # name it resolved under and the position that name stands at
    assert (exported['rows'], exported['totals'], exported['due_before'],
            exported['values_hash']) == (direct['rows'], direct['totals'], ever,
                                         direct['values_hash'])
    assert exported['count'] == len(exported['rows']) == len(payments(diary_rows()['rows']))

    serving(tmp_path, [node(swap())], book='diary-swap')
    undetermined = CLIENT.post('/book/settlements', json={'due_before': ever})
    assert undetermined.status_code == 422
    assert 'not determined' in undetermined.json()['detail'], undetermined.text

    # the export names the seat its COMPILE is queued under, which is the REQUEST's and not the
    # deployment's - a request naming none refused by name rather than taken for it - and the
    # question is asked whether or not the cache can already answer it
    other = 'subject-desk-two'
    serving(tmp_path, [netting_set(CLIENT_SET, 'CPTY_A', [fixed_leg()])], book='diary-desk')
    log = SpineLog(recorded)
    try:
        blob = log.store.put(capability.canonical_document(
            {'grants': [{'subject': other, 'verb': 'settle', 'book': 'diary-desk'},
                        {'subject': ACTOR, 'verb': 'validate', 'book': 'diary-desk'}],
             'read': []}))
        log.append('policy_declared', {'policy': capability.CAPABILITIES_POLICY, 'blob': blob},
                   actor=ACTOR, blob_refs=(blob,))
    finally:
        log.close()
    assert CLIENT.post('/book/settlements',
                       json={'due_before': ever, 'actor': other}).status_code == 200
    assert service.BOOK.diaries.entries, 'nothing was cached, so the next ask proves nothing'
    unnamed = CLIENT.post('/book/settlements', json={'due_before': ever})
    assert unnamed.status_code == 422, unnamed.text
    assert 'no actor for this act' in unnamed.json()['detail'], unnamed.text
