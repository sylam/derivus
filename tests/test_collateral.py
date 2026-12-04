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

"""The collateral call - the netting set's own arithmetic at one date, read by the service's bridge
- and the balance the record holds written into the plan.

The set an agreement's terms construct (`Collateral.agreement`) is handed numbers, exact in binary
so every assertion is an equality. The engine gates run a collateralised credit Monte Carlo over a
job the record compiled: the balance the record holds is the one the engine starts from, and on
every path the call at one date is the recursion's own transfer - its required support where the
recursion moved the balance, the balance where it did not - on the day a deal under the set pays
too, under either reading of that day's payment.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import derivus
from derivus import spine, utils
from derivus.instruments import NettingCollateralSet, construct_instrument
from derivus.schema import declared_fields, validate_instrument
from derivus.spine import Collateral
from derivus.structures import market_of
from derivus_spine.projections import CSA

BASE, NEXT = '2024-06-28', '2024-06-29'
#: Units of the dollar - the book's base and reporting currency - per unit of each currency.
FX = {'USD': 1.0, 'ZAR': 0.0625, 'EUR': 1.25}
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures',
                        'autocall_job.json')


def listed(*rows):
    """A `CreditSupportList` in its wire form, `[rating, amount]` rows."""
    return {'.CreditSupportList': [list(row) for row in rows]}


#: A CSA in rand, which the dollar values at a sixteenth: the independent amount 1,000 USD, the
#: thresholds 125,000 and -100,000 USD, the minimum transfers 20,000 received and 30,000 posted.
TERMS = {'Object': 'NettingCollateralSet', 'Reference': 'CSA-1', 'Netted': 'True',
         'Collateralized': 'True', 'Agreement_Currency': 'ZAR', 'Balance_Currency': 'EUR',
         'Liquidation_Period': 0.0, 'Settlement_Period': 0.0,
         'Credit_Support_Amounts': {
             'Counterparty': 'CPTY', 'Independent_Amount': listed((1, 16_000.0)),
             'Received_Threshold': listed((1, 2_000_000.0), (2, 1.0)),
             'Posted_Threshold': listed((1, -1_600_000.0)),
             'Minimum_Received': listed((1, 320_000.0)),
             'Minimum_Posted': listed((1, 480_000.0))}}
#: The same CSA declaring dollars at half off posted and a quarter off received.
HAIRCUTS = dict(TERMS, Collateral_Assets={'Cash_Collateral': [
    {'Currency': 'USD', 'Haircut_Posted': {'.Percent': 50.0},
     'Haircut_Received': {'.Percent': 25.0}}]})


def agreed(terms, job=None):
    """The netting set `terms` declare as the bridge constructs it, under the market of `job`, or
    a `Valuation Configuration` stating nothing where none is named."""
    return Collateral.agreement(terms, market_of(job) if job else {'Valuation Configuration': {}})


def test_the_support_required_is_the_engine_s_own_at():
    """THE SUPPORT A CALL REQUIRES IS THE RECURSION'S `At`, one method of the set: the independent
    amount, plus the excess over the received threshold above it, plus the excess below the posted
    threshold below it - the three crossed from the agreement currency - and at either threshold
    itself nothing beyond the independent amount. A threshold stated alone calls its excess, every
    amount the terms leave out being zero.

    Killing mutation: the thresholds read in the agreement's currency uncrossed, which puts the
    received threshold at 2,000,000 dollars and calls nothing on a 300,000 exposure.
    """
    deal = agreed(TERMS)
    assert [deal.call(exposure, {}, FX)['required'] for exposure in (
        300_000.0, 125_000.0, 0.0, -100_000.0, -250_000.0)] == [
        176_000.0, 1_000.0, 1_000.0, 1_000.0, -149_000.0]
    bare = agreed(dict(TERMS, Credit_Support_Amounts={'Received_Threshold': listed((1, 5.0))}))
    assert bare.call(7.0, {}, {'ZAR': 1.0})['call'] == 2.0


def test_a_call_clears_its_minimum_strictly_on_the_side_it_falls():
    """THE MINIMUM TRANSFER IS STRICT, the recursion's own step: a shortfall exactly at the
    minimum received calls nothing and one a cent over it calls the whole of it; an excess exactly
    at the minimum posted posts nothing and one over it posts the whole of it, signed as the
    settlement moves it - received positive. The minimum reported is the one on the side the
    difference falls. Nothing is rounded: a netting set declares no rounding, so the call is the
    difference itself, to the last digit the arithmetic carries.

    Killing mutation: `<=` for the scan's transfer test, which calls 20,000 at exactly the minimum.
    """
    deal = agreed(TERMS)
    at, over = (deal.call(exposure, {}, FX) for exposure in (144_000.0, 144_000.5))
    assert (at['required'], at['balance'], at['call'], at['direction'], at['minimum_transfer']) \
        == (20_000.0, 0.0, 0.0, None, 20_000.0)
    assert (over['call'], over['direction']) == (20_000.5, 'call')
    held = {'EUR': 24_800.0}
    at, over = (deal.call(0.0, holding, FX) for holding in (
        held, {'EUR': 24_800.5}))
    assert (at['balance'], at['call'], at['direction'], at['minimum_transfer']) == (
        31_000.0, 0.0, None, 30_000.0)
    assert (over['call'], over['direction']) == (-30_000.625, 'post')

    declared = declared_fields(NettingCollateralSet).values()
    names = [field.name for field in declared] + [
        part.name for field in declared if field.type == 'Container' for part in field.parts or ()]
    assert not [name for name in names if 'round' in name.lower()],         'a rounding the terms declare is one the call must read'
    said = deal.call(144_000.123, {}, FX)
    assert said['call'] == said['required'] != round(said['call'], 2)


def test_what_the_bank_holds_counts_at_face_and_what_it_posted_one_less_its_haircut():
    """A CALL CUTS ONLY WHAT THE BANK POSTED, as the set's balance counts each side: what it holds
    is worth its crossed amount and what it posted its crossed amount less the `Haircut_Posted` of
    its cash row, so a posting is delivered at face over one less it; `Haircut_Received` is the
    closeout's credit on what is held, which no call reads. An asset the terms declare no haircut
    for is worth its crossed amount on either side, and a paper listing two currencies, stating no
    amounts as paper does, cuts each by its own row.

    Killing mutation: `Haircut_Posted` taken on what the bank holds too, which values 100,000
    dollars held at 50,000.
    """
    deal = agreed(HAIRCUTS)
    assert deal.valued({'USD': 100_000.0}, FX) == 100_000.0
    assert deal.valued({'USD': -100_000.0}, FX) == -50_000.0
    assert deal.valued({'EUR': 8.0, 'USD': 4.0}, FX) == 14.0
    assert deal.valued({'EUR': -8.0, 'USD': -4.0}, FX) == -12.0
    paper = agreed(dict(HAIRCUTS, Collateral_Assets={'Cash_Collateral': HAIRCUTS[
        'Collateral_Assets']['Cash_Collateral'] + [{'Currency': 'EUR', 'Haircut_Posted': {'.Percent': 75.0}}]}))
    assert paper.valued({'EUR': -8.0, 'USD': -4.0}, FX) == -4.5


def test_each_side_is_cut_by_its_own_haircut_and_the_call_is_the_engine_s_transfer():
    """HAIRCUTS PER DIRECTION, the recursion's balance and the call at one date alike. Dollars cut
    by half where posted and a quarter where held, the bank opening on 30,000 of them posted: a day
    on, on every one of 4,096 paths, the call moves the balance where the recursion moves it and to
    the support it requires, counted as the call counts it - what the bank holds at face and what
    it posted at one less `Haircut_Posted`, a posting being delivered at twice the support it
    meets. With nothing to close out but the day, the set's value is its gross less the
    collateral's credit, by hand: what the bank holds at three quarters, one less
    `Haircut_Received`, and what it posted in full, the bank's own asset. The paths hold every
    side - 871 moves to support held, 659 to support posted, 2,566 keeping the posting - and the
    posting kept sits between a receiving edge counted held and the same edge counted posted, the
    support between the thresholds being 1,000 dollars held against a 20,000 minimum.

    Killing mutations, each one haircut applied on both sides: `Haircut_Posted` counting support
    held too, which holds twice the support the call requires on the 871 paths moved to support
    held; `Haircut_Received` crediting what was posted too, which reads the 3,225 posted paths'
    value off by a quarter of their collateral; and an edge left in the unit of the support
    required, which transfers on 2,185 paths the call does not.
    """
    holding, deal = {'USD': -30_000.0}, agreed(HAIRCUTS)
    job = engine_job(HAIRCUTS)
    job['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']['Opening_Balance'] = \
        deal.valued(holding, FX) / FX['EUR']
    context = derivus.Context()
    context.load_json((json.dumps(job), 'haircuts'))
    calc, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
    result = out['Netting'].sub_structures[0].obj.Calc_res
    dates = sorted(calc.time_grid.mtm_dates)
    reported = list(np.array(dates)[calc.time_grid.report_index])
    opened, later = (reported.index(pd.Timestamp(day)) for day in (BASE, NEXT))
    held, value = (np.asarray(result[key][0][later]) for key in ('Collateral', 'Value'))
    gross = np.asarray(result['GrossMTM'][0][dates.index(pd.Timestamp(NEXT))])
    assert np.array_equal(np.asarray(result['Collateral'][0][opened]), np.full(gross.shape, -30_000.0))

    said = [deal.call(float(exposure), holding, FX) for exposure in gross]
    moved = held != -30_000.0
    assert np.array_equal(moved, [call['direction'] is not None for call in said]), \
        'the call moves where the recursion does not transfer, or the other way'
    assert np.array_equal(np.where(held < 0, held / 2, held)[moved],
                          np.array([call['required'] for call in said])[moved]), \
        'the engine holds other support than the call requires'
    assert np.array_equal(value, gross - np.where(held > 0, 0.75 * held, held)), \
        'the closeout credits the collateral at another haircut than its side'
    for side in (moved & (held > 0), moved & (held < 0), ~moved):
        assert side.sum() >= 200, 'the paths do not hold every side of the call'


def test_collateral_and_margin_are_two_balances_and_the_call_reads_the_first():
    """COLLATERAL AND MARGIN ARE KEPT APART: what is held under each agreement is its standing
    collateral and margin movements summed per asset, each kind on its own, every agreement in one
    pass, as of the value date asked - a movement dated after it and money of another kind held
    nowhere - and the call reads the collateral alone, so margin posted beside it moves no call.

    Killing mutation: margin summed into collateral, which posts the half million of margin back as
    collateral held in excess.
    """
    def moved(kind, subject, asset, amount, day):
        return {'kind': kind, 'subject': subject, 'asset': asset, 'amount': amount,
                'effective_time': day + 'T00:00:00.000000Z'}

    movements = [moved('collateral', 'CSA-1', 'EUR', 20_000.0, '2024-06-27'),
                 moved('collateral', 'CSA-1', 'EUR', 4_800.0, BASE),
                 moved('collateral', 'CSA-1', 'ZAR', 160_000.0, BASE),
                 moved('margin', 'CSA-1', 'EUR', 500_000.0, '2024-06-27'),
                 moved('collateral', 'CSA-1', 'EUR', 999.0, NEXT),
                 moved('collateral', 'CSA-2', 'EUR', 7.0, BASE),
                 moved('fee', 'CSA-1', 'EUR', 3.0, BASE)]
    balances = CSA.held(movements, BASE)
    assert balances == {'CSA-1': {'collateral': {'EUR': 24_800.0, 'ZAR': 160_000.0},
                                  'margin': {'EUR': 500_000.0}},
                        'CSA-2': {'collateral': {'EUR': 7.0}, 'margin': {}}}
    assert CSA.held(movements)['CSA-1']['collateral']['EUR'] == 25_799.0
    held = balances['CSA-1']
    said = agreed(TERMS).call(0.0, held['collateral'], FX)
    assert (said['balance'], said['call'], said['direction']) == (41_000.0, -40_000.0, 'post')


def test_a_mark_nobody_has_is_named_and_calls_nothing():
    """A CALL NOBODY CAN WORK OUT IS NAMED, NEVER READ AS ZERO. Where the P&L has no mark for a
    position under an agreement, the read answers that agreement's exposure and call null and
    names the mark under `unknown`, in the P&L's own words, beside the other agreements' calls
    worked out as ever; a spot the close lacks for an asset held is named the same way, and so is
    an agreement currency the terms leave out.

    Killing mutations: the P&L's unknowns dropped from the call, which works the arithmetic on a
    null and raises; a missing mark read as zero, which calls on the half of the exposure known; a
    currency the terms leave out sought as a spot, which raises.
    """
    close = {'day': BASE, 'rates': dict(FX), 'document': engine_job(TERMS), 'files': None}
    valued = {'rows': [
        {'instrument': 'I1', 'agreement': 'CSA-1', 'value_end': 300_000.0, 'quantity_end': 1.0,
         'paid_end': 0.0},
        {'instrument': 'I2', 'agreement': 'CSA-1', 'value_end': None, 'quantity_end': 1.0,
         'paid_end': 0.0},
        {'instrument': 'I3', 'agreement': 'CSA-2', 'value_end': 300_000.0, 'quantity_end': 1.0,
         'paid_end': 0.0}],
        'unknown': [{'instrument': 'I2', 'what': 'no mark at the end'}]}
    agreements = [{'agreement': name, 'entity': 'LEI-1', 'terms': dict(TERMS, Reference=name)}
                  for name in ('CSA-1', 'CSA-2', 'CSA-3')] + [{'agreement': 'CSA-4', 'entity':
                  'LEI-1', 'terms': dict(TERMS, Agreement_Currency='', Balance_Currency='')}]
    gold = [{'kind': 'collateral', 'subject': agreement, 'asset': 'XAU', 'amount': 1.0,
             'effective_time': BASE + 'T00:00:00.000000Z'} for agreement in ('CSA-3', 'CSA-4')]
    unknown, known, uncrossed, unstated = Collateral.calls(close, valued, agreements, gold, BASE)
    assert (unknown['exposure'], unknown['call'], unknown['direction'], unknown['unknown']) == (
        None, None, None, valued['unknown'])
    assert (known['exposure'], known['direction'], known['unknown']) == (
        300_000.0 / FX['ZAR'], 'call', []), 'in rand, the agreement currency'
    assert (uncrossed['call'], uncrossed['unknown']) == (None, [
        {'instrument': None, 'what': 'the close carries no spot for XAU'}])
    assert (unstated['call'], unstated['unknown']) == (None, [
        {'instrument': None, 'what': 'the close carries no spot for XAU'},
        {'instrument': None, 'what': 'the terms of CSA-4 state no Agreement_Currency'}])


def test_the_call_the_record_states_is_struck_in_minor_units_and_recording_it_leaves_nothing(
        recorded):
    """A CALL IS A PAYMENT INSTRUCTION, stated in the smallest unit its currency moves in. Three
    agreements with no threshold and no minimum, so every fraction of a unit would move: a dollar
    call on 1,208,326.6682260032, a dollar post on 98,765.4321 and a yen call on 1,000 dollars at
    0.0067 dollars a yen. The record states each struck in its currency's minor units - cents, and
    whole yen for a currency with none - within half a unit of the engine's transfer. A seat
    recording exactly what it was asked leaves nothing to call or post that day, the balance held
    being what it recorded to the unit.

    Killing mutations: the call unstruck, 1,208,326.6682260032 asked; struck after the side it
    moves on is decided, which leaves a post of nothing standing on the residue of 0.0018 dollars.
    """
    def bare(name, currency):
        return dict(TERMS, Reference=name, Agreement_Currency=currency, Balance_Currency=currency,
                    Credit_Support_Amounts={'Counterparty': 'LEI-1'})

    rates = dict(FX, JPY=0.0067)
    spine.declare_entity('LEI-1', 'Client One')
    for name, currency in (('CSA-CALL', 'USD'), ('CSA-POST', 'USD'), ('CSA-YEN', 'JPY')):
        spine.declare_agreement(name, 'LEI-1', 'ISDA 2002 with CSA', bare(name, currency))
    close = {'day': BASE, 'rates': rates, 'document': engine_job(TERMS), 'files': None}
    valued = {'rows': [{'instrument': name, 'agreement': name, 'value_end': value,
                        'quantity_end': 1.0, 'paid_end': 0.0} for name, value in (
        ('CSA-CALL', 1_208_326.6682260032), ('CSA-POST', -98_765.4321), ('CSA-YEN', 1_000.0))],
        'unknown': []}

    def calls():
        return {row['agreement']: row for row in Collateral.calls(
            close, valued, Collateral.collateralised(spine.agreements()), spine.cash(), BASE)}

    asked = calls()
    assert {name: (row['call'], row['direction']) for name, row in asked.items()} == {
        'CSA-CALL': (1_208_326.67, 'call'), 'CSA-POST': (-98_765.43, 'post'),
        'CSA-YEN': (149_254.0, 'call')}
    for name, places in (('CSA-CALL', 2), ('CSA-POST', 2), ('CSA-YEN', 0)):
        row = asked[name]
        engine = agreed(bare(name, row['currency'])).call(row['exposure'], {},
                                                          {row['currency']: 1.0})
        assert engine['required'] == row['required'] and engine['call'] != row['call'], name
        assert abs(row['call'] - engine['call']) <= 0.5 * 10 ** -places, name

    for name, row in asked.items():
        spine.transition(name, 'settled', amount=row['call'], asset=row['currency'],
                         kind='collateral', reference='COL-' + name,
                         effective_time=BASE + 'T00:00:00.000000Z')
    after = calls()
    assert {name: (row['call'], row['direction']) for name, row in after.items()} == dict.fromkeys(
        asked, (0.0, None)), 'a residue of a fraction of a unit was called'
    assert {name: row['balance'] for name, row in after.items()} == {
        name: row['call'] for name, row in asked.items()}


def test_a_difference_below_the_minimum_transfer_says_who_is_short_and_why_nothing_moves(
        recorded):
    """A CALL THAT MOVES NOTHING SAYS WHY. Under dollar terms with no threshold, a 50,000 minimum
    received and a 120,000 minimum posted: a call of 147,500.18 moves it all and leaves nothing
    short; once 118,000.14 of it is moved, the 29,500.04 the client is still short is below the
    minimum it falls on, so nothing is called and the call says so - what the terms ask, what is
    held, who is short by how much and which minimum - and an agreement asking the bank to post
    98,765.43 says the bank is short, below the minimum posted. No figure of the call moves.

    Killing mutations: the shortfall read before the call moves, which says a call that moves it
    all leaves the whole of it short; the side said as the bank receiving whatever the shortfall's
    sign, which tells a desk the bank posting is waiting on the client.
    """
    def terms(name):
        return dict(TERMS, Reference=name, Agreement_Currency='USD', Balance_Currency='USD',
                    Credit_Support_Amounts={'Counterparty': 'LEI-1',
                                            'Minimum_Received': listed((1, 50_000.0)),
                                            'Minimum_Posted': listed((1, 120_000.0))})

    spine.declare_entity('LEI-1', 'Client One')
    for name in ('CSA-SHORT', 'CSA-OWED'):
        spine.declare_agreement(name, 'LEI-1', 'ISDA 2002 with CSA', terms(name))
    close = {'day': BASE, 'rates': dict(FX), 'document': engine_job(TERMS), 'files': None}
    valued = {'rows': [{'instrument': name, 'agreement': name, 'value_end': value,
                        'quantity_end': 1.0, 'paid_end': 0.0} for name, value in (
        ('CSA-SHORT', 147_500.18), ('CSA-OWED', -98_765.43))], 'unknown': []}

    def calls():
        return {row['agreement']: (row['required'], row['balance'], row['call'],
                                   row['shortfall'], row['uncalled'])
                for row in Collateral.calls(close, valued, Collateral.collateralised(
                    spine.agreements()), spine.cash(), BASE)}

    owed = (-98_765.43, 0.0, 0.0, -98_765.43, (
        'the terms ask the bank to post 98,765.43 USD and it holds nothing, so the bank is '
        '98,765.43 USD short: below the 120,000 USD minimum transfer for collateral the bank '
        'posts, the bank posts nothing'))
    assert calls() == {'CSA-SHORT': (147_500.18, 0.0, 147_500.18, 0.0, None), 'CSA-OWED': owed}
    spine.transition('CSA-SHORT', 'settled', amount=118_000.14, asset='USD', kind='collateral',
                     reference='COL-PART', effective_time=BASE + 'T00:00:00.000000Z')
    assert calls() == {'CSA-SHORT': (147_500.18, 118_000.14, 0.0, 29_500.04, (
        'the terms ask the bank to hold 147,500.18 USD and it holds 118,000.14 USD, so the client '
        'is 29,500.04 USD short: below the 50,000 USD minimum transfer for collateral the bank '
        'receives, the bank calls nothing')), 'CSA-OWED': owed}


def test_a_call_says_in_a_word_what_moves_and_how_the_terms_reach_what_they_require(recorded):
    """A CALL SAYS WHICH WAY COLLATERAL GOES. Under dollar terms with 50,000 minimums: the bank
    holding 400,000 where a 100,000 threshold leaves 150,000 required returns 250,000; the bank
    having posted 300,000 where 100,000 is required of it is returned 200,000; and the bank holding
    200,000 against 153,485 required holds 46,515 more, below the minimum, so it returns nothing and
    says so. Each says how its terms reach the required from the exposure.

    Killing mutation: the word read off the call's sign alone, which says a return to the client is
    the bank posting and the bank's own collateral coming back is a call on the client.
    """
    def terms(name, threshold):
        support = {'Counterparty': 'LEI-1', 'Minimum_Received': listed((1, 50_000.0)),
                   'Minimum_Posted': listed((1, 50_000.0))}
        return dict(TERMS, Reference=name, Agreement_Currency='USD', Balance_Currency='USD',
                    Credit_Support_Amounts=dict(support, **(
                        {'Received_Threshold': listed((1, threshold))} if threshold else {})))

    spine.declare_entity('LEI-1', 'Client One')
    for name, threshold, held in (('CSA-RETURN', 100_000.0, 400_000.0),
                                  ('CSA-BACK', 0.0, -300_000.0), ('CSA-EXCESS', 0.0, 200_000.0)):
        spine.declare_agreement(name, 'LEI-1', 'ISDA 2002 with CSA', terms(name, threshold))
        spine.transition(name, 'settled', amount=held, asset='USD', kind='collateral',
                         reference='COL-' + name, effective_time=BASE + 'T00:00:00.000000Z')
    close = {'day': BASE, 'rates': dict(FX), 'document': engine_job(TERMS), 'files': None}
    valued = {'rows': [{'instrument': name, 'agreement': name, 'value_end': value,
                        'quantity_end': 1.0, 'paid_end': 0.0} for name, value in (
        ('CSA-RETURN', 250_000.0), ('CSA-BACK', -100_000.0), ('CSA-EXCESS', 153_485.0))],
        'unknown': []}
    whole = 'the exposure itself: the terms state no threshold and no independent amount'
    assert {row['agreement']: (row['required'], row['call'], row['moves'], row['uncalled'],
                               row['requires'])
            for row in Collateral.calls(close, valued, Collateral.collateralised(
                spine.agreements()), spine.cash(), BASE)} == {
        'CSA-RETURN': (150_000.0, -250_000.0, 'returns', None,
                       'the exposure beyond a threshold of 100,000 USD on collateral the bank '
                       'holds'),
        'CSA-BACK': (-100_000.0, 200_000.0, 'is returned', None, whole),
        'CSA-EXCESS': (153_485.0, 0.0, None, (
            'the terms ask the bank to hold 153,485 USD and it holds 200,000 USD, so the bank '
            'holds 46,515 USD more: below the 50,000 USD minimum transfer for collateral the bank '
            'posts, the bank returns nothing'), whole)}


def engine_job(terms):
    """A one-date collateralised credit Monte Carlo: 100,000 units of a year's equity forward
    struck near its forward, under the CSA `terms`, on the template's dollar market with the rand
    and the euro static beside it, the equity the one factor simulated - so the exposure a day
    out spans both thresholds and both minimums. The file's own balance is 5 euros."""
    with open(TEMPLATE) as handle:
        job = json.load(handle)
    market = job['Calc']['MergeMarketData']['ExplicitMarketData']
    flat = {'.Curve': {'meta': [], 'data': [[0.0, 0.02], [5.0, 0.02]]}}
    for currency in ('ZAR', 'EUR'):
        market['Price Factors']['FxRate.' + currency] = {
            'Domestic_Currency': None, 'Interest_Rate': currency, 'Spot': FX[currency]}
        market['Price Factors']['InterestRate.' + currency] = {
            'Currency': currency, 'Day_Count': 'ACT_365', 'Sub_Type': None, 'Curve': flat}
    market['Price Models'] = {'GBMAssetPriceModel.EQ': {'Vol': 0.3, 'Drift': 0.0}}
    market['Model Configuration'] = {'.ModelParams': {
        'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'}, 'modelfilters': {}}}
    forward = {'Object': 'EquityForwardDeal', 'Reference': 'FWD', 'Equity': 'EQ',
               'Currency': 'USD', 'Discount_Rate': 'USD', 'Payoff_Currency': 'USD',
               'Buy_Sell': 'Buy', 'Units': 100_000.0, 'Forward_Price': 103.0,
               'Maturity_Date': {'.Timestamp': '2025-06-27'}}
    job['Calc']['Deals'] = {'Reference': 'desk', 'Deals': {'Children': [{
        'Instrument': {'.Deal': dict(terms, Opening_Balance=5.0)},
        'Children': [{'Instrument': {'.Deal': forward}}]}]}}
    job['Calc']['Calculation'] = {
        'Object': 'CreditMonteCarlo', 'Base_Date': {'.Timestamp': BASE}, 'Currency': 'USD',
        'Time_grid': '0d 1d 12m', 'Batch_Size': 4096, 'Simulation_Batches': 1, 'Random_Seed': 1,
        'MCMC_Simulations': 1, 'Deflation_Interest_Rate': 'USD'}
    return job


def balance_of(job):
    return job['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']['Opening_Balance']


def test_the_record_s_balance_opens_the_engine_s_recursion_and_the_call_is_its_transfer(
        recorded):
    """ONE FORMULA, THE ENGINE'S. The record holds collateral under a declared agreement - euros,
    rand and dollars posted, a margin beside it and a movement dated the day after - and the
    compiled job writes the collateral held by its base date as the set's `Opening_Balance`, in
    its `Balance_Currency` at the job's own spots, the margin and the later movement left out; a
    credit Monte Carlo over that job opens its recursion on exactly that balance. A day on, on
    every one of 4,096 paths spanning both thresholds and both minimums, the call at one date on
    the recursion's own gross exposure moves the balance where the recursion moves it - to the
    support the call requires, exactly on these dyadic spots and to rounding at the
    minimum-transfer edge on others - and leaves it where the recursion leaves it. A base
    valuation, which runs no recursion, is compiled with no balance. An asset the job's spots
    cannot cross refuses by name wherever the book is valued - a plan, a read, a base
    valuation - while a diary, which values nothing, compiles past it; it needs no spot once
    returned in full, and with nothing held the job is the file.

    Killing mutations: the balance written in `Agreement_Currency`, where the engine multiplies by
    `Balance_Currency`'s spot; a movement after the base date written into the plan; margin
    summed into the balance; the thresholds uncrossed; the two minimums swapped; the early return
    kept where a balance exists; the balance written into a base valuation; an asset the spots
    cannot cross let through a read, or through a base valuation; a diary refused over it; an
    asset returned in full still wanting a spot.
    """
    job = engine_job(TERMS)
    assert spine.compiled_job(job) is job, 'nothing held, and the file is the plan'
    spine.declare_entity('LEI-1', 'Client One')
    spine.declare_agreement('CSA-1', 'LEI-1', 'ISDA 2002 with CSA', TERMS)
    holding = {'EUR': 20_000.0, 'ZAR': 160_000.0, 'USD': -8_000.0}
    for reference, (asset, amount, kind, day) in enumerate((
            ('EUR', 20_000.0, 'collateral', '2024-06-27'), ('ZAR', 160_000.0, 'collateral', BASE),
            ('USD', -8_000.0, 'collateral', BASE), ('EUR', 500_000.0, 'margin', BASE),
            ('EUR', 999.0, 'collateral', NEXT))):
        spine.transition('CSA-1', 'settled', amount=amount, asset=asset, kind=kind,
                         reference='MOVE-{}'.format(reference),
                         effective_time=day + 'T00:00:00.000000Z')

    compiled = spine.compiled_job(job)
    assert balance_of(compiled) == pytest.approx(21_600.0, rel=1e-15), \
        'the collateral held by the base date, in euros'
    context = derivus.Context()
    context.load_json((json.dumps(compiled), 'collateral'))
    calc, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
    netting = out['Netting'].sub_structures[0].obj.Calc_res
    dates = sorted(calc.time_grid.mtm_dates)
    reported = list(np.array(dates)[calc.time_grid.report_index])
    opened, later = (reported.index(pd.Timestamp(day)) for day in (BASE, NEXT))
    held = netting['Collateral'][0]
    gross = netting['GrossMTM'][0][dates.index(pd.Timestamp(NEXT))]
    assert held[opened] == pytest.approx(21_600.0 * FX['EUR'], rel=1e-14), \
        'the engine opens on the balance written'

    deal = agreed(TERMS, job)
    said = [deal.call(float(exposure), holding, FX) for exposure in gross]
    required = np.array([call['required'] for call in said])
    moved = held[later] != held[opened]
    assert np.array_equal(moved, [call['direction'] is not None for call in said]), \
        'the call moves where the recursion does not transfer, or the other way'
    assert np.array_equal(held[later][moved], (required[moved] / FX['EUR']) * FX['EUR']), \
        "the call's required support is not the recursion's"
    assert said[0]['balance'] == 27_000.0
    directions = [call['direction'] for call in said]
    regimes = np.where(gross > 125_000.0, 1, np.where(gross < -100_000.0, -1, 0))
    for count in ([directions.count(side) for side in ('call', 'post', None)]
                  + [int(np.sum(regimes == side)) for side in (1, 0, -1)]):
        assert count >= 200, 'the paths do not span both thresholds and both minimums'

    spine.transition('CSA-1', 'settled', amount=1.0, asset='XAU', kind='collateral',
                     reference='MOVE-XAU', effective_time=BASE + 'T00:00:00.000000Z')
    with pytest.raises(spine.SpineRefused, match='XAU as collateral under'):
        spine.compiled_job(job)
    for runs in (None, 'BaseValuation'):
        with pytest.raises(spine.SpineRefused, match='a market the book lacks; install the spot'):
            spine.compiled_job(job, strict=False, runs=runs)
    assert spine.compiled_job(job, strict=False, runs=False) is job, 'a diary reads no balance'
    spine.transition('CSA-1', 'settled', amount=-1.0, asset='XAU', kind='collateral',
                     reference='MOVE-XAU-BACK', effective_time=BASE + 'T00:00:00.000000Z')
    assert balance_of(spine.compiled_job(job)) == pytest.approx(21_600.0, rel=1e-15), \
        'returned in full, it needs no spot'
    assert spine.compiled_job(job, runs='BaseValuation') is job, 'a base valuation reads none'


def test_the_day_s_payment_is_read_as_the_set_s_own_recursion_reads_it():
    """THE DAY'S PAYMENT IS READ AS THE NETTING SET READS IT. A second forward under the set
    matures on the call date, so the gross exposure there carries what it pays that day, path by
    path. The call's exposure is the P&L's value - the gross less that payment - with the payment
    added back where the set holds it, `Exclude_Paid_Today` off as the engine defaults it, and
    standing where the set excludes it, as the set the bridge constructs under the job's market
    reads it: under either setting, on every one of 4,096 paths, the call moves the balance where
    the recursion moves it and to the support it requires, to rounding, while the other reading
    parts from the recursion on hundreds of paths.

    Killing mutations: the day's payment never added back, which parts from the engine's default;
    the payment added back under `Exclude_Paid_Today` too; the setting read inverted.
    """
    holding = {'EUR': 21_600.0}
    for excluded in (False, True):
        job = engine_job(TERMS)
        netting = job['Calc']['Deals']['Deals']['Children'][0]
        netting['Instrument']['.Deal']['Opening_Balance'] = holding['EUR']
        netting['Children'].append({'Instrument': {'.Deal': dict(
            netting['Children'][0]['Instrument']['.Deal'], Reference='FWD-NEXT',
            Forward_Price=100.0, Maturity_Date={'.Timestamp': NEXT})}})
        if excluded:
            job['Calc']['MergeMarketData']['ExplicitMarketData']['Valuation Configuration'] = {
                'NettingCollateralSet': {'Exclude_Paid_Today': True}}
        context = derivus.Context()
        context.load_json((json.dumps(job), 'paid today'))
        calc, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
        result = out['Netting'].sub_structures[0].obj.Calc_res
        dates = sorted(calc.time_grid.mtm_dates)
        reported = list(np.array(dates)[calc.time_grid.report_index])
        held = result['Collateral'][0]
        later = held[reported.index(pd.Timestamp(NEXT))]
        moved = later != held[reported.index(pd.Timestamp(BASE))]
        gross = result['GrossMTM'][0][dates.index(pd.Timestamp(NEXT))]
        paid = out['Results']['cashflows']['USD'].loc[pd.Timestamp(NEXT)].to_numpy()
        deal = agreed(TERMS, job)
        assert Collateral.paid_today(deal) is not excluded

        def calls(today):
            # each path a P&L row: four units, each worth the gross less the day's payment
            return [deal.call(Collateral.exposure('CSA-1', {'rows': [{
                'agreement': 'CSA-1', 'value_end': float(total - cash), 'quantity_end': 4.0,
                'paid_end': float(cash) / 4.0}]}, FX, 'USD', today), holding, FX)
                for total, cash in zip(gross, paid)]

        said, other = calls(Collateral.paid_today(deal)), calls(not Collateral.paid_today(deal))
        assert np.array_equal(moved, [call['direction'] is not None for call in said]), \
            'the call reads another exposure than the set recurses on'
        assert later[moved] == pytest.approx(
            np.array([call['required'] for call in said])[moved], rel=1e-12, abs=1e-6)
        assert np.sum(moved != [call['direction'] is not None for call in other]) >= 200, \
            "the day's payment moves no call here"


def test_a_base_valuation_values_a_set_whatever_it_calls_at():
    """A BASE VALUATION IS ONE DATE, and a collateralised set revalues on it as every deal does,
    whatever its `Collateral_Call_Frequency`: called weekly, the set marks bit for bit as called
    daily, at its forward's own value of 3,553.80, the uncollateralised net a single scenario
    reports.

    Killing mutation: the set's call days run to the last of its revaluation dates, which a one-date
    grid finalises none of - the weekly set skipped on `max() iterable argument is empty`, the book
    valuing nothing.
    """
    marks = []
    for frequency in ('1D', '1W'):
        job = engine_job(dict(TERMS, Collateral_Call_Frequency={'.DateOffset': frequency}))
        job['Calc']['Calculation'] = {'Object': 'BaseValuation', 'Base_Date': {'.Timestamp': BASE},
                                      'Currency': 'USD'}
        context = derivus.Context()
        context.load_json((json.dumps(job), 'called ' + frequency))
        frame = context.run_job()[1]['Results']['mtm']
        marks.append(dict(zip(frame['Reference'], frame['Value'])))
    assert marks[1] == marks[0] and marks[1]['CSA-1'] == marks[1]['FWD'] != 0.0, marks


def test_a_scenario_valuation_values_a_collateralised_set_as_a_base_valuation_does():
    """GIVEN MARKETS BOOK NO CASH. A `ScenarioValuation` of the collateralised set on its index a
    percent up and on the rand and the euro a percent up, priced in one pass of three scenarios,
    values the set and its forward on each market to the bit as a base valuation of that market
    does, the set at its forward's own value, the uncollateralised net: a balance reads the cash
    ledger a simulation keeps over its paths, and given markets on one date keep none.

    Killing mutation: the set collateralised wherever a pass holds more than one scenario - its
    balance read off a ledger the pass never kept, the set unvalued on every scenario.
    """
    job = engine_job(TERMS)
    stated = job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    markets = [{name: dict(stated[name], Spot=stated[name]['Spot'] * 1.01)}
               for name in ('EquityPrice.EQ', 'FxRate.ZAR', 'FxRate.EUR')]

    def valued(calculation, market=None):
        document = json.loads(json.dumps(job))
        document['Calc']['Calculation'] = dict(
            calculation, Base_Date={'.Timestamp': BASE}, Currency='USD')
        document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(
            market or {})
        context = derivus.Context()
        context.load_json((json.dumps(document), 'given'))
        return context.run_job()[1]['Results']['mtm'].set_index('Reference')

    frame = valued({'Object': 'ScenarioValuation', 'Scenarios': markets})
    for column, market in [('Value', {})] + list(enumerate(markets)):
        alone = valued({'Object': 'BaseValuation'}, market)
        for reference in ('CSA-1', 'FWD'):
            assert frame.loc[reference, column].hex() == alone.loc[reference, 'Value'].hex(), (
                column, reference)


def test_a_support_amount_stated_as_an_empty_list_is_one_left_out():
    """NO AMOUNT SPECIFIED IS ZERO, as Paragraph 12 of the 1994 ISDA Credit Support Annex defines
    the Threshold, the Minimum Transfer Amount and the Independent Amount: each table of
    `Credit_Support_Amounts` written as a `CreditSupportList` of no rows is the amount zero: the
    collateralised run marks and holds bit for bit as the set leaving that table out - and not as
    the set stating it, so the table is one the run reads.

    KILLING MUTATIONS: `DealFields.__getitem__` back to completing a null alone, the empty
    container read as a value failing the run on a `StopIteration` that says nothing; `__len__`
    removed from the utils containers, so an empty one is truthy.
    """
    def held(support):
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(dict(
            TERMS, Credit_Support_Amounts=support))), 'support amounts'))
        _, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
        result = out['Netting'].sub_structures[0].obj.Calc_res
        return [np.asarray(result[key][0]) for key in ('Value', 'Collateral')]

    stated = held(TERMS['Credit_Support_Amounts'])
    for dial in ('Independent_Amount', 'Received_Threshold', 'Posted_Threshold', 'Minimum_Received',
                 'Minimum_Posted'):
        empty = dict(TERMS['Credit_Support_Amounts'], **{dial: listed()})
        runs = held(empty), held({key: value for key, value in empty.items() if key != dial})
        assert all(np.array_equal(blank, omitted) for blank, omitted in zip(*runs)), dial
        assert not all(np.array_equal(blank, said) for blank, said in zip(runs[0], stated)), dial


def test_a_set_omitting_its_support_amounts_and_assets_holds_a_zero_csa():
    """What omitting the two containers means: no threshold, no minimum transfer and no
    independent amount, each one row at rating 1 of nothing, and no collateral asset - so a
    collateralised set stating neither marks and holds bit for bit as the set stating those zeros
    and four empty asset tables, where it once failed the run on the support it could not read,
    and as the set stating each table as its declared blank `'null'`.
    An amount the stated block leaves out is that zero too, so a block stating the independent
    amount and the thresholds alone marks and holds bit for bit the same. No asset is cash in the
    balance currency cut by nothing, so a sole cash row stating only that currency, neither
    haircut, marks and holds bit for bit the same.

    KILLING MUTATIONS: the support amounts' completion back to empty lists, whose `.value()` fails
    the set; a container's completion handed over as its children's wire defaults, the tables as
    the four characters `'null'` read as assets; a table stated `'null'` walked for the factors
    its rows name, which fails the load on a character; a support amount's convention marker removed,
    which fails the block stating the others on a KeyError for the one it omits; a haircut read
    off the row by name with no convention, which fails the set's compile on the row stating
    none."""
    zeros = {dial: listed((1, 0.0)) for dial in (
        'Independent_Amount', 'Received_Threshold', 'Posted_Threshold', 'Minimum_Received',
        'Minimum_Posted')}
    omitted = {key: value for key, value in TERMS.items() if key != 'Credit_Support_Amounts'}
    some = {dial: zeros[dial] for dial in ('Independent_Amount', 'Received_Threshold',
                                           'Posted_Threshold')}
    runs = []
    tables = ('Cash_Collateral', 'Bond_Collateral', 'Equity_Collateral', 'Commodity_Collateral')
    for terms in (omitted, dict(omitted, Credit_Support_Amounts=zeros, Collateral_Assets={
            table: [] for table in tables}),
                  dict(omitted, Collateral_Assets=dict.fromkeys(tables, 'null')),
                  dict(omitted, Credit_Support_Amounts=some),
                  dict(omitted, Collateral_Assets={'Cash_Collateral': [{'Currency': 'EUR'}]})):
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(terms)), 'zero csa'))
        _, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
        result = out['Netting'].sub_structures[0].obj.Calc_res
        runs.append([np.asarray(result[key][0]) for key in ('Value', 'Collateral')])
    assert all(np.array_equal(a, b) for run_ in runs[1:] for a, b in zip(runs[0], run_))
    assert np.unique(runs[0][1]).size > 1, 'the balance never moves, so the CSA reads nothing'


def test_a_term_stated_null_is_one_left_out():
    """A NULL IS A FIELD NOT SET, as a legacy file states one: a collateralised set stating both
    minimum transfers and its collateral assets null marks and holds bit for bit as the set leaving
    them out, where a null `Minimum_Posted` once failed the set on `'NoneType' object has no
    attribute 'value'` with validation clean.

    Killing mutation: a convention stated null read as stated, which fails the set's call on the
    null minimum.
    """
    support = {key: value for key, value in TERMS['Credit_Support_Amounts'].items()
               if not key.startswith('Minimum_')}
    runs = []
    for terms in (dict(TERMS, Credit_Support_Amounts=support),
                  dict(TERMS, Collateral_Assets=None, Credit_Support_Amounts=dict(
                      support, Minimum_Posted=None, Minimum_Received=None))):
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(terms)), 'null'))
        _, out = derivus.run_cmc(context.current_cfg, prec=torch.float64)
        result = out['Netting'].sub_structures[0].obj.Calc_res
        runs.append([np.asarray(result[key][0]) for key in ('Value', 'Collateral')])
    assert all(np.array_equal(left, null) for left, null in zip(*runs))
    assert np.unique(runs[0][1]).size > 1, 'the balance never moves, so the CSA reads nothing'


def test_a_set_its_call_cannot_value_is_named_with_its_error_s_own_words():
    """A SET THE RUN COULD NOT VALUE IS NAMED WITH ITS ERROR, as every other structure is: a cash
    row asking for ColVA with no funding curve, which `validate` names before a run, fails the
    set's call, and the run names the set and the error in its own words, never the Python tuple
    of its arguments.

    Killing mutation: the error's arguments handed on in place of the error, which names the set
    `("'NoneType' object is not iterable",)`.
    """
    assets = {'Cash_Collateral': [{'Currency': 'USD', 'Collateral_Rate': 'USD'}]}
    context = derivus.Context()
    context.load_json((json.dumps(engine_job(dict(TERMS, Collateral_Assets=assets))), 'colva'))
    assert context.validate()['deals'] == {'CSA-1': [
        'Collateral_Assets.Cash_Collateral[0]: Collateral_Rate is set, so Funding_Rate is required']}
    with pytest.raises(utils.UnpriceableSchedule) as refused:
        derivus.run_cmc(context.current_cfg, prec=torch.float64)
    assert str(refused.value).endswith("CSA-1 - 'NoneType' object is not iterable"), refused.value


def test_a_set_states_whether_it_is_collateralised_and_a_collateralised_one_its_balance_currency():
    """THE ENGINE READS BOTH AS STATED. `Collateralized` is required of every set and
    `Balance_Currency` of a collateralised one, the agreement's currency no fallback: a set stating
    no `Collateralized` and a collateralised one stating no balance currency are each named before
    a run, and the second's run refuses it in that sentence; an uncollateralised set stating no
    balance currency prices.

    Killing mutations: `Collateralized` declared with a default, which names nothing on the set
    stating none; the balance currency left out of what a collateralised set requires, which names
    nothing before the run; the requirement asked of every set, which refuses the uncollateralised
    one.
    """
    def loaded(terms):
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(terms)), 'stated'))
        return context

    unstated, bare = ({key: value for key, value in TERMS.items() if key != field}
                      for field in ('Collateralized', 'Balance_Currency'))
    said = 'Collateralized is True, so Balance_Currency is required'
    assert loaded(unstated).validate()['deals'] == {'CSA-1': ['Collateralized is required']}
    refused = loaded(bare)
    assert refused.validate()['deals'] == {'CSA-1': [said]}
    with pytest.raises(utils.UnpriceableSchedule) as run:
        derivus.run_cmc(refused.current_cfg, prec=torch.float64)
    assert str(run.value).endswith('CSA-1 - CSA-1: ' + said), run.value
    plain = loaded(dict(bare, Collateralized='False'))
    assert plain.validate()['deals'] == {}
    out = derivus.run_cmc(plain.current_cfg, prec=torch.float64)[1]
    assert np.isfinite(out['Netting'].sub_structures[0].obj.Calc_res['Value'][0]).all()


def test_a_set_stating_collateralized_as_a_boolean_is_refused_saying_what_it_takes():
    """`Collateralized` is a menu of two texts, and a set stating the JSON boolean `false` states
    a value - neither left out nor blank - which its declaration refuses by name, saying what the
    field takes, as the booking verdict and `validate` read it; the text `'False'` is one of them,
    so the same set validates and its run prices.

    Killing mutation: `value_message` skipping every falsy value again, under which `false` passes
    unjudged and the engine reads it as not `'True'`.
    """
    def loaded(terms):
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(terms)), 'stated'))
        return context

    said = 'Collateralized is False, not one of True, False'
    boolean = dict(TERMS, Collateralized=False)
    assert loaded(boolean).validate()['deals'] == {'CSA-1': [said]}
    assert said in validate_instrument(construct_instrument(dict(boolean), {}))
    text = loaded(dict(TERMS, Collateralized='False'))
    assert text.validate()['deals'] == {}
    out = derivus.run_cmc(text.current_cfg, prec=torch.float64)[1]
    assert np.isfinite(out['Netting'].sub_structures[0].obj.Calc_res['Value'][0]).all()


def test_a_sole_cash_asset_stating_no_amount_is_one_unit_of_it(caplog):
    """`Amount` weighs an asset in the collateral the balance is counted in, and with one asset the
    weight cancels - the balance is held in units of it - so a sole cash row stating none, as the
    paper of an agreement states none, is one unit: the collateralised run marks and holds bit for
    bit as at 1 and at 4 (a power of two, so the cancellation is exact in floating point too), where
    the row stating none was skipped and the set's frame failed. Beside a second asset - cash, a
    bond or an equity - the weights are the agreement's to state, and a row stating none is refused
    by name.

    KILLING MUTATIONS: the amount read as stated, a row without one failing the set's compile; a
    row among several read as a unit; a row beside a bond or an equity read as a unit.
    """
    def run(assets):
        job = engine_job(dict(TERMS, Collateral_Assets=assets))
        context = derivus.Context()
        context.load_json((json.dumps(job), 'cash amount'))
        return derivus.run_cmc(context.current_cfg, prec=torch.float64)[1]

    cash = {'Currency': 'USD', 'Haircut_Posted': {'.Percent': 50.0}}
    runs = []
    for amount in (None, 1.0, 4.0):
        out = run({'Cash_Collateral': [dict(cash, **({} if amount is None else {'Amount': amount}))]})
        assert 'Structs Skipped' not in out['Stats'], out['Stats']
        result = out['Netting'].sub_structures[0].obj.Calc_res
        runs.append([np.asarray(result[key][0]) for key in ('Value', 'Collateral')])
    assert all(np.array_equal(a, b) for run_ in runs[1:] for a, b in zip(runs[0], run_))
    bond = {'Currency': 'USD', 'Haircut_Posted': {'.Percent': 10.0}, 'Principal': 1.0,
            'Coupon_Rate': {'.Percent': 4.0}, 'Discount_Rate': 'USD',
            'Maturity': {'.DateOffset': '2Y'}, 'Coupon_Interval': {'.DateOffset': '6M'}}
    equity = {'Equity': 'EQ', 'Units': 1.0, 'Haircut_Posted': {'.Percent': 20.0}}
    for assets in ({'Cash_Collateral': [dict(cash, Amount=1.0), dict(cash, Currency='EUR')]},
                   {'Cash_Collateral': [cash], 'Bond_Collateral': [bond]},
                   {'Cash_Collateral': [cash], 'Equity_Collateral': [equity]}):
        caplog.clear()
        with pytest.raises(utils.UnpriceableSchedule, match='Nothing in the book was valued'):
            run(assets)
        assert 'CSA-1: a Cash_Collateral row states no Amount, its weight among several' in caplog.text


def test_a_collateral_asset_weighing_nothing_or_less_is_refused_by_name():
    """AN ASSET WEIGHS IN THE COLLATERAL BY A POSITIVE AMOUNT. A sole cash row stating an `Amount`
    of zero makes the unit of collateral the balance is counted in worth nothing, and one stating
    less makes it worth less than nothing: `validate` names the row before a run, and the run
    refuses the set in the same sentence, which its refusal carries, where a zero weight once ended
    the run on "its value holds NaN" with validation clean. An equity's `Units` of zero is named
    the same way.

    Killing mutations: a weight of zero let through, which leaves validation clean; the run's
    refusal dropped, which leaves the sentence out of the run's refusal; the compile's refusal
    left unstamped, which ends the run's refusal on 'nothing to report: ' with no reason.
    """
    def judged(assets):
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(dict(TERMS, Collateral_Assets=assets))), 'weight'))
        return context, context.validate()['deals']

    for amount in (0.0, -4.0):
        said = ('Collateral_Assets.Cash_Collateral[0].Amount is {!r}: the weight of an asset in '
                'the collateral is positive'.format(amount))
        context, deals = judged({'Cash_Collateral': [{'Currency': 'USD', 'Amount': amount}]})
        assert deals == {'CSA-1': [said]}, deals
        with pytest.raises(utils.UnpriceableSchedule, match='Nothing in the book was valued') as run:
            derivus.run_cmc(context.current_cfg, prec=torch.float64)
        assert str(run.value).endswith('CSA-1 - CSA-1: ' + said), run.value
    assert judged({'Equity_Collateral': [{'Equity': 'EQ', 'Units': 0.0}]})[1] == {'CSA-1': [
        'Collateral_Assets.Equity_Collateral[0].Units is 0.0: the weight of an asset in the '
        'collateral is positive']}


def test_a_collateralised_set_with_a_row_of_cells_refuses_its_run_by_name():
    """A COLLATERAL ROW IS STATED BY ITS COLUMNS' NAMES: a collateralised set whose cash is a list
    of cells is named by `validate` before a run and refuses the run in the same sentence, which
    its refusal carries.

    Killing mutation: the row of cells left unnamed, which leaves validation clean and ends the
    run on the `'Currency'` a row stating nothing lacks.
    """
    said = ("Collateral_Assets.Cash_Collateral[0] is a list of cells: a collateral row is stated "
            "by its columns' names")
    context = derivus.Context()
    context.load_json((json.dumps(engine_job(dict(TERMS, Collateral_Assets={
        'Cash_Collateral': [['USD', None, {'.Percent': 50.0}]]}))), 'cells'))
    assert context.validate()['deals'] == {'CSA-1': [said]}
    with pytest.raises(utils.UnpriceableSchedule, match='Nothing in the book was valued') as run:
        derivus.run_cmc(context.current_cfg, prec=torch.float64)
    assert str(run.value).endswith('CSA-1 - CSA-1: ' + said), run.value


def test_a_threshold_on_the_other_side_of_zero_is_refused_by_name():
    """A THRESHOLD IS A LEVEL OF THE SET'S VALUE: the bank receives above the received threshold
    and posts below the posted one, so the first is zero or positive and the second zero or
    negative. A posted threshold of +1,600,000 rand, the bank posting while it is owed, is named by
    `validate` before a run and refuses the run in the same sentence, which its refusal carries,
    and so is a received threshold of -1 at any rating it lists; the CSA's own -1,600,000 and
    +2,000,000 run (every engine gate above).

    Killing mutations: the posted threshold's sign left unread, which leaves validation clean and
    runs the set posting collateral while it is owed; the compile's refusal left unstamped, which
    ends the run's refusal on 'nothing to report: ' with no reason.
    """
    support = TERMS['Credit_Support_Amounts']
    for key, stated, said in (
            ('Posted_Threshold', listed((1, 1_600_000.0)),
             "Credit_Support_Amounts.Posted_Threshold is 1600000.0: it is the level of the set's "
             'value below which the bank posts, so zero or negative'),
            ('Received_Threshold', listed((1, 2_000_000.0), (2, -1.0)),
             "Credit_Support_Amounts.Received_Threshold is -1.0: it is the level of the set's "
             'value above which the bank receives, so zero or positive')):
        terms = dict(TERMS, Credit_Support_Amounts=dict(support, **{key: stated}))
        context = derivus.Context()
        context.load_json((json.dumps(engine_job(terms)), 'threshold'))
        assert context.validate()['deals'] == {'CSA-1': [said]}, key
        with pytest.raises(utils.UnpriceableSchedule, match='Nothing in the book was valued') as run:
            derivus.run_cmc(context.current_cfg, prec=torch.float64)
        assert str(run.value).endswith('CSA-1 - CSA-1: ' + said), run.value
