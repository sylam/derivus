"""The desk's P&L, on a real home through the service: two closes marked, the trades, payments,
fees and a partial unwind between them, and the P&L read back per position, per portfolio and
live - held to independent valuations and to its own identity, nothing monkeypatched.
"""
import asyncio
import json
import math
import os
import shutil
import sys
import threading

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from derivus import schema, service, spine, utils
from derivus.config import as_json
from derivus_mcp import server as binding
from derivus_spine import SpineLog, oracle, policy, verbs
from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

import rates_world
from test_spine_engine import (
    ACTOR, CLIENT, CLIENT_SET, EQUITY, FACTORS, INDEX, JSON, WORKER_SECONDS, agreed, drained, dump,
    head, holding, job, netting_set, observe, surviving)

START, END, THIRD, FOURTH, FIFTH, SIXTH = (pd.Timestamp(day) for day in (
    '2024-06-28', '2024-07-01', '2024-07-02', '2024-07-03', '2024-07-04', '2024-07-05'))
#: The book, named with the '@' a marks job stamps the position it read the book at with.
BOOK = 'spine@desk'


def cashflow(reference, amount, paid):
    return {'Object': 'FixedCashflowDeal', 'Reference': reference, 'Currency': 'ZAR',
            'Discount_Rate': 'ZAR', 'Calendars': None, 'Amount': amount, 'Payment_Date': paid}


LONG = cashflow('CF-A', 1_000_000.0, START + pd.DateOffset(years=2))
EXPIRING = cashflow('CF-P', 100_000.0, pd.Timestamp('2024-06-30'))
NEW = cashflow('CF-B', 500_000.0, START + pd.DateOffset(years=1))
UNPRICED = cashflow('CF-C', 250_000.0, START + pd.DateOffset(years=1))
SPLIT = cashflow('CF-D', 50_000.0, START + pd.DateOffset(years=1))

#: A digital on the equity expiring inside the first window and settling at T+2, inside the second.
BINARY = {'Object': 'EquityBarrierBinaryOption', 'Reference': 'EQ-BIN', 'Currency': 'USD',
          'Discount_Rate': 'USD', 'Equity': 'EQ', 'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy',
          'Option_Type': 'Call', 'Strike_Price': 100.0, 'Cash_Payoff': 10_000.0,
          'Barrier_Type': 'Up_And_Out', 'Barrier_Price': 1_000.0,
          'Expiry_Date': pd.Timestamp('2024-06-30'), 'Settlement_Date': pd.Timestamp('2024-07-02')}
#: The same digital out of the money at the print, so its settlement moves nothing.
WORTHLESS = dict(BINARY, Reference='EQ-OTM', Strike_Price=110.0)


def document(base=START, spot=18.5, deals=()):
    """`BOOK` as a document: one client netting set, the fixture's market at `spot`, both of the
    book's dates on `base`."""
    factors = dict(FACTORS, **EQUITY, **{'FxRate.ZAR': dict(FACTORS['FxRate.ZAR'], Spot=spot)})
    body = json.loads(dump(job(deals=deals, factors=factors, Base_Date=base)))
    body['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters']['Base_Date'] = \
        json.loads(dump({'day': base}))['day']
    body['Calc']['Deals']['Reference'] = BOOK
    return body


def unit(deal, base, spot):
    """ONE UNIT of `deal` valued alone on the book's market at `base` and `spot` - the oracle a
    mark is held to."""
    _, out = service.load(document(base, spot, (deal,))).run_job()
    table = as_json(out['Results']['mtm'])['.DataFrame']
    column = {name: position for position, name in enumerate(table['columns'])}
    return next(float(row[column['Value']]) for row in table['data']
                if row[column['Reference']] == deal['Reference'])


@pytest.fixture
def desk(tmp_path):
    body = document()
    body['Calc']['Deals']['Deals']['Children'] = [netting_set(CLIENT_SET, 'CPTY_A')]
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(body, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    yield path
    service.BOOK = None


def booked(deal, quantity, reference, portfolio, price=None, currency=None, parent=CLIENT_SET,
           **stated):
    body = dict({'action': 'add', 'deal': deal, 'parent_reference': parent, 'quantity': quantity,
                 'execution_reference': reference, 'portfolio': portfolio}, **stated)
    for field, value in (('price', price), ('price_currency', currency)):
        if value is not None:
            body[field] = value
    answer = CLIENT.post('/book/deals', content=dump(body), headers=JSON).json()
    assert answer['written'] is True, answer
    return answer


def settle(body):
    answer = CLIENT.post('/book/transition', content=dump(dict(
        body, status='settled', actor=ACTOR)), headers=JSON)
    assert answer.status_code == 200, answer.text


def fills(home):
    """Every fill body the record holds, read off the platter."""
    log = SpineLog(home)
    try:
        return [log.open_body(frame) for frame in log.frames() if frame['event_type'] == 'fill']
    finally:
        log.close()


def rolled(path, base, spot):
    """The book moved to `base` with the rand at `spot` - both dates and the one value, as a desk's
    morning roll and tick leave them."""
    body = json.loads(path.read_text())
    stamp = json.loads(dump({'day': base}))['day']
    body['Calc']['Calculation']['Base_Date'] = stamp
    market = body['Calc']['MergeMarketData']['ExplicitMarketData']
    market['System Parameters']['Base_Date'] = stamp
    market['Price Factors']['FxRate.ZAR']['Spot'] = spot
    path.write_text(json.dumps(body, indent=2), newline='\n')


def marked():
    answer = CLIENT.post('/book/marks', content=dump({'actor': ACTOR}), headers=JSON)
    assert answer.status_code == 200, answer.text
    assert drained(answer.json())['status'] == 'done'
    return answer.json()


def designated(home, fixings=True, indices=(INDEX,), processes=('pnl',), market='official'):
    """The desk's workflow on the record: the close each of `processes` reads, and the fixings'
    source."""
    log = SpineLog(home)
    try:
        policy.declare(log, ACTOR, policy.TIERS_POLICY,
                       {'tiers': [{'name': 'desk', 'four_eyes': True}],
                        'designations': dict.fromkeys(processes, market)})
        if fixings:
            policy.declare(log, ACTOR, policy.FIXINGS_POLICY,
                           {'sources': {index: ['EXCHANGE'] for index in indices}})
    finally:
        log.close()


def closed(date=None):
    answer = CLIENT.post('/book/close', content=dump(dict(
        {'actor': ACTOR}, **({} if date is None else {'date': date}))), headers=JSON)
    assert answer.status_code == 200, answer.text


def closed_and_marked():
    closed()
    return marked()


def with_set(path, reference, counterparty):
    """The book with a second client's netting set, as the file holds one."""
    body = json.loads(path.read_text())
    body['Calc']['Deals']['Deals']['Children'].append(netting_set(reference, counterparty))
    path.write_text(json.dumps(body, indent=2), newline='\n')


def due(reference, day, leg=None):
    """The diary row of `reference` falling due on `day` - the key a settlement names."""
    return next(row for row in CLIENT.get('/book/diary').json()['rows']
                if row['kind'] == 'payment' and row['instrument'] == instrument_of(reference)
                and row['due_date'] == day and (leg is None or row['leg'] == leg))


def instrument_of(reference):
    """The address the record books `reference` under - its terms in the book file, hashed as the
    service hashes them, which a position that has rolled off still has."""
    document = service.BOOK.read()[0]
    (address,) = {address for path, address in service.booked_instruments(document).items()
                  if schema.deal_at(document, path)['Instrument']['.Deal'].get('Reference')
                  == reference}
    return address


def held():
    return {row['reference']: row for row in CLIENT.get('/book/positions').json()['positions']}


#: The figures a longer window is the sum of its days in. `existing` and `trading` are not among
#: them: a trade is new against the end of the window it was done in, which a month's end is not.
ADDITIVE = ('premiums', 'payments', 'fees', 'pnl', 'realised', 'unrealised')


def between(start, end=None, **scope):
    answer = CLIENT.get('/book/pnl', params=dict(
        {'start': start}, **({} if end is None else {'end': end}), **scope))
    assert answer.status_code == 200, answer.text
    return answer.json()


def keyed(answer):
    return {(row['instrument'], row['portfolio']): row for row in answer['rows']}


def summed(whole, days, *keys):
    """A longer window's figures against the sum of its days', for the positions named."""
    for key in keys:
        for figure in ADDITIVE:
            assert keyed(whole)[key][figure] == pytest.approx(
                sum(keyed(day)[key][figure] for day in days if key in keyed(day)),
                rel=1e-12, abs=1e-6), (key, figure)


def test_the_book_makes_its_marks_move_plus_its_cash_and_a_month_is_its_days(recorded, desk):
    """THE P&L IS THE MARKS' MOVE PLUS THE CASH, per position, and a longer window is the sum of
    its days. Over three marked closes the book holds a two-year cashflow and a short one paying
    inside the first window, buys a new cashflow for a premium agreed in rand and pays a fee on it,
    unwinds half the long one, pays a rand fee on that, and buys the new cashflow again in another
    portfolio: every unit mark equals the instrument valued ALONE on its close's market; every row
    is its values' move plus its premiums, payments and fees; a premium in rand is crossed at the
    booking's own board and filed with its currency and rate; a payment and a fee are reported at
    the official close standing on their own day; the partial unwind realises against the average
    cost; the expiring cashflow closes at its settlement value in the window its last day falls in,
    its basis released to realised, and stands no more after it; a digital expiring in the first
    window and settling at T+2 in the second is still held between the two and rolls off on its
    settlement day, its payoff counted in the window it settles in, and its twin out of the money
    settles with nothing moved; a fee filed late, dated inside the first window, lands in the second
    and leaves the first as struck, placed by who held the instrument on its own day - a portfolio
    unwound since included - and a restated one counts its correction where it was filed; the two
    portfolios sum to the book; the two days sum to the window over both in every figure but the
    new-deal split; the explain of a day on which only the rand moved leaves, beyond its carry and
    the rand's move off the start's own sensitivity, exactly the carry's own move with the rand;
    live, a move of the rand is the held quantity times the move of its unit, and read before any
    close is marked the window opens since the book began, its premiums every fill's; and a fill
    booked with no price, and a settlement against a payment nothing announces, are NAMED rather
    than read as zero.

    Killing mutations: the premium's sign; the rand premium taken at face value; the payment at
    the end's close rather than its own day's; the expiry's basis never released; an expired
    position still standing after its window; a fee shared by the window's trading rather than its
    own day's, which breaks the month; a payoff settling after its window dropped with the position,
    which breaks it again; an expired position read back until it settles, dropped at once, or kept
    past its settlement day; cash placed by its value date rather than its filing; a restatement
    ignored; a late fee shared by the window's holdings, or by its trading, rather than its own
    day's; a position holding nothing dropped with its share; a bare settlement left unknown; an
    unplaceable settlement dropped; an explained move read backwards, the carry never rolled, and
    the sensitivities taken at the end rather than the start.
    """
    refused = CLIENT.post('/book/marks', content=dump({'actor': ACTOR}), headers=JSON)
    assert refused.status_code == 422 and "designates no market for 'pnl'" in refused.text

    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.TIERS_POLICY,
                       {'tiers': [{'name': 'desk', 'four_eyes': True}],
                        'designations': {'pnl': 'official'}})
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {INDEX: ['EXCHANGE']}})
    finally:
        log.close()

    price_long, price_short, price_new_zar, price_unwind, price_binary, price_split = (
        17_800_000.0, 3_690_000.0, 500_000.0, 9_050_000.0, 5_000.0, 2_500.0)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', price_long)
    booked(EXPIRING, 2.0, 'EXEC-P', BOOK + '/FX', price_short)
    booked(BINARY, 1.0, 'EXEC-Q', BOOK + '/FX', price_binary)
    booked(WORTHLESS, 1.0, 'EXEC-O', BOOK + '/FX', 1_000.0)
    booked(SPLIT, 1.0, 'EXEC-D', BOOK + '/Rates', price_split)
    booked(SPLIT, 1.0, 'EXEC-D2', BOOK + '/FX', price_split)
    assert {row['reference']: (row['expired'], row['settles']) for row in held().values()} == {
        reference: (None, None) for reference in ('CF-A', 'CF-P', 'EQ-BIN', 'EQ-OTM', 'CF-D')}
    assert CLIENT.post('/book/close', content=dump({'actor': ACTOR}),
                       headers=JSON).status_code == 200
    unmarked = CLIENT.get('/book/pnl')
    assert unmarked.status_code == 200, unmarked.text
    assert unmarked.json()['start'] == {'lsn': 0, 'beginning': True} and unmarked.json()['end'][
        'live'] is True, 'read to now with nothing marked, the window opens since the book began'
    assert unmarked.json()['total']['premiums'] == pytest.approx(-(
        price_long + 2 * price_short + price_binary + 1_000.0 + 2 * price_split), rel=1e-15)
    first = marked()
    assert first['instruments'] == 5 and first['market'] == 'official'

    rolled(desk, END, 18.0)
    before = desk.read_bytes()
    stranger = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': NEW, 'parent_reference': CLIENT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-EUR', 'portfolio': BOOK + '/FX', 'price': 1.0,
        'price_currency': 'EUR'}), headers=JSON)
    assert stranger.status_code == 422 and 'FxRate.EUR' in stranger.text
    assert desk.read_bytes() == before, 'a refused consideration moved the file'
    booked(NEW, 1.0, 'EXEC-B', BOOK + '/FX', price_new_zar, 'ZAR')
    booked(LONG, -0.5, 'EXEC-A2', BOOK + '/Rates', price_unwind)
    booked(SPLIT, -1.0, 'EXEC-D3', BOOK + '/FX', price_split)
    settle({'subject': instrument_of('CF-B'), 'amount': -250.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-1', 'value_date': '2024-07-01'})
    paid = next(row for row in CLIENT.get('/book/diary').json()['rows']
                if row['kind'] == 'payment' and row['due_date'] == '2024-06-30')
    settle({'subject': paid['key'], 'amount': 200_000.0, 'asset': 'ZAR', 'kind': 'payment',
            'reference': 'PAY-1', 'value_date': '2024-06-30'})
    observe(recorded, 104.0, index=INDEX, date=pd.Timestamp('2024-06-30'))
    closed = CLIENT.post('/book/close', content=dump({'actor': ACTOR}), headers=JSON)
    assert closed.status_code == 200, closed.text
    marked()
    book = held()
    assert 'CF-P' not in book, 'expired and paid on its day, it has rolled off'
    assert (book['EQ-BIN']['expired'], book['EQ-BIN']['settles']) == (
        '2024-06-30', '2024-07-02'), 'expired, it is held until the day it settles'
    assert (book['CF-A']['expired'], book['CF-A']['settles']) == (None, None)

    pnl = between('2024-06-28', '2024-07-01')
    assert pnl['complete'] is True and pnl['unknown'] == [] and pnl['currency'] == 'USD'
    assert pnl['realised_method'] == 'average cost'
    rows = keyed(pnl)
    long, short, new = (rows[(instrument_of(reference), BOOK + portfolio)] for reference, portfolio
                        in (('CF-A', '/Rates'), ('CF-P', '/FX'), ('CF-B', '/FX')))

    assert long['unit_start'] == pytest.approx(unit(LONG, START, 18.5), rel=1e-12)
    assert long['unit_end'] == pytest.approx(unit(LONG, END, 18.0), rel=1e-12)
    assert new['unit_end'] == pytest.approx(unit(NEW, END, 18.0), rel=1e-12)
    assert short['unit_start'] == pytest.approx(unit(EXPIRING, START, 18.5), rel=1e-12)
    assert short['unit_end'] is None and short['value_end'] == 0.0, 'paid away, worth nothing'
    for row in pnl['rows']:
        assert row['pnl'] == pytest.approx(row['value_end'] - row['value_start'] + row['premiums']
                                           + row['payments'] + row['fees'], rel=1e-12)
        assert row['pnl'] == pytest.approx(row['existing'] + row['trading'] + row['payments']
                                           + row['fees'], rel=1e-12)

    filed = next(fill for fill in fills(recorded) if fill['execution_reference'] == 'EXEC-B')
    assert (filed['price'], filed['currency'], filed['rate']) == (price_new_zar, 'ZAR', 18.0)
    assert new['premiums'] == pytest.approx(-price_new_zar * 18.0), 'crossed at its own board'
    assert new['fees'] == -250.0
    assert new['trading'] == pytest.approx(new['unit_end'] - price_new_zar * 18.0, rel=1e-12)
    assert (long['quantity_start'], long['quantity_end']) == (1.0, 0.5)
    assert long['premiums'] == pytest.approx(0.5 * price_unwind)
    assert long['realised'] == pytest.approx(0.5 * (price_unwind - price_long)), 'average cost'
    assert long['existing'] == pytest.approx(long['unit_end'] - long['unit_start'], rel=1e-12)
    assert short['payments'] == pytest.approx(2 * 100_000.0 * 18.5), 'at the close of its day'
    assert short['realised'] == pytest.approx(short['payments'] - 2 * price_short), \
        'the expiry realises the basis'
    binary = rows[(instrument_of('EQ-BIN'), BOOK + '/FX')]
    assert (binary['value_end'], binary['payments']) == (0.0, 0.0), 'expired, its payoff not due'
    assert binary['realised'] == pytest.approx(-price_binary)
    assert pnl['total']['pnl'] == pytest.approx(sum(row['pnl'] for row in pnl['rows']))

    by_portfolio = [between('2024-06-28', '2024-07-01', portfolio=BOOK + portfolio)
                    for portfolio in ('/Rates', '/FX')]
    assert [len(part['rows']) for part in by_portfolio] == [2, 5]
    assert sum(part['total']['pnl'] for part in by_portfolio) == pytest.approx(
        pnl['total']['pnl'], rel=1e-12)

    rolled(desk, THIRD, 17.5)
    booked(NEW, 1.0, 'EXEC-B2', BOOK + '/Rates', price_new_zar, 'ZAR')
    settle({'subject': instrument_of('CF-A'), 'amount': -1_000.0, 'asset': 'ZAR', 'kind': 'fee',
            'reference': 'FEE-2', 'value_date': '2024-07-02'})
    payoff, nothing = (next(row for row in CLIENT.get('/book/diary').json()['rows']
                            if row['kind'] == 'payment' and row['instrument'] == instrument_of(ref))
                       for ref in ('EQ-BIN', 'EQ-OTM'))
    settle({'subject': payoff['key'], 'amount': 10_000.0, 'asset': 'USD', 'kind': 'payment',
            'reference': 'PAY-2', 'value_date': '2024-07-02'})
    settle({'subject': nothing['key']})
    settle({'subject': instrument_of('CF-D'), 'amount': -600.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-5', 'value_date': '2024-06-29'})
    assert CLIENT.post('/book/close', content=dump({'actor': ACTOR}),
                       headers=JSON).status_code == 200
    marked()
    assert 'EQ-BIN' not in held(), 'on the day it settles it rolls off'
    assert between('2024-06-28', '2024-07-01') == pnl, 'a day struck never moves'

    second, whole = between('2024-07-01', '2024-07-02'), between('2024-06-28', '2024-07-02')
    assert second['complete'] is True and whole['complete'] is True
    assert (instrument_of('CF-P'), BOOK + '/FX') not in keyed(second), 'expired, it stands no more'
    settled = keyed(second)[(instrument_of('EQ-BIN'), BOOK + '/FX')]
    assert (settled['value_start'], settled['value_end']) == (0.0, 0.0)
    assert settled['payments'] == settled['realised'] == pytest.approx(10_000.0), \
        'its payoff counted in the window it settles in'
    assert keyed(second)[(instrument_of('CF-A'), BOOK + '/Rates')]['fees'] == pytest.approx(
        -1_000.0 * 17.5)
    assert [keyed(second)[(instrument_of('CF-D'), BOOK + part)]['fees'] for part in (
        '/Rates', '/FX')] == [-300.0, -300.0], 'filed late, placed by who held it on its own day'
    assert keyed(second)[(instrument_of('CF-D'), BOOK + '/FX')]['reference'] == 'CF-D'

    assert CLIENT.get('/book/marks').json() == {'market': 'official', 'days': [
        {'day': day, 'lsn': lsn} for day, lsn in (
            ('2024-06-28', pnl['start']['lsn']), ('2024-07-01', pnl['end']['lsn']),
            ('2024-07-02', second['end']['lsn']))]}
    told = between('2024-07-01', '2024-07-02', explain=True)['explain']
    assert told['existing'] == pytest.approx(sum(row['existing'] for row in second['rows']),
                                             rel=1e-12)
    rand = next(row for row in told['factors'] if row.get('factor') == 'FxRate.ZAR')
    assert (rand['start'], rand['end']) == (18.0, 17.5)
    assert told['market'] == pytest.approx(rand['pnl'], rel=1e-12), 'nothing else moved'
    assert told['carry'] > 0.0 and told['unknown'] == []
    assert told['residual'] == pytest.approx(told['carry'] * (17.5 - 18.0) / 18.0, rel=1e-6), \
        "what is left is the carry's own move with the rand - second order"
    days = [keyed(pnl), keyed(second)]
    for key, row in keyed(whole).items():
        for figure in ADDITIVE:
            assert row[figure] == pytest.approx(
                sum(day[key][figure] for day in days if key in day), rel=1e-12, abs=1e-6), \
                (key, figure)
        assert row['value_start'] == pytest.approx(days[0].get(key, {}).get('value_start', 0.0))
        assert row['value_end'] == pytest.approx(days[1].get(key, {}).get('value_end', 0.0))

    flat = CLIENT.get('/book/pnl').json()
    assert flat['start']['day'] == '2024-07-02' and flat['end']['live'] is True
    assert flat['complete'] is True
    assert flat['total']['pnl'] == pytest.approx(0.0, abs=1e-6), 'nothing moved since the marks'
    rolled(desk, THIRD, 17.0)
    settle({'subject': instrument_of('CF-B'), 'amount': -100.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-4', 'value_date': '2024-07-02'})
    settle({'subject': instrument_of('CF-D'), 'amount': -700.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-5', 'value_date': '2024-06-29'})
    moved = keyed(CLIENT.get('/book/pnl').json())
    assert moved[(instrument_of('CF-B'), BOOK + '/FX')]['pnl'] == pytest.approx(
        unit(NEW, THIRD, 17.0) - unit(NEW, THIRD, 17.5), rel=1e-9)
    assert moved[(instrument_of('CF-B'), BOOK + '/Rates')]['fees'] == -100.0, \
        'on the portfolio that traded it that day'
    assert [moved[(instrument_of('CF-D'), BOOK + part)]['fees'] for part in (
        '/Rates', '/FX')] == [-50.0, -50.0], 'a restatement counts its correction where filed'

    booked(UNPRICED, 1.0, 'EXEC-C', BOOK + '/FX')
    settle({'subject': 'f' * 64, 'amount': 5.0, 'asset': 'USD', 'kind': 'payment',
            'reference': 'PAY-X', 'value_date': '2024-07-02'})
    blind = CLIENT.get('/book/pnl').json()
    assert blind['complete'] is False
    assert {'instrument': instrument_of('CF-C'),
            'what': 'fill EXEC-C was booked with no price'} in blind['unknown']
    assert {'instrument': None, 'what': 'settlement PAY-X was filed against a payment this '
            "window's diary does not announce"} in blind['unknown']
    assert next(row for row in blind['rows'] if row['instrument'] == instrument_of('CF-C'))[
        'pnl'] is None

    missing = CLIENT.get('/book/pnl', params={'start': '2024-06-27'})
    assert missing.status_code == 422 and '2024-06-28, 2024-07-01, 2024-07-02' in missing.text


#: A rand strip quoted by hand, as a desk states one - the tenor says what each benchmark is.
STRIP = [{'tenor': '3M', 'quote': 7.41}, {'tenor': '1Y', 'quote': 7.62},
         {'tenor': '2Y', 'quote': 7.94}, {'tenor': '5Y', 'quote': 8.55}]


def test_the_explain_reads_the_market_in_the_quotes_its_curve_is_built_from(recorded, desk):
    """THE EXPLAIN IN QUOTE SPACE. A rand cashflow on a curve solved from its quotes, marked on two
    days between which the book rolled onto the second at its own quotes and the two-year quote
    moved ten basis points: the move is explained on that quote alone - the curve it builds
    explained through it and never beside it - the roll is the carry, and what is left is second
    order in the move.

    Killing mutations: the curve's own factor rows counted beside its quotes, whose knots a roll
    moves and so cannot be matched from one day to the next.
    """
    designated(recorded, fixings=False)

    def curve(rows):
        answer = CLIENT.post('/book/curve', content=dump(
            {'curve': 'ZAR', 'currency': 'ZAR', 'rows': rows}), headers=JSON)
        assert answer.status_code == 200 and answer.json()['written'], answer.text

    curve(STRIP)
    booked(cashflow('CF-Q', 1_000_000.0, START + pd.DateOffset(years=2)), 1.0, 'EXEC-Q',
           BOOK + '/Rates', 15_600_000.0)
    closed_and_marked()
    rolled = CLIENT.post('/book/date', content=dump({'base_date': '2024-07-01'}), headers=JSON)
    assert rolled.status_code == 200, rolled.text
    curve([dict(row, quote=row['quote'] + 0.10) if row['tenor'] == '2Y' else row
           for row in STRIP])
    closed_and_marked()

    told = between('2024-06-28', '2024-07-01', explain=True)
    explain = told['explain']
    assert told['complete'] is True and explain['unknown'] == [] and explain['note'] is None
    assert [(row.get('block'), row.get('quote'), row.get('factor')) for row in
            explain['factors']] == [('InterestRatePrices.ZAR', 'ZAR 2Y', None)], \
        'the one quote that moved, and the curve it builds only through it'
    (moved,) = explain['factors']
    assert moved['move'] == pytest.approx(0.10, abs=1e-12)
    assert explain['market'] == moved['pnl'] < 0.0, 'a higher rate discounts the cashflow more'
    assert explain['existing'] == pytest.approx(told['rows'][0]['existing'], rel=1e-12)
    assert abs(explain['residual']) < 1e-2 * abs(explain['market']), 'second order in the move'


#: An up-and-out call on the equity watching one day inside the first window.
WATCHING = {'Object': 'EquityBarrierOption', 'Reference': 'EQ-UO', 'Currency': 'USD',
            'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'USD',
            'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
            'Strike_Price': 100.0, 'Units': 1.0, 'Cash_Rebate': 0.0,
            'Expiry_Date': START + pd.DateOffset(years=1), 'Barrier_Type': 'Up_And_Out',
            'Barrier_Price': 115.0, 'Barrier_Monitoring_Frequency': pd.DateOffset(days=0),
            'Barrier_Dates': [[pd.Timestamp('2024-06-30'), '']]}


def test_a_struck_window_s_explain_never_moves_and_a_live_one_reads_the_print_standing(recorded,
                                                                                      desk):
    """A STRUCK DAY NEVER MOVES, ITS EXPLAIN INCLUDED. An up-and-out call watching a day inside a
    window marked at both ends, its print below the barrier; the print is restated above it after
    the end's close, and the service started again. The struck window's explain is the same to the
    bit, its residual included: each close's runs compile the record where its marks stand. The
    window ending live reads the restated print: the start rolled onto the book's day is knocked
    out, so its carry is all the start was worth.

    Killing mutation: the struck window's runs compiled at the record's head, which reads the
    restated print into the roll - a carry of -9.38 where its marks moved -3.01, 6.37 left over.
    """
    designated(recorded)
    booked(WATCHING, 1.0, 'EXEC-UO', BOOK + '/FX', 5.0)
    closed_and_marked()
    rolled(desk, END, 18.5)
    watched = pd.Timestamp('2024-06-30')
    observe(recorded, 108.0, index=INDEX, date=watched)
    closed_and_marked()
    struck = between('2024-06-28', '2024-07-01', explain=True)['explain']
    observe(recorded, 120.0, index=INDEX, date=watched)
    service.BOOK = service.Book(str(desk))
    assert between('2024-06-28', '2024-07-01', explain=True)['explain'] == struck
    live = between('2024-06-28', explain=True)
    (held,) = live['rows']
    assert live['explain']['carry'] == pytest.approx(-held['value_start'], rel=1e-9), \
        'the live window did not read the restated print'


def test_a_window_across_a_restated_reporting_currency_is_refused_by_name(recorded, desk):
    """A P&L IS STATED IN ONE CURRENCY. The book is marked in dollars, restated to rand and marked
    again, a trade priced in rand booked between: the window across the two closes, and the one to
    now, are refused by name - each end's currency, the day the book is first read in rand, and the
    windows to read instead - and the window from that day on reads in rand.

    Killing mutation: no check, which answers in dollars over an end valued in rand, -16,813,657.23
    on a position that moved by 2,922.10.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    closed_and_marked()
    rolled(desk, END, 18.5)
    body = json.loads(desk.read_text())
    body['Calc']['Calculation']['Currency'] = 'ZAR'
    desk.write_text(json.dumps(body, indent=2), newline='\n')
    booked(NEW, 1.0, 'EXEC-B', BOOK + '/Rates', 500_000.0, 'ZAR')
    closed_and_marked()
    for params in ({'start': '2024-06-28', 'end': '2024-07-01'}, {'start': '2024-06-28'}):
        refused = CLIENT.get('/book/pnl', params=params)
        assert refused.status_code == 422, refused.text
        assert refused.json()['detail'] == (
            'the book reports in USD at the marks of 2024-06-28 and in ZAR from 2024-07-01: a P&L '
            'is stated in one currency, so read it up to the last marks before 2024-07-01 and '
            'from 2024-07-01 on, each in its own currency'), params
    assert between('2024-07-01')['currency'] == 'ZAR'


def test_a_book_s_first_day_is_read_since_it_began_and_adds_up_with_the_next(
        recorded, minted, desk, tmp_path, monkeypatch):
    """A BOOK BEGINS EMPTY. A close is declared on a recorded book holding nothing, two cashflows
    are booked that day - one for a premium, one for none - and the close is declared again and
    marked: the day's P&L, asked with no start, starts since the book began, holding nothing, and
    is the end marks, each unit valued alone, plus the premium to the cent. With the next day
    marked, the two days add up, figure by figure, to the window over both read on a twin record
    whose first day was never marked; a start named on a day with no marks is still refused.

    Killing mutation: the fills before the first marks left out of the window, which reads the
    day as its marks alone, 17,800,000.00 more than the book made.
    """
    price = 17_800_000.0

    def played(home, path, first_marked):
        designated(home, fixings=False)
        closed()
        booked(LONG, 1.0, 'EXEC-A', BOOK, price)
        booked(NEW, 2.0, 'EXEC-B', BOOK, 0.0)
        closed()
        if first_marked:
            marked()
        rolled(path, END, 18.0)
        closed_and_marked()

    played(recorded, desk, True)
    first = CLIENT.get('/book/pnl', params={'end': '2024-06-28'}).json()
    assert first['start'] == {'lsn': 0, 'beginning': True}, first['start']
    assert first['complete'] is True and first['end']['day'] == '2024-06-28'
    long, new = (keyed(first)[(instrument_of(reference), BOOK)] for reference in ('CF-A', 'CF-B'))
    assert long['unit_end'] == pytest.approx(unit(LONG, START, 18.5), rel=1e-12)
    assert new['unit_end'] == pytest.approx(unit(NEW, START, 18.5), rel=1e-12)
    assert round(first['total']['pnl'], 2) == round(
        long['unit_end'] + 2.0 * new['unit_end'] - price, 2)
    assert first['total']['value_start'] == 0.0 and first['total']['premiums'] == -price
    second = between('2024-06-28', '2024-07-01')
    refused = CLIENT.get('/book/pnl', params={'start': '2024-06-27', 'end': '2024-06-28'})
    assert refused.status_code == 422 and 'no marks stand for 2024-06-27' in refused.text

    twin = tmp_path / 'twin'
    shutil.copytree(str(minted), str(twin / 'spine'))
    monkeypatch.setenv('DV_SPINE_HOME', str(twin / 'spine'))
    body = document()
    body['Calc']['Deals']['Deals']['Children'] = [netting_set(CLIENT_SET, 'CPTY_A')]
    (twin / 'book.json').write_text(json.dumps(body, indent=2), newline='\n')
    service.BOOK = service.Book(str(twin / 'book.json'))
    played(twin / 'spine', twin / 'book.json', False)
    whole = CLIENT.get('/book/pnl', params={'end': '2024-07-01'}).json()
    assert whole['start'] == {'lsn': 0, 'beginning': True} and whole['complete'] is True
    summed(whole, (first, second), *keyed(whole))
    assert set(keyed(whole)) == set(keyed(first)) == set(keyed(second))


#: A rand strip paying a coupon on the second marked day, on the day lived after the last marks,
#: and a year on.
STRIP_COUPONS = {'Object': 'CFFixedListDeal', 'Reference': 'CFL', 'Currency': 'ZAR',
                 'Discount_Rate': 'ZAR', 'Buy_Sell': 'Buy', 'Cashflows': {'Items': [
                     {'Payment_Date': END, 'Fixed_Amount': 100_000.0},
                     {'Payment_Date': FIFTH, 'Fixed_Amount': 100_000.0},
                     {'Payment_Date': pd.Timestamp('2025-06-30'), 'Fixed_Amount': 100_000.0}]}}

#: The index a rand swap's floating coupons fix on - printed, since a close waits on its resets.
RAND = 'InterestRate.ZAR'


def seasoned(reference, struck=pd.Timestamp('2024-01-01')):
    """A two-year rand swap struck in January, receiving a quarterly floating coupon whose amount is
    the floating pricer's and nobody else's - one of them due on the second marked day - its fixings
    stated at the 2% the record prints, which the compile does not fill from it."""
    return dict(rates_world.par_swap(reference, 'ZAR', 'ZAR', 'ZAR', 2, 7.5),
                Effective_Date=struck, Maturity_Date=struck + pd.DateOffset(years=2),
                Known_Rates=utils.DateList({struck + pd.DateOffset(months=3 * k): 2.0 for k in range(8)}))


def test_a_payment_on_a_marked_day_is_that_day_s_cash_and_out_of_its_marks(recorded, desk):
    """THE CLOSE IS THE END OF THE DAY. The engine values a payment into the marks of the day it
    falls due, so a coupon paid on a marked day would count twice that day - in the mark and as cash
    - and come back out of the next. A strip's coupon, which the diary determines, leaves the day's
    value as the cash it becomes, and a strip bought that day is paid it, its price carrying it. A
    swap's floating coupon leaves the value once a settlement filed by the close says what it moved:
    settled on time it is that day's cash; marked settled with nothing moved it stays in the value
    and is gone the next day; settled late it lands in the day it was filed - three windows on and
    dated a day after the payment included, after the book's diary has dropped the row - and is in
    no later mark. The day being lived rates what it pays as the book as it stands prices it, any
    day before it - marked or not - at the close standing on it, and a coupon falling due on it that
    nothing has settled is still in its value. The explain's carry takes out what the values take out, so what is left is
    second order in the day's move.

    Killing mutations: what a day paid left in its marks; the start's value corrected by what was
    filed by the END; a position opened on its coupon day paid nothing; a floating coupon's missing
    money named in the window it falls due in rather than the one it leaves the value in; a
    settlement filed late looked for only in the latest diary before it; one against a payment of
    days past still taken out of a later mark; the day being lived rated at the last close, or a
    day before it inside a window ending now at the book as it stands; the explain's carry not
    corrected.
    """
    designated(recorded, indices=(RAND,))
    for day in ('2024-04-01', '2024-04-04', '2024-07-01'):
        observe(recorded, 0.02, index=RAND, date=pd.Timestamp(day))
    booked(STRIP_COUPONS, 1.0, 'EXEC-L', BOOK + '/Rates', 3_600_000.0)
    for number in range(1, 5):
        booked(seasoned('SW-{}'.format(number)), 1.0, 'EXEC-S{}'.format(number), BOOK + '/Rates',
               0.0)
    booked(seasoned('SW-5', pd.Timestamp('2024-01-04')), 1.0, 'EXEC-S5', BOOK + '/Rates', 0.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    booked(STRIP_COUPONS, 1.0, 'EXEC-L2', BOOK + '/FX', 1_750_000.0)
    floating = {number: due('SW-{}'.format(number), '2024-07-01', 'FloatCashflows')['key']
                for number in range(1, 5)}
    received = {number: 5_000.0 + 100.0 * number for number in range(1, 5)}

    def moved(number, day='2024-07-01'):
        settle({'subject': floating[number], 'amount': received[number], 'asset': 'ZAR',
                'kind': 'payment', 'reference': 'PAY-S{}'.format(number), 'value_date': day})

    settle({'subject': due('CFL', '2024-07-01')['key']})
    moved(1)
    for number in (2, 3, 4):
        settle({'subject': floating[number]})
    closed_and_marked()
    rolled(desk, THIRD, 18.0)
    moved(4)
    closed_and_marked()
    rolled(desk, FOURTH, 18.0)
    closed_and_marked()

    first, second = (between(*window, explain=True) for window in (
        ('2024-06-28', '2024-07-01'), ('2024-07-01', '2024-07-02')))
    third, whole = between('2024-07-02', '2024-07-03'), between('2024-06-28', '2024-07-03')
    where = {name: (instrument_of(name), BOOK + '/Rates')
             for name in ('CFL', 'SW-1', 'SW-2', 'SW-3', 'SW-4')}
    bought = (instrument_of('CFL'), BOOK + '/FX')
    coupon = 100_000.0 * 18.0
    for answer in (first, second, third, whole):
        assert answer['complete'] is True and answer['unknown'] == [], answer['unknown']

    strip = keyed(first)[where['CFL']]
    assert strip['unit_end'] == pytest.approx(unit(STRIP_COUPONS, END, 18.0), rel=1e-12), \
        "the marks value the day's own coupon"
    assert strip['paid_end'] == strip['payments'] == pytest.approx(coupon)
    assert strip['value_end'] == pytest.approx(strip['unit_end'] - coupon, rel=1e-12)
    assert keyed(first)[bought]['payments'] == pytest.approx(coupon), \
        'bought on its coupon day, its price carrying the coupon'
    assert keyed(first)[bought]['value_end'] == pytest.approx(strip['value_end'], rel=1e-12)
    on_time = keyed(first)[where['SW-1']]
    assert on_time['unit_end'] == pytest.approx(unit(seasoned('SW-1'), END, 18.0), rel=1e-12)
    assert on_time['paid_end'] == on_time['payments'] == pytest.approx(received[1] * 18.0)
    for number in (2, 3, 4):
        row = keyed(first)[where['SW-{}'.format(number)]]
        assert (row['paid_end'], row['payments']) == (0.0, 0.0), 'nothing moved by the close'
        assert row['value_end'] == pytest.approx(row['unit_end'], rel=1e-12)

    following = keyed(second)
    assert following[where['CFL']]['value_start'] == pytest.approx(strip['value_end'], rel=1e-12)
    assert following[where['CFL']]['payments'] == following[where['SW-1']]['payments'] == 0.0
    assert following[where['SW-4']]['value_start'] == pytest.approx(
        keyed(first)[where['SW-4']]['value_end'], rel=1e-12), 'filed after the close it opens on'
    assert following[where['SW-4']]['payments'] == pytest.approx(received[4] * 18.0), \
        'lands in the day it was filed'
    assert following[where['SW-2']]['payments'] == following[where['SW-3']]['payments'] == 0.0
    summed(whole, [first, second, third], *where.values(), bought)

    told = first['explain']
    assert told['unknown'] == []
    assert told['residual'] == pytest.approx(
        (told['carry'] + sum(row['quantity_start'] * row['paid_end'] for row in first['rows']))
        * (18.0 - 18.5) / 18.5, rel=1e-6), "what is left is the carry's own move with the rand"
    assert abs(second['explain']['residual']) < 1e-9 * coupon, 'nothing moved the next day'

    rolled(desk, FIFTH, 17.5)
    moved(2, '2024-07-02')
    lived = CLIENT.get('/book/pnl').json()
    assert lived['complete'] is True and lived['unknown'] == [], lived['unknown']
    now = keyed(lived)
    assert now[where['SW-2']]['payments'] == pytest.approx(received[2] * 18.0), \
        'dated a day after its payment and filed three windows late, found and placed'
    assert now[where['SW-2']]['value_end'] == pytest.approx(now[where['SW-2']]['unit_end'],
                                                             rel=1e-12), 'in no later mark'
    assert now[where['CFL']]['paid_end'] == now[where['CFL']]['payments'] == pytest.approx(
        100_000.0 * 17.5), 'the day being lived rated as the book as it stands prices it'
    today = now[(instrument_of('SW-5'), BOOK + '/Rates')]
    assert today['value_end'] == pytest.approx(
        unit(seasoned('SW-5', pd.Timestamp('2024-01-04')), FIFTH, 17.5), rel=1e-12), \
        'due on the day being lived and settled by nothing, it is still in the value'
    assert keyed(between('2024-07-01'))[where['SW-2']]['payments'] == pytest.approx(
        received[2] * 18.0), 'a marked day inside a window ending now is rated at its own close'
    rolled(desk, SIXTH, 17.0)
    assert keyed(CLIENT.get('/book/pnl').json())[where['CFL']]['payments'] == pytest.approx(
        100_000.0 * 18.0), 'a day between the last marks and the one being lived: its own close'


#: A three-month rand deposit placed on the second marked day at the curve's own rate - 2% over
#: 92 days ACT/365, simply - so that it is worth nothing as it is placed.
PLACED = {'Object': 'DepositDeal', 'Reference': 'DEP-T', 'Currency': 'ZAR',
          'Discount_Rate': 'ZAR', 'Interest_Rate': 'ZAR', 'Amount': 1_000_000.0, 'Effective_Date': END,
          'Maturity_Date': pd.Timestamp('2024-10-01'), 'Payment_Frequency': pd.DateOffset(months=3),
          'Interest_Rate_Schedule': utils.DateList(
              {END: 100.0 * (math.exp(0.02 * 92 / 365) - 1.0) / (92 / 365)})}


#: Three rand cashflows paying on the second marked day, held by /Rates before it: one it sells to
#: /FX that morning, one it sells away, and one it and /FX each buy again.
MOVED, SOLD, ADDED = (cashflow(name, 100_000.0, END) for name in ('CF-T', 'CF-S', 'CF-U'))


def test_the_holder_at_the_end_of_the_due_day_is_paid(recorded, desk):
    """THE HOLDER AT THE END OF THE DUE DAY IS PAID, a trade's price that day carrying what the day
    pays. A rand deposit placed on the second marked day at nothing pays its 1,000,000 out that day:
    the live window and the official one read that principal, 1,000,000 x 18.0, against the
    deposit's own value, nothing at the curve's rate. That morning /Rates sells one cashflow paying
    100,000 to /FX, sells another away and buys a third again as /FX buys one too, each at 100,000
    x 18.0: the first is /FX's alone, the second nobody's here, the third /Rates' twice and /FX's
    once - the diary's 300,000, no break - and a seller's P&L is its price less its value at the
    start. A swap moved from /Rates to /FX that day at its value is /FX's whole floating coupon,
    5,250 x 18.0, which leaves /FX's value whole. Complete, nothing named.

    Killing mutations: the holding before the day read, which makes the principal a phantom of
    18,000,000; and that holding kept where there was one, which pays the moved cashflow twice.
    """
    designated(recorded, indices=(RAND,))
    for day in ('2024-04-01', '2024-07-01'):
        observe(recorded, 0.02, index=RAND, date=pd.Timestamp(day))
    for deal in (MOVED, SOLD, ADDED, seasoned('SW-T')):
        booked(deal, 1.0, 'EXEC-' + deal['Reference'], BOOK + '/Rates', 0.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    coupon, principal = 100_000.0 * 18.0, 1_000_000.0 * 18.0
    swap = unit(seasoned('SW-T'), END, 18.0)
    booked(PLACED, 1.0, 'EXEC-DEP', BOOK + '/Rates', 0.0)
    for deal, quantity, part, price in (
            (MOVED, -1.0, '/Rates', coupon), (MOVED, 1.0, '/FX', coupon),
            (SOLD, -1.0, '/Rates', coupon), (ADDED, 1.0, '/Rates', coupon),
            (ADDED, 1.0, '/FX', coupon), (seasoned('SW-T'), -1.0, '/Rates', swap),
            (seasoned('SW-T'), 1.0, '/FX', swap)):
        booked(deal, quantity, 'EXEC-' + deal['Reference'] + part[1:], BOOK + part, price)
    deposit = (instrument_of('DEP-T'), BOOK + '/Rates')

    def placed(answer):
        assert answer['complete'] is True and answer['unknown'] == [], answer['unknown']
        row = keyed(answer)[deposit]
        assert (row['value_end'], row['payments']) == (pytest.approx(principal), -principal)
        assert row['pnl'] == pytest.approx(0.0, abs=1e-6)

    placed(CLIENT.get('/book/pnl').json())
    for row, amount in ((due('DEP-T', '2024-07-01'), -1_000_000.0),
                        (due('SW-T', '2024-07-01', 'FloatCashflows'), 5_250.0),
                        (due('CF-T', '2024-07-01'), None), (due('CF-U', '2024-07-01'), None)):
        settle({'subject': row['key'], 'amount': row['amount'] if amount is None else amount,
                'asset': 'ZAR', 'kind': 'payment', 'reference': 'PAY-' + row['key'][:6],
                'value_date': '2024-07-01'})
    closed_and_marked()
    official = between('2024-06-28', '2024-07-01')
    placed(official)
    assert official['breaks'] == []
    rows = keyed(official)
    assert {(name, part): rows[(instrument_of(name), BOOK + part)]['payments'] for name, part in (
        ('CF-T', '/Rates'), ('CF-T', '/FX'), ('CF-S', '/Rates'), ('CF-U', '/Rates'),
        ('CF-U', '/FX'), ('SW-T', '/Rates'), ('SW-T', '/FX'))} == {
        ('CF-T', '/Rates'): 0.0, ('CF-T', '/FX'): pytest.approx(coupon), ('CF-S', '/Rates'): 0.0,
        ('CF-U', '/Rates'): pytest.approx(2 * coupon), ('CF-U', '/FX'): pytest.approx(coupon),
        ('SW-T', '/Rates'): 0.0, ('SW-T', '/FX'): pytest.approx(5_250.0 * 18.0)}
    for name in ('CF-T', 'CF-S'):
        sold = rows[(instrument_of(name), BOOK + '/Rates')]
        assert sold['pnl'] == pytest.approx(coupon - sold['value_start'], rel=1e-12), name
    bought = rows[(instrument_of('SW-T'), BOOK + '/FX')]
    assert bought['value_end'] == pytest.approx(swap - 5_250.0 * 18.0, rel=1e-12)
    assert bought['trading'] == pytest.approx(-5_250.0 * 18.0, abs=1e-3)
    assert bought['pnl'] == pytest.approx(0.0, abs=1e-3)


#: Three rand cashflows paying on the second marked day, one settled for another amount and one in
#: dollars.
OFF, ON, ABROAD = (cashflow(name, amount, END) for name, amount in (
    ('CF-K', 100_000.0), ('CF-L', 60_000.0), ('CF-M', 40_000.0)))


def test_a_settlement_moving_another_amount_is_a_break_and_the_p_l_books_the_diary_s(recorded,
                                                                                    desk):
    """A PAYMENT THE DIARY DETERMINES IS BOOKED AT ITS AMOUNT. One cashflow's 100,000 settled at
    100,250 is one break, `{key, instrument, determined 100,000, currency ZAR, settled 100,250,
    asset ZAR, difference 250, reference, value_date}`, the payment booked at 100,000 x 18.0 and the
    window complete; one settled at its own 60,000 is none, and one whose 40,000 rand moved as
    40,000 dollars is a break with no difference. The breaks are their portfolio's and not the
    other's, and the settlement restated at 100,000 the next day breaks nothing there, the struck
    day unmoved.

    Killing mutations: the comparison dropped, which lists no break; the currency never compared,
    which lists none for the dollars; the two currencies left off a break, which reads 40,000
    against 40,000 with no word of what each is in; and every filed movement compared, the
    restatement's taken-back filing included, which breaks the day it was corrected.
    """
    designated(recorded, fixings=False)
    booked(OFF, 1.0, 'EXEC-K', BOOK + '/Rates', 1_800_000.0)
    booked(ON, 1.0, 'EXEC-L', BOOK + '/FX', 1_080_000.0)
    booked(ABROAD, 1.0, 'EXEC-M', BOOK + '/Rates', 720_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    key, abroad = (due(name, '2024-07-01')['key'] for name in ('CF-K', 'CF-M'))
    for name, amount, asset in (('CF-K', 100_250.0, 'ZAR'), ('CF-L', 60_000.0, 'ZAR'),
                                ('CF-M', 40_000.0, 'USD')):
        row = due(name, '2024-07-01')
        settle({'subject': row['key'], 'amount': amount, 'asset': asset, 'kind': 'payment',
                'reference': 'PAY-' + row['key'][:4], 'value_date': '2024-07-01'})
    closed_and_marked()
    first = between('2024-06-28', '2024-07-01')
    assert first['complete'] is True and first['unknown'] == [], first['unknown']
    assert sorted(first['breaks'], key=lambda entry: entry['determined']) == [
        {'key': abroad, 'instrument': instrument_of('CF-M'), 'determined': 40_000.0,
         'currency': 'ZAR', 'settled': 40_000.0, 'asset': 'USD', 'difference': None,
         'reference': 'PAY-' + abroad[:4], 'value_date': '2024-07-01'},
        {'key': key, 'instrument': instrument_of('CF-K'), 'determined': 100_000.0,
         'currency': 'ZAR', 'settled': 100_250.0, 'asset': 'ZAR', 'difference': 250.0,
         'reference': 'PAY-' + key[:4], 'value_date': '2024-07-01'}]
    assert keyed(first)[(instrument_of('CF-K'), BOOK + '/Rates')]['payments'] == pytest.approx(
        100_000.0 * 18.0), 'booked at what the diary determines'
    assert [between('2024-06-28', '2024-07-01', portfolio=BOOK + part)['breaks']
            for part in ('/Rates', '/FX')] == [first['breaks'], []]

    rolled(desk, THIRD, 17.5)
    settle({'subject': key, 'amount': 100_000.0, 'asset': 'ZAR', 'kind': 'payment',
            'reference': 'PAY-' + key[:4], 'value_date': '2024-07-01'})
    closed_and_marked()
    assert between('2024-07-01', '2024-07-02')['breaks'] == []
    assert between('2024-06-28', '2024-07-01') == first, 'a day struck never moves'


def test_a_payment_settled_in_two_parts_is_one_settlement_and_breaks_nothing(recorded, desk):
    """ONE SETTLEMENT IN PARTS. One cashflow's 100,000 rand settled on its day with 60,000 and
    then 40,000 under two references is one settlement of 100,000: the window books the diary's
    100,000 x 18.0, is complete and lists no break.

    Killing mutation: each movement held to the diary's amount on its own, which lists the 60,000
    and the 40,000 each as a break.
    """
    designated(recorded, fixings=False)
    booked(OFF, 1.0, 'EXEC-K', BOOK + '/Rates', 1_800_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    key = due('CF-K', '2024-07-01')['key']
    for reference, amount in (('PART-1', 60_000.0), ('PART-2', 40_000.0)):
        settle({'subject': key, 'amount': amount, 'asset': 'ZAR', 'kind': 'payment',
                'reference': reference, 'value_date': '2024-07-01'})
    closed_and_marked()
    window = between('2024-06-28', '2024-07-01')
    assert (window['breaks'], window['complete']) == ([], True), window['breaks']
    assert keyed(window)[(instrument_of('CF-K'), BOOK + '/Rates')]['payments'] == pytest.approx(
        100_000.0 * 18.0)


@pytest.mark.parametrize('switch', [None, 'Yes', 'No'])
def test_a_live_window_nothing_can_price_is_named_and_never_a_500(recorded, desk, switch):
    """A READING NEVER 500s. A digital marked with its book whose surface then leaves the market:
    the live window's own valuation cannot price it, and with
    `Exclude_Deals_With_Missing_Market_Data` left out, `Yes` or `No` the P&L refuses 422 naming the
    digital and the surface - a window read to now is never the P&L of part of the book.

    Killing mutation: `live_marks` running without `utils.run_whole` - 200, the digital under
    `unknown`, or under `No` a mark of nothing.
    """
    body = json.loads(desk.read_text())
    if switch is not None:
        body['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters'][
            'Exclude_Deals_With_Missing_Market_Data'] = switch
        desk.write_text(json.dumps(body, indent=2), newline='\n')
    designated(recorded)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    booked(BINARY, 1.0, 'EXEC-Q', BOOK + '/FX', 5_000.0)
    closed_and_marked()
    body = json.loads(desk.read_text())
    body['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].pop('EquityPriceVol.EQ')
    desk.write_text(json.dumps(body, indent=2), newline='\n')

    answer = CLIENT.get('/book/pnl', params={'start': START.strftime('%Y-%m-%d')})
    assert answer.status_code == 422, answer.text
    said = answer.json()['detail']
    assert said.startswith('the run skipped what it could not price (1 Deals Skipped)'), said
    assert '{} Cannot find EquityPriceVol.EQ - '.format(instrument_of('EQ-BIN')) in said, said


def structure(reference, legs):
    return {'Object': 'StructuredDeal', 'Reference': reference, 'Currency': 'ZAR',
            'Children': [{'Instrument': {'.Deal': leg}} for leg in legs]}


#: One structure paying a leg inside the first window and another in two years; one paying its
#: two legs across the first window's weekend and on its second marked day.
LEGS = {'LEG-A': cashflow('LEG-A', 100_000.0, pd.Timestamp('2024-06-30')),
        'LEG-B': cashflow('LEG-B', 50_000.0, START + pd.DateOffset(years=2)),
        'LEG-C': cashflow('LEG-C', 70_000.0, pd.Timestamp('2024-06-30')),
        'LEG-D': cashflow('LEG-D', 30_000.0, END)}
PAIR = structure('PAIR', [LEGS['LEG-A'], LEGS['LEG-B']])
DONE = structure('DONE', [LEGS['LEG-C'], LEGS['LEG-D']])
#: A structure bought on the day one of its legs is restruck, so the marks of that day value its old
#: terms and its new, while the leg left as it was pays the day after.
RESTRUCK = structure('RESTRUCK', [cashflow('LEG-E', 40_000.0, THIRD),
                                  cashflow('LEG-F', 20_000.0, pd.Timestamp('2026-06-30'))])


def test_a_structure_held_whole_is_paid_through_its_legs_and_ends_with_the_last(recorded, desk):
    """A STRUCTURE HELD WHOLE IS ONE INSTRUMENT, and what its legs pay is its own. Every leg's
    payment reaches the structure holding it, keyed as the book's own diary keys the leg so a
    settlement filed against it is placed; a structure closes on its LAST leg's day, its basis
    released there, and rolls off the positions once every leg has paid, while one with a leg still
    to pay stands. A leg restruck makes the structure another, and the leg it left as it was is paid
    once, to the structure that held it when it fell due, in any window over the restrike.

    Killing mutations: the legs' rows left with the legs; a structure's last day taken as its
    first leg's; a structure rolled off once any leg has expired; a marks job's own units not read
    as the structures holding the legs; a restruck structure read in one compile with the one it
    replaced, which pays the restruck one 0.00 for the leg they share where 700,000.00; a movement
    against that leg weighed by the structure restruck away alone, which names it nobody's.
    """
    designated(recorded, fixings=False)
    booked(PAIR, 1.0, 'EXEC-PAIR', BOOK + '/Rates', 3_000_000.0)
    booked(DONE, 1.0, 'EXEC-DONE', BOOK + '/Rates', 1_800_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    booked(RESTRUCK, 1.0, 'EXEC-RE', BOOK + '/FX', 1_100_000.0)
    for leg, day in (('LEG-A', '2024-06-30'), ('LEG-C', '2024-06-30'), ('LEG-D', '2024-07-01')):
        settle({'subject': due(leg, day)['key'], 'amount': LEGS[leg]['Amount'], 'asset': 'ZAR',
                'kind': 'payment', 'reference': 'PAY-' + leg, 'value_date': day})
    assert {name: row['expired'] for name, row in held().items()} == {
        'PAIR': None, 'DONE': None, 'RESTRUCK': None}, 'a leg is still paying today'
    replaced = instrument_of('RESTRUCK')
    restruck = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': held()['RESTRUCK']['deal_paths'][0] + '/1',
        'fields': {'Amount': 25_000.0}, 'reference': 'LEG-F'}), headers=JSON).json()
    assert restruck['written'] is True, restruck
    closed_and_marked()

    first = between('2024-06-28', '2024-07-01')
    assert first['complete'] is True and first['unknown'] == [], first['unknown']
    pair, done = (keyed(first)[(instrument_of(name), BOOK + '/Rates')] for name in ('PAIR', 'DONE'))
    assert pair['value_start'] == pytest.approx(
        unit(LEGS['LEG-A'], START, 18.5) + unit(LEGS['LEG-B'], START, 18.5), rel=1e-12)
    assert pair['value_end'] == pytest.approx(unit(LEGS['LEG-B'], END, 18.0), rel=1e-12)
    assert pair['payments'] == pytest.approx(100_000.0 * 18.5), "its leg's payment is its own"
    assert done['value_end'] == 0.0, 'its last leg paid on its last day'
    assert done['payments'] == pytest.approx(70_000.0 * 18.5 + 30_000.0 * 18.0)
    assert done['realised'] == pytest.approx(done['payments'] - 1_800_000.0), \
        'its basis released there'

    rolled(desk, THIRD, 17.5)
    settle({'subject': due('LEG-E', '2024-07-02')['key'], 'amount': 40_000.0, 'asset': 'ZAR',
            'kind': 'payment', 'reference': 'PAY-LEG-E', 'value_date': '2024-07-02'})
    closed_and_marked()
    standing = held()
    assert 'DONE' not in standing, 'every leg paid, it has rolled off'
    assert standing['PAIR']['expired'] is None, 'a leg still to pay'
    second, both = between('2024-07-01', '2024-07-02'), between('2024-06-28', '2024-07-02')
    assert (instrument_of('DONE'), BOOK + '/Rates') not in keyed(second)
    after = (instrument_of('RESTRUCK'), BOOK + '/FX')
    assert keyed(second)[after]['payments'] == pytest.approx(40_000.0 * 17.5)
    assert both['complete'] is True and both['unknown'] == [], both['unknown']
    summed(both, [first, second], (replaced, BOOK + '/FX'), after)


#: A book written before its record, under the client's set: a cashflow paying inside the first
#: window, one paying in two years and a structure of two, with what each was done at.
LEGACY = (cashflow('CF-L1', 100_000.0, pd.Timestamp('2024-06-30')),
          cashflow('CF-L2', 400_000.0, START + pd.DateOffset(years=2)),
          structure('ST-L', [cashflow('LEG-L1', 60_000.0, START + pd.DateOffset(years=1)),
                             cashflow('LEG-L2', 30_000.0, START + pd.DateOffset(years=2))]))
DONE_AT = {'CF-L1': 1_850_000.0, 'CF-L2': 6_500_000.0, 'ST-L': 1_400_000.0}


def test_a_book_written_before_its_record_is_taken_on_as_if_it_were_booked(recorded, minted, desk,
                                                                           tmp_path, monkeypatch):
    """THE TAKE-ON. A book file whose deals nobody booked - written before its record, or landed by
    another system - prices each as written and stands outside the P&L; reconcile names each, a
    structure whole, and a fill of one under each node, its own reference the execution and its
    price what it was done at, takes it on: `Calc` keeps every byte, so the risk's etag does not
    move, and a take-on sent again files nothing. From then on the book is the one booked natively:
    every fill the same but its ticket's plan, and the diary, the positions, two marked closes'
    P&L with its explain, and the risk once a taken-on deal is closed, the same to the byte. The
    close files -1 and the compile nets the deal to nothing rather than writing its mirror.

    Killing mutations: reconcile answering an unpinned file nothing to compare, which names no
    node to take on; reconcile walking through a container nobody booked, which names the
    structure's two legs for the take-on in place of the structure; a take-on sent again answered
    as an `add` sent again, the file said to take back a node it never lost, which 500s; and the
    fill writing no pin, which leaves reconcile's counts null.
    """
    def risk():
        answer = CLIENT.get('/book/risk')
        assert answer.status_code == 200, answer.text
        # the positions are what a take-on adds; the numbers are the book's
        return {key: value for key, value in answer.json().items() if key != 'per_position'}

    def carried(path):
        """What a book makes of the days after its deals stand on the record, and of a close."""
        closed_and_marked()
        rolled(path, END, 18.0)
        settle({'subject': due('CF-L1', '2024-06-30')['key'], 'amount': 100_000.0,
                'asset': 'ZAR', 'kind': 'payment', 'reference': 'PAY-L1',
                'value_date': '2024-06-30'})
        closed_and_marked()
        answer = {'pnl': between('2024-06-28', '2024-07-01', explain=True),
                  'diary': CLIENT.get('/book/diary').json()['rows'],
                  'positions': sorted((row['reference'], row['quantity'], row['agreement'],
                                       row['portfolio'], row['deal_paths'])
                                      for row in held().values()),
                  'fills': [{field: value for field, value in fill.items() if field != 'ticket'}
                            for fill in fills(home)],
                  'open': risk()['mtm']}
        booked(LEGACY[1], -1.0, 'EXEC-CLOSE', BOOK, DONE_AT['CF-L2'])
        answer['closed'] = {field: value for field, value in risk().items()
                            if field not in ('as_of', 'etag')}
        return answer

    home = recorded
    designated(home, fixings=False)
    body = json.loads(desk.read_text())
    body['Calc']['Deals']['Deals']['Children'][0]['Children'] = json.loads(dump([dict(
        {'Instrument': {'.Deal': {key: value for key, value in deal.items() if key != 'Children'}}},
        **({'Children': deal['Children']} if 'Children' in deal else {})) for deal in LEGACY]))
    desk.write_text(json.dumps(body, indent=2), newline='\n')
    unbooked = risk()
    named = sorted(CLIENT.get('/book/reconcile').json()['in_file_not_in_record'],
                   key=lambda row: row['deal_path'])
    assert [(row['reference'], row['deal_path']) for row in named] == [
        ('CF-L1', '0/0'), ('CF-L2', '0/1'), ('ST-L', '0/2')], 'a structure is named whole'

    binding.configure(base_url='http://testserver', session=CLIENT)
    try:
        for row in named:
            stated = dict(deal_path=row['deal_path'], reference=row['reference'], quantity=1.0,
                          execution_reference=row['reference'], portfolio=BOOK,
                          price=DONE_AT[row['reference']])
            taken = binding.book_deal(**stated) if row['reference'] == 'ST-L' else CLIENT.post(
                '/book/deals', content=dump(dict(stated, action='fill')), headers=JSON).json()
            assert taken['written'] is True and taken['recorded']['lsn'], taken
    finally:
        binding.SERVICE = None
    at = head(home)
    again = CLIENT.post('/book/deals', content=dump(dict(stated, action='fill')), headers=JSON)
    assert again.status_code == 200 and again.json()['written'] is False, again.text
    assert again.json()['booked']['deal_path'] == '0/2' and head(home) == at
    assert risk() == unbooked, 'the take-on moved a number'
    clean = CLIENT.get('/book/reconcile').json()
    assert clean['in_file_not_in_record'] == clean['in_record_not_in_file'] == []
    assert clean['positions_behind'] == 0
    migrated = carried(desk)

    native = tmp_path / 'native'
    shutil.copytree(str(minted), str(native / 'spine'))
    monkeypatch.setenv('DV_SPINE_HOME', str(native / 'spine'))
    home = native / 'spine'
    body['Calc']['Deals']['Deals']['Children'][0]['Children'] = []
    (native / 'book.json').write_text(json.dumps(body, indent=2), newline='\n')
    service.BOOK = service.Book(str(native / 'book.json'))
    designated(home, fixings=False)
    for deal in LEGACY:
        booked(deal, 1.0, deal['Reference'], BOOK, DONE_AT[deal['Reference']])
    assert risk()['etag'] == unbooked['etag'], 'booked natively, the book prices the same'
    booked_natively = carried(native / 'book.json')

    assert migrated == booked_natively
    assert migrated['pnl']['complete'] is True and len(migrated['pnl']['rows']) == 3
    assert [row[:2] for row in migrated['positions']] == [('CF-L2', 1.0), ('ST-L', 1.0)], \
        'CF-L1 paid on its day and rolled off'
    assert migrated['closed']['mtm'] == pytest.approx(
        migrated['open'] - unit(LEGACY[1], END, 18.0), rel=1e-12), 'closed, not mirrored'


#: A structure over a rand swap's floating leg and a cashflow.
FLOATING = structure('ST-2', [seasoned('ST2-SW'),
                              cashflow('ST2-CF', 70_000.0, pd.Timestamp('2026-06-30'))])


def test_a_leg_settled_late_is_its_structure_s_and_money_nobody_held_is_named(recorded, desk):
    """WHAT A LEG PAYS IS ITS STRUCTURE'S, late or not. A structure over a floating swap and a
    cashflow has its swap's coupon marked settled with nothing moved at its close, and the money
    filed two windows later, after the book's diary has dropped the row: the earlier diary it is
    found in maps the leg to the structure holding it, so the money is the structure's. And a swap
    bought and sold again on the day its coupon falls due, with a settlement saying the book
    received it, is named as money no position here held when it fell due - its holder at the day's
    end is somebody else - not shared as a position netting to nothing.

    Killing mutations: the leg the look-back finds left unmapped; a movement nobody held read as a
    flat net in the window's payments, which names it a second time as money of positions netting
    to nothing.
    """
    designated(recorded, indices=(RAND,))
    for day in ('2024-04-01', '2024-07-01'):
        observe(recorded, 0.02, index=RAND, date=pd.Timestamp(day))
    booked(FLOATING, 2.0, 'EXEC-ST2', BOOK + '/FX', 0.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    booked(seasoned('SW-CUM'), 1.0, 'EXEC-CUM', BOOK + '/Rates', 0.0)
    coupon = due('SW-CUM', '2024-07-01', 'FloatCashflows')['key']
    booked(seasoned('SW-CUM'), -1.0, 'EXEC-CUM2', BOOK + '/Rates', 0.0)
    settle({'subject': coupon, 'amount': 5_000.0,
            'asset': 'ZAR', 'kind': 'payment', 'reference': 'PAY-CUM', 'value_date': '2024-07-01'})
    leg = due('ST2-SW', '2024-07-01', 'FloatCashflows')['key']
    settle({'subject': leg})
    closed_and_marked()
    rolled(desk, THIRD, 18.0)
    closed_and_marked()
    rolled(desk, FOURTH, 18.0)
    settle({'subject': leg, 'amount': 10_000.0, 'asset': 'ZAR', 'kind': 'payment',
            'reference': 'PAY-ST2', 'value_date': '2024-07-01'})
    closed_and_marked()

    first, late = between('2024-06-28', '2024-07-01'), between('2024-07-02', '2024-07-03')
    assert first['unknown'] == [{'instrument': instrument_of('SW-CUM'), 'what': 'settlement '
                                 'PAY-CUM moved a payment no position held when it fell due'}]
    assert late['complete'] is True and late['unknown'] == [], late['unknown']
    assert keyed(late)[(instrument_of('ST-2'), BOOK + '/FX')]['payments'] == pytest.approx(
        10_000.0 * 18.0), "the leg's late money is its structure's"


#: The digital again, struck on a surface ticked in on the second marked day and paying on the
#: third, and once more paying that day; and a strip bought beside it, paying on the third and a
#: year on.
TICKED = dict(BINARY, Reference='EQ-NEW', Expiry_Date=THIRD, Settlement_Date=THIRD)
TODAY = dict(BINARY, Reference='EQ-DAY', Expiry_Date=END, Settlement_Date=END)
BESIDE = dict(STRIP_COUPONS, Reference='CFL-NEW', Cashflows={'Items': [
    {'Payment_Date': THIRD, 'Fixed_Amount': 100_000.0},
    {'Payment_Date': pd.Timestamp('2025-06-30'), 'Fixed_Amount': 100_000.0}]})


def test_a_trade_is_read_on_the_market_it_was_done_on(recorded, desk):
    """A TRADE IS READ ON THE MARKET IT WAS DONE ON. A digital booked on the second marked day, on
    a surface ticked in that morning, expiring and paying 10,000 on the third, and a strip bought
    beside it paying 100,000 rand on the third: the window over all three days reads their rows off
    the marks after they traded, so the digital closes on its last day, its 5,000 premium released,
    and realises 10,000 - 5,000, the strip is paid 100,000 x 18.0, and each sums to its days. One
    paying 10,000 that same day, read live before any marks follow, is read on the book as it
    stands and realises 10,000 - 5,000 too.

    Killing mutations: every unit read off the window's start, whose market has no surface, which
    leaves the digital no rows - its basis never released and its payoff money no diary announces;
    a unit traded in the window read off the window's end, past the strip's coupon; and one traded
    after the last marks read off the start's, which leaves the live digital no rows.
    """
    designated(recorded)
    body = json.loads(desk.read_text())
    factors = body['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    surface = factors.pop('EquityPriceVol.EQ')
    desk.write_text(json.dumps(body, indent=2), newline='\n')
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    body = json.loads(desk.read_text())
    body['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'EquityPriceVol.EQ'] = surface
    desk.write_text(json.dumps(body, indent=2), newline='\n')
    booked(TICKED, 1.0, 'EXEC-T', BOOK + '/FX', 5_000.0)
    booked(BESIDE, 1.0, 'EXEC-L', BOOK + '/FX', 1_700_000.0)
    booked(TODAY, 1.0, 'EXEC-D', BOOK + '/FX', 5_000.0)
    observe(recorded, 104.0, index=INDEX, date=END)
    settle({'subject': due('EQ-DAY', '2024-07-01')['key'], 'amount': 10_000.0, 'asset': 'USD',
            'kind': 'payment', 'reference': 'PAY-D', 'value_date': '2024-07-01'})
    live = keyed(between('2024-06-28'))[(instrument_of('EQ-DAY'), BOOK + '/FX')]
    assert (live['payments'], live['realised']) == (10_000.0, 10_000.0 - 5_000.0), 'read live'
    closed_and_marked()

    rolled(desk, THIRD, 18.0)
    observe(recorded, 104.0, index=INDEX, date=THIRD)
    settle({'subject': due('EQ-NEW', '2024-07-02')['key'], 'amount': 10_000.0, 'asset': 'USD',
            'kind': 'payment', 'reference': 'PAY-T', 'value_date': '2024-07-02'})
    settle({'subject': due('CFL-NEW', '2024-07-02')['key']})
    closed_and_marked()
    rolled(desk, FOURTH, 18.0)
    closed_and_marked()

    days = [between(*window) for window in (('2024-06-28', '2024-07-01'),
                                            ('2024-07-01', '2024-07-02'),
                                            ('2024-07-02', '2024-07-03'))]
    whole = between('2024-06-28', '2024-07-03')
    assert whole['complete'] is True and whole['unknown'] == [], whole['unknown']
    digital, strip = ((instrument_of(name), BOOK + '/FX') for name in ('EQ-NEW', 'CFL-NEW'))
    assert (tuple(keyed(whole)[digital][figure] for figure in ('value_end', 'payments',
                                                               'realised')),
            keyed(whole)[strip]['payments']) == ((0.0, 10_000.0, 10_000.0 - 5_000.0),
                                                 pytest.approx(100_000.0 * 18.0))
    summed(whole, days, digital, strip)


def test_a_settlement_eight_business_days_late_is_matched_to_the_row_it_settles(recorded, desk):
    """A LATE SETTLEMENT IS MATCHED HOWEVER LATE. A strip's coupon of 100,000 rand on the second
    marked day is marked settled with nothing moved at its close, the book is marked every business
    day after, and the money - 99,000, value dated eight business days on - is filed that day,
    after seven marks' diaries have dropped the row the strip, still live, no longer pays: it is
    looked for back to the marks of the day it fell due, so the day it lands in and a window
    reaching back over it read complete, the 1,000 short a break against the row's determined
    amount.

    Killing mutation: the look-back capped at a business week of marks, which names the settlement
    on both windows as one no diary announces and breaks nothing.
    """
    designated(recorded, fixings=False)
    booked(BESIDE, 1.0, 'EXEC-W', BOOK + '/FX', 0.0)
    closed_and_marked()
    rolled(desk, THIRD, 18.0)
    key = due('CFL-NEW', '2024-07-02')['key']
    settle({'subject': key})
    closed_and_marked()
    late = pd.bdate_range(FOURTH, periods=8)
    for day in late:
        rolled(desk, day, 18.0)
        if day == late[-1]:
            settle({'subject': key, 'amount': 99_000.0, 'asset': 'ZAR', 'kind': 'payment',
                    'reference': 'PAY-W', 'value_date': '2024-07-12'})
        closed_and_marked()

    short = [{'key': key, 'instrument': instrument_of('CFL-NEW'), 'determined': 100_000.0,
              'currency': 'ZAR', 'settled': 99_000.0, 'asset': 'ZAR', 'difference': -1_000.0,
              'reference': 'PAY-W', 'value_date': '2024-07-12'}]
    for window in (('2024-07-11', '2024-07-12'), ('2024-07-10', '2024-07-12')):
        answer = between(*window)
        assert answer['complete'] is True and answer['unknown'] == [], (window, answer['unknown'])
        assert answer['breaks'] == short, (window, answer['breaks'])


#: A cashflow bought for a rand premium, one paying rand on the third day, and the figures a P&L
#: answers with beside its rows.
PREMIUM_PAID = cashflow('CF-PREM', 300_000.0, START + pd.DateOffset(years=1))
PAYS_THIRD = cashflow('CF-DUE', 40_000.0, THIRD)
ANSWERED = ('rows', 'total', 'unknown', 'breaks', 'complete')


def struck(day):
    answer = CLIENT.post('/book/settlements', json={'due_before': day})
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_a_premium_announced_and_settled_moves_no_figure_of_the_p_and_l(recorded, desk):
    """THE CONSIDERATION IS COUNTED ONCE, AT THE FILL. A cashflow bought on the second day for a
    rand premium settling on the third is announced by the diary, and that day's close passes it;
    the window it was traded in counts it under `premiums` at the price crossed at the booking's
    rate, and pays it nothing. On the third day the close names it unsettled, and the P&L read
    live there is the same, row by row, before it settles and after it settles as a `premium`;
    the day's window, closed once it has, names nothing unknown and counts no premium or payment
    on it.

    THE SETTLEMENT FILE INSTRUCTS IT. Struck for the third day it carries the premium beside the
    rand coupon due that day, each row with its kind, and their sum under ZAR; struck for the day
    before it carries neither, and the first day's premiums, booked with no value date, never. The
    P&L read after the strike is the one read before it and the worklist still waits on both; each
    row filed back under its own key and kind clears the worklist and leaves the file.

    Killing mutations: the premium's settlement filed as a payment, which the P&L reads as money
    against a payment no diary of its own announces; the exporter keeping payments alone, or the
    verb handing it the compile without the premiums; the row's kind left off or read as a
    payment; a settled premium instructed again; an undated premium taken as due on every day;
    the cutoff waived for a premium; and the export settling what it instructs.
    """
    designated(recorded, fixings=False, processes=('pnl', 'settlement_export'))
    price = 266_539.62
    booked(LONG, 1.0, 'EXEC-A', BOOK, 17_800_000.0)
    booked(PAYS_THIRD, 1.0, 'EXEC-DUE', BOOK, 720_000.0)
    closed_and_marked()
    rolled(desk, END, 18.0)
    booked(PREMIUM_PAID, 1.0, 'EXEC-PREM', BOOK, price, 'ZAR', value_date='2024-07-02')
    (row,) = [row for row in CLIENT.get('/book/diary').json()['rows']
              if row['kind'] == verbs.PREMIUM and row['leg'] == 'EXEC-PREM']
    assert (row['amount'], row['currency'], row['due_date'], row['state']) == (
        -price, 'ZAR', '2024-07-02', 'due')
    closed_and_marked()

    traded = between('2024-06-28', '2024-07-01')
    assert traded['complete'] is True and traded['unknown'] == []
    bought = keyed(traded)[(instrument_of('CF-PREM'), BOOK)]
    assert bought['premiums'] == pytest.approx(-price * 18.0) and bought['payments'] == 0.0
    assert bought['pnl'] == pytest.approx(bought['value_end'] + bought['premiums'], rel=1e-12)

    rolled(desk, THIRD, 18.0)
    waiting = CLIENT.get('/book/close/check', params={'date': '2024-07-02'}).json()
    assert waiting['legal'] is True and 'EXEC-PREM' in [
        entry['leg'] for entry in waiting['unsettled']], waiting
    unsettled = CLIENT.get('/book/pnl').json()
    filed, coupon = struck('2024-07-02'), due('CF-DUE', '2024-07-02')
    assert CLIENT.get('/book/pnl').json() == unsettled, 'striking the file moved the P&L'
    assert [(entry['kind'], entry['key'], entry['amount'], entry['currency'], entry['due_date'])
            for entry in filed['rows']] == [
        (verbs.PAYMENT, coupon['key'], 40_000.0, 'ZAR', '2024-07-02'),
        (verbs.PREMIUM, row['key'], -price, 'ZAR', '2024-07-02')]
    assert filed['totals'] == {'ZAR': pytest.approx(40_000.0 - price, rel=1e-15)}
    assert struck('2024-07-01')['rows'] == [], 'a file struck for the day before carried them'
    assert [entry['due_date'] for entry in CLIENT.get('/book/diary').json()['rows']
            if entry['kind'] == verbs.PREMIUM and entry['leg'] != 'EXEC-PREM'] == [None, None]
    assert [(entry['kind'], entry['key']) for entry in worklist()['payments']] == [
        (entry['kind'], entry['key']) for entry in filed['rows']], 'the strike settled something'
    for number, entry in enumerate(filed['rows']):
        settle({'subject': entry['key'], 'amount': entry['amount'], 'asset': entry['currency'],
                'kind': entry['kind'], 'reference': 'SET-{}'.format(number),
                'value_date': entry['due_date']})
    assert worklist()['payments'] == [] and struck('2024-07-02')['rows'] == []
    settled = CLIENT.get('/book/pnl').json()
    assert {name: settled[name] for name in ANSWERED} == {
        name: unsettled[name] for name in ANSWERED}, 'settling the premium moved the P&L'
    assert unsettled['complete'] is True and unsettled['unknown'] == []

    closed_and_marked()
    assert between('2024-06-28', '2024-07-01') == traded, 'a day struck never moves'
    third = between('2024-07-01', '2024-07-02')
    assert third['complete'] is True and third['unknown'] == [] and third['breaks'] == []
    held_on = keyed(third)[(instrument_of('CF-PREM'), BOOK)]
    assert (held_on['premiums'], held_on['payments'], held_on['fees']) == (0.0, 0.0, 0.0)


def test_a_premium_settled_short_or_past_its_amount_is_a_break_and_moves_no_figure(recorded,
                                                                                   desk):
    """A PREMIUM IS JUDGED AS EVERY ROW A SETTLEMENT CLEARS. The bank sells three cashflows on the
    second day, each for a premium of 55,254.48 rand settling on the third, and the clients pay one
    whole, one 254.48 short and one 100 past it. The third day's window lists the two as breaks,
    each `difference` what was settled less the premium, and not the one paid whole; the P&L read
    live before they settle is the one read after, row by row and in total.

    Killing mutation: the settlements judged where their kind is `payment` alone, which reads a
    premium paid short as settled.
    """
    designated(recorded, fixings=False, processes=('pnl', 'settlement_export'))
    booked(LONG, 1.0, 'EXEC-A', BOOK, 17_800_000.0)
    closed_and_marked()
    rolled(desk, END, 18.0)
    paid = {'EXEC-WHOLE': 55_254.48, 'EXEC-SHORT': 55_000.0, 'EXEC-PAST': 55_354.48}
    for execution in paid:
        booked(cashflow('CF-' + execution, 300_000.0, START + pd.DateOffset(years=1)), -1.0,
               execution, BOOK, 55_254.48, 'ZAR', value_date='2024-07-02')
    closed_and_marked()
    rolled(desk, THIRD, 18.0)
    unsettled = CLIENT.get('/book/pnl').json()
    rows = {row['leg']: row for row in CLIENT.get('/book/diary').json()['rows']
            if row['kind'] == verbs.PREMIUM and row['leg'] in paid}
    for execution, amount in paid.items():
        settle({'subject': rows[execution]['key'], 'amount': amount, 'asset': 'ZAR',
                'kind': verbs.PREMIUM, 'reference': 'SET-' + execution, 'value_date': '2024-07-02'})
    settled = CLIENT.get('/book/pnl').json()
    assert (settled['rows'], settled['total']) == (unsettled['rows'], unsettled['total'])

    closed_and_marked()
    third = between('2024-07-01', '2024-07-02')
    assert third['complete'] is True and third['unknown'] == [], third['unknown']
    assert sorted((entry['reference'], entry['determined'], entry['settled'], entry['asset'],
                   entry['difference']) for entry in third['breaks']) == [
        ('SET-EXEC-PAST', 55_254.48, 55_354.48, 'ZAR', 100.0),
        ('SET-EXEC-SHORT', 55_254.48, 55_000.0, 'ZAR', -254.48)], third['breaks']


def test_a_settlement_row_names_its_trade_its_client_and_who_pays_whom(recorded, desk):
    """A SETTLEMENT FILE READS AS A PAYMENTS DESK READS IT. Struck for the third day, the coupon the
    bank receives and the premium it pays each name the trade's reference, the counterparty of its
    netting set, that client's declared name and who pays whom, as the diary's rows read them, and
    the totals stand as they did. The strip says the premium's fill in the same words.

    Killing mutations: the direction read off the sign the wrong way round (`verbs.direction`);
    the client left as its identifier where a name is declared (`announced`).
    """
    designated(recorded, fixings=False, processes=('pnl', 'settlement_export'))
    spine.declare_entity('CPTY_A', 'Client A Ltd')
    price = 266_539.62
    booked(PAYS_THIRD, 1.0, 'EXEC-DUE', BOOK)
    booked(PREMIUM_PAID, 1.0, 'EXEC-PREM', BOOK, price, 'ZAR', value_date='2024-07-02')
    closed()
    rolled(desk, THIRD, 18.0)
    filed = struck('2024-07-02')
    assert [(row['kind'], row['reference'], row['counterparty'], row['client'], row['direction'],
             row['amount']) for row in filed['rows']] == [
        (verbs.PAYMENT, 'CF-DUE', 'CPTY_A', 'Client A Ltd', verbs.RECEIVES, 40_000.0),
        (verbs.PREMIUM, 'CF-PREM', 'CPTY_A', 'Client A Ltd', verbs.PAYS, -price)]
    assert filed['totals'] == {'ZAR': pytest.approx(40_000.0 - price, rel=1e-15)}
    assert [row['summary'] for row in CLIENT.get('/book/activity').json()['rows']
            if row['event_type'] == 'fill' and row['summary'].endswith('EXEC-PREM')] == [
        'booked CF-PREM for Client A Ltd under {}, the bank pays the client 266,539.62 ZAR, '
        'execution EXEC-PREM'.format(CLIENT_SET)]


def test_a_seat_that_does_not_settle_reads_the_week_ahead_and_is_told_who_strikes_the_file(
        recorded, desk):
    """THE WEEK AHEAD IS A READ, THE FILE AN ACT. A seat holding `book` and no `settle` reads the
    diary due on or before a week past the book's day - the coupon the bank receives, its client
    and which way it moves - and its view says at the book that it does not strike the settlement
    file and which seat does, while the settling seat's says nothing and that seat strikes it.

    Killing mutation: the strike left out of a seat's view (`book_seat`), which leaves a screen
    offering a control the verb refuses.
    """
    designated(recorded, fixings=False, processes=('pnl', 'settlement_export'))
    spine.declare_entity('CPTY_A', 'Client A Ltd')
    booked(PAYS_THIRD, 1.0, 'EXEC-WEEK', BOOK)
    closed()
    log = SpineLog(recorded)
    try:
        blob = log.store.put(canonical_document({'grants': [
            {'subject': ACTOR, 'verb': verb, 'book': '*'} for verb in ('book', 'validate')] + [
            {'subject': SETTLER, 'verb': 'settle', 'book': '*'}], 'read': []}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob}, actor=ACTOR,
                   blob_refs=(blob,))
    finally:
        log.close()
    week = CLIENT.get('/book/diary', params={'due_before': '2024-07-05', 'actor': ACTOR}).json()
    assert [(row['reference'], row['due_date'], row['direction'], row['client'], row['amount'])
            for row in week['rows'] if row['kind'] == verbs.PAYMENT] == [
        ('CF-DUE', '2024-07-02', verbs.RECEIVES, 'Client A Ltd', 40_000.0)]

    def strikes(seat):
        return CLIENT.get('/book/seat', params={'actor': seat}).json()['may'][
            service.EXPORT][BOOK]

    assert strikes(ACTOR) == ('this seat does not strike the settlement file: a seat holding '
                              'settle over {} does'.format(BOOK))
    assert strikes(SETTLER) is None
    struck = CLIENT.post('/book/settlements', json={'due_before': '2024-07-02', 'actor': SETTLER})
    assert struck.status_code == 200 and struck.json()['count'] == 1, struck.text


PAYING = cashflow('CF-G', 100_000.0, END)
DUE_MONDAY = cashflow('CF-J', 10_000.0, END)


def test_an_amendment_restrikes_the_position_from_the_start_of_its_day(recorded, desk):
    """AN AMENDMENT RESTRIKES THE TRADE FROM THE START OF ITS DAY. A cashflow restruck on the
    morning it pays pays on the terms it became - the payment the book's diary and its settlement
    file announce - and the old terms pay nothing; a restructuring fee on the new terms, dated
    before the day they were struck, falls to the position holding them when it was filed; and the
    month is the sum of its days. A fee dated forward is placed and rated as the record stood when
    it was filed, and its restatement takes back what it placed, where and at what it placed it, so
    neither a position unwound before its date nor the close of that date moves the day it landed
    in; closes restated after their day move no day struck on them; and a day is marked on its own
    close and no other.

    Killing mutations: the amended terms left out of the window's diary; what was held read at the
    window's start, blind to the amendment; the amendment read as that day's trading, the old terms
    paid; a movement rated at the close standing at the end of the window being read; a payment
    the diary determines rated at the latest marks, or at the marks after its day; a fee placed by
    its value date where that is after its filing; a restatement taken back as of the correction;
    marks taken on another day's close.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    booked(LONG, 1.0, 'EXEC-A2', BOOK + '/FX', 17_800_000.0)
    booked(PAYING, 1.0, 'EXEC-G', BOOK + '/Rates', 1_850_000.0)
    booked(DUE_MONDAY, 1.0, 'EXEC-J', BOOK + '/Rates', 185_000.0)
    booked(EXPIRING, 2.0, 'EXEC-P', BOOK + '/FX', 3_690_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    settle({'subject': due('CF-P', '2024-06-30')['key']})
    settle({'subject': due('CF-J', '2024-07-01')['key']})
    old = instrument_of('CF-G')
    amended = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': held()['CF-G']['deal_paths'][0],
        'fields': {'Amount': 150_000.0}, 'reference': 'CF-G'}), headers=JSON).json()
    assert amended['written'] is True, amended
    new = instrument_of('CF-G')
    settle({'subject': due('CF-G', '2024-07-01')['key']})
    settle({'subject': new, 'amount': -500.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-AM', 'value_date': '2024-06-29'})
    settle({'subject': instrument_of('CF-A'), 'amount': -1_000.0, 'asset': 'ZAR', 'kind': 'fee',
            'reference': 'FEE-FWD', 'value_date': '2024-07-02'})
    closed_and_marked()
    first = between('2024-06-28', '2024-07-01')

    rolled(desk, THIRD, 17.5)
    booked(LONG, -1.0, 'EXEC-A3', BOOK + '/FX', 17_400_000.0)
    settle({'subject': instrument_of('CF-A'), 'amount': -1_200.0, 'asset': 'ZAR', 'kind': 'fee',
            'reference': 'FEE-FWD', 'value_date': '2024-07-02'})
    closed('2024-06-28')
    closed('2024-07-01')
    refused = CLIENT.post('/book/marks', content=dump({'actor': ACTOR}), headers=JSON)
    assert refused.status_code == 422 and \
        'is for 2024-07-01 and the book stands at 2024-07-02' in refused.text, refused.text
    closed_and_marked()

    assert between('2024-06-28', '2024-07-01') == first, 'a day struck never moves'
    second, whole = between('2024-07-01', '2024-07-02'), between('2024-06-28', '2024-07-02')
    for answer in (first, second, whole):
        assert answer['complete'] is True and answer['unknown'] == [], answer['unknown']
    rows = keyed(first)
    assert rows[(new, BOOK + '/Rates')]['payments'] == pytest.approx(150_000.0 * 18.0), \
        'the payment the restruck terms make'
    assert rows[(old, BOOK + '/Rates')]['payments'] == 0.0, 'the old terms pay nothing that day'
    assert rows[(new, BOOK + '/Rates')]['fees'] == -500.0, 'dated before the terms it was for'
    assert [rows[(instrument_of('CF-A'), BOOK + part)]['fees'] for part in ('/Rates', '/FX')] == [
        -9_000.0, -9_000.0], 'dated forward: placed and rated as the record stood when filed'
    assert rows[(instrument_of('CF-P'), BOOK + '/FX')]['payments'] == pytest.approx(
        2 * 100_000.0 * 18.5)
    assert rows[(instrument_of('CF-J'), BOOK + '/Rates')]['payments'] == pytest.approx(
        10_000.0 * 18.0), "a marked day's payment at its own close, restated or not"
    assert [keyed(second)[(instrument_of('CF-A'), BOOK + part)]['fees'] for part in (
        '/Rates', '/FX')] == [9_000.0, -12_000.0], \
        'restated: what it placed taken back where and at what, the correction as filed'
    summed(whole, [first, second], *keyed(whole))


def test_a_read_to_now_leads_with_what_its_end_is_and_a_struck_window_says_nothing(recorded, desk):
    """A READ TO NOW SAYS FIRST WHAT ITS END IS - the book as it stands, valued now on the live
    market and recorded nowhere - and a window between two marked days, whose ends are marks,
    says no such thing.

    Killing mutation: the sentence left off a read to now, which reads its end as a close.
    """
    designated(recorded, fixings=False)
    booked(PAYING, 1.0, 'EXEC-G', BOOK + '/Rates', 1_850_000.0)
    closed_and_marked()
    rolled(desk, END, 18.0)
    closed_and_marked()
    now = CLIENT.get('/book/pnl').json()
    assert (list(now)[0], now['note'], now['end']['live']) == (
        'note', 'The end is the book as it stands now, on the live market, valued now and recorded '
        'nowhere, no close of its day declared or marked under it.', True)
    assert 'note' not in between('2024-06-28', '2024-07-01')


def test_a_row_says_whose_it_is_where_it_stands_and_which_restrike_it_is_one_end_of(recorded,
                                                                                      desk):
    """A P&L ROW SAYS WHOSE IT IS, WHERE IT STANDS AND WHAT RESTRUCK IT, none of which moves a
    figure: the name the record declares for its client, where its tickets stood at the end's
    marks - a rejected trade standing all the same, and the terms a restrike replaced closed,
    holding nothing, their clips' ticket now the restrike's - and on each end of a restrike in the
    window the reference of the other.

    Killing mutation: the restrike's two ends swapped, which says the terms replaced were restruck
    from the terms that replaced them.
    """
    designated(recorded, fixings=False)
    assert CLIENT.post('/book/entities', content=dump({'entity': 'CPTY_A', 'name': 'Acme Ltd'}),
                       headers=JSON).status_code == 200
    booked(PAYING, 1.0, 'EXEC-G', BOOK + '/Rates', 1_850_000.0)
    booked(LONG, 1.0, 'EXEC-R', BOOK + '/Rates', 17_800_000.0)
    assert CLIENT.post('/book/reject', json={'ticket': fills(recorded)[-1]['ticket'],
                                             'actor': SECOND, 'reason': 'over the limit'}
                       ).status_code == 200
    closed_and_marked()
    rolled(desk, END, 18.0)
    old = instrument_of('CF-G')
    amended = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': held()['CF-G']['deal_paths'][0],
        'fields': {'Amount': 150_000.0, 'Reference': 'CF-G2'}, 'reference': 'CF-G'}),
        headers=JSON).json()
    assert amended['written'] is True, amended
    closed_and_marked()
    rows = keyed(between('2024-06-28', '2024-07-01'))
    assert [tuple(rows[(address, BOOK + '/Rates')].get(key) for key in (
        'reference', 'client', 'status', 'restruck_to', 'restruck_from'))
        for address in (old, instrument_of('CF-G2'), instrument_of('CF-A'))] == [
        ('CF-G', 'Acme Ltd', 'closed', 'CF-G2', None),
        ('CF-G2', 'Acme Ltd', 'pending', None, 'CF-G'),
        ('CF-A', 'Acme Ltd', 'rejected', None, None)]


def test_a_restrike_day_pays_what_each_position_holds_at_its_end(recorded, desk):
    """A RESTRIKE DAY PAYS WHAT EACH POSITION HOLDS AT ITS END. A cashflow held twice in one
    portfolio and once in another, on the morning it pays half unwound in the first and bought again
    in the second, then restruck to half as much again: each is paid on what it holds at the end of
    the day on the terms it holds then, 1 x 150,000 x 18.0 and 2 x 150,000 x 18.0 - the unit sold
    that morning nothing, its price carrying the coupon, and the old terms nothing - and the day
    closes, the clips left on the old terms naming nothing.

    Killing mutations: the holding before the day read, which pays the old terms 2 and 1 x 100,000
    x 18.0 and the new nothing; and that holding kept where there was one, which pays the old terms
    it as well.
    """
    designated(recorded, fixings=False)
    booked(PAYING, 2.0, 'EXEC-G', BOOK + '/Rates', 3_700_000.0)
    booked(PAYING, 1.0, 'EXEC-G3', BOOK + '/FX', 1_850_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    old = instrument_of('CF-G')
    booked(PAYING, -1.0, 'EXEC-G2', BOOK + '/Rates', 1_800_000.0)
    booked(PAYING, 1.0, 'EXEC-G4', BOOK + '/FX', 1_800_000.0)
    amended = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': held()['CF-G']['deal_paths'][0],
        'fields': {'Amount': 150_000.0}, 'reference': 'CF-G'}), headers=JSON).json()
    assert amended['written'] is True, amended
    new = amended['recorded']['amended_to']
    for row in CLIENT.get('/book/diary').json()['rows']:
        if row['kind'] == 'payment' and row['due_date'] == '2024-07-01':
            settle({'subject': row['key']})
    closed_and_marked()

    window = between('2024-06-28', '2024-07-01')
    assert window['complete'] is True and window['unknown'] == [], window['unknown']
    assert [[keyed(window)[(instrument, BOOK + portfolio)]['payments'] for instrument in (
        old, new)] for portfolio in ('/Rates', '/FX')] == [
        [0.0, pytest.approx(150_000.0 * 18.0)], [0.0, pytest.approx(2 * 150_000.0 * 18.0)]]


DAYTRADE = cashflow('CF-E', 300_000.0, START + pd.DateOffset(years=1))
CLOSED = cashflow('CF-F', 200_000.0, START + pd.DateOffset(years=1))


def test_a_fee_falls_to_who_dealt_it_and_a_position_traded_to_nothing_is_worth_nothing(recorded,
                                                                                      desk):
    """A FEE FALLS TO WHOEVER DEALT IT. Brokerage dated the day a trade was done, when the trade
    was booked after that day's marks; a day trade's brokerage at T+1, beside a buy in another
    portfolio that day; the invoice for a position closed out the day before; and a custody fee on
    an instrument held long in one portfolio and short in another: each falls to the positions that
    traded what it was filed on - the day's trading, gross, else its holding, whatever its side,
    else what traded it on the record up to the fee - and none is lost. A position traded to
    nothing inside a longer window is worth nothing at its end, its P&L known, and only the new-deal
    split, which wants a mark the end does not carry, is not.

    Killing mutations: a fee nobody traded or held on its day dropped; a day's trading netted; a
    holding weighed by its sign; a position traded to nothing read as unknown at the end of a
    window its marks do not reach; the split counted against the window being complete; a total
    summing what it can.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    booked(LONG, -1.0, 'EXEC-A4', BOOK + '/Hedge', 17_900_000.0)
    booked(CLOSED, 1.0, 'EXEC-F', BOOK + '/Rates', 3_500_000.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    booked(NEW, 1.0, 'EXEC-B', BOOK + '/FX', 9_000_000.0)
    settle({'subject': instrument_of('CF-B'), 'amount': -250.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-A', 'value_date': '2024-06-28'})
    booked(CLOSED, -1.0, 'EXEC-F2', BOOK + '/Rates', 3_600_000.0)
    closed_and_marked()

    rolled(desk, THIRD, 17.5)
    booked(DAYTRADE, 1.0, 'EXEC-E1', BOOK + '/FX', 5_400_000.0)
    booked(DAYTRADE, -1.0, 'EXEC-E2', BOOK + '/FX', 5_410_000.0)
    booked(DAYTRADE, 1.0, 'EXEC-E3', BOOK + '/Rates', 5_405_000.0)
    settle({'subject': instrument_of('CF-E'), 'amount': -300.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-E', 'value_date': '2024-07-03'})
    settle({'subject': instrument_of('CF-F'), 'amount': -400.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-F', 'value_date': '2024-07-02'})
    settle({'subject': instrument_of('CF-A'), 'amount': -200.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-X', 'value_date': '2024-07-02'})
    closed_and_marked()

    first, second = between('2024-06-28', '2024-07-01'), between('2024-07-01', '2024-07-02')
    whole = between('2024-06-28', '2024-07-02')
    for answer in (first, second, whole):
        assert answer['complete'] is True and answer['unknown'] == [], answer['unknown']
    assert keyed(first)[(instrument_of('CF-B'), BOOK + '/FX')]['fees'] == -250.0
    assert [keyed(second)[(instrument_of('CF-E'), BOOK + part)]['fees'] for part in (
        '/FX', '/Rates')] == [pytest.approx(-200.0), pytest.approx(-100.0)], 'gross, not netted'
    assert keyed(second)[(instrument_of('CF-F'), BOOK + '/Rates')]['fees'] == -400.0
    assert [keyed(second)[(instrument_of('CF-A'), BOOK + part)]['fees'] for part in (
        '/Rates', '/Hedge')] == [-100.0, -100.0], 'held long and short alike'
    out = keyed(whole)[(instrument_of('CF-F'), BOOK + '/Rates')]
    assert (out['quantity_end'], out['value_end']) == (0.0, 0.0), 'traded to nothing'
    assert out['pnl'] == pytest.approx(3_600_000.0 - out['value_start'] - 400.0, rel=1e-12)
    assert (out['existing'], out['trading']) == (None, None), 'the split wants a mark at the end'
    assert whole['total']['existing'] is None and whole['total']['pnl'] is not None
    summed(whole, [first, second], *keyed(whole))


def test_an_expired_trade_the_file_lost_stands_until_it_settles(recorded, desk):
    """THE POSITIONS READ AN EXPIRY OFF THE RECORD'S OWN TERMS. The digital rolled past its
    expiry stands expired on its `Expiry_Date` and settling on its `Settlement_Date`; its node
    deleted from the file, it reads the same off the terms the record holds, with no path; and on
    its settlement day it rolls off. Another book's digital is not this book's to compile, and a
    box whose store lacks the lost terms names neither day of that row and answers the rest.

    Killing mutations: the expiries read off the file's diary alone, which leaves the deleted
    trade standing with no expiry for good; every book's positions compiled on this book's market;
    the terms read whether the store holds them or not, which refuses the whole read.
    """
    booked(BINARY, 1.0, 'EXEC-Q', BOOK + '/FX', 5_000.0)
    spine.book(json.loads(dump(dict(BINARY, Reference='EQ-OTHER'))), 1.0, 'CPTY_B', 'CLIENT_B',
               'EXEC-OTHER', book_name='another-desk')
    rolled(desk, END, 18.0)

    def standing():
        return {row['instrument']: row for row in CLIENT.get('/book/positions').json()[
            'positions']}

    digital = instrument_of('EQ-BIN')
    intact = standing()[digital]
    assert (intact['expired'], intact['settles']) == ('2024-06-30', '2024-07-02')
    assert [(row['expired'], row['settles']) for row in standing().values()
            if row['book'] == 'another-desk'] == [(None, None)]
    deleted = CLIENT.post('/book/deals', content=dump({
        'action': 'delete', 'deal_path': intact['deal_paths'][0], 'reference': 'EQ-BIN'}),
        headers=JSON).json()
    assert deleted['written'] is True, deleted
    assert standing()[digital] == dict(intact, deal_paths=[], reference=None, object=None)
    rolled(desk, THIRD, 17.5)
    assert digital not in standing(), 'on the day it settles it rolls off'
    (recorded / 'blobs' / digital[:2] / digital[2:4] / digital).unlink()
    assert standing()[digital] == dict(intact, deal_paths=[], reference=None, object=None,
                                       expired=None, settles=None)


def test_the_positions_compile_on_what_the_diary_reads_of_a_calculation_the_engine_refuses(
        recorded, desk):
    """THE DIARY NEEDS ONLY WHAT IT READS. A book whose `Calculation` states a `Greeks` setting the
    engine refuses still answers its positions and their expiries, the diary compiled on the base
    date and currency alone; a run of the book answers the refusal by name; and the calculation's
    other fields move no diary etag, its base date does.

    Killing mutations: the diary compiled on the book's whole `Calculation`, which refuses the
    diary once the book rolls under the Greeks setting; `diary_etag` stamping the whole block,
    which moves the etag when the Greeks setting does.
    """
    booked(BINARY, 1.0, 'EXEC-G', BOOK + '/FX', 5_000.0)
    rolled(desk, END, 18.0)
    etag = CLIENT.get('/book/diary').json()['etag']
    body = json.loads(desk.read_text())
    body['Calc']['Calculation']['Greeks'] = 'Yes'
    desk.write_text(json.dumps(body, indent=2), newline='\n')

    answer = CLIENT.get('/book/positions')
    assert answer.status_code == 200, answer.text
    assert [(row['expired'], row['settles']) for row in answer.json()['positions']] == [
        ('2024-06-30', '2024-07-02')]
    priced = drained(CLIENT.post('/book/price', content=dump({}), headers=JSON).json())
    assert (priced['status'], priced['error']) == (
        'error', "BaseValuation: Greeks is 'Yes', not one of All, First, No"), priced
    assert CLIENT.get('/book/diary').json()['etag'] == etag
    rolled(desk, THIRD, 18.0)
    assert CLIENT.get('/book/diary').json()['etag'] != etag


#: A cashflow paying inside the first window, bought after it paid.
LATE = cashflow('CF-H', 50_000.0, pd.Timestamp('2024-06-30'))


def test_money_nobody_can_place_is_named(recorded, desk):
    """NOTHING IS PLACED ON A GUESS. The same digital long and short in two portfolios with one
    client, and the same short cashflow held both ways with two: the cashflow's payment, which the
    diary determines, falls to each position by what it held, but the digital's payoff is two
    settlements against ONE row of positions netting to nothing - whose each is cannot be known, so
    it is named on the positions rather than dropped. A fee filed on an instrument the book never
    held falls to nobody, and money settled against a payment no position held when it fell due
    belongs to nobody here: each is named.

    Killing mutations: a payoff over a flat net dropped as nothing; a fee nobody holds dropped; a
    settlement nobody held dropped.
    """
    designated(recorded)
    with_set(desk, 'CLIENT_B', 'CPTY_B')
    booked(BINARY, 1.0, 'EXEC-Q/FX', BOOK + '/FX', 5_000.0)
    # the digital's row, read while the book holds it at a net
    payoff = due('EQ-BIN', '2024-07-02')['key']
    booked(BINARY, -1.0, 'EXEC-Q/Hedge', BOOK + '/Hedge', 5_000.0)
    for sign, parent, portfolio in ((1.0, CLIENT_SET, '/FX'), (-1.0, 'CLIENT_B', '/Hedge')):
        booked(EXPIRING, sign, 'EXEC-P' + portfolio, BOOK + portfolio, 1_845_000.0, parent=parent)
    closed_and_marked()

    rolled(desk, END, 18.0)
    settle({'subject': due('CF-P', '2024-06-30')['key']})
    observe(recorded, 104.0, index=INDEX, date=pd.Timestamp('2024-06-30'))
    settle({'subject': 'e' * 64, 'amount': -100.0, 'asset': 'USD', 'kind': 'fee',
            'reference': 'FEE-C', 'value_date': '2024-07-01'})
    closed_and_marked()

    rolled(desk, THIRD, 17.5)
    for amount, reference in ((10_000.0, 'PAY-A'), (-10_000.0, 'PAY-B')):
        settle({'subject': payoff, 'amount': amount, 'asset': 'USD', 'kind': 'payment',
                'reference': reference, 'value_date': '2024-07-02'})
    booked(LATE, 1.0, 'EXEC-H', BOOK + '/FX', 0.0)
    settle({'subject': due('CF-H', '2024-06-30')['key'], 'amount': 50_000.0, 'asset': 'ZAR',
            'kind': 'payment', 'reference': 'PAY-H', 'value_date': '2024-06-30'})
    closed_and_marked()

    first, second = between('2024-06-28', '2024-07-01'), between('2024-07-01', '2024-07-02')
    assert first['unknown'] == [
        {'instrument': 'e' * 64, 'what': 'fee FEE-C falls to no position - none under the book '
         'traded or held what it was filed on'}]
    assert [keyed(first)[(instrument_of('CF-P'), BOOK + part)]['payments'] for part in (
        '/FX', '/Hedge')] == [pytest.approx(100_000.0 * 18.5), pytest.approx(-100_000.0 * 18.5)]
    assert second['complete'] is False
    assert {'instrument': instrument_of('EQ-BIN'), 'what': 'settlement PAY-A moved a payment of '
            'positions netting to nothing, so whose it is is not known'} in second['unknown']
    assert [keyed(second)[(instrument_of('EQ-BIN'), BOOK + part)]['payments'] for part in (
        '/FX', '/Hedge')] == [None, None]
    assert {'instrument': instrument_of('CF-H'), 'what': 'settlement PAY-H moved a payment no '
            'position held when it fell due'} in second['unknown']


#: A cashflow paying on the second marked day.
PAID_END = cashflow('CF-S', 50_000.0, END)


def test_a_payment_is_shared_within_the_agreement_it_names(recorded, desk):
    """A SETTLEMENT NAMES ITS AGREEMENT. The same digital and the same cashflow are each bought from
    two clients under the agreements legal declared for them - one unit with the first in one
    portfolio, two with the second in another - so each payment is one key due under two
    agreements: the settlement file and the worklist carry a row per agreement naming its own, and
    a row leaves the worklist when its own agreement's payment lands. The cashflow, which the diary
    determines, settles under each agreement at that agreement's amount with no break. A payment
    against the digital's payoff naming no agreement is refused by name with nothing appended; the
    first client's 10,000 named under its agreement is its position's payment exactly and leaves
    the second's position unmoved, its payoff named unknown with nothing having settled it - where
    the share by holdings this replaces read 3,333.33 to the first and 6,666.67 to the second -
    until the second's own 20,000 lands on it. A fee named under the second agreement falls to its
    position alone, where the share by holdings put a third of it on the first.

    Killing mutations: the share left running beside the name (the cashflow's first settlement
    breaks, 50,000 against 150,000, and the digital's first position reads the 3,333.33 it shares);
    a row's state read off its key alone, or the agreement dropped on the way to the record (the
    second agreement's cashflow row leaves the worklist with the first's payment).
    """
    log = SpineLog(recorded)
    try:
        policy.declare(log, ACTOR, policy.TIERS_POLICY, {
            'tiers': [{'name': 'desk', 'four_eyes': True}],
            'designations': {'pnl': 'official', 'settlement_export': 'official'}})
        policy.declare(log, ACTOR, policy.FIXINGS_POLICY, {'sources': {INDEX: ['EXCHANGE']}})
    finally:
        log.close()
    agreed(CLIENT_SET, 'CPTY_A')
    agreed('CLIENT_B', 'CPTY_B')
    with_set(desk, 'CLIENT_B', 'CPTY_B')
    sets = ((CLIENT_SET, 1.0, '/FX'), ('CLIENT_B', 2.0, '/Hedge'))
    for agreement, units, portfolio in sets:
        booked(BINARY, units, 'EXEC-Q' + portfolio, BOOK + portfolio, 5_000.0, parent=agreement)
        booked(PAID_END, units, 'EXEC-S' + portfolio, BOOK + portfolio, 2_700.0,
               parent=agreement)
    closed_and_marked()

    rolled(desk, END, 18.0)
    observe(recorded, 104.0, index=INDEX, date=pd.Timestamp('2024-06-30'))
    filed = CLIENT.post('/book/settlements', json={'due_before': '2024-07-01'})
    assert filed.status_code == 200, filed.text
    instructed = [(row['agreement'], row['amount']) for row in filed.json()['rows']]
    assert sorted(instructed) == [(CLIENT_SET, 50_000.0), ('CLIENT_B', 100_000.0)]
    key = filed.json()['rows'][0]['key']

    def owed():
        return sorted((row['agreement'], row['amount'], row['currency'])
                      for row in worklist()['payments'])

    assert owed() == [(CLIENT_SET, 50_000.0, 'ZAR'), ('CLIENT_B', 100_000.0, 'ZAR')]
    for agreement, units, _ in sets:
        settle({'subject': key, 'amount': 50_000.0 * units, 'asset': 'ZAR', 'kind': 'payment',
                'reference': 'PAY-S-' + agreement, 'value_date': '2024-07-01',
                'agreement': agreement})
        assert owed() == [(CLIENT_SET, 50_000.0, 'ZAR'), ('CLIENT_B', 100_000.0, 'ZAR')][
            int(units):], 'a row left the worklist with another agreement\'s payment'
    closed_and_marked()
    assert between('2024-06-28', '2024-07-01')['breaks'] == []

    rolled(desk, THIRD, 17.5)
    payoff, digital = due('EQ-BIN', '2024-07-02')['key'], instrument_of('EQ-BIN')
    unnamed = {'subject': payoff, 'status': 'settled', 'actor': ACTOR, 'amount': 10_000.0,
               'asset': 'USD', 'kind': 'payment', 'reference': 'PAY-A', 'value_date': '2024-07-02'}
    head = SpineLog(recorded).head()[0]
    refused = CLIENT.post('/book/transition', content=dump(unnamed), headers=JSON)
    assert refused.status_code == 422 and 'names no agreement and its row is due under ' \
        'CLIENT_A, CLIENT_B' in refused.json()['detail'], refused.text
    assert SpineLog(recorded).head()[0] == head, 'a refused payment recorded something'
    settle(dict(unnamed, agreement=CLIENT_SET))
    live = between('2024-07-01')
    assert [keyed(live)[(digital, BOOK + part)]['payments'] for _, _, part in sets] == [
        pytest.approx(10_000.0, rel=1e-12), None]
    assert {'instrument': digital, 'what': 'the Settlement payment due 2024-07-02 is not '
            'determined and nothing settled it'} in live['unknown']
    settle(dict(unnamed, amount=20_000.0, reference='PAY-B', agreement='CLIENT_B'))
    settle(dict(unnamed, subject=digital, amount=-30.0, kind='fee', reference='FEE-B',
                agreement='CLIENT_B'))
    closed_and_marked()
    window = between('2024-07-01', '2024-07-02')
    assert [keyed(window)[(digital, BOOK + part)]['payments'] for _, _, part in sets] == [
        pytest.approx(10_000.0, rel=1e-12), pytest.approx(20_000.0, rel=1e-12)]
    assert [keyed(window)[(digital, BOOK + part)]['fees'] for _, _, part in sets] == [
        0.0, pytest.approx(-30.0, rel=1e-12)]
    assert window['breaks'] == [] and digital not in {row['instrument']
                                                      for row in window['unknown']}
    assert sorted((row['reference'], row['agreement']) for row in CLIENT.get(
        '/book/cash').json()['movements']) == [
        ('FEE-B', 'CLIENT_B'), ('PAY-A', CLIENT_SET), ('PAY-B', 'CLIENT_B'),
        ('PAY-S-CLIENT_A', CLIENT_SET), ('PAY-S-CLIENT_B', 'CLIENT_B')]


#: An FX forward maturing on the second marked day; the same forward as a leg of a structure
#: paying for two more years; and one maturing a day later that the desk closes out the day before.
FORWARD = {'Object': 'FXForwardDeal', 'Reference': 'FWD', 'Buy_Currency': 'USD',
           'Buy_Amount': 2_000_000.0, 'Buy_Discount_Rate': 'USD', 'Sell_Currency': 'ZAR',
           'Sell_Amount': 100_000.0, 'Sell_Discount_Rate': 'ZAR', 'Settlement_Date': END}
MIXED = structure('ST-F', [dict(FORWARD, Reference='FWD-LEG'),
                           cashflow('ST-F-CF', 50_000.0, pd.Timestamp('2026-06-30'))])
EARLY = dict(FORWARD, Reference='FWD-2', Settlement_Date=THIRD)


def test_a_forward_is_paid_the_legs_its_settlement_date_declares(recorded, desk):
    """A FORWARD SETTLES WHAT ITS TERMS STATE. Its settlement date declares the leg it receives in
    one currency and the leg it pays in the other, so the diary announces both, determined, and the
    day it settles is paid what it settles for - its own value that day, valued alone - held alone
    or as the leg of a structure still standing, that day's mark without it. One closed out the day
    before pays nothing, and no settlement of it is waited on.

    Killing mutations: the forward's legs undeclared, which closes it at nothing with no money in
    its place; the paid leg declared received.
    """
    designated(recorded, fixings=False)
    booked(FORWARD, 1.0, 'EXEC-FWD', BOOK + '/FX', 0.0)
    booked(MIXED, 1.0, 'EXEC-MIX', BOOK + '/FX', 1_000_000.0)
    booked(EARLY, 1.0, 'EXEC-F2', BOOK + '/FX', 0.0)
    closed_and_marked()

    rolled(desk, END, 18.0)
    booked(EARLY, -1.0, 'EXEC-F3', BOOK + '/FX', 180_000.0)
    for reference in ('FWD', 'FWD-LEG'):
        for leg in ('Buy_Amount', 'Sell_Amount'):
            settle({'subject': due(reference, '2024-07-01', leg)['key']})
    closed_and_marked()
    rolled(desk, THIRD, 17.5)
    closed_and_marked()

    first, whole = between('2024-06-28', '2024-07-01'), between('2024-06-28', '2024-07-02')
    for answer in (first, whole):
        assert answer['complete'] is True and answer['unknown'] == [], answer['unknown']
    settles = unit(FORWARD, END, 18.0)
    alone = keyed(first)[(instrument_of('FWD'), BOOK + '/FX')]
    assert alone['payments'] == pytest.approx(settles, rel=1e-9) and alone['value_end'] == 0.0
    held = keyed(first)[(instrument_of('ST-F'), BOOK + '/FX')]
    assert held['payments'] == pytest.approx(settles, rel=1e-9), "its leg's money is its own"
    assert held['value_end'] == pytest.approx(held['unit_end'] - settles, rel=1e-9)
    early = keyed(whole)[(instrument_of('FWD-2'), BOOK + '/FX')]
    assert (early['quantity_end'], early['payments'], early['value_end']) == (0.0, 0.0, 0.0)


def test_a_dead_position_realises_its_cash_alone_and_a_lot_nobody_priced_names_its_own_window(
        recorded, desk):
    """WHAT WAS REALISED IS REALISED ONCE. A cashflow's basis is released on its last day; the desk
    closing the dead position out of the record afterwards realises nothing more than the premium
    that close-out moved. A lot booked with no price leaves the window whose reduction closes
    against it unknown and named, and a priced round trip after it realises what it realised. The
    explain carries a position whose last day fell in its window at nothing, which time alone did.

    Killing mutations: a dead position's closing fill realised against the basis its last day
    already released; its premium left out; the costs' realised figure unknown for good after one
    unpriced reduction; the explain dropping a position that ended in its window.
    """
    designated(recorded, fixings=False)
    booked(EXPIRING, 2.0, 'EXEC-P', BOOK + '/FX', 3_690_000.0)
    booked(NEW, 1.0, 'EXEC-U', BOOK + '/Rates')
    closed_and_marked()

    rolled(desk, END, 18.0)
    settle({'subject': due('CF-P', '2024-06-30')['key']})
    booked(NEW, -1.0, 'EXEC-U2', BOOK + '/Rates', 8_900_000.0)
    closed_and_marked()

    rolled(desk, THIRD, 17.5)
    booked(EXPIRING, -2.0, 'EXEC-P2', BOOK + '/FX', 500.0)
    booked(NEW, 1.0, 'EXEC-B1', BOOK + '/Rates', 8_600_000.0)
    booked(NEW, -1.0, 'EXEC-B2', BOOK + '/Rates', 8_650_000.0)
    closed_and_marked()

    first = between('2024-06-28', '2024-07-01', explain=True)
    second, whole = between('2024-07-01', '2024-07-02'), between('2024-06-28', '2024-07-02')
    dead, lot = (instrument_of('CF-P'), BOOK + '/FX'), (instrument_of('CF-B'), BOOK + '/Rates')
    assert keyed(first)[dead]['realised'] == pytest.approx(2 * 100_000.0 * 18.5 - 2 * 3_690_000.0)
    assert keyed(first)[lot]['realised'] is None
    assert {'instrument': instrument_of('CF-B'), 'what': 'a reduction closed at no price, or '
            'against a lot booked with none, so what it realised is not known'} in first['unknown']
    told = first['explain']
    assert abs(told['residual']) < 1e-4 * abs(told['existing']), 'the ended position is carry'
    assert second['complete'] is True, second['unknown']
    assert keyed(second)[dead]['realised'] == pytest.approx(1_000.0), 'the close-out premium alone'
    assert keyed(second)[lot]['realised'] == pytest.approx(50_000.0), 'a priced round trip'
    assert keyed(whole)[dead]['realised'] == pytest.approx(
        keyed(first)[dead]['realised'] + 1_000.0)


def test_a_ticket_booked_while_the_marks_wait_is_the_next_day_s_and_marks_run_forward(recorded,
                                                                                     desk):
    """THE MARKS CLOSE THE DAY WHERE THEY READ THE BOOK. A ticket booked while the day's marks
    wait behind another job on the one worker was not in the book they read, so it is the next
    business day's: the window after that close is whole, the ticket's premium in it. The last day
    marked again stands in place of its first marks, closing the day where the second read the
    book. And marks run forward: a day behind the last one marked is not marked again.

    Killing mutations: the business day cut where the run was attested rather than where it read
    the book; the first marks of a day standing over a later one; a day behind the last one marked
    marked again.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    closed()
    barrier = holding()
    try:
        assert barrier.running.wait(WORKER_SECONDS), 'the worker never picked the barrier up'
        submitted = CLIENT.post('/book/marks', content=dump({'actor': ACTOR}), headers=JSON)
        assert submitted.status_code == 200, submitted.text
        booked(NEW, 1.0, 'EXEC-LATE', BOOK + '/FX', 9_000_000.0)
    finally:
        barrier.released.set()
    assert drained(submitted.json())['status'] == 'done'
    rolled(desk, END, 18.0)
    closed_and_marked()

    first = between('2024-06-28', '2024-07-01')
    assert first['complete'] is True and first['unknown'] == [], first['unknown']
    late = keyed(first)[(instrument_of('CF-B'), BOOK + '/FX')]
    assert (late['quantity_start'], late['quantity_end'], late['premiums']) == (
        0.0, 1.0, -9_000_000.0), "the next business day's trade"
    booked(NEW, 1.0, 'EXEC-AGAIN', BOOK + '/Rates', 9_000_000.0)
    marked()
    assert keyed(between('2024-06-28', '2024-07-01'))[(instrument_of('CF-B'), BOOK + '/Rates')][
        'quantity_end'] == 1.0, 'the last day marked again stands in place of its first marks'

    rolled(desk, START, 18.4)
    closed()
    refused = CLIENT.post('/book/marks', content=dump({'actor': ACTOR}), headers=JSON)
    assert refused.status_code == 422 and 'marks run forward' in refused.text, refused.text


def test_the_marking_tool_waits_for_the_marks_a_pnl_then_reads(recorded, desk):
    """`mark_book` waits on the run it queues, as every tool that sits on a run does, so the day
    stands marked when it answers: with the one worker held by another job until a second after
    the ask, the tool answers the attested run done, and the day reads marked at once.

    Killing mutation: the tool answering the queued run unwaited, which reads no day marked and
    sends the P&L that follows to a refusal whose remedy was just taken.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    closed()
    barrier = holding()
    binding.configure(base_url='http://testserver', session=CLIENT)
    try:
        assert barrier.running.wait(WORKER_SECONDS), 'the worker never picked the barrier up'
        threading.Timer(1.0, barrier.released.set).start()
        ran = asyncio.run(binding.mark_book(actor=ACTOR))
    finally:
        barrier.released.set()
        binding.SERVICE = None
    assert (ran['status'], ran['market']) == ('done', 'official') and ran['plan_hash'], ran
    assert [row['day'] for row in CLIENT.get('/book/marks').json()['days']] == ['2024-06-28']


def test_a_past_day_restated_after_today_s_close_restates_that_day_alone(recorded, desk):
    """A MARKET STANDS ON ITS LATEST CLOSE BY DAY, ties by LSN. Yesterday's close restated after
    today's is declared over yesterday's first close and never over today's: today's board still
    stands under the name, the day marked again on it, while yesterday reads its restatement - and
    the record's fifth invariant holds over both.

    Killing mutations: the markets fold standing a market on its latest close by as-of, which puts
    yesterday's restatement over today's board and refuses today's marks; and a restatement naming
    the close it displaced rather than its own day's.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    closed_and_marked()
    rolled(desk, END, 18.0)
    closed_and_marked()
    first, today = spine.closes('official')
    restated = CLIENT.post('/book/close', content=dump({'actor': ACTOR, 'date': '2024-06-28'}),
                           headers=JSON).json()
    assert (restated['date'], restated['supersedes_lsn']) == ('2024-06-28', first['lsn']), restated
    assert [(row['date'], row['lsn'], row['supersedes_lsn']) for row in CLIENT.get(
        '/book/markets').json()['closes']] == [('2024-07-01', today['lsn'], None)]
    marked()
    on = spine.PnL.rates_on(spine.closes('official'), 'USD', 'USD')
    assert on('2024-06-28', restated['recorded']['lsn']) == spine.PnL.rates(spine.stored(
        restated['values_hash']), 'USD', 'USD') != on('2024-06-28', today['lsn'])
    assert oracle.report(recorded)['closes_superseded_never_edited']['held'] is True


def test_a_close_naming_no_market_is_declared_on_the_market_the_p_and_l_reads(recorded, desk):
    """ONE OFFICIAL CLOSE, STRUCK ON THE MARKET DESIGNATED FOR THE P&L. On a record designating
    none, a close naming no market is declared on `official`. Once the desk designates `desk-close`
    for its P&L the same post is declared there, over the same values vector and over no close
    before it, `official` gaining none; the marks run on it, and the P&L reads from that day to the
    next closed the same way. A close naming its market is declared on the one it names.

    Killing mutations: the omitted market back to the literal `official`, the designating desk's
    close answering a name its P&L never reads; a market named passed over for the designated one.
    """
    def closed_on(**named):
        answer = CLIENT.post('/book/close', content=dump(dict({'actor': ACTOR}, **named)),
                             headers=JSON)
        assert answer.status_code == 200, answer.text
        return answer.json()

    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    before = closed_on()
    assert before['market'] == 'official' and [row['lsn'] for row in spine.closes('official')] == [
        before['recorded']['lsn']]
    designated(recorded, fixings=False, market='desk-close')
    first = closed_on()
    assert (first['market'], first['values_hash'], first['supersedes_lsn']) == (
        'desk-close', before['values_hash'], None), first
    assert [row['lsn'] for row in spine.closes('desk-close')] == [first['recorded']['lsn']]
    assert len(spine.closes('official')) == 1 and marked()['market'] == 'desk-close'
    assert closed_on(market='official')['market'] == 'official'
    assert len(spine.closes('desk-close')) == 1, 'a close naming its market landed beside it'
    rolled(desk, END, 18.0)
    closed_on()
    marked()
    window = between('2024-06-28', '2024-07-01')
    assert window['complete'] is True and len(window['rows']) == 1 and window['total']['pnl'] != 0.0


def test_a_seat_marking_one_book_marks_it_and_the_hub_attests_the_marks(recorded, desk):
    """THE MARKS ARE ADMITTED OVER THE BOOK THEY VALUE. A standing run asks `mark` over the book its
    job values, and a marks job is filed under the marks' own name, so `/book/marks` hands the
    queue the book it marks: a seat granted `mark` over this book alone marks it, one granted it
    over another book is turned away naming this one, and the run is attested by the hub in the
    writer's own voice rather than by the seat that asked.

    Killing mutation: the marks job admitted over its own name, which nothing but `*` reaches.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    closed()
    log = SpineLog(recorded)
    try:
        blob = log.store.put(canonical_document({'grants': [
            {'subject': ACTOR, 'verb': 'admin', 'book': '*'},
            {'subject': 'subject-marks', 'verb': 'mark', 'book': BOOK},
            {'subject': 'subject-elsewhere', 'verb': 'mark', 'book': 'elsewhere'}], 'read': []}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob}, actor=ACTOR,
                   blob_refs=(blob,))
    finally:
        log.close()

    refused = CLIENT.post('/book/marks', content=dump({'actor': 'subject-elsewhere'}),
                          headers=JSON)
    assert refused.status_code == 422, refused.text
    assert "no mark scope over '{}'".format(BOOK) in refused.json()['detail'], refused.text
    answer = CLIENT.post('/book/marks', content=dump({'actor': 'subject-marks'}), headers=JSON)
    assert answer.status_code == 200, answer.text
    assert drained(answer.json())['status'] == 'done'
    log = SpineLog(recorded)
    try:
        assert [frame['actor'] for frame in log.frames()
                if frame['event_type'] == 'run_completed'] == ['writer']
    finally:
        log.close()
    assert [row['day'] for row in CLIENT.get('/book/marks').json()['days']] == ['2024-06-28']


@pytest.fixture
def filed(tmp_path):
    """`(book, market)`: `desk`'s book with its market in a FILE the book names, the explicit block
    stating over it only the day and the rand, which a desk's morning roll and tick move."""
    body = document()
    body['Calc']['Deals']['Deals']['Children'] = [netting_set(CLIENT_SET, 'CPTY_A')]
    stated = body['Calc']['MergeMarketData']['ExplicitMarketData']
    block = {'System Parameters': {'Base_Date': stated['System Parameters'].pop('Base_Date')},
             'Price Factors': {'FxRate.ZAR': stated['Price Factors'].pop('FxRate.ZAR')}}
    market = tmp_path / 'market.json'
    market.write_text(json.dumps({'MarketData': stated}), newline='\n')
    body['Calc']['MergeMarketData'] = {'MarketDataFile': str(market), 'ExplicitMarketData': block}
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(body, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    yield path, market
    service.BOOK = None


#: A cashflow paying inside the window, so the window's P&L reads the start's diary and its base.
PAYS_END = cashflow('CF-W', 100_000.0, END)


def test_a_window_reads_the_files_its_marks_read_as_they_stood(recorded, filed):
    """A WINDOW IS READ ON WHAT ITS MARKS READ. The book names its market data file - the curves,
    the equity and the base currency, the day and the rand stated over it - and the desk declares
    it; a cashflow of 100,000 rand paying on the second day is held through two marked closes, and
    the window between them reads the payment off the diary of the start's own marks job and
    crosses it on that job's base currency: 1,860,000.00 paid, a P&L of 10,304.08. The file is then
    re-authored on disk - the rand curve renamed and the base currency moved to the rand - and the
    window read again is the same answer to the bit, the start's diary and base read off the bytes
    its marks run read, which the record holds by the digest the marks attested. A rewrite that
    moved only the curve's day count, which would move a mark, reaches neither: no schedule, amount
    or base reads a day count, and the window it leaves is the same read either way.

    Killing mutations: the past diary read off the path, which finds no curve for the cashflow and
    no payment nor last day with it, holding the position at its end mark - payments 0.00 where
    1,860,000.00 and realised 0.00 where 60,000.00; the window's base read off the path, which
    crosses the rand at one - payments 100,000.00 and a P&L of -1,749,695.92; the marks carrying no
    files, which reads the diary off the path as the first does.
    """
    book, market = filed
    designated(recorded, fixings=False)
    declared = CLIENT.post('/book/files', content=dump({
        'name': 'desk-market', 'kind': 'market', 'path': str(market), 'actor': ACTOR}),
        headers=JSON)
    assert declared.status_code == 200, declared.text
    booked(PAYS_END, 1.0, 'EXEC-W', BOOK + '/Rates', 1_800_000.0)
    closed_and_marked()
    rolled(book, END, 18.6)
    settle({'subject': due('CF-W', '2024-07-01')['key']})
    closed_and_marked()
    stood = between('2024-06-28', '2024-07-01')
    assert stood['complete'] is True and stood['unknown'] == [], stood['unknown']
    assert (stood['total']['payments'], stood['total']['pnl']) == (
        pytest.approx(100_000.0 * 18.6), pytest.approx(10_304.084595102118))

    data = json.loads(market.read_text())
    factors = data['MarketData']['Price Factors']
    factors['InterestRate.ZAR-OIS'] = factors.pop('InterestRate.ZAR')
    data['MarketData']['System Parameters']['Base_Currency'] = 'ZAR'
    market.write_text(json.dumps(data), newline='\n')
    assert CLIENT.get('/book/files').json()['files'][0]['matches'] is None, 'the file did not move'
    assert between('2024-06-28', '2024-07-01') == stood


def test_the_explain_and_the_call_of_a_past_close_read_the_files_its_marks_read(recorded, filed):
    """THE EXPLAIN AND THE CALL OF A PAST CLOSE ARE READ ON WHAT ITS MARKS READ. The book names its
    market data file, which holds the rand curve solved from its quotes and states
    `Exclude_Paid_Today` for the netting sets, and the desk declares it as it stands on each day;
    a two-year rand cashflow and one paying on the second day sit under a collateralised agreement
    through two marked closes, the book rolled between them. The explain between them - the
    start's job valued with its sensitivities in the quotes, the end's job for the levels there,
    and the start rolled onto the end's day, its curve re-authored and re-solved - is read once.
    The file is then rewritten on disk - the two-year quote moved 25 basis points, the curve
    interpolated another way and the setting turned off - and the explain read again is the same
    answer to the bit, and the second close's call, read for the first time, leaves the day's
    1,860,000.00 out as the marks' file said: every job loaded on the bytes its marks run read,
    which the record holds.

    Killing mutations, each moving the explain off the path: the start's job; its sensitivities
    alone; the end's job; the roll's own loads; the rolled job's valuation. The close's market read
    off the path (`close_market`), which adds the day's payment back to the call.
    """
    book, market = filed

    def into_file(*sections, **stated):
        """What the verbs wrote into the book's block moved into its file - the rand curve, its
        quotes and how they solve into it - and the file declared as it now stands."""
        body, data = json.loads(book.read_text()), json.loads(market.read_text())
        block = body['Calc']['MergeMarketData']['ExplicitMarketData']
        data['MarketData']['Price Factors']['InterestRate.ZAR'] = block['Price Factors'].pop(
            'InterestRate.ZAR')
        data['MarketData'].update({section: block.pop(section) for section in sections}, **stated)
        market.write_text(json.dumps(data), newline='\n')
        book.write_text(json.dumps(body, indent=2), newline='\n')
        assert CLIENT.post('/book/files', content=dump({
            'name': 'desk-market', 'kind': 'market', 'path': str(market), 'actor': ACTOR}),
            headers=JSON).status_code == 200

    designated(recorded, fixings=False)
    assert CLIENT.post('/book/curve', content=dump({'curve': 'ZAR', 'currency': 'ZAR',
                                                    'rows': STRIP}), headers=JSON).json()['written']
    into_file('Market Prices', 'Bootstrapper Configuration', **{'Valuation Configuration': {
        'NettingCollateralSet': {'Exclude_Paid_Today': True}}})
    agreed_csa('CSA-A', 'CPTY_A', 'USD', 1_000_000.0, -500_000.0, 100_000.0)
    for deal, reference, price in ((LONG, 'EXEC-A', 15_600_000.0),
                                   (PAYS_END, 'EXEC-W', 1_800_000.0)):
        booked(deal, 1.0, reference, BOOK + '/Rates', price, parent=None, agreement='CSA-A')
    closed_and_marked()
    assert CLIENT.post('/book/date', content=dump({'base_date': '2024-07-01'}),
                       headers=JSON).status_code == 200
    into_file('Market Prices')
    rolled(book, END, 18.6)
    settle({'subject': due('CF-W', '2024-07-01')['key']})
    closed_and_marked()
    window = between('2024-06-28', '2024-07-01', explain=True)
    told = window['explain']
    assert told['unknown'] == []

    data = json.loads(market.read_text())
    data['MarketData']['Market Prices']['InterestRatePrices.ZAR']['instrument']['Points'][2][
        'Quoted_Market_Value'] += 0.25
    data['MarketData']['Price Factor Interpolation'] = {'.ModelParams': {
        'modeldefaults': {}, 'modelfilters': {'InterestRate': [[['ID', 'ZAR'], 'Hermite']]}}}
    data['MarketData']['Valuation Configuration'] = {
        'NettingCollateralSet': {'Exclude_Paid_Today': False}}
    market.write_text(json.dumps(data), newline='\n')
    assert CLIENT.get('/book/files').json()['files'][0]['matches'] is None, 'the file did not move'
    # the explain is kept by the two marks it reads, so the read after the rewrite is run again
    service.BOOK.explains.entries.clear()
    assert between('2024-06-28', '2024-07-01', explain=True)['explain'] == told
    # the call is first read now: a close's market is kept under its job, so a read before the
    # rewrite would answer this one whatever it read
    assert called('2024-07-01')['CSA-A']['exposure'] == pytest.approx(sum(
        row['unit_end'] * row['quantity_end'] for row in window['rows']) - 100_000.0 * 18.6,
        rel=1e-12)


#: The second pair of eyes, a seat reading the FX node of the book alone, and the seats that act on
#: what waits: one approving at the Rates node, and the back office's three across the firm.
SECOND, FX_READER = 'subject-desk-two', 'subject-desk-fx'
APPROVER, SETTLER = 'subject-rates-approver', 'subject-settlements'
CONFIRMER, HOLDER = 'subject-confirmations', 'subject-collateral'


def worklist(**params):
    answer = CLIENT.get('/book/worklist', params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()


def waiting(answer):
    """Every list of a worklist as the keys of the rows that wait on the seat it was read for."""
    return {name: [row['key'] for row in answer[name] if row['may'] is None]
            for name in ('pending', 'payments', 'unconfirmed', 'unmarked', 'rejected')}


def test_the_worklist_names_what_waits_and_each_row_leaves_when_its_fact_lands(recorded, desk):
    """SIX LISTS, READ OFF WHAT STANDS - the sixth, the collateral calls, gated with the calls. A
    fill under four eyes waits on a second seat's approval by its ticket and on its confirmation
    by its own key; a close on the market designated for P&L, or restated on the day last marked,
    waits on its day's marks; a payment due by the book's day waits on its settlement - a FEE filed
    against it settling nothing; and a rejected trade that still stands waits on somebody closing
    it. Each row appears once and leaves the moment its fact lands, the close-out's own fill then
    waiting in its place, and a payment row carries what its settlement files. And each list is
    what one act clears, where the seat asking holds the verb the map in force has it demand: an
    approver at a node reads the tickets waiting there, a seat holding `settle` the payments - which
    it then settles - and one holding `confirm` the confirmations, each withheld from the seat
    holding the other two back-office verbs, and a seat that only reads acts on nothing; under a
    map whose confirmation demands `settle` the confirmations are the settling seat's. The answer
    declares each list once with the acts that clear it, which every screen reads. Each list holds
    every row a seat reads, `may` null on what waits on it and `counts` counting those alone: a
    seat reading the whole book and clearing nothing reads the ticket, the payment and the fills
    each beside the verb that clears it where the record judges it - the ticket where it books, a
    settlement and a confirmation at the book - and counts none; on a box no capabilities policy
    governs every row a named seat reads waits on it.

    Killing mutations: a fee's movement filed as the status of what it names, which clears a
    payment nobody paid; the last marked day's close left unread against the values its marks
    were taken on, which leaves its restatement unmarked or its marks waiting; the lists narrowed
    by `validate` alone, which shows an approver nothing to approve; the back office's lists
    narrowed by `settle` alone, which shows the confirming seat nothing and the paying seat the
    fills; the lists narrowed by the vocabulary's verbs, which shows a confirming seat the
    confirmations the map in force has another seat clear; the unconfirmed list declared as
    cleared by `status_transition` (`WORKLIST`), which serves the screens an act that does not
    clear it and lists the fills to the paying seat; and the ticket lists cut by the verb that
    clears them (`ticketed` asking `spine.visible` the list's verb), which shows a seat that only
    reads nothing and tells nobody who clears it.
    """
    designated(recorded, fixings=False)
    booked(EXPIRING, 1.0, 'EXEC-W', BOOK + '/FX', 1_000.0)
    fill = fills(recorded)[-1]
    confirming = spine.fill_key(fill['instrument'], 'EXEC-W')
    assert waiting(worklist()) == {'pending': [fill['ticket']], 'payments': [],
                                   'unconfirmed': [confirming], 'unmarked': [], 'rejected': []}
    closed()
    assert waiting(worklist())['unmarked'] == ['2024-06-28']
    marked()
    assert waiting(worklist())['unmarked'] == [], 'a marked close still waits'
    rolled(desk, START, 18.37)
    closed()
    assert waiting(worklist())['unmarked'] == ['2024-06-28'], 'a restated close stands unmarked'
    marked()
    assert waiting(worklist())['unmarked'] == [], 'a restated close marked still waits'
    approved = CLIENT.post('/book/approve', json={'ticket': fill['ticket'], 'actor': SECOND})
    assert approved.json()['status'] == 'approved' and waiting(worklist())['pending'] == []
    assert CLIENT.post('/book/transition', content=dump({
        'subject': confirming, 'status': 'confirmed', 'actor': ACTOR}),
        headers=JSON).status_code == 200
    assert waiting(worklist())['unconfirmed'] == []

    rolled(desk, END, 18.0)
    paid = due('CF-P', '2024-06-30')
    assert [(row['key'], row['amount'], row['currency'], row['agreement'])
            for row in worklist()['payments']] == [(paid['key'], 100_000.0, 'ZAR', None)]
    settle({'subject': paid['key'], 'amount': -5.0, 'asset': 'ZAR', 'kind': 'fee',
            'reference': 'FEE-W', 'value_date': '2024-06-30'})
    assert waiting(worklist())['payments'] == [paid['key']], 'a fee settled a payment'

    booked(LONG, 1.0, 'EXEC-R', BOOK + '/Rates', 17_800_000.0)
    rejected = fills(recorded)[-1]
    assert CLIENT.post('/book/reject', json={'ticket': rejected['ticket'], 'actor': SECOND,
                                             'reason': 'over the limit'}).status_code == 200
    listed = worklist()
    assert waiting(listed)['rejected'] == [rejected['ticket']] and listed['rejected'][0][
        'what'] == 'CF-A for CPTY_A was rejected and still stands'
    booked(LONG, -1.0, 'EXEC-R2', BOOK + '/Rates', 17_800_000.0)
    closing = fills(recorded)[-1]
    assert waiting(worklist())['rejected'] == [], 'a trade closed out still waits'
    assert waiting(worklist())['pending'] == [closing['ticket']]

    everything = worklist()
    declared = {entry['name']: entry['acts'] for entry in everything['lists']}
    assert declared == {'pending': ['approval', 'rejection'], 'payments': ['status_transition'],
                        'unconfirmed': ['confirmed'], 'disputed': ['confirmed'],
                        'calls': ['collateral'], 'unmarked': ['standing'],
                        'outstanding': ['fixing_observed', 'election', 'amendment'],
                        'rejected': ['fill']}
    assert everything['counts'] == {name: len(everything[name]) for name in declared}
    assert {row['may'] for name in declared for row in worklist(actor=FX_READER)[name]} == {
        None}, "a box no capabilities policy governs read a row as another seat's"
    grants = [{'subject': ACTOR, 'verb': verb, 'book': '*'} for verb in ('admin', 'validate')] + [
        {'subject': FX_READER, 'verb': 'validate', 'book': BOOK + '/FX'},
        {'subject': APPROVER, 'verb': 'approve', 'book': BOOK + '/Rates'}] + [
        {'subject': seat, 'verb': verb, 'book': '*'}
        for seat, held in ((SETTLER, 'settle'), (CONFIRMER, 'confirm'))
        for verb in (held, 'collateral')]

    def entitled(verbs):
        log = SpineLog(recorded)
        try:
            blob = log.store.put(canonical_document({'grants': grants, 'read': [], 'verbs': verbs}))
            log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob},
                       actor=ACTOR, blob_refs=(blob,))
        finally:
            log.close()

    entitled({})
    nothing = {'pending': [], 'payments': [], 'unconfirmed': [], 'unmarked': [], 'rejected': []}
    assert waiting(worklist(actor=FX_READER)) == waiting(worklist(actor=ACTOR)) == nothing
    assert waiting(worklist(actor=APPROVER)) == dict(nothing, pending=[closing['ticket']])
    assert waiting(worklist(actor=SETTLER)) == dict(nothing, payments=[paid['key']])
    assert waiting(worklist(actor=CONFIRMER)) == dict(
        nothing, unconfirmed=waiting(everything)['unconfirmed'])
    shown = worklist(actor=ACTOR)
    assert shown['counts'] == dict.fromkeys(declared, 0), 'a seat that reads counted as clearing'
    assert [(row['key'], row['may']) for row in shown['pending'] + shown['payments']] == [
        (closing['ticket'], 'this seat does not sign a ticket: a seat holding approve over '
                            '{}/Rates does'.format(BOOK)),
        (paid['key'], 'this seat does not record a settlement: a seat holding settle over '
                      '{} does'.format(BOOK))], 'a seat that reads is not told who clears'
    assert [(row['key'], row['may']) for row in shown['unconfirmed']] == [
        (key, 'this seat does not match a confirmation: a seat holding confirm over {} '
              'does'.format(BOOK)) for key in waiting(everything)['unconfirmed']]
    assert CLIENT.post('/book/transition', content=dump({
        'subject': paid['key'], 'status': 'settled', 'actor': SETTLER, 'amount': 100_000.0,
        'asset': 'ZAR', 'kind': 'payment', 'reference': 'PAY-W', 'value_date': '2024-06-30'}),
        headers=JSON).status_code == 200
    assert waiting(worklist(actor=SETTLER)) == nothing
    entitled({'confirmed': 'settle'})
    assert waiting(worklist(actor=SETTLER)) == dict(
        nothing, unconfirmed=waiting(everything)['unconfirmed'])
    assert waiting(worklist(actor=CONFIRMER)) == nothing


def test_a_disputed_confirmation_says_why_to_the_seat_that_confirms_and_the_seat_that_booked(
        recorded, desk):
    """A CONFIRMATION THE CLIENT DISPUTES IS A STATE OF ITS OWN. Filed through `file_status` by the
    confirming seat against the fill's key with its reason, the trade leaves `unconfirmed` for
    `disputed`, its row saying why, waiting on that seat and read by the seat that booked it and
    the settling seat, neither of which clears it, and its position reads disputed with the
    reason. A later
    `confirmed` clears it from both, the position confirmed at that LSN; a restrike then makes it
    due again, its row saying when it was matched and when restruck. A dispute stating no reason,
    one naming the key's first twelve characters and one by a seat that does not confirm are each
    refused by name.

    Killing mutations: a standing dispute read as nothing filed (`spine.confirmation`), which lists
    the trade unconfirmed with no reason; and the `disputed` list cut by the verb that clears it,
    which shows the seat that booked it nothing.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    answer = booked(LONG, 1.0, 'EXEC-D', BOOK + '/Rates')
    key = spine.fill_key(fills(recorded)[-1]['instrument'], 'EXEC-D')
    log = SpineLog(recorded)
    try:
        blob = log.store.put(canonical_document({'grants': [
            {'subject': ACTOR, 'verb': verb, 'book': '*'} for verb in ('book', 'validate')] + [
            {'subject': seat, 'verb': verb, 'book': '*'}
            for seat, verb in ((CONFIRMER, 'confirm'), (SETTLER, 'settle'))], 'read': []}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob}, actor=ACTOR,
                   blob_refs=(blob,))
    finally:
        log.close()

    def lists(seat):
        # each row as the seat reads it, and whether it waits on that seat
        read = worklist(actor=seat)
        return {name: [(row['key'], row['kind'], row.get('reason'), row['may'] is None)
                       for row in read[name]] for name in ('unconfirmed', 'disputed')}

    def standing():
        (position,) = CLIENT.get('/book/positions', params={'actor': ACTOR}).json()['positions']
        assert position['tickets'][0]['confirmation'] == position['confirmation']
        return position['confirmation']

    why = 'the client confirms a notional of 1,100,000 ZAR'
    binding.configure(base_url='http://testserver', session=CLIENT)
    try:
        assert lists(CONFIRMER) == {'unconfirmed': [(key, 'unconfirmed', None, True)],
                                    'disputed': []}
        for named, said, refused in ((key, {}, 'disputed for a reason'),
                                     (key[:12], {'reason': why}, 'the `key` its worklist'),
                                     (key, {'reason': why, 'actor': SETTLER},
                                      'match a confirmation')):
            with pytest.raises(ToolError, match=refused):
                binding.file_status(named, 'disputed', **dict({'actor': CONFIRMER}, **said))
        disputed = binding.file_status(key, 'disputed', actor=CONFIRMER, reason=why)
        assert lists(CONFIRMER) == {'unconfirmed': [], 'disputed': [(key, 'disputed', why, True)]}
        assert lists(ACTOR) == lists(SETTLER) == {
            'unconfirmed': [], 'disputed': [(key, 'disputed', why, False)]}, \
            'a dispute read as nothing'
        assert worklist(actor=CONFIRMER)['disputed'][0]['what'].endswith('is disputed: ' + why)
        assert standing() == {'status': 'disputed', 'lsn': disputed['recorded']['lsn'],
                              'reason': why, 'overtaken': None}

        matched = binding.file_status(key, 'confirmed', actor=CONFIRMER)['recorded']['lsn']
        assert lists(CONFIRMER) == lists(ACTOR) == {'unconfirmed': [], 'disputed': []}
        assert standing() == {'status': 'confirmed', 'lsn': matched, 'reason': None,
                              'overtaken': None}
    finally:
        binding.SERVICE = None

    amended = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': answer['deal_path'], 'fields': {'Amount': 1_100_000.0},
        'actor': ACTOR}), headers=JSON).json()
    assert amended['written'] is True, amended
    (row,) = worklist(actor=CONFIRMER)['unconfirmed']
    restrike = amended['recorded']['lsn']
    assert row['what'].endswith('is not confirmed: it was matched at LSN {} and restruck since '
                                'at LSN {}'.format(matched, restrike)), row['what']
    assert standing() == {'status': 'unconfirmed', 'lsn': None, 'reason': None,
                          'overtaken': matched}


def test_a_close_over_a_book_holding_nothing_owes_no_marks_until_it_holds_something(recorded,
                                                                                    desk):
    """A CLOSE OWES MARKS ONLY WHERE THERE IS SOMETHING TO MARK, the marks' own rule. On a recorded
    book holding nothing, the close of its day declared on the market designated for P&L lists
    nothing unmarked and the status says it owes none, while the marks refuse with nothing to
    mark; one booking later the close waits on its marks in both; marked, on nothing. The close
    check says the same of the day, beside where its close stands on the record - none before it.

    Killing mutations: the predicate dropped from the worklist row, which lists the empty book's
    close unmarked while the marks refuse it; the check's `owes` read as "not marked", which tells
    the Back Office the empty book's close waits on marks.
    """
    def close():
        return CLIENT.get('/book/status').json()['spine']['close']

    def unmarked():
        listed = worklist()
        return [row['key'] for row in listed['unmarked']], listed['counts']['unmarked']

    def checked():
        verdict = CLIENT.get('/book/close/check', params={'date': '2024-06-28'}).json()
        return verdict['close'], verdict['marked'], verdict['owes']

    designated(recorded, fixings=False)
    assert checked() == (None, False, False)
    declared = CLIENT.post('/book/close', content=dump({'actor': ACTOR}), headers=JSON).json()
    lsn = declared['recorded']['lsn']
    assert unmarked() == ([], 0), 'a close over a book holding nothing waits on marks'
    assert close() == {'market': 'official', 'stands': True, 'marked': False, 'owes': False,
                       'tolerance': False}
    assert checked() == (lsn, False, False), 'the check says an empty book waits on marks'
    refused = CLIENT.post('/book/marks', content=dump({'actor': ACTOR}), headers=JSON)
    assert refused.status_code == 422 and 'holds nothing and traded nothing' in refused.json()[
        'detail'], refused.text
    booked(EXPIRING, 1.0, 'EXEC-O', BOOK + '/FX', 1_000.0)
    assert unmarked() == (['2024-06-28'], 1) and close()['owes'] is True
    assert checked() == (lsn, False, True)
    marked()
    assert unmarked() == ([], 0)
    assert close() == {'market': 'official', 'stands': True, 'marked': True, 'owes': False,
                       'tolerance': False}
    assert checked() == (lsn, True, False)


def test_the_close_check_reads_the_close_on_the_market_the_declaration_lands_it(recorded, desk):
    """ONE MARKET A CLOSE IS DECLARED ON. A desk designating no market for the P&L declares its
    close on `official`, and the close check reads that market and the close standing there - its
    market named, its position - where it once looked on the designated market and found none.

    Killing mutation: the check reading the designated market alone, which says no close stands
    on the day the declaration just closed.
    """
    def checked():
        verdict = CLIENT.get('/book/close/check', params={'date': '2024-06-28'}).json()
        return verdict['market'], verdict['close']

    designated(recorded, fixings=False, processes=())
    assert checked() == ('official', None)
    declared = CLIENT.post('/book/close', content=dump({'actor': ACTOR}), headers=JSON).json()
    assert (declared['market'], checked()) == (
        'official', ('official', declared['recorded']['lsn'])), declared


def test_a_seat_reading_a_node_is_answered_that_node_s_p_and_l_summed_over_it(recorded, desk):
    """THE P&L BY NODE: a seat granted `validate` at a node reads the rows under it, and every
    total is summed over those rows alone - never the book's total beside a node's rows. Money
    another desk's position never held is the book's and not the node's; a settlement naming no
    instrument could be anybody's, so the node reads it too and is not complete.

    Killing mutations: the rows narrowed after the totals were taken, which hands a node seat the
    whole book's P&L under its own rows; the unknowns left un-narrowed, which hands it another
    desk's instrument; one naming no instrument dropped, which reads the node complete over money
    nobody can place.
    """
    designated(recorded, fixings=False)
    booked(LONG, 1.0, 'EXEC-A', BOOK + '/Rates', 17_800_000.0)
    booked(SPLIT, 1.0, 'EXEC-D', BOOK + '/FX', 2_500.0)
    closed_and_marked()
    rolled(desk, END, 18.0)
    booked(LATE, 1.0, 'EXEC-H', BOOK + '/Rates', 0.0)
    settle({'subject': due('CF-H', '2024-06-30')['key'], 'amount': 50_000.0, 'asset': 'ZAR',
            'kind': 'payment', 'reference': 'PAY-H', 'value_date': '2024-06-30'})
    settle({'subject': 'f' * 64, 'amount': 1.0, 'asset': 'ZAR', 'kind': 'payment',
            'reference': 'PAY-Z', 'value_date': '2024-07-01'})
    closed_and_marked()
    log = SpineLog(recorded)
    try:
        blob = log.store.put(canonical_document({'grants': [
            {'subject': ACTOR, 'verb': verb, 'book': '*'} for verb in ('admin', 'validate')] + [
            {'subject': FX_READER, 'verb': 'validate', 'book': BOOK + '/FX'}], 'read': []}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob}, actor=ACTOR,
                   blob_refs=(blob,))
    finally:
        log.close()
    whole = between('2024-06-28', '2024-07-01', actor=ACTOR)
    node = between('2024-06-28', '2024-07-01', actor=FX_READER)
    assert {row['portfolio'] for row in node['rows']} == {BOOK + '/FX'}
    assert len(whole['rows']) == 3 and whole['total']['pnl'] != node['total']['pnl']
    assert {row['instrument'] for row in whole['unknown']} == {instrument_of('CF-H'), None}
    assert node['complete'] is False and [row['instrument'] for row in node['unknown']] == [None]
    for figure in ADDITIVE:
        assert node['total'][figure] == pytest.approx(
            sum(row[figure] for row in node['rows']), rel=1e-12, abs=1e-9), figure


def test_a_node_seat_reads_the_legs_of_a_structure_held_at_its_node(recorded, desk):
    """A STRUCTURE HELD WHOLE IS READ WHERE IT IS HELD. The diary names its payments leg by leg,
    and a leg is an instrument the record holds no position in, so a seat acting at the node the
    structure sits at reads them through the structure they are held in - and a seat acting at
    another node reads none of them.

    Killing mutation: a leg read apart from the structure it is held in, which hands the node's own
    seat a diary without its structure's payments.
    """
    booked(PAIR, 1.0, 'EXEC-ST', BOOK + '/FX')
    legs = {instrument_of('LEG-A'), instrument_of('LEG-B')}
    log = SpineLog(recorded)
    try:
        blob = log.store.put(canonical_document({'grants': [
            {'subject': ACTOR, 'verb': verb, 'book': '*'} for verb in ('admin', 'validate')] + [
            {'subject': FX_READER, 'verb': 'validate', 'book': BOOK + '/FX'},
            {'subject': APPROVER, 'verb': 'approve', 'book': BOOK + '/Rates'}], 'read': []}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob}, actor=ACTOR,
                   blob_refs=(blob,))
    finally:
        log.close()

    def read(seat):
        answer = CLIENT.get('/book/diary', params={'actor': seat})
        assert answer.status_code == 200, answer.text
        return {row['instrument'] for row in answer.json()['rows']}

    assert legs <= read(FX_READER), 'the node\'s seat lost its own structure\'s legs'
    assert not legs & read(APPROVER)


def test_the_worklist_counts_everything_and_answers_the_newest(recorded, desk):
    """A WORKLIST IS BOUNDED. `counts` says how many each list holds and each list answers the
    newest `WORKLIST_ROWS` of them, so a desk carrying thousands of unconfirmed fills reads a count
    and a page rather than every fill it ever booked.

    Killing mutation: the lists answered whole, which hands a browser every fill the desk ever
    booked on every move of the head.
    """
    log = SpineLog(recorded)
    try:
        for clip in range(service.WORKLIST_ROWS + 1):
            verbs.book(log, ACTOR, b'{"Reference":"CF-W"}', 1.0, 'CPTY_A', CLIENT_SET,
                       'EXEC-{}'.format(clip), book=BOOK)
    finally:
        log.close()
    answer = worklist()
    assert answer['counts']['unconfirmed'] == service.WORKLIST_ROWS + 1
    page = [row['what'].split()[0] for row in answer['unconfirmed']]
    assert len(page) == service.WORKLIST_ROWS
    assert (page[0], page[-1]) == ('EXEC-1', 'EXEC-{}'.format(service.WORKLIST_ROWS)), \
        'the page is not the newest'


#: A seat posting collateral at the Rates node and reading the FX node.
RATES_HOLDER = 'subject-rates-collateral'


def agreed_csa(agreement, entity, currency, received, posted, minimum):
    """An entity and a collateralised agreement with it on the record through the service: the
    netting set `netting_set` spells for `entity`, its CSA in `currency` with no independent
    amount, thresholds `received` and `posted`, and `minimum` transferred either way."""
    terms = netting_set(agreement, entity)['Instrument']['.Deal']
    dials = {dial: {'.CreditSupportList': [[1, amount]]} for dial, amount in (
        ('Received_Threshold', received), ('Posted_Threshold', posted),
        ('Minimum_Received', minimum), ('Minimum_Posted', minimum))}
    assert CLIENT.post('/book/entities', content=dump({'entity': entity, 'name': entity}),
                       headers=JSON).status_code == 200
    answer = CLIENT.post('/book/agreements', content=dump({
        'agreement': agreement, 'entity': entity, 'kind': 'ISDA 2002 with CSA',
        'terms': dict(terms, Collateralized='True', Agreement_Currency=currency,
                      Balance_Currency=currency, Credit_Support_Amounts=dict(
                          terms['Credit_Support_Amounts'], **dials))}), headers=JSON)
    assert answer.status_code == 200, answer.text


def called(date=None, **params):
    """The calls `GET /book/collateral` answers on a day - the book's own where none is named -
    keyed by agreement."""
    answer = CLIENT.get('/book/collateral', params=dict(
        {} if date is None else {'date': date}, **params))
    assert answer.status_code == 200, answer.text
    return {row['agreement']: row for row in answer.json()['calls']}


def moved(agreement, amount, asset, kind, reference, day):
    """Collateral or margin moved under `agreement`, as the settlement interface files it."""
    settle({'subject': agreement, 'amount': amount, 'asset': asset, 'kind': kind,
            'reference': reference, 'value_date': day})


def test_a_collateral_call_is_read_on_a_marked_close_and_settled_as_a_movement(recorded, desk):
    """THE CALL IS A READING ON A MARKED CLOSE. Over three marked closes two clients trade under
    collateralised agreements - one in dollars holding long rand trades pending under four eyes, one
    of them paying out on the second close, one in rand the bank is short - beside an agreement
    collateralising nothing held and one declaring no CSA, which has no call. Every close answers
    each collateralised agreement's call off the exposure its netting set recurses on: the P&L's
    value of the positions under it - the unit marks less what a unit paid that day - with the
    day's payments added back where the set holds them, as the engine does by default, and not
    where the book's `Exclude_Paid_Today` excludes them, a position paying out on the close held
    through it; crossed into the agreement's currency at the close's own spots, the call struck in
    cents. The dollar client's call is settled through the back office's own verb as collateral and
    reads nothing due at once,
    margin beside it moving no call and the consolidated risk's cache left where it was; the rand
    client's, settled value-dated the next day, reads due on the day it was called and held from
    the next, and the worklist names that same call until then; and
    the next closes post what the rand's fall made excess. Gold held under the dollar agreement,
    which the book carries no spot for, is a market the book lacks: the read names it under
    `unknown` with no call, the worklist carries that row, and every run that values the book
    refuses it by name - xVA, a price as a base valuation or a Monte Carlo, the risk and a quote -
    until it is returned. A day with no marks is refused by name, the book's own day by default; a
    seat acting at one node reads the agreements whose positions sit there, one acting everywhere
    every collateralised agreement, one nothing is held under included; a seat's worklist lists the
    calls, each with the amount and currency it calls and the kinds of money it settles as, of the
    agreements whose positions sit where it posts collateral, one holding the back office's other
    two verbs having none, and a seat posting at one node reads its node's call as a seat's that
    posts over the book, where a call's settlement is judged; and the binding's
    `collateral_calls` answers what the verb does.

    Killing mutations: the day's payment never added back, or added back under
    `Exclude_Paid_Today` too; a position closed on its last day rather than held through it; margin
    summed into collateral; the balance read by every movement filed rather than as of the day; the
    worklist's calls counting every movement filed, which drops the rand's call the moment its
    settlement for the next day lands; the calls read off every agreement, a CSA or none; the
    balance written into a base valuation; an uncrossable asset let through a run that values the
    book; a call nobody can work out dropped from the worklist; the narrowing dropped, or a seat
    acting everywhere narrowed like a node seat; the worklist's calls not narrowed to `collateral`;
    the default day the last one marked; the binding dropping the day it was asked for; a call
    offered every movement kind to settle as, a payment and a fee among them.
    """
    designated(recorded, fixings=False)
    surviving(desk, 'CPTY_A', 'CPTY_B')
    agreed_csa('CSA-A', 'CPTY_A', 'USD', 1_000_000.0, -500_000.0, 100_000.0)
    agreed_csa('CSA-B', 'CPTY_B', 'ZAR', 0.0, -50_000.0, 10_000.0)
    agreed_csa('CSA-D', 'CPTY_A', 'USD', 0.0, 0.0, 1.0)
    agreed('ISDA-C', 'LEI-C')
    dollar = ((LONG, 'EXEC-A', 17_800_000.0), (STRIP_COUPONS, 'EXEC-L', 5_300_000.0),
              (PAYING, 'EXEC-G', 1_850_000.0))
    for deal, reference, price in dollar:
        booked(deal, 1.0, reference, BOOK + '/FX', price, parent=None, agreement='CSA-A')
    booked(NEW, -1.0, 'EXEC-B', BOOK + '/Rates', 9_000_000.0, parent=None, agreement='CSA-B')
    assert {row['reference']: row['status'] for row in held().values()}['CF-A'] == 'pending'
    closed_and_marked()

    first = called('2024-06-28')
    assert sorted(first) == ['CSA-A', 'CSA-B', 'CSA-D'], 'an agreement with no CSA has no call'
    a, b = first['CSA-A'], first['CSA-B']
    exposure = sum(unit(deal, START, 18.5) for deal, _, _ in dollar)
    assert (a['currency'], a['entity'], a['unknown']) == ('USD', 'CPTY_A', [])
    assert a['exposure'] == pytest.approx(exposure, rel=1e-12)
    assert a['required'] == pytest.approx(exposure - 1_000_000.0, rel=1e-12)
    assert (a['balance'], a['direction'], a['minimum_transfer']) == (0.0, 'call', 100_000.0)
    assert a['call'] == round(a['call'], 2) == pytest.approx(a['required'], abs=0.005), \
        'the call is not struck in cents'
    assert (b['currency'], b['direction'], b['unknown']) == ('ZAR', 'post', [])
    assert b['exposure'] == pytest.approx(-unit(NEW, START, 18.5) / 18.5, rel=1e-12)
    assert b['call'] == round(b['call'], 2) == pytest.approx(b['exposure'] + 50_000.0, abs=0.005)
    assert (first['CSA-D']['exposure'], first['CSA-D']['direction']) == (0.0, None)
    assert [(row['key'], row['amount'], row['currency'], row['settles_as'])
            for row in worklist()['calls']] == [
        ('CSA-A', a['call'], 'USD', ['collateral', 'margin']),
        ('CSA-B', b['call'], 'ZAR', ['collateral', 'margin'])]
    assert [row['what'] for row in worklist()['calls']] == [
        'CSA-A: the bank calls ' + verbs.money(a['call'], 'USD'),
        'CSA-B: the bank posts ' + verbs.money(-b['call'], 'ZAR')], 'a call states its money its own way'

    risk = CLIENT.get('/book/risk').json()
    cached = service.BOOK.risk_cache.get(risk['etag'])
    assert cached is not None, 'the risk was never kept on the book'
    moved('CSA-A', a['call'], 'USD', 'collateral', 'COL-A1', '2024-06-28')
    moved('CSA-A', 2_000_000.0, 'USD', 'margin', 'MRG-A1', '2024-06-28')
    moved('CSA-B', b['call'], 'ZAR', 'collateral', 'COL-B1', '2024-07-01')
    again = CLIENT.get('/book/risk').json()
    assert again == risk and service.BOOK.risk_cache.get(again['etag']) is cached, \
        'a settlement threw the risk away'
    settled = called('2024-06-28')
    assert (settled['CSA-A']['call'], settled['CSA-A']['direction']) == (0.0, None), \
        'a call settled still reads due'
    assert (settled['CSA-A']['held'], settled['CSA-A']['margin']) == (
        {'USD': a['call']}, {'USD': 2_000_000.0})
    assert settled['CSA-B']['held'] == {} and settled['CSA-B']['call'] == b['call'], \
        'held before its value date'
    assert [(row['key'], row['amount']) for row in worklist()['calls']] == [
        ('CSA-B', settled['CSA-B']['call'])], 'the worklist names another call than the day'

    rolled(desk, END, 18.0)
    for paying in ('CFL', 'CF-G'):
        settle({'subject': due(paying, '2024-07-01')['key']})
    closed_and_marked()
    second = called()
    a2, b2 = second['CSA-A'], second['CSA-B']
    gross = sum(unit(deal, END, 18.0) for deal, _, _ in dollar)
    assert a2['exposure'] == pytest.approx(gross, rel=1e-12), \
        "the day's payments are not the set's exposure"
    assert (a2['balance'], a2['direction']) == (a['call'], 'post')
    assert a2['call'] == pytest.approx(a2['required'] - a['call'], abs=0.005)
    assert b2['held'] == {'ZAR': b['call']} and b2['direction'] is None, 'held on its value date'
    # the strip's coupon and the cashflow, both paid on the close, out of the set's exposure
    for options, paid in (({'NettingCollateralSet': {'Exclude_Paid_Today': True}},
                           2 * 100_000.0 * 18.0), ({}, 0.0)):
        body = json.loads(desk.read_text())
        body['Calc']['MergeMarketData']['ExplicitMarketData']['Valuation Configuration'] = options
        desk.write_text(json.dumps(body, indent=2), newline='\n')
        marked()
        assert called()['CSA-A']['exposure'] == pytest.approx(gross - paid, rel=1e-12)

    moved('CSA-A', 1.0, 'XAU', 'collateral', 'COL-XAU', '2024-07-01')
    gold = called()['CSA-A']
    assert (gold['call'], gold['direction'], gold['unknown']) == (None, None, [
        {'instrument': None, 'what': 'the close carries no spot for XAU'}])
    assert [(row['key'], row['unknown']) for row in worklist()['calls']] == [
        ('CSA-A', gold['unknown'])], 'a call nobody can work out left the worklist'
    quote = CLIENT.post('/book/structure', content=dump({'structure': 'Forward', 'params': {}}),
                        headers=JSON).json()
    for answer in (CLIENT.post('/book/xva', content=dump({}), headers=JSON),
                   CLIENT.post('/book/price', content=dump({}), headers=JSON),
                   CLIENT.post('/book/price', content=dump({'calculation_overrides': {
                       'Object': 'CreditMonteCarlo'}}), headers=JSON),
                   CLIENT.get('/book/risk')):
        assert answer.status_code == 422 and "holds XAU as collateral under 'CSA-A'" in \
            answer.json()['detail'] and 'install the spot' in answer.json()['detail'], answer.text
    assert 'install the spot' in drained(quote)['error'], 'a quote priced over gold'
    moved('CSA-A', -1.0, 'XAU', 'collateral', 'COL-XAU-BACK', '2024-07-01')
    assert CLIENT.get('/book/risk').status_code == 200, 'returned in full, gold needs no spot'
    moved('CSA-A', a2['call'], 'USD', 'collateral', 'COL-A2', '2024-07-01')
    assert called()['CSA-A']['direction'] is None

    rolled(desk, THIRD, 17.5)
    closed_and_marked()
    third = called()
    assert third['CSA-A']['direction'] == 'post'
    assert third['CSA-A']['balance'] == pytest.approx(a['call'] + a2['call'], rel=1e-12)
    refused = CLIENT.get('/book/collateral', params={'date': '2024-06-29'})
    assert refused.status_code == 422 and 'the days marked are 2024-06-28, 2024-07-01, ' \
        '2024-07-02' in refused.json()['detail'], refused.text

    log = SpineLog(recorded)
    try:
        blob = log.store.put(canonical_document({'grants': [
            {'subject': ACTOR, 'verb': verb, 'book': '*'} for verb in ('admin', 'validate')] + [
            {'subject': FX_READER, 'verb': 'validate', 'book': BOOK + '/FX'},
            {'subject': SETTLER, 'verb': 'settle', 'book': '*'},
            {'subject': SETTLER, 'verb': 'confirm', 'book': '*'},
            {'subject': HOLDER, 'verb': 'collateral', 'book': '*'},
            {'subject': RATES_HOLDER, 'verb': 'collateral', 'book': BOOK + '/Rates'},
            {'subject': RATES_HOLDER, 'verb': 'validate', 'book': BOOK + '/FX'}], 'read': []}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob}, actor=ACTOR,
                   blob_refs=(blob,))
    finally:
        log.close()
    for seat in (ACTOR, SETTLER, HOLDER):
        assert sorted(called(actor=seat)) == ['CSA-A', 'CSA-B', 'CSA-D'], seat
    assert sorted(called(actor=FX_READER)) == ['CSA-A'], 'a node seat read a client held elsewhere'
    calling = [name for name, row in sorted(third.items()) if row['direction']]
    assert [row['key'] for row in worklist(actor=HOLDER)['calls']] == calling
    assert [(row['key'], row['may']) for row in worklist(actor=RATES_HOLDER)['calls']] == [
        (name, 'this seat does not record collateral: a seat holding collateral over {} '
               'does'.format(BOOK)) for name in calling if name == 'CSA-B'], \
        'a call listed where the seat only reads, or read as its own where the book is judged'
    assert worklist(actor=SETTLER)['calls'] == worklist(actor=FX_READER)['calls'] == [], \
        'a seat that may not post collateral has calls'
    binding.configure(base_url='http://testserver', session=CLIENT)
    try:
        assert binding.collateral_calls(date='2024-07-01', actor=FX_READER) == CLIENT.get(
            '/book/collateral', params={'date': '2024-07-01', 'actor': FX_READER}).json()
    finally:
        binding.SERVICE = None
    rolled(desk, FOURTH, 17.5)
    unmarked = CLIENT.get('/book/collateral', params={'actor': ACTOR})
    assert unmarked.status_code == 422 and 'no marks stand for 2024-07-03' in unmarked.json()[
        'detail'], 'the default day is not the book\'s own'


def test_every_back_office_answer_carries_what_its_declaration_names(recorded, desk):
    """WHAT THE DESK'S SCREENS SHOW IS WHAT THEIR DECLARATIONS NAME. Two clients trade under
    collateralised agreements, under four eyes and a fixings policy, on a curve solved from its
    quotes. Over two marked closes a fill is booked with no price, a payment settles at another
    amount than its diary's, another settles, a fee is filed, a trade and a structure's leg are
    restruck, a confirmation is disputed, collateral
    moves and the two-year quote and the rand move; the book then rolls a day on to a payment due
    and paid in part and one the bank owes under an agreement whose payments are held, and the
    second day's close is declared again on the moved market. Every screen is read: the positions,
    the strip, the paper, the seat, the diary on both days, the close's verdict, the cash, the
    calls, the worklist on both days, the marked days, the P&L with its explanation and live, the
    risk and the settlement file. Every answer carries no key its declaration does not name and
    every key it declares always, and every key declared is carried by one of them.

    Killing mutations: an undeclared key added to a diary row (`announced`); a declared key no
    worklist row carries (`WorkRow`).
    """
    from test_spine_engine import ANSWERED, unheld
    designated(recorded, processes=('pnl', 'settlement_export'))
    surviving(desk, 'CPTY_A', 'CPTY_B')

    def curve(rows):
        answer = CLIENT.post('/book/curve', content=dump(
            {'curve': 'ZAR', 'currency': 'ZAR', 'rows': rows}), headers=JSON)
        assert answer.status_code == 200 and answer.json()['written'], answer.text

    curve(STRIP)
    agreed_csa('CSA-A', 'CPTY_A', 'USD', 1_000_000.0, -500_000.0, 100_000.0)
    agreed_csa('CSA-B', 'CPTY_B', 'ZAR', 0.0, -50_000.0, 10_000.0)
    tomorrow = cashflow('CF-T', 10_000.0, THIRD)
    for deal, reference, price, agreement in (
            (LONG, 'EXEC-A', 17_800_000.0, 'CSA-A'), (EXPIRING, 'EXEC-P', 1_850_000.0, 'CSA-A'),
            (PAYING, 'EXEC-G', 1_850_000.0, 'CSA-A'), (tomorrow, 'EXEC-T', 180_000.0, 'CSA-B')):
        booked(deal, 1.0, reference, BOOK + '/FX', price, parent=None, agreement=agreement)
    booked(NEW, -1.0, 'EXEC-B', BOOK + '/Rates', 9_000_000.0, parent=None, agreement='CSA-B')
    booked(structure('PAIR', [cashflow('LEG-X', 40_000.0, START + pd.DateOffset(years=2)),
                              cashflow('LEG-Y', 60_000.0, START + pd.DateOffset(years=3))]),
           1.0, 'EXEC-S', BOOK + '/Rates', parent=None, agreement='CSA-B')
    closed_and_marked()

    booked(SPLIT, 1.0, 'EXEC-D', BOOK + '/Rates', None, parent=None, agreement='CSA-B')
    rolled(desk, END, 18.0)
    curve([dict(row, quote=row['quote'] + 0.10) if row['tenor'] == '2Y' else row
           for row in STRIP])
    settle({'subject': due('CF-P', '2024-06-30')['key']})
    paid = due('CF-G', '2024-07-01')
    settle({'subject': paid['key'], 'amount': 100_250.0, 'asset': 'ZAR', 'kind': 'payment',
            'reference': 'PAY-G', 'value_date': '2024-07-01'})
    settle({'subject': instrument_of('CF-A'), 'amount': -1_000.0, 'asset': 'ZAR', 'kind': 'fee',
            'reference': 'FEE-A', 'value_date': '2024-07-01'})
    amended = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': held()['CF-B']['deal_paths'][0],
        'fields': {'Amount': 600_000.0}, 'reference': 'CF-B'}), headers=JSON).json()
    assert amended['written'] is True, amended
    leg = CLIENT.post('/book/deals', content=dump({
        'action': 'amend', 'deal_path': held()['PAIR']['deal_paths'][0] + '/0',
        'fields': {'Amount': 45_000.0}}), headers=JSON).json()
    assert leg['written'] is True, leg
    moved('CSA-A', 50_000.0, 'USD', 'collateral', 'COL-A1', '2024-07-01')
    closed_and_marked()

    def read(path, **params):
        answer = CLIENT.get(path, params=params)
        assert answer.status_code == 200, (path, answer.text)
        return answer.json()

    disputed = CLIENT.post('/book/transition', content=dump({
        'subject': read('/book/worklist')['unconfirmed'][0]['key'], 'status': 'disputed',
        'reason': 'the client confirms another amount', 'actor': ACTOR}), headers=JSON)
    assert disputed.status_code == 200, disputed.text
    produced = {
        'PositionsView': [read('/book/positions')], 'ActivityPage': [read('/book/activity')],
        'EntitiesView': [read('/book/entities')], 'AgreementsView': [read('/book/agreements')],
        'SeatView': [read('/book/seat', actor=ACTOR)], 'DiaryView': [read('/book/diary')],
        'CashView': [read('/book/cash')], 'CollateralView': [read('/book/collateral')],
        'WorklistView': [read('/book/worklist')], 'MarkedDays': [read('/book/marks')],
        'PnlView': [read('/book/pnl', start='2024-06-28', end='2024-07-01', explain=True),
                    read('/book/pnl', start='2024-07-01'), read('/book/pnl', end='2024-06-28')],
        'RiskView': [read('/book/risk', actor=ACTOR)]}

    rolled(desk, THIRD, 17.5)
    settle({'subject': due('CF-T', '2024-07-02')['key'], 'amount': 4_000.0, 'asset': 'ZAR',
            'kind': 'payment', 'reference': 'PAY-T', 'value_date': '2024-07-02'})
    booked(cashflow('CF-H', 20_000.0, THIRD), -1.0, 'EXEC-H', BOOK + '/Rates', parent=None,
           agreement='CSA-B')
    hold = CLIENT.post('/book/transition', content=dump({
        'subject': 'CSA-B', 'status': 'held', 'reason': 'the client disputes the fee',
        'actor': ACTOR}), headers=JSON)
    assert hold.status_code == 200, hold.text
    produced['CloseVerdict'] = [read('/book/close/check', date='2024-07-02')]
    closed('2024-07-01')
    produced['WorklistView'].append(read('/book/worklist'))
    produced['DiaryView'].append(read('/book/diary'))
    exported = CLIENT.post('/book/settlements', content=dump(
        {'due_before': '2024-07-02', 'actor': ACTOR}), headers=JSON)
    assert exported.status_code == 200, exported.text
    produced['SettlementFile'] = [exported.json()]

    assert sorted(produced) == sorted(ANSWERED[
        'test_every_back_office_answer_carries_what_its_declaration_names'])
    wrong = unheld(produced)
    assert wrong == [], '\n'.join(wrong)
