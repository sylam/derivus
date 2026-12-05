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

"""Record readings, activity log, diary, worklist, PnL, collateral, official close, and settlements routes."""

from .spine import (AGREEMENT_STATE, HOLDING_AMOUNTS, SETTLED, SETTLES, Collateral, PnL, book_name,
                    decoded, diary, export_settlements, judge_calculation, paper, replay)
from . import (PATHS_FILE, Context, bootstrappers, content_hash, desk_file, dv_home, instruments,
               riskfactors, solve_deal_field, spine, structures, utils)
from .calculation import SACCR, Diary, calculation_class
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from .service_answers import (
    ResultJob, DealMark, FactorRisk, QuoteRisk, PairRisk, SurfaceVega, PositionMark, RiskView,
    SpineBlock, TICKET_STATES, Ticket, Position, PositionsView, Moved, ActivityRow, ActivityPage,
    MOVEMENT_KIND, MOVEMENT_SUBJECT, MOVEMENT_ASSET, Movement, Balance, CashView, MarkedDay,
    MarkedDays, LIVE_END, PnlMarks, PnlView, CollateralView, MOVES, DECLARED_BY, RECORDED,
    Entity, EntitiesView, Agreement, AgreementsView, AgreementDeclared, TermsMoved,
    LimitsDeclared, DeclaredLimits, DiaryRow, DiaryView, WorkRow, ListDeclared, WorklistView,
    SeatView, CloseVerdict, SettlementFile, RECALC_SAID, Recalc, RecalcQueued, CreditLimit,
    XvaRow, Funding, XvaView, STEPPED, Increment, XvaProfile, QUOTE_READ, STANDS, ACCEPTED,
    QUOTED, PINNED, Booked, Booking, PendingQuote, QuoteGiven, QuotesView)
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from .schema import (EXPOSURES, PRICES_KEY, mapping, ancestors, completed, deal_at, declared_block,
                     declared_defaults, declared_factors, declared_fields, declared_settlements,
                     engine_default, explicit, ignored, instrument_of, is_set, job_children,
                     live_deals, netting_sets, partition_market_price, quote_stamps, quote_table,
                     remove_deal,
                     settlement_days, sniff_indent, splice_deal, stated_messages, tables_of,
                     tenor_fields, update_market_quote, validate_instrument, value_message, walk,
                     walk_job_deals, Answer, F, UNSET, emit_answers, holds, read_row, deal_class,
                     stated)
from .config import Config, ModelParams, as_json
import asyncio
import base64
from .instruments import construct_instrument
from copy import deepcopy
from operator import getitem
import hashlib
from itertools import count, islice
import json
import pandas as pd
from functools import reduce
from . import service as _s
from .service import (
    Book, DOORBELL, DOORBELL_SECONDS, EXECUTOR, Job, LOG, REPLICA_PAGE, app, as_of, book,
    close_market, enclosing_set, executed, folds, greek_rows, live_book, load, market_of, placed,
    plain, polled, queued, quote_run, refusals, risk_etag, settled, stamp, table)


# ------------------------------------------------------------------------------------------------
# The record's own readings. Every verb below is a READ: nothing here appends, and a divergence
# between the file and the log is a reading the desk acts on rather than a refusal that blocks it.

#: How long a diary request waits on the one worker before it says so instead of hanging a client.
DIARY_SECONDS = 300.0

#: What a row whose index no `fixings` policy orders says instead of a source. A reading never
#: refuses, so the row stands due and names why the record cannot answer it.
UNRESOLVED = ('the fixings policy in force orders no source for {}, so the record cannot say which '
              'print is in force: declare the order and this row answers itself')

#: What a close check is asked for: one day, and nothing that is not one.
#: What a strip is asked to read from: a position, and nothing that is not one.
NOT_AN_LSN = ('{!r} is not a position: `since` takes the `lsn` the last page answered, or nothing '
              'at all for the newest page')

#: The market a close is declared on when the caller names none and the record designates none for
#: its P&L. Officialness is a property of the NAME rather than of the data, and this is the name a
#: desk's own close carries.
OFFICIAL_MARKET = 'official'


class DiaryJob:
    """The diary's schedules as ONE unit of queued work at a base valuation's cost class: the deals
    of `compiled`, the book `document`'s compile (`diary_of`), constructed and their schedules
    bound and read, nothing priced - a deal setup over the whole market, kept off the poll path."""

    def __init__(self, document, compiled):
        self.document, self.compiled = document, compiled

    def run_job(self):
        return None, {'Results': {}, 'Stats': {'Diary': {'as_of': as_of(), 'rows': diary(
            load(self.compiled), booked_instruments(self.document))}}}


def booked_instruments(document):
    """`{deal path: instrument address}` for every deal the file holds: the address a fill names,
    so a diary row and the record's position are the same instrument, keyed by path since
    references are not unique in a book. A compiled job keeps the file's paths and announces
    nothing for a node it ignores, so a clip left on terms a restrike moved names nothing, and a
    partial unwind, a second node of the same terms, is the one instrument its first is."""
    return {path: spine.instrument_address(node) for path, node in walk_job_deals(document)}


def file_positions(document, known):
    """`{instrument address: [{deal_path, reference}]}` for what the FILE holds.

    A node the record already names is a position and the walk stops there - a structure is ONE
    instrument and its legs ride inside its own hash. A FRAME is walked through rather than
    reported: a netting set, empty or not, and a container the record never booked that holds a
    node it did. A container nobody booked anything in is a trade nobody booked, whole.
    """
    containers, found, frames = mapping['Instrument']['containers'], {}, set()
    # the walk asks whether to go under a node after the loop has read it, so each is hashed once
    for path, node in walk_job_deals(document, lambda node: id(node) in frames):
        address = spine.instrument_address(node)
        if address not in known and (
                is_set(node) or node['Instrument']['.Deal'].get('Object') in containers
                and any(spine.instrument_address(inner) in known
                        for _, inner in walk_job_deals(node.get('Children', [])))):
            frames.add(id(node))
        else:
            found.setdefault(address, []).append(
                {'deal_path': path, 'reference': node['Instrument']['.Deal'].get('Reference')})
    return found


def held_at(document, known):
    """`{(instrument, agreement): [{deal_path, reference, client}]}` - where `document` holds each
    position (`file_positions`), keyed under its enclosing netting set's `Reference` (or None) with
    that set's counterparty as `client`."""
    held = {}
    for instrument, nodes in file_positions(document, known).items():
        for node in nodes:
            placed = enclosing_set(document, node['deal_path']) or {}
            held.setdefault((instrument, placed.get('Reference')), []).append(
                dict(node, client=_s.set_terms(placed)[0] or None))
    return held


def amended_head(moved, instrument):
    """The instrument `instrument`'s amendment chain ends at, `moved` being `{instrument:
    amended_to}` - the terms the file holds a restruck deal under."""
    seen = set()
    while instrument in moved and instrument not in seen:
        seen.add(instrument)
        instrument = moved[instrument]
    return instrument


def named_trades(document, instruments):
    """`{instrument: {reference, deal_path}}` - what a reader is told each of `instruments` is: the
    first node the file holds it at, else the record's own copy of its terms with no path, and
    nothing where this box's store lacks that copy too."""
    found = {}
    for path, address in (booked_instruments(document) if document else {}).items():
        if address in instruments and address not in found:
            found[address] = {'deal_path': path, 'reference': deal_at(document, path)[
                'Instrument']['.Deal'].get('Reference')}
    kept = set(instruments) - set(found) and spine.folded(
        lambda log: set(filter(log.store.has, set(instruments) - set(found))))
    for address in kept or ():
        try:
            found[address] = {'deal_path': None,
                              'reference': spine.stored(address).get('Reference')}
        except (ValueError, AttributeError):
            pass  # bytes another writer filed under the address are no terms to name it by
    return found


def client_names():
    """The name the record declares for a legal entity, as a lookup, one it declares none for
    read as itself."""
    names = {entity: row['name'] for entity, row in spine.declared_entities().items()}
    return lambda entity: names.get(entity, entity)


def trade_label(names, clients, instrument, counterparty):
    """What a reader is told a trade is: its reference among `names` (`named_trades`), else the
    head of its instrument's address, for the client its `counterparty` names (`client_names`)."""
    return '{} for {}'.format(names.get(instrument, {}).get('reference') or instrument[:12],
                              clients(counterparty))


def moved_fields(one, other, fields=None, passed=(), at=''):
    """`[(term, was, became)]` - every term the two blocks `one` and `other` read differently,
    sorted, each as `fields` declares it by name, the block's `Object`'s where None: a container's
    terms by their dotted path through it, a term not stated reading as its declared default and a
    table of no rows as nothing; a path among `passed` is never a change."""
    if fields is None:
        fields = declared_fields(deal_class(one.get('Object') or other.get('Object')))
    moved = []
    for key in sorted(set(one) | set(other)):
        term, field = at + key, fields.get(key)
        was, became = (read_term(block.get(key), field) for block in (one, other))
        if term in passed:
            continue
        if field is not None and holds(field) and isinstance(was, dict) \
                and isinstance(became, dict):
            moved += moved_fields(was, became, {f.name: f for f in field.parts}, passed,
                                  term + '.')
        elif was != became:
            moved.append((term, was, became))
    return moved


def read_term(value, field):
    """What a term reads as: `value` where it is stated (`schema.stated`), else the default `field`
    declares, in the form a document states it (`engine_default`, as the wire writes it) so a
    period or a percent left out equals the same one stated, a table's `'null'` stating no rows;
    None where neither says anything."""
    default = UNSET if field is None or field.default is UNSET else as_json(engine_default(field))
    return next((held for held in (value, default)
                 if held is not UNSET and stated(held) and held != 'null'), None)


def moved_legs(one, other, at=()):
    """Each field the legs `one` restruck to `other` moved, `{field, was, became, leg}`, `leg` the
    leg's place below its structure as a deal path, where the two hold the same legs."""
    if len(one) != len(other):
        return
    for position, (was, became) in enumerate(zip(one, other)):
        leg, terms = at + (position,), [node['Instrument']['.Deal'] for node in (was, became)]
        for field, before, after in moved_fields(*terms):
            yield {'field': field, 'was': before, 'became': after, 'leg': '/'.join(map(str, leg))}
        yield from moved_legs(was.get('Children') or [], became.get('Children') or [], leg)


#: How many terms or limits the strip's sentence names one by one before it counts them instead.
FEW_FIELDS = 3


def restrike(was, became, passed=()):
    """`(changed, words)` for the terms `was` restruck to `became` (`moved_fields`, a path among
    `passed` never a change): `[{field, was, became}]` in wire form, and what the strip's sentence
    says of them - each field with its two values where few, one holding legs by its name alone,
    else how many, and that no term moved where the two read alike. None and nothing where either
    is not held. A structure's legs say each field they moved under the `leg` it sits at
    (`moved_legs`), and stand whole as one change only where they say none."""
    if was is None or became is None:
        return None, ''
    legs = list(moved_legs(was.get('Children') or [], became.get('Children') or []))
    changed = [{'field': field, 'was': before, 'became': after} for field, before, after in
               moved_fields(was, became, passed=[*passed, *(['Children'] if legs else [])])] + legs
    if not changed:
        return changed, ': no term moved'
    if len(changed) > FEW_FIELDS:
        return changed, ': {} fields'.format(len(changed))

    def said(row):
        held = [plain(row[side]) for side in ('was', 'became')]
        return row['field'] if any(isinstance(one, (tuple, dict)) for one in held) else (
            '{} {} to {}{}'.format(row['field'], *held, ' on leg {}'.format(row['leg'])
                                   if 'leg' in row else ''))

    return changed, ': ' + ', '.join(map(said, changed))


def uncarried(document):
    """The sentence naming the days the record never carried the book's unpaid money over
    (`UNCARRIED`), where the book's day stands past the day after the latest carry
    (`spine.carried_to`), which no write through the service leaves it, and the roll from that day
    to the book's would carry a row its diary no longer announces; None otherwise."""
    day = pd.Timestamp(spine.base_day(document))
    carried = spine.carried_to(official_market(), book_name(document), folds())
    after = carried and pd.Timestamp(carried) + pd.Timedelta(days=1)
    if not carried or day <= after:
        return None
    # what `trailed` would carry rolling from the day after the carry, its diary read on this thread
    before = deepcopy(document)
    before['Calc']['Calculation']['Base_Date'] = {'.Timestamp': str(after.date())}
    last = str((day - pd.Timedelta(days=1)).date())
    lost = {row['key'] for row in close_verdict(announced(
        before, hub_diary(before, here=True)['rows']), last)['unsettled'] if row['key']}
    if not lost - {row['key'] for row in announced(
            document, hub_diary(document, here=True)['rows'])}:
        return None
    return UNCARRIED.format(day.date(), carried, after.date(), last)


#: What a book whose day was moved outside the service past its latest carry is told.
UNCARRIED = ('the book stands on {} and the record last carried what it leaves unpaid to {}, so '
             'what fell due from {} to {} was never carried and is on no diary, worklist or '
             'settlement file: set the day back to the first of those days and roll it forward '
             'through the service, which carries it')


def spine_block(document):
    """The record's position and close state for `GET /book/status`: `head` and `head_lsn` where
    the log stands, `paper` the LSN the paper last moved at (`spine.papered`), `uncarried` where
    a day moved past its carry, and `close`."""
    if not spine.configured():
        return None
    head_lsn, head_hash = spine.head()
    market, closes, marks = pnl_marks(document, designated=False)
    day = spine.base_day(document)
    close = {row['date']: row for row in closes}.get(day)
    return {'head': head_hash, 'head_lsn': head_lsn, 'paper': spine.papered(),
            'uncarried': uncarried(document),
            'close': {'market': market['name'], 'stands': bool(closes), 'marked': day in marks,
                      'owes': close is not None and owes_marks(
                          close, marks, book_name(document)),
                      'tolerance': spine.package().oracle.PNL in spine.tolerances()}}


def answered(rows, lsn=None):
    """Every diary row as the record answers it at `lsn`, in one fold for the whole diary: the
    `agreement` it is due under where the record declares it, else None; a payment or a premium as
    the filing standing against its key settles it (`verbs.settlement`), with the `held` a hold
    over the bank's payment carries (`spine.holds`), and its `direction` that of what it still owes
    (`verbs.direction`); a fixing the administrator whose print satisfies it, one whose index no
    `fixings` policy orders due with the reason; an expiry somebody elected needing nothing. Under
    no home, the compile's rows under no agreement."""
    if not spine.configured():
        return [dict(row, agreement=None) for row in rows]
    state = spine.lifecycle(lsn)
    moved = {row['subject']: row for row in state['transitions']}
    declared, paid, against = {row['agreement'] for row in spine.agreements(lsn)}, {}, {}
    verbs = spine.package().verbs
    for row in spine.cash(lsn):
        if row['kind'] == verbs.PAYMENT and row['agreement']:
            paid.setdefault(row['subject'], set()).add(row['agreement'])
        if row['kind'] in SETTLES:
            against.setdefault(row['subject'], []).append(row)
    elections = {row['instrument']: row['elections'] for row in state['instruments']}
    observed, unresolved = spine.observations(
        lsn, {row['index'] for row in rows if row['index']})
    holds, answers = spine.holds(state['transitions']), []
    for row in rows:
        printed = observed.get((row['index'], row['due_date']))
        agreement = row['netting_set'] if row['netting_set'] in declared else None
        # another agreement's payment against the key settles nothing due under this one
        elsewhere = agreement is not None and agreement not in paid.get(row['key'], (agreement,))
        status, settled = (None, {}) if elsewhere else verbs.settlement(
            row['amount'], row['currency'], moved.get(row['key']), against.get(row['key'], ()),
            agreement)
        owes = spine.owed(dict(row, **settled))
        held = holds.get(agreement) if row['kind'] in SETTLES and owes is not None \
            and owes < 0 and (status or row['state']) != SETTLED else None
        answers.append(dict(
            row, agreement=agreement, state=status or row['state'], **settled,
            **({'held': held} if held else {}), direction=verbs.direction(owes),
            needs=None if elections.get(row['instrument']) else row['needs'],
            source=printed['source'] if printed else row['source'],
            reason=UNRESOLVED.format(row['index']) if row['index'] in unresolved else row['reason'],
            observed=printed['value'] if printed and row['observed'] is None else row['observed']))
    return answers


def announced(document, rows=None, book_etag=None):
    """The book's own diary `rows` - the hub's (`hub_diary`) where none are handed in - with the
    premiums its fills move (`spine.premiums`) and the rows the latest carry left unpaid that
    neither announces (`spine.carried`), in the diary's order and each as the record answers
    it (`answered`), with the `counterparty` of its netting set as the file holds it (`held_at`)
    and that `client`'s declared name (`client_names`); none of the three where no home is
    configured."""
    rows = hub_diary(document, book_etag=book_etag)['rows'] if rows is None else rows
    if not spine.configured():
        return answered(rows)
    own = rows + spine.premiums(book_name(document), folds())
    read = {row['key'] for row in own}
    carried = spine.carried(official_market(), book_name(document), folds())
    rows = answered(spine.ordered(own + [row for row in carried if row['key'] not in read]))
    # a client is a netting set, so a leg's row is its structure's set's
    parties, clients = {agreement: nodes[0]['client'] for (_, agreement), nodes in held_at(
        document, {row['instrument'] for row in rows}).items()}, client_names()
    return [dict(row, counterparty=party, client=party and clients(party)) for row in rows
            for party in (parties.get(row['netting_set']),)]


def official_market():
    """The market a desk's official close is declared on where a close names none: the one the
    `tiers` policy designates for the P&L, else `official`."""
    return spine.designation(spine.PNL) or OFFICIAL_MARKET


#: What the record answers of a diary row (`answered`, `close_verdict`): a close carrying the row
#: files it without them, to be answered again.
ANSWERED = ('agreement', 'settled', 'outstanding', 'age', 'held', 'direction', 'counterparty',
            'client')


def diary_document(document):
    """`document` with its `Calculation` held to what the diary reads of it (`Diary.READS`), so a
    field only a valuation reads neither refuses a diary nor moves its etag."""
    calculation = document['Calc']['Calculation']
    return dict(document, Calc=dict(document['Calc'], Calculation={
        key: calculation[key] for key in Diary.READS if key in calculation}))


def diary_etag(compiled):
    """What a diary reads, hashed - its cache key and the etag it answers: the deals, the calculation
    and the calendar of its compile `compiled` (`diary_of`), and not the market, a schedule being
    built from terms and a day, so a tick moves no row."""
    return stamp(compiled, 'Deals', 'Calculation', 'CalendDataFile')


def diary_of(document, actor, wait=True, here=False, book_etag=None):
    """The book's diary (`DiaryView`): compiled at the record's nets and prints on the request
    thread, its schedules read on the queue (`DiaryJob`) under the seat `actor`, asked before the
    cache is read, and kept under the compile's `diary_etag`, its result id's too, so two asks over
    an unmoved book and record are one job; and under `book_etag`, the etag the caller read the
    book at, beside where the record stands (`spine.platter`), so a read with neither moved compiles
    nothing. With `wait` false a miss answers None until that job has landed, and a book whose
    diary will not compile None; waiting, a 422. `here` reads a miss on this thread, the queue not
    asked: a write that may itself run on the one worker so reads."""
    spine.admit(spine.TELEMETRY, actor, book_name(document))
    diaries, read = live_book().diaries, book_etag and (book_etag, spine.platter())
    kept = read and diaries.get(read)
    if kept is not None:
        return kept
    try:
        # a READ never refuses: the book is compiled as written plus whatever the declared source
        # orders can fill, and an index nobody ordered reads unresolved on its own rows
        compiled = spine.compiled_job(diary_document(document), strict=False, runs=False,
                                      folds=folds(), market=market_of)
    except (KeyError, ValueError) as refused:
        stored = {'error': str(refused)}
    else:
        etag = diary_etag(compiled)
        result_id = content_hash({'diary': etag})
        kept = diaries.get(etag)
        if kept is None:
            job = DiaryJob(document, compiled)
            if here:
                try:
                    stored = {'status': 'done', 'stats': as_json(job.run_job()[1]['Stats'])}
                except Exception as error:  # what the worker would have filed of it
                    stored = {'error': str(error)}
            else:
                queued(Job(result_id, job, {}, spine.TELEMETRY, actor=actor,
                           book=book_name(document)))
                stored = waited(result_id) if wait else EXECUTOR.result(result_id) or {}
            if stored.get('status') == 'done':
                kept = diaries.put(etag, dict(stored['stats']['Diary'], etag=etag,
                                              result_id=result_id))
            # SUCCESSES ONLY, the `/book/risk` discipline: a diary that failed on what its etag
            # does not hold - the market - must re-run once the desk fixes it
            elif stored.get('status') == 'error':
                EXECUTOR.forget(result_id)
        if kept is not None:
            return diaries.put(read, kept) if read else kept
    if not wait:
        return None
    raise HTTPException(422, 'the book will not compile a diary: {}'.format(stored.get('error')))


def hub_diary(document, wait=True, here=False, book_etag=None):
    """The diary a READ answers from: the hub's own cache, compiled under `DV_SPINE_ACTOR` with the
    request's seat set aside (`spine.deployed`) - a read runs under no requester, whose seat only
    narrows what it is answered. `wait`, `here` and `book_etag` are `diary_of`'s."""
    with spine.deployed() as seat:
        return diary_of(document, seat, wait, here, book_etag)


def waited(result_id):
    """The stored result once the worker files it (`ComputeExecutor.awaited`). A diary is asked
    for interactively, so the request waits on the one worker rather than handing back an id to
    poll."""
    stored = EXECUTOR.awaited(result_id, DIARY_SECONDS)
    if stored is not None:
        return stored
    raise HTTPException(504, 'the diary did not compile within {:.0f}s - it is queued behind the '
                             'work this book is already doing'.format(DIARY_SECONDS))


def read_day(date):
    """`?date=` as the calendar day it names, by the record's one rule for a day
    (`derivus_spine.verbs.day`), or the 422 in its words - on a desk keeping no record too.

    A string compare against a row's `due_date` answers `legal` for an empty string and for a
    garbage one, which is a wrong answer to the only question the verb exists to ask.
    """
    with spine.translating():
        return spine.package().verbs.day(date)


def read_lsn(since):
    """`?since=` as the position it names, or None where it names NONE - unstated or empty, which
    is what a strip's first paint and a hand-typed URL both leave.

    `0` is a position and not an absence: it walks from genesis. Anything that is not a whole
    number of nought or more refuses by name rather than reading as one in silence.
    """
    if since is None or since == '':
        return None
    try:
        if int(since) >= 0:
            return int(since)
    except ValueError:
        pass
    raise HTTPException(422, NOT_AN_LSN.format(since))


def recorded():
    """The 404 a box that records nothing answers, asked WITHOUT a book: a replica carrying a home
    and no book still reads the record, and a fold that opens no document needs none."""
    if not spine.configured():
        raise HTTPException(404, spine.NO_RECORD)


def recording():
    """The live book under a configured home, or the 404 a box that records nothing answers."""
    live = live_book()
    recorded()
    return live


def recorded_at(filed, **fields):
    """What an act the record `filed` answers: where the fact stands, `{lsn}` under `recorded`,
    and then `fields`."""
    return dict(recorded={'lsn': filed['lsn']}, **fields)


class Refusal(HTTPException):
    """A refusal the service gives with `code`, the short stable name of its kind, beside its
    sentence."""

    def __init__(self, status, detail, code):
        super().__init__(status, detail)
        self.code = code


@app.exception_handler(StarletteHTTPException)
@app.exception_handler(RequestValidationError)
@app.exception_handler(spine.SpineRefused)
@app.exception_handler(utils.UnpriceableSchedule)
@app.exception_handler(Exception)
def refusal_answered(request, refusal):
    """Every answer that is no success: its status, its sentence as `detail` and `code`, the short
    stable name of its kind a client branches on (RFC 9457's `type`) - its own (`Refusal`,
    `SpineRefused`), else that of the record refusal it was raised in place of, else `refused`.

    A refusal raised with a status answers it; a record read this seat cannot open (`SpineRefused`:
    A READING NEVER 500s), a schedule the engine refuses by name and a request whose body or query
    does not read answer 422. Anything else answers 500 with `code` `error`, its `detail` the
    exception's type and message, and is logged with its traceback; Starlette raises it again once
    the answer is sent, for the server and for a test client that asks to see it."""
    if isinstance(refusal, StarletteHTTPException):
        detail = refusal.detail
    elif isinstance(refusal, RequestValidationError):
        detail = 'the request did not read, so nothing was done: {}'.format('; '.join(
            '{}: {}'.format('.'.join(map(str, error['loc'])), error['msg'])
            for error in refusal.errors()))
    elif isinstance(refusal, (spine.SpineRefused, utils.UnpriceableSchedule)):
        detail = str(refusal)
    else:
        LOG.error('%s %s failed', request.method, request.url.path, exc_info=refusal)
        return JSONResponse(status_code=500, content={'detail': '{}: {}'.format(
            type(refusal).__name__, refusal), 'code': 'error'})
    cause = refusal.__context__
    code = getattr(refusal, 'code', None) or (
        cause.code if isinstance(cause, spine.SpineRefused) else spine.REFUSED)
    return JSONResponse(status_code=getattr(refusal, 'status_code', 422),
                        headers=getattr(refusal, 'headers', None),
                        content={'detail': detail, 'code': code})


def sighted(document, sight, verb=None, rows=None):
    """Whether a seat whose `sight` this is sees an instrument of `document`, as a predicate: one
    the record holds at a node the seat holds `verb` at - any verb where none is named - a leg
    where its structure is held, and one the record holds nowhere - or none at all - where the
    book is. Yes throughout where nothing narrows the seat. `rows` are the positions standing."""
    if sight is None:
        return lambda instrument: True
    rows = spine.standing(folds=folds()) if rows is None else rows
    held = {row['instrument'] for row in rows}
    seen = {row['instrument'] for row in spine.visible(rows, sight, verb=verb)}
    legs = PnL.held_legs(job_children(document), held)
    book = spine.reaches(sight, book_name(document), verb)
    return lambda instrument: legs.get(instrument, instrument) in seen or (
        book and legs.get(instrument, instrument) not in held)


def positions_standing():
    """Every position standing on the record at its head (`spine.standing`): one netted to nothing
    stands, and one amended onto other terms, which carry its quantity, does not."""
    return [row for row in spine.standing(folds=folds())
            if row['quantity'] or row['amended_to'] is None]


@app.get('/book/positions', summary="The record's positions, each where the book file holds it")
def book_positions(actor: str = None):
    """`{positions}` - every position standing on the record at its head, as the fold keys it:
    the instrument, the agreement and the portfolio it sits under, its counterparty, the NET
    quantity in units of the instrument and the clips behind it, `first_fill`, the fill that opened
    it - `{actor, lsn, at}` - which a restrike carries onto the terms it moves it to, and
    `judged_at`, the node a restrike, an election or a delete of its instrument is judged at, null
    where nothing of it is held and such an act is judged at the book (`spine.standing`).

    Beside each, where the book FILE holds it: `deal_paths` are the nodes carrying that instrument
    under that agreement's set - the first the one the book prices at the net, any later one a
    clip it ignores - and `reference` and `object` the first one's. A position netted to nothing
    stands at a quantity of nothing beside the nodes it sat at, so a screen can say it closed; one
    amended onto other terms stands no more, its quantity carried onto them - the record keeps its
    history - and one the file does not hold answers no path, which `/book/reconcile` names. One
    whose instrument has EXPIRED at the book's date stands until the day it settles, `expired` and
    `settles` saying when, and rolls off on that day - read off the record's own terms where the
    file has lost it, and null on a box whose store lacks those too.

    `tickets` are what books it, each with its own status, the `tier` it fell in, `fell_past` the
    sentence of each check an earlier tier failed on - empty where it fell in the first tier read,
    null where it was routed before they were filed - `size`, `{currency: amount}`, the notional
    the last cap on its route read, null where none did, and, while pending, `waits_on`, that tier's
    sentence for the seat it wants - a restrike's in place of the clips it restruck - `status`
    `spine.CLOSED` where the position holds nothing, else the first of `spine.STATUSES` among them,
    a rejected ticket holding no quantity deciding nothing
    (`spine.decides`), and `pending` the quantity awaiting a second seat: a pending trade prices,
    settles and exports all the same - the status is workflow, not economics. Each ticket's
    `confirmation` and the position's say where its match with the counterparty stands, off the
    fold the worklist reads (`spine.confirmation`). `actor` is the seat
    reading, which sees the positions under the nodes it holds any grant at (`spine.visible`), its
    own tickets' waits among them. 404 where no home is configured.
    """
    document, _ = recording().read()
    standing = spine.visible(positions_standing(), spine.sight(actor))
    wanted = {row['instrument'] for row in standing}
    held, legs = held_at(document, wanted), PnL.held_legs(job_children(document), wanted)
    diaried = [dict(row, instrument=legs.get(row['instrument'], row['instrument']))
               for row in hub_diary(document)['rows']]
    lost = ({row['instrument'] for row in standing if row['book'] == book_name(document)}
            - {instrument for instrument, _ in held})
    # what the file no longer carries announces its days off the record's own terms, where this
    # box's store holds them - a copy that never pulled them can name neither day
    lost = lost and spine.folded(lambda log: set(filter(log.store.has, lost)))
    if lost:
        diaried += diary_rows(PnL.marks_job(document, PnL.held_terms(document, lost)), None)
    ended = expiries(diaried, spine.base_day(document))
    rows = []
    for row in standing:
        expired, settles = ended.get(row['instrument'], (None, None))
        if expired is None or settles is not None:
            rows.append(dict(row, expired=expired, settles=settles))
    def terms_of(instruments):
        def read(log):
            return {inst: spine.stored(inst, log) for inst in instruments if log.store.has(inst)}
        return spine.folded(read) if instruments else {}

    missing_paths = {row['instrument'] for row in rows
                     if not held.get((row['instrument'], row['agreement']))}
    stored_terms = terms_of(missing_paths)
    answer = []
    for row in rows:
        paths = [node['deal_path'] for node in held.get((row['instrument'], row['agreement']), ())]
        deal = (deal_at(document, paths[0])['Instrument']['.Deal'] if paths
                else stored_terms.get(row['instrument'], {}))
        answer.append(dict(row, deal_paths=paths, reference=deal.get('Reference'),
                           object=deal.get('Object')))
    return {'positions': answer}


def expiries(rows, today):
    """`{instrument: (expired, settles)}` for every instrument the diary `rows` say has EXPIRED at
    `today` - the engine's own answer - with the last day a payment of it falls after that date,
    or None once none does: a trade settling at T+2 is still held at T+1. A structure held whole -
    its legs' rows carrying it as their instrument - has expired once every leg has, on the latest
    of their days."""
    ends = {}
    for row in rows:
        if row['instrument'] and row['kind'] == Diary.EXPIRY:
            ends.setdefault(row['instrument'], []).append(row)
    expired = {instrument: max(row['due_date'] or '' for row in found)
               for instrument, found in ends.items()
               if all(row['state'] == Diary.EXPIRED for row in found)}
    settles = {}
    for row in rows:
        if (row['instrument'] in expired and row['kind'] == Diary.PAYMENT
                and (row['due_date'] or '') > today):
            settles[row['instrument']] = max(row['due_date'], settles.get(row['instrument'], ''))
    return {instrument: (day or None, settles.get(instrument))
            for instrument, day in expired.items()}


@app.get('/book/activity', summary="The record's own strip - one line per event")
def book_activity(since: str = None, limit: int = 200, actor: str = None, deal_path: str = None,
                  agreement: str = None, entity: str = None):
    """`ActivityPage` - one line per event, newest last, beside the cursor to ask again from.

    The `activity` fold reads envelopes alone, so every event has its line, a type with no sentence
    its own name; the page's rows are then told (`told`): each names what it is about and who did
    it, and says what it opens - a restrike, what it moved.

    A PAGE WALKS THE RECORD FORWARD. With `?since=` it is the OLDEST `limit` rows after that
    position and the cursor THE LAST ROW DELIVERED, so a reader asking again with it reaches every
    event and steps over none; with none, an empty one included, it is the NEWEST `limit` rows and
    the cursor the head. `?since=0` walks from genesis, one past the head answers the head with no
    rows, and a `limit` of zero or less answers no rows with the cursor unmoved. `actor` is the
    seat reading, which sees the events of the books it holds a grant at, the cursor walking past
    the rest. `deal_path` asks for ONE TRADE - the rows opening the node at that path, every earlier
    set of terms its restrikes link to it included - and `agreement` and `entity` for the rows
    opening that agreement or legal entity - asked by more than one, the rows opening all of them
    - each row told to find them, the page and its cursor walking those rows alone. 404 where no
    home is configured.
    """
    recorded()
    projections = spine.package().projections
    projector = projections.PROJECTORS['activity']
    start, wanted = read_lsn(since), max(limit, 0)
    # the strip's own (lsn, state) pair, its state being its history: a seed file minted at a close
    # is not what a page wants, and the fold applies only what came after the cursor
    seed = None if not start else {'projector': projector.name, 'version': projector.version,
                                   'lsn': start, 'state': projector.initial()}

    def read(log):
        return projector.rows(projections.fold(log, projector, seed=seed)), log.head()[0]

    (rows, head), sight = spine.folded(read), spine.sight(actor)
    asked = {key: value for key, value in (('deal_path', deal_path), ('agreement', agreement),
                                           ('entity', entity)) if value is not None}
    if asked:
        # what a row is about is known once it is told, so an asked page is cut after
        rows = [row for row in told(spine.visible(rows, sight, 'book'))
                if all(row[key] == value for key, value in asked.items())]
    rows = rows[:wanted] if start is not None else rows[max(len(rows) - wanted, 0):]
    # an empty page under a cursor keeps the cursor, so a walker never skips what it did not
    # read; a cursor past the head answers the head
    cursor = min(start, head) if start is not None else head
    return {'lsn': rows[-1]['lsn'] if rows and start is not None else cursor,
            'rows': rows if asked else told(spine.visible(rows, sight, 'book'))}


def told(rows):
    """The strip's `rows` as a reader is told them (`telling`), or - where this box cannot open
    what they say, a crypto-shredded class - each with the fold's own sentence, `by` its actor and
    nothing to open: the strip reads whatever the record withholds."""
    try:
        return telling(rows)
    except spine.SpineRefused:
        return [dict(row, by=row['actor'], **UNTOLD) for row in rows]


#: What a strip row is told it opens where it names nothing: no trade, paper, client or restrike.
UNTOLD = dict.fromkeys(('deal_path', 'agreement', 'entity', 'changed'))


def telling(rows):
    """The strip's `rows`, each its `summary` naming the trade, agreement or client it is about -
    a refusal, a hold and a release with the reason it states, a write of the market the act and
    what it moved, a filing of the credit limits its act and what it moved (`limits_restated`) -
    `by` who did it - the refused seat
    on a denial, the tier on the hub's own approval - and the `deal_path`, `agreement` and
    `entity` it opens, null where it names none. A restrike's `changed` is the terms it moved
    (`restrike`), a restatement's of an agreement those it moved of the declaration it stood over
    (`agreement_moved`) and a filing's of the credit limits each limit it moved, set or withdrew of
    those standing before it, each sentence naming them where few, null on every other row and
    where this box's store lacks either set of terms. A box serving no book names a trade off the
    record's own copy of its terms, at no path."""
    if not rows:
        return rows
    document = None if _s.BOOK is None else _s.BOOK.read()[0]
    bodies, standing, clients = spine.bodies([row['lsn'] for row in rows]), spine.standing(
        folds=folds()), client_names()
    holders = {row['instrument']: row for row in standing}
    booked = {entry['ticket']: entry['lsn'] for row in standing for entry in row['tickets']}
    fills = {spine.fill_key(entry['instrument'], entry['execution_reference']): (
        row['instrument'], entry) for row in standing for entry in row['tickets']}
    kinds, verdicts = {row['lsn']: row['event_type'] for row in rows}, ('approval', 'rejection')
    # a verdict's trade is the event its ticket was booked by: in the page, else where it stands
    trades = {body['ticket']: lsn for lsn, body in bodies.items()
              if kinds[lsn] in ('fill', 'amendment') and body.get('ticket')}
    signed = spine.bodies(sorted({booked[body['plan_hash']] for lsn, body in bodies.items()
                                  if kinds[lsn] in verdicts and body['plan_hash'] not in trades
                                  and body['plan_hash'] in booked}))
    bodies.update(signed)
    trades.update((body['ticket'], lsn) for lsn, body in signed.items())

    def about(kind, body):
        # the instrument an event booked, restruck, signed or settled, and the act it names
        if kind in verdicts:
            body = bodies.get(trades.get(body['plan_hash']))
        if body is not None and kind in verdicts + ('fill', 'amendment'):
            return body.get('amended_to') or body['instrument'], body
        if kind == 'status_transition' and body['subject'] in fills:
            return fills[body['subject']]
        return None, None

    held = {row['lsn']: about(row['event_type'], bodies[row['lsn']]) for row in rows
            if row['lsn'] in bodies}
    # the terms each restrike moved from and to, where this box's store holds them
    restruck = {bodies[row['lsn']][key] for row in rows if row['event_type'] == 'amendment'
                for key in ('instrument', 'amended_to')}
    terms = spine.folded(lambda log: {address: spine.stored(address, log) for address in restruck
                                      if log.store.has(address)}) if restruck else {}
    # the terms each restatement of an agreement filed, and those of the declaration it stood over
    restated = {row['lsn']: bodies[row['lsn']].get('supersedes') for row in rows
                if row['event_type'] == 'agreement_declared'
                and bodies[row['lsn']].get('supersedes')}
    papers = declared_terms(list(restated) + list(restated.values()))
    # a row opens the terms the file holds now, a restruck deal's last
    moved = {row['instrument']: row['amended_to'] for row in standing if row['amended_to']}
    now = {instrument: amended_head(moved, instrument) for instrument, _ in held.values()
           if instrument}
    names = named_trades(document, set(now) | set(now.values()))
    package = spine.package()
    writer, moved_under = package.vocabulary.WRITER, package.verbs.moved_under
    capability, policy, who_pays = package.capability, package.policy, package.verbs.who_pays
    # the tiers that routed each automatic signature, as they stood when it was filed
    autos = [row['lsn'] for row in rows
             if row['event_type'] == 'approval' and row['actor'] == writer]
    routed = spine.folded(lambda log: {lsn: policy.tiers_in_force(log, lsn)
                                       for lsn in autos}) if autos else {}

    def capped(act, tiers):
        # the size the tier's cap read the ticket at, and the cap, in the cap's currency
        tier = next((row for row in (tiers or {}).get(policy.TIERS_SECTION, ())
                     if row['name'] == act.get('tier')), {})
        cap = tier.get(package.tiers.NOTIONAL)
        size = cap and (act.get('size') or {}).get(cap['currency'])
        return '' if size is None else ', {} under its cap of {}'.format(
            package.verbs.money(size, cap['currency']),
            package.verbs.money(cap['amount'], cap['currency']))

    def said(row):
        kind, body, actor = row['event_type'], bodies.get(row['lsn']), row['actor']
        instrument, act = held.get(row['lsn'], (None, None))
        answer = dict(by=actor, **UNTOLD)
        if body is None:
            return answer
        if instrument is not None:
            position = holders.get(instrument, {})
            what = trade_label(names, clients, instrument, position.get('counterparty'))
            answer.update(deal_path=names.get(now[instrument], {}).get('deal_path'),
                          agreement=body.get('agreement') or body.get('netting_set')
                          or position.get('agreement'))
        if kind == 'fill':
            quantity, price = float(body['quantity']), body.get('price')
            return dict(answer, summary='{} {}{} under {}{}, execution {}'.format(
                'booked' if quantity > 0 else 'unwound',
                '' if abs(quantity) == 1 else '{:g} of '.format(abs(quantity)), what,
                answer['agreement'], '' if price is None else ', {}'.format(who_pays(
                    -quantity * float(price),
                    body.get('currency') or 'in a currency it does not name')),
                body['execution_reference']))
        if instrument is not None:
            if kind == 'amendment':
                changed, words = restrike(terms.get(body['instrument']),
                                          terms.get(body['amended_to']))
                return dict(answer, changed=changed, summary='amended the terms of {}{} - a '
                            'restrike, ticketed again'.format(what, words))
            if kind == 'rejection':
                return dict(answer, summary='refused {}: {}'.format(what, body['reason']))
            if kind == 'approval' and actor == writer:
                return dict(answer, by='tier {}'.format(act.get('tier')), summary='signed {} '
                            'automatically: its tier needs no second seat{}'.format(
                                what, capped(act, routed.get(row['lsn']))))
            if kind == 'approval':
                return dict(answer, summary='signed {}'.format(what))
            return dict(answer, summary='{} {}, execution {}{}{}'.format(
                body['status'], what, act['execution_reference'], money(body),
                ': ' + body['reason'] if body.get('reason') else ''))
        if kind == 'capability_denied':
            return dict(answer, by=body['subject'],
                        summary='refused: holds no {} scope over {}, so its {} was not '
                                'filed'.format(body['verb'], body['book'],
                                               body['attempted_type'].replace('_', ' ')))
        if kind == 'agreement_declared':
            changed, words = agreement_moved(papers.get(body.get('supersedes')),
                                             papers.get(row['lsn']))
            return dict(answer, agreement=body['agreement'], entity=body['entity'],
                        changed=changed, summary='{} agreement {} ({}) with {}{}'.format(
                            'restated' if body.get('supersedes') else 'declared',
                            body['agreement'], body['kind'], clients(body['entity']), words))
        if kind == 'entity_declared':
            return dict(answer, entity=body['entity'], summary='{} {} ({}) as a legal entity{}'
                        .format('restated' if body.get('supersedes') else 'declared',
                                body['name'], body['entity'], ' under {}'.format(
                                    body['parent']) if body.get('parent') else ''))
        if kind == 'status_transition':
            paper = moved_under(body)
            return dict(answer, agreement=paper, summary='{} {}{}{}'.format(
                body['status'], paper or body['subject'], money(body),
                ': ' + body['reason'] if body.get('reason') else ''))
        if kind == 'market_written':
            return dict(answer, summary='{}: moved {}'.format(
                _s.MARKET_MEANING[body['act']][0], ', '.join(body['touched'])))
        if capability.act_of(kind, body) == policy.LIMITS_POLICY:
            changed, words = limits_restated(spine.limits(row['lsn'] - 1), spine.stored(
                body['blob'])[policy.LIMITS_SECTION], clients)
            return dict(answer, changed=changed,
                        summary=capability.ACT_MEANING[policy.LIMITS_POLICY][0] + words)
        return answer

    def money(body):
        return '' if body.get('amount') is None else ' - {} {:,.2f} {}'.format(
            body.get('kind') or 'paid', float(body['amount']), body.get('asset') or '')

    return [dict(row, **said(row)) for row in rows]


@app.get('/book/markets', summary="The record's markets - the closes, the names, the snapshots")
def book_markets():
    """`{lsn, names, closes, snapshots}` - the `markets` fold at the head.

    The official close standing per market carries the LSN of the close it RESTATED, a close being
    superseded by a new close rather than corrected in place, so what a market was marked at before
    is still readable; beside them the names a values vector was declared under and the snapshots
    registered against a book. 404 where no home is configured.
    """
    recorded()
    lsn, rows = spine.markets(head=True)
    return dict(rows, lsn=lsn)


@app.post('/book/markets', summary='Point a market name at the values the book is carrying')
def book_market_declared(request: dict):
    """`{name, actor}` - declare the market `name` over the live book's own values vector.

    OFFICIALNESS IS A PROPERTY OF THE NAME. Every values vector lives identically in the store, and
    `official` moves onto one only by a declaration from a `mark`-scoped seat - which the record
    enforces at the append, in its own words, so this verb does not restate it. A
    `private/<subject>/<name>` board is the same call under a different name, with one rule: the
    subject in the name must be the seat declaring it, so the name and the fold cannot disagree
    about who owns a board. 404 where no home is configured.
    """
    document, _ = recording().read()
    declared = load(document).declare_market(request.get('name'), actor=request.get('actor'))
    return recorded_at(declared, name=declared['name'], values_hash=declared['values_hash'])


@app.get('/book/files', summary='The files the record declares, beside the two the book names')
def book_files():
    """`{files}` - the file standing under each name the record declares: its `kind`, the `blob`
    its bytes are stored under, the declaration it replaced (`supersedes`), who declared it where,
    and `matches`, which of the files the live book names - `MarketDataFile` or `CalendDataFile` -
    holds that content now, by digest (`Context.files`), null where neither does. 404 where no
    home is configured."""
    document, _ = recording().read()
    named = {digest: key for key, digest in Context().files(document).items() if digest}
    return {'files': [dict(row, matches=named.get(row['blob'])) for row in spine.files()]}


@app.post('/book/files', summary='Declare a file a job names, by its content')
def book_file_declared(request: dict):
    """`{name, kind, path, actor}` - declare the bytes the file at `path` holds on this box under
    `name`, its `kind` `market` or `calendar`: the record keeps them under their sha256, the digest
    a run of a job naming the file reports reading, which a replay of that run reads them by. A job
    still names its files by path, and runs as it always did whatever is declared. The act is
    `mark` over the firm, enforced by the record in its own words. 404 where no home is
    configured."""
    recorded()
    try:
        data, _ = Context().digest(request['path'])
    except OSError as unread:
        raise HTTPException(422, 'the file to declare is not readable here: {}'.format(unread))
    filed = spine.declare_file(request.get('name'), request.get('kind'), data,
                               actor_name=request.get('actor'))
    return recorded_at(filed, name=filed['name'], blob=filed['blob'])


@app.get('/paths', summary='Where this workstation reads each file the served book names')
def file_paths():
    """`{path_transform, file_transform, named}` - the workstation's two maps (`home_paths`), and a
    row per file the served book names (`Context.named`): the `name` the job writes, the `folder`
    and the `file` the maps are looked up by (`Context.split_path`), the `path` this box reads it
    at and the sha256 of what it holds (`Context.digest`), or, where it will not read, the OS's
    refusal as `unread`. `named` is empty where no book is served, and a damaged map refused by
    name (`desk_file`)."""
    with refusals():
        context = Context()
    answer = {'path_transform': context.path_map, 'file_transform': context.file_map, 'named': []}
    for key, name in (Context.named(_s.BOOK.read()[0]) if _s.BOOK is not None else {}).items():
        if name is None:
            continue
        folder, file = Context.split_path(name)
        row = {'key': key, 'name': name, 'folder': folder, 'file': file,
               'path': context.parse_path(name), 'digest': None, 'unread': None}
        # the one read answered as data rather than raised: saying it fails is this verb's job
        try:
            row['digest'] = context.digest(name)[1]
        except OSError as unread:
            row['unread'] = str(unread)
        answer['named'].append(row)
    return answer


@app.post('/paths', summary='Replace where this workstation reads the files a job names')
def file_paths_mapped(request: dict):
    """`{path_transform, file_transform, actor?}` - both of the workstation's maps replaced whole
    in the home's `paths.json`, which every context built after reads, and the served book opened
    anew, every cache of a book being a reading of the files it names. A job's own paths are never
    rewritten. Demands `mark` on a recording desk. Answers what `GET /paths` then answers."""
    _s.marking(request, 'paths')
    with refusals():
        maps = {key: request[key] for key in ('path_transform', 'file_transform')}
    _s.write_desk_file(PATHS_FILE, maps)
    if _s.BOOK is not None:
        _s.BOOK = Book(_s.BOOK.path)
    return file_paths()


@app.post('/book/transition', summary='Move the state a party put a subject in')
def book_transition(request: dict):
    """`{subject, status, actor, amount?, asset?, kind?, reference?, value_date?, agreement?,
    reason?}` - file the state a party moved `subject` to: a diary row's key, the address a trade
    books under, or an agreement.

    A settlement that moved money states its signed `amount` from the bank's side, received
    positive, its `asset`, its `kind` - `payment` or `premium` against a row's key, `fee` against
    a trade, `collateral` or `margin` against a declared agreement - the settlement system's
    `reference`, under which a correction restates it, and the `value_date` it settled on. A
    payment names the declared `agreement` it was paid under, refused by name where it names none
    and its key is due under more than one netting set. `held` against a declared agreement, with
    its `reason`, keeps the bank's payments under it out of the settlement file until `released`;
    a hold on undeclared paper and a release with no hold standing refuse by name. `confirmed`
    against a fill's key matches the trade, and `disputed`, with the `reason` its counterparty's
    confirmation differs, files the dispute a later `confirmed` clears, both under the act of
    confirming; a dispute stating no reason refuses by name, and a subject cut short names where
    the whole key is read. A state filed
    against a subject the diary no longer carries lands all the same. A seat holding the act's verb
    nowhere is refused first, in the act's words (`seated`); one the capabilities document does
    not scope for the act, in the record's. 404 where no home is configured.
    """
    document, _ = recording().read()
    seated(spine.package().capability.act_of('status_transition', request), request.get('actor'))
    value_date = request.get('value_date')
    if request.get('kind') == spine.package().verbs.PAYMENT and request.get('agreement') is None:
        under = sorted({row['netting_set'] for row in hub_diary(document)['rows']
                        if row['key'] == request.get('subject')} - {None})
        if len(under) > 1:
            raise HTTPException(422, 'this payment names no agreement and its row is due under '
                                     '{}: a payment is shared within the agreement it was paid '
                                     'under - name it, declaring the paper first where only a '
                                     'netting set names it'.format(', '.join(under)))
    filed = load(document).transition(
        request.get('subject'), request.get('status'), actor=request.get('actor'),
        book=book_name(document), amount=request.get('amount'), asset=request.get('asset'),
        kind=request.get('kind'), reference=request.get('reference'),
        agreement=request.get('agreement'), reason=request.get('reason'),
        effective_time=None if value_date is None else read_day(value_date) + MIDNIGHT)
    return recorded_at(filed, subject=request.get('subject'), status=request.get('status'), **{
        field: request[field] for field in MOVED if request.get(field) is not None})


#: What a settlement that moved money adds to a state, and the instant a value date stands for.
MOVED = ('amount', 'asset', 'kind', 'reference', 'value_date', 'agreement')
MIDNIGHT = 'T00:00:00.000000Z'


@app.post('/book/lifecycle', summary='File a print, an election or a ruling')
def book_lifecycle(request: dict):
    """`{event_type, body, actor, effective_time?}` - file one lifecycle fact: a `fixing_observed`
    print `{index, date, source, value}`, the `election` a holder made `{instrument, choice}`, or
    the `determination` an agent ruled `{subject, ruling}`. A knock, an expiry or an accrual
    follows from these and is refused by name, as is a price printed at zero or below; a seat the
    writer does not admit is answered in the record's words, one holding the fact's verb nowhere
    before anything is read (`seated`). 404 where no home is configured."""
    if request.get('event_type') in spine.package().verbs.LIFECYCLE_TYPES:
        seated(request['event_type'], request.get('actor'))
    document, _ = recording().read()
    filed = spine.apply_lifecycle(request.get('event_type'), request.get('body'),
                                  actor_name=request.get('actor'), book_name=book_name(document),
                                  effective_time=request.get('effective_time'), folds=folds())
    return recorded_at(filed, event_type=request.get('event_type'))


@app.get('/book/cash', summary='The money the record\'s settlements moved')
def book_cash(date: str = None, actor: str = None):
    """`{movements, balances, date}` - every movement of money a settlement filed, a restatement in
    place of the one it corrects, each under the agreement it moved under (`verbs.moved_under`),
    and what they sum to per kind, subject and asset (`CashView`).
    `date` (`YYYY-MM-DD`) reads those value dated on or before it, none all of them; `actor` is the
    seat reading, shown the money of the books it holds a grant at. 404 where no home is
    configured."""
    recorded()
    day, moved_under = None if date is None else read_day(date), spine.package().verbs.moved_under
    movements = [dict(row, agreement=moved_under(row))
                 for row in spine.visible(spine.cash(), spine.sight(actor), 'book')
                 if day is None or row['effective_time'][:10] <= day]
    balances = {}
    for row in movements:
        held = balances.setdefault((row['kind'], row['subject'], row['asset']), {
            'kind': row['kind'], 'subject': row['subject'], 'asset': row['asset'],
            'amount': 0.0, 'movements': 0})
        held['amount'] += row['amount']
        held['movements'] += 1
    return {'movements': movements, 'balances': [balances[key] for key in sorted(balances)],
            'date': day}


@app.post('/book/marks', summary='Mark the book at the close the desk designated for P&L')
def book_marks(request: dict):
    """`{actor}` - value ONE UNIT of every instrument the book holds, or traded since its last
    marks, on the close standing under the market the `tiers` policy designates for `pnl`, as a
    standing run whose job a later P&L replays the close from: `{result_id, status, market,
    close_lsn, instruments}`. The terms come off the book file, else the record's own copy.
    Refused by name where no market is designated for `pnl`, where the one designated stands on a
    declaration that is not a close or on a close of another day than the book's, where the book's
    day is behind the last one marked, and where the book holds nothing. 404 where no home is
    configured."""
    document, _ = recording().read()
    book = book_name(document)
    market, closes, marks = pnl_marks(document)
    close = next((row for row in closes if row['lsn'] == market['lsn']), None)
    closing = spine.demands()['official_close_declared']
    if close is None:
        raise HTTPException(422, 'the market designated for {} is {!r} and it stands on a '
                                 'declaration that is not a close, so nothing is marked: a book is '
                                 'marked at a close, which a seat holding {} declares on it before '
                                 'the book is marked again'.format(spine.PNL, market['name'],
                                                                   closing))
    day = spine.base_day(document)
    if marks and day < max(marks):
        raise HTTPException(422, 'the book was last marked for {} and stands at {} - marks run '
                                 'forward, a day already struck never moves, and a day behind the '
                                 'last one marked is not marked'.format(max(marks), day))
    if close['date'] != day:
        raise HTTPException(422, 'the close standing on {!r} is for {} and the book stands at {}, '
                                 'so nothing is marked: a day is marked on its own close, which a '
                                 'seat holding {} declares for {} before the book is marked '
                                 'again'.format(market['name'], close['date'], day, closing, day))
    # the marks close the business day where the book was READ, not where the run is attested:
    # a ticket booked while the run waits on the worker is the next day's
    head = spine.head()[0]
    wanted = owed_marks(book, marks, head)
    if not wanted:
        raise HTTPException(422, 'book {!r} holds nothing and traded nothing since its last marks, '
                                 'so there is nothing to mark'.format(book))
    job = PnL.marks_job(document, PnL.held_terms(document, wanted), head)
    # admitted over the book it marks: the job's own name is the marks', which no grant names
    answer = executed(dict(job, Patch=spine.stored(close['values_hash']), lane=spine.STANDING,
                           actor=request.get('actor')), book)
    return dict(answer, market=market['name'], close_lsn=close['lsn'], instruments=len(wanted))


@app.get('/book/marks', summary='The days the book is marked on - where a P&L can run between')
def book_marked_days():
    """`{market, days}` - every day the book was marked on the market the desk designated for
    `pnl`, oldest first, each with the position of its marks: the days `GET /book/pnl` runs
    between. Refused where no market is designated. 404 where no home is configured."""
    market, _, marks = pnl_marks(recording().read()[0])
    return {'market': market['name'],
            'days': [{'day': day, 'lsn': marks[day]['lsn']} for day in sorted(marks)]}


def book_marks_on(book, closes):
    """`{day: marks}` - the latest standing marks of `book` on each of `closes` (`PnL.marked`),
    each marks job's day kept on the served book."""
    return PnL.marked(book, closes, spine.attestations(), live_book().days)


def pnl_marks(document, designated=True):
    """`(market, closes, marks)` - the market the record designates for the P&L
    (`spine.designated_market`, refused where it designates none; with `designated` False only
    its `name`, None where none is), every close declared on it, and the marks of the book
    `document` names on them (`book_marks_on`, read only where a close stands): the closes walked
    once for a request."""
    market = (spine.designated_market(spine.PNL) if designated
              else {'name': spine.designation(spine.PNL)})
    return (market,) + marks_on(document, market['name'])


def marks_on(document, market):
    """`(closes, marks)` - every close declared on the market named `market` and the marks of the
    book `document` names on them (`book_marks_on`), read only where a close stands."""
    closes = spine.closes(market)
    return closes, book_marks_on(book_name(document), closes) if closes else {}


def marked_instruments(book, since, head=None):
    """Every instrument `book` holds at `head` - the record's own where none is named - or traded
    after LSN `since`: what its marks value."""
    return {row['instrument'] for row in spine.positions_of(book, head, folds())
            if row['quantity']} | {
        fill['instrument'] for fill in spine.fills(book, since, head)}


def owed_marks(book, marks, head=None):
    """What the marks of `book` value at a close, `marks` those it has on the designated market's
    closes (`pnl_marks`): every instrument it holds at `head` or traded since the last of them,
    nothing where it holds and traded nothing, so a close owes it no marks."""
    return marked_instruments(book, max((row['lsn'] for row in marks.values()), default=0), head)


def owes_marks(close, marks, book):
    """Whether `close` waits on the marks of `book`, `marks` those it has on its market's closes:
    none stand on the close's values, its day is not behind the last marked - marks run forward -
    and the book has something to mark (`owed_marks`, where the marks refuse it holds nothing):
    what the worklist, the status and the close check each say of a close."""
    return (close['date'] >= max(marks, default='') and close['values_hash'] != marks.get(
        close['date'], {}).get('values_hash') and bool(owed_marks(book, marks)))


#: How a read off the marks opens its refusal of a day none stand for: the day, the market and
#: the days marked. Each read adds what to do.
NO_MARKS = 'no marks stand for {} on {!r} - the days marked are {}; '

#: The P&L reads that value the book on the request thread, each admitted as a what-if is, by
#: what `/book/pnl` is asked: a read to now marks the book as it stands, and an explain values it
#: three times more.
PNL_RUNS = ('pnl_to_now', 'pnl_explain')


@app.get('/book/pnl', summary="The desk's P&L between two marked closes, or since the last")
def book_pnl(start: str = None, end: str = None, portfolio: str = None, agreement: str = None,
             client: str = None, explain: bool = False, actor: str = None):
    """`PnlView` - what the book made between the marks of two days, or since the last marks where
    `end` is not named, and since the book began, holding nothing, where `start` is not named and
    no marks stand before the end (`PnL.beginning`): per position `value_end - value_start +
    premiums + payments + fees`, its `existing` and `trading` split, `realised` at average cost,
    each settlement or fee in the window it was filed in, a settlement moving another amount than its payment under `breaks`, and a
    number nobody can know named under `unknown` and never read as zero, a total over one null.
    Each row names its client, where its tickets stood at the end (`spine.standing`) and the
    reference a restrike in the window moved it onto or from (`spine.amendments`).

    `portfolio` (a path under the book), `agreement` or `client` (an entity and every entity
    grouped under it) narrow it; `actor` is the seat reading, shown the positions under the nodes
    it holds a grant at. `explain` adds why the positions the window started with made what they
    made (`PnL.explain`): three valuations run here and recorded nowhere. A read to now or explained
    asks the seat a what-if's question first. Refused where a day asked for has no marks, where the
    window runs backwards, where its two ends report in different currencies and where `portfolio`
    is not under the book. 404 where no home is configured.
    """
    document, _ = recording().read()
    book = book_name(document)
    if end is None or explain:
        spine.admit(spine.CURIOSITY, actor, book)
    if portfolio is not None and not spine.under(portfolio, book):
        raise HTTPException(422, 'portfolio {!r} is not under book {!r} - a portfolio is a path '
                                 'whose top node is the book'.format(portfolio, book))
    market, closes, marks = pnl_marks(document)
    days = sorted(marks)
    end_day = None if end is None else read_day(end)
    start_day = read_day(start) if start is not None else max(
        (day for day in days if end_day is None or day < end_day), default=None)
    for day in [day for day in (start_day, end_day) if day is not None]:
        if day not in marks:
            raise HTTPException(422, (
                NO_MARKS + 'a seat holding {} marks the book at a close').format(
                day, market['name'], ', '.join(days) or 'none', spine.MARK))
    # with no marks before the end the window opens where the book began, holding nothing
    first = None if start_day is None else PnL.loaded(marks[start_day])
    last = (PnL.loaded(marks[end_day]) if end_day is not None
            else live_marks(document, book, first or {'lsn': 0}))
    first = first or PnL.beginning(last, document)
    if last['day'] < first['day'] or (end_day is not None and last['lsn'] <= first['lsn']):
        raise HTTPException(422, 'the P&L runs forward: the marks of {} do not come after those '
                                 'of {}'.format(last['day'], first['day']))
    currency, ending = (structures.reporting_currency(marks_of.get('document') or document)
                        for marks_of in (first, last))
    if ending != currency:
        restated = next((day for day in days if first['day'] < day <= last['day'] and ending == (
            structures.reporting_currency(spine.stored(marks[day]['job'])))), last['day'])
        raise HTTPException(422, 'the book reports in {} at the marks of {} and in {} from {}: a '
                                 'P&L is stated in one currency, so read it up to the last marks '
                                 'before {} and from {} on, each in its own currency'.format(
                                     currency, first['day'], ending, restated, restated, restated))
    scope = {'portfolio': portfolio or book, 'agreement': agreement,
             'clients': None if client is None else clients_under(client),
             'sight': spine.sight(actor)}
    answer, last_days = valued_between(first, last, document, marks, closes, scope)
    # a restrike in the window is the record's amendment, linking the terms it replaced to its own
    struck = [(row['instrument'], row['amended_to'])
              for row in spine.amendments(after=first['lsn'], until=last['lsn'])]
    terms = PnL.held_terms(document, {row['instrument'] for row in answer['rows']}.union(*struck))
    named, clients = (lambda address: terms[address].get('Reference')), client_names()
    stood = {(row['instrument'], row['agreement'], row['portfolio']): row['status']
             for row in spine.standing(lsn=last['lsn'])}
    for row in answer['rows']:
        key = (row['instrument'], row['agreement'], row['portfolio'])
        row.update(reference=named(key[0]), status=stood.get(key),
                   client=row['counterparty'] and clients(row['counterparty']),
                   restruck_to=next((named(new) for old, new in struck if old == key[0]), None),
                   restruck_from=next((named(old) for old, new in struck if new == key[0]), None))
    if explain:
        answer['explain'] = PnL.explain(answer['rows'], last_days, first['day'], last['day'],
                                        explaining(first, last, document))
    # a read to now says first what its end is
    return dict({'note': 'The end is {}.'.format(LIVE_END)} if last.get('live') else {},
                **answer, currency=currency,
                scope=dict(scope, clients=None if client is None else sorted(scope['clients'])),
                **{side: {field: marks_of[field] for field in (
                    ('lsn', 'beginning') if marks_of.get('beginning') else
                    ('day', 'lsn', 'values_hash', 'job', 'result', 'live')) if field in marks_of}
                   for side, marks_of in (('start', first), ('end', last))})


def valued_between(first, last, document, marks, closes, scope, through=False, close_mkt=None):
    """`(answer, last_days)` - `PnL.pnl` over `scope` between the marks `first` and `last` of the
    book `document` names, `marks` every one it has on `closes`: each close's spots, the business
    days its marks cut, what the record held and moved at each end, and every payment the window's
    positions meet (`window_payments`), with the last day of each instrument that has one. `through`
    holds a position whose last day is `last`'s through it rather than closing it there, as a
    netting set holds a deal until its cash moves. The base currency is the start's job's, off the
    files it read as they stood (`close_mkt` where the caller already loaded it), the book's at a
    beginning on a live end."""
    book = book_name(document)
    reporting = structures.reporting_currency(first['document'])
    base = structures.base_currency(close_mkt if close_mkt is not None else close_market(first)
                                    if first['job'] else market_of(document))
    for marks_of in (first, last) if first is not last else (first,):
        marks_of['rates'] = PnL.rates(marks_of.pop('values', None) or spine.stored(
            marks_of['values_hash']), reporting, base)
    days = sorted(marks)
    # a business day ends at its marks - an end-of-day cut, not the clock a fact was recorded by -
    # and the day being lived after the last
    cut = sorted((row['lsn'], day) for day, row in marks.items())
    if not cut or last['lsn'] > cut[-1][0]:
        cut.append((last['lsn'], last['day']))
    def between(after, until):
        return spine.fills(book, after, until)

    fills = between(first['lsn'], last['lsn'])
    struck = PnL.rates_on(closes, reporting, base)

    def rates(day, lsn):
        # the day being lived has no close struck on it: the book as it stands prices it, as it
        # prices what that day paid, and a day between it and the last marks has its own close
        live = (last.get('live') and day >= last['day'] and day > max(days, default='')
                and lsn >= last['lsn'])
        return last['rates'] if live else struck(day, lsn)

    ends = {first['lsn'], last['lsn']}
    costs = {lsn: spine.costs(lsn) for lsn in ends}
    # the money this book's settlements moved - another book's are its own
    cash = {lsn: [row for row in spine.cash(lsn) if row['book'] in (None, book)] for lsn in ends}
    filed = PnL.filed(cash[first['lsn']], cash[last['lsn']])
    payments, last_days = window_payments(
        first, last, fills, spine.amendments(after=first['lsn'], until=last['lsn']), document,
        marks, filed)
    # a fill's consideration is a row a settlement clears too, read where one was filed against it
    considered = spine.premiums(book, folds=folds()) if any(
        movement['kind'] == spine.PREMIUM for movement in filed) else []
    if through:
        last_days = {held: day for held, day in last_days.items() if day != last['day']}
    return PnL.pnl(first, last, {
        'costs_start': costs[first['lsn']], 'costs_end': costs[last['lsn']],
        'cash_start': cash[first['lsn']], 'cash_end': cash[last['lsn']], 'fills': fills,
        'diary': payments, 'premiums': considered, 'last_days': last_days,
        'positions_end': spine.positions(last['lsn']), 'cut': cut, 'fills_between': between,
        'rates': rates, 'days': PnL.recorded(cut, spine.costs, between, known=costs),
        'tolerances': spine.tolerances(last['lsn'])}, scope), last_days


def live_marks(document, book, since):
    """The marks of the book as it stands, on the market it carries now: one unit of every
    instrument it holds or traded since `since`, run here and recorded nowhere."""
    wanted = marked_instruments(book, since['lsn'])
    job = PnL.marks_job(document, PnL.held_terms(document, wanted))
    context = load(spine.compiled_job(job, strict=False, folds=folds()))
    _, out = utils.run_whole(context.run_job)
    return {'day': spine.base_day(document), 'lsn': spine.head()[0],
            'units': PnL.unit_marks(as_json(out['Results'])),
            'values': context.market_patch(), 'live': True}


def explaining(first, last, document):
    """`quantities -> (opened, closed, rolled, note)` - the runs `PnL.explain` asks for: the
    positions valued on the start's close with first-order sensitivities in its quotes, the same
    positions on the end's close for the levels their factors stand at there, and the start's
    close rolled onto the end's day at its own quotes (`rolled`). Each close's job reads the record
    where its marks stand - the start at its `lsn`, the end and the roll at the end's, the head a
    live end was read at."""
    def run(quantities):
        key = content_hash({'start': first['job'], 'end': last.get('job') or risk_etag(document),
                            'quantities': quantities, 'lsn': [first['lsn'], last['lsn']]})
        kept = live_book().explains.get(key)
        if kept is None:
            terms = PnL.held_terms(document, set(quantities))
            start, ending = first['document'], last.get('document') or document
            opening = held_job(start, terms, quantities)
            opened, note = sensed(opening, first['lsn'])
            closed, _ = sensed(held_job(ending, terms, quantities), last['lsn'])
            kept = live_book().explains.put(key, (opened, closed, rolled(
                opening, last['day'], last['lsn']), note))
        return kept

    return run


def held_job(market, terms, quantities):
    """A job holding `quantities` of the instruments `terms` on the market and day of the job
    `market` - each instrument's unit held at its quantity, as a position is."""
    job = PnL.marks_job(market, terms)
    return _s.around(job, *(spine.scaled(node, quantities[node['Instrument']['.Deal']['Reference']])
                         for node in job_children(job)))


def sensed(job, lsn):
    """`(valued, note)` - `job` compiled as the record stood at `lsn` and valued with first-order
    sensitivities, in the quotes its factors are built from where they refit (`quote_run`): its
    value, `{block, quote, value, level}` per quote, the factors those stand for, and `{factor,
    tenor?, value, level}` per factor."""
    run = spine.compiled_job(dict(job, Calc=dict(job['Calc'], Calculation=dict(
        job['Calc']['Calculation'], Greeks='First'))), lsn=lsn, strict=False, folds=folds())
    out, quotes, quoted, note = quote_run(run)
    gradient = out['Results'].get('Greeks_First')
    return {'value': sum(PnL.unit_marks(as_json(out['Results'])).values()), 'quotes': quotes,
            'quoted': quoted, 'greeks': [] if gradient is None else greek_rows(gradient)}, note


def rolled(job, day, lsn):
    """What `job` is worth rolled onto `day` at its own quotes, as `POST /book/date` rolls a book,
    compiled as the record stood at `lsn`; refused in the bootstrap's own words where that
    complains."""
    job = deepcopy(job)
    write, outcome = _s.curve_edit(job, {}, _s.read_stamp(day), stated=True)
    if not write:
        raise ValueError('the start would not roll onto {}: {}'.format(
            day, '; '.join(outcome['refused'])))
    _, out = utils.run_whole(load(spine.compiled_job(
        job, lsn=lsn, strict=False, folds=folds())).run_job)
    return sum(PnL.unit_marks(as_json(out['Results'])).values())


def consideration(document, price, currency):
    """`(currency, rate)` a fill files beside its `price`: the currency it is stated in, the book's
    reporting currency where it names none, and for another currency what one unit of it is worth
    in the book's, at this booking's own board - or the 422 naming a currency the book carries no
    spot for. None of either for no price."""
    reporting = structures.reporting_currency(document)
    if currency is None or currency == reporting:
        return None if price is None else reporting, None
    if price is None:
        raise spine.SpineRefused('this booking states price_currency {!r} and no price - the '
                                 'currency is what the price is stated in'.format(currency))
    try:
        return currency, structures.engine_spot(market_of(document), currency, reporting)
    except ValueError as missing:
        raise spine.SpineRefused('a price in {} is crossed into {} at the booking\'s own board, '
                                 'and {}'.format(currency, reporting, missing))


def window_payments(first, last, fills, amended, document, marks, movements):
    """`({address: [payment rows]}, {address: day})` - every payment the diary announces from the
    start on for the instruments held at the start, traded in the window or restruck into it by
    an `amended` row, per unit, as the record stood at the end, and the last day of each
    instrument that has one. What the start held is read off the start's own job, the rest off the
    job of the first marks after it was dealt, the end's where none came after; a structure held
    whole is one instrument, read in groups that leave each leg to one structure (`PnL.apart`). A
    settlement among `movements` against a payment the start's job no longer announces is matched
    in the diaries of the marks on or before its value date, latest first."""
    own = {node['Instrument']['.Deal']['Reference']: node
           for node in job_children(first['document'])}
    dealt = {}
    for address, lsn in [(fill['instrument'], fill['lsn']) for fill in fills] + [
            (row['amended_to'], row['lsn']) for row in amended]:
        dealt[address] = min(lsn, dealt.get(address, lsn))
    terms = PnL.held_terms(document, set(dealt) - set(own))
    jobs = {first['job']: first['document'],
            last.get('job'): last.get('document') or PnL.marks_job(document, {})}
    units = {first['job']: [own[address] for address in sorted(own)]}
    for address in sorted(terms):
        job = next((marks[day]['job'] for day in sorted(marks)
                    if marks[day]['lsn'] >= dealt[address]), last.get('job'))
        units.setdefault(job, []).append(PnL.unit_node(address, terms[address]))
    rows = []
    for job, nodes in units.items():
        marked = {'Calc': (jobs.get(job) or spine.stored(job))['Calc']}
        for group in PnL.apart(nodes):
            rows.extend(diary_rows(_s.around(marked, *group), last['lsn']))
    keys, earlier = {row['key'] for row in rows}, {}
    for movement in movements:
        if movement['kind'] != 'payment' or movement['subject'] in keys:
            continue
        for day in sorted((day for day in marks if day < first['day']
                           and day <= movement['effective_time'][:10]), reverse=True):
            if day not in earlier:
                earlier[day] = diary_rows(spine.stored(marks[day]['job']), last['lsn'])
            hits = [row for row in earlier[day] if row['key'] == movement['subject']]
            if hits:
                rows.extend(hits)
                keys.add(movement['subject'])
                break
    found, last_days = {}, {}
    for row in answered(rows, last['lsn']):
        if row['kind'] == Diary.PAYMENT and row['due_date']:
            found.setdefault(row['instrument'], []).append(row)
        elif row['kind'] == Diary.EXPIRY and row['due_date']:
            last_days[row['instrument']] = max(row['due_date'],
                                               last_days.get(row['instrument'], ''))
    return found, last_days


def diary_rows(job, lsn):
    """The diary of a marks job's units as the record stood at `lsn`, every row keyed as the book's
    own diary keys it and filed under the unit that holds it, a structure's leg under the
    structure."""
    units = [node['Instrument']['.Deal']['Reference'] for node in job_children(job)]
    context = load(spine.compiled_job(job, lsn=lsn, strict=False, folds=folds()))
    legs = PnL.held_legs(job_children(job), set(units))
    return [dict(row, instrument=legs.get(row['instrument'], row['instrument'])) for row in diary(
        context, dict(booked_instruments(job), **{
            str(position): address for position, address in enumerate(units)}))]


def clients_under(entity, declared=None):
    """`entity` and every entity declared under it, however deep - the client a view groups.
    `declared` is the record's `{entity: row}` where the caller holds it; where it does not, an
    entity the record does not declare is refused by name, a 422."""
    parents = {name: row.get('parent') for name, row in (
        spine.declared_entities('client', [entity]) if declared is None else declared).items()}
    found, grew = {entity}, True
    while grew:
        grew = False
        for child, parent in parents.items():
            if parent in found and child not in found:
                found.add(child)
                grew = True
    return found


@app.get('/book/collateral', summary='The collateral each agreement calls on a marked close')
def book_collateral(date: str = None, actor: str = None):
    """`CollateralView` - what the CSA of every agreement whose terms collateralise asks on the close
    marked for `date` (`YYYY-MM-DD`, the book's own day where none is named), less what is held
    under it, per agreement in its currency: the exposure its netting set's recursion reads at that
    close, the support required less the collateral held as of the day, and `call`, what the
    settlement moves, received positive, filed through `POST /book/transition` as `collateral`
    against the agreement. `actor` is the seat reading, shown the agreements a position it holds a
    grant at sits under, each whole. Refused where the day has no marks. 404 where no home is
    configured.
    """
    document, _ = recording().read()
    market, closes, marks = pnl_marks(document)
    day = read_day(date) if date is not None else spine.base_day(document)
    if day not in marks:
        raise HTTPException(422, (NO_MARKS + 'a call is read on a marked close, and a seat holding '
                                             '{} marks the book at one').format(
                                                 day, market['name'], ', '.join(sorted(marks))
                                                 or 'none', spine.MARK))
    return collateral_calls(document, marks, day, closes, spine.sight(actor))


def collateral_calls(document, marks, day, closes, sight, verb=None, positions=None):
    """`{date, marks, lsn, calls}` - the calls on the marks of `day`, `marks` every one the book of
    `document` has on `closes`, of the agreements a seat whose `sight` this is reads where it holds
    `verb` (`Collateral.seen` over `positions`, the ones standing where None): the exposure the P&L
    over that close alone, every position held through it (`valued_between`), the paper and the
    `cash` fold the record's at its head, a balance held as of the day. No P&L is read where the
    seat sees no call."""
    head, movements = spine.cash_standing(folds=folds())
    agreements = Collateral.seen(Collateral.collateralised(spine.agreements(head)),
                                 spine.standing(folds=folds()) if positions is None else positions,
                                 sight, verb)
    calls = []
    if agreements:
        close = PnL.loaded(marks[day])
        mkt = close_market(close)
        valued, _ = valued_between(close, close, document, marks, closes, {
            'portfolio': book_name(document), 'agreement': None, 'clients': None, 'sight': None},
            through=True, close_mkt=mkt)
        calls = Collateral.calls(close, valued, agreements, movements, day, market=mkt)
    return {'date': day, 'marks': marks[day]['lsn'], 'lsn': head, 'calls': calls}


#: How far from zero a threshold stands where no value of a set reaches it, so the side it guards
#: never moves collateral: how a one-way annex is written.
UNREACHED = 1e12


#: The terms an agreement's declaration fills, each by its path through the set to the key of the
#: declaration it is filled from, so its paper need not state them.
AGREEMENT_FILLED = {'Reference': 'agreement', 'Credit_Support_Amounts.Counterparty': 'entity'}


def agreement_terms(terms, agreement, entity):
    """`terms` judged as the netting set an agreement's positions compile into, each term
    `AGREEMENT_FILLED` names filled from the declaration - its `Reference` the `agreement` and its
    counterparty the `entity` it is with - or the 422 naming what is wrong with it.

    Judged by the engine that prices it: a block that is not a `NettingCollateralSet`, one carrying
    positions, one naming another counterparty, one its own declarations say something about, and
    one stating a balance or a holding are each refused by name. Nothing here reads a book, so a
    record with no book file declares its paper the same way.
    """
    if not isinstance(terms, dict) or terms.get('Object') != 'NettingCollateralSet':
        raise HTTPException(422, 'an agreement\'s terms are the netting set its positions are '
                                 'compiled into - post a NettingCollateralSet block under `terms`, '
                                 'not {!r}'.format(terms if not isinstance(terms, dict)
                                                   else terms.get('Object')))
    if terms.get('Children'):
        raise HTTPException(422, 'the terms of {!r} carry Children: a position under an agreement '
                                 'is a fill booked against it, never part of its paper'.format(
                                     agreement))
    support = terms.get('Credit_Support_Amounts') or {}
    if support.get('Counterparty') not in (None, '', entity):
        raise HTTPException(422, 'the terms of {!r} name counterparty {!r} and the agreement is '
                                 'with {!r}: the set\'s counterparty is the agreement\'s entity, so '
                                 'state that one or none'.format(
                                     agreement, support['Counterparty'], entity))
    stated = dict(terms, Credit_Support_Amounts=dict(support))
    for path, key in AGREEMENT_FILLED.items():
        *within, name = path.split('.')
        reduce(getitem, within, stated)[name] = {'agreement': agreement, 'entity': entity}[key]
    state = ['{} is {!r}'.format(field, stated[field]) for field in AGREEMENT_STATE
             if stated.get(field)]
    state += ['Collateral_Assets.{}[{}].{} is {!r}'.format(table, position, field, row[field])
              for table, rows in sorted(instruments.NettingCollateralSet.collateral(
                  stated.get('Collateral_Assets')).items())
              for position, row in enumerate(rows) for field in HOLDING_AMOUNTS
              if row.get(field) not in (None, '')]
    if state:
        raise HTTPException(422, 'the terms of {!r} state {}: a balance and a holding are '
                                 'settlement state, arriving through the settlement interface, '
                                 'never terms of the paper - state the eligible collateral with no '
                                 'amounts'.format(agreement, '; '.join(state)))
    said = validate_instrument(construct_instrument(decoded(stated), {}))
    if said:
        raise HTTPException(422, 'the terms of {!r} are not a netting set the engine can compile: '
                                 '{}'.format(agreement, '; '.join(said)))
    return stated


def agreement_moved(was, became):
    """`(changed, words)` for an agreement's terms `was` restated as `became` (`restrike`), each
    read as paper says it (`spine.paper`), the terms the service fills (`AGREEMENT_FILLED`) never a
    change; None and nothing where either is not held."""
    return restrike(was and paper(was), became and paper(became), passed=AGREEMENT_FILLED)


def declared_terms(lsns):
    """`{lsn: terms}` - the terms the agreement declaration at each of `lsns` filed, where this
    box's store holds them, read in one open of the record."""
    bodies = spine.bodies(sorted(set(lsns)))
    return spine.folded(lambda log: {lsn: spine.stored(body['terms'], log)
                                     for lsn, body in bodies.items()
                                     if log.store.has(body['terms'])}) if bodies else {}


@app.post('/book/entities', summary='Declare a legal entity the book trades with')
def book_entity_declared(request: dict):
    """`{entity, name, parent?, actor}` - declare a legal entity: its id as the deployment's legal
    system knows it, the name a reader is shown, and the parent it is grouped under, if any.

    The act is `document`, which the record enforces at the append in its own words; which seat
    holds it is the deployment's grant. A second declaration under one id restates the entity, and
    a name standing under another id is refused in the record's words, a 422: a name identifies
    one entity. 404 where no home is configured.
    """
    recorded()
    filed = spine.declare_entity(request.get('entity'), request.get('name'),
                                 parent=request.get('parent'), actor_name=request.get('actor'))
    return recorded_at(filed, entity=request.get('entity'))


@app.get('/book/entities', summary="The record's legal entities")
def book_entities():
    """`{entities}` - every legal entity the record declares, with the parent each is grouped
    under. 404 where no home is configured."""
    recorded()
    return {'entities': spine.entities()}


@app.post('/book/agreements', summary='Declare an agreement with a legal entity')
def book_agreement_declared(request: dict):
    """`AgreementDeclared` - `{agreement, entity, kind, terms, actor}` declares an agreement: its
    id, the entity it is with, the document's kind as its declarer labels it, and its TERMS - the
    netting set every position under it is compiled into, whose counterparty is the entity.

    The entity must already be declared, the terms are judged by the engine before anything
    appends (`agreement_terms`), and the act is `document`, enforced by the record. A second
    declaration under one id restates the agreement, and a read before it still answers the terms
    it answered; an id standing under another entity is refused in the record's words, a 422: an
    agreement's id belongs to one entity. The served file projects the restated terms from the
    record on the next read. `changed` is each term the declaration moved of the terms in force
    (`agreement_moved`), none on a first declaration. 404 where no home is configured.
    """
    recorded()
    agreement, entity = request.get('agreement'), request.get('entity')
    spine.declared_entities('entity', [entity])
    terms = agreement_terms(request.get('terms'), agreement, entity)
    standing = {row['agreement']: row['terms'] for row in spine.agreements()}.get(agreement)
    filed = spine.declare_agreement(agreement, entity, request.get('kind'), terms,
                                    actor_name=request.get('actor'))
    changed = agreement_moved(standing, spine.stored(filed['terms']))[0]
    return recorded_at(filed, agreement=agreement, terms=filed['terms'], changed=changed or [])


@app.get('/book/agreements', summary="The record's agreements, each with its terms")
def book_agreements():
    """`AgreementsView` - every agreement the record declares as its latest declaration states it,
    with what a run reads of its terms (`set_terms`, `terms_read`, kept under the poll's key), what
    its declaration moved of the one it restated (`agreement_moved`), and what terms never state
    (`agreement_terms`). 404 where no home is configured."""
    recorded()
    rows = spine.agreements()
    earlier = declared_terms(row['supersedes_lsn'] for row in rows if row['supersedes_lsn'])

    def walked(document, _):
        reads, refused = _s.terms_read(document, [row['terms'] for row in rows])
        return {row['agreement']: read['lacks'] for row, read in zip(rows, reads)}, refused

    lacks, refused = ({}, None) if _s.BOOK is None else polled(_s.BOOK, 'agreements', walked)
    return {'agreements': [dict(row, collateralized=_s.set_terms(row['terms'])[1],
                                moves=_s.collateral_moves(row['terms']),
                                balance_currency=spine.package().projections.CSA.balance_currency(
                                    row['terms']), lacks=lacks.get(row['agreement']),
                                changed=agreement_moved(earlier.get(row['supersedes_lsn']),
                                                        row['terms'])[0])
                           for row in rows],
            'settlement_state': {'fields': list(AGREEMENT_STATE),
                                 'collateral_columns': list(HOLDING_AMOUNTS)},
            'filled': AGREEMENT_FILLED, 'lacks_refused': refused}


@app.post('/book/agreements/moved', summary='What restating an agreement as these terms moves')
def book_agreement_moved(request: dict):
    """`TermsMoved` - `{agreement, terms}` asks what filing `terms` would move of the agreement in
    force (`agreement_moved`): the question a restatement's answer settles, asked before it, the
    terms the service fills never a change. Nothing is judged or filed. 404 where no home is
    configured."""
    recorded()
    held = {row['agreement']: row['terms'] for row in spine.agreements()}
    return {'changed': agreement_moved(held.get(request.get('agreement')),
                                       request.get('terms'))[0]}


def policy_declared(declare, request, section):
    """`{recorded, blob}` - `request`'s `section` declared as a policy by the seam's verb
    `declare`, under its `actor`. What the record or the verb's judge refuses is a 422 in the
    refusal's own words, with nothing filed."""
    try:
        filed = declare(request.get(section), actor_name=request.get('actor'))
    except ValueError as refused:
        raise HTTPException(422, str(refused))
    return recorded_at(filed, blob=filed['blob'])


def policy_read(name, section):
    """`{section, blob, lsn}` - the policy `name` in force (`spine.policy_in_force`): what its
    `section` declares, the address the document is stored under and the position of its
    declaration, each null where none is declared."""
    blob, document, lsn = spine.policy_in_force(name)
    return dict(document or {section: None}, blob=blob, lsn=lsn)


@app.post('/book/calculations', summary="Declare what the desk's official runs run at")
def book_calculations_declared(request: dict):
    """`{calculations, actor}` - declare the `calculation` policy: per calculation type the block
    of that type's own fields its official run runs at, `{"CreditMonteCarlo": {...}}`, the one
    type an official run reads a block for. Every credit run of the book compiled from the
    declaration on reads it over the book file's own block, a container it states replacing the
    file's whole. What a seat states is its own and not official: a named calculation's dials and
    a what-if's overrides go over it, and a job posted whole to `/execute` or `/prepare` states its
    own calculation and reads none.

    The record checks the document's shape and the engine judges each block against its own type's
    declarations before anything appends, so an undeclared field or a value its field does not
    admit is refused in the engine's words, a 422, with nothing filed. No market is read: a curve
    the book does not carry fails the run that reads it, by name. The act is `admin`, enforced by
    the record; the last declaration stands, and one stating no type states nothing. 404 where no
    home is configured.
    """
    recorded()
    return policy_declared(spine.declare_calculations, request,
                           spine.package().policy.CALCULATION_SECTION)


@app.get('/book/calculations', summary="What the desk's official runs run at, as declared")
def book_calculations():
    """`{calculations, blob, lsn}` - the `calculation` policy in force: the block each calculation
    type's official run runs at, the address the document is stored under and the position of its
    declaration, each null where none is declared. 404 where no home is configured."""
    recorded()
    policy = spine.package().policy
    return policy_read(policy.CALCULATION_POLICY, policy.CALCULATION_SECTION)


@app.post('/book/limits', summary='Declare the credit limit each legal entity is held to')
def book_limits_declared(request: dict):
    """`LimitsDeclared` - `{limits, actor}` declares the `limits` policy: per legal entity the
    credit limit its exposure is held against, `{"LEI-A": {"amount": 5000000, "currency": "USD"}}`,
    an amount above zero of the currency named. A limit on a parent is drawn on by every entity
    under it.

    The record checks the document's shape, and an entity it does not hold is refused by name, a
    422, with nothing filed: a limit on one is a rule nothing enforces. The act demands
    `document`, the seat that keeps the paper declaring a limit as it declares the entity, enforced
    by the record; the last declaration stands whole, and one naming no entity limits nobody.
    `changed` is each limit the document moved, set or withdrew by leaving it out of those in
    force (`limits_restated`). 404 where no home is configured.
    """
    recorded()
    section, was = spine.package().policy.LIMITS_SECTION, spine.limits()
    answer = policy_declared(spine.declare_limits, request, section)
    return dict(answer, changed=limits_restated(was, spine.stored(answer['blob'])[section])[0])


def limits_restated(was, became, clients=lambda entity: entity):
    """`(changed, words)` for the credit limits `was` restated whole as `became`, each `{legal
    entity: {amount, currency}}` (`moved_fields`, by entity): `[{field, was, became}]` for each
    limit moved, newly set (`was` None) or withdrawn by being left out (`became` None), and what
    the strip's sentence says after the act's words - each entity by its name (`clients`) with its
    limits where few, else how many entities the document limits."""
    changed = [{'field': entity, 'was': before, 'became': after}
               for entity, before, after in moved_fields(was, became, {})]
    if not 0 < len(changed) <= FEW_FIELDS:
        return changed, ' for {} {}'.format(len(became), 'entity' if len(became) == 1 else
                                            'entities')

    def limit(stated):
        amount = float(stated['amount'])
        return '{:,.{}f} {}'.format(amount, 0 if amount.is_integer() else 2, stated['currency'])

    def said(row):
        if row['became'] is None:
            return '{} withdrawn'.format(clients(row['field']))
        return '{} {}'.format(clients(row['field']), 'new at ' + limit(row['became'])
                              if row['was'] is None else '{} to {}'.format(
                                  limit(row['was']), limit(row['became'])))

    return changed, ': ' + '; '.join(map(said, changed))


@app.get('/book/limits', summary='The credit limit each legal entity is held to, as declared')
def book_limits():
    """`{limits, blob, lsn}` - the `limits` policy in force: the credit limit each legal entity's
    exposure is held against, the address the document is stored under and the position of its
    declaration, each null where none is declared. 404 where no home is configured."""
    recorded()
    policy = spine.package().policy
    return policy_read(policy.LIMITS_POLICY, policy.LIMITS_SECTION)


@app.get('/spine/frames', summary="The record's frames, verbatim - what a replica pulls")
def spine_frames(since: str = None, limit: int = REPLICA_PAGE):
    """`{head, frames}` - the frames after `since`, as the twelve fields they are on the platter.

    NOT THE STRIP. `/book/activity` serves six of a frame's twelve fields, and five of the six it
    drops are what the chain is MADE of, so a replica pulling the strip could never link a line.
    `body` is the base64 ciphertext the platter holds and nothing opens it, so this read answers on
    a crypto-shredded home exactly as it answers on the hub, and what a replica writes is what the
    hub wrote.

    `since` is the LAST LSN DELIVERED, the strip's own cursor: a follower asks with the head it
    stands at and is served what comes after it, so an empty page is a replica that is up to date.
    `head` is where this read saw the record, which is what says whether another page is owed.
    404 where no home is configured, and NO BOOK IS ASKED FOR.
    """
    recorded()
    start, wanted = read_lsn(since), max(limit, 0)

    def read(log):
        frames = list(islice(log.frames(start_lsn=(start or 0) + 1), wanted))
        return {'head': max(log.head()[0], frames[-1]['lsn'] if frames else 0), 'frames': frames}

    return spine.folded(read)


@app.post('/spine/append', summary='Append one fact on the hub, checking the head the caller stood at')
def spine_append(request: dict):
    """`{event_type, body, actor?, book?, effective_time?, blob_refs?, blobs?, expected_head?}` ->
    `{envelope, frame}` - the hub's single write endpoint for a following home.

    Checks `expected_head` under the hub's writer claim: if the hub's head has moved ahead,
    answers 409 `{status: 'behind', head, expected}` with nothing written so the follower catches
    up and retries on the newer state. Otherwise verifies each base64 blob against its digest,
    appends through `SpineLog.append` (enforcing vocabulary, capabilities, idempotency, and blob
    closure), and returns the envelope beside the verbatim sealed frame for `SpineLog.accept`.
    404 where no home is configured.
    """
    recorded()
    if not isinstance(request, dict) or 'event_type' not in request or 'body' not in request:
        raise HTTPException(422, 'an append names event_type and body')
    expected = request.get('expected_head')
    if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int)):
        raise HTTPException(422, 'expected_head is an integer LSN or null')
    raw_blobs = request.get('blobs') or {}
    if not isinstance(raw_blobs, dict):
        raise HTTPException(422, 'blobs is a map of digest -> base64 bytes')
    pending = []
    for digest, encoded in raw_blobs.items():
        try:
            data = base64.b64decode(encoded)
        except Exception:
            raise HTTPException(422, 'blob {} is not valid base64'.format(digest))
        if hashlib.sha256(data).hexdigest() != digest:
            raise HTTPException(422, 'blob {} bytes do not hash to its address'.format(digest))
        pending.append(data)
    try:
        return spine.hub_append(
            request['event_type'], request['body'], actor_name=request.get('actor'),
            book_name=request.get('book'), effective_time=request.get('effective_time'),
            blob_refs=request.get('blob_refs', ()), pending=pending, expected_head=expected)
    except spine.SpineRefused as refused:
        if refused.code == spine.BEHIND:
            return JSONResponse(status_code=409, content={
                'status': 'behind', 'head': refused.head, 'expected': refused.expected,
                'detail': str(refused)})
        raise HTTPException(403 if refused.code == spine.NOT_GRANTED else 422, str(refused))


@app.get('/spine/blobs/{digest}', summary='One blob by address - what an entitled replica pulls')
def spine_blob(digest: str, actor: str = None):
    """The bytes filed under `digest`, re-hashed on the way out.

    SELF-VERIFYING BY HASH, so the serving side needs no trust and a replica checks what it got
    whatever route it came by. Served to a seat the capabilities document admits to READ the class
    - firm for everything while classification is dormant - and refused by name to one it does not,
    an unsigned read included; a home declaring no document serves everyone, as every other
    enforcement here does. A blob this home does not hold is the record's own sentence as a 422.
    404 where no home is configured.
    """
    recorded()
    return Response(content=spine.blob(digest, actor), media_type='application/octet-stream')


async def doorbell_beats(heartbeat=DOORBELL_SECONDS):
    """The doorbell's own sequence: a comment as the stream opens, one `data:` frame per move of
    the record's head, and a comment every `heartbeat` seconds of quiet.

    ASYNC, and that is the whole of why a desk may open as many of these as it has tabs. A sync
    generator handed to `StreamingResponse` is driven through the thread pool, so an idle stream
    parks one of the forty tokens EVERY sync endpoint here shares and forty tabs stall the service.
    Awaiting costs a task and no thread; the writer's announce arrives on whatever thread wrote the
    frame and reaches this loop through `call_soon_threadsafe`.

    The opening comment is what REGISTERS the listener, since a generator's body does not run until
    its first value is asked for, so a reader that has seen one byte is a reader that will hear the
    next append; the `with` is what UNregisters it, on the close starlette performs when a client
    goes away, rather than whenever a collection happens to run. Only the position is carried, so
    nothing of a body reaches the wire.
    """
    loop = asyncio.get_running_loop()
    # the LATEST position, not a queue of them: a beat is a position and the newest covers every
    # one before it, so a reader that fell behind costs positions rather than memory
    rung, standing = asyncio.Event(), [None]

    def ring(home, lsn, event_hash):
        standing[0] = {'head': event_hash, 'lsn': lsn}
        loop.call_soon_threadsafe(rung.set)

    with spine.watching(ring):
        yield ': the record is beating\n\n'
        while True:
            try:
                await asyncio.wait_for(rung.wait(), heartbeat)
            except asyncio.TimeoutError:
                yield ': beat\n\n'
                continue
            # cleared BEFORE the position is read, so a move in between rings again rather than
            # being erased by the clear
            rung.clear()
            yield 'data: {}\n\n'.format(json.dumps(standing[0], sort_keys=True))


@app.get(DOORBELL, summary='A beat per head move - the record ringing, never delivering')
def spine_doorbell():
    """An event stream carrying `{lsn, head}` on every move of the record's head, and a comment on
    a fixed cadence so a proxy does not close an idle one.

    A NOTIFICATION AND NEVER A DELIVERY: the position is the whole payload, so nothing of a body
    reaches the wire and a reader learns only that there is something to pull. A beat dropped is
    covered by the next, a beat repeated is one empty pull, and a beat behind the head is a pull
    that answers nothing - which is why a replica's convergence rests on the pull and never on this
    stream arriving. THE TRIGGER IS THE WRITER'S OWN APPEND, announced where the bytes go durable,
    so nothing here polls the log, and an open stream costs a task rather than one of the worker
    threads every other verb on this service shares. 404 where no home is configured.
    """
    recorded()
    return StreamingResponse(doorbell_beats(), media_type='text/event-stream')


@app.get('/book/diary', summary='Every payment, fixing and expiry the book announces')
def book_diary(due_before: str = None, actor: str = None):
    """The book's own schedule as rows - `{as_of, etag, result_id, rows}`, `?due_before=YYYY-MM-DD`
    trimming it to what is due by a day.

    THE COMPILE'S SCHEDULE, not a second one: the deals are constructed and their schedules bound
    exactly as a valuation binds them, and then read. A row carries its deal's `reference` and
    `deal_path`, the leg it sits on, its due date, its currency, its notional, its amount where the
    compile determines one and `null` where it does not, and the derived key a settlement fact
    names it by, taken off the instrument booked at that path. Under a home each row also
    carries what the record answers (`answered`): `settled` where what was filed against its key
    settles it, a row part paid `due` with what is `settled` and what is `outstanding`, and the
    administrator whose print satisfied a fixing; and each fill whose consideration moves money
    under a ticket that stands is a `premium` row of its own (`announced`). `actor` is the seat
    reading, which sees the rows of the instruments held at the nodes it acts at (`sighted`), each
    the book's own compile at the instrument's net: presentation, not a per-node compile. The
    compile is the hub's own, run under `DV_SPINE_ACTOR` whoever reads it.
    """
    document, etag = live_book().read()
    answer = hub_diary(document, book_etag=etag)
    see = sighted(document, spine.sight(actor))
    rows = [row for row in announced(document, answer['rows']) if see(row['instrument'])]
    if due_before:
        day = read_day(due_before)
        rows = [row for row in rows if row['due_date'] and row['due_date'] <= day]
    return dict(answer, rows=rows)


#: How many rows a worklist list answers - the strip's cap: the newest, beside the count of all.
WORKLIST_ROWS = 200
#: The act that files the fact each kind of outstanding row waits on (`close_verdict`), whose verb
#: a seat holds to clear it; a deal nobody can read is amended into one somebody can.
CLEARED_BY = {Diary.FIXING: 'fixing_observed', Diary.EXPIRY: 'election',
              Diary.UNREADABLE: 'amendment'}
#: The worklist's lists, each once and in the order a screen reads them: the acts that clear a row
#: of it, the first the one whether a seat clears a row is judged on - a close's open item on its
#: kind's (`CLEARED_BY`) - the title a screen heads it with, and the noun and words a banner counts
#: its rows in.
WORKLIST = {
    'pending': (('approval', 'rejection'), 'Tickets to sign', 'ticket', 'to sign'),
    'payments': (('status_transition',), 'Payments due', 'payment', 'due unsettled'),
    'unconfirmed': (('confirmed',), 'Trades to confirm', 'fill', 'to confirm'),
    'disputed': (('confirmed',), 'Disputed confirmations', 'disputed confirmation', 'to resolve'),
    'calls': (('collateral',), 'Collateral calls', 'collateral call', 'due'),
    'unmarked': (('standing',), 'Closes to mark', 'close', 'to mark'),
    'outstanding': (tuple(CLEARED_BY.values()), 'What the close waits on', 'open item',
                    'the close waits on'),
    'rejected': (('fill',), 'Rejected trades standing', 'rejected trade', 'standing')}


@app.get('/book/worklist', summary='What waits on somebody - tickets, payments, confirmations, '
                                    'marks, rejected trades')
def book_worklist(actor: str = None):
    """`{date, counts, lists, pending, payments, unconfirmed, disputed, calls, unmarked,
    outstanding, rejected, seat}` - eight lists of what waits on somebody, each holding every row
    the seat asking is shown, each row `{kind, what, key, lsn, since, may}` with `key` what the
    fact that clears it is
    filed against - a payment's also its `amount` still owed (`spine.owed`), its `age` in days past
    due, `currency` and the `agreement` it is due under where it is one (`answered`), a call's its
    `amount`, `currency` and the kinds of money held under an agreement it is settled as
    (`settles_as`) - and `may` null where the row waits on THIS seat. `counts` is how many rows of
    each list wait on this seat, and each list the newest `WORKLIST_ROWS` of it, this seat's own
    kept before another's. Nothing here is filed: every list is read off what stands, so a row
    leaves the moment its fact lands. `lists` is how the eight are declared (`WORKLIST`), each with
    the acts that clear it and the words a screen heads and counts it in, which every screen reads.

    AN OPEN ITEM IS OWNED BY THE ACT THAT CLEARS IT. Each list is cut by what the seat READS - the
    trades it is shown (`spine.visible`), the instruments of them (`sighted`) and, for a close, the
    book - but the calls, which are cut to the agreements whose positions sit where the seat holds
    the verb their act demands (`collateral_calls`), since read for every reader each would cost
    it the close's P&L; and each row's `may` is
    the record's verdict on the list's first act where the record judges it (`spine.may`): an act
    on a trade where its ticket books (`filed_at`), a settlement, confirmation or call at the book,
    a run at the book (`asked`) - null where the seat may, else in the act's own words as
    `/book/seat` says it (`who_does`), every grant read once for every list. `pending` the tickets
    awaiting a second seat's approval - a fill's or a restrike's, one row each (`spine.standing`),
    a pending one's `may` its tier's four eyes (`tiers.refuses`) where its grant lets it sign, so a
    maker reads its own ticket waiting on a checker, never as its to sign; `payments` the payments
    and premiums due by the book's own day the record does not read settled, each row's `kind` its
    own (`close_verdict`'s `unsettled`, listed on every later day until what is outstanding has
    moved - a fee settles nothing), and a payment of the bank's a hold stands over its `held`
    (`answered`); `unconfirmed` the clips nothing was confirmed or disputed against since their
    own ticket (`spine.confirmation`), keyed as they were filled (`spine.fill_key`) - so a restrike
    makes a re-confirmation due, its row saying when the terms it moved were matched; `disputed`
    the clips whose counterparty disputes them, each row's `reason` and `what` saying why, which a
    confirmation clears; `calls` the collateral the marks of the book's day call for or post, keyed
    by agreement, the call the collateral read answers for that day, one nobody can work out listed
    with its `unknown`; `unmarked` the closes on the market designated for `pnl` on a DAY after the
    last one marked, and that day's standing close where it is not the one its marks were taken on
    - marks run forward, so no earlier day is owed - each where the book has something to mark, a
    book holding nothing owing none (`owes_marks`); `outstanding` what a close of the book's day
    waits on, the rows its check names (`close_verdict`) - a fixing no declared source printed, a
    choice nobody elected, a deal nobody can read - each judged on the act its kind names
    (`CLEARED_BY`), an act on a trade where the trade is held; and `rejected` the tickets rejected
    that still stand in a position netting to something, one holding no quantity of it deciding
    nothing (`spine.decides`) - the trade happened, and closing it is somebody's act. `seat` is the
    seat
    they are read for, and null where no seat signs the read, on a box checking no token, which
    lists them all, every row `may` null as on a box no capabilities policy governs. 404 where no
    home is configured.

    A ticket's row - `pending`, `unconfirmed`, `disputed`, `rejected` - names its trade: the
    `reference` and `deal_path` the file holds it at, the `client`, the `agreement` and its
    `booker`; a pending one also its `tier`, `fell_past` and `size`, as its position's ticket reads
    them, the `price` and `currency` it was booked at and `waits_on`, the tier's own sentence for
    what it wants.
    """
    document, _ = recording().read()
    book, seat, sight = book_name(document), spine.reader(actor), spine.sight(actor)
    capability = spine.package().capability
    day = spine.base_day(document)
    rows = [row for row in spine.standing(folds=folds()) if row['book'] == book]
    names = named_trades(document, {row['instrument'] for row in rows if row['tickets']})
    clients = client_names()
    market, closes, marks = pnl_marks(document, designated=False)
    see = sighted(document, sight, rows=rows)
    carrying = {}
    for position in rows:
        for entry in position['tickets']:
            carrying.setdefault(entry['ticket'], []).append(position)
    # ONE read of the seat's grants for every list: each act clearing one, a run as the queue
    # admits it, at the book and every node holding a position or above one
    demands = spine.demands()
    asks = {name: ask for name, ask in asked().items()
            if name in {act for acts, *_ in WORKLIST.values() for act in acts}}
    said = {} if sight is None else who_does(spine.may(actor, above(
        {book} | {position['portfolio'] or book for position in rows}), asks), dict(
            demands, **{name: ask[0] for name, ask in asks.items()}))

    def may(name, where=None, kind=None):
        # whether the seat may perform the act clearing a row of list `name` - a close's open item
        # its kind's - where the record judges it: an act on a trade where the trade sits (`where`),
        # a settlement at the book, the firm's own facts at the firm (`capability.scope_of`)
        act = CLEARED_BY[kind] if name == 'outstanding' else WORKLIST[name][0][0]
        return said.get(act, {}).get(capability.scope_of(
            capability.NARROWS.get(act, act), {'portfolio': where}, book) or book)

    def row(kind, what, key, lsn, when, name, where=None):
        # a row of list `name`, saying whether it waits on this seat
        return {'kind': kind, 'what': what, 'key': key, 'lsn': lsn, 'since': when,
                'may': may(name, where, kind)}

    def traded(position, entry):
        # a restruck clip keeps the instrument it was filled on, which is not its position's
        return '{}{}'.format(
            '' if entry['instrument'] == position['instrument'] else 'the restrike of ',
            trade_label(names, clients, position['instrument'], position['counterparty']))

    def ticket(position, entry):
        return entry['ticket']

    def confirming(position, entry):
        return spine.fill_key(entry['instrument'], entry['execution_reference'])

    def stands(status):
        return lambda position, entry, key: entry['confirmation']['status'] == status

    def executed(position, entry):
        return '{} of {}'.format(entry['execution_reference'], traded(position, entry))

    filled = {confirming(position, entry): entry['confirmation']
              for position in rows for entry in position['tickets']}

    def confirmations(status, what):
        # a dispute says why, and a fill a restrike moved when it was matched before
        found = []
        for clip in ticketed(status, what, confirming, stands(status), executed):
            read = filled[clip['key']]
            said = read['reason'] or read['overtaken'] and (
                'it was matched at LSN {} and restruck since at LSN {}'.format(
                    read['overtaken'], clip['lsn']))
            found.append(dict(clip, what='{}: {}'.format(clip['what'], said),
                              reason=read['reason']) if said else clip)
        return found

    def ticketed(kind, what, key, waiting, name=traded):
        # one row per key of list `kind`, of every trade the seat is shown: a restrike books every
        # clip it moves under one ticket, whose verdict and close-out are judged where it books
        found = {}
        for position in spine.visible(rows, sight):
            for entry in position['tickets']:
                at = key(position, entry)
                if waiting(position, entry, at):
                    found[at] = dict(
                        row(kind, '{} {}'.format(name(position, entry), what), at, entry['lsn'],
                            entry['at'], kind, _s.filed_at(carrying[entry['ticket']])),
                        client=clients(position['counterparty']),
                        agreement=position['agreement'], booker=entry['actor'],
                        **names.get(position['instrument'], {'reference': None, 'deal_path': None}))
        return list(found.values())

    def waiting(found):
        # what a pending trade was booked at, off its own fact, beside its ticket's tier and wait,
        # and what holds this seat from signing it: its grant where it books, then four eyes
        if not found:
            return found
        booked = spine.bodies([row['lsn'] for row in found])
        entries = {entry['lsn']: entry for position in rows for entry in position['tickets']}
        # a restrike's terms as written before and after it, where this box's store holds them
        moved = {address for row in found if entries[row['lsn']]['does'] == spine.DOES[4]
                 for address in (entries[row['lsn']]['instrument'],
                                 carrying[row['key']][0]['instrument'])}
        terms = spine.folded(lambda log: {address: spine.stored(address, log) for address in moved
                                          if log.store.has(address)}) if moved else {}

        def does(entry, positions):
            # what the ticket does, off its own fact: what it leaves held, or the terms it moves
            word, held = entry['does'], sum(position['quantity'] for position in positions)
            if word == spine.DOES[4]:
                changed = restrike(terms.get(entry['instrument']),
                                   terms.get(positions[0]['instrument']))[0]
                return {'does': 'restrikes the trade', 'changed': changed}
            return {'does': 'books a new trade' if word == spine.DOES[0] else '{} the trade, {} '
                    'then held'.format(word, '{:g}'.format(held) if held else 'nothing')}

        def pays(fill, client):
            # who pays whom the fill's consideration and on which day, from the bank's side as its
            # premium is booked (`verbs.who_pays`); a restrike's amendment moves none
            moves = -float(fill.get('quantity') or 0.0) * float(fill.get('price') or 0.0)
            return moves and '{} on {}'.format(
                spine.package().verbs.who_pays(moves, fill.get('currency'), client),
                fill.get('value_date') or 'a day the fill does not state') or None

        return [dict(row, **does(entries[row['lsn']], carrying[row['key']]),
                     pays=pays(booked[row['lsn']], row['client']),
                     price=booked[row['lsn']].get('price'),
                     currency=booked[row['lsn']].get('currency'),
                     tier=entries[row['lsn']]['tier'], fell_past=entries[row['lsn']]['fell_past'],
                     size=entries[row['lsn']]['size'], waits_on=entries[row['lsn']]['waits_on'],
                     may=row['may'] or spine.package().tiers.refuses(
                         spine.pending_tier(entries[row['lsn']]), row['booker'], seat))
                for row in found]

    # the calls alone stay cut by the verb that clears them: read for every seat that reads an
    # agreement's positions, they cost every reader the close's P&L
    posts = demands[WORKLIST['calls'][0][0]]
    due = [] if day not in marks or sight is not None and sight[posts] == [] else (
        collateral_calls(document, marks, day, closes, sight, posts, rows)['calls'])

    def called(call):
        # a call nobody can work out is listed with what is not known, never dropped
        return dict(row('call', '{}: the bank {} {}'.format(call['agreement'], call['moves'],
                                                  spine.package().verbs.money(
                                                      abs(call['call']), call['currency']))
            if call['direction'] else '{}: the call is not known - {}'.format(
                call['agreement'], '; '.join(entry['what'] for entry in call['unknown'])),
            call['agreement'], marks[day]['lsn'], day, 'calls'), amount=call['call'],
            currency=call['currency'], unknown=call['unknown'],
            settles_as=list(spine.package().verbs.HELD))

    def still_stands(position, entry, at):
        return entry['status'] == 'rejected' and spine.decides(entry) and position['quantity']

    # the book's day as its close check reads it: what it leaves unsettled, and what it waits on
    verdict = close_verdict(announced(document), day)
    legs = PnL.held_legs(job_children(document), {position['instrument'] for position in rows}) \
        if verdict['outstanding'] else {}

    def held_at(instrument):
        # where an act on a trade is judged: the deepest node holding it, a leg's its structure's
        holding = [position for position in rows if position['quantity']
                   and position['instrument'] == legs.get(instrument, instrument)]
        return _s.filed_at(holding) if holding else None

    lists = {
        'pending': waiting(ticketed('pending', 'awaits a second seat\'s approval', ticket,
                                    lambda position, entry, at: entry['status'] == 'pending')),
        'payments': [dict(row(entry['kind'], waiting_on(entry), entry['key'], None,
                              entry['due_date'], 'payments'), amount=entry['outstanding'],
                          age=entry['age'], currency=entry['currency'],
                          agreement=entry['agreement'],
                          **({'held': entry['held']} if entry.get('held') else {}))
                     for entry in verdict['unsettled'] if see(entry['instrument'])],
        'unconfirmed': confirmations('unconfirmed', 'is not confirmed'),
        'disputed': confirmations('disputed', 'is disputed'),
        'calls': [called(call) for call in due if call['direction'] or call['unknown']],
        'unmarked': [row('unmarked', 'the close of {} on {} is not marked'.format(
            close['date'], market['name']), close['date'], close['lsn'], close['date'], 'unmarked')
            for close in {close['date']: close for close in closes}.values()
            if spine.reaches(sight, book) and owes_marks(close, marks, book)],
        'outstanding': [dict(row(entry['kind'], waiting_on(entry), entry['key'], None,
                                 entry['due_date'], 'outstanding', held_at(entry['instrument'])),
                             reference=entry['reference'], deal_path=entry['deal_path'])
                        for entry in verdict['outstanding'] if see(entry['instrument'])],
        'rejected': ticketed('rejected', 'was rejected and still stands', ticket, still_stands)}

    def newest(found):
        # the newest rows of a list, in the order they came to wait, this seat's own kept first
        kept = sorted(found, key=lambda row: (
            row['may'] is None, row['since'] or '', row['lsn'] or 0))[-WORKLIST_ROWS:]
        return sorted(kept, key=lambda row: (row['since'] or '', row['lsn'] or 0))

    return dict(
        {name: newest(found) for name, found in lists.items()}, date=day, as_of=as_of(),
        counts={name: sum(row['may'] is None for row in found) for name, found in lists.items()},
        seat=seat, lists=[{'name': name, 'acts': list(acts), 'title': title, 'noun': noun,
                           'words': words}
                          for name, (acts, title, noun, words) in WORKLIST.items()])


#: The runs the queue admits that a seat's `may` answers for, by the lane `spine.admit` judges each
#: in: a what-if on the book - its risk, a calculation, a quote, a credit charge - the marks job,
#: and each P&L read that is a run (`PNL_RUNS`).
RUNS = dict({'run': spine.CURIOSITY, 'standing': spine.STANDING},
            **dict.fromkeys(PNL_RUNS, spine.CURIOSITY))
#: What each run of `RUNS` is called, in a few words, and what it does, in one sentence.
RUN_MEANING = {
    'run': ('run a valuation', 'Puts a what-if on the queue - a price, a calculation, a quote or a '
            'credit charge over the book - which files nothing'),
    'standing': ('run an official calculation', 'Runs a calculation whose numbers the record '
                 'attests, such as the marks of a close'),
    'pnl_to_now': ('read the P&L to now', 'Reads the P&L from the last marks to the book as it '
                   'stands, valuing the book now'),
    'pnl_explain': ('explain the P&L', 'Reads why the positions a window started with made what '
                    'they made, valuing the book again on both of its closes')}
#: The settlement file's strike, as a seat's `may` asks it and its verb refuses it (`EXPORT`):
#: what it is called and does, and what is not done where the seat holds no `settle` over the book.
EXPORT, EXPORT_REFUSED = 'settlement_export', 'no settlement file is struck'
EXPORT_MEANING = {EXPORT: ('strike the settlement file', "Strikes a day's settlement file, the "
                           'payments and premiums it instructs on the market the desk designates, '
                           'which files nothing')}


def acts():
    """`{act: {label, description}}` - every act a seat's `may` is keyed by, the record's own
    beside the runs, the market's writes and the settlement file's strike, each in the few words a
    screen names it by and its one sentence: the `Act` section `/schema` serves on a desk keeping a
    record."""
    return {act: {'label': label, 'description': said} for act, (label, said) in dict(
        spine.package().capability.ACT_MEANING, **RUN_MEANING, **_s.MARKET_MEANING,
        **EXPORT_MEANING).items()}


#: Why the seat asking may not perform an act at a node, in the act's own few words (`acts`): the
#: verb a seat that does holds there, the firm's own facts judged at the firm.
WHO_DOES = 'this seat does not {}: a seat holding {} over {} does'


def at_firm(act):
    """Whether the record judges `act` at the firm whatever node performs it
    (`capability.FIRM_TYPES`), a narrower act by the type it narrows."""
    capability = spine.package().capability
    return capability.NARROWS.get(act, act) in capability.FIRM_TYPES


def who_does(verdicts, verbs):
    """`spine.may`'s act -> node -> verdict as the seat asking reads it: null where it may, else
    that it does not do the act and the verb `verbs` has a seat that does hold (`WHO_DOES`), over
    the node, or the firm for `*` and for an act judged there (`at_firm`) - the record's own
    denial, which names the act's key and its remedy, left to the act."""
    labels = acts()
    return {act: {node: refused and WHO_DOES.format(
        labels[act]['label'], verbs[act], 'the firm' if node == '*' or at_firm(act) else node)
        for node, refused in at.items()} for act, at in verdicts.items()}


def asked():
    """name -> `(verb, refused, anywhere, at)` - what a seat's `may` asks beyond the acts the record
    files (`spine.may`): each run of `RUNS` at every node, each write of `MARKET_WRITES` where it
    is judged (`written`) and the settlement file's strike at the book served (`EXPORT`)."""
    runs = {name: spine.admission(lane) for name, lane in RUNS.items()}
    return dict({name: (verb, refused, anywhere, None)
                 for name, (verb, _, refused, anywhere) in runs.items()},
                **{name: _s.written(name) for name in _s.MARKET_WRITES},
                **{EXPORT: (spine.SETTLE, EXPORT_REFUSED, False, [_s.book_served()])})


def above(nodes):
    """`nodes` and every node above each, in order: where a seat's `may` is read."""
    return sorted({node.rsplit('/', depth)[0] for node in nodes
                   for depth in range(node.count('/') + 1)})


def seated(act, actor):
    """Refuse the seat `actor` names where it holds the verb `act` demands at no node at all
    (`spine.nowhere`), before anything the request names is read: in the act's own words
    (`WHO_DOES`) at the book served - the firm for the firm's own acts - its denial landed there."""
    nowhere = spine.nowhere(act, actor)
    if nowhere is not None:
        subject, verb = nowhere
        book = None if at_firm(act) else _s.book_served()
        spine.deny(subject, verb, book, spine.package().capability.NARROWS.get(act, act),
                   WHO_DOES.format(acts()[act]['label'], verb, book or 'the firm'))


@app.get('/book/seat', summary='What the seat asking may do, and at which nodes')
def book_seat(actor: str = None):
    """`SeatView` - the seat this request's acts are filed under, the nodes it holds each verb at
    (`spine.sight`), `*` over the firm and for every verb while no capabilities document is in
    force, which `capabilities` says (`capability.UNGOVERNED`, as a mint reports it), the map in
    force (`spine.demands`), the acts judged at the firm whatever node
    performs them (`capability.FIRM_TYPES`, a narrower act by the type it narrows), what it is
    shown (`spine.reaches`), and `may`: act -> node -> null where the seat may perform it there
    (`spine.may`), else why not in the act's own words (`who_does`), for every act the map has a
    seat's verb do and every run in `RUNS` at the book, each node declared or holding a position
    and each node above one, every write of `MARKET_WRITES` where it is judged (`written`) and the
    settlement file's strike (`EXPORT`) at the book served, the firm keyed `*` - kept on the served
    book under the poll's key. `ungranted`, to a seat holding over the firm the verb declaring a
    policy demands, names each act clearing a list of the worklist (`WORKLIST`) that no grant of
    the capabilities document in force reaches where the record judges it (`capability.scope_of`)
    - an act on a trade at the grant's own node, a settlement, confirmation, call or official run
    at the book, the firm's own facts at the firm - what nobody can clear - and is
    empty to every other seat and while none is in force. A request naming no seat
    is refused as each of its acts would be. 404 where no home is configured.
    """
    recorded()
    seat = spine.actor(actor)
    sight = spine.sight(seat)
    demands = spine.demands()

    def may(document, _):
        held = ({spine.book_name(document)} | {row['path'] for row in spine.portfolios()}
                | {row['portfolio'] for row in spine.positions()}) - {None}
        asks = asked()
        return who_does(spine.may(seat, above(held), asks),
                        dict(demands, **{name: ask[0] for name, ask in asks.items()}))

    capability = spine.package().capability
    # a verb nothing narrows - held over the firm, or no document in force - is held at `*`
    verbs = {verb: [capability.ANY_BOOK] if sight is None or sight[verb] is None else sight[verb]
             for verb in spine.package().vocabulary.VERBS}
    # the acts clearing the worklist's lists that no grant reaches where the record judges them,
    # told to the seat that declares who holds what: what nobody clears, before anything waits
    document = None if sight is None else spine.folded(lambda log: log.capabilities()[0])
    grants = [] if document is None or document is capability.UNREADABLE else document['grants']
    demanded = dict(demands, **{name: ask[0] for name, ask in asked().items()})

    def reached(act):
        # an act on a trade is judged at the grant's own node, any other at the book or the firm
        kind = capability.NARROWS.get(act, act)
        return any(grant['verb'] == demanded[act] and (
            kind in capability.PORTFOLIO_TYPES or capability.evaluate(
                document, None, grant['subject'], grant['verb'],
                capability.scope_of(kind, None, _s.book_served()))) for grant in grants)

    declares = sight is not None and sight[demands['policy_declared']] is None
    return {'seat': seat, 'verbs': verbs,
            'ungranted': sorted({act for acts, *_ in WORKLIST.values() for act in acts
                                 if not reached(act)}) if declares else [],
            'capabilities': capability.UNGOVERNED if sight is None else None,
            'demands': demands,
            'firm': sorted(act for act in demands if at_firm(act)),
            'may': may({}, None) if _s.BOOK is None else polled(_s.BOOK, ('seat', seat), may),
            'sees': None if spine.reaches(sight, _s.book_served())
            else sorted({at for nodes in sight.values() for at in nodes})}


@app.get('/book/portfolios', summary="The book's declared tree - where a position may sit")
def book_portfolios():
    """`{portfolios}` - every node of the desk's tree the record declares, with the seat that
    declared it and where: what a portfolio view is seeded with, a node standing whether or not
    anything is booked under it. 404 where no home is configured."""
    recorded()
    return {'portfolios': spine.portfolios()}


@app.post('/book/portfolios', summary="Declare a node of the book's tree")
def book_portfolio_declared(request: dict):
    """`{path, actor}` - declare a node of the desk's tree, judged at its parent: `admin` there,
    or over `*` for a book itself, the record refusing in its own words with the denial landed.
    Once any node of a book stands, a booking sits in the book itself or a node declared under it.
    404 where no home is configured."""
    recorded()
    filed = spine.declare_portfolio(request.get('path'), actor_name=request.get('actor'))
    return recorded_at(filed, path=request.get('path'))


def close_verdict(rows, day, gap=None):
    """`CloseVerdict` over the already-compiled diary `rows`, so the check and the declaration judge
    one document: a close on `day` is legal where nothing that determines a value is `outstanding`
    - a fixing no declared source printed, an expiry vesting a choice nobody elected, and on every
    day an `unreadable` row - and no day stands `uncarried`, `gap` the book's (`uncarried`), which a
    close would carry on from and never bring back; `unsettled` is every payment or premium due by
    `day` the record does not read settled (`answered`), with what is `outstanding` (`spine.owed`)
    and its `age` in days to `day`."""
    due = [row for row in rows if row['due_date'] and row['due_date'] <= day]
    # a deal nobody could read is outstanding on EVERY day: it has no date, and a close declared
    # over a book the engine could not read is a clean bill nobody earned
    outstanding = [row for row in rows if row['kind'] == Diary.UNREADABLE] + [row for row in due if
                   (row['kind'] == Diary.FIXING and row['source'] is None) or
                   (row['kind'] == Diary.EXPIRY and row['needs'] is not None)]
    unsettled = [dict(row, outstanding=spine.owed(row), age=(
        pd.Timestamp(day) - pd.Timestamp(row['due_date'])).days) for row in due
        if row['kind'] in SETTLES and row['state'] != SETTLED]
    return {'date': day, 'legal': not outstanding and gap is None, 'due': len(due),
            'outstanding': outstanding, 'unsettled': unsettled, 'uncarried': gap}


def carrying(unsettled):
    """What a carry files of the rows a verdict names `unsettled` (`close_verdict`), the close's
    and a move of the book's day alike (`spine.carried`): each as the diary announced it, due, the
    record's answers left to be answered again (`ANSWERED`)."""
    return [dict({field: value for field, value in row.items() if field not in ANSWERED},
                 state=Diary.DUE) for row in unsettled if row['key']]


def waiting_on(row):
    """What the diary `row` waits on, as a desk reads it - the trade, its leg and its day, and the
    fact nobody filed: the close's refusal (`close_verdict`) and the worklist alike."""
    if row['kind'] == Diary.UNREADABLE:
        return '{} - unreadable, so outstanding on every day'.format(row['reason'])
    trade = "{}'s {} {} on {}".format(row['reference'], row['kind'], row['leg'], row['due_date'])
    if row['kind'] == Diary.FIXING:
        return '{} of {} has no print from a declared source'.format(trade, row['index'])
    if row['kind'] == Diary.EXPIRY:
        return '{} vests a choice nobody has elected'.format(trade)
    verbs, currency, amount = spine.package().verbs, row['currency'], row['amount']
    if amount is None:
        return '{} moves an undetermined amount of {} and no settlement is filed against it'.format(
            trade, currency)
    owed, way = '{}: {}'.format(trade, verbs.who_pays(amount, currency)), -1 if amount < 0 else 1
    if row.get('settled') is None:
        return owed + ' and no settlement is filed against it'
    return '{}, {} of it settled and {} outstanding'.format(owed, *(
        verbs.money(way * row[key], currency) for key in ('settled', 'outstanding')))


@app.get('/book/close/check', summary='Whether a close on this date is legal, and what it waits on')
def book_close_check(date: str):
    """`?date=YYYY-MM-DD` - `CloseVerdict`, the catch-up rule as a read: whether a close on the day
    is legal over the book's own diary (`close_verdict`), and the money due by it and not settled;
    and the close standing for the day on the `market` a close is declared on (`official_market`,
    as the declaration reads it), whether it is marked and whether it `owes_marks`. Nothing is
    declared here. 404 where no home is configured."""
    day = read_day(date)
    document, etag = recording().read()
    market = official_market()
    closes, marks = marks_on(document, market)
    close = {row['date']: row for row in closes}.get(day)
    return dict(close_verdict(announced(document, book_etag=etag), day, uncarried(document)),
                market=market, close=close and close['lsn'], marked=day in marks,
                owes=close is not None and owes_marks(close, marks, book_name(document)))


@app.post('/book/close', summary='Declare the official close - behind the check\'s own verdict')
def book_close(request: dict):
    """`{market?, date?, actor}` - declare the official close over the live book's values vector,
    carrying the rows it leaves `unsettled`: `{recorded, market, date, values_hash,
    supersedes_lsn}`, the last the close of its day it stands over. `market` defaults to the one
    the record designates for the P&L (`official_market`), `date` to the book's own day, parsed
    as the check parses it. A day the check calls illegal is refused, with nothing appended, in the
    sentence naming the days the record never carried where any stand (`uncarried`), else naming
    what each row waits on and the verb that files it; a seat holding the declaration's verb
    nowhere before anything is read (`seated`). 404 where no home is configured."""
    seated('official_close_declared', request.get('actor'))
    document, etag = recording().read()
    # the verb the declaration itself demands under the map in force, asked before the diary
    spine.entitled(spine.demands()['official_close_declared'], request.get('actor'), None,
                   'official_close_declared', 'no close is declared')
    # both defaults are CONVENTIONS, so only an omitted key takes one: a date or a market that
    # names nothing is a value to refuse, and an empty day is one a string compare calls legal
    market = official_market() if request.get('market') is None else request['market']
    day = spine.base_day(document) if request.get('date') is None else read_day(request['date'])
    verdict = close_verdict(announced(document, book_etag=etag), day, uncarried(document))
    if verdict['uncarried']:
        raise HTTPException(422, 'a close on {} is not legal and nothing is declared: {}'.format(
            day, verdict['uncarried']))
    if not verdict['legal']:
        outstanding, demands = verdict['outstanding'], spine.demands()
        raise HTTPException(422, 'a close on {} is not legal and nothing is declared: {}{}. A seat '
                                 'holding {} files what they wait on, and the close is declared '
                                 'again'.format(day, '; '.join(map(waiting_on, outstanding[:8])), (
                                     '; and {} more'.format(len(outstanding) - 8)
                                     if len(outstanding) > 8 else ''), ' or '.join(sorted({
                                         demands[CLEARED_BY[row['kind']]]
                                         for row in outstanding}))))
    declared = load(document).declare_close(market, actor=request.get('actor'), date=day,
                                            unsettled=carrying(verdict['unsettled']))
    return recorded_at(declared, market=market, date=day, values_hash=declared['values_hash'],
                       supersedes_lsn=max((row['lsn'] for row in spine.closes(market)
                                           if row['date'] == day and row['lsn'] < declared['lsn']),
                                          default=None))


@app.post('/book/settlements', summary='The settlement file for one day, on the designated market')
def book_settlements(request: dict):
    """`{due_before, actor?}` - `SettlementFile`: every payment and premium of the book's diary
    (`announced`) due by `due_before` that is not settled, each at what it still owes, totalled by
    currency and struck on the market the `tiers` policy designates for the export, which the verb
    does not take; `market` is the name it resolved under and where that stands. Refused by name
    where `due_before` is not stated, where the seat does not hold `settle`, before anything is
    compiled where no market is designated or the name designated stands nowhere, and where a row's
    amount is not determined or it names no currency. 404 where no home is configured."""
    document, etag = recording().read()
    spine.entitled(spine.SETTLE, request.get('actor'), book_name(document), EXPORT,
                   EXPORT_REFUSED)
    if request.get('due_before') is None:
        raise HTTPException(422, 'a settlement file is struck FOR a day, so due_before has no '
                                 'default: post it as YYYY-MM-DD - a file carrying every payment '
                                 'the book will ever make would instruct the whole book')
    day = read_day(request['due_before'])
    market = spine.designated_market(spine.SETTLEMENT_EXPORT)
    rows = announced(document, book_etag=etag)
    try:
        exported = export_settlements(rows, market['values_hash'], day)
    except ValueError as error:
        raise HTTPException(422, str(error))
    return dict(exported, count=len(exported['rows']), market={
        field: market[field] for field in ('name', 'values_hash', 'lsn')})

