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

"""Structured quoting, deal field solving, quote acceptance, and ticket approval routes."""

from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi import Depends, FastAPI, HTTPException, Request
from .config import Config, ModelParams, as_json
from .spine import (AGREEMENT_STATE, HOLDING_AMOUNTS, SETTLED, SETTLES, Collateral, PnL, book_name,
                    decoded, diary, export_settlements, judge_calculation, paper, replay)
from . import (PATHS_FILE, Context, bootstrappers, content_hash, desk_file, dv_home, instruments,
               riskfactors, solve_deal_field, spine, structures, utils)
import datetime
from .schema import (EXPOSURES, PRICES_KEY, mapping, ancestors, completed, deal_at, declared_block,
                     declared_defaults, declared_factors, declared_fields, declared_settlements,
                     engine_default, explicit, ignored, instrument_of, is_set, job_children,
                     live_deals, netting_sets, partition_market_price, quote_stamps, quote_table,
                     remove_deal,
                     settlement_days, sniff_indent, splice_deal, stated_messages, tables_of,
                     tenor_fields, update_market_quote, validate_instrument, value_message, walk,
                     walk_job_deals, Answer, F, UNSET, emit_answers, holds, read_row, deal_class,
                     stated)
from copy import deepcopy
import json
import os
import pandas as pd
import time
from .service import (
    EXECUTOR, Job, NO_LIVE_SPOT, Progressing, SPOT_BACKOFF_SECONDS, SPOT_TIMEOUT_MS,
    UNPROVISIONED, app, as_of, book, book_context, booked_node, carrying, deal_edit,
    declared_agreement, folds, live_book, load, market_of, placed, polled, position_path, priced,
    queued, quote_edit, recorded, recorded_at, refusals, seated, settled, spine_fill,
    spot_routes, stamp, ticket_terms, with_agreement, with_overrides, write_file, written)


class SolveJob:
    """A solve as one unit of queued work: `derivus.solve_deal_field` on the worker, each iterate
    sharing the book's parse cache (`book_context`), its answer under the run's `Stats['Solved']`
    with the `deal` asked, the field set and its margin (`structures.margined`)."""

    def __init__(self, document, deal_path, solve, deal, margin=None):
        self.document, self.deal_path, self.solve = document, deal_path, solve
        self.deal, self.margin = deal, margin

    def run_job(self):
        solved, evaluations, residual, out = solve_deal_field(
            self.document, self.deal_path, reading=book_context, **self.solve)
        answer = dict(self.solve, value=solved, evaluations=evaluations, residual=residual,
                      deal=structures.margined(dict(self.deal, **{self.solve['field']: solved}),
                                               self.margin))
        # which spot model priced each leg taking one, by the book's own pins and nothing a quote's
        market = market_of(self.document)
        models = {block.get('Reference'): words for block in (
            node['Instrument']['.Deal'] for _, node in walk([deal_at(self.document, self.deal_path)])
            if not node.get('Children')) for words in [structures.priced_by(market, block)] if words}
        if models:
            answer['models'] = models
        if self.margin:
            # the target as it was asked for, beside the number it was solved against
            answer['margin'] = self.margin
        out['Stats'] = dict(out.get('Stats', {}), Solved=answer)
        return None, out


@app.post('/book/solve', summary='Solve one field of a candidate deal to a target value')
def book_solve(request: dict):
    """The structuring verb: `{deal, field, target?, bounds?, tolerance?, calculation_overrides?}`
    finds the value of `deal[field]` at which the deal, priced alone by base valuation on the
    book's market, marks at `target` - 0 by default, or a margin as money,
    `{'amount': 50000.0, 'currency': 'ZAR'}`, crossed at the book's spots, the deal the desk books
    marking at plus it - brentq inside `bounds`, else a secant; the file never moves. Answers
    `{result_id, status}`, the solved value, pricing count, residual and margin under
    `stats.Solved` - with `models`, the spot model each leg taking one priced under by the book's
    own pins (`structures.priced_by`) - and the tables at the solved value.

    Refused 422 before it queues: a field the deal's type does not declare, bounds that are not a
    pair of numbers, a margin in a currency the book carries no rate for, and a deal the booking
    would refuse, in the booking's own words.
    """
    if 'deal' not in request:
        raise HTTPException(422, 'a solve names the deal it solves')
    document, etag = live_book().read()
    with refusals():
        baseline = live_book().baseline(document, etag)
        job_children(document)[:] = []
        written, outcome, _ = deal_edit(document, request['deal'], None, baseline)
    if not written:
        raise HTTPException(422, '; '.join(outcome['refused']))
    deal_path = outcome['deal_path']
    with refusals():
        with_overrides(document, dict(request.get('calculation_overrides', {}),
                                      Object='BaseValuation'))
    solve = {key: request[key] for key in ('field', 'target', 'bounds', 'tolerance')
             if key in request}
    if 'field' not in solve:
        raise HTTPException(422, 'a solve names the field it moves')
    # a target stated as money crosses to the run's own currency here, so the loop below solves
    # against a number exactly as it always has
    margin = None
    if isinstance(solve.get('target'), dict):
        with refusals():
            margin = structures.margin_value(document, solve['target'])
        solve['target'] = margin['value']
    # the identity is the request against this exact book state - the same solve twice is one run;
    # a solve is base valuations under the hood, so light to jump a draining recalc
    return queued(Job(content_hash({'book': etag, 'solve': solve, 'deal': request['deal'],
                                    'calculation': document['Calc']['Calculation']}),
                      SolveJob(document, deal_path, solve, request['deal'], margin), {},
                      spine.CURIOSITY,
                      actor=request.get('actor'), book=book_name(document)))


def quote_dir():
    """Where a pending trade waits for its acceptance: `DV_HOME/tmp`, which the first quote given
    creates (`StructureJob`), each file staying after its booking as the trail of why the book
    carries what it carries."""
    return os.path.join(dv_home(), 'tmp')


#: What a values vector's file is called under `quote_dir`, after the `values_hash` it is kept by.
VALUES_SUFFIX = '.values'

#: What a pending file lacking what the runner files on every quote is refused with: its stamp,
#: its terms pin and premium, and its values vector kept apart (`StructureJob.run_job`).
FOREIGN_QUOTE = ('quote {} is not a quote this version of the service filed, so it can be neither '
                 'shown nor accepted: quote again')


def pinned_values(pending):
    """The values vector a pending quote pinned, as the canonical bytes its `values_hash` names:
    the file kept under that hash beside the pending files."""
    with open(os.path.join(quote_dir(), pending['pinned']['values_hash'] + VALUES_SUFFIX),
              'rb') as handle:
        return handle.read()


#: What a quote sheet IS on the wire, so a host offers it as the spreadsheet a client is sent.
QUOTE_SHEET_MIME = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'


def pending_quote(quote_id):
    """The file a quote id names under `DV_HOME/tmp`, refused by name where the id is not one or
    nothing stands under it. A quote id names a file in the desk's own tmp and NEVER a path out of
    it, which is what the basename check is."""
    if not quote_id:
        raise HTTPException(422, 'a quote is addressed by the quote_id it was filed under')
    if quote_id != os.path.basename(quote_id):
        raise HTTPException(422, '{!r} is not a quote id'.format(quote_id))
    path = os.path.join(quote_dir(), quote_id + '.json')
    if not os.path.isfile(path):
        raise unknown_quote(quote_id)
    return path


def unknown_quote(quote_id):
    """What an id the desk holds no quote under is refused with, and so a quote the seat reading
    is not shown."""
    return HTTPException(404, 'Unknown quote {} - this desk holds no quote under that id, or none '
                              'the seat asking is shown'.format(quote_id))


def book_quote_pending(quote_id):
    """The pending trade exactly as the runner filed it (`PendingQuote` less where it stands), a
    quote given and a quote booked alike, the values vector its pins name kept apart under its hash
    (`pinned_values`). A file that will not read is refused by name, and so is one lacking what
    the runner files on every quote (`FOREIGN_QUOTE`)."""
    with open(pending_quote(quote_id), encoding='utf-8') as handle:
        try:
            pending = json.load(handle)
        except ValueError as error:
            raise HTTPException(422, 'quote {} cannot be read - the file it was filed in is not '
                                     'whole ({}) - so it can be neither shown nor accepted: '
                                     'quote again'.format(quote_id, error))
    quoted, pinned = pending.get('quote') or {}, pending.get('pinned') or {}
    if not (pending.get('quoted_at') and 'terms' in pending and 'premium' in quoted) \
            or 'values' in pinned:
        raise HTTPException(422, FOREIGN_QUOTE.format(quote_id))
    return pending


def quotes_shown(actor):
    """Whether the seat `actor` reading is shown a pending trade, as a predicate: a client's quote
    is shown as a position is, to a seat holding any grant at the `portfolio` it books under or
    above it (`spine.visible`), and to the seat that gave it, `quoted_by`. Every quote is shown
    where nothing narrows the seat."""
    sight, seat = spine.sight(actor), spine.reader(actor)
    return lambda pending: bool(spine.visible([pending], sight)) or pending.get('quoted_by') == seat


def shown_quote(quote_id, actor):
    """The pending trade as `book_quote_pending` reads it, to the seat `actor` reading where it is
    shown it (`quotes_shown`); one the seat is not shown answers as an id the desk holds nothing
    under."""
    pending = book_quote_pending(quote_id)
    if not quotes_shown(actor)(pending):
        raise unknown_quote(quote_id)
    return pending


def quote_stands(pending, read):
    """Where a quote stands at a `quote_read`: `{stands, firm_until}` - `booked` or `accepted` as
    the acceptance wrote them, `refused` where the book's policy will not read, else its
    `firmness`, with the stamp its window closes at."""
    word, until, _ = firmness(pending, read)
    held = ('booked' if pending.get('booked') else 'accepted' if pending.get('accepted')
            else 'refused' if read['policy_refused'] else None)
    return {'stands': held or word, 'firm_until': None if held else until}


@app.get('/book/quote/{quote_id}', summary='The pending trade filed under a quote id')
def book_quote_shown(quote_id: str, actor: str = None):
    """`shown_quote`, with where it stands at this read (`quote_stands`) beside the read's own
    `as_of`, `firm_seconds` and `policy_refused` (`quote_read`)."""
    read, pending = quote_read(), shown_quote(quote_id, actor)
    return dict(pending, **read, **quote_stands(pending, read))


@app.get('/book/quotes', summary='Every quote the desk has given, newest first')
def book_quotes(actor: str = None):
    """`QuotesView` - one row per pending file, newest first, each where it stands at this read
    (`quote_stands`) beside the read's own window (`quote_read`); a file that will not read is its
    `quote_id` and the sentence why. `actor` is the seat reading, which is shown the quotes
    `quotes_shown` shows it."""
    live, read, directory, shown = live_book(), quote_read(), quote_dir(), quotes_shown(actor)
    paths = [os.path.join(directory, name) for name in (
        os.listdir(directory) if os.path.isdir(directory) else ()) if name.endswith('.json')]
    live.quotes = {path: quote_row(path, live.quotes.get(path)) for path in paths}
    rows = [row if 'unreadable' in row else dict(row, **quote_stands(row, read))
            for _, row in live.quotes.values() if shown(row)]
    # newest first by the instant given, a file not read last: a stamp carries its own offset
    aged = [(quote_age(row.get('quoted_at'), read['as_of']), row) for row in rows]
    return dict(read, quotes=[row for _, row in sorted(aged, key=lambda pair: (pair[0] is None,
                                                                               pair[0] or 0.0))])


def quote_row(path, kept):
    """`(stamp, row)` of the pending file at `path` for `/book/quotes`: `kept` where the file's
    stamp has not moved since it was read (`settled`), so a read with nothing moved opens nothing;
    else the file read again, or its id and why it will not read."""
    stamp, quote_id = settled(path), os.path.basename(path)[:-len('.json')]
    if stamp and kept and kept[0] == stamp:
        return kept
    try:
        pending = book_quote_pending(quote_id)
    except HTTPException as refused:
        return stamp, {'quote_id': quote_id, 'unreadable': refused.detail}
    quoted = pending.get('quote') or {}
    return stamp, dict(
        quote_id=quote_id, reference=pending['deal'].get('Reference'),
        **{key: quoted.get(key) for key in ('structure', 'variation', 'netting_set', 'net',
                                            'currency', 'charged_on', 'premium')},
        **{key: pending.get(key) for key in ('quoted_at', 'quoted_by', 'portfolio', 'accepted',
                                             'booked')})


@app.get('/book/quote/{quote_id}/sheet', summary='The quote sheet, as the .xlsx a client is sent')
def book_quote_sheet(quote_id: str, actor: str = None):
    """The sheet beside the pending trade, streamed as the spreadsheet itself - so a client of this
    service hands a salesperson the file rather than a path on the service's own disk - to the
    seat `actor` the quote is shown to (`shown_quote`).

    The sheet is the `quote` extra's and genuinely optional: where `xlsxwriter` was not installed
    when the quote was given, this is a 404 carrying the quote's own `sheet_note`, which says what
    the desk lacks. The quote is still there and still approvable."""
    pending = shown_quote(quote_id, actor)
    path = os.path.join(quote_dir(), quote_id + '.xlsx')
    if not os.path.isfile(path):
        raise HTTPException(404, 'quote {} has no sheet: {}'.format(
            quote_id, (pending.get('quote', {}).get('files') or {}).get('sheet_note')
            or 'nothing was written beside the pending trade'))
    return FileResponse(path, media_type=QUOTE_SHEET_MIME, filename=os.path.basename(path))


def quote_age(stamp, until):
    """How many seconds passed between `stamp` and `until`, or None where there is nothing readable
    to measure: a quote row with no stamp, its file not read, or a stamp that will not parse.
    None is not zero: an age nobody can establish is not an age inside a window. A stamp carrying
    no zone reads as UTC."""
    if not stamp:
        return None
    try:
        given = datetime.datetime.fromisoformat(stamp)
        ended = datetime.datetime.fromisoformat(until)
    except (TypeError, ValueError):
        return None
    given = given if given.tzinfo else given.replace(tzinfo=datetime.timezone.utc)
    ended = ended if ended.tzinfo else ended.replace(tzinfo=datetime.timezone.utc)
    return (ended - given).total_seconds()


def quote_read():
    """What the desk's quotes are measured by, at a read and at an acceptance alike: `as_of`, the
    stamp they are measured to, and the live book's `Quote Policy` (`structures.read_policy`) -
    `firm_seconds`, how long a quote stays acceptable, None where the book declares no policy, or
    `policy_refused`, the sentence an acceptance refuses in where the policy will not read."""
    def window(document, _):
        try:
            policy = structures.read_policy(document)
        except ValueError as error:
            return None, str(error)
        return None if policy is None else policy['firm_seconds'], None

    seconds, refused = polled(live_book(), 'quote window', window)
    return {'as_of': as_of(), 'firm_seconds': seconds, 'policy_refused': refused}


def firmness(pending, read):
    """Where a quote stands against the window of a `quote_read`, as `(word, until, age)`:
    `quoted` where there is no window, else `firm` while its age at the read's `as_of` is inside it
    and `lapsed` past it, an age nobody can establish being past it; `until` the stamp the window
    closes at and `age` the quote's seconds (`quote_age`). What the acceptance refuses by and every
    quote read answers."""
    seconds, age = read['firm_seconds'], quote_age(pending.get('quoted_at'), read['as_of'])
    if seconds is None:
        return 'quoted', None, age
    closes = None if age is None else datetime.datetime.fromisoformat(
        pending['quoted_at']) + datetime.timedelta(seconds=seconds)
    return ('lapsed' if age is None or age > seconds else 'firm',
            closes and closes.isoformat(timespec='milliseconds'), age)


def board_age(document, quoted_at):
    """How old the board was at `quoted_at`, in seconds: its OLDEST clock - every one it carries,
    quote rows and the surfaces a bootstrap wrote alike (`schema.quote_stamps`), the clocks
    `values_hash` drops - or None where it carries none. A surface refreshed at one expiry and dead
    at another is as old as its deadest row."""
    ages = [quote_age(structures.timestamp(stamp).isoformat(), quoted_at)
            for stamp in quote_stamps(market_of(document))]
    measured = [age for age in ages if age is not None]
    return max(measured) if measured else None


def quoted_terms(deal, netting_set, models):
    """WHAT AN ACCEPTANCE BOOKS OFF A PENDING QUOTE, as one hash: the MIRROR's terms as `deal_edit`
    splices them, the netting set it books under and the spot models it merges. Pinned when the
    quote is priced and compared before it books, so an edited file refuses whatever the book did
    in between."""
    return content_hash({'deal': instrument_of(booked_node(structures.mirror(deal))),
                         'netting_set': netting_set, 'models': models})


def check_pins(pending, document, quote_id, held):
    """The record's firmness verdict on a quote before it books, `document` read before the trade
    lands: its pinned plan, the age of the board it was struck on and its market against the
    book's (`spine.check_firmness`, spine.md's acceptance), `held` where the desk's firm window
    holds it; None with no home or nothing pinned."""
    pinned = pending.get('pinned')
    if not spine.configured() or not pinned:
        return None
    context = load(document)
    return spine.check_firmness(
        pinned, {'plan_hash': context.plan_hash(), 'values_hash': context.values_hash()},
        pinned.get('pillar_age'), quote_id=quote_id, held=held)


def solved_coordinates(legs):
    """What a quote SOLVED, as `leg.field -> number`.

    A quote reports its solve per leg as `{field: value}`, and the record flattens the pair into
    one name: the role says which leg was moved and the field says what about it, and a coordinate
    called `Strike_Price` on a three-leg structure names nothing.

    A leg that solved nothing contributes nothing, so a fully-specified quote files an empty
    object - a quote with no solved coordinate rather than a missing field.
    """
    found = {}
    for leg in legs:
        for field, value in (leg.get('solved') or {}).items():
            found['{}.{}'.format(leg.get('role'), field)] = value
    return found


#: The position an accepted quote books: one unit of its MIRROR as written. The quote is client
#: paper and `/book/quote` books the mirror, whose terms carry the desk's side and the notional
#: struck, so the fill says how many of that instrument the desk now holds and nothing about either.
MIRROR_AS_WRITTEN = 1.0


def mirror_price(quote):
    """`(price, currency)` the desk paid for one unit of the mirror an accepted quote books: minus
    the premium the client pays (`structures.quote`'s `premium`), in the currency it is paid in."""
    paid = quote['premium']
    # from zero, so a structure costing nothing books at 0.0 and never at -0.0
    return 0.0 - float(paid['amount']), paid['currency']


def spot_day(document, context, pair):
    """The day an accepted quote's premium settles: `pair`'s spot date for `document`'s base date
    on the calendars `context` loaded, the convention its legs are dated under
    (`structures.tenor_dates`)."""
    day = pd.Timestamp(spine.base_day(document))
    return structures.spot_date(day,structures.pair_convention(
        market_of(document), context.current_cfg.holidays, structures.split_pair(pair))).strftime(
        '%Y-%m-%d')


def live_spot_crosses(base_currency, currencies, host=None, port=None):
    """`({PAIR: cross}, None)` off this workstation's terminal, or `(None, note)` naming why not.

    ONE request for every pair at once, through the `derivus_bloomberg` machinery a tick fetches a
    surface with: the security map says which verified ticker prices each currency against the
    book's own base. Imported HERE for the reason `BloombergJob` imports it inside `run_job`.

    An unprovisioned home, a missing blpapi, a pair the map never verified: all end as a named
    NOTE, never as an error and never as provisioning.

    `host`/`port` are the session's own endpoint arguments threaded through, so a workstation whose
    Desktop API is not on the default socket reaches this seam too.

    A failure that REACHED the terminal is remembered on the executor (`spot_failure`) and every
    attempt inside `SPOT_BACKOFF_SECONDS` of it answers that note, so a dead terminal is learned
    once rather than costing every quote its timeout; a missing map costs a stat and is not kept.
    """
    stamp, remembered = EXECUTOR.spot_failure
    if remembered is not None and time.monotonic() - stamp < SPOT_BACKOFF_SECONDS:
        return None, remembered
    from derivus_bloomberg import security_map
    from derivus_bloomberg.discover import provisioned

    try:
        path = provisioned()
        if path is None:
            return None, NO_LIVE_SPOT.format(UNPROVISIONED.format('a quote'))
        pairs, unrouted = spot_routes(security_map.load(path), base_currency, currencies)
    except Exception as error:
        return None, NO_LIVE_SPOT.format(error)
    if unrouted:
        return None, NO_LIVE_SPOT.format(unrouted[0])
    if not pairs:
        return None, NO_LIVE_SPOT.format(
            'nothing to fetch - the pair is quoted in {} against itself'.format(base_currency))

    try:
        from derivus_bloomberg.session import BloombergSession
        # the connect is bounded as tightly as the request: a terminal that is not listening spends
        # its budget in the socket, where `timeout_ms` alone would never reach
        endpoint = {name: value for name, value in (('host', host), ('port', port))
                    if value is not None}
        with BloombergSession(timeout_ms=SPOT_TIMEOUT_MS, connect_timeout_ms=SPOT_TIMEOUT_MS,
                              **endpoint) as session:
            values = security_map.fetch_fx_spot(session, pairs.values())
    except Exception as error:
        # this one reached the terminal, so this is the one worth remembering
        EXECUTOR.spot_failure = (time.monotonic(), NO_LIVE_SPOT.format(error))
        return None, EXECUTOR.spot_failure[1]
    return {pair: values[security] for pair, security in pairs.items()}, None


def patch_live_spot(document, params):
    """This workstation's LIVE spot put onto the document a quote is about to price, and the
    account of which spot that turned out to be.

    A spot is `bind='value'` data and `document` is the job's OWN copy, so the book FILE is never
    written by a quote. Only the spot moves - the vol surface and the curves stay the book's,
    because the cadence owns those and a delta-quoted FX surface is read at whatever spot stands.

    Answers the `source`/`note` half of the outcome's `spot` block; the runner fills in the value
    it actually priced on, so the two cannot disagree.
    """
    try:
        currencies = structures.split_pair(params['pair'])
    except (KeyError, TypeError, ValueError) as error:
        return {'source': 'book', 'note': NO_LIVE_SPOT.format(error)}
    crosses, note = live_spot_crosses(structures.base_currency(market_of(document)), currencies)
    if crosses is None:
        return {'source': 'book', 'note': note}
    try:
        structures.with_live_spots(document, crosses)
    except ValueError as error:
        return {'source': 'book', 'note': NO_LIVE_SPOT.format(error)}
    return {'source': 'terminal', 'note': None}


class StructureJob(Progressing):
    """A structured quote as one unit of queued work (structures.md's quote lifecycle): the book's
    pins taken, the terminal's live spot put on this job's copy (`patch_live_spot`), the recipe
    run on the book as it prices (`structures.quote`), and the pending trade filed - with its
    sheet where `xlsxwriter` is installed - before the outcome rides the run's `Stats['Quote']`.
    The pending file carries the quote, its deal, `quoted_at`, `quoted_by` and the `terms` it
    books (`quoted_terms`), and under a home the pins, the client's `request` and the `portfolio`
    the acceptance files (spine.md's acceptance)."""

    def __init__(self, document, structure, params, netting_set=None, request=None, margin=None,
                 actor=None, portfolio=None):
        self.document, self.structure, self.params = document, structure, params
        self.netting_set, self.request, self.margin = netting_set, request, margin
        self.actor, self.portfolio = actor, portfolio

    def pinned(self, quoted_at, context):
        """What the acceptance will file, or None with no home: the two hashes of `context`, the
        book loaded after the live spot lands on this copy, the values vector behind them and the
        board's age at `quoted_at`."""
        if not spine.configured():
            return None
        return {'plan_hash': context.plan_hash(), 'values_hash': context.values_hash(),
                'values': spine.values_of(context), 'pillar_age': board_age(
                    self.document, quoted_at)}

    def sheet(self, directory, outcome):
        """The quote sheet beside the quote file, or the note saying why there is none. The import
        is what fails when `xlsxwriter` is absent, so it is the only thing guarded: a writer that
        raises is a real failure and travels."""
        try:
            from . import quote_sheet
        except ImportError as error:
            return {'sheet': None,
                    'sheet_note': 'this desk has no spreadsheet writer ({}); the quote stands and '
                                  'is accepted all the same'.format(error)}
        path = os.path.join(directory, outcome['quote_id'] + '.xlsx')
        quote_sheet.write_sheet(path, outcome, self.document, market_of(self.document))
        return {'sheet': path}

    def run_job(self):
        # the stamp first: the board's age and the desk's own firm window are both measured
        # against it, and only the thing that files a quote knows when it was given
        quoted_at = as_of()
        # the live spot lands BEFORE the pins and pricing, so `quote_filed` records the exact
        # values vector the salesperson saw and `engine_spot`, every solve bracket, every leg and
        # the quote sheet read one market; spot is value-plane data, so `plan_hash` stays the book's
        spot_source = patch_live_spot(self.document, self.params)
        context = load(self.document)
        pinned = self.pinned(quoted_at, context)
        # the BOOK a risk-impact step reads is the book as it prices; the pins above and the ticket
        # below are the file's, which is what the acceptance re-derives them from
        quoted_book = priced(self.document, 'BaseValuation')
        if quoted_book is self.document:
            quoted_book = dict(self.document, Calc=dict(
                self.document['Calc'], Deals=deepcopy(self.document['Calc']['Deals'])))
        with_agreement(quoted_book, self.netting_set)
        outcome = structures.quote(quoted_book, self.structure,
                                   self.params, spot_source, self.netting_set, self.margin,
                                   live_book().vol_risk_cache, context.fork)
        directory = quote_dir()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, outcome['quote_id'] + '.json')
        outcome['files'] = dict(self.sheet(directory, outcome), quote=path)
        # one file IS the pending trade: what was quoted, the deal that books it, WHEN, by whom,
        # and the pin of what the acceptance will book off it
        record = {'quote': {name: value for name, value in outcome.items() if name != 'deal'},
                  'deal': outcome['deal'], 'quoted_at': quoted_at, 'quoted_by': self.actor,
                  'terms': quoted_terms(outcome['deal'], self.netting_set,
                                        outcome['valuation_configuration'])}
        if pinned is not None:
            # the values vector is kept once per market under the hash beside it, not on every
            # quote struck on that market: the acceptance files it, and not a second reading
            write_file(os.path.join(directory, pinned['values_hash'] + VALUES_SUFFIX),
                       pinned.pop('values'))
            # what the client asked and where it books: the acceptance files them under the
            # ACCEPTOR's seat, so the file is where they survive
            record['request'], record['portfolio'] = self.request, self.portfolio
            record['pinned'] = outcome['pinned'] = pinned
        write_file(path, json.dumps(as_json(record), indent=2))
        return None, {'Results': {}, 'Stats': {'Quote': as_json(outcome)}}


@app.post('/book/structure', summary='Quote a named structure against the book')
def book_structure(request: dict):
    """`{structure: name, params: {...}, netting_set?, margin?, portfolio?, request?, actor?}` -
    the sales verb: a structure named as a desk names it, its parameters in market terms, quoted
    for the client whose `NettingCollateralSet` `netting_set` names at the `margin` the desk charges
    (structures.md's sales margin), on a copy of the book at this workstation's live spot where the
    terminal answers (`StructureJob`); the record does not move. `portfolio` is where the trade
    books once accepted, the book by default. Answers `{result_id, status}`, the id naming the act,
    so two identical asks are two quotes; the outcome arrives under `stats.Quote` and the pending
    trade under `DV_HOME/tmp/<quote_id>.json`.

    Refused 422 before it queues: no structure named, a netting set the book does not hold (naming
    those it does), a margin in a currency the book carries no rate for, and a portfolio that is
    no path under the book.
    """
    document, etag = live_book().read()
    structure = request.get('structure')
    if not structure:
        raise HTTPException(422, 'a quote names the structure it prices')
    params = request.get('params', {})
    netting_set, margin = request.get('netting_set'), request.get('margin')
    # validated on THIS thread: a 422 a salesperson can read beats an `error` status to poll for.
    # The margin is read against the book as it stands; the quote converts it again on its own
    # copy, at the spot it prices on
    with refusals():
        # check the declared agreement on a copy so StructureJob pins the book as it stands
        checked = dict(document, Calc=dict(
            document['Calc'], Deals=deepcopy(document['Calc']['Deals'])))
        with_agreement(checked, netting_set)
        structures.check_netting_set(checked, netting_set)
        structures.margin_value(document, margin)
        portfolio = placed(request.get('portfolio'), book_name(document))
    # the seat is resolved HERE, where a request's token is: the worker thread carries none
    seat = spine.actor(request.get('actor')) if spine.configured() else request.get('actor')
    # base valuations under the hood, so a salesperson's ask jumps every XVA set still waiting
    return StructureJob(document, structure, params, netting_set, request.get('request'), margin,
                        seat, portfolio).submit(spine.CURIOSITY, {
                            'book': etag, 'structure': structure, 'params': params,
                            'netting_set': netting_set, 'margin': margin}, seat,
                        book_name(document))


def pending_written(path, pending, **facts):
    """Write what the acceptance now knows onto the pending file.

    `accepted {lsn, ticket}` is WHERE THE QUOTE WAS FILED, so the decision verbs seek to one frame
    instead of folding every quote the desk has ever struck; `booked {lsn, deal_path}` is where the
    trade landed, `lsn` null with no record, which is how a second acceptance is told the quote is
    already on the book rather than booked again or told the book moved. Re-written on a retried
    acceptance with the same numbers, the record coalescing a repeat onto the LSN it already has.
    """
    pending.update(facts)
    write_file(path, json.dumps(as_json(pending), indent=2))


def booked_already(pending, quote_id):
    """The answer to a quote its pending file says booked, or None where it did not."""
    if not pending.get('booked'):
        return None
    return {'written': False, 'accepted': pending.get('accepted'), 'booked': pending['booked'],
            'note': 'quote {} is booked at {} - it is already on the book and there is nothing '
                    'further to do; quote again to deal again'.format(
                        quote_id, pending['booked']['deal_path'])}


@app.post('/book/quote', summary='Accept a quote already given - the booking half of a structure')
def book_quote(request: dict):
    """`{quote_id, actor?}` - the acceptance: the mirror of the pending trade in
    `DV_HOME/tmp/<quote_id>.json` booked under the quote's netting set, the root where it named
    none, with the spot model it pinned (`quote_edit`), validated against the book as it now stands
    and written once, the file kept (structures.md's quote lifecycle). Under a spine home one act
    under the book lock files `quote_filed` under the acceptor, the tier step and one unit of the
    mirror at minus the premium the client pays, value dated on the pair's spot date, then the file
    (spine.md's acceptance). Answers a `Booking`, carrying under a home its `firmness`, `accepted`,
    `ticket` and `tier`. A quote already booked answers `{written: false, booked}`; one
    the booking refuses answers `{written: false, refused}`, and one no tier admits the same with
    `accepted`, the client having taken the price.

    Refused 422 before anything appends: a `portfolio` posted here, a quote older than the book's
    `firm_seconds` or, under one, of no known age, a file no longer hashing to the `terms` it
    pinned, a model pin whose parameters the book no longer carries, and under a home a plan the book moved under with no firm window and a board
    past `pillar_seconds`.
    """
    seated('quote_filed', request.get('actor'))
    live = live_book()
    quote_id = request.get('quote_id')
    path, pending = pending_quote(quote_id), book_quote_pending(quote_id)
    if request.get('portfolio') is not None:
        raise HTTPException(422, 'an acceptance books where its quote was quoted for - a '
                                 '`portfolio` is stated when quoting - so the '
                                 '{!r} this one names is refused: '
                                 'accept quote {} as quoted, or quote again for that '
                                 'node'.format(request['portfolio'], quote_id))
    landed = booked_already(pending, quote_id)
    if landed:
        return dict(landed, etag=live.named()[0])

    # the window is read off the BOOK as it stands now, not off the quote: the mandate is the
    # desk's, and it is about the QUOTE rather than about the book the trade lands in
    read = quote_read()
    if read['policy_refused']:
        raise HTTPException(422, read['policy_refused'])
    (word, _, age), firm = firmness(pending, read), read['firm_seconds']
    if word == 'lapsed' and age is None:
        raise HTTPException(422, 'quote {} carries a quoted_at that does not read as a time, so '
                                 'its age cannot be established, and an unknown age is not an '
                                 'age inside a window: {} holds a quote firm for {:.0f}s - '
                                 're-quote: the market has had an unknown number of seconds to '
                                 'move'.format(quote_id, structures.Structure.POLICY.name, firm))
    if word == 'lapsed':
        # the age to a tenth: a zero-second window refused at 0.1s must name an age a desk can
        # tell from the window it broke
        raise HTTPException(422, 'quote {} was given {:.1f}s ago and {} holds a quote firm '
                                 'for {:.0f}s - re-quote: the market has had {:.1f} seconds '
                                 'to move'.format(quote_id, age,
                                                  structures.Structure.POLICY.name, firm, age))

    quoted = pending.get('quote') or {}
    parent, models = quoted.get('netting_set'), quoted.get('valuation_configuration')
    terms = quoted_terms(pending['deal'], parent, models)
    if terms != pending['terms']:
        raise HTTPException(422, 'quote {} pinned the terms {} and its file now books {} - the '
                                 'file no longer says what was quoted, so nothing is booked from '
                                 'it: re-quote'.format(quote_id, pending['terms'], terms))

    def accept(book, etag):
        # read again under the book lock: an acceptance landing since the read above is answered
        landed = booked_already(book_quote_pending(quote_id), quote_id)
        if landed:
            return False, landed
        # the baseline before the client's declared set is spliced, as a booking takes it; the
        # record's questions are asked of the document THIS write lands in, never of the read
        # above: this runs under the book lock and that read did not
        if spine.configured():
            existing = next(((row['instrument'], clip['fill'])
                             for row in spine.positions_of(book_name(book))
                             for clip in row['tickets']
                             if clip['execution_reference'] == quote_id), None)
            if existing is not None:
                inst, lsn = existing
                deal_path = position_path(book, inst, parent)
                booked = {'lsn': lsn, 'deal_path': deal_path}
                pending_written(path, pending, booked=booked)
                return True, {'deal_path': deal_path, 'recorded': {'lsn': lsn}, 'booked': booked,
                              'accepted': pending.get('accepted')}
        # a declared window not refused above holds the quote firm; check against the book as it
        # stands before splicing the agreement for quote_edit
        verdict = check_pins(pending, book, quote_id, firm is not None)
        spliced = False
        if spine.configured():
            if parent is None:
                raise spine.SpineRefused(
                    'this quote names no agreement - quote under a declared agreement before '
                    'booking on a recorded desk')
            declared_agreement(parent)
            spliced = with_agreement(book, parent)
        baseline = load(book).validate() if spliced else live_book().baseline(book, etag)
        # no _validated: the model pin edits the book after the verdict, so the verdict is not its
        written, outcome, context = quote_edit(book, pending, baseline)
        if not written:
            return False, outcome
        price, currency = mirror_price(pending['quote'])
        if verdict is None:
            filled = spine_fill(book, outcome['deal_path'], MIRROR_AS_WRITTEN, quote_id,
                                request.get('actor'), agreement=parent, price=price,
                                price_currency=currency)
            pending_written(path, pending, booked={'lsn': (filled.get('recorded') or {}).get(
                'lsn'), 'deal_path': outcome['deal_path']})
            return True, dict(outcome, **filled)
        plan = context.plan_hash()
        inst_addr = spine.instrument_address(deal_at(book, outcome['deal_path']))
        # ONE ACT: the acceptance is a fact whatever the tier then says, so the quote is filed
        # first and stands where the fill does not follow
        filled = spine_fill(
            book, outcome['deal_path'], MIRROR_AS_WRITTEN, quote_id, request.get('actor'),
            agreement=parent, portfolio=pending.get('portfolio'), price=price,
            price_currency=currency, plan=plan,
            value_date=spot_day(book, context, quoted['params']['pair']),
            terms=ticket_terms(book, pending['deal'], pending['pinned']['values_hash'], struck={
                str(quoted['params']['notional_currency']).upper(): float(
                    quoted['params']['notional'])}),
            quote={'quote_id': quote_id, 'structure': quoted['structure'],
                   'plan_hash': pending['pinned']['plan_hash'],
                   'values': pinned_values(pending),
                   'solved': solved_coordinates(quoted['legs']), 'edge': quoted['edge'],
                   'request': pending.get('request')})
        recorded = {'accepted': {'lsn': filled.pop('accepted')['lsn'], 'ticket': filled['ticket']},
                    'firmness': verdict}
        if 'refused' in filled:
            pending_written(path, pending, accepted=recorded['accepted'])
            return False, dict(recorded, written=False, **filled)
        hydrated = dict(book, Calc=dict(book['Calc'], Deals=dict(
            book['Calc']['Deals'], Deals={
                'Children': spine.hydrate_deals(book_name(book), folds=folds())})))
        deal_path = position_path(hydrated, inst_addr, parent)
        pending_written(path, pending, accepted=recorded['accepted'], booked={
            'lsn': filled['recorded']['lsn'], 'deal_path': deal_path})
        return True, dict(recorded, **dict(outcome, deal_path=deal_path),
                          _hydrated_target=(inst_addr, parent), **filled)

    # `transact`, not `mutate`: this edit appends before it writes, and a redo would leave the
    # record holding a quote and a fill for a write that lost the race
    with refusals():
        return live.transact(accept)


def filed_at(placed):
    """The node a verdict on a ticket is filed at: the deepest holding every row it is `placed` in -
    the positions carrying it, else the quote that minted it."""
    return spine.package().capability.deepest(
        [row.get('portfolio') or row['book'] for row in placed])


def decided(request, act, verb):
    """One verdict filed over a ticket, where the trade carrying it books: `{recorded: {lsn},
    ticket, portfolio, status}`, a seat holding `act`'s verb nowhere refused first (`seated`).

    `ticket` names it, or `quote_id` does through the pending file its acceptance wrote - a quote
    nobody accepted refusing by name, and the position that file names checked against the record
    first, so a file copied from another home is caught rather than believed. THE VERDICT IS FILED
    WHERE THE TICKET BOOKS: at the deepest node holding every position a fill or a restrike
    carrying it stands in (`spine.standing`), read off the record and never off the caller, so a
    seat approving at a node signs what books there and nothing beside it. A quote's ticket
    nothing carries - a price the client took that no tier admitted - is ruled where the quote was
    filed, and any other ticket nothing carries refuses by name. `status` is what that ticket reads
    with the verdict standing, null where nothing booked. One seat's second identical verdict
    coalesces onto the LSN it already has.
    """
    recorded()
    seated(act, request.get('actor'))
    ticket, quoted = request.get('ticket'), []
    if ticket is None:
        quote_id = request.get('quote_id')
        if quote_id is None:
            raise HTTPException(422, 'a verdict names the `ticket` it rules on - the one a booking '
                                     'answered - or the `quote_id` whose acceptance minted it')
        accepted = book_quote_pending(quote_id).get('accepted')
        if not accepted:
            raise HTTPException(422, 'quote {} has not been accepted, so there is no ticket to '
                                     'rule on: a ticket is minted when the client takes the price '
                                     '- the quote is accepted first'.format(quote_id))
        quoted, ticket = [spine.quote_at(accepted['lsn'], quote_id)], accepted['ticket']

    def carrying():
        return [(row, entry) for row in spine.standing(folds=folds()) for entry in row['tickets']
                if entry['ticket'] == ticket]

    # where the trade books, else - a ticket no tier admitted - where its quote would have
    placed = [row for row, _ in carrying()] or quoted
    if not placed:
        raise HTTPException(422, 'nothing on the record carries the ticket {!r}, so there is '
                                 'nothing to rule on: a verdict is filed over a trade, where it '
                                 'books - a quote no tier admitted is ruled by its quote_id'.format(
                                     ticket))
    portfolio = filed_at(placed)
    filed = verb(ticket, request, placed[0]['book'], portfolio)
    return recorded_at(filed, ticket=ticket, portfolio=portfolio,
                       status=next((entry['status'] for _, entry in carrying()), None))


@app.post('/book/approve', summary='Sign a ticket - the second pair of eyes')
def book_approve(request: dict):
    """`{ticket | quote_id, actor}` - approve the ticket a booking carries, filed where it books
    (`decided`), so a fill landed pending under a four-eyes tier reads approved.

    A seat holding `approve` nowhere is refused before the ticket is read, in the act's words
    (`seated`), and one the capabilities document does not scope for it at that node in the
    record's own, the denial landed either way; under four eyes the booker's own approval is filed
    and clears nothing. Signing twice is one fact.
    """
    return decided(request, 'approval', lambda ticket, body, book, portfolio: spine.approve(
        ticket, actor_name=body.get('actor'), book_name=book, portfolio=portfolio))


@app.post('/book/reject', summary='Refuse a ticket, with the reason on the row')
def book_reject(request: dict):
    """`{ticket | quote_id, reason, actor}` - reject the ticket a booking carries, filed where
    `approve` is. A verdict is never withdrawn, so what stands is what was filed LAST, and the
    reason is required. A rejected trade STANDS - it happened - reading `rejected` until it is
    closed out; the worklist names it.
    """
    return decided(request, 'rejection', lambda ticket, body, book, portfolio: spine.reject(
        ticket, body.get('reason'), actor_name=body.get('actor'), book_name=book,
        portfolio=portfolio))
