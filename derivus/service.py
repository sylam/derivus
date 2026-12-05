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

"""One vocabulary, two bindings: the Context verbs, over HTTP.

`Context` is the in-process binding. The calculation verbs here own no logic of their own - each
builds a Context, calls one of its methods and serialises what comes back - while the book,
projection and queue verbs are this module's own layer over the same engine. A web SPA, a marimo
notebook and an Excel add-in are all clients of these endpoints, so nothing client-specific may
enter the surface: anything a client needs that the calculation verbs cannot answer is a missing
verb on `Context`, not an endpoint that reaches inside.

Every route states its method, its path and what it does where it is declared, in its
decorator's `summary`: `derivus_docs.py` writes the HTTP API page from those and a running
service serves them at `/docs` and `/openapi.json`, so no table of them is kept here.

THE BLOTTER'S TWO DATA VIEWS are deliberately different kinds of thing. `/book/risk` is WHOLE-BOOK
and counterparty-blind: one base valuation with `Greeks: 'First'`, answered inline and cached on the
content of everything the run reads, a poll with nothing moved answered before that under the
poll's own key (`polled`), as `/book/status` is. `/book/xva` is PER NETTING SET and a cached
projection, a credit Monte Carlo being minutes of device time that must never ride a tick -
`DV_HOME/xva.json` holds the last run of each set and a desk asks for a recalc. The projection is
a MOSAIC: each row
carries its own `as_of`, a partial recalc moves only the rows it names, and staleness is data rather
than a failure. `cva` and `fva` are columns of one run, both reductions of the same exposure cube.
There is no `kva`: no calculation in the engine computes one.

Every POST body is either a job document or `{"plan_id": ...}` naming one already prepared, and
nothing downstream can tell them apart - the plan cache holds a pristine parse and every read is a
deep copy, so both report the same `result_id`. A posted job is a job FILE, `Config.read_json`
taking `(text, name)` as readily as a path, so there is no second parser.

There is no sync/async split at the API level: `/execute` always answers with a `result_id` and a
status, and a base valuation is simply `done` by the first poll - one contract an Excel RTD cell and
a browser poll loop can both be written against. A finished run answers with the SHAPE of its tables
and never their cells. `fastapi` and `uvicorn` are the `service` extra, imported only here.

CORS is open by default and nothing is checked unless the deployment says so: this is a
TRUSTED-NETWORK deployment, `actor` the attribution a request states. Naming a key set
(`DV_SPINE_JWKS`, with `DV_SPINE_ISSUER` and `DV_SPINE_AUDIENCE`) makes every request but the
doorbell carry an ID token that set verifies, whose subject IS the seat; narrow the origins with
`DV_Service --origin`.
"""

import asyncio
import base64
import contextlib
import contextvars
import datetime
import hashlib
import json
import logging
import math
import os
import pickle
import queue
import shutil
import threading
import time

from collections import Counter, OrderedDict, namedtuple
from copy import deepcopy
from functools import reduce
from itertools import count, islice
from operator import getitem

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
import pandas as pd
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import (PATHS_FILE, Context, bootstrappers, content_hash, desk_file, dv_home, instruments,
               riskfactors, solve_deal_field, spine, structures, utils)
from .schema import (EXPOSURES, PRICES_KEY, mapping, ancestors, completed, deal_at, declared_block,
                     declared_defaults, declared_factors, declared_fields, declared_settlements,
                     engine_default, explicit, ignored, instrument_of, is_set, job_children,
                     live_deals, netting_sets, partition_market_price, quote_stamps, quote_table,
                     remove_deal,
                     settlement_days, sniff_indent, splice_deal, stated_messages, tables_of,
                     tenor_fields, update_market_quote, validate_instrument, value_message, walk,
                     walk_job_deals, Answer, F, UNSET, emit_answers, holds, read_row, deal_class,
                     stated)
from ._version import __version__
from .config import Config, ModelParams, as_json
from .instruments import construct_instrument
from .calculation import SACCR, Diary, calculation_class
from .spine import (AGREEMENT_STATE, HOLDING_AMOUNTS, SETTLED, SETTLES, Collateral, PnL, book_name,
                    decoded, diary, export_settlements, judge_calculation, paper, replay)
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

LOG = logging.getLogger(__name__)

#: Cost class off `Calculation['Object']`: a light job jumps a heavy one among those still WAITING.
#: Anything unnamed is heavy, and `run_job` is the one that names it when it turns out not to run.
COST_CLASS = {'BaseValuation': 0, 'CreditMonteCarlo': 1, 'HedgeMonteCarlo': 1}
HEAVY = 1

#: `--tick` with no value: a cadence a desk can watch a spot move on, without asking a terminal
#: for a whole surface more often than a surface moves.
TICK_SECONDS = 30.0

#: The metronome's backoff: this many failed ticks in a row stretch the interval by this factor
#: until one succeeds. A terminal that went away, a market that closed - keep beating, stop asking.
TICK_FAILURES = 3
TICK_STRETCH = 5

#: A quote prices on a LIVE spot when this workstation's terminal is up. That fetch rides in front
#: of every quote rather than on the cadence, so it gets a budget of its own: a terminal that is not
#: there must cost a salesperson nothing they can feel.
SPOT_TIMEOUT_MS = 2000

#: How long a session that prints the market waits on the terminal for each answer: a tick, a
#: verification, a set-up and a curve's unquoted rows, each a trip a desk asked for and waits on.
TERMINAL_TIMEOUT_MS = 30000

#: And the cost is paid once: a failure that reached the terminal is remembered process-wide for
#: this long, so consecutive quotes skip the attempt. A plain clock and no thread machinery - the
#: worst a race can do is one extra request.
SPOT_BACKOFF_SECONDS = 30.0

#: Why a quote fell back to the book's ticked spot, in ONE wording. A quote never fails for want of
#: a live one - the book's is a real market, ticked on the cadence.
NO_LIVE_SPOT = "priced on the book's ticked spot - {}"

#: An SPA served from anywhere but the service itself cannot call it without this. Read when the
#: middleware stack is built - the first request, long after `main` has parsed `--origin`.
ORIGINS = ['*']

#: Frames a replica is served per pull where it names no `?limit=`, and how long the doorbell
#: holds an idle stream before it says something a proxy will not close over.
REPLICA_PAGE = 500
DOORBELL_SECONDS = 15.0

#: The ENVELOPE the declarations sit inside, which `/schema` cannot describe: market data under
#: `MergeMarketData.ExplicitMarketData` (or behind a `MarketDataFile` path), a deal as a `.Deal`
#: token in `Deals.Deals.Children[].Instrument`. A complete job that loads, prices and validates.
JOB_SKELETON = {'Calc': {
    'Calculation': {'Object': 'BaseValuation', 'Base_Date': {'.Timestamp': '2024-06-28'},
                    'Currency': 'USD'},
    'Deals': {'Reference': 'skeleton', 'Deals': {'Children': [
        {'Instrument': {'.Deal': {
            'Object': 'FixedCashflowDeal', 'Reference': 'CF1', 'Currency': 'USD',
            'Discount_Rate': 'USD', 'Calendars': None, 'Amount': 1000000.0,
            'Payment_Date': {'.Timestamp': '2026-06-28'}}}}]}},
    'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': {
        'System Parameters': {'Base_Currency': 'USD', 'Base_Date': {'.Timestamp': '2024-06-28'}},
        'Price Factors': {
            'FxRate.USD': {'Interest_Rate': 'USD', 'Spot': 1.0},
            'InterestRate.USD': {
                'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                'Curve': {'.Curve': {'meta': [], 'data': [[0.0, 0.02], [5.0, 0.02]]}}}}}}}}

#: What the worker needs off the request thread: the id to file under, the Context to run, the
#: replay tuple the id hashes, the lane, evidence, seat and book the queue admits it under, and
#: `ran` the job documents `result_job` hands out - each None where its caller states none.
Job = namedtuple('Job', 'result_id context replay lane evidence actor book ran',
                 defaults=(None, None, None, None, None))


def book_context():
    """A new Context sharing the live book's parse cache by reference where a book is served."""
    return Context(parsed=BOOK and BOOK.parses)


def load(job, context=None):
    """`job` loaded onto `context`, a new Context sharing the live book's parses by default, by the
    decoder that reads a job file."""
    return (context or book_context()).load_json((json.dumps(job), 'posted'))


def stamp(document, *sections):
    """The hash of what an answer worked out from `document` read: the named sections of its
    `Calc` - every one where none is named. A file a section names is a read-only input, a new
    market being a new file named, so its name stands for its content and no file is read."""
    calc = document['Calc']
    return content_hash({'calc': {key: calc[key] for key in sections or calc if key in calc}})


def market_stamp(document):
    """The `stamp` of `document`'s `Calc` less its deals: its market and the calculation reading
    it."""
    return stamp(document, *(key for key in document['Calc'] if key != 'Deals'))


def market_key(document):
    """The `stamp` of what the market `document` prices on is read from: its merged market data,
    the file it names and the block over it, and nothing of the calculation, which a load reads
    beside the market (`Context.load_json`)."""
    return stamp(document, 'MergeMarketData')


def market_of(document, context=None, stamp=None):
    """`structures.market_of` the document, each file it names taken from the live book's parses
    where a book is served. Cached pickled on `Book.markets` under `stamp` (or
    `market_key(document)` when no custom `context` is handed) and unpickled into a copy of the
    reader's own."""
    if BOOK is None or (context is not None and stamp is None):
        return structures.market_of(document, context or book_context())
    stamp = stamp or market_key(document)
    kept = BOOK.markets.get(stamp)
    if kept is None:
        kept = BOOK.markets.put(stamp, pickle.dumps(
            structures.market_of(document, context or book_context())))
    return pickle.loads(kept)


def close_market(marks_of):
    """The market a stored close (`PnL.loaded`) was marked on, kept on `Book.markets` under its
    job, which names its files (`stamp`)."""
    return market_of(marks_of['document'], stamp=content_hash({'job': marks_of['job']}))


def evidence_for(document, context):
    """The two objects a standing attestation is checkable from, as the bytes they are stored as:
    the job document the plan recompiles from, and the values vector the run read - and beside
    them the sha256 of each file the job names as the load read it, the run's `Stats['Files']`.

    Taken on the REQUEST thread, before anything runs, where the claim's `values_hash` was taken -
    the spine checks the vector against that claim rather than believing it.

    What is stored is the `Calc` envelope alone: `Patch`, `plan_id` and `lane` are how the
    submission arrived, not the job, and the values vector carries the whole market as patched.
    """
    job = {'Calc': document['Calc']} if 'Calc' in document else document
    return {'job': spine.canonical(job), 'values': spine.values_of(context),
            'files': context.current_cfg.files}


def attests(submitted):
    """Whether this job's completion owes the record an attestation.

    Asked BEFORE the result is canonicalised, because canonicalising one is not free: a credit
    Monte Carlo's exposure is a cube, and a run in a lane that mints nothing must not pay for it.
    """
    if submitted.lane != spine.STANDING or not spine.configured():
        return False
    return submitted.evidence is not None


def attest(submitted, result):
    """Append the standing lane's `run_completed` for a job whose numbers exist, answering the
    envelope. `result` is the canonical result bytes; `attests` has already said yes.

    The attestation is the hub's own - it ran the job - so it is filed in the writer's voice, the
    seat that asked having been admitted at the queue. Telemetry and curiosity mint nothing.

    A refusal here FAILS THE RUN: a run whose attestation was refused has not acquired standing, and
    serving its numbers as though it had is the unbacked citation the rule exists to prevent.

    `attests` reads the EVIDENCE as well as the lane, so a job that posted no document attests
    nothing whatever lane it named - which is the posture a structure quote is in, since what a
    quote's numbers are cited by is the acceptance, and that is where they are recorded.
    """
    return spine.complete_run(submitted.replay, submitted.lane, submitted.evidence['job'],
                              submitted.evidence['values'], result,
                              files=submitted.evidence['files'])


def attested(envelope):
    """What a caller is told about an attestation: where it landed and in which lane. Not the
    whole envelope - the record's own position is what a citation needs, and the rest of it is a
    fold away."""
    return {'lsn': envelope['lsn'], 'lane': envelope['lane'],
            'event_hash': envelope['event_hash']}


def cost(calculation):
    """The queue's cost class for this job, and a crude size estimate beside it.

    The class is what the dispatcher orders by. The estimate is paths times grid points off the
    block completed by its declarations, where the last factor is a PROXY - the real grid needs the
    horizon the deal walk finds. A field the calculation does not declare counts as one, so a base
    valuation estimates 1, and a block naming no calculation is read as written, so `/describe`
    still answers it with the refusal.
    """
    name = calculation['Object']
    block = (declared_defaults(calculation_class(name), calculation)
             if name in mapping['Calculation']['types'] else calculation)
    grid = len(str(block.get('Time_Grid', '')).split()) or 1
    return {'class': COST_CLASS.get(name, HEAVY),
            'estimate': block.get('Batch_Size', 1) * block.get('Simulation_Batches', 1) * grid,
            'basis': 'Batch_Size x Simulation_Batches x Time_Grid segments - an estimate'}


def cost_class(context):
    """The queue's cost class of the calculation `context` loaded (`cost`)."""
    return cost(context.current_cfg.deals['Calculation'])['class']


def shape(table):
    """What a client renders a header and a pager from: how many rows a table has and what its
    columns are called (`rows_of`)."""
    rows, _, columns = rows_of(table)
    return {'rows': len(rows), 'columns': columns}


def rows_of(table):
    """`(rows, index, columns)` of a table - a frame's `data`, `index` and `columns`, an ndarray's
    own list labelled by neither, or a scalar as the single row it is."""
    frame = table.get('.DataFrame') if isinstance(table, dict) else None
    if frame is not None:
        return frame['data'], frame['index'], frame['columns']
    return (table if isinstance(table, list) else [table]), [], []


def plain(label):
    """A stored label or cell as `pandas` reads it: a wire tag the value it carries and a list a
    tuple, the entry of a MultiIndex it was."""
    if isinstance(label, list):
        return tuple(plain(part) for part in label)
    tagged = isinstance(label, dict) and len(label) == 1 and next(iter(label)).startswith('.')
    return next(iter(label.values())) if tagged else label


class PlanCache(utils.LRUCache):
    """The parsed job, kept under the name of its plan at its values, so EXECUTE can be plan plus
    values patch.

    What is cached is the PARSE - decoding a job document and building its Deals, Curves and
    DateLists - not the compile. A patch is a delta over the copy prepared, so `plan_id` names that
    copy: the content hash of its `plan_hash` and its `values_hash`, one structure prepared at two
    markets being two names.

    The entry is pristine and every read a deep copy, because an execute patches the market and a
    describe calls `reset` on every instrument, so two executes off one plan cannot contaminate
    each other. Bounded and least-recently-used: a plan is a parse, cheap to redo, and never the
    record of anything - the replay tuple is.
    """

    def put(self, context, plan_hash, values_hash):
        plan_id = content_hash({'plan_hash': plan_hash, 'values_hash': values_hash})
        super().put(plan_id, context)
        return plan_id

    def get(self, plan_id):
        kept = super().get(plan_id)
        if kept is None:
            return None
        cloned = kept.fork()
        cloned.current_cfg = deepcopy(kept.current_cfg)
        return cloned


def missing_factor(error):
    """The price factor a run failed for want of: its own `utils.MissingFactor`, or the one the
    refusal of a run that could not value a deal is raised from (`utils.missing_among`) - None
    where it failed for anything else."""
    cause = error if isinstance(error, utils.MissingFactor) else error.__cause__
    return cause.factor if isinstance(cause, utils.MissingFactor) else None


#: How many settled acts' results the store keeps, the least recently read dropped first: an act - a
#: tick, a quote, a set-up - is read by the caller it answered, and a ticking desk files one a beat.
ACTS = 64
#: How many runs of the book the store keeps the job documents of (`result_job`), likewise.
RAN = 64


class ComputeExecutor:
    """One worker thread over one priority queue ordered by cost class, and the result store it
    alone writes, each result under the hash of its job's replay tuple (the API overview's one
    compute lane): an identical submission coalesces onto it under the lock that enqueues, and a
    standing one landing on a run still in flight is promoted (`submit`) and attested when the
    numbers land (`finish`). A stored result holds the run's tables under `tables`, keyed by path.
    A result a replay tuple names is kept while the service runs, rows and marks citing it; one
    whose job states none is an act's - a tick, a quote, a set-up - read by the caller it answered,
    and the latest `ACTS` read are kept. Each keeps the lane and book its job was queued under,
    which a reader is admitted by (`kept_result`).
    """

    def __init__(self):
        self.results = {}
        # result_id -> `(lane, book)` its job was queued under, and the acts' ids, least recently
        # read first
        self.asked, self.acts = {}, OrderedDict()
        # result_id -> the STANDING submission that coalesced onto a run still in flight, held
        # until `finish` attests it
        self.standing = {}
        # result_id -> the job documents a run of the book loaded (`Job.ran`), for `result_job`
        self.ran = utils.LRUCache(RAN)
        # the recalc in flight per netting set, `{Reference: result_id}`, as `POST /book/xva`
        # queued it: the queue's, so a book served anew still reads it (`recalc_of`)
        self.xva_pending = {}
        self.lock = threading.Lock()
        # what a reader waiting on a result wakes on: each result filed (`filed`, `awaited`)
        self.filing = threading.Condition(self.lock)
        self.queue = queue.PriorityQueue()
        # arrival order breaks ties within a cost class, so the queue never compares two Jobs
        self.arrival = count()
        # `(monotonic stamp, note)` of the last live-spot attempt that REACHED the terminal and
        # failed, which the quotes this worker runs skip the terminal on (`live_spot_crosses`)
        self.spot_failure = (0.0, None)
        threading.Thread(target=self.work, daemon=True).start()

    def submit(self, job, cost):
        """File and enqueue `job` unless its `result_id` is already known, answering the status
        the caller sees - `queued`, or wherever an identical earlier submission got to. Every job is
        admitted here first, a refused seat filing nothing (spine.md's queue admission). A
        standing submission coalescing onto a run still in flight is promoted here, the one place
        seeing both, under the lock the worker files under - and never onto an `error`, whose run
        is never dequeued again.
        """
        # before this lock and never under it: `finish` takes this one and then the record's
        # writer, so a refusal appending its denial from inside would close the cycle
        spine.admit(job.lane, job.actor, job.book)
        with self.lock:
            if job.ran is not None and self.ran.get(job.result_id) is None:
                self.ran.put(job.result_id, job.ran)
            if job.result_id not in self.results:
                self.results[job.result_id] = {'status': 'queued'}
                self.asked[job.result_id] = job.lane, job.book
                if not job.replay:
                    self.acts[job.result_id] = None
                self.queue.put((cost, next(self.arrival), job, MARKING.get()))
            elif attests(job) and self.results[job.result_id]['status'] in ('queued', 'running'):
                # first standing declaration wins - one run, one attestation
                self.standing.setdefault(job.result_id, job)
            return self.results[job.result_id]['status']

    def result(self, result_id):
        """The result filed under `result_id`, None where none is kept - an act's now the most
        recently read."""
        with self.lock:
            if result_id in self.acts:
                self.acts.move_to_end(result_id)
            return self.results.get(result_id)

    def dropped(self, result_id):
        """`result_id` dropped from the store and everything kept beside it - under the lock."""
        for kept in (self.results, self.asked, self.acts):
            kept.pop(result_id, None)

    def filed(self, result_id, result):
        """`result` filed under `result_id`, and the settled acts read least recently dropped past
        `ACTS` - under the lock, every reader waiting on a result woken."""
        self.results[result_id] = result
        done = [act for act in self.acts if self.results[act]['status'] in ('done', 'error')]
        for act in done[:max(len(self.acts) - ACTS, 0)]:
            self.dropped(act)
        self.filing.notify_all()

    def awaited(self, result_id, seconds):
        """The result filed under `result_id` once it is done or failed, waited for at most
        `seconds` on the worker filing it; None where it has not settled by then."""
        def settled():
            return (self.results.get(result_id) or {}).get('status') in ('done', 'error')

        with self.filing:
            return self.results[result_id] if self.filing.wait_for(settled, seconds) else None

    def forget(self, result_id):
        """Drop a failed result so the next submission of it runs again: a diary refused for a
        declaration the record lacked re-runs the moment it is made, rather than answering the
        stale refusal until the book file moves. A done result is never dropped here."""
        with self.lock:
            if (self.results.get(result_id) or {}).get('status') == 'error':
                self.dropped(result_id)

    def note(self, result_id, **fields):
        """Add `fields` to a finished result from another thread - the standing lane's attestation
        of numbers the store already held - answering it as it stands; a result the store does not
        hold is left alone."""
        with self.lock:
            stored = self.results.get(result_id)
            if stored is not None:
                stored.update(fields)
            return stored

    def progressed(self, result_id, note, done=0, total=0):
        """Where the job running under `result_id` has got to, `{done, total, note}`, carried on
        its result as `progress` until the result it finishes with replaces it - a new dict, so a
        reader holding the last one never sees it move."""
        with self.lock:
            self.results[result_id] = {'status': 'running', 'progress': {
                'done': done, 'total': total, 'note': note}}

    def finish(self, job, result, canonical_result):
        """Attest a finished run where the record is owed one, and file it, in ONE step under one
        lock: a run whose attestation was refused has not acquired standing, so its numbers are
        never readable first, and a standing submission either lands before this and is attested
        here or finds the result `done` and attests on its own thread. The submission attested is
        the job this thread dequeued where it owes one, its document being the one that ran, else
        the promoted one. `canonical_result` is a callable, asked only where one is owed; a refusal
        leaves the store as it was. The lock order is this one then the record's writer."""
        with self.lock:
            owed = self.standing.pop(job.result_id, None)
            if owed is None or attests(job):
                owed = job
            if attests(owed):
                result['attested'] = attested(attest(owed, canonical_result()))
            self.filed(job.result_id, result)
            return result

    def work(self):
        """Run one job at a time, forever. A job that fails is a result like any other, so the
        thread survives it and the next job runs; a run that skipped what it could not price fails
        (`utils.run_whole`)."""
        while True:
            _, _, job, marked = self.queue.get()
            # the market write the submitter was admitted to, so a job writing the book files it
            MARKING.set(marked)
            with self.lock:
                self.results[job.result_id] = {'status': 'running'}
            try:
                _, out = utils.run_whole(job.context.run_job)
                # Stats is a flat dict of timings and counts, not a table - through `tables_of` it
                # would flatten into fake table paths
                result = dict(status='done', tables=tables_of(as_json(out['Results'])),
                              stats=as_json(out.get('Stats', {})), **job.replay)
                # attested for whichever submission of this tuple declared standing, which is not
                # always the one this thread dequeued
                self.finish(job, result, lambda: spine.result_of(out))
            except Exception as error:
                with self.lock:
                    # a run that produced nothing attests nothing, and the promotion goes with it
                    self.standing.pop(job.result_id, None)
                    self.filed(job.result_id, {'status': 'error', 'error': str(error),
                                               'missing': missing_factor(error)})
            self.queue.task_done()


#: How many passes a `mutate` gives its edit: outside the lock, re-run where the book moved
#: underneath, and the last one under the lock, so an edit that keeps losing to shorter ones lands.
REDOS = 3

#: How long after a write a second one may land on the same modification time - a clock tick, 15.6
#: ms on Windows' default timer - and on a filesystem stamping whole seconds, two of them.
TICK_NS, COARSE_TICK_NS = 16_000_000, 2_000_000_000


def ticked(stamp):
    """The time past which no second write lands on a file stamped `stamp`, in nanoseconds: a tick
    of the clock that stamped it, a whole-second stamp being a coarse filesystem's."""
    return stamp + (TICK_NS if stamp % 1_000_000_000 else COARSE_TICK_NS)

#: How often a read is tried, a tick apart, before the text in hand answers a reader - an outside
#: save caught in flight.
READS = 3


def write_file(path, content):
    """`content` - text, else bytes - written at `path` atomically: to a temporary beside it, then
    moved over it, so a reader meets the old file or the new one and never half of either. Text is
    utf-8 with its newlines as written. Every file the desk writes is written here; answers `path`.
    """
    temporary = path + '.tmp'
    with open(temporary, 'wb') as handle:
        handle.write(content.encode('utf-8') if isinstance(content, str) else content)
    os.replace(temporary, path)
    return path


class Book:
    """One live job document on disk - the FILE is the source of truth.

    The state MCP, the SPA and Excel meet in: a booking lands as a file write and every client sees
    it on its next read. The etag is a hash of the text, so a client polls one small GET; the text
    is read again where the file's stamp or size moved, and until a read lands a clock tick after
    the stamp, so an external edit is picked up however soon after a write it lands and a file
    standing still is not opened at all. Writes are atomic (write-temp-then-replace) in the file's
    own indent, and `mutate` holds the lock for its read and for its write and NEVER across the
    edit. A moved text is parsed once, the first reader after taking that parse and every other
    parsing anew, so an abandoned edit never reaches the cache.
    """

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self._cache = (None, 0, None, None)  # (stamp and size, read at, etag, last parsed text)
        self._named = None  # the book that text names
        # (text, its parse) where no reader has taken that parse yet: a moved text parsed once
        self._fresh = None
        # spine.platter() at which the deal tree in `self._cache` was last hydrated from the record
        self._platter = None
        self._verdict = (None, None)  # (etag, verdict) - the last validate of that text
        # the consolidated risk by `risk_etag`, and the book-alone vol risk a quote measures
        # against by `structures.book_risk`'s hash: a standing book pays one greeks run for each
        self.risk_cache = utils.LRUCache(8)
        self.vol_risk_cache = utils.LRUCache(16)
        # the connected refit of each market the book is valued on, by its hash, beside the lock
        # one run on it holds at a time (`quote_run`): a booking re-runs, it does not refit
        self.calibrations = utils.LRUCache(4)
        # the record's folds a booking or a read advances rather than re-walks (`spine.advancing`),
        # kept as long as the book is served
        self.folds = {}
        # the diary of each deal tree by `diary_etag` (`diary_of`), the explain's three runs by
        # what they read (`explaining`) and each marks job's day (`PnL.marked`)
        self.diaries, self.explains, self.days = utils.LRUCache(8), utils.LRUCache(8), {}
        # each file the book names parsed once per resolved path, shared by reference across every
        # context a request or worker builds over it (`book_context`)
        self.parses = utils.LRUCache(4)
        # the market a document prices on by `market_key` (pickled wire copy), what netting
        # sets' terms read in it (`terms_read`) by its `market_stamp` and the terms, and who
        # supplies the factors failed runs wanted (`suppliers`) by its key and the vocabulary's
        self.markets, self.sets, self.supplies = (utils.LRUCache(4) for _ in range(3))
        # what each read was last answered, `{read: (poll_key, answer)}`
        self.polls = {}
        # each pending quote file's row of `/book/quotes` by its path, with the stamp it was read at
        self.quotes = {}

    @staticmethod
    def text(path):
        """The text of the file at `path`, which its etag is the hash of. utf-8 is named on both
        sides, Windows' locale default misreading a non-ascii book, and newlines are translated
        so the etag is convention-independent."""
        with open(path, encoding='utf-8') as handle:
            return handle.read()

    def _current(self, strict=False):
        """The etag of the file as it stands. Its text is read where the stamp or the size moved,
        and again until a read lands a clock tick after the stamp - a second write inside one tick
        keeps it. A read that fails is tried again a tick later, and then the last text stands for
        a reader - an outside save caught in flight, which the next read heals - but never for a
        write (`strict`), nor past the time a save takes where the text will not parse."""
        now, stat = time.time_ns(), os.stat(self.path)
        key = (stat.st_mtime_ns, stat.st_size)
        if key != self._cache[0] or self._cache[1] < ticked(key[0]):
            for attempt in range(READS):
                try:
                    text = self.text(self.path)
                    if text != self._cache[3]:
                        # the parse is the check a save caught in flight fails, and the next read's
                        document = json.loads(text)
                        self._named, self._fresh = self.facts(document), (text, document)
                        self._cache = (None, 0, content_hash(text), text)
                        self._platter = None
                    self._cache = (key, now) + self._cache[2:]
                    break
                except (OSError, ValueError) as unread:
                    settled = isinstance(unread, ValueError) and now >= key[0] + COARSE_TICK_NS
                    if attempt < READS - 1:
                        time.sleep(TICK_NS / 1e9)
                    elif strict or settled or self._cache[3] is None:
                        raise
        if spine.configured():
            platter = spine.platter()
            if platter != self._platter:
                self._project(platter)
        return self._cache[2]

    def _project(self, platter):
        """Re-hydrate `Calc.Deals.Deals.Children` from the record onto `book.json` when the record
        moved, so the served book file is always a projection of the record."""
        text = self._cache[3]
        document = self._fresh[1] if self._fresh and self._fresh[0] is text else json.loads(text)
        if not isinstance(document, dict) or not isinstance(document.get('Calc'), dict):
            self._platter = platter
            return
        try:
            current = job_children(document)
        except ValueError:
            self._platter = platter
            return
        hydrated = spine.hydrate_deals(book_name(document), folds=self.folds, strict=False)
        if current != hydrated or 'Spine' in document:
            document['Calc']['Deals']['Deals']['Children'] = hydrated
            document.pop('Spine', None)
            written = json.dumps(document, indent=sniff_indent(text))
            write_file(self.path, written)
            stat = os.stat(self.path)
            self._cache = ((stat.st_mtime_ns, stat.st_size), time.time_ns(),
                           content_hash(written), written)
            self._named, self._fresh = self.facts(document), (written, document)
            self._verdict = (None, None)
        self._platter = platter

    def _read(self):
        etag = self._current()
        text, fresh, self._fresh = self._cache[3], self._fresh, None
        # the parse the moved text was checked with, where no reader has taken it, else a new one
        document = fresh[1] if fresh and fresh[0] is text else json.loads(text)
        job_children(document)  # a text that is no job is refused by name before it is read
        return document, etag

    def read(self):
        """`(wire document, etag)` - a fresh parse, safe for the caller to mutate."""
        with self.lock:
            return self._read()

    @staticmethod
    def facts(document):
        """The book a document names - what is asked of the text between its parses. A text that
        is no job names none."""
        job = isinstance(document, dict) and isinstance(document.get('Calc'), dict)
        return book_name(document) if job else None

    def named(self):
        """`(etag, book)` of the text as it stands (`facts`), with nothing parsed where it has not
        moved."""
        with self.lock:
            return self._current(), self._named

    def baseline(self, document, etag):
        """The WHOLE verdict the book already carries - every deal's messages and the factors it
        lacks - cached against the ETAG THE DOCUMENT WAS READ AT, a booking's before and after
        being the same walk where nothing has changed the file between them. Keyed by what the
        caller read rather than by what the file now says, an edit running outside the lock. It is
        the book before a change, which `deal_verdict` compares the book after it with, and a
        landing keeps that after-verdict here for the text it wrote (`_land`)."""
        if self._verdict[0] != etag:
            self._verdict = (etag, load(document).validate())
        return self._verdict[1]

    def mutate(self, edit):
        """Read-modify-write, the EDIT RUNNING OUTSIDE THE LOCK: `edit(document, etag)` returns
        `(write, outcome)`, a False first half leaving the file untouched. The lock is held for the
        read and for the write and nothing between, and the write lands only where the file still
        carries the etag the edit ran against, else the edit runs again on the document as it now
        stands - a booking landing mid-tick costs the tick one redo - its last pass `transact`, so
        an edit that keeps losing lands. An edit that appends before it writes takes `transact`.
        """
        for _ in range(REDOS - 1):
            with self.lock:
                document, etag = self._read()
            write, outcome = edit(document, etag)
            with self.lock:
                if not write or self._current(strict=True) == etag:
                    return self._land(document, etag, write, outcome)
        return self.transact(edit)

    def transact(self, edit):
        """Read-modify-write with the EDIT UNDER THE LOCK, one pass and no redo, for an edit that
        appends before it writes and so cannot run again on a document it did not append against
        (spine.md's acceptance). The lock is held for the whole act, so an edit with nothing to
        append, every edit with no home under it, keeps `mutate`.
        """
        with self.lock:
            self._current(strict=True)
            document, etag = self._read()
            return self._land(document, etag, *edit(document, etag))

    def _land(self, document, etag, write, outcome):
        """An edit's outcome, its document written where it asked for a write - under the lock -
        and `written` whether it was."""
        # the verdict the edit took, where the document it validated is the one being written
        validated = outcome.pop('_validated', None)
        target = outcome.pop('_hydrated_target', None)
        if not write:
            return dict(outcome, written=False, etag=etag)
        if spine.configured():
            # a market write files its trail, and answers where it stands as a declaration does
            trail = trailed(MARKING.get(), self._cache[3], document)
            outcome = dict(outcome, recorded={'lsn': trail['lsn']}) if trail else outcome
            hydrated = spine.hydrate_deals(book_name(document), folds=self.folds, strict=False)
            if job_children(document) != hydrated:
                document['Calc']['Deals']['Deals']['Children'] = hydrated
                validated = None
            document.pop('Spine', None)
            if target is not None:
                outcome = dict(outcome, deal_path=position_path(document, *target))
        text = json.dumps(document, indent=sniff_indent(self._cache[3]))
        write_file(self.path, text)
        # no stamp: the next read takes this text's stamp off the file, and a write after it
        self._cache, self._named = (None, 0, content_hash(text), text), self.facts(document)
        self._platter = spine.platter() if spine.configured() else None
        self._verdict = (self._cache[2], validated) if validated is not None else (None, None)
        return dict(outcome, written=True, etag=self._cache[2])


#: The live book: `DV_HOME/book.json` by default, another file where `DV_Service --book` names one,
#: and None under `--no-book`, where a /book verb reading or writing the file answers 404 and one
#: reading or declaring on the record alone still answers under a home (`recorded`).
BOOK = None
TICKER = None

#: The path of the desk's own book as `main` opened it, served again by `POST /book/open` naming
#: nothing; None under `--no-book`.
DESK = None

#: The folder under the home a document `POST /book/open` is handed is filed in and served from.
INBOX = 'inbox'


#: The one path no token is asked on: it carries a position and nothing else, and a browser's
#: event stream cannot send a header.
DOORBELL = '/spine/doorbell'


async def bearer(request: Request):
    """The seat a request is made by, off its bearer token where the deployment checks tokens
    (`spine.bearer`), set in the request's own context for `spine.actor` to answer - ASYNC, since a
    sync dependency sets it in a threadpool copy the endpoint never sees. A missing or bad token is
    a 401 in the verifier's words."""
    if request.url.path != DOORBELL:
        auth = request.headers.get('authorization')
        try:
            spine.REQUESTER.set(spine.bearer(auth))
        except spine.SpineRefused as refused:
            raise HTTPException(401, str(refused))
        scheme, _, token = (auth or '').partition(' ')
        spine.BEARER_TOKEN.set(
            token.strip() if scheme.lower() == 'bearer' and token.strip() else None)


async def read_session(request: Request):
    """Share one log handle, the book's advancing folds, a per-read memo, and the book's market
    cache across a GET request. Skips the streaming doorbell, which stays open across appends."""
    if request.method != 'GET' or request.url.path == DOORBELL or not spine.configured():
        yield
        return
    with spine.one_read(folds(), market_of):
        yield


app = FastAPI(title='derivus', version=__version__,
              dependencies=[Depends(bearer), Depends(read_session)])
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=['*'], allow_headers=['*'])
EXECUTOR = ComputeExecutor()
PLANS = PlanCache(32)


def queued(job, cost_class=COST_CLASS['BaseValuation']):
    """Submit `job` onto `EXECUTOR` in `cost_class` and answer `{result_id, status}`."""
    return {'result_id': job.result_id, 'status': EXECUTOR.submit(job, cost_class)}


@contextlib.contextmanager
def refusals(*extra):
    """A `ValueError` raised in the block - or one of the `extra` exception types - answered as the
    422 carrying its sentence, and a `KeyError` as the 422 naming the key nothing stated: a request
    or a book that does not say what a verb reads is refused by name, never a 500."""
    try:
        yield
    except KeyError as missing:
        raise HTTPException(422, '{} is not stated, and nothing is done without it'.format(missing))
    except (ValueError,) + extra as error:
        raise HTTPException(422, str(error))


def parsed(body):
    """The Context an endpoint works on: the posted document parsed, or a deep copy of the plan it
    names. Nothing downstream can tell the two apart, which is the whole point of `plan_id`."""
    if 'plan_id' in body:
        context = PLANS.get(body['plan_id'])
        if context is None:
            raise HTTPException(404, 'Unknown plan {}'.format(body['plan_id']))
        return context
    with refusals():
        return load(body)


def context_for(body):
    """`parsed(body)` for a verb that reads the job: one leaving a field its declarations require
    unstated (`Config.unstated`) is refused by name, nothing reading past it, where `/validate`,
    which reads `parsed`, names it among the rest."""
    context = parsed(body)
    unstated = context.current_cfg.unstated()
    if unstated:
        raise HTTPException(422, '; '.join(unstated))
    return context


#: Optional home-level desk identity file under `DV_HOME`: `{environment: {name, tone,
#: editable_market}, brand: {name, logo_url, accent}}`, served through `GET /schema`.
DESK_CONFIG = 'desk.json'


def desk_identity():
    """`{environment, brand}` for `GET /schema`, combining honest runtime defaults with optional
    `DV_HOME/desk.json` overrides so a client bank themes its workbench with zero rebuild."""
    follows = spine.follows()
    recorded = spine.configured()
    scratch = bool(recorded and not follows and os.path.isfile(
        os.path.join(spine.home(), 'shared_blobs')))
    if scratch:
        name, tone = 'SCRATCH', 'scratch'
    elif follows:
        name, tone = 'PROD', 'prod'
    elif recorded:
        name, tone = 'LOCAL', 'scratch'
    else:
        name, tone = 'LEGACY', 'legacy'
    saved = {}
    path = os.path.join(dv_home(), DESK_CONFIG)
    if os.path.isfile(path):
        try:
            loaded = json.loads(open(path, encoding='utf-8').read())
            if isinstance(loaded, dict):
                saved = loaded
        except (OSError, ValueError):
            pass
    env_in = saved.get('environment') if isinstance(saved.get('environment'), dict) else {}
    brand_in = saved.get('brand') if isinstance(saved.get('brand'), dict) else {}
    tone = str(env_in.get('tone') or tone)
    name = str(env_in.get('name') or name)
    editable = env_in.get('editable_market')
    if not isinstance(editable, bool):
        editable = tone.lower() not in ('prod', 'uat')
    return {
        'environment': {
            'name': name, 'tone': tone, 'follows': follows, 'editable_market': editable},
        'brand': {
            'name': str(brand_in.get('name') or 'derivus'),
            'logo_url': brand_in.get('logo_url') or None,
            'accent': brand_in.get('accent') or None}}


@app.get('/schema', summary='Every declaration a front end renders from')
def schema():
    """Every declaration in the engine, and the version that emitted them.

    What makes a front end thin: panels, tables and enums are rendered from the declarations rather
    than restated, so a new field or deal type reaches the UI by being declared on the class. An
    answer's keys are read under `Answer` as a field's are; on a desk keeping a record, whose seats
    are what acts, `Act` says what each act a seat's `may` names is called and does (`acts`).
    `environment` and `brand` carry the desk's identity and theming (`desk_identity`).
    `docs` is where the served documentation explains each of them, null where none is served
    (`documented`).
    """
    return dict(as_json(mapping), engine_version=__version__, docs=documented(), **desk_identity(),
                **({'Act': acts()} if spine.configured() else {}))


def documented(application=app):
    """`{answers, acts, types}` - where the documentation `application` serves under `/docs/`
    (`--docs`) puts the section of each key of an answer (`answers` and `#<answer>.<key>`), each
    act (`acts` and `#<act>`) and each field of a declared type (`types` by store, then the
    type's page in lower case and `#<field>` in lower case); None where none is served."""
    mounted = next((route.path for route in application.routes
                    if getattr(route, 'name', None) == 'docs'), None)
    if mounted is None:
        return None
    from derivus_docs import ConstructMarkdown

    root = mounted + '/'
    return {'answers': root + 'answers/', 'acts': root + 'acts/',
            'types': {path[-1] if path[0] == 'Configuration' else path[0]:
                      '{}json/{}/'.format(root, folder)
                      for path, folder, _ in ConstructMarkdown.JSON_STORES.values()}}


@app.get('/schema/job', summary='The job envelope, as a skeleton that loads')
def schema_job():
    """The ENVELOPE the declarations sit inside - the one piece of contract `/schema` cannot state.

    `/schema` describes what goes in each block; this describes where the blocks go: market data
    under `MergeMarketData.ExplicitMarketData` (or behind a `MarketDataFile` path), a deal as a
    `.Deal` token inside `Deals.Deals.Children[].Instrument`, nested by each node's `Children`.
    Post it to `/validate` or `/execute` unchanged and it loads, prices and validates clean.
    """
    return JOB_SKELETON


@app.post('/validate', summary='What would stop this job running')
def validate(job: dict):
    """What would stop this job running, verbatim from `cx.validate()` — the authoring messages of
    every deal in the book, the price factors it names that the market data has no block for, and
    what the `Calculation` block's declarations say against it. Answered inline: it runs nothing,
    prices nothing and never reaches the queue, and asks of the seat `job` names what the queue
    asks of a what-if (`spine.admit`) before it loads anything."""
    spine.admit(spine.CURIOSITY, job.get('actor'), book_name(job))
    return parsed(job).validate()


@app.post('/describe', summary='What the engine parsed, and what running it would cost')
def describe(job: dict):
    """What the engine made of this job without running any of it - `cx.describe()` verbatim - plus
    the dispatcher's own reading under `cost`, each price factor's process under `processes`
    (`factor_processes`) and each interpolated type's scheme under `interpolation`
    (`type_schemes`). Nothing here writes, so describing a job and then executing it reports
    exactly what executing it alone reports. The seat is admitted as `/validate` admits it, first.
    """
    spine.admit(spine.CURIOSITY, job.get('actor'), book_name(job))
    context = context_for(job)
    config = context.current_cfg
    return dict(as_json(context.describe()), cost=cost(config.deals['Calculation']),
                processes=factor_processes(config), interpolation=type_schemes(config.params))


def type_schemes(params):
    """`{factor type: scheme}` - what a factor of each interpolated type is built under where no
    `Price Factor Interpolation` rule names it: the section's default for the type resolved as the
    engine resolves it (`riskfactors.interpolation_scheme`), the scheme `curve_interpolation`
    resolves such a curve to."""
    defaults = params['Price Factor Interpolation'].modeldefaults
    return {kind: riskfactors.interpolation_scheme(defaults.get(kind))
            for kind in mapping['Interpolation_factor_map']}


def factor_processes(config):
    """`{price factor: process}` for every factor of `config`'s market the engine simulates,
    resolved as a run resolves it (`find_models`): the `Model Configuration` rule or default names
    a process, and its `Price Models` block, or the factor it implies off, parameterises it. Any
    other factor - the base currency's own rate among them - is static and absent.

    A read files nothing: what `find_models` logs on this thread for a factor left static is
    withheld from every handler (`utils.CapturedErrors`), every other thread's records passing."""
    factors = [utils.Factor(kind, tuple(name)) for kind, *name in map(
        utils.check_rate_name, config.params['Price Factors'])]
    with utils.CapturedErrors(withheld=True):
        models = config.find_models(factors)[0]
    return {utils.check_tuple_name(factor): model.type for model, factor in models.items()}


@app.post('/prepare', summary='Parse a job and name it by its plan')
def prepare(job: dict):
    """Parse the job and keep the parse under `plan_id`, the name of its plan at its values
    (`PlanCache`), beside its `plan_hash` and `values_hash`.

    `/execute` then takes `{"plan_id": ..., "Patch": {...}}` in place of the document, which is what
    a client streaming market values wants: the plan is sent once and a tick is a delta.

    The job is COMPILED against the record, exactly as `/execute` compiles it, so a plan named here
    and run there is one plan rather than two - once the seat is admitted as `/validate` admits it.
    """
    spine.admit(spine.CURIOSITY, job.get('actor'), book_name(job))
    job = spine.compiled_job(job, folds=folds())
    context = context_for(job)
    plan_hash, values_hash = context.plan_hash(), context.values_hash()
    return {'plan_id': PLANS.put(context, plan_hash, values_hash), 'plan_hash': plan_hash,
            'values_hash': values_hash, 'engine_version': __version__}


def lane_of(body):
    """The attestation lane this submission declared, checked, `curiosity` where it declares none
    - silence records nothing - or None where this box records nothing.

    Without a spine home the lane is ACCEPTED AND INERT, an unknown one included. Where a home is
    configured the lane is a decision the record will act on, so an unknown one refuses by name -
    `derivus_spine.verbs.check_lane` owns that refusal, the lanes being the record's vocabulary.
    """
    declared = body.get('lane', spine.CURIOSITY)
    if not spine.configured():
        return None
    return spine.check_lane(declared)


@app.post('/execute', summary='Submit a job, and get the id its numbers will be filed under')
def execute(job: dict):
    """Submit a job - a document or a `plan_id` - optionally over a values `Patch`, a delta exactly
    as `patch_market` takes it, applied before the hashes are taken, in the `lane` it declares:
    `telemetry | curiosity | standing`, `curiosity` where it declares none, inert without a spine
    home.

    Answers `{result_id, status}`, plus `attested` on the one path that can answer it here - a
    standing run whose numbers this box had already computed; otherwise the worker attests at
    completion and the block arrives with the numbers at `/results/{result_id}`. A STANDING run
    posts its DOCUMENT, the job its attestation carries, and one naming a `plan_id` - a parse,
    which `Context.save_json` does not round-trip - refuses with the remedy.
    """
    return executed(job, book_name(job))


def executed(job, book):
    """`/execute`'s act, the queue admitting the job over `book` - the job's own, or the book the
    marks a close is valued at belong to - before anything is compiled or loaded, so a seat the
    queue refuses costs this box nothing."""
    lane, evidence = lane_of(job), None
    spine.admit(lane, job.get('actor'), book)
    # the PLAN is terms plus the observations the record holds, so what runs and what an auditor
    # recompiles are one document. Without a home this is the document as posted
    job = spine.compiled_job(job, folds=folds())
    context = context_for(job)
    context.patch_market(job.get('Patch', {}))
    stamp = replay(context)
    if lane == spine.STANDING:
        if 'plan_id' in job:
            raise HTTPException(422, 'a standing run is attested from the job document itself, '
                                     'and a plan_id names a prepared copy rather than the '
                                     'document - send the job itself, or run it in the curiosity '
                                     'lane, which records nothing')
        evidence = evidence_for(job, context)
    submitted = Job(content_hash(stamp), context, stamp, lane, evidence, job.get('actor'), book)
    answer = queued(submitted, cost_class(context))
    # a standing run whose numbers already exist still attests - the lane is about standing rather
    # than arithmetic. One that coalesced onto a queued or running run was promoted in `submit`
    if attests(submitted) and answer['status'] == 'done':
        stored = EXECUTOR.result(submitted.result_id)
        answer['attested'] = attested(attest(submitted, spine.result_stored(stored)))
        EXECUTOR.note(submitted.result_id, attested=answer['attested'])
    return answer


#: What a read of a result the store does not keep is told (`ComputeExecutor`).
NOT_KEPT = ('result {} is not kept here: the results of the latest {} acts - a tick, a quote, a '
            'set-up - are kept and of every other run while the service runs, so ask for it again')


def kept_result(result_id, actor):
    """The result filed under `result_id`, the seat the read names or proves (`spine.reader`)
    admitted as the queue admitted its job (`spine.admit`) - a read naming none on a desk checking
    no token is answered - or the 404 saying it is not kept."""
    result = EXECUTOR.result(result_id)
    if result is None:
        raise HTTPException(404, NOT_KEPT.format(result_id, ACTS))
    seat = spine.reader(actor) if spine.configured() else None
    if seat is not None:
        lane, book = EXECUTOR.asked.get(result_id, (None, None))
        spine.admit(lane, seat, book)
    return result


@app.get('/results/{result_id}', summary='Status, the replay tuple, and the shape of each table')
def results(result_id: str, actor: str = None):
    """`queued` / `running` while it waits, then the run's summary: the replay tuple its numbers
    reproduce from and every table it produced by its row count and column labels, never a cell,
    which `/results/{result_id}/{table}` pages; a failed run carries the message and `missing`, the
    price factor it failed for want of (`missing_factor`); a job publishing its own progress
    carries it under `progress` while it runs (`ComputeExecutor.progressed`). The seat reading is
    admitted as its job was, and a result not kept is a 404 (`kept_result`).
    """
    result = kept_result(result_id, actor)
    tables = result.get('tables')
    return result if tables is None else dict(
        result, tables={name: shape(table) for name, table in tables.items()})


def merged_section(name, filed, stated):
    """The market section `name` a file holds as `filed` with a job's own `stated` laid over it,
    entry by entry as `Config.merge_section` merges a load's - the correlations by pair and a
    `ModelParams` section by factor - in the wire form both are written in."""
    if not (filed and stated):
        return stated or filed
    if name == 'Correlations':
        return dict(filed, **{rate: dict(filed.get(rate) or {}, **rows)
                              for rate, rows in stated.items()})
    if '.ModelParams' in stated and '.ModelParams' in filed:
        filed, stated = filed['.ModelParams'], stated['.ModelParams']
        return {'.ModelParams': {part: dict(filed.get(part) or {}, **(stated.get(part) or {}))
                                 for part in dict(filed, **stated)}}
    return dict(filed, **stated)


def standalone(document):
    """`document` standing alone: the market data file it names read and laid under its own
    explicit market (`merged_section`), and named no more, so the document loads as it did with
    nothing beside it but the calendar it names."""
    merge = document['Calc'].get('MergeMarketData') or {}
    if not merge.get('MarketDataFile'):
        return document
    filed = json.loads(Context().digest(merge['MarketDataFile'])[0]).get('MarketData', {})
    stated = merge.get('ExplicitMarketData') or {}
    market = {name: merged_section(name, filed.get(name), stated.get(name))
              for name in dict(filed, **stated)}
    return dict(document, Calc=dict(document['Calc'], MergeMarketData=dict(
        merge, MarketDataFile='', ExplicitMarketData=market)))


@app.get('/results/{result_id}/job', summary='The job a run of the book loaded, standing alone')
def result_job(result_id: str, actor: str = None):
    """`{result_id, jobs}` - the job documents the run filed under `result_id` loaded, in the
    order it ran them: a valuation of the book or a credit charge asked of it, or one netting set's
    XVA recalc, whose set with a margin period of risk runs twice and reads its FVA off the second
    (`xva_results`). Each is the job as it ran - compiled from the record, the calculation policy
    and the collateral balances written in (`priced`) - and stands alone (`standalone`), so loaded
    into the engine with nothing else it prices the result's numbers. 404 for a run whose job this
    service holds none of: a job a seat posted whole is its own document already, and the latest
    `RAN` runs' are kept."""
    kept_result(result_id, actor)
    ran = EXECUTOR.ran.get(result_id)
    if ran is None:
        raise HTTPException(404, 'the job of result {} is not kept here: the job documents of the '
                                 'latest {} runs of the book are kept, so run it again to have '
                                 'its job'.format(result_id, RAN))
    return {'result_id': result_id, 'jobs': [standalone(job) for job in ran]}


@app.get('/results/{result_id}/{table:path}', summary='One table of a finished run, paged')
def table(result_id: str, table: str, offset: int = 0, limit: int = None, width: int = None,
          format: str = None, actor: str = None):
    """One table, a page at a time: `rows` is the whole table's count, `data` is the rows from
    `offset` on, `limit` caps how many of them travel and `width` how many leading columns, which
    `columns` then names. The default is the whole table. `format=csv` answers the same page as
    the file `DataFrame.to_csv` writes, every number at full precision, an attachment named by
    the table and the run.

    The name is the path `/results/{result_id}` published, so a table inside a group is fetched as
    `cashflows/ZAR`. An offset past the end is an empty page, not an error.
    """
    result = kept_result(result_id, actor)
    if table not in result.get('tables', {}):
        raise HTTPException(404, 'Unknown table {} of result {}'.format(table, result_id))
    found = result['tables'][table]
    rows, index, _ = rows_of(found)
    end = len(rows) if limit is None else offset + limit
    page = dict(shape(found), name=table, offset=offset,
                index=index[offset:end], data=rows[offset:end])
    if width is not None:
        page.update(columns=page['columns'][:width], data=[
            row[:width] if isinstance(row, list) else row for row in page['data']])
    if format != 'csv':
        return page
    frame = pd.DataFrame(list(plain(page['data'])), index=list(plain(page['index'])) or None,
                         columns=list(plain(page['columns'])) or None)
    return Response(frame.to_csv(), media_type='text/csv', headers={
        'Content-Disposition': 'attachment; filename="{}.{}.csv"'.format(
            table.replace('/', '_'), result_id[:12])})


def live_book():
    if BOOK is None:
        raise HTTPException(404, 'this desk serves no book, so there is nothing here to read or '
                                 'write until whoever runs the desk serves one')
    return BOOK


def folds():
    """The pairs the served book keeps the record's folds advanced in, or None where no book is
    served, which folds from the newest seed (`spine.advancing`)."""
    return None if BOOK is None else BOOK.folds


def settled(path):
    """`(modified, bytes)` of a file the service itself writes at `path`, `()` where there is none,
    and None inside a clock tick of its last write, when a second write can still land on the same
    stamp (`Book._current`)."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return ()
    return (stat.st_mtime_ns, stat.st_size) if time.time_ns() >= ticked(stat.st_mtime_ns) else None


def poll_key(live, *own):
    """What a poll of the book `live` is keyed on before anything is parsed or opened:
    `(etag, book, stamps, platter, day)` - the text's hash and the book it names (`Book.named`),
    each of the service's `own` files with its stamp (`settled`), where the record stands
    (`spine.platter`) and today. A file the book names is read-only, so the text names its content.
    None while one of `own` is inside a tick of its last write."""
    etag, book = live.named()
    stamps = tuple((path, settled(path)) for path in own)
    if any(stamp is None for _, stamp in stamps):
        return None
    return etag, book, stamps, spine.platter(), time.strftime('%Y-%m-%d')


def polled(live, read, answer, *own):
    """`answer(document, etag)` for the book `live` as it stands, kept on it (`Book.polls`) as
    `read`'s one entry beside its `poll_key` over `own`, so a poll with nothing moved is a lookup.
    An answer is kept only where the key it was asked under still stands once it is worked out,
    and none that could not be worked out yet (None)."""
    key = poll_key(live, *own)
    last, kept = live.polls.get(read, (None, None))
    if key is None or key != last:
        kept = answer(*live.read())
        if kept is not None and key is not None and key == poll_key(live, *own):
            live.polls[read] = key, kept
    return kept


@app.get('/book', summary='The live job document this service serves')
def book():
    """The book, whole and in wire form, with the etag naming its current state. A client renders
    the document and then polls only the etag question - re-fetching when it moves - so a deal
    booked by any other client appears within a poll tick."""
    live = live_book()
    document, etag = live.read()
    answer = {'document': document, 'etag': etag, 'path': live.path}
    folder, name = os.path.split(os.path.abspath(live.path))
    if folder == os.path.abspath(os.path.join(dv_home(), INBOX)):
        answer['opened'] = name
    return dict(answer, lsn=spine.head()[0]) if spine.configured() else answer


@app.get('/book/document', summary='The served book as the file it is')
def book_document():
    """The served book's file byte for byte, an attachment under its own name: the desk's own, or
    the copy a document was opened as with every edit made to it. `GET /book`'s etag is the hash
    of this text."""
    live = live_book()
    live.read()
    return FileResponse(live.path, media_type='application/json',
                        filename=os.path.basename(live.path))


@app.post('/book/open', summary="Serve a document from another system as the book, or the desk's "
                                'own again')
def book_open(request: dict):
    """`{name, document}` files `document` in the home's inbox under the base name of `name` and
    serves that copy as the book, so every book verb works on it and an edit lands on the copy;
    `{name}` serves the copy already filed under that name, and `{}` the desk's own book again.
    Each open is a new `Book`. Answers the served file and its etag, and `replaced`, the etag of
    the copy a document was filed over, where it filed over another text - broken or not, and
    null where that copy would not read as text, which no etag was ever served for.

    A desk that records refuses before anything is written or served: its book is the record's
    fold, and an amendment to a document from another system would append facts about it."""
    global BOOK
    if spine.configured():
        raise Refusal(422, 'this desk keeps a record and its book is what the record holds, so a '
                           'document from another system is not opened here: open it on a desk '
                           'that keeps no record', 'recorded')
    over = ()
    if 'name' not in request:
        if DESK is None:
            raise HTTPException(404, 'this desk has no book of its own to go back to, so the '
                                     'document opened stays served')
        path = DESK
    else:
        name = os.path.join(INBOX, os.path.basename(request['name']))
        path = os.path.join(dv_home(), name)
        if 'document' in request:
            with refusals():  # a document that is no job is refused before it is filed
                job_children(request['document'])
            if os.path.isfile(path):
                # the copy this files over by the hash of its text, unparsed: a broken copy is
                # replaced all the same, and one that is no text had no etag to name
                try:
                    over = (content_hash(Book.text(path)),)
                except ValueError:
                    over = (None,)
            write_desk_file(name, request['document'])
        if not os.path.isfile(path):
            raise HTTPException(404, 'nothing is filed under {} on this desk'.format(
                os.path.basename(path)))
    # read before it is served, so a document that is no job leaves the book served standing
    served = Book(path)
    with refusals():
        answer = {'path': path, 'etag': served.read()[1]}
    if over and over[0] != answer['etag']:
        answer['replaced'] = over[0]
    BOOK = served
    return answer


def booked_node(deal):
    """A booked deal as the NODE a job document holds: `{'Instrument': {'.Deal': fields}}` with
    `Children` hanging off the node beside `Instrument`.

    A structure IS its legs, so `/book/quote` books a container and everything under it as one
    trade. A composed deal keeps them written INTO the container here; `splice_deal` is what lifts
    them onto the node it appends, which is where the engine walks them.
    """
    return deal if 'Instrument' in deal else {'Instrument': {'.Deal': deal}}


def deal_references(node):
    """Every `Reference` in a booked subtree: the deal itself, then each leg under it. What the
    verdict has to read - a container whose LEG is misauthored is a refused booking, not a
    booking whose container had nothing said about it."""
    return [each['Instrument']['.Deal'].get('Reference') for _, each in walk([node])]


def newly_said(verdict, references, baseline):
    """Every AUTHORING message a change newly says, against `baseline` - the same walk taken before
    it: every message against the CHANGED deals, and every deal key the book did not already carry
    a message about - a `Reference`, or the `#position` a node that never became a deal is keyed
    by, which is how a misspelt `Object` is caught at all.

    The market-data half is `deal_verdict`'s, because only a WRITE is refused for what the book
    lacks; the dependency walk exists to answer that instead, and runs this half alone.
    """
    said = [reference for reference in references if reference in verdict['deals']]
    said += [key for key in sorted(verdict['deals'])
             if key not in baseline['deals'] and key not in said]
    return [message for key in said for message in verdict['deals'][key]]


def deal_verdict(document, references, deal_path, baseline):
    """The validate-before-write verdict on a document a change has already landed on:
    `(write, outcome, context)`, written iff nothing is newly said against `baseline`
    (`newly_said`) and no factor is newly lacked, `context` the document loaded as it was
    validated, whose hashes a ticket is taken over (spine.md's booking)."""
    context = load(document)
    verdict = context.validate()
    refused = newly_said(verdict, references, baseline)
    refused += ['no market data for {}'.format(name)
                for name in sorted(set(verdict['factors']) - set(baseline['factors']))]
    if refused:
        return False, {'written': False, 'refused': refused, 'validate': verdict}, context
    return True, {'written': True, 'deal_path': deal_path, 'validate': verdict}, context


def deal_edit(document, deal, parent_reference, baseline):
    """One deal or one whole structured subtree spliced into a wire document (`splice_deal`), and
    `deal_verdict` read off the whole document against `baseline`: the one edit a booking, an
    acceptance and the candidate of a what-if or a solve land through."""
    deal_path = splice_deal(document, instrument_of(booked_node(deal)), parent_reference)
    node = deal_at(document, deal_path)
    return deal_verdict(document, deal_references(node), deal_path, baseline)


def quote_edit(document, pending, baseline):
    """`deal_edit` for a quote's trade as its acceptance books it: the mirror of the pending deal
    under the quote's netting set, the spot model it pinned merged in the same write and the
    document loaded again with it."""
    quoted = pending['quote']
    written, outcome, context = deal_edit(document, structures.mirror(pending['deal']),
                                          quoted.get('netting_set'), baseline)
    models = quoted.get('valuation_configuration')
    if written and models:
        structures.pin_models(document, pending['deal'], models)
        outcome, context = dict(outcome, valuation_configuration=models), load(document)
    return written, outcome, context


# ------------------------------------------------------------------------------------------------
# The book file's writers, under a spine. Every function below answers `{}` where no home is
# configured, which is what makes the edge bit-identical without one.

def priced(document, runs=None):
    """The book as it PRICES: the file with what the record holds written in - every position at
    its net, every print the declared sources order, and where it `runs` as a calculation that
    reads one the balance of every collateralised set and the `calculation` policy's block over
    the file's own - and the file as it stands where no home is configured. This is the book's
    OFFICIAL compile, the one that reads that policy: a job a seat posts whole is compiled without
    it. A read never refuses a print nobody ordered, so the compile is not strict; a balance in an
    asset the book carries no spot for refuses it all the same."""
    return spine.compiled_job(document, strict=False, runs=runs, folds=folds(), market=market_of,
                              official=True)


def enclosing_set(document, deal_path):
    """The `NettingCollateralSet` a deal sits inside, walking outward from its parent, or None.

    A CLIENT IS A NETTING SET - the counterparty and the CSA live on it - so this is where a fill's
    two reference fields come from. Walking outward rather than reading the immediate parent lets a
    trade booked inside a sub-container still name the set it belongs to.
    """
    return next((node['Instrument']['.Deal'] for _, node in
                 reversed(ancestors(document, deal_path)) if is_set(node)), None)


def held_structure(document, deal_path):
    """The path of the outermost structure above `deal_path` the record holds a position in, or
    None. A structure held whole is ONE instrument, its legs inside its own terms."""
    held = None
    for path, node in ancestors(document, deal_path):
        if is_set(node):
            continue
        if held is None:
            held = {row['instrument'] for row in spine.positions_of(
                book_name(document), folds=folds()) if row['quantity']}
        if spine.instrument_address(node) in held:
            return path
    return None


def placed(portfolio, book):
    """Where a booking in `book` sits: the `portfolio` it names, else the book itself - refused by
    name where the path has an empty segment or a top node other than the book."""
    segments = portfolio.split('/') if portfolio else []
    if book is not None and segments and ('' in segments or not spine.under(portfolio, book)):
        named = [segment for segment in segments if segment]
        raise spine.SpineRefused(
            'this booking names portfolio {!r}, and a portfolio is a path of named segments whose '
            'top node is the book it is booked in, {!r}, where its permissions are granted - post '
            '{!r}'.format(portfolio, book, '/'.join(named if named[:1] == [book] else [book] + named)))
    return portfolio or book


def declared_agreement(agreement):
    """The agreement the record declares under `agreement`, or the refusal naming those it does."""
    declared = dict((row['agreement'], row) for row in spine.agreements())
    if agreement not in declared:
        raise spine.SpineRefused(
            'this booking names agreement {!r} and the record declares {} - an agreement is '
            'declared before anything is booked under it, by the seat that keeps the legal '
            'documents'.format(agreement, ', '.join(sorted(declared)) or 'none'))
    return declared[agreement]


def spine_fill(document, deal_path, quantity, execution_reference, actor=None, agreement=None,
               portfolio=None, price=None, price_currency=None, plan=None, terms=None, quote=None,
               once=False, value_date=None):
    """Append the `fill` for a booking at `deal_path`, after the verdict and before the file is
    written, and answer what the record now says (`spine.book`); `{}` with no home. Its quantity,
    execution reference and netting set with a counterparty - the declared `agreement`'s where it
    names one - refuse by name where missing, as does a leg booked into a structure the record
    holds whole (spine.md's booking). `portfolio` is where it sits (`placed`), `price` per unit in
    `price_currency` crossed at the book's spots (`consideration`), `value_date` the day that
    settles; `plan` and `terms` are its ticket's (`ticket_terms`), `quote` an acceptance's filed in
    the same act, and `once` answers a fill already standing under its key."""
    if not spine.configured():
        return {}
    book = book_name(document)
    portfolio = placed(portfolio, book)
    counterparty = None if agreement is None else declared_agreement(agreement)['entity']
    node = enclosing_set(document, deal_path)
    if node is None:
        raise spine.SpineRefused(
            'this booking sits at {} with no NettingCollateralSet above it, and a fill carries a '
            'counterparty and a netting set on the row: book it under the client\'s set - that is '
            'where the counterparty and the CSA are declared, and it is the unit the CVA is '
            'projected over'.format(deal_path))
    if agreement is not None and node.get('Reference') != agreement:
        raise spine.SpineRefused(
            'this booking names agreement {!r} and sits under the netting set {!r}: the set is '
            'the agreement\'s materialisation in the book, so book it under the set of that '
            'name'.format(agreement, node.get('Reference')))
    counterparty = counterparty or set_terms(node)[0]
    if not counterparty:
        raise spine.SpineRefused(
            'the netting set {!r} names no counterparty in its Credit_Support_Amounts, and a fill '
            'carries one: declare the counterparty on the set, then book'.format(
                node.get('Reference')))
    if quantity is None:
        raise spine.SpineRefused(
            'this booking declares no quantity, and a fill is a SIGNED quantity of the instrument: '
            'state `quantity` with the sign the desk takes - a position is the sum of its fills, '
            'never stated')
    if not execution_reference:
        raise spine.SpineRefused(
            'this booking declares no execution_reference, and a fill body must carry one: it is '
            'what makes a retry the same fact by construction and two legitimately identical clips '
            'two facts by construction - post the venue exec id or the ticket id')
    parent = deal_path.rsplit('/', 1)[0] if '/' in str(deal_path) else None
    if parent and not is_set(deal_at(document, parent)):
        before = deepcopy(document)
        remove_deal(before, deal_path)
        holder = held_structure(before, deal_path)
        if holder is not None:
            structure = deal_at(before, holder)['Instrument']['.Deal']
            raise spine.SpineRefused(
                'this booking sits in {} {!r}, which the record holds as a position: a structure '
                'held whole carries its legs as its terms, so a leg booked into it would move the '
                'instrument that position is in - book the leg under its netting set, or close the '
                'structure and book it again with the leg'.format(
                    structure.get('Object'), structure.get('Reference')))
    currency, rate = consideration(document, price, price_currency)
    return spine.book(
        instrument_of(deal_at(document, deal_path)), quantity, counterparty,
        node.get('Reference'), execution_reference, actor_name=actor, book_name=book, price=price,
        currency=currency, rate=rate, agreement=agreement, portfolio=portfolio, plan=plan,
        terms=terms, quote=quote, once=once, folds=folds(), value_date=value_date)


def spine_amendment(document, deal_path, before, actor=None, plan=None, terms=None):
    """Append the `amendment` linking the terms `before` to those at `deal_path`, ticketed over
    `plan` and routed on `terms` as a fill is (`spine.amend`); `{}` with no home."""
    if not spine.configured():
        return {}
    return spine.amend(before, instrument_of(deal_at(document, deal_path)), actor_name=actor,
                       book_name=book_name(document), plan=plan, terms=terms, folds=folds())


def deal_expiry(deal):
    """The last day `deal` or a leg of it settles, expires or matures, or None where nothing on it
    names one - read off its type's own declarations (`schema.tenor_fields`), so a forward's
    settlement is its tenor. The terms as written, nothing compiled."""
    days = []
    for block in [deal] + [child['Instrument']['.Deal'] for child in deal.get('Children') or []]:
        cls = deal_class(block.get('Object'))
        days += [structures.timestamp(day) for *_, day in settlement_days(
            block, tenor_fields(cls) if cls else []) if day is not None]
    return max(days, default=None)


def deal_size(market, base, deal):
    """`{currency: amount}`, the most `deal` deals in each currency it states one in, read off what
    its type declares SA-CCR reads (`schema.Exposure`), the largest of several - a container's the
    largest of its children's, never its own terms. An amount is its field's, an FX trade's other
    side too as SA-CCR reads it (`Exposure.against`), a table's its largest `sized` cell, units' at
    today's price of one where `market` states that as one number, in the price's currency
    (CRE52.36), and a strip's times its rows dated on or after `base` (`per`, CRE52.37(4)); a
    digital paying cash its amount in the currency its settlement states (`Exposure.pays`), the
    deal's own where that is blank; amounts fixed today are the cash their settlements state
    (`schema.Cash`). Empty where the type declares none."""
    def sized(field, value):
        # every amount `field` declares in `value`: itself, or its sub-fields' or its rows' cells
        if holds(field) and isinstance(value, dict):
            return [cell for sub in field.parts for cell in sized(sub, value.get(sub.name))]
        if field.parts and isinstance(value, list):
            return [cell for row in value for column in field.parts
                    for cell in sized(column, read_row(field.parts, row).get(column.name))]
        return [abs(value)] if field.sized and isinstance(value, (int, float)) else []

    cls = deal_class(deal.get('Object'))
    terms, stated = EXPOSURES.get(deal.get('Object')), []
    if deal.get('Children'):
        stated = [item for child in deal['Children']
                  for item in deal_size(market, base, instrument_of(child)).items()]
    elif terms is not None:
        declared = declared_fields(cls)
        fields = declared_block(declared.values(), deal)

        def paid_in(cash):
            # the currency a settlement states, the deal's own where that is blank
            return fields.get(cash.currency or 'Currency') or fields.get('Currency')

        for part in terms:
            if part.amount is None:
                stated += [(paid_in(cash), fields.get(cash.amount))
                           for *_, cash in declared_settlements(cls) if cash.amount]
                continue
            rows = fields.get(part.per)
            times = sum(structures.timestamp(row[0]) >= base for row in (
                rows if isinstance(rows, list) else [])) if part.per else 1
            amount = max(sized(declared[part.amount], fields.get(part.amount)), default=0.0)
            if part.pays(fields) == 'cash':
                stated += [(paid_in(cash), times * amount) for *_, cash in declared_settlements(cls)]
                continue
            if not part.priced(fields):
                # an FX trade is the larger of its two sides (CRE52.35)
                stated += [(fields.get(part.currency), times * amount),
                           (fields.get(part.underlying), times * (part.against(fields, amount) or 0.0))]
                continue
            named = part.price or part.underlying
            unit = (market.get('Price Factors') or {}).get('{}.{}'.format(
                declared_factors(cls)[named][0], fields.get(named))) or {}
            if isinstance(unit.get('Spot'), (int, float)):
                stated.append((unit.get('Currency'), times * amount * unit['Spot']))
    size = {}
    for currency, amount in stated:
        if currency and isinstance(amount, (int, float)) and abs(amount) > size.get(currency, 0.0):
            size[currency] = abs(amount)
    return size


def ticket_terms(document, deal, values_hash, quantity=1.0, struck=None):
    """What a tiers policy is handed about a ticket, `{notional_in, tenor_years, values_hash}`
    (spine.md's tiers): `deal_size` at `quantity`'s magnitude, never below `struck`, the notional
    a quote was struck on, in each amount's own currency and crossed at the book's spots into
    every other it can value, the largest in each; and the SA-CCR years from the base date to the
    day `deal` expires (`deal_expiry`), null where it names none."""
    market = market_of(document)
    base = pd.Timestamp(spine.base_day(document))
    scale = abs(quantity) if isinstance(quantity, (int, float)) else 0.0
    notional_in, size = {}, deal_size(market, base, deal)
    for currency, amount in (struck or {}).items():
        size[currency] = max(size.get(currency, 0.0), amount)
    rates = [name.split('.', 1)[1] for name in market.get('Price Factors') or {}
             if name.startswith('FxRate.')]
    # every currency's price in each rate's, the market walked once per rate (`engine_spot`'s read)
    crosses = {other: utils.quoted_crosses(market['Price Factors'], other) for other in rates}
    for currency, amount in size.items():
        for other in [currency] + rates:
            crossed = scale * amount * (
                1.0 if other == currency else crosses[other].get(currency, math.nan))
            if math.isfinite(crossed) and crossed > notional_in.get(other, 0.0):
                notional_in[other] = crossed
    expires = deal_expiry(deal)
    return {'notional_in': notional_in, 'values_hash': values_hash,
            'tenor_years': None if expires is None else SACCR.year_fraction(
                base, (expires - base).days)}


def with_agreement(document, reference):
    """Splice the declared agreement `reference`'s `NettingCollateralSet` into `document` in
    sorted agreement order (matching `spine.hydrate_deals`) when absent; True if spliced."""
    if (reference is None or not spine.configured()
            or reference in structures.netting_set_references(document)):
        return False
    terms = next((row['terms'] for row in spine.agreements() if row['agreement'] == reference),
                 None)
    if terms is not None:
        children = job_children(document)
        node = {'Instrument': {'.Deal': dict(terms)}, 'Children': []}
        at = next((i for i, child in enumerate(children)
                   if (child['Instrument']['.Deal'].get('Reference') or '') > reference),
                  len(children))
        children.insert(at, node)
        return True
    return False


def position_path(document, instrument, agreement):
    """The `deal_path` of `instrument` under `agreement` in the hydrated `document`, or None if
    closed out (net zero)."""
    for set_path, set_node in netting_sets(document):
        if set_node['Instrument']['.Deal'].get('Reference') != agreement:
            continue
        for idx, child in enumerate(set_node.get('Children', ())):
            if spine.instrument_address(child) == instrument:
                return '{}/{}'.format(set_path, idx)
    return None


def expected_reference(document, request):
    """Refuse a positional path that no longer holds the deal the client named in `reference`."""
    if 'reference' in request:
        found = deal_at(document, request['deal_path'])['Instrument']['.Deal'].get('Reference')
        if found != request['reference']:
            raise ValueError('deal_path {!r} holds {!r}, not {!r} - the book moved under the '
                             'path, so read it again for where that deal stands now'.format(
                                 request['deal_path'], found, request['reference']))


@app.post('/book/deals', summary='Book, amend or delete one deal - validated, then written '
                                 'atomically')
def book_deals(request: dict):
    """`{action: 'add', deal, parent_reference?, agreement?}`, `{action: 'amend', deal_path,
    fields}` or `{action: 'delete', deal_path}`, with `reference?` naming the deal the client read
    at `deal_path`: one deal or a container with its `Children` booked, `fields` merged into a
    deal, or (on a legacy desk without a record) a deal removed - validated whole and written only
    where nothing is newly said (`deal_verdict`), answering a `Booking`. A refusal answers
    `{written: false, refused}` and touches nothing.

    Under a spine home `add` files a ticketed `fill` (requiring a declared agreement, `quantity`
    and `execution_reference`) and `amend` a restrike before re-hydrating the book projection;
    `delete` is refused (a position closes by booking an offsetting fill). A trade or restrike
    sent again answers `{written: false, booked: {lsn, deal_path}}`; one no tier admits writes
    nothing.
    """
    action = request.get('action', 'add')
    if action not in ('add', 'amend', 'delete'):
        raise HTTPException(422, 'action must be add, amend or delete, not {!r}'.format(action))
    if action == 'delete' and spine.configured():
        raise HTTPException(
            422, 'a trade on the record is never deleted - book an offsetting fill to close or '
                 'cancel it')
    if action != 'delete':
        seated('amendment' if action == 'amend' else 'fill', request.get('actor'))
    if action == 'add' and not isinstance(request.get('deal'), dict):
        raise HTTPException(422, 'a booking is a deal - post it under `deal`')

    def edit(document, etag):
        if action == 'delete':
            expected_reference(document, request)
            removed = remove_deal(document, request['deal_path'])
            return True, {'written': True,
                          'deleted': removed['Instrument']['.Deal'].get('Reference')}
        if action == 'amend':
            expected_reference(document, request)
            baseline = live_book().baseline(document, etag)
            node = deal_at(document, request['deal_path'])
            named = str(dict(node['Instrument']['.Deal'], **request['fields']).get('Object'))
            declared = declared_fields(deal_class(named))
            refused = declared and stated_messages(named, declared.values(), {
                key: None for key in request['fields'] if key not in declared})
            if refused:
                return False, {'written': False, 'refused': refused, 'validate': baseline}
            held = (spine.configured() and held_structure(document, request['deal_path'])
                    or request['deal_path'])
            before = deepcopy(instrument_of(deal_at(document, held)))
            node['Instrument']['.Deal'].update(request['fields'])
            written, outcome, context = deal_verdict(
                document, [node['Instrument']['.Deal'].get('Reference')], request['deal_path'],
                baseline)
            if not written or not spine.configured():
                return written, dict(outcome, _validated=outcome['validate'])
            terms = ticket_terms(document, instrument_of(deal_at(document, held)),
                                 context.values_hash())
            restruck = spine_amendment(document, held, before, request.get('actor'),
                                       context.plan_hash(), terms)
            if 'refused' in restruck:
                return False, dict(restruck, written=False)
            if 'booked' in restruck:
                return False, dict(
                    outcome, written=False,
                    booked={'lsn': restruck['booked']['lsn'], 'deal_path': held},
                    note='this restrike is already on the record at LSN {} - nothing is '
                         'filed'.format(restruck['booked']['lsn']))
            agreement = (enclosing_set(document, held) or {}).get('Reference')
            return True, dict(
                outcome, _validated=outcome['validate'],
                _hydrated_target=(spine.instrument_address(deal_at(document, held)), agreement),
                **restruck)
        # action == 'add'
        parent, agreement = request.get('parent_reference'), request.get('agreement')
        spliced = False
        if spine.configured():
            agreement = agreement or parent
            if agreement is None:
                raise spine.SpineRefused(
                    'this booking names no agreement - declare an agreement first and name it '
                    'under agreement or parent_reference')
            declared_agreement(agreement)
            if parent and parent != agreement:
                raise spine.SpineRefused(
                    'parent_reference {!r} is not the materialisation of agreement {!r}'.format(
                        parent, agreement))
            spliced = with_agreement(document, agreement)
            parent = parent or agreement
        baseline = load(document).validate() if spliced else live_book().baseline(document, etag)
        written, outcome, context = deal_edit(document, request['deal'], parent, baseline)
        if not written:
            return False, outcome
        outcome = dict(outcome, _validated=outcome['validate'])
        if not spine.configured():
            return True, outcome
        inst_addr = spine.instrument_address(deal_at(document, outcome['deal_path']))
        filled = spine_fill(
            document, outcome['deal_path'], request.get('quantity'),
            request.get('execution_reference'), request.get('actor'), agreement,
            request.get('portfolio'), request.get('price'), request.get('price_currency'),
            context.plan_hash(), ticket_terms(
                document, instrument_of(deal_at(document, outcome['deal_path'])),
                context.values_hash(), request.get('quantity')), once=True,
            value_date=request.get('value_date'))
        if 'refused' in filled:
            return False, dict(filled, written=False)
        if 'booked' in filled:
            hydrated = dict(document, Calc=dict(document['Calc'], Deals=dict(
                document['Calc']['Deals'], Deals={
                    'Children': spine.hydrate_deals(book_name(document), folds=folds())})))
            existing = position_path(hydrated, filled['booked']['instrument'], agreement)
            return False, dict(
                outcome, written=False, deal_path=existing,
                booked={'lsn': filled['booked']['lsn'], 'deal_path': existing},
                note='execution {!r} is on the record at LSN {} - nothing is '
                     'filed'.format(request.get('execution_reference'), filled['booked']['lsn']))
        return True, dict(outcome, _hydrated_target=(inst_addr, agreement), **filled)

    live = live_book()
    with refusals():
        return (live.transact if spine.configured() else live.mutate)(edit)


def with_overrides(document, overrides):
    """`calculation_overrides` merged into the book's `Calculation` block IN PLACE, judged against
    the calculation's OWN declarations (`judge_calculation`).

    The class judged is the one the MERGED block names, so an override switching `Object` is read
    against the calculation it switches to. `Object` is the type token rather than a field of the
    type, so it is the one key judged by naming a calculation.
    """
    calculation = dict(document['Calc']['Calculation'], **overrides)
    judge_calculation(calculation, overrides)
    document['Calc']['Calculation'] = calculation


#: What a what-if says where the quote it prices pins a deal type the book holds to a spot model
#: other than the book's own for it (`pin_notes`).
REPINNED = ("the quote pins {0} to {1}, where the book prices it {2}: the run with the candidate "
            "re-marks the book's {3} standing {0} under {1} as well, so the change in the book's "
            "total is not the candidate's alone")
#: ... and where its run lists vega, what each type it prices under a spot model shows.
FITTED_VEGA = ('every {0} in the run, {1} of them, is priced under {2} and shows no vega to the '
               "volatility surface: a fitted spot model reads nothing off the surface's quotes")


def held_deals(document):
    """Each deal's terms `document` holds and does not ignore, however deep in what holds it."""
    return [node['Instrument']['.Deal'] for _, node in walk_job_deals(
        document, lambda node: not ignored(node)) if not ignored(node)]


def spot_models(document):
    """`{deal type: (spot model, count)}` - each deal type `document` holds and does not ignore
    (`held_deals`), the spot model the book pins the type to, None where it pins none
    (`structures.pinned_model`), and how many trades of the type it holds."""
    market, held = market_of(document), Counter(
        block.get('Object') for block in held_deals(document))
    return {kind: (structures.pinned_model(market, kind), count) for kind, count in held.items()}


def pin_notes(standing, pinned, document):
    """`[sentence]` a what-if over `document` answers beside its run: for each deal type `pinned`,
    the quote's pins, puts on another spot model than the book's `standing` (`spot_models`) where
    the book holds the type, that the run re-marks the book's trades of it too (`REPINNED`); and
    where the run lists vega, each type it prices under a spot model showing none
    (`FITTED_VEGA`)."""
    notes = [REPINNED.format(kind, entry['SpotModel'], 'under ' + standing[kind][0]
                             if standing[kind][0] else 'lognormal, pinning no spot model',
                             standing[kind][1])
             for kind, entry in pinned.items()
             if kind in standing and entry.get('SpotModel') != standing[kind][0]]
    if document['Calc']['Calculation'].get('Greeks') in ('First', 'All'):
        notes += [FITTED_VEGA.format(kind, count, model)
                  for kind, (model, count) in spot_models(document).items() if model]
    return notes


@app.post('/book/price', summary='Price the book, with an optional candidate deal - writes nothing')
def book_price(request: dict):
    """The what-if verb: `{deal?, parent_reference?, quote_id?, calculation_overrides?,
    xva_increment?, deal_path?, reference?}` prices the book plus an optional candidate on a copy
    and answers `{result_id, status}` as `/execute` does, in the curiosity lane; the file never
    moves. `quote_id` names a quote's pending trade as its acceptance would book it (`quote_edit`),
    `calculation_overrides` merge into the calculation as its declarations judge them
    (`with_overrides`), and `xva_increment` answers under `stats.Increment` what the candidate - or
    the trade the book holds at `deal_path`, `reference` naming the deal read there - does to its
    netting set's CVA, FVA, peaks and credit limits (`xva_pair`, `IncrementJob`, `limits_against`).
    Beside a what-if asking no increment `notes` says, where the quote it prices pins a deal type
    the book holds to another spot model than the book's, that the run re-marks those trades too,
    and where it lists vega, that a type priced under a spot model shows none (`pin_notes`).

    Refused 422: an override its calculation does not declare, a quote already booked, a candidate
    the booking would refuse in the booking's own words, a `deal` beside a `quote_id`, and a
    `deal_path` beside a candidate or without `xva_increment`.
    """
    live = live_book()
    document, etag = live.read()
    if request.get('deal') is not None and request.get('quote_id'):
        raise HTTPException(422, 'a what-if prices ONE candidate - a `deal`, or the `quote_id` '
                                 'whose pending trade it prices - and this request names both')
    pending = book_quote_pending(request['quote_id']) if request.get('quote_id') else None
    if pending and pending.get('booked'):
        raise HTTPException(422, 'quote {} is booked at {} - a what-if of it would price a second '
                                 'one beside it: ask of the trade the book holds, by its '
                                 '`deal_path`'.format(request['quote_id'],
                                                      pending['booked']['deal_path']))
    parent = pending['quote'].get('netting_set') if pending else request.get('parent_reference')
    candidate = pending is not None or request.get('deal') is not None
    baseline = live.baseline(document, etag) if candidate else None
    overrides, increment = request.get('calculation_overrides') or {}, request.get('xva_increment')
    document = priced(document, 'CreditMonteCarlo' if increment else overrides.get('Object'))
    pinned = (pending['quote'].get('valuation_configuration') if pending else None) or {}
    standing = spot_models(document) if pinned and not increment else {}
    deal_path = request.get('deal_path')
    with refusals():
        if deal_path is not None:
            if candidate or not increment:
                raise ValueError(
                    'a `deal_path` names a trade the book already holds, for the XVA increment of '
                    'it: ask for that increment, naming no `deal` or `quote_id`, which name a '
                    'candidate')
            expected_reference(document, request)
        if candidate:
            if with_agreement(document, parent):
                baseline = load(document).validate()
            written, outcome, _ = quote_edit(document, pending, baseline) if pending else deal_edit(
                document, request['deal'], parent, baseline)
            if not written:
                raise HTTPException(422, '; '.join(outcome['refused']))
            deal_path = outcome['deal_path']
        with_overrides(document, overrides)
        jobs, terms = xva_pair(document, deal_path) if increment else ([document], None)
    notes = [] if increment else pin_notes(standing, pinned, document)
    answer = what_if(jobs, request.get('actor'), book_name(document), terms)
    return dict(answer, notes=notes) if notes else answer


def what_if(jobs, actor, book, terms=None):
    """`jobs` queued in the curiosity lane under the seat `actor` over `book`, filed under the
    replay tuple of the first - with an XVA increment's `terms`, of each pair's plans
    (`IncrementJob`) - so the same dials asked of the book by any verb are one run."""
    run = load(jobs[0])
    contexts, stamp = [run], replay(run)
    if terms is not None:
        # the jobs are one market and one calculation, so each after the first moves the plan alone
        contexts += [load(job) for job in jobs[1:]]
        plans = [context.plan_hash() for context in contexts]
        limits = limits_against(terms)
        run, stamp = IncrementJob(contexts, terms, limits), dict(
            {'with': dict(stamp, **funding_plan(plans[0::2])),
             'without': dict(stamp, plan_hash=plans[1], **funding_plan(plans[1::2]))},
            **({'limits': content_hash(limits)} if limits else {}))
    return queued(Job(content_hash(stamp), run, stamp, spine.CURIOSITY, actor=actor, book=book,
                      ran=jobs), cost_class(contexts[0]))


#: The desk's own named calculations in `DV_HOME` beside its book, `{"calculations": {name: block}}`
#: - this workstation's, never the book's and never the record's.
CALCULATIONS_FILE = 'calculations.json'


def read_calculations():
    """`{name: Calculation block}` - what this workstation saved, empty where it saved nothing,
    and a damaged file refused by name (`desk_file`)."""
    with refusals():
        return desk_file(CALCULATIONS_FILE, {'calculations': {}},
                         'saved calculations')['calculations']


@app.get('/calculations', summary="The desk's own named calculations")
def calculations():
    """Every calculation this workstation keeps under a name - a credit Monte Carlo at another path
    count, a PFE grid, a base valuation with Greeks - as the `Calculation` block it states: `Object`
    names the type and every other key is one of that type's declared fields. What a block does not
    state is the book's own at run time, the date and the currency among them."""
    return {'calculations': read_calculations()}


@app.post('/calculations', summary='Save one named calculation, or remove it')
def save_calculation(request: dict):
    """`{name, calculation}` - the block kept under `name` in the desk's own file, a null
    `calculation` removing it. The block is judged against its own type's declarations before
    anything is written (`judge_calculation`), and a judged block is a normal answer, `{written:
    false, refused: [...]}` with the file untouched, because the next move is to fix what it names.
    Local to this workstation: the book and the record never move."""
    name = str(request.get('name') or '').strip()
    if not name:
        raise HTTPException(422, 'a calculation is saved under a name - name it')
    with DESK_LOCK:
        saved = read_calculations()
        calculation = request.get('calculation')
        if calculation is None:
            saved.pop(name, None)
        else:
            try:
                judge_calculation(calculation, calculation)
            except ValueError as error:
                return {'written': False, 'name': name, 'refused': [str(error)]}
            saved[name] = calculation
        write_desk_file(CALCULATIONS_FILE, {'calculations': saved})
    return {'written': True, 'name': name, 'calculations': saved}


@app.post('/calculations/run', summary='Run the live book under one named calculation')
def run_calculation(request: dict):
    """`{name, deal_path?, actor?}` - the live book priced under the calculation saved as `name`:
    its block merged over the book's own `Calculation` exactly as `/book/price` merges overrides,
    so the same dials asked for either way are ONE run, and the deal tree narrowed to the node at
    `deal_path` where one is named - a netting set, a structure, one trade. The book file never
    moves and the lane is curiosity, so nothing is recorded. Answers `{result_id, status,
    document}`, `document` the job the run prices."""
    saved = read_calculations()
    name = request.get('name')
    if name not in saved:
        raise HTTPException(422, 'no calculation is saved as {!r} - this workstation keeps '
                                 '{}'.format(name, ', '.join(sorted(saved)) or 'none'))
    document = priced(live_book().read()[0], saved[name].get('Object'))
    with refusals():
        with_overrides(document, saved[name])
        if request.get('deal_path') is not None:
            document = around(document, deal_at(document, request['deal_path']))
    return dict(what_if([document], request.get('actor'), book_name(document)), document=document)


def as_of():
    """When a projection or a risk vector was computed, or a quote given, as one ISO stamp - what a
    blotter shows beside a number to say how old it is. Milliseconds, not seconds: two recalcs of
    one set can land inside the same second, and the stamp is the ordering key the mosaic is read
    by. The service's own clock with the offset it runs at, so a reader on another clock can
    compare it and an age measured across a change of offset stays true.
    """
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')


def risk_etag(document):
    """What a consolidated risk run READS, hashed - the cache key, and the etag the answer carries.

    The whole `Calc`, which names the files it reads (`stamp`). Anything less serves another
    book's vector: a rolled `Base_Date` over an unmoved deal tree is a different risk.
    """
    return stamp(document)


def priced_paths(children, under=''):
    """`{Reference: deal_path}` for the nodes `children` lists that price - the rows a valuation
    reports under their parent, whose own path and a slash is `under`. A reference that is not
    unique maps to None rather than to one of the nodes it could name, because the positional path
    is the identity and guessing it mis-labels a row."""
    found = {}
    for position, node in enumerate(children):
        if not ignored(node):
            reference = node['Instrument']['.Deal'].get('Reference')
            found[reference] = None if reference in found else under + str(position)
    return found


def greek_rows(frame):
    """The gradient frame flattened, AGGREGATED across the whole book.

    `Greeks_First` is indexed by `(Rate, Tenor, Tenor2, Tenor3)` and carries one column per
    reporting node plus a `Value` column holding the factor's own level, so the consolidated risk
    is the sum across every column but that one.

    The index is padded to three coordinates whatever the factor's depth, and the depth is read
    back PER FACTOR rather than per row - a curve's front point is a tenor of 0.0 and would
    otherwise trim to nothing and read as a spot. So an all-zero factor carries no `tenor` key at
    all, and one with any non-zero coordinate carries the list out to its own last used one.

    Each row is also read per the move its factor's class declares (`read_per`).
    """
    table = as_json(frame)['.DataFrame']
    columns = [position for position, name in enumerate(table['columns']) if name != 'Value']
    level = table['columns'].index('Value') if 'Value' in table['columns'] else None
    depth = {}
    for index in table['index']:
        used = [position for position, value in enumerate(index[1:], 1) if value]
        depth[index[0]] = max(depth.get(index[0], 0), used[-1] if used else 0)
    rows = []
    for index, data in zip(table['index'], table['data']):
        row = {'factor': str(index[0])}
        if depth[index[0]]:
            row['tenor'] = list(index[1:1 + depth[index[0]]])
        row['value'] = float(sum(data[position] or 0.0 for position in columns))
        row['level'] = None if level is None or data[level] is None else float(data[level])
        rows.append(read_per(row, factor_move(row['factor'])))
    return rows


def factor_move(factor):
    """`(size, relative, words)`: the move `factor`'s risk is read per, its class's `risk_move` -
    None, per unit, for a type no class declares and for a leaf one of its type's own fields names:
    a parameter of a surface stating parameters, which is no vol."""
    name = utils.check_rate_name(factor)
    kind = getattr(riskfactors, name[0], None)
    if name[-1] in {field.name for field in getattr(kind, 'fields', ())}:
        return None
    return getattr(kind, 'risk_move', None)


def quote_move(block):
    """The move a quote of `block` is read per: a vol point where the family fitting it writes a
    surface, whose quotes are in the surface's own units (0.12 for 12 vols); None, per unit as
    quoted, for any other family - a rate's quote is in percent, a spread's in basis points."""
    kind = utils.check_rate_name(block)[0]
    family = next((one for one in bootstrappers.FAMILIES if one.market_factor_type == kind), None)
    move = family and getattr(riskfactors, family.__name__).risk_move
    return move if move is riskfactors.VOL_POINT else None


def read_per(row, move):
    """`row` with `risk`, the report-currency change for `move` - `value` times its size, times the
    `level` where the move is relative to it - and `per`, its words; per unit where it is None."""
    size, relative, words = move or (1.0, False, 'per unit')
    level = row['level'] if relative else 1.0
    return dict(row, risk=None if level is None else row['value'] * size * level, per=words)


def quote_blocks(market, universe):
    """The blocks of `market`'s `Market Prices` a risk run refits: every block writing a factor the
    book reads, and every block one of those stands on - a curve discounting on another is one
    system with it, so the other's quotes move the book too. A block the book reaches through
    nothing is left out, so a market file carrying a few hundred fitted names refits the ones this
    book prices."""
    return bootstrappers.bootstrap_precedents(
        market, bootstrappers.bootstrap_writers(market['Market Prices'], set(universe)))


def connected_run(run, blocks, universe, carried):
    """`(context, output)`: `run` valued with its `blocks` refitted, `carried` saying of each one
    whose family declares `Quote_Sensitivity` whether it is on, so one backward leaves `dV/dq` on
    every carried quote beside `dV/dtheta` on every factor. The switch is worth zero forward, so
    the marks are the book's own whichever blocks carry it."""
    # only the path down to `Market Prices` is written, so the rest of the market is shared
    merged = run['Calc']['MergeMarketData']
    quoted = dict(run, Calc=dict(run['Calc'], MergeMarketData=dict(
        merged, ExplicitMarketData=dict(merged['ExplicitMarketData'], **{'Market Prices': {
            name: dict(block, instrument=dict(block['instrument'], Quote_Sensitivity=carried[name]))
            if name in carried else block for name, block in sorted(blocks.items())}}))))
    context = load(quoted)
    context.current_cfg.bootstrap(wanted=universe)
    return context, utils.run_whole(context.run_job)[1]


def calibrated(run, blocks, universe, loaded):
    """`(context, output, note)`: `run` valued with every block that can carry a quote derivative
    carrying one (`connected_run`), and the sentence naming each block read on its factors instead.
    WHERE THAT REFUSES, the book is valued on its factors as written (`loaded`), so one that will
    not price refuses as it would anywhere, and the blocks are switched on one at a time, each that
    refuses - a forward outright, a fit off stationarity - refitted with the switch off and named."""
    declared = mapping['MarketPrices']['types']
    switched = [name for name in blocks
                if 'Quote_Sensitivity' in declared.get(utils.check_rate_name(name)[0], {})]
    refused, failed = {}, None
    try:
        context, output = connected_run(run, blocks, universe, dict.fromkeys(switched, 'Yes'))
    except Exception as refusal:
        context, output, carried, failed = loaded, utils.run_whole(loaded.run_job)[1], [], refusal
        for name in switched:
            try:
                context, output = connected_run(run, blocks, universe, {
                    other: 'Yes' if other in carried or other == name else 'No'
                    for other in switched})
                carried.append(name)
            except Exception as refusal:
                refused[name] = refusal
    said = ['{} is read on its factors: its refit with Quote_Sensitivity on refused - {}'.format(
        name, refusal) for name, refusal in refused.items()]
    if failed is not None and not switched:
        said.append('the quotes this book is built from did not refit, so its risk is read on the '
                    'factors alone: {}'.format(failed))
    # a family nobody configured fits nothing and says so only in a log, so the answer says it
    silent = [name for name in switched
              if name not in refused and name not in context.current_cfg.quote_leaves]
    if silent:
        said.append('{} published no quote derivative - no Bootstrapper Configuration entry fits '
                    'the family - so what they build is read on its factors'.format(
                        ', '.join(silent)))
    return context, output, '; '.join(said) or None


def quote_run(run):
    """`(output, quotes, quoted, note)`: `run` valued with the book's own quotes CONNECTED - the
    blocks its factors are built from refitted with `Quote_Sensitivity` on (`calibrated`), its risk
    read in the quotes as quoted (`quote_rows`) - and `note` naming each block read on its factors
    instead, and why.

    THE REFIT IS THE MARKET'S, NOT THE BOOK'S: kept on the live book (`Book.calibrations`) by the
    hash of all a fit reads - the market and the digests of the files it loaded, the calendar its
    benchmarks roll on among them - and the blocks refitted, a later run over that market - a
    booking, a second reader - values its own deals on it, one at a time from a zero gradient."""
    loaded = load(run)
    prices = loaded.current_cfg.params['Market Prices']
    universe = set(loaded.current_cfg.factor_universe()['resolved']) if prices else set()
    blocks = sorted(quote_blocks(loaded.current_cfg.params, universe))
    if not blocks:
        return utils.run_whole(loaded.run_job)[1], [], [], None
    key = content_hash({'market': stamp(run, 'MergeMarketData'),
                        'files': loaded.current_cfg.files, 'blocks': blocks})
    kept = BOOK and BOOK.calibrations.get(key)
    if kept:
        context, note, lock = kept
        with lock:
            context.current_cfg.deals = loaded.current_cfg.deals
            for _, leaves in context.current_cfg.quote_leaves.values():
                for leaf in leaves if isinstance(leaves, (list, tuple)) else [leaves]:
                    leaf.grad = None
            output = utils.run_whole(context.run_job)[1]
            return (output,) + quote_rows(context.current_cfg) + (note,)
    context, output, note = calibrated(
        run, as_json({name: prices[name] for name in blocks}), universe, loaded)
    # read before it is kept, as a run on the kept refit resets what this one left on its quotes
    answer = (output,) + quote_rows(context.current_cfg) + (note,)
    if BOOK:
        BOOK.calibrations.put(key, (context, note, threading.Lock()))
    return answer


def quote_rows(config):
    """`(rows, factors)`: `{block, quote, value, level, risk, per}` per quote a bootstrap left
    connected - the derivative, the quote it is taken at and the derivative read per the quote's
    natural move (`quote_move`) - and the factors those rows stand for. A coupled set
    publishes ONE leaf under every member's name, its quotes prefixed by the block each came off,
    so a leaf is read once and each row filed under its own block; a leaf the book never reached
    carries no gradient and no row."""
    def flat(tensors):
        return [value for one in tensors for value in one.detach().cpu().reshape(-1).tolist()]

    leaves = {}
    for block, (descriptors, leaf) in config.quote_leaves.items():
        leaves.setdefault(id(leaf), (descriptors, leaf, []))[2].append(block)
    rows = []
    for descriptors, leaf, blocks in leaves.values():
        leaf = list(leaf) if isinstance(leaf, (list, tuple)) else [leaf]
        if any(one.grad is None for one in leaf):
            continue
        for descriptor, value, level in zip(descriptors, flat([one.grad for one in leaf]),
                                            flat(leaf)):
            named = next((name for name in blocks if descriptor.startswith(name + ': ')), None)
            rows.append(read_per({'block': named or blocks[0],
                                  'quote': descriptor[len(named) + 2:] if named else descriptor,
                                  'value': value, 'level': level}, quote_move(named or blocks[0])))
    return rows, sorted(map(utils.check_tuple_name, config.calibrated_factors))


def quoted_pair(factors, currency, base):
    """`(base, quote)`: `currency` and the book's `base` in the order the market quotes them - the
    order its `FXVol.BASE.QUOTE` surfaces chain them, a surface of the pair or a chain through a
    third - and None where no surface orders them."""
    legs = [name.split('.')[1:] for name in factors
            if name.startswith('FXVol.') and name.count('.') == 2]
    for start, end in ((currency, base), (base, currency)):
        reached = [start]
        for at in reached:
            if at == end:
                return start, end
            reached.extend(quote for left, quote in legs if left == at and quote not in reached)
    return None


def read_on_pairs(greeks, market):
    """`(pairs, vegas)`: each FX spot's row of `greeks` on its pair as the market quotes it
    (`quoted_pair`) - an `FxRate` being its currency priced in the base, a pair quoting the base
    first reads the reciprocal, whose 1% is minus 1% of the rate to first order exactly - as the
    factor reads where no surface orders the pair; and per vol surface on moneyness and expiry,
    each expiry's vega, its nodes summed."""
    factors, base = market['Price Factors'], structures.base_currency(market)
    pairs, vegas = [], {}
    for row in greeks:
        name = utils.check_rate_name(row['factor'])
        if name[0] == 'FxRate' and 'tenor' not in row and row['level'] and name[1] != base:
            pair = quoted_pair(factors, name[1], base)
            turned = {} if pair is None or pair[0] != base else {
                'level': 1.0 / row['level'], 'value': -row['value'] * row['level'] ** 2,
                'risk': -row['risk']}
            pairs.append(dict(row, pair=pair and ''.join(pair), **turned))
        elif (issubclass(getattr(riskfactors, name[0], object), riskfactors.Factor2D)
              and row['per'] == riskfactors.VOL_POINT[2] and len(row.get('tenor', ())) == 2):
            vegas.setdefault((row['factor'], row['tenor'][1]), []).append(row['risk'])
    return pairs, [{'surface': surface, 'expiry': expiry, 'vega': sum(risks)}
                   for (surface, expiry), risks in sorted(vegas.items())]


def consolidated_risk(document):
    """`RiskView` less the seat's positions: ONE base valuation with `Greeks: 'First'` over the
    book as it stands, in its own Context, the `mtm` frame's rows riding the gradient's forward
    pass - `per_deal` its top-level rows and `in_sets` those one level inside a top-level netting
    set - the risk in quote space where the book's factors are built from quotes (`quote_run`),
    and the spots and vol surfaces read on their pairs and expiries (`read_on_pairs`). A book
    holding nothing live never reaches a run."""
    run = dict(document, Calc=dict(document['Calc'], Calculation=dict(
        document['Calc']['Calculation'], Object='BaseValuation', Greeks='First')))
    answer = {'as_of': as_of(), 'currency': structures.reporting_currency(document),
              'mtm': 0.0, 'per_deal': [], 'in_sets': [], 'greeks': [], 'quotes': [],
              'quoted': [], 'quote_note': None, 'pairs': [], 'vegas': []}
    if not live_deals(job_children(run)):
        return answer

    out, answer['quotes'], answer['quoted'], answer['quote_note'] = quote_run(run)
    children = job_children(document)
    paths, sets = priced_paths(children), {}
    # a row naming a top-level set is a trade the set holds - after the set's own row - and
    # anything deeper is a leg inside one of them
    for row in PnL.mtm_rows(as_json(out['Results']['mtm'])):
        reference, value = row['Reference'], float(row['Value'] or 0.0)
        if row['top']:
            at = paths.get(reference)
            answer['per_deal'].append({'reference': reference, 'deal_path': at, 'value': value})
            answer['mtm'] += value
            if row['Object'] == 'NettingCollateralSet':
                sets[reference] = {} if at is None else priced_paths(
                    children[int(at)].get('Children', []), at + '/')
        elif row['Parent'] in sets:
            answer['in_sets'].append({'reference': reference,
                                      'deal_path': sets[row['Parent']].get(reference),
                                      'value': value})
    gradient = out['Results'].get('Greeks_First')
    answer['greeks'] = [] if gradient is None else greek_rows(gradient)
    answer['pairs'], answer['vegas'] = read_on_pairs(answer['greeks'], market_of(document))
    calendars = answer['pairs'] and load(document)
    for row in answer['pairs']:
        row['spot_date'] = row['pair'] and spot_day(document, calendars, row['pair'])
    return answer


def marked_positions(document, risk):
    """One row per position the record holds at a quantity on a deal the book file holds,
    `{deal_path, portfolio, agreement, quantity, unit, value}`: `unit` the deal's mark in `risk` per
    unit of its terms as written, its share among the positions on it (`PnL.per_unit`), and `value`
    the position's, both null where the deal has no mark or nets to nothing. None held where no
    home is configured."""
    if not spine.configured():
        return []
    rows = [row for row in spine.positions_of(book_name(document), folds=folds())
            if row['quantity']]
    nets, held = spine.nets(rows), held_at(document, {row['instrument'] for row in rows})
    marks = {row['deal_path']: row['value'] for row in risk['per_deal'] + risk['in_sets']}
    answer = []
    for row in rows:
        key = (row['instrument'], row['agreement'])
        path = held[key][0]['deal_path'] if key in held else None
        unit = None if path is None or marks.get(path) is None else PnL.per_unit(marks[path], nets[key])
        answer.append({'deal_path': path, 'portfolio': row['portfolio'],
                       'agreement': row['agreement'], 'quantity': row['quantity'],
                       'unit': unit, 'value': None if unit is None else unit * row['quantity']})
    return answer


@app.get('/book/risk', summary="The book's consolidated risk - every counterparty at once")
def book_risk(actor: str = None):
    """The consolidated view's feed: the book's mark and its whole-book gradient, in one answer.

    Counterparties do not matter here - the greeks are aggregated over the entire book and there is
    nothing to slice by; the per-set reading is `/book/xva`.

    Under a home the seat `actor` is asked the queue's question for a what-if first - `validate`
    over the book or a node under it - and a refusal is a 422 in the record's own words. Kept on
    the live `Book` twice: under the poll's key (`polled`), so a poll with nothing moved compiles
    and hashes nothing, and under `etag`, a hash of everything the run reads, so a frame or an
    edit that moves none of it runs nothing. A blotter polls this on the same beat it polls
    `/book`; a miss over a market already read values
    on the refit kept by its hash (`quote_run`). An empty book answers zeros without running
    anything; a book that will not price answers 422 naming the cause and caches nothing.

    `mtm` is the sum of `per_deal`, one row per top-level trade, and `in_sets` the same row for
    each trade a top-level netting set holds, inside its set's value; `greeks` is `{factor, tenor?,
    value, level, risk, per}` flattened off the gradient frame, trimmed at the last non-zero
    coordinate - `value` per unit of the factor at `level`, `risk` the same per the move `per`
    names; `quotes` is `{block, quote, value, level, risk, per}` per quote the book's factors are
    built from, `value` per unit of the quote as quoted, `quoted` the factors those rows stand for
    and `quote_note` names each block read on its factors instead, and why. `pairs` is each FX
    spot's greek on its pair as the market quotes it and `vegas` each vol surface's vega per expiry
    (`read_on_pairs`). `per_position` is each position's own mark (`marked_positions`), those the
    seat `actor` sees (`spine.visible`).
    """
    live = live_book()
    # before the cache: a warm answer served to a seat the cold one refuses is no admission
    spine.admit(spine.CURIOSITY, actor, live.named()[1])

    def risk(served, _):
        document = priced(served, 'BaseValuation')
        etag = risk_etag(document)
        answer = live.risk_cache.get(etag)
        if answer is None:
            try:
                answer = live.risk_cache.put(etag, consolidated_risk(document))
            except Exception as error:
                raise Refusal(422, 'the book will not price a consolidated risk run: {}'.format(
                    error), 'unpriced')
        return dict(answer, etag=etag, per_position=marked_positions(served, answer))

    answer = polled(live, 'risk', risk)
    # the poll's answer is every seat's: each is shown the positions it sees
    return dict(answer, per_position=spine.visible(answer['per_position'], spine.sight(actor)))


def blank_book():
    """A blank book: the job skeleton's envelope and market data with NO deals, dated today.

    Empty enough to mean nothing, furnished enough to work. The skeleton's USD factors stay so the
    first booking has market data to validate against (bare market data would refuse every deal on
    the missing-factor delta); the dates are stamped to today, unlike the skeleton's own fixed one,
    which is a gated contract; and the two bootstrapper families are declared so a fresh desk's
    first market tick finds something able to turn quotes into price factors.

    NO INNER PATH COUNT, here or in the skeleton: the calculation's own declaration is the one
    number a quote and a mark share, and a book that states one states it on purpose."""
    document = json.loads(json.dumps(JOB_SKELETON))
    job_children(document)[:] = []
    stamp_base_date(document, datetime.date.today())
    # keyed by the Price Factors type each family writes, with the Market Prices stem it routes on
    explicit(document)['Bootstrapper Configuration'] = {
        'FXVol': {'Prices': 'FXVol'}, 'InterestRate': {'Prices': 'InterestRate'}}
    return document


def open_book(path):
    """The live book at `path`, created blank first when nothing is there yet."""
    if not os.path.isfile(path):
        write_file(path, json.dumps(blank_book(), indent=2))
    return Book(path)


def mount_ui(application, directory, at='/ui'):
    """Serve a built web UI at `/ui` - or a built site at `at`, the documentation at `/docs` - and
    say whether there was one to serve.

    The UI is a CLIENT of this service and its source lives outside the package, so the mount is a
    flag rather than an import-time assumption. A release wheel carries the built UI as package
    data (`derivus/_ui`), which `main` offers as the default; a source tree without a build serves
    none. `html=True` makes `/ui/` serve `index.html` but does NOT fall back to it for an unknown
    subpath, so the SPA navigates by tab state rather than URL path - a router would ship deep
    links that 404 on reload.
    """
    from fastapi.staticfiles import StaticFiles

    if not os.path.isfile(os.path.join(directory, 'index.html')):
        return False
    application.mount(at, StaticFiles(directory=directory, html=True), name=at.strip('/'))
    return True


#: What each answer a reader is shown carries, emitted once every answer this module and those it
#: imports declare stands - the section of `mapping` a front end reads an answer's keys from.
from .service_record import (
    DIARY_SECONDS, UNRESOLVED, NOT_AN_LSN, OFFICIAL_MARKET, DiaryJob, booked_instruments,
    file_positions, held_at, amended_head, named_trades, client_names, trade_label, moved_fields,
    read_term, moved_legs, FEW_FIELDS, restrike, uncarried, UNCARRIED, spine_block, answered,
    announced, official_market, ANSWERED, diary_document, diary_etag, diary_of, hub_diary,
    waited, read_day, read_lsn, recorded, recording, recorded_at, Refusal, refusal_answered,
    sighted, positions_standing, book_positions, expiries, book_activity, told, UNTOLD, telling,
    book_markets, book_market_declared, book_files, book_file_declared, file_paths,
    file_paths_mapped, book_transition, MOVED, MIDNIGHT, book_lifecycle, book_cash, book_marks,
    book_marked_days, book_marks_on, pnl_marks, marks_on, marked_instruments, owed_marks,
    owes_marks, NO_MARKS, PNL_RUNS, book_pnl, valued_between, live_marks, explaining, held_job,
    sensed, rolled, consideration, window_payments, diary_rows, clients_under, book_collateral,
    collateral_calls, UNREACHED, AGREEMENT_FILLED, agreement_terms, agreement_moved,
    declared_terms, book_entity_declared, book_entities, book_agreement_declared,
    book_agreements, book_agreement_moved, policy_declared, policy_read,
    book_calculations_declared, book_calculations, book_limits_declared, limits_restated,
    book_limits, spine_frames, spine_append, spine_blob, doorbell_beats, spine_doorbell,
    book_diary, WORKLIST_ROWS, CLEARED_BY, WORKLIST, book_worklist, RUNS, RUN_MEANING,
    EXPORT_MEANING, acts, WHO_DOES, at_firm, who_does, asked, above, seated, book_seat,
    book_portfolios, book_portfolio_declared, close_verdict, carrying, waiting_on,
    book_close_check, book_close, book_settlements, EXPORT, EXPORT_REFUSED)

from .service_market import (
    NO_BOOTSTRAPPER, QUOTE_NOT_A_PATCH, UNPROVISIONED, bootstraps, bootstrap_selection,
    market_edit, book_market, MARKET_WRITES, MARKET_MEANING, book_served, written, MARKING,
    marking, market_entries, trailed, SURVIVAL, RECOVERY, STRUCK, book_survival,
    bootstrapper_entry, configure, interpolation_method, interpolation_rules,
    interpolation_params, interpolation_rule, interpolation_entry, CONFIGURED_SECTIONS, rewrote,
    configure_edit, book_configure, CURVE_FIELDS, CURVE_FAMILY, CURVE_BOOTSTRAPPER,
    VOL_BOOTSTRAPPER, curve_interpolation, wire_stamp, read_stamp, market_day, book_base_date,
    stamp_base_date, snap_date, curve_holidays, live_rows, authored_curve, curve_edit,
    curve_names, held_rows, curve_quotes, book_curve, book_curves, curve_blocks, VOL_SURFACES,
    MODEL_SUFFIX, terminal_status, book_status, status_of, held_credit, book_market_view,
    book_date, spot_routes, fetch_quotes, refusal, job_edit, Snapped, market_fetch, Progressing,
    BloombergJob, submit_bloomberg, book_bloomberg, NO_TERMINAL, UNMAPPED, desk_seed, desk_map,
    vocabulary_files, curve_securities, book_securities, seed_entry, keep_seed, DESK_LOCK,
    write_desk_file, book_securities_entry, scoped_map, scoped_seed, verify_scope, VerifyJob,
    submit_verify, book_securities_verify, SUPPLY_BLOCKS, WRITTEN_BY, supply_of, around,
    walked_factors, candidate_walk, PAIR_PROBE, pair_factors, dependency_answer,
    book_dependencies, book_dependencies_candidate, ONE_SETUP, setup_scope, standing_pairs,
    unsupplied_curve, held_with, seeded_strip, SetupJob, book_setup, spot_model_family,
    spot_model_factor, spot_model_block, spot_model_reach, spot_model_edit, SpotModelJob,
    book_model, Metronome, SEED_FILE, MAP_FILE)

from .service_xva import (
    XVA_FILE, XVA_LOCK, XVA_FLOOR, XVA_CVA_BLOCK, XVA_FVA_BLOCK, XVA_COLUMNS, NOT_A_NUMBER,
    FOREIGN_ROW, xva_path, read_projection, write_row, set_terms, collateral_moves, xva_document,
    xva_runs, xva_results, funding_plan, exposure, XvaJob, book_xva, xva_pair, IncrementJob,
    projection_entry, recalc_of, book_xva_view, tickets_under, overdue, xva_view, xva_polled,
    MOVED_DAY, MOVED_SINCE, MOVED_UNTOLD, moved_since, suppliers, funded, funding_curves,
    NOT_COMPARABLE, NOT_ALIKE, credit_limits, limits_against, pfe_column, draws_on, limit_usage,
    xva_entries, terms_read, stated_holding, book_xva_profile)

from .service_quotes import (
    SolveJob, book_solve, quote_dir, VALUES_SUFFIX, FOREIGN_QUOTE, pinned_values,
    QUOTE_SHEET_MIME, pending_quote, unknown_quote, book_quote_pending, quotes_shown,
    shown_quote, quote_stands, book_quote_shown, book_quotes, quote_row, book_quote_sheet,
    quote_age, quote_read, firmness, board_age, quoted_terms, check_pins, solved_coordinates,
    MIRROR_AS_WRITTEN, mirror_price, spot_day, live_spot_crosses, patch_live_spot, StructureJob,
    book_structure, pending_written, booked_already, book_quote, filed_at, decided, book_approve,
    book_reject)

mapping['Answer'] = {'types': emit_answers(Answer)}


def main():
    """`DV_Service` - serve the app on one uvicorn worker, which is all the executor's single
    compute thread and in-memory store can be shared across."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description='Serve the derivus verbs over HTTP.')
    parser.add_argument('-b', '--bind', type=str, help='host to bind to', default='127.0.0.1')
    parser.add_argument('-p', '--port', type=int, help='port to listen on', default=8000)
    parser.add_argument('-o', '--origin', action='append',
                        help='browser origin to allow; repeatable, defaults to any')
    parser.add_argument('-u', '--ui', type=str, default=None,
                        help='directory holding a built web UI to serve at /ui; defaults to the '
                             'build the wheel shipped, when there is one')
    parser.add_argument('-d', '--docs', type=str, default=None,
                        help='directory holding the built documentation (mkdocs build) to serve '
                             'under /docs/, where a screen links a key to its own section, as '
                             '/docs/answers/#XvaRow.cva; /docs itself stays the routes\' own page')
    parser.add_argument('-k', '--book', type=str, default=None,
                        help='job JSON file to serve live at /book - created blank if missing; '
                             'the file is the book of record. Defaults to book.json in DV_HOME '
                             '(~/.derivus); --no-book serves the verbs with no book')
    parser.add_argument('--no-book', action='store_true',
                        help='serve no live book - /book answers 404')
    parser.add_argument('-t', '--tick', type=float, nargs='?', const=TICK_SECONDS, default=None,
                        metavar='SECONDS',
                        help='refresh the book off this workstation\'s Bloomberg terminal every '
                             'SECONDS (default {:g} when the flag is given no value), through the '
                             'same queued job POST /book/bloomberg submits - so a tick serialises '
                             'with pricings and lands atomically. Routine only: an unprovisioned '
                             'DV_HOME refuses by name and keeps beating, since provisioning is '
                             'the interactive act'.format(TICK_SECONDS))
    args = parser.parse_args()
    # a key set that will not read is a deployment that could answer nothing but 401s
    try:
        spine.keyset()
    except spine.SpineRefused as refused:
        parser.error(str(refused))

    if args.origin:
        ORIGINS[:] = args.origin
    if args.ui:
        if not mount_ui(app, args.ui):
            parser.error('--ui {} holds no index.html - build the UI first'.format(args.ui))
    else:
        # a wheel ships the built UI as package data; a source tree without a build serves none
        mount_ui(app, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ui'))
    if args.docs and not mount_ui(app, args.docs, '/docs'):
        parser.error('--docs {} holds no index.html - build the documentation first'.format(
            args.docs))
    if not args.no_book:
        # the user-data home names where a desk's own files live; a missing book starts blank
        path = args.book if args.book else os.path.join(dv_home(), 'book.json')
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        global BOOK, DESK
        BOOK, DESK = open_book(path), path

    if args.tick is not None:
        if args.no_book:
            parser.error('--tick has nothing to tick into: it refreshes the live book, and '
                         '--no-book serves none')
        if args.tick <= 0:
            parser.error('--tick {:g} is not an interval'.format(args.tick))
        # a ticker that could never tick is a misconfiguration: a usage error at startup rather
        # than a warning every beat from a thread nobody is reading
        if not terminal_status()['present']:
            parser.error('--tick needs a Bloomberg terminal on this workstation, and blpapi does '
                         'not import here')
        Metronome(args.tick).start()

    if spine.follows() is not None:
        spine.Follower().start()

    # an idle connection outlives a pause of the event loop while a pricing thread holds the
    # interpreter, so the close never comes due inside the pause ahead of a request waiting in it
    uvicorn.run(app, host=args.bind, port=args.port, timeout_keep_alive=75)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
