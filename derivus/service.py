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
import contextlib
import datetime
import json
import logging
import math
import os
import pickle
import queue
import shutil
import threading
import time

from collections import Counter, namedtuple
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
                     explicit, ignored, instrument_of, is_set, job_children, live_deals,
                     netting_sets, quote_plan, quote_stamps, quote_table, remove_deal,
                     settlement_days, sniff_indent, splice_deal, stated_messages, tables_of,
                     tenor_fields, update_market_quote, validate_instrument, value_message, walk,
                     walk_job_deals)
from .schema import REQUIRED, Answer, F, emit_answers, refuse_undeclared
from ._version import __version__
from .config import Config, ModelParams, as_json, family_entries
from .instruments import construct_instrument
from .calculation import SACCR, Diary, calculation_class
from .spine import (AGREEMENT_STATE, HOLDING_AMOUNTS, SETTLED, SETTLES, Collateral, PnL, book_name,
                    decoded, diary, export_settlements, judge_calculation, paper, replay)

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

#: What the worker needs off the request thread: the id to file under, the Context to run, the replay
#: tuple that id was hashed from, and - under a configured spine home - the attestation LANE, the job
#: document it is checkable from, and the seat and book the QUEUE admits it under. All default to
#: None, so an existing caller mints nothing and asks for the firm-level scope. A verb that takes an
#: `actor` states it; the POLL PATHS state `spine.hub()`, because the metronome and the diary are
#: the deployment's own and `DV_SPINE_ACTOR` is the whole of the name they have.
Job = namedtuple('Job', 'result_id context replay lane evidence actor book',
                 defaults=(None, None, None, None))


def load(job, context=None):
    """`job` loaded onto `context`, a new Context by default, by the decoder that reads a job file,
    each file it names taken from the live book's parses where a book is served."""
    return (context or Context()).load_json((json.dumps(job), 'posted'),
                                            parses=BOOK and BOOK.parses)


def beside(context, job):
    """`job` loaded over the market `context` holds: a copy of it carrying `job`'s deals and
    calculation. What `load(job)` builds where `job` differs in those alone from the job `context`
    loaded, with the market read once."""
    other = deepcopy(context)
    load(dict(job, Calc={key: section for key, section in job['Calc'].items()
                         if key != 'MergeMarketData'}), other)
    other.current_cfg.files = context.current_cfg.files
    return other


def stamp(document, *sections):
    """The hash of what an answer worked out from `document` read: the named sections of its
    `Calc` - every one where none is named. A file a section names is a read-only input, a new
    market being a new file named, so its name stands for its content and no file is read."""
    calc = document['Calc']
    return content_hash({'calc': {key: calc[key] for key in sections or calc if key in calc}})


def market_stamp(document):
    """The `stamp` of what the market `document` prices on is read from: its `Calc` less its
    deals."""
    return stamp(document, *(key for key in document['Calc'] if key != 'Deals'))


def market_of(document, context=None, stamp=None):
    """`structures.market_of` the document, each file it names taken from the live book's parses
    where a book is served, loaded on `context` where one is handed (`spine.reading`). Cached
    pickled on `Book.markets` under `stamp` (or `market_stamp(document)` when no custom `context`
    is handed) and unpickled into a copy of the reader's own."""
    if BOOK is None or (context is not None and stamp is None):
        return structures.market_of(document, BOOK and BOOK.parses, context)
    stamp = stamp or market_stamp(document)
    kept = BOOK.markets.get(stamp)
    if kept is None:
        kept = BOOK.markets.put(stamp, pickle.dumps(
            structures.market_of(document, BOOK.parses, context)))
    return pickle.loads(kept)


def close_market(marks_of):
    """The market a stored close (`PnL.loaded`) was marked on, its files read as its marks run read
    them (`spine.reading`), kept on `Book.markets` under its job, which names those files, and the
    digests the run reported: a file the job names is a read-only input, so none is read for the
    stamp (`stamp`)."""
    return market_of(marks_of['document'], context=spine.reading(
        marks_of['document'], marks_of['files'])(), stamp=content_hash(
        {'job': marks_of['job'], 'files': marks_of['files']}))


#: What `/execute` does with a lane it was never given. A run is recorded IFF its output will be
#: cited by a fact, so silence is the safe reading. The two verbs that KNOW which lane they are in -
#: the what-if and the quote - name their own below rather than defaulting here.
DEFAULT_LANE = spine.CURIOSITY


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
    """The parsed job, kept under the name of its plan, so EXECUTE can be plan plus values patch.

    What is cached is the PARSE - decoding a job document and building its Deals, Curves and
    DateLists - not the compile; `plan_id` is the content hash either way.

    The entry is pristine and every read a deep copy, because an execute patches the market and a
    describe calls `reset` on every instrument, so two executes off one plan cannot contaminate
    each other. Bounded and least-recently-used: a plan is a parse, cheap to redo, and never the
    record of anything - the replay tuple is.
    """

    def put(self, context):
        plan_id = context.plan_hash()
        super().put(plan_id, context)
        return plan_id

    def get(self, plan_id):
        kept = super().get(plan_id)
        return None if kept is None else deepcopy(kept)


def missing_factor(error):
    """The price factor a run failed for want of: its own `utils.MissingFactor`, or the one the
    refusal of a run that could not value a deal is raised from (`utils.missing_among`) - None
    where it failed for anything else."""
    cause = error if isinstance(error, utils.MissingFactor) else error.__cause__
    return cause.factor if isinstance(cause, utils.MissingFactor) else None


class ComputeExecutor:
    """One worker thread over one priority queue, and the result store it alone writes.

    There is no cpu lane: a base valuation IS a Monte Carlo for an autocall or a TARF book, so every
    priced job takes the same road and device selection stays in the engine. What the queue orders
    is COST CLASS - a base valuation jumps a simulation among the jobs still waiting, within a class
    it is first in first out, and a running job is never preempted.

    A job is filed under the hash of its replay tuple, so submitting the same job twice is one
    execution and one result - dedupe and retry-idempotency are the same feature. A submission
    arriving while the first is queued or running coalesces onto it, the store being checked and
    written under the lock that enqueues.

    COALESCING DEDUPES NUMBERS AND NOT LANES: a standing submission landing on a run still in flight
    is PROMOTED onto it in `submit`, and `finish` attests the promotion when the numbers land. An
    arrival after the result is published finds `done` and attests on its own thread.

    A stored result holds the run's tables under `tables`, keyed by path - what the two result
    endpoints project, one serving their shapes and the other one table a page at a time.

    It also keeps the xVA tab's long-lived context (`session_for`), which its worker alone
    touches.
    """

    def __init__(self):
        self.results = {}
        # result_id -> the STANDING submission that coalesced onto a run still in flight, held
        # until `finish` attests it
        self.standing = {}
        self.lock = threading.Lock()
        self.queue = queue.PriorityQueue()
        # arrival order breaks ties within a cost class, so the queue never compares two Jobs
        self.arrival = count()
        self.session, self.keyed = Context(), None
        # `(monotonic stamp, note)` of the last live-spot attempt that REACHED the terminal and
        # failed, which the quotes this worker runs skip the terminal on (`live_spot_crosses`)
        self.spot_failure = (0.0, None)
        threading.Thread(target=self.work, daemon=True).start()

    def session_for(self, document, files):
        """The xVA tab's long-lived context, worker thread only: it keeps the files a set's
        document names parsed, and each document's explicit block merges over them. Built anew
        where `files`, the hash of `Context.files` the job was stamped with, or the explicit market
        less the factors' contents moved - a value restated merges over the last, a block withdrawn
        must not stay behind - and a new one takes each file from the book's parses (`load`)."""
        explicit = dict(document['Calc']['MergeMarketData'].get('ExplicitMarketData') or {})
        explicit['Price Factors'] = sorted(explicit.get('Price Factors') or {})
        key = (files, content_hash(explicit))
        if key != self.keyed:
            self.session, self.keyed = Context(), key
        return self.session

    def submit(self, job, cost):
        """File and enqueue the job unless its `result_id` is already known, and return the status
        the caller sees immediately - `queued`, or wherever an identical earlier submission got to.

        ADMISSION IS THE FIRST THING: every queued job passes here, so a verb that queues without
        asking first is still asked - each verb asks before its own work, a load or a compile, and
        this asks again of every job. A refused seat gets the record's own sentence and nothing is
        filed, enqueued or served - a stored result the queue would not have run is a number this
        seat was not admitted to.

        A standing submission coalescing onto a run still in flight is PROMOTED here, this being
        the only place that sees both: the job the worker dequeued carries the first caller's lane,
        which for a what-if mints nothing. Taken under the lock the worker publishes under, so this
        arm and `/execute`'s cannot both miss.

        An `error` result is not promoted onto: there are no numbers, and the promotion would sit
        here forever against a run that is never dequeued again.
        """
        # before this lock and never under it: `finish` takes this one and then the record's
        # writer, so a refusal appending its denial from inside would close the cycle
        spine.admit(job.lane, job.actor, job.book)
        with self.lock:
            if job.result_id not in self.results:
                self.results[job.result_id] = {'status': 'queued'}
                self.queue.put((cost, next(self.arrival), job))
            elif attests(job) and self.results[job.result_id]['status'] in ('queued', 'running'):
                # first standing declaration wins - one run, one attestation
                self.standing.setdefault(job.result_id, job)
            return self.results[job.result_id]['status']

    def result(self, result_id):
        with self.lock:
            return self.results.get(result_id)

    def forget(self, result_id):
        """Drop a stored result so the next submission of it RUNS again.

        For a job whose failure is not a property of its inputs: a diary refused because the record
        was missing a declaration re-runs the moment one is made, rather than answering the stale
        refusal until the book file moves. A `done` result is never dropped - content addressing is
        the point of the store.
        """
        with self.lock:
            if (self.results.get(result_id) or {}).get('status') == 'error':
                del self.results[result_id]

    def note(self, result_id, **fields):
        """Add to a stored result from another thread. Answers the result as it now stands.

        The worker is still the only thread that WRITES one: this adds to a finished result, under
        the same lock, for the one caller that is the standing lane's attestation of numbers this
        store already held. A result nobody is holding is left alone rather than conjured.
        """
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
        """Attest a finished run where the record is owed one, and publish it. ONE transition.

        Attesting and publishing are one step under one lock: a standing run whose attestation was
        refused has not acquired standing, so its numbers must not become readable first. That also
        leaves `submit` no window - a standing submission either gets in before this block and is
        attested here, or it finds a published `done` and attests on its own thread.

        WHICH SUBMISSION IS ATTESTED is the job this thread dequeued wherever that one owes an
        attestation, and the promoted one only where it does not: the evidence is a document rather
        than a hash, and the run's own submitter is the one whose document actually ran.

        `canonical_result` is a CALLABLE for the reason `attests` is asked before it. A refusal
        leaves `self.results` as it found it and the worker records the error. The lock order is
        this one then the spine's writer, never the reverse.
        """
        with self.lock:
            owed = self.standing.pop(job.result_id, None)
            if owed is None or attests(job):
                owed = job
            if attests(owed):
                result['attested'] = attested(attest(owed, canonical_result()))
            self.results[job.result_id] = result
            return result

    def work(self):
        """Run one job at a time, forever. A job that fails is a result like any other, so the
        thread survives it and the next job runs; a run that skipped what it could not price fails
        (`utils.run_whole`)."""
        while True:
            _, _, job = self.queue.get()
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
                    self.results[job.result_id] = {'status': 'error', 'error': str(error),
                                                   'missing': missing_factor(error)}
            self.queue.task_done()


#: How many passes a `mutate` gives its edit: outside the lock, re-run where the book moved
#: underneath, and the last one under the lock, so an edit that keeps losing to shorter ones lands.
REDOS = 3

#: Where the book file says which LSN it was hydrated at. Beside `Calc` and never inside it, and
#: written only under a configured home - without one the file is what it always was, to the byte.
SPINE_PIN = 'Spine'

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
    edit. Every read parses fresh, so an abandoned edit never reaches the cache.
    """

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self._cache = (None, 0, None, None)  # (stamp and size, read at, etag, last parsed text)
        self._named = (None,)  # the book that text names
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
        # what they read (`explaining`), each marks job's day (`PnL.marked`), and the recalc in
        # flight per netting set, `{Reference: result_id}`, as `POST /book/xva` filed it
        self.diaries, self.explains, self.days, self.xva_pending = (
            utils.LRUCache(8), utils.LRUCache(8), {}, {})
        # each file the book names parsed once per content, for every context a request builds
        # over it (`load`): the newest of the market data and the calendar and the ones before
        self.parses = utils.LRUCache(4)
        # the market a document prices on by its `market_stamp`, pickled as the parses are, what
        # netting sets' terms read in it (`terms_read`) by the same stamp and the terms, and who
        # supplies the factors failed runs wanted (`suppliers`) by the stamp and the vocabulary's
        self.markets, self.sets, self.supplies = (utils.LRUCache(4) for _ in range(3))
        # what a poll was last answered, by the read and its `poll_key`
        self.polls = utils.LRUCache(8)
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
        if key == self._cache[0] and self._cache[1] >= ticked(key[0]):
            return self._cache[2]
        for attempt in range(READS):
            try:
                text = self.text(self.path)
                if text != self._cache[3]:
                    self._named = self.facts(json.loads(text))
                    self._cache = (None, 0, content_hash(text), text)
                self._cache = (key, now) + self._cache[2:]
                break
            except (OSError, ValueError) as unread:
                settled = isinstance(unread, ValueError) and now >= key[0] + COARSE_TICK_NS
                if attempt < READS - 1:
                    time.sleep(TICK_NS / 1e9)
                elif strict or settled or self._cache[3] is None:
                    raise
        return self._cache[2]

    def _read(self):
        etag = self._current()
        document = json.loads(self._cache[3])
        job_children(document)  # a text that is no job is refused by name before it is read
        # a retired family key reads under the family's name: every verb sees one spelling, and
        # the next write carries it
        market = document['Calc'].get('MergeMarketData', {}).get('ExplicitMarketData') or {}
        if 'Bootstrapper Configuration' in market:
            market['Bootstrapper Configuration'] = family_entries(
                market['Bootstrapper Configuration'])
        return document, etag

    def read(self):
        """`(wire document, etag)` - a fresh parse, safe for the caller to mutate."""
        with self.lock:
            return self._read()

    @staticmethod
    def facts(document):
        """`(book,)` of a document: the book it names - what is asked of the text between its
        parses. A text that is no job names none."""
        job = isinstance(document, dict) and isinstance(document.get('Calc'), dict)
        return (book_name(document) if job else None,)

    def named(self):
        """`(etag, book)` of the text as it stands (`facts`), with nothing parsed where it has not
        moved."""
        with self.lock:
            return (self._current(),) + self._named

    def baseline(self, document, etag):
        """The WHOLE verdict the book already carries - every deal's messages and the factors it
        lacks - cached against the ETAG THE DOCUMENT WAS READ AT, a booking's before and after
        being the same walk where nothing has changed the file between them. Keyed by what the
        caller read rather than by what the file now says, an edit running outside the lock."""
        if self._verdict[0] != etag:
            self._verdict = (etag, load(document).validate())
        return self._verdict[1]

    def mutate(self, edit):
        """Read-modify-write, the EDIT RUNNING OUTSIDE THE LOCK. `edit(document, etag)` returns
        `(write, outcome)`; a False first half leaves the file untouched - a refused booking is a
        read, not a write.

        A bootstrap is seconds and a read is milliseconds, so the lock is held for the read and for
        the write and nothing in between. The write lands only if the file still carries the etag
        the edit ran against; otherwise the edit is re-run on the document as it now stands, which
        is what makes a booking landing mid-tick cost the tick one redo rather than costing the
        booking the whole tick. The LAST PASS IS `transact` - the same act under the lock, so an
        edit that keeps losing to shorter ones lands rather than refusing.

        AN EDIT THAT APPENDS BEFORE IT WRITES TAKES `transact` INSTEAD: a redo is a second run of
        the edit, and a fact the first run put on the record is not undone by losing the race.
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
        """Read-modify-write with the EDIT UNDER THE LOCK - one pass, and no redo.

        `mutate`'s last pass, which is this, made the whole act: an edit that APPENDS BEFORE IT
        WRITES cannot be re-run on a document it did not append against. A redo caused by a write
        that moved the PLAN meets the check the first pass already passed, refuses, and leaves the
        record holding a quote and a fill for a write that never landed - the file without the
        trade, and every retry answering "already booked" at a path that does not exist. With no
        second pass the appends are on the attempt that writes by construction.

        The price is the lock held for the length of the act rather than for a read and a write -
        some forty times as long for a booking, longer for an acceptance - so an edit with
        nothing to append, which is every edit with no home under it, keeps `mutate`.
        """
        with self.lock:
            self._current(strict=True)
            document, etag = self._read()
            return self._land(document, etag, *edit(document, etag))

    def _land(self, document, etag, write, outcome):
        """An edit's outcome, its document written where it asked for a write - under the lock."""
        # the verdict the edit took, where the document it validated is the one being written
        validated = outcome.pop('_validated', None)
        if not write:
            return dict(outcome, etag=etag)
        if spine.configured():
            # the pin is a SIBLING of `Calc`: the engine reads `Calc` alone and the plan hash is
            # taken of its params and deals, so nothing written here can move a plan
            document[SPINE_PIN] = spine.pin()
        text = json.dumps(document, indent=sniff_indent(self._cache[3]))
        write_file(self.path, text)
        # no stamp: the next read takes this text's stamp off the file, and a write after it
        self._cache, self._named = (None, 0, content_hash(text), text), self.facts(document)
        self._verdict = (self._cache[2], validated) if validated is not None else (None, None)
        return dict(outcome, etag=self._cache[2])


#: The live book: `DV_HOME/book.json` by default, another file where `DV_Service --book` names one,
#: and None under `--no-book`, where a /book verb reading or writing the file answers 404 and one
#: reading or declaring on the record alone still answers under a home (`recorded`).
BOOK = None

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
        try:
            spine.REQUESTER.set(spine.bearer(request.headers.get('authorization')))
        except spine.SpineRefused as refused:
            raise HTTPException(401, str(refused))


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


@app.get('/schema', summary='Every declaration a front end renders from')
def schema():
    """Every declaration in the engine, and the version that emitted them.

    What makes a front end thin: panels, tables and enums are rendered from the declarations rather
    than restated, so a new field or deal type reaches the UI by being declared on the class. An
    answer's keys are read under `Answer` as a field's are; on a desk keeping a record, whose seats
    are what acts, `Act` says what each act a seat's `may` names is called and does (`acts`).
    `docs` is where the served documentation explains each of them, null where none is served
    (`documented`).
    """
    return dict(as_json(mapping), engine_version=__version__, docs=documented(),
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
    """Parse the job, name it by its plan hash and keep the parse under that name.

    `/execute` then takes `{"plan_id": ..., "Patch": {...}}` in place of the document, which is what
    a client streaming market values wants: the plan is sent once and a tick is a delta.

    The job is COMPILED against the record, exactly as `/execute` compiles it, so a plan named here
    and run there is one plan rather than two - once the seat is admitted as `/validate` admits it.
    """
    spine.admit(spine.CURIOSITY, job.get('actor'), book_name(job))
    job = spine.compiled_job(job, folds=folds())
    context = context_for(job)
    return {'plan_id': PLANS.put(context), 'values_hash': context.values_hash(),
            'engine_version': __version__}


def lane_of(body, default=DEFAULT_LANE):
    """The attestation lane this submission declared, checked - or None where this box records
    nothing.

    Without a spine home the lane is ACCEPTED AND INERT, an unknown one included. Where a home is
    configured the lane is a decision the record will act on, so an unknown one refuses by name -
    `derivus_spine.verbs.check_lane` owns that refusal, the lanes being the record's vocabulary.
    """
    declared = body.get('lane', default)
    if not spine.configured():
        return None
    return spine.check_lane(declared)


@app.post('/execute', summary='Submit a job, and get the id its numbers will be filed under')
def execute(job: dict):
    """Submit a job - a document or a `plan_id` - optionally over a values `Patch`, a delta exactly
    as `patch_market` takes it, and optionally in a declared `lane`.

    The patch is applied BEFORE the hashes are taken, so `values_hash` describes what actually runs
    and two clients patching to the same market get one execution. The answer is always
    `{result_id, status}`, plus an `attested` block on the one path that can answer it here - a
    standing run whose numbers this box had already computed. Otherwise the worker attests at
    completion and the block arrives with the numbers at `/results/{result_id}`.

    `lane` is `telemetry | curiosity | standing` and answers one question: will a fact cite these
    numbers? Only standing appends anything; the default is curiosity. Without a spine home the
    parameter is accepted and inert.

    A STANDING run must post its DOCUMENT: an attestation carries the job the plan recompiles from
    and `Context.save_json` is not a complete round trip, so a `plan_id` refuses with the remedy.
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


@app.get('/results/{result_id}', summary='Status, the replay tuple, and the shape of each table')
def results(result_id: str):
    """`queued` / `running` while it waits, then the run's SUMMARY: the replay tuple its numbers
    reproduce from, and every table it produced named with its row count and column labels.

    No cells - a client reads the shapes here and fetches the one table it is showing from
    `/results/{result_id}/{table}`. A failed run carries the message and `missing`, the price
    factor it failed for want of, null where it failed for anything else (`missing_factor`).

    A job that publishes its own progress carries it under `progress` while it runs
    (`ComputeExecutor.progressed`), so one poll loop serves a cell that wants a number and a screen
    that wants a bar.
    """
    result = EXECUTOR.result(result_id)
    if result is None:
        raise HTTPException(404, 'Unknown result {}'.format(result_id))
    tables = result.get('tables')
    return result if tables is None else dict(
        result, tables={name: shape(table) for name, table in tables.items()})


@app.get('/results/{result_id}/{table:path}', summary='One table of a finished run, paged')
def table(result_id: str, table: str, offset: int = 0, limit: int = None, width: int = None,
          format: str = None):
    """One table, a page at a time: `rows` is the whole table's count, `data` is the rows from
    `offset` on, `limit` caps how many of them travel and `width` how many leading columns, which
    `columns` then names. The default is the whole table. `format=csv` answers the same page as
    the file `DataFrame.to_csv` writes, every number at full precision, an attachment named by
    the table and the run.

    The name is the path `/results/{result_id}` published, so a table inside a group is fetched as
    `cashflows/ZAR`. An offset past the end is an empty page, not an error.
    """
    result = EXECUTOR.result(result_id)
    if result is None or table not in result.get('tables', {}):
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
    """`answer(document, etag)` for the book `live` as it stands, kept on it (`Book.polls`) under
    `read` and its `poll_key` over `own`, so a poll with nothing moved is a lookup. An answer is
    kept only where the key it was asked under still stands once it is worked out, and none that
    could not be worked out yet (None)."""
    key = poll_key(live, *own)
    kept = key and live.polls.get((read,) + key)
    if kept is None:
        kept = answer(*live.read())
        if kept is not None and key is not None and key == poll_key(live, *own):
            live.polls.put((read,) + key, kept)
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
    pinned = pin_of(document)
    return answer if pinned is None else dict(answer, lsn=pinned['lsn'])


@app.get('/book/document', summary='The served book as the file it is')
def book_document():
    """The served book's file byte for byte, an attachment under its own name: the desk's own, or
    the copy a document was opened as with every edit made to it. `GET /book`'s etag is the hash
    of this text."""
    path = live_book().path
    return FileResponse(path, media_type='application/json', filename=os.path.basename(path))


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
    `(write, outcome)` for `Book.mutate`, written iff nothing NEWLY SAID stands against it.

    Newly said is one rule over the whole verdict against `baseline` - `newly_said` - plus every
    factor the book did not already lack. So a book failing elsewhere cannot block a correct
    change, and nothing malformed lands.

    Both mutating actions of `/book/deals` and every approved quote end here, which makes a
    refusal one wording rather than three.
    """
    verdict = load(document).validate()
    refused = newly_said(verdict, references, baseline)
    refused += ['no market data for {}'.format(name)
                for name in sorted(set(verdict['factors']) - set(baseline['factors']))]
    if refused:
        return False, {'written': False, 'refused': refused, 'validate': verdict}
    return True, {'written': True, 'deal_path': deal_path, 'validate': verdict}


def deal_edit(document, deal, parent_reference=None, baseline=None):
    """One deal - or one whole structured subtree - added to a wire document, as the ONE edit
    closure `/book/deals` books through: baseline taken, node spliced in, verdict read off the
    whole document.

    `splice_deal` gives a container an empty `Children` and lifts a composed deal's legs onto the
    node, so a hand-booking fills it one deal at a time and a quoted structure lands whole - one
    booking, one atomic write, one verdict. `/book/quote` books through this same function rather
    than a second write path, so a structured deal is refused exactly as a hand-booked one is.
    """
    if baseline is None:
        baseline = load(document).validate()
    deal_path = splice_deal(document, instrument_of(booked_node(deal)), parent_reference)
    node = deal_at(document, deal_path)
    return deal_verdict(document, deal_references(node), deal_path, baseline)


def quote_edit(document, pending, baseline):
    """`deal_edit` for a quote's trade as its acceptance books it: the mirror of the pending deal
    under the quote's netting set, the spot model it pinned merged in the same write."""
    quoted = pending['quote']
    written, outcome = deal_edit(document, structures.mirror(pending['deal']),
                                 quoted.get('netting_set'), baseline)
    models = quoted.get('valuation_configuration')
    if written and models:
        structures.pin_models(document, pending['deal'], models)
        outcome = dict(outcome, valuation_configuration=models)
    return written, outcome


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
    """Append the `fill` for a booking, and answer what the record now says. `{}` with no home.

    THE EVENT GOES FIRST: called after the verdict and before `Book.mutate` writes the file, so a
    failed write leaves the record holding a trade the desk's cache does not - the correct way
    round, the file being the interim stand-in and the log what is true.

    Three things a fill carries have no default and refuse by name: the netting set and its
    counterparty, and the execution reference, which is what makes a retry the same fact by
    construction. A booking naming an `agreement` takes both from the agreement the record
    declares - its id and its entity - and must sit under the file's set of that name, the set
    being the agreement's materialisation; one naming none takes them off the set it sits inside.
    `portfolio` is the path where the position sits (`placed`); once any node of the book's tree
    is declared it is the book or a declared node. `price` is what it was done at, per unit, in
    `price_currency` where one is stated - crossed at THIS booking's own board, the book's spots,
    and filed with the currency and the rate, so nobody converts a consideration by hand - and
    `value_date` the day that consideration settles, which the booking states or nobody does.

    `plan` is the plan the book has once it lands, which the fill's ticket is taken over, and
    `terms` what a tiers policy reads of it (`ticket_terms`): the record routes it after every
    refusal above and its own (`spine.routed`), a ticket no tier admits answering `{written:
    False, refused}` with nothing booked. `quote` is an acceptance's, filed in the same act, and
    `once` answers a fill already standing under this one's key instead (`spine.book`).
    """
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
    """Append the `amendment` linking the terms that were to the terms that are. `{}` with no home.

    Economics are never edited, so this is a second row rather than a changed one, and both
    instruments are registered because both are cited - the old one dedups onto the address it
    already has. It is judged at the deepest node holding every position in the old terms, which
    `spine.amend` reads off the positions fold under the book lock. A restrike is a trade: it is
    ticketed over `plan`, the plan the book has once it lands, and routed on `terms` as a fill is.
    """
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
        cls = getattr(instruments, str(block.get('Object')), None)
        days += [structures.timestamp(day) for *_, day in settlement_days(
            block, tenor_fields(cls) if isinstance(cls, type) else []) if day is not None]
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
        if field.sub_fields and isinstance(value, dict):
            return [cell for sub in field.sub_fields for cell in sized(sub, value.get(sub.key))]
        if field.row and isinstance(value, list):
            return [cell for row in value for column in field.row.fields
                    for cell in sized(column, field.row.read(row).get(column.key))]
        return [abs(value)] if field.sized and isinstance(value, (int, float)) else []

    cls = getattr(instruments, str(deal.get('Object')), None)
    terms, stated = EXPOSURES.get(deal.get('Object')), []
    if deal.get('Children'):
        stated = [item for child in deal['Children']
                  for item in deal_size(market, base, instrument_of(child)).items()]
    elif terms is not None:
        declared = declared_fields(cls)
        fields = declared_block(declared.values(), deal)
        for part in terms:
            if part.amount is None:
                stated += [(fields.get(cash.currency or 'Currency'), fields.get(cash.amount))
                           for *_, cash in declared_settlements(cls) if cash.amount]
                continue
            rows = fields.get(part.per)
            times = sum(structures.timestamp(row[0]) >= base for row in (
                rows if isinstance(rows, list) else [])) if part.per else 1
            amount = max(sized(declared[part.amount], fields.get(part.amount)), default=0.0)
            if part.pays(fields) == 'cash':
                stated += [(fields.get(cash.currency or 'Currency') or fields.get('Currency'), times * amount)
                           for *_, cash in declared_settlements(cls)]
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


def ticket_terms(document, deal, values_hash, quantity=1.0):
    """What a tiers policy is handed about a ticket: `{notional_in, tenor_years, values_hash}`,
    the record adding where it books (`spine.routed`).

    THE NOTIONAL IS THE TRADE'S, NEVER STATED AND NEVER CROSSED BY A POLICY CHECK: `deal_size` off
    the terms as booked, at `quantity`'s magnitude - the size the whole trade deals, its quantity in
    it, carrying no side; a quote's acceptance is the terms as written, and a restrike one unit of
    the terms it amends to, which `spine.amend` takes at every unit it moves. Each
    amount's OWN currency needs no market data and is always there; every other currency is one
    this book can VALUE it in, crossed at the book's own spots through the seam `margin_value`
    converts on, the largest in each, so the ticket is a fact about the trade rather than about
    whichever policy happens to be in force. A currency whose cross is not a finite positive number
    - a spot block installed and not yet ticked carries its declared zero - is simply not among
    them, nor is any where the type declares no size, which is what makes a cap in it fail its
    tier by name rather than taking the booking down.

    `tenor_years` is the years from the book's base date to the day `deal` expires or matures
    (`deal_expiry`), counted as SA-CCR counts a trade's (`SACCR.year_fraction`), and null where it
    names none, which fails a tier that bounds the tenor.
    """
    market = market_of(document)
    base = pd.Timestamp(spine.base_day(document))
    scale = abs(quantity) if isinstance(quantity, (int, float)) else 0.0
    notional_in = {}
    for currency, amount in deal_size(market, base, deal).items():
        for other in [currency] + [name.split('.', 1)[1] for name in market.get('Price Factors') or {}
                                   if name.startswith('FxRate.')]:
            try:
                crossed = scale * amount * (
                    1.0 if other == currency else structures.engine_spot(market, currency, other))
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
            if math.isfinite(crossed) and crossed > notional_in.get(other, 0.0):
                notional_in[other] = crossed
    expires = deal_expiry(deal)
    return {'notional_in': notional_in, 'values_hash': values_hash,
            'tenor_years': None if expires is None else SACCR.year_fraction(
                base, (expires - base).days)}


def materialised(document, reference):
    """Whether the file carries the netting set `reference` names, splicing it IN PLACE at the
    root first where it does not and the record declares an agreement under that id: the set is
    the agreement's materialisation, so the first booking or quote under a declared agreement
    brings it, out of the terms legal declared. False with no home configured or no set named."""
    if reference is None or not spine.configured():
        return False
    if reference in structures.netting_set_references(document):
        return True
    terms = next((row['terms'] for row in spine.agreements() if row['agreement'] == reference),
                 None)
    if terms is not None:
        splice_deal(document, terms)
    return terms is not None


def expected_reference(document, request):
    """Refuse a positional path that no longer holds the deal the client named in `reference`."""
    if 'reference' in request:
        found = deal_at(document, request['deal_path'])['Instrument']['.Deal'].get('Reference')
        if found != request['reference']:
            raise ValueError('deal_path {!r} holds {!r}, not {!r} - the book moved under the '
                             'path, so read it again for where that deal stands now'.format(
                                 request['deal_path'], found, request['reference']))


@app.post('/book/deals', summary='Book, take on, amend or delete one deal - validated, then '
                                 'written atomically')
def book_deals(request: dict):
    """`{action: 'add', deal, parent_reference?}`, `{action: 'fill', deal_path}`, `{action:
    'amend', deal_path, fields}` or `{action: 'delete', deal_path}`. An amendment MERGES `fields`
    into the deal at `deal_path`, and one naming a field the type it leaves does not declare is
    refused by name with nothing written or filed.

    `deal` is a deal block, or a whole node - a container with its `Children` - which is how a
    quoted structure books: the legs land with the container, in one write and under one verdict.

    The contract is VALIDATE-BEFORE-WRITE, one spelling for both mutating actions: the change lands
    on a copy, the whole document is validated, and the file is rewritten only if nothing is NEWLY
    said - against the changed deal, against any deal the book was not already carrying a message
    about, or about market data it did not already lack. A refusal is `{written: False, ...}` and
    touches nothing.

    UNDER A SPINE HOME the write is a pair and the event goes first: an `add` appends the `fill`
    and an `amend` the `amendment` before the file is rewritten, and the outcome carries the
    envelope under `recorded`. `quantity` - the position change in units of the instrument, 1 being
    the deal as written - and `execution_reference` become required, and the deal must sit under a
    `NettingCollateralSet` naming a counterparty; each of the three refuses by name. `agreement`
    names a declared agreement the set materialises - spliced at the root from the terms legal
    declared where the file carries no set of that name, and the parent where none is named -
    `portfolio` the path the position sits at, its top node the book, `<book>/Rates/EM`, `price`
    what it was done at and `value_date` the day that consideration settles, refused by name
    without a price. EVERY BOOKING IS A TICKET - `spine.ticket` over the plan the book
    has with it and its own fields - and A TRADE IS TAKEN ONCE: one whose fill already stands under
    its key, the instrument and the execution reference, with the fields it states is answered
    `{written: False, booked: {lsn, deal_path}}` and nothing is spliced or filed - the file taking
    it back, and nothing filed, where it had lost it - while one stating other fields under that
    reference is refused by name, a second execution wanting its own; a restrike sent again after it
    landed is answered the same way. AN AMENDMENT IS A TICKET TOO: where a tiers policy is in force
    each is routed on the size and the tenor its terms name (`ticket_terms`), nothing stated,
    an automatic tier signed by the hub before the event, a four-eyes one landing it PENDING - a
    restruck position reading the restrike's ticket - and one no tier admits writing nothing. A
    `delete` records nothing: what ends a trade is an election, an expiry observation or a status
    transition, filed through `POST /book/transition`. Without a home this is inert.

    A `fill` books the node the file ALREADY HOLDS at `deal_path` - one nobody booked, written
    before the record or landed by another system - as an `add` books the node it splices, taking
    every field but `deal` and `parent_reference`: the record files the fill, the file takes only
    its pin. A fill of one under its own reference is the node's take-on, which moves no number.
    404 without a home.

    SO UNDER A HOME THIS EDIT APPENDS BEFORE IT WRITES, and takes `Book.transact` - the whole act
    under the book lock, one pass and no redo. A redo whose second pass refuses what the first
    passed - a deal raced in beside this one is newly said about - would leave the record holding a
    fill the file never took. With no home nothing appends and `mutate`'s optimistic passes stand.

    A `reference` beside a `deal_path` names the deal the client read there: another host's write
    moves every position under a path, so an amendment or a delete that would act on whoever now
    sits at it refuses by name instead.
    """
    action = request.get('action', 'add')
    if action not in ('add', 'fill', 'amend', 'delete'):
        raise HTTPException(422, 'action must be add, fill, amend or delete, not {!r}'.format(
            action))
    if action == 'add' and not isinstance(request.get('deal'), dict):
        raise HTTPException(422, 'a booking is a deal - post it under `deal`')
    if action == 'fill':
        recorded()

    def edit(document, etag):
        if action == 'delete':
            expected_reference(document, request)
            target = deal_at(document, request['deal_path'])
            scope = spine.holder_of(spine.instrument_address(target), book_name(document),
                                    folds=folds())
            spine.entitled(spine.BOOK, request.get('actor'), scope or book_name(document),
                           'delete', 'nothing is deleted', anywhere=scope is None)
            removed = remove_deal(document, request['deal_path'])
            return True, {'written': True,
                          'deleted': removed['Instrument']['.Deal'].get('Reference')}
        if action == 'amend':
            expected_reference(document, request)
            baseline = live_book().baseline(document, etag)
            node = deal_at(document, request['deal_path'])
            # an amendment names fields of the type the merge leaves; what they hold is the
            # verdict's to judge, as a booking's is
            named = str(dict(node['Instrument']['.Deal'], **request['fields']).get('Object'))
            declared = declared_fields(getattr(instruments, named, None))
            refused = declared and stated_messages(named, declared.values(), {
                key: None for key in request['fields'] if key not in declared})
            if refused:
                return False, {'written': False, 'refused': refused, 'validate': baseline}
            # a leg of a structure held whole amends THAT instrument, its position carried onto
            # the terms the edit leaves
            held = (spine.configured() and held_structure(document, request['deal_path'])
                    or request['deal_path'])
            before = deepcopy(instrument_of(deal_at(document, held)))
            node['Instrument']['.Deal'].update(request['fields'])
            written, outcome = deal_verdict(
                document, [node['Instrument']['.Deal'].get('Reference')], request['deal_path'],
                baseline)
            if not written or not spine.configured():
                return written, dict(outcome, _validated=outcome['validate'])
            # a restrike is a trade: ticketed over the plan the book has WITH it, and routed
            context = load(document)
            terms = ticket_terms(document, instrument_of(deal_at(document, held)),
                                 context.values_hash())
            restruck = spine_amendment(document, held, before, request.get('actor'),
                                       context.plan_hash(), terms)
            if 'refused' in restruck:
                return False, dict(restruck, written=False)
            if 'booked' in restruck:
                # the file carrying the terms already, or taking back the change it lost
                return booked_again(dict(outcome, deal_path=held), restruck['booked'],
                                    before != instrument_of(deal_at(document, held)),
                                    'this restrike')
            return True, dict(outcome, _validated=outcome['validate'], **restruck)
        if action == 'fill':
            expected_reference(document, request)
            outcome = {'written': True, 'deal_path': request['deal_path']}
        else:
            # taken before the agreement's set is spliced, so what the set wants is newly said
            baseline = live_book().baseline(document, etag)
            parent, agreement = request.get('parent_reference'), request.get('agreement')
            if agreement is not None and materialised(document, agreement):
                parent = parent or agreement
            written, outcome = deal_edit(document, request['deal'], parent, baseline)
            if not written:
                return False, outcome
            outcome = dict(outcome, _validated=outcome['validate'])
            if not spine.configured():
                return True, outcome
        # the ticket is over the plan the book has WITH this booking
        context = load(document)
        filled = spine_fill(
            document, outcome['deal_path'], request.get('quantity'),
            request.get('execution_reference'), request.get('actor'), request.get('agreement'),
            request.get('portfolio'), request.get('price'), request.get('price_currency'),
            context.plan_hash(), ticket_terms(
                document, instrument_of(deal_at(document, outcome['deal_path'])),
                context.values_hash(), request.get('quantity')), once=True,
            value_date=request.get('value_date'))
        if 'refused' in filled:
            return False, dict(filled, written=False)
        if 'booked' in filled:
            # where the file holds the trade the node just spliced is dropped with the edit
            carried = [outcome['deal_path']] if action == 'fill' else [
                node['deal_path'] for node in file_positions(document, {
                    filled['booked']['instrument']}).get(filled['booked']['instrument'], [])
                if node['deal_path'] != outcome['deal_path']]
            return booked_again(dict(outcome, deal_path=(carried or [outcome['deal_path']])[0]),
                                filled['booked'], not carried, 'execution {!r}'.format(
                                    request.get('execution_reference')))
        return True, dict(outcome, **filled)

    live = live_book()
    try:
        return (live.transact if spine.configured() else live.mutate)(edit)
    except ValueError as error:
        raise HTTPException(422, str(error))


def booked_again(outcome, booked, written, what):
    """`(written, answer)` for a trade the record already holds, sent again: `{written, booked:
    {lsn, deal_path}, note}` with nothing filed. `written` is whether the file had lost it and
    takes it back, at `outcome`'s path."""
    answer = {'written': written, 'booked': {'lsn': booked['lsn'],
                                             'deal_path': outcome['deal_path']},
              'note': '{} is on the record at LSN {} and {} - nothing is filed'.format(
                  what, booked['lsn'], 'the file had lost it, so it takes it back' if written
                  else 'the file carries it, so nothing is spliced either')}
    return written, dict(outcome, _validated=outcome['validate'], **answer) if written else answer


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


@app.post('/book/price', summary='Price the book, with an optional candidate deal - writes nothing')
def book_price(request: dict):
    """The what-if verb: `{deal?, parent_reference?, quote_id?, calculation_overrides?,
    xva_increment?, deal_path?, reference?}` prices the book plus an optional candidate on an
    in-memory copy - the file never moves. Overrides merge into `Calc.Calculation` against the
    calculation's own declarations
    - an undeclared field or a value that is not what it declares refuses 422 - so "with Greeks" or
    "as a CMC" needs no second write surface and a misspelt dial is not silently ignored. Answers
    `{result_id, status}` exactly like `/execute`, and the same content addressing applies: the
    same what-if twice is one run.

    `quote_id` names the candidate as a quote's pending trade, priced as its acceptance would book
    it (`quote_edit`); a quote already booked refuses, naming where its trade sits, since a
    what-if of it would price a second one beside the first.

    `xva_increment: true` asks what the candidate does to the CVA, FVA and peak exposure of the
    netting set it goes into, as the difference of that set's credit runs (`xva_runs`) with the
    candidate and with its mirror beside it (`xva_pair`, `IncrementJob`), the answer under
    `stats.Increment`.
    In place of a candidate it takes a trade the book already holds, `{deal_path, reference?}`:
    the run with the trade is then the set as it prices and nothing is spliced, `reference` naming
    the deal the client read at the path as an amendment's does (`expected_reference`). A
    `deal_path` beside a candidate, or without `xva_increment`, refuses 422. Where the set's
    counterparty or an entity above it has a credit limit, the answer's `limits` holds each
    against the usage with the trade and without it (`limits_against`), and the result's own
    `limits` names what stood, so the same question over other rows or another limit runs again.

    THE CANDIDATE IS VALIDATED BEFORE IT QUEUES, through the seam a booking is refused at: a
    candidate naming market data the book does not carry would load, be DROPPED by discovery and
    fail the run after the queue (`utils.run_whole`). It refuses 422 in the booking's own words.
    The book's own deals are not re-validated - only what the candidate adds.

    THE LANE IS CURIOSITY AND NOT A PARAMETER: nothing here will ever be cited by a fact, so it
    mints nothing whether or not a spine home is configured. A candidate that becomes a trade is
    quoted through `/book/structure` and booked through `/book/quote`."""
    live = live_book()
    document, etag = live.read()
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
    deal_path = request.get('deal_path')
    try:
        if deal_path is not None:
            if candidate or not increment:
                raise ValueError(
                    'a `deal_path` names a trade the book already holds, for the XVA increment of '
                    'it: ask for that increment, naming no `deal` or `quote_id`, which name a '
                    'candidate')
            expected_reference(document, request)
        if candidate:
            materialised(document, parent)
            written, outcome = quote_edit(document, pending, baseline) if pending else deal_edit(
                document, request['deal'], parent, baseline)
            if not written:
                raise HTTPException(422, '; '.join(outcome['refused']))
            deal_path = outcome['deal_path']
        with_overrides(document, overrides)
        jobs, terms = xva_pair(document, deal_path) if increment else ([document], None)
    except ValueError as error:
        raise HTTPException(422, str(error))
    run = load(jobs[0])
    contexts, stamp = [run], replay(run)
    if increment:
        # the jobs are one market and one calculation, so each after the first moves the plan alone
        contexts += [beside(run, job) for job in jobs[1:]]
        plans = [context.plan_hash() for context in contexts]
        limits = limits_against(terms)
        run, stamp = IncrementJob(contexts, terms, limits), dict(
            {'with': dict(stamp, **funding_plan(plans[0::2])),
             'without': dict(stamp, plan_hash=plans[1], **funding_plan(plans[1::2]))},
            **({'limits': content_hash(limits)} if limits else {}))
    return queued(Job(content_hash(stamp), run, stamp, spine.CURIOSITY, actor=request.get('actor'),
                      book=book_name(document)), cost_class(contexts[0]))


#: The desk's own named calculations in `DV_HOME` beside its book, `{"calculations": {name: block}}`
#: - this workstation's, never the book's and never the record's.
CALCULATIONS_FILE = 'calculations.json'


def read_calculations():
    """`{name: Calculation block}` - what this workstation saved, empty where it saved nothing. A
    file that is there and not JSON refuses by name: "none saved" and "the file is broken" are two
    different facts."""
    try:
        return desk_file(CALCULATIONS_FILE, {'calculations': {}})['calculations']
    except (ValueError, KeyError) as error:
        raise HTTPException(422, 'the desk\'s saved calculations are not readable ({}): the file '
                                 'that keeps them is damaged, which the operator puts '
                                 'right'.format(error))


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
    try:
        with_overrides(document, saved[name])
        if request.get('deal_path') is not None:
            job_children(document)[:] = [deal_at(document, request['deal_path'])]
    except (ValueError, KeyError, IndexError) as error:
        raise HTTPException(422, str(error))
    context = load(document)
    stamp = replay(context)
    return dict(queued(Job(content_hash(stamp), context, stamp, spine.CURIOSITY,
                           actor=request.get('actor'), book=book_name(document)),
                       cost_class(context)), document=document)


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


def connected_run(run, blocks, universe, carried, reading=Context):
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
    context = load(quoted, reading())
    context.current_cfg.bootstrap(wanted=universe)
    return context, utils.run_whole(context.run_job)[1]


def calibrated(run, blocks, universe, loaded, reading=Context):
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
        context, output = connected_run(run, blocks, universe, dict.fromkeys(switched, 'Yes'),
                                        reading)
    except Exception as refusal:
        context, output, carried, failed = loaded, utils.run_whole(loaded.run_job)[1], [], refusal
        for name in switched:
            try:
                context, output = connected_run(run, blocks, universe, {
                    other: 'Yes' if other in carried or other == name else 'No'
                    for other in switched}, reading)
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


def quote_run(run, reading=Context):
    """`(output, quotes, quoted, note)`: `run` valued with the book's own quotes CONNECTED - the
    blocks its factors are built from refitted with `Quote_Sensitivity` on (`calibrated`), its risk
    read in the quotes as quoted (`quote_rows`) - and `note` naming each block read on its factors
    instead, and why. `reading` makes the contexts it loads on (`spine.reading`).

    THE REFIT IS THE MARKET'S, NOT THE BOOK'S: kept on the live book (`Book.calibrations`) by the
    hash of all a fit reads - the market and the digests of the files it loaded, the calendar its
    benchmarks roll on among them - and the blocks refitted, a later run over that market - a
    booking, a second reader - values its own deals on it, one at a time from a zero gradient."""
    loaded = load(run, reading())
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
        run, as_json({name: prices[name] for name in blocks}), universe, loaded, reading)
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


def consolidated_risk(document):
    """The consolidated view's whole computation: ONE base valuation with `Greeks: 'First'` over
    the book as it stands, in its own Context.

    One run, because the gradient is taken off the root netting set and the `mtm` frame's per-deal
    rows ride free in the same forward pass. Counterparties do not enter here; that is what makes
    this the CONSOLIDATED view and `/book/xva` the per-set one.

    `per_deal` is the frame's TOP-LEVEL rows, one per trade, so `mtm` is exactly their sum: a
    structure's legs and a set's members are inside the row their container reports, and adding
    them again would double the book. `in_sets` is the rows one level inside a top-level netting
    set - each trade it holds, on the same footing and never summed. A book holding nothing live
    never reaches a run.

    THE RISK IS IN QUOTE SPACE where the book's factors are built from quotes (`quote_run`):
    `quotes` is the derivative per unit of each quote as quoted, `quoted` the factors those rows
    stand for, and `greeks` every factor's own row beside them; `quote_note` names each block
    read on its factors instead, and why.
    """
    run = dict(document, Calc=dict(document['Calc'], Calculation=dict(
        document['Calc']['Calculation'], Object='BaseValuation', Greeks='First')))
    answer = {'as_of': as_of(), 'currency': structures.reporting_currency(document),
              'mtm': 0.0, 'per_deal': [], 'in_sets': [], 'greeks': [], 'quotes': [],
              'quoted': [], 'quote_note': None}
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
        if key in held:
            path = held[key][0]['deal_path']
            unit = None if marks.get(path) is None else PnL.per_unit(marks[path], nets[key])
            answer.append({'deal_path': path, 'portfolio': row['portfolio'],
                           'agreement': row['agreement'], 'quantity': row['quantity'],
                           'unit': unit, 'value': None if unit is None else unit * row['quantity']})
    return answer


class DealMark(Answer):
    """One node's mark in the consolidated risk: a top-level node, or a trade a set holds."""
    fields = [
        F('reference', 'Text', default=REQUIRED, description="The node's reference in the book"),
        F('deal_path', 'Text', default=REQUIRED,
          description='Where the node sits in the book file, blank where its reference is not '
                      'unique in the book'),
        F('value', 'Float', default=REQUIRED,
          description="The node's value to the bank in the book's report currency at the book's "
                      'date, positive where the counterparty owes the bank, a netting set\'s being '
                      'the sum of its trades before any collateral')]


class FactorRisk(Answer):
    """One point of one price factor in the consolidated risk."""
    fields = [
        F('factor', 'Text', default=REQUIRED, description='The price factor'),
        F('tenor', 'Table', convention=True,
          description='The coordinates of the point on the factor, absent on a factor with none '
                      'such as a spot'),
        F('value', 'Float', default=REQUIRED,
          description="The change in the whole book's value per unit change of the factor at the "
                      'point, in the report currency'),
        F('level', 'Float', default=REQUIRED,
          description="The factor's own level at the point: a spot, a rate, a volatility"),
        F('risk', 'Float', default=REQUIRED,
          description="The change in the book's value, in the report currency, for an up move of "
                      'the factor by the step the risk is read per'),
        F('per', 'Text', default=REQUIRED,
          values=['per 1%', 'per bp', 'per vol point', 'per 1% of hazard', 'per unit'],
          description='The step the risk is read per: per 1% a relative move of one percent, per bp '
                      'one basis point, per vol point one volatility point, per 1% of hazard one '
                      'percent of the hazard rate, and per unit one unit of the factor as stored')]


class QuoteRisk(Answer):
    """One market quote in the consolidated risk."""
    fields = [
        F('block', 'Text', default=REQUIRED,
          description='The market prices block the quote belongs to'),
        F('quote', 'Text', default=REQUIRED, description="The quote's label within its block"),
        F('value', 'Float', default=REQUIRED,
          description="The change in the book's value per unit change of the quote as quoted, "
                      'through the calibration that builds the factor from it, in the report '
                      'currency'),
        F('level', 'Float', default=REQUIRED, description='The quote as quoted'),
        F('risk', 'Float', default=REQUIRED,
          description="The change in the book's value, in the report currency, for a move of the "
                      'quote by the step the risk is read per'),
        F('per', 'Text', default=REQUIRED, values=['per vol point', 'per unit'],
          description='The step the risk is read per: per vol point for a volatility quote, per '
                      'unit of the quote as quoted for any other')]


class PositionMark(Answer):
    """One position's share of the mark of the node that prices it."""
    fields = [
        F('deal_path', 'Text', default=REQUIRED,
          description='The node of the book file that prices the position'),
        F('portfolio', 'Text', default=REQUIRED,
          description="The node of the book's tree the position sits in"),
        F('agreement', 'Text', default=REQUIRED,
          description='The agreement, or else the netting set, the position sits under'),
        F('quantity', 'Float', default=REQUIRED,
          description="The position in units of the trade's terms as written, positive where the "
                      'bank holds the terms as written and negative where it holds the other side'),
        F('unit', 'Float', default=REQUIRED,
          description="The value of one unit of the terms, the node's value shared over every "
                      'position held in it, in the report currency, blank where it has none'),
        F('value', 'Float', default=REQUIRED,
          description="The position's share of the node's value, its quantity times the unit, in "
                      'the report currency, blank where the node has no value or its positions net '
                      'to nothing')]


class RiskView(Answer):
    """`GET /book/risk`: the whole book's value and first-order risk, every counterparty at once."""
    fields = [
        F('as_of', 'Text', default=REQUIRED,
          description="When the risk run was computed, on the service's clock, a read answered "
                      "from a stored run keeping that run's time"),
        F('etag', 'Text', default=REQUIRED,
          description="The hash of everything the risk run read, not the book file's own hash"),
        F('currency', 'Text', default=REQUIRED,
          description="The book's report currency, which every value and risk of the read is "
                      'stated in'),
        F('mtm', 'Float', default=REQUIRED,
          description="The book's value to the bank, the sum of the top-level nodes' values"),
        F('per_deal', 'Table', sub_fields=DealMark.fields,
          description="One row per top-level node of the book, each netting set and structure "
                      'once with its net value'),
        F('in_sets', 'Table', sub_fields=DealMark.fields,
          description="Each trade a top-level netting set holds, already inside its set's value "
                      'and never to be added to it'),
        F('per_position', 'Table', sub_fields=PositionMark.fields,
          description='Each position the asking seat is shown on a priced node, none where no '
                      'record is kept'),
        F('greeks', 'Table', sub_fields=FactorRisk.fields,
          description="The book's first-order sensitivity to each point of each price factor"),
        F('quotes', 'Table', sub_fields=QuoteRisk.fields,
          description="The book's first-order sensitivity to each market quote its factors are "
                      'built from'),
        F('quoted', 'Table', default=REQUIRED,
          description='The price factors the quotes stand for, whose sensitivities are among the '
                      "greeks too and are never added to the quotes' sensitivities"),
        F('quote_note', 'Text', default=REQUIRED,
          description='Why some quote blocks were read on their factors rather than their quotes, '
                      'blank where every block reached the risk')]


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
    and `quote_note` names each block read on its factors instead, and why. `per_position` is each
    position's own mark (`marked_positions`), those the seat `actor` sees (`spine.visible`).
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
    """The diary half as ONE unit of queued work: the deals of `compiled`, the book `document`'s
    diary compile (`diary_of`), constructed, their schedules bound and read, and nothing priced.

    It rides the same single-worker queue at a base valuation's cost class, so a diary jumps a
    simulation among the jobs still waiting and never sits behind one - and never runs on the poll
    path, a deal setup over the whole market being seconds rather than milliseconds.
    """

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
    containers, found = mapping['Instrument']['containers'], {}

    def frame(node):
        return spine.instrument_address(node) not in known and (
            is_set(node) or node['Instrument']['.Deal'].get('Object') in containers
            and any(spine.instrument_address(inner) in known
                    for _, inner in walk_job_deals(node.get('Children', []))))

    for path, node in walk_job_deals(document, frame):
        if not frame(node):
            found.setdefault(spine.instrument_address(node), []).append(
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
                dict(node, client=set_terms(placed)[0] or None))
    return held


#: The two event types a position is made of - what `positions_behind` counts past the pin.
POSITION_EVENTS = ('fill', 'amendment')


def record_positions(book):
    """The positions of `book` AT THE RECORD'S HEAD per INSTRUMENT AND AGREEMENT, keyed exactly as
    the book prices a node (`spine.nets`).

    The record keys a position where it sits, instrument by agreement by portfolio, and the file
    prices the node of those terms under that agreement's set, so the two meet there: the rows of
    one summed over its portfolios. Terms a restrike moved stand at nothing, as a position closed
    out does, so a node of them prices at nothing and is no disagreement.
    """
    heads = {}
    for row in spine.positions_of(book, folds=folds()):
        head = heads.setdefault((row['instrument'], row['agreement']), {
            'instrument': row['instrument'], 'netting_set': row['agreement'], 'quantity': 0.0,
            'counterparty': row['counterparty'], 'last_lsn': 0})
        head['quantity'] += row['quantity']
        head['last_lsn'] = max(head['last_lsn'], row['last_lsn'])
    return heads


def amended_head(moved, instrument):
    """The instrument `instrument`'s amendment chain ends at, `moved` being `{instrument:
    amended_to}` - the terms the file holds a restruck deal under."""
    seen = set()
    while instrument in moved and instrument not in seen:
        seen.add(instrument)
        instrument = moved[instrument]
    return instrument


def reconciled(document):
    """Where the book file and the record disagree, the record read AT ITS HEAD.

    THE FILE IS THE SUBJECT rather than the output: it keeps its content - the market data is not
    in the fold at all, and a hand edit is the desk's own act - and the fold says what the two
    disagree about. THEY MEET WHERE THE BOOK PRICES: the first node of a position's terms under its
    agreement's set prices at the record's net and any other node of them is ignored
    (`spine.compiled_job`), so how many nodes carry a position is no disagreement - an unwind filed
    against the node it unwinds is one node and two fills. What they can disagree about is a
    position no node carries, which nothing prices (`in_record_not_in_file`), and a node no
    position carries, which prices as written (`in_file_not_in_record`): each row names its
    `netting_set`, the trade's `reference` - off the record's own copy of the terms where the file
    lost it - and the `client`'s name, the file's row its `deal_path`.

    THE FOLD IS AT THE HEAD and never at the pin. A booking whose file write did not land is the
    one failure this verb exists to name, and it lives entirely past the pin; folding there would
    make it invisible by construction.
    """
    record = record_positions(book_name(document))
    held = held_at(document, {address for address, _ in record})
    lost = [row for key, row in sorted(record.items()) if row['quantity'] and key not in held]
    names, clients = named_trades(document, {row['instrument'] for row in lost}), client_names()
    return {
        'in_record_not_in_file': [
            dict({key: row[key] for key in ('instrument', 'netting_set', 'quantity', 'last_lsn')},
                 reference=names.get(row['instrument'], {}).get('reference'),
                 client=clients.get(row['counterparty'], row['counterparty']))
            for row in lost],
        'in_file_not_in_record': [
            dict(node, instrument=key[0], netting_set=key[1],
                 client=clients.get(node['client'], node['client']))
            for key in sorted(held, key=str) if key not in record for node in held[key]],
        'terms_mismatch': terms_moved(document)}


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
    """`{entity: name}` for every legal entity the record declares."""
    return {entity: row['name'] for entity, row in spine.declared_entities().items()}


def terms_moved(document):
    """`[{agreement, deal_path, fields}]` - every netting set of the file materialising a declared
    agreement whose paper is not the terms legal declared (`spine.off_paper`), with the fields the
    two disagree on."""
    declared, found = spine.off_paper(document), []
    for path, node in netting_sets(document):
        held = paper(node['Instrument']['.Deal'])
        fields = moved_fields(held, declared.get(held.get('Reference'), held))
        if fields:
            found.append({'agreement': held['Reference'], 'deal_path': path, 'fields': fields})
    return found


def moved_fields(one, other):
    """The fields the two blocks of terms `one` and `other` state differently, sorted."""
    return sorted(key for key in set(one) | set(other) if one.get(key) != other.get(key))


#: How many fields a restrike's sentence names one by one before it counts them instead.
FEW_FIELDS = 3


def restrike(was, became):
    """`(changed, words)` for the terms `was` restruck to `became`: `[{field, was, became}]` in
    wire form, and what the strip's sentence says of them - each field with its two values where
    few, one holding legs by its name alone, else how many. None and nothing where either is not
    held."""
    if was is None or became is None:
        return None, ''
    changed = [{'field': field, 'was': was.get(field), 'became': became.get(field)}
               for field in moved_fields(was, became)]
    if len(changed) > FEW_FIELDS:
        return changed, ': {} fields'.format(len(changed))

    def said(row):
        held = [plain(row[side]) for side in ('was', 'became')]
        return row['field'] if any(isinstance(one, (tuple, dict)) for one in held) else (
            '{} {} to {}'.format(row['field'], *held))

    return changed, ': ' + ', '.join(map(said, changed))


def behind(pinned, book):
    """How far the record has moved since the file was written: every event, and the FILLS AND
    AMENDMENTS of `book` among them, which are the only ones its positions can be made of.

    Two numbers because one will not do: a policy, a fixing, an attestation or another book's trade
    moves `events_behind` and changes no position of this one, so it is not a signal that the file
    has drifted.
    """
    def counted(log):
        head = log.head()[0]
        return {'events_behind': head - pinned['lsn'],
                'positions_behind': sum(1 for frame in log.frames(start_lsn=pinned['lsn'] + 1)
                                        if frame['event_type'] in POSITION_EVENTS
                                        and frame['book'] == book)}

    return spine.folded(counted)


def pin_of(document):
    """`{lsn, head}` the book file was last hydrated at, or None where nothing pinned it - a file
    written on a box that records nothing carries no pin at all."""
    pin = document.get(SPINE_PIN) or {}
    return {'lsn': pin['lsn'], 'head': pin['head']} if 'lsn' in pin else None


def spine_block(document):
    """The record's position beside the file's, for the one read a client starts with: the LSN the
    file was hydrated at and how far the log has moved since, and `head_lsn`, where the log stands -
    what a client asks the strip past; and `close`, the market the record
    designates for the P&L - null where it designates none - whether an official close `stands`
    declared on it, what every read of a marked close reads, and whether the book is `marked` on
    it for its own base day (`pnl_marks`).

    NO DIVERGENCE HERE. Counting it means folding the whole log, which is linear in the history and
    this is the verb a client starts with, the MCP tool's first call and the web's poll; the two
    behind counts are a walk from the pin and cost what the walk costs. `/book/reconcile` is where
    a desk asks what the two disagree about, and it pays in full on demand.
    """
    if not spine.configured():
        return None
    pinned, (market, closes, marks) = pin_of(document), pnl_marks(document, designated=False)
    block = {'lsn': None, 'head': None, 'head_lsn': spine.pin()['lsn'], 'events_behind': None,
             'positions_behind': None, 'paper': spine.papered(), 'close': {
                 'market': market['name'], 'stands': bool(closes),
                 'marked': spine.base_day(document) in marks}}
    return block if pinned is None else dict(block, **pinned, **behind(pinned, book_name(document)))


def answered(rows, lsn=None):
    """Every diary row as the RECORD answers it: each carrying the `agreement` it is due under -
    its netting set, where the record declares that agreement, else None - a payment or a premium
    reading what the filing standing against its key says (`verbs.settlement`): a bare `settled`
    settles it, money settles it once the movements in its currency reach its amount, and a row
    part paid reads `due` with what is `settled` and what is `outstanding`. One due under an
    agreement is settled only by a payment naming it where a payment against its key names any,
    and one the bank pays under an agreement a hold stands on carries the hold, `held`, `{reason,
    since}` (`spine.holds`); a fixing the declared sources hold a print for carries the
    administrator that printed it, and an expiry whose choice somebody elected needs nothing.

    ONE fold and one resolution for the whole diary, never one per row, and it asks for exactly the
    indices its own rows name. A READ REFUSES NOTHING: an index no `fixings` policy orders comes
    back unresolved and its rows read due with the reason on them, rather than taking the verb down;
    a print for an index no deal here names is nothing to this read. Where no home is configured
    the compile's own answers are the only ones there are, under no agreement.
    """
    if not spine.configured():
        return [dict(row, agreement=None) for row in rows]
    state = spine.lifecycle(lsn)
    moved = {row['subject']: row for row in state['transitions']}
    declared, paid, against = {row['agreement'] for row in spine.agreements(lsn)}, {}, {}
    verbs = spine.package().verbs
    for row in spine.cash(lsn):
        if row['kind'] == verbs.PAYMENT and row['agreement']:
            paid.setdefault(row['subject'], set()).add(row['agreement'])
        if row['kind'] in verbs.SETTLES:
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
        owes = settled.get('outstanding', row['amount'])
        held = holds.get(agreement) if row['kind'] in verbs.SETTLES and owes is not None \
            and owes < 0 and (status or row['state']) != verbs.SETTLED else None
        answers.append(dict(
            row, agreement=agreement, state=status or row['state'], **settled,
            **({'held': held} if held else {}),
            needs=None if elections.get(row['instrument']) else row['needs'],
            source=printed['source'] if printed else row['source'],
            reason=UNRESOLVED.format(row['index']) if row['index'] in unresolved else row['reason'],
            observed=printed['value'] if printed and row['observed'] is None else row['observed']))
    return answers


def announced(document, rows=None):
    """The book's own diary `rows` - the hub's (`hub_diary`) where none are handed in - with the
    premiums its fills move beside them (`spine.premiums`) and every row the standing official
    close left unsettled that neither announces (`spine.carried`), so money due and unpaid stays on
    the diary whatever the book's date, under its own key and due date; in the diary's order and
    each as the record answers it (`answered`) - none where no home is configured."""
    rows = hub_diary(document)['rows'] if rows is None else rows
    if not spine.configured():
        return answered(rows)
    own = rows + spine.premiums(book_name(document), folds())
    read = {row['key'] for row in own}
    carried = spine.carried(official_market(), folds())
    return answered(spine.ordered(own + [row for row in carried if row['key'] not in read]))


def official_market():
    """The market a desk's official close is declared on where a close names none: the one the
    `tiers` policy designates for the P&L, else `official`."""
    return spine.designation(spine.PNL) or OFFICIAL_MARKET


#: What the record answers of a diary row (`answered`, `close_verdict`): a close carrying the row
#: files it without them, to be answered again.
ANSWERED = ('agreement', 'settled', 'outstanding', 'age', 'held')


def diary_document(document):
    """`document` with its `Calculation` held to what the diary reads of it (`Diary.READS`), so a
    field only a valuation reads neither refuses a diary nor moves its etag."""
    calculation = document['Calc']['Calculation']
    return dict(document, Calc=dict(document['Calc'], Calculation={
        key: calculation[key] for key in Diary.READS if key in calculation}))


def diary_etag(compiled):
    """What a DIARY reads, hashed - its cache key and the etag the answer carries.

    The deals of its compile `compiled` (`diary_of`), at the record's nets and prints, what the
    diary reads of the calculation (`diary_document`) and the calendar the schedules roll on
    (`stamp`). NOT the market: a schedule is built from terms and a day, so a tick that moves every
    value moves no row, and keying on the market would throw the compile away on every beat of the
    cadence.
    """
    return stamp(compiled, 'Deals', 'Calculation', 'CalendDataFile')


def diary_of(document, actor, wait=True):
    """The book's diary, read on a MISS and cached under the etag of what its compile holds - the
    `/book/risk` discipline: the book compiled at the record's nets and prints on the request
    thread, and its schedules read on the QUEUE. Two asks over an unmoved book and record are ONE
    job: the result id is that etag's own, so the second submission coalesces onto the first and
    both are served the id they share.

    `actor` is the seat the QUEUE admits the compile under: the request's, where the settlement
    export and the close name one, and the deployment's own on the reads (`hub_diary`).

    ADMISSION IS ASKED BEFORE THE CACHE IS READ. `submit` asks for every job that reaches the queue,
    which is the miss; a HIT reaches no queue, and a warm cache that answered a seat the cold one
    refuses would make the settlement file a desk instructs payments from a function of who asked
    first. The miss therefore asks twice, which is one fold against the compile it is guarding.

    With `wait` false a miss queues the compile and answers None until it has landed: a read that
    may not wait on the one worker, behind whatever runs there, takes the diary that way.
    """
    spine.admit(spine.TELEMETRY, actor, book_name(document))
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
        kept = live_book().diaries.get(etag)
        if kept is not None:
            return kept
        queued(Job(result_id, DiaryJob(document, compiled), {}, spine.TELEMETRY, actor=actor,
                   book=book_name(document)))
        stored = waited(result_id) if wait else EXECUTOR.result(result_id) or {}
        if stored.get('status') == 'done':
            return live_book().diaries.put(etag, dict(stored['stats']['Diary'], etag=etag,
                                                      result_id=result_id))
        # SUCCESSES ONLY, the `/book/risk` discipline: a diary that failed on what its etag does
        # not hold - the market - must re-run once the desk fixes it
        if stored.get('status') == 'error':
            EXECUTOR.forget(result_id)
    if not wait:
        return None
    raise HTTPException(422, 'the book will not compile a diary: {}'.format(stored.get('error')))


def hub_diary(document, wait=True):
    """The diary a READ answers from: the hub's own cache, compiled under `DV_SPINE_ACTOR` with the
    request's seat set aside (`spine.deployed`) - a read runs under no requester, whose seat only
    narrows what it is answered. `wait` is `diary_of`'s."""
    with spine.deployed() as seat:
        return diary_of(document, seat, wait)


def waited(result_id):
    """The stored result once the worker publishes it. A diary is asked for interactively, so the
    request waits on the one worker rather than handing back an id to poll."""
    deadline = time.monotonic() + DIARY_SECONDS
    while time.monotonic() < deadline:
        stored = EXECUTOR.result(result_id)
        if stored is not None and stored['status'] in ('done', 'error'):
            return stored
        time.sleep(0.02)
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
    number refuses by name rather than reading as one in silence.
    """
    if since is None or since == '':
        return None
    try:
        return int(since)
    except ValueError:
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


@app.get('/book/reconcile', summary='Where the book file and the record disagree')
def book_reconcile(actor: str = None):
    """The record's positions AT ITS HEAD, against the deals the book file holds.

    A READING and never a refusal: the desk books what it books and the record says where the copy
    has drifted - a hand edit, or a booking whose file write failed after the event landed, becomes
    visible instead of silent, the fold being taken AT THE HEAD over the positions of the book the
    file names. `events_behind` counts every event since the file was written and
    `positions_behind` the book's fills and amendments among them, which are the only ones that can
    move a row here. `actor` is the seat reading, which sees the rows
    of the instruments held at the nodes it acts at (`sighted`). 404 where no home is configured.
    A file nothing has pinned - written before its record, or landed by another system - answers
    its three counts null and its lists all the same, a deal nobody booked being what a take-on
    fills (`POST /book/deals`).
    """
    document, _ = recording().read()
    pinned = pin_of(document)
    see = sighted(document, spine.sight(actor))
    return dict({name: [row for row in rows if see(row.get('instrument'))]
                 for name, rows in reconciled(document).items()},
                **(dict(lsn=pinned['lsn'], **behind(pinned, book_name(document))) if pinned
                   else dict.fromkeys(('lsn', 'events_behind', 'positions_behind'))))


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


#: Where a ticket stands, the words a position's tickets and its own status are read in.
TICKET_STATES = ['unticketed', 'approved', 'rejected', 'pending']


class Ticket(Answer):
    """One clip of a position under the ticket that last booked it - a fill's, or a restrike's."""
    fields = [
        F('ticket', 'Text', default=REQUIRED,
          description="The hash of the book's plan once the trade landed with the trade's own "
                      'fields, which an approval signs, blank where the trade was filed with none'),
        F('tier', 'Text', default=REQUIRED,
          description="The approval tier the ticket fell in, named by the desk's tiers policy, "
                      'blank where no tiers policy routed it'),
        F('fell_past', 'Table', default=REQUIRED,
          description='One sentence per check an earlier tier failed the ticket on, empty where '
                      'it fell in the first tier and blank where no tier routed it'),
        F('lsn', 'Integer', default=REQUIRED,
          description="The record's position of the fill or restrike that ticketed this clip"),
        F('actor', 'Text', default=REQUIRED,
          description='The seat that filed that fill or restrike, the booker a second seat signs '
                      'after'),
        F('at', 'Text', default=REQUIRED,
          description='When that fill or restrike is true: the time it states, else the time the '
                      'record took it'),
        F('quantity', 'Float', default=REQUIRED,
          description="The clip's quantity in units of the terms the position now stands in, "
                      'positive where the bank holds the terms as written'),
        F('instrument', 'Text', default=REQUIRED,
          description="The address of the terms the clip was first filled under, which a "
                      "restrike leaves behind the position's own"),
        F('execution_reference', 'Text', default=REQUIRED,
          description='The execution identifier the fill was booked with, the quote identifier '
                      'where a quote was accepted'),
        F('fill', 'Integer', default=REQUIRED,
          description="The record's position of the clip's first fill, which a restrike never "
                      'moves'),
        F('status', 'Text', default=REQUIRED, values=TICKET_STATES,
          description='Where the ticket stands: unticketed, no tiers policy stood when it landed; '
                      'approved, the last verdict counted signs it; rejected, the last verdict '
                      'counted refuses it and the trade still stands; pending, no verdict counts '
                      'yet, the booker\'s own never counting under four eyes'),
        F('waits_on', 'Text', default=REQUIRED,
          description='Who the ticket waits on, in the words of its tier, blank unless it is '
                      'pending')]


class Position(Answer):
    """One position the record holds - an instrument, under an agreement, in a portfolio - and
    where the book file holds it."""
    fields = [
        F('instrument', 'Text', default=REQUIRED,
          description="The address of the trade's terms as they stand, which a restrike moves"),
        F('agreement', 'Text', default=REQUIRED,
          description='The agreement the fills named, else the reference of the netting set the '
                      'trade sat under'),
        F('portfolio', 'Text', default=REQUIRED,
          description="The node of the book's tree the position sits in, blank where the fill "
                      'named none and no book was named'),
        F('book', 'Text', default=REQUIRED,
          description='The book the opening fill was filed under, blank where it named none'),
        F('counterparty', 'Text', default=REQUIRED,
          description='The legal entity the latest fill on the position named'),
        F('quantity', 'Float', default=REQUIRED,
          description="The bank's net position in units of the terms as written, the sum of its "
                      'fills, positive where it holds the terms as written - their own buy or '
                      'sell included - and negative where it holds the other side'),
        F('clips', 'Integer', default=REQUIRED,
          description='How many fills are netted into the position'),
        F('amended_to', 'Text', default=REQUIRED,
          description='The terms the position was restruck onto, blank where it was not'),
        F('first_lsn', 'Integer', default=REQUIRED,
          description="The record's position of the fill or restrike that opened the position"),
        F('last_lsn', 'Integer', default=REQUIRED,
          description="The record's position of the last fill or restrike that moved it"),
        F('booked', 'Container', description='The fill that booked the position first, carried '
                                             'through every restrike', sub_fields=[
            F('lsn', 'Integer', default=REQUIRED,
              description="The record's position of that fill"),
            F('actor', 'Text', default=REQUIRED, description='The seat that filed it'),
            F('at', 'Text', default=REQUIRED,
              description='When it is true: the time it states, else the time the record took '
                          'it')]),
        F('tickets', 'Table', sub_fields=Ticket.fields,
          description='One entry per clip, under the ticket that last booked it'),
        F('status', 'Text', default=REQUIRED, values=TICKET_STATES,
          description="Where the position's tickets stand, the first of rejected, pending, "
                      'approved and unticketed any of them reads, which is workflow and moves no '
                      'number: a pending trade prices all the same'),
        F('pending', 'Float', default=REQUIRED,
          description='The quantity of the clips whose tickets are pending, in units of the terms '
                      'as written'),
        F('judged_at', 'Text', default=REQUIRED,
          description="The deepest node of the book's tree holding every position in the "
                      'instrument, where a restrike, an election or a delete of it is judged, '
                      'blank where none is held'),
        F('expired', 'Date', default=REQUIRED,
          description="The day the trade expired, as of the book's date, blank where it has not"),
        F('settles', 'Date', default=REQUIRED,
          description="The last day an expired trade still pays on after the book's date, until "
                      'which it stands, blank where it has not expired'),
        F('deal_paths', 'Table', default=REQUIRED,
          description="Where the book file holds the terms under the position's netting set, the "
                      'first priced at the net and empty where the file does not hold them'),
        F('reference', 'Text', default=REQUIRED,
          description="The trade's reference where the book file holds it, blank where it does not"),
        F('object', 'Text', default=REQUIRED,
          description="The trade's type where the book file holds it, blank where it does not")]


class PositionsView(Answer):
    """`GET /book/positions`: the positions standing at the record's head."""
    fields = [F('positions', 'Table', sub_fields=Position.fields,
                description='Every position standing as the record now stands that the asking '
                            'seat is shown, an expired one until its last payment')]


@app.get('/book/positions', summary="The record's positions, each where the book file holds it")
def book_positions(actor: str = None):
    """`{positions}` - every position standing on the record at its head, as the fold keys it:
    the instrument, the agreement and the portfolio it sits under, its counterparty, the NET
    quantity in units of the instrument and the clips behind it, `booked`, the fill that booked it
    first - `{actor, lsn, at}` - which a restrike carries onto the terms it moves it to, and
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
    null where it was routed before they were filed - and, while pending, `waits_on`, that tier's
    sentence for the seat it wants - a restrike's in place of the clips it restruck - `status` the
    first of `spine.STATUSES` among them, a rejected ticket holding no quantity deciding nothing
    (`spine.decides`), and `pending` the quantity awaiting a second seat: a pending trade prices,
    settles and exports all the same - the status is workflow, not economics. `actor` is the seat
    reading, which sees the positions under the nodes it holds any grant at (`spine.visible`), its
    own tickets' waits among them. 404 where no home is configured.
    """
    document, _ = recording().read()
    standing = spine.visible([row for row in spine.standing(folds=folds())
                              if row['quantity'] or row['amended_to'] is None], spine.sight(actor))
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
    answer = []
    for row in rows:
        paths = [node['deal_path'] for node in held.get((row['instrument'], row['agreement']), ())]
        deal = deal_at(document, paths[0])['Instrument']['.Deal'] if paths else {}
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


class ActivityRow(Answer):
    """One line of the record's strip: an event's envelope and what the service tells of it."""
    fields = [
        F('lsn', 'Integer', default=REQUIRED, description="The event's position in the record"),
        F('record_time', 'Text', default=REQUIRED,
          description='When the record took the event, on its writer\'s clock in UTC'),
        F('effective_time', 'Text', default=REQUIRED,
          description='When the fact is true, as its filer stated it, blank where it states none '
                      'and is true when recorded'),
        F('actor', 'Text', default=REQUIRED,
          description='The seat the event is filed under, writer for what the record says in its '
                      'own voice'),
        F('event_type', 'Text', default=REQUIRED,
          description="The kind of fact, one of the record's acts, each explained where the "
                      'documentation says what a seat may do'),
        F('book', 'Text', default=REQUIRED,
          description='The book the event names, blank for a fact of the whole firm'),
        F('summary', 'Text', default=REQUIRED,
          description='What the event is about, in one sentence, a price on a booking being per '
                      'unit in the currency it was stated in'),
        F('by', 'Text', default=REQUIRED,
          description='Who did it: the filing seat, the refused seat on a refusal, or the tier on '
                      'an approval the record gave itself'),
        F('deal_path', 'Text', default=REQUIRED,
          description="Where the book file holds the trade's terms as they stand now, blank where "
                      'the event is about no trade or the file does not hold it'),
        F('agreement', 'Text', default=REQUIRED,
          description='The agreement the event is about or the trade sits under, blank where it '
                      'names none'),
        F('entity', 'Text', default=REQUIRED,
          description='The legal entity a declaration of an entity or an agreement is about, blank '
                      'on every other event'),
        F('changed', 'Table', default=REQUIRED,
          description='On a restrike, each field the terms moved, blank on any other event',
          sub_fields=[
              F('field', 'Text', default=REQUIRED, description='The field of the terms'),
              F('was', 'Text', default=REQUIRED,
                description='What the field stated before the restrike, as the book file '
                            'writes it'),
              F('became', 'Text', default=REQUIRED,
                description='What the field states after it, as the book file writes it')])]


class ActivityPage(Answer):
    """`GET /book/activity`: one page of the record's strip."""
    fields = [
        F('lsn', 'Integer', default=REQUIRED,
          description="The position the next page is asked from, the last line's, or the "
                      "record's latest where the page has none"),
        F('rows', 'Table', sub_fields=ActivityRow.fields,
          description='The events of the page, oldest first')]


@app.get('/book/activity', summary="The record's own strip - one line per event")
def book_activity(since: str = None, limit: int = 200, actor: str = None, deal_path: str = None,
                  agreement: str = None, entity: str = None):
    """`{lsn, rows}` - one line per event, newest last, beside the cursor to ask again from.

    THE FOLD OPENS NO BODY: the `activity` fold reads envelopes alone and every type in the
    vocabulary, so it costs the length of the history rather than the price of a key, and a type
    the declared table has no sentence for renders its own name rather than dropping out of the
    sequence. THE PAGE IS TOLD (`told`): this box opens the bodies of the rows it answers, so each
    names what it is about and who did it, and says what it opens - a restrike, what it moved.

    A PAGE WALKS THE RECORD FORWARD. With `?since=` it is the OLDEST `limit` rows after that
    position and the cursor is THE LAST ROW DELIVERED, so a reader asking again with the cursor it
    was given reaches every event in turn and steps over none; with no `?since=` it is the NEWEST
    `limit` rows - the first paint of a strip - and the cursor is the head the fold reached. That
    fold advances the strip's own `(lsn, state)` pair, the pair a fold takes, a strip's state being
    its history, and never a seed FILE, which is minted at a close and is not what a page wants;
    it applies only what came after, though the log still parses its segments to reach that
    position, so a PAGE SAVES THE ROWS AND NOT THE READ.

    An empty `?since=` is no `since` at all - a strip's first paint sends one - while `?since=0`
    is a position and walks from genesis; one past the head answers the head with no rows, and a
    `?limit=` of zero or less answers no rows and hands the cursor back unmoved, so a walker
    never steps over what it did not read. `actor` is the seat reading, which sees the events of
    the books it holds a grant at - an envelope names no node - the cursor walking past the rest.
    404 where no home is configured.

    `deal_path` asks for ONE TRADE: the rows that open the node at that path, which a restrike
    keeps while it moves the instrument, so every earlier set of terms the restrikes link to it is
    the trade's too. `agreement` and `entity` ask for the rows opening that agreement or that
    legal entity, a client's history. The page and its cursor walk the rows asked for alone, every
    row being told to find them - asked by more than one, the rows opening each.
    """
    recorded()
    projections = spine.package().projections
    projector = projections.PROJECTORS['activity']
    start, wanted = read_lsn(since), max(limit, 0)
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
        return [dict(row, by=row['actor'], deal_path=None, agreement=None, entity=None,
                     changed=None) for row in rows]


def telling(rows):
    """The strip's `rows`, each its `summary` naming the trade, agreement or client it is about -
    a refusal, a hold and a release with the reason it states - `by` who did it - the refused seat
    on a denial, the tier on the hub's own approval - and the `deal_path`, `agreement` and
    `entity` it opens, null where it names none. A restrike's `changed` is the fields it moved
    (`restrike`), null on every other row and where this box's store lacks either set of terms. A
    box serving no book names a trade off the record's own copy of its terms, at no path."""
    if not rows:
        return rows
    document = None if BOOK is None else BOOK.read()[0]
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
    # a row opens the terms the file holds now, a restruck deal's last
    moved = {row['instrument']: row['amended_to'] for row in standing if row['amended_to']}
    now = {instrument: amended_head(moved, instrument) for instrument, _ in held.values()
           if instrument}
    names = named_trades(document, set(now) | set(now.values()))
    writer, moved_under = spine.package().vocabulary.WRITER, spine.package().verbs.moved_under

    def said(row):
        kind, body, actor = row['event_type'], bodies.get(row['lsn']), row['actor']
        instrument, act = held.get(row['lsn'], (None, None))
        answer = {'by': actor, 'deal_path': None, 'agreement': None, 'entity': None,
                  'changed': None}
        if body is None:
            return answer
        if instrument is not None:
            position = holders.get(instrument, {})
            what = '{} for {}'.format(
                names.get(instrument, {}).get('reference') or instrument[:12],
                clients.get(position.get('counterparty'), position.get('counterparty')))
            answer.update(deal_path=names.get(now[instrument], {}).get('deal_path'),
                          agreement=body.get('agreement') or body.get('netting_set')
                          or position.get('agreement'))
        if kind == 'fill':
            quantity, price = float(body['quantity']), body.get('price')
            return dict(answer, summary='{} {}{} under {}{}, execution {}'.format(
                'booked' if quantity > 0 else 'unwound',
                '' if abs(quantity) == 1 else '{:g} of '.format(abs(quantity)), what,
                answer['agreement'], '' if price is None else ' at {:,.2f} {}'.format(
                    price, body.get('currency') or 'in a currency it does not name'),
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
                            'automatically: its tier needs no second seat'.format(what))
            if kind == 'approval':
                return dict(answer, summary='signed {}'.format(what))
            return dict(answer, summary='{} {}, execution {}{}'.format(
                body['status'], what, act['execution_reference'], money(body)))
        if kind == 'capability_denied':
            return dict(answer, by=body['subject'],
                        summary='refused: holds no {} scope over {}, so its {} was not '
                                'filed'.format(body['verb'], body['book'],
                                               body['attempted_type'].replace('_', ' ')))
        if kind == 'agreement_declared':
            return dict(answer, agreement=body['agreement'], entity=body['entity'],
                        summary='{} agreement {} ({}) with {}'.format(
                            'restated' if body.get('supersedes') else 'declared',
                            body['agreement'], body['kind'],
                            clients.get(body['entity'], body['entity'])))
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
    refusal as `unread`. `named` is empty where no book is served."""
    context = Context()
    answer = {'path_transform': context.path_map, 'file_transform': context.file_map, 'named': []}
    for key, name in (Context.named(BOOK.read()[0]) if BOOK is not None else {}).items():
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
    global BOOK
    marking(request, 'paths')
    with refusals():
        maps = {key: request[key] for key in ('path_transform', 'file_transform')}
    write_desk_file(PATHS_FILE, maps)
    if BOOK is not None:
        BOOK = Book(BOOK.path)
    return file_paths()


@app.post('/book/transition', summary='Move the state a party put a subject in')
def book_transition(request: dict):
    """`{subject, status, actor, amount?, asset?, kind?, reference?, value_date?, agreement?,
    reason?}` - file the operational state a party moved a subject to.

    `subject` is an ADDRESS: the derived cashflow key `GET /book/diary` carries on every row, or
    the instrument a trade books under. This is what a settlement and a confirmation say, and what
    takes a payment off what `GET /book/close/check` names `unsettled` - money nobody said had
    moved is carried and aged, never passed over.

    A SETTLEMENT THAT MOVED MONEY SAYS HOW MUCH: the signed `amount` from the bank's side
    (received positive, paid or posted negative), the `asset` it is an amount of, its `kind` -
    `payment` against a diary row's key, `premium` against a premium row's, `fee` against an
    instrument, `collateral` or `margin` against an agreement the record declares - the settlement
    system's own `reference`, and the `value_date` it settled on. `GET /book/cash` reads them
    back. Money settles a row once what moved against its key in its currency reaches its amount,
    and less leaves it due with the rest outstanding (`answered`), where a `settled` stating no
    amount settles it whole. A payment names the declared `agreement` it was paid under - the one
    its diary row carries - which the P&L shares it within, and must where its key is due under
    more than one netting set, refused by name here otherwise, the diary being what knows where a
    row is due.

    A HOLD ON THE BANK'S PAYMENTS: `held` against an agreement the record declares, with its
    `reason`, keeps every payment the bank owes under it out of the settlement file, listed apart
    as held, until `released` - with its own reason - lets them go; it is the `settle` seat's act,
    as every settlement is. A second hold restates the reason; a hold on paper nobody declared and
    a release with no hold standing refuse by name.

    A SUBJECT THE DIARY DOES NOT CARRY IS STILL A FACT. The record holds what it was told and a
    fold says what answers for it, so a state filed against a row the book has since paid away
    lands rather than refusing; what reads the two against each other is a projection. A seat the
    capabilities document does not scope for the act - `settle` a payment, a premium or a fee,
    `confirm` a confirmation, `collateral` money held under paper - is refused in the record's own
    words with the denial landed, which this verb does not restate. 404 where no home is
    configured.
    """
    document, _ = recording().read()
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
    the `determination` an agent ruled `{subject, ruling}`.

    The print is what `GET /book/close/check` waits on for a fixing, and the election what it waits
    on for an expiry vesting a choice. A knock, an expiry or an accrual follows from these and is
    refused by name, as is a price printed at zero or below. The writer admits it as it admits every
    append - a print is the firm's, at `mark` over `*`, and an election asks `book` at the deepest
    node holding every position in its instrument, read off the record and never off the caller -
    and a seat it refuses is answered in its own words with the denial landed. 404 where no home is
    configured.
    """
    document, _ = recording().read()
    filed = spine.apply_lifecycle(request.get('event_type'), request.get('body'),
                                  actor_name=request.get('actor'), book_name=book_name(document),
                                  effective_time=request.get('effective_time'), folds=folds())
    return recorded_at(filed, event_type=request.get('event_type'))


#: What a movement of money settles, and so what its subject names.
MOVEMENT_KIND = F(
    'kind', 'Text', default=REQUIRED, values=['payment', 'premium', 'fee', 'collateral', 'margin'],
    description="What the money settles: payment, a diary row's payment; premium, a fill's "
                'consideration; fee, a cost of a trade no diary row announces; collateral, the '
                "balance an agreement's call reads; margin, a balance beside it no call reads")
#: What a movement of money is about, by its kind.
MOVEMENT_SUBJECT = F(
    'subject', 'Text', default=REQUIRED,
    description="What the movement settles: a diary row's settlement address for a payment or "
                "premium, a trade's address for a fee, an agreement for collateral or margin")
#: The asset a movement of money is in.
MOVEMENT_ASSET = F('asset', 'Text', default=REQUIRED,
                   description='The currency or security the amount is in')


class Movement(Answer):
    """One movement of money a settlement filed on the record, a restatement standing in place of
    the one it corrects."""
    fields = [
        F('reference', 'Text', default=REQUIRED,
          description="The settlement system's own reference for the movement, under which a "
                      'restatement corrects it'),
        MOVEMENT_SUBJECT, MOVEMENT_KIND, MOVEMENT_ASSET,
        F('amount', 'Float', default=REQUIRED,
          description='The amount moved in the asset, positive where the bank received it and '
                      'negative where it paid or posted it'),
        F('agreement', 'Text', default=REQUIRED,
          description='The agreement the filing names the money paid under, blank where it names '
                      'none'),
        F('actor', 'Text', default=REQUIRED, description='The seat that filed the movement'),
        F('book', 'Text', default=REQUIRED, description='The book the movement is filed under'),
        F('supersedes_lsn', 'Integer', default=REQUIRED,
          description="The record's position of the filing under the same reference this one "
                      'corrects, blank on the first'),
        F('effective_time', 'Text', default=REQUIRED,
          description='The value date the money moved on, as an instant at midnight UTC'),
        F('lsn', 'Integer', default=REQUIRED, description="The record's position of the filing")]


class Balance(Answer):
    """What the movements of one kind, subject and asset sum to."""
    fields = [
        MOVEMENT_KIND, MOVEMENT_SUBJECT, MOVEMENT_ASSET,
        F('amount', 'Float', default=REQUIRED,
          description="The sum of the movements in the asset, positive where the bank holds it "
                      'net and negative where it has paid or posted it net'),
        F('movements', 'Integer', default=REQUIRED, description='How many movements are summed')]


class CashView(Answer):
    """`GET /book/cash`: the money the record's settlements moved."""
    fields = [
        F('movements', 'Table', sub_fields=Movement.fields,
          description='Every movement standing whose value date is on or before the day asked, '
                      'of the books the asking seat is shown'),
        F('balances', 'Table', sub_fields=Balance.fields,
          description='What those movements sum to per kind, subject and asset'),
        F('date', 'Date', default=REQUIRED,
          description='The day the movements are read to, blank where every one is read')]


@app.get('/book/cash', summary='The money the record\'s settlements moved')
def book_cash(date: str = None, actor: str = None):
    """`{movements, balances, date}` - every movement of money a settlement filed, and what they sum
    to per kind, subject and asset: a balance of collateral held under an agreement, the cash a
    diary row settled for, the fees paid on an instrument.

    A movement restated under its reference stands in place of the one it corrects. `date`
    (`YYYY-MM-DD`) reads the movements whose value date is on or before it; none reads them all. A
    balance is a sum over movements and stored nowhere. `actor` is the seat reading, which sees
    the money of the books it holds a grant at. 404 where no home is configured.
    """
    recorded()
    day = None if date is None else read_day(date)
    movements = [row for row in spine.visible(spine.cash(), spine.sight(actor), 'book')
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
    marks, on the close standing under the market the `tiers` policy designates for `pnl`, and
    attest the run: `{result_id, status, market, close_lsn, instruments}`.

    THE MARKS ARE THE CLOSE'S OWN NUMBERS. Each instrument prices as written under its own address,
    so a position's value is its quantity times its unit mark and every grouping of the book is a
    sum; the run is STANDING, so the job it attests - the book's market and the instruments as they
    stood - is what a later P&L replays the close from. The terms come off the book file, and off
    the record's own copy where the file no longer holds an instrument. Refused by name where no
    market is designated for `pnl`, where the one designated stands on a declaration that is not a
    close, where that close is for another day than the book's, for a day behind the last one
    marked - marks run forward - and where the book holds nothing.
    When the marks run is operating policy. 404 where no home is configured.
    """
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
    head, since = spine.pin()['lsn'], max((row['lsn'] for row in marks.values()), default=0)
    wanted = marked_instruments(book, since, head)
    if not wanted:
        raise HTTPException(422, 'book {!r} holds nothing and traded nothing since its last marks, '
                                 'so there is nothing to mark'.format(book))
    job = PnL.marks_job(document, PnL.held_terms(document, wanted), head)
    # admitted over the book it marks: the job's own name is the marks', which no grant names
    answer = executed(dict(job, Patch=spine.stored(close['values_hash']), lane=spine.STANDING,
                           actor=request.get('actor')), book)
    return dict(answer, market=market['name'], close_lsn=close['lsn'], instruments=len(wanted))


class MarkedDays(Answer):
    """`GET /book/marks`: the days the book is marked on, which a P&L runs between."""
    fields = [
        F('market', 'Text', default=REQUIRED,
          description='The market the desk designates for the P&L, whose closes the marks value '
                      'the book on'),
        F('days', 'Table', description='Every marked day, oldest first', sub_fields=[
            F('day', 'Date', default=REQUIRED, description='The day of the close marked'),
            F('lsn', 'Integer', default=REQUIRED,
              description="The record's position the book was read at for that day's marks")])]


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
    closes = spine.closes(market['name'])
    return market, closes, book_marks_on(book_name(document), closes) if closes else {}


def marked_instruments(book, since, head=None):
    """Every instrument `book` holds at `head` - the record's own where none is named - or traded
    after LSN `since`: what its marks value."""
    return {row['instrument'] for row in spine.positions_of(book, head, folds())
            if row['quantity']} | {
        fill['instrument'] for fill in spine.fills(book, since, head)}


#: How a read off the marks opens its refusal of a day none stand for: the day, the market and
#: the days marked. Each read adds what to do.
NO_MARKS = 'no marks stand for {} on {!r} - the days marked are {}; '

#: The P&L reads that value the book on the request thread, each admitted as a what-if is, by
#: what `/book/pnl` is asked: a read to now marks the book as it stands, and an explain values it
#: three times more.
PNL_RUNS = ('pnl_to_now', 'pnl_explain')


class PnlMarks(Answer):
    """One end of a P&L's window: the marks it reads, or the book as it stands."""
    fields = [
        F('day', 'Date', default=REQUIRED,
          description="The day of the close the marks value the book on, the book's own date at a "
                      'live end'),
        F('lsn', 'Integer', default=REQUIRED,
          description="The record's position the book was read at for the marks, its latest at a "
                      'live end'),
        F('values_hash', 'Text', convention=True,
          description='The hash of the official close values the marks stand on, absent at a '
                      'live end'),
        F('job', 'Text', convention=True,
          description="The address of the marks' job on the record, absent at a live end"),
        F('result', 'Text', convention=True,
          description="The address of the marks' result on the record, absent at a live end"),
        F('live', 'Text', convention=True, values=[True],
          description='True where the end is the book as it stands now, valued now and recorded '
                      'nowhere')]


class PnlView(Answer):
    """`GET /book/pnl`: what the book made between two marks, per position and in total."""
    fields = [
        F('currency', 'Text', default=REQUIRED,
          description="The reporting currency of the start's marks, which every figure is "
                      'stated in'),
        F('start', 'Container', sub_fields=PnlMarks.fields,
          description='The marks the window starts on'),
        F('end', 'Container', sub_fields=PnlMarks.fields,
          description='The marks the window ends on, or the book as it stands'),
        F('scope', 'Container', description='What the read is narrowed to', sub_fields=[
            F('portfolio', 'Text', default=REQUIRED,
              description="The node of the book's tree read, the whole book where none was "
                          'asked'),
            F('agreement', 'Text', default=REQUIRED,
              description='The agreement read, blank where none was asked'),
            F('clients', 'Table', default=REQUIRED,
              description='The legal entity asked and every entity under it, blank where none '
                          'was asked'),
            F('sight', 'Container', default=REQUIRED,
              description="The nodes the reading seat is shown, by grant, blank where nothing "
                          'narrows it')]),
        F('rows', 'Table', sub_fields=spine.PnlRow.fields,
          description='One row per position in the scope that was held, traded or moved money '
                      'in the window'),
        F('total', 'Container', sub_fields=spine.PNL_FIGURES,
          description="Each figure summed over the rows, blank where any row's is not known"),
        F('complete', 'Text', default=REQUIRED, values=[True, False],
          description='True where every figure but the new-deal split is known and nothing is '
                      'unknown'),
        F('unknown', 'Table', sub_fields=spine.Unknown.fields,
          description='Each number nobody can know, named rather than read as zero'),
        F('breaks', 'Table', sub_fields=spine.Break.fields,
          description='Each settlement that moved another amount than the payment it settles '
                      'determines, which the P&L books as determined'),
        F('realised_method', 'Text', default=REQUIRED, values=['average cost'],
          description='How the realised part is read, at average cost'),
        F('explain', 'Container', sub_fields=spine.Explain.fields,
          description='Why the positions held at the start made what they made, where it is '
                      'asked')]


@app.get('/book/pnl', summary="The desk's P&L between two marked closes, or since the last")
def book_pnl(start: str = None, end: str = None, portfolio: str = None, agreement: str = None,
             client: str = None, explain: bool = False, actor: str = None):
    """`{currency, start, end, scope, rows, total, complete, unknown, breaks}` - what the book made
    between the marks of two days, or since the last marks where `end` is not named.

    Per position, `value_end - value_start + premiums + payments + fees`: the values its quantity
    times the unit mark at each end, less what the unit paid that day (`paid_start`, `paid_end`),
    which the marks still value; the premiums at the fills' own prices, the payments at what the
    diary determines or else what the settlements moved, the fees as settled - a settlement or a
    fee counting in the window it was FILED in, so a late one lands in the day it was filed and a
    day already struck never moves. A settlement that moved another amount than the payment it
    settles determines - beyond the `pnl` tolerance - is listed under `breaks`, the payment booked
    as determined. `existing` is what the positions held at the start moved and
    `trading` what the window's fills earned against the end, which sum with the cash to the P&L
    - a split that is null where a position traded to nothing in the window has no mark at the end,
    the P&L known all the same; `realised` is at average cost, the cash included, and `unrealised`
    the rest. A number nobody can know is named under `unknown` and never read as zero - a total
    over one is null - and `complete` says whether there was one. `portfolio` (a path under the
    book), `agreement` or `client` (an entity, with every entity grouped under it) narrow it; the
    whole book otherwise; and `actor` is the seat reading, which sees the positions under the
    nodes it holds any grant at, every total summed over those alone. Every row carries the
    `reference` its terms were booked under.

    `explain` adds WHY the positions the window started with made what they made (`PnL.explain`):
    the carry of the start's book rolled to the end's day at its own quotes, the market move per
    risk factor off the start's own sensitivities, and the residual neither explains - three more
    valuations, run here and recorded nowhere, which the seat is first admitted to as the queue
    admits a what-if (`/book/risk`); a read to now marks the book as it stands and is admitted
    the same way. Refused where the day asked for has no marks. 404 where no home is configured.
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
    for day in [start_day] + ([] if end_day is None else [end_day]):
        if day not in marks:
            raise HTTPException(422, (
                NO_MARKS + 'a seat holding {} marks the book at a close').format(
                day or end_day and 'a day before {}'.format(end_day) or 'any day',
                market['name'], ', '.join(days) or 'none', spine.MARK))
    first = PnL.loaded(marks[start_day])
    last = (PnL.loaded(marks[end_day]) if end_day is not None
            else live_marks(document, book, first))
    if last['day'] < first['day'] or (end_day is not None and last['lsn'] <= first['lsn']):
        raise HTTPException(422, 'the P&L runs forward: the marks of {} do not come after those '
                                 'of {}'.format(last['day'], first['day']))
    scope = {'portfolio': portfolio or book, 'agreement': agreement,
             'clients': None if client is None else clients_under(client),
             'sight': spine.sight(actor)}
    answer, last_days = valued_between(first, last, document, marks, closes, scope)
    terms = PnL.held_terms(document, {row['instrument'] for row in answer['rows']})
    for row in answer['rows']:
        row['reference'] = terms[row['instrument']].get('Reference')
    if explain:
        answer['explain'] = PnL.explain(answer['rows'], last_days, first['day'], last['day'],
                                        explaining(first, last, document))
    return dict(answer, currency=structures.reporting_currency(first['document']),
                scope=dict(scope, clients=None if client is None else sorted(scope['clients'])),
                **{side: {field: marks_of[field] for field in (
                    'day', 'lsn', 'values_hash', 'job', 'result', 'live') if field in marks_of}
                   for side, marks_of in (('start', first), ('end', last))})


def valued_between(first, last, document, marks, closes, scope, through=False, close_mkt=None):
    """`(answer, last_days)` - `PnL.pnl` over `scope` between the marks `first` and `last` of the
    book `document` names, `marks` every one it has on `closes`: each close's spots, the business
    days its marks cut, what the record held and moved at each end, and every payment the window's
    positions meet (`window_payments`), with the last day of each instrument that has one. `through`
    holds a position whose last day is `last`'s through it rather than closing it there, as a
    netting set holds a deal until its cash moves. The base currency is the start's job's, off the
    files it read as they stood (`close_mkt` where the caller already loaded it)."""
    book = book_name(document)
    reporting = structures.reporting_currency(first['document'])
    base = structures.base_currency(close_mkt if close_mkt is not None else close_market(first))
    for marks_of in (first, last) if first is not last else (first,):
        marks_of['rates'] = PnL.rates(marks_of.pop('values', None) or spine.stored(
            marks_of['values_hash']), reporting, base)
    days = sorted(marks)
    # a business day ends at its marks - an end-of-day cut, not the clock a fact was recorded by -
    # and the day being lived after the last
    cut = sorted((row['lsn'], day) for day, row in marks.items())
    if last['lsn'] > cut[-1][0]:
        cut.append((last['lsn'], last['day']))
    def between(after, until):
        return spine.fills(book, after, until)

    fills = between(first['lsn'], last['lsn'])
    struck = PnL.rates_on(closes, reporting, base)

    def rates(day, lsn):
        # the day being lived has no close struck on it: the book as it stands prices it, as it
        # prices what that day paid, and a day between it and the last marks has its own close
        live = (last.get('live') and day >= last['day'] and day > days[-1]
                and lsn >= last['lsn'])
        return last['rates'] if live else struck(day, lsn)

    ends = {first['lsn'], last['lsn']}
    costs = {lsn: spine.costs(lsn) for lsn in ends}
    # the money this book's settlements moved - another book's are its own
    cash = {lsn: [row for row in spine.cash(lsn) if row['book'] in (None, book)] for lsn in ends}
    payments, last_days = window_payments(
        first, last, fills, spine.amendments(after=first['lsn'], until=last['lsn']), document,
        marks, PnL.filed(cash[first['lsn']], cash[last['lsn']]))
    if through:
        last_days = {held: day for held, day in last_days.items() if day != last['day']}
    return PnL.pnl(first, last, {
        'costs_start': costs[first['lsn']], 'costs_end': costs[last['lsn']],
        'cash_start': cash[first['lsn']], 'cash_end': cash[last['lsn']], 'fills': fills,
        'diary': payments, 'last_days': last_days,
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
    return {'day': spine.base_day(document), 'lsn': spine.pin()['lsn'],
            'units': PnL.unit_marks(as_json(out['Results'])),
            'values': context.market_patch(), 'live': True}


def explaining(first, last, document):
    """`quantities -> (opened, closed, rolled, note)` - the runs `PnL.explain` asks for: the
    positions valued on the start's close with first-order sensitivities in its quotes, the same
    positions on the end's close for the levels their factors stand at there, and the start's
    close rolled onto the end's day at its own quotes - the day moved, every curve re-authored on it
    and, where the book declares a bootstrapper, the market re-bootstrapped, as `POST /book/date`
    rolls a book. Each close's job reads the files its marks run read (`spine.reading`)."""
    def run(quantities):
        key = content_hash({'start': first['job'], 'end': last.get('job') or risk_etag(document),
                            'quantities': quantities})
        kept = live_book().explains.get(key)
        if kept is None:
            terms = PnL.held_terms(document, set(quantities))
            start, ending = first['document'], last.get('document') or document
            reading = spine.reading(start, first['files'])
            opening = held_job(start, terms, quantities)
            opened, note = sensed(opening, reading)
            closed, _ = sensed(held_job(ending, terms, quantities),
                               spine.reading(ending, last.get('files')))
            kept = live_book().explains.put(key, (opened, closed, carried(
                opening, last['day'], reading), note))
        return kept

    return run


def held_job(market, terms, quantities):
    """A job holding `quantities` of the instruments `terms` on the market and day of the job
    `market` - each instrument's unit held at its quantity, as a position is."""
    job = PnL.marks_job(market, terms)
    job['Calc']['Deals']['Deals']['Children'] = [
        spine.scaled(node, quantities[node['Instrument']['.Deal']['Reference']])
        for node in job['Calc']['Deals']['Deals']['Children']]
    return job


def sensed(job, reading):
    """`(valued, note)` - `job` valued with first-order sensitivities, in the quotes its factors
    are built from where they refit (`quote_run`): its value, `{block, quote, value, level}`
    per quote, the factors those stand for, and `{factor, tenor?, value, level}` per factor.
    `reading` makes the contexts it loads on (`spine.reading`)."""
    run = spine.compiled_job(dict(job, Calc=dict(job['Calc'], Calculation=dict(
        job['Calc']['Calculation'], Greeks='First'))), strict=False, folds=folds())
    out, quotes, quoted, note = quote_run(run, reading)
    gradient = out['Results'].get('Greeks_First')
    return {'value': sum(PnL.unit_marks(as_json(out['Results'])).values()), 'quotes': quotes,
            'quoted': quoted, 'greeks': [] if gradient is None else greek_rows(gradient)}, note


def carried(job, day, reading):
    """What `job` is worth rolled onto `day` at its own quotes, as `POST /book/date` rolls a book;
    refused in the bootstrap's own words where that complains. `reading` makes the contexts it
    loads on (`spine.reading`)."""
    rolled = deepcopy(job)
    write, outcome = curve_edit(rolled, {}, read_stamp(day), stated=True, reading=reading)
    if not write:
        raise ValueError('the start would not roll onto {}: {}'.format(
            day, '; '.join(outcome['refused'])))
    _, out = utils.run_whole(
        load(spine.compiled_job(rolled, strict=False, folds=folds()), reading()).run_job)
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
    instrument that has one. What the start held is read off the start's own job, and what was
    traded or restruck off the job of the first marks after it was - the end's where none came
    after - so a trade on a market that arrived in the window is read on that market. A structure
    held whole is ONE instrument: what its legs pay is its own, keyed as the book's diary keys it,
    and its last day is the latest of theirs - read in groups that leave each leg to one structure
    (`PnL.apart`), so restruck terms never share their legs.

    A settlement among `movements` against a payment the start's job no longer announces - one
    that fell due before the start - is looked for in the diaries of the marks on or before its
    value date, latest first, back to the first that still does - the marks of the day it fell due
    or the last before - so a late filing lands in the day it was filed, however late it settled;
    what it finds is its own holder's, whatever the start's legs are held by."""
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
    read = {row['job']: row['files'] for row in marks.values()}
    rows = []
    for job, nodes in units.items():
        marked = (jobs.get(job) or spine.stored(job))['Calc']
        for group in PnL.apart(nodes):
            rows.extend(diary_rows({'Calc': dict(marked, Deals=dict(marked['Deals'], Deals={
                'Children': group}))}, last['lsn'], read.get(job)))
    keys, earlier = {row['key'] for row in rows}, {}
    for movement in movements:
        if movement['kind'] != 'payment' or movement['subject'] in keys:
            continue
        for day in sorted((day for day in marks if day < first['day']
                           and day <= movement['effective_time'][:10]), reverse=True):
            if day not in earlier:
                earlier[day] = diary_rows(spine.stored(marks[day]['job']), last['lsn'],
                                          marks[day]['files'])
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


def diary_rows(job, lsn, files=None):
    """The diary of a marks job's units as the record stood at `lsn`, every row keyed as the book's
    own diary keys it and filed under the unit that holds it, a structure's leg under the
    structure. `files` is what the job's marks run read (`Stats['Files']`), which the diary reads
    as it stood where the record holds it (`spine.reading`)."""
    units = [node['Instrument']['.Deal']['Reference'] for node in job_children(job)]
    context = load(spine.compiled_job(job, lsn=lsn, strict=False, folds=folds()),
                   spine.reading(job, files)())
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


class CollateralView(Answer):
    """`GET /book/collateral`: the call of each collateralised agreement on a marked close."""
    fields = [
        F('date', 'Date', default=REQUIRED, description='The marked day the calls are read on'),
        F('marks', 'Integer', default=REQUIRED,
          description="The record's position the book was read at for that day's marks"),
        F('lsn', 'Integer', default=REQUIRED,
          description="The record's position the movements and agreements were read at"),
        F('calls', 'Table', sub_fields=spine.CollateralCall.fields,
          description='One call per collateralised agreement the asking seat is shown')]


@app.get('/book/collateral', summary='The collateral each agreement calls on a marked close')
def book_collateral(date: str = None, actor: str = None):
    """`{date, marks, lsn, calls}` - what the CSA of every agreement whose terms collateralise asks
    on the close marked for `date` (`YYYY-MM-DD`, the book's own day where none is named), less
    what is held under it: per agreement `{agreement, entity, currency, exposure, fx, held, margin,
    required, balance, call, direction, minimum_transfer, unknown}`, in the agreement's currency,
    `fx` the close's spots in it.

    THE EXPOSURE IS THE ONE THE NETTING SET'S RECURSION READS: the P&L's value of the positions
    under the agreement at that close - a pending trade among them, since it prices and settles
    like any other, and one whose last day it is held through it - with the day's payments added
    back where the set holds them (`Exclude_Paid_Today` off, the engine's default). THE CALL IS ONE
    FORMULA with that recursion at one date: the support required less the collateral held, what
    the bank posted counted at one less its `Haircut_Posted`, moving only where it clears the
    minimum transfer on its side strictly. `call` is what the settlement moves, received positive,
    and `direction` whether the bank calls or posts; it is settled through `POST /book/transition`
    as `collateral` against the agreement.
    THE BALANCE IS HELD AS OF THE DAY - the movements the record holds at its head, `lsn`, value
    dated on or before it - so a read replays; the worklist counts every movement filed. `held` and
    `margin` are kept apart, the call reading the first. `actor` is the seat reading, which sees
    the agreements a position it holds any grant at sits under, the agreement's whole exposure.
    Refused where the day has no marks. 404 where no home is configured.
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


def collateral_calls(document, marks, day, closes, sight, verb=None, positions=None,
                     filed=False):
    """`{date, marks, lsn, calls}` - the calls on the marks of `day`, `marks` every one the book of
    `document` has on `closes`, of the agreements a seat whose `sight` this is reads where it holds
    `verb` (`Collateral.seen` over `positions`, the ones standing where None): the exposure the P&L
    over that close alone, every position held through it (`valued_between`), the paper and the
    `cash` fold the record's at its head, a balance held as of the day - or every movement filed,
    whatever its value date, where `filed`. No P&L is read where the seat sees no call."""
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
        calls = Collateral.calls(close, valued, agreements, movements, None if filed else day,
                                 market=mkt)
    return {'date': day, 'marks': marks[day]['lsn'], 'lsn': head, 'calls': calls}


def agreement_terms(terms, agreement, entity):
    """`terms` judged as the netting set an agreement's positions compile into, its `Reference`
    the agreement's own id and its `Credit_Support_Amounts.Counterparty` the `entity` the agreement
    is with - or the 422 naming what is wrong with it.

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
    stated = dict(terms, Reference=agreement,
                  Credit_Support_Amounts=dict(support, Counterparty=entity))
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


#: Who filed a declaration standing on the record, when it is true and where it stands.
DECLARED_BY = [
    F('actor', 'Text', default=REQUIRED,
      description='The seat that filed the declaration standing'),
    F('effective_time', 'Text', default=REQUIRED,
      description='When the declaration is true, as its filer stated it, blank where it states '
                  'none and is true when recorded'),
    F('lsn', 'Integer', default=REQUIRED,
      description="The record's position of the declaration standing")]


class Entity(Answer):
    """One legal entity the record declares the book trades with."""
    fields = [
        F('entity', 'Text', default=REQUIRED,
          description="The entity's identifier, as the deployment's legal system knows it"),
        F('name', 'Text', default=REQUIRED, description="The entity's name"),
        F('parent', 'Text', default=REQUIRED,
          description='The entity it is grouped under, whose credit limit it draws on, blank where '
                      'none is declared')] + DECLARED_BY


class EntitiesView(Answer):
    """`GET /book/entities`: the record's legal entities."""
    fields = [F('entities', 'Table', sub_fields=Entity.fields,
                description='Every legal entity the record declares, as its latest declaration '
                            'states it')]


class Agreement(Answer):
    """One agreement the record declares with a legal entity, its terms a netting set's."""
    fields = [
        F('agreement', 'Text', default=REQUIRED,
          description="The agreement's identifier, which is also the reference of the netting set "
                      'its terms are'),
        F('entity', 'Text', default=REQUIRED,
          description='The legal entity the agreement is with, its counterparty'),
        F('kind', 'Text', default=REQUIRED,
          description='The kind of document, as its declarer named it'),
        F('terms', 'Container', default=REQUIRED,
          description="The netting set's terms as declared, which never hold a balance or a "
                      'holding'),
        F('terms_hash', 'Text', default=REQUIRED,
          description='The address the terms are stored under in the record'),
        F('supersedes_lsn', 'Integer', default=REQUIRED,
          description="The record's position of the declaration this one restated, blank on the "
                      'first')] + DECLARED_BY + [
        F('collateralized', 'Text', default=REQUIRED, values=[True, False],
          description='True where the terms collateralise the netting set, as a run reads them'),
        F('balance_currency', 'Text', default=REQUIRED,
          description='The currency the terms keep the collateral balance in, blank where they '
                      'collateralise nothing'),
        F('lacks', 'Table', default=REQUIRED,
          description="The price factors the terms name that the served book's market holds no "
                      "block for, blank where no book is served or the book's calculation would "
                      'not work them out')]


class AgreementsView(Answer):
    """`GET /book/agreements`: the record's agreements, and what paper never states."""
    fields = [
        F('agreements', 'Table', sub_fields=Agreement.fields,
          description='Every agreement the record declares, as its latest declaration states it'),
        F('settlement_state', 'Container',
          description="What a netting set's terms carry that is settlement and never paper, "
                      'which a declaration of the terms leaves out', sub_fields=[
            F('fields', 'Table', default=REQUIRED,
              description="The netting set's fields that are settlement state"),
            F('collateral_columns', 'Table', default=REQUIRED,
              description="The columns of the set's collateral tables that are settlement "
                          'state')]),
        F('lacks_refused', 'Table', default=REQUIRED,
          description="Why the book's calculation would not work out which price factors the "
                      "agreements' terms lack, in its words, blank where it did or no book is "
                      'served')]


@app.get('/book/entities', summary="The record's legal entities")
def book_entities():
    """`{entities}` - every legal entity the record declares, with the parent each is grouped
    under. 404 where no home is configured."""
    recorded()
    return {'entities': spine.entities()}


@app.post('/book/agreements', summary='Declare an agreement with a legal entity')
def book_agreement_declared(request: dict):
    """`{agreement, entity, kind, terms, actor}` - declare an agreement: its id, the entity it is
    with, the document's kind as its declarer labels it, and its TERMS - the netting set every
    position under it is compiled into, whose counterparty is the entity.

    The entity must already be declared, the terms are judged by the engine before anything
    appends (`agreement_terms`), and the act is `document`, enforced by the record. A second
    declaration under one id restates the agreement, and a read before it still answers the terms
    it answered; an id standing under another entity is refused in the record's words, a 422: an
    agreement's id belongs to one entity. 404 where no home is configured.
    """
    recorded()
    agreement, entity = request.get('agreement'), request.get('entity')
    spine.declared_entities('entity', [entity])
    terms = agreement_terms(request.get('terms'), agreement, entity)
    filed = spine.declare_agreement(agreement, entity, request.get('kind'), terms,
                                    actor_name=request.get('actor'))
    return recorded_at(filed, agreement=agreement, terms=filed['terms'])


@app.get('/book/agreements', summary="The record's agreements, each with its terms")
def book_agreements():
    """`{agreements, settlement_state}` - every agreement the record declares, with the entity, the
    kind and the terms it was declared under, whether a run collateralises them (`set_terms`) and
    the currency their collateral balance is kept in (`balance_currency`), the
    price factors they name that the served book's market holds no block for (`terms_read`), null
    where no book is served or its calculation refuses the walk, that refusal under
    `lacks_refused`, and what terms never state
    (`agreement_terms`): the netting set's balance `fields` and the `collateral_columns` of every
    `Collateral_Assets` table. 404 where no home is configured."""
    recorded()
    rows = spine.agreements()

    def walked(document, _):
        reads, refused = terms_read(document, [row['terms'] for row in rows])
        return {row['agreement']: read['lacks'] for row, read in zip(rows, reads)}, refused

    lacks, refused = ({}, None) if BOOK is None else polled(BOOK, 'agreements', walked)
    return {'agreements': [dict(row, collateralized=set_terms(row['terms'])[1],
                                balance_currency=spine.package().projections.CSA.balance_currency(
                                    row['terms']), lacks=lacks.get(row['agreement']))
                           for row in rows],
            'settlement_state': {'fields': list(AGREEMENT_STATE),
                                 'collateral_columns': list(HOLDING_AMOUNTS)},
            'lacks_refused': refused}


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
    """`{limits, actor}` - declare the `limits` policy: per legal entity the credit limit its
    exposure is held against, `{"LEI-A": {"amount": 5000000, "currency": "USD"}}`, an amount above
    zero of the currency named. A limit on a parent is drawn on by every entity under it.

    The record checks the document's shape, and an entity it does not hold is refused by name, a
    422, with nothing filed: a limit on one is a rule nothing enforces. The act is `admin`,
    enforced by the record; the last declaration stands whole, and one naming no entity limits
    nobody. 404 where no home is configured.
    """
    recorded()
    return policy_declared(spine.declare_limits, request, spine.package().policy.LIMITS_SECTION)


class DeclaredLimits(Answer):
    """`GET /book/limits`: the credit limits policy in force, as declared."""
    fields = [
        F('limits', 'Container', default=REQUIRED,
          description="Each legal entity's credit limit, its amount and currency, blank where no "
                      'limits policy is declared'),
        F('blob', 'Text', default=REQUIRED,
          description='The address the declared document is stored under in the record, blank '
                      'where none is declared'),
        F('lsn', 'Integer', default=REQUIRED,
          description="The record's position of the declaration in force, blank where none is "
                      'declared')]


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


class DiaryRow(Answer):
    """One row of the book's diary (`announced`): a payment, premium, fixing, barrier day or
    expiry a deal announces, with what the record answers of it."""
    fields = [
        F('reference', 'Text', default=REQUIRED,
          description="The trade's reference in the book, or in the terms the record holds for a "
                      'premium'),
        F('deal_path', 'Text', default=REQUIRED,
          description='Where the book file holds the trade, blank on a premium'),
        F('netting_set', 'Text', default=REQUIRED,
          description='The netting set the trade sits in, blank outside one'),
        F('instrument', 'Text', default=REQUIRED,
          description='The address the record books the trade under, blank where it books none '
                      'there'),
        F('key', 'Text', default=REQUIRED,
          description="The row's settlement address, which a settlement or a print filed against "
                      'it names, blank where the row has no day or no instrument'),
        F('kind', 'Text', default=REQUIRED,
          values=['payment', 'premium', 'fixing', 'barrier', 'expiry', 'unreadable'],
          description='What the row is: payment, money the terms pay; premium, the consideration '
                      'of a priced fill; fixing, an index print due; barrier, a day a barrier is '
                      "watched, which no close waits on; expiry, the trade's last day; "
                      'unreadable, a deal the engine could not read'),
        F('leg', 'Text', default=REQUIRED,
          description="The part of the trade the row sits on - a schedule, a payment's field, "
                      "Expiry, or a premium's execution reference - blank on an unreadable deal"),
        F('schedule_index', 'Integer', default=REQUIRED,
          description="The row's position within its leg's schedule, nought on a row of its own"),
        F('due_date', 'Date', default=REQUIRED,
          description='The day the row pays, fixes or expires, blank where it has none'),
        F('currency', 'Text', default=REQUIRED,
          description='The currency the amount is paid in, blank on a row that moves no money'),
        F('amount', 'Float', default=REQUIRED,
          description='The money the row moves, positive where the bank receives it and negative '
                      'where it pays, in the currency named, blank where the terms do not fix it '
                      'yet'),
        F('determined', 'Text', default=REQUIRED, values=[True, False],
          description='True where the amount is known now, false where a fixing or a payoff still '
                      'decides it'),
        F('notional', 'Float', default=REQUIRED,
          description='The nominal a schedule pays on that day, signed as the amount, blank on any '
                      'other row'),
        F('index', 'Text', default=REQUIRED,
          description='The price factor a fixing or a barrier observes, blank on any other row'),
        F('observed', 'Float', default=REQUIRED,
          description='The level of the index on the day, as the terms or the print in force '
                      'state it, blank where none is known'),
        F('source', 'Text', default=REQUIRED,
          description="The administrator whose print on the record covers the fixing, blank where "
                      'none does'),
        F('needs', 'Text', default=REQUIRED, values=['election'],
          description='election where an expiry vests a choice nobody has elected, blank otherwise'),
        F('reason', 'Text', default=REQUIRED,
          description='Why the row cannot be worked: the deal is unreadable, the premium has no '
                      'day, or no fixings policy orders a source for its index, blank otherwise'),
        F('state', 'Text', default=REQUIRED,
          description='Where the row stands: due, waiting on its day or fact; observed, a fixing '
                      'or barrier with a level; expired, a deal past its last day; unreadable; '
                      'settled, what was filed against its settlement address settles it; or the '
                      'status a settlement filed'),
        F('agreement', 'Text', convention=True,
          description='The agreement the trade sits under, where the record declares its netting '
                      'set as one, on a desk keeping a record alone'),
        F('settled', 'Float', convention=True,
          description='On a payment or premium paid in part, the money settled against it so far, '
                      'in its currency and signed as its amount'),
        F('outstanding', 'Float', convention=True,
          description='What a payment or premium still owes, in its currency and signed as its '
                      'amount, on a row paid in part and on every row a close names unsettled'),
        F('age', 'Integer', convention=True,
          description='On a row a close names unsettled, how many days past its due date it is on '
                      'the day the close is asked about'),
        F('held', 'Container', convention=True, sub_fields=spine.Hold.fields,
          description='On a payment or premium the bank pays under an agreement a hold stands on, '
                      'the hold, which keeps it out of the settlement file')]


class DiaryView(Answer):
    """`GET /book/diary`: the book's own schedule as rows."""
    fields = [
        F('as_of', 'Text', default=REQUIRED,
          description="When the diary was built, on the service's clock, while what the record "
                      'answers of each row is as of this read'),
        F('etag', 'Text', default=REQUIRED,
          description="The hash of what the schedules are read off: the trades, the book's date "
                      'and currency, and the calendar'),
        F('result_id', 'Text', default=REQUIRED,
          description='The identifier the built diary is filed under'),
        F('rows', 'Table', sub_fields=DiaryRow.fields,
          description='The rows of the trades the asking seat is shown, by due day')]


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
    document, _ = live_book().read()
    answer = hub_diary(document)
    see = sighted(document, spine.sight(actor))
    rows = [row for row in announced(document, answer['rows']) if see(row['instrument'])]
    if due_before:
        day = read_day(due_before)
        rows = [row for row in rows if row['due_date'] and row['due_date'] <= day]
    return dict(answer, rows=rows)


#: How many rows a worklist list answers - the strip's cap: the newest, beside the count of all.
WORKLIST_ROWS = 200


class WorkRow(Answer):
    """One row of the worklist: what waits, and the fact that clears it."""
    fields = [
        F('kind', 'Text', default=REQUIRED,
          values=['pending', 'payment', 'premium', 'unconfirmed', 'call', 'unmarked', 'rejected'],
          description='What waits: pending, a ticket waiting on a second seat; payment or premium, '
                      'money due and not settled; unconfirmed, a fill nobody has confirmed; call, '
                      'a collateral call; unmarked, a close not yet marked; rejected, a rejected '
                      'trade still standing'),
        F('what', 'Text', default=REQUIRED, description='What waits, in a sentence'),
        F('key', 'Text', default=REQUIRED,
          description="What the fact that clears the row is filed against - a ticket, a payment's "
                      'settlement address, a fill, an agreement or a day - blank on a payment with '
                      'no settlement address'),
        F('lsn', 'Integer', default=REQUIRED,
          description="The record's position of what the row is about - the fill, the marks or "
                      'the close - blank on a payment'),
        F('since', 'Text', default=REQUIRED,
          description='Since when it waits: the booking on a ticket or fill, the due day on a '
                      'payment, the marked day on a call, the day of the close unmarked'),
        F('client', 'Text', convention=True,
          description="The counterparty's declared name, else its identifier, on a trade's row"),
        F('agreement', 'Text', convention=True,
          description='The agreement the trade or payment sits under'),
        F('booker', 'Text', convention=True,
          description='The seat that booked the trade, on a trade\'s row'),
        F('reference', 'Text', convention=True,
          description="The trade's reference, on a trade's row"),
        F('deal_path', 'Text', convention=True,
          description="Where the book file holds the trade, on a trade's row, blank where it does "
                      'not'),
        F('price', 'Float', convention=True,
          description='The price per unit the fill was booked at, in its currency, on a pending '
                      'ticket, blank on a restrike'),
        F('currency', 'Text', convention=True,
          description="The currency of the row's price or amount"),
        F('amount', 'Float', convention=True,
          description='On a payment what is still owed of it, positive where the bank receives it; '
                      'on a call the call against every movement filed, positive where the bank '
                      'calls; blank where it is not known'),
        F('age', 'Integer', convention=True,
          description="On a payment, how many days past its due date it is on the book's day"),
        F('held', 'Container', convention=True, sub_fields=spine.Hold.fields,
          description='On a payment the bank pays under an agreement a hold stands on, the hold, '
                      'which keeps it out of the settlement file'),
        F('tier', 'Text', convention=True,
          description='The approval tier a pending ticket fell in'),
        F('fell_past', 'Table', convention=True,
          description="One sentence per check an earlier tier failed a pending ticket on, empty "
                      'where it fell in the first and blank where no tier routed it'),
        F('waits_on', 'Text', convention=True,
          description='Who a pending ticket waits on, in the words of its tier'),
        F('may', 'Text', convention=True,
          description='On a pending ticket, blank where the asking seat may sign it, else why it '
                      'may not'),
        F('unknown', 'Table', convention=True, sub_fields=spine.Unknown.fields,
          description='On a call, what the call cannot know'),
        F('settles_as', 'Table', convention=True,
          description='On a call, the kinds of movement the call may be settled as')]


class WorklistView(Answer):
    """`GET /book/worklist`: seven lists of what waits on the seat asking, each read off what
    stands."""
    fields = [
        F('date', 'Date', default=REQUIRED, description="The book's date the lists are read on"),
        F('seat', 'Text', default=REQUIRED,
          description='The seat the lists are read for, blank where none was named and they are '
                      'what waits on anyone'),
        F('counts', 'Container', default=REQUIRED,
          description='How many rows each list holds before it is cut to its newest 200'),
        F('pending', 'Table', sub_fields=WorkRow.fields,
          description='Tickets waiting on a second seat that the asking seat may sign'),
        F('payments', 'Table', sub_fields=WorkRow.fields,
          description="Payments and premiums due by the book's date with no settlement filed"),
        F('unconfirmed', 'Table', sub_fields=WorkRow.fields,
          description='Fills nobody has confirmed'),
        F('calls', 'Table', sub_fields=WorkRow.fields,
          description="Collateral calls on the book's day's marks, and calls nobody can work out"),
        F('unmarked', 'Table', sub_fields=WorkRow.fields,
          description='Closes declared on the designated market that no marks stand on'),
        F('rejected', 'Table', sub_fields=WorkRow.fields,
          description='Rejected trades still standing'),
        F('elsewhere', 'Table', sub_fields=WorkRow.fields,
          description='Tickets the asking seat is shown waiting on another seat, each saying why '
                      'it may not sign')]


@app.get('/book/worklist', summary='What waits on somebody - tickets, payments, confirmations, '
                                    'marks, rejected trades')
def book_worklist(actor: str = None):
    """`{date, counts, pending, payments, unconfirmed, calls, unmarked, rejected, elsewhere, seat}`
    - six lists of what waits on THIS seat and the tickets it is shown waiting on another, each row
    `{kind, what, key, lsn, since}` with `key` what the fact that
    clears it is filed against - a payment's also its `amount` still owed (`spine.owed`), its
    `age` in days past due, `currency` and the `agreement` it is due under where it is one
    (`answered`), a call's its
    `amount`, `currency` and the kinds of
    money held under an agreement it is settled as (`settles_as`) - `counts`
    how many each list holds and each list the newest `WORKLIST_ROWS` of them. Nothing here is
    filed: every list is read off what stands, so a row leaves the moment its fact lands.

    Each list is what one act clears, where the seat holds the verb the map in force has that act
    demand (`spine.demands`), the vocabulary's named here: `pending` the tickets awaiting a
    second seat's approval - a fill's or a restrike's, one row each (`spine.standing`) - that the
    seat may sign, for `approve`; `payments` the payments and premiums due by the book's own day
    the record does not read settled, each row's `kind` its own (`close_verdict`'s `unsettled`,
    listed on every later day until what is outstanding has moved - a fee settles nothing), and a
    payment of the bank's a hold stands over its `held` (`answered`), for `settle`;
    `unconfirmed` the clips no `confirmed`
    status filed since their own ticket stands against, keyed as they were filled
    (`spine.fill_key`) - so a restrike makes a re-confirmation due - for `confirm`; `calls` the
    collateral the marks of the book's day call for or post, keyed by agreement, every movement
    filed counted whatever its value date, one nobody can work out listed with its `unknown`
    (`collateral_calls`), for `collateral`; `unmarked`
    the closes on the market designated for `pnl` on a DAY after the last one marked, and that
    day's standing close where it is not the one its marks were taken on - marks run forward, so no
    earlier day is owed - for `mark` over the book; and `rejected` the tickets
    rejected that still stand in a position netting to something, one holding no quantity of it
    deciding nothing (`spine.decides`), for `book` - the trade happened, and closing it is
    somebody's act. `seat` is the seat they are read for - every list,
    where nothing narrows it - and null where no seat signs the read, on a box checking no token,
    which lists them all. 404 where no home is configured.

    A ticket's row - `pending`, `unconfirmed`, `rejected` - names its trade: the `reference` and
    `deal_path` the file holds it at, the `client`, the `agreement` and its `booker`; a pending
    one also its `tier` and `fell_past`, as its position's ticket reads them, the `price` and
    `currency` it was booked at, `waits_on`, the tier's own sentence for what it wants, and `may`:
    null in `pending`, and in `elsewhere` - the pending tickets the seat is shown and may not sign
    - the record's sentence why: the denial of its approval where the verdict is filed
    (`spine.may`, `filed_at`), else its tier's four eyes (`tiers.refuses`). So a maker reads its
    own ticket waiting on a checker, never as its to sign.
    """
    document, _ = recording().read()
    book, seat, sight = book_name(document), spine.reader(actor), spine.sight(actor)
    vocabulary, confirmed = spine.package().vocabulary, spine.package().verbs.CONFIRMED
    demands = spine.demands()
    day = spine.base_day(document)
    rows = [row for row in spine.standing(folds=folds()) if row['book'] == book]
    names = named_trades(document, {row['instrument'] for row in rows if row['tickets']})
    clients = client_names()
    confirmed_rows = {row['subject']: row for row in spine.lifecycle()['confirmations']}
    market, closes, marks = pnl_marks(document, designated=False)
    see = sighted(document, sight, demands['status_transition'], rows)

    def row(kind, what, key, lsn, when):
        return {'kind': kind, 'what': what, 'key': key, 'lsn': lsn, 'since': when}

    def traded(position, entry):
        # a restruck clip keeps the instrument it was filled on, which is not its position's
        return '{}{} for {}'.format(
            '' if entry['instrument'] == position['instrument'] else 'the restrike of ',
            names.get(position['instrument'], {}).get('reference') or position['instrument'][:12],
            clients.get(position['counterparty'], position['counterparty']))

    def ticket(position, entry):
        return entry['ticket']

    def confirming(position, entry):
        return spine.fill_key(entry['instrument'], entry['execution_reference'])

    def unconfirmed(position, entry, key):
        standing = confirmed_rows.get(key, {})
        return standing.get('status') != confirmed or standing['lsn'] < entry['lsn']

    def ticketed(verb, kind, what, key, waiting, name=traded):
        # one row per key: a restrike books every clip it moves under one ticket
        found = {}
        for position in spine.visible(rows, sight, verb=verb):
            for entry in position['tickets']:
                at = key(position, entry)
                if waiting(position, entry, at):
                    found[at] = dict(
                        row(kind, '{} {}'.format(name(position, entry), what), at, entry['lsn'],
                            entry['at']), client=clients.get(position['counterparty'],
                                                             position['counterparty']),
                        agreement=position['agreement'], booker=entry['actor'],
                        **names.get(position['instrument'], {'reference': None, 'deal_path': None}))
        return list(found.values())

    def waiting(found):
        # what a pending trade was booked at, off its own fact, beside its ticket's tier and wait,
        # and what holds this seat from signing it: its grant where it books, then four eyes
        if not found:
            return found
        booked = spine.bodies([row['lsn'] for row in found])
        entries, placed = {}, {}
        for position in rows:
            for entry in position['tickets']:
                entries[entry['lsn']] = entry
                placed.setdefault(entry['ticket'], []).append(position)
        nodes = {row['key']: filed_at(placed[row['key']]) for row in found}
        granted = {} if sight is None else spine.may(actor, sorted(set(nodes.values())), {})[
            'approval']
        return [dict(row, price=booked[row['lsn']].get('price'),
                     currency=booked[row['lsn']].get('currency'),
                     tier=entries[row['lsn']]['tier'], fell_past=entries[row['lsn']]['fell_past'],
                     waits_on=entries[row['lsn']]['waits_on'],
                     may=granted.get(nodes[row['key']]) or spine.package().tiers.refuses(
                         spine.pending_tier(entries[row['lsn']]), row['booker'], seat))
                for row in found]

    # a seat that posts collateral nowhere pays nothing for calls it cannot see
    due = [] if day not in marks or sight is not None and sight[demands['collateral']] == [] else (
        collateral_calls(document, marks, day, closes, sight, demands['collateral'], rows,
                         filed=True)['calls'])

    def called(call):
        # a call nobody can work out is listed with what is not known, never dropped
        return dict(row('call', '{} {}s {:.2f} {}'.format(
            call['agreement'], call['direction'], abs(call['call']), call['currency'])
            if call['direction'] else '{}: the call is not known - {}'.format(
                call['agreement'], '; '.join(entry['what'] for entry in call['unknown'])),
            call['agreement'], marks[day]['lsn'], day), amount=call['call'],
            currency=call['currency'], unknown=call['unknown'],
            settles_as=list(spine.package().verbs.HELD))

    shown = waiting(ticketed(None, 'pending', 'awaits a second seat\'s approval', ticket,
                             lambda position, entry, at: entry['status'] == 'pending'))
    lists = {
        'pending': [found for found in shown if found['may'] is None],
        'payments': [dict(row(entry['kind'], waiting_on(entry), entry['key'], None,
                              entry['due_date']), amount=entry['outstanding'], age=entry['age'],
                         currency=entry['currency'], agreement=entry['agreement'],
                         **({'held': entry['held']} if entry.get('held') else {}))
            for entry in close_verdict(announced(document), day)['unsettled']
            if see(entry['instrument'])],
        'unconfirmed': ticketed(demands[confirmed], 'unconfirmed', 'is not confirmed', confirming,
                                unconfirmed, lambda position, entry: '{} of {}'.format(
                                    entry['execution_reference'], traded(position, entry))),
        'calls': [called(call) for call in due if call['direction'] or call['unknown']],
        'unmarked': [row('unmarked', 'the close of {} on {} is not marked'.format(
            close['date'], market['name']), close['date'], close['lsn'], close['date'])
            for close in {close['date']: close for close in closes}.values()
            if close['date'] >= max(marks, default='')
            and close['values_hash'] != marks.get(close['date'], {}).get('values_hash')
            and spine.reaches(sight, book, vocabulary.MARK)],
        'rejected': ticketed(demands['fill'], 'rejected', 'was rejected and still stands', ticket,
                             lambda position, entry, at: entry['status'] == 'rejected'
                             and spine.decides(entry) and position['quantity']),
        'elsewhere': [found for found in shown if found['may'] is not None]}
    return dict({name: sorted(found, key=lambda row: (row['since'] or '', row['lsn'] or 0))[
        -WORKLIST_ROWS:] for name, found in lists.items()}, date=day,
        counts={name: len(found) for name, found in lists.items()}, seat=spine.reader(actor))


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


def acts():
    """`{act: {label, description}}` - every act a seat's `may` is keyed by, the record's own
    beside the runs and the market's writes, each in the few words a screen names it by and its one
    sentence: the `Act` section `/schema` serves on a desk keeping a record."""
    return {act: {'label': label, 'description': said} for act, (label, said) in dict(
        spine.package().capability.ACT_MEANING, **RUN_MEANING, **MARKET_MEANING).items()}


class SeatView(Answer):
    """`GET /book/seat`: what the seat asking may do, and at which nodes."""
    fields = [
        F('seat', 'Text', default=REQUIRED,
          description="The seat this request's acts are filed under"),
        F('verbs', 'Container', default=REQUIRED,
          description='For each grant a capabilities document names, the nodes of the book the '
                      'seat holds it at, each reaching every node under it, blank where nothing '
                      'narrows it and empty where it holds it nowhere'),
        F('demands', 'Container', default=REQUIRED,
          description='Each act the record files and the grant it demands under the capabilities '
                      'document in force'),
        F('firm', 'Table', default=REQUIRED,
          description='The acts the record judges at the firm whatever node performs them'),
        F('may', 'Container', default=REQUIRED,
          description='For each act, run and market write at each node, blank where the seat may '
                      'perform it there and else the sentence the record would refuse it with'),
        F('sees', 'Table', default=REQUIRED,
          description="The nodes whose positions the seat is shown, blank where it is shown the "
                      'whole book')]


@app.get('/book/seat', summary='What the seat asking may do, and at which nodes')
def book_seat(actor: str = None):
    """`{seat, verbs, demands, firm, may, sees}` - the seat this request's acts are filed under and,
    for every verb a grant names - `book`, `approve`, `mark` and the rest - the nodes it holds that
    verb at, each reaching every path under it: null where nothing narrows it, a grant over `*` or no
    capabilities document in force, and empty where it holds it nowhere. The grants fold's own
    answer (`spine.sight`). `demands` is the map in force, act -> the verb it demands
    (`spine.demands`), so a control asked by the act it performs is one the record clears. `may`
    is act -> node -> null where the seat may perform it there, else the sentence the record
    refuses it with before where its denial would stand (`spine.may`): every act the map has a
    seat's verb do and every run in `RUNS`, at the book, each node the record declares or holds a
    position at, and each node above one, and each write of `MARKET_WRITES` at the node it is
    judged at (`written`), the firm's keyed `*` - kept on the served book under the poll's key.
    `sees` is null where the seat is shown the whole book, a verb held at it or above
    (`spine.reaches`), else the nodes whose positions it is shown, sorted. A request naming no
    seat is refused as each of its acts would be. `firm` names the acts of the map the record judges
    at the firm whatever node performs them, the firm's own facts (`capability.FIRM_TYPES`). 404
    where no home is configured.
    """
    recorded()
    seat = spine.actor(actor)
    sight = spine.sight(seat)
    demands = spine.demands()

    def may(document, _):
        held = ({spine.book_name(document)} | {row['path'] for row in spine.portfolios()}
                | {row['portfolio'] for row in spine.positions()}) - {None}
        nodes = {node.rsplit('/', depth)[0] for node in held for depth in range(node.count('/') + 1)}
        runs = {name: spine.admission(lane) for name, lane in RUNS.items()}
        return spine.may(seat, sorted(nodes), dict(
            {name: (verb, refused, anywhere, None)
             for name, (verb, _, refused, anywhere) in runs.items()},
            **{name: written(name) for name in MARKET_WRITES}))

    return {'seat': seat, 'verbs': {verb: None if sight is None else sight[verb]
                                    for verb in spine.package().vocabulary.VERBS},
            'demands': demands,
            'firm': sorted(set(demands).intersection(spine.package().capability.FIRM_TYPES)),
            'may': may({}, None) if BOOK is None else polled(BOOK, ('seat', seat), may),
            'sees': None if spine.reaches(sight, book_served())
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


def close_verdict(rows, day):
    """Whether a close on `day` is legal over an already-compiled diary, what holds it, and the
    money due by it that is not settled.

    What holds a close is what determines a value, exactly three things (`outstanding`): a
    `fixing` row no declared source holds a print for, an `expiry` row whose terms vest a choice
    nobody has elected, and - on every day, having no date of its own - an `unreadable` row, a deal
    the compile could not read at all. An expiry a fixing determines never blocks a close: the
    fixing and payment rows already carry it.

    Money a party has not paid holds no close: it is carried, aged and shown. `unsettled` is every
    `payment` or `premium` row due by `day` the record does not read settled (`answered`), each
    with what is `outstanding` of it (`spine.owed`) and its `age`, the days from its due date to
    `day`.

    Over ROWS rather than over the book, so the read and the declaration answer one verdict about
    one document: the verb that declares a close compiles once and asks here, where calling the
    read verb again would judge a book the close is not struck on.
    """
    due = [row for row in rows if row['due_date'] and row['due_date'] <= day]
    # a deal nobody could read is outstanding on EVERY day: it has no date, and a close declared
    # over a book the engine could not read is a clean bill nobody earned
    outstanding = [row for row in rows if row['kind'] == Diary.UNREADABLE] + [row for row in due if
                   (row['kind'] == Diary.FIXING and row['source'] is None) or
                   (row['kind'] == Diary.EXPIRY and row['needs'] is not None)]
    unsettled = [dict(row, outstanding=spine.owed(row), age=(
        pd.Timestamp(day) - pd.Timestamp(row['due_date'])).days) for row in due
        if row['kind'] in SETTLES and row['state'] != SETTLED]
    return {'date': day, 'legal': not outstanding, 'due': len(due), 'outstanding': outstanding,
            'unsettled': unsettled}


#: The act that files the fact each kind of outstanding row waits on (`close_verdict`), whose verb
#: a seat holds to clear it; a deal nobody can read is amended into one somebody can.
CLEARED_BY = {Diary.FIXING: 'fixing_observed', Diary.EXPIRY: 'election',
              Diary.UNREADABLE: 'amendment'}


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
    if row.get('settled') is not None:
        return '{} pays {} {}, {} of it settled and {} outstanding'.format(
            trade, row['amount'], row['currency'], row['settled'], row['outstanding'])
    return '{} pays {} {} and no settlement is filed against it'.format(
        trade, 'an undetermined amount' if row['amount'] is None else row['amount'],
        row['currency'])


class CloseVerdict(Answer):
    """`GET /book/close/check`: whether a close on a day is legal, the diary rows it waits on and
    the money due by it that is not settled (`close_verdict`)."""
    fields = [
        F('date', 'Date', default=REQUIRED, description='The day a close is asked about'),
        F('legal', 'Text', default=REQUIRED, values=[True, False],
          description='True where nothing is outstanding and a close may be declared on the day'),
        F('due', 'Integer', default=REQUIRED,
          description='How many diary rows of any kind and state fall due on or before the day'),
        F('outstanding', 'Table', sub_fields=DiaryRow.fields,
          description='The diary rows the close waits on: an unreadable deal on every day, a '
                      'fixing due with no print from a declared source, and an expiry due whose '
                      'choice nobody has elected'),
        F('unsettled', 'Table', sub_fields=DiaryRow.fields,
          description='Every payment and premium due by the day that is not settled, each with '
                      'what is outstanding and its age, which holds no close and which the close '
                      'carries until the money moves')]


@app.get('/book/close/check', summary='Whether a close on this date is legal, and what it waits on')
def book_close_check(date: str):
    """`?date=YYYY-MM-DD` - THE CATCH-UP RULE as a read: a close is legal on a day when every diary
    entry due on or before it that determines a value has its fact, which is `close_verdict` over
    the book's own diary; the money due by it and not settled holds nothing and is answered under
    `unsettled`, each row with what is `outstanding` and its `age` in days on that day.

    Nothing is DECLARED here. Declaring the close is `POST /book/close`'s act and stays a verb;
    this says whether the record is ready for one. 404 where no home is configured.
    """
    day = read_day(date)
    document, _ = recording().read()
    return close_verdict(announced(document), day)


@app.post('/book/close', summary='Declare the official close - behind the check\'s own verdict')
def book_close(request: dict):
    """`{market?, date?, actor}` - declare the official close over the live book's values vector.

    `market` defaults to the one the record designates for the P&L, which the marks and the P&L
    read - a desk has one official close - and to `official` where it designates none; `date` to
    the book's own `Calculation.Base_Date`, parsed exactly as the check parses its `?date=`.

    THE CLOSE RUNS BEHIND THE CHECK. `close_verdict` is the catch-up rule `/book/close/check`
    answers with, and a day it calls illegal refuses HERE naming what it waits on, with nothing
    appended - a close declared over a print nobody filed or a payoff nobody elected is a clean
    bill nobody earned, while money a party has not paid holds no close and is carried. ONE READ
    OF THE BOOK: the verdict is taken over the document this close is struck on, since a booking
    landing between two reads would make it a statement about a book the close was not declared
    over. A SECOND close for one day supersedes that day's first rather than
    correcting it, so a day restated is two facts, both readable, and the answer names the close of
    its day it stands over; the market stands on its latest close by day, so a past day restated
    never unseats a later day's. 404 where no home is configured.
    """
    document, _ = recording().read()
    # the verb the declaration itself demands under the map in force, asked before the diary
    spine.entitled(spine.demands()['official_close_declared'], request.get('actor'), None,
                   'official_close_declared', 'no close is declared')
    # both defaults are CONVENTIONS, so only an omitted key takes one: a date or a market that
    # names nothing is a value to refuse, and an empty day is one a string compare calls legal
    market = official_market() if request.get('market') is None else request['market']
    day = spine.base_day(document) if request.get('date') is None else read_day(request['date'])
    verdict = close_verdict(announced(document), day)
    if not verdict['legal']:
        outstanding, demands = verdict['outstanding'], spine.demands()
        raise HTTPException(422, 'a close on {} is not legal and nothing is declared: {}{}. A seat '
                                 'holding {} files what they wait on, and the close is declared '
                                 'again'.format(day, '; '.join(map(waiting_on, outstanding[:8])), (
                                     '; and {} more'.format(len(outstanding) - 8)
                                     if len(outstanding) > 8 else ''), ' or '.join(sorted({
                                         demands[CLEARED_BY[row['kind']]]
                                         for row in outstanding}))))
    declared = load(document).declare_close(
        market, actor=request.get('actor'), date=day, unsettled=[
            dict({field: value for field, value in row.items() if field not in ANSWERED},
                 state=Diary.DUE) for row in verdict['unsettled'] if row['key']])
    return recorded_at(declared, market=market, date=day, values_hash=declared['values_hash'],
                       supersedes_lsn=max((row['lsn'] for row in spine.closes(market)
                                           if row['date'] == day and row['lsn'] < declared['lsn']),
                                          default=None))


class SettlementFile(Answer):
    """`POST /book/settlements`: the payments and premiums one day's settlement file instructs."""
    fields = [
        F('values_hash', 'Text', default=REQUIRED,
          description='The hash of the market values the file was struck on, the board standing '
                      'on the market the desk designates for the export'),
        F('due_before', 'Date', default=REQUIRED,
          description='The day the file is struck for, every row it instructs due on or before it'),
        F('totals', 'Container', default=REQUIRED,
          description='What the rows instruct summed in each currency, positive where the bank '
                      'receives net'),
        F('rows', 'Table', sub_fields=spine.SettlementRow.fields,
          description='Every payment and premium due by the day that is not settled and not held, '
                      'each at what it still owes'),
        F('held', 'Table', sub_fields=spine.SettlementRow.fields,
          description='Every payment and premium due by the day that the bank pays under an '
                      'agreement a hold stands on, each with its hold, which the file does not '
                      'instruct and no total counts'),
        F('count', 'Integer', default=REQUIRED, description='How many rows the file instructs'),
        F('market', 'Container',
          description='The market name the file was resolved under and where that name stands',
          sub_fields=[
              F('name', 'Text', default=REQUIRED,
                description='The market name the desk designates for the settlement export'),
              F('values_hash', 'Text', default=REQUIRED,
                description='The hash of the market values the name stands on'),
              F('lsn', 'Integer', default=REQUIRED,
                description="The record's position of the declaration or close the name stands "
                            'on')])]


@app.post('/book/settlements', summary='The settlement file for one day, on the designated market')
def book_settlements(request: dict):
    """`{due_before, actor?}` - every payment and premium due by a day that is not settled, each at
    what it still owes - a row part paid at what is outstanding - totalled by currency and struck
    on ONE market.

    `due_before` HAS NO DEFAULT: a settlement file is struck FOR a day, and one that exported every
    payment the book will ever make would instruct the whole book.

    THE VERB TAKES NO MARKET. Which board a settlement file is struck on is the one the record's
    `tiers` policy DESIGNATES for the export, so resolving another through it is unrepresentable
    rather than merely refused; a home that designates nothing, or designates a name nothing stands
    under, refuses before anything is compiled and is told what to declare.

    The rows are the DIARY's, compiled and cached exactly as `GET /book/diary` compiles them - one
    job on the compute queue at a base valuation's cost class, compiled as the hub's own once the
    seat asking holds `settle`, and two asks over an unmoved book are one compile - with the
    premiums its fills move (`announced`), each row saying the `kind` it settles as. A row whose
    amount is not determined, and a row naming no currency, refuse BY NAME rather than instructing a
    payment of zero.

    The answer is the exporter's own plus two keys: `values_hash` is the BOARD the file was struck
    on, which is the exporter's statement, and `market` is the name it was resolved under with the
    position that name stands at, which is the record's. A row carries the `agreement` it is due
    under where it is one (`answered`), which its settlement names. 404 where no home is
    configured.
    """
    document, _ = recording().read()
    spine.entitled(spine.SETTLE, request.get('actor'), book_name(document), 'settlement_export',
                   'no settlement file is struck')
    if request.get('due_before') is None:
        raise HTTPException(422, 'a settlement file is struck FOR a day, so due_before has no '
                                 'default: post it as YYYY-MM-DD - a file carrying every payment '
                                 'the book will ever make would instruct the whole book')
    day = read_day(request['due_before'])
    market = spine.designated_market(spine.SETTLEMENT_EXPORT)
    rows = announced(document)
    try:
        exported = export_settlements(rows, market['values_hash'], day)
    except ValueError as error:
        raise HTTPException(422, str(error))
    return dict(exported, count=len(exported['rows']), market={
        field: market[field] for field in ('name', 'values_hash', 'lsn')})


#: The desk PROJECTION's own file, beside the book in `DV_HOME`. A file rather than memory because
#: it is a desk file like the book: the blotter's XVA view is a READ of it, and it has to survive
#: the service restarting without the desk paying for a whole recalc to see its own numbers again.
XVA_FILE = 'xva.json'
XVA_LOCK = threading.Lock()

#: The CVA block a recalc switches on, in the shape the engine's own CVA fixtures configure it.
#: `Calculate` and `Counterparty` are decided per set; the rest is what a desk PROJECTION wants -
#: deterministic deflation and hazard rates, no gradient.
XVA_CVA_BLOCK = {'Calculate': 'Yes', 'Counterparty': '', 'Bank': '',
                 'Deflate_Stochastically': 'No', 'Stochastic_Hazard_Rates': 'No',
                 'Gradient': 'No'}

#: The FVA block a recalc switches on beside the CVA one - the projection's second column.
#: `Calculate` and `Counterparty` are decided per set, the funding and risk-free curves are the
#: book calculation's own to state, and the rest is the CVA block's posture.
XVA_FVA_BLOCK = {'Calculate': 'Yes', 'Counterparty': '', 'Bank': '',
                 'Deflate_Stochastically': 'No', 'Stochastic_Funding': 'No', 'Gradient': 'No'}

#: What a set's runs file on its row beside its status, each a null where they said nothing.
XVA_COLUMNS = ('cva', 'fva', 'peaks', 'after_collateral', 'currency', 'as_of', 'result_id',
               'plan_hash', 'values_hash', 'seed', 'quasi_seed')


def xva_path():
    return os.path.join(dv_home(), XVA_FILE)


def read_projection():
    """The projection as it stands on disk - `{'sets': {Reference: row}}`, empty where no recalc
    has ever run. A fresh parse every time, the worker thread writing this file and the request
    thread reading it. A file that is there but not JSON refuses BY NAME: "no XVA at all" and "the
    file is broken" are different facts."""
    try:
        return desk_file(XVA_FILE, {'sets': {}})
    except ValueError as error:
        raise HTTPException(422, "the desk's XVA projection, {}, is not readable as one ({}), so "
                                 'no XVA row is read from it'.format(XVA_FILE, error))


def write_row(reference, row):
    """One set's row into the projection under one lock: read, replace that row, write it back
    (`write_file`).

    A MOSAIC on purpose. Only the named row moves, every other row keeps the `as_of` of the run
    that produced it, and a partial recalc is therefore a partial WRITE rather than a whole file
    rebuilt from whatever happened to be current. The lock is what lets the queue drain set after
    set without one row's write losing another's.
    """
    with XVA_LOCK:
        projection = read_projection()
        projection.setdefault('sets', {})[reference] = row
        os.makedirs(dv_home(), exist_ok=True)
        write_file(xva_path(), json.dumps(projection, indent=2))
    return row


def set_terms(deal):
    """`(counterparty, collateralized)` off a netting set's own CSA fields.

    `Credit_Support_Amounts.Counterparty` is the one the engine reads too - the `SurvivalProb`
    factor the CVA discounts by - so the recalc and the row cannot name two different
    counterparties. `Collateralized` is declared as 'True'/'False' TEXT and the string "False" is
    truthy in every browser, so the row carries the READING rather than the spelling - the
    record's (`CSA.collateralised`), where only 'True' collateralises a set.
    """
    support = deal.get('Credit_Support_Amounts') or {}
    return support.get('Counterparty') or '', spine.package().projections.CSA.collateralised(deal)


def xva_document(document, node, counterparty):
    """A `CreditMonteCarlo` job over the book carrying ONE netting set's subtree, priced for BOTH
    adjustments the projection carries; a set's XVA reads one or two of these (`xva_runs`).

    The book's market data, calendars, bootstrappers and report currency travel WHOLE - the CVA
    reads the counterparty's `SurvivalProb` block off them - and four things are decided here: the
    deal tree becomes that set alone, the calculation becomes a CMC, and the CVA and FVA blocks are
    both switched on against the counterparty the SET names.

    THE CUBE IS THE ONE A CVA-ONLY RUN SEES. `Funding_Valuation_Adjustment.Calculate` sets
    `CMC_State.scale_survival`, so a netting set under that flag reports its MTM already multiplied
    by the counterparty's survival probability; that factor is positive and deterministic per
    bucket, so the CVA integrand divides it back out and the `cva` column reads the same either
    way, 0 ULP on both of the gate's sets. FVA keeps the scaled cube it is defined on.

    The synthesized fields are a FLOOR: an authored adjustment block keeps every field but
    `Calculate` and the counterparty. No path count or batching is written, the engine's declared
    defaults being what a calculation stating neither runs at, and no curve: the engine deflates on
    the base currency's own and reads a blank risk-free curve as it, so nothing here reads the
    market.

    THE FVA FUNDS AT THE CURVES THE CALCULATION IT IS HANDED STATES, `Funding_Cost_Interest_Curve`
    and `Funding_Benefit_Interest_Curve` over its `Risk_Free_Curve`, for every set alike: the book
    file's own block, under the `calculation` policy's where the desk records (`priced`). A
    calculation stating no funding curve leaves both blank, which the engine reads as the risk-free
    curve, and the FVA is exactly 0.0. A set's own `Funding_Rate` is its collateral adjustment's
    term and no FVA funds at it.
    """
    # only the root of the tree and the calculation are written, so the market is shared, not copied
    deals = document['Calc']['Deals']
    run = dict(document, Calc=dict(document['Calc'], Deals=dict(
        deals, Deals=dict(deals['Deals'], Children=[node]))))
    # the pin moves on a booking into any set, so one set's plan does not carry it
    run.pop(SPINE_PIN, None)
    calculation = dict(run['Calc']['Calculation'], Object='CreditMonteCarlo')
    for adjustment, floor in (('Credit_Valuation_Adjustment', XVA_CVA_BLOCK),
                              ('Funding_Valuation_Adjustment', XVA_FVA_BLOCK)):
        calculation[adjustment] = {**floor, **(calculation.get(adjustment) or {}),
                                   'Calculate': 'Yes', 'Counterparty': counterparty}
    run['Calc']['Calculation'] = calculation
    return run


def xva_runs(document, node, terms):
    """The jobs one netting set's XVA reads (`xva_document`), against the counterparty its `terms`
    name (`set_terms`): the set as written, and where it has a margin period of risk
    (`NettingCollateralSet.margined`) the set at both periods 0, whose FVA funds what its
    collateral leaves rather than its closeout (`xva_results`)."""
    deal = node['Instrument']['.Deal']
    jobs = [xva_document(document, node, terms[0])]
    # a set not stating `Collateralized` reads uncollateralised here and is refused in its run
    if terms[1] and instruments.NettingCollateralSet.margined(completed(deal)):
        jobs.append(xva_document(document, dict(node, Instrument=dict(node['Instrument'], **{
            '.Deal': dict(deal, Liquidation_Period=0, Settlement_Period=0)})), terms[0]))
    return jobs


def xva_results(results):
    """What one set's XVA reads off the `Results` of its runs (`xva_runs`): the first's, with the
    FVA of the last. A gradient its calculation asks for stays the first's."""
    return dict(results[0], fva=results[-1]['fva'])


def funding_plan(plans):
    """`{funding_plan_hash}`, the second of the plans of a set's runs (`xva_runs`), the one its FVA
    is read from, for a stamp naming the first as `plan_hash` - empty where it runs one."""
    return {'funding_plan_hash': plans[1]} if plans[1:] else {}


def exposure(profile):
    """`{peaks, after_collateral, profile}` off a run's `exposure_profile` table in wire form: the
    largest number of `EE` and of each `PFE_` column, `{value, day}` with the day it first falls
    on; the `EE` of its first row, the base date's, where a set's value is net of the collateral
    it holds, nought where the client is owed; and the table itself as `{columns, index, data}`,
    every day `YYYY-MM-DD`."""
    frame, peaks, after = profile['.DataFrame'], {}, None
    days = [plain(label) for label in frame['index']]
    for at, column in enumerate(frame['columns']):
        if column == 'EE' or column.startswith('PFE_'):
            values = [row[at] for row in frame['data']]
            peak = max(values)
            peaks[column] = {'value': peak, 'day': days[values.index(peak)]}
            after = values[0] if column == 'EE' else after
    return {'peaks': peaks, 'after_collateral': after, 'profile': dict(frame, index=days)}


class XvaJob:
    """One netting set's CVA and FVA as ONE unit of queued work - the runs `xva_runs` composes -
    and the projection row it lands as.

    TWO COLUMNS, ONE UNIT. The row carries both under one `as_of` and one replay tuple, every
    column off the run of the set as written but, for a set with a margin period of risk, its FVA
    off the run at both periods 0 (`xva_results`). There is no KVA column, not even a null one:
    nothing in the engine computes a capital charge, and a null would read as "not run yet" when
    the fact is "not implemented".

    PER-SET GRANULARITY IS THE POINT. A whole-book recalc queues one of these per set rather than
    one run over the lot, so the queue DRAINS between sets: a quote or a base valuation submitted
    mid-recalc jumps every set still waiting, and the projection fills in row by row.

    The row is written on completion EITHER WAY. A failed run - commonly a counterparty the market
    data carries no `SurvivalProb` block for - lands `status: 'failed'` with the engine's own
    wording, and the factor it wanted under `missing` (`failed`), because a
    desk reads why a number is missing off the same file the numbers are in. The
    error still travels to the result store, so `/results/{result_id}` is never told otherwise. A
    run that skipped a deal is a failed run (`utils.run_whole`): a dropped deal must never read as
    a smaller CVA.

    It holds the set's DOCUMENTS and the bytes of each file they name as its stamp hashed them, and
    the worker loads the one over the other onto the executor's long-lived context
    (`ComputeExecutor.session_for`), so nothing parses on the request thread and the runs price the
    content its id names, whatever the files say by then.
    """

    def __init__(self, documents, reference, terms, result_id, stamp, held):
        self.documents, self.reference = documents, reference
        self.counterparty, self.collateralized = terms
        self.result_id, self.stamp, self.held = result_id, stamp, held

    def row(self, **fields):
        """The set's row: who it is against, what was run, and what came back - the replay tuple
        included, so a number on the blotter can be reproduced from the row alone: `plan_hash` the
        content hash of the set's document, `values_hash` that of the digests of the market data
        and calendar files it names, and `currency` the one the run reported in. The plan a
        margined set's FVA is read from is on the stamp its `result_id` names (`funding_plan`).

        Both adjustment columns, `peaks`, `profile` (`exposure`) and `missing` (`failed`) are in
        the BASE dict as nulls, so a row is never filed missing one: a failure path states its error
        and nothing else, and every row the file carries has the same keys whatever happened to it."""
        row = dict.fromkeys(XVA_COLUMNS + ('profile', 'missing'))
        row.update({key: self.stamp[key] for key in XVA_COLUMNS if key in self.stamp},
                   counterparty=self.counterparty, collateralized=self.collateralized,
                   currency=structures.reporting_currency(self.documents[0]),
                   result_id=self.result_id, as_of=as_of())
        return dict(row, **fields)

    def failed(self, error, factor=None):
        """The row of a run that failed saying `error`, and where it failed for want of the price
        factor `factor` (`utils.MissingFactor`), its name under `missing` - the run's fact, which
        the XVA read joins with what supplies it (`xva_view`)."""
        return self.row(status='failed', error=error, missing=factor)

    @staticmethod
    def adjustments(results, stored=False):
        """The columns one run's results carry - `{'cva': ..., 'fva': ...}`.

        Takes the run's `Results` or a stored result's `tables`, the same mapping either side of
        the JSON. `stored` is where the leniency belongs: a result filed before this column existed
        carries no `fva` and is written UP rather than re-run, so a missing number there reads None.

        A FRESH run is strict. Both adjustments were asked for in the same job, so a missing `fva`
        table is a defect of this run rather than age, and filing a null a desk would read as 'no
        funding cost' must not happen quietly - it raises, and `run_job` files the row as failed.
        """
        fva = results.get('fva') if stored else results['fva']
        return {'cva': float(results['cva']), 'fva': None if fva is None else float(fva)}

    def landed(self, result):
        """The row a run the store ALREADY holds lands as.

        Content addressing makes an identical recalc one execution, so a set whose numbers are
        already filed is written up from them rather than paid for again - which also keeps a
        projection whose file was lost one request away from whole rather than one CMC.
        """
        if result['status'] != 'done':
            return self.failed(result.get('error'), result.get('missing'))
        return self.row(status='done', **self.adjustments(result['tables'], stored=True),
                        **exposure(result['tables']['exposure_profile']))

    def run_job(self):
        try:
            session = EXECUTOR.session_for(self.documents[0], self.stamp['values_hash'])
            session.held = self.held
            outs = [utils.run_whole(lambda: load(document, session).run_job())[1]
                    for document in self.documents]
            out = dict(outs[0], Results=xva_results([answer['Results'] for answer in outs]))
            landed = dict(self.adjustments(out['Results']),
                          **exposure(as_json(out['Results']['exposure_profile'])))
        except Exception as error:
            write_row(self.reference, self.failed(str(error), missing_factor(error)))
            raise
        write_row(self.reference, self.row(status='done', **landed))
        return None, out


@app.post('/book/xva', summary='Recalculate the XVA projection - every netting set, or the named ones')
def book_xva(request: dict):
    """`{netting_sets: [Reference] | null}` - null is every `NettingCollateralSet` in the book.

    THE PROJECTION IS NOT REFRESHED ON THE TICK. A credit Monte Carlo is minutes of device time, so
    `xva.json` moves only when a desk asks, and this is the asking. One job per SET, at the CMC's
    own cost class, each writing its own row on completion - so a partial recalc moves the rows it
    names and the desk's quotes keep jumping the queue while the sets drain.

    Each job runs the `CreditMonteCarlo`s `xva_runs` composes over the book carrying THAT set's
    subtree, with both adjustment blocks on against the counterparty the set's own
    `Credit_Support_Amounts` names, so `cva` and `fva` share an `as_of` and a replay tuple. A
    reference that names no netting set refuses BY NAME and queues nothing at all. WHAT IT RUNS AT
    is the book file's own calculation, and on a desk that records the `calculation` policy's
    credit block over it: the official run.

    NOTHING IS PARSED HERE. A set's stamp is the content hash of each document it runs
    (`funding_plan`), the sha256 of the market data and calendar files they name, the engine
    version and the two seeds; the worker loads them over the bytes those digests were taken of, so
    a file rewritten while the set waits moves nothing its id names.

    Answers `{queued: [{reference, result_id}]}`. Content addressing applies: the same set over an
    unmoved book and unmoved files is one run, and asking twice hands back the id of the first.
    """
    document = priced(live_book().read()[0], 'CreditMonteCarlo')
    found = {node['Instrument']['.Deal'].get('Reference'): node
             for _, node in netting_sets(document)}
    named = request.get('netting_sets')
    references = sorted(found) if named is None else list(named)
    unknown = [reference for reference in references if reference not in found]
    if unknown:
        raise HTTPException(422, 'the book carries no NettingCollateralSet called {} - its sets '
                                 'are {}'.format(', '.join(map(repr, sorted(set(unknown)))),
                                                 ', '.join(sorted(found)) or 'none'))

    reader = Context()
    reader.held = {name: reader.digest(name)[0]
                   for name in Context.named(document).values() if name}
    queued, files, filed = [], content_hash(reader.files(document)), read_projection()['sets']
    for reference in references:
        node = found[reference]
        terms = set_terms(node['Instrument']['.Deal'])
        jobs = xva_runs(document, node, terms)
        plans = [content_hash(job) for job in jobs]
        stamp = dict(plan_hash=plans[0], values_hash=files, engine_version=__version__,
                     **spine.replay_seeds(jobs[0]['Calc']['Calculation']), **funding_plan(plans))
        result_id = content_hash(stamp)
        run = XvaJob(jobs, reference, terms, result_id, stamp, reader.held)
        status = EXECUTOR.submit(
            Job(result_id, run, stamp, spine.CURIOSITY, actor=request.get('actor'),
                book=book_name(document)), HEAVY)
        live_book().xva_pending[reference] = result_id
        # a run still to land writes its own row; one already run is written here only where its
        # row is missing or names another run. The file is read once for the request, and again
        # only for a row that read did not find, which the worker may have landed since
        if status not in ('queued', 'running') and (
                filed.get(reference) or {}).get('result_id') != result_id:
            standing = read_projection()['sets'].get(reference)
            if standing is None or standing.get('result_id') != result_id:
                write_row(reference, run.landed(EXECUTOR.result(result_id)))
        queued.append({'reference': reference, 'result_id': result_id})
    return {'queued': queued}


def xva_pair(document, deal_path):
    """`(jobs, terms)`: the credit Monte Carlo jobs an XVA increment is the difference of, in
    `[with, without]` pairs, and the set, counterparty and report currency it is answered for.

    A pair for each run of the netting set `deal_path` sits in, composed as its recalc composes
    them (`xva_runs`): once with the candidate as written, and once with its MIRROR beside it, the
    candidate held short by the rule the record holds a short position by (`spine.scaled` at -1).
    The pair is worth nothing on every path, so the second run carries every date and factor of
    the first and none of the trade's value, and no pricer is asked an amount of zero.
    """
    if deal_path is None:
        raise ValueError('an XVA increment is asked of a candidate - state the `deal`, or the '
                         '`quote_id` whose pending trade it prices - or of a trade the book '
                         'holds, by its `deal_path`')
    found = [(path, node) for path, node in netting_sets(document)
             if deal_path.startswith(path + '/')]
    if not found:
        raise ValueError(
            'a trade is priced into the netting set it goes under, and this one goes under none '
            '- a candidate names its client\'s set as the `parent_reference`: the book carries '
            '{}'.format(
                ', '.join(structures.netting_set_references(document)) or 'none'))
    path, node = found[-1]
    # only the deal tree differs: the market is shared, `xva_document` copying before it writes
    without = dict(document, Calc=dict(document['Calc'], Deals=deepcopy(document['Calc']['Deals'])))
    deal_at(without, deal_path.rsplit('/', 1)[0])['Children'].append(
        spine.scaled(deal_at(without, deal_path), -1))
    terms = set_terms(node['Instrument']['.Deal'])
    sides = [xva_runs(job, deal_at(job, path), terms) for job in (document, without)]
    return [job for pair in zip(*sides) for job in pair], {
        'netting_set': node['Instrument']['.Deal'].get('Reference'), 'counterparty': terms[0],
        'currency': structures.reporting_currency(document)}


class IncrementJob:
    """What a candidate does to its netting set's XVA, as ONE unit of queued work: the pairs of runs
    `xva_pair` composes, one after the other, and their difference.

    SAME PATHS OR NO ANSWER. A run draws its normals in one block shaped by the factors it
    simulates and the dates it simulates on, so a date or a factor one run has and the other lacks
    hands every path a different draw and the difference is Monte Carlo noise, not the trade. The
    two runs of each pair are compared on what they compiled to and a pair that differs fails
    naming both.

    THE ANSWER IS WITH LESS WITHOUT, in the run's report currency, under `stats.Increment`: CVA,
    FVA and the peak of the expected exposure and of each PFE column, `{value, day}`, beside
    the paths the first pair drew, each side read off its runs as a set's row is (`xva_results`)
    and kept under `with` and `without`.

    AND WHAT IT DOES TO A CREDIT LIMIT, where the set draws on one (`limits_against`): `limits`
    carries each limit's entry (`limit_usage`) with the set's peak the run's own in place of its
    row's - `usage`, `headroom` and `breached` with the trade, `usage_without` and
    `breached_without` the usage without it and whether that is above the limit. A trade that
    would breach is answered like any other: nothing here blocks.
    """

    def __init__(self, contexts, terms, limits):
        self.contexts, self.terms, self.limits = contexts, terms, limits

    def run_job(self):
        runs = [utils.run_whole(context.run_job) for context in self.contexts]
        drawn = [(sorted(calc.time_grid.scenario_dates), sorted(calc.time_grid.mtm_dates),
                  [utils.check_tuple_name(factor) for factor in calc.stoch_factors])
                 for calc, _ in runs]
        for held, mirrored in zip(drawn[0::2], drawn[1::2]):
            if held != mirrored:
                raise ValueError(
                    'the run with the candidate beside its mirror simulates {} dates and values on '
                    '{} over {} and the run with the candidate {} and {} over {}: the two runs '
                    'draw different paths, so their difference is Monte Carlo noise and not the '
                    'trade'.format(len(mirrored[0]), len(mirrored[1]), mirrored[2], len(held[0]),
                                   len(held[1]), held[2]))
        results = [xva_results([out['Results'] for _, out in runs[side::2]]) for side in (0, 1)]
        stats = runs[0][1]['Stats']
        answer = dict(self.terms, paths={
            'seed': stats['Random_Seed'], 'dates': len(drawn[0][0]), 'factors': drawn[0][2],
            'count': stats['Batch_Size'] * stats['Simulation_Batches']})
        for name in ('cva', 'fva'):
            numbers = [float(result[name]) for result in results]
            answer[name] = {'with': numbers[0], 'without': numbers[1],
                            'increment': numbers[0] - numbers[1]}
        peaks = [exposure(as_json(result['exposure_profile']))['peaks'] for result in results]
        for column, peak in peaks[0].items():
            answer[column] = {'with': peak, 'without': peaks[1][column],
                              'increment': peak['value'] - peaks[1][column]['value']}
        if self.limits:
            column = pfe_column(peaks[0])
            mine = [(self.terms['netting_set'], column and answer[column][run]['value'],
                     self.terms['currency']) for run in ('with', 'without')]
            answer['limits'] = [
                dict(limit_usage(limit, others + [mine[0]]), usage_without=without['usage'],
                     breached_without=without['breached'])
                for limit, others in self.limits
                for without in [limit_usage(limit, others + [mine[1]])]]
        return None, {'Results': {'with': results[0], 'without': results[1]},
                      'Stats': {'Increment': answer}}


def projection_entry(row, **book):
    """One row of the XVA view: what the BOOK says the set is now, over what the last RUN said
    about it. Every field is always present - a never-run set reads `status: 'never run'` with
    nulls beside it - so a blotter renders one table rather than branching per row.

    A row filed before a column existed is still a row: `fva` is read like every other field, so a
    CVA-only row reads `done` with a null `fva`, one filed before `currency` a null currency
    rather than the open book's, and one filed before its exposure null `peaks`. The projection is
    a mosaic in TIME as well as across sets, and the remedy for a null column is the recalc an old
    `as_of` takes."""
    row = row or {}
    entry = dict({'reference': None, 'deal_path': None, 'counterparty': row.get('counterparty'),
                  'collateralized': row.get('collateralized'), 'note': None, 'held': None,
                  'lacks': None, 'balance_currency': None}, **book)
    entry.update({key: row.get(key) for key in XVA_COLUMNS + ('error', 'missing')},
                 status=row.get('status', 'never run'))
    return entry


def recalc_of(reference):
    """`{result_id, status}` of the recalc of the set `reference` still queued or running, else
    None: a row names the run that PRODUCED it, never one still running, whose id is the book's."""
    pending = live_book().xva_pending.get(reference)
    outcome = EXECUTOR.result(pending) if pending is not None else None
    return ({'result_id': pending, 'status': outcome['status']}
            if outcome is not None and outcome['status'] in ('queued', 'running') else None)


@app.get('/book/xva', summary='The XVA projection - the last run per netting set, as it stands')
def book_xva_view():
    """The projection, joined with the book's own set list - the blotter's second data view, and a
    READ: nothing here runs, and the numbers are as old as their rows say they are.

    Netting sets are the instruments. Each entry carries what the book says the set is NOW
    (`reference`, `deal_path`, `counterparty`, `collateralized`) over what the last run said
    (`cva`, `fva`, `as_of`, `status` and the replay tuple). A set with no row yet reads `status:
    'never run'`; a ROW whose set has since left the book carries a null `deal_path` and a `note`
    rather than being dropped. A recalc still queued or running rides under `recalc`.

    THE ADJUSTMENTS ARE COLUMNS OF ONE ROW, off one unit of work per set (`XvaJob`), so they share
    an `as_of` and a replay tuple and can be added without asking whether they were priced on the
    same market. `fva` is the funding cost less the benefit over the exposure, each the spread of
    the funding curve the book's calculation states over the risk-free curve, so a book stating
    neither reads exactly 0.0 on every set, and a set with a margin period of risk reads it at both
    periods 0 (`xva_runs`). There is no `kva` column and no null one: nothing computes a capital
    charge, and a null would read as "not recalculated yet".

    STALENESS IS DATA. The rows carry different `as_of` stamps on purpose - that is what a partial
    recalc means - so the view never blocks, never runs a CMC, and never hides a number's age.
    `currency` is the one the row's own run reported in, and `peaks` the largest `EE` and each
    `PFE_<percentile>` the run's exposure profile reached, `{value, day}`. The profile itself is
    kept on the row and read one set at a time (`/book/xva/{reference}/profile`). `moved` is null
    where the row's run priced the book as it stands - the plan a recalc asked now would run - and
    otherwise says so: the day it was run on beside the book's, or that the book has moved since.

    `funding` is `{cost, benefit}`, the two curves a recalc asked NOW would fund its FVA at, null
    for one its calculation does not state: read as the run reads its calculation (`funded`), the
    `calculation` policy's block over the book file's own on a desk that records. A row says what
    its own run cost; this says what the next one funds at. Kept under the poll's key (`polled`).
    THE VIEW DOES NOT GO DOWN WITH THE POLICY: where the record refuses that calculation - a policy
    block the engine will not read - the rows answer as ever and `funding` names no curve, the
    refusal's sentence beside the two nulls under `refused`. The recalc is what refuses.

    `limits` is one entry per legal entity the record's `limits` policy declares a credit limit
    for (`limit_usage`): the limit, the `usage` these rows' peak exposures add up to against the
    entity and every entity under it, `clients`, and the `headroom` left. The sums are of the rows
    this answer carries, so a restated limit reads at once and nothing runs. Empty where none is
    declared and where the desk keeps no record.

    Each set carries what its terms read in the book's market, `held` and `lacks` (`terms_read`);
    where the book's calculation refuses the walk of the gaps, each `lacks` is null and
    `lacks_refused` states the refusal once, the holdings answered all the same.

    `overdue` is what the set's client owes the bank past its due date on the book's day,
    `{amounts: {currency: amount}, days}`, `days` the oldest in days and `amounts` empty where
    nothing is (`overdue`): shown beside the exposure and the limit usage, and added to neither.
    It is null until the book's diary has compiled, which this read queues and never waits on.

    A POLL WITH NOTHING MOVED IS A LOOKUP: the rows, `funding` and the limits are kept on the book
    under its `poll_key` over the XVA file and the desk's vocabulary (`xva_view`), the overdue
    money under the book's own once it is read, and each set's `recalc` is read beside them on
    every poll.
    """
    live = live_book()
    view = polled(live, 'xva', xva_view, xva_path(), *vocabulary_files())
    owed = polled(live, 'overdue', overdue)
    sets = [dict(entry, recalc=recalc_of(entry['reference']), overdue=None if owed is None else
                 owed.get(entry['reference'], {'amounts': {}, 'days': None}))
            for entry in view['sets']]
    return {'as_of': as_of(), 'sets': sets, 'funding': view['funding'],
            'limits': [limit_usage(limit, draws_on(limit, sets)) for limit in view['limits']],
            'lacks_refused': view['lacks_refused']}


def overdue(document, _):
    """`{netting set: {amounts, days}}` - what each client owes the bank past its due date on the
    book's own day: every row `close_verdict` names unsettled at an age of a day or more whose
    outstanding money the bank receives, summed by currency, `days` the oldest age. Read off the
    diary the book's reads compile without waiting on it (`hub_diary`), so None until that compile
    has landed; empty where no home is configured."""
    if not spine.configured():
        return {}
    diary = hub_diary(document, wait=False)
    if diary is None:
        return None
    found = {}
    for row in close_verdict(announced(document, diary['rows']),
                             spine.base_day(document))['unsettled']:
        if row['age'] > 0 and (row['outstanding'] or 0.0) > 0.0:
            owed = found.setdefault(row['netting_set'], {'amounts': {}, 'days': 0})
            owed['amounts'][row['currency']] = owed['amounts'].get(row['currency'], 0.0) + \
                row['outstanding']
            owed['days'] = max(owed['days'], row['age'])
    return found


def xva_view(document, _):
    """`{sets, funding, limits, lacks_refused}` - what `GET /book/xva` reads of `document`, the XVA
    file and the record: the rows joined with the book's sets (`xva_entries`), each with what its
    terms read in the book's market (`terms_read`), a failed row's `missing` factor with what
    supplies it (`suppliers`) and `moved`, what a row run on a book other than the one standing
    says (`moved_since`), the curves a recalc asked now funds at
    (`funded`), the credit limits declared (`credit_limits`), and what refused the walk of the
    sets' gaps, null where it was asked."""
    rows = read_projection().get('sets') or {}
    entries, moved = xva_entries(document, rows), moved_since(document, rows)
    reads, refused = terms_read(document, [node['Instrument']['.Deal']
                                           for _, node in netting_sets(document)])
    for entry, read in zip(entries, reads):
        entry.update(read)
    for entry in entries:
        entry['moved'] = moved.get(entry['reference'])
    # a failed row names the factor its run wanted; who supplies it is the desk's vocabulary now
    wanted = sorted({entry['missing'] for entry in entries if entry['missing']})
    supplied = suppliers(document, wanted) if wanted else {}
    for entry in entries:
        entry['missing'] = supplied.get(entry['missing'])
    return {'sets': entries, 'funding': funded(document), 'limits': credit_limits(),
            'lacks_refused': refused}


#: What a row says where its run priced the book on another day than the one it stands on, then
#: where it priced the book of the same day before it moved, then where that cannot be told.
MOVED_DAY = ('run on the book of {}, which now stands on {}: these numbers are not the book\'s as '
             'it stands, and a recalc prices the set on it')
MOVED_SINCE = ('the book has moved since this run - its market, its calculation, the trades under '
               'the set or its collateral - so these numbers are not the book\'s as it stands, and '
               'a recalc prices the set on it')
MOVED_UNTOLD = ('whether the book has moved since this run is not known, the book as it stands '
                'refusing a credit run: {}')


def moved_since(document, rows):
    """`{reference: sentence}` for each netting set `document` carries whose row among `rows`, the
    projection's, names a plan other than the one a recalc asked now would run (`book_xva`): the
    run's day where its profile's first day is not the book's (`MOVED_DAY`), and else that the book
    has moved since (`MOVED_SINCE`). A set with no row has nothing to say. Composed as the recalc
    composes it, over the book's official compile, and nothing runs; where that compile refuses,
    each row with a run says so in its words (`MOVED_UNTOLD`)."""
    if not rows:
        return {}
    try:
        compiled = priced(document, 'CreditMonteCarlo')
    except ValueError as refusal:
        return {node['Instrument']['.Deal'].get('Reference'): MOVED_UNTOLD.format(refusal)
                for _, node in netting_sets(document)
                if node['Instrument']['.Deal'].get('Reference') in rows}
    day = structures.timestamp(compiled['Calc']['Calculation']['Base_Date']).strftime('%Y-%m-%d')
    said = {}
    for _, node in netting_sets(compiled):
        deal = node['Instrument']['.Deal']
        row = rows.get(deal.get('Reference'))
        if row is None or row.get('plan_hash') == content_hash(
                xva_document(compiled, node, set_terms(deal)[0])):
            continue
        ran = ((row.get('profile') or {}).get('index') or [None])[0]
        said[deal.get('Reference')] = MOVED_DAY.format(ran, day) if ran and ran != day \
            else MOVED_SINCE
    return said


def suppliers(document, factors):
    """`{factor: row}` - who supplies each of `factors` (`dependency_answer`), kept on the book
    (`Book.supplies`) under the document's `market_stamp`, the `settled` stamps of the desk's
    vocabulary (`vocabulary_files`) and `factors`, so a read whose market and vocabulary stand
    still builds no market and reads neither file. Worked out afresh, and not kept, while either
    file is inside a tick of its last write."""
    files = [settled(path) for path in vocabulary_files()]
    key = None if None in files else content_hash(
        {'market': market_stamp(document), 'files': files, 'factors': factors})
    kept = BOOK.supplies.get(key) if key else None
    if kept is None:
        kept = {row['factor']: row for row in dependency_answer(document, [], factors)['factors']}
        if key:
            BOOK.supplies.put(key, kept)
    return kept


def funded(document):
    """`{cost, benefit}` - the curves a credit run of `document` asked now funds its FVA at, off
    the calculation that run reads (`spine.official_calculation`), None for one it does not
    state. Where the record refuses that calculation both are None beside `refused`, its sentence
    in the list a write's refusal answers."""
    funding = dict.fromkeys(('cost', 'benefit'))
    try:
        stated = spine.official_calculation(document, 'CreditMonteCarlo').get(
            'Funding_Valuation_Adjustment') or {}
    except spine.SpineRefused as refusal:
        return dict(funding, refused=[str(refusal)])
    return {leg: stated.get('Funding_{}_Interest_Curve'.format(leg.title())) or None
            for leg in funding}


#: What a credit limit's entry says where the exposure against it is in another currency: the
#: limit's own, then the currencies the netting sets' runs reported in.
NOT_COMPARABLE = ('this limit is stated in {} and the exposure against it is reported in {}: an '
                  'amount of one currency is not converted into another here, so the two are not '
                  'comparable and no usage is stated - a seat holding admin states the limit in '
                  'the currency the exposure is reported in')


class CreditLimit(Answer):
    """One credit limit line (`limit_usage`): the limit a legal entity is held to, against the
    peak exposure of every netting set drawn on it."""
    fields = [
        F('entity', 'Text', default=REQUIRED,
          description='The legal entity the limit is declared for, by the identifier the record '
                      'knows it by'),
        F('name', 'Text', default=REQUIRED,
          description="The entity's declared name, blank where the record holds no declaration of "
                      'the entity'),
        F('limit', 'Container', description='The limit as the record declares it', sub_fields=[
            F('amount', 'Float', default=REQUIRED,
              description="The most exposure the entity's netting sets may draw, a positive amount "
                          "in the limit's currency"),
            F('currency', 'Text', default=REQUIRED,
              description='The currency the limit is stated in')]),
        F('clients', 'Table', default=REQUIRED,
          description='The entity and every entity declared under it, whose netting sets all '
                      'draw on this limit'),
        F('sets', 'Integer', default=REQUIRED,
          description="How many of the netting sets drawing on the limit have a last run whose "
                      'peak is counted in the usage'),
        F('unrun', 'Integer', default=REQUIRED,
          description='How many of the netting sets drawing on the limit are left out of the '
                      'usage for want of a completed run'),
        F('usage', 'Float', default=REQUIRED,
          description="The sum of each drawing set's peak potential future exposure at the "
                      'highest percentile its last run reports, a negative peak counting as '
                      "nought, in the limit's currency, blank where no peak is counted or the "
                      'currencies differ'),
        F('headroom', 'Float', default=REQUIRED,
          description='The limit less the usage, negative where the limit is breached, blank '
                      'while any drawing set is unrun or the usage is not known'),
        F('breached', 'Text', default=REQUIRED, values=[True, False],
          description='True where the usage exceeds the limit, blank where the usage is not known'),
        F('not_comparable', 'Text', default=REQUIRED,
          description="Why no usage is stated where a set's exposure is reported in another "
                      "currency than the limit's, blank where the two are comparable"),
        F('usage_without', 'Float', convention=True,
          description="On a credit charge, the usage without the trade asked about, in the "
                      "limit's currency, blank where it is not known"),
        F('breached_without', 'Text', convention=True, values=[True, False],
          description='On a credit charge, whether the usage without the trade asked about '
                      'exceeds the limit, blank where it is not known')]


def credit_limits():
    """`[{entity, name, limit, clients}]` - each credit limit the record declares (`spine.limits`)
    by entity: the entity's name, the limit `{amount, currency}` and `clients`, the entity and
    every entity under it by the parent chain, whose netting sets all draw on it. Empty where none
    is declared and where no record is kept."""
    if not spine.configured():
        return []
    with spine.one_read(folds()):
        limits = spine.limits()
        declared = spine.declared_entities() if limits else {}
    return [{'entity': entity, 'name': (declared.get(entity) or {}).get('name'), 'limit': limit,
             'clients': sorted(clients_under(entity, declared))}
            for entity, limit in sorted(limits.items())]


def limits_against(terms):
    """`[(limit, draws)]` - each credit limit the netting set `terms` names (`xva_pair`) draws on,
    its counterparty's and that of every entity above it, with what every OTHER set draws on it
    as the XVA rows stand (`xva_view`): what a credit charge of that set is held against. Empty
    where none is declared for them."""
    view = polled(live_book(), 'xva', xva_view, xva_path(), *vocabulary_files())
    return [(limit, [draw for draw in draws_on(limit, view['sets'])
                     if draw[0] != terms['netting_set']])
            for limit in view['limits'] if terms['counterparty'] in limit['clients']]


def pfe_column(columns):
    """The `PFE_` column of the highest percentile among `columns`, None where there is none: the
    exposure a credit limit is held against."""
    found = [column for column in columns if column.startswith('PFE_')]
    return max(found, key=lambda column: float(column[4:])) if found else None


def draws_on(limit, entries):
    """`[(reference, peak, currency)]` - what each netting set of `entries` (`xva_entries`) the
    book carries against one of `limit`'s clients draws on it: the peak of its row's `pfe_column`
    in the currency its run reported in, the peak None where the row states either none: a set
    never run, a run that failed, a row filed before its currency was kept."""
    draws = []
    for entry in entries:
        if entry['deal_path'] is not None and entry['counterparty'] in limit['clients']:
            peaks = entry['peaks'] or {}
            column = pfe_column(peaks) if entry['currency'] else None
            draws.append((entry['reference'], None if column is None else peaks[column]['value'],
                          entry['currency']))
    return draws


def limit_usage(limit, draws):
    """One credit limit's entry, `{entity, name, limit, clients, usage, headroom, sets, unrun,
    breached, not_comparable}`, over `draws`, what each netting set draws on it (`draws_on`).

    `clients` is the entities the usage covers, the limit's own among them (`credit_limits`).
    `usage` is the sum of the peaks, each floored at nothing: exposure nets inside a netting set
    and adds across sets, so a set that owes the desk nothing takes none of another's away. `sets`
    counts the sets summed and `unrun` those with no peak, which are not guessed at: `headroom`,
    the limit less the usage, is stated only where there is none. Where every set is unrun nothing
    is measured and no usage or breach is stated; an entity with no set uses nothing. `breached` is
    usage above the limit. A peak in another currency than the limit's is not converted: the entry
    states no usage, and `not_comparable` says so naming both."""
    stated = limit['limit']
    peaks = [max(peak, 0.0) for _, peak, _ in draws if peak is not None]
    entry = dict(limit, sets=len(peaks), unrun=len(draws) - len(peaks), usage=None,
                 headroom=None, breached=None, not_comparable=None)
    other = sorted({currency for _, peak, currency in draws if peak is not None}
                   - {stated['currency']})
    if other:
        return dict(entry, not_comparable=NOT_COMPARABLE.format(
            stated['currency'], ', '.join(other)))
    if draws and not peaks:
        return entry
    usage = math.fsum(peaks)
    return dict(entry, usage=usage, breached=usage > stated['amount'],
                headroom=None if entry['unrun'] else stated['amount'] - usage)


class XvaRow(Answer):
    """One netting set's row of the XVA view (`projection_entry`): what the book says the set is
    now, beside what its last run said about it."""
    fields = [
        F('reference', 'Text', default=REQUIRED,
          description="The netting set's reference in the book"),
        F('deal_path', 'Text', default=REQUIRED,
          description='Where the set sits in the book file, as a path of positions such as 0/2, '
                      'blank on a row whose set has left the book'),
        F('counterparty', 'Text', default=REQUIRED,
          description="The legal entity the set's credit support terms name as its counterparty, "
                      'whose survival curve its credit charge is priced on, blank where they name '
                      'none'),
        F('collateralized', 'Text', default=REQUIRED, values=[True, False],
          description="True where the set's terms collateralise it, so a run nets its exposure "
                      'against the collateral it holds'),
        F('note', 'Text', default=REQUIRED,
          description='Why the row stands with no set in the book - the set has left it and the '
                      "row keeps its last run's numbers - blank on every other row"),
        F('held', 'Container',
          description="What the set's terms in the book file say the bank holds as collateral, "
                      'blank where they collateralise nothing or the set has left the book',
          sub_fields=[
              F('currency', 'Text', default=REQUIRED,
                description='The currency the terms keep the collateral balance in'),
              F('balance', 'Float', default=REQUIRED,
                description='The opening collateral balance the terms state, positive where the '
                            'bank holds collateral and negative where it has posted, in that '
                            'currency')]),
        F('lacks', 'Table', default=REQUIRED,
          description="The price factors the set's terms name that the book's market holds no "
                      "block for, blank where the set has left the book or the book's calculation "
                      'would not work them out'),
        F('balance_currency', 'Text', default=REQUIRED,
          description="The currency the set's terms keep its collateral balance in, blank where "
                      'the set is not collateralised'),
        F('cva', 'Float', default=REQUIRED,
          description="The credit valuation adjustment of the set's last run, the expected loss on "
                      "the counterparty's default as a positive cost to the bank, in the row's "
                      "currency as of the run's day, blank unless the set's last run completed"),
        F('fva', 'Float', default=REQUIRED,
          description="The funding valuation adjustment of the set's last run, funding cost less "
                      "funding benefit so that a positive number is a net cost to the bank, in the "
                      "row's currency, nought where the calculation states no funding curve"),
        F('peaks', 'Container', default=REQUIRED,
          description='The largest expected positive exposure (EE) and the largest potential '
                      'future exposure at each percentile the last run reports (PFE 95 at the '
                      "95th) over its dates, each with its value in the row's currency and the "
                      'day it first falls on, blank until the set has a completed run'),
        F('after_collateral', 'Float', default=REQUIRED,
          description="The expected positive exposure on the run's first day, the set's value to "
                      'the bank net of the collateral it holds and nought where the bank owes the '
                      "client, in the row's currency, blank where the set has no completed run"),
        F('currency', 'Text', default=REQUIRED,
          description="The report currency of the row's run, which every amount on the row is "
                      'stated in'),
        F('as_of', 'Text', default=REQUIRED,
          description="When the row's run was filed, on the service's clock, which is neither the "
                      'time of this read nor the day the run priced'),
        F('result_id', 'Text', default=REQUIRED,
          description="The identifier the row's run is filed under among the desk's results"),
        F('plan_hash', 'Text', default=REQUIRED,
          description='The hash of the job the run priced, which a replay builds again'),
        F('values_hash', 'Text', default=REQUIRED,
          description='The hash of the market values the run priced on'),
        F('seed', 'Integer', default=REQUIRED,
          description="The random seed the run's calculation states, blank where it states none"),
        F('quasi_seed', 'Integer', default=REQUIRED,
          description="The scramble seed of the run's quasi-random draw"),
        F('error', 'Text', default=REQUIRED,
          description="The engine's own words for why the last run failed, blank unless it failed"),
        F('missing', 'Container',
          description='The price factor the last run failed for want of, and who supplies it, '
                      'blank where it failed for another reason or did not fail',
          sub_fields=[
              F('factor', 'Text', default=REQUIRED,
                description='The price factor the run could not find in the market'),
              F('status', 'Text', default=REQUIRED, values=['missing'],
                description="The factor's state in the market, which is missing"),
              F('supply', 'Container',
                description="The entry of the desk's ticker vocabulary that would supply the "
                            'factor, blank where none would',
                sub_fields=[
                    F('block', 'Text', default=REQUIRED, values=['rates', 'fx_spot', 'fx_vol'],
                      description='The part of the vocabulary the entry sits in: rates for a '
                                  'curve, FX spot for an exchange rate, FX vol for a volatility '
                                  'surface'),
                    F('key', 'Text', default=REQUIRED,
                      description="The entry's name, a curve's or a currency pair's"),
                    F('securities', 'Integer', default=REQUIRED,
                      description='How many securities the entry names'),
                    F('verified', 'Integer', default=REQUIRED,
                      description='How many of those securities the security map holds as '
                                  'verified against a terminal'),
                    F('conventions', 'Text', convention=True, values=[True, False],
                      description="Whether a curve's entry declares the curve's conventions, "
                                  'stated on a rates entry alone')]),
              F('note', 'Text', default=REQUIRED,
                description='Who supplies the factor, in a sentence')]),
        F('status', 'Text', default=REQUIRED, values=['done', 'failed', 'never run'],
          description="Where the set's last run stands: done, its numbers stand; failed, the "
                      "engine's words say why; never run, no run of the set has been filed"),
        F('moved', 'Text', default=REQUIRED,
          description="Why the row's numbers are not the book as it stands - run on another day, "
                      'or the book has moved since - blank where the run priced the book as it '
                      'stands or never ran'),
        F('recalc', 'Container',
          description='A recalculation of the set still queued or running, blank where none is',
          sub_fields=[
              F('result_id', 'Text', default=REQUIRED,
                description='The identifier the recalculation will be filed under'),
              F('status', 'Text', default=REQUIRED, values=['queued', 'running'],
                description='queued, waiting its turn; running, being priced')]),
        F('overdue', 'Container',
          description="What the set's client owes the bank past its due date on the book's day, "
                      'shown beside the exposure and the limit usage and added to neither, blank '
                      "until the book's diary has been built",
          sub_fields=[
              F('amounts', 'Container', default=REQUIRED,
                description='The money overdue in each currency, the sum the client still owes '
                            'in it, empty where nothing is'),
              F('days', 'Integer', default=REQUIRED,
                description='How many days past its due date the oldest of that money is, blank '
                            'where nothing is overdue')])]


class Funding(Answer):
    """The funding curves a credit run asked now would price its funding adjustment at."""
    fields = [
        F('cost', 'Text', default=REQUIRED,
          description="The curve the next credit run funds its cost at, as the desk's official "
                      'calculation states it now, blank where it states none'),
        F('benefit', 'Text', default=REQUIRED,
          description="The curve the next credit run funds its benefit at, as the desk's official "
                      'calculation states it now, blank where it states none'),
        F('refused', 'Table', convention=True,
          description="Why the record will not read the desk's official calculation, in its "
                      'words, where it refuses it')]


class XvaView(Answer):
    """`GET /book/xva`: the last run of each netting set, the funding the next run prices at and
    the credit limits the sets draw on."""
    fields = [
        F('as_of', 'Text', default=REQUIRED,
          description="When this read was answered, on the service's clock, each row saying when "
                      'its own run was filed'),
        F('sets', 'Table', description='One row per netting set, in book order, then each set '
                                       'that has left the book', sub_fields=XvaRow.fields),
        F('funding', 'Container', description='The funding curves a recalculation asked now would '
                                              'price at', sub_fields=Funding.fields),
        F('limits', 'Table', description='One line per credit limit the record declares, none '
                                          'where it declares none or keeps no record',
          sub_fields=CreditLimit.fields),
        F('lacks_refused', 'Table', default=REQUIRED,
          description="Why the book's calculation would not work out which price factors each "
                      "set's terms lack, in its words, blank where it did")]


#: What a credit charge says of one of its numbers: the set's number with the trade, without it
#: and the first less the second.
STEPPED = [
    F('with', 'Float', default=REQUIRED,
      description="The set's number with the trade, in the charge's currency"),
    F('without', 'Float', default=REQUIRED,
      description="The set's number without the trade, in the charge's currency"),
    F('increment', 'Float', default=REQUIRED,
      description='The number with the trade less the number without it, positive where the '
                  'trade adds to it')]

#: One run's exposure peak: its value and the day it first falls on.
PEAK = [F('value', 'Float', default=REQUIRED,
          description="The peak exposure, in the charge's currency"),
        F('day', 'Date', default=REQUIRED, description='The first day the peak falls on')]

#: An exposure peak of a credit charge, with and without the trade.
STEPPED_PEAK = [
    F('with', 'Container', sub_fields=PEAK, description='The peak with the trade'),
    F('without', 'Container', sub_fields=PEAK, description='The peak without the trade'),
    STEPPED[2]]


class Increment(Answer):
    """A credit charge, `stats.Increment` of a what-if asked for its XVA increment
    (`IncrementJob`): what a trade does to the netting set it goes into, both runs on one set of
    paths."""
    fields = [
        F('netting_set', 'Text', default=REQUIRED,
          description='The netting set the trade goes into'),
        F('counterparty', 'Text', default=REQUIRED,
          description="The legal entity the set's credit support terms name as its counterparty, "
                      'blank where they name none'),
        F('currency', 'Text', default=REQUIRED,
          description='The report currency of the what-if, which every amount of the charge is '
                      'stated in'),
        F('paths', 'Container', description='The simulation both runs drew on', sub_fields=[
            F('seed', 'Integer', default=REQUIRED, description='The random seed both runs drew'),
            F('dates', 'Integer', default=REQUIRED,
              description='How many simulation dates each run priced on'),
            F('factors', 'Table', default=REQUIRED,
              description='The price factors both runs simulated'),
            F('count', 'Integer', default=REQUIRED, description='How many paths each run priced')]),
        F('cva', 'Container', sub_fields=STEPPED,
          description="The set's credit valuation adjustment, a positive cost to the bank, with "
                      'the trade, without it and the increment'),
        F('fva', 'Container', sub_fields=STEPPED,
          description="The set's funding valuation adjustment, a positive net cost to the bank, "
                      'with the trade, without it and the increment'),
        F('EE', 'Container', sub_fields=STEPPED_PEAK,
          description="The set's largest expected positive exposure over the run's dates, with "
                      'the trade, without it and the increment between the two peaks'),
        F('PFE_95', 'Container', sub_fields=STEPPED_PEAK,
          description="The set's largest 95th percentile potential future exposure over the "
                      "run's dates, with the trade, without it and the increment between the two "
                      'peaks, with one such figure for each other percentile a calculation states'),
        F('limits', 'Table', sub_fields=CreditLimit.fields,
          description='Each credit limit the set draws on, its usage read with the trade, absent '
                      'where no limit covers the counterparty')]


def xva_entries(document, rows=None):
    """The projection's rows joined with `document`'s own set list (`projection_entry`): every set
    the book carries, in its order, then each row whose set has left it. Nothing is loaded. `rows`
    is the projection's `sets` where the caller has read it, the file read here where not."""
    rows = (read_projection().get('sets') or {}) if rows is None else rows
    entries, seen = [], set()
    for deal_path, node in netting_sets(document):
        deal = node['Instrument']['.Deal']
        reference = deal.get('Reference')
        counterparty, collateralized = set_terms(deal)
        seen.add(reference)
        entries.append(projection_entry(
            rows.get(reference), reference=reference, deal_path=deal_path,
            counterparty=counterparty, collateralized=collateralized,
            balance_currency=spine.package().projections.CSA.balance_currency(deal)))
    for reference in sorted(set(rows) - seen):
        entries.append(projection_entry(rows[reference], reference=reference, note=(
            'no NettingCollateralSet called {!r} is in the book any more - this row is the last '
            'run of a set that has since left it'.format(reference))))
    return entries


def terms_read(document, sets):
    """`([{held, lacks}], refused)` - what each netting set's terms among `sets` read in
    `document`'s market:
    what they say the bank holds (`stated_holding`), and the price factors they name that the
    market holds no block for, the counterparty's credit curve among them - the engine's walk of
    each set alone, nothing under it, over ONE load of the document holding them all
    (`Config.factor_universe`). Kept on the book (`Book.sets`) under the document's
    `market_stamp` and the terms, so a read whose market has not moved unpickles no market and
    loads nothing, and a file the book names is read only where its market moves. A `Calculation`
    its declarations refuse cannot be walked: each `lacks` is None and `refused` its refusals,
    None where the walk was asked."""
    key = content_hash({'market': market_stamp(document), 'sets': sets})
    kept = BOOK.sets.get(key)
    if kept is None:
        config = load(around(document, *(
            {'Instrument': {'.Deal': terms}} for terms in sets))).current_cfg
        refused = config.calculation_refusals() or None
        kept = BOOK.sets.put(key, ([
            {'held': stated_holding(terms),
             'lacks': None if refused else config.factor_universe(children=[node])['missing']}
            for terms, node in zip(sets, config.deals['Deals']['Children'])], refused))
    return kept


def stated_holding(terms):
    """`{currency, balance}` - what a netting set's own `terms` say the bank holds, as they state
    it: where they collateralise it, its `Opening_Balance`, at its declared convention where it
    states none, in its `Balance_Currency` (`CSA.balance_currency`); None where they do not."""
    csa = spine.package().projections.CSA
    if not csa.collateralised(terms):
        return None
    stated = declared_defaults(instruments.NettingCollateralSet, terms)
    return {'currency': csa.balance_currency(stated), 'balance': stated['Opening_Balance']}


class XvaProfile(Answer):
    """`GET /book/xva/{reference}/profile`: one netting set's exposure profile, off its row."""
    fields = [
        F('reference', 'Text', default=REQUIRED, description='The netting set the profile is of'),
        F('result_id', 'Text', default=REQUIRED, description='The run the profile comes from'),
        F('as_of', 'Text', default=REQUIRED,
          description="When that run's row was filed, on the service's clock"),
        F('profile', 'Container', description='The exposure on each date the run priced, in the '
                                              "report currency its XVA row names", sub_fields=[
            F('columns', 'Table', default=REQUIRED,
              description='The exposure columns: EE the expected positive exposure, ENE the '
                          'expected negative exposure, and PFE with a percentile, such as PFE 95, '
                          "the potential future exposure at that percentile of the set's value"),
            F('index', 'Table', default=REQUIRED,
              description="The profile's dates, the first being the day the run priced"),
            F('data', 'Table', default=REQUIRED,
              description='One row per date, one exposure per column')])]


@app.get('/book/xva/{reference}/profile', summary="One netting set's exposure profile, off its row")
def book_xva_profile(reference: str):
    """`{reference, result_id, as_of, profile}` - the exposure profile the netting set's last run
    filed on its row, `{columns, index, data}`, every day `YYYY-MM-DD`, under the run it came from.
    404 where the set has no run that completed, or its row was filed before rows kept a profile."""
    row = (read_projection().get('sets') or {}).get(reference) or {}
    if not row.get('profile'):
        raise HTTPException(404, 'no exposure profile is filed for {!r}: it has no run that '
                                 'completed, or its row was filed before rows kept one - recalc '
                                 'the set'.format(reference))
    return {'reference': reference, 'result_id': row['result_id'], 'as_of': row['as_of'],
            'profile': row['profile']}


#: What a tick cannot do without, in the one wording both market verbs refuse in.
NO_BOOTSTRAPPER = ('the book declares no Bootstrapper Configuration - nothing can turn quotes '
                   'into price factors')

#: Why a quote is not a values patch HERE, though the engine takes one: `patch_market` composes a
#: moved quote with an EXECUTE that re-derives its curve, which the live book has no consumer for.
#: `quotes` is the path that CAN bootstrap, and does unless `bootstrap: 'No'` defers the solve.
QUOTE_NOT_A_PATCH = ('{} is a Market Prices block - post it under `quotes`, which value-updates it '
                     'and bootstraps in the same atomic write. A values patch has no consumer on a '
                     'live book - the engine takes one because an EXECUTE that rides re-derives its '
                     'curve from it - so it would leave the written price factors stale against '
                     'their own quotes with nothing to re-solve them')

#: What a routine tick and a quote's live spot say where this workstation has never been
#: verified. Neither provisions - that is a person's act, minutes of terminal time - so each says
#: which seat's act it is, and the cadence keeps beating.
UNPROVISIONED = ('this desk has no security map, and {} never verifies its securities - a seat '
                 'holding mark does, by ticking the market from a Bloomberg terminal once')


def bootstrap_selection(market, outcome, patch, families=()):
    """The `Market Prices` blocks this edit's bootstrap covers, or None - every block.

    A WRITE RE-SOLVES WHAT IT MOVED: the blocks it installed or value-updated, every block of the
    `families` it covers whole, and, off the families' own declarations, every block that reads one
    of them. The whole market re-solves where the READ side moved instead - a patched factor a
    family prices on is a new input to every block of that family, and a bootstrap asked for with
    nothing moved at all is a dial change.
    """
    read = {kind for family in bootstrappers.FAMILIES for kind in family.reads}
    whole = {bootstrappers.family_class(family).market_factor_type for family in families}
    moved = outcome['installed'] + outcome['updated'] + [
        name for name in market['Market Prices'] if utils.check_rate_name(name)[0] in whole]
    if not moved or any(utils.check_rate_name(name)[0] in read for name in patch):
        return None
    return bootstrappers.bootstrap_dependents(market, moved)


def market_edit(document, quotes, patch, bootstrap=None, authored=(), reading=Context, retire=(),
                families=()):
    """The market tick as ONE edit closure over a wire document, for `Book.mutate`: quote blocks
    installed or value-updated, a values patch applied, the bootstrap run, `(write, outcome)` back.

    `/book/market` and `/book/bloomberg` differ only in where the quotes came from, so the whole
    install-and-refuse semantic lives here once rather than twice: a bootstrap that reports an
    ERROR writes NOTHING and hands its messages back, because a book must never carry a market its
    own bootstrap complained about. `bootstrap` is `'Yes'`/`'No'`, or None for the default - run it
    iff quotes arrived, or an entry was retired from a market that declares a bootstrapper.

    A RETIRED ENTRY IS THE FILE'S AGAIN: each path of `retire` names an entry the explicit block
    states, its section first and every key below it, and the entry is deleted, a section left
    stating nothing with it, so the market reads the file's entry where the file carries one and
    the bootstrap covers the whole market. The block's system date retired is stated back to the
    file's day first (`curve_edit`), the calculation's date with it and every curve block
    re-authored there.

    `patch` is the `Price Factors` half of `patch_market` here and nothing else: a quote IS a
    patchable value to the engine, but on the live book it moves through `quotes`, which
    bootstraps. See `QUOTE_NOT_A_PATCH`.

    THE WRITE-BACK IS WHAT MOVED: the explicit block gains the factors the patch states and the
    ones the bootstrap changed, and never a factor of the file's that stood still. A quote block
    the market carries is ticked as the book's own wherever it is held, unless the caller names it
    `authored` - re-authored here, so installed whatever the market carries under its name.

    THE BOOTSTRAP COVERS WHAT MOVED (`bootstrap_selection`) and names it under `bootstrapped`
    where it was narrowed, so a tick or a block of one curve costs that curve and its dependents
    rather than the whole market; `families` names those whose every block it covers too - a
    family whose entry the write added (`configure`), whose blocks nothing solved before.
    `reading` makes the contexts it loads on (`spine.reading`).
    """
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    dated = 'Base_Date' in market.get('System Parameters', {})
    for path in retire:
        del reduce(getitem, path[:-1], market)[path[-1]]
        if market.get(path[0]) == {}:
            del market[path[0]]
    outcome = {'installed': [], 'updated': []}
    if dated and 'Base_Date' not in market.get('System Parameters', {}):
        # the book carries its date twice and the date verb moves both: here to the file's day
        write, outcome = curve_edit(document, {}, book_base_date(document), stated=True,
                                    reading=reading)
        if not write:
            return write, outcome
    standing = market_of(document, reading())['Market Prices'] if quotes else {}
    for name in sorted(quotes):
        if name in standing and name not in authored:
            # the market's own block is what a tick moves the values of, the tick replacing it
            market.setdefault('Market Prices', {}).setdefault(name, standing[name])
        outcome[update_market_quote(document, name, quotes[name])].append(name)
    context = load(document, reading())
    params = context.current_cfg.params
    wants_bootstrap = (bootstrap if bootstrap is not None else (
        'Yes' if quotes or retire and params['Bootstrapper Configuration'] else 'No')) == 'Yes'
    quoted = sorted(set(patch) & set(params['Market Prices']))
    if quoted:
        raise ValueError(QUOTE_NOT_A_PATCH.format(', '.join(quoted)))
    if wants_bootstrap and not params['Bootstrapper Configuration']:
        raise ValueError(NO_BOOTSTRAPPER)
    if not (wants_bootstrap or patch):
        return (bool(outcome['installed'] or outcome['updated'] or retire),
                dict(outcome, written=True))

    standing = as_json(params['Price Factors'])
    context.patch_market(patch)
    only = bootstrap_selection(params, outcome, patch, families) \
        if wants_bootstrap and not retire else None
    if wants_bootstrap:
        # `Config.bootstrap` reports a family that could not run at ERROR and carries on
        with utils.CapturedErrors() as captured:
            try:
                context.bootstrap(only)
            except KeyError as error:
                return False, {'written': False, 'refused': [refusal(error)]}
        if captured.messages:
            return False, {'written': False, 'refused': captured.messages}
    written = as_json(params['Price Factors'])
    moved = set(patch).union(rewrote(standing, written))
    if moved:
        market.setdefault('Price Factors', {}).update(
            (name, block) for name, block in written.items() if name in moved)
    return True, dict(outcome, written=True, patched=sorted(patch),
                      new_factors=sorted(set(written) - set(standing)),
                      **({} if only is None else {'bootstrapped': sorted(only)}))


@app.post('/book/market', summary="Tick the book's market - quotes in, values patched, bootstrapped")
def book_market(request: dict):
    """`{quotes?: {name: block}, patch?: {factor: {field: value}}, retire?: [[section, key, ...]],
    bootstrap?: 'Yes'|'No'}`.

    The practical tick path: a quote source posts `Market Prices` blocks, and an update may move
    only each point's `Quoted_Market_Value`, its two-way sides and its `Timestamp` - structure is a
    re-authoring, refused by name. `patch` is the values delta as `patch_market` takes it, less the
    `Market Prices` half. The bootstrap (default: run iff quotes arrived) turns the quotes into the
    price factors the pricers read, all in one atomic write - a bootstrap that reports an error
    writes NOTHING and hands the messages back. It covers the blocks that moved, ticked or
    arriving authored, and every block that READS one of them, answered under `bootstrapped`; a
    patch naming a factor a family reads, or nothing moved at all re-solves the whole market.

    `retire` deletes entries the book's explicit block states, each named by its path from the
    section down, so the file's entry stands again, and re-bootstraps the whole market where it
    declares a bootstrapper; a path the block does not state refuses by name. The system date
    retired moves both the book's dates to the file's, as `POST /book/date` moves them.

    A `patch` naming a `Market Prices` block is refused with the remedy, the one place the book is
    stricter than the engine: see `QUOTE_NOT_A_PATCH`. `actor` is the seat writing it (`marking`).
    """
    marking(request, 'market_tick')
    live = live_book()

    def edit(document, etag):
        return market_edit(document, request.get('quotes', {}), request.get('patch', {}),
                           request.get('bootstrap'), retire=request.get('retire', ()))

    with refusals():
        return live.mutate(edit)


#: Every write of the market or its set-up, by the name its denial files, and what a seat holding
#: no `mark` is told is not written - a route's, the metronome's beat filing as the tick's.
MARKET_WRITES = {name: 'no {} is written'.format(name.replace('_', ' ')) for name in (
    'base_date', 'curve', 'market_configuration', 'market_setup', 'market_tick', 'paths',
    'security_map', 'spot_model', 'survival_curve', 'terminal_tick', 'ticker_vocabulary')}
#: What each write of `MARKET_WRITES` is called, in a few words, and does to the market, in one
#: sentence.
MARKET_MEANING = {
    'base_date': ("move the book's date", "Moves the book's calculation date, its curves rolled "
                  'and solved again'),
    'curve': ('set up a curve', 'Sets a curve up from its benchmark rows, solved and written to '
              'the book'),
    'market_configuration': ('set a bootstrap dial', "Sets one bootstrapping dial of the book's "
                             'market, which is then bootstrapped again'),
    'market_setup': ("build a trade's market", 'Builds the market a trade needs, its price factors '
                     'found, installed and solved'),
    'market_tick': ('tick the market', "Ticks the book's market: quotes in, values patched and "
                    'bootstrapped'),
    'paths': ('set the file paths', 'Replaces where this workstation reads the files a job names'),
    'security_map': ('verify the security map', 'Rewrites the security map, each ticker verified '
                     'against the terminal'),
    'spot_model': ('calibrate a spot model', "Calibrates a currency pair's spot model off its "
                   'built surface'),
    'survival_curve': ('state a credit curve', "Writes a counterparty's credit curve, solved from "
                       'its spreads'),
    'terminal_tick': ('tick from the terminal', "Fetches the desk's surfaces and curve rows from "
                      'the terminal and ticks the book with them'),
    'ticker_vocabulary': ('set a ticker entry', "Sets one entry of the desk's ticker vocabulary")}


def book_served():
    """The name of the book served, None where none is."""
    return None if BOOK is None else BOOK.named()[1]


def written(name):
    """`(verb, refused, anywhere, at)` - what a write of the market under `name` asks of a seat,
    as `spine.may` reads it: `mark` over the book served, over the firm where none is."""
    return spine.MARK, MARKET_WRITES[name], False, [book_served()]


def marking(request, attempted):
    """Let the seat `request` names write the market - market data and its set-up are the marking
    seat's (`written`) - or refuse in the record's own words, the denial of `attempted` landed.
    Every seat where no home is configured."""
    verb, refused, anywhere, (book,) = written(attempted)
    spine.entitled(verb, request.get('actor'), book, attempted, refused, anywhere)


#: The family a credit curve is solved by, and the quotes block it is solved from.
SURVIVAL = bootstrappers.SurvivalProb

#: The recovery a credit curve's quotes are priced at where none is stated, its declared default.
RECOVERY = declared_fields(SURVIVAL)['Recovery_Rate'].default

#: What the CVA desk states a credit curve's default swaps are struck in and discount on.
STRUCK = {'currency': 'struck in the currency', 'discount_rate': 'discounted on the curve'}


@app.post('/book/survival', summary="Write a counterparty's credit curve from its spreads, solved")
def book_survival(request: dict):
    """`{counterparty, spread, currency, discount_rate, recovery?, actor}` - the CVA desk's
    spreads for a counterparty written as its quotes block, `SurvivalProbPrices.<counterparty>`: a
    `Par_Spread` row per tenor in basis points - `spread` flat, one 1Y row, or rows `[{tenor,
    spread}]` - its default swaps struck in `currency` and discounting on `discount_rate`, at
    `recovery`, the family's declared default where unstated. The engine solves
    `SurvivalProb.<counterparty>`, the curve a netting set's CVA reads, from the block in the same
    atomic write (`market_edit`), the family's `Bootstrapper Configuration` entry added where the
    book has none (`bootstrapper_entry`); a block standing under the name is replaced whole, and a
    solve that fails writes nothing and refuses in the engine's words.

    Under a home the seat holds `mark` over the book (`marking`) and the counterparty is an entity
    the record declares. A counterparty that names nobody or no declared entity, a spread that is
    not a positive number, a recovery outside [0, 1), and a currency or a discount curve not stated
    each refuse in a sentence of their own, opening with the field it is about and what it stated,
    which is its `code`.
    """
    live, counterparty, recovery = live_book(), request.get('counterparty'), request.get(
        'recovery', RECOVERY)
    spread = request.get('spread')
    rows = spread if isinstance(spread, list) else [{'tenor': '1Y', 'spread': spread}]
    marking(request, 'survival_curve')
    if spine.configured():
        try:
            spine.declared_entities('counterparty', [counterparty])
        except spine.SpineRefused as refused:
            raise Refusal(422, str(refused), 'counterparty')
    if not (isinstance(counterparty, str) and counterparty):
        raise Refusal(422, 'counterparty {!r} names nobody: a survival curve is written for the '
                           'counterparty a netting set names'.format(counterparty), 'counterparty')
    # a JSON true is a Python int, so a number is asked of its type
    if not (rows and all(isinstance(row, dict) and isinstance(row.get('tenor'), str)
                         and type(row.get('spread')) in (int, float) and row['spread'] > 0.0
                         for row in rows)):
        raise Refusal(422, 'spread {!r} is no positive spread: a credit spread is basis points '
                           'over nothing, one flat or rows [{{tenor, spread}}] of them'.format(
                               spread), 'spread')
    if not (type(recovery) in (int, float) and 0.0 <= recovery < 1.0):
        raise Refusal(422, 'recovery {!r} is outside [0, 1): it is the share of a claim recovered '
                           'on default, {} by convention'.format(recovery, RECOVERY), 'recovery')
    for field, what in STRUCK.items():
        if not (isinstance(request.get(field), str) and request[field]):
            raise Refusal(422, '{} {!r} names nothing: the default swaps a credit curve is solved '
                               'from are {} the desk states'.format(field, request.get(field), what),
                          field)
    name = '{}.{}'.format(SURVIVAL.market_factor_type, counterparty)
    block = {'instrument': {
        'Currency': request['currency'], 'Discount_Rate': request['discount_rate'],
        'Recovery_Rate': recovery, 'Points': [
            {'Use': 'Yes', 'Descriptor': '{} {}'.format(counterparty, row['tenor']),
             'Tenor': row['tenor'], 'DealType': SURVIVAL.quote_instruments[0],
             'Quote_Type': 'Par_Spread', 'Quoted_Market_Value': row['spread'], 'Deal': {}}
            for row in rows]}}

    def edit(document, etag):
        added = configure(document, [SURVIVAL.__name__])
        explicit(document).get('Market Prices', {}).pop(name, None)
        return market_edit(document, {name: block}, {}, 'Yes', authored=(name,), families=added)

    with refusals():
        written = live.mutate(edit)
    if not written['written']:
        raise HTTPException(422, '; '.join(written['refused']))
    return dict(written, block=name, factor='{}.{}'.format(SURVIVAL.__name__, counterparty))


def bootstrapper_entry(document, entry, fields):
    """One `Bootstrapper Configuration` entry, the family named `entry`, with `fields` merged over
    the entry the document's market states, and written into its explicit block where that moves
    it. An entry stating no `Prices` is completed with the stem its family routes on - the one key
    `derivus_bootstrap` cannot route without - while one stating another family's keeps it and is
    refused for it. A dial is read against the family's own declaration first, so a number posted
    as text names the dial rather than the cast; constructing the family off the result is the rest
    of the validation, before a quote is read."""
    family = bootstrappers.family_class(entry)
    declared = {f.key: f for f in family.fields}
    for field, value in sorted(fields.items()):
        message = value_message(declared[field], value) if field in declared else None
        if message:
            raise ValueError('{}: {}'.format(entry, message))
    current = market_of(document)['Bootstrapper Configuration'].get(entry)
    merged = {PRICES_KEY: family.market_factor_type[:-len('Prices')],
              **(current if isinstance(current, dict) else {}), **fields}
    bootstrappers.construct_bootstrapper(entry, merged)
    if merged != current:
        explicit(document).setdefault('Bootstrapper Configuration', {})[entry] = merged
    return entry, merged


def configure(document, entries):
    """Each family of `entries` configured on `document` with no dial of its own
    (`bootstrapper_entry`), and those its market configured none of before: the families whose
    every block the write's bootstrap covers, nothing having solved them (`bootstrap_selection`)."""
    standing = market_of(document)['Bootstrapper Configuration']
    for entry in entries:
        bootstrapper_entry(document, entry, {})
    return [entry for entry in entries if entry not in standing]


def interpolation_method(factor_type, method):
    """One method held to the routed type's own menu. A type the engine routes nowhere and a method
    nothing implements are both refused by name, because neither raises anywhere downstream - the
    factor is silently built the default way instead."""
    menu = mapping[mapping['Configuration']['Price Factor Interpolation']['menu']]
    if factor_type not in menu:
        raise ValueError('Price Factor Interpolation: the engine routes no {} through it; it '
                         'routes {}'.format(factor_type, ', '.join(sorted(menu))))
    if method and method not in menu[factor_type]:
        raise ValueError('Price Factor Interpolation: {} is no interpolation for a {} - that type '
                         'offers {}'.format(method, factor_type, ', '.join(menu[factor_type])))


def interpolation_rules(document):
    """`{factor type: [[condition, method], ...]}`, the rules the document's market states."""
    return market_of(document)['Price Factor Interpolation']['.ModelParams'][
        mapping['Configuration']['Price Factor Interpolation']['rules']]


def interpolation_rule(document, factor_type, name, method):
    """Set or CLEAR one factor's own interpolation - a `modelfilters` rule on the dotted factor
    name, which `ModelParams.search` resolves ahead of the type's default. One rule per name; a
    blank method removes it, so the default applies again. The rules kept are the ones the
    document's market states for the type, and its explicit block states the type's whole list,
    which replaces a file's."""
    declared = mapping['Configuration']['Price Factor Interpolation']
    interpolation_method(factor_type, method)
    market = explicit(document)
    stated = (market.get('Price Factor Interpolation') or {}).get('.ModelParams') or {}
    standing = interpolation_rules(document).get(factor_type, [])
    rules = [rule for rule in standing if list(rule[0]) != [declared['key'], name]]
    if method:
        rules.append([[declared['key'], name], method])
    if not (rules or stated or standing):
        return                    # a book stating no section is left stating none
    # both halves, because the decoder reads each by direct subscript
    params = market.setdefault('Price Factor Interpolation', {}).setdefault(
        '.ModelParams', {'modeldefaults': {}, 'modelfilters': {}})
    if rules:
        params.setdefault(declared['rules'], {})[factor_type] = rules
    else:
        params.setdefault(declared['rules'], {}).pop(factor_type, None)
        # a file's rules stand under a block stating none, so a list emptied over them is stated
        if interpolation_rules(document).get(factor_type):
            params[declared['rules']][factor_type] = []


def interpolation_entry(document, entry, fields):
    """One routed factor TYPE's interpolation, `entry` naming the type: `method` is what every
    factor of it is built with, and with an `id` it is that one factor's own rule instead, cleared
    by a blank method. The answer is what the section now states for the type."""
    declared = mapping['Configuration']['Price Factor Interpolation']
    method, named = fields.get('method') or '', fields.get(declared['key']) or ''
    if named:
        interpolation_rule(document, entry, named, method)
    elif method:
        interpolation_method(entry, method)
        params = explicit(document).setdefault('Price Factor Interpolation', {}).setdefault(
            '.ModelParams', {'modeldefaults': {}, 'modelfilters': {}})
        params[declared['entry']] = dict(params.get(declared['entry']) or {}, **{entry: method})
    else:
        raise ValueError('Price Factor Interpolation: {} states no method to build its factors '
                         'with, and no {} naming the one factor a rule would be for'.format(
                             entry, declared['key']))
    params = market_of(document)['Price Factor Interpolation']['.ModelParams']
    return entry, {'method': (params.get(declared['entry']) or {}).get(entry, ''),
                   'rules': {rule[0][1]: rule[1] for rule
                             in (params.get(declared['rules']) or {}).get(entry, [])
                             if rule[0][0] == declared['key']}}


#: What `/book/configure` writes, per market-data section: the amendment that merges `fields` into
#: one entry and validates it by building what READS it. `/schema`'s `Configuration` store declares
#: the same two sections, so a client renders what this takes.
CONFIGURED_SECTIONS = {'Bootstrapper Configuration': bootstrapper_entry,
                       'Price Factor Interpolation': interpolation_entry}


def rewrote(before, after):
    """The price factors `after` states otherwise than `before`, both `{name: wire block}` - what
    a write moved, and what a verb that re-solves the market answers with, where `market_edit`'s
    `new_factors` names only the ones that were not there at all."""
    return sorted(name for name, block in after.items() if before.get(name) != block)


def configure_edit(document, section, entry, fields):
    """One configuration entry amended as an edit closure for `Book.mutate`, then the whole market
    re-bootstrapped through `market_edit` - so a bootstrap error writes NOTHING and comes back as
    the refusal, exactly as a tick's does, and the answer names what the run rewrote. A family
    entry that wrote no price factor - one the book carries no quotes for, which a roll passes
    over - refuses in the bootstrap's own words."""
    amend = CONFIGURED_SECTIONS.get(section)
    if amend is None:
        raise ValueError('{} is no configuration section - this book configures {}'.format(
            section, ' and '.join(sorted(CONFIGURED_SECTIONS))))
    market = explicit(document)
    key, dials = amend(document, entry, fields)
    before = dict(market.get('Price Factors', {}))
    write, refusal = market_edit(document, {}, {}, bootstrap='Yes')
    if not write:
        return write, refusal
    written = amend is bootstrapper_entry and key
    if written and not any(name.startswith(written + '.')
                           for name in market_of(document)['Price Factors']):
        return False, {'written': False, 'refused': [
            'Bootstrapper {0} wrote no {1}.* price factor - check the Market Prices section'.format(
                key, written)]}
    return True, {'written': True, 'section': section, 'entry': key, 'dials': dials,
                  'rewrote': rewrote(before, market.get('Price Factors', {}))}


@app.post('/book/configure', summary='Set one bootstrapping dial - validated, then re-bootstrapped')
def book_configure(request: dict):
    """`{section, entry, fields}` - `fields` MERGED into one entry of `Bootstrapper Configuration`
    (keyed by the family, the price factor it writes) or of `Price Factor Interpolation`, whose
    entry is a routed factor TYPE and whose fields are `{method}` for what every factor of it is
    built with and `{id, method}` for one factor's own rule, a blank method clearing it. A curve's
    rule is ordinarily set by `POST /book/curve`.

    A book states every bootstrapping hyperparameter ONCE, in that entry, and every quote block of
    the family is read over it. The change is validated by building what reads it - a malformed
    dial refuses by name before a quote is read - and the whole market is then re-bootstrapped in
    the same atomic write, so a bootstrap that complains writes NOTHING and hands its messages back
    as `refused`. `/schema`'s `Configuration` store declares what each entry may carry. `actor` is
    the seat writing it (`marking`).
    """
    marking(request, 'market_configuration')
    live = live_book()

    def edit(document, etag):
        return configure_edit(document, request['section'], request['entry'],
                              request.get('fields', {}))

    with refusals():
        return live.mutate(edit)


#: What a curve request states about the CURVE, and the seat writing it. Everything else it carries
#: is a convention, which the seed's entry completes and `curve_conventions` refuses by name where
#: nothing reads it.
CURVE_FIELDS = ('curve', 'currency', 'discount_rate', 'rows', 'interpolation', 'actor')

#: The quote blocks a curve verb and the tick both read, and the `Bootstrapper Configuration` entry
#: that solves one - the family's own declarations, so neither can drift from what it writes.
CURVE_FAMILY = bootstrappers.InterestRate.market_factor_type
CURVE_BOOTSTRAPPER = bootstrappers.InterestRate.__name__

#: The entry that turns a quoted smile into a surface, read off the same declaration, so a set-up
#: installing one configures what solves it without spelling a family name.
VOL_BOOTSTRAPPER = bootstrappers.FXVol.__name__


def curve_interpolation(market, curve):
    """`(method, source)` for one curve - the scheme it IS built under, resolved the way
    `construct_factor` resolves it: the section's rule where one names the curve, else the routed
    type's default, as the engine resolves either (`riskfactors.interpolation_scheme`). `source` is
    `curve` or `default`."""
    declared = mapping['Configuration']['Price Factor Interpolation']
    half = market.get('Price Factor Interpolation', {}).get('.ModelParams', {})
    params = ModelParams((half.get(declared['entry']) or {}, half.get(declared['rules']) or {}))
    factor = utils.Factor(CURVE_BOOTSTRAPPER, tuple(curve.split('.')))
    method = params.search(
        factor, market.get('Price Factors', {}).get(utils.check_tuple_name(factor), {}), True)
    ruled = any(condition == (declared['key'], curve)
                for condition, _ in params.modelfilters.get(CURVE_BOOTSTRAPPER, ()))
    return riskfactors.interpolation_scheme(method), 'curve' if ruled else 'default'


def wire_stamp(stated):
    """The string inside a wire `{'.Timestamp': ...}`, or the value as it stands - the ISO stamp a
    client reads, never the wire dict."""
    return str((stated.get('.Timestamp') if isinstance(stated, dict) else stated) or '')


def read_stamp(stated):
    """A date as a `datetime.date` - an ISO day, or the wire `{'.Timestamp': ...}` the book itself
    carries, so what a client read off the book is what it can hand back."""
    try:
        return datetime.date.fromisoformat(wire_stamp(stated)[:10])
    except (TypeError, ValueError):
        raise ValueError('{!r} is no date - a date is YYYY-MM-DD'.format(stated))


def market_day(market):
    """The ISO day `market` states as its `System Parameters.Base_Date`, None where it states
    none: a market stating no date has none, and a view shows it so."""
    stated = market['System Parameters'].get('Base_Date')
    return read_stamp(stated).isoformat() if stated else None


def book_base_date(document, market=None):
    """The book's own base date as a `datetime.date` - what a curve's benchmarks are rolled off. A
    block authored on it moves its values alone; one authored before it re-rolls. Read off
    `market` where the caller holds the document's, and refused by name where it states none."""
    day = market_day(market or market_of(document))
    if day is None:
        raise ValueError("the book's market states no Base_Date, the day its curves are authored "
                         'and rolled on: state System Parameters.Base_Date in its market data file '
                         "or in MergeMarketData.ExplicitMarketData, or set the book's date")
    return datetime.date.fromisoformat(day)


def stamp_base_date(document, base_date):
    """The book's two base dates, set together: `System Parameters.Base_Date`, what a curve's
    benchmarks roll off, and `Calculation.Base_Date`, what the pricers run on."""
    stamp = {'.Timestamp': base_date.isoformat()}
    explicit(document).setdefault('System Parameters', {})['Base_Date'] = stamp
    document['Calc']['Calculation']['Base_Date'] = stamp


def snap_date(rows, as_of):
    """The day a probed set of rows is authored on: the LATEST print among the rows the terminal
    priced (`ir_curve.asked`, the screen having held out the rest) where that is later than the
    book's own date, and the book's otherwise.

    A curve is dated the day its quotes were snapped. A snap never rolls a book BACKWARDS - an old
    print is evidence about a quote, not a valuation date - and a row held out or stated by hand
    keeps the stamp it had and dates nothing, so a block of them is authored on the book's date.
    """
    from derivus_bloomberg import ir_curve

    return max([as_of] + [day for day in (ir_curve.read_date(row.last_update) for row in rows
                                          if ir_curve.asked(row)) if day is not None])


def curve_holidays(document, calendar, reading=Context):
    """The dates a block's `Calendar` names, off the book's own calendar file, taken from the live
    book's parses - the holiday set the emitter rolls against, read on a context `reading` makes
    (`spine.reading`). No file, or a location it does not carry, is the weekday rule."""
    path = document['Calc'].get('CalendDataFile')
    if not (calendar and path and os.path.isfile(path)):
        return ()
    holidays = reading().cached(path, Config().parse_calendar_file, BOOK and BOOK.parses)
    return {datetime.date.fromisoformat(day)
            for day in holidays.get(calendar, {}).get('holidays', ())}


def live_rows(rows, as_of, conventions):
    """Every unquoted row priced off THIS workstation's terminal. A row the request quoted is left
    alone - a number a desk states is an authoring act and no print overrules it - and a terminal
    that is not there refuses BY NAME rather than authoring a block with holes in it."""
    from derivus_bloomberg.errors import BloombergFXError, InvalidQuote
    from derivus_bloomberg.ir_curve import price_rows
    from derivus_bloomberg.session import BloombergSession

    blank = [row for row in rows if row.use == 'Yes' and row.value is None and row.security]
    if not blank:
        return rows
    try:
        with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
            priced = {row.label: row for row in price_rows(session, blank, as_of, conventions)}
    except BloombergFXError as error:
        raise InvalidQuote(
            'no quote was stated for {} and no terminal priced them here - state a `quote` on '
            'every row, or set the curve up on the workstation whose terminal prices the '
            'securities they name'.format(', '.join(row.label for row in blank))) from error
    return tuple(priced.get(row.label, row) for row in rows)


def authored_curve(document, request):
    """`(Market Prices name, block, date)` for the curve a request DECLARES - the seed completing
    the conventions it leaves out, the book's own calendar rolling the dates, and the terminal
    asked for any row it did not quote.

    THE SNAP SETS THE DATE: a row the terminal priced carries the print's own clock, so the block
    is authored on the latest of them where that is later than the book's date, and the caller
    rolls the book onto it. A block of rows a desk stated by hand is authored on the book's date.

    `derivus_bloomberg` is imported HERE for the reason `BloombergJob` imports it inside `run_job`,
    and its refusals are re-raised as the `ValueError` every /book verb answers 422 on.
    """
    from derivus_bloomberg import ir_curve
    from derivus_bloomberg.errors import BloombergFXError

    curve, as_of = request['curve'], book_base_date(document)
    try:
        conventions = ir_curve.curve_conventions(
            desk_seed(), curve,
            {name: value for name, value in request.items() if name not in CURVE_FIELDS})
        rows = live_rows(tuple(ir_curve.RatePrint(
            label=row['tenor'], kind='', security=row.get('security', ''),
            value=row.get('quote'), use=row.get('use', 'Yes')) for row in request['rows']),
            as_of, conventions)
        as_of = snap_date(rows, as_of)
        name, block = ir_curve.author_block(
            {'curve': curve, 'currency': request['currency'], 'conventions': conventions,
             'rows': rows, 'discount_rate': request.get('discount_rate')},
            as_of, curve_holidays(document, conventions.calendar))
        return name, block, as_of
    except BloombergFXError as error:
        raise ValueError(str(error))


def curve_edit(document, curves, base_date, quotes={}, patch={}, held=(), stated=False,
               reading=Context, families=()):
    """Curve blocks installed as ONE edit closure for `Book.mutate`, then what moved bootstrapped
    through `market_edit` where the book declares a `Bootstrapper Configuration`, with every block
    of the `families` whose entry the caller added, and of every other configured family where the
    book's date moves or is `stated` - a book declaring none moves its dates and blocks and solves
    nothing.

    A block whose PLAN moved - a rolled date, a row held out - is dropped and re-installed, a
    structural change never being a value tick; one whose plan stands moves its values alone, so
    the written factors keep their identity through a tick. `quotes` is whatever else rides the
    same atomic write, which is what makes a tick's surfaces and its curves one write and one
    bootstrap, and `patch` the values half riding it - the book's own spots, on a tick.

    `base_date` is the day the blocks handed in were authored on, stamped onto the book before they
    land, so the curves and the calculation are dated together or not at all: where it moves the
    book, or is `stated` by a desk, every other block is re-authored on it from its own rows and
    conventions (`curve_quotes`), one it cannot read named under `held_out` beside `held`, what the
    caller held out itself. A SNAP NEVER ROLLS A BOOK BACK: a date behind the book's refuses by
    name, a book rolling while the terminal priced the rows being the one window where it could,
    and only a `stated` date goes anywhere. `reading` makes the contexts it loads on
    (`spine.reading`).
    """
    from derivus_bloomberg.ir_curve import reauthor

    if not stated:
        standing = book_base_date(document)
        if base_date < standing:
            raise ValueError(
                'the book rolled to {} while the terminal priced these rows, which are authored as '
                'of {} - a curve is never dated behind its own book and a snap never rolls one '
                'back, so post it again'.format(standing.isoformat(), base_date.isoformat()))
    dated = stated or base_date != standing
    rolled, rolled_held = curve_quotes(None, document, base_date, reading)[:2] if dated else (
        {}, [])
    curves, held = dict(rolled, **curves), list(dict.fromkeys([*held, *rolled_held]))
    stamp_base_date(document, base_date)
    market, loaded = explicit(document), market_of(document, reading())
    prices = market.setdefault('Market Prices', {})
    reauthored = [name for name in sorted(curves) if name in loaded['Market Prices']
                  and quote_plan(loaded['Market Prices'][name]) != quote_plan(curves[name])]
    for name in reauthored:
        reauthor(prices, name, curves[name])
    before = dict(market.get('Price Factors', {}))
    # a credit or an inflation solve, or an option fit, reads the date, which no family declares;
    # the curves are re-authored here, a block that cannot be left standing as it is
    configured = loaded['Bootstrapper Configuration']
    outcome = market_edit(document, dict(quotes, **curves), patch, 'Yes' if configured else 'No',
                          reading=reading, families=[
                              family for family in configured if family != CURVE_BOOTSTRAPPER]
                          if dated else families)[1]
    write = outcome['written']
    return write, (dict(outcome, base_date=base_date.isoformat(), reauthored=reauthored,
                        rewrote=rewrote(before, market.get('Price Factors', {})), held_out=held)
                   if write else outcome)


def curve_names(prices):
    """`(block, curve)` for each `InterestRatePrices` block of a `Market Prices` section."""
    return [(name, name.split('.', 1)[1]) for name in sorted(prices)
            if name.startswith(CURVE_FAMILY + '.')]


def held_rows(name, rows):
    """The rows of `name` the screen did not believe, each named with its security and verdict."""
    return ['{} {} ({}): {}'.format(name, row.label, row.security, row.verdict) for row in rows
            if row.verdict]


def curve_quotes(source, document, base_date=None, reading=Context):
    """Every `InterestRatePrices` block the book carries, re-authored with its used rows re-priced
    off `source` - `(blocks, held out, date)`.

    THE BLOCK IS THE CURVE'S DEFINITION, so its own conventions are what a rolled date is re-rolled
    under and nothing is read off the seed (`desk_seed`) but the print scale. A row whose print
    the screen refuses keeps the number it had, is held out with `Use` No and is NAMED - one dead ticker is
    one knot fewer where a refused strip is no curve at all - and `POST /book/curve` is what puts
    it back. A block this emitter cannot read, an older book's among them, is named and left
    exactly as it stands rather than taking the tick down with it.

    THE SNAP SETS THE DATE: the rows are screened against the book's own day and the blocks
    authored on the latest print the terminal answered with where that is later than `base_date`,
    the book's day unless the rest of the trip snapped a later one, so every block of one write is
    dated alike. No source is the same walk with no terminal at all - the rows exactly as they
    stand, re-rolled onto `base_date`, a day a desk STATED. `reading` makes the contexts it loads
    on (`spine.reading`).
    """
    from derivus_bloomberg import ir_curve
    from derivus_bloomberg.errors import BloombergFXError

    read, quotes, held, seed = {}, {}, [], desk_seed()
    # a day a desk states re-rolls the rows as they stand, the book's own day unread
    dated = base_date if source is None and base_date else book_base_date(document)
    as_of = base_date or dated
    prices = market_of(document, reading())['Market Prices']
    for name, curve in curve_names(prices):
        try:
            instrument = prices[name]['instrument']
            conventions = ir_curve.block_conventions(instrument, seed, curve)
            rows = ir_curve.block_rows(quote_table(bootstrappers.InterestRate, instrument, name))
            if source is not None:
                rows = ir_curve.price_rows(source, rows, dated, conventions)
                held += held_rows(name, rows)
            read[name] = (curve, instrument, conventions, ir_curve.hold_out(rows))
        except (BloombergFXError, KeyError) as error:
            # a block authored before the conventions rode beside the quotes declares no
            # `Spot_Days` to re-roll under, and neither does one this emitter did not write
            held.append('{} left as it stands - {}'.format(name, error))
    if source is not None:
        as_of = snap_date([row for _, _, _, rows in read.values() for row in rows], as_of)
    for name, (curve, instrument, conventions, rows) in read.items():
        try:
            quotes[name] = ir_curve.author_block(
                {'curve': curve, 'currency': instrument['Currency'], 'conventions': conventions,
                 'rows': rows, 'discount_rate': instrument['Discount_Rate']},
                as_of, curve_holidays(document, conventions.calendar, reading))[1]
        except BloombergFXError as error:
            held.append('{} left as it stands - {}'.format(name, error))
    return quotes, held, as_of


@app.post('/book/curve', summary='Set a curve up from its benchmark rows - solved, then written')
def book_curve(request: dict):
    """`{curve, currency, rows: [{tenor, security?, quote?, use?}], discount_rate?,
    interpolation?}`, plus any convention the seed's entry for that curve does not already state -
    `calendar`, `spot_days`, `compounding`, both leg frequencies, the three day counts,
    `near_interpolation`, `near_tenor`.

    `interpolation` is THIS CURVE'S OWN SCHEME, stated as a rule in `Price Factor Interpolation`
    rather than on the block, in the same write and before the solve - so the curve is solved under
    what it will be read under. Blank removes the rule and the routed type's own default applies;
    a request that leaves it out leaves the rule as it stands, so re-stating a curve's rows never
    changes the scheme it was solved under. The near split stays a convention of the block.

    THE ROWS ARE THE BENCHMARKS and a tenor says what each one IS: `ON` and the curve's declared
    front are deposits, `1Mx4M` a FRA, `6M1M` a swap starting in six months, anything else a spot
    swap, all of them rolled against the book's own calendar file. A row carries its own `quote`,
    or a `security` this workstation's terminal prices it off; an unquoted row refuses by name,
    since a benchmark with no number identifies no knot.

    The block is AUTHORED and never ticked - dropped and re-installed, the `InterestRate`
    bootstrapper entry added where the book configures none - and it and what reads it are then
    re-bootstrapped in the same atomic write, so a bootstrap that complains writes NOTHING and
    answers 422 in its own words. The answer names the date it was authored on, the block, the
    knots it solved on, and the price factors the run rewrote.

    THE SNAP SETS THE DATE. Rows priced off the terminal carry the print's own clock, and where
    that is later than the book's own day the book rolls onto it - both its dates - and every other
    curve block is re-authored there too, in the same write. Rows a desk states by hand carry no
    print and are authored as of the day the book already stands at. A book that rolled PAST that
    day while the terminal was answering refuses by name rather than going back, and only
    `POST /book/date` moves it anywhere else. `actor` is the seat writing it (`marking`).
    """
    marking(request, 'curve')
    live = live_book()
    document, _ = live.read()
    with refusals():
        name, block, as_of = authored_curve(document, request)

        def edit(document, etag):
            # a book that has never carried a curve configures the family that solves one
            added = configure(document, [CURVE_BOOTSTRAPPER])
            # a request that says nothing about the scheme leaves the curve's rule as it stands
            if 'interpolation' in request:
                interpolation_rule(document, CURVE_BOOTSTRAPPER, request['curve'],
                                   request['interpolation'] or '')
            return curve_edit(document, {name: block}, as_of, families=added)

        written = live.mutate(edit)
    if not written['written']:
        raise HTTPException(422, '; '.join(written['refused']))
    return dict(written, block=name, knots=[row['Tenor'] for row in block['instrument']['Points']
                                            if row['Use'] == 'Yes'])


@app.get('/book/curve', summary="The book's curves as definitions, and the ones a desk can set up")
def book_curves(curve: str = None):
    """Every `InterestRatePrices` block the book carries, read back as the definition it is: the
    rows as `POST /book/curve` takes them, the conventions they were authored under, and the
    interpolation the solved factor carries - the `Price Factor Interpolation` rule naming this
    curve, else the routed type's default, else the engine's own fallback - with
    `interpolation_source` saying whether a rule named it (`curve`) or it took what every curve
    takes (`default`). `curve` narrows the answer to one.

    `base_date` is the day every block on the book is authored on, and each one's `snapped` is the
    latest print its own rows carry - equal to it where the curve was set up off a terminal, and
    earlier where the book has been dated past its quotes.

    With no curve named the answer also carries `seeded` - the curve entries this workstation's
    seed declares, the desk's own file completed by the packaged one, each with its conventions and
    the tenor/security rows it could be set up with. NONE of those is verified against a terminal;
    the map is what verifies, and a quote is what a row needs to reach a curve.
    """
    from derivus_bloomberg import ir_curve
    from derivus_bloomberg.errors import BloombergFXError

    document, etag = live_book().read()
    market = market_of(document)
    seed = desk_seed()
    answer = {'etag': etag, 'base_date': market_day(market), 'curves': curve_blocks(market, curve)}
    for name, entry in answer['curves'].items():
        try:
            entry['conventions'] = dict(ir_curve.block_conventions(
                market['Market Prices'][name]['instrument'], seed, entry['curve']).__dict__,
                interpolation=entry['interpolation'])
        except KeyError as missing:
            # a block authored before it carried its definition: its quotes read, it cannot re-roll
            entry['note'] = ('authored without {}, so it cannot re-roll - a seat holding mark '
                             'authors the curve again from its rows'.format(missing))
    if curve is not None:
        return answer
    answer['seeded'] = {}
    for name, spec in sorted(seed['rates'].items()):
        try:
            answer['seeded'][name] = {'currency': spec.get('currency', name),
                                      'conventions': spec.get('conventions', {}),
                                      'rows': ir_curve.seeded_rows(seed, name)}
        except BloombergFXError as error:
            answer['seeded'][name] = {'refused': str(error)}
    return answer


def curve_blocks(market, curve=None):
    """`{block: entry}` for each `InterestRatePrices` block of `market`, or the one called `curve`:
    what the block itself states - its curve, currencies, rows and latest print - and the
    interpolation its solved factor carries (`curve_interpolation`)."""
    blocks = {}
    for name, named in curve_names(market.get('Market Prices', {})):
        if curve not in (None, named):
            continue
        instrument = market['Market Prices'][name]['instrument']
        rows = quote_table(bootstrappers.InterestRate, instrument, name)
        method, source = curve_interpolation(market, named)
        blocks[name] = {
            'curve': named, 'currency': instrument['Currency'],
            'discount_rate': instrument['Discount_Rate'],
            'interpolation': method, 'interpolation_source': source,
            'snapped': max([wire_stamp(row['Timestamp']) for row in rows], default=''),
            'rows': [{'tenor': row['Tenor'], 'security': row['Security'],
                      'quote': row.get('Quoted_Market_Value'), 'use': row['Use']} for row in rows]}
    return blocks


#: The price factor types that ARE a vol surface, read off the engine's own declarations - so a new
#: asset class's surface reaches the desk read by being declared a `VolatilityGrid`.
VOL_SURFACES = tuple(name for name, declared in vars(riskfactors).items()
                     if isinstance(declared, type)
                     and issubclass(declared, riskfactors.VolatilityGrid))

#: The suffix a calibrated spot model's price factor wears (`LogVar2FJModelParameters.ZAR`) - the
#: one thing that says a factor is a FITTED model rather than quoted market data.
MODEL_SUFFIX = 'ModelParameters'

#: The metronome `DV_Service --tick` is beating on, or None where nothing ticks this book.
TICKER = None


def terminal_status():
    """Whether this workstation can reach a terminal at all, what cadence it is ticked on, and
    whether its vocabulary has been verified - all three WITHOUT opening a session: `present` is
    an import, `provisioned` a file on disk."""
    from derivus_bloomberg import discover, session
    from derivus_bloomberg.errors import BloombergUnavailable
    try:
        session.blpapi_module()
        present = True
    except BloombergUnavailable:
        present = False
    return {'present': present, 'ticking': TICKER.interval if TICKER else None,
            'provisioned': discover.provisioned() is not None}


@app.get('/book/status', summary='The desk in one read - book, market, models, terminal')
def book_status():
    """What this desk is set up with, composed from the readers beside it - the first call a client
    makes, and the one that says what every other verb has to work with.

    The book's `base_date` - its MARKET's day, `System Parameters.Base_Date`, what its curves roll
    off - its `base_currency`, and its calculation, whose `Base_Date` is the day the book is VALUED
    as of, the other wherever the book states the two apart, and which names the inner path count a
    simulated deal is priced on and, where the book states fewer than the declaration, says so with
    the remedy; how many deals it holds - a structure one with its legs, a netting set none, as
    `file_positions` reads the file's trades - and which netting sets; each interest-rate curve
    the market holds with the knots it solved on, the scheme it is built under, the latest print
    its rows carry and any benchmark held out, one no quote block solved by name with no knots;
    each vol surface with its own quote stamp; the spot models calibrated onto it; the
    last XVA per set, trimmed to the columns a desk reads staleness off.

    Under a configured home `spine` says which LSN the file was hydrated at and how far the record
    has moved since - in events, and in the fills and amendments among them - and `paper`, the LSN
    of the last entity or agreement declaration standing, which moves when the paper does, and
    `close`, the market designated for the P&L, whether a close stands on it and whether the book
    is marked on it for its base day. What
    the two disagree ABOUT is `/book/reconcile`, which folds the record and is asked for on purpose.

    A POLL WITH NOTHING MOVED IS A LOOKUP: the answer is kept on the book under its `poll_key`
    over the XVA file (`polled`), and `terminal` is read beside it on every poll.

    ORIENTATION, NOT NUMBERS: the mark is `/book/risk`, the projection `/book/xva`, the curve
    definitions `/book/curve`. Every field here answers what is set up and how old it is. A
    sandboxed desk reads `terminal.present` False and prices on the market it last snapped.
    """
    return dict(polled(live_book(), 'status', status_of, xva_path()), terminal=terminal_status())


def status_of(document, etag):
    """`GET /book/status`'s answer for `document` at `etag`, less its `terminal`: one parse and
    one market, every part read off them, the XVA file and the record."""
    market = market_of(document)
    factors = market.get('Price Factors', {})
    calculation = document['Calc']['Calculation']
    curves = {entry['curve']: entry for entry in curve_blocks(market).values()}
    for name in factors:
        family, _, curve = name.partition('.')
        if family == CURVE_BOOTSTRAPPER:
            # a curve no quote block solved is the market's all the same: by name, with no knots
            curves.setdefault(curve, {
                'curve': curve, 'currency': factors[name].get('Currency'), 'snapped': '',
                'interpolation': curve_interpolation(market, curve)[0], 'rows': []})
    return {
        'etag': etag,
        'base_date': market_day(market),
        'base_currency': market.get('System Parameters', {}).get('Base_Currency'),
        # the inner path count is the one number a quote and a mark share, so a book stating too
        # few for a simulated deal is NAMED here with the remedy rather than healed behind the desk
        'calculation': {'Object': calculation.get('Object'),
                        'Currency': structures.reporting_currency(document),
                        'Base_Date': spine.base_day(document),
                        'paths': calculation.get('MCMC_Simulations') or structures.declared_paths(),
                        'paths_note': structures.thin_paths(calculation)},
        'deals': sum(map(len, file_positions(document, ()).values())),
        'netting_sets': [node['Instrument']['.Deal'].get('Reference')
                         for _, node in netting_sets(document)],
        'curves': [{'curve': entry['curve'], 'currency': entry['currency'],
                    'snapped': entry['snapped'], 'interpolation': entry['interpolation'],
                    'knots': [row['tenor'] for row in entry['rows'] if row['use'] == 'Yes'],
                    'held_out': [row['tenor'] for row in entry['rows'] if row['use'] != 'Yes']}
                   for _, entry in sorted(curves.items())],
        'surfaces': [{'name': name, 'snapped': wire_stamp(factors[name].get('Quote_Timestamp'))}
                     for name in sorted(factors) if name.split('.')[0] in VOL_SURFACES],
        'models': [{'name': name, 'family': name.split('.')[0][:-len(MODEL_SUFFIX)]}
                   for name in sorted(factors) if name.split('.')[0].endswith(MODEL_SUFFIX)],
        'xva': [{key: row[key] for key in ('reference', 'status', 'as_of', 'cva', 'fva')}
                for row in xva_entries(document)],
        'spine': spine_block(document)}


def held_credit(market):
    """`{SurvivalProb.<id>: {recovery, currency, discount_rate, rows}}` - each credit curve as its
    quotes block in `market` states it, read as its family reads it over its entry
    (`Family.blocks`): the recovery, the default swaps' currency and discount curve, and
    `{tenor, quote, type}` for each row the solve uses (`used_quotes`), a quote nobody stated read
    as none."""
    entry = market.get('Bootstrapper Configuration', {}).get(SURVIVAL.__name__)
    return {
        utils.check_tuple_name(utils.Factor(SURVIVAL.__name__, utils.check_rate_name(name)[1:])): {
            'recovery': instrument['Recovery_Rate'], 'currency': instrument.get('Currency', ''),
            'discount_rate': instrument.get('Discount_Rate', ''),
            'rows': [{'tenor': row['Tenor'], 'quote': row.get('Quoted_Market_Value'),
                      'type': row['Quote_Type']} for row in SURVIVAL.used_quotes(instrument, name)]}
        for name, block in SURVIVAL.blocks(entry, market.get('Market Prices', {})).items()
        for instrument in [block['instrument']]}


@app.get('/book/market', summary='The market the book prices on - its file, its block over it')
def book_market_view(stamp: str = None):
    """The market data the live book PRICES on, in wire form: the sections of the market data file
    it names with its explicit block merged over them (`market_of`), `Correlations` aside - what
    every reader here answers a market question off, where `GET /book` serves the document - and
    under `credit` each credit curve as its quotes block states it (`held_credit`). `stamp` is the
    `market_stamp` of what it is read from; a client naming the current one is answered no market
    and no credit, and none is built."""
    document, etag = live_book().read()
    current = market_stamp(document)
    market = None if stamp == current else market_of(document, stamp=current)
    return JSONResponse({'etag': etag, 'stamp': current, 'market': market,
                         'credit': None if market is None else held_credit(market)})


@app.post('/book/date', summary="Set the book's calculation date - curves re-rolled, re-solved")
def book_date(request: dict):
    """`{base_date}` - an ISO day, or the wire `{'.Timestamp': ...}` the book answers with.

    THE BOOK CARRIES THE DATE TWICE and this moves both: `System Parameters.Base_Date`, what a
    curve's benchmarks roll off, and `Calculation.Base_Date`, what the pricers run on. Every
    `InterestRatePrices` block is re-authored on the new day from its own rows and conventions -
    the same benchmarks on new dates, the quotes exactly as they stand - and they and every block
    of every other configured family are re-bootstrapped in the same atomic write, the credit and
    inflation curves and the option fits reading the day whatever curve they discount on, so a
    bootstrap that
    complains writes NOTHING and answers 422 in its own words; a declared family with no quote
    block yet has nothing to fit and passes. A surface is quoted in years from the day and reads
    nothing else, so it solves as it did. A block authored before it carried its conventions has
    nothing to re-roll under: it is named in `held_out` and left standing, as the tick leaves it.

    THIS IS THE VERB THAT GOES ANYWHERE - back as readily as forward. The curve verb and the tick
    roll the date FORWARD onto the day their quotes were snapped and never off it. `actor` is the
    seat writing it (`marking`).
    """
    marking(request, 'base_date')
    live = live_book()
    with refusals():
        base_date = read_stamp(request['base_date'])
        written = live.mutate(lambda document, etag: curve_edit(
            document, {}, base_date, stated=True))
    if not written['written']:
        raise HTTPException(422, '; '.join(written['refused']))
    return written


def spot_routes(mapped, base, currencies):
    """`({PAIR: security}, the currencies with no route)` - the verified pair that prices each of
    `currencies` against `base`. A currency the map verified no pair for keeps the spot it had and
    is named; a cross is never triangulated through a third."""
    from derivus_bloomberg import security_map
    from derivus_bloomberg.errors import BloombergConfigurationError

    routes, unrouted = {}, []
    for currency in sorted(set(currencies) - {base}):
        try:
            pair, security = security_map.fx_spot_route(mapped, currency, base)
        except BloombergConfigurationError as error:
            unrouted.append(str(error))
        else:
            routes[pair] = security
    return routes, unrouted


def fetch_quotes(source, definitions, routes, base, note):
    """`(quote blocks, the spots as a values patch, refusals)` off ONE session: the surface each
    of `definitions` names, and the spot of every pair `routes` names in one request, crossed onto
    the engine's axis against `base`.

    EVERY QUOTE IS CHECKED FOR FRESHNESS BEFORE ANY IS FETCHED, so the refusals name every dead
    security rather than the first one found and nothing is fetched at all when one is there - a
    dead series keeps answering with a plausible number.
    """
    from derivus_bloomberg import fetch_fx_vol, security_map, to_market_prices_block

    late = {}
    for index, definition in enumerate(definitions, 1):
        note('checking {} {}/{}'.format(definition.pair, index, len(definitions)), index - 1,
             len(definitions))
        late.update(security_map.stale(source, sorted(
            {quote.security for quote in definition.securities.values()})))
    if routes:
        late.update(security_map.stale(source, sorted(routes.values())))
    if late:
        return {}, {}, ['{} is stale - {}'.format(name, why) for name, why in sorted(late.items())]
    quotes = {}
    for index, definition in enumerate(definitions, 1):
        note('fetching {} {}/{}'.format(definition.pair, index, len(definitions)), index - 1,
             len(definitions))
        snapshot = fetch_fx_vol(source, definition)
        quotes['FXVolPrices.' + snapshot.surface_name] = as_json(to_market_prices_block(snapshot))
    values = security_map.fetch_fx_spot(source, routes.values()) if routes else {}
    return quotes, {'FxRate.{}'.format(currency): {'Spot': spot} for currency, spot in
                    structures.crossed_spots(base, {pair: values[security] for pair, security
                                                    in routes.items()}).items()}, []


def refusal(error):
    """A refusal a model can act on: a bootstrap that raised a `KeyError` - a block it looked up,
    or a price factor it could not find (`utils.MissingFactor`) - NAMES what the market being
    written does not carry, where its repr names nothing."""
    return ('the bootstrap asked for {} and this market does not carry it'.format(
        error.factor if isinstance(error, utils.MissingFactor) else error.args[0])
            if isinstance(error, KeyError) else str(error))


#: What one trip to the terminal came back with: the quote blocks, the re-authored curve blocks,
#: the spots as a values patch, the rows and blocks it could not read, the currencies it could not
#: route, the day the prints were snapped, and the refusals of the late securities that stopped it.
Snapped = namedtuple('Snapped', 'quotes curves spots held unrouted as_of late')


def market_fetch(source, mapped, document, pairs, note, surface={}, as_of=None):
    """The market the book carries off ONE session: every named surface, every routed spot
    re-crossed (`fetch_quotes`) and every `InterestRatePrices` block re-valued off its own rows
    (`curve_quotes`) - as `Snapped`.

    A tick IS this; a set-up whose prints would roll the book's date takes it for the market the
    book already carries, so a book never holds two days of quotes under one date. `as_of` is the
    day the rest of that set-up's trip snapped, which the curve blocks are authored on at the
    earliest.
    """
    from derivus_bloomberg import security_map

    market = market_of(document)
    base = structures.base_currency(market)
    routes, unrouted = spot_routes(mapped, base, [name.split('.', 1)[1] for name in market.get(
        'Price Factors', {}) if name.startswith('FxRate.')])
    quotes, spots, late = fetch_quotes(source, [security_map.fx_vol_definition(
        mapped, pair, **surface) for pair in pairs], routes, base, note)
    if late:
        return Snapped({}, {}, {}, [], unrouted, None, late)
    note('valuing the curve rows', len(pairs), len(pairs))
    curves, held, as_of = curve_quotes(source, document, as_of)
    return Snapped(quotes, curves, spots, held, unrouted, as_of, [])


class Progressing:
    """A queued job minutes long, which says where it has got to on the result it runs under and
    answers what it did under `stats.<STATS>`: every key `BLANK` names, what the job adds over
    them, and the trip's wall time since `run_job` `started`."""

    STATS, BLANK = None, {}

    def note(self, note, done=0, total=0):
        EXECUTOR.progressed(self.result_id, note, done, total)

    def outcome(self, **fields):
        """The job's account of itself, as `run_job` answers it."""
        return None, {'Results': {}, 'Stats': {self.STATS: dict(
            self.BLANK, **fields, seconds=round(time.perf_counter() - self.started, 2))}}

    def submit(self, lane, act, actor, book):
        """This job queued in `lane` under the seat `actor` over `book`, filed under the hash of
        `act` and the submission clock - an ACT against the terminal rather than a function of the
        files, so two asks are two trips and never one coalesced result (`queued`)."""
        self.result_id = content_hash(dict(act, at=time.perf_counter()))
        return queued(Job(self.result_id, self, {}, lane, actor=actor, book=book))


class BloombergJob(Progressing):
    """A terminal round trip as ONE unit of queued work: the security map provisioned, every
    requested surface fetched and checked, every curve block the book carries re-valued off its own
    rows, the book's own spots re-crossed, and the lot installed and bootstrapped in one write.

    `derivus_bloomberg` is imported INSIDE `run_job`: blpapi lives only on a terminal workstation
    and the service must serve every other verb on a machine that has never heard of it.

    The outcome is a book WRITE rather than tables, so it rides the run's Stats under `Bloomberg`,
    as a solve's coordinates ride `Solved`, and progress rides the running result (`Progressing`).

    `routine` is the metronome's mode: the interactive verb PROVISIONS a workstation that has no
    security map and a cadence must not, so a routine job checks for the map before opening a
    session at all - which keeps that refusal reachable with no terminal.
    """

    #: What a poller reads off `stats.Bloomberg`, and the metronome logs a landed tick by: every
    #: answer carries these five keys, and a write adds the edit's own.
    STATS = 'Bloomberg'
    BLANK = {'written': False, 'refused': [], 'held_out': [], 'unrouted': [], 'spots': {}}

    def __init__(self, book, scope, routine=False):
        self.book, self.scope, self.routine = book, scope, routine

    def run_job(self):
        from derivus_bloomberg import discover
        from derivus_bloomberg.errors import BloombergFXError
        from derivus_bloomberg.session import BloombergSession

        self.started = time.perf_counter()
        surface = {key: self.scope[key] for key in ('expiries', 'pillars') if key in self.scope}
        document, _ = self.book.read()
        try:
            if self.routine and discover.provisioned() is None:
                return self.outcome(refused=[UNPROVISIONED.format('a routine tick')])
            self.note('provisioning the security map')
            with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
                def on_batch(done, total):
                    self.note('verifying securities', done, total)

                map_document, created = discover.provision(
                    session, datetime.date.today(), on_batch=on_batch)
                pairs = self.scope.get('pairs') or sorted(map_document['blocks']['fx_vol'])
                snapped = market_fetch(session, map_document, document, pairs, self.note, surface)
            if snapped.late:
                return self.outcome(unrouted=snapped.unrouted, refused=snapped.late)

            self.note('installing and bootstrapping', len(pairs), len(pairs))
            try:
                written = self.book.mutate(lambda document, etag: curve_edit(
                    document, snapped.curves, snapped.as_of, snapped.quotes, snapped.spots,
                    snapped.held))
            except (ValueError, KeyError) as error:
                # what `/book/market` turns into a 422, turned into the refusal a JOB lands as -
                # the metronome's failed-beat handling reads `refused` off these Stats, where
                # raising would reach it as an unhandled job error
                return self.outcome(refused=[refusal(error)])
            return self.outcome(
                provisioned=created, unrouted=snapped.unrouted,
                spots={name: fields['Spot'] for name, fields in snapped.spots.items()}, **written)
        except BloombergFXError as error:
            # a name the terminal would not answer for is a named REFUSAL, never a job error: the
            # metronome reads `refused` off these Stats and a model reads it as the thing to fix
            return self.outcome(refused=[str(error)])


def submit_bloomberg(scope, routine=False, actor=None):
    """The terminal round trip as a queued job - the ONE seam `/book/bloomberg` and the metronome
    both ride.

    Same job class, same single-worker queue, same result store, so a posted tick and a beat of the
    cadence are indistinguishable downstream. `routine` says "do not provision", and `actor` is the
    seat the queue admits the trip under: the one that asked, else the deployment's own
    (`spine.hub()`), which is the metronome's.
    """
    live = live_book()
    document, etag = live.read()
    if not market_of(document)['Bootstrapper Configuration']:
        raise HTTPException(422, NO_BOOTSTRAPPER)
    # the tick is TELEMETRY - a repaint superseded by the next one before anything could cite it -
    # and light, or the book stops ticking for a whole-book recalc and then drains a burst of stale beats
    return BloombergJob(live, scope, routine).submit(
        spine.TELEMETRY, {'book': etag, 'bloomberg': scope}, actor or spine.hub(),
        book_name(document))


@app.post('/book/bloomberg', summary="Fetch the desk's surfaces and curve rows and tick the book")
def book_bloomberg(request: dict):
    """`{pairs?: [PAIR], expiries?: [LABEL], pillars?: [DELTA], actor?}` - the whole tick,
    terminal to book, as one queued job.

    `DV_Service --tick SECONDS` submits this same job on a cadence, so on a ticking service this
    verb is what FORCES a refresh between beats - and what provisions the workstation, since the
    metronome deliberately will not.

    The scope defaults to the desk's own: every `fx_vol` pair the security map carries, at the
    expiries it verified and the delta pillars `security_map.fx_vol_definition` defaults to. The
    map is provisioned first, then every requested surface is checked for staleness and fetched,
    and what came back is installed and bootstrapped through the seam `/book/market` uses, in ONE
    atomic write. A quote whose last print is late refuses the whole tick BY NAME and writes
    nothing: a dead series keeps answering with a plausible number.

    THE CURVES AND THE SPOTS RIDE THE SAME TRIP. Every `InterestRatePrices` block the book carries
    has its used rows re-priced off the securities they name and moved as VALUES; a block whose
    base date has rolled is re-authored from its own rows and conventions first, and a row the
    screen refuses is held out by name in `held_out` rather than refusing the tick. Every
    `FxRate.<ccy>.Spot` whose currency routes to a verified `fx_spot` pair against the base is
    re-crossed onto the engine's axis in the same write and answered under `spots`; a currency the
    map verified no pair for keeps the spot it had and is named under `unrouted`.

    THE SNAP SETS THE DATE. Where the prints came back later than the day the book stands at, both
    its dates roll onto the latest of them and every curve block is re-authored there, in the same
    write - so a book ticked with today's quotes is dated today. A tick never rolls it back.

    Answers `{result_id, status}` like `/execute`, a terminal round trip being minutes of work:
    `/results/{result_id}` carries `progress` while it runs and the outcome under `stats.Bloomberg`.
    The id names the ACT rather than the numbers, so two ticks are two fetches. `actor` is the seat
    the queue admits it under, as for every job a request queues, and first the seat writing the
    market (`marking`).
    """
    marking(request, 'terminal_tick')
    return submit_bloomberg(
        {key: request[key] for key in ('pairs', 'expiries', 'pillars') if key in request},
        actor=spine.actor(request.get('actor')) if spine.configured() else None)


#: What a verification refuses on where this workstation cannot reach a terminal at all: the map is
#: EVIDENCE and only a terminal writes one, so a sandboxed desk reads its map and never verifies.
NO_TERMINAL = ('this workstation has no terminal (blpapi does not import) and only a terminal '
               'writes the security map, so nothing is verified - a seat holding mark verifies '
               'the securities on the workstation whose terminal answers for them')

#: A curve row quoted off a security no entry and no rejection carries - the join's third answer,
#: beside an entry's own evidence and a rejection's verdict.
UNMAPPED = {'verdict': 'unmapped'}


def desk_seed():
    """The ticker vocabulary this workstation reads: the packaged questionnaire with the desk's own
    file over it, block by block and curve by curve - a curve entry that declares only a spelling
    keeps the packaged conventions under it, the rule a curve's conventions are read by."""
    from derivus_bloomberg import security_map

    packaged = security_map.read_seed(security_map.packaged_seed())
    desk = security_map.read_seed()
    rates = dict(packaged.get('rates', {}))
    for curve, spec in desk.get('rates', {}).items():
        rates[curve] = dict(rates.get(curve, {}), **spec)
    seed = dict(packaged, **desk)
    seed['rates'] = rates
    return seed


def desk_map():
    """`(the verified map, its path)` - the path None where this home has never been verified,
    which reads as an EMPTY map rather than a refusal: the vocabulary is still readable, and the
    verify verb is what fills it."""
    from derivus_bloomberg import discover, security_map

    path = discover.provisioned()
    return ({'schema': security_map.SCHEMA, 'generated': None, 'blocks': {}, 'rejected': {}}
            if path is None else security_map.load(path)), path


def vocabulary_files():
    """The paths of the desk's own vocabulary, its seed and its security map (`desk_seed`,
    `desk_map`), as a read keyed on them stamps them (`settled`)."""
    return [os.path.join(dv_home(), name) for name in ('seed.json', 'security_map.json')]


def curve_securities(document, mapped):
    """Every `InterestRatePrices` row the book carries with the map's evidence for the security it
    is quoted off - the IPV join, so which print a knot was solved from and whether a terminal ever
    answered for it read off one list."""
    from derivus_bloomberg.security_map import entries

    evidence = {entry['security']: {key: entry.get(key)
                                    for key in ('name', 'last_update', 'verified')}
                for _, entry in entries(mapped)}
    evidence.update(mapped.get('rejected', {}))
    prices = market_of(document)['Market Prices']
    return [{'curve': curve, 'tenor': row['Tenor'], 'security': row['Security'],
             'quote': row.get('Quoted_Market_Value'), 'timestamp': wire_stamp(row['Timestamp']),
             'use': row['Use'], 'evidence': evidence.get(row['Security'], UNMAPPED)}
            for name, curve in curve_names(prices)
            for row in quote_table(bootstrappers.InterestRate, prices[name]['instrument'], name)]


@app.get('/book/securities', summary="The ticker vocabulary, its evidence, and every knot's print")
def book_securities(block: str = None):
    """The desk's vocabulary and what a terminal answered about it, in ONE read.

    `seed` is the CANDIDATES this desk could quote - the packaged questionnaire with the desk's own
    file over it, block by block - and `map` is what a terminal VERIFIED: `blocks` of entries each
    carrying the NAME it answered, its last print and when it was verified, and a `rejected` ledger
    keyed by ticker carrying why a candidate did not make it. `provisioned` says whether this home
    carries a map at all, and `home` is where both files live.

    `used` IS THE IPV JOIN: every `InterestRatePrices` row the book carries - the curve, the tenor,
    the security, the quote and the print's own timestamp - with that security's evidence beside
    it, the verdict that rejected it, or `unmapped` where the map has never heard of it. That is
    where the print a knot was solved from is read, without opening either file.

    `?block=` narrows the seed and the map's blocks to one of `fx_vol`, `fx_spot`, `rates` and
    `swaption`; the ledger is keyed by ticker rather than by block and is answered whole.
    """
    from derivus_bloomberg import security_map
    from derivus_bloomberg.errors import BloombergFXError

    document, etag = live_book().read()
    with refusals(BloombergFXError):
        seed, (mapped, path) = desk_seed(), desk_map()
    blocks = mapped['blocks']
    if block is not None:
        seed, blocks = {block: seed.get(block, {})}, {block: blocks.get(block, {})}
    return {'etag': etag, 'home': security_map.home(), 'provisioned': path is not None,
            'seed': seed, 'used': curve_securities(document, mapped),
            'map': {'generated': mapped.get('generated'), 'blocks': blocks,
                    'rejected': mapped.get('rejected', {})}}


def seed_entry(block, key, entry):
    """One vocabulary entry merged into the desk's own seed, validated by SPELLING what the merged
    file now names - `(the seed, the candidates that block spells)`. A malformed curve spec or pair
    list refuses HERE, before anything is written."""
    from derivus_bloomberg import discover, security_map

    packaged = security_map.read_seed(security_map.packaged_seed())
    if block not in packaged:
        raise ValueError('{!r} is no vocabulary block - a seed carries {}'.format(
            block, ', '.join(sorted(packaged))))
    seed = security_map.read_seed()
    section = dict(seed.get(block) or {})
    if entry is None:
        section.pop(key, None)
    else:
        section[key] = entry
    seed[block] = section
    try:
        return seed, sorted({candidate.security for candidate
                             in discover.candidates_from_seed(seed)
                             if candidate.path[0] == block})
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError('{}/{} spells no vocabulary a terminal can be asked about ({}: {}), so '
                         'nothing is written - state it in the shape the Securities screen reads '
                         'the block back in'.format(block, key, type(error).__name__, error))


def keep_seed():
    """The seed a write is about to replace, kept beside it as `seed.json.bak_<stamp>` - a desk
    that cut its vocabulary too far has the file it cut back. None where there was none."""
    from derivus_bloomberg import security_map

    path = os.path.join(security_map.home(), 'seed.json')
    if not os.path.isfile(path):
        return None
    backup = '{}.bak_{}'.format(path, time.strftime('%Y%m%d%H%M%S'))
    shutil.copyfile(path, backup)
    return backup


def write_desk_file(name, document):
    """One of the desk's own JSON documents at `name` under `DV_HOME` (`write_file`), its folder
    created on first use. Answers where it landed."""
    path = os.path.join(dv_home(), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return write_file(path, json.dumps(document, indent=1))


@app.post('/book/securities', summary="Set one entry of the desk's ticker vocabulary")
def book_securities_entry(request: dict):
    """`{block, key, entry}` - one entry of the desk's own seed, written atomically.

    `block` is one of `fx_vol`, `fx_spot`, `rates` and `swaption`; `key` is what that block is
    keyed by - the curve or the currency for `rates` and `swaption`, the field a desk edits
    (`pairs`, `expiries`, `pillars`, `leverage_prior`) for the two FX blocks - and `entry` is what
    stands under it, null removing it. The merged seed is validated by SPELLING every candidate it
    now names, so a malformed curve spec refuses by name with the file untouched, and the answer
    carries the tickers that block now spells.

    The desk's file is `DV_HOME/seed.json`, and a desk that has none starts from the packaged
    questionnaire, which is never written; the file this replaces is kept beside it as
    `seed.json.bak_<stamp>`. A SEED NAMES CANDIDATES AND NOTHING MORE - the map is what a terminal
    verified, and `POST /book/securities/verify` is the only thing that writes one. `actor` is the
    seat writing it (`marking`).
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'ticker_vocabulary')
    block, key = request.get('block'), request.get('key')
    if not block or not key:
        raise HTTPException(422, 'a vocabulary entry is named by its `block` and its `key`, so '
                                 'nothing is written - the Securities screen reads back the '
                                 'entries this desk carries')
    try:
        seed, candidates = seed_entry(block, key, request.get('entry'))
    except (BloombergFXError, ValueError) as error:
        raise HTTPException(422, str(error))
    backup = keep_seed()
    return {'written': True, 'block': block, 'key': key, 'candidates': candidates,
            'backup': backup, 'seed': write_desk_file('seed.json', seed)}


def scoped_map(mapped, block, key, securities):
    """The map entries one verification covers, as the document `recheck` walks: an entry's path is
    `(block, key, ...)` in every family, so a block, one curve or pair inside it, and a list of
    tickers are one predicate. Each is keyed by its own path, which is what a drift is named by."""
    from derivus_bloomberg.security_map import entries

    return {'blocks': {'/'.join(path): entry for path, entry in entries(mapped)
                       if (block is None or path[0] == block)
                       and (key is None or path[1:2] == (key,))
                       and (not securities or entry['security'] in securities)}}


def scoped_seed(seed, block, key):
    """The seed narrowed the same way - one block, and inside it the curve or currency it is keyed
    by, or the single pair where that block's vocabulary is a pair list."""
    if block is None:
        return seed
    section = seed.get(block) or {}
    if key is None:
        return {block: section}
    return {block: dict(section, pairs=[key]) if 'pairs' in section else {key: section[key]}}


def verify_scope(request):
    """What one verification covers, refused by name where this desk's vocabulary does not carry
    it - `{block?, key?, securities?}` trimmed to what was stated."""
    block, key = request.get('block'), request.get('key')
    seed = desk_seed()
    if block is not None and block not in seed:
        raise ValueError('{!r} is no vocabulary block - this desk seeds {}'.format(
            block, ', '.join(sorted(seed))))
    if key is not None and block is None:
        raise ValueError('{!r} names one entry of a block - name the block it is in too'.format(
            key))
    named = seed.get(block) or {}
    if key is not None and key not in (named.get('pairs') or named):
        raise ValueError('{!r} is nothing the seed names under {} - it carries {}'.format(
            key, block, ', '.join(sorted(map(str, named.get('pairs') or named)))))
    return {name: request[name] for name in ('block', 'key', 'securities')
            if request.get(name) is not None}


class VerifyJob(Progressing):
    """The vocabulary re-verified against the terminal as ONE unit of queued work: every map entry
    in scope re-probed for the drift its own evidence cannot show, every seed name the map has
    never heard of probed once and ledgered, and the map rewritten atomically.

    `derivus_bloomberg` is imported INSIDE `run_job`, the `BloombergJob` precedent. The outcome is
    a FILE write rather than tables, so it rides the run's Stats under `Securities`, and progress
    rides the running result the way a tick's does.

    THE LEDGER IS RE-ASKED and nothing already verified is: a rejection is one day's answer from
    one terminal, so every rejected name in scope is probed again and one that prices now lands in
    the map, while a seed that gains a curve costs the terminal that curve's new names and no more.
    """

    STATS = 'Securities'

    def __init__(self, scope):
        self.scope = scope

    def run_job(self):
        from derivus_bloomberg import discover
        from derivus_bloomberg.session import BloombergSession

        self.started, as_of = time.perf_counter(), datetime.date.today()
        block, key = self.scope.get('block'), self.scope.get('key')
        named = set(self.scope.get('securities') or ())
        mapped, _ = desk_map()
        scoped = scoped_map(mapped, block, key, named)
        seeded = scoped_seed(desk_seed(), block, key)
        covered = sorted(entry['security'] for entry in scoped['blocks'].values())
        self.note('re-verifying {} entries'.format(len(covered)))
        with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
            drifted = discover.recheck(
                scoped, session, as_of,
                on_batch=lambda done, total: self.note('re-verifying the map', done, total))
            revived = discover.reprobe_rejected(
                mapped, seeded, session, as_of, securities=named,
                on_batch=lambda done, total: self.note('re-asking the ledger', done, total))
            verdicts = []
            if not named:
                mapped, verdicts = discover.extend(
                    mapped, seeded, session, as_of,
                    on_batch=lambda done, total: self.note('probing new names', done, total))
        mapped['generated'] = mapped.get('generated') or as_of.isoformat()
        return self.outcome(
            written=True, map=write_desk_file('security_map.json', mapped), verified=covered,
            drifted=drifted, revived=revived, unknown=sorted(named - set(covered)),
            added={item.candidate.security: item.verdict for item in verdicts})


def submit_verify(scope, actor=None):
    """The verification of `scope` as a queued job, admitted under the seat `actor` that asked."""
    return VerifyJob(scope).submit(spine.TELEMETRY, {'securities': scope}, actor, book_served())


@app.post('/book/securities/verify', summary='Re-verify the ticker vocabulary against the terminal')
def book_securities_verify(request: dict):
    """`{block?, key?, securities?, actor?}` - the named scope re-verified against THIS
    workstation's terminal, as one queued job admitted under the seat `actor`.

    Every entry the map already carries in that scope is re-probed and answered under `verified`,
    anything that has DRIFTED - renamed, unpriced, gone stale, gone entirely - named under
    `drifted` by its own path in the map. Every candidate the scope's seed spells that the map has
    never heard of is probed once and lands under `added` with its verdict, the live ones as
    entries and the rest on the ledger. Every REJECTED name in scope is asked again too - a
    rejection is one day's answer - and one that prices now moves off the ledger into the map under
    `revived`, by the path its seed spells; nothing already VERIFIED is re-asked, so a seed that
    gained a curve costs the terminal that curve's names and its own ledger alone. The map is
    rewritten atomically.

    The scope is a `block`, a `key` inside it - a curve, a currency or a pair - or the `securities`
    to re-ask about by name, which re-verifies those entries and grows nothing; a ticker the map
    does not carry is answered under `unknown`. With nothing stated the whole vocabulary is
    re-verified, which is minutes of terminal time.

    Answers `{result_id, status}` like `/execute`: `/results/{result_id}` carries `progress` while
    it runs and the outcome under `stats.Securities`. A workstation with no terminal refuses by
    name HERE - the map is evidence and only a terminal writes one - after the seat writing it
    (`marking`).
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'security_map')
    if not terminal_status()['present']:
        raise HTTPException(422, NO_TERMINAL)
    with refusals(BloombergFXError):
        scope = verify_scope(request)
    return submit_verify(
        scope, actor=spine.actor(request.get('actor')) if spine.configured() else None)


#: Which vocabulary block spells the securities a missing price factor is supplied from, by the
#: factor TYPE that names it. A type absent here is one this desk seeds nothing for - written by a
#: verb of its own where `WRITTEN_BY` names one, and by hand otherwise.
SUPPLY_BLOCKS = {'InterestRate': 'rates', 'FxRate': 'fx_spot', 'FXVol': 'fx_vol'}
WRITTEN_BY = {'SurvivalProb': 'the CVA desk writes it from its spread, or its SurvivalProbPrices '
                               'block of CDS quotes bootstraps it',
              'InflationRate': 'its InflationRatePrices block of zero-coupon swap breakevens '
                               'bootstraps it'}


def supply_of(factor, base_currency, seed, mapped):
    """`(the seed entry that would supply this factor, the note saying who supplies it)` - the
    entry None where the seed would not, the note then saying why.

    A curve is supplied by its own `rates` entry, a spot by the `fx_spot` pair that routes its
    currency against the book's base, a surface by the `fx_vol` pair its two currencies spell.
    `securities` is how many names the seed spells for it and `verified` how many the map holds,
    both read through the SCOPING a verification is asked in, so neither count can drift from what
    `POST /book/securities/verify` would probe.
    """
    from derivus_bloomberg import discover, security_map

    kind, _, named = factor.partition('.')
    block = SUPPLY_BLOCKS.get(kind)
    if block is None:
        return None, 'this desk seeds no {} - {}'.format(
            kind, WRITTEN_BY.get(kind, 'a market for it is authored by hand'))
    if block == 'rates':
        missing = 'the seed declares no rates entry for {}'.format(named)
        key = named if named in (seed.get('rates') or {}) else None
    elif named == base_currency:
        return None, '{} is the base currency and prices itself - the book declares its own ' \
                     'FxRate block'.format(named)
    else:
        spellings = ([named.replace('.', '')] if block == 'fx_vol' else
                     security_map.spot_pairs(named, base_currency))
        key = next((pair for pair in spellings if pair in
                    ((seed.get(block) or {}).get('pairs') or [])), None)
        missing = 'the seed spells no {} pair for {}'.format(block, ' or '.join(spellings))
    if key is None:
        return None, ('{} - a seat holding mark names one among the desk\'s securities and '
                      'verifies it'.format(missing))
    entry = {'block': block, 'key': key,
             'securities': sum(1 for _ in discover.candidates_from_seed(
                 scoped_seed(seed, block, key))),
             'verified': len(scoped_map(mapped, block, key, ())['blocks'])}
    if block == 'rates':
        entry['conventions'] = bool((seed['rates'][key] or {}).get('conventions'))
    return entry, "a seat holding mark sets it up off the desk's {} entry {}".format(block, key)


def around(document, *nodes):
    """`document` re-wrapped around the deal `nodes` alone, its market and every other block shared
    rather than copied, so the caller's document is left exactly where it was found."""
    return dict(document, Calc=dict(document['Calc'], Deals=dict(
        document['Calc']['Deals'], Deals={'Children': list(nodes)})))


def walked_factors(document, deal_path=None):
    """`(resolved, missing)` for the deals under one node of a document - `factor_universe` over
    that subtree against the document's own market data, with no model resolution and no pricing.

    No path is the book as it stands; a path walks the document `around` that ONE node. A
    `Calculation` block its declarations refuse is refused here in their words, the walk having
    nothing to answer with.
    """
    if deal_path is not None:
        document = around(document, deal_at(document, deal_path))
    universe = load(document).current_cfg.factor_universe()
    if 'calculation' in universe:
        raise ValueError('; '.join(universe['calculation']))
    return universe['resolved'], universe['missing']


def candidate_walk(document, deal, parent_reference, baseline):
    """`(deal_path, resolved, missing)` for a CANDIDATE spliced into a document - the walk of that
    subtree alone, so the answer is what this trade needs rather than what the book lacks.

    The booking's own AUTHORING verdict runs first and raises: a deal whose `Object` names no type
    would otherwise reach nothing and walk clean, and a model that misspelt a type would be told
    the market is fine. `deal_verdict`'s market-data half is deliberately not run - it is the
    question being asked.
    """
    deal_path = splice_deal(document, instrument_of(booked_node(deal)), parent_reference)
    refused = newly_said(load(document).validate(),
                         deal_references(deal_at(document, deal_path)), baseline)
    if refused:
        raise ValueError('; '.join(refused))
    return (deal_path,) + walked_factors(document, deal_path)


#: The candidate a pair's want-list is walked as: a vanilla option on it, which is what the desk
#: would quote and therefore exactly what such a market has to price.
PAIR_PROBE = {'Object': 'FXOptionDeal', 'Reference': 'setup', 'Underlying_Amount': 1.0,
              'Strike_Price': 1.0, 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
              'Option_Style': 'European'}


def pair_factors(document, pair):
    """`(resolved, missing)` for everything a surface on `pair` is priced off.

    THE WANT-LIST IS THE WALK: a vanilla option on the pair is spliced in and the engine's own
    discovery answers, so each leg's spot is read at the curve its OWN `FxRate` block discounts on
    and a book carrying a ZARONIA-discounting rand gains no second rand curve. A leg the book has
    no spot for reaches nothing through it, so the curve the seed names for that currency is added
    by name - it is the one thing no walk can find until the block exists - unless the book already
    carries THAT curve, which the leg's new spot discounts on rather than re-authoring it.
    """
    factors = market_of(document)['Price Factors']
    left, right = structures.split_pair(pair)
    expiry = {'.Timestamp': (book_base_date(document) + datetime.timedelta(365)).isoformat()}
    probe = dict(PAIR_PROBE, Currency=right, Underlying_Currency=left,
                 FX_Volatility='{}.{}'.format(left, right), Discount_Rate=utils.own_curve_name(right, factors),
                 Expiry_Date=expiry, Delivery_Date=expiry)
    resolved, missing = walked_factors(around(document, {'Instrument': {'.Deal': probe}}))
    unspotted = ['InterestRate.{}'.format(currency) for currency in (left, right)
                 if 'FxRate.{}'.format(currency) not in factors
                 and 'InterestRate.{}'.format(currency) not in factors]
    return resolved, sorted(set(missing).union(unspotted).difference(resolved))


def dependency_answer(document, resolved, missing, seed=None, mapped=None, **named):
    """The walk as the JSON both dependency verbs answer: every factor with its status, and for a
    missing one the seed entry that would supply it - `supply` null where none would, never a
    guess - and the `note` saying who supplies it. A job that has already read the vocabulary
    threads it in."""
    seed = desk_seed() if seed is None else seed
    mapped = desk_map()[0] if mapped is None else mapped
    base = structures.base_currency(market_of(document))
    rows = []
    for factor in missing:
        supply, note = supply_of(factor, base, seed, mapped)
        rows.append({'factor': factor, 'status': 'missing', 'supply': supply, 'note': note})
    rows += [{'factor': factor, 'status': 'resolved', 'supply': None} for factor in resolved]
    return dict(named, base_currency=base, factors=rows)


@app.get('/book/dependencies', summary='What the book needs from the market, and what supplies it')
def book_dependencies(deal_path: str = None):
    """What a portfolio needs from the market, as data: `?deal_path=0/2` walks the deals under one
    node of the live book, no path the whole book.

    It is the engine's own discovery re-emitted - the factor walk over that subtree against the
    book's market data, no model resolution, no pricing and no write - so `missing` here is exactly
    what a booking is refused for. Each missing factor carries the `supply` that would fill it: the
    vocabulary block and key this desk seeds it under, how many `securities` the seed spells for it
    and how many the map has `verified`, and for a curve whether its entry declares `conventions`.
    A factor nothing in the seed could supply carries `supply` null and a `note` saying so, an
    equity or a commodity exactly as honestly as a currency nobody named.

    `POST /book/setup` is what acts on this.
    """
    document, etag = live_book().read()
    with refusals():
        resolved, missing = walked_factors(document, deal_path)
    return dependency_answer(document, resolved, missing, etag=etag, deal_path=deal_path)


@app.post('/book/dependencies', summary='What a candidate deal would need - writes nothing')
def book_dependencies_candidate(request: dict):
    """`{deal, parent_reference?}` - the same walk over a CANDIDATE, spliced the way the what-if
    splices one and answered for that subtree alone, so what comes back is what THIS trade needs
    rather than what the book happens to lack. The file never moves.

    THE BOOKING'S OWN AUTHORING VERDICT RUNS FIRST and refuses 422 in its words: a deal whose
    `Object` names no type reaches nothing, and answering "nothing is missing" to a model that
    misspelt a type is the failure this verb exists to cure. The market-data half of that verdict
    is not run - it is the question.
    """
    live = live_book()
    document, etag = live.read()
    if request.get('deal') is None:
        raise HTTPException(422, 'this walk is over a CANDIDATE deal - state it under `deal`; '
                                 'what the book itself needs is read without one')
    if request.get('deal_path') is not None:
        raise HTTPException(422, 'a walk names ONE thing - a candidate `deal`, or the `deal_path` '
                                 'of one the book holds. This request names both')
    with refusals():
        deal_path, resolved, missing = candidate_walk(
            document, request['deal'], request.get('parent_reference'),
            live.baseline(document, etag))
    return dependency_answer(document, resolved, missing, etag=etag, deal_path=deal_path)


#: What a set-up refuses on where a request names more than one want: it builds ONE want-list, and
#: a pair's is not a deal's.
ONE_SETUP = ('a set-up names ONE thing to build a market for - a `pair`, a `deal` or a `deal_path` '
             'of the live book, or none of the three for everything the book lacks. This one names '
             '{}')


def setup_scope(request, document, baseline):
    """What one set-up covers, refused by name where this desk's vocabulary could not supply it or
    the booking itself would refuse the candidate - the request trimmed to the single want it
    names, with the pair normalised to the spelling the seed is keyed by."""
    named = [key for key in ('pair', 'deal', 'deal_path') if request.get(key) is not None]
    if len(named) > 1:
        raise ValueError(ONE_SETUP.format(' and '.join(named)))
    scope = {key: request[key] for key in ('pair', 'deal', 'parent_reference', 'deal_path')
             if request.get(key) is not None}
    if 'deal' in scope:
        candidate_walk(deepcopy(document), scope['deal'], scope.get('parent_reference'), baseline)
    if 'pair' in scope:
        scope['pair'] = ''.join(structures.split_pair(scope['pair']))
        spelled = (desk_seed().get('fx_vol') or {}).get('pairs') or []
        reverse = scope['pair'][3:] + scope['pair'][:3]
        if scope['pair'] not in spelled:
            raise ValueError(
                'this desk seeds {} rather than {} - ask for that'.format(reverse, scope['pair'])
                if reverse in spelled else
                'this desk seeds no fx_vol surface for {}, so none is set up - a seat holding '
                'mark names it among the desk\'s securities (block `fx_vol`, key `pairs`), '
                'then sets it up'.format(scope['pair']))
    return scope


def standing_pairs(document):
    """The pairs the book already carries a quoted surface for - what a roll re-prices, since what
    a set-up must not leave behind is the market the book was already valuing on."""
    prices = market_of(document)['Market Prices']
    return sorted(name.split('.', 1)[1].replace('.', '') for name in prices
                  if name.startswith('FXVolPrices.'))


def unsupplied_curve(curve, rows, dated, error):
    """Why a seeded strip yielded no curve, as a row a trader can act on.

    The emitter's own words where it refused the PLAN, and the SCREEN's where it emptied the strip:
    the emitter counts what it rejected and a held-out row is not rejected, so a book standing
    ahead of its market reads "nothing refused" there while every row is held out. The two dates
    and `POST /book/date` go in that case, a book valued forward being a legal state only that verb
    cures.
    """
    from derivus_bloomberg.ir_curve import CurveScreen, read_date

    screened = [row for row in rows if row.verdict]
    if not screened:
        return str(error)
    printed = max([read_date(row.last_update) for row in rows
                   if read_date(row.last_update)], default=None)
    return ('{} kept {} of {} seeded benchmarks - {}, so it is not set up. The book is dated {} '
            'and {}; a seat holding mark rolls the book onto its market where it stands ahead '
            'of one, or states the rows by hand').format(
                curve, len(rows) - len(screened), len(rows),
                ', '.join('{} {}'.format(count, verdict) for verdict, count
                          in sorted(Counter(row.verdict for row in screened).items())),
                dated.isoformat(),
                'the latest print it believed is {}'.format(printed.isoformat()) if printed else
                'the screen believes no print more than {} days older than that'.format(
                    CurveScreen().stale_days))


def held_with(not_supplied, spots, quotes, curves, discounts, named, standing):
    """The rows for everything a set-up must NOT land because what it depends on is not landing.

    A NEW CURRENCY IS INSTALLED AS A PAIR OR NOT AT ALL. Its curve values its own benchmark deals
    in the book's base, so the fit reads the currency's `FxRate` block exactly as that block reads
    the curve, and a surface reads both of its legs - each at the curve its OWN block names, which
    is not always the one this write would build. Each row names the factor it waits on, and
    `spots`, `curves` and `quotes` are trimmed IN PLACE, so what reaches the write is what the
    write can complete; a block the book already carries is nobody's dependant.

    `discounts` is one curve per currency, as an `FxRate` block names one, and `named` one currency
    per quote block, as its seed entry declares one: two rand curves are one currency, so neither
    map is the other inverted. Every lookup here is a membership test or a `get` and nothing is
    indexed, because what a queued job owes its caller is an outcome rather than a traceback.
    """
    unsupplied = {row['factor'] for row in not_supplied}
    rows = []
    for name in sorted(spots):
        currency = name.split('.', 1)[1]
        curve = 'InterestRate.{}'.format(discounts.get(currency, currency))
        if curve in unsupplied:
            unsupplied.add(name)
            rows.append({'factor': name, 'reason': 'held with {}'.format(curve)})
            del spots[name]
    for name, currency in sorted(named.items()):
        curve, spot = 'InterestRate.' + name.split('.', 1)[1], 'FxRate.' + currency
        if name in curves and spot not in standing and spot not in spots:
            rows.append({'factor': curve, 'reason': 'held with {}'.format(spot)})
            del curves[name]
    for name in sorted(quotes):
        surface = 'FXVol.' + name.split('.', 1)[1]
        # a leg discounts on the curve its OWN block names, and only then on the one being built
        holding = [factor for leg in surface.split('.')[1:] for factor in
                   ('FxRate.' + leg, 'InterestRate.' + (
                       standing.get('FxRate.' + leg, {}).get('Interest_Rate')
                       or discounts.get(leg, leg)))
                   if factor in unsupplied]
        if holding:
            rows.append({'factor': surface, 'reason': 'held with {}'.format(holding[0])})
            del quotes[name]
    return rows


def seeded_strip(source, seed, curve, conventions, as_of):
    """The seeded benchmark rows of a curve the book does not carry, priced off the terminal, every
    row the screen refused HELD OUT by name exactly as the curve verb holds one - so one dead
    ticker is one knot fewer rather than a refused strip.

    `seed` is the ONE reading the whole job takes, so the strip that is priced is the strip that
    was counted, discovered and verified.
    """
    from derivus_bloomberg import ir_curve

    return ir_curve.hold_out(ir_curve.price_rows(source, tuple(
        ir_curve.RatePrint(label=row['tenor'], kind='', security=row['security'], value=None)
        for row in ir_curve.seeded_rows(seed, curve)), as_of, conventions))


class SetupJob(Progressing):
    """The market a trade needs, built as ONE unit of queued work: the want-list walked, only the
    names the map has never heard of discovered, the surface, each new currency's spot and each new
    curve fetched, and the lot installed and bootstrapped in one atomic write.

    `derivus_bloomberg` is imported INSIDE `run_job`, the `BloombergJob` precedent. The outcome is
    a book WRITE rather than tables, so it rides the run's Stats under `Setup`, and progress rides
    the running result the way a tick's does.

    NOTHING IS INSTALLED THAT WAS NOT WANTED and nothing is probed that the map already holds: the
    walk names the factors, the seed names the securities each is spelled by, and the map says
    which of them a terminal has answered for. The install goes through the curve verb's own edit,
    so a bootstrap that complains writes NOTHING and hands its messages back verbatim.

    NOTHING LANDS THAT WOULD DEPEND ON A BLOCK THE BOOK WILL NOT CARRY AFTER THE WRITE. A curve
    nothing can supply - no seed entry, no conventions, a strip the screen leaves under the
    emitter's floor - is a `not_supplied` row carrying the reason; a NEW CURRENCY IS A PAIR, its
    spot and its curve held with each other, and a surface either leg is held on is held the same
    way. Everything whose dependencies the write completes lands, and `written` is true iff
    something did.

    THE ANSWER'S TWO LISTS MEAN DIFFERENT THINGS. `refused` is what refused the WRITE and only ever
    travels with `written: false` - a late print, a dead ticker, the bootstrap's own words.
    `not_supplied` is what could not be filled, reported beside a write that still lands everything
    it could, and `installed` is exactly what was written.
    """

    #: Every answer carries these seven keys; a write adds the edit's own.
    STATS = 'Setup'
    BLANK = {'written': False, 'installed': [], 'refused': [], 'not_supplied': [], 'held_out': [],
             'check': [], 'discovered': {'added': {}, 'revived': {}}}

    def __init__(self, book, scope):
        self.book, self.scope = book, scope

    def want(self, document, etag, seed, mapped):
        """`({(block, key): the walk's row}, the wanted factors, the rows nothing seeds)` - the
        dependency walk of whatever this set-up names, read as the supplies that would fill it."""
        if 'pair' in self.scope:
            resolved, missing = pair_factors(document, self.scope['pair'])
        elif 'deal' in self.scope:
            _, resolved, missing = candidate_walk(
                document, self.scope['deal'], self.scope.get('parent_reference'),
                self.book.baseline(document, etag))
        else:
            resolved, missing = walked_factors(document, self.scope.get('deal_path'))
        rows = dependency_answer(document, resolved, missing, seed, mapped)['factors']
        supplied = [row for row in rows if row['status'] == 'missing' and row['supply']]
        return ({(row['supply']['block'], row['supply']['key']): row for row in supplied},
                [row['factor'] for row in supplied],
                [{'factor': row['factor'], 'reason': row['note']} for row in rows
                 if row['status'] == 'missing' and not row['supply']])

    def run_job(self):
        from derivus_bloomberg import discover, ir_curve, security_map
        from derivus_bloomberg.errors import BloombergFXError
        from derivus_bloomberg.session import BloombergSession

        self.started, today = time.perf_counter(), datetime.date.today()
        document, etag = self.book.read()
        dated, base = book_base_date(document), structures.base_currency(market_of(document))
        discovered, not_supplied = {'added': {}, 'revived': {}}, []
        seed, (mapped, _) = desk_seed(), desk_map()
        try:
            self.note('reading the want-list')
            wanted, factors, not_supplied = self.want(document, etag, seed, mapped)
            if not wanted:
                return self.outcome(not_supplied=not_supplied)
            strips, routes, definitions = {}, {}, []
            with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
                for step, ((block, key), _) in enumerate(sorted(wanted.items())):
                    self.note('discovering {} {}'.format(block, key), step, len(wanted))
                    scoped = scoped_seed(seed, block, key)
                    # `extend` probes only what the map has never heard of and `reprobe_rejected`
                    # only what its ledger carries, so a verified scope costs the terminal nothing
                    discovered['added'].update(
                        {item.candidate.security: item.verdict for item
                         in discover.extend(mapped, scoped, session, today)[1]})
                    discovered['revived'].update(
                        discover.reprobe_rejected(mapped, scoped, session, today))
                if discovered['added'] or discovered['revived']:
                    mapped['generated'] = mapped.get('generated') or today.isoformat()
                    write_desk_file('security_map.json', mapped)
                for step, ((block, key), row) in enumerate(sorted(wanted.items())):
                    self.note('reading {} {}'.format(block, key), step, len(wanted))
                    try:
                        if block == 'fx_vol':
                            definitions.append(security_map.fx_vol_definition(mapped, key))
                        elif block == 'fx_spot':
                            pair, security = security_map.fx_spot_route(
                                mapped, row['factor'].split('.', 1)[1], base)
                            routes[pair] = security
                        else:
                            strips[key] = ir_curve.curve_conventions(seed, key)
                    except BloombergFXError as error:
                        not_supplied.append({'factor': row['factor'], 'reason': str(error)})
                # the same trip the tick takes, so one late print refuses the whole of it by name
                quotes, spots, late = fetch_quotes(session, definitions, routes, base, self.note)
                if late:
                    return self.outcome(not_supplied=not_supplied, discovered=discovered,
                                        refused=late)
                curves = {}
                for curve, conventions in sorted(strips.items()):
                    self.note('valuing the {} strip'.format(curve))
                    # the same `as_of` the tick screens its own rows against, so a book standing
                    # ahead of its market behaves here exactly as it does under a tick
                    curves[curve] = (conventions, seeded_strip(
                        session, seed, curve, conventions, dated))
                as_of = snap_date([row for _, rows in curves.values() for row in rows], dated)
                # WHEN THE PRINTS MOVE THE DATE the market the book already carries is re-priced in
                # this same session and lands in the same write, so it never holds two days at once
                rolled = market_fetch(session, mapped, document, standing_pairs(document),
                                      self.note, as_of=as_of) if as_of > dated else None
            if rolled is not None and rolled.late:
                return self.outcome(not_supplied=not_supplied, discovered=discovered,
                                    refused=rolled.late)
            held = [line for curve, (_, rows) in sorted(curves.items())
                    for line in held_rows(curve, rows)]
            return self.install(document, seed, dated, as_of if rolled is None else
                                rolled.as_of, factors, quotes, curves, spots, discovered,
                                not_supplied, held, rolled)
        except BloombergFXError as error:
            # a print the terminal would not answer for is a named REFUSAL, never a job error -
            # `Metronome.cause` and a polling model both read `refused` off these Stats
            return self.outcome(refused=[str(error)], not_supplied=not_supplied,
                                discovered=discovered)

    def install(self, document, seed, dated, as_of, factors, quotes, strips, spots, discovered,
                not_supplied, held, rolled=None):
        """Everything fetched, landed in ONE atomic write: each new currency's `FxRate` block on
        the engine's axis, each new `InterestRatePrices` block authored on `as_of`, the day the
        write is dated - the latest print the whole trip came back with, a roll's own among them -
        the surface's quote block, the entries that solve them, and - where the prints rolled the
        date - the market the book already carried, re-priced in the same session.

        NOTHING LANDS THAT WOULD DEPEND ON A BLOCK THE WRITE WILL NOT CARRY: a curve that cannot be
        authored is `not_supplied` with the screen's own account of it, a new currency's spot and
        curve are HELD with each other because each fit reads the other's block, and a surface is
        held with whichever leg is not coming. What is left lands, and a bootstrap that complains
        still writes nothing and comes back verbatim.
        """
        from derivus_bloomberg import ir_curve
        from derivus_bloomberg.errors import BloombergFXError

        carried = market_of(document)
        base = carried['System Parameters']['Base_Currency']
        rates = seed['rates']
        discounts ={rates[curve].get('currency', curve): curve for curve in sorted(strips)}
        named = {ir_curve.market_price_name(curve): rates[curve].get('currency', curve)
                 for curve in sorted(strips)}
        curves = {}
        for curve, (conventions, rows) in sorted(strips.items()):
            try:
                name, block = ir_curve.author_block(
                    {'curve': curve, 'currency': rates[curve].get('currency', curve),
                     'conventions': conventions, 'rows': rows},
                    as_of, curve_holidays(document, conventions.calendar))
                curves[name] = block
            except BloombergFXError as error:
                not_supplied.append({'factor': 'InterestRate.' + curve,
                                     'reason': unsupplied_curve(curve, rows, dated, error)})
        not_supplied += held_with(not_supplied, spots, quotes, curves, discounts, named,
                                  carried.get('Price Factors', {}))
        own, repriced = dict(curves), []
        if rolled is not None:
            held, repriced = held + rolled.held, sorted(rolled.curves) + sorted(rolled.quotes)
            curves, quotes, spots = (dict(rolled.curves, **curves), dict(rolled.quotes, **quotes),
                                     dict(rolled.spots, **spots))
        if not (curves or quotes or spots):
            return self.outcome(not_supplied=not_supplied, discovered=discovered, held_out=held)
        self.note('installing and bootstrapping', len(factors), len(factors))

        def edit(document, etag):
            market = explicit(document)
            for name, value in sorted(spots.items()):
                currency = name.split('.', 1)[1]
                if name in factors:
                    market.setdefault('Price Factors', {})[name] = {
                        'Spot': value['Spot'], 'Interest_Rate': discounts.get(currency, currency)}
            added = configure(document, ([CURVE_BOOTSTRAPPER] if curves else []) + (
                [VOL_BOOTSTRAPPER] if quotes else []))
            write, outcome = curve_edit(
                document, curves, as_of, quotes,
                {name: value for name, value in spots.items() if name not in factors}, held,
                families=added)
            if not write:
                return write, outcome
            return True, dict(outcome, installed=sorted(
                set(factors) & set(market.get('Price Factors', {}))))

        answer = {'installed': [], 'refused': [], 'held_out': held}
        try:
            answer.update(self.book.mutate(edit))
        except (ValueError, KeyError) as error:
            # what `/book/market` turns into a 422, turned into the refusal a queued JOB lands as
            answer.update(written=False, refused=[refusal(error)])
        return self.outcome(discovered=discovered, not_supplied=not_supplied,
                            check=self.check(base, seed, answer, own, repriced), **answer)

    def check(self, base_currency, seed, answer, curves, repriced=()):
        """What a trader should look at after a set-up: a curve on the conventions the packaged
        questionnaire ships rather than ones this desk declared, the benchmarks the screen held
        out, every standing block the roll re-priced, and a surface the book's base currency is
        neither leg of. Empty where a set-up wrote nothing."""
        from derivus_bloomberg import security_map

        if not answer.get('written'):
            return []
        shipped = security_map.read_seed(security_map.packaged_seed())['rates']
        named = sorted(name.split('.', 1)[1] for name in curves)
        rows = ['{} was set up on the conventions this build ships - read them back on the Curves '
                'screen'.format(curve) for curve in named if seed['rates'][curve].get('conventions')
                == (shipped.get(curve) or {}).get('conventions')]
        rows += ['{} benchmark rows were held out - the Securities screen names the print behind '
                 'each'.format(len(answer['held_out']))] if answer['held_out'] else []
        # the roll re-prices the market the book already carried, and a block whose quotes moved
        # under a desk's feet is the first thing that desk should read back
        rows += ['{} was re-priced onto {} with this set-up'.format(name, answer['base_date'])
                 for name in repriced]
        return rows + ['{} is a cross - {} is neither leg, so its spot model is fitted for the '
                       'pair: a seat holding mark calibrates it for {}'.format(
                           name, base_currency, name.split('.', 1)[1])
                       for name in answer.get('installed', [])
                       if name.startswith('FXVol.') and base_currency not in name.split('.')]


@app.post('/book/setup', summary='Build the market a trade needs - discovered, installed, solved')
def book_setup(request: dict):
    """`{pair?, deal?, parent_reference?, deal_path?}` - one of the three, or none of them for
    everything the book lacks, built end to end as one queued job.

    THE WANT-LIST IS `GET /book/dependencies`. For a `pair` it is that surface, both legs' spots
    and the curve each discounts on; for a `deal` or a `deal_path` it is the walk of that subtree.
    Nothing missing writes nothing and asks no terminal.

    Then, in one trip: every supplying seed entry is DISCOVERED SCOPED - only the names the map has
    never heard of, with its rejected ledger asked again - and the map rewritten atomically. THE
    MAP IS EVIDENCE AND IS WRITTEN AS IT IS GATHERED, before the book write, so a refused set-up
    leaves a grown map and an unmoved book; the "one atomic write" below is the BOOK's. Then every
    wanted print is checked for freshness FIRST, one late or dead security refusing the whole trip
    by name with nothing fetched and nothing written, as the tick refuses one; then the surface is
    fetched, each new currency's spot is fetched and crossed onto the ENGINE's axis, one unit of it
    in the book's base, and each new curve's seeded benchmarks are priced, a row the screen refuses
    held out by name.

    EVERYTHING LANDS IN ONE ATOMIC WRITE - the `FxRate` blocks, the `InterestRatePrices` and
    `FXVolPrices` blocks, the entries that solve them, and the bootstrap of what was installed and
    what reads it. What lands is ORDINARY blocks: the Curves and Market Prices screens edit them in
    place from then on, and `check` names what a trader should look at there.

    THE ANSWER'S THREE FACTS. `written` says whether the book moved; `installed` is exactly the
    factors that were written; `refused` is what refused the WRITE - a late print, a strip too
    short to solve, the bootstrap's own words - and is only ever non-empty with `written: false`.
    `not_supplied` is the honest residue: `{factor, reason}` for every want that could not be
    filled - one this desk's vocabulary spells nothing for, and one HELD because what it stands on
    is not coming - reported beside a write that still lands everything it could.

    Answers `{result_id, status}` like `/execute`; `/results/{result_id}` carries `progress` while
    it runs and the outcome under `stats.Setup`. Refused 422 AT SUBMISSION where this workstation
    has no terminal, where the book declares no `Bootstrapper Configuration`, where the request
    names a pair this desk's vocabulary does not spell, and where a `deal` is one the booking verb
    would itself refuse, in its words - each after the seat writing it (`marking`).
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'market_setup')
    live = live_book()
    document, etag = live.read()
    if not market_of(document)['Bootstrapper Configuration']:
        raise HTTPException(422, NO_BOOTSTRAPPER)
    if not terminal_status()['present']:
        raise HTTPException(422, NO_TERMINAL)
    try:
        scope = setup_scope(request, document, live.baseline(document, etag))
    except (BloombergFXError, ValueError) as error:
        raise HTTPException(422, str(error))
    return SetupJob(live, scope).submit(spine.TELEMETRY, {'book': etag, 'setup': scope},
                                        request.get('actor'), book_name(document))


def spot_model_family(family):
    """The bootstrapper class that fits `family`, by the naming convention the pin resolves its
    parameters on (`utils.spot_model_factor`). A family that authors no quote block off the
    book's own built surface has nothing for this verb to run, and refuses by name."""
    calibrator = getattr(bootstrappers, '{}ModelParameters'.format(family), None)
    if not hasattr(calibrator, 'fx_surface_block'):
        raise ValueError(
            '{0!r} names no spot model this verb calibrates - {0}ModelParameters authors no quote '
            'block off a built surface. The model this book pins is {1!r}'.format(
                family, structures.Structure.spot_model))
    return calibrator


def spot_model_factor(family, block_name):
    """The price factor a `<family>ModelPrices.<name>` block writes - `utils.spot_model_factor`,
    the key the pin checks and the engine's own lookup takes."""
    return utils.spot_model_factor(family, block_name.split('.', 1)[1])


def spot_model_block(document, pair, family):
    """`(the family's calibrator, name, block)` - the quote block `family` fits `pair` off, read
    off the book's own built surface on the ladder its `Bootstrapper Configuration` entry states,
    under the leverage prior `desk_seed` states turned onto the axis the fit will describe."""
    from derivus_bloomberg import security_map

    calibrator, config = spot_model_family(family), load(document).current_cfg
    params = config.params
    fitted = utils.spot_model_pair(
        *structures.split_pair(pair), structures.base_currency(params))[0]
    return (calibrator,) + calibrator.fx_surface_block(
        pair, params['Price Factors'], params['System Parameters'],
        params['Price Factor Interpolation'], config.holidays,
        security_map.leverage_prior(desk_seed(), pair, underlying=fitted),
        params['Bootstrapper Configuration'].get(calibrator.__name__))


def spot_model_edit(document, pair, family):
    """The calibration as ONE edit closure over a wire document, for `Book.mutate`: the quote block
    authored off the book's own built surface, installed through the `/book/market` seam,
    bootstrapped, and the fitted factor landing with it in a single atomic write.

    A RE-CALIBRATION IS A RE-AUTHORING, so the block is dropped before it is installed rather than
    ticked over: its structure is a function of the surface - the delta-neutral straddle strike
    moves with the ATM vol, the 25 delta strikes with the whole smile - so re-emitting it after a
    tick legitimately moves the strikes, which `update_market_quote` refuses by name.

    THE FAMILY ENTRY IS BORROWED FOR THIS RUN AND HANDED BACK: every market tick is a bootstrap, so
    a book left declaring this family would refit on every tick. It is added if missing and removed
    once the fit has run; a book declaring the family itself keeps it. Families run in
    `bootstrap_order`, what each writes before what reads it, so `FXVol` rebuilds
    the surface before the fit reads it.
    """
    market = explicit(document)
    configured = market_of(document)['Bootstrapper Configuration']
    if not configured:
        raise ValueError(NO_BOOTSTRAPPER)
    calibrator, name, block = spot_model_block(document, pair, family)
    # the section is keyed by what a family writes, and its entry names the stem it routes on
    entry = calibrator.__name__
    market.get('Market Prices', {}).pop(name, None)
    borrowed = configure(document, [entry])
    try:
        written, outcome = market_edit(document, {name: as_json(block)}, {}, 'Yes',
                                       authored={name}, families=borrowed)
    except (ValueError, KeyError) as error:
        # what `/book/market` makes a 422 of, made into the refusal a queued job lands as - a
        # message under this run's own Stats, never an exception out of the worker
        written, outcome = False, {'written': False, 'refused': [refusal(error)]}
    finally:
        if borrowed:
            market['Bootstrapper Configuration'].pop(entry, None)
    factor = spot_model_factor(family, name)
    # the parameters are read back off the WRITE - a refused bootstrap leaves the section as it was,
    # and reporting the standing block would report the previous fit as this one's answer
    fitted = (market_of(document)['Price Factors'].get(factor) or {}) if written else {}
    return written, dict(outcome, pair=pair, family=family, block=name, factor=factor,
                         quotes=len(block['instrument']['European_Options']),
                         source=block['instrument']['Quote_Source'],
                         parameters={key: value for key, value in fitted.items()
                                     if key != 'Property_Aliases'})


class SpotModelJob(Progressing):
    """One pair's spot-model calibration as ONE unit of queued work.

    The XVA mosaic's pattern, for its reason: the fit is a least squares over a simulated walk and
    takes minutes on a ladder reaching a year, so it is queued at `HEAVY` and must not sit in front
    of a salesperson's quote.

    No second file and no projection: the fitted `<family>ModelParameters.<pair key>` block - the
    pair's non-base token, or `<later>.<earlier>` alphabetically for a cross - lands in the book's
    own `Price Factors`, which every read of the book already serves and an accrual leg resolves by
    naming convention. The outcome rides the run's `Stats` under `SpotModel`.
    """

    STATS = 'SpotModel'

    def __init__(self, book, pair, family, result_id):
        self.book, self.pair, self.family, self.result_id = book, pair, family, result_id

    def run_job(self):
        self.started = time.perf_counter()
        # minutes behind one result id, so the worker says what it is doing
        self.note('fitting {} to {} against its own vega-weighted ladder'.format(
            self.pair, self.family), 0, 1)
        return self.outcome(**self.book.mutate(
            lambda document, etag: spot_model_edit(document, self.pair, self.family)))


@app.post('/book/model', summary="Calibrate one pair's spot model off its built surface")
def book_model(request: dict):
    """`{pair, family}` - fit one FX pair's spot-model parameters against the vega-weighted vols
    that family's own ladder reads off the surface the book already carries, and land them in it.
    `family` defaults to `structures.Structure.spot_model`, the model an accrual leg is pinned to,
    so a desk that calibrates and a runner that pins cannot name two different models.

    ON REQUEST, NEVER ON THE TICK. The fit is minutes of work, so it is queued at the heavy cost
    class and a desk's quotes keep jumping it. A market tick moves the surface and leaves these
    parameters where they were, STRUCTURALLY, the family being borrowed into `Bootstrapper
    Configuration` for this run and handed back. Call it after a re-tick, before quoting the
    accrual strips.

    The quote ladder is the book's: its `Bootstrapper Configuration` entry for the family, every
    dial the entry leaves out standing at that family's own declared default.

    Answers `{result_id, status}` like `/execute`; the outcome arrives under `stats.SpotModel`.
    There is no GET side: the written factor IS the projection and `GET /book` serves it.

    REFUSED HERE, on the request thread, on a pair the book carries no built surface for and on a
    family that calibrates nothing off one, each after the seat writing it (`marking`). The job
    re-authors the block against the document it locks, so a book that moved between the check and
    the write is fitted as it is rather than as it was.
    """
    marking(request, 'spot_model')
    live = live_book()
    document, etag = live.read()
    pair, family = request.get('pair'), request.get('family') or structures.Structure.spot_model
    if not pair:
        raise HTTPException(422, 'a calibration names the pair it fits, e.g. {"pair": "USDZAR"}')
    try:
        # one pair grammar across the verbs: the quote verbs' USDZAR / USD/ZAR and the factor's
        # own USD.ZAR all name the surface FXVol.USD.ZAR
        pair = '{}.{}'.format(*structures.split_pair(pair))
        # the pre-flight IS the emitter, run on the read copy and thrown away: every refusal it
        # names is a fact about the book a desk must hear now rather than poll for
        block_name = spot_model_block(document, pair, family)[1]
    except (ValueError, KeyError) as error:
        raise HTTPException(422, str(error))
    # content addressed on the book it fits: the same calibration over an unmoved book is one
    # execution, and a tick moves the etag, so asking again after one genuinely refits
    result_id = content_hash({'book': etag, 'model': [family, pair]})
    return dict(queued(Job(result_id, SpotModelJob(live, pair, family, result_id), {},
                           spine.CURIOSITY, actor=request.get('actor'), book=book_name(document)),
                       HEAVY), factor=spot_model_factor(family, block_name))


class Metronome:
    """`DV_Service --tick SECONDS` - the background market ticker, as a thread that SUBMITS.

    It owns no fetching: every beat goes through `submit_bloomberg`, the seam `/book/bloomberg`
    rides, so a tick is the same job class on the same queue. What the thread adds is a clock and
    three disciplines.

    NEVER STACK. A terminal round trip can outlast an interval and two ticks never coalesce, so a
    beat that finds its predecessor `queued` or `running` is skipped - read off the executor's own
    store rather than off bookkeeping of the metronome's.

    NEVER PROVISION. An unprovisioned `DV_HOME` refuses by name and the cadence carries on:
    verifying a workstation's vocabulary stays the interactive verb's act.

    NEVER DIE. A failed tick is one warning line naming the cause, and the book is untouched by
    construction since a job that refuses writes nothing. Three failures in a row stretch the
    interval fivefold until one succeeds.
    """

    def __init__(self, interval, scope=None):
        self.interval = interval
        self.scope = scope or {}
        self.pending = None
        self.failures = 0
        self.stretched = False

    def pending_status(self):
        """Where the tick this thread last submitted got to - `queued`, `running`, `done`,
        `error`, or None when there is nothing to wait on. The whole skip decision is this."""
        outcome = EXECUTOR.result(self.pending) if self.pending is not None else None
        return None if outcome is None else outcome['status']

    def cause(self, outcome):
        """Why the last tick failed, or None if it did not. A job that raised carries its message;
        a job that refused carries `refused` under its own Stats - and anything that did not write
        is a failure whatever else it says, because the write is the point of a tick."""
        if outcome.get('status') == 'error':
            return outcome.get('error')
        bloomberg = outcome.get('stats', {}).get('Bloomberg', {})
        if bloomberg.get('written'):
            return None
        return '; '.join(bloomberg.get('refused', [])) or 'the tick wrote nothing'

    def failed(self, cause):
        self.failures += 1
        LOG.warning('bloomberg tick failed (%d in a row): %s - the book is untouched',
                    self.failures, cause)
        # `==`, not `>=`: the stretch is announced once, not once per failure after it
        if self.failures == TICK_FAILURES:
            self.stretched = True
            LOG.warning('bloomberg ticks stretched to every %gs until one succeeds',
                        self.interval * TICK_STRETCH)

    def succeeded(self, outcome):
        if self.stretched:
            LOG.warning('bloomberg tick recovered - back to every %gs', self.interval)
        self.failures, self.stretched = 0, False
        LOG.debug('bloomberg tick landed in %ss',
                  outcome.get('stats', {}).get('Bloomberg', {}).get('seconds'))

    def beat(self):
        """One beat: skip if the last tick is still in flight, else judge it and submit the next.

        Judging at the TOP rather than after submitting is what keeps a beat a submission - the
        metronome never waits on a terminal, it only reads what the worker has already filed.
        """
        if self.pending_status() in ('queued', 'running'):
            LOG.debug('bloomberg tick skipped - the last one is still in flight')
            return
        settled = EXECUTOR.result(self.pending) if self.pending is not None else None
        # cleared BEFORE the submit, so a submit that refuses cannot leave a settled result to be
        # judged - and counted - a second time on the next beat
        self.pending = None
        if settled is not None:
            cause = self.cause(settled)
            if cause is None:
                self.succeeded(settled)
            else:
                self.failed(cause)
        marking({'actor': spine.hub()}, 'terminal_tick')
        self.pending = submit_bloomberg(self.scope, routine=True)['result_id']

    def run(self):
        while True:
            time.sleep(self.interval * (TICK_STRETCH if self.stretched else 1))
            try:
                self.beat()
            except Exception as error:
                # the thread outlives every beat: a book that went away, a terminal that did, a
                # bug in a fetch. `detail` is an HTTPException's message - the refusals the shared
                # seam already spells, in the wording a POST would have got back
                self.failed(getattr(error, 'detail', None) or error)

    def start(self):
        global TICKER
        TICKER = self
        threading.Thread(target=self.run, daemon=True).start()
        return self


class SolveJob:
    """A solve as ONE unit of queued work: the loop runs on the worker like any pricing, so it
    cannot interleave with other jobs, and its answer files under a result_id like any run. The
    loop itself is `derivus.solve_deal_field`, each iterate taking the calendar off one load of the
    book (`Context.reading`) - this only packages what came back, with the solved coordinates and
    the `deal` asked, the field set and its margin recorded (`structures.margined`), riding the
    run's own Stats."""

    def __init__(self, document, deal_path, solve, deal, margin=None):
        self.document, self.deal_path, self.solve = document, deal_path, solve
        self.deal, self.margin = deal, margin

    def run_job(self):
        solved, evaluations, residual, out = solve_deal_field(
            self.document, self.deal_path, reading=load(self.document).reading, **self.solve)
        answer = dict(self.solve, value=solved, evaluations=evaluations, residual=residual,
                      deal=structures.margined(dict(self.deal, **{self.solve['field']: solved}),
                                               self.margin))
        if self.margin:
            # the target as it was asked for, beside the number it was solved against
            answer['margin'] = self.margin
        out['Stats'] = dict(out.get('Stats', {}), Solved=answer)
        return None, out


@app.post('/book/solve', summary='Solve one field of a candidate deal to a target value')
def book_solve(request: dict):
    """The structuring verb: `{deal, field, target?, bounds?, tolerance?,
    calculation_overrides?}` finds the value of `deal[field]` at which the deal's own base
    valuation marks at `target` (default 0 - par), against the book's market data, on an
    in-memory copy - the file never moves. `field` is one the deal's type DECLARES and
    `bounds` a pair of numbers, both refused by name before anything prices.

    `target` is a number in the run's own reporting currency, or the money form
    `{'amount': 50000.0, 'currency': 'ZAR'}` - a sales margin as it was agreed - which crosses to
    that currency at the book's own spots and refuses 422 on a currency it carries no rate for.
    The deal here is the one the desk will BOOK, so a margin target marks it at PLUS the margin;
    the answer's `stats.Solved.margin` carries the amount as declared beside the number solved
    against.

    Not a calculation type: a root find over ordinary base valuations (brentq inside declared
    bounds, else a secant - exact in two pricings for a field the value is affine in). The
    candidate prices ALONE on the book's market data, since a deal's own base-valuation row does
    not depend on its siblings and a lone deal compiles faster per iterate. Answers
    `{result_id, status}`; the solved value, pricing count and residual arrive under the
    result's `stats.Solved`, and the result's tables are the run AT the solved value.

    THE CANDIDATE IS VALIDATED BEFORE IT QUEUES, through the seam a booking is refused at: one
    naming market data the book does not carry would load and be dropped by discovery on every
    iterate, and the loop would die reading a row the marks frame does not carry. It refuses 422
    in the booking's own words instead.
    """
    if 'deal' not in request:
        raise HTTPException(422, 'a solve names the deal it solves')
    document, etag = live_book().read()
    try:
        baseline = live_book().baseline(document, etag)
        job_children(document)[:] = []
        written, outcome = deal_edit(document, request['deal'], None, baseline)
    except ValueError as error:
        raise HTTPException(422, str(error))
    if not written:
        raise HTTPException(422, '; '.join(outcome['refused']))
    deal_path = outcome['deal_path']
    try:
        with_overrides(document, dict(request.get('calculation_overrides', {}),
                                      Object='BaseValuation'))
    except ValueError as error:
        raise HTTPException(422, str(error))
    solve = {key: request[key] for key in ('field', 'target', 'bounds', 'tolerance')
             if key in request}
    if 'field' not in solve:
        raise HTTPException(422, 'a solve names the field it moves')
    # a target stated as money crosses to the run's own currency here, so the loop below solves
    # against a number exactly as it always has
    margin = None
    if isinstance(solve.get('target'), dict):
        try:
            margin = structures.margin_value(document, solve['target'])
        except ValueError as error:
            raise HTTPException(422, str(error))
        solve['target'] = margin['value']
    # the identity is the request against this exact book state - the same solve twice is one run;
    # a solve is base valuations under the hood, so light to jump a draining recalc
    return queued(Job(content_hash({'book': etag, 'solve': solve, 'deal': request['deal'],
                                    'calculation': document['Calc']['Calculation']}),
                      SolveJob(document, deal_path, solve, request['deal'], margin), {},
                      spine.CURIOSITY,
                      actor=request.get('actor'), book=book_name(document)))


def quote_dir():
    """Where a pending trade waits for its approval: `DV_HOME/tmp`, created on first use.

    A quote is not a booking: `/book/structure` files the pending trade here under its `quote_id`
    and `/book/quote` books it from here, so the two desks meet in a FILE - and the file stays
    after the booking, being the audit trail of why the book carries what it carries.
    """
    return os.path.join(dv_home(), 'tmp')


#: What a values vector's file is called under `quote_dir`, after the `values_hash` it is kept by.
VALUES_SUFFIX = '.values'


def pinned_values(pending):
    """The values vector a pending quote pinned, as the canonical bytes its `values_hash` names:
    the file kept under that hash beside the pending files, or the vector on the pending file
    itself, where one was filed before vectors were kept apart."""
    pinned = pending['pinned']
    if 'values' in pinned:
        return spine.canonical(pinned['values'])
    with open(os.path.join(quote_dir(), pinned['values_hash'] + VALUES_SUFFIX), 'rb') as handle:
        return handle.read()


#: What a quote sheet IS on the wire, so a host offers it as the spreadsheet a client is sent.
QUOTE_SHEET_MIME = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'


def pending_quote(quote_id, suffix='.json'):
    """The file a quote id names under `DV_HOME/tmp`, refused by name where the id is not one or
    nothing stands under it. A quote id names a file in the desk's own tmp and NEVER a path out of
    it, which is what the basename check is."""
    if not quote_id:
        raise HTTPException(422, 'a quote is addressed by the quote_id it was filed under')
    if quote_id != os.path.basename(quote_id):
        raise HTTPException(422, '{!r} is not a quote id'.format(quote_id))
    path = os.path.join(quote_dir(), quote_id + suffix)
    if not os.path.isfile(path):
        raise unknown_quote(quote_id)
    return path


def unknown_quote(quote_id):
    """What an id the desk holds no quote under is refused with, and so a quote the seat reading
    is not shown."""
    return HTTPException(404, 'Unknown quote {} - this desk holds no quote under that id, or none '
                              'the seat asking is shown'.format(quote_id))


def book_quote_pending(quote_id):
    """The pending trade exactly as the runner filed it: the `quote` it answered with, the `deal`
    that books it, `quoted_at` and any pins - the two hashes and the board's age, the values vector
    itself kept apart under its hash (`pinned_values`). It stays after the approval, being the
    audit trail of why the book carries what it carries, so this reads a quote given and a quote
    booked alike. A file that will not read is refused by name."""
    with open(pending_quote(quote_id), encoding='utf-8') as handle:
        try:
            return json.load(handle)
        except ValueError as error:
            raise HTTPException(422, 'quote {} cannot be read - the file it was filed in is not '
                                     'whole ({}) - so it can be neither shown nor accepted: '
                                     'quote again'.format(quote_id, error))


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


def standing(pending, read):
    """Where a quote stands at a `quote_read`: `{stands, firm_until}` - `booked` or `accepted` as
    the acceptance wrote them, `refused` where the book's policy will not read, else its
    `firmness`, with the stamp its window closes at."""
    word, until, _ = firmness(pending, read)
    held = ('booked' if pending.get('booked') else 'accepted' if pending.get('accepted')
            else 'refused' if read['policy_refused'] else None)
    return {'stands': held or word, 'firm_until': None if held else until}


#: What a read of the desk's quotes says beside them (`quote_read`).
QUOTE_READ = [
    F('as_of', 'Text', default=REQUIRED,
      description="When this read was answered, on the service's clock, which where each quote "
                  'stands is measured to'),
    F('firm_seconds', 'Integer', default=REQUIRED,
      description="How long a quote stays firm under the book's quote policy now, in seconds, "
                  'blank where it declares no window'),
    F('policy_refused', 'Text', default=REQUIRED,
      description="Why the book's quote policy will not read, blank where it reads")]

#: Where a quote stands at the read that carried it (`standing`).
STANDS = [
    F('stands', 'Text', default=REQUIRED,
      values=['booked', 'accepted', 'refused', 'firm', 'lapsed', 'quoted'],
      description='Where the quote stands: booked, its trade is in the book; accepted, the client '
                  "took it and no tier admitted the fill; refused, the book's quote policy will "
                  'not read; firm, inside its window; lapsed, past it; quoted, no window is '
                  'declared'),
    F('firm_until', 'Text', default=REQUIRED,
      description='When the firm window closes, blank where the quote is held, no window is '
                  'declared or it has no stamp')]

#: An acceptance as filed: where the quote landed on the record and the ticket it books.
ACCEPTED = F('accepted', 'Container', convention=True,
             description='The acceptance on the record, once one is filed', sub_fields=[
                 F('lsn', 'Integer', default=REQUIRED,
                   description="The record's position of the accepted quote"),
                 F('ticket', 'Text', default=REQUIRED,
                   description='The ticket the booking carries, which an approval signs')])

#: When a quote was given, and by whom.
QUOTED = [F('quoted_at', 'Text', default=REQUIRED,
            description="When the quote was given, on the service's clock"),
          F('quoted_by', 'Text', default=REQUIRED,
            description='The seat that asked for the quote, blank where none was named')]


class PendingQuote(Answer):
    """`GET /book/quote/{quote_id}`: the pending trade filed under a quote, and where it stands."""
    fields = [
        F('quote', 'Container', sub_fields=structures.Quote.fields,
          description='The quote as it was given'),
        F('deal', 'Container', default=REQUIRED,
          description="The structure as the client's paper, which an acceptance books the mirror "
                      'of'),
        F('terms', 'Text', default=REQUIRED,
          description='The hash of what an acceptance books - the trade, its netting set and the '
                      'spot models it adds to the book'),
        F('request', 'Text', convention=True,
          description="The client's request as relayed, on a desk keeping a record"),
        F('portfolio', 'Text', convention=True,
          description="The node of the book's tree the trade books into, on a desk keeping a "
                      'record'),
        F('pinned', 'Container', convention=True,
          description='The book plan and market values the quote was struck on, on a desk keeping '
                      'a record'),
        ACCEPTED,
        F('booked', 'Container', convention=True,
          description='Where the trade was booked, once it is', sub_fields=[
              F('lsn', 'Integer', default=REQUIRED,
                description="The record's position of the fill, blank on a desk keeping no "
                            'record'),
              F('deal_path', 'Text', default=REQUIRED,
                description='Where the book file holds the trade')])] + QUOTED + QUOTE_READ + STANDS


class QuoteGiven(Answer):
    """One quote the desk has given, as the list of quotes reads it."""
    fields = [
        F('quote_id', 'Text', default=REQUIRED,
          description='The identifier the quote is filed under'),
        F('unreadable', 'Text', convention=True,
          description="Why the quote's file will not read, beside which nothing else is told"),
        F('structure', 'Text', convention=True, description='The structure quoted'),
        F('variation', 'Text', convention=True,
          description='Which way the structure is dealt, blank where it is dealt one way'),
        F('netting_set', 'Text', convention=True,
          description="The client's netting set the trade books into"),
        F('net', 'Float', convention=True,
          description="The quote's net in its currency, as the quote itself states it"),
        F('currency', 'Text', convention=True, description="The quote's currency"),
        F('portfolio', 'Text', convention=True,
          description="The node of the book's tree the trade books into, blank on a desk keeping "
                      'no record'),
        ACCEPTED,
        F('booked', 'Container', convention=True,
          description='Where the trade was booked, blank where it is not', sub_fields=[
              F('lsn', 'Integer', default=REQUIRED,
                description="The record's position of the fill, blank on a desk keeping no "
                            'record'),
              F('deal_path', 'Text', default=REQUIRED,
                description='Where the book file holds the trade'),
              F('reference', 'Text', convention=True,
                description="The booked trade's reference")])] + [
        F(f.key, f.type, convention=True, values=f.values, description=f.description)
        for f in QUOTED + STANDS]


class QuotesView(Answer):
    """`GET /book/quotes`: every quote the desk has given, newest first."""
    fields = QUOTE_READ + [F('quotes', 'Table', sub_fields=QuoteGiven.fields,
                             description='Every quote given, newest first')]


@app.get('/book/quote/{quote_id}', summary='The pending trade filed under a quote id')
def book_quote_shown(quote_id: str, actor: str = None):
    """`shown_quote`, with where it stands at this read (`standing`) beside the read's own
    `as_of`, `firm_seconds` and `policy_refused` (`quote_read`)."""
    read, pending = quote_read(), shown_quote(quote_id, actor)
    return dict(pending, **read, **standing(pending, read))


@app.get('/book/quotes', summary='Every quote the desk has given, newest first')
def book_quotes(actor: str = None):
    """`{as_of, firm_seconds, policy_refused, quotes}` (`quote_read`) - one row per pending file
    under `DV_HOME/tmp`, newest first: its `quote_id`, the `structure` and the `variation` it was
    dealt as, the client's `netting_set`, the `net` in its `currency`, `quoted_at` and
    `quoted_by`, the `portfolio` it books at, `accepted` and `booked` as the acceptance wrote them,
    both null while it is only quoted, `booked` also naming the `reference` of the deal it booked,
    which a path a node ahead of it moves does not - and where it stands at this read, `stands` and
    `firm_until` (`standing`). A file that will not read is its `quote_id` and the sentence why,
    `unreadable`. `actor` is the seat reading, which is shown the quotes `quotes_shown` shows it."""
    live, read, directory, shown = live_book(), quote_read(), quote_dir(), quotes_shown(actor)
    paths = [os.path.join(directory, name) for name in (
        os.listdir(directory) if os.path.isdir(directory) else ()) if name.endswith('.json')]
    live.quotes = {path: quote_row(path, live.quotes.get(path)) for path in paths}
    rows = [row if 'unreadable' in row else dict(row, **standing(row, read))
            for _, row in live.quotes.values() if shown(row)]
    # newest first by the instant given, an unstamped one last: a stamp carries its own offset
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
    quoted, booked = pending.get('quote') or {}, pending.get('booked')
    return stamp, dict(
        quote_id=quote_id,
        **{key: quoted.get(key) for key in ('structure', 'variation', 'netting_set', 'net',
                                            'currency')},
        **{key: pending.get(key) for key in ('quoted_at', 'quoted_by', 'portfolio', 'accepted')},
        booked=booked and dict(booked, reference=pending['deal']['Reference']))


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


def quote_age(stamp, until=None):
    """How many seconds passed between `stamp` and `until` - now, where none is named - or None
    where there is nothing readable to measure: a pending file from before quotes were stamped, or
    a stamp that will not parse. None is not zero: an age nobody can establish is not an age inside
    a window. A stamp carrying no zone reads as UTC."""
    if not stamp:
        return None
    try:
        given = datetime.datetime.fromisoformat(stamp)
        ended = datetime.datetime.now(datetime.timezone.utc) if until is None \
            else datetime.datetime.fromisoformat(until)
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
    """How old the OLDEST stamped quote row of this book was at `quoted_at`, in seconds, or None
    where no row carries a stamp.

    The staleness a booking asks about is the BOARD's, so it is the oldest pillar rather than the
    latest: a surface refreshed at one expiry and dead at another is as old as its deadest row. And
    it is EVERY clock the board carries, quote rows and the surfaces a bootstrap wrote alike, which
    is `schema.quote_stamps` - the one projection `values_hash` also takes the identity by, so a
    book has an age for the same reason it has an identity.
    """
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
    """What the RECORD asks before a quote is booked: the verdict, or None where there is nothing
    to ask.

    Two answers refuse and one reports. The PLAN is an equality - the marginal charge was solved
    against a portfolio that has since moved, so the residual this trade would leave is not the one
    that was priced - unless the desk `held` the quote inside its `Quote Policy.firm_seconds`, where
    a moved book is read as a moved market. The PILLAR is a window the desk declared, read against
    the age of the board the quote was STRUCK on. The MARKET is a reading: the board moves between a
    quote and the client's word, and what the booking owes a reader is which market it was struck
    on and which one it lands in - never a refusal, the firm window bounding it.
    """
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


class StructureJob:
    """A structured quote as ONE unit of queued work: the recipe's solves run on the worker like
    any pricing, and the pending trade is filed before the answer is published.

    `derivus.structures` is imported INSIDE `run_job`, the way `BloombergJob` reaches its own
    package. The sheet writer is reached the same way and is genuinely optional - `xlsxwriter` is
    the `quote` extra, and a desk without it gets the quote with `files['sheet_note']` saying what
    it lacks rather than a refusal. The outcome rides the run's Stats under `Quote`.

    THE DOCUMENT TRAVELS WHOLE, which is what lets the quote read its own mandate: the book's
    `Quote Policy` block rides the copy the legs price against, so the risk-impact half is a
    property of the BOOK rather than of the service.

    THE SPOT IS LIVE. `patch_live_spot` puts this workstation's terminal spot onto THIS job's copy
    before the recipe runs; the surface and curves stay the book's, the cadence owning those. The
    book file is untouched either way and the outcome's `spot` block says which market was used.

    THE QUOTE IS FOR SOMEONE. `netting_set` names the client's `NettingCollateralSet` and travels
    into `structures.quote`, which checks it before pricing anything; the pending file carries it
    and `/book/quote` books the mirror under that node. `quoted_at` is written beside the outcome,
    the writer being the only thing that knows the clock the acceptance's window is measured against.

    A QUOTE RECORDS NOTHING. A desk quotes fifteen times a day and cares about the one that comes
    back, so this lane is CURIOSITY and the record does not move: the fourteen others die in
    `DV_HOME/tmp` and the one the client accepts is filed by `/book/quote`, from this file. Under a
    home the pending file therefore carries everything that acceptance will file - the book's two
    hashes and the values vector behind them, how old the board was, the `portfolio` it books into
    and what the client asked. On every desk it says who quoted it, `quoted_by`, and pins the
    `terms` the acceptance books (`quoted_terms`).
    """

    def __init__(self, document, structure, params, netting_set=None, request=None, margin=None,
                 actor=None, portfolio=None):
        self.document, self.structure, self.params = document, structure, params
        self.netting_set, self.request, self.margin = netting_set, request, margin
        self.actor, self.portfolio = actor, portfolio

    def pinned(self, quoted_at, context):
        """What the acceptance will file, or None with no home: the book's two hashes, the values
        vector behind them and the board's age.

        Read off `context`, the book loaded at the TOP of the run, because `patch_live_spot` is
        about to move this copy's spot: pinning after it would pin a market that exists only inside
        this quote, and what a booking asks is whether the BOOK's market and plan have moved.
        """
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
        # the book loaded before the live spot moves this copy's market: its own pins, and the
        # calendar every load of the quote takes (`Context.reading`)
        context = load(self.document)
        pinned = self.pinned(quoted_at, context)
        # the live spot lands BEFORE anything is priced, so `engine_spot`, every solve bracket and
        # every leg - and the sheet written from this same document - read one market
        spot_source = patch_live_spot(self.document, self.params)
        # the BOOK a risk-impact step reads is the book as it prices; the pins above and the ticket
        # below are the file's, which is what the acceptance re-derives them from
        outcome = structures.quote(priced(self.document, 'BaseValuation'), self.structure,
                                   self.params, spot_source, self.netting_set, self.margin,
                                   live_book().vol_risk_cache, context.reading)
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
    """`{structure: name, params: {...}, netting_set?, margin?, portfolio?}` - the sales verb: a
    structure named the way a desk names it, its parameters in MARKET terms, and back comes the
    whole quote with every leg priced and the solved ones solved.

    `margin` is what the desk charges - `{'amount': 50000.0, 'currency': 'ZAR'}`, money in whatever
    currency it was agreed in. It converts to the book's pricing currency at the book's own spots
    and is charged by moving the coordinate the recipe solves, so the quote comes back netting
    MINUS the margin on the client's paper and the booked mirror marks the bank at plus it. A
    currency the book carries no rate for refuses 422 HERE, naming it, with the client still on the
    phone. Left out, the quote is the zero-cost one it always was.

    The recipe runs against the book's market data on an in-memory copy - the book file never
    moves, a quote not being a trade. The SPOT on that copy is this workstation's live one when the
    terminal is up and the book's last ticked one with a named reason when it is not; the surface
    and curves are always the book's, and the outcome's `spot` block says which. What it DOES write
    is the pending trade: `DV_HOME/tmp/<quote_id>.json` carries the quote, the composed deal,
    `quoted_at` and `quoted_by`, the `actor` named, with a `.xlsx` sheet beside it when the `quote`
    extra is installed.

    `netting_set` is WHO the quote is for: the Reference of a `NettingCollateralSet` already in the
    book. Checked HERE against the book as it stands, and an unknown one refuses 422 naming the
    sets the book holds, so a salesperson finds out with the client still on the phone. Omitting it
    books the approval at the root. `portfolio` is where the trade books once accepted - a path
    under the book, the book itself by default - stated HERE, with the price.

    Answers `{result_id, status}` like `/execute`; the outcome arrives under `stats.Quote`. The id
    names the ACT rather than the numbers, so two identical asks are two quotes.

    THE LANE IS CURIOSITY AND THE RECORD DOES NOT MOVE. A desk quotes fifteen times a day and cares
    about the one that comes back, so nothing is filed here: the quote is recorded when the client
    ACCEPTS it, by `/book/quote`, out of this pending file, and the ones nobody accepts die in
    `DV_HOME/tmp`. Under a home the file therefore carries what that acceptance will file - the
    book's two hashes and the values vector behind them, how old the board was when the price was
    given and the relayed client `request`.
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
    try:
        # a client's declared agreement brings its set, as the acceptance will splice it
        materialised(document, netting_set)
        structures.check_netting_set(document, netting_set)
        structures.margin_value(document, margin)
        portfolio = placed(request.get('portfolio'), book_name(document))
    except ValueError as error:
        raise HTTPException(422, str(error))
    # a quote is an ACT, not a function of the book: asking twice is two quotes, both filed
    result_id = content_hash({'book': etag, 'structure': structure, 'params': params,
                              'netting_set': netting_set, 'margin': margin,
                              'at': time.perf_counter()})
    # the seat is resolved HERE, where a request's token is: the worker thread carries none
    seat = spine.actor(request.get('actor')) if spine.configured() else request.get('actor')
    # base valuations under the hood, so a salesperson's ask jumps every XVA set still waiting
    return queued(Job(result_id, StructureJob(document, structure, params, netting_set,
                                              request.get('request'), margin, seat, portfolio), {},
                      spine.CURIOSITY, actor=seat, book=book_name(document)))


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
    """`{quote_id, actor?}` - THE ACCEPTANCE: the client took the price, so the quote is recorded
    and the trade is booked, where the quote said - a `portfolio` posted here is refused by name.
    The pending trade is read back from `DV_HOME/tmp/<quote_id>.json` and its deal goes through
    `deal_edit`, the same validate-before-write seam `/book/deals` books through: one atomic write,
    and a refusal that writes nothing and reads `{written: False, refused: [...]}` in the identical
    wording.

    The validation is against the book as it is NOW: a booking is refused on what it would land in.
    The file is not deleted - what was quoted, at what market, is why the book carries what it
    carries.

    What books is the MIRROR of the pending deal, `structures.mirror` being the verb the
    risk-impact step also prices through, so the risk measured and the trade booked cannot disagree
    by a sign. The file keeps the client frame it was quoted in.

    WHERE it books is the quote's own `netting_set`, through `deal_edit`'s `parent_reference`, so a
    client's trade lands inside the subtree its CVA is projected over. A quote that named no set
    books at the root; a set that has been closed refuses in `splice_deal`'s own wording.

    THE MODEL BOOKS WITH THE TRADE. A quote may have priced its legs under a spot model the book's
    `Valuation Configuration` does not name, and that copy is thrown away when the quote is
    answered - so the pending file records the pin and it is merged HERE, inside the same edit
    closure the deal is spliced by. The quote's `terms` pin carries it with the deal, and a pin
    whose parameters the book no longer carries REFUSES 422 in `pin_models`' own words
    before anything appends, rather than booking a switch that would skip the deal at the next
    valuation.

    A QUOTE IS FIRM FOR A WINDOW. Where the BOOK declares a `Quote Policy`, `firm_seconds` is how
    long an acceptance may stand on the price given, and an older quote is refused 422 naming its
    age, the window and the remedy. No policy holds every quote bookable for ever. A pending file
    carrying no `quoted_at` is treated as AGED: an unknown age is not an age inside the window.

    A QUOTE BOOKS ONCE, ON EITHER DESK. The acceptance writes `booked {lsn, deal_path}` onto the
    pending file in the same act as `accepted`, `lsn` null where nothing is recorded, and reads it
    again under the book lock, so a second acceptance - sent after or racing this one - answers
    `{written: false, booked}` naming where the trade landed rather than booking it again.

    A QUOTE BOOKS ITS OWN TERMS. The pending file pins `terms` (`quoted_terms`): the mirror, the
    netting set and the model pin it books. They are compared before anything books, on every desk
    and whatever the book did since, and an edited file refuses 422 - as does a file filed before
    the pin, which cannot show it says what was quoted, and one struck before a quote stated the
    `premium` the client pays: re-quote.

    UNDER A SPINE HOME, TWO MORE CHECKS AND ONE READING, in order and all of them before anything
    appends: the PLAN the charge was solved against, refused where the book has moved under it and
    the book declares no firm window; the PILLAR age of the board the quote was struck on, refused
    where a declared `pillar_seconds` says it was already too old; and the MARKET, which is
    REPORTED as `{pinned, current, moved}` and never refused - the board moves between a quote and
    the client's word, and the desk's own window is the promise that bounds it. A BOOK MOVE IS A
    MARKET MOVE inside that window: the quote books as priced and `firmness.plan` says the plan it
    was priced on and the one it lands in, as `quote_filed`'s `plan_hash` and ticket do. The price
    of this promise grows with the book and with how fast the market moves, and the firm window is
    where the desk bounds it. ALL THREE ARE READ INSIDE THE EDIT CLOSURE, against the document the
    trade lands in: the closure reads under the book lock and the read above it does not, so a
    check taken up there would be a statement about a book nobody booked into.

    Then ONE ACT of the writer (`spine.routed`): `quote_filed` under the ACCEPTOR's seat and the
    fill's own ticket, the tier step where a `tiers` policy is in force, the `fill` under the quote
    id as its execution reference at the `portfolio` the quote stated, its premium settling on the
    pair's spot date (`spot_day`), and last the book file. The
    acceptance is a FACT whatever the tier then says, so a ticket no tier admits still answers
    `accepted` and leaves the file untouched, and a four-eyes tier books the trade PENDING. THE
    WHOLE ACT RUNS UNDER THE BOOK LOCK (`Book.transact`), because an edit that appends before it
    writes may not be re-run: a redo caused by another host's booking would meet the plan check the
    first pass passed and leave the record holding a trade the file never took. Another write
    waits out the acceptance instead.

    A TIER REFUSAL WEARS THE VALIDATION REFUSAL'S SHAPE - `{written: false, refused: [...]}` - and
    the two are told apart by `accepted`: a validation refusal touched nothing, while a ticket no
    tier admits is a price the client took that the desk's own policy will not book.
    """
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
        return landed

    # the window is read off the BOOK as it stands now, not off the quote: the mandate is the
    # desk's, and it is about the QUOTE rather than about the book the trade lands in
    read = quote_read()
    if read['policy_refused']:
        raise HTTPException(422, read['policy_refused'])
    (word, _, age), firm = firmness(pending, read), read['firm_seconds']
    if word == 'lapsed' and age is None:
        raise HTTPException(422, 'quote {} carries no quoted_at - it was filed before quotes '
                                 'were stamped, so its age cannot be established, and an '
                                 'unknown age is not an age inside a window: {} holds a quote '
                                 'firm for {:.0f}s - re-quote: the market has had an unknown '
                                 'number of seconds to move'.format(
                                     quote_id, structures.Structure.POLICY.name, firm))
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
    if terms != pending.get('terms'):
        raise HTTPException(422, 'quote {} pinned the terms {} and its file now books {} - the '
                                 'file no longer says what was quoted, so nothing is booked from '
                                 'it: re-quote'.format(quote_id, pending.get('terms'), terms))
    if 'premium' not in quoted:
        raise HTTPException(422, 'quote {} was struck before a quote stated what the client pays, '
                                 'so nothing is booked from it: re-quote'.format(quote_id))

    def accept(book, etag):
        # read again under the book lock: an acceptance landing since the read above is answered
        landed = booked_already(book_quote_pending(quote_id), quote_id)
        if landed:
            return False, landed
        # the baseline before the client's declared set is spliced, as a booking takes it; the
        # record's questions are asked of the document THIS write lands in, never of the read
        # above: this runs under the book lock and that read did not
        baseline = live_book().baseline(book, etag)
        materialised(book, parent)
        # a declared window not refused above holds the quote firm
        verdict = check_pins(pending, book, quote_id, firm is not None)
        # no _validated: the model pin edits the book after the verdict, so the verdict is not its
        written, outcome = quote_edit(book, pending, baseline)
        if not written:
            return False, outcome
        price, currency = mirror_price(pending['quote'])
        if verdict is None:
            filled = spine_fill(book, outcome['deal_path'], MIRROR_AS_WRITTEN, quote_id,
                                request.get('actor'), price=price, price_currency=currency)
            pending_written(path, pending, booked={'lsn': (filled.get('recorded') or {}).get(
                'lsn'), 'deal_path': outcome['deal_path']})
            return True, dict(outcome, **filled)
        context = load(book)
        plan = context.plan_hash()
        # ONE ACT: the acceptance is a fact whatever the tier then says, so the quote is filed
        # first and stands where the fill does not follow
        filled = spine_fill(
            book, outcome['deal_path'], MIRROR_AS_WRITTEN, quote_id, request.get('actor'),
            portfolio=pending.get('portfolio'), price=price, price_currency=currency, plan=plan,
            value_date=spot_day(book, context, quoted['params']['pair']),
            terms=ticket_terms(book, pending['deal'], pending['pinned']['values_hash']),
            quote={'quote_id': quote_id, 'structure': quoted['structure'],
                   'plan_hash': pending['pinned']['plan_hash'],
                   'values': pinned_values(pending),
                   'solved': solved_coordinates(quoted['legs']), 'edge': quoted['edge'],
                   'request': pending.get('request')})
        recorded = {'accepted': {'lsn': filled.pop('accepted')['lsn'], 'ticket': filled['ticket']},
                    'firmness': verdict, 'market': verdict['market']}
        if 'refused' in filled:
            pending_written(path, pending, accepted=recorded['accepted'])
            return False, dict(recorded, written=False, **filled)
        pending_written(path, pending, accepted=recorded['accepted'], booked={
            'lsn': filled['recorded']['lsn'], 'deal_path': outcome['deal_path']})
        return True, dict(recorded, **outcome, **filled)

    try:
        # `transact`, not `mutate`: this edit appends before it writes, and a redo would leave the
        # record holding a quote and a fill for a write that lost the race
        return live.transact(accept)
    except ValueError as error:
        raise HTTPException(422, str(error))


def filed_at(placed):
    """The node a verdict on a ticket is filed at: the deepest holding every row it is `placed` in -
    the positions carrying it, else the quote that minted it."""
    return spine.package().capability.deepest(
        [row.get('portfolio') or row['book'] for row in placed])


def decided(request, verb):
    """One verdict filed over a ticket, where the trade carrying it books: `{recorded: {lsn},
    ticket, portfolio, status}`.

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

    A seat the capabilities document does not scope for `approve` at that node is refused in the
    record's own words with the denial landed; under four eyes the booker's own approval is filed
    and clears nothing. Signing twice is one fact.
    """
    return decided(request, lambda ticket, body, book, portfolio: spine.approve(
        ticket, actor_name=body.get('actor'), book_name=book, portfolio=portfolio))


@app.post('/book/reject', summary='Refuse a ticket, with the reason on the row')
def book_reject(request: dict):
    """`{ticket | quote_id, reason, actor}` - reject the ticket a booking carries, filed where
    `approve` is. A verdict is never withdrawn, so what stands is what was filed LAST, and the
    reason is required. A rejected trade STANDS - it happened - reading `rejected` until it is
    closed out; the worklist names it.
    """
    return decided(request, lambda ticket, body, book, portfolio: spine.reject(
        ticket, body.get('reason'), actor_name=body.get('actor'), book_name=book,
        portfolio=portfolio))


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
#: imports declare stands - the section of `mapping` a front end reads an answer's keys from,
#: judged as every other store is.
mapping['Answer'] = {'types': emit_answers(Answer)}
refuse_undeclared({'Answer': mapping['Answer']})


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

    uvicorn.run(app, host=args.bind, port=args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
