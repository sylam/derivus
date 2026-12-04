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
import contextvars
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
    where a book is served, loaded on `context` where one is handed (`spine.reading`). Cached
    pickled on `Book.markets` under `stamp` (or `market_key(document)` when no custom `context`
    is handed) and unpickled into a copy of the reader's own."""
    if BOOK is None or (context is not None and stamp is None):
        return structures.market_of(document, BOOK and BOOK.parses, context)
    stamp = stamp or market_key(document)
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
        return None if kept is None else deepcopy(kept)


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
    which a reader is admitted by (`kept_result`). It also keeps the xVA tab's long-lived context
    (`session_for`), which its worker alone touches.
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
        stated = dict(document['Calc']['MergeMarketData'].get('ExplicitMarketData') or {})
        stated['Price Factors'] = sorted(stated.get('Price Factors') or {})
        key = (files, content_hash(stated))
        if key != self.keyed:
            self.session, self.keyed = Context(), key
        return self.session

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
        # each file the book names parsed once per content, for every context a request builds
        # over it (`load`): the newest of the market data and the calendar and the ones before
        self.parses = utils.LRUCache(4)
        # the market a document prices on by `market_key`, pickled as the parses are, what netting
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
        if key == self._cache[0] and self._cache[1] >= ticked(key[0]):
            return self._cache[2]
        for attempt in range(READS):
            try:
                text = self.text(self.path)
                if text != self._cache[3]:
                    # the parse is the check a save caught in flight fails, and the next read's
                    document = json.loads(text)
                    self._named, self._fresh = self.facts(document), (text, document)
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
        if not write:
            return dict(outcome, written=False, etag=etag)
        if spine.configured():
            # a market write files its trail, and answers where it stands as a declaration does
            trail = trailed(MARKING.get(), self._cache[3], document)
            outcome = dict(outcome, recorded={'lsn': trail['lsn']}) if trail else outcome
            # the pin is a SIBLING of `Calc`: the engine reads `Calc` alone and the plan hash is
            # taken of its params and deals, so nothing written here can move a plan
            document[SPINE_PIN] = spine.pin()
        text = json.dumps(document, indent=sniff_indent(self._cache[3]))
        write_file(self.path, text)
        # no stamp: the next read takes this text's stamp off the file, and a write after it
        self._cache, self._named = (None, 0, content_hash(text), text), self.facts(document)
        self._verdict = (self._cache[2], validated) if validated is not None else (None, None)
        return dict(outcome, written=True, etag=self._cache[2])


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


class ResultJob(Answer):
    """`GET /results/{result_id}/job`: the job documents a run of the book loaded, standing
    alone."""
    fields = [
        F('result_id', 'Text',
          description="The identifier the run's numbers are filed under"),
        F('jobs', 'Table',
          description='Each job document the run loaded, in the order it ran them, its market data '
                      "file read in, so that alone in the engine it prices the run's numbers")]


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
    'amend', deal_path, fields}` or `{action: 'delete', deal_path}`, with `reference?` naming the
    deal the client read at `deal_path`: one deal or a container with its `Children` booked, a
    node the file holds taken on, `fields` merged into a deal, or a deal removed - validated whole
    and written only where nothing is newly said (`deal_verdict`), answering a `Booking`. A refusal
    answers `{written: false, refused}` and touches nothing.

    Under a spine home an `add` or a `fill` files a ticketed `fill` and an `amend` a restrike
    before the file is written, under the book lock (`Book.transact`), the answer carrying it under
    `recorded`, `ticket` and the `tier` it was routed to; `quantity` and `execution_reference` are
    required, and `agreement`, `portfolio`, `price`, `price_currency` and `value_date` say where and
    at what. A trade or a restrike sent again answers `{written: false, booked: {lsn, deal_path}}`;
    one no tier admits writes nothing. A `fill` answers 404 without a home. Refused by name: a
    missing quantity, execution reference or counterparty, a field the deal's type does not
    declare, a leg booked into a structure held whole, and a `deal_path` no longer holding
    `reference` (spine.md's booking); a seat holding the act's verb nowhere before any (`seated`).
    """
    action = request.get('action', 'add')
    if action not in ('add', 'fill', 'amend', 'delete'):
        raise HTTPException(422, 'action must be add, fill, amend or delete, not {!r}'.format(
            action))
    if action != 'delete':
        seated('amendment' if action == 'amend' else 'fill', request.get('actor'))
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
            declared = declared_fields(deal_class(named))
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
            written, outcome, context = deal_verdict(
                document, [node['Instrument']['.Deal'].get('Reference')], request['deal_path'],
                baseline)
            if not written or not spine.configured():
                return written, dict(outcome, _validated=outcome['validate'])
            # a restrike is a trade: ticketed over the plan the book has WITH it, and routed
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
            outcome, context = {'written': True, 'deal_path': request['deal_path']}, load(document)
        else:
            # taken before the agreement's set is spliced, so what the set wants is newly said
            baseline = live_book().baseline(document, etag)
            parent, agreement = request.get('parent_reference'), request.get('agreement')
            if agreement is not None and materialised(document, agreement):
                parent = parent or agreement
            written, outcome, context = deal_edit(document, request['deal'], parent, baseline)
            if not written:
                return False, outcome
            outcome = dict(outcome, _validated=outcome['validate'])
            if not spine.configured():
                return True, outcome
        # the ticket is over the plan the book has WITH this booking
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
    with refusals():
        return (live.transact if spine.configured() else live.mutate)(edit)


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
            materialised(document, parent)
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
        contexts += [beside(run, job) for job in jobs[1:]]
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
        F('reference', 'Text', description="The node's reference in the book"),
        F('deal_path', 'Text',
          description='Where the node sits in the book file, blank where its reference is not '
                      'unique in the book'),
        F('value', 'Float',
          description="The node's value to the bank in the book's report currency at the book's "
                      'date, positive where the counterparty owes the bank, a netting set\'s being '
                      'the sum of its trades before any collateral; a premium the record holds as '
                      "due and cash dated before the book's date are not in it, settled or not - "
                      "the day's result, premiums in, is read on the P&L to now")]


class FactorRisk(Answer):
    """One point of one price factor in the consolidated risk."""
    fields = [
        F('factor', 'Text', description='The price factor'),
        F('tenor', 'Table', default=None,
          description='The coordinates of the point on the factor, absent on a factor with none '
                      'such as a spot'),
        F('value', 'Float',
          description="The change in the whole book's value per unit change of the factor at the "
                      'point, in the report currency'),
        F('level', 'Float',
          description="The factor's own level at the point: a spot, a rate, a volatility"),
        F('risk', 'Float',
          description="The change in the book's value, in the report currency, for an up move of "
                      'the factor by the step the risk is read per'),
        F('per', 'Text',
          values=['per 1%', 'per bp', 'per vol point', 'per 1% of hazard', 'per unit'],
          description='The step the risk is read per: per 1% a relative move of one percent, per bp '
                      'one basis point, per vol point one volatility point, per 1% of hazard one '
                      'percent of the hazard rate, and per unit one unit of the factor as stored')]


class QuoteRisk(Answer):
    """One market quote in the consolidated risk."""
    fields = [
        F('block', 'Text',
          description='The market prices block the quote belongs to'),
        F('quote', 'Text', description="The quote's label within its block"),
        F('value', 'Float',
          description="The change in the book's value per unit change of the quote as quoted, "
                      'through the calibration that builds the factor from it, in the report '
                      'currency'),
        F('level', 'Float', description='The quote as quoted'),
        F('risk', 'Float',
          description="The change in the book's value, in the report currency, for a move of the "
                      'quote by the step the risk is read per'),
        F('per', 'Text', values=['per vol point', 'per unit'],
          description='The step the risk is read per: per vol point for a volatility quote, per '
                      'unit of the quote as quoted for any other')]


class PairRisk(Answer):
    """One FX spot in the consolidated risk, read on its pair as the market quotes it."""
    fields = [
        F('pair', 'Text',
          description="The pair as the market quotes it, its base currency first as the market's "
                      'vol surfaces order the two, blank where none orders them'),
        F('factor', 'Text',
          description="The price factor the pair is read off, a currency priced in the book's base"),
        F('level', 'Float',
          description="The pair's spot as the market quotes it, which is how a seat reads the live "
                      "spot, the factor's own level where no pair is known"),
        F('value', 'Float',
          description="The change in the whole book's value per unit change of the level, in the "
                      'report currency'),
        F('risk', 'Float',
          description="The delta: the change in the book's value, in the report currency, for an "
                      'up move of the level by 1%'),
        F('per', 'Text', values=['per 1%'], description='The step the delta is read per'),
        F('spot_date', 'Text',
          description="The pair's spot date off the book's day, the day an accepted quote's "
                      'premium on it settles and an unwind of a trade on it settles by default, '
                      'blank where no pair is known')]


class SurfaceVega(Answer):
    """One vol surface's vega at one expiry in the consolidated risk."""
    fields = [
        F('surface', 'Text', description='The vol surface price factor'),
        F('expiry', 'Float', description='The expiry, in years from the book\'s date'),
        F('vega', 'Float',
          description="The change in the book's value, in the report currency, for every node of "
                      'the surface at the expiry moved up one vol point together')]


class PositionMark(Answer):
    """One position's share of the mark of the node that prices it."""
    fields = [
        F('deal_path', 'Text',
          description='The node of the book file that prices the position'),
        F('portfolio', 'Text',
          description="The node of the book's tree the position sits in"),
        F('agreement', 'Text',
          description='The agreement, or else the netting set, the position sits under'),
        F('quantity', 'Float',
          description="The position in units of the trade's terms as written, positive where the "
                      'bank holds the terms as written and negative where it holds the other side'),
        F('unit', 'Float',
          description="The value of one unit of the terms, the node's value shared over every "
                      'position held in it, in the report currency, blank where it has none'),
        F('value', 'Float',
          description="The position's share of the node's value, its quantity times the unit, in "
                      'the report currency, blank where the node has no value or its positions net '
                      'to nothing')]


class RiskView(Answer):
    """`GET /book/risk`: the whole book's value and first-order risk, every counterparty at once."""
    fields = [
        F('as_of', 'Text',
          description="When the risk run was computed, on the service's clock, a read answered "
                      "from a stored run keeping that run's time"),
        F('etag', 'Text',
          description="The hash of everything the risk run read, not the book file's own hash"),
        F('currency', 'Text',
          description="The book's report currency, which every value and risk of the read is "
                      'stated in'),
        F('mtm', 'Float',
          description="The book's value to the bank, the sum of the top-level nodes' values"),
        F('per_deal', 'Table', parts=DealMark,
          description="One row per top-level node of the book, each netting set and structure "
                      'once with its net value'),
        F('in_sets', 'Table', parts=DealMark,
          description="Each trade a top-level netting set holds, already inside its set's value "
                      'and never to be added to it'),
        F('per_position', 'Table', parts=PositionMark,
          description='Each position the asking seat is shown on a priced node, none where no '
                      'record is kept'),
        F('greeks', 'Table', parts=FactorRisk,
          description="The book's first-order sensitivity to each point of each price factor"),
        F('quotes', 'Table', parts=QuoteRisk,
          description="The book's first-order sensitivity to each market quote its factors are "
                      'built from'),
        F('quoted', 'Table',
          description='The price factors the quotes stand for, whose sensitivities are among the '
                      "greeks too and are never added to the quotes' sensitivities"),
        F('quote_note', 'Text',
          description='Why some quote blocks were read on their factors rather than their quotes, '
                      'blank where every block reached the risk'),
        F('pairs', 'Table', parts=PairRisk,
          description='Each FX spot the book is sensitive to, on its pair as the market quotes it'),
        F('vegas', 'Table', parts=SurfaceVega,
          description='Each vol surface on moneyness and expiry, its vega at each expiry')]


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
                dict(node, client=set_terms(placed)[0] or None))
    return held


#: The two event types a position is made of - what `positions_behind` counts past the pin.
POSITION_EVENTS = ('fill', 'amendment')


def record_positions(book):
    """The positions of `book` AT THE RECORD'S HEAD per INSTRUMENT AND AGREEMENT, summed over their
    portfolios as the book prices a node (`spine.nets`), each with its counterparty and the LSN
    that last moved it."""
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
    """Where the book file and the record at its head disagree, met where the book prices them
    (spine.md's reconcile): `in_record_not_in_file`, a position no node carries, and
    `in_file_not_in_record`, a node no position carries, each by its `netting_set`, `reference`
    and `client`, a file's row by its `deal_path`; and `terms_mismatch` (`terms_moved`)."""
    record = record_positions(book_name(document))
    held = held_at(document, {address for address, _ in record})
    lost = [row for key, row in sorted(record.items()) if row['quantity'] and key not in held]
    names, clients = named_trades(document, {row['instrument'] for row in lost}), client_names()
    return {
        'in_record_not_in_file': [
            dict({key: row[key] for key in ('instrument', 'netting_set', 'quantity', 'last_lsn')},
                 reference=names.get(row['instrument'], {}).get('reference'),
                 client=clients(row['counterparty']))
            for row in lost],
        'in_file_not_in_record': [
            dict(node, instrument=key[0], netting_set=key[1],
                 client=clients(node['client']))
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
    """The name the record declares for a legal entity, as a lookup, one it declares none for
    read as itself."""
    names = {entity: row['name'] for entity, row in spine.declared_entities().items()}
    return lambda entity: names.get(entity, entity)


def trade_label(names, clients, instrument, counterparty):
    """What a reader is told a trade is: its reference among `names` (`named_trades`), else the
    head of its instrument's address, for the client its `counterparty` names (`client_names`)."""
    return '{} for {}'.format(names.get(instrument, {}).get('reference') or instrument[:12],
                              clients(counterparty))


def terms_moved(document):
    """`[{agreement, deal_path, fields}]` - every netting set of the file materialising a declared
    agreement whose paper is not the terms legal declared (`spine.off_paper`), with the terms the
    two read differently (`moved_fields`)."""
    declared, found = spine.off_paper(document), []
    for path, node in netting_sets(document):
        held = paper(node['Instrument']['.Deal'])
        fields = [term for term, _, _ in moved_fields(
            held, declared.get(held.get('Reference'), held))]
        if fields:
            found.append({'agreement': held['Reference'], 'deal_path': path, 'fields': fields})
    return found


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


def behind(document):
    """`{lsn, events_behind, positions_behind, uncarried}`: the LSN the book file was hydrated at,
    every event the record took since, and this book's fills and amendments among them, the only
    events its positions are made of, each null where nothing pinned it; and the days the record
    never carried (`uncarried`)."""
    book, gap = book_name(document), uncarried(document)
    pinned = pin_of(document)
    if pinned is None:
        return dict(dict.fromkeys(('lsn', 'events_behind', 'positions_behind')), uncarried=gap)

    def counted(log):
        head = log.head()[0]
        return {'events_behind': head - pinned['lsn'],
                'positions_behind': sum(1 for frame in log.frames(start_lsn=pinned['lsn'] + 1)
                                        if frame['event_type'] in POSITION_EVENTS
                                        and frame['book'] == book)}

    return dict(lsn=pinned['lsn'], uncarried=gap, **spine.folded(counted))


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


def pin_of(document):
    """`{lsn, head}` the book file was last hydrated at, or None where nothing pinned it - a file
    written on a box that records nothing carries no pin at all."""
    pin = document.get(SPINE_PIN) or {}
    return {'lsn': pin['lsn'], 'head': pin['head']} if 'lsn' in pin else None


def spine_block(document):
    """The record's position beside the file's, for the one read a client starts with: where the
    file stands (`behind`), `head` the head it was hydrated at, `head_lsn` where the log stands -
    what a client asks the strip past - `paper` the LSN the paper last moved at (`spine.papered`),
    and `close`: the market the record designates for the P&L, null where it designates none,
    whether an official close `stands` declared on it, whether the book is `marked` on it for
    its own base day (`pnl_marks`), whether the close standing for that day `owes` its marks
    (`owes_marks`) and whether a `tolerance` for the P&L is declared (`spine.tolerances`). NO
    DIVERGENCE HERE: counting it folds the whole log, linear in the history, on the read every
    client polls; reconcile pays for it on demand."""
    if not spine.configured():
        return None
    pinned, (market, closes, marks) = pin_of(document), pnl_marks(document, designated=False)
    day = spine.base_day(document)
    close = {row['date']: row for row in closes}.get(day)
    return dict({'lsn': None, 'head': pinned and pinned['head'], 'head_lsn': spine.pin()['lsn'],
                 'events_behind': None, 'positions_behind': None, 'paper': spine.papered(),
                 'close': {'market': market['name'], 'stands': bool(closes), 'marked': day in marks,
                           'owes': close is not None and owes_marks(
                               close, marks, book_name(document)),
                           'tolerance': spine.package().oracle.PNL in spine.tolerances()}},
                **behind(document))


#: Where the book file stands against the record (`behind`), which the status's record block and
#: the reconcile both carry.
BEHIND = [
    F('lsn', 'Integer',
      description="The record's position the book file was last written at, blank on a file the "
                  'service never wrote while the record was kept'),
    F('events_behind', 'Integer',
      description='How many facts the record took since, blank on such a file: the next write of '
                  'the book file clears it, and most such facts - a close, marks, a settlement - '
                  'need none, which those behind its positions count'),
    F('positions_behind', 'Integer',
      description="How many of them are this book's fills and restrikes, the only facts its "
                  'positions are made of, blank on such a file'),
    F('uncarried', 'Text',
      description="Where the book's day was moved past the day after the record last carried its "
                  'unpaid money, which only an edit outside the service does, over money that fell '
                  'due and the book no longer announces, the days never carried and what a seat '
                  'does about them, blank otherwise')]


class SpineBlock(Answer):
    """`GET /book/status`'s `spine`: where the book file stands against the record, and the
    record's paper and close; blank on a desk keeping no record."""
    fields = BEHIND + [
        F('head', 'Text',
          description="The hash of the record's last fact when the book file was last written, "
                      'blank on a file the service never wrote while the record was kept'),
        F('head_lsn', 'Integer',
          description="The record's position now, which a client reads the record's strip past"),
        F('paper', 'Integer',
          description="The record's position of the last declaration of a legal entity or an "
                      'agreement standing, zero where none stands'),
        F('close', 'Container',
          description='The official close the profit and loss reads', parts=[
              F('market', 'Text',
                description="The market the desk's tiers policy designates for the profit and "
                            'loss, blank where it designates none'),
              F('stands', 'Bool',
                description='Whether an official close is declared on that market'),
              F('marked', 'Bool',
                description="Whether the book is marked on that market for its own day, which a "
                            "P&L ending on that day reads: false until that day's close is "
                            'declared on it and the book is then marked'),
              F('owes', 'Bool',
                description="Whether the close standing for the book's own day waits on its "
                            'marks: none stand on that close and the book holds something or '
                            'traded since its last marks, a book holding nothing owing none'),
              F('tolerance', 'Bool',
                description='Whether the tolerance policy names an epsilon for the profit and '
                            'loss, within which a window and the sum of its days are held equal, '
                            'the last bit where it names none')])]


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


class RecordOnly(Answer):
    """A position the record holds that no node of the book file carries (`reconciled`)."""
    fields = [
        F('instrument', 'Text', description="The address of the position's terms"),
        F('netting_set', 'Text',
          description='The agreement the position sits under, the netting set the file would '
                      'hold it in'),
        F('quantity', 'Float',
          description="The record's net position in units of the terms as written, over every "
                      'portfolio it sits in'),
        F('last_lsn', 'Integer',
          description="The record's position of the last fill or restrike that moved it"),
        F('reference', 'Text',
          description="The trade's reference, off the record's own copy of its terms where the "
                      'file lost them, blank where this desk holds neither'),
        F('client', 'Text',
          description="The name the record declares for the position's counterparty, else the "
                      'counterparty itself')]


class FileOnly(Answer):
    """A node of the book file that no position on the record carries (`reconciled`)."""
    fields = [
        F('deal_path', 'Text', description='Where the book file holds the node'),
        F('reference', 'Text',
          description="The node's reference in the book file, blank where it states none"),
        F('instrument', 'Text', description="The address of the node's terms"),
        F('netting_set', 'Text',
          description='The reference of the netting set holding the node, blank where none does'),
        F('client', 'Text',
          description="The name the record declares for that set's counterparty, blank where no "
                      'set holds the node or the set names none')]


class OffPaper(Answer):
    """A netting set of the book file whose terms are not its agreement's declared paper
    (`terms_moved`)."""
    fields = [
        F('agreement', 'Text', description='The agreement the netting set materialises'),
        F('deal_path', 'Text', description='Where the book file holds the netting set'),
        F('fields', 'Table',
          description="The fields the netting set states otherwise than the agreement's declared "
                      'terms')]


class ReconcileView(Answer):
    """`GET /book/reconcile`: where the book file and the record disagree, beside where the file
    stands against the record."""
    fields = [
        F('in_record_not_in_file', 'Table', parts=RecordOnly,
          description='Each position the record holds that no node of the book file carries, '
                      'which nothing prices'),
        F('in_file_not_in_record', 'Table', parts=FileOnly,
          description='Each node of the book file that no position on the record carries, which '
                      'prices as written'),
        F('terms_mismatch', 'Table', parts=OffPaper,
          description="Each netting set whose terms are not its agreement's declared paper")] + \
        BEHIND


@app.get('/book/reconcile', summary='Where the book file and the record disagree')
def book_reconcile(actor: str = None):
    """`ReconcileView`: where the book file and the record disagree (`reconciled`), beside where
    the file stands against the record (`behind`) - a reading, never a refusal. `actor` is the
    seat reading, shown the rows of the instruments held at the nodes it acts at (`sighted`). A
    file nothing has pinned answers its three counts null and its lists all the same. 404 where
    no home is configured."""
    document, _ = recording().read()
    see = sighted(document, spine.sight(actor))
    return dict({name: [row for row in rows if see(row.get('instrument'))]
                 for name, rows in reconciled(document).items()}, **behind(document))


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
        F('ticket', 'Text',
          description="The hash of the book's plan once the trade landed with the trade's own "
                      'fields, which an approval signs, blank where the trade was filed with none'),
        F('tier', 'Text',
          description="The approval tier the ticket fell in, named by the desk's tiers policy, "
                      'blank where no tiers policy routed it'),
        F('fell_past', 'Table',
          description='One sentence per check an earlier tier failed the ticket on, empty where '
                      'it fell in the first tier and blank where no tier routed it'),
        F('size', 'Container',
          description="The ticket's size in the currency of the last cap on its route, whether or "
                      "not it broke the cap: its largest amount crossed at the book's spots and "
                      "times its quantity (an FX trade's either side, a strip's times its fixings "
                      "still to come, a quote's never below the notional it was struck on), blank "
                      'where no tier caps a notional'),
        F('lsn', 'Integer',
          description="The record's position of the fill or restrike that ticketed this clip"),
        F('actor', 'Text',
          description='The seat that filed that fill or restrike, the booker a second seat signs '
                      'after'),
        F('at', 'Text',
          description='When that fill or restrike is true: the time it states, else the time the '
                      'record took it'),
        F('quantity', 'Float',
          description="The clip's quantity in units of the terms the position now stands in, "
                      'positive where the bank holds the terms as written'),
        F('instrument', 'Text',
          description="The address of the terms the clip was first filled under, which a "
                      "restrike leaves behind the position's own"),
        F('execution_reference', 'Text',
          description='The execution identifier the fill was booked with, the quote identifier '
                      'where a quote was accepted'),
        F('fill', 'Integer',
          description="The record's position of the clip's first fill, which a restrike never "
                      'moves'),
        F('status', 'Text', values=TICKET_STATES,
          description='Where the ticket stands: unticketed, no tiers policy stood when it landed; '
                      'approved, the last verdict counted signs it; rejected, the last verdict '
                      'counted refuses it and the trade still stands; pending, no verdict counts '
                      'yet, the booker\'s own never counting under four eyes'),
        F('does', 'Text', values=list(spine.DOES),
          description='What the ticket does to the position: books it where nothing was held '
                      'before its clip, adds to it, reduces it, closes it out to nothing, or '
                      'restrikes it onto other terms'),
        F('waits_on', 'Text',
          description='Who the ticket waits on, in the words of its tier, blank unless it is '
                      'pending'),
        F('confirmation', 'Container', parts=spine.Confirmation,
          description="Where the clip's confirmation with its counterparty stands")]


class Position(Answer):
    """One position the record holds - an instrument, under an agreement, in a portfolio - and
    where the book file holds it."""
    fields = [
        F('instrument', 'Text',
          description="The address of the trade's terms as they stand, which a restrike moves"),
        F('agreement', 'Text',
          description='The agreement the fills named, else the reference of the netting set the '
                      'trade sat under'),
        F('portfolio', 'Text',
          description="The node of the book's tree the position sits in, blank where the fill "
                      'named none and no book was named'),
        F('book', 'Text',
          description='The book the opening fill was filed under, blank where it named none'),
        F('counterparty', 'Text',
          description='The legal entity the latest fill on the position named'),
        F('quantity', 'Float',
          description="The bank's net position in units of the terms as written, the sum of its "
                      'fills, positive where it holds the terms as written - their own buy or '
                      'sell included - and negative where it holds the other side'),
        F('clips', 'Integer',
          description='How many fills are netted into the position'),
        F('amended_to', 'Text',
          description='The terms the position was restruck onto, blank where it was not'),
        F('first_lsn', 'Integer',
          description="The record's position of the fill or restrike that opened the position"),
        F('last_lsn', 'Integer',
          description="The record's position of the last fill or restrike that moved it"),
        F('first_fill', 'Container', description='The fill that opened the position, carried '
                                                 'through every restrike', parts=[
            F('lsn', 'Integer',
              description="The record's position of that fill"),
            F('actor', 'Text', description='The seat that filed it'),
            F('at', 'Text',
              description='When it is true: the time it states, else the time the record took '
                          'it')]),
        F('tickets', 'Table', parts=Ticket,
          description='One entry per clip, under the ticket that last booked it'),
        F('status', 'Text', values=[spine.CLOSED] + TICKET_STATES,
          description='closed where the position holds nothing, its fills netted to none; else '
                      "where its tickets stand, the first of rejected, pending, approved and "
                      'unticketed any of them reads, which is workflow and moves no number: a '
                      'pending trade prices all the same'),
        F('pending', 'Float',
          description='The quantity of the clips whose tickets are pending, in units of the terms '
                      'as written'),
        F('confirmation', 'Container', parts=spine.Confirmation,
          description="Where the position's confirmations stand, the first of disputed, "
                      'unconfirmed and confirmed its clips read'),
        F('judged_at', 'Text',
          description="The deepest node of the book's tree holding every position in the "
                      'instrument, where a restrike, an election or a delete of it is judged, '
                      'blank where none is held'),
        F('expired', 'Date',
          description="The day the trade expired, as of the book's date, blank where it has not"),
        F('settles', 'Date',
          description="The last day an expired trade still pays on after the book's date, until "
                      'which it stands, blank where it has not expired'),
        F('deal_paths', 'Table',
          description="Where the book file holds the terms under the position's netting set, the "
                      'first priced at the net and empty where the file does not hold them'),
        F('reference', 'Text',
          description="The trade's reference where the book file holds it, blank where it does not"),
        F('object', 'Text',
          description="The trade's type where the book file holds it, blank where it does not")]


class PositionsView(Answer):
    """`GET /book/positions`: the positions standing at the record's head."""
    fields = [F('positions', 'Table', parts=Position,
                description='Every position standing as the record now stands that the asking '
                            'seat is shown, an expired one until its last payment')]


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


class Moved(Answer):
    """One term a restrike or a restatement moved (`moved_fields`), or one legal entity's credit
    limit a filing of the limits moved, set or withdrew (`limits_restated`), on a line of the
    record's strip (`ActivityRow`), an agreement (`Agreement`) or a declaration's answer."""
    fields = [
        F('field', 'Text',
          description='The term that moved, one inside a container named by its path through it, '
                      'or the legal entity whose credit limit moved'),
        F('was', 'Text',
          description='What the term read before, as the book file writes it, its declared default '
                      'where it was not stated, or the limit before, blank where none was set'),
        F('became', 'Text',
          description='What the term reads after, as the book file writes it, its declared default '
                      'where it is not stated, or the limit after, blank where it was withdrawn'),
        F('leg', 'Text', default=None,
          description="The place of the structure's leg the term is on, as a deal path below the "
                      "structure's own, blank for a term of the structure itself")]


class ActivityRow(Answer):
    """One line of the record's strip: an event's envelope and what the service tells of it."""
    fields = [
        F('lsn', 'Integer', description="The event's position in the record"),
        F('record_time', 'Text',
          description='When the record took the event, on its writer\'s clock in UTC'),
        F('effective_time', 'Text',
          description='When the fact is true, as its filer stated it, blank where it states none '
                      'and is true when recorded'),
        F('actor', 'Text',
          description='The seat the event is filed under, writer for what the record says in its '
                      'own voice'),
        F('event_type', 'Text',
          description="The kind of fact, one of the record's acts, each explained where the "
                      'documentation says what a seat may do'),
        F('book', 'Text',
          description='The book the event names, blank for a fact of the whole firm'),
        F('summary', 'Text',
          description="What the event is about, in one sentence, a priced booking's saying who "
                      'pays whom its quantity at its price, in the currency it was stated in'),
        F('by', 'Text',
          description='Who did it: the filing seat, the refused seat on a refusal, or the tier on '
                      'an approval the record gave itself'),
        F('deal_path', 'Text',
          description="Where the book file holds the trade's terms as they stand now, blank where "
                      'the event is about no trade or the file does not hold it'),
        F('agreement', 'Text',
          description='The agreement the event is about or the trade sits under, blank where it '
                      'names none'),
        F('entity', 'Text',
          description='The legal entity a declaration of an entity or an agreement is about, blank '
                      'on every other event'),
        F('changed', 'Table', parts=Moved,
          description='On a restrike or a restatement of an agreement each term it moved, and on a '
                      "filing of the credit limits each entity's limit it moved, set or withdrew, "
                      'blank on any other event')]


class ActivityPage(Answer):
    """`GET /book/activity`: one page of the record's strip."""
    fields = [
        F('lsn', 'Integer',
          description="The position the next page is asked from, the last line's, or the "
                      "record's latest where the page has none"),
        F('rows', 'Table', parts=ActivityRow,
          description='The events of the page, oldest first')]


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
              if kinds[lsn] in POSITION_EVENTS and body.get('ticket')}
    signed = spine.bodies(sorted({booked[body['plan_hash']] for lsn, body in bodies.items()
                                  if kinds[lsn] in verdicts and body['plan_hash'] not in trades
                                  and body['plan_hash'] in booked}))
    bodies.update(signed)
    trades.update((body['ticket'], lsn) for lsn, body in signed.items())

    def about(kind, body):
        # the instrument an event booked, restruck, signed or settled, and the act it names
        if kind in verdicts:
            body = bodies.get(trades.get(body['plan_hash']))
        if body is not None and kind in verdicts + POSITION_EVENTS:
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
                MARKET_MEANING[body['act']][0], ', '.join(body['touched'])))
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


#: What a movement of money settles, and so what its subject names.
MOVEMENT_KIND = F(
    'kind', 'Text', values=['payment', 'premium', 'fee', 'collateral', 'margin'],
    description="What the money settles: payment, a diary row's payment; premium, a fill's "
                'consideration; fee, a cost of a trade no diary row announces; collateral, the '
                "balance an agreement's call reads; margin, a balance beside it no call reads")
#: What a movement of money is about, by its kind.
MOVEMENT_SUBJECT = F(
    'subject', 'Text',
    description="What the movement settles: a diary row's settlement address for a payment or "
                "premium, a trade's address for a fee, an agreement for collateral or margin")
#: The asset a movement of money is in.
MOVEMENT_ASSET = F('asset', 'Text',
                   description='The currency or security the amount is in')


class Movement(Answer):
    """One movement of money a settlement filed on the record, a restatement standing in place of
    the one it corrects."""
    fields = [
        F('reference', 'Text',
          description="The settlement system's own reference for the movement, under which a "
                      'restatement corrects it'),
        MOVEMENT_SUBJECT, MOVEMENT_KIND, MOVEMENT_ASSET,
        F('amount', 'Float',
          description='The amount moved in the asset, positive where the bank received it and '
                      'negative where it paid or posted it'),
        F('agreement', 'Text',
          description='The agreement the money moved under: the one a payment names, the one '
                      'collateral or margin is held under, blank where none is named'),
        F('actor', 'Text', description='The seat that filed the movement'),
        F('book', 'Text', description='The book the movement is filed under'),
        F('supersedes_lsn', 'Integer',
          description="The record's position of the filing under the same reference this one "
                      'corrects, blank on the first'),
        F('effective_time', 'Text',
          description='The value date the money moved on, as an instant at midnight UTC'),
        F('lsn', 'Integer', description="The record's position of the filing")]


class Balance(Answer):
    """What the movements of one kind, subject and asset sum to."""
    fields = [
        MOVEMENT_KIND, MOVEMENT_SUBJECT, MOVEMENT_ASSET,
        F('amount', 'Float',
          description="The sum of the movements in the asset, positive where the bank holds it "
                      'net and negative where it has paid or posted it net'),
        F('movements', 'Integer', description='How many movements are summed')]


class CashView(Answer):
    """`GET /book/cash`: the money the record's settlements moved."""
    fields = [
        F('movements', 'Table', parts=Movement,
          description='Every movement standing whose value date is on or before the day asked, '
                      'of the books the asking seat is shown'),
        F('balances', 'Table', parts=Balance,
          description='What those movements sum to per kind, subject and asset'),
        F('date', 'Date',
          description='The day the movements are read to, blank where every one is read')]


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
    head = spine.pin()['lsn']
    wanted = owed_marks(book, marks, head)
    if not wanted:
        raise HTTPException(422, 'book {!r} holds nothing and traded nothing since its last marks, '
                                 'so there is nothing to mark'.format(book))
    job = PnL.marks_job(document, PnL.held_terms(document, wanted), head)
    # admitted over the book it marks: the job's own name is the marks', which no grant names
    answer = executed(dict(job, Patch=spine.stored(close['values_hash']), lane=spine.STANDING,
                           actor=request.get('actor')), book)
    return dict(answer, market=market['name'], close_lsn=close['lsn'], instruments=len(wanted))


class MarkedDay(Answer):
    """One day the book is marked on, in the list of them (`MarkedDays`)."""
    fields = [
        F('day', 'Date', description='The day of the close marked'),
        F('lsn', 'Integer',
          description="The record's position the book was read at for that day's marks")]


class MarkedDays(Answer):
    """`GET /book/marks`: the days the book is marked on, which a P&L runs between."""
    fields = [
        F('market', 'Text',
          description='The market the desk designates for the P&L, whose closes the marks value '
                      'the book on'),
        F('days', 'Table', parts=MarkedDay, description='Every marked day, oldest first')]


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

#: What the end of a P&L read naming none is, which its `live` flag declares and its answer leads
#: with.
LIVE_END = ('the book as it stands now, on the live market, valued now and recorded nowhere, no '
            'close of its day declared or marked under it')


class PnlMarks(Answer):
    """One end of a P&L's window: the marks it reads, or the book as it stands."""
    fields = [
        F('day', 'Date', default=None,
          description="The day of the close the marks value the book on, the book's own date at a "
                      "live end, absent at the book's beginning"),
        F('lsn', 'Integer',
          description="The record's position the book was read at for the marks, its latest at a "
                      "live end, and 0, before every fact, at the book's beginning"),
        F('values_hash', 'Text', default=None,
          description='The hash of the official close values the marks stand on, absent at a '
                      "live end and at the book's beginning"),
        F('job', 'Text', default=None,
          description="The address of the marks' job on the record, absent at a live end and at "
                      "the book's beginning"),
        F('result', 'Text', default=None,
          description="The address of the marks' result on the record, absent at a live end and "
                      "at the book's beginning"),
        F('live', 'Text', default=None, values=[True],
          description='True where the end is {}'.format(LIVE_END)),
        F('beginning', 'Text', default=None, values=[True],
          description='True where the window starts since the book began, no marks standing '
                      'before its end: before its first fill the book held nothing and was worth '
                      'nothing, so every fill, premium, payment and fee since is in the window')]


class PnlView(Answer):
    """`GET /book/pnl`: what the book made between two marks, per position and in total."""
    fields = [
        F('note', 'Text', default=None,
          description="What the window ends on where the read names no end, which the answer "
                      'leads with, blank where it ends on marks'),
        F('currency', 'Text',
          description="The reporting currency of the start's marks, which every figure is "
                      'stated in'),
        F('start', 'Container', parts=PnlMarks,
          description="The marks the window starts on, or the book's beginning where none stand "
                      'before its end'),
        F('end', 'Container', parts=PnlMarks,
          description='The marks the window ends on, or the book as it stands'),
        F('scope', 'Container', description='What the read is narrowed to', parts=[
            F('portfolio', 'Text',
              description="The node of the book's tree read, the whole book where none was "
                          'asked'),
            F('agreement', 'Text',
              description='The agreement read, blank where none was asked'),
            F('clients', 'Table',
              description='The legal entity asked and every entity under it, blank where none '
                          'was asked'),
            F('sight', 'Container',
              description="The nodes the reading seat is shown, by grant, blank where nothing "
                          'narrows it')]),
        F('rows', 'Table', parts=spine.PnlRow,
          description='One row per position in the scope that was held, traded or moved money '
                      'in the window'),
        F('total', 'Container', parts=spine.PNL_FIGURES,
          description="Each figure summed over the rows, blank where any row's is not known"),
        F('complete', 'Bool',
          description='True where every figure but the new-deal split is known and nothing is '
                      'unknown'),
        F('unknown', 'Table', parts=spine.Unknown,
          description='Each number nobody can know, named rather than read as zero'),
        F('breaks', 'Table', parts=spine.Break,
          description='Each settlement that moved another amount than the payment it settles '
                      'determines, which the P&L books as determined'),
        F('realised_method', 'Text', values=['average cost'],
          description='How the realised part is read, at average cost'),
        F('explain', 'Container', default=None, parts=spine.Explain,
          description='Why the positions held at the start made what they made, where it is '
                      'asked')]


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
    return {'day': spine.base_day(document), 'lsn': spine.pin()['lsn'],
            'units': PnL.unit_marks(as_json(out['Results'])),
            'values': context.market_patch(), 'live': True}


def explaining(first, last, document):
    """`quantities -> (opened, closed, rolled, note)` - the runs `PnL.explain` asks for: the
    positions valued on the start's close with first-order sensitivities in its quotes, the same
    positions on the end's close for the levels their factors stand at there, and the start's
    close rolled onto the end's day at its own quotes (`rolled`). Each close's job reads the files
    its marks run read (`spine.reading`) and the record where its marks stand - the start at its
    `lsn`, the end and the roll at the end's, the head a live end was read at."""
    def run(quantities):
        key = content_hash({'start': first['job'], 'end': last.get('job') or risk_etag(document),
                            'quantities': quantities, 'lsn': [first['lsn'], last['lsn']]})
        kept = live_book().explains.get(key)
        if kept is None:
            terms = PnL.held_terms(document, set(quantities))
            start, ending = first['document'], last.get('document') or document
            reading = spine.reading(start, first['files'])
            opening = held_job(start, terms, quantities)
            opened, note = sensed(opening, reading, first['lsn'])
            closed, _ = sensed(held_job(ending, terms, quantities),
                               spine.reading(ending, last.get('files')), last['lsn'])
            kept = live_book().explains.put(key, (opened, closed, rolled(
                opening, last['day'], reading, last['lsn']), note))
        return kept

    return run


def held_job(market, terms, quantities):
    """A job holding `quantities` of the instruments `terms` on the market and day of the job
    `market` - each instrument's unit held at its quantity, as a position is."""
    job = PnL.marks_job(market, terms)
    return around(job, *(spine.scaled(node, quantities[node['Instrument']['.Deal']['Reference']])
                         for node in job_children(job)))


def sensed(job, reading, lsn):
    """`(valued, note)` - `job` compiled as the record stood at `lsn` and valued with first-order
    sensitivities, in the quotes its factors are built from where they refit (`quote_run`): its
    value, `{block, quote, value, level}` per quote, the factors those stand for, and `{factor,
    tenor?, value, level}` per factor. `reading` makes the contexts it loads on (`spine.reading`)."""
    run = spine.compiled_job(dict(job, Calc=dict(job['Calc'], Calculation=dict(
        job['Calc']['Calculation'], Greeks='First'))), lsn=lsn, strict=False, folds=folds())
    out, quotes, quoted, note = quote_run(run, reading)
    gradient = out['Results'].get('Greeks_First')
    return {'value': sum(PnL.unit_marks(as_json(out['Results'])).values()), 'quotes': quotes,
            'quoted': quoted, 'greeks': [] if gradient is None else greek_rows(gradient)}, note


def rolled(job, day, reading, lsn):
    """What `job` is worth rolled onto `day` at its own quotes, as `POST /book/date` rolls a book,
    compiled as the record stood at `lsn`; refused in the bootstrap's own words where that
    complains. `reading` makes the contexts it loads on (`spine.reading`)."""
    job = deepcopy(job)
    write, outcome = curve_edit(job, {}, read_stamp(day), stated=True, reading=reading)
    if not write:
        raise ValueError('the start would not roll onto {}: {}'.format(
            day, '; '.join(outcome['refused'])))
    _, out = utils.run_whole(load(spine.compiled_job(
        job, lsn=lsn, strict=False, folds=folds()), reading()).run_job)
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
    read = {row['job']: row['files'] for row in marks.values()}
    rows = []
    for job, nodes in units.items():
        marked = {'Calc': (jobs.get(job) or spine.stored(job))['Calc']}
        for group in PnL.apart(nodes):
            rows.extend(diary_rows(around(marked, *group), last['lsn'], read.get(job)))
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
        F('date', 'Date', description='The marked day the calls are read on'),
        F('marks', 'Integer',
          description="The record's position the book was read at for that day's marks"),
        F('lsn', 'Integer',
          description="The record's position the movements and agreements were read at"),
        F('calls', 'Table', parts=spine.CollateralCall,
          description='One call per collateralised agreement the asking seat is shown')]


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

#: Which way a set's collateral moves, by whether the bank receives it and whether it posts it.
MOVES = {(True, True): 'both ways', (True, False): 'only the client posts',
         (False, True): 'only the bank posts', (False, False): 'neither party posts'}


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


#: Who filed a declaration standing on the record, when it is true and where it stands.
DECLARED_BY = [
    F('actor', 'Text',
      description='The seat that filed the declaration standing'),
    F('effective_time', 'Text',
      description='When the declaration is true, as its filer stated it, blank where it states '
                  'none and is true when recorded'),
    F('lsn', 'Integer',
      description="The record's position of the declaration standing")]

#: Where the record filed a declaration a verb answers for (`recorded_at`).
RECORDED = F('recorded', 'Container', description='Where the record filed the declaration',
             parts=[F('lsn', 'Integer', description="The declaration's position in the record")])


class Entity(Answer):
    """One legal entity the record declares the book trades with."""
    fields = [
        F('entity', 'Text',
          description="The entity's identifier, as the deployment's legal system knows it"),
        F('name', 'Text', description="The entity's name"),
        F('parent', 'Text',
          description='The entity it is grouped under, whose credit limit it draws on, blank where '
                      'none is declared')] + DECLARED_BY


class EntitiesView(Answer):
    """`GET /book/entities`: the record's legal entities."""
    fields = [F('entities', 'Table', parts=Entity,
                description='Every legal entity the record declares, as its latest declaration '
                            'states it')]


class Agreement(Answer):
    """One agreement the record declares with a legal entity, its terms a netting set's."""
    fields = [
        F('agreement', 'Text',
          description="The agreement's identifier, which is also the reference of the netting set "
                      'its terms are'),
        F('entity', 'Text',
          description='The legal entity the agreement is with, its counterparty'),
        F('kind', 'Text',
          description='The kind of document, as its declarer named it'),
        F('terms', 'Container',
          description="The netting set's terms as declared, which never hold a balance or a "
                      'holding'),
        F('terms_hash', 'Text',
          description='The address the terms are stored under in the record'),
        F('supersedes_lsn', 'Integer',
          description="The record's position of the declaration this one restated, blank on the "
                      'first'),
        F('changed', 'Table', parts=Moved,
          description='Each term the declaration standing moved of the one it restated, blank on '
                      'the first')] + DECLARED_BY + [
        F('collateralized', 'Bool',
          description='True where the terms collateralise the netting set, as a run reads them'),
        F('balance_currency', 'Text',
          description='The currency the terms keep the collateral balance in, blank where they '
                      'collateralise nothing'),
        F('moves', 'Text', values=list(MOVES.values()),
          description='Which way collateral moves under the terms, a threshold at a level no value '
                      'reaches closing its side - a one-way annex - blank where they collateralise '
                      'nothing'),
        F('lacks', 'Table',
          description="The price factors the terms name that the served book's market holds no "
                      "block for, blank where no book is served or the book's calculation would "
                      'not work them out')]


class AgreementsView(Answer):
    """`GET /book/agreements`: the record's agreements, and what paper never states."""
    fields = [
        F('agreements', 'Table', parts=Agreement,
          description='Every agreement the record declares, as its latest declaration states it'),
        F('settlement_state', 'Container',
          description="What a netting set's terms carry that is settlement and never paper, "
                      'which a declaration of the terms leaves out', parts=[
            F('fields', 'Table',
              description="The netting set's fields that are settlement state"),
            F('collateral_columns', 'Table',
              description="The columns of the set's collateral tables that are settlement "
                          'state')]),
        F('filled', 'Container',
          description="The terms the service fills from an agreement's declaration, each by its "
                      'path through the set and the part of the declaration it is filled from, '
                      'which paper need not state'),
        F('lacks_refused', 'Table',
          description="Why the book's calculation would not work out which price factors the "
                      "agreements' terms lack, in its words, blank where it did or no book is "
                      'served')]


class AgreementDeclared(Answer):
    """`POST /book/agreements`: an agreement declared or restated, and what a restatement moved."""
    fields = [
        RECORDED,
        F('agreement', 'Text', description="The agreement's identifier"),
        F('terms', 'Text', description='The address the terms are stored under in the record'),
        F('changed', 'Table', parts=Moved,
          description='Each term the declaration moved of the terms in force, none on a first '
                      'declaration')]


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
    agreement's id belongs to one entity. The served file's set under the id is written the terms
    in the same act under the book lock, keeping its children, balance and holdings
    (`spine.on_paper`), so a restatement leaves the file on the paper. `changed` is each term the
    declaration moved of the terms in force (`agreement_moved`), none on a first declaration. 404
    where no home is configured.
    """
    recorded()
    agreement, entity = request.get('agreement'), request.get('entity')
    spine.declared_entities('entity', [entity])
    terms = agreement_terms(request.get('terms'), agreement, entity)

    def declare(document, _):
        standing = {row['agreement']: row['terms'] for row in spine.agreements()}.get(agreement)
        filed = spine.declare_agreement(agreement, entity, request.get('kind'), terms,
                                        actor_name=request.get('actor'))
        held = [] if document is None else [
            node for _, node in netting_sets(document)
            if node['Instrument']['.Deal'].get('Reference') == agreement]
        for node in held:
            node['Instrument']['.Deal'] = spine.on_paper(node['Instrument']['.Deal'],
                                                         spine.paper(terms))
        changed = agreement_moved(standing, spine.stored(filed['terms']))[0]
        return bool(held), recorded_at(filed, agreement=agreement, terms=filed['terms'],
                                       changed=changed or [])

    if BOOK is None:
        return declare(None, None)[1]
    answer = BOOK.transact(declare)
    return {key: answer[key] for key in ('recorded', 'agreement', 'terms', 'changed')}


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
        reads, refused = terms_read(document, [row['terms'] for row in rows])
        return {row['agreement']: read['lacks'] for row, read in zip(rows, reads)}, refused

    lacks, refused = ({}, None) if BOOK is None else polled(BOOK, 'agreements', walked)
    return {'agreements': [dict(row, collateralized=set_terms(row['terms'])[1],
                                moves=collateral_moves(row['terms']),
                                balance_currency=spine.package().projections.CSA.balance_currency(
                                    row['terms']), lacks=lacks.get(row['agreement']),
                                changed=agreement_moved(earlier.get(row['supersedes_lsn']),
                                                        row['terms'])[0])
                           for row in rows],
            'settlement_state': {'fields': list(AGREEMENT_STATE),
                                 'collateral_columns': list(HOLDING_AMOUNTS)},
            'filled': AGREEMENT_FILLED, 'lacks_refused': refused}


class TermsMoved(Answer):
    """`POST /book/agreements/moved`: what restating an agreement as a set of terms would move."""
    fields = [
        F('changed', 'Table', parts=Moved,
          description='Each term filing the terms would move of the agreement in force, blank '
                      'where the record declares no such agreement')]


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


class LimitsDeclared(Answer):
    """`POST /book/limits`: the credit limits declared, and what the filing moved."""
    fields = [
        RECORDED,
        F('blob', 'Text', description='The address the declared document is stored under'),
        F('changed', 'Table', parts=Moved,
          description="Each legal entity's limit the document moved, newly set or withdrew by "
                      'leaving it out, of the limits in force before it')]


class DeclaredLimits(Answer):
    """`GET /book/limits`: the credit limits policy in force, as declared."""
    fields = [
        F('limits', 'Container',
          description="Each legal entity's credit limit, its amount and currency, blank where no "
                      'limits policy is declared'),
        F('blob', 'Text',
          description='The address the declared document is stored under in the record, blank '
                      'where none is declared'),
        F('lsn', 'Integer',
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
        F('reference', 'Text',
          description="The trade's reference in the book, or in the terms the record holds for a "
                      'premium'),
        F('deal_path', 'Text',
          description='Where the book file holds the trade, blank on a premium'),
        F('netting_set', 'Text',
          description='The netting set the trade sits in, blank outside one'),
        F('instrument', 'Text',
          description='The address the record books the trade under, blank where it books none '
                      'there'),
        F('key', 'Text',
          description="The row's settlement address, which a settlement or a print filed against "
                      'it names, blank where the row has no day or no instrument'),
        F('kind', 'Text',
          values=['payment', 'premium', 'fixing', 'barrier', 'expiry', 'unreadable'],
          description='What the row is: payment, money the terms pay; premium, the consideration '
                      'of a priced fill; fixing, an index print due; barrier, a day a barrier is '
                      "watched, which no close waits on; expiry, the trade's last day; "
                      'unreadable, a deal the engine could not read'),
        F('leg', 'Text',
          description="The part of the trade the row sits on - a schedule, a payment's field, "
                      "Expiry, or a premium's execution reference - blank on an unreadable deal"),
        F('schedule_index', 'Integer',
          description="The row's position within its leg's schedule, nought on a row of its own"),
        F('due_date', 'Date',
          description='The day the row pays, fixes or expires, blank where it has none'),
        F('currency', 'Text',
          description='The currency the amount is paid in, blank on a row that moves no money'),
        F('amount', 'Float',
          description='The money the row moves, positive where the bank receives it and negative '
                      'where it pays, in the currency named, blank where the terms do not fix it '
                      'yet'),
        F('determined', 'Bool',
          description='True where the amount is known now, false where a fixing or a payoff still '
                      'decides it'),
        F('notional', 'Float',
          description='The nominal a schedule pays on that day, signed as the amount, blank on any '
                      'other row'),
        F('index', 'Text',
          description='The price factor a fixing or a barrier observes, blank on any other row'),
        F('observed', 'Float',
          description='The level of the index on the day, as the terms or the print in force '
                      'state it, blank where none is known'),
        F('source', 'Text',
          description="The administrator whose print on the record covers the fixing, blank where "
                      'none does'),
        F('needs', 'Text', values=['election'],
          description='election where an expiry vests a choice nobody has elected, blank otherwise'),
        F('reason', 'Text',
          description='Why the row cannot be worked: the deal is unreadable, the premium has no '
                      'day, or no fixings policy orders a source for its index, blank otherwise'),
        F('state', 'Text',
          description='Where the row stands: due, waiting on its day or fact; observed, a fixing '
                      'or barrier with a level; expired, a deal past its last day; unreadable; '
                      'settled, what was filed against its settlement address settles it; or the '
                      'status a settlement filed'),
        F('agreement', 'Text', default=None,
          description='The agreement the trade sits under, where the record declares its netting '
                      'set as one, on a desk keeping a record alone'),
        F('settled', 'Float', default=None,
          description='On a payment or premium paid in part, the money settled against it so far, '
                      'in its currency and signed as its amount'),
        F('outstanding', 'Float', default=None,
          description='What a payment or premium still owes, in its currency and signed as its '
                      'amount, on a row paid in part and on every row a close names unsettled'),
        F('age', 'Integer', default=None,
          description='On a row a close names unsettled, how many days past its due date it is on '
                      'the day the close is asked about'),
        F('held', 'Container', default=None, parts=spine.Hold,
          description='On a payment or premium the bank pays under an agreement a hold stands on, '
                      'the hold, which keeps it out of the settlement file'),
        F('direction', 'Text', default=None, values=['receives', 'pays'],
          description='On a row moving money, who pays whom: receives, the client pays the bank; '
                      'pays, the bank pays the client'),
        F('counterparty', 'Text', default=None,
          description="The legal entity the trade's netting set names, blank outside one"),
        F('client', 'Text', default=None,
          description="That legal entity's declared name, else its identifier, blank outside a "
                      'netting set')]


class DiaryView(Answer):
    """`GET /book/diary`: the book's own schedule as rows."""
    fields = [
        F('as_of', 'Text',
          description="When the diary was built, on the service's clock, while what the record "
                      'answers of each row is as of this read'),
        F('etag', 'Text',
          description="The hash of what the schedules are read off: the trades, the book's date "
                      'and currency, and the calendar'),
        F('result_id', 'Text',
          description='The identifier the built diary is filed under'),
        F('rows', 'Table', parts=DiaryRow,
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


class WorkRow(Answer):
    """One row of the worklist: what waits, and the fact that clears it."""
    fields = [
        F('kind', 'Text',
          values=['pending', 'payment', 'premium', 'unconfirmed', 'disputed', 'call', 'unmarked',
                  'fixing', 'expiry', 'unreadable', 'rejected'],
          description='What waits: pending, a ticket waiting on a second seat; payment or premium, '
                      'money due and not settled; unconfirmed, a fill nobody has confirmed; '
                      'disputed, a fill whose confirmation its counterparty disputes; call, a '
                      'collateral call; unmarked, a close not yet marked; fixing, an index print '
                      'due that no declared source printed; expiry, a choice due that nobody '
                      'elected; unreadable, a deal the engine could not read; rejected, a rejected '
                      'trade still standing'),
        F('what', 'Text', description='What waits, in a sentence'),
        F('key', 'Text',
          description="What the fact that clears the row is filed against - a ticket, a payment's "
                      "or a fixing's settlement address, a fill, an agreement or a day - blank "
                      'where the row has none, a deal nobody can read among them'),
        F('lsn', 'Integer',
          description="The record's position of what the row is about - the fill, the marks or "
                      "the close - blank on a payment and on what a close waits on"),
        F('since', 'Text',
          description='Since when it waits: the booking on a ticket or fill, the due day on a '
                      'payment and on what a close waits on, the marked day on a call, the day of '
                      'the close unmarked, blank on a deal nobody can read'),
        F('client', 'Text', default=None,
          description="The counterparty's declared name, else its identifier, on a trade's row"),
        F('agreement', 'Text', default=None,
          description='The agreement the trade or payment sits under'),
        F('booker', 'Text', default=None,
          description='The seat that booked the trade, on a trade\'s row'),
        F('reference', 'Text', default=None,
          description="The trade's reference, on a trade's row"),
        F('deal_path', 'Text', default=None,
          description="Where the book file holds the trade, on a trade's row, blank where it does "
                      'not'),
        F('price', 'Float', default=None,
          description='The price per unit the fill was booked at, in its currency, on a pending '
                      'ticket, blank on a restrike'),
        F('currency', 'Text', default=None,
          description="The currency of the row's price or amount"),
        F('amount', 'Float', default=None,
          description='On a payment what is still owed of it, positive where the bank receives it; '
                      "on a call what the close of the book's day calls, the collateral held as "
                      'of that day, positive where the bank calls; blank where it is not known'),
        F('age', 'Integer', default=None,
          description="On a payment, how many days past its due date it is on the book's day"),
        F('held', 'Container', default=None, parts=spine.Hold,
          description='On a payment the bank pays under an agreement a hold stands on, the hold, '
                      'which keeps it out of the settlement file'),
        F('tier', 'Text', default=None,
          description='The approval tier a pending ticket fell in'),
        F('fell_past', 'Table', default=None,
          description="One sentence per check an earlier tier failed a pending ticket on, empty "
                      'where it fell in the first and blank where no tier routed it'),
        F('size', 'Container', default=None,
          description="A pending ticket's size in the currency of the last cap on its route: its "
                      "largest amount crossed at the book's spots and times its quantity (an FX "
                      "trade's either side, a strip's times its fixings still to come, a quote's "
                      'never below the notional it was struck on), blank where no tier caps a '
                      'notional'),
        F('waits_on', 'Text', default=None,
          description='Who a pending ticket waits on, in the words of its tier'),
        F('does', 'Text', default=None,
          description='What a pending ticket does, off its own fact: books a new trade, adds to, '
                      'reduces or closes out the trade and what is then held, or restrikes it'),
        F('pays', 'Text', default=None,
          description="On a pending ticket whose fill moves money, who pays whom how much and on "
                      'which day, off its own quantity, price and value date'),
        F('changed', 'Table', parts=Moved, default=None,
          description="On a pending restrike, each field it moves with its value as written "
                      "before and after, blank where this box's store lacks either terms"),
        F('may', 'Text',
          description='Blank where the asking seat may perform the act that clears the row where '
                      'the record judges it, else why not: that this seat does not do it and the '
                      'grant a seat that does holds there, and on a pending ticket after that its '
                      "tier's four eyes"),
        F('reason', 'Text', default=None,
          description="On a disputed fill, why its counterparty disputes the confirmation, as the "
                      'seat filing the dispute stated it'),
        F('unknown', 'Table', default=None, parts=spine.Unknown,
          description='On a call, what the call cannot know'),
        F('settles_as', 'Table', default=None,
          description='On a call, the kinds of movement the call may be settled as')]


class ListDeclared(Answer):
    """One list of the worklist as the service declares it (`WORKLIST`)."""
    fields = [
        F('name', 'Text', description='The list, as the answer files its rows under it'),
        F('acts', 'Table',
          description='The acts that clear a row of the list, the first the one whether the seat '
                      'asking clears a row is judged on'),
        F('title', 'Text', description='What a screen heads the list with'),
        F('noun', 'Text', description='What a screen calls one row of the list where it counts them'),
        F('words', 'Text', description='What a screen says of the rows it counts')]


class WorklistView(Answer):
    """`GET /book/worklist`: eight lists of what waits on somebody that the seat asking is shown,
    each read off what stands and each row saying whether it waits on this seat, and how each list
    is declared."""
    fields = [
        F('date', 'Date', description="The book's date the lists are read on"),
        F('as_of', 'Text',
          description="When the lists were read, on the service's clock, which a row's wait since "
                      'its booking is measured to'),
        F('seat', 'Text',
          description='The seat the lists are read for, blank where none was named and they are '
                      'what waits on anyone'),
        F('counts', 'Container',
          description='How many rows of each list wait on the asking seat, each one it may clear, '
                      'counted before the list is cut to its newest 200'),
        F('lists', 'Table', parts=ListDeclared,
          description='Each list of what waits on a seat, in the order a screen reads them, with '
                      'the acts that clear a row of it and the words a screen heads and counts it '
                      'in'),
        F('pending', 'Table', parts=WorkRow,
          description='Tickets waiting on a second seat that the asking seat is shown, each saying '
                      'whether it may sign it'),
        F('payments', 'Table', parts=WorkRow,
          description="Payments and premiums due by the book's date with no settlement filed"),
        F('unconfirmed', 'Table', parts=WorkRow,
          description='Fills nobody has confirmed or disputed since their ticket'),
        F('disputed', 'Table', parts=WorkRow,
          description='Fills whose confirmation the counterparty disputes, each with its reason'),
        F('calls', 'Table', parts=WorkRow,
          description="Collateral calls on the book's day's marks, and calls nobody can work out, "
                      "of the agreements whose positions sit where the asking seat holds the grant "
                      'recording collateral demands'),
        F('unmarked', 'Table', parts=WorkRow,
          description='Closes declared on the designated market that wait on the marks of a book '
                      'holding something or trading since its last marks, none standing on them'),
        F('outstanding', 'Table', parts=WorkRow,
          description="What a close of the book's day waits on, the rows its check names "
                      'outstanding: a fixing due with no print from a declared source, a choice '
                      'due that nobody elected and a deal nobody can read, each cleared by its own '
                      'act'),
        F('rejected', 'Table', parts=WorkRow,
          description='Rejected trades still standing')]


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
                            entry['at'], kind, filed_at(carrying[entry['ticket']])),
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
        return filed_at(holding) if holding else None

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
        spine.package().capability.ACT_MEANING, **RUN_MEANING, **MARKET_MEANING,
        **EXPORT_MEANING).items()}


class SeatView(Answer):
    """`GET /book/seat`: what the seat asking may do, and at which nodes."""
    fields = [
        F('seat', 'Text',
          description="The seat this request's acts are filed under"),
        F('verbs', 'Container',
          description='For each grant a capabilities document names, the nodes of the book the '
                      'seat holds it at, each reaching every node under it, `*` where it holds it '
                      'over the firm - every node and the firm\'s own facts - and empty where it '
                      'holds it nowhere; every grant at `*` while no capabilities policy is in '
                      'force'),
        F('capabilities', 'Text',
          description='That no capabilities policy is in force, so no seat is held to one and '
                      'every seat may perform every act at every node, blank once one is '
                      'declared'),
        F('demands', 'Container',
          description='Each act the record files and the grant it demands under the capabilities '
                      'document in force'),
        F('firm', 'Table',
          description='The acts the record judges at the firm whatever node performs them'),
        F('may', 'Container',
          description='For each act, run and market write at each node, blank where the seat may '
                      'perform it there and else what it may not do there and who may'),
        F('sees', 'Table',
          description="The nodes whose positions the seat is shown, blank where it is shown the "
                      'whole book'),
        F('ungranted', 'Table',
          description='To a seat that may declare who may do what, each act clearing a list of '
                      'the worklist that no grant of the capabilities policy in force reaches '
                      'where the record judges it, so nobody clears it; empty to any other seat '
                      'and while no capabilities policy is in force')]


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
                **{name: written(name) for name in MARKET_WRITES},
                **{EXPORT: (spine.SETTLE, EXPORT_REFUSED, False, [book_served()])})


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
        book = None if at_firm(act) else book_served()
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
                capability.scope_of(kind, None, book_served()))) for grant in grants)

    declares = sight is not None and sight[demands['policy_declared']] is None
    return {'seat': seat, 'verbs': verbs,
            'ungranted': sorted({act for acts, *_ in WORKLIST.values() for act in acts
                                 if not reached(act)}) if declares else [],
            'capabilities': capability.UNGOVERNED if sight is None else None,
            'demands': demands,
            'firm': sorted(act for act in demands if at_firm(act)),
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


class CloseVerdict(Answer):
    """`GET /book/close/check`: whether a close on a day is legal, the diary rows it waits on and
    the money due by it that is not settled (`close_verdict`), and the close standing for it."""
    fields = [
        F('date', 'Date', description='The day a close is asked about'),
        F('market', 'Text',
          description='The market a close of the day is declared on, the one the desk designates '
                      'for the P&L and official where it designates none'),
        F('legal', 'Bool',
          description='True where nothing is outstanding, no day stands uncarried, and a close may '
                      'be declared on the day'),
        F('due', 'Integer',
          description='How many diary rows of any kind and state fall due on or before the day'),
        F('outstanding', 'Table', parts=DiaryRow,
          description='The diary rows the close waits on: an unreadable deal on every day, a '
                      'fixing due with no print from a declared source, and an expiry due whose '
                      'choice nobody has elected'),
        F('unsettled', 'Table', parts=DiaryRow,
          description='Every payment and premium due by the day that is not settled, each with '
                      'what is outstanding and its age, which holds no close and which the close '
                      'carries until the money moves'),
        F('uncarried', 'Text',
          description="The days the record never carried the book's unpaid money over and what a "
                      'seat does about them, as the record block of the status says it, which hold '
                      'every close until they are carried, blank where none stand'),
        F('close', 'Integer',
          description="The record's position of the close standing for the day on that market, "
                      'the latest where the day was declared again, blank where none stands'),
        F('marked', 'Bool',
          description='Whether marks stand for the day on that market'),
        F('owes', 'Bool',
          description='Whether the close standing for the day waits on its marks: none stand on '
                      'it and the book holds something or traded since its last marks, a book '
                      'holding nothing owing none')]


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


class SettlementFile(Answer):
    """`POST /book/settlements`: the payments and premiums one day's settlement file instructs."""
    fields = [
        F('values_hash', 'Text',
          description='The hash of the market values the file was struck on, the board standing '
                      'on the market the desk designates for the export'),
        F('due_before', 'Date',
          description='The day the file is struck for, every row it instructs due on or before it'),
        F('totals', 'Container',
          description='What the rows instruct summed in each currency, positive where the bank '
                      'receives net'),
        F('rows', 'Table', parts=spine.SettlementRow,
          description='Every payment and premium due by the day that is not settled and not held, '
                      'each at what it still owes'),
        F('held', 'Table', parts=spine.SettlementRow,
          description='Every payment and premium due by the day that the bank pays under an '
                      'agreement a hold stands on, each with its hold, which the file does not '
                      'instruct and no total counts'),
        F('count', 'Integer', description='How many rows the file instructs'),
        F('market', 'Container',
          description='The market name the file was resolved under and where that name stands',
          parts=[
              F('name', 'Text',
                description='The market name the desk designates for the settlement export'),
              F('values_hash', 'Text',
                description='The hash of the market values the name stands on'),
              F('lsn', 'Integer',
                description="The record's position of the declaration or close the name stands "
                            'on')])]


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


#: The desk PROJECTION's own file, beside the book in `DV_HOME`. A file rather than memory because
#: it is a desk file like the book: the blotter's XVA view is a READ of it, and it has to survive
#: the service restarting without the desk paying for a whole recalc to see its own numbers again.
XVA_FILE = 'xva.json'
XVA_LOCK = threading.Lock()

#: The floor a recalc lays under each adjustment block it writes (`xva_document`), what a desk
#: PROJECTION wants: deterministic deflation, hazard rates and funding, and no gradient. `Calculate`
#: and `Counterparty` are decided per set, and the curves are the book calculation's to state.
XVA_FLOOR = {'Bank': '', 'Deflate_Stochastically': 'No', 'Gradient': 'No'}
XVA_CVA_BLOCK = dict(XVA_FLOOR, Stochastic_Hazard_Rates='No')
XVA_FVA_BLOCK = dict(XVA_FLOOR, Stochastic_Funding='No')

#: What a set's runs file on its row beside its status, each a null where they said nothing.
XVA_COLUMNS = ('cva', 'fva', 'peaks', 'after_collateral', 'currency', 'as_of', 'result_id',
               'plan_hash', 'values_hash', 'seed', 'quasi_seed')

#: What a set's row and a credit charge say where a run reported a number that is not one.
NOT_A_NUMBER = ("the run reported its {} as no number, so it is a failed run and files none: a "
                "value the set's trades or the market they read state is not a number")

#: What a row says where it lacks a column every run files (`XvaJob.row`), its numbers unread.
FOREIGN_ROW = ('this row is not one this version of the service filed, so its numbers are not '
               'read: recalc the set')


def xva_path():
    return os.path.join(dv_home(), XVA_FILE)


def read_projection():
    """The projection as it stands on disk - `{'sets': {Reference: row}}`, empty where no recalc
    has ever run, and a damaged file refused by name (`desk_file`). A fresh parse every time, the
    worker thread writing this file and the request thread reading it."""
    with refusals():
        return desk_file(XVA_FILE, {'sets': {}}, 'XVA projection')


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
    """`(counterparty, collateralized)` off a netting set's own CSA fields: the
    `Credit_Support_Amounts.Counterparty` whose `SurvivalProb` the engine prices the set's CVA on,
    and the record's reading of whether the set is collateralised (`CSA.collateralised`), where only
    `'True'` collateralises it."""
    support = deal.get('Credit_Support_Amounts') or {}
    return support.get('Counterparty') or '', spine.package().projections.CSA.collateralised(deal)


def collateral_moves(deal):
    """Which way the collateral of the netting set `deal` states moves (`MOVES`), off the first row
    of each threshold a calculation reads, one `UNREACHED` never crossed; None where the set is not
    collateralised (`set_terms`)."""
    if not set_terms(deal)[1]:
        return None
    support = deal.get('Credit_Support_Amounts') or {}
    zero = instruments.NettingCollateralSet.ZERO_SUPPORT
    received, posted = ((support.get(key) or zero)['.CreditSupportList'][0][1]
                        for key in ('Received_Threshold', 'Posted_Threshold'))
    return MOVES[received < UNREACHED, posted > -UNREACHED]


def xva_document(document, node, counterparty, adjustment='Credit_Valuation_Adjustment'):
    """A `CreditMonteCarlo` job over the book carrying ONE netting set's subtree (`around`), with
    the one `adjustment` block switched on and the other off against the counterparty the SET names;
    a set's XVA reads two of these (`xva_runs`). A job with the CVA alone on reports the exposure
    unweighted by survival, which a job with the FVA on would multiply by the counterparty's
    survival (`CMC_State.scale_survival`).

    The market, calendars, bootstrappers and report currency travel whole, shared and not copied.
    Each block is the recalc's floor (`XVA_FLOOR`) under the block the calculation states, every
    authored field kept but `Calculate` and the counterparty; no path count, batching or curve is
    written, so nothing here reads the market. The FVA funds at the curves the calculation it is
    handed states (`priced`), never at a set's own `Funding_Rate`, its collateral adjustment's term.
    """
    run = around(document, node)
    # the pin moves on a booking into any set, so one set's plan does not carry it
    run.pop(SPINE_PIN, None)
    calculation = dict(run['Calc']['Calculation'], Object='CreditMonteCarlo')
    for name, floor in (('Credit_Valuation_Adjustment', XVA_CVA_BLOCK),
                        ('Funding_Valuation_Adjustment', XVA_FVA_BLOCK)):
        calculation[name] = {**floor, **(calculation.get(name) or {}), 'Counterparty': counterparty,
                             'Calculate': 'Yes' if name == adjustment else 'No'}
    run['Calc']['Calculation'] = calculation
    return run


def xva_runs(document, node, terms):
    """`[credit, funding]`, the two jobs one netting set's XVA reads (`xva_document`) against the
    counterparty its `terms` name (`set_terms`): the set as written with the CVA alone on, and with
    the FVA alone on, at both periods 0 where it has a margin period of risk
    (`NettingCollateralSet.margined`), so its FVA funds what its collateral leaves rather than its
    closeout (`xva_results`). The credit job alone where `document`'s calculation states no funding
    curve (`funding_curves`): it funds at the risk-free curve, and its FVA is nought unrun."""
    credit = xva_document(document, node, terms[0])
    if not any(funding_curves(document['Calc']['Calculation']).values()):
        return [credit]
    deal, funded = node['Instrument']['.Deal'], node
    # a set not stating `Collateralized` reads uncollateralised here and is refused in its run
    if terms[1] and instruments.NettingCollateralSet.margined(completed(deal)):
        funded = dict(node, Instrument=dict(node['Instrument'], **{
            '.Deal': dict(deal, Liquidation_Period=0, Settlement_Period=0)}))
    return [credit, xva_document(document, funded, terms[0], 'Funding_Valuation_Adjustment')]


def xva_results(results):
    """What one set's XVA reads off the `Results` of its runs (`xva_runs`): the credit run's, its
    exposure and a CVA gradient its calculation asks for among them, with the funding run's FVA,
    nought where it has none."""
    return dict(results[0], fva=results[1]['fva'] if results[1:] else 0.0)


def funding_plan(plans):
    """`{funding_plan_hash}`, the second of the plans of a set's runs (`xva_runs`), the one its FVA
    is read from, for a stamp naming the first as `plan_hash`; empty where it has no second."""
    return {'funding_plan_hash': plans[1]} if plans[1:] else {}


def exposure(profile):
    """`{peaks, after_collateral, profile}` off a run's `exposure_profile` table in wire form: the
    largest number of `EE` and of each `PFE_` column, `{value, day}` with the day it first falls
    on; the `EE` of its first row, the base date's, where a set's value is net of the collateral
    it holds, nought where the client is owed; and the table itself as `{columns, index, data}`,
    every day `YYYY-MM-DD`. A cell that is not a number fails the run (`NOT_A_NUMBER`)."""
    frame, peaks, after = profile['.DataFrame'], {}, None
    days = [plain(label) for label in frame['index']]
    for at, column in enumerate(frame['columns']):
        values = [row[at] for row in frame['data']]
        for day, value in zip(days, values):
            # a cell the run computed as NaN travels as a null
            if value is None or not math.isfinite(value):
                raise ValueError(NOT_A_NUMBER.format('{} exposure on {}'.format(
                    column.replace('_', ' '), day)))
        if column == 'EE' or column.startswith('PFE_'):
            peak = max(values)
            peaks[column] = {'value': peak, 'day': days[values.index(peak)]}
            after = values[0] if column == 'EE' else after
    return {'peaks': peaks, 'after_collateral': after, 'profile': dict(frame, index=days)}


class XvaJob:
    """One netting set's CVA and FVA as ONE unit of queued work - the runs `xva_runs` composes - and
    the projection row it lands as.

    TWO COLUMNS, ONE UNIT: the row carries both under one `as_of` and one replay tuple, its FVA off
    the set's funding run and every other column off its credit run (`xva_results`). No KVA column
    is filed, not even a null: nothing computes a capital charge, and a null would read as "not run
    yet". A whole-book recalc queues one of these per set, so a quote or a base valuation asked
    mid-recalc jumps every set still waiting and the projection fills in row by row.

    The row is written on completion EITHER WAY: a run that failed, skipped a deal
    (`utils.run_whole`) or reported a number that is not one (`NOT_A_NUMBER`) lands `failed` in its
    own words with the factor it wanted under `missing` (`failed`), and the error still travels to
    the result store.

    It holds the set's documents and the bytes of each file they name as its stamp hashed them, and
    the worker loads the one over the other onto the executor's long-lived context
    (`ComputeExecutor.session_for`), so nothing parses on the request thread and the runs price the
    content its id names."""

    def __init__(self, documents, reference, terms, result_id, stamp, held):
        self.documents, self.reference = documents, reference
        self.counterparty, self.collateralized = terms
        self.result_id, self.stamp, self.held = result_id, stamp, held

    def row(self, **fields):
        """The set's row: who it is against, what was run, and what came back - the replay tuple
        included, so a number on the blotter can be reproduced from the row alone: `plan_hash` the
        content hash of the set's credit run, `values_hash` that of the digests of the market data
        and calendar files it names, and `currency` the one the run reported in. The plan its FVA
        is read from is on the stamp its `result_id` names (`funding_plan`).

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
    def adjustments(results):
        """The columns one run's results carry - `{'cva': ..., 'fva': ...}` - off the run's
        `Results` or a stored result's `tables`, the same mapping either side of the JSON. A missing
        `fva` is a defect of the run, never a null a desk would read as no funding cost: it raises,
        as does an adjustment that is not a number (`NOT_A_NUMBER`), and `run_job` files the row as
        failed.
        """
        fva = results['fva']
        numbers = {'cva': float(results['cva']), 'fva': None if fva is None else float(fva)}
        unread = [name.upper() for name, number in numbers.items()
                  if number is not None and not math.isfinite(number)]
        if unread:
            raise ValueError(NOT_A_NUMBER.format(' and '.join(unread)))
        return numbers

    def landed(self, result):
        """The row a run the store ALREADY holds lands as: a set whose numbers are filed is
        written up from them rather than run again."""
        if result['status'] != 'done':
            return self.failed(result.get('error'), result.get('missing'))
        return self.row(status='done', **self.adjustments(result['tables']),
                        **exposure(result['tables']['exposure_profile']))

    def run_job(self):
        try:
            session = EXECUTOR.session_for(self.documents[0], self.stamp['values_hash'])
            session.held = self.held
            outs = [utils.run_whole(lambda: load(document, session).run_job())[1]
                    for document in self.documents]
            out = dict(outs[0], Results=xva_results([answer['Results'] for answer in outs]))
            landed = dict(exposure(as_json(out['Results']['exposure_profile'])),
                          **self.adjustments(out['Results']))
        except Exception as error:
            write_row(self.reference, self.failed(str(error), missing_factor(error)))
            raise
        write_row(self.reference, self.row(status='done', **landed))
        return None, out


#: What a recalc says of each set off the status the queue answers for its content address: a run
#: of those inputs still to finish, or one filed done or failed that this recalc stands on.
RECALC_SAID = dict(
    queued='runs now: no run of these same inputs has finished',
    done='stands on an earlier run of these same inputs, nothing under it having moved: this '
         'recalc does not run it again',
    error='stands on an earlier run of these same inputs, which failed: this recalc does not run '
          'it again')
RECALC_SAID['running'] = RECALC_SAID['queued']


class Recalc(Answer):
    """One netting set a recalc asked for (`RecalcQueued`)."""
    fields = [
        F('reference', 'Text', description='The netting set the recalc is of'),
        F('result_id', 'Text',
          description="The identifier the set's run is filed under, the address of its inputs"),
        F('run', 'Text', values=list(dict.fromkeys(RECALC_SAID.values())),
          description='Whether the set runs now or stands on an earlier run of the same inputs, '
                      'in words')]


class RecalcQueued(Answer):
    """`POST /book/xva`: the netting sets a recalc asked for."""
    fields = [F('queued', 'Table', parts=Recalc,
                description='Each netting set the recalc asked for, in the order named, or by '
                            'reference where none is named')]


@app.post('/book/xva', summary='Recalculate the XVA projection - every netting set, or the named ones')
def book_xva(request: dict):
    """`RecalcQueued` - `{netting_sets: [Reference] | null}`, null being every
    `NettingCollateralSet` in the book.

    THE PROJECTION IS NOT REFRESHED ON THE TICK. A credit Monte Carlo is minutes of device time, so
    `xva.json` moves only when a desk asks, and this is the asking. One job per SET, at the CMC's
    own cost class, each writing its own row on completion - so a partial recalc moves the rows it
    names and the desk's quotes keep jumping the queue while the sets drain.

    Each job runs the `CreditMonteCarlo`s `xva_runs` composes over the book carrying THAT set's
    subtree against the counterparty its own `Credit_Support_Amounts` names - a credit run, the
    CVA alone on, which the exposure, its peaks, the profile and the CVA are read off, and a
    funding run, the FVA alone on and at both periods 0 for a margined set, or the credit run
    alone with an `fva` of 0.0 where the calculation states no funding curve (`xva_results`) -
    landing as one row under one `as_of`. A
    reference that names no netting set refuses BY NAME and queues nothing at all. WHAT IT RUNS AT
    is the book file's own calculation, and on a desk that records the `calculation` policy's
    credit block over it: the official run.

    NOTHING IS PARSED HERE. A set's stamp is the content hash of each document it runs
    (`funding_plan`), the sha256 of the market data and calendar files they name, the engine
    version and the two seeds; the worker loads them over the bytes those digests were taken of, so
    a file rewritten while the set waits moves nothing its id names.

    Answers `{queued: [{reference, result_id, run}]}`, `run` saying in words whether the set runs
    now or stands on an earlier run (`RECALC_SAID`). Content addressing applies: the same set over
    an unmoved book and unmoved files is one run, and asking twice hands back the id of the first.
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
                book=book_name(document), ran=jobs), HEAVY)
        EXECUTOR.xva_pending[reference] = result_id
        # a run still to land writes its own row; one already run is written here only where its
        # row is missing or names another run. The file is read once for the request, and again
        # only for a row that read did not find, which the worker may have landed since
        if status not in ('queued', 'running') and (
                filed.get(reference) or {}).get('result_id') != result_id:
            standing = read_projection()['sets'].get(reference)
            if standing is None or standing.get('result_id') != result_id:
                write_row(reference, run.landed(EXECUTOR.result(result_id)))
        queued.append({'reference': reference, 'result_id': result_id,
                       'run': RECALC_SAID[status]})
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

    THE ANSWER IS WITH LESS WITHOUT, in the run's report currency, under `stats.Increment`
    (`Increment`): CVA, FVA and, under `peaks`, the peak of the expected exposure and of each PFE
    column, `{value, day}`, beside the paths the first pair drew, each side read off its runs as a
    set's row is (`xva_results`) and kept under `with` and `without`.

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
        peaks = [exposure(as_json(result['exposure_profile']))['peaks'] for result in results]
        numbers = [XvaJob.adjustments(result) for result in results]
        stats = runs[0][1]['Stats']
        answer = dict(self.terms, paths={
            'seed': stats['Random_Seed'], 'dates': len(drawn[0][0]), 'factors': drawn[0][2],
            'count': stats['Batch_Size'] * stats['Simulation_Batches']})
        for name in ('cva', 'fva'):
            answer[name] = {'with': numbers[0][name], 'without': numbers[1][name],
                            'increment': numbers[0][name] - numbers[1][name]}
        answer['peaks'] = {column: {'with': peak, 'without': peaks[1][column],
                                    'increment': peak['value'] - peaks[1][column]['value']}
                           for column, peak in peaks[0].items()}
        if self.limits:
            column = pfe_column(peaks[0])
            mine = [(self.terms['netting_set'], column and side[column]['value'],
                     self.terms['currency'], column, False) for side in peaks]
            answer['limits'] = [
                dict(limit_usage(limit, others + [mine[0]]), usage_without=without['usage'],
                     breached_without=without['breached'])
                for limit, others in self.limits
                for without in [limit_usage(limit, others + [mine[1]])]]
        return None, {'Results': {'with': results[0], 'without': results[1]},
                      'Stats': {'Increment': answer}}


def projection_entry(row, **book):
    """One row of the XVA view: what the BOOK says the set is now, over what the last RUN said about
    it, every key present on every row - a never-run set reads `status: 'never run'` with nulls
    beside it - so a blotter renders one table. A row lacking a column every run files stands
    failed, its numbers unread (`FOREIGN_ROW`)."""
    row = row or {}
    if row and not set(XVA_COLUMNS + ('profile', 'missing')) <= set(row):
        row = {'status': 'failed', 'error': FOREIGN_ROW}
    entry = dict({'reference': None, 'deal_path': None, 'counterparty': row.get('counterparty'),
                  'collateralized': row.get('collateralized'), 'moves': None, 'note': None,
                  'held': None, 'lacks': None}, **book)
    entry.update({key: row.get(key) for key in XVA_COLUMNS + ('error', 'missing')},
                 status=row.get('status', 'never run'))
    return entry


def recalc_of(reference):
    """`{result_id, status}` of the recalc of the set `reference` still queued or running, else
    None: a row names the run that PRODUCED it, never one still running, whose id is the book's."""
    pending = EXECUTOR.xva_pending.get(reference)
    outcome = EXECUTOR.result(pending) if pending is not None else None
    return ({'result_id': pending, 'status': outcome['status']}
            if outcome is not None and outcome['status'] in ('queued', 'running') else None)


@app.get('/book/xva', summary='The XVA projection - the last run per netting set, as it stands')
def book_xva_view():
    """The projection joined with the book's own set list (`xva_view`), `XvaView`: a READ, so
    nothing runs, nothing blocks and every number is as old as its row says.

    Each set's row carries what the book says it is now over what its last run said
    (`projection_entry`): a set never run reads `never run`, a row whose set has left the book a
    null `deal_path` and a `note`, `moved` why a row's run is not the book as it stands
    (`moved_since`), `held` and `lacks` what its terms read in the book's market (`terms_read`),
    `recalc` a recalc still queued or running (`recalc_of`) and `overdue` what its client owes past
    its due date, null until the book's diary has compiled, which this read queues and never waits
    on (`overdue`), and `trades`, `waiting` and `rejected` what stands under it on the record for
    every seat alike (`tickets_under`). Beside the rows, `funding` is what the next run funds at
    (`funded`), `limits` each credit limit held against these rows (`limit_usage`) and
    `lacks_refused` why the book's calculation would not walk the sets' gaps.

    A poll with nothing moved is a lookup (`xva_polled`), the overdue money kept under the book's
    own poll key once read and each set's `recalc` and tickets read on every poll."""
    view, owed = xva_polled(), polled(live_book(), 'overdue', overdue)
    standing = positions_standing() if spine.configured() else None
    sets = [dict(entry, recalc=recalc_of(entry['reference']), overdue=None if owed is None else
                 owed.get(entry['reference'], {'amounts': {}, 'days': None}),
                 **tickets_under(entry['reference'], standing))
            for entry in view['sets']]
    return {'as_of': as_of(), 'sets': sets, 'funding': view['funding'],
            'limits': [limit_usage(limit, draws_on(limit, sets)) for limit in view['limits']],
            'lacks_refused': view['lacks_refused']}


def tickets_under(reference, standing):
    """`{trades, waiting, rejected}` under the set `reference` off the record's `standing`
    positions, never the ones a seat is shown: those at a quantity, those with a clip waiting on a
    second seat and those at a quantity their tickets read rejected (`Position.status`); nulls
    where the desk keeps no record (`standing` None)."""
    if standing is None:
        return {'trades': None, 'waiting': None, 'rejected': None}
    held = [row for row in standing if row['agreement'] == reference]
    return {'trades': sum(1 for row in held if row['quantity']),
            'waiting': sum(1 for row in held if row['pending']),
            'rejected': sum(1 for row in held if row['quantity'] and row['status'] == 'rejected')}


def overdue(document, etag):
    """`{netting set: {amounts, days}}` - what each client owes the bank past its due date on the
    book's own day: every row `close_verdict` names unsettled at an age of a day or more whose
    outstanding money the bank receives, summed by currency, `days` the oldest age. Read off the
    diary the book's reads compile without waiting on it (`hub_diary`), so None until that compile
    has landed; empty where no home is configured."""
    if not spine.configured():
        return {}
    diary = hub_diary(document, wait=False, book_etag=etag)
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
    rows = read_projection()['sets']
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


def xva_polled():
    """`xva_view` of the served book, kept on it under its poll key over the XVA file and the
    desk's vocabulary (`polled`)."""
    return polled(live_book(), 'xva', xva_view, xva_path(), *vocabulary_files())


#: What a row says where its run priced the book on another day than the one it stands on, then
#: where it priced the book of the same day before it moved, then where that cannot be told.
MOVED_DAY = ('run on the book of {}, which now stands on {}: these numbers are not the book\'s as '
             'it stands, and a recalc prices the set on it')
MOVED_SINCE = ('the book has been written since this run - its market, its calculation, the trades '
               'under the set or its collateral, even by a write that left every value as it was, '
               'such as a quote ticked back under a new time - so these numbers may not be the '
               'book\'s as it stands, and a recalc prices the set on it')
MOVED_UNTOLD = ('whether the book has moved since this run is not known, the book as it stands '
                'refusing a credit run: {}')


def moved_since(document, rows):
    """`{reference: sentence}` for each netting set `document` carries whose row among `rows`, the
    projection's, names a plan other than the one a recalc asked now would run (`book_xva`): the
    run's day where its profile's first day is not the book's (`MOVED_DAY`), and else that the book
    has been written since (`MOVED_SINCE`): the job's hash is compared, not its values, and no file
    it names is read. A set with no row has nothing to say. Composed as the recalc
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
    (`Book.supplies`) under the document's `market_key`, the `settled` stamps of the desk's
    vocabulary (`vocabulary_files`) and `factors`, so a read whose market and vocabulary stand
    still builds no market and reads neither file. Worked out afresh, and not kept, while either
    file is inside a tick of its last write."""
    files = [settled(path) for path in vocabulary_files()]
    key = None if None in files else content_hash(
        {'market': market_key(document), 'files': files, 'factors': factors})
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
    try:
        return funding_curves(spine.official_calculation(document, 'CreditMonteCarlo'))
    except spine.SpineRefused as refusal:
        return dict(funding_curves({}), refused=[str(refusal)])


def funding_curves(calculation):
    """`{cost, benefit}` - the curves a credit run of `calculation` funds its FVA at, None for one
    it does not state."""
    stated = calculation.get('Funding_Valuation_Adjustment') or {}
    return {leg: stated.get('Funding_{}_Interest_Curve'.format(leg.title())) or None
            for leg in ('cost', 'benefit')}


#: What a credit limit's entry says where the exposure against it is in another currency: the
#: limit's own, then the currencies the netting sets' runs reported in.
NOT_COMPARABLE = ('this limit is stated in {} and the exposure against it is reported in {}: an '
                  'amount of one currency is not converted into another here, so the two are not '
                  'comparable and no usage is stated - a seat holding admin states the limit in '
                  'the currency the exposure is reported in')

#: What a credit limit's entry says where the peaks drawing on it are at different percentiles.
NOT_ALIKE = ('the peaks drawing on this limit are reported at percentiles {}: a peak at one '
             'percentile is not added to a peak at another, so no usage is stated - the sets '
             'drawing on it are run at one percentile for their peaks to add')


class CreditLimit(Answer):
    """One credit limit line (`limit_usage`): the limit a legal entity is held to, against the
    peak exposure of every netting set drawn on it."""
    fields = [
        F('entity', 'Text',
          description='The legal entity the limit is declared for, by the identifier the record '
                      'knows it by'),
        F('name', 'Text',
          description="The entity's declared name, blank where the record holds no declaration of "
                      'the entity'),
        F('limit', 'Container', description='The limit as the record declares it', parts=[
            F('amount', 'Float',
              description="The most exposure the entity's netting sets may draw, a positive amount "
                          "in the limit's currency"),
            F('currency', 'Text',
              description='The currency the limit is stated in')]),
        F('clients', 'Table',
          description='The entity and every entity declared under it, whose netting sets all '
                      'draw on this limit'),
        F('sets', 'Integer',
          description="How many of the netting sets drawing on the limit have a last run whose "
                      'peak is counted in the usage'),
        F('unrun', 'Integer',
          description='How many of the netting sets drawing on the limit are left out of the '
                      'usage, having no completed run or a last peak that is not a number'),
        F('stale', 'Integer',
          description='How many of the netting sets counted in the usage were last run on a book '
                      'that has moved since, each counted at the peak of that run'),
        F('usage', 'Float',
          description="The sum of each drawing set's peak potential future exposure at the "
                      'highest percentile its last run reports, a negative peak counting as '
                      "nought, in the limit's currency, blank where no peak is counted or the "
                      'peaks are in other currencies or at different percentiles'),
        F('headroom', 'Float',
          description='The limit less the usage, negative where the limit is breached, a stale '
                      "set counted at its last run's peak, blank while any drawing set is unrun "
                      'or the usage is not known; on a credit charge, the limit less the usage '
                      "with the trade, its set's peak read off the charge's run on the dates of "
                      'the set with the trade in it, so it is not the XVA view\'s headroom less '
                      'the increment'),
        F('breached', 'Bool',
          description='True where the usage exceeds the limit, blank where the usage is not known'),
        F('not_comparable', 'Text',
          description="Why no usage is stated where a set's exposure is reported in another "
                      "currency than the limit's or at another percentile than another set's, "
                      'blank where they are comparable'),
        F('usage_without', 'Float', default=None,
          description="On a credit charge, the usage without the trade asked about, its set's "
                      "peak read off the charge's run without it on the dates of the set with the "
                      "trade in it rather than off the set's row, in the limit's currency, blank "
                      'where it is not known'),
        F('breached_without', 'Bool', default=None,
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
    view = xva_polled()
    return [(limit, [draw for draw in draws_on(limit, view['sets'])
                     if draw[0] != terms['netting_set']])
            for limit in view['limits'] if terms['counterparty'] in limit['clients']]


def pfe_column(columns):
    """The `PFE_` column of the highest percentile among `columns`, None where there is none: the
    exposure a credit limit is held against."""
    found = [column for column in columns if column.startswith('PFE_')]
    return max(found, key=lambda column: float(column[4:])) if found else None


def draws_on(limit, entries):
    """`[(reference, peak, currency, column, stale)]` - what each netting set of `entries`, the XVA
    view's rows (`xva_view`), the book carries against one of `limit`'s clients draws on it: the
    peak of its row's `pfe_column` in the currency its run reported in, the peak None where the row
    states none - a set never run, a run that failed - and whether the book has moved since that
    run (`moved_since`)."""
    draws = []
    for entry in entries:
        if entry['deal_path'] is not None and entry['counterparty'] in limit['clients']:
            peaks = entry['peaks'] or {}
            column = pfe_column(peaks)
            draws.append((entry['reference'], None if column is None else peaks[column]['value'],
                          entry['currency'], column, entry['moved'] is not None))
    return draws


def limit_usage(limit, draws):
    """One credit limit's entry, `{entity, name, limit, clients, usage, headroom, sets, unrun,
    stale, breached, not_comparable}`, over `draws`, what each netting set draws on it (`draws_on`).

    `clients` is the entities the usage covers, the limit's own among them (`credit_limits`).
    `usage` is the sum of the peaks, each floored at nothing: exposure nets inside a netting set
    and adds across sets, so a set that owes the desk nothing takes none of another's away. `sets`
    counts the sets summed, `stale` those among them the book has moved under since their run,
    each counted at its last peak, and `unrun` those with no peak or one that is not a number,
    which are not guessed at: `headroom`, the limit less the usage, is stated where no set is
    unrun, a stale one standing in both at its last peak as `stale` says. Where every set is unrun
    nothing is measured and no usage or breach is stated; an
    entity with no set uses nothing. `breached` is usage above the limit. A peak in another
    currency than the limit's is not converted, and peaks at different percentiles are not added:
    the entry states no usage, and `not_comparable` says so naming both."""
    stated = limit['limit']
    counted = [draw[1:] for draw in draws if draw[1] is not None and not math.isnan(draw[1])]
    peaks = [max(peak, 0.0) for peak, *_ in counted]
    entry = dict(limit, sets=len(peaks), unrun=len(draws) - len(peaks),
                 stale=sum(stale for *_, stale in counted), usage=None, headroom=None,
                 breached=None, not_comparable=None)
    other = sorted({currency for _, currency, *_ in counted} - {stated['currency']})
    columns = sorted({column for _, _, column, _ in counted})
    if other:
        return dict(entry, not_comparable=NOT_COMPARABLE.format(
            stated['currency'], ', '.join(other)))
    if columns[1:]:
        return dict(entry, not_comparable=NOT_ALIKE.format(
            ', '.join(column[4:] for column in columns)))
    if draws and not peaks:
        return entry
    usage = math.fsum(peaks)
    return dict(entry, usage=usage, breached=usage > stated['amount'],
                headroom=None if entry['unrun'] else stated['amount'] - usage)


class XvaRow(Answer):
    """One netting set's row of the XVA view (`projection_entry`): what the book says the set is
    now, beside what its last run said about it."""
    fields = [
        F('reference', 'Text',
          description="The netting set's reference in the book"),
        F('deal_path', 'Text',
          description='Where the set sits in the book file, as a path of positions such as 0/2, '
                      'blank on a row whose set has left the book'),
        F('counterparty', 'Text',
          description="The legal entity the set's credit support terms name as its counterparty, "
                      'whose survival curve its credit charge is priced on, blank where they name '
                      'none'),
        F('collateralized', 'Bool',
          description="True where the set's terms collateralise it, so a run nets its exposure "
                      'against the collateral it holds'),
        F('moves', 'Text', values=list(MOVES.values()),
          description="Which way collateral moves under the set's terms, a threshold at a level no "
                      'value reaches closing its side - a one-way annex - blank where they '
                      'collateralise nothing'),
        F('trades', 'Integer',
          description='How many positions stand under the set at a quantity on the record, counted '
                      'alike for every seat reading, blank where the desk keeps no record'),
        F('waiting', 'Integer',
          description='How many positions under the set have a clip waiting on a second seat, off '
                      'their own tickets and counted alike for every seat reading, blank where the '
                      'desk keeps no record'),
        F('rejected', 'Integer',
          description='How many positions stand under the set at a quantity their tickets read '
                      'rejected, counted alike for every seat reading, blank where the desk keeps '
                      'no record'),
        F('note', 'Text',
          description='Why the row stands with no set in the book - the set has left it and the '
                      "row keeps its last run's numbers - blank on every other row"),
        F('held', 'Container',
          description="What the set's terms in the book file say the bank holds as collateral, "
                      'blank where they collateralise nothing or the set has left the book',
          parts=[
              F('currency', 'Text',
                description='The currency the terms keep the collateral balance in'),
              F('balance', 'Float',
                description='The opening collateral balance the terms state, positive where the '
                            'bank holds collateral and negative where it has posted, in that '
                            'currency')]),
        F('lacks', 'Table',
          description="The price factors the set's terms name that the book's market holds no "
                      "block for, blank where the set has left the book or the book's calculation "
                      'would not work them out'),
        F('cva', 'Float',
          description="The credit valuation adjustment of the set's last run, the expected loss on "
                      "the counterparty's default as a positive cost to the bank, in the row's "
                      "currency as of the run's day, blank unless the set's last run completed"),
        F('fva', 'Float',
          description="The funding valuation adjustment of the set's last run, funding cost less "
                      "funding benefit so that a positive number is a net cost to the bank, in the "
                      "row's currency, nought where the calculation states no funding curve"),
        F('peaks', 'Container',
          description='The largest expected positive exposure (EE) and the largest potential '
                      'future exposure at each percentile the last run reports (PFE 95 at the '
                      "95th) over its dates, each with its value in the row's currency and the "
                      'day it first falls on, blank until the set has a completed run'),
        F('after_collateral', 'Float',
          description="The expected positive exposure on the run's first day, the set's value to "
                      'the bank net of the collateral it holds and nought where the bank owes the '
                      "client, in the row's currency, blank where the set has no completed run"),
        F('currency', 'Text',
          description="The report currency of the row's run, which every amount on the row is "
                      'stated in'),
        F('as_of', 'Text',
          description="When the row's run was filed, on the service's clock, which is neither the "
                      'time of this read nor the day the run priced'),
        F('result_id', 'Text',
          description="The identifier the row's run is filed under among the desk's results"),
        F('plan_hash', 'Text',
          description="The hash of the job the run priced - the set's trades and collateral, the "
                      'calculation, and the market and date the book states over the files it '
                      'names - which a replay builds again'),
        F('values_hash', 'Text',
          description="The hash of the digests of the files the run's job names, its market data, "
                      'calendar, mapping and parameters files, which a replay reads again - not '
                      "of the market's values, so a tick or a date written to the book moves "
                      "the hash of the run's job and leaves this as it was"),
        F('seed', 'Integer',
          description="The random seed the run's calculation states, blank where it states none"),
        F('quasi_seed', 'Integer',
          description="The scramble seed of the run's quasi-random draw"),
        F('error', 'Text',
          description="The engine's own words for why the last run failed, blank unless it failed"),
        F('missing', 'Container',
          description='The price factor the last run failed for want of, and who supplies it, '
                      'blank where it failed for another reason or did not fail',
          parts=[
              F('factor', 'Text',
                description='The price factor the run could not find in the market'),
              F('status', 'Text', values=['missing'],
                description="The factor's state in the market, which is missing"),
              F('supply', 'Container',
                description="The entry of the desk's ticker vocabulary that would supply the "
                            'factor, blank where none would',
                parts=[
                    F('block', 'Text', values=['rates', 'fx_spot', 'fx_vol'],
                      description='The part of the vocabulary the entry sits in: rates for a '
                                  'curve, FX spot for an exchange rate, FX vol for a volatility '
                                  'surface'),
                    F('key', 'Text',
                      description="The entry's name, a curve's or a currency pair's"),
                    F('securities', 'Integer',
                      description='How many securities the entry names'),
                    F('verified', 'Integer',
                      description='How many of those securities the security map holds as '
                                  'verified against a terminal'),
                    F('conventions', 'Bool', default=None,
                      description="Whether a curve's entry declares the curve's conventions, "
                                  'stated on a rates entry alone')]),
              F('note', 'Text',
                description='Who supplies the factor, in a sentence')]),
        F('status', 'Text', values=['done', 'failed', 'never run'],
          description="Where the set's last close-of-business credit run stands, the one its row "
                      'holds until a recalc files another: done, its numbers stand; failed, the '
                      "engine's words say why; never run, none has been filed for the set yet, "
                      'and a recalc asked through the chat or on the XVA tab files one'),
        F('moved', 'Text',
          description="Why the row's numbers may not be the book as it stands - run on another "
                      'day, or the book written since, the job a recalc would run now hashing '
                      'other than the one this run priced however small the write - blank where '
                      'it is the job the run priced or the set never ran'),
        F('recalc', 'Container',
          description='A recalculation of the set still queued or running, blank where none is',
          parts=[
              F('result_id', 'Text',
                description='The identifier the recalculation will be filed under'),
              F('status', 'Text', values=['queued', 'running'],
                description='queued, waiting its turn; running, being priced')]),
        F('overdue', 'Container',
          description="What the set's client owes the bank past its due date on the book's day, "
                      'shown beside the exposure and the limit usage and added to neither, blank '
                      "until the book's diary has been built",
          parts=[
              F('amounts', 'Container',
                description='The money overdue in each currency, the sum the client still owes '
                            'in it, empty where nothing is'),
              F('days', 'Integer',
                description='How many days past its due date the oldest of that money is, blank '
                            'where nothing is overdue')])]


class Funding(Answer):
    """The funding curves a credit run asked now would price its funding adjustment at."""
    fields = [
        F('cost', 'Text',
          description="The curve the next credit run funds its cost at, as the desk's official "
                      'calculation states it now, blank where it states none'),
        F('benefit', 'Text',
          description="The curve the next credit run funds its benefit at, as the desk's official "
                      'calculation states it now, blank where it states none'),
        F('refused', 'Table', default=None,
          description="Why the record will not read the desk's official calculation, in its "
                      'words, where it refuses it')]


class XvaView(Answer):
    """`GET /book/xva`: the last run of each netting set, the funding the next run prices at and
    the credit limits the sets draw on."""
    fields = [
        F('as_of', 'Text',
          description="When this read was answered, on the service's clock, each row saying when "
                      'its own run was filed'),
        F('sets', 'Table', description='One row per netting set, in book order, then each set '
                                       'that has left the book', parts=XvaRow),
        F('funding', 'Container', description='The funding curves a recalculation asked now would '
                                              'price at', parts=Funding),
        F('limits', 'Table', description='One line per credit limit the record declares, none '
                                          'where it declares none or keeps no record',
          parts=CreditLimit),
        F('lacks_refused', 'Table',
          description="Why the book's calculation would not work out which price factors each "
                      "set's terms lack, in its words, blank where it did")]


#: What a credit charge says of one of its numbers: the set's number with the trade, without it
#: and the first less the second.
STEPPED = [
    F('with', 'Float',
      description="The set's number with the trade, in the charge's currency, run on the dates "
                  'of the set with the trade in it'),
    F('without', 'Float',
      description="The set's number without the trade, in the charge's currency, run on the same "
                  'dates and paths as the number with it, those of the set with the trade in it, '
                  "so it is read against that number alone and is not the set's row on the XVA "
                  "view, which runs on the set's own dates"),
    F('increment', 'Float',
      description='The number with the trade less the number without it, positive where the '
                  'trade adds to it: the charge is read as this difference')]


class Increment(Answer):
    """A credit charge, `stats.Increment` of a what-if asked for its XVA increment
    (`IncrementJob`): what a trade does to the netting set it goes into, both runs on one set of
    paths."""
    fields = [
        F('netting_set', 'Text',
          description='The netting set the trade goes into'),
        F('counterparty', 'Text',
          description="The legal entity the set's credit support terms name as its counterparty, "
                      'blank where they name none'),
        F('currency', 'Text',
          description='The report currency of the what-if, which every amount of the charge is '
                      'stated in'),
        F('paths', 'Container', description='The simulation both runs drew on', parts=[
            F('seed', 'Integer', description='The random seed both runs drew'),
            F('dates', 'Integer',
              description="How many simulation dates each run priced on, the set's and the "
                          "trade's together"),
            F('factors', 'Table',
              description='The price factors both runs simulated'),
            F('count', 'Integer', description='How many paths each run priced')]),
        F('cva', 'Container', parts=STEPPED,
          description="The set's credit valuation adjustment, a positive cost to the bank, with "
                      'the trade, without it and the increment'),
        F('fva', 'Container', parts=STEPPED,
          description="The set's funding valuation adjustment, a positive net cost to the bank, "
                      'with the trade, without it and the increment'),
        F('peaks', 'Container',
          description="The set's largest expected positive exposure (EE) and largest potential "
                      'future exposure at each percentile the runs report (PFE 95 at the 95th) '
                      "over their dates, each the peak's value and the day it first falls on with "
                      'the trade and without it, beside the increment between the two values: '
                      'both sides run on the dates of the set with the trade in it, so the side '
                      "without it is not the XVA view's peak"),
        F('limits', 'Table', parts=CreditLimit,
          description='Each credit limit the set draws on, its usage read with the trade, absent '
                      'where no limit covers the counterparty')]


def xva_entries(document, rows=None):
    """The projection's rows joined with `document`'s own set list (`projection_entry`): every set
    the book carries, in its order, then each row whose set has left it. Nothing is loaded. `rows`
    is the projection's `sets` where the caller has read it, the file read here where not."""
    rows = read_projection()['sets'] if rows is None else rows
    entries, seen = [], set()
    for deal_path, node in netting_sets(document):
        deal = node['Instrument']['.Deal']
        reference = deal.get('Reference')
        counterparty, collateralized = set_terms(deal)
        seen.add(reference)
        entries.append(projection_entry(
            rows.get(reference), reference=reference, deal_path=deal_path,
            counterparty=counterparty, collateralized=collateralized,
            moves=collateral_moves(deal)))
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
    if not set_terms(terms)[1]:
        return None
    stated = declared_defaults(instruments.NettingCollateralSet, terms)
    return {'currency': spine.package().projections.CSA.balance_currency(stated),
            'balance': stated['Opening_Balance']}


class XvaProfile(Answer):
    """`GET /book/xva/{reference}/profile`: one netting set's exposure profile, off its row."""
    fields = [
        F('reference', 'Text', description='The netting set the profile is of'),
        F('result_id', 'Text', description='The run the profile comes from'),
        F('as_of', 'Text',
          description="When that run's row was filed, on the service's clock"),
        F('moved', 'Text',
          description="What the set's row says of the run beside the book as it stands "
                      "(`XvaRow`'s `moved`), blank where the run priced the job a recalc would "
                      'run now'),
        F('profile', 'Container', description='The exposure on each date the run priced, in the '
                                              "report currency its XVA row names", parts=[
            F('columns', 'Table',
              description='The exposure columns: EE the expected positive exposure, ENE the '
                          'expected negative exposure, and PFE with a percentile, such as PFE 95, '
                          "the potential future exposure at that percentile of the set's value"),
            F('index', 'Table',
              description="The profile's dates, the first being the day the run priced"),
            F('data', 'Table',
              description='One row per date, one exposure per column')])]


@app.get('/book/xva/{reference}/profile', summary="One netting set's exposure profile, off its row")
def book_xva_profile(reference: str):
    """`{reference, result_id, as_of, moved, profile}` - the exposure profile the netting set's last
    run filed on its row, `{columns, index, data}`, every day `YYYY-MM-DD`, under the run it came
    from, with what the XVA view's row says of that run (`moved_since`). 404 where the XVA view
    reads no completed run of the set (`projection_entry`)."""
    row = read_projection()['sets'].get(reference)
    if projection_entry(row)['status'] != 'done':
        raise HTTPException(404, 'no exposure profile is filed for {!r}: it has no run that '
                                 'completed - recalc the set'.format(reference))
    return {'reference': reference, 'result_id': row['result_id'], 'as_of': row['as_of'],
            'moved': next(entry['moved'] for entry in xva_polled()['sets']
                          if entry['reference'] == reference), 'profile': row['profile']}


#: What a tick cannot do without, in the one wording every market verb refuses in (`bootstraps`).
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


def bootstraps(market):
    """Refuse by name a `market` declaring no `Bootstrapper Configuration`, which turns no quote
    into a price factor (`NO_BOOTSTRAPPER`)."""
    if not market['Bootstrapper Configuration']:
        raise ValueError(NO_BOOTSTRAPPER)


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
    """The market write as ONE edit closure over a wire document, for `Book.mutate`, the one every
    market verb rides: each path of `retire` deleted from the explicit block (its system date
    first stated back to the file's day, `curve_edit`), the quote blocks installed or value-updated
    - those named `authored` dropped and installed anew - the `Price Factors` patch applied
    (`QUOTE_NOT_A_PATCH`), and the bootstrap run, `(write, outcome)` back.

    `bootstrap` is `'Yes'`/`'No'`, or None to run it iff quotes arrived or an entry was retired
    from a market declaring a bootstrapper. It covers what moved (`bootstrap_selection`), named
    under `bootstrapped` where narrowed, and every block of `families`, whose entries the write
    added (`configure`); a bootstrap that reports an error, or raises one, writes nothing and
    answers its messages under `refused`. The explicit block gains the factors the patch states
    and the bootstrap changed, and no factor of the file's that stood still. `reading` makes the
    contexts it loads on (`spine.reading`).
    """
    market = explicit(document)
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
    # a block authored here is dropped and installed anew, ahead of the blocks a tick moves
    for name in sorted(quotes, key=lambda name: (name not in authored, name)):
        if name in authored:
            market.get('Market Prices', {}).pop(name, None)
        elif name in standing:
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
    if wants_bootstrap:
        bootstraps(params)
    if not (wants_bootstrap or patch):
        return bool(outcome['installed'] or outcome['updated'] or retire), outcome

    standing = as_json(params['Price Factors'])
    context.patch_market(patch)
    only = bootstrap_selection(params, outcome, patch, families) \
        if wants_bootstrap and not retire else None
    if wants_bootstrap:
        # `Config.bootstrap` reports a family that could not run at ERROR and carries on
        with utils.CapturedErrors() as captured:
            try:
                context.bootstrap(only)
            except (KeyError, ValueError) as error:
                return False, {'refused': [refusal(error)]}
        if captured.messages:
            return False, {'refused': captured.messages}
    written = as_json(params['Price Factors'])
    moved = set(patch).union(rewrote(standing, written))
    if moved:
        market.setdefault('Price Factors', {}).update(
            (name, block) for name, block in written.items() if name in moved)
    return True, dict(outcome, patched=sorted(patch),
                      new_factors=sorted(set(written) - set(standing)),
                      **({} if only is None else {'bootstrapped': sorted(only)}))


@app.post('/book/market', summary="Tick the book's market - quotes in, values patched, bootstrapped")
def book_market(request: dict):
    """`{quotes?: {name: block}, patch?: {factor: {field: value}}, retire?: [[section, key, ...]],
    bootstrap?: 'Yes'|'No'}`.

    Quote blocks are installed, or ticked where an update moves only each point's
    `Quoted_Market_Value`, two-way sides and `Timestamp` - a moved structure refuses by name -
    `patch` is the values delta `patch_market` takes, less the `Market Prices` half
    (`QUOTE_NOT_A_PATCH`), and `retire` deletes each entry the explicit block states by its path
    from the section down, so the file's stands again. The bootstrap (by default, iff quotes
    arrived) runs in the same atomic write (`market_edit`); one that complains writes nothing and
    answers `{written: false, refused}` in its own words. `written` is the write. `actor` is the
    seat writing it (`marking`).
    """
    marking(request, 'market_tick')
    live = live_book()
    with refusals():
        return live.mutate(lambda document, etag: market_edit(
            document, request.get('quotes', {}), request.get('patch', {}),
            request.get('bootstrap'), retire=request.get('retire', ())))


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


#: `(seat, act)` of the market write a request or the job it queued was admitted to (`marking`),
#: which the write files the trail of where it lands (`trailed`); None on a desk keeping no record.
MARKING = contextvars.ContextVar('marking', default=None)


def marking(request, attempted):
    """Let the seat `request` names write the market - market data and its set-up are the marking
    seat's (`written`) - or refuse in the record's own words, the denial of `attempted` landed.
    Every seat where no home is configured. Under a home the seat and `attempted` stand for the
    rest of the request (`MARKING`), so the write it makes leaves its trail."""
    verb, refused, anywhere, (book,) = written(attempted)
    spine.entitled(verb, request.get('actor'), book, attempted, refused, anywhere)
    if spine.configured():
        MARKING.set((spine.actor(request.get('actor')), attempted))


def market_entries(document):
    """`{(section, name): value}` of what `document`'s market is read from: each entry of each
    section of its explicit market, and each other field of its merge - the file it names - and of
    every other part of its `Calc` but its deals."""
    calc = document['Calc']
    merge = dict(calc.get('MergeMarketData') or {})
    explicit = merge.pop('ExplicitMarketData', None) or {}
    sections = dict({key: part for key, part in calc.items()
                     if key not in ('Deals', 'MergeMarketData')}, MergeMarketData=merge, **explicit)
    return {(section, name): value for section, part in sections.items()
            for name, value in (part.items() if isinstance(part, dict) else [(section, part)])}


def trailed(marked, text, document):
    """File the trail of the market write `marked`, `(seat, act)`, that moved the market of the
    book from the file's `text` to `document`: what it moved by name, never a value, and the
    market's stamp either side (`market_stamp`); where it moved the book's day, the carry to the
    day before the new one of what the old day's diary leaves unpaid (`carrying`), that diary read
    on this thread, answered as filed. None where no market write was admitted or it moved
    nothing."""
    if marked is None:
        return None
    # both sides as the file holds them, so a value is compared in the one spelling JSON has
    before, after = json.loads(text), json.loads(json.dumps(document))
    was, now = market_stamp(before), market_stamp(after)
    if was == now:
        return None
    old, new = market_entries(before), market_entries(after)
    moved = {key[1] for key in set(old) | set(new) if old.get(key) != new.get(key)}
    carry = {}
    if spine.base_day(before) != spine.base_day(after):
        # the new day's compile reads nothing due before it, so what the old day's diary says
        # is unpaid by then rides on this write, as a close's does
        day = (pd.Timestamp(spine.base_day(after)) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        carry = {'date': day, 'unsettled': carrying(close_verdict(announced(
            before, hub_diary(before, here=True)['rows']), day)['unsettled'])}
    return spine.market_written(marked[1], sorted(moved), was, now, actor_name=marked[0],
                                book_name=book_name(after), **carry)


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
    solve that fails writes nothing and answers `{written: false, refused}` in the engine's words.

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
        return market_edit(document, {name: block}, {}, 'Yes', authored=(name,), families=added)

    with refusals():
        return dict(live.mutate(edit), block=name,
                    factor='{}.{}'.format(SURVIVAL.__name__, counterparty))


def bootstrapper_entry(document, entry, fields):
    """One `Bootstrapper Configuration` entry, the family named `entry`, with `fields` merged over
    the entry the document's market states, and written into its explicit block where that moves
    it. An entry stating no `Prices` is completed with the stem its family routes on - the one key
    `derivus_bootstrap` cannot route without - while one stating another family's keeps it and is
    refused for it. A dial is read against the family's own declaration first, so a number posted
    as text names the dial rather than the cast; constructing the family off the result is the rest
    of the validation, before a quote is read."""
    family = bootstrappers.family_class(entry)
    declared = {f.name: f for f in family.fields}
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


def interpolation_params(document):
    """The `Price Factor Interpolation` the document's own market states, both its halves stated
    where it states none, since the decoder reads each by direct subscript - edited in place."""
    return explicit(document).setdefault('Price Factor Interpolation', {}).setdefault(
        '.ModelParams', {'modeldefaults': {}, 'modelfilters': {}})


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
    params = interpolation_params(document)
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
        params = interpolation_params(document)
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
        return False, {'refused': [
            'Bootstrapper {0} wrote no {1}.* price factor - check the Market Prices section'.format(
                key, written)]}
    return True, {'section': section, 'entry': key, 'dials': dials,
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


def book_base_date(document):
    """The book's own base date as a `datetime.date` - what a curve's benchmarks are rolled off. A
    block authored on it moves its values alone; one authored before it re-rolls. Refused by name
    where the book's market states none."""
    day = market_day(market_of(document))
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

    `derivus_bloomberg` is imported HERE for the reason `BloombergJob` imports it inside `run`,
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


def curve_edit(document, curves, base_date, quotes=None, patch=None, held=(), stated=False,
               reading=Context, families=()):
    """Curve blocks installed as ONE edit closure for `Book.mutate`, with `quotes` and the values
    `patch` riding the same write, then bootstrapped through `market_edit` where the book declares
    a `Bootstrapper Configuration`: what moved, every block of the `families` the caller added, and
    every other configured family where the book's date moves.

    A block whose plan moved is authored again (`authored`); one whose plan stands moves its values
    alone. `base_date`, the day the blocks were authored on, is stamped onto both of the book's
    dates, and where it moves the book, or is `stated`, every other curve block is re-authored on
    it (`curve_quotes`), one it cannot read named under `held_out` beside `held`. A date behind the
    book's refuses by name unless `stated`. `reading` makes the contexts it loads on
    (`spine.reading`).
    """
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
    market.setdefault('Market Prices', {})  # stated, a block in it or none
    reauthored = [name for name in sorted(curves) if name in loaded['Market Prices']
                  and partition_market_price(loaded['Market Prices'][name])[0]['instrument']
                  != partition_market_price(curves[name])[0]['instrument']]
    before = dict(market.get('Price Factors', {}))
    # a credit or an inflation solve, or an option fit, reads the date, which no family declares;
    # the curves are re-authored here, a block that cannot be left standing as it is
    configured = loaded['Bootstrapper Configuration']
    outcome = market_edit(document, dict(quotes or {}, **curves), patch or {},
                          'Yes' if configured else 'No',
                          authored=reauthored, reading=reading, families=[
                              family for family in configured if family != CURVE_BOOTSTRAPPER]
                          if dated else families)[1]
    # the dates stamped above are a write of their own, whatever the market edit moved
    write = 'refused' not in outcome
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
    """Every `InterestRatePrices` block the book carries, re-authored under its own conventions with
    its used rows re-priced off `source` - `(blocks, held out, date)`: a row the screen refuses
    held out by name, a block this emitter cannot read named and left as it stands, and the blocks
    authored on the latest print where that is later than `base_date`, the book's day unless the
    trip snapped a later one. No `source` re-rolls the rows as they stand onto `base_date`, a day a
    desk stated. `reading` makes the contexts it loads on (`spine.reading`).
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

    `interpolation` is this curve's own scheme, stated as a `Price Factor Interpolation` rule in
    the same write and before the solve, blank removing it; left out, the rule stands as it is.

    A tenor says what a row is: `ON` and the curve's declared front are deposits, `1Mx4M` a FRA,
    `6M1M` a forward-starting swap, anything else a spot swap, rolled against the book's own
    calendar file. A row carries its own `quote`, or a `security` this workstation's terminal
    prices it off; an unquoted row refuses by name.

    The block is authored, never ticked, the `InterestRate` entry added where the book configures
    none, and it and what reads it re-solved in one atomic write; a bootstrap that complains writes
    nothing and answers `{written: false, refused}` in its own words. Prints later than the book's
    day roll the book onto them (the snap sets the date), and a book that rolled past them
    meanwhile refuses by name. Answers the day authored on, the block, its knots and the factors
    rewritten. `actor` is the seat writing it (`marking`).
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

        return dict(live.mutate(edit), block=name, knots=[
            row['Tenor'] for row in block['instrument']['Points'] if row['Use'] == 'Yes'])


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
    """What this desk is set up with - the first call a client makes: the market's `base_date`
    (what its curves roll off) and `base_currency`; the calculation, its `Base_Date` the day the
    book is valued as of and the inner path count a simulated deal is priced on, named with the
    remedy where the book states fewer than the declaration; how many deals it holds, as
    `file_positions` reads the file's trades, and its netting sets; each curve with its knots,
    scheme, latest print and held-out benchmarks; each vol surface's quote stamp; the spot models
    fitted; the last XVA per set, its `XvaRow` trimmed to its staleness columns and `moved`, what
    the XVA view's row says of its run (`moved_since`); and `terminal`.

    Under a home `spine` (`SpineBlock`) says the LSN the file was hydrated at and how far the
    record has moved since, `paper` the LSN of the last entity or agreement declaration, and
    `close` the market the P&L is closed on, whether a close stands and whether the book is marked
    on it; what the two disagree about is `/book/reconcile`. Kept on the book under its `poll_key`
    over the XVA file (`polled`), `terminal` read beside it on every poll.
    """
    return dict(polled(live_book(), 'status', status_of, xva_path()), terminal=terminal_status())


def status_of(document, etag):
    """`GET /book/status`'s answer for `document` at `etag`, less its `terminal`: one parse and
    one market, every part read off them, the XVA file and the record."""
    market, rows = market_of(document), read_projection()['sets']
    moved = moved_since(document, rows)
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
        'base_currency': structures.base_currency(market),
        # the inner path count is the one number a quote and a mark share, so a book stating too
        # few for a simulated deal is NAMED here with the remedy rather than healed behind the desk
        'calculation': {'Object': calculation.get('Object'),
                        'Currency': structures.reporting_currency(document),
                        'Base_Date': spine.base_day(document),
                        'paths': calculation.get('MCMC_Simulations') or structures.declared_paths(),
                        'paths_note': structures.thin_paths(calculation)},
        'deals': sum(not is_set(node) for _, node in walk_job_deals(document, is_set)),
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
        'xva': [dict({key: row[key] for key in ('reference', 'status', 'as_of', 'cva', 'fva')},
                     moved=moved.get(row['reference'])) for row in xva_entries(document, rows)],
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
    document's `market_stamp`; a client naming the current one is answered no market and no
    credit, and none is built."""
    document, etag = live_book().read()
    current = market_stamp(document)
    market = None if stamp == current else market_of(document)
    return JSONResponse({'etag': etag, 'stamp': current, 'market': market,
                         'credit': None if market is None else held_credit(market)})


@app.post('/book/date', summary="Set the book's calculation date - curves re-rolled, re-solved")
def book_date(request: dict):
    """`{base_date}` - an ISO day, or the wire `{'.Timestamp': ...}` the book answers with - set as
    both the book's dates, `System Parameters.Base_Date` and `Calculation.Base_Date`, back as
    readily as forward (`curve_edit`, `stated`). Every curve block is re-authored on the new day
    from its own rows, one it cannot read named in `held_out`, and every configured family
    re-solved in the same atomic write; a bootstrap that complains writes nothing and answers
    `{written: false, refused}` in its own words. `actor` is the seat writing it (`marking`).
    """
    marking(request, 'base_date')
    live = live_book()
    with refusals():
        base_date = read_stamp(request['base_date'])
        return live.mutate(lambda document, etag: curve_edit(
            document, {}, base_date, stated=True))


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


def job_edit(edit, *args, **kwargs):
    """`edit(*args, **kwargs)`, a market edit's `(write, outcome)`, with a refusal it raises
    answered as one it returns, `{refused}` and nothing written: a queued job's outcome is its one
    answer, where a route refuses the request with a 422."""
    try:
        return edit(*args, **kwargs)
    except (ValueError, KeyError) as error:
        return False, {'refused': [refusal(error)]}


#: What one trip to the terminal came back with: the quote blocks, the re-authored curve blocks,
#: the spots as a values patch, the rows and blocks it could not read, the currencies it could not
#: route, the day the prints were snapped, and the refusals of the late securities that stopped it.
Snapped = namedtuple('Snapped', 'quotes curves spots held unrouted as_of late')


def market_fetch(source, mapped, document, pairs, note, surface=None, as_of=None):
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
        mapped, pair, **(surface or {})) for pair in pairs], routes, base, note)
    if late:
        return Snapped({}, {}, {}, [], unrouted, None, late)
    note('valuing the curve rows', len(pairs), len(pairs))
    curves, held, as_of = curve_quotes(source, document, as_of)
    return Snapped(quotes, curves, spots, held, unrouted, as_of, [])


class Progressing:
    """A queued job minutes long, which says where it has got to on the result it runs under and
    answers what it did under `stats.<STATS>`: every key `BLANK` names, what the job adds over
    them, and the trip's wall time since it `started`."""

    STATS, BLANK = None, {}

    def run_job(self):
        """The job run, its clock started for `outcome`."""
        self.started = time.perf_counter()
        return self.run()

    def note(self, note, done=0, total=0):
        EXECUTOR.progressed(self.result_id, note, done, total)

    def outcome(self, **fields):
        """The job's account of itself, as `run_job` answers it."""
        return None, {'Results': {}, 'Stats': {self.STATS: dict(
            self.BLANK, **fields, seconds=round(time.perf_counter() - self.started, 2))}}

    def submit(self, lane, act, actor, book):
        """This job queued in `lane` under the seat `actor` over `book`, filed under the hash of
        `act` and the submission clock - an ACT, a trip to the terminal or a quote given, rather
        than a function of the files, so two asks are two acts and never one coalesced result
        (`queued`)."""
        self.result_id = content_hash(dict(act, at=time.perf_counter()))
        return queued(Job(self.result_id, self, {}, lane, actor=actor, book=book))


class BloombergJob(Progressing):
    """A terminal round trip as ONE unit of queued work: the security map provisioned, every
    requested surface fetched and checked, every curve block the book carries re-valued off its own
    rows, the book's own spots re-crossed, and the lot installed and bootstrapped in one write, the
    outcome under `stats.Bloomberg`. `derivus_bloomberg` is imported INSIDE `run`, blpapi living
    only on a terminal workstation. `routine` is the metronome's mode, which checks for the map
    before opening a session and never provisions one.
    """

    #: What a poller reads off `stats.Bloomberg`, and the metronome logs a landed tick by: every
    #: answer carries these five keys, and a write adds the edit's own.
    STATS = 'Bloomberg'
    BLANK = {'written': False, 'refused': [], 'held_out': [], 'unrouted': [], 'spots': {}}

    def __init__(self, book, scope, routine=False):
        self.book, self.scope, self.routine = book, scope, routine

    def run(self):
        from derivus_bloomberg import discover
        from derivus_bloomberg.errors import BloombergFXError
        from derivus_bloomberg.session import BloombergSession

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
            # the metronome reads `refused` off these Stats, where a raise is a job error
            written = self.book.mutate(lambda document, etag: job_edit(
                curve_edit, document, snapped.curves, snapped.as_of, snapped.quotes, snapped.spots,
                snapped.held))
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
    with refusals():
        bootstraps(market_of(document))
    # the tick is TELEMETRY - a repaint superseded by the next one before anything could cite it -
    # and light, or the book stops ticking for a whole-book recalc and then drains a burst of stale beats
    return BloombergJob(live, scope, routine).submit(
        spine.TELEMETRY, {'book': etag, 'bloomberg': scope}, actor or spine.hub(),
        book_name(document))


@app.post('/book/bloomberg', summary="Fetch the desk's surfaces and curve rows and tick the book")
def book_bloomberg(request: dict):
    """`{pairs?: [PAIR], expiries?: [LABEL], pillars?: [DELTA], actor?}` - the whole tick,
    terminal to book, as one queued job (`BloombergJob`): the job `DV_Service --tick SECONDS`
    submits on a cadence, which this forces between beats, provisioning the security map where the
    workstation has none, which a beat never does.

    The scope defaults to every `fx_vol` pair the map carries, at the expiries it verified and the
    pillars `security_map.fx_vol_definition` defaults to. The surfaces, every curve block's rows and
    every routed `FxRate.<ccy>.Spot` are fetched on one trip and land in one atomic write through
    the seam `/book/market` uses; a late print refuses the whole tick by name.

    Answers `{result_id, status}` like `/execute`, the outcome under `stats.Bloomberg`: the write's
    own keys beside `held_out`, the curve rows the screen refused, `spots` re-crossed and
    `unrouted` the currencies no verified pair routes. `actor` is the seat writing the market
    (`marking`) and the one the queue admits the job under.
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


#: The desk's own vocabulary under `DV_HOME`: its seed, the candidates it could quote, and its
#: security map, what a terminal verified.
SEED_FILE, MAP_FILE = 'seed.json', 'security_map.json'


def vocabulary_files():
    """The paths of the desk's own vocabulary, its seed and its security map (`desk_seed`,
    `desk_map`), as a read keyed on them stamps them (`settled`)."""
    return [os.path.join(dv_home(), name) for name in (SEED_FILE, MAP_FILE)]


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
    path = os.path.join(dv_home(), SEED_FILE)
    if not os.path.isfile(path):
        return None
    backup = '{}.bak_{}'.format(path, datetime.datetime.now().strftime('%Y%m%d%H%M%S%f'))
    shutil.copyfile(path, backup)
    return backup


#: Held over a read, edit and write of one of the desk's own files, so edits landing together each
#: keep the others'. The process's and not a book's (`Book.lock`): the files outlive a book served.
DESK_LOCK = threading.Lock()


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
    with DESK_LOCK:
        try:
            seed, candidates = seed_entry(block, key, request.get('entry'))
        except (BloombergFXError, ValueError) as error:
            raise HTTPException(422, str(error))
        backup = keep_seed()
        return {'written': True, 'block': block, 'key': key, 'candidates': candidates,
                'backup': backup, 'seed': write_desk_file(SEED_FILE, seed)}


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

    `derivus_bloomberg` is imported INSIDE `run`, the `BloombergJob` precedent. The outcome is
    a FILE write rather than tables, so it rides the run's Stats under `Securities`, and progress
    rides the running result the way a tick's does.

    THE LEDGER IS RE-ASKED and nothing already verified is: a rejection is one day's answer from
    one terminal, so every rejected name in scope is probed again and one that prices now lands in
    the map, while a seed that gains a curve costs the terminal that curve's new names and no more.
    """

    STATS = 'Securities'

    def __init__(self, scope):
        self.scope = scope

    def run(self):
        from derivus_bloomberg import discover
        from derivus_bloomberg.session import BloombergSession

        as_of = datetime.date.today()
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
            written=True, map=write_desk_file(MAP_FILE, mapped), verified=covered,
            drifted=drifted, revived=revived, unknown=sorted(named - set(covered)),
            added={item.candidate.security: item.verdict for item in verdicts})


def submit_verify(scope, actor=None):
    """The verification of `scope` as a queued job, admitted under the seat `actor` that asked."""
    return VerifyJob(scope).submit(spine.TELEMETRY, {'securities': scope}, actor, book_served())


@app.post('/book/securities/verify', summary='Re-verify the ticker vocabulary against the terminal')
def book_securities_verify(request: dict):
    """`{block?, key?, securities?, actor?}` - the named scope re-verified against THIS
    workstation's terminal, as one queued job admitted under the seat `actor`.

    The scope is a `block`, a `key` inside it - a curve, a currency or a pair - or the `securities`
    to re-ask about by name, which grows nothing; nothing stated is the whole vocabulary. Answers
    `{result_id, status}` like `/execute`, the outcome under `stats.Securities`: `verified` the
    entries re-probed, `drifted` those renamed, unpriced, stale or gone, by their paths, `added`
    each candidate the map had never heard of with its verdict, `revived` each rejected name that
    prices now, and `unknown` a ticker the map does not carry; the map is rewritten atomically.
    A workstation with no terminal refuses by name, after the seat writing it (`marking`).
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
        spellings = ([security_map.pair_name(named)] if block == 'fx_vol' else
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
    from derivus_bloomberg import security_map

    prices = market_of(document)['Market Prices']
    return sorted(security_map.pair_name(name.split('.', 1)[1]) for name in prices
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
    curve fetched, and the lot installed and bootstrapped in one atomic write through the curve
    verb's edit (`install`), what could not be filled named under `not_supplied`.
    `derivus_bloomberg` is imported inside `run`, as `BloombergJob` imports it, and the outcome
    rides the run's Stats under `Setup`.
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

    def run(self):
        from derivus_bloomberg import discover, ir_curve, security_map
        from derivus_bloomberg.errors import BloombergFXError
        from derivus_bloomberg.session import BloombergSession

        today = datetime.date.today()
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
                    write_desk_file(MAP_FILE, mapped)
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
        base = structures.base_currency(carried)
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
        answer.update(self.book.mutate(lambda document, etag: job_edit(edit, document, etag)))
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
    everything the book lacks, built end to end as one queued job (`SetupJob`).

    The want-list is `GET /book/dependencies`'s: for a `pair` its surface, both legs' spots and the
    curve each discounts on, for a `deal` or a `deal_path` the walk of that subtree; nothing
    missing writes nothing and asks no terminal. In one trip every supplying seed entry is
    discovered scoped and the map rewritten, every wanted print checked for freshness before any is
    fetched, and the lot installed and bootstrapped in one atomic write of the book.

    Answers `{result_id, status}` like `/execute`, the outcome under `stats.Setup`: `written`,
    `installed` the factors written, `refused` what refused the write (only with `written: false`),
    `not_supplied` `{factor, reason}` for each want not filled, and `check` what a trader should
    look at. Refused 422 at submission, after the seat writing it (`marking`), where this
    workstation has no terminal, the book declares no `Bootstrapper Configuration`, the pair is one
    this desk's vocabulary does not spell, or the `deal` one the booking verb would refuse.
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'market_setup')
    live = live_book()
    document, etag = live.read()
    with refusals():
        bootstraps(market_of(document))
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


def spot_model_reach(document, pair, family):
    """What a fit of `family` on `pair` prices on the book `document` is, in words: each deal type
    honouring the family the book holds trades of on the pair, pinned to it or left lognormal
    (`structures.priced_under`), and what a quote made now prices under and its acceptance pins."""
    market, legs = market_of(document), structures.split_pair(pair)
    held = Counter(
        block['Object'] for block in held_deals(priced(document))
        if family in getattr(deal_class(block.get('Object')), 'spot_models', ())
        and {block.get('Underlying_Currency'), block.get('Currency')} == set(legs))
    told = ['{}, {} trade{} {}'.format(
        kind, held[kind], 's' * (held[kind] != 1),
        'pinned to {} and priced under this fit'.format(family)
        if structures.priced_under(market, kind, *legs)[0] == family
        else 'not pinned and staying on the lognormal reading') for kind in sorted(held)]
    return ('On {} this book holds {}. A quote made now prices under {f}, and accepting it pins '
            'its deal type to {f} for the whole book'.format(
                pair, '; '.join(told) or 'no trade a {} fit prices'.format(family), f=family))


def spot_model_edit(document, pair, family):
    """The calibration as ONE edit closure over a wire document, for `Book.mutate`: the quote block
    authored off the book's own built surface and installed through `market_edit`, `authored`
    since its strikes move with the surface, and the fitted factor landing with it in one atomic
    write. The family's entry is borrowed for the run where the book declares none and handed
    back after, since a book left declaring it would refit on every tick.
    """
    market = explicit(document)
    bootstraps(market_of(document))
    calibrator, name, block = spot_model_block(document, pair, family)
    # the section is keyed by what a family writes, and its entry names the stem it routes on
    entry = calibrator.__name__
    borrowed = configure(document, [entry])
    written, outcome = job_edit(market_edit, document, {name: as_json(block)}, {}, 'Yes',
                                authored={name}, families=borrowed)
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
                                     if key != 'Property_Aliases'},
                         **({'reach': spot_model_reach(document, pair, family)} if written else {}))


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

    def run(self):
        # minutes behind one result id, so the worker says what it is doing
        self.note('fitting {} to {} against its own vega-weighted ladder'.format(
            self.pair, self.family), 0, 1)
        return self.outcome(**self.book.mutate(
            lambda document, etag: spot_model_edit(document, self.pair, self.family)))


@app.post('/book/model', summary="Calibrate one pair's spot model off its built surface")
def book_model(request: dict):
    """`{pair, family?}` - fit one FX pair's spot-model parameters against the vega-weighted vols
    the family's own ladder, its `Bootstrapper Configuration` entry, reads off the surface the book
    carries, and land them in it (`spot_model_edit`). `family` defaults to
    `structures.Structure.spot_model`, the model an accrual leg is pinned to.

    On request, never on the tick: queued at the heavy cost class, the family borrowed into the
    configuration for the run and handed back. Answers `{result_id, status}` like `/execute`, the
    outcome under `stats.SpotModel`, the id keyed on the book and the desk's vocabulary. Refused
    on the request thread, after the seat writing it (`marking`), on a pair the book carries no
    built surface for and a family that calibrates nothing off one.
    """
    marking(request, 'spot_model')
    live = live_book()
    document, etag = live.read()
    pair, family = request.get('pair'), request.get('family') or structures.Structure.spot_model
    if not pair:
        raise HTTPException(422, 'a calibration names the pair it fits, e.g. {"pair": "USDZAR"}')
    with refusals():
        # one pair grammar across the verbs: the quote verbs' USDZAR / USD/ZAR and the factor's
        # own USD.ZAR all name the surface FXVol.USD.ZAR
        pair = '{}.{}'.format(*structures.split_pair(pair))
        # the pre-flight IS the emitter, run on the read copy and thrown away: every refusal it
        # names is a fact about the book a desk must hear now rather than poll for
        block_name = spot_model_block(document, pair, family)[1]
    # content addressed on the book it fits and the vocabulary its prior is read from: the same
    # calibration over both unmoved is one execution, and asking again after a tick refits
    result_id = content_hash({'book': etag, 'model': [family, pair],
                              'vocabulary': [settled(path) for path in vocabulary_files()]})
    return dict(queued(Job(result_id, SpotModelJob(live, pair, family, result_id), {},
                           spine.CURIOSITY, actor=request.get('actor'), book=book_name(document)),
                       HEAVY), factor=spot_model_factor(family, block_name))


class Metronome:
    """`DV_Service --tick SECONDS` - the background market ticker, a thread that submits every beat
    through `submit_bloomberg`, the seam `/book/bloomberg` rides, and adds a clock: a beat whose
    predecessor is still queued or running is skipped, as the executor's own store says; a routine
    beat never provisions; and a failed one is a warning line naming the cause, `TICK_FAILURES` in
    a row stretching the interval `TICK_STRETCH`-fold until one succeeds.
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
    """A solve as one unit of queued work: `derivus.solve_deal_field` on the worker, each iterate
    taking the calendar off one load of the book (`Context.reading`), its answer under the run's
    `Stats['Solved']` with the `deal` asked, the field set and its margin
    (`structures.margined`)."""

    def __init__(self, document, deal_path, solve, deal, margin=None):
        self.document, self.deal_path, self.solve = document, deal_path, solve
        self.deal, self.margin = deal, margin

    def run_job(self):
        solved, evaluations, residual, out = solve_deal_field(
            self.document, self.deal_path, reading=load(self.document).reading, **self.solve)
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


#: What a read of the desk's quotes says beside them (`quote_read`).
QUOTE_READ = [
    F('as_of', 'Text',
      description="When this read was answered, on the service's clock, which where each quote "
                  'stands is measured to'),
    F('firm_seconds', 'Integer',
      description="How long a quote stays firm under the book's quote policy now, in seconds, "
                  'blank where it declares no window'),
    F('policy_refused', 'Text',
      description="Why the book's quote policy will not read, blank where it reads")]

#: Where a quote stands at the read that carried it (`quote_stands`).
STANDS = [
    F('stands', 'Text',
      values=['firm', 'quoted', 'accepted', 'refused', 'lapsed', 'booked'],
      description='Where the quote stands, the open first: firm, inside its window; quoted, no '
                  'window is declared; accepted, the client took it and no tier admitted the '
                  "fill; refused, the book's quote policy will not read; lapsed, past its "
                  'window; booked, its trade is in the book'),
    F('firm_until', 'Text',
      description='When the firm window closes, blank where the quote is held, no window is '
                  'declared or the time it was given does not read as a time')]

#: An acceptance as filed: where the quote landed on the record and the ticket it books.
ACCEPTED = F('accepted', 'Container', default=None,
             description='The acceptance on the record, once one is filed', parts=[
                 F('lsn', 'Integer',
                   description="The record's position of the accepted quote"),
                 F('ticket', 'Text',
                   description='The ticket the booking carries, which an approval signs')])

#: When a quote was given, and by whom.
QUOTED = [F('quoted_at', 'Text',
            description="When the quote was given, on the service's clock"),
          F('quoted_by', 'Text',
            description='The seat that asked for the quote, blank where none was named')]

#: A hash a quote pinned when it was given beside the one standing at its acceptance.
PINNED = [F('pinned', 'Text', description='The hash the quote pinned when it was given'),
          F('current', 'Text', description='The hash standing when the quote was accepted'),
          F('moved', 'Bool', description='Whether the two differ')]


class Booked(Answer):
    """Where a trade was booked: its fill on the record and the node of the book file holding it."""
    fields = [
        F('lsn', 'Integer',
          description="The record's position of the fill, blank on a desk keeping no record"),
        F('deal_path', 'Text', description='Where the book file holds the trade')]


class Booking(Answer):
    """`POST /book/deals` and `POST /book/quote`: a deal booked, filled, restruck or deleted, or a
    quote accepted - or why not."""
    fields = [
        F('written', 'Bool', description='Whether the book file was written'),
        F('etag', 'Text',
          description='The hash of the book file as the booking leaves it, which a client holding '
                      'another reads the book again on'),
        F('deal_path', 'Text', default=None,
          description='Where the book file holds the trade booked, filled or restruck'),
        F('deleted', 'Text', default=None,
          description='The reference of the deal a delete took out of the book file'),
        F('refused', 'Table', default=None,
          description='Why nothing was booked, a sentence each'),
        F('validate', 'Container', default=None,
          description='What the book with the booking in it says against itself, the whole book '
                      'judged as a validation judges it', parts=[
              F('deals', 'Container',
                description="The messages against each deal of the book, by the deal's reference"),
              F('factors', 'Table',
                description='The price factors the book names that its market holds nothing for'),
              F('calculation', 'Table',
                description="What the declarations of the book's calculation say against it")]),
        F('recorded', 'Container', default=None,
          description='The fill or restrike the record filed for the booking', parts=[
              F('lsn', 'Integer', description="The fact's position in the record"),
              F('actor', 'Text', description='The seat the fact is filed under'),
              F('book', 'Text', description='The book the fact names'),
              F('effective_time', 'Text',
                description='When the fact is true, as the booking stated it, blank where it '
                            'states none and is true when recorded'),
              F('record_time', 'Text',
                description="When the record took the fact, on its writer's clock in UTC"),
              F('event_type', 'Text', values=['fill', 'amendment'],
                description='The kind of fact: fill for a booking or a fill, amendment for a '
                            'restrike'),
              F('event_version', 'Integer',
                description="The version of the record's grammar the fact is written in"),
              F('entitlement_class', 'Text',
                description='The class of seats entitled to read the fact'),
              F('idempotency_tag', 'Text',
                description='The hash of what makes the fact itself, so the same booking sent '
                            'again lands where it stands'),
              F('prev_hash', 'Text',
                description='The hash of the fact before it, which chains the record'),
              F('event_hash', 'Text',
                description='The hash of the fact chained to the one before it'),
              F('coalesced', 'Bool',
                description='Whether the record already held the fact and the booking landed on '
                            'it again'),
              F('instrument', 'Text',
                description='The address of the terms the fill books or the restrike moves'),
              F('amended_to', 'Text', default=None,
                description='The address of the terms a restrike moved the position onto')]),
        F('ticket', 'Text', default=None,
          description="The hash of the book's plan with the trade in it and the trade's own "
                      'fields, which an approval signs'),
        F('tier', 'Container', default=None,
          description="The approval tier the ticket fell in, where the desk's tiers policy routed "
                      'it', parts=[
              F('name', 'Text', description='The tier, as the tiers policy names it'),
              F('four_eyes', 'Bool',
                description="Whether the tier wants a second seat's approval"),
              F('approval_lsn', 'Integer',
                description="The record's position of the approval that stands over the ticket, "
                            'blank where it waits on one'),
              F('fell_past', 'Table',
                description='One sentence per check an earlier tier failed the ticket on, empty '
                            'where it fell in the first'),
              F('size', 'Container',
                description="The ticket's size in the currency of the last cap on its route: its "
                            "largest amount crossed at the book's spots and times its quantity "
                            "(an FX trade's either side, a strip's times its fixings still to "
                            "come, a quote's never below the notional it was struck on), blank "
                            'where no tier caps a notional')]),
        F('waits_on', 'Text', default=None,
          description='Who the ticket waits on, in the words of its tier, where it waits'),
        ACCEPTED,
        F('firmness', 'Container', default=None,
          description="The record's verdict that the quote could still be booked as it was "
                      'given', parts=[
              F('plan', 'Container', parts=PINNED,
                description='The book plan the quote was priced against, and the plan standing'),
              F('pillar', 'Container',
                description='How old the board the quote was struck on was, and the window the '
                            'desk holds it to', parts=[
                    F('age', 'Float',
                      description="The age of the board's oldest stamped quote when the quote was "
                                  'struck, in seconds, blank where none was stamped'),
                    F('window', 'Float',
                      description='The oldest a board may be, in seconds, blank where the desk '
                                  'declares none'),
                    F('firm', 'Bool', description='Whether the board was inside that window')]),
              F('market', 'Container', parts=PINNED,
                description='The market values the quote was struck on, and the values standing'),
              F('firm', 'Bool', description='Whether the quote could be booked'),
              F('refusals', 'Table',
                description='Why it could not, a sentence each, empty where it could')]),
        F('valuation_configuration', 'Container', default=None,
          description='The spot models the quote priced on, which its acceptance added to the '
                      'book'),
        F('booked', 'Container', default=None, parts=Booked,
          description='Where the trade sent again already stands on the record and in the book '
                      'file'),
        F('note', 'Text', default=None,
          description='What a booking sent again found, and that nothing more was filed')]


class PendingQuote(Answer):
    """`GET /book/quote/{quote_id}`: the pending trade filed under a quote, and where it stands."""
    fields = [
        F('quote', 'Container', parts=structures.Quote,
          description='The quote as it was given'),
        F('deal', 'Container',
          description="The structure as the client's paper, which an acceptance books the mirror "
                      'of'),
        F('terms', 'Text',
          description='The hash of what an acceptance books - the trade, its netting set and the '
                      'spot models it adds to the book'),
        F('request', 'Text', default=None,
          description="The client's request as relayed, on a desk keeping a record"),
        F('portfolio', 'Text', default=None,
          description="The node of the book's tree the trade books into, on a desk keeping a "
                      'record'),
        F('pinned', 'Container', default=None,
          description='The book plan and market values the quote was struck on, on a desk keeping '
                      'a record'),
        ACCEPTED,
        F('booked', 'Container', default=None, parts=Booked,
          description='Where the trade was booked, once it is')] + QUOTED + QUOTE_READ + STANDS


class QuoteGiven(Answer):
    """One quote the desk has given, as the list of quotes reads it."""
    fields = [
        F('quote_id', 'Text',
          description='The identifier the quote is filed under'),
        F('unreadable', 'Text', default=None,
          description="Why the quote's file will not read, beside which nothing else is told"),
        F('structure', 'Text', default=None, description='The structure quoted'),
        F('variation', 'Text', default=None,
          description='Which way the structure is dealt, blank where it is dealt one way'),
        F('netting_set', 'Text', default=None,
          description="The client's netting set the trade books into"),
        F('net', 'Float', default=None,
          description="The quote's net in its currency, as the quote itself states it"),
        F('currency', 'Text', default=None, description="The quote's currency"),
        F('charged_on', 'Text', default=None,
          description="The term that carries the desk's charge, or premium where nothing was "
                      'solved and the net is what the client pays'),
        F('premium', 'Container', default=None,
          description='What the client pays for the structure, as the quote states it',
          parts=[F('amount', 'Float',
                        description='The money the client pays, negative where it is paid'),
                      F('currency', 'Text',
                        description='The currency the premium is paid in')]),
        F('portfolio', 'Text', default=None,
          description="The node of the book's tree the trade books into, blank on a desk keeping "
                      'no record'),
        F('reference', 'Text', default=None,
          description="The reference the quote's trade books under, which finds it in the book "
                      'file wherever a deletion ahead of it moves it'),
        ACCEPTED,
        F('booked', 'Container', default=None, parts=Booked,
          description='Where the trade was booked, blank where it is not')] + [
        F(f.name, f.type, default=None, values=f.values, description=f.description)
        for f in QUOTED + STANDS]


class QuotesView(Answer):
    """`GET /book/quotes`: every quote the desk has given, newest first."""
    fields = QUOTE_READ + [F('quotes', 'Table', parts=QuoteGiven,
                             description='Every quote given, newest first')]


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
        book loaded before the live spot moves this copy's, the values vector behind them and the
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
        # a client's declared agreement brings its set, as the acceptance will splice it
        materialised(document, netting_set)
        structures.check_netting_set(document, netting_set)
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
        baseline = live_book().baseline(book, etag)
        materialised(book, parent)
        # a declared window not refused above holds the quote firm
        verdict = check_pins(pending, book, quote_id, firm is not None)
        # no _validated: the model pin edits the book after the verdict, so the verdict is not its
        written, outcome, context = quote_edit(book, pending, baseline)
        if not written:
            return False, outcome
        price, currency = mirror_price(pending['quote'])
        if verdict is None:
            filled = spine_fill(book, outcome['deal_path'], MIRROR_AS_WRITTEN, quote_id,
                                request.get('actor'), price=price, price_currency=currency)
            pending_written(path, pending, booked={'lsn': (filled.get('recorded') or {}).get(
                'lsn'), 'deal_path': outcome['deal_path']})
            return True, dict(outcome, **filled)
        plan = context.plan_hash()
        # ONE ACT: the acceptance is a fact whatever the tier then says, so the quote is filed
        # first and stands where the fill does not follow
        filled = spine_fill(
            book, outcome['deal_path'], MIRROR_AS_WRITTEN, quote_id, request.get('actor'),
            portfolio=pending.get('portfolio'), price=price, price_currency=currency, plan=plan,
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
        pending_written(path, pending, accepted=recorded['accepted'], booked={
            'lsn': filled['recorded']['lsn'], 'deal_path': outcome['deal_path']})
        return True, dict(recorded, **outcome, **filled)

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

    # an idle connection outlives a pause of the event loop while a pricing thread holds the
    # interpreter, so the close never comes due inside the pause ahead of a request waiting in it
    uvicorn.run(app, host=args.bind, port=args.port, timeout_keep_alive=75)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
