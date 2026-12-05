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

"""The one seam between the engine and the book of record - lazy and off by default - and the desk's
readings over it: the diary keyed to the record, the settlement file, the marks and the P&L (`PnL`)
and the collateral calls (`Collateral`).

`derivus_spine` is the append-only log the desk's numbers are recorded in, importing stdlib and
`cryptography` and never the engine, so a book of record can be verified on a machine that cannot
price a trade. This module is the seam from the other side and the only place under `derivus/` that
knows the spine exists. Five rules shape it.

The engine stays a pure function from facts to numbers, so every verb below is a delegator: it
canonicalises through the engine's own encoder, hands the spine plain bytes and numbers, and holds
no storage logic. `pin_result` hands the spine a callable rather than letting it reach for a pricer.

The spine is an extra, so the import is lazy and inside the function - `import derivus` must not
need `cryptography` any more than it needs `fastapi`. A tree without it refuses by name with the
install line.

No spine home configured means bit-identical behaviour. `DV_SPINE_HOME` is the whole switch, read on
every call, and it does not fall back to the CLI's `~/.derivus_spine` default - a box that once ran
`DV_Spine init` must not silently start recording. Unset, every call site here is a no-op; set but
not minted is a named refusal rather than a quiet fall-back.

Every event carries a pseudonymous subject reference, so the actor is the seat a request's bearer
token proves where the deployment checks tokens, else what the caller names - never the writer's
reserved one - and, on a record declaring no capabilities document, `DV_SPINE_ACTOR` where the
caller named none; under a document an unnamed act is refused, since inventing a seat would put a
name in the record nobody chose. `hub()` is the deployment's own seat, which the poll paths and a
read's own compile run under: a requester's seat narrows what a read answers and nothing else.

One writer: the spine claims its home exclusively at the first append, so `writing()` holds a
process-wide lock for the length of one act and closes the handle after it. And every `SpineRefusal`
is re-raised as `SpineRefused`, a `ValueError` carrying the spine's sentence unedited, so the book
verbs' `except ValueError -> 422` handlers surface the library's own wording.
"""
import contextlib
import contextvars
import hashlib
import json
import logging
import numbers
import os
import threading
from copy import deepcopy

from . import Context, canonical, content_hash, instruments, riskfactors, utils
from ._version import __version__
from .calculation import BaseValuation, Diary, calculation_class
from . import schema
from .schema import (declared_fields, flipped, index_named, instrument_of, job_children, mapping,
                     netting_sets, stated_messages, tables_of, walk_job_deals, without_clocks,
                     Answer, F, deal_class, required)
from .config import Config, as_json, decode_wire
from .structures import base_currency, market_of

#: The whole switch, the actor beside it, and the folder a reader's folds start from. Read per
#: call, like `DV_HOME` one module over.
SPINE_HOME = 'DV_SPINE_HOME'
SPINE_ACTOR = 'DV_SPINE_ACTOR'
SPINE_SEEDS = 'DV_SPINE_SEEDS'
#: Where a deployment checks who is asking: a JWKS file, and the issuer and audience its tokens
#: name. Unset, nothing is checked and a request's seat is what it says.
SPINE_JWKS, SPINE_ISSUER, SPINE_AUDIENCE = 'DV_SPINE_JWKS', 'DV_SPINE_ISSUER', 'DV_SPINE_AUDIENCE'

#: The subject a request's verified bearer token names, for that request alone: None on a box
#: checking no token, and on every thread no request started - the metronome, the compute worker.
REQUESTER = contextvars.ContextVar('requester', default=None)
#: The raw bearer token carried on the current request, forwarded to the hub when a following home
#: submits an append.
BEARER_TOKEN = contextvars.ContextVar('bearer_token', default=None)

#: The three attestation lanes, respelled here so a call site can name one without paying for the
#: spine import. The refusal wording still comes from `derivus_spine.verbs.check_lane`.
TELEMETRY = 'telemetry'
CURIOSITY = 'curiosity'
STANDING = 'standing'
LANES = (TELEMETRY, CURIOSITY, STANDING)

#: What the standing lane MINTS, respelled beside the lanes for the same reason: a standing job the
#: queue turns away is recorded as a refusal of this type.
STANDING_TYPE = 'run_completed'
#: The verbs checked off the log, respelled so an unconfigured box never imports the spine.
BOOK, MARK, SETTLE, VALIDATE = 'book', 'mark', 'settle', 'validate'

#: The processes a market is designated for - `derivus_spine.policy.DESIGNATED_PROCESSES`,
#: respelled here so the service can name them without paying for the spine import: the one a
#: settlement file is struck under, and the one the book is marked under at each close.
SETTLEMENT_EXPORT = 'settlement_export'
PNL = 'pnl'

#: Where a diary row stands once the record answers it, stamped by whoever holds the log; the kind
#: of row a fill's consideration is announced as; and the rows a settlement clears -
#: `derivus_spine.verbs.PREMIUM` and `SETTLES`, respelled.
SETTLED, PREMIUM = 'settled', 'premium'
SETTLES = (Diary.PAYMENT, PREMIUM)

#: What an agreement's paper never says: the balance and the holdings are settlement state, brought in
#: by what the settlement interface files, so a netting set's opening balance and every collateral
#: row's amount are refused in its terms.
AGREEMENT_STATE = ('Opening_Balance',)
HOLDING_AMOUNTS = ('Amount', 'Units', 'Principal')

#: The factor families whose level is positive, read off the engine's own declarations.
POSITIVE = tuple(name for name, declared in vars(riskfactors).items()
                 if isinstance(declared, type) and getattr(declared, 'positive', False))

#: What a tree without the extra is told, and who puts it right.
NO_PACKAGE = ('this desk is set to keep a record and the record is not installed ({}), so nothing '
              'is read or filed: whoever runs the desk installs it, or runs the desk without one')
#: The kind a refusal is told apart by (`SpineRefused.code`), a short stable name beside its
#: sentence: an act no seat signs, a seat without the grant an act asks, a follower behind the
#: hub's head, and any other.
ACTORLESS, NOT_GRANTED, BEHIND, REFUSED = 'no_actor', 'not_granted', 'behind', 'refused'
#: Bounded retries when a following home meets `HeadBehind` before catching up and retrying.
FOLLOW_RETRIES = 4
#: What a configured home with no actor is told. An unconfigured home says nothing at all: that is
#: the default posture rather than an error.
NO_ACTOR = ('no actor for this act, and the record files every act under the seat that made it, so '
            'nothing is filed: name the seat acting, or whoever runs the desk gives it a seat of '
            'its own')
#: What an act naming no seat is told once a capabilities document is in force.
UNNAMED = ('no actor for this act, and this desk grants each seat what it may do, so an act '
           'nobody signs is refused: name the seat acting')
#: What an act naming the writer's reserved actor is told.
RESERVED = ('{!r} is the record\'s own voice and never a seat, so nothing is filed under it: '
            'name the seat that is acting')
#: What an act naming another seat than its bearer token is told.
NOT_THE_BEARER = ('this request names the seat {!r} and is signed in as {!r}: a request acts as '
                  'the seat it is signed in as - drop the name, or sign in as that seat')
#: What a request carrying no bearer token is told where the deployment checks them.
NO_BEARER = ('this service checks who is asking and the request carries no `Authorization: '
             'Bearer` token - send the ID token the deployment\'s identity provider issued')
#: What a deployment naming a key set that does not read is told.
NO_KEYSET = ('the key set every request\'s token is checked against does not read ({}), so nothing '
             'is served: whoever runs the desk points it at the one the identity provider '
             'publishes, or checks no token')

#: One writer, one act at a time. The spine answers `WriterBusy` to a second holder of the home;
#: this lock keeps a request thread and the compute worker from meeting that over their own book.
_WRITER = threading.Lock()

#: The key set as last read: `[path, mtime, document]`, so a request stats the file and a rotated
#: set is read again rather than every request reading it.
_KEYSET = [None, None, None]


class SpineRefused(ValueError):
    """The book of record declining, in the engine's own exception vocabulary.

    A `ValueError` on purpose: the book verbs already map one to a 422 carrying its message
    verbatim, so a refusal reaches a desk in the spine's own wording, and catching it needs no
    import of the spine's exception tree. `code` is its kind, `REFUSED` where it names none.
    """

    def __init__(self, sentence, code=REFUSED, head=None, expected=None):
        super().__init__(sentence)
        self.code = code
        self.head = head
        self.expected = expected


def home():
    """The configured spine home, or None where the deployment configured none.

    Explicit `DV_SPINE_HOME` wins; otherwise if `DV_HOME` itself holds `log/` and `blobs/`, that
    single folder is the spine home. No fallback to `~/.derivus_spine`, so an unrecorded desk stays
    unrecorded.
    """
    named = os.environ.get(SPINE_HOME)
    if named:
        return os.path.abspath(os.path.expanduser(named))
    desk = os.environ.get('DV_HOME')
    if desk:
        root = os.path.abspath(os.path.expanduser(desk))
        if os.path.isdir(os.path.join(root, 'log')) and os.path.isdir(os.path.join(root, 'blobs')):
            return root
    return None


def configured():
    """Whether this box records - the question every call site asks first. False means the edge
    behaves exactly as it did before this module existed."""
    return home() is not None


def follows(home_path=None):
    """The hub URL this home follows (`follows` at the home's root), or None for an owned or
    unconfigured home. Reads the file directly without importing `derivus_spine`."""
    target = home_path or home()
    if target is None:
        return None
    try:
        with open(os.path.join(target, 'follows'), encoding='utf-8') as handle:
            url = handle.read().strip()
    except OSError:
        return None
    return url or None


def package():
    """`derivus_spine`, imported here and now, or `SpineRefused` naming the install line.

    Each submodule read below is imported by name because a submodule is only an attribute of its
    package once something has imported it, and the package's own surface stays the truth layer.
    """
    try:
        import derivus_spine.capability
        import derivus_spine.firmness
        import derivus_spine.log
        import derivus_spine.oracle
        import derivus_spine.policy
        import derivus_spine.projections
        import derivus_spine.replica
        import derivus_spine.seal
        import derivus_spine.tiers
        import derivus_spine.verbs
        import derivus_spine.vocabulary
    except ImportError as absent:
        raise SpineRefused(NO_PACKAGE.format(absent))
    return derivus_spine


def actor(named=None, log=None):
    """Who this act is attributed to: the seat the request is made as (`reader`) - else, where no
    capabilities document is in force, `DV_SPINE_ACTOR` - and never the writer's reserved name,
    whoever says it. `log` is a handle already open on the home, whose state says what is in
    force."""
    spine = package()
    named = reader(named)
    if not named and (folded(spine.capability.state_at) if log is None
                      else log.capabilities())[0] is not None:
        raise SpineRefused(UNNAMED, ACTORLESS)
    subject = named or hub()
    if subject is None:
        raise SpineRefused(NO_ACTOR, ACTORLESS)
    if subject == spine.vocabulary.WRITER:
        raise SpineRefused(RESERVED.format(subject))
    return subject


def hub():
    """The deployment's own seat, `DV_SPINE_ACTOR`, or None where it names none - what the jobs no
    request signs run under: the diary read and the metronome's tick."""
    return os.environ.get(SPINE_ACTOR) or None


@contextlib.contextmanager
def deployed():
    """The deployment's own work on a request's thread, for the length of the block: the requester
    set aside, so the seat is `hub()` exactly as on a thread no request started."""
    held = REQUESTER.set(None)
    token = BEARER_TOKEN.set(None)
    try:
        yield hub()
    finally:
        REQUESTER.reset(held)
        BEARER_TOKEN.reset(token)


def keyset():
    """The key set `DV_SPINE_JWKS` names, read once per version of its file, or None where the
    deployment checks no token. One that does not read refuses by name, which the service asks
    before it serves anything."""
    keys = os.environ.get(SPINE_JWKS)
    if not keys:
        return None
    try:
        stamp = os.stat(keys).st_mtime_ns
        if _KEYSET[:2] != [keys, stamp]:
            with open(keys, encoding='utf-8') as handle:
                _KEYSET[:] = [keys, stamp, json.load(handle)]
    except (OSError, ValueError) as unreadable:
        raise SpineRefused(NO_KEYSET.format(unreadable))
    return _KEYSET[2]


def bearer(authorization):
    """The subject the `Authorization: Bearer` header value proves, verified against the key set
    `DV_SPINE_JWKS` names for `DV_SPINE_ISSUER` and `DV_SPINE_AUDIENCE` - or None where no key set
    is configured, a box checking no token. A missing token refuses by name and a bad one in the
    verifier's own words; verifying is local, the key set being data the deployment hands in."""
    published = keyset()
    if published is None:
        return None
    scheme, _, token = (authorization or '').partition(' ')
    if scheme.lower() != 'bearer' or not token.strip():
        raise SpineRefused(NO_BEARER)
    from derivus_spine.identity import verify_id_token

    with translating():
        return verify_id_token(token.strip(), published, os.environ.get(SPINE_ISSUER),
                               os.environ.get(SPINE_AUDIENCE))['subject']


#: What a verb of the record answers on a desk that keeps none, and who gives it one. The book
#: verbs still answer: this is no failure.
NO_RECORD = ('this desk keeps no record, so there is nothing for this to read or file on and the '
             'book file is the whole truth here; whoever runs the desk gives it a record to keep')
#: What a desk set to keep a record is told where that record is not set up: the home's own
#: refusal, naming the folder and the command that sets it up, is its operator's and is logged.
UNMINTED = ('this desk is set to keep a record and that record is not set up, so nothing is read '
            'or filed: whoever runs the desk sets it up')


def where():
    """The home to work on, or `SpineRefused` saying the deployment configured none."""
    name = home()
    if name is None:
        raise SpineRefused(NO_RECORD)
    return name


@contextlib.contextmanager
def translating():
    """Every `SpineRefusal` raised inside leaves as `SpineRefused` carrying the same sentence, so a
    desk reads the library's own words rather than a paraphrase, a seat's denial named as one. A
    home that is not one (`HomeMissing`) is the exception: the desk reads `UNMINTED` and the
    library's sentence, its operator's remedy, goes to the log."""
    spine = package()
    try:
        yield
    except spine.HomeMissing as refusal:
        logging.getLogger(__name__).error('%s', refusal)
        raise SpineRefused(UNMINTED) from None
    except spine.HeadBehind as refusal:
        raise SpineRefused(
            str(refusal), BEHIND, head=refusal.head, expected=refusal.expected) from None
    except spine.SpineRefusal as refusal:
        raise SpineRefused(str(refusal), NOT_GRANTED if isinstance(
            refusal, spine.CapabilityDenied) else REFUSED) from None


def check_lane(lane):
    """`lane` checked against the record's own vocabulary.

    The names are respelled in this module, but the refusal is `derivus_spine.verbs.check_lane`'s -
    a service wording it itself would be a second source of truth about what a lane means.
    """
    with translating():
        return package().verbs.check_lane(lane)


def _open_writer(name):
    """Open `name`'s log for writing: a `FollowingLog` when `name` follows a hub, else `SpineLog`."""
    spine = package()
    log = spine.SpineLog(name)
    url = spine.log.follows_url(name)
    if url is None:
        return log, log
    reader = spine.replica.Hub(url, actor=REQUESTER.get() or hub(), token=BEARER_TOKEN.get())
    return log, spine.replica.FollowingLog(log, reader)


@contextlib.contextmanager
def _locked_log(name, follow=True):
    """Open `name`'s log under the process writer lock and `translating()`, closing on exit.
    When `follow=True` and `name` follows a hub, yields a `FollowingLog`; otherwise raw `SpineLog`."""
    spine = package()
    with _WRITER:
        with translating():
            raw, target = _open_writer(name) if follow else (spine.SpineLog(name), None)
            try:
                yield target if follow else raw
            finally:
                raw.close()


@contextlib.contextmanager
def writing():
    """The home's log, opened for one act, closed after it, and serialised against this process.

    A context manager rather than a held handle: a home is a directory, and the claim on it belongs
    to whoever is writing now. The lock is taken before the log is opened, so a second thread of one
    service waits rather than meeting `WriterBusy`, which is a refusal meant for a second process.
    On a home that follows a hub (`follows` at the home's root), yields a `FollowingLog` that
    forwards appends to the hub's `POST /spine/append` and lands the returned frame via `accept`.
    """
    with _locked_log(where()) as target:
        yield target


def write(act, retries=FOLLOW_RETRIES):
    """Run `act(log)` under the home's writer lock, catching up from the hub and retrying up to
    `retries` times when a following home meets `HeadBehind`."""
    spine = package()
    with _locked_log(where()) as target:
        for attempt in range(retries + 1):
            try:
                return act(target)
            except spine.HeadBehind:
                if attempt == retries or not isinstance(target, spine.replica.FollowingLog):
                    raise
                target.catch_up()


def _auto_tier(log, event_type, body, subject, book_name, effective_time, pending=()):
    """True when `body` is a fill or amendment whose named tier is an automatic (non-four-eyes)
    tier in force covering its booking scope (and within its notional cap if stated), every cited
    blob is present, and `log.admits` the act, so the hub signs before chaining the fill."""
    spine = package()
    if event_type not in ('fill', 'amendment') or not body.get('tier') or not body.get('ticket'):
        return False
    tiers = spine.policy.tiers_in_force(log)
    if not tiers:
        return False
    where = body.get('portfolio') or book_name
    matched = next((row for row in tiers.get(spine.policy.TIERS_SECTION, ())
                    if row['name'] == body['tier'] and not row.get('four_eyes')
                    and spine.capability.under(
                        where, row.get(spine.tiers.SCOPE, spine.capability.ANY_BOOK))),
                   None)
    if matched is None:
        return False
    cap = matched.get(spine.tiers.NOTIONAL)
    if cap is not None:
        size = body.get('size')
        if not isinstance(size, dict) or size.get(cap['currency']) is None \
                or size[cap['currency']] > cap['amount']:
            return False
    incoming = {hashlib.sha256(data).hexdigest() for data in pending}
    if any(ref not in incoming and not log.store.has(ref)
           for _, ref in spine.vocabulary.cited_blobs(event_type, body)):
        return False
    return log.admits(event_type, body, subject, book_name, effective_time)


def hub_append(event_type, body, actor_name=None, book_name=None, effective_time=None,
               blob_refs=(), pending=(), expected_head=None):
    """The hub's single append entry point (`POST /spine/append`): checks `expected_head` under
    the exclusive writer claim, appends through `SpineLog.append` (preceded by the hub's own
    automatic-tier approval where `_auto_tier` holds), and returns `{envelope, frame, frames?}`."""
    spine = package()
    name = where()
    with _locked_log(name, follow=False) as log:
        if spine.log.follows_url(name) is not None:
            raise spine.ReplicaWriteRefused(
                '{} follows a hub and does not accept forwarded appends'.format(name))
        log._claim()
        if expected_head is not None and log.head()[0] != expected_head:
            raise spine.HeadBehind(log.head()[0], expected_head)
        subject = actor(actor_name, log)
        refs = tuple(blob_refs) if isinstance(blob_refs, list) else blob_refs
        approval = log.own(
            'approval', {'plan_hash': body['ticket']}, book=book_name) if _auto_tier(
                log, event_type, body, subject, book_name, effective_time, pending) else None
        envelope = log.append(
            event_type, body, subject, book=book_name, effective_time=effective_time,
            blob_refs=refs, pending=pending)
        frame = log.frame_at(envelope['lsn'])
        if approval is not None:
            return {'envelope': dict(envelope, approval_lsn=approval['lsn']),
                    'frame': frame,
                    'frames': [log.frame_at(approval['lsn']), frame]}
        return {'envelope': envelope, 'frame': frame}


def catch_up_once(whole=False):
    """Pull pending frames (and blobs when the class key is materialized) from the hub this home
    follows, serialised with local writers. Returns None on an owned or unconfigured home."""
    name = home()
    url = follows(name)
    if url is None:
        return None
    spine = package()
    with _locked_log(name, follow=False) as log:
        reader = spine.replica.Hub(url, actor=hub(), token=BEARER_TOKEN.get())
        blobs = (log.keys.keys / spine.seal.FIRM).is_file()
        return spine.replica.catch_up(log, reader, blobs=blobs, whole=whole)


class Follower:
    """Background follower loop for a home that follows a hub: listens to the hub's doorbell
    (falling back to polling via `replica.beating`) and catches up under `_WRITER`."""

    def __init__(self, interval=None):
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.run, name='spine-follower', daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()

    def run(self):
        spine = package()
        url = follows()
        if url is None:
            return
        reader = spine.replica.Hub(url, actor=hub())
        beats = spine.replica.beating(reader) if self.interval is None \
            else spine.replica.beating(reader, interval=self.interval)
        first = True
        for _ in beats:
            if self.stop_event.is_set():
                break
            try:
                catch_up_once(whole=first)
                first = False
            except (SpineRefused, spine.HubUnreachable) as dropped:
                logging.getLogger(__name__).info('follower catch-up skipped: %s', dropped)


#: The active read session for a single GET request or `compiled_job`: holds the lazily opened log,
#: the served book's advancing folds, and a per-read `(projector, lsn) -> state` memo.
READ = contextvars.ContextVar('derivus_spine_read', default=None)


@contextlib.contextmanager
def one_read(folds=None, market=None):
    """Share one read-only log handle, advancing `folds`, a per-read projector memo, and an
    optional `market(document)` loader across every `folded` call inside the block."""
    session = {'log': None, 'folds': folds, 'memo': {}, 'market': market}
    token = READ.set(session)
    try:
        yield session
    finally:
        READ.reset(token)
        if session['log'] is not None:
            session['log'].close()


def _market(document):
    """`document`'s market through the active read session's loader (`Book.markets`) if one is
    bound, else `structures.market_of`."""
    session = READ.get()
    loader = session['market'] if session is not None else None
    return loader(document) if loader is not None else market_of(document)


def folded(fold):
    """Run the read-only `fold` over the home's log and return its answer.

    The read side of `writing`. Reading never claims the home, so this takes no lock and can run
    while another thread writes - asking the record a question never queues behind an append.
    Inside `one_read`, reuses that session's open log handle rather than rescanning the segments.
    """
    session = READ.get()
    if session is not None:
        with translating():
            if session['log'] is None:
                session['log'] = package().SpineLog(where())
            return fold(session['log'])
    with translating():
        log = package().SpineLog(where())
        try:
            return fold(log)
        finally:
            log.close()


@contextlib.contextmanager
def watching(listener):
    """`listener(home, lsn, event_hash)` called once per frame this process lands, for the length
    of the block.

    The record's own publication: `SpineLog` announces where its head went at the moment the bytes
    are durable, so a doorbell rings off the WRITE rather than off a poll of the log. What is
    published is a position and never a fact, and the registration is this process's own and is
    dropped at the end of the block, so a client that went away leaves nothing behind it.
    """
    watchers = package().log.WATCHERS
    watchers.append(listener)
    try:
        yield listener
    finally:
        watchers.remove(listener)


def blob(digest, actor_name=None):
    """The bytes the record holds at `digest`, for a seat it admits to READ them.

    `admit`'s shape on the reading side, and the one read a replica needs beyond the frames: no
    capabilities document in force serves everyone, as every other enforcement here does, and under
    one a seat outside the `read` rows - or a read nobody signed - is refused by name. The class is
    the firm's while classification is dormant, which is why this asks the document rather than the
    blob. The store re-hashes on the way out, so what a replica pulls is self-verifying whatever
    served it.
    """
    spine = package()

    def read(log):
        document, _ = log.capabilities()
        if document is not None:
            subject = actor(actor_name, log)
            if subject not in spine.capability.read_subjects(document):
                raise SpineRefused(
                    'actor {0!r} is not admitted to read the {1} class here, so these bytes are '
                    'not served: a replica pulls the blobs its seat may open, and the CHAIN it '
                    'pulls beside them is re-derived over ciphertext and needs no key at all. '
                    'Declare a read row ({{"read": [{{"class": "{1}", "subject": {0!r}}}]}}) '
                    'through `DV_Spine grant --file`, or follow this record chain-only'.format(
                        subject, spine.vocabulary.FIRM_CLASS))
        return log.store.get(digest)

    return folded(read)


def seeds():
    """The folder a reader starts its folds from: `DV_SPINE_SEEDS`, else the home's own `seeds/`.

    Where a deployment files its seeds - a folder every seat reads after the end of day, or a
    seat's own for a day it wants to stand at - is its own to say; a reader finding none there
    folds from genesis and answers the same.
    """
    named = os.environ.get(SPINE_SEEDS)
    return os.path.abspath(os.path.expanduser(named)) if named else None


def fold_from(log, projector, lsn=None):
    """`projector`'s state at `lsn`, started from the newest verified seed in `seeds()`."""
    return package().projections.fold_from(log, projector, lsn=lsn, folder=seeds())


def _state(log, projector, lsn=None, folds=None):
    """`projector`'s state at `lsn`, memoised across an active `one_read` and advanced on `folds`
    (else `READ`'s folds) where held."""
    session = READ.get()
    at = log.head()[0] if lsn is None else lsn
    key = (projector.name, at)
    if session is not None and key in session['memo']:
        return session['memo'][key]
    held = folds if folds is not None else (session['folds'] if session is not None else None)
    state = advancing(log, projector, at, held) if held is not None else fold_from(log, projector, lsn)
    if session is not None:
        session['memo'][key] = state
    return state


def _rows(projector, lsn=None, folds=None, head=False):
    """One projector's rows at `lsn`, folded off the home and ADVANCED in `folds` where held - what
    every read below is made of - or, with `head`, `(lsn, rows)`: the record's head and the rows
    there, read in one open. Copied so callers cannot mutate state held in advancing folds or a
    read memo."""
    def fold(log):
        named = package().projections.PROJECTORS[projector]
        at = log.head()[0] if head else lsn
        rows = deepcopy(named.rows(_state(log, named, at, folds)))
        return (at, rows) if head else rows

    return folded(fold)


def advancing(log, projector, lsn=None, folds=None):
    """`projector`'s state at `lsn`, ADVANCED from the pair `folds` holds for it.

    The strip's own pattern moved onto the booking path: a fold takes an `(lsn, state)` pair, so a
    booking pays for the events since the last one rather than for every decision the desk has ever
    filed - which is the difference between a constant and a number that grows with exactly the rows
    this verb mints. `folds` is `{projector name: pair}`, kept by whatever outlives one act - the
    served book's - and None folds from the newest seed. The fold is PURE in that pair, copying the
    state before it advances it, so what is held there is never what a caller reads; assignment is
    the only write, so a second thread costs at worst a pair one position older.

    Bounded at the position it answers rather than at the end of the platter, so the pair says
    exactly what it covers and a frame appended mid-fold is not applied twice. A position BEHIND the
    pair, or one no pair is held for, folds from the newest seed at or behind it (genesis where
    there is none) without regressing the held head, and a pair taken on another history is passed
    over - keyed on the GENESIS EVENT HASH rather than on the path, the way `read_seed` checks a
    close's own hash, so a home re-minted where the last one stood is a different record and not a
    fold that answers its predecessor's. What comes back is the pair's own state, so a caller READS
    it and does not edit it - and a caller at the position the pair stands at pays nothing.
    """
    if folds is None:
        return fold_from(log, projector, lsn)
    projections = package().projections
    at = log.head()[0] if lsn is None else lsn
    genesis = log.frame_at(1)['event_hash']
    held = folds.get(projector.name)
    held = held if held and held['genesis'] == genesis else None
    if held and held['lsn'] == at:
        return held['state']
    state = projections.fold(log, projector, lsn=at,
                             seed=held if held and held['lsn'] <= at
                             else projections.latest_seed(log, projector, seeds(), at))
    if held is None or at >= held['lsn']:
        folds[projector.name] = {'projector': projector.name, 'version': projector.version,
                                 'genesis': genesis, 'lsn': at, 'state': state}
    return state


def cashflow_key(instrument_hash, leg, kind, date):
    """The stable id of one diary row: the content hash of `{instrument, leg, kind, date}`.

    Taken through the record's own canonicaliser, so it is 64 lowercase hex and passes
    `vocabulary.is_hash` - a `status_transition` naming one settlement needs no new field kind and
    the vocabulary does not grow for it. A row IS one `(leg, kind, date)`, so the four are unique;
    and the date is the thing the terms fixed, so a book rolled past a coupon renumbers nothing.
    """
    return package().content_hash(
        {'instrument': instrument_hash, 'leg': leg, 'kind': kind, 'date': date})


def ticket(plan_hash, trade):
    """What an approval of one trade signs: the content hash of the plan the book has once it
    lands and the trade's own fields as its event files them - so the trade retried is the same
    ticket, its event coalescing onto the LSN it already has, and one differing in any field is
    another."""
    return package().content_hash({'plan_hash': plan_hash, 'trade': trade})


def instrument_address(node):
    """The address a node of a job document is booked under: the content hash of its terms,
    its legs written under it (`schema.instrument_of`)."""
    return content_hash(instrument_of(node))


def fill_key(instrument, execution_reference):
    """The stable id of one fill, which a confirmation is filed against - `verbs.fill_key`."""
    return package().verbs.fill_key(instrument, execution_reference)


def under(path, node):
    """Whether `path` is the node `node` or a path below it - the record's own reading."""
    return package().capability.under(path, node)


def reader(named=None):
    """The seat a request is made as: the one its token proves, a different name refused; else the
    one `named`, and None where no seat signs it."""
    signed = REQUESTER.get()
    if signed is not None and named and named != signed:
        raise SpineRefused(NOT_THE_BEARER.format(named, signed))
    return named or signed


def sight(named=None):
    """Where the seat a read is made as (`reader`) acts: `{verb: nodes}`, a verb
    it holds over `*` answering None. None throughout where nothing narrows a read: no home, no
    capabilities document, or a read no seat signs on a box checking no token, which is the
    deployment's own view - a filter a self-declared name could lift protects nothing it
    withholds."""
    named = reader(named)
    if not named or not configured():
        return None

    def read(log):
        spine = package()
        document, _ = log.capabilities()
        subject = actor(named, log)
        return None if document is None else {verb: spine.capability.nodes(
            document, subject, verb) for verb in spine.vocabulary.VERBS}

    return folded(read)


def demands():
    """act -> the verb it demands under the capabilities document in force at the head
    (`capability.demanded`): what a list of the acts a seat clears is narrowed by."""
    def read(log):
        capability = package().capability
        document, _ = log.capabilities()
        return {act: capability.demanded(act, document) for act in capability.ACT_VERB}

    return folded(read)


def reaches(sight, node=None, verb=None):
    """Whether a seat whose `sight` this is holds `verb` - any verb where none is named - at `node`
    or a node above it, and with no node whether it holds it everywhere: a seat nothing narrows
    reaches every node, and only it reaches a row sitting nowhere."""
    held = None if sight is None else [sight[verb]] if verb else list(sight.values())
    return held is None or None in held or node is not None and any(
        under(node, at) for nodes in held for at in nodes)


def visible(rows, sight, key='portfolio', verb=None):
    """The `rows` whose `key` a seat whose `sight` this is `reaches` under `verb`, a seat that may
    act at a node seeing the rows it acts on. PRESENTATION while classification is dormant: one
    class key opens every body, so a seat holding a `read` row reads the frames whole."""
    return [row for row in rows if reaches(sight, row.get(key), verb)]


def head():
    """`(lsn, event_hash)` where the configured home's log stands."""
    return folded(lambda log: log.head())


def platter():
    """Where the home's log stands, read without opening it (`log.platter`); None where no home is
    configured."""
    return package().log.platter(where()) if configured() else None


def papered(lsn=None):
    """The LSN of the last entity or agreement declaration standing at `lsn`, 0 where none is:
    what moves when the paper does, and only then."""
    def read(log):
        projectors = package().projections.PROJECTORS
        return max((row['lsn'] for name in ('entities', 'agreements')
                    for row in _state(log, projectors[name], lsn).values()), default=0)

    return folded(read)


def fixings(lsn=None, indices=None):
    """`{(index, date): {value, source, effective_time, lsn}}` - the fixing in force per index and
    date at `lsn`, resolved across sources by the order the `fixings` policy declares.

    `indices` are the names the caller is COMPILING against, and the only ones an undeclared source
    order refuses for - a plan may not read a fixing nobody vouched for. A READ asks `observations`
    instead, which refuses nothing.
    """
    if indices is not None and not indices:
        return {}

    def read(log):
        projections = package().projections
        state = _state(log, projections.PROJECTORS['lifecycle'], lsn)
        return projections.fixings_at(log, lsn=lsn, indices=indices, state=state)

    return folded(read)


def observations(lsn=None, indices=None):
    """`(resolved, unresolved)` for `indices` at `lsn` - what a READ of the book gets.

    A read refuses NOTHING: the policy in force is asked for first and only the indices it orders
    are resolved, so an index whose authority nobody declared comes back under `unresolved` and the
    row that names it reads due rather than taking the verb down. A print for an index nothing here
    names is nothing to this read at all.
    """
    named = set(indices or ())
    if not named:
        return {}, []

    def fold(log):
        spine = package()
        blob, document, _ = spine.policy.in_force(log, spine.policy.FIXINGS_POLICY, lsn)
        ordered = {} if blob is None else document[spine.policy.FIXINGS_SECTION]
        wanted = named & set(ordered)
        state = _state(log, spine.projections.PROJECTORS['lifecycle'], lsn) if wanted else None
        return (spine.projections.fixings_at(log, lsn=lsn, sources=ordered,
                                             indices=wanted, state=state),
                sorted(named - set(ordered)))

    return folded(fold)


def decoded(block):
    """`block` as a run reads it: each wire tag the object it stands for, a deal as written."""
    return json.loads(json.dumps(block), object_hook=lambda wire: decode_wire(
        wire, lambda deal: deal))


def judge_calculation(calculation, stated, known=('Object',)):
    """Refuse by name what the calculation `calculation` names declares against what `stated`
    states, decoded as a run reads it (`schema.stated_messages`). `known` is what `stated` may
    state beside the type's fields: `Object`, the type token, where a block names its own type."""
    cls = calculation_class(calculation.get('Object'))
    refused = stated_messages(cls.__name__, declared_fields(cls).values(), decoded(stated), known)
    if refused:
        raise ValueError('; '.join(refused))


def official_calculation(document, runs=None, lsn=None):
    """`document`'s `Calculation` block as its OFFICIAL run reads it at `lsn`, `runs` the type it
    runs as and the document's own where None: the block the `calculation` policy standing there
    states for that type laid over the document's own key by key, so a container the policy states
    replaces the document's whole - the merge `service.with_overrides` makes of a seat's own dials,
    which go over this. The document's own block, itself, where no home is configured, for a type
    no official run reads a block for, and where the policy states none. The policy's block is
    judged here as its declaring verb judges it (`judge_calculation`), so one declared past that
    verb refuses the run by name."""
    block = document['Calc']['Calculation']
    name = runs or block.get('Object')
    if not configured() or name not in package().policy.OFFICIAL_RUNS:
        return block
    stated = folded(lambda log: package().policy.calculations_in_force(log, lsn)).get(name)
    if not stated:
        return block
    try:
        judge_calculation({'Object': name}, stated, ())
    except ValueError as refused:
        raise SpineRefused(
            'the calculation policy in force states a {} block the engine refuses - {} - so no '
            'official run reads it: a seat holding admin declares the block again, the declaring '
            'verb judging a block before the record takes it'.format(name, refused)) from None
    return dict(block, **stated)


def deal_node(terms):
    """A wire deal tree node `{Instrument: {.Deal: ...}, Children?: [...]}` from canonical
    `terms` (`schema.instrument_of`'s inverse)."""
    deal = dict(terms)
    children = deal.pop('Children', None)
    return {'Instrument': {'.Deal': deal}, **({'Children': children} if children else {})}


def hydrate_deals(book, lsn=None, folds=None, scale=False, strict=True):
    """The `Deals.Children` tree of `book` at `lsn`, composed purely from the record's folds:
    one `NettingCollateralSet` per agreement holding an open position (sorted by agreement id),
    its terms off the standing `agreement_declared` declaration, and under each its open
    positions in `(first_fill.lsn, instrument)` order. When `scale=True`, each open position is
    scaled to its net quantity (`scaled`) and leg-vs-structure overlap is refused by name. When
    `strict=False`, positions whose terms blob is absent locally are omitted rather than refused."""
    if not configured() or not book:
        return []
    with (contextlib.nullcontext() if READ.get() is not None else one_read(folds)):
        rows = positions_of(book, lsn)
        by_key = {}
        for row in rows:
            key = (row['agreement'], row['instrument'])
            entry = by_key.setdefault(key, {
                'net': 0.0, 'first': row['first_fill']['lsn'],
                'counterparty': row['counterparty']})
            entry['net'] += row['quantity']
            entry['first'] = min(entry['first'], row['first_fill']['lsn'])
        open_by_set = {}
        for (agreement, instrument), info in by_key.items():
            if info['net']:
                open_by_set.setdefault(agreement, []).append(
                    (info['first'], instrument, info['net'], info['counterparty']))
        if not open_by_set:
            return []
        declared = {row['agreement']: row['terms'] for row in agreements(lsn)}
        children = []
        for agreement in sorted(open_by_set, key=lambda key: key or ''):
            entries = sorted(open_by_set[agreement])
            terms = declared.get(agreement)
            if terms is None:
                terms = {'Object': 'NettingCollateralSet', 'Reference': agreement,
                         'Netted': 'True', 'Collateralized': 'False',
                         'Credit_Support_Amounts': {'Counterparty': entries[0][3]}}
            held_set, inside = {inst for _, inst, _, _ in entries}, {}
            nodes = []
            for _, instrument, net, _ in entries:
                try:
                    node = deal_node(stored(instrument))
                except SpineRefused:
                    if strict:
                        raise
                    continue
                if scale:
                    holder = node['Instrument']['.Deal']
                    for _, leg in schema.walk(node.get('Children', ())):
                        inside[instrument_address(leg)] = (leg, holder)
                    if net != 1:
                        try:
                            node = scaled(node, net)
                        except ValueError as refused:
                            raise SpineRefused(str(refused))
                nodes.append(node)
            if not nodes:
                continue
            for leg_addr, (leg_node, holder) in inside.items():
                if leg_addr in held_set:
                    leg = leg_node['Instrument']['.Deal']
                    raise SpineRefused(
                        'the record holds a position in {} {!r} and one in {} {!r}, the structure '
                        'it sits in: a structure is held whole or through its legs, never both - '
                        'close one of the two'.format(
                            leg.get('Object'), leg.get('Reference'), holder.get('Object'),
                            holder.get('Reference')))
            children.append({'Instrument': {'.Deal': dict(terms)}, 'Children': nodes})
        return children


def compiled_job(document, lsn=None, strict=True, runs=None, folds=None, market=None,
                 official=False):
    """The job the plan hashes at `lsn`: when the record holds positions for `book_name(document)`,
    its deal tree is hydrated purely from the record (`hydrate_deals`, scaled to net quantities
    under each agreement's declared terms); otherwise (standalone posted jobs and marks runs) the
    document's own deal tree stands. Collateral balances (`_balances`), official calculation
    policy (`official_calculation` when `official=True`), and declared observations up to the base
    date are applied on top. Unchanged where no home is configured.
    """
    if not configured():
        return document
    try:
        job_children(document)
    except ValueError:
        return document
    if not official and not isinstance(document['Calc'].get('Calculation'), dict):
        return document
    with (contextlib.nullcontext() if READ.get() is not None else one_read(folds, market)):
        book = book_name(document)
        rows = positions_of(book, lsn) if book else []
        hydrated = hydrate_deals(
            book, lsn=lsn, folds=folds, scale=True, strict=strict) if rows else None
        calculation = (official_calculation(document, runs, lsn) if official
                       else document['Calc']['Calculation'])
        target = document if hydrated is None else dict(
            document, Calc=dict(document['Calc'], Deals=dict(
                document['Calc']['Deals'], Deals={'Children': hydrated})))
        balances = {} if runs is False else _balances(target, lsn, folds)
        if (runs or calculation.get('Object')) == BaseValuation.__name__:
            balances = {}
        if hydrated is None and not balances and not _observing(target) \
                and calculation is document['Calc']['Calculation']:
            return document
        filled = dict(document, Calc=dict(
            document['Calc'], Calculation=calculation,
            Deals=dict(document['Calc']['Deals'], Deals={'Children': hydrated})
            if hydrated is not None else deepcopy(document['Calc']['Deals'])))
        for _, node in netting_sets(filled):
            deal = node['Instrument']['.Deal']
            if deal.get('Reference') in balances:
                deal['Opening_Balance'] = balances[deal['Reference']]
        observing = _observing(filled)
        # an index is named in the market's base currency, which only an observed deal asks
        currency = base_currency(_market(filled)) if observing else None
        observing = [(deal, terms, index_named(deal, terms, currency)) for deal, terms in observing]
        named = {index for _, _, indices in observing for index in indices}
        observed = (fixings(lsn, indices=named) if strict else observations(lsn, named)[0]) if named else {}
        base = base_day(filled)
        for deal, terms, indices in observing:
            deal[terms.table] = [_observed(row, terms, _level(indices, observed, _day(row))
                                           if _day(row) <= base else None)
                                 for row in deal[terms.table]]
        return filled


def book_name(document):
    """The book a fill is attributed to: the job document's own `Deals.Reference`, or None.

    Capability grants are (verb x book), so a desk scoped over one book must not reach another. A
    document naming none files a firm-level fact, which only a `*` grant reaches.
    """
    named = (document.get('Calc', {}).get('Deals', {}) or {}).get('Reference')
    return named if isinstance(named, str) and named else None


def nets(rows):
    """`{(instrument, agreement): net}` - the positions `rows` summed over their portfolios, the
    agreement being the set the file materialises each under."""
    summed = {}
    for row in rows:
        key = (row['instrument'], row['agreement'])
        summed[key] = summed.get(key, 0.0) + row['quantity']
    return summed


def _balances(document, lsn=None, folds=None):
    """`{agreement: balance}` - the `Opening_Balance` of each collateralised netting set of
    `document` the record holds collateral under at `lsn`: what it holds by the job's base date,
    worth what the set constructs counts it (`Collateral.agreement`, `NettingCollateralSet.valued`),
    in its `Balance_Currency`, every other asset crossed at the job's own spots (`PnL.rates`)."""
    sets = {deal.get('Reference'): deal for deal in (
        node['Instrument']['.Deal'] for _, node in netting_sets(document))}
    spine = package()
    sets = {agreement: terms for agreement, terms in sets.items()
            if spine.projections.CSA.collateralised(terms)}
    if not sets:
        return {}
    held = spine.projections.CSA.held(_rows('cash', lsn, folds), base_day(document))
    balances, market = {}, None
    for agreement, terms in sets.items():
        holding = held.get(agreement, spine.projections.CSA.NOTHING)[spine.verbs.COLLATERAL]
        if not holding:
            continue
        # the market is loaded for the first set holding collateral, and for none where none does
        market = market or _market(document)
        currency = spine.projections.CSA.balance_currency(terms)
        fx = dict(PnL.rates(market['Price Factors'], currency, base_currency(market)),
                  **{currency: 1.0})
        uncrossed = sorted(asset for asset, amount in holding.items() if amount and asset not in fx)
        if uncrossed:
            raise SpineRefused(
                'the record holds {} as collateral under {!r} and this book carries no spot for '
                'it into {}, its Balance_Currency: a balance in an asset the book carries no spot '
                'for is a market the book lacks; install the spot'.format(
                    ', '.join(uncrossed), agreement, currency))
        balances[agreement] = Collateral.agreement(terms, market).valued(holding, fx)
    return balances


def paper(block):
    """A netting set as paper says it - its `Children`, its balance and every collateral holding's
    amount left out, being positions and settlement state rather than terms."""
    stated = {key: value for key, value in block.items()
              if key not in ('Children',) + AGREEMENT_STATE}
    if isinstance(stated.get('Collateral_Assets'), dict):
        stated['Collateral_Assets'] = {table: [
            {field: value for field, value in row.items() if field not in HOLDING_AMOUNTS}
            if isinstance(row, dict) else row for row in rows or []]
            for table, rows in stated['Collateral_Assets'].items()}
    return stated


def _scaled_value(field, value, factor):
    """`value` with every part `field` declares sized multiplied by `factor` - a scalar, a table
    column in rows keyed by name or by position, a container's sub-field - and how many it moved."""
    number = isinstance(value, numbers.Real) and not isinstance(value, bool)
    if field.sized and number:
        return value * (abs(factor) if field.sized == 'magnitude' else factor), 1
    if schema.holds(field) and isinstance(value, dict):
        declared = {sub.name: sub for sub in field.parts}
        moved = {key: _scaled_value(declared[key], item, factor) if key in declared else (item, 0)
                 for key, item in value.items()}
        return ({key: item for key, (item, _) in moved.items()},
                sum(count for _, count in moved.values()))
    columns = [column for column in field.parts if column.sized] if (
        field.type in schema.TABLES and field.parts) else []
    token = next(iter(value)) if isinstance(value, dict) and len(value) == 1 else None
    rows = value[token] if token and token.startswith('.') else value
    if not columns or not isinstance(rows, list):
        return value, 0
    positions = [field.parts.index(column) for column in columns]
    count, scaled = 0, []
    for row in rows:
        row = dict(row) if isinstance(row, dict) else list(row) if isinstance(row, list) else row
        for column, position in zip(columns, positions):
            cell = column.name if isinstance(row, dict) else position
            if isinstance(row, (dict, list)) and (cell in row if isinstance(row, dict)
                                                  else cell < len(row)):
                row[cell], moved = _scaled_value(column, row[cell], factor)
                count += moved
        scaled.append(row)
    return ({token: scaled} if rows is not value else scaled), count


def _sizes(field):
    """Whether `field` declares an amount anywhere in it - itself, a sub-field, a column."""
    return bool(field.sized) or any(_sizes(part) for part in schema.parts_of(field))


def scaled(node, quantity):
    """`node` HELD `quantity` times, as a new node: every field its type declares `sized` - its
    legs' included - multiplied, and a negative quantity taken as the MIRROR, every `side` the type
    declares flipped with the sizes at the quantity's magnitude, or the sizes signed where it
    declares none. The engine prices amounts as written and never learns a quantity.

    The legs of a deal written as an OPTION ON ITS CHILDREN - a swaption's underlying - are its
    terms, so they are sized and never flipped; every other deal's legs - a structure's, a cap's
    caplets - are themselves held, and decide. An amount the block omits is what its declaration
    says omission means, so its declared default is written at the size. A deal stating none of the
    amounts its type declares refuses by name: it would price one unit whatever the position is.
    A frame declaring none - an empty structure - holds nothing to size; a LEAF declaring none is
    one unit whatever the position, and refuses too.
    """
    deal = node['Instrument']['.Deal']
    cls = deal_class(deal.get('Object'))
    declared = declared_fields(cls)
    sides = [field for field in declared.values() if field.side]
    flip = quantity < 0 and bool(sides)
    factor = -quantity if flip else quantity
    count, terms = 0, {}
    for key, value in deal.items():
        terms[key], moved = (_scaled_value(declared[key], value, factor) if key in declared
                             else (value, 0))
        count += moved
    for key, field in declared.items():
        if key not in deal and field.sized and not required(field) and field.default:
            terms[key], count = field.default * factor, count + 1
    for side in sides if flip else ():
        terms[side.name] = flipped(side, deal.get(side.name, side.offer))
    held = dict(node, Instrument=dict(node['Instrument'], **{'.Deal': terms}))
    if node.get('Children'):
        legs = factor if getattr(cls, 'option_on_children', False) else quantity
        held['Children'] = [scaled(child, legs) for child in node['Children']]
    elif not count and (any(_sizes(field) for field in declared.values())
                        or not getattr(cls, 'accepts_children', False)):
        raise ValueError('a position of {} in {} {!r} cannot be priced: it states none of the '
                         'amounts its type declares, so it would price one unit as written - '
                         'state them, or hold it in whole units'.format(
                             quantity, deal.get('Object'), deal.get('Reference')))
    return held


def base_day(document):
    """The ISO day this job is valued as of - its `Calculation.Base_Date` - what a print may not
    be dated after."""
    return _day([document['Calc']['Calculation']['Base_Date']])


def _observing(document):
    """Every `(deal block, terms)` of this job whose type declares an observation table the
    document actually carries rows in. A document that is not a job observes nothing."""
    try:
        nodes = list(walk_job_deals(document))
    except (KeyError, TypeError, ValueError):
        return []
    deals = [node['Instrument']['.Deal'] for _, node in nodes]
    observes = schema.OBSERVES
    return [(deal, observes[deal['Object']]) for deal in deals
            if observes.get(deal.get('Object')) is not None
            and observes[deal['Object']].table and deal.get(observes[deal['Object']].table)]


def _day(row):
    """The ISO day a table row is dated at, whatever wire form the date arrived in."""
    date = row[0] if isinstance(row, (list, tuple)) else row
    if isinstance(date, dict):
        date = next(iter(date.values()))
    return (date if isinstance(date, str) else date.strftime('%Y-%m-%d'))[:10]


def _level(indices, observed, day):
    """The level `day`'s prints fix for a deal observing `indices`, `{index: power}`: a print as it
    stands, a pair's legs as their ratio, the numerator first as the engine crosses them - or None
    while any is missing or a divisor prints zero."""
    prints = [observed.get((index, day)) for index in indices]
    if not prints or None in prints:
        return None
    level = 1.0
    for printed, power in zip(prints, indices.values()):
        if power < 0 and not printed['value']:
            return None
        level = level * printed['value'] if power > 0 else level / printed['value']
    return level


def _observed(row, terms, level):
    """One table row with the level the record's prints fix written into the column that deal type
    declares it in. A row the record fixes no level for is left exactly as the desk wrote it."""
    if level is None:
        return row
    cells = list(row) if isinstance(row, (list, tuple)) else [row]
    cells.extend([None] * (terms.column + 1 - len(cells)))
    cells[terms.column] = level
    return cells


def replay_seeds(calculation):
    """A job's two seeds off its `Calculation` block: `Random_Seed` as stated, null where it states
    none, and the `Quasi_Seed` every calculation declares, completed."""
    return {'seed': calculation.get('Random_Seed'), 'quasi_seed': int(schema.declared_defaults(
        calculation_class(calculation['Object']), calculation)['Quasi_Seed'])}


def replay(context):
    """The five coordinates `context`'s numbers replay from. Hashed, they are also its `result_id`,
    which is what makes an identical submission one execution."""
    return dict({'plan_hash': context.plan_hash(), 'values_hash': context.values_hash(),
                 'engine_version': __version__},
                **replay_seeds(context.current_cfg.deals['Calculation']))


def values_of(context):
    """The values vector this context would run against, as the bytes its `values_hash` names.

    The same clock projection `values_hash` takes, so the stored vector's ADDRESS is the pinned
    hash and `verbs._values` can assert the two are one number.
    """
    return canonical(without_clocks(context.market_patch()))


def result_of(out):
    """A run's results as the bytes a claim is compared byte for byte against.

    `Stats` is excluded: timings and batch counts are facts about a machine, so a result document
    carrying them would never reproduce on a second box even when every number did.

    Flattened through `tables_of`, the shape the result store keeps and a client pages, so a
    per-result-class tolerance is declared against a table path a desk knows and an already-executed
    run's bytes are recoverable as `canonical(result['tables'])`.
    """
    return canonical(tables_of(as_json(out['Results'])))


def result_stored(result):
    """The same bytes as `result_of`, off a result the executor already holds.

    Content addressing means a job whose numbers exist is not run twice, so a standing submission
    can arrive at a tuple this box has already computed and still owes an attestation.
    `result['tables']` is what `result_of` canonicalises, so the two answer the same bytes.
    """
    return canonical(result['tables'])


def read_values(values):
    """A stored values vector back as the objects `patch_market` takes.

    Through `Config.read_json`, the decoder that reads a job file, so a `.Curve` comes back a Curve
    and there is no second parser to keep in step with the first.
    """
    return Config().read_json((bytes(values).decode('utf-8'), 'values'))


def executor(kind=None):
    """The callable `pin_result` re-executes a claim through: `(job, values, version)` in,
    `(version, result bytes)` out. `kind` overrides the `Context` class it runs on.

    The injection seam: the spine cannot import a pricer, so re-execution arrives as a function over
    real documents. The version is checked here before anything runs, so a claim at another build
    costs a refusal rather than a Monte Carlo; the spine checks the version it gets back regardless.
    """
    def execute(job, values, engine_version):
        if engine_version != __version__:
            raise SpineRefused(
                'this build is engine {} and the claim is at {}: a replay claim is a claim AT the '
                'recorded version, so nothing is re-executed here - pin it on a build of {}, or '
                'file the run this build produces as its own attestation'.format(
                    __version__, engine_version, engine_version))
        text = bytes(job).decode('utf-8')
        context = (kind or Context)().load_json((text, 'pinned'))
        context.patch_market(read_values(values))
        # a replay that skipped part of its book pins nothing, as the queue attests nothing of one
        _, out = utils.run_whole(context.run_job)
        return __version__, result_of(out)

    return execute


# ------------------------------------------------------------------------------------------------
# The verbs. Each one is: canonicalise, open the home, delegate, close.

def book(deal, quantity, counterparty, netting_set, execution_reference,
         actor_name=None, book_name=None, effective_time=None, price=None, agreement=None,
         portfolio=None, currency=None, rate=None, plan=None, terms=None, quote=None,
         once=False, folds=None, value_date=None):
    """Book a fill against the canonical instrument `deal`, answering what the record now says
    (`routed`) - or, with `once`, answering the fill already standing under its key (`_booked`):
    a booking sent again.

    `deal` is canonicalised through the engine's encoder and its hash is the instrument id, so
    booking the same strike twice registers one instrument and files two events against it.
    `execution_reference` has no default: it is what makes a retry the same fact. `quantity` is the
    position change in units of the instrument; `agreement`, `portfolio` and `price` are filed
    where they are stated, a price in another currency with that `currency` and the `rate` the
    booking crossed it at, and the `value_date` it settles on. Once any node under the book is
    declared, a portfolio below the book is one of them - read off the tree ADVANCED in `folds`.
    `quote` is an acceptance's quote, filed before the fill under the fill's own ticket.
    """
    spine = package()
    def act(log):
        subject = actor(actor_name, log)
        if portfolio not in (None, book_name):
            declared = sorted(path for path in advancing(log, spine.projections.PROJECTORS[
                'portfolios'], folds=folds) if spine.capability.under(path, book_name))
            if declared and portfolio not in declared:
                raise SpineRefused(
                    'this booking names portfolio {!r}, and book {!r} books into itself or a node '
                    'declared under it - {} - so declare the node first, at its parent'.format(
                        portfolio, book_name, ', '.join(declared)))
        body = spine.verbs.fill(log, canonical(deal), quantity, counterparty, netting_set,
                                execution_reference, price=price, agreement=agreement,
                                portfolio=portfolio, currency=currency, rate=rate,
                                value_date=value_date)
        return once and _booked(log, body, folds) or routed(
            log, 'fill', body, subject, book_name, effective_time, plan, terms, quote, folds)

    return write(act)


def _booked(log, body, folds=None):
    """`{booked: {lsn, instrument}}` for the fill standing under `body`'s key - its instrument
    and execution reference - where it files the fields `body` does, the rate its price was
    crossed at and its route's tier and sentences aside, `instrument` being the terms its position
    stands in now; None where none stands; and refused by name where one stands with other
    fields."""
    key = (body['instrument'], body['execution_reference'])
    held = next(((instrument, clip['fill']) for instrument, agreements in advancing(
        log, package().projections.PROJECTORS['positions'], folds=folds).items()
        for rows in agreements.values() for row in rows.values() for clip in row['tickets']
        if (clip['instrument'], clip['execution_reference']) == key), None)
    if held is None:
        return None
    filed = log.open_body(log.frame_at(held[1]))
    moved = sorted(field for field in set(filed) | set(body) if field not in (
        'ticket', 'rate', 'tier', 'fell_past', 'size') and filed.get(field) != body.get(field))
    if moved:
        raise SpineRefused(
            'execution {!r} is booked at LSN {} with other terms - {} - so this is not that '
            'booking sent again: a second execution wants its own reference'.format(
                key[1], held[1], ', '.join('{} {!r} where it filed {!r}'.format(
                    field, body.get(field), filed.get(field)) for field in moved)))
    return {'booked': {'lsn': held[1], 'instrument': held[0]}}


def routed(log, event_type, body, subject, book_name, effective_time, plan, terms, quote=None,
           folds=None, standing=None):
    """File `body` - a fill or a restrike - as its ticket routes it, in ONE act of the writer:
    `{recorded, ticket, accepted?, tier?, waits_on?}`, or `{ticket, accepted?, refused}` with
    nothing booked.

    THE TICKET IS THE TRADE: where `plan` - the plan the book has once it lands - is handed in, the
    event carries `ticket` over that plan and its own fields as the caller built them, so a retry of
    the act lands every event on the LSN it already has. And EVERY REFUSAL IT CAN MEET COMES FIRST:
    the caller built the body, which asserted its shape, and `SpineLog.admits` asks the vocabulary
    and the seat's scope with nothing written, so the hub signs nothing a refusal then strands.
    Then, with a tiers policy in force (`terms`, what it reads of the trade), the FIRST tier
    covering where it books whose every check passes applies, the event carrying its name as `tier`,
    as `fell_past` the sentence of every check an earlier tier failed on and as `size`,
    `{currency: amount}`, the notional the last cap on its route read, which the answer's `tier`
    carries too, `size` null where no cap was read: an automatic one is the hub's own approval,
    filed before the event; one under four eyes lets it land PENDING, `waits_on` saying on whom;
    and one no tier admits answers `refused` with every sentence the route collected. A crash
    between the approval and the event is the one way an approval stands alone, which the oracle
    names until the act is retried. A seat the scope refuses is answered by the append itself,
    which lands the denial. A body the log
    already holds is filed over `standing`, the LSN of what it replaces, where one is handed in
    (`verbs.restated`).
    """
    admitted = log.admits(event_type, body, subject, book_name, effective_time)
    answer = {}
    if plan is not None:
        body['ticket'] = answer['ticket'] = ticket(plan, dict(body))
    if quote is not None:
        answer['accepted'] = package().verbs.file_quote(
            log, subject, ticket=body.get('ticket'), book=book_name,
            portfolio=body.get('portfolio'), **quote)
    route = None if terms is None or not admitted else _route(
        log, body.get('ticket'), dict(terms, portfolio=body.get('portfolio') or book_name), subject,
        folds=folds)
    if route is not None:
        if route['tier'] is None:
            return dict(answer, refused=route['refusals'])
        body['tier'], body['fell_past'] = route['tier'], route['refusals']
        if route['size'] is not None:
            body['size'] = route['size']
        answer['tier'] = {'name': route['tier'], 'four_eyes': bool(route['four_eyes']),
                          'approval_lsn': route['approval_lsn'], 'fell_past': route['refusals'],
                          'size': route['size']}
        if not route['four_eyes'] and not isinstance(log, package().replica.FollowingLog):
            answer['tier']['approval_lsn'] = log.own(
                'approval', {'plan_hash': body['ticket']}, book=book_name)['lsn']
        elif route['four_eyes'] and route['approval_lsn'] is None:
            answer['waits_on'] = route['waits_on']
    if standing is not None and log.held(
            event_type, body, subject, book_name, effective_time) is not None:
        body = package().verbs.restated(log, standing, body)
    recorded = dict(log.append(event_type, body, subject, book=book_name,
                               effective_time=effective_time),
                    **{field: body[field] for field in package().vocabulary.BLOB_FIELDS[
                        event_type]})
    if 'approval_lsn' in recorded and 'tier' in answer:
        answer['tier']['approval_lsn'] = recorded.pop('approval_lsn')
    answer['recorded'] = recorded
    return answer


def declare_entity(entity, name, parent=None, actor_name=None, effective_time=None):
    """Declare a legal entity the book may trade with. `document` scope, which the writer enforces;
    who holds it is the deployment's grant."""
    verbs = package().verbs
    return write(lambda log: verbs.declare_entity(
        log, actor(actor_name, log), entity, name, parent=parent, effective_time=effective_time))


def declare_agreement(agreement, entity, kind, terms, actor_name=None, effective_time=None):
    """Declare an agreement with a legal entity, its `terms` the netting set its positions are
    compiled into, canonicalised through the engine's encoder and filed by address."""
    verbs = package().verbs
    return write(lambda log: verbs.declare_agreement(
        log, actor(actor_name, log), agreement, entity, kind, canonical(terms),
        effective_time=effective_time))


def declare_policy(name, section, stated, judge, actor_name=None, effective_time=None):
    """Declare the policy `name`, `{section: stated}`. The record checks the document's shape, then
    `judge(stated)` refuses what a shape cannot say, before anything appends. `admin` scope, the
    credit limits' `document` (`capability.act_of`), which the writer enforces."""
    policy = package().policy
    with translating():
        raw = policy.canonical_policy(name, {section: stated})
    judge(stated)
    return write(lambda log: policy.declare_bytes(
        log, actor(actor_name, log), name, raw, effective_time))


def declare_calculations(calculations, actor_name=None, effective_time=None):
    """Declare the `calculation` policy, `{calculation type: block}`: what each type's official run
    runs at, each block judged against its own type's declarations (`judge_calculation`, the type
    token no field of it)."""
    def judge(stated):
        for name, block in stated.items():
            judge_calculation({'Object': name}, block, ())

    policy = package().policy
    return declare_policy(policy.CALCULATION_POLICY, policy.CALCULATION_SECTION, calculations,
                          judge, actor_name, effective_time)


def declare_limits(limits, actor_name=None, effective_time=None):
    """Declare the `limits` policy, `{legal entity: {amount, currency}}`: the credit limit each
    entity's exposure is held against, an entity the record does not hold refused by name
    (`declared_entities`), a limit on one being a rule nothing enforces. Filed by a seat holding
    `document` over the firm, the verb of the paper the limits are set on."""
    policy = package().policy
    return declare_policy(policy.LIMITS_POLICY, policy.LIMITS_SECTION, limits,
                          lambda stated: declared_entities("a limit's entity", stated),
                          actor_name, effective_time)


def _policy_section(name, section, lsn=None):
    """Read one policy's declared `section` standing at `lsn`, empty where none is declared."""
    return folded(lambda log: package().policy.section_in_force(log, name, section, lsn))


def limits(lsn=None):
    """`{legal entity: {amount, currency}}` - the credit limits the `limits` policy standing in the
    record at `lsn` declares, empty where this home declared none."""
    policy = package().policy
    return _policy_section(policy.LIMITS_POLICY, policy.LIMITS_SECTION, lsn)


def blob_path(digest):
    """The filesystem path of `digest` across the home's local and shared blob stores."""
    return folded(lambda log: str(log.store.path(digest)))


def _resolve_file(log, name, kind=None, lsn=None, folds=None):
    """Resolve declared file `name` at `lsn` on open `log` to its content-addressed blob path."""
    standing = _state(log, package().projections.PROJECTORS['files'], lsn, folds)
    entry = standing.get(name)
    if entry is None:
        raise SpineRefused(
            'file {!r} is not declared in this record: declare it with `POST /book/files` '
            'first'.format(name))
    if kind is not None and entry.get('kind') != kind:
        raise SpineRefused(
            'file {!r} is declared as a {} file, not a {} file'.format(
                name, entry.get('kind'), kind))
    return str(log.store.path(entry['blob']))


def file_path(name, kind=None, lsn=None, folds=None):
    """Resolve declared file `name` at `lsn` to its content-addressed blob path on disk, refusing
    an undeclared name, mismatched `kind` (`market` or `calendar`), or missing blob by name."""
    return folded(lambda log: _resolve_file(log, name, kind, lsn, folds))


def declare_books(books, actor_name=None, effective_time=None):
    """Declare the `books` policy, `{book: {calculation, market_file?, calendar_file?,
    stressed_market_file?, market?}}`: each book's calculation is judged against its declared type
    and any named market/calendar file must already be declared in the record with matching kind."""
    def judge(stated):
        declared = {row['name']: row for row in files()}
        for book, cfg in stated.items():
            calc = cfg['calculation']
            judge_calculation(calc, calc)
            for field, expected in (('market_file', 'market'), ('calendar_file', 'calendar'),
                                    ('stressed_market_file', 'market')):
                ref = cfg.get(field)
                if ref is None:
                    continue
                entry = declared.get(ref)
                if entry is None:
                    raise SpineRefused(
                        'book {!r} names {} {!r}, which is not declared in this record: declare '
                        'it first'.format(book, field, ref))
                if entry.get('kind') != expected:
                    raise SpineRefused(
                        'book {!r} names {} {!r}, which is declared as {}, not {}'.format(
                            book, field, ref, entry.get('kind'), expected))

    policy = package().policy
    return declare_policy(policy.BOOKS_POLICY, policy.BOOKS_SECTION, books,
                          judge, actor_name, effective_time)


def books(lsn=None):
    """`{book: {calculation, ...}}` - the books policy standing at `lsn`, empty where none is
    declared."""
    policy = package().policy
    return _policy_section(policy.BOOKS_POLICY, policy.BOOKS_SECTION, lsn)


def hydrate(book, lsn=None, date=None, market_overlay=None, strict=True, folds=None,
            official=False):
    """Compose a complete, runnable derivus job JSON for `book` purely from the record at `lsn`:
    reads the `books` policy, resolves declared `market_file` / `calendar_file` /
    `stressed_market_file` names directly to their content-addressed blob paths in `BlobStore`,
    applies the standing market's values blob where `market` is named, lays any local
    `market_overlay` on top, and hydrates positions, collateral balances, official calculation
    overrides, and observations via `compiled_job`."""
    def build(log):
        declared = package().policy.books_in_force(log, lsn)
        cfg = declared.get(book)
        if cfg is None:
            raise SpineRefused(
                'book {!r} is not declared in the `books` policy at {}'.format(
                    book, 'the head' if lsn is None else 'LSN {}'.format(lsn)))
        calculation = deepcopy(cfg['calculation'])
        market_name = cfg.get('market')
        standing_market = None
        if market_name:
            mkt_state = _state(log, package().projections.PROJECTORS['markets'], lsn, folds)
            candidates = [row for row in (mkt_state['names'].get(market_name),
                                          mkt_state['closes'].get(market_name)) if row]
            if candidates:
                standing_market = max(candidates, key=lambda row: row['lsn'])
        if date is not None:
            calculation['Base_Date'] = {'.Timestamp': date}
        elif 'Base_Date' not in calculation and standing_market and standing_market.get('date'):
            calculation['Base_Date'] = {'.Timestamp': standing_market['date']}

        def resolve_file(field, kind):
            ref = cfg.get(field)
            return _resolve_file(log, ref, kind, lsn, folds) if ref else ''

        mkt_path = resolve_file('market_file', 'market')
        cal_path = resolve_file('calendar_file', 'calendar')
        stressed_path = resolve_file('stressed_market_file', 'market')
        merge = {'MarketDataFile': mkt_path, 'ExplicitMarketData': {}}
        if stressed_path:
            merge['StressedMarketDataFile'] = stressed_path
        document = {'Calc': {
            'Calculation': calculation,
            'CalendDataFile': cal_path,
            'MergeMarketData': merge,
            'Deals': {'Reference': book, 'Deals': {'Children': []}},
        }}
        if standing_market is not None:
            patch = read_values(log.store.get(standing_market['values_hash']))
            if patch:
                ctx = Context().load_json((json.dumps(document), book))
                ctx.patch_market(patch)
                explicit = merge['ExplicitMarketData']
                for section in ('Price Factors', 'Market Prices'):
                    touched = {name: json.loads(canonical(ctx.current_cfg.params[section][name])
                                                .decode('utf-8'))
                               for name in patch if name in ctx.current_cfg.params[section]}
                    if touched:
                        explicit[section] = touched
        if market_overlay:
            explicit = merge['ExplicitMarketData']
            for section, entries in market_overlay.items():
                if isinstance(entries, dict) and isinstance(explicit.get(section), dict):
                    explicit[section] = dict(explicit[section], **entries)
                else:
                    explicit[section] = deepcopy(entries)
        return document

    skeleton = folded(build)
    return compiled_job(skeleton, lsn=lsn, strict=strict, folds=folds, official=official)


def policy_in_force(name):
    """`(blob, document, lsn)` - the policy `name` standing in the record, the address it is stored
    under and the position of its declaration (`policy.in_force`): nulls where this home declared
    none."""
    return folded(lambda log: package().policy.in_force(log, name))


def declare_portfolio(path, actor_name=None, effective_time=None):
    """Declare a node of the desk's tree, judged at its parent - `admin` there, or over `*` for a
    book itself."""
    verbs = package().verbs
    return write(lambda log: verbs.declare_portfolio(
        log, actor(actor_name, log), path, effective_time=effective_time))


def portfolios(lsn=None):
    """Every node of the desk's tree declared at `lsn`: its path, and who declared it when."""
    return _rows('portfolios', lsn)


def positions(lsn=None):
    """Every position the record holds at `lsn`, keyed instrument by agreement by portfolio: the net
    quantity in units of the instrument, the clips behind it and the amendment that moved it."""
    return _rows('positions', lsn)


def positions_of(book, lsn=None, folds=None):
    """The `positions` rows of the book `book` at `lsn`, read off the fold ADVANCED in `folds`:
    what one book file prices, a fill filed under another book or under none being none of its."""
    return [row for row in _rows('positions', lsn, folds) if row['book'] == book]


def markets(lsn=None, head=False):
    """The `markets` rows at `lsn`: the closes standing per market, the names a values vector was
    declared under and the snapshots registered against a book - with `head`, `(lsn, rows)` at the
    head, read in one open (`_rows`)."""
    return _rows('markets', lsn, head=head)


def entities(lsn=None):
    """Every legal entity the record declares at `lsn`: its name and the parent it is grouped
    under."""
    return _rows('entities', lsn)


def declared_entities(field=None, named=()):
    """`{entity: row}` for every legal entity the record declares, or `SpineRefused` naming each
    of `named`, the entities `field` states, that is none of them."""
    declared = {row['entity']: row for row in entities()}
    strangers = sorted({repr(name) for name in named
                        if not isinstance(name, str) or name not in declared})
    if strangers:
        raise SpineRefused(
            '{} {} is no legal entity the record declares - it declares {}: declare the entity '
            'first'.format(field, ', '.join(strangers),
                           ', '.join(sorted(declared)) or 'none'))
    return declared


def holder_of(address, book, folds=None):
    """The node an act on the instrument at `address` is judged at under `book`
    (`capability.judged_at`), or None where nothing records or the record holds none."""
    if not configured():
        return None
    spine = package()
    return folded(lambda log: spine.capability.judged_at(_state(
        log, spine.projections.PROJECTORS['positions'], folds=folds), address, book))


def agreements(lsn=None):
    """Every agreement the record declares at `lsn`, each with the terms it was declared under read
    back out of the store."""
    def fold(log):
        projections = package().projections
        named = projections.PROJECTORS['agreements']
        rows = named.rows(_state(log, named, lsn))
        return [dict(row, terms=stored(row['terms'], log), terms_hash=row['terms']) for row in rows]

    return folded(fold)


def amend(deal, amended_to, actor_name=None, book_name=None, effective_time=None, plan=None,
          terms=None, folds=None):
    """Record that these terms became those terms - a new instrument hash linked to the old one -
    judged at the deepest node holding every position in them under the book, read off the
    positions ADVANCED in `folds` and never stated by a caller. A restrike is a trade of its own,
    ticketed and routed as `book` routes a fill (`routed`), on `terms` sizing one unit of the terms
    it amends to (`service.ticket_terms`) taken at every unit of every position it moves, and one
    that already landed is answered `{booked: {lsn}}` rather than filed again (`_restruck`)."""
    spine = package()
    was, now = content_hash(deal), content_hash(amended_to)
    def act(log):
        subject = actor(actor_name, log)
        held = advancing(log, spine.projections.PROJECTORS['positions'], folds=folds)
        landed = _restruck(held, was, now)
        if landed is not None:
            return {'booked': {'lsn': landed}}
        units = sum(abs(row['quantity']) for rows in held.get(was, {}).values()
                    for row in rows.values())
        sized = terms and dict(terms, notional_in={
            currency: units * amount for currency, amount in terms['notional_in'].items() if units})
        body = spine.verbs.amendment(
            log, canonical(deal), canonical(amended_to),
            portfolio=spine.capability.judged_at(held, was, book_name))
        return routed(log, 'amendment', body, subject, book_name, effective_time, plan, sized,
                      folds=folds, standing=spine.verbs.moved(held, was))

    return write(act)


def _restruck(positions, was, now):
    """The LSN of the restrike that already moved `was` onto `now`, or None: the terms emptied
    of every clip and naming `now` as where they went, or - `was` being `now`, the file already
    carrying the change - clips a restrike moved onto them. `positions` is the fold's state."""
    rows = [row for held in positions.get(was, {}).values() for row in held.values()]
    if was != now:
        landed = [row['last_lsn'] for row in rows if row['amended_to'] == now]
        return max(landed) if landed and not any(row['clips'] for row in rows) else None
    return max((clip['lsn'] for row in rows for clip in row['tickets']
                if clip['instrument'] != now), default=None)


def apply_lifecycle(event_type, body, actor_name=None, book_name=None, effective_time=None,
                    folds=None):
    """File an election, a fixing observation or a determination. Anything consequence-shaped is
    refused - see `derivus_spine.verbs.apply_lifecycle` - and so is a price printed at zero or below,
    the families that are prices declaring it on their factor class. An election is judged where an
    amendment of its instrument would be (`capability.judged_at`), read off the positions ADVANCED
    in `folds` and filed as its `portfolio` whatever a caller states there; one the record holds no
    position in is judged at the book."""
    if event_type == 'fixing_observed' and isinstance(body, dict) and isinstance(
            body.get('value'), numbers.Real) and body['value'] <= 0 and str(
            body.get('index')).split('.')[0] in POSITIVE:
        raise SpineRefused('{} is a price, and {!r} is no print of one: nothing is filed'.format(
            body['index'], body['value']))
    spine = package()
    def act(log):
        filed = body
        if event_type == 'election':
            spine.vocabulary.validate(event_type, body)
            node = spine.capability.judged_at(advancing(
                log, spine.projections.PROJECTORS['positions'], folds=folds),
                body['instrument'], book_name)
            filed = {field: value for field, value in dict(body, portfolio=node).items()
                     if value is not None}
        return spine.verbs.apply_lifecycle(log, actor(actor_name, log), event_type, filed,
                                           book=book_name, effective_time=effective_time)

    return write(act)


def transition(subject, status, actor_name=None, book_name=None, effective_time=None,
               amount=None, asset=None, kind=None, reference=None, agreement=None, reason=None):
    """Move the state a party put a subject in - a settlement paid, a confirmation matched, the
    bank's payments under an agreement held or released. The subject is a derived cashflow key, an
    instrument address or, for a hold, an agreement; the diary's rows are a fold's question and not
    this verb's. A settlement that moved money states the amount, the asset, its kind, the
    settlement system's reference and the agreement it was paid under where it names one, and a
    hold its `reason` - see `derivus_spine.verbs.transition`."""
    verbs = package().verbs
    return write(lambda log: verbs.transition(
        log, actor(actor_name, log), subject, status, book=book_name,
        effective_time=effective_time, amount=amount, asset=asset, kind=kind,
        reference=reference, agreement=agreement, reason=reason))


def lifecycle(lsn=None):
    """The `lifecycle` fold at `lsn`: every print, election and ruling, and the status standing
    under each subject a transition names."""
    return _rows('lifecycle', lsn)


def holds(transitions):
    """`{agreement: {reason, since, by}}` - each hold standing on the bank's payments under an
    agreement among the `lifecycle` fold's `transitions` rows (`verbs.ON_HOLD`): its reason, the
    day it is true from and the seat that filed it, read off its own fact."""
    standing = [row for row in transitions if row['status'] == package().verbs.ON_HOLD]

    def read(log):
        found = {}
        for row in standing:
            frame = log.frame_at(row['lsn'])
            found[row['subject']] = {'reason': log.open_body(frame).get('reason'), 'since': (
                frame['effective_time'] or frame['record_time'])[:10], 'by': frame['actor']}
        return found

    return folded(read) if standing else {}


class Hold(Answer):
    """A hold standing on the bank's payments under an agreement (`holds`)."""
    fields = [
        F('reason', 'Text',
          description='Why the payments are held, as the seat that filed the hold stated it'),
        F('since', 'Date',
          description="The day the hold stands from, its filing's value date where it states one "
                      'and the day it was filed otherwise'),
        F('by', 'Text', description='The seat that filed the hold')]


def cash(lsn=None):
    """Every movement of money the record's settlements filed at `lsn`, under the settlement
    system's own reference - a restated one standing in place of the filing it corrects."""
    return _rows('cash', lsn)


def cash_standing(folds=None):
    """`(lsn, rows)` - the head, and the `cash` fold's rows there ADVANCED in `folds`: what a
    collateral call reads on every ask."""
    return _rows('cash', folds=folds, head=True)


def costs(lsn=None):
    """What every position cost at `lsn`, at average cost, and what its reductions realised - keyed
    where the position sits, a split nobody priced reading null."""
    return _rows('costs', lsn)


def attestations():
    """Every standing attestation, oldest first: the replay tuple and the job, values and result
    it names."""
    return _rows('attestations')


def closes(market):
    """Every official close declared on `market`, superseded ones included, in the order they were
    filed: the position, the values it stands on, and the day it is FOR - the one it states, else
    the day it is true on. None, the market where nothing is designated, has none, unwalked."""
    def walk(log):
        found = []
        for frame in log.frames():
            if frame['event_type'] == 'official_close_declared':
                body = log.open_body(frame)
                if body['market'] == market:
                    found.append({'lsn': frame['lsn'], 'values_hash': body['values_hash'],
                                  'date': body.get('date') or (
                                      frame['effective_time'] or frame['record_time'])[:10]})
        return found

    return [] if market is None else folded(walk)


def fills(book, after=None, until=None):
    """Every fill of `book` filed after LSN `after` and at or before `until`, each with where it
    sits in the record, who booked it and when it is true."""
    def walk(log):
        return [dict(log.open_body(frame), lsn=frame['lsn'], book=frame['book'],
                     actor=frame['actor'], as_of=frame['effective_time'] or frame['record_time'])
                for frame in log.frames(start_lsn=(after or 0) + 1, end_lsn=until)
                if frame['event_type'] == 'fill' and frame['book'] == book]

    return folded(walk)


#: What a position's tickets read together, the first a desk acts on first: one rejected, one
#: awaiting a second seat, every one signed, none under a workflow.
STATUSES = ('rejected', 'pending', 'approved', 'unticketed')
#: What a ticket does to its position: opens it, adds to it, reduces it, closes it out to nothing,
#: or restrikes it onto other terms.
DOES = ('books', 'adds to', 'reduces', 'closes out', 'restrikes')
#: What a position holding nothing reads, its fills netted to none, whatever its tickets read.
CLOSED = 'closed'
#: Where a fill's confirmation stands, the first a position reads among its clips: one disputed,
#: one nobody has confirmed since its ticket, every one matched.
CONFIRMATIONS = ('disputed', 'unconfirmed', 'confirmed')


class Confirmation(Answer):
    """Where the confirmation of a clip, or of a position's clips, stands (`confirmation`)."""
    fields = [
        F('status', 'Text', values=list(CONFIRMATIONS),
          description='disputed, the counterparty disputes its terms; unconfirmed, nothing was '
                      'filed against its fill since its ticket; confirmed, its counterparty '
                      'matched them - for a position the first of these its clips read'),
        F('lsn', 'Integer',
          description="The record's position of the confirmation or dispute standing, blank where "
                      'it is unconfirmed'),
        F('reason', 'Text',
          description='Why the counterparty disputes it, as the seat filing the dispute stated it, '
                      'blank unless disputed'),
        F('overtaken', 'Integer',
          description="The record's position of a confirmation filed before the restrike that "
                      'ticketed the clip since, which that restrike overtook, blank otherwise')]


def confirmation(standing, ticketed):
    """Where a clip's confirmation stands (`Confirmation`): `standing` is the `lifecycle` fold's
    `confirmations` row under its fill key, None where none stands, read against `ticketed`, the
    position of the fill or restrike that last ticketed the clip - what was filed since stands,
    and a confirmation filed before it was overtaken by a restrike."""
    since = standing is not None and standing['lsn'] > ticketed
    return {'status': standing['status'] if since else CONFIRMATIONS[1],
            'lsn': standing['lsn'] if since else None,
            'reason': standing.get('reason') if since else None,
            'overtaken': standing['lsn'] if standing is not None and not since
            and standing['status'] == package().verbs.CONFIRMED else None}


def standing(lsn=None, folds=None):
    """Every position the record holds at `lsn` with what its tickets read: each ticket its own
    `status` (`status_of`), what it `does` to the position (`DOES`, off the clips filled before
    its own), where its confirmation stands (`confirmation`) and, where pending, `waits_on` - its
    tier's own sentence for the seat it wants - the position `CLOSED` where it holds nothing, else
    the first of `STATUSES` among the tickets that decide it (`decides`), and the first of
    `CONFIRMATIONS` among them all,
    `pending` the quantity awaiting a second seat and `judged_at` the node an act on its
    instrument is judged at (`capability.judged_at`), null where nothing of it is held. The
    positions fold beside the decisions and lifecycle folds, each ADVANCED in `folds` in one open
    of the log - no fill is reopened."""
    spine = package()

    def waits_on(entry, status, decisions):
        return None if status != 'pending' else spine.tiers.standing_approval(
            pending_tier(entry), entry['actor'], decisions['plans'].get(entry['ticket'], []))[1]

    def does(row, entry):
        # a restruck clip keeps the terms it was filled on; any other moves what was held before it
        before = sum(other['quantity'] for other in row['tickets'] if other['fill'] < entry['fill'])
        after = before + entry['quantity']
        return DOES[4 if entry['instrument'] != row['instrument'] else 0 if not before
                    else 3 if not after else 1 if abs(after) > abs(before) else 2]

    def read(log):
        projections = spine.projections
        decisions = _state(log, projections.PROJECTORS['decisions'], lsn, folds)
        held = _state(log, projections.PROJECTORS['positions'], lsn, folds)
        confirmed = _state(log, projections.PROJECTORS['lifecycle'], lsn, folds)['confirmations']
        rows = deepcopy(projections.PROJECTORS['positions'].rows(held))
        for row in rows:
            row['tickets'] = [dict(entry, status=status,
                                   waits_on=waits_on(entry, status, decisions),
                                   does=does(row, entry),
                                   confirmation=confirmation(confirmed.get(spine.verbs.fill_key(
                                       entry['instrument'], entry['execution_reference'])),
                                       entry['lsn']))
                              for entry, status in zip(row['tickets'],
                                                       status_of(row['tickets'], decisions))]
            said = {entry['status'] for entry in row['tickets'] if decides(entry)}
            row.update(status=CLOSED if not row['quantity']
                       else next((word for word in STATUSES if word in said), STATUSES[-1]),
                       pending=sum((entry['quantity'] for entry in row['tickets']
                                    if entry['status'] == 'pending'), 0.0),
                       judged_at=spine.capability.judged_at(held, row['instrument'], row['book']),
                       confirmation=min((entry['confirmation'] for entry in row['tickets']),
                                        key=lambda read: (CONFIRMATIONS.index(read['status']),
                                                          -(read['lsn'] or 0)), default=None))
        return rows

    return folded(read)


def decides(entry):
    """Whether a ticket `entry` of `standing` decides what its position reads: every one but a
    rejected ticket holding no quantity, which decides nothing about its position."""
    return entry['status'] != STATUSES[0] or bool(entry['quantity'])


def pending_tier(entry):
    """The tier a pending ticket `entry` of `standing` waits under: its own, under four eyes - a
    pending ticket being one the hub never signed."""
    return {'name': entry['tier'], 'four_eyes': True}


def status_of(tickets, decisions):
    """What each of a position's `tickets` reads: `approved`, `rejected` or `pending` by the
    verdict standing over it, and `unticketed` where it carries none or no tiers policy stood when
    it landed. `decisions` is the decisions fold's state.

    A tier is automatic unless it declares `four_eyes`, and an automatic one is the hub's own
    approval filed before the trade, so a ticket the hub never signed is under four eyes: a seat
    other than its booker signs it, the booker's own verdicts not read.
    """
    spine = package()
    since = decisions['policies'].get(spine.policy.TIERS_POLICY, {}).get('since')
    read = []
    for entry in tickets:
        verdicts = decisions['plans'].get(entry['ticket'], [])
        if entry['ticket'] is None or since is None or since > entry['lsn']:
            read.append('unticketed')
            continue
        standing = spine.tiers.standing_verdict({'four_eyes': not any(
            verdict['verdict'] == 'approval' and verdict['actor'] == spine.vocabulary.WRITER
            for verdict in verdicts)}, entry['actor'], verdicts) or {}
        read.append({'approval': 'approved', 'rejection': 'rejected'}.get(
            standing.get('verdict'), 'pending'))
    return read


def amendments(after=None, until=None):
    """Every amendment filed after LSN `after` and at or before `until`: the terms restruck and the
    terms they became, with where it sits in the record."""
    def walk(log):
        return [dict(log.open_body(frame), lsn=frame['lsn'], book=frame['book'])
                for frame in log.frames(start_lsn=(after or 0) + 1, end_lsn=until)
                if frame['event_type'] == 'amendment']

    return folded(walk)


def bodies(lsns):
    """`{lsn: body}` - the body the record holds at each of `lsns`, sought in one open of it."""
    return folded(lambda log: {lsn: log.open_body(log.frame_at(lsn)) for lsn in lsns}) if lsns \
        else {}


def stored(digest, log=None):
    """The JSON the store holds at `digest` - a job, a result, a values vector or the terms a
    reading cites - read on this box's own record, off `log` where a fold holds it open."""
    held = log.store.get(digest) if log is not None else folded(lambda log: log.store.get(digest))
    return json.loads(held.decode('utf-8'))


def approve(plan_hash, actor_name=None, book_name=None, effective_time=None, portfolio=None):
    """Sign a plan hash, judged at the `portfolio` it books into where one is named. One seat
    approving one plan twice is one fact, coalescing onto the LSN it already has; an amended plan
    is a different hash and so is a different signature."""
    verbs = package().verbs
    return write(lambda log: verbs.approve(
        log, actor(actor_name, log), plan_hash, book=book_name,
        effective_time=effective_time, portfolio=portfolio))


def reject(plan_hash, reason, actor_name=None, book_name=None, effective_time=None,
           portfolio=None):
    """Refuse a plan hash with the reason on the row, judged where `approve` is."""
    verbs = package().verbs
    return write(lambda log: verbs.reject(
        log, actor(actor_name, log), plan_hash, reason, book=book_name,
        effective_time=effective_time, portfolio=portfolio))


def declare_market(name, values, actor_name=None, effective_time=None):
    """Point the market `name` at a values vector. `official` demands `mark` scope, which the writer
    enforces - a check here would be a second place to get it wrong."""
    verbs = package().verbs
    return write(lambda log: verbs.declare_market(
        log, actor(actor_name, log), name, values, effective_time=effective_time))


def declare_close(market, values, actor_name=None, effective_time=None, date=None,
                  unsettled=()):
    """Declare the official close on `market` for the day `date` over a values vector, carrying
    the diary rows `unsettled` it leaves unpaid (`carried`), none where there are none. A second
    close supersedes the first rather than editing it, so a day restated is two facts and both stay
    readable."""
    spine = package()
    return write(lambda log: spine.verbs.declare_close(
        log, actor(actor_name, log), market, values, effective_time=effective_time, date=date,
        unsettled=spine.canonical_bytes(list(unsettled)) if unsettled else None))


def _carry(log, market, book, folds=None):
    """The latest carry on the record, `{date, lsn}`: the close standing on `market`
    (`declare_close`) or the last write of `book`'s market that moved its day (`market_written`),
    whichever carries to the later day, ties to the later filed; None where neither stands."""
    state = _state(log, package().projections.PROJECTORS['markets'], folds=folds)
    return max(filter(None, (state['closes'].get(market), state['carries'].get(book))),
               key=lambda row: (row['date'], row['lsn']), default=None)


def carried(market, book, folds=None):
    """The diary rows the latest carry on the record left unpaid, as it filed them (`_carry`) -
    none where none stands or it left none - so a row the book's diary no longer reads once its
    day has passed is still announced."""
    def read(log):
        latest = _carry(log, market, book, folds)
        cited = latest and log.open_body(log.frame_at(latest['lsn'])).get('unsettled')
        return stored(cited, log) if cited else []

    return folded(read)


def file_quote(quote_id, structure, plan_hash, values, solved, edge, request=None, ticket=None,
               actor_name=None, book_name=None, effective_time=None):
    """File a quote with both hashes pinned - the values vector it was struck on and the book plan
    its marginal charge was solved against - and, where the caller computed one, the `ticket` plan
    an approval of this quote would sign."""
    verbs = package().verbs
    return write(lambda log: verbs.file_quote(
        log, actor(actor_name, log), quote_id, structure, plan_hash, values, solved, edge,
        request=request, ticket=ticket, book=book_name, effective_time=effective_time))


def complete_run(claim, lane, job, values, result, book_name=None, files=None):
    """Attest a standing run at birth, in the writer's own voice: the hub that ran it says so,
    `files` its `Stats['Files']` beside the tuple. A telemetry or curiosity lane mints nothing and
    should not reach here; the verb refuses one that does rather than dropping it quietly."""
    verbs = package().verbs
    with writing() as log:
        return verbs.complete_run(log, lane, claim, job, values, result, book=book_name,
                                  files=files)


def pin_result(claim, job, values, result, actor_name=None, book_name=None, effective_time=None,
               execute=None, files=None):
    """Promote a replay claim this hub did not witness, through re-execution or a cache hit,
    `files` the claim's `Stats['Files']`."""
    verbs = package().verbs
    return write(lambda log: verbs.pin_result(
        log, actor(actor_name, log), claim, job, values, result, execute or executor(),
        book=book_name, effective_time=effective_time, files=files))


def declare_file(name, kind, data, actor_name=None):
    """Declare the bytes `data` of a file a job names under `name` as its `kind`, `market` or
    `calendar`: `mark` over the firm, which the writer enforces."""
    verbs = package().verbs
    return write(lambda log: verbs.declare_file(log, actor(actor_name, log), name, kind, data))


def files():
    """The file standing under each name the record declares - its kind, the address of its
    bytes, the declaration it replaced, who declared it and where."""
    return _rows('files')


def tiers_policy():
    """The tiers document standing in the record, or None where this home declared none.

    A fold like every other policy read, so what a ticket would be routed by is answerable without
    queueing behind a booking.
    """
    return folded(package().policy.tiers_in_force)


def tolerances(lsn=None):
    """`{result class: epsilon}` the tolerance policy standing at `lsn` declares, or nothing where
    none stands - every difference then a departure (`policy.compare`)."""
    policy = package().policy
    return _policy_section(policy.TOLERANCE_POLICY, policy.TOLERANCE_SECTION, lsn)


def quote_at(lsn, quote_id):
    """The quote filed at `lsn`, as the body the record holds, or a refusal naming what is there.

    ONE FRAME AND ONE BODY. A decision names the quote it is about and the acceptance wrote down
    where that quote sits, so this is `frame_at`'s seek by byte offset rather than a fold over every
    quote the desk has ever struck - the one read whose cost would otherwise grow with the desk's
    own activity. The id is checked against the body rather than assumed: a position remembered
    somewhere else is not evidence about what stands at it.
    """
    def sought(log):
        frame = log.frame_at(lsn)
        if frame['event_type'] != 'quote_filed':
            raise SpineRefused(
                'LSN {} holds a {} in this record and not the quote {!r} - the acceptance files '
                'the quote and writes down where, so a position holding something else is a '
                'pending file edited or copied from another home. Accept the quote '
                'again'.format(lsn, frame['event_type'], quote_id))
        body = log.open_body(frame)
        if body.get('quote_id') != quote_id:
            raise SpineRefused(
                'LSN {} holds the quote {!r} in this record and not {!r} - a pending file names '
                'the position its own acceptance was filed at, so this one was edited or copied '
                'from another home. Accept the quote again'.format(
                    lsn, body.get('quote_id'), quote_id))
        return dict(body, lsn=frame['lsn'], actor=frame['actor'], book=frame['book'])

    return folded(sought)


def verdicts(plan_hash, lsn=None):
    """The verdicts filed against `plan_hash` at `lsn`, oldest first.

    An empty list is a plan nobody has ruled on, which is not the answer a rejected plan gives - the
    two have different remedies, so the caller reads the list rather than a boolean.
    """
    return _verdicts(_rows('decisions', lsn), plan_hash)


def _verdicts(rows, plan_hash):
    """The verdicts the `decisions` rows hold against `plan_hash`, oldest first."""
    return next((row['verdicts'] for row in rows['plans'] if row['plan_hash'] == plan_hash), [])


def route_ticket(plan_hash, terms, booker, lsn=None):
    """Which tier a ticket falls in here and whether it is already signed, or None where this home
    declared no tiers - which is the flow that books. `_route` on a handle of its own."""
    return folded(lambda log: _route(log, plan_hash, terms, booker, lsn))


def _route(log, plan_hash, terms, booker, lsn=None, folds=None):
    """Which tier a ticket falls in on `log` and whether it is already signed, or None where this
    home declared no tiers.

    `plan_hash` is the ticket ITSELF, the plan a decision is filed over; `terms` is what the checks
    read, `{notional_in, tenor_years, values_hash, portfolio}`, as `tiers.assess` takes it. The
    composition nothing else performs: the `tiers` document in force, the evaluator over it, the
    market names standing, and - for a tier under four eyes - the verdicts standing over that plan.
    Both folds ADVANCE in `folds` (`advancing`) rather than re-walk, and a home whose decisions name
    no tiers policy walks nothing more: this runs on every booking, inside the writer's act.

    `{tier, four_eyes, refusals, approval_lsn, waits_on, size}`: a `tier` of None with the route's
    own sentences under `refusals` is a ticket no tier admits; a tier without `four_eyes` is
    automatic, the hub's own approval; `approval_lsn` is the verdict that stands and `waits_on`
    names what is missing where none does; `size` is `{currency: amount}`, the notional the last cap
    the route read compared, the tier's own where it caps one, None where no cap was read.
    """
    spine = package()
    decisions = advancing(log, spine.projections.PROJECTORS['decisions'], lsn, folds)
    document = (spine.policy.tiers_in_force(log, lsn)
                if spine.policy.TIERS_POLICY in decisions['policies'] else None)
    if document is None:
        return None
    markets = advancing(log, spine.projections.PROJECTORS['markets'], lsn, folds)['names']
    verdict = spine.tiers.assess(
        document, terms, dict((name, row['values_hash']) for name, row in markets.items()))
    tier = next((row for row in document[spine.policy.TIERS_SECTION]
                 if row['name'] == verdict['tier']), {})
    sized = [(row['bound']['currency'], row['value']) for row in verdict['checks']
             if row['check'] == spine.tiers.NOTIONAL and row['value'] is not None]
    answer = {'tier': verdict['tier'], 'four_eyes': tier.get('four_eyes'),
              'refusals': verdict['refusals'], 'approval_lsn': None, 'waits_on': None,
              'size': dict(sized[-1:]) or None}
    if tier.get('four_eyes'):
        answer['approval_lsn'], answer['waits_on'] = spine.tiers.standing_approval(
            tier, booker, decisions['plans'].get(plan_hash, []))
    return answer


def resolve_market(name, actor=None, process=None):
    """The values vector standing under the market `name`: `{name, values_hash, lsn}`, its bytes
    the store's under `values_hash`, which `read_values` turns into what `patch_market` takes.

    A name nobody declared REFUSES rather than falling back on the book's own market, which is the
    whole point of binding a process to a market by name.

    A NAME IS RESOLVED TO ITS LATEST DECLARATION, across the declarations of the name and the
    official close standing on it alike - a close is one way of declaring what a market stands on,
    and a reader that took the name's own row would answer yesterday's board on a market the desk
    has since closed. The close standing is the market's latest BY DAY, so a past day restated
    never unseats a later day's board; the two are merged by the fold's own as-of key,
    `(effective_time, lsn)`, so a close backdated behind the mark in force does not displace it.

    `private/<subject>/<name>` is one seat's own and resolves for that SUBJECT alone - the name
    carries its owner and `verbs.declare_market` refuses a private name whose subject is not the
    seat declaring it, so ownership reads the same off the name and off the fold. The surveillance
    and admin read of one is an entitlement class this record does not yet classify, so nobody else
    reaches it here. The two rules are checked independently: with `process` named, the market must
    ALSO be the one the tiers policy designates for it, which no private name ever is.
    """
    asking = actor or hub()

    def fold(log):
        spine = package()
        # the fold's own state rather than its rows: the rows drop the as-of key the merge orders by
        markets = _state(log, spine.projections.PROJECTORS['markets'])
        standing = [rows[name] for rows in (markets['names'], markets['closes']) if name in rows]
        if not standing:
            raise SpineRefused(
                'no market is declared under the name {!r} in this record: a process bound to a '
                'market by name may not price on whatever market happens to be loaded, so this '
                'refuses rather than falling back on the book\'s own. The names standing are '
                '{}'.format(name, ', '.join(sorted(
                    set(markets['names']) | set(markets['closes']))) or '(none)'))
        owner = name.split('/')[1] if name.startswith(spine.policy.PRIVATE_MARKET) else None
        if owner is not None and asking != owner:
            raise SpineRefused(
                '{!r} is {!r}\'s own market and this read names {!r}: a private market resolves for '
                'the seat that declared it and for nobody else here, the surveillance and admin '
                'read of one being an entitlement class this record does not yet classify. Ask '
                'that seat, or declare your own'.format(name, owner, asking))
        if process is not None:
            designations = (spine.policy.tiers_in_force(log) or {}).get(
                spine.policy.DESIGNATIONS_SECTION, {})
            if designations.get(process) != name:
                raise SpineRefused(
                    'the process {!r} resolves {} here and this asked for the market {!r}: a '
                    'designated process prices on the market the {} policy designates for it and '
                    'never on another - and never on a {} market, which is one seat\'s own. '
                    'Designate it ({{"{}": {{{!r}: "<market>"}}}}), or resolve the market without '
                    'naming a process'.format(
                        process, repr(designations[process]) if process in designations
                        else 'nothing at all', name, spine.policy.TIERS_POLICY,
                        spine.policy.PRIVATE_MARKET, spine.policy.DESIGNATIONS_SECTION, process))
        latest = max(standing, key=lambda row: (row['as_of'], row['lsn']))
        # the POSITION of the declaration in force, so a file struck on this board names where the
        # board was declared and replays to it rather than to whatever the name answers later
        return {'name': name, 'values_hash': latest['values_hash'], 'lsn': latest['lsn']}

    return folded(fold)


def designated_market(process):
    """The market this record DESIGNATES for `process`, resolved - `resolve_market`'s answer.

    Which board a process prices on is a governance decision the desk declares once, never a
    caller's parameter, so the name comes off the `tiers` policy and resolving another through a
    designated process is unrepresentable rather than merely refused. A home designating nothing is
    told what to declare; a designated name nothing stands under refuses where the name resolves.
    """
    spine = package()
    named = designation(process)
    if not named:
        raise SpineRefused(
            'this record designates no market for {0!r}, so there is no market to price it on: a '
            'seat holding admin designates one on the {1} policy '
            '({{"{2}": {{"{0}": "official"}}}})'.format(
                process, spine.policy.TIERS_POLICY, spine.policy.DESIGNATIONS_SECTION))
    return resolve_market(named, process=process)


def designation(process):
    """The market name the `tiers` policy in force designates for `process`, or None."""
    policy = package().policy
    return folded(lambda log: policy.section_in_force(
        log, policy.TIERS_POLICY, policy.DESIGNATIONS_SECTION)).get(process)


def admit(lane, actor_name=None, book=None):
    """Let this seat put work on the hub's compute, or refuse in the record's own words.

    ASKED BEFORE ANY WORK: each verb that loads or compiles a posted job asks first, so a refused
    seat costs this box nothing, and the queue asks again where every job passes. A STANDING run
    is numbers a fact is about to cite - the hub
    attests them in its own voice - so it asks `mark` over the book the job marks; every other lane
    mints nothing and asks `validate` over the book or any node under it, a seat working one node
    of a book being admitted to price the book.

    Enforcement activates BY DECLARATION, as it does at the writer: with no home configured, or no
    capabilities document in force, every job is admitted and this box is the single-user
    instrument it was. Under one, an unnamed actor is refused by name - a job nobody signed for is
    one the record could not attribute - and a refused seat lands its `capability_denied` in the
    writer's voice before the raise, a repeat coalescing onto the LSN it already has.
    """
    verb, attempted, refused, anywhere = admission(lane)
    entitled(verb, actor_name, book, attempted, refused, anywhere)


def admission(lane):
    """`(verb, attempted, refused, anywhere)` - what `admit` asks `entitled` of a seat putting a
    job of `lane` on the queue."""
    standing = lane == STANDING
    # the type the lane would have filed, or the lane itself where it files none
    return (MARK if standing else VALIDATE, STANDING_TYPE if standing else (lane or CURIOSITY),
            'the calculation asked for does not run', not standing)


def entitled(verb, actor_name, book, attempted, refused, anywhere=False):
    """Let this seat act under `verb` over `book` - over any node under it where `anywhere` - or
    refuse in the record's own words (`withheld`), the denial of `attempted` landed first.
    Every seat where no home is configured or no capabilities document is in force."""
    if not configured():
        return

    def asked(log):
        if log.capabilities()[0] is None:
            return None, None
        subject = actor(actor_name, log)
        return subject, withheld(log, verb, subject, book, refused, anywhere)

    subject, said = folded(asked)
    if said is not None:
        deny(subject, verb, book, attempted, said)


def deny(subject, verb, book, attempted, said):
    """Land the denial of `attempted` by `subject` under `verb` over `book`, then refuse it saying
    `said` before where the denial stands. A following replica refuses locally without chaining."""
    if follows() is not None:
        raise SpineRefused(said, NOT_GRANTED)
    with writing() as log:
        denial = log.refuse(subject, verb, book, attempted)
    raise SpineRefused(said + package().log.RECORDED.format(denial['lsn']), NOT_GRANTED)


def nowhere(act, actor_name):
    """`(seat, verb)` - the seat a request names (`reader`) and the verb `act` demands under the
    capabilities document in force, where the seat holds it at no node at all, its genesis seats
    included; None where it holds it somewhere, and where no readable document is in force or no
    seat is named, which the act's own append judges."""
    if not configured() or not reader(actor_name):
        return None

    def read(log):
        capability = package().capability
        document, genesis = log.capabilities()
        if document is None or document is capability.UNREADABLE:
            return None
        subject, verb = actor(actor_name, log), capability.demanded(act, document)
        return None if capability.nodes(document, subject, verb) or capability.evaluate(
            document, genesis, subject, verb, None) else (subject, verb)

    return folded(read)


def withheld(log, verb, subject, book, refused, anywhere=False):
    """What `entitled` tells `subject` acting under `verb` over `book` - over any node under it
    where `anywhere` - under the document in force on `log`, saying `refused`, before where its
    denial stands; None where the seat may."""
    spine = package()
    document, genesis = log.capabilities()
    if (spine.capability.holds_any(document, subject, verb, book) if anywhere
            else spine.capability.evaluate(document, genesis, subject, verb, book)):
        return None
    over = book if book is not None else spine.capability.ANY_BOOK
    return spine.log.DENIED.format(subject, verb, over, refused, spine.log.UNGRANTED.format(over))


def may(named, nodes, asks):
    """act -> node -> None where the seat `named` may perform the act at that node, else the
    sentence the record refuses it with there, before where its denial would stand: each act the
    map in force has a seat's verb do, at every node of `nodes`, judged as the writer judges it
    (`SpineLog.denied`), and each of `asks`, name -> `(verb, refused, anywhere, at)` as `entitled`
    asks it (`withheld`), at the nodes `at` - the firm keyed `*` - or every node where None. Null
    throughout where no capabilities document is in force."""
    def read(log):
        spine = package()
        capability = spine.capability
        document, genesis = log.capabilities()
        subject = None if document is None else actor(named, log)
        judged = dict({act: nodes for act in capability.ACT_VERB
                       if capability.demanded(act, document) in spine.vocabulary.VERBS},
                      **{name: nodes if at is None else at for name, (*_, at) in asks.items()})

        def verdict(name, node):
            if subject is None:
                return None
            if name in asks:
                verb, refused, anywhere, _ = asks[name]
                return withheld(log, verb, subject, node, refused, anywhere)
            # a narrower act is filed as the type it narrows
            kind = capability.NARROWS.get(name, name)
            scope, verb = capability.scope_of(kind, None, node), capability.demanded(name, document)
            return None if capability.evaluate(document, genesis, subject, verb, scope) \
                else log.denied(kind, subject, verb, scope)

        return {name: {capability.ANY_BOOK if node is None else node: verdict(name, node)
                       for node in at} for name, at in judged.items()}

    return folded(read)


def firmness_policy():
    """The staleness window standing in the record, or the empty document a home declaring none
    runs on.

    A fold rather than a write, so asking what the window is never queues behind a booking or turns
    an acceptance into a `WriterBusy`.
    """
    return folded(package().policy.firmness_in_force)


def check_firmness(pinned, current, pillar_age, quote_id=None, policy=None, held=False):
    """Whether this quote may be booked: the verdict, or a refusal naming what failed and its
    remedy.

    A pure call into `derivus_spine.firmness` over plain data. `policy` is read out of the record
    when the caller hands none in, which is the ordinary case - the window is policy data, so it
    lives in the log rather than in a constant here. `held` is the desk holding the quote firm.
    """
    window = firmness_policy() if policy is None else policy
    with translating():
        return package().firmness.check(pinned, current, pillar_age, window, quote_id=quote_id,
                                        held=held)


def _key(instrument, leg, kind, date):
    """The row's derived key, or None where nothing booked the instrument or the record is not
    installed on this box - the diary being a reading of the book either way.

    The row's own DATE and never its position: a schedule drops the rows it has paid as the book
    rolls, so a position renumbers under a settlement reference already filed while the date it
    named does not move.
    """
    if instrument is None or date is None:
        return None
    try:
        return cashflow_key(instrument, leg, kind, date)
    except SpineRefused:
        return None


def _times(quantity, unit):
    """A quantity of units, or UNKNOWN where the unit is."""
    return None if unit is None else quantity * unit


def _sum(*parts):
    """A total that stays UNKNOWN once any part is."""
    return None if any(part is None for part in parts) else sum(parts)


def _less(held, less):
    """A difference that stays UNKNOWN once either side is."""
    return None if held is None or less is None else held - less


def diary(context, instruments=None):
    """The `Diary` calculation's rows over `context`, sorted, each with its instrument and key.

    `instruments` maps a row's `deal_path` to the instrument address the record books that deal
    under, which is what gives a row its key, references not being unique in a book; a path it
    does not name carries `instrument: null` and `key: null`, so the diary reads on a book nothing
    was ever booked from. The precision and the device are the defaults rather than a valuation's:
    the diary reads the numpy half of a schedule, which is authoritative until the bind and unmoved
    by it.
    """
    config = context.current_cfg
    declared = config.deals['Calculation']
    named, rows = instruments or {}, []
    for row in Diary(config).execute(dict(
            declared, Run_Date=declared['Base_Date'].strftime('%Y-%m-%d'))):
        instrument = named.get(row['deal_path'])
        rows.append(dict(key=_key(instrument, row['leg'], row['kind'], row['due_date']),
                         instrument=instrument, **row))
    return ordered(rows)


def ordered(rows):
    """Diary rows in the order the diary reads: by due day, a row due on none first, then kind,
    leg, position and instrument."""
    return sorted(rows, key=lambda row: (row['due_date'] or '', row['kind'], row['leg'],
                                         row['schedule_index'], row['instrument'] or ''))


#: What a premium row names where its fill states no value date: a day nobody can know.
UNDATED = ('fill {} was booked with a price and no value date, so the day its consideration '
           'settles is not known')


def premiums(book, folds=None):
    """A `premium` row for every fill of `book` whose consideration moves money - its quantity
    times its price not nothing - and whose own ticket stands, a fill under a rejected ticket
    (`status_of`, the decisions fold ADVANCED in `folds`) instructing no payment: its
    consideration from the bank's side, in the currency the fill states, None where it states
    none, due on its `value_date`, keyed as the diary keys a row over its instrument and execution
    reference, and its deal named by the record's own terms. A fill stating no value date is due on
    no day, the row saying why (`UNDATED`)."""
    moving = [fill for fill in fills(book) if fill.get('price') and float(fill['quantity'])]

    def read(log):
        decisions = _state(log, package().projections.PROJECTORS['decisions'], folds=folds)
        said = status_of([dict(fill, ticket=fill.get('ticket')) for fill in moving], decisions)
        standing = [fill for fill, status in zip(moving, said) if status != STATUSES[0]]
        return standing, {fill['instrument']: stored(fill['instrument'], log) for fill in standing}

    priced, terms = folded(read)
    return [dict(Diary._row(
        PREMIUM, terms[fill['instrument']].get('Reference'), fill['execution_reference'], 0,
        fill.get('value_date'), currency=fill.get('currency'), determined=True,
        amount=-float(fill['quantity']) * float(fill['price']),
        reason=None if fill.get('value_date') else UNDATED.format(fill['execution_reference'])),
        deal_path=None, netting_set=fill['netting_set'], instrument=fill['instrument'],
        key=cashflow_key(fill['instrument'], fill['execution_reference'], PREMIUM,
                         fill.get('value_date'))) for fill in priced]


def owed(row):
    """What the diary `row` still instructs: what is `outstanding` where part of it is settled
    (`verbs.settlement`), else its amount."""
    return row.get('outstanding', row['amount'])


def export_settlements(rows, official_values_hash, due_before):
    """The settlement file for ONE day: every payment and premium (`SETTLES`) due on or before
    `due_before` that is not already settled, at what it still owes (`owed`), against one market.

    Takes the diary, the hash of the market it is struck on and the day it settles, and nothing else
    - no book, no service, no executor. The hash comes back as `values_hash`, the BOARD the file was
    struck on, leaving `market` free for the name a caller resolved it under. `due_before` has no
    default: a settlement file is struck FOR a date, and one that exported every future payment
    would instruct the whole book. A row due on no day is never instructed. A row whose amount is
    UNDETERMINED refuses by name rather than exporting a zero: a floating amount is not known until
    its resets fix, and instructing a payment of 0.0 for one is a wrong payment rather than a
    missing one. A row carries its `kind`, which its settlement is filed under, and the `agreement`
    the diary's row is due under, null where the record names none; and, as the diary's row reads
    them (`service.announced`), the trade's `reference`, its `counterparty` and `client` and the
    `direction` the money moves, each null where the diary names none. A row the bank pays under
    an agreement a hold stands on (its `held`, `service.answered`) is not instructed: it is listed
    apart under `held`, naming the hold's reason, since when and who filed it, and no total counts
    it.
    """
    payments = [dict(row, amount=owed(row)) for row in rows if row['kind'] in SETTLES
                and row['state'] != SETTLED and row['due_date'] and row['due_date'] <= due_before]
    undetermined = [row for row in payments if not row['determined']]
    if undetermined:
        raise ValueError(
            'these {} rows are due and their amount is not determined, so nothing is exported for '
            'them: {}. A floating amount fixes when its resets do - file the observations and '
            'export again, or export the determined rows by asking for them'.format(
                len(undetermined), ', '.join(
                    '{} {} {}[{}] on {}'.format(row['key'], row['instrument'], row['leg'],
                                                row['schedule_index'], row['due_date'])
                    for row in undetermined[:8])))
    unnamed = [row for row in payments if not row['currency']]
    if unnamed:
        raise ValueError(
            'these {} rows name no currency, so nothing is exported for them: {}. A settlement '
            'file totals BY currency, and a total under none is money going nowhere - name the '
            "deal's own Currency and export again".format(
                len(unnamed), ', '.join('{} {}[{}]'.format(row['key'], row['leg'],
                                                           row['schedule_index'])
                                        for row in unnamed[:8])))
    totals, fields = {}, ('key', 'kind', 'instrument', 'leg', 'schedule_index', 'due_date',
                          'currency', 'amount', 'agreement', 'reference', 'counterparty', 'client',
                          'direction')
    for row in payments:
        if not row.get('held'):
            totals[row['currency']] = totals.get(row['currency'], 0.0) + row['amount']
    return {'values_hash': official_values_hash, 'due_before': due_before, 'totals': totals,
            'rows': [{field: row.get(field) for field in fields}
                     for row in payments if not row.get('held')],
            'held': [dict({field: row.get(field) for field in fields}, held=row['held'])
                     for row in payments if row.get('held')]}


class SettlementRow(Answer):
    """One payment or premium of a settlement file, instructed or held (`export_settlements`)."""
    fields = [
        F('key', 'Text',
          description="The row's settlement address, which the settlement clearing it is filed "
                      'against'),
        F('kind', 'Text', values=list(SETTLES),
          description="What the row settles as: payment, money a trade's terms pay; premium, the "
                      'consideration of a priced fill'),
        F('instrument', 'Text',
          description='The address the record books the trade under'),
        F('leg', 'Text',
          description="The part of the trade the row sits on - a schedule, a payment's field or a "
                      "premium's execution reference"),
        F('schedule_index', 'Integer',
          description="The row's position within its leg's schedule, nought on a row of its own"),
        F('due_date', 'Date', description='The day the row pays'),
        F('currency', 'Text', description='The currency the amount is paid in'),
        F('amount', 'Float',
          description='What the row still instructs - its amount, or what is outstanding where '
                      'part of it is settled - positive where the bank receives it and negative '
                      'where it pays, in the currency named'),
        F('agreement', 'Text',
          description="The agreement the row is due under, which its settlement names, blank where "
                      'the record declares none'),
        F('reference', 'Text',
          description="The trade's reference in the book, or in the terms the record holds for a "
                      'premium'),
        F('counterparty', 'Text',
          description="The legal entity the trade's netting set names, blank outside one"),
        F('client', 'Text',
          description="That legal entity's declared name, else its identifier, blank outside a "
                      'netting set'),
        F('direction', 'Text', values=['receives', 'pays'],
          description='Who pays whom: receives, the client pays the bank; pays, the bank pays the '
                      'client'),
        F('held', 'Container', default=None, parts=Hold,
          description='On a row listed as held, the hold on its agreement that keeps it out of the '
                      'file')]


class Unknown(Answer):
    """A number nobody can know, named rather than read as zero."""
    fields = [
        F('instrument', 'Text',
          description='The address of the trade the unknown number is of, blank where it is of no '
                      'one trade'),
        F('what', 'Text', description='What is not known, in a sentence')]


#: The figures of a P&L row, each in the reporting currency and from the bank's side: what a
#: total sums.
PNL_FIGURES = [
    F('value_start', 'Float',
      description="The position's value to the bank at the start's close, its quantity times its "
                  'unit mark less what the unit paid that day, an asset positive'),
    F('value_end', 'Float',
      description="The position's value to the bank at the end's close, its quantity times its "
                  'unit mark less what the unit paid that day, an asset positive'),
    F('premiums', 'Float',
      description="The consideration of the window's fills, positive where the bank received it, "
                  "crossed at the rate each booking filed, blank where a fill states no price"),
    F('payments', 'Float',
      description='What the position paid in the window, positive where the bank received it, '
                  'each payment at the close standing on its own day'),
    F('fees', 'Float',
      description='The fees filed against the position in the window, negative where the bank '
                  'paid them'),
    F('existing', 'Float',
      description='What the position held at the start made over the window, its move in value '
                  'less what the window\'s fills added at the end\'s marks; blank where the '
                  "window traded a position out before its last marked day, which the end's "
                  'marks then do not value, the P&L known all the same'),
    F('trading', 'Float',
      description="What the window's fills made against the end's marks, their premiums "
                  'included; blank where the window traded a position out before its last marked '
                  "day, which the end's marks then do not value, the P&L known all the same"),
    F('pnl', 'Float',
      description='The value at the end less the value at the start plus the premiums, payments '
                  'and fees'),
    F('realised', 'Float',
      description='The cash realised in the window at average cost: what the window closed made '
                  'against the average price it was opened at, with the payments and fees, the '
                  "open basis released on the position's last day"),
    F('unrealised', 'Float',
      description='The change over the window in what is not realised, the P&L less its realised '
                  'part, where a position closed out gives back the mark it carried')]


class PnlRow(Answer):
    """One position's P&L between two marks (`PnL.pnl`), every figure null where it is not
    known."""
    fields = [
        F('instrument', 'Text',
          description="The address of the position's terms"),
        F('agreement', 'Text',
          description='The agreement the fills named, else the netting set the trade sits under'),
        F('portfolio', 'Text',
          description="The node of the book's tree the position sits in"),
        F('counterparty', 'Text',
          description='The legal entity the position faces, blank where the record names none'),
        F('reference', 'Text',
          description="The trade's reference, blank where the book holds none"),
        F('client', 'Text', default=None,
          description="The name the record declares for the counterparty, else the counterparty "
                      'itself, blank where the record names none'),
        F('status', 'Text', values=list(STATUSES), default=None,
          description="Where the position's tickets stood at the end's marks, as its positions row "
                      'reads them: workflow, which moves no figure, a rejected trade standing all '
                      'the same'),
        F('restruck_to', 'Text', default=None,
          description='The reference of the terms a restrike in the window moved the position '
                      'onto, blank where none did'),
        F('restruck_from', 'Text', default=None,
          description='The reference of the terms a restrike in the window moved onto these, '
                      'blank where none did'),
        F('quantity_start', 'Float',
          description="The position at the start's close in units of the terms as written, "
                      'positive where the bank holds the terms as written'),
        F('quantity_end', 'Float',
          description="The position at the end's close in units of the terms as written, "
                      'positive where the bank holds the terms as written'),
        F('unit_start', 'Float',
          description="The value of one unit of the terms at the start's close, in the reporting "
                      'currency, blank where the close could not value it'),
        F('unit_end', 'Float',
          description="The value of one unit of the terms at the end's close, in the reporting "
                      'currency, blank where the close could not value it'),
        F('paid_start', 'Float',
          description='What one unit paid on the start\'s day, in the reporting currency, blank '
                      'where it is not known'),
        F('paid_end', 'Float',
          description="What one unit paid on the end's day, in the reporting currency, blank where "
                      'it is not known')] + PNL_FIGURES


class Break(Answer):
    """A settlement that moved another amount than the payment it settles determines - the P&L
    booking the determined one."""
    fields = [
        F('key', 'Text',
          description='The settlement address of the payment settled'),
        F('instrument', 'Text',
          description='The address of the trade whose diary announces the payment'),
        F('determined', 'Float',
          description='The payment the diary determines for the units held, in its currency, '
                      'positive where the bank receives it'),
        F('currency', 'Text', description="The payment's own currency"),
        F('settled', 'Float',
          description='What the settlement moved, in its asset, positive where the bank received '
                      'it'),
        F('asset', 'Text', description='The currency the settlement moved'),
        F('difference', 'Float',
          description='What was settled less what was determined, blank where the two are in '
                      'different currencies'),
        F('reference', 'Text',
          description="The settlement system's reference for the movement"),
        F('value_date', 'Text', description='The day the money moved')]


class FactorMove(Answer):
    """One risk factor the explain read: a quote the book's factors are built from, or a
    factor's point."""
    fields = [
        F('block', 'Text', default=None,
          description='The market prices block a quote sits in, on a quote alone'),
        F('quote', 'Text', default=None,
          description="The quote's label within its block, on a quote alone"),
        F('factor', 'Text', default=None,
          description='The price factor, on a factor alone'),
        F('tenor', 'Table', default=None,
          description="The point's coordinates on the factor, empty on a spot, on a factor alone"),
        F('delta', 'Float',
          description="The held positions' change in value per unit change of the level at the "
                      "start's close, in the reporting currency"),
        F('start', 'Float', description="The level at the start's close"),
        F('end', 'Float',
          description="The level at the end's close, blank where it is not found"),
        F('move', 'Float',
          description='The level at the end less the level at the start'),
        F('pnl', 'Float',
          description='The delta times the move, the first-order part of what the move made, '
                      'positive where it is a gain to the bank, in the reporting currency')]


class Explain(Answer):
    """Why the positions held at the start made what they made (`PnL.explain`)."""
    fields = [
        F('existing', 'Float',
          description='What the positions held at the start made, summed over the rows'),
        F('carry', 'Float',
          description="What time alone made: the start's book rolled to the end's day on the "
                      "start's market, with what it paid meanwhile"),
        F('market', 'Float',
          description="The sum of the factors' first-order parts, a factor whose end level is not "
                      'known left out'),
        F('residual', 'Float',
          description='What the held positions made less the carry and the market: everything '
                      'the first-order terms do not hold - second order in spot and vol, their '
                      "cross effects and the trades' own non-linearity"),
        F('reserves', 'Float',
          description='Reserves, which the explain does not work out and shows blank'),
        F('factors', 'Table', parts=FactorMove,
          description='Each risk factor that moved and that the held positions are sensitive to, '
                      'largest part first'),
        F('unknown', 'Table', parts=Unknown,
          description='Each number of the explain nobody can know'),
        F('note', 'Text',
          description="Why some quote blocks were read on their factors rather than their quotes, "
                      'blank where none was')]


class PnL:
    """The desk's P&L - what the book made between two marked closes, or since the last one.

    A close is MARKED by one standing run valuing ONE UNIT of every instrument the book holds or
    traded since the last marks, each as written, on the close's own values: a position's value is
    its quantity times its unit mark, any grouping of the book is a sum, and a past close replays
    from the job the run attested rather than from a book file that has moved since. Between two
    marks, per position,

        P&L = value at the end - value at the start + premiums + payments + fees

    in the reporting currency: the premiums at each fill's consideration, crossed at the rate its
    booking filed; the payments at what the diary determines, falling due in the window, else what
    the settlements FILED in the window moved, and the fees as filed, each at the official close
    standing on its own day as the record stood at the end of the business day it counts in - so a
    late filing lands in the day it was filed, a day already struck never moves, and a month is the
    sum of its days; the realised half at average cost, a position's open basis released in the
    window its last day falls in. The engine values a payment into the marks of the day it falls
    due, so a position's value at a close is its quantity times its unit mark LESS what that day
    paid - the close is the end of the day and the payment is cash by then. A number nobody can
    know - a fill booked with no price, a payment neither the diary nor a settlement states, a day
    no close stands on - is NAMED, never read as zero.
    """

    #: A row's figures, in the order a reader sees them, and the ones a total sums.
    FIGURES = ('value_start', 'value_end', 'premiums', 'payments', 'fees', 'existing', 'trading',
               'pnl', 'realised', 'unrealised')
    #: The new-deal split, which needs a unit mark at the end for a position traded to nothing in
    #: the window - one the end's marks may not carry - and so can be unknown while the P&L is not.
    SPLIT = ('existing', 'trading')

    @staticmethod
    def unit_node(address, terms):
        """One unit of the instrument `terms`, as written, filed under its own `address`."""
        node = {'Instrument': {'.Deal': dict(
            {key: value for key, value in terms.items() if key != 'Children'}, Reference=address)}}
        if terms.get('Children'):
            node['Children'] = deepcopy(terms['Children'])
        return node

    @staticmethod
    def held_terms(document, wanted):
        """`{address: terms}` for every instrument in `wanted` - read off the first node of the book
        file carrying it, a structure being ONE instrument with its legs inside its terms, and off
        the record's own copy of the terms where the file no longer holds one."""
        containers, found = mapping['Instrument']['containers'], {}

        def frame(node):
            return instrument_address(node) not in wanted and node['Instrument'][
                '.Deal'].get('Object') in containers

        for _, node in walk_job_deals(document, frame):
            address = instrument_address(node)
            if address in wanted:
                found.setdefault(address, instrument_of(node))
        for address in sorted(set(wanted) - set(found)):
            found[address] = stored(address)
        return found

    @classmethod
    def held_legs(cls, children, known):
        """`{leg address: holder address}` for every leg inside an instrument of `known` - a
        structure held whole is ONE instrument, so what its legs pay, and the day the last of them
        ends, are its own. `children` is a deal tree, the netting sets it nests positions in walked
        through; a node is the instrument its terms hash to, or a unit a marks job files under that
        address."""
        containers, found = mapping['Instrument']['containers'], {}

        def holder_of(node):
            address = instrument_address(node)
            filed = node['Instrument']['.Deal'].get('Reference')
            return address if address in known else filed if filed in known else None

        def frame(node):
            return holder_of(node) is None and node['Instrument']['.Deal'].get(
                'Object') in containers

        for _, node in schema.walk(children, frame):
            holder = holder_of(node)
            if holder is not None:
                found.update((instrument_address(leg), holder)
                             for leg in schema.leaves(node.get('Children', ())))
        return found

    @classmethod
    def apart(cls, units):
        """`units` in as few groups as leave every leaf to one unit of its group: a leaf two units
        carry - the same terms, as a restruck structure's untouched legs beside the ones it
        replaced - is read once per unit, each unit in a group of its own."""
        groups = []
        for unit in units:
            leaves = {instrument_address(leaf) for leaf in schema.leaves([unit])}
            group = next((group for group in groups if not group[1] & leaves), None)
            if group is None:
                groups.append(([unit], leaves))
            else:
                group[0].append(unit)
                group[1].update(leaves)
        return [group for group, _ in groups]

    @classmethod
    def marks_job(cls, document, terms, cut=None):
        """The job marking `terms` ({address: terms}): one unit of each on `document`'s market and
        calculation, as a base valuation under the marks book - which names `cut`, the position of
        the record the terms were read at, where the marks close a business day there."""
        calc = dict(document['Calc'])
        calc['Calculation'] = {key: value for key, value in dict(
            calc['Calculation'], Object='BaseValuation').items() if key != 'Greeks'}
        book = package().verbs.marks_name(book_name(document), cut)
        calc['Deals'] = dict(calc['Deals'], Reference=book, Deals={
            'Children': [cls.unit_node(address, terms[address]) for address in sorted(terms)]})
        return {'Calc': calc}

    @staticmethod
    def mtm_rows(table):
        """Each row of a run's `mtm` table in wire form below the grand total the reporter puts
        first, `{column: cell}` and `top`, whether it is a top-level deal: one naming the total."""
        frame = table['.DataFrame']
        rows = [dict(zip(frame['columns'], row)) for row in frame['data']]
        return [dict(row, top=row['Parent'] == rows[0]['Reference']) for row in rows[1:]]

    @classmethod
    def unit_marks(cls, results):
        """`{address: value}` off a marks run's results - its top-level rows, each one unit of the
        instrument filed under its own address. An instrument the run could not price, or that had
        expired, has no row."""
        return {row['Reference']: float(row['Value'] or 0.0)
                for row in cls.mtm_rows(tables_of(results)['mtm']) if row['top']}

    @classmethod
    def marked(cls, book, closes, attestations, days):
        """`{day: marks}` - the LATEST standing marks run of `book` on each of `closes`, keyed by
        the day it valued the book as of: the position of the record it read the book at, which
        closes that business day, the values it stood on, the addresses of the job it attested
        and the result, and the `files` that job read, null where its attestation says none.
        `loaded` reads a marks' numbers. `days` keeps `{(job address, book): (day, cut)}`, None
        for a job marking no book of that name: a job is immutable, so each is opened once."""
        values, found = {row['values_hash'] for row in closes}, {}
        for row in attestations:
            if row['values_hash'] not in values:
                continue
            if (row['job'], book) not in days:
                job = stored(row['job'])
                named = package().verbs.marks_of(job['Calc']['Deals'].get('Reference'))
                days[(row['job'], book)] = None if named is None or named[0] != book else (
                    base_day(job), named[1])
            if days[(row['job'], book)] is None:
                continue
            day, cut = days[(row['job'], book)]
            if day not in found or row['lsn'] > found[day]['attested']:
                # a marks job naming no cut read the book where it was attested
                found[day] = {'day': day, 'lsn': row['lsn'] if cut is None else cut,
                              'attested': row['lsn'], 'values_hash': row['values_hash'],
                              'job': row['job'], 'result': row['result'],
                              'files': row.get('files')}
        return found

    @classmethod
    def loaded(cls, marks):
        """`marks` with what a P&L reads off them: the `document` of the job it attested and the
        unit marks of its result."""
        return dict(marks, document=stored(marks['job']),
                    units=cls.unit_marks(stored(marks['result'])))

    @classmethod
    def beginning(cls, end, document):
        """The start of a window opening where the book began: before its first fill it held
        nothing and was worth nothing, so it comes before every day and every fact, and it reads
        the job and close of `end`, a job of `document` holding nothing where `end` is live."""
        return dict({key: end.get(key) for key in ('job', 'files', 'values_hash', 'values')},
                    day='', lsn=0, units={}, beginning=True,
                    document=end.get('document') or cls.marks_job(document, {}))

    @staticmethod
    def within(row, portfolio=None, agreement=None, clients=None, sight=None):
        """Whether a position row sits in the scope asked for: under a portfolio path, under one
        agreement, with a counterparty among `clients`, and where a seat whose `sight` this is sees
        it (`spine.visible`) - the whole book where nothing is named."""
        return ((portfolio is None or under(row['portfolio'], portfolio))
                and (agreement is None or row['agreement'] == agreement)
                and (clients is None or row.get('counterparty') in clients)
                and reaches(sight, row['portfolio']))

    @staticmethod
    def rates(values, reporting, base):
        """`{currency: units of the reporting currency per unit}` at a values vector's quoted spots
        (`utils.quoted_crosses`), every spot priced in `base`, which is one."""
        return utils.quoted_crosses(dict(values, **{'FxRate.' + base: {'Spot': 1.0}}), reporting)

    @classmethod
    def rates_on(cls, closes, reporting, base):
        """`(day, lsn) -> rates` - what one unit of each currency is worth in the reporting one at
        the official close STANDING on a day, as the record stood at `lsn`: the last declared for
        that day or before it among those filed by then, a restatement standing over the close it
        restates. None where none stands. A movement of cash is booked at it as the record stood at
        the end of the business day the movement counts in, so a window read again later, or inside
        a longer one, books it at the same rate and a month stays the sum of its days."""
        ordered, answered = sorted(closes, key=lambda close: (close['date'], close['lsn'])), {}

        def on(day, lsn):
            found = None
            for close in ordered:
                if close['date'] > day:
                    break
                if close['lsn'] <= lsn:
                    found = close
            if found is None:
                return None
            if found['values_hash'] not in answered:
                answered[found['values_hash']] = cls.rates(stored(found['values_hash']),
                                                           reporting, base)
            return answered[found['values_hash']]

        return on

    @staticmethod
    def filed(before, after):
        """The movements of money filed between two positions of the record, off the `cash` rows at
        each: a new one whole, and a restated one as the filing it corrects taken back and the
        correction put in its place, each on its own value date."""
        standing, moved = {row['reference']: row for row in before}, []
        for row in after:
            old = standing.get(row['reference'])
            if old is None or old['lsn'] != row['lsn']:
                moved.extend(([dict(old, amount=-old['amount'])] if old else []) + [row])
        return moved

    @classmethod
    def recorded(cls, cut, costs, fills, known=None):
        """`day -> {through, dealt}` - what each position held at the END of a day, which is what
        it is paid what falls due that day on, and what it traded on it, as the record stood at the
        marks: `cut` is every marks' `(lsn, day)` and the end's, oldest first, `costs(lsn)` the
        `costs` rows there - `known` the ones already read - and `fills(after, until)` what was
        filed between two positions. A trade's price carries what its own day pays, so a seller
        that day is paid nothing and a buyer all of it, and an amendment restrikes the position for
        the whole of the business day it was filed in."""
        marked, answered = dict(cut), {}
        folded = {lsn: {(row['instrument'], row['agreement'], row['portfolio']): row['quantity']
                        for row in rows} for lsn, rows in (known or {}).items()}

        def held(lsn):
            if lsn not in folded:
                folded[lsn] = {} if lsn is None else {
                    (row['instrument'], row['agreement'], row['portfolio']): row['quantity']
                    for row in costs(lsn)}
            return folded[lsn]

        def on(day):
            if day not in answered:
                before = max((lsn for lsn, at in cut if at < day), default=None)
                through = max((lsn for lsn, at in cut if at <= day), default=None)
                dealt = {}
                if marked.get(through) == day:
                    for fill in fills(before or 0, through):
                        dealt[cls._where(fill)] = dealt.get(cls._where(fill), 0.0) + abs(
                            float(fill['quantity']))
                answered[day] = {'through': held(through), 'dealt': dealt}
            return answered[day]

        return on

    @classmethod
    def pnl(cls, start, end, record, scope):
        """The P&L between two marks, per position and in total.

        `start` and `end` are marks (`{day, lsn, units, rates}`), `rates` what one unit of each
        currency was worth in the reporting one at the close they stood on. `record` is what the
        record says of the window: `costs_start` and `costs_end`, `cash_start` and `cash_end`, the
        `costs` and `cash` rows at the two marks; `fills`, every fill between them with the business
        `day` it was traded on; `diary`, every payment the instruments held in the window announce,
        per unit, keyed as a settlement names it and answered as the record stands at the end;
        `premiums`, each fill's consideration (`premiums`) where a settlement was filed against one;
        `last_days`, the last day of every instrument that has one; `positions_end`, the `positions`
        rows at the end, which carry the counterparty; `cut`, every marks' `(lsn, day)` and the
        end's, oldest first; `days`, the record on a day (`recorded`); `rates(day, lsn)`, the close
        standing on a day as filed by a position; `fills_between(after, until)`; and `tolerances`,
        the epsilons the record declares. `scope` narrows the rows, and below the whole book the
        unknowns to those naming an instrument of them or none, and the breaks to theirs.

        A PAYMENT THE DIARY DETERMINES, OR A FILL'S CONSIDERATION, IS BOOKED AT ITS AMOUNT - every
        kind that settles (`SETTLES`) - and the money standing against it
        at the end is read as one settlement however many filings moved it (`_breaks`): what it
        moved in the row's currency that is not that amount, short or past it, and each movement
        in another, is a BREAK - `{key, instrument, determined, currency, settled, asset,
        difference, reference, value_date}` under `breaks`, the payment determined in its
        `currency` and settled in the `asset` - and never an unknown.

        A MOVEMENT COUNTS IN THE WINDOW IT WAS FILED IN, and a payment the diary determines in the
        one it falls due in, each read as the record stood at the end of that business day: its
        rate, and whose it is. A late filing lands in the day it was filed and a day already struck
        never moves.

        THE CLOSE IS THE END OF THE DAY. The marks value a payment into the day it falls due, so a
        position's value at a close is its quantity times its unit mark less what the unit PAID that
        day: every payment the diary determines, and every one it does not that a settlement filed
        by the marks moved. One nothing settled by then is still the book's and stays in its value,
        and a window it leaves without the money is UNKNOWN, named.

        A position whose last day falls in the window CLOSES at its settlement value there: its mark
        at the end is nothing, its open basis is released to realised and its payoff arrives as the
        payment it is. One whose last day came on or before the start is worth nothing, realises
        only the money it moves, and it and one holding nothing stand only through that money - a
        payoff settling at T+2, a fee filed after the position closed.
        """
        def key_of(row):
            return row['instrument'], row['agreement'], row['portfolio']

        counterparties = {key_of(row): row.get('counterparty') for row in record['positions_end']}
        before, after = ({key_of(row): row for row in rows}
                         for rows in (record['costs_start'], record['costs_end']))
        window = {}
        for fill in record['fills']:
            window.setdefault(cls._where(fill), []).append(fill)
        settled, standing = {}, {'start': {}, 'end': {}}
        for movement in cls.filed(record['cash_start'], record['cash_end']):
            settled.setdefault((movement['kind'], movement['subject']), []).append(movement)
        for side in standing:
            for row in record['cash_' + side]:
                standing[side].setdefault((row['kind'], row['subject']), []).append(row)
        every = set(before) | set(after) | set(window)
        held = {}
        for key in every:
            held.setdefault(key[0], []).append(key)
        carried = {}
        for instrument, announced in record['diary'].items():
            for row in announced:
                carried.setdefault(row['key'], []).append((instrument, row))
        for row in record['premiums']:
            carried.setdefault(row['key'], []).append((row['instrument'], row))
        flows = dict(record, start=start['day'], end=end['day'], settled=settled, standing=standing,
                     held=held, carried=carried, owners={}, paid={})

        unknown, breaks, judged = [], [], {}
        for (kind, subject), moved in sorted(settled.items()):
            for movement in moved:
                # a settlement no row here announces, one against a payment nobody held, and a fee
                # nobody traded or held, belong to nothing
                if kind in SETTLES and subject not in carried:
                    unknown.append({'instrument': None, 'what': 'settlement {} was filed against a '
                                    "{} this window's diary does not announce".format(
                                        movement['reference'], kind)})
                elif kind in SETTLES:
                    instrument, row = carried[subject][0]
                    owing = cls._owing(subject, row, movement, flows)
                    if not owing:
                        unknown.append({'instrument': instrument, 'what': 'settlement {} moved a '
                                        'payment no position held when it fell due'.format(
                                            movement['reference'])})
                    elif row['determined'] and movement in standing['end'].get((kind, subject), ()):
                        # what the row determines is booked; the row is judged once, at the last
                        # of its movements the window filed
                        judged[subject] = (instrument, row, movement, owing)
                if kind == 'fee' and not cls._owners(movement, flows):
                    unknown.append({'instrument': subject, 'what': 'fee {} falls to no position - '
                                    'none under the book traded or held what it was filed '
                                    'on'.format(movement['reference'])})
        for subject, judging in sorted(judged.items()):
            breaks.extend(cls._breaks(subject, *judging, flows))
        rows = []
        for key in sorted(every):
            instrument, agreement, portfolio = key
            if not cls.within({'agreement': agreement, 'portfolio': portfolio,
                               'counterparty': counterparties.get(key)}, **scope):
                continue
            q_start = before.get(key, {}).get('quantity', 0.0)
            q_end = after.get(key, {}).get('quantity', 0.0)
            traded = window.get(key, [])
            last = flows['last_days'].get(instrument)
            payments = cls._payments(key, flows, unknown)
            fees = cls._fees(key, flows, unknown)
            closed = last is not None and last <= start['day']
            # one holding nothing, or past its last day, stands only through money it still moves
            if ((closed or not (q_start or q_end)) and not traded and payments == 0.0
                    and fees == 0.0):
                continue
            ended = last is not None and last <= end['day']
            u_start, u_end = start['units'].get(instrument), end['units'].get(instrument)
            paid_start = (0.0, None) if closed else cls._paid(key, start, 'start', flows)
            paid_end = (0.0, None) if ended else cls._paid(key, end, 'end', flows)
            # a unit at a close, less what it paid that day; nothing once its last day has come
            mark_start = 0.0 if closed else cls._worth(u_start, paid_start[0])
            mark_end = 0.0 if ended else cls._worth(u_end, paid_end[0])
            value_start = 0.0 if not q_start else _times(q_start, mark_start)
            value_end = 0.0 if not q_end else _times(q_end, mark_end)
            for value, unit, paid, side in ((value_start, u_start, paid_start, 'start'),
                                            (value_end, u_end, paid_end, 'end')):
                if value is None:
                    unknown.append({'instrument': instrument, 'what': paid[1] if unit is not None
                                    else 'no mark at the {}{}'.format(side, (
                                        ' - the run could not price it' if side == 'end' else ''))})
            premiums, dealt = 0.0, sum(float(fill['quantity']) for fill in traded)
            for fill in traded:
                if fill.get('price') is None:
                    unknown.append({'instrument': instrument, 'what': 'fill {} was booked with no '
                                    'price'.format(fill['execution_reference'])})
                    premiums = None
                elif premiums is not None:
                    premiums -= float(fill['quantity']) * float(fill['price']) * float(
                        fill.get('rate', 1.0))
            moved = _less(value_end, value_start)
            # what the window's trades earned against the end: nothing where they net to nothing
            earned = 0.0 if not dealt else _times(dealt, mark_end)
            total = _sum(moved, premiums, payments, fees)
            rows.append({
                'instrument': instrument, 'agreement': agreement, 'portfolio': portfolio,
                'counterparty': counterparties.get(key), 'quantity_start': q_start,
                'quantity_end': q_end, 'unit_start': u_start, 'unit_end': u_end,
                'paid_start': paid_start[0], 'paid_end': paid_end[0],
                'value_start': value_start, 'value_end': value_end, 'premiums': premiums,
                'payments': payments, 'fees': fees,
                # what the book held moved, and what the window's trades earned against the end
                'existing': _less(moved, earned), 'trading': _sum(earned, premiums),
                'pnl': total, 'realised': cls._realised(
                    key, closed, ended and last > start['day'], (before, after),
                    (premiums, payments, fees), unknown)})
            rows[-1]['unrealised'] = _less(total, rows[-1]['realised'])
        # below the book an unknown of another node's instrument is the book's; one naming none
        # cannot be placed, so it stays on every read
        if not cls.within({'portfolio': (scope.get('portfolio') or '').split('/')[0],
                           'agreement': None, 'counterparty': None}, **scope):
            mine = {row['instrument'] for row in rows} | {None}
            unknown = [entry for entry in unknown if entry['instrument'] in mine]
            breaks = [entry for entry in breaks if entry['instrument'] in mine]
        unknown = [json.loads(named) for named in sorted({json.dumps(row, sort_keys=True)
                                                          for row in unknown})]
        return {'rows': rows, 'unknown': unknown, 'breaks': breaks,
                'realised_method': 'average cost',
                'total': {figure: _sum(*(row[figure] for row in rows)) for figure in cls.FIGURES},
                'complete': not unknown and all(
                    row[figure] is not None for row in rows
                    for figure in cls.FIGURES if figure not in cls.SPLIT)}

    @classmethod
    def explain(cls, rows, last_days, start, end, run):
        """WHY the positions a window started with made what they made - the P&L `rows` of one scope
        between the days `start` and `end` - never assembling the P&L out of its pieces.

        `existing` is theirs, and it is the CARRY of the start's book rolled to the end's day at the
        start's own quotes - a position whose last day fell in the window closing at nothing, which
        time alone did - plus the MARKET, every risk factor's move between the two closes times the
        start's own sensitivity to it, plus the RESIDUAL nothing here explains. `run(quantities)`
        values the positions still standing at the end - `{instrument: quantity}` - and answers
        `(opened, closed, rolled, note)`: the start's value and sensitivities, the end's levels of
        the same factors, the start's value rolled to the end's day and why its quotes did not
        connect, where they did not. The runs value a day's payments into that day as the marks do,
        and the carry takes out what a row's values take out. Reserves are not carried, so none is
        explained.
        """
        quantities, carry, existing, paid, unknown = {}, 0.0, 0.0, {}, []
        for row in rows:
            existing = _sum(existing, row['existing'])
            if row['existing'] is None:
                unknown.append({'instrument': row['instrument'], 'what': 'what it held moved is '
                                'not known, so neither is what explains it'})
            last = last_days.get(row['instrument'])
            if not row['quantity_start'] or last is not None and last <= start:
                continue
            if last is not None and last <= end:
                carry = _sum(carry, row['existing'])
            else:
                quantities[row['instrument']] = (quantities.get(row['instrument'], 0.0)
                                                 + row['quantity_start'])
                paid[row['instrument']] = _sum(paid.get(row['instrument'], 0.0), _times(
                    row['quantity_start'], _less(row['paid_start'], row['paid_end'])))
        answer = {'existing': existing, 'carry': carry, 'market': 0.0, 'residual': None,
                  'reserves': None, 'factors': [], 'unknown': unknown, 'note': None}
        quantities = {instrument: held for instrument, held in quantities.items() if held}
        if quantities:
            try:
                opened, closed, rolled, answer['note'] = run(quantities)
            except Exception as refused:
                answer['unknown'].append({'instrument': None, 'what': 'the positions would not '
                                          'value for the explain: {}'.format(refused)})
                answer['carry'] = answer['market'] = None
                return answer
            taken = _sum(*(paid[instrument] for instrument in sorted(quantities)))
            if taken is None:
                answer['unknown'].append({'instrument': None, 'what': 'what a position paid on the '
                                          'day of a marks is not known, so neither is its carry'})
            answer['carry'] = _sum(carry, rolled - opened['value'], taken)
            answer['factors'], moved = cls._moved(opened, closed)
            answer['unknown'].extend(moved)
            answer['market'] = sum(row['pnl'] for row in answer['factors']
                                   if row['pnl'] is not None)
        answer['residual'] = _less(_less(existing, answer['carry']), answer['market'])
        return answer

    @classmethod
    def _moved(cls, opened, closed):
        """`(rows, unknown)` - every risk factor the start's sensitivities read that moved, with its
        move to the end and what that move made: per quote the factors are built from, and per
        factor for the rest - the factors a quote stands for being explained by the quote. Largest
        first."""
        rows, unknown = [], []
        ends = {(row['block'], row['quote']): row['level'] for row in closed['quotes']}
        for row in opened['quotes']:
            rows.append(dict({'block': row['block'], 'quote': row['quote']}, **cls._move(
                row, ends.get((row['block'], row['quote'])))))
        ends = {(row['factor'], tuple(row.get('tenor', ()))): row['level']
                for row in closed['greeks']}
        for row in opened['greeks']:
            if row['factor'] not in opened['quoted']:
                named = {'factor': row['factor'], 'tenor': row.get('tenor', [])}
                rows.append(dict(named, **cls._move(row, ends.get((row['factor'],
                                                                   tuple(named['tenor']))))))
        # a factor that did not move explains nothing, and one whose move is unknown is named
        rows = [row for row in rows if row['delta'] and row['move'] != 0.0]
        for row in rows:
            if row['pnl'] is None:
                named = (row.get('block') or row['factor'], row.get('quote') or ' x '.join(
                    '{:g}'.format(t) for t in row['tenor']))
                unknown.append({'instrument': None, 'what': (
                    "the start's positions are sensitive to {}, and the end's close holds no level "
                    'at that point - its points moved between the two closes, or the end reads it '
                    'nowhere - so what its move made is left in the residual').format(
                        ' at '.join(part for part in named if part))})
        return sorted(rows, key=lambda row: (-abs(row['pnl'] or 0.0), json.dumps(row))), unknown

    @staticmethod
    def _move(row, end):
        """One factor's sensitivity at the start, its level at each end and what the move made."""
        move = None if end is None or row['level'] is None else end - row['level']
        return {'delta': row['value'], 'start': row['level'], 'end': end, 'move': move,
                'pnl': None if move is None else row['value'] * move}

    @staticmethod
    def _where(fill):
        """The position a fill moved: its instrument, under its agreement - its netting set where it
        names none - in its portfolio, else its book."""
        return (fill['instrument'], fill.get('agreement') or fill['netting_set'],
                fill.get('portfolio') or fill['book'] or '')

    @staticmethod
    def _filed(lsn, flows):
        """`(lsn, day)` of the business day a filing at `lsn` counts in: the first marks at or after
        it, else the window's end."""
        return next(((at, day) for at, day in flows['cut'] if at >= lsn), flows['cut'][-1])

    @staticmethod
    def _falls(day, flows):
        """The position of the marks of the business day `day` falls in: the first marked on or
        after it, else the window's end."""
        return min(((at_day, at) for at, at_day in flows['cut'] if at_day >= day),
                   default=(None, flows['cut'][-1][0]))[1]

    @staticmethod
    def _realised(key, closed, ending, costs, cash, unknown):
        """What a position realised in the window, at average cost: what its reductions realised,
        what it was paid and charged, and the open basis its last day released - or, past its last
        day, the money it moved alone, the basis having been released on that day. UNKNOWN, named,
        where a reduction closed at no price or against a lot booked with none, or the basis
        released was one.
        """
        premiums, payments, fees = cash
        if closed:
            return _sum(premiums, payments, fees)
        before, after = (rows.get(key, {}) for rows in costs)
        if after.get('unpriced_reductions', 0) != before.get('unpriced_reductions', 0):
            unknown.append({'instrument': key[0], 'what': 'a reduction closed at no price, or '
                            'against a lot booked with none, so what it realised is not known'})
            return None
        released = after.get('basis', 0.0) if ending else 0.0
        if released is None:
            unknown.append({'instrument': key[0], 'what': 'what it held at its last day was booked '
                            'with no price, so the basis released there is not known'})
        return _sum(after.get('realised', 0.0) - before.get('realised', 0.0), payments, fees,
                    _less(0.0, released))

    @classmethod
    def _paid(cls, key, marks, side, flows):
        """`(per unit, why)` - what one unit the position `key` holds paid on the day `marks` value
        it, which the unit mark still carries, in the reporting currency at the close the marks
        stood on: every payment the diary determines falling due that day, and every one it does
        not that a settlement shared to the position (`_carrying`) filed by the marks moved, per
        unit held when it fell due. None, with why, where that is not known."""
        if (key, side) not in flows['paid']:
            total, why, day = 0.0, None, marks['day']
            for row in flows['diary'].get(key[0], []):
                if row['determined']:
                    moved = [(row['amount'], row['currency'])] if row['due_date'] == day else []
                elif row['due_date'] < day:
                    moved = []
                else:
                    moved = []
                    for movement in flows['standing'][side].get((row['kind'], row['key']), []):
                        among = cls._carrying(row['key'], movement, flows)
                        held = cls._holdings(row, movement, flows)
                        if key not in among or not any(held.get(other) for other in among):
                            # another agreement's, or held by nobody here when it fell due: named
                            # in the window filed
                            continue
                        net = sum(held.get(other, 0.0) for other in among)
                        if not net:
                            why = 'settlement {} moved a payment of positions netting to ' \
                                  'nothing, so what one unit was paid is not known'.format(
                                      movement['reference'])
                            break
                        moved.append((cls.per_unit(movement['amount'], net), movement['asset']))
                for amount, currency in moved:
                    if currency not in marks['rates']:
                        why = 'the close the {} marks stood on carries no spot for {}'.format(
                            day, currency)
                        continue
                    total += amount * marks['rates'][currency]
                if why is not None:
                    break
            flows['paid'][(key, side)] = (None, why) if why else (total, None)
        return flows['paid'][(key, side)]

    @staticmethod
    def _worth(unit, paid):
        """A unit at a close less what it paid that day, or None where either is not known."""
        return None if unit is None or paid is None else unit - paid

    @classmethod
    def _holdings(cls, row, movement, flows):
        """What each position held at the end of the day the payment `row` fell due, as the record
        stood when `movement` settled it: of the day it was filed where it was filed before it fell
        due."""
        _, day = cls._filed(movement['lsn'], flows)
        return flows['days'](min(row['due_date'], day))['through']

    @classmethod
    def _payments(cls, key, flows, unknown):
        """What this position was paid in the window: the diary's amount times what it held at the
        end of the day it fell due, for every payment the diary determines falling due in the
        window; and its share - by what each position held then - of what every settlement FILED in
        the window moved against a row the diary leaves undetermined. Each at the close standing on
        its own day as the record stood at the end of the business day it counts in.

        An undetermined payment is the book's until something settles it for this position (a
        movement naming another agreement settling nothing here): it leaves the book's value the
        day after it falls due, or on the position's last day where it is due then or after, and a
        window it leaves before anything settled it is UNKNOWN, named. A settlement over positions
        netting to nothing cannot be shared and is named too."""
        total, last = 0.0, flows['last_days'].get(key[0])
        for row in flows['diary'].get(key[0], []):
            due = row['due_date']
            if row['determined']:
                if flows['start'] < due <= flows['end']:
                    mine = flows['days'](due)['through'].get(key, 0.0)
                    if mine:
                        total = _sum(total, cls._converted(
                            mine * row['amount'], row['currency'], due, cls._falls(due, flows),
                            flows, key[0], unknown))
                continue
            leaves = (flows['start'] <= due < flows['end'] if last is None or due < last
                      else flows['start'] < due <= flows['end'])
            if (leaves and not cls._settles(key, row, flows)
                    and flows['days'](due)['through'].get(key, 0.0)):
                unknown.append({'instrument': key[0], 'what': 'the {} payment due {} is not '
                                'determined and nothing settled it'.format(row['leg'], due)})
                return None
            for movement in flows['settled'].get((row['kind'], row['key']), []):
                among = cls._carrying(row['key'], movement, flows)
                held = cls._holdings(row, movement, flows)
                mine, net = held.get(key, 0.0), sum(held.get(other, 0.0) for other in among)
                if not mine or key not in among:
                    continue
                if not net:
                    unknown.append({'instrument': key[0], 'what': 'settlement {} moved a payment '
                                    'of positions netting to nothing, so whose it is is not '
                                    'known'.format(movement['reference'])})
                    return None
                total = _sum(total, cls._converted(
                    movement['amount'] * mine / net, movement['asset'],
                    movement['effective_time'][:10], cls._filed(movement['lsn'], flows)[0], flows,
                    key[0], unknown))
        return total

    @staticmethod
    def per_unit(amount, net):
        """What one unit carries of `amount`, among positions holding `net` units in all - each
        sharing it by what it holds - or None where they net to nothing."""
        return amount / net if net else None

    @staticmethod
    def _booked(positions, movement):
        """The positions a movement is shared across: those under the book it was filed for, every
        one where it names none, and under the agreement it names where it names one."""
        book, agreement = movement.get('book'), movement['agreement']
        return [key for key in positions if (not book or under(key[2], book))
                and agreement in (None, key[1])]

    @classmethod
    def _owing(cls, key, row, movement, flows):
        """`{owner: units}` - who owes the row `key` a settlement `movement` is filed against, by
        how many of what it states: a fill's consideration (`premiums`) its fill, once, as stated
        whole; a payment the diary announces per unit the positions sharing it (`_carrying`) by
        what each held at the end of its due day (`_holdings`). Empty where nobody held it."""
        if row['kind'] == PREMIUM:
            return {key: 1.0}
        held = cls._holdings(row, movement, flows)
        return {other: held[other] for other in cls._carrying(key, movement, flows)
                if held.get(other)}

    @staticmethod
    def _breaks(key, instrument, row, movement, owing, flows):
        """The breaks of the row `row` determines under `key` - a payment or a fill's
        consideration, every kind that settles (`SETTLES`) - as the record stands at the end: the
        money standing against it under the agreement `movement` names, read as one settlement
        (`verbs.paid`), where it is not what its owers owed (`_owing`) in its currency, and each
        movement in another currency."""
        due = row['amount'] * sum(owing.values())
        moved = [other for other in flows['standing']['end'][(row['kind'], key)]
                 if other['agreement'] in (None, movement['agreement'])]
        entry = {'key': key, 'instrument': instrument, 'determined': due,
                 'currency': row['currency']}
        found = [dict(entry, settled=other['amount'], asset=other['asset'], difference=None,
                      reference=other['reference'], value_date=other['effective_time'][:10])
                 for other in moved if other['asset'] != row['currency']]
        own = [other for other in moved if other['asset'] == row['currency']]
        reading = package().verbs.paid(due, row['currency'], own)
        if reading is not None and reading[1]:
            found.append(dict(entry, settled=reading[0], asset=row['currency'],
                              difference=-reading[1], reference=', '.join(
                                  other['reference'] for other in own),
                              value_date=max(other['effective_time'][:10] for other in own)))
        return found

    @classmethod
    def _settles(cls, key, row, flows):
        """Whether the undetermined payment `row` is settled for the position `key` as the record
        stands at the end: its row settled, and by a movement shared to the position where any
        moved money - one naming another agreement settles nothing here."""
        moved = flows['standing']['end'].get((row['kind'], row['key']), [])
        return row['state'] == SETTLED and (not moved or any(
            key in cls._carrying(row['key'], movement, flows) for movement in moved))

    @classmethod
    def _carrying(cls, key, movement, flows):
        """The positions a movement against the row `key` is shared across: those of every
        instrument whose diary carries the row - a restruck structure and the one it replaced carry
        an unchanged leg alike - under the book it was filed for."""
        return cls._booked([position for instrument, _ in flows['carried'].get(key, ())
                            for position in flows['held'].get(instrument, [])], movement)

    @classmethod
    def _owners(cls, movement, flows):
        """`{position: weight}` - the positions a fee falls to, among those under the book it was
        filed for: those that traded what it was filed on, on its own day - its value date, or the
        day it was filed where it is dated after that - else those holding it through that day, else
        those that traded it on the record up to its filing, else those holding it when it was filed
        - terms an amendment struck being traded by no fill. Empty where none did."""
        found = (movement['reference'], movement['lsn'])
        if found not in flows['owners']:
            among = cls._booked(flows['held'].get(movement['subject'], []), movement)
            filed_on, weights = cls._filed(movement['lsn'], flows)[1], {}
            if among:
                record = flows['days'](min(movement['effective_time'][:10], filed_on))
                weights = {other: record['dealt'].get(other, 0.0) for other in among}
                if not any(weights.values()):
                    weights = {other: abs(record['through'].get(other, 0.0)) for other in among}
                if not any(weights.values()):
                    weights = {}
                    for fill in flows['fills_between'](0, movement['lsn']):
                        if cls._where(fill) in among:
                            weights[cls._where(fill)] = weights.get(cls._where(fill), 0.0) + abs(
                                float(fill['quantity']))
                if not any(weights.values()):
                    weights = {other: abs(flows['days'](filed_on)['through'].get(other, 0.0))
                               for other in among}
            flows['owners'][found] = {other: weight for other, weight in weights.items() if weight}
        return flows['owners'][found]

    @classmethod
    def _fees(cls, key, flows, unknown):
        """This position's share of the fees FILED on its instrument in the window (`_owners`), at
        the close standing on each fee's value date as the record stood at the end of the business
        day it was filed in. Whose a fee is depends on its own day and its filing, never on the
        window it lands in."""
        total = 0.0
        for movement in flows['settled'].get(('fee', key[0]), []):
            weights = cls._owners(movement, flows)
            if weights.get(key):
                total = _sum(total, cls._converted(
                    weights[key] / sum(weights.values()) * movement['amount'], movement['asset'],
                    movement['effective_time'][:10], cls._filed(movement['lsn'], flows)[0], flows,
                    key[0], unknown))
        return total

    @staticmethod
    def _converted(amount, currency, day, lsn, flows, instrument, unknown):
        """`amount` of `currency` in the reporting currency at the close standing on `day` as filed
        by `lsn`, or UNKNOWN - named - where no close stands on it or it carries no spot for the
        currency.
        """
        rates = flows['rates'](day, lsn)
        if rates is not None and currency in rates:
            return amount * rates[currency]
        unknown.append({'instrument': instrument, 'what': (
            'no official close on or before {} to report what moved in {}'.format(day, currency)
            if rates is None else 'the close standing on {} carries no spot for {}'.format(
                day, currency))})
        return None


#: What a call answers beside the engine's worked figures (`CSA.WORKED`): what stands short once it
#: moves, why nothing moves where something does (`uncalled`), in a word what moves (`moves`) and
#: how the terms reach what they require (`requires`).
SHORT = ('shortfall', 'uncalled', 'moves', 'requires')

#: In a word what collateral moving does: the bank calls it in, is returned what it posted,
#: returns what it holds, or posts its own.
CALLS, RETURNED, RETURNS, POSTS = 'calls', 'is returned', 'returns', 'posts'


def moves(amount, required):
    """What moving `amount` of collateral, received positive, does where the terms require
    `required`, in a word: a move toward the side the terms ask nothing of gives back what is
    held."""
    if not amount:
        return None
    if amount > 0:
        return RETURNED if required <= 0 else CALLS
    return RETURNS if required >= 0 else POSTS


def requires(netting_set, currency):
    """How the terms of `netting_set` reach the support they require from the exposure, in words
    and in `currency`: each threshold and the independent amount they state, or none."""
    money, support = package().verbs.money, netting_set.field['Credit_Support_Amounts']
    threshold = 'a threshold of {} on collateral the bank {}'
    beyond = [threshold.format(money(abs(level), currency), side)
              for level, side in ((support['Received_Threshold'].value(), 'holds'),
                                  (support['Posted_Threshold'].value(), 'posts')) if level]
    independent = support['Independent_Amount'].value()
    if not beyond and not independent:
        return 'the exposure itself: the terms state no threshold and no independent amount'
    return 'the exposure{}{}'.format(beyond and ' beyond ' + ' and '.join(beyond) or '', (
        ', plus an independent amount of {}'.format(money(independent, currency))
        if independent else ''))


def uncalled(worked, short, currency):
    """Why nothing moves where the `worked` call (`NettingCollateralSet.call`) leaves `short` of
    `currency` standing: what the terms ask and what is held, who is short by how much or holds
    how much more, and the minimum transfer of the side it falls on, which it is below."""
    money, word = package().verbs.money, moves(short, worked['required'])

    def stated(amount, held, posted):
        return '{} {}'.format(held if amount >= 0 else posted,
                              money(abs(amount), currency) if amount else 'nothing')

    # a difference a return would move is what one side holds beyond what the terms ask
    gap = ('{} holds {} more' if word in (RETURNS, RETURNED) else '{} is {} short').format(
        'the client' if word in (CALLS, RETURNED) else 'the bank', money(abs(short), currency))
    return ('the terms ask the bank to {} and it {}, so {}: below the {} minimum transfer for '
            'collateral the bank {}, the bank {} nothing'.format(
                stated(worked['required'], 'hold', 'post'),
                stated(worked['balance'], 'holds', 'has posted'), gap,
                money(worked['minimum_transfer'], currency),
                'receives' if short > 0 else 'posts', word))


class CollateralCall(Answer):
    """One agreement's collateral call on a marked close (`Collateral.calls`), every amount in the
    agreement's currency and the worked figures null over anything unknown."""
    fields = [
        F('agreement', 'Text', description='The agreement called on'),
        F('entity', 'Text',
          description="The legal entity the agreement is with, by its identifier"),
        F('currency', 'Text',
          description="The agreement's currency, which every amount of the call is in"),
        F('exposure', 'Float',
          description='The value of the positions under the agreement at the close, the payments '
                      "of the close's day added back where the set holds them, positive in the "
                      "bank's favour"),
        F('fx', 'Container',
          description="Units of the agreement's currency per unit of each currency, at the "
                      "close's spots"),
        F('held', 'Container',
          description='The collateral balance of each asset at face, positive where the bank '
                      'holds it and negative where it has posted it, by value date on or before '
                      'the day'),
        F('margin', 'Container',
          description='The margin balance of each asset at face, signed as held, which the call '
                      'does not read'),
        F('required', 'Float',
          description='The support the terms ask for at this exposure - the independent amount '
                      'and the exposure beyond each threshold - positive where the bank should '
                      'hold collateral and negative where it should post it'),
        F('balance', 'Float',
          description="What the collateral held is worth to the terms, posted assets after their "
                      'haircut'),
        F('call', 'Float',
          description='The change in that worth the terms ask for now, to the smallest unit the '
                      'currency moves in, positive where the bank calls collateral in and '
                      'negative where it must post, nought where nothing moves'),
        F('direction', 'Text', values=['call', 'post'],
          description='call where the bank calls collateral in, post where it must post, blank '
                      'where nothing moves or the call is not known'),
        F('minimum_transfer', 'Float',
          description='The minimum transfer the terms state for the side the call falls on, as '
                      'they state it'),
        F('shortfall', 'Float',
          description='What the terms ask beyond what the collateral held is worth once the call '
                      'moves, to the smallest unit the currency moves in, positive where the '
                      'client owes it and negative where the bank does, nought where nothing '
                      'stands short'),
        F('uncalled', 'Text',
          description='Where a shortfall stands and nothing moves, why, in words: what the terms '
                      'ask, what is held, who is short or holds more by how much, and the minimum '
                      'transfer of the side it falls on that it is below; blank otherwise'),
        F('moves', 'Text', values=[CALLS, RETURNED, RETURNS, POSTS],
          description='What the call does in a word: the bank calls collateral in, is returned '
                      'what it posted, returns what it holds or posts its own, blank where nothing '
                      'moves or the call is not known'),
        F('requires', 'Text',
          description='How the terms reach what they require from the exposure, in words: each '
                      'threshold and the independent amount they state, or that they state none'),
        F('unknown', 'Table', parts=Unknown,
          description='What the call cannot know - a mark, a spot, the currency - beside which '
                      'the worked figures read blank')]


class Collateral:
    """The collateral calls on a marked close - what each agreement's CSA asks of the exposure under
    it, less what is held under it.

    THE EXPOSURE IS THE ONE THE NETTING SET'S OWN RECURSION READS, off the P&L's numbers: the value
    `PnL.pnl` gives each position under the agreement at the close - its quantity times its unit
    mark less what the unit paid that day, a position held through its last day as the set holds it
    until its cash moves - with that day's payment added back where the set holds it (the engine's
    `Exclude_Paid_Today` off, its default), crossed into the agreement currency at the close's own
    spots; a mark nobody has is named rather than read as zero. THE ARITHMETIC IS THE ENGINE'S: the
    netting set the agreement's terms construct (`agreement`) answers the call, its own recursion
    at one date (`NettingCollateralSet.call`).

    Over the P&L of the close alone, the agreements declared, the `cash` rows and the market the
    close was marked on.
    """

    @staticmethod
    def agreement(terms, market):
        """The netting set an agreement's `terms` declare, constructed as the engine constructs any
        deal: decoded, under the `Valuation Configuration` of `market` (`market_of`)."""
        return instruments.construct_instrument(decoded(terms), market['Valuation Configuration'])

    @staticmethod
    def paid_today(netting_set):
        """Whether the constructed `netting_set` (`agreement`) holds the day's payments in the
        exposure its recursion reads: its own `Exclude_Paid_Today` off."""
        return not netting_set.options['Exclude_Paid_Today']

    @staticmethod
    def exposure(agreement, valued, rates, currency, today):
        """What the positions under `agreement` are worth at a close in `currency`: the value the
        P&L gives each there (`valued`, `PnL.pnl`'s answer over that close alone) and, where the set
        holds the day's payments (`today`), what each paid that day, crossed at the close's `rates`
        (`PnL.rates`) - None where one of them is not known or the close carries no spot for it."""
        rows = [row for row in valued['rows'] if row['agreement'] == agreement]
        values = [row['value_end'] for row in rows] + [
            _times(row['quantity_end'], row['paid_end']) for row in rows if today]
        return (None if None in values or currency not in rates
                else sum(values, 0.0) / rates[currency])

    @staticmethod
    def collateralised(agreements):
        """The declared `agreements` whose terms collateralise - the ones a close has calls on."""
        return [row for row in agreements if package().projections.CSA.collateralised(row['terms'])]

    @staticmethod
    def seen(agreements, positions, sight, verb=None):
        """The `agreements` a seat whose `sight` this is reads: those a position standing among
        `positions` sits under at a node it holds `verb` at - any verb where none is named - and
        every one where nothing narrows the seat, one nothing is held under included
        (`spine.visible`)."""
        held = {row['agreement'] for row in visible(positions, sight, verb=verb) if row['quantity']}
        everywhere = reaches(sight, verb=verb)
        return [row for row in agreements if everywhere or row['agreement'] in held]

    @classmethod
    def calls(cls, close, valued, agreements, movements, until, market=None):
        """`[{agreement, entity, currency, exposure, fx, held, margin, required, balance, call,
        direction, minimum_transfer, shortfall, uncalled, unknown}]` - the call of each of the
        `collateralised`
        agreements on the marks `close` (`{day, rates, document, files}`), in the agreement's
        currency:
        `valued` is the P&L over that close alone, `movements` the `cash` rows and `until` the value
        date a balance is held as of - every movement filed, whatever its value date, where None.
        `market` is the close's, loaded off its job, each file read as its marks run read it
        (`reading`), where the caller has not.

        `held` and `margin` are the two balances under it per asset, and the call reads the first
        alone, `call` the engine's transfer struck in the agreement currency's minor units
        (`verbs.struck`), `shortfall` what the terms ask beyond the balance once it moves, struck
        the same way, and `uncalled` why nothing moves where something stands short; `fx` is the
        close's spots in the agreement's currency, so with the exposure a call replays off the
        record. What nobody can know - a mark, a spot the close carries none of, an agreement
        currency the terms state none of - is named under `unknown`, and the call is null over it.
        """
        record, rates, answer = package().projections.CSA, close['rates'], []
        market = market_of(close['document']) if market is None else market
        balances = record.held(movements, until)
        for declared in agreements:
            netting_set = cls.agreement(declared['terms'], market)
            agreement, currency = declared['agreement'], declared['terms'].get('Agreement_Currency')
            held = balances.get(agreement, record.NOTHING)
            fx = {} if currency not in rates else {
                other: rate / rates[currency] for other, rate in rates.items()}
            mine = {row['instrument'] for row in valued['rows'] if row['agreement'] == agreement}
            # an asset held at nothing needs no spot to be worth nothing, nor a currency never named
            uncrossed = {currency} - set(fx) - {None, ''} | {
                asset for asset, amount in held['collateral'].items() if amount and asset not in fx}
            unknown = [entry for entry in valued['unknown'] if entry['instrument'] in mine] + [
                {'instrument': None, 'what': 'the close carries no spot for {}'.format(other)}
                for other in sorted(uncrossed)] + ([
                {'instrument': None, 'what': 'the terms of {} state no Agreement_Currency'.format(
                    agreement)}] if currency in (None, '') else [])
            value = cls.exposure(agreement, valued, rates, currency, cls.paid_today(netting_set))
            worked = dict.fromkeys(record.WORKED + SHORT) if unknown else netting_set.call(
                value, held['collateral'], fx)
            if not unknown:
                # the engine's transfer, struck in the minor units it moves in: one that strikes
                # to nothing moves nothing, either way
                call = package().verbs.struck(worked['call'], currency)
                short = package().verbs.struck(worked['required'] - worked['balance'] - call,
                                               currency)
                worked = dict(worked, call=call, direction=worked['direction'] if call else None,
                              shortfall=short, uncalled=None if call or not short
                              else uncalled(worked, short, currency),
                              moves=moves(call, worked['required']),
                              requires=requires(netting_set, currency))
            answer.append(dict(
                worked, agreement=agreement, entity=declared['entity'], currency=currency,
                exposure=value, fx=fx, held=held['collateral'], margin=held['margin'],
                unknown=unknown))
        return answer
