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

"""The follower - a read-only copy of a hub's home, pulled frame by frame and verified here.

A replica is `log/` and `blobs/`, written only through `SpineLog.accept`, which takes what the hub
already chained and changes no byte of it. Nothing here submits: writes are never peer to peer, in
any phase, so there is no path from this module back to the hub.

Two seams and no third. `Hub` is the hub as this package reaches it - two reads and a stream over
`urllib.request`, because the import budget is stdlib plus `cryptography` and a follower is not
where to spend it. `follow` takes an ITERABLE of beats, so the doorbell's stream, a metronome and a
list a gate wrote are one loop over one `catch_up`: A BEAT IS A NOTIFICATION AND NEVER A DELIVERY,
read for nothing but "ask again" at the position this replica stands at, so a beat dropped is
covered by the next, one repeated is an empty pull, and one behind the head is a pull that answers
nothing. Catching up after an hour asleep is that same loop with a bigger page.

What a follower CHECKS is the range it just landed, `verify_chain`'s posture: the chain behind it
was re-derived when it landed, so re-deriving the history on every beat would be O(the record) per
event. The whole chain is checked on the first catch-up of a session and on demand.

The authenticity boundary is honest and is the page's to state: a checkpoint signs the head BEFORE
it, so a replica proves authenticity up to its last pulled checkpoint and the frames past it are
chained but unsigned.
"""
import base64
import hashlib
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request

from .canon import canonical_bytes
from .errors import (
    CapabilityDenied, CollisionRefusal, CustodyRefusal, HeadBehind, HubUnreachable,
    SealedBodyUnreadable, SpineRefusal)
from .log import semantic_tuple
from .seal import FIRM
from .verify import verify_chain, verify_home
from .vocabulary import BLOB_FIELDS, cited_blobs

LOG = logging.getLogger(__name__)

#: Frames per pull. A page rather than the whole gap, so a follower an hour behind holds one page
#: in memory at a time and lands each one before it asks for the next.
PAGE = 500
#: Seconds between beats where no doorbell answers - the fallback cadence, and the first pull of a
#: follower that has just started.
INTERVAL = 2.0
#: Seconds a read of the hub waits. The doorbell's own idle stream is held open by its heartbeat,
#: so this bounds a hub that went away rather than one that has nothing to say.
TIMEOUT = 30.0

#: Where the beats come from, and the prefix a server-sent event carries its payload under.
DOORBELL = '/spine/doorbell'
DATA = b'data:'


class Hub:
    """The hub as a replica reaches it: two reads and a stream, over `urllib.request`.

    `actor` is the seat the blob read is served under, which a chain-only follower never needs -
    the chain is re-derived over ciphertext and a frames read opens no body. `token` is the ID
    token every read carries where the hub checks who is asking.
    """

    def __init__(self, url, actor=None, timeout=TIMEOUT, token=None):
        self.url = url.rstrip('/')
        self.actor = actor
        self.timeout = timeout
        self.token = token

    def __repr__(self):
        return 'Hub({!r})'.format(self.url)

    def frames(self, since, limit):
        """`{head, frames}` - the hub's frames after `since`, at most `limit` of them."""
        return json.loads(self._read('/spine/frames?since={:d}&limit={:d}'.format(since, limit)))

    def blob(self, digest):
        """The bytes the hub holds at `digest`, asked for under this follower's seat."""
        return self._read('/spine/blobs/{}{}'.format(digest, '?actor={}'.format(
            urllib.parse.quote(self.actor)) if self.actor else ''))

    def beats(self):
        """One beat per line the doorbell sends, until the stream drops: the position where a line
        carries one, and None where it is a comment.

        A COMMENT IS A BEAT TOO, and so is the one that opens the stream. What a beat carries is
        read for nothing - the pull asks from the position this replica stands at - so a heartbeat
        costs one empty pull, and the opening tells a follower it is listening before anything has
        happened to hear about. A hub serving no doorbell ends this at once, which is the fallback
        rather than a failure.
        """
        with self._open(DOORBELL) as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line[len(DATA):]) if line.startswith(DATA) else None

    def append(self, event_type, body, actor, book=None, effective_time=None, blob_refs=(),
               blobs=None, expected_head=None):
        """Submit one append to the hub's `POST /spine/append` and return `{envelope, frame}`.

        Raises `HeadBehind` on 409 (hub head moved past `expected_head`), `CapabilityDenied` on
        403, `SpineRefusal` on 422, and `HubUnreachable` if the hub cannot be reached.
        """
        payload = {
            'event_type': event_type,
            'body': body,
            'actor': actor,
            'book': book,
            'effective_time': effective_time,
            'blob_refs': list(blob_refs) if not isinstance(blob_refs, str) else blob_refs,
            'blobs': {digest: base64.b64encode(bytes(data)).decode('ascii')
                      for digest, data in (blobs or {}).items()},
            'expected_head': expected_head,
        }
        headers = {'Content-Type': 'application/json'}
        if self.token:
            headers['Authorization'] = 'Bearer ' + self.token
        request = urllib.request.Request(
            self.url + '/spine/append',
            data=json.dumps(payload).encode('utf-8'),
            headers=headers,
            method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as answer:
                return json.loads(answer.read().decode('utf-8'))
        except urllib.error.HTTPError as refused:
            raw = refused.read().decode('utf-8', errors='replace')
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = {'detail': raw}
            detail = parsed.get('detail', raw)
            if refused.code == 409:
                raise HeadBehind(parsed.get('head'), parsed.get('expected'), detail)
            if refused.code == 403:
                raise CapabilityDenied(detail)
            if refused.code == 422:
                raise SpineRefusal(detail)
            raise HubUnreachable(
                '{}/spine/append answered HTTP {} ({}): check the hub is up and reachable'.format(
                    self.url, refused.code, detail))
        except (IOError, OSError, ValueError) as unreachable:
            raise HubUnreachable(
                '{}/spine/append did not answer ({}): check the hub is up and reachable'.format(
                    self.url, unreachable))

    def _read(self, path):
        with self._open(path) as answer:
            return answer.read()

    def _open(self, path):
        """The hub's answer at `path`, or `HubUnreachable` naming what happened to the request."""
        try:
            return urllib.request.urlopen(urllib.request.Request(self.url + path, headers={
                'Authorization': 'Bearer ' + self.token} if self.token else {}),
                timeout=self.timeout)
        except (IOError, OSError, ValueError) as unreachable:
            raise HubUnreachable(
                '{}{} did not answer ({}): a replica pulls what the hub serves and writes nothing '
                'back, so there is nothing here to replay by hand - check the hub is up and that '
                'this seat may read it. What this home already holds verifies without it'.format(
                    self.url, path, unreachable))


def catch_up(log, hub, blobs=False, page=PAGE, bounded=False, whole=False):
    """Pull frames until this replica stands where the hub does, and answer what it took.

    ONE LOOP, whatever woke it - a beat, a metronome, or an operator running the verb once - so an
    hour asleep costs more pages and no second path. `bounded` stops at the head THE FIRST PULL
    REPORTED, which is what a one-shot sync means: a desk in session is a hub that keeps writing,
    and a loop that waits to observe an empty page against one never returns. A follower on a beat
    takes the unbounded loop, because its next bound is its next beat.

    `blobs` pulls the bytes cited by every frame THIS REPLICA HOLDS whose store lacks them, not
    merely by the frames this pull brought: a replica becomes entitled after the fact, and what it
    then owes is the whole chain's citations. The walk opens a body only for the types that cite
    bytes at all, and a store that already holds one answers without asking the hub.

    THE REPLICA VERIFIES WHAT IT LANDED, off the platter and over ciphertext it may not be able to
    read, because a copy that took bytes off a network and did not check them is a copy of nothing.
    It verifies the RANGE and not the history: what is behind was re-derived when it landed, and a
    from-genesis pass on every beat is O(the record) per EVENT, which is the cost 6a just took out
    of the reader. `whole` asks for the from-genesis pass - what a first catch-up and `DV_Spine
    verify` do.
    """
    stood, taken, ceiling = log.head()[0], 0, None
    while True:
        answer = hub.frames(log.head()[0], page)
        ceiling = answer['head'] if ceiling is None else ceiling
        if not answer['frames']:
            break
        for frame in answer['frames']:
            log.accept(frame)
        taken += len(answer['frames'])
        if bounded and log.head()[0] >= ceiling:
            break
    addresses = _cited(log, hub) if blobs else []
    head_lsn, head_hash = log.head()
    checked = None if not taken else (verify_home(log.home, entitled=False) if whole
                                      else verify_chain(log.home, stood))
    LOG.info('%s: %d frame(s) and %d blob(s) pulled from %s, standing at LSN %d (%s), %s',
             log.home, taken, len(addresses), hub, head_lsn, head_hash,
             'chain verified' if whole and checked else
             'LSN {} to {} verified'.format(stood + 1, head_lsn) if checked else 'unmoved')
    return {'frames': taken, 'blobs': addresses, 'head_lsn': head_lsn, 'head_hash': head_hash,
            'verified': checked['head_hash'] if checked else None}


def follow(log, hub, beats, blobs=False, page=PAGE, whole=False):
    """Catch up once per beat of `beats`, answering every catch-up in turn.

    THE FIRST CATCH-UP VERIFIES THE WHOLE CHAIN and every later one the range it landed: a follower
    checks what arrives once, and what it has already checked it does not check again. `whole`
    keeps the from-genesis pass on every beat, for an operator who wants it.

    A hub that stops answering is logged and beaten at again rather than raised: there is no
    failover here, so a follower's whole recovery is asking once more.
    """
    first = True
    for _ in beats:
        try:
            yield catch_up(log, hub, blobs=blobs, page=page, whole=whole or first)
            first = False
        except HubUnreachable as dropped:
            LOG.info('%s: %s', log.home, dropped)


def beating(hub, interval=INTERVAL):
    """Beats from `hub`'s doorbell where it has one, and from a metronome where it does not.

    The stream is an OPTIMISATION and never a dependency: it removes latency, never a step. A hub
    serving no doorbell, a proxy closing an idle stream and a connection that resets all fall back
    to `interval` and are asked again, and the beat that opens each round is what makes a follower
    that has just started catch up before it waits for anything.
    """
    while True:
        yield time.monotonic()
        try:
            for beat in hub.beats():
                yield beat
        except (HubUnreachable, IOError, OSError) as dropped:
            LOG.info('%s: the doorbell dropped (%s) - beating every %.1fs until it answers again',
                     hub, dropped, interval)
        time.sleep(interval)


def _cited(log, hub):
    """Pull every blob this replica's chain cites that its store lacks, and answer what was taken.

    A citation lives in the SEALED BODY, so pulling blobs is the entitled posture by construction:
    a replica holding no class key cannot know what to ask for and is told so rather than quietly
    pulling nothing. Which frames to open is an ENVELOPE question - only some types cite bytes at
    all - so the walk costs a body per citing frame and a parse per other. What arrives is checked
    against the address it was asked for, a blob being self-verifying by hash however it travelled.
    """
    taken = []
    for frame in log.frames():
        if frame['event_type'] not in BLOB_FIELDS:
            continue
        try:
            body = log.open_body(frame)
        except SealedBodyUnreadable as sealed:
            raise CustodyRefusal(
                'this replica cannot open LSN {} ({}), so it cannot know which blobs that frame '
                'cites: a citation lives in the sealed body. Materialize the class key here '
                '(`custody.materialize`) and follow again, or follow chain-only - the chain '
                'verifies over ciphertext and wants no blob at all'.format(frame['lsn'], sealed))
        for _, digest in cited_blobs(frame['event_type'], body):
            if log.store.has(digest):
                continue
            landed = log.store.put(hub.blob(digest))
            if landed != digest:
                raise CollisionRefusal(
                    '{} served bytes for the blob {} that hash to {}, so they are filed under the '
                    'address they answer for and the citation is still unresolved: a blob is '
                    'self-verifying by hash, so pull it from any replica that really holds '
                    'it'.format(hub, digest, landed))
            taken.append(digest)
    return taken


class FollowingLog:
    """Write-forwarding facade over a local replica `SpineLog` and its `Hub`.

    Reads stay local; `append` sends the fact, any locally stored blobs it cites, and this
    replica's head to the hub (`POST /spine/append`) and lands the hub's sealed frame via
    `SpineLog.accept`. `held` compares canonical semantic bytes against opened local frames so a
    following replica never needs `blind.key`.
    """

    def __init__(self, log, hub):
        self._log = log
        self._hub = hub

    def __getattr__(self, name):
        return getattr(self._log, name)

    def catch_up(self, whole=False):
        """Pull pending frames (and blobs where this replica holds the class key) from the hub."""
        return catch_up(self._log, self._hub, blobs=(self._log.keys.keys / FIRM).is_file(),
                        whole=whole)

    def held(self, event_type, body, actor, book=None, effective_time=None):
        """The LSN already holding this exact fact in the local replica, or None, without reading
        `blind.key` (which stays on the hub)."""
        self._log._checked(event_type, body, actor, book, effective_time)
        wanted = canonical_bytes(semantic_tuple(event_type, body, actor, book, effective_time))
        for frame in self._log.frames():
            if (frame['event_type'], frame['actor'], frame['book'], frame['effective_time']) != (
                    event_type, actor, book, effective_time):
                continue
            try:
                payload = self._log.open_body(frame)
            except SealedBodyUnreadable:
                continue
            if canonical_bytes(semantic_tuple(
                    frame['event_type'], payload, frame['actor'], frame['book'],
                    frame['effective_time'])) == wanted:
                return frame['lsn']
        return None

    def append(self, event_type, body, actor, book=None, effective_time=None, blob_refs=(),
               pending=()):
        """Forward an append to the hub at this replica's head and land the returned frame."""
        blobs = {hashlib.sha256(data).hexdigest(): bytes(data) for data in pending}
        refs = [] if isinstance(blob_refs, str) else list(blob_refs)
        for ref in refs + [digest for _, digest in cited_blobs(event_type, body)]:
            if ref not in blobs and self._log.store.has(ref):
                blobs[ref] = self._log.store.get(ref)
        answered = self._hub.append(
            event_type, body, actor, book=book, effective_time=effective_time,
            blob_refs=blob_refs, blobs=blobs, expected_head=self._log.head()[0])
        for data in pending:
            self._log.store.put(bytes(data))
        envelope = answered['envelope']
        for frame in answered.get('frames') or [answered['frame']]:
            if frame['lsn'] == self._log.head()[0] + 1:
                self._log.accept(frame)
        return envelope


def scratch(source_home, dest_home, until=None, actor=None):
    """Seed a private, writable local scratch home at `dest_home` from a prefix (`1..cutoff`) of
    `source_home`, with `source_home`'s blobs unioned read-only behind `dest_home`'s own store.

    `until` is an LSN (int), a calendar day (`YYYY-MM-DD`, taking every frame recorded on or before
    that day), or None (the whole log as it stands). When `actor` is given and the prefix carries a
    capabilities policy, grants `actor` full local admin over `*` so the seat can work freely in
    scratch while keeping a valid, oracle-clean chain.
    """
    import os
    from pathlib import Path
    from .capability import (
        ADMIN, ANY_BOOK, CAPABILITIES_POLICY, canonical_document, evaluate, state_at)
    from .checkpoint import write_checkpoint
    from .errors import HomeExists, MalformedEvent
    from .genesis import VERIFYING_KEY_POLICY
    from .log import SHARED_BLOBS, SpineLog, shared_blob_homes
    from .seal import BLIND, Keys
    from .verbs import day
    from .vocabulary import FIRM_CLASS, VERBS, WRITER, cited_blobs

    source_root, dest_root = Path(source_home), Path(dest_home)
    if (dest_root / 'log').is_dir() and any((dest_root / 'log').glob('segment-*.jsonl')):
        raise HomeExists(
            '{} already holds a log: move the scratch directory aside or seed into a fresh '
            'path'.format(dest_root))
    source = SpineLog(source_root)
    try:
        if not source.keys.has_firm():
            raise CustodyRefusal(
                '{} holds no class key (`keys/{}`): a writable scratch home needs the class key '
                'to read the prefix and seal new scratch facts'.format(source_root, FIRM))
        head_lsn = source.head()[0]
        if until is None:
            cutoff = head_lsn
        elif isinstance(until, int) and not isinstance(until, bool):
            if until < 1 or until > head_lsn:
                raise MalformedEvent(
                    'scratch: until LSN {} is outside 1..{} of {}'.format(
                        until, head_lsn, source_root))
            cutoff = until
        else:
            cutoff_day = day(until)
            cutoff = 0
            for frame in source.frames():
                if frame['record_time'][:10] <= cutoff_day:
                    cutoff = frame['lsn']
            if cutoff == 0:
                raise MalformedEvent(
                    'scratch: {} holds no frame recorded on or before {}'.format(
                        source_root, cutoff_day))
        for part in ('log', 'blobs', 'keys'):
            (dest_root / part).mkdir(parents=True, exist_ok=True)
        # Union read-only behind local blobs: scratch writes stay local, prefix blobs need no copy.
        roots = [str(source_root.resolve())] + [
            one for one in shared_blob_homes(source_root) if one != str(source_root.resolve())]
        (dest_root / SHARED_BLOBS).write_text('\n'.join(roots) + '\n', encoding='utf-8')
        if source.keys.has_blind():
            dest_keys = Keys(dest_root)
            dest_keys._write(dest_keys.keys / FIRM, (source.keys.keys / FIRM).read_bytes())
            dest_keys._write(dest_keys.keys / BLIND, (source.keys.keys / BLIND).read_bytes())
            dest = SpineLog(dest_root)
            try:
                for frame in source.frames(1, cutoff):
                    dest.accept(frame)
                _grant_scratch_admin(dest, actor, ADMIN, ANY_BOOK, CAPABILITIES_POLICY,
                                     canonical_document, evaluate, state_at, FIRM_CLASS, VERBS)
                end_lsn, end_hash = dest.head()
            finally:
                dest.close()
        else:
            # Replica without blind.key: mint fresh scratch keys and replay the opened prefix facts.
            dest_keys = Keys.generate(dest_root)
            verify_blob = None
            dest = SpineLog(dest_root)
            try:
                for frame in source.frames(1, cutoff):
                    kind = frame['event_type']
                    if kind == 'checkpoint':
                        continue
                    body = source.open_body(frame)
                    if (kind == 'policy_declared' and isinstance(body, dict)
                            and body.get('policy') == VERIFYING_KEY_POLICY):
                        verify_blob = dest.store.put(dest_keys.verifying_key())
                        body = dict(body, blob=verify_blob)
                    refs = tuple(digest for _, digest in cited_blobs(kind, body))
                    if frame['actor'] == WRITER:
                        dest.own(kind, body, book=frame['book'],
                                 effective_time=frame['effective_time'], blob_refs=refs)
                    else:
                        dest.append(kind, body, frame['actor'], book=frame['book'],
                                    effective_time=frame['effective_time'], blob_refs=refs)
                if verify_blob is not None:
                    write_checkpoint(dest, actor=dest.genesis_actor)
                _grant_scratch_admin(dest, actor, ADMIN, ANY_BOOK, CAPABILITIES_POLICY,
                                     canonical_document, evaluate, state_at, FIRM_CLASS, VERBS)
                end_lsn, end_hash = dest.head()
            finally:
                dest.close()
    finally:
        source.close()
    verified = verify_home(dest_root)
    return {'home': str(dest_root), 'source': str(source_root), 'prefix_lsn': cutoff,
            'head_lsn': end_lsn, 'head_hash': end_hash, 'actor': actor,
            'verified': verified['head_hash']}


def _grant_scratch_admin(dest, actor, admin_verb, any_book, cap_policy, canonical_doc,
                         evaluate_fn, state_fn, firm_class, verbs):
    """When `actor` is given and `dest` is governed, grant `actor` full local admin over `*`."""
    if actor is None:
        return
    doc, genesis = state_fn(dest)
    if doc is None or all(evaluate_fn(doc, genesis, actor, verb, None) for verb in verbs):
        return
    raw = canonical_doc({
        'grants': [{'subject': actor, 'verb': verb, 'book': any_book} for verb in verbs],
        'read': [{'subject': actor, 'class': firm_class}]})
    governor = next((row['subject'] for row in (doc['grants'] if isinstance(doc, dict) else ())
                     if row['verb'] == admin_verb and row['book'] == any_book), None)
    if governor is None:
        governor = genesis['break_glass']
        dest.append('break_glass_used', {'reason': 'local scratch seeded for {}'.format(actor)},
                    actor=governor)
    blob = dest.store.put(raw)
    dest.append('policy_declared', {'policy': cap_policy, 'blob': blob},
                actor=governor, blob_refs=(blob,))
