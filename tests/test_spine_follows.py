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

"""The `follows` seam: one program everywhere, one file at the home root naming the hub.

Real temp homes, a real hub service in its own process on an ephemeral port (so hub and follower
never share `DV_SPINE_HOME` or process locks), and a follower home holding no `blind.key` - the
exact custody posture of an entitled seat instance.

What the gates hold:

  * A FOLLOWING HOME NEVER CHAINS LOCALLY: `SpineLog.append` and `SpineLog.own` raise
    `ReplicaWriteRefused` and leave the head untouched, while `SpineLog.accept` still lands frames
    authored by the hub.
  * EVERY WRITE VERB FORWARDS TO THE HUB AND LANDS LOCALLY: entity, agreement (terms blob),
    declared file (file blob + `FollowingLog.held` without `blind.key`), and booking (instrument
    blob) forward to `POST /spine/append`, land via `accept`, coalesce on retry, verify on both
    homes with identical head hashes, and fold every projection byte-identically.
  * BEHIND-HEAD CATCH-UP AND RETRY: `POST /spine/append` refuses with 409 (`HeadBehind`) when the
    hub has moved ahead, writing nothing; `spine.write` catches `HeadBehind`, catches up frames
    and blobs from the hub, and retries the verb on the newer state. Bounded retry exhaustion
    surfaces `SpineRefused(code=spine.BEHIND)`.
  * HUB CAPABILITY ENFORCEMENT AND FOLLOWER LOOP: an unauthorised seat is refused by the hub
    (403 -> `NOT_GRANTED`), its denial landed on the hub, and `spine.Follower` pulls later hub
    appends onto the replica automatically.
  * BEARER TOKEN FORWARDING: when the hub verifies OIDC ID tokens (`DV_SPINE_JWKS`), an unsigned
    append is refused, a valid bearer token bound on the follower is forwarded and accepted, and
    actor spoofing against the token is refused by the hub.
"""
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cryptography.hazmat.primitives.asymmetric import rsa

from derivus import spine
from derivus_spine import (
    HeadBehind, HubUnreachable, ReplicaWriteRefused, SpineLog, canonical_bytes, init_home,
    replica, verify_home)
from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document
from derivus_spine.custody import enroll, materialize, rewrap, seat_key_path
from derivus_spine.log import FOLLOWS
from derivus_spine.projections import PROJECTORS, fold
from derivus_spine.seal import BLIND, FIRM
from derivus_spine.vocabulary import FIRM_CLASS, VERBS

from test_spine import ACTOR, BOOK
from test_spine_custody import document
from test_spine_identity import AUDIENCE, ISSUER, RSA_KID, rsa_jwk, rs256

STRANGER = 'subject-nobody'
WAIT_SECONDS = 30.0
CASHFLOW = {
    'Object': 'FixedCashflowDeal',
    'Reference': 'CF-FOLLOW-1',
    'Currency': 'USD',
    'Amount': 1_000_000.0,
    'Payment_Date': {'.Timestamp': '2027-06-30'},
}


def free_port():
    """Bind an ephemeral loopback port and release it so a child uvicorn process can bind it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def hub_process(hub_home, dv_home, extra_env=None):
    """Run `derivus.service.app` in a real child process serving `hub_home` on an ephemeral port."""
    port = free_port()
    url = 'http://127.0.0.1:{}'.format(port)
    env = dict(os.environ)
    env['DV_SPINE_HOME'] = str(hub_home)
    env['DV_HOME'] = str(dv_home)
    env['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('DV_SPINE_JWKS', 'DV_SPINE_ISSUER', 'DV_SPINE_AUDIENCE', 'DV_SPINE_ACTOR'):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    code = (
        'import uvicorn; from derivus import service; '
        'uvicorn.run(service.app, host="127.0.0.1", port={}, log_level="warning")'
    ).format(port)
    proc = subprocess.Popen(
        [sys.executable, '-c', code], env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + WAIT_SECONDS
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode('utf-8', errors='replace')
            raise RuntimeError('hub process exited early ({}): {}'.format(proc.returncode, err))
        try:
            with urllib.request.urlopen(url + '/spine/frames?since=0&limit=1', timeout=1.0) as res:
                if res.status == 200:
                    ready = True
                    break
        except urllib.error.HTTPError as status:
            if status.code == 401:
                ready = True
                break
            time.sleep(0.1)
        except Exception:
            time.sleep(0.1)
    if not ready:
        proc.terminate()
        raise RuntimeError('hub process did not start within {}s'.format(WAIT_SECONDS))
    try:
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def make_following_replica(tmp_path, hub_home, hub_url, seat=ACTOR, token=None,
                           via_custody=False):
    """Build an entitled following replica of `hub_home`: `log/` + `blobs/` synced from the hub,
    the firm class key materialized (via `enroll`/`rewrap`/`materialize` when `via_custody=True`,
    else copied directly for ungoverned homes), NO `blind.key`, and `follows` naming `hub_url`."""
    follower = tmp_path / ('follower_' + seat)
    (follower / 'log').mkdir(parents=True)
    (follower / 'blobs').mkdir(parents=True)
    reader = replica.Hub(hub_url, actor=seat, token=token)

    if via_custody:
        hub_log = SpineLog(hub_home)
        try:
            enroll(hub_log, seat, actor=ACTOR)
            rewrap(hub_log, actor=ACTOR)
            private = seat_key_path(hub_home, seat).read_bytes()
            wrap_blob = [hub_log.open_body(f)['wrap'] for f in hub_log.frames()
                         if f['event_type'] == 'key_wrapped'][-1]
        finally:
            hub_log.close()
        mirror = SpineLog(follower)
        try:
            replica.catch_up(mirror, reader, blobs=False, whole=True)
            mirror.store.put(reader.blob(wrap_blob))
        finally:
            mirror.close()
        materialize(follower, seat, private)
    else:
        (follower / 'keys').mkdir(parents=True)
        (follower / 'keys' / FIRM).write_bytes((hub_home / 'keys' / FIRM).read_bytes())

    mirror = SpineLog(follower)
    try:
        replica.catch_up(mirror, reader, blobs=True, whole=True)
    finally:
        mirror.close()

    assert not (follower / 'keys' / BLIND).exists(), 'blind.key must never live on a replica'
    (follower / FOLLOWS).write_text(hub_url + '\n', encoding='utf-8')
    return follower


def declare_capabilities(hub_home, grants, read_seats):
    """Declare a capabilities policy on `hub_home` directly as the genesis seat."""
    log = SpineLog(hub_home)
    try:
        raw = canonical_document(document(grants=grants, read=read_seats), 'test-policy')
        blob = log.store.put(raw)
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob},
                   ACTOR, blob_refs=(blob,))
    finally:
        log.close()


def test_a_following_home_refuses_direct_local_append_while_accept_still_lands(tmp_path):
    """A home with `follows` at its root refuses local `append` and `own` with
    `ReplicaWriteRefused` leaving its head untouched, while `accept` still lands a frame the hub
    chained.

    Killing mutation: dropping the `follows_url` guard in `SpineLog.append`, which allows the
    replica to chain a local frame and fork from the hub.
    """
    hub = tmp_path / 'hub'
    init_home(hub, ACTOR)
    follower = tmp_path / 'follower'
    (follower / 'log').mkdir(parents=True)
    (follower / 'blobs').mkdir(parents=True)

    hub_log = SpineLog(hub)
    mirror = SpineLog(follower)
    try:
        for frame in hub_log.frames():
            mirror.accept(frame)
        (follower / FOLLOWS).write_text('http://127.0.0.1:9999\n', encoding='utf-8')
        stood = mirror.head()

        with pytest.raises(ReplicaWriteRefused, match='follows'):
            mirror.append('entity_declared', {'entity': 'LEI-FORK', 'name': 'Fork'}, ACTOR)
        with pytest.raises(ReplicaWriteRefused, match='follows'):
            mirror.own('approval', {'plan_hash': 'a' * 64})
        assert mirror.head() == stood, 'a refused local append moved the replica head'

        env = hub_log.append('entity_declared', {'entity': 'LEI-HUB', 'name': 'Hub'}, ACTOR)
        mirror.accept(hub_log.frame_at(env['lsn']))
        assert mirror.head() == hub_log.head()
    finally:
        mirror.close()
        hub_log.close()


def test_verbs_on_a_following_home_forward_to_the_hub_and_land_locally(tmp_path, monkeypatch):
    """Every write verb on a following home (entity, agreement with terms blob, file declaration
    hitting `FollowingLog.held` without `blind.key`, and booking with instrument blob) forwards to
    `POST /spine/append`, lands locally through `accept`, coalesces on retry, verifies identically
    on hub and replica, and folds every projection byte-identically.

    Killing mutations: `FollowingLog.append` not forwarding cited blobs (hub raises missing blob);
    `FollowingLog.append` not landing the returned frame via `accept` (follower stays behind hub);
    `FollowingLog.held` reading `blind.key` (fails on `declare_file` since follower holds none).
    """
    hub = tmp_path / 'hub'
    init_home(hub, ACTOR)
    with hub_process(hub, tmp_path / 'hub_dv') as url:
        follower = make_following_replica(tmp_path, hub, url, seat=ACTOR)
        monkeypatch.setenv('DV_SPINE_HOME', str(follower))
        monkeypatch.setenv('DV_SPINE_ACTOR', ACTOR)

        ent = spine.declare_entity('LEI-ACME', 'Acme Corp', actor_name=ACTOR)
        assert ent['coalesced'] is False
        assert spine.declare_entity('LEI-ACME', 'Acme Corp', actor_name=ACTOR)['coalesced'] is True

        agr = spine.declare_agreement(
            'CSA-1', 'LEI-ACME', 'ISDA', {'Reference': 'CSA-1', 'Currency': 'USD'},
            actor_name=ACTOR)
        assert agr['coalesced'] is False

        file_env = spine.declare_file(
            'desk-market', 'market', b'{"MarketData": {"Price Factors": {}}}', actor_name=ACTOR)
        assert file_env['coalesced'] is False
        # Re-declaring the same content hits `FollowingLog.held` (no blind.key on replica) and coalesces.
        assert spine.declare_file(
            'desk-market', 'market', b'{"MarketData": {"Price Factors": {}}}',
            actor_name=ACTOR)['coalesced'] is True

        booked = spine.book(
            CASHFLOW, 1.0, 'LEI-ACME', 'CSA-1', 'EXEC-FOLLOW-1',
            actor_name=ACTOR, book_name=BOOK)
        assert booked['recorded']['coalesced'] is False

        hub_log, fol_log = SpineLog(hub), SpineLog(follower)
        try:
            assert fol_log.head() == hub_log.head()
            assert verify_home(follower)['head_hash'] == verify_home(hub)['head_hash']
            for name, projector in PROJECTORS.items():
                assert canonical_bytes(fold(fol_log, projector)) == canonical_bytes(
                    fold(hub_log, projector)), 'projection {} diverged'.format(name)
        finally:
            fol_log.close()
            hub_log.close()


def test_a_behind_follower_catches_up_and_retries_against_the_newer_hub_head(tmp_path, monkeypatch):
    """When the hub moves ahead of a follower, `POST /spine/append` refuses with 409 (`HeadBehind`)
    writing nothing; `spine.write` catches `HeadBehind`, pulls the missing frames and blobs via
    `catch_up`, and retries on the newer state. With `retries=0`, `spine.write` surfaces
    `SpineRefused(code=spine.BEHIND)`.

    Killing mutations: hub omitting the `expected_head` check (direct `Hub.append` at stale head
    succeeds instead of raising `HeadBehind`); `spine.write` not catching `HeadBehind` to catch up
    and retry (the verb on the behind follower fails instead of landing after the hub's moves).
    """
    hub = tmp_path / 'hub'
    init_home(hub, ACTOR)
    with hub_process(hub, tmp_path / 'hub_dv') as url:
        follower = make_following_replica(tmp_path, hub, url, seat=ACTOR)
        stale_head = SpineLog(follower).head()[0]

        # Advance the hub twice out-of-band (including a blob-citing declaration) while follower sleeps.
        hub_client = replica.Hub(url, actor=ACTOR)
        first = hub_client.append(
            'entity_declared', {'entity': 'LEI-AHEAD-1', 'name': 'Ahead 1'}, ACTOR)
        second = hub_client.append(
            'entity_declared', {'entity': 'LEI-AHEAD-2', 'name': 'Ahead 2'}, ACTOR)
        hub_head = second['envelope']['lsn']
        assert hub_head == stale_head + 2

        # Direct submit with stale expected_head MUST be refused with HeadBehind and write nothing.
        with pytest.raises(HeadBehind) as refusal:
            hub_client.append(
                'entity_declared', {'entity': 'LEI-STALE', 'name': 'Stale'}, ACTOR,
                expected_head=stale_head)
        assert (refusal.value.head, refusal.value.expected) == (hub_head, stale_head)
        assert SpineLog(hub).head()[0] == hub_head

        # With retries=0, spine.write surfaces BEHIND without writing.
        monkeypatch.setenv('DV_SPINE_HOME', str(follower))
        monkeypatch.setenv('DV_SPINE_ACTOR', ACTOR)
        with pytest.raises(spine.SpineRefused) as exhausted:
            spine.write(
                lambda log: log.append(
                    'entity_declared', {'entity': 'LEI-ZERO', 'name': 'Zero'}, ACTOR),
                retries=0)
        assert exhausted.value.code == spine.BEHIND
        assert SpineLog(hub).head()[0] == hub_head

        # Ordinary verb catches up (stale_head -> hub_head) and retries cleanly at hub_head + 1.
        landed = spine.declare_entity('LEI-AFTER', 'After Catchup', actor_name=ACTOR)
        assert landed['lsn'] == hub_head + 1

        hub_log, fol_log = SpineLog(hub), SpineLog(follower)
        try:
            assert fol_log.head() == hub_log.head()
            assert verify_home(follower)['head_hash'] == verify_home(hub)['head_hash']
        finally:
            fol_log.close()
            hub_log.close()


def test_hub_capability_denial_and_follower_loop_propagation(tmp_path, monkeypatch):
    """The hub's own `SpineLog.append` remains the sole capability judge (unauthorised seat refused
    403 -> `NOT_GRANTED`, denial recorded on the hub), and `spine.Follower` pulls later hub appends
    onto the replica automatically.

    Killing mutations: `POST /spine/append` bypassing capability enforcement (stranger's entity
    lands); `spine.Follower` failing to catch up on hub moves (follower stays behind).
    """
    hub = tmp_path / 'hub'
    init_home(hub, ACTOR)
    declare_capabilities(
        hub,
        grants=tuple((ACTOR, verb, '*') for verb in VERBS),
        read_seats=((ACTOR, FIRM_CLASS),))
    with hub_process(hub, tmp_path / 'hub_dv') as url:
        follower = make_following_replica(tmp_path, hub, url, seat=ACTOR, via_custody=True)
        monkeypatch.setenv('DV_SPINE_HOME', str(follower))
        monkeypatch.setenv('DV_SPINE_ACTOR', ACTOR)

        with pytest.raises(spine.SpineRefused) as denied:
            spine.declare_entity('LEI-NOPE', 'Nope', actor_name=STRANGER)
        assert denied.value.code == spine.NOT_GRANTED
        assert 'LEI-NOPE' not in {row['entity'] for row in spine.entities()}

        # Start the background follower loop and append directly to the hub.
        runner = spine.Follower(interval=0.2).start()
        try:
            hub_client = replica.Hub(url, actor=ACTOR)
            pushed = hub_client.append(
                'entity_declared', {'entity': 'LEI-PUSHED', 'name': 'Pushed'}, ACTOR)
            target_lsn = pushed['envelope']['lsn']
            deadline = time.monotonic() + WAIT_SECONDS
            while time.monotonic() < deadline:
                if SpineLog(follower).head()[0] >= target_lsn:
                    break
                time.sleep(0.05)
            assert SpineLog(follower).head() == SpineLog(hub).head()
            assert 'LEI-PUSHED' in {row['entity'] for row in spine.entities()}
            assert verify_home(follower)['head_hash'] == verify_home(hub)['head_hash']
        finally:
            runner.stop()


def test_bearer_token_is_forwarded_and_enforced_by_the_hub(tmp_path, monkeypatch):
    """When the hub enforces OIDC bearer tokens (`DV_SPINE_JWKS`), an unsigned append is refused,
    a request carrying a verified token on the follower forwards that token to `POST /spine/append`
    and lands under the token's subject, and attempting to spoof another actor against the token is
    refused by the hub.

    Killing mutations: `FollowingLog` dropping `BEARER_TOKEN` (signed request rejected with 401);
    `POST /spine/append` ignoring `REQUESTER` (spoofed actor lands).
    """
    signing_rsa = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / 'jwks.json'
    jwks_path.write_text(json.dumps({'keys': [rsa_jwk(signing_rsa.public_key(), RSA_KID)]}),
                         encoding='utf-8')
    now = time.time()
    token = rs256(signing_rsa, {
        'iss': ISSUER, 'sub': ACTOR, 'aud': AUDIENCE,
        'iat': now - 10.0, 'nbf': now - 10.0, 'exp': now + 600.0})

    hub = tmp_path / 'hub'
    init_home(hub, ACTOR)
    hub_env = {
        'DV_SPINE_JWKS': str(jwks_path),
        'DV_SPINE_ISSUER': ISSUER,
        'DV_SPINE_AUDIENCE': AUDIENCE,
    }
    with hub_process(hub, tmp_path / 'hub_dv', extra_env=hub_env) as url:
        follower = make_following_replica(tmp_path, hub, url, seat=ACTOR, token=token)
        monkeypatch.setenv('DV_SPINE_HOME', str(follower))
        monkeypatch.setenv('DV_SPINE_ACTOR', ACTOR)

        # Without a bearer token, the hub refuses with 401 and writes nothing.
        stood = SpineLog(hub).head()
        with pytest.raises(spine.SpineRefused):
            spine.declare_entity('LEI-UNSIGNED', 'Unsigned', actor_name=ACTOR)
        assert SpineLog(hub).head() == stood

        # With the request's bearer token bound, the append forwards the token and lands.
        req_tok = spine.REQUESTER.set(ACTOR)
        raw_tok = spine.BEARER_TOKEN.set(token)
        try:
            env = spine.declare_entity('LEI-SIGNED', 'Signed', actor_name=ACTOR)
            assert env['actor'] == ACTOR
            assert SpineLog(follower).head() == SpineLog(hub).head()

            # Spoofing another actor against ACTOR's bearer token is refused by the hub.
            with pytest.raises(spine.SpineRefused, match='signed in as'):
                spine.declare_entity('LEI-SPOOF', 'Spoof', actor_name=STRANGER)
        finally:
            spine.REQUESTER.reset(req_tok)
            spine.BEARER_TOKEN.reset(raw_tok)


def test_blob_store_unions_shared_homes_read_only(tmp_path):
    """A `BlobStore` configured with `shared` homes reads local blobs first and falls back to
    shared homes read-only, dedups against shared without copying unchanged bytes locally, writes
    new blobs only to its own `blobs/`, walks the deduplicated union, and still checks hashes on
    read.

    Killing mutations: `BlobStore._locate` ignoring `self.shared` (shared blob misses); `put`
    writing into `self.shared` instead of local.
    """
    from derivus_spine.errors import CollisionRefusal
    from derivus_spine.store import BlobStore

    shared_root = tmp_path / 'shared'
    local_root = tmp_path / 'local'
    shared = BlobStore(shared_root)
    local = BlobStore(local_root, shared=(shared_root,))

    shared_bytes = b'{"shared": true}'
    shared_digest = shared.put(shared_bytes)
    assert local.has(shared_digest)
    assert local.get(shared_digest) == shared_bytes
    assert local.put(shared_bytes) == shared_digest
    assert not (local_root / 'blobs' / shared_digest[:2] / shared_digest[2:4] / shared_digest).exists()

    local_bytes = b'{"local": true}'
    local_digest = local.put(local_bytes)
    assert local.has(local_digest) and not shared.has(local_digest)
    assert list(local.walk()) == sorted([shared_digest, local_digest])

    # Tampered shared blob is still caught by SHA-256 verification on read.
    shared_path = shared_root / 'blobs' / shared_digest[:2] / shared_digest[2:4] / shared_digest
    shared_path.write_bytes(b'tampered')
    with pytest.raises(CollisionRefusal):
        local.get(shared_digest)


def test_scratch_seeds_a_writable_local_prefix_with_local_admin_and_one_home_detection(
        tmp_path, monkeypatch):
    """`replica.scratch` (and `DV_Spine scratch`) seeds a private, writable local scratch home from
    a prefix (`1..cutoff`) of a governed hub/replica, unions the source's blobs read-only via
    `shared_blobs`, grants the seat full local admin in scratch without touching the source, passes
    `verify_home` and `oracle.report`, and is automatically detected by `spine.home()` when placed
    at `DV_HOME` with `DV_SPINE_HOME` unset.

    Killing mutations: `scratch` omitting local admin grant (desk seat refused `mark` in scratch);
    `scratch` omitting `shared_blobs` (prefix blobs missing in scratch); `spine.home()` ignoring
    `DV_HOME` containing `log/` and `blobs/` (`spine.configured()` stays False).
    """
    from derivus_spine import checkpoint, cli, oracle, verbs
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    source, seat = tmp_path / 'hub', 'subject-desk-two'
    init_home(source, ACTOR)
    hub_log = SpineLog(source)
    try:
        # Govern hub so seat holds only `book`, NOT `mark` or `admin`.
        policy_bytes = canonical_document({
            'grants': [{'subject': ACTOR, 'verb': 'admin', 'book': '*'},
                       {'subject': ACTOR, 'verb': 'document', 'book': '*'},
                       {'subject': seat, 'verb': 'book', 'book': BOOK}],
            'read': [{'subject': ACTOR, 'class': 'firm'},
                     {'subject': seat, 'class': 'firm'}]})
        blob = hub_log.store.put(policy_bytes)
        hub_log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob},
                       actor=ACTOR, blob_refs=(blob,))
        verbs.declare_entity(hub_log, ACTOR, 'LEI-PREFIX', 'Prefix Corp')
        verbs.declare_agreement(
            hub_log, ACTOR, 'CSA-PREFIX', 'LEI-PREFIX', 'ISDA',
            canonical_bytes({'Reference': 'CSA-PREFIX', 'Currency': 'USD'}))
        cp = checkpoint.write_checkpoint(hub_log)
        cutoff = cp['lsn']
        # A later fact on the hub that must NOT appear in the prefix scratch home.
        verbs.declare_entity(hub_log, ACTOR, 'LEI-AFTER', 'After Cutoff Corp')
        source_prefix = list(hub_log.frames(1, cutoff))
        source_head = hub_log.head()
    finally:
        hub_log.close()

    scratch_home = tmp_path / 'scratch_dv'
    assert cli.main(['scratch', str(source), '--home', str(scratch_home),
                     '--at', str(cutoff), '--actor', seat]) == 0
    assert (scratch_home / 'shared_blobs').is_file()
    assert not (scratch_home / FOLLOWS).is_file()

    # One-home detection: DV_HOME alone (without DV_SPINE_HOME) selects this spine home.
    monkeypatch.delenv('DV_SPINE_HOME', raising=False)
    monkeypatch.setenv('DV_HOME', str(scratch_home))
    monkeypatch.setenv('DV_SPINE_ACTOR', seat)
    assert spine.home() == str(scratch_home)
    assert spine.configured() is True

    # Prefix entity is present, post-cutoff entity is absent, and seat is local admin (can mark).
    entities = {row['entity'] for row in spine.entities()}
    assert 'LEI-PREFIX' in entities and 'LEI-AFTER' not in entities
    marked = spine.declare_market('official', canonical_bytes({'spot': 18.5}), actor_name=seat)
    assert marked['coalesced'] is False

    # Source hub is untouched; scratch chain and oracle both verify cleanly.
    assert SpineLog(source).head() == source_head
    assert verify_home(scratch_home)['events'] == SpineLog(scratch_home).head()[0]
    assert oracle.failed(oracle.report(scratch_home)) == []

    # Seeding from an entitled replica (holding class_firm.key, NO blind.key) produces a VERBATIM
    # prefix (same LSNs, record_times, event_hashes, and checkpoints), records `fork_lsn`, verifies
    # cleanly, and still catches tampering both before and after `fork_lsn`.
    import shutil
    from derivus_spine.errors import ChainBroken
    from derivus_spine.log import FORK_LSN, fork_lsn

    rep = tmp_path / 'rep_no_blind'
    shutil.copytree(str(source), str(rep))
    (rep / 'keys' / 'blind.key').unlink()
    rep_scratch = tmp_path / 'scratch_from_rep'
    replica.scratch(rep, rep_scratch, until=cutoff, actor=seat)
    assert fork_lsn(rep_scratch) == cutoff
    assert (rep_scratch / FORK_LSN).is_file()
    rep_log = SpineLog(rep_scratch)
    try:
        assert list(rep_log.frames(1, cutoff)) == source_prefix
        assert any(f['event_type'] == 'checkpoint' for f in rep_log.frames(1, cutoff))
    finally:
        rep_log.close()
    assert verify_home(rep_scratch)['events'] == SpineLog(rep_scratch).head()[0]
    assert oracle.failed(oracle.report(rep_scratch)) == []

    # Scratch-of-scratch inherits `fork_lsn` and verifies cleanly as well.
    rep_scratch_2 = tmp_path / 'scratch_from_rep_scratch'
    replica.scratch(rep_scratch, rep_scratch_2, actor=seat)
    assert fork_lsn(rep_scratch_2) == cutoff
    assert verify_home(rep_scratch_2)['events'] == SpineLog(rep_scratch_2).head()[0]

    # Tampering a post-fork frame's idempotency_tag is caught by verify_home.
    tampered_post = tmp_path / 'tampered_post'
    shutil.copytree(str(rep_scratch), str(tampered_post))
    seg = next((tampered_post / 'log').glob('segment-*.jsonl'))
    lines = seg.read_text(encoding='utf-8').splitlines()
    last = json.loads(lines[-1])
    assert last['lsn'] > cutoff
    last['idempotency_tag'] = ('0' if last['idempotency_tag'][0] != '0' else '1') + last['idempotency_tag'][1:]
    lines[-1] = json.dumps(last)
    seg.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with pytest.raises(ChainBroken):
        verify_home(tampered_post)

    # Tampering a pre-fork frame is also caught by verify_home (chain hash / GCM seal).
    tampered_pre = tmp_path / 'tampered_pre'
    shutil.copytree(str(rep_scratch), str(tampered_pre))
    seg_pre = next((tampered_pre / 'log').glob('segment-*.jsonl'))
    lines_pre = seg_pre.read_text(encoding='utf-8').splitlines()
    first_after_gen = json.loads(lines_pre[1])
    first_after_gen['actor'] = 'tampered-actor'
    lines_pre[1] = json.dumps(first_after_gen)
    seg_pre.write_text('\n'.join(lines_pre) + '\n', encoding='utf-8')
    with pytest.raises(ChainBroken):
        verify_home(tampered_pre)


def test_automatic_tier_booking_and_local_denial_on_a_following_home(tmp_path, monkeypatch):
    """On a following home under a tiers policy:
    - a trade routing to an automatic tier forwards the fill to `POST /spine/append`, where the
      hub verifies `_auto_tier` against the policy in force, signs in `WRITER`'s own voice and
      chains the fill atomically, returning both frames so the follower lands both via `accept`,
      and `oracle.report` passes with zero findings on hub and replica;
    - a trade exceeding the automatic tier's cap lands PENDING under four eyes (hub signs nothing);
    - a forged fill claiming the automatic tier above its cap receives no hub approval;
    - an unauthorized curiosity `admit` on the following home refuses with `NOT_GRANTED` rather
      than attempting a local `log.refuse` append (`ReplicaWriteRefused`).

    Killing mutations: `routed` calling `log.own` locally on a `FollowingLog` (raises
    `ReplicaWriteRefused`); `FollowingLog.append` accepting only `answered['frame']` instead of
    `answered['frames']` (raises `ChainBroken` on the skipped approval LSN); `_auto_tier` skipping
    the cap or four-eyes check (hub forges approval on an over-cap or four-eyes trade); `deny`
    calling `log.refuse` on a following home (raises `ReplicaWriteRefused` instead of `NOT_GRANTED`).
    """
    from derivus_spine import oracle, policy, verbs
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    hub = tmp_path / 'hub'
    trader, viewer = 'subject-trader', 'subject-viewer'
    init_home(hub, ACTOR)
    hub_log = SpineLog(hub)
    try:
        cap_bytes = canonical_document({
            'grants': [
                {'subject': ACTOR, 'verb': 'admin', 'book': '*'},
                {'subject': ACTOR, 'verb': 'document', 'book': '*'},
                {'subject': trader, 'verb': 'book', 'book': BOOK},
                {'subject': trader, 'verb': 'validate', 'book': BOOK},
                {'subject': viewer, 'verb': 'book', 'book': BOOK},
            ],
            'read': [{'subject': ACTOR, 'class': 'firm'},
                     {'subject': trader, 'class': 'firm'},
                     {'subject': viewer, 'class': 'firm'}]})
        cap_blob = hub_log.store.put(cap_bytes)
        hub_log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': cap_blob},
                       actor=ACTOR, blob_refs=(cap_blob,))
        tiers_bytes = canonical_bytes({'tiers': [
            {'name': 'auto', 'scope': BOOK, 'four_eyes': False,
             'max_notional': {'amount': 500_000.0, 'currency': 'USD'}},
            {'name': 'four_eyes', 'scope': BOOK, 'four_eyes': True}]})
        tiers_blob = hub_log.store.put(tiers_bytes)
        hub_log.append('policy_declared', {'policy': policy.TIERS_POLICY, 'blob': tiers_blob},
                       actor=ACTOR, blob_refs=(tiers_blob,))
        verbs.declare_entity(hub_log, ACTOR, 'LEI-AUTO', 'Auto Corp')
        verbs.declare_agreement(
            hub_log, ACTOR, 'CSA-AUTO', 'LEI-AUTO', 'ISDA',
            canonical_bytes({'Reference': 'CSA-AUTO', 'Currency': 'USD'}))
    finally:
        hub_log.close()

    with hub_process(hub, tmp_path / 'hub_dv') as url:
        follower = make_following_replica(tmp_path, hub, url, seat=trader)
        monkeypatch.setenv('DV_SPINE_HOME', str(follower))
        monkeypatch.setenv('DV_SPINE_ACTOR', trader)

        # 1. Trade within automatic tier cap -> hub signs WRITER approval + fill atomically.
        auto = spine.book(
            CASHFLOW, 1.0, 'LEI-AUTO', 'CSA-AUTO', 'EXEC-AUTO-1',
            actor_name=trader, book_name=BOOK, plan='a' * 64,
            terms={'notional_in': {'USD': 100_000.0}, 'tenor_years': 1.0, 'values_hash': 'b' * 64})
        assert auto['tier']['name'] == 'auto'
        assert auto['tier']['four_eyes'] is False
        assert auto['tier']['approval_lsn'] == auto['recorded']['lsn'] - 1

        # 2. Trade above automatic cap -> routes to four_eyes, hub signs nothing, lands pending.
        big = spine.book(
            CASHFLOW, 1.0, 'LEI-AUTO', 'CSA-AUTO', 'EXEC-BIG-1',
            actor_name=trader, book_name=BOOK, plan='c' * 64,
            terms={'notional_in': {'USD': 1_000_000.0}, 'tenor_years': 1.0, 'values_hash': 'b' * 64})
        assert big['tier']['name'] == 'four_eyes'
        assert big['tier']['four_eyes'] is True
        assert big['tier']['approval_lsn'] is None

        # 3. Direct forged append claiming tier='auto' above cap gets NO hub WRITER approval.
        forged_body = {
            'instrument': auto['recorded']['instrument'], 'quantity': 1.0,
            'counterparty': 'LEI-AUTO', 'netting_set': 'CSA-AUTO',
            'execution_reference': 'EXEC-FORGED-1', 'ticket': 'd' * 64,
            'tier': 'auto', 'size': {'USD': 900_000.0}}
        hub_client = replica.Hub(url, actor=trader)
        forged = hub_client.append('fill', forged_body, trader, book=BOOK)
        assert 'approval_lsn' not in forged['envelope']
        assert 'frames' not in forged
        spine.catch_up_once()

        # 4. Unauthorized curiosity admit on the following home raises NOT_GRANTED cleanly.
        with pytest.raises(spine.SpineRefused) as denied:
            spine.admit(spine.CURIOSITY, viewer, BOOK)
        assert denied.value.code == spine.NOT_GRANTED

        hub_log, fol_log = SpineLog(hub), SpineLog(follower)
        try:
            assert fol_log.head() == hub_log.head()
            assert verify_home(follower)['head_hash'] == verify_home(hub)['head_hash']
            assert oracle.failed(oracle.report(hub)) == []
            assert oracle.failed(oracle.report(follower)) == []
        finally:
            fol_log.close()
            hub_log.close()


def test_following_log_avoids_reuploading_hub_held_blobs_and_refuses_official_run(
        tmp_path, monkeypatch):
    """On a following home:
    - `FollowingLog.append` sends ONLY `pending` bytes on the first `POST /spine/append`, so a fact
      citing a blob the hub already holds uploads `blobs={}` on the wire;
    - if a caller stored a blob locally (`store.put`) without passing `pending`, `FollowingLog`
      retries once with the locally stored cited blob when the hub reports it missing;
    - `complete_run` (which files `run_completed` in the writer's own voice via `log.own`) is
      refused on a following home (`ReplicaWriteRefused` / `SpineRefused`) and leaves the hub
      untouched.

    Killing mutations: `FollowingLog.append` eagerly bundling every locally stored cited blob
    (`sent_blobs` non-empty on the hub-held fill); `FollowingLog.append` omitting the missing-blob
    retry (locally-put blob append fails); `FollowingLog` forwarding `own` to the hub (official run
    lands from a seat instead of raising `ReplicaWriteRefused`).
    """
    from derivus_spine import verbs

    hub = tmp_path / 'hub'
    init_home(hub, ACTOR)
    with hub_process(hub, tmp_path / 'hub_dv') as url:
        follower = make_following_replica(tmp_path, hub, url, seat=ACTOR)
        monkeypatch.setenv('DV_SPINE_HOME', str(follower))
        monkeypatch.setenv('DV_SPINE_ACTOR', ACTOR)

        spine.declare_entity('LEI-BLOB', 'Blob Corp', actor_name=ACTOR)
        spine.declare_agreement(
            'CSA-BLOB', 'LEI-BLOB', 'ISDA', {'Reference': 'CSA-BLOB', 'Currency': 'USD'},
            actor_name=ACTOR)
        first = spine.book(
            CASHFLOW, 1.0, 'LEI-BLOB', 'CSA-BLOB', 'EXEC-BLOB-1',
            actor_name=ACTOR, book_name=BOOK)
        inst_digest = first['recorded']['instrument']

        class RecordingHub(replica.Hub):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.sent_blobs = []

            def append(self, event_type, body, actor, book=None, effective_time=None,
                       blob_refs=(), blobs=None, expected_head=None):
                self.sent_blobs.append(dict(blobs or {}))
                return super().append(
                    event_type, body, actor, book=book, effective_time=effective_time,
                    blob_refs=blob_refs, blobs=blobs, expected_head=expected_head)

        recorder = RecordingHub(url, actor=ACTOR)
        fol_log = SpineLog(follower)
        try:
            following = replica.FollowingLog(fol_log, recorder)
            # 1. Second fill citing hub-held instrument blob with pending=(): wire sends blobs={}.
            second = following.append(
                'fill', {
                    'instrument': inst_digest, 'quantity': 2.0,
                    'counterparty': 'LEI-BLOB', 'netting_set': 'CSA-BLOB',
                    'execution_reference': 'EXEC-BLOB-2'},
                ACTOR, book=BOOK, blob_refs=(inst_digest,))
            assert second['lsn'] == first['recorded']['lsn'] + 1
            assert recorder.sent_blobs == [{}]

            # 2. Locally put blob not yet on hub with pending=(): first attempt sends {}, hub
            #    refuses missing blob, retry sends the blob and succeeds.
            raw = canonical_bytes({'MarketData': {'Price Factors': {'FX.USD': 1.0}}})
            local_only = fol_log.store.put(raw)
            recorder.sent_blobs.clear()
            declared = following.append(
                'file_declared', {'name': 'local-only-mkt', 'kind': 'market',
                                  'blob': local_only, 'supersedes': None},
                ACTOR, blob_refs=(local_only,))
            assert declared['lsn'] == second['lsn'] + 1
            assert recorder.sent_blobs == [{}, {local_only: raw}]

            # 3. Official run completion (`log.own('run_completed', ...)`) is refused on a follower.
            hub_head_before = SpineLog(hub).head()
            values_bytes = canonical_bytes({'Price Factors': {}})
            import hashlib
            values_hash = hashlib.sha256(values_bytes).hexdigest()
            claim = {
                'plan_hash': 'a' * 64, 'values_hash': values_hash,
                'engine_version': '0.1', 'seed': 1, 'quasi_seed': 1}
            with pytest.raises(ReplicaWriteRefused):
                verbs.complete_run(
                    following, 'standing', claim, b'{}', values_bytes, b'{}', book=BOOK)
            with pytest.raises(spine.SpineRefused):
                spine.complete_run(claim, 'standing', b'{}', values_bytes, b'{}', book_name=BOOK)
            assert SpineLog(hub).head() == hub_head_before
        finally:
            fol_log.close()


def test_engine_has_no_spine_import_and_resolves_shared_section_blobs(tmp_path):
    """`Context.market_files` resolves 64-hex section digests both inside a home's own `blobs/`
    and across a scratch home's `shared_blobs` parent using pure stdlib path lookup, without
    importing `derivus.spine` or `derivus_spine`.

    Killing mutations: reintroducing `from . import spine` in `Context.market_files` (fresh
    subprocess sees `derivus.spine` in `sys.modules`); `Context._blob_member` ignoring
    `shared_blobs` (composite market file in scratch fails to load its hub-held section blob).
    """
    from derivus_spine.store import BlobStore

    parent = tmp_path / 'hub'
    scratch_home = tmp_path / 'scratch'
    parent_store = BlobStore(parent)
    section = parent_store.put(b'{"MarketData": {"Price Factors": {"FX.USD": {"Spot": 1.0}}}}')
    (scratch_home / 'blobs').mkdir(parents=True)
    (scratch_home / 'shared_blobs').write_text(str(parent) + '\n', encoding='utf-8')
    scratch_store = BlobStore(scratch_home, shared=(parent,))
    composite = scratch_store.put(
        json.dumps({'MarketDataFiles': [section]}).encode('utf-8'))
    composite_path = str(scratch_store.path(composite))

    probe = (
        'import json, sys, derivus; '
        'ordered = derivus.Context().market_files(sys.argv[1]); '
        'print(json.dumps({"paths": [p for p, _ in ordered], '
        '"has_spine": "derivus.spine" in sys.modules or "derivus_spine" in sys.modules}))'
    )
    done = subprocess.run(
        [sys.executable, '-c', probe, composite_path],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out['has_spine'] is False
    assert len(out['paths']) == 2
    assert out['paths'][0].endswith(section)
    assert out['paths'][1].endswith(composite)
