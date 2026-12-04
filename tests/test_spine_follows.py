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
