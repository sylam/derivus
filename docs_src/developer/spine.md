# The Spine

`derivus_spine/` is the append-only book of record the engine prices against. Every booking,
print, close, decision and attested run is a fact filed through one writer, chained, sealed and
never edited, and every view a desk reads is a fold of those facts. It is a package of its own
because a record must verify on a box that cannot price a trade.

| where | what |
| --- | --- |
| `log.py`, `store.py`, `seal.py`, `canon.py` | the single writer; the blob store; a home's keys; RFC 8785 |
| `vocabulary.py`, `capability.py`, `identity.py`, `custody.py` | what may be said, by whom; tokens; key wraps |
| `verbs.py`, `policy.py`, `firmness.py`, `tiers.py` | the acts; the reserved policies; two pure evaluators |
| `projections.py`, `verify.py`, `replica.py`, `oracle.py`, `cli.py` | folds; verification; the follower; invariants; `DV_Spine` |
| `derivus/spine.py` | the one seam with the engine: `compiled_job`, `routed`, `diary`, `PnL`, `Collateral` |
| `derivus/service.py`, `derivus_mcp/server.py` | the HTTP verbs and the same verbs as tools |

Tests named below are in `tests/test_spine*.py`, `test_diary.py`, `test_pnl.py`,
`test_collateral.py` and `test_position_scaling.py`, on real homes with faults injected as data; a
rule marked **Held by** goes red under that test if it is broken.

## How it fits {#how-it-fits}

Four mechanisms carry all of it. Whatever a desk, a controller or a credit officer asks is one of
them or a composition of them, so state a need in these four before adding a fifth.

- **Facts.** An event a seat files through a verb and the hub, the single writer, appends: a
  booking, a print, a declaration, an approval, a close. Each names who filed it, is chained to the
  one before and is never edited; a correction is another fact.
- **Blobs.** Whatever has content - terms, a market's values, a file a job names, a job, a result -
  is stored once under its hash and cited by it.
- **Folds.** Every view is a fold of the facts up to a point in the record: a position, a P&L, what
  stands - the latest declaration of a name there. Nothing derived is stored as truth, and the point
  is the citation, so nothing is priced against an older declaration by choice.
- **The engine.** A function of a job document and its market: the record compiles the document
  ([`compiled_job`](#the-plan)), the engine prices it, the result is filed by address.

[The Spine in Motion](../animations/spine_in_motion.html) animates the whole of it, from the hub
minting its home to the folds producing the day's P&L: play it here or open it full-page.

<iframe src="../../animations/spine_in_motion.html" title="The Spine in Motion" loading="lazy"
        style="width:100%;height:860px;border:1px solid var(--md-default-fg-color--lightest);border-radius:6px"></iframe>

A `fill` says who booked what, against whom and where, so one fold has two views: by portfolio it
is the book, where risk and P&L are owned; by agreement it is the credit view, the netting set an
exposure is priced on. The market a run reads is what stands, and a job loads the same on any
context, so the hub's close runs the job a desk runs on its own box
([Architecture](architecture.md#market-data-context-job)). Seats, the portfolio tree, tiers and
close times are a bank's declarations, never code. What is unbuilt is under [Open](#open).

## The package and its dependency {#the-package}

`derivus_spine` imports the standard library and `cryptography` (the `enterprise` extra) and never
the engine, `cryptography` only where a key seals, opens, signs or is minted (`seal.py`): every
module the service reads the record's rules through imports with the standard library alone, so a
desk installed without the extra still reads a day by the record's one rule
(`derivus_spine.verbs.day`, which `service.read_day` reads). Only `derivus/spine.py` imports the
package, lazily, so `import derivus` never needs the extra.
`DV_SPINE_HOME` selects the spine home, read per call; if unset, the desk's own home (`dv_home`:
`DV_HOME`, or `~/.derivus` where that is unset) is the spine home where it holds `log/` and
`blobs/`, so one folder is the environment. Every served book (`service.open_book`) records
— when no home is configured, `open_book` mints one in the desk's home, and `service.Book`
refuses to start without a configured home. A home the desk
owns and no capabilities document governs acts, where `DV_SPINE_ACTOR` names no seat, as the seat
it was minted under, on every start.
Only stateless `--no-book` legacy mode (`/execute`, `/validate`, `/schema`, `/results/*`) runs with
no home configured, where lanes are inert and it never falls back to the CLI's default home.
**Held by**
`test_spine_imports.py::test_the_spine_imports_nothing_but_the_standard_library_and_cryptography`,
`::test_the_record_s_rules_import_with_the_standard_library_alone`,
`::test_one_module_under_derivus_imports_the_spine_and_it_is_the_seam`,
`test_spine_engine.py::test_with_no_spine_home_the_edge_is_the_edge_it_always_was`,
`test_spine_follows.py::test_scratch_seeds_a_writable_local_prefix_with_local_admin_and_one_home_detection`,
`test_service.py::test_a_desk_naming_no_home_records_in_its_default_home_on_every_start`.

`Context` has nine delegators (`book`, `amend`, `apply_lifecycle`, `transition`, `declare_market`,
`declare_close`, `approve`, `reject`, `pin_result`) that hand the spine engine-canonical bytes.
`spine.writing()` holds a process lock for one act, so threads queue rather than meet `WriterBusy`.
A `SpineRefusal` leaves as `SpineRefused`, a `ValueError`, so a 422 carries the library's sentence
and its kind (`SpineRefused.code`): `not_granted` for a `CapabilityDenied`, `no_actor` for an act
no seat signs, `refused` otherwise, which a refusal the service respells keeps. A configured home
that is not one (`HomeMissing`) is the exception: its sentence names a folder of the service's disk
and the command that sets the home up, which are its operator's, so the service logs it and a desk
reads `spine.UNMINTED` on every verb, the queue's submission and a book read alike. **Held by**
`test_spine_engine.py::test_a_configured_home_that_is_not_a_home_refuses_by_name`.

### The CLI {#the-cli}

`DV_Spine` works on `--home`, else `DV_SPINE_HOME`, else `~/.derivus_spine`; a refusal exits 1.

| verb | what it does |
| --- | --- |
| `init` | mint a home: keys, the genesis facts, the first checkpoint |
| `verify [--chain-only]` | `verify_home`, entitled or keyless |
| `checkpoint`, `status` | sign the head; print it, and whether bodies open |
| `follow <url> [--once] [--verify] [--interval] [--blobs] [--actor]` | pull a hub's frames into a replica |
| `oracle [--script] [--against] [--diary] [--pnl]` | the fifteen invariants; exit 1 where one failed |
| `seed [--at] [--out]` | mint the folds' seeds at an official close |
| `scratch <source> [--at] [--actor]` | seed a writable local scratch home from a prefix of `<source>`, unioning its blobs read-only |
| `enroll`, `grant`, `rewrap`, `name`, `whoami` | seats, capabilities, key wraps, display names, token check |
| `declare`, `policy`, `portfolio` | declare a policy, report those in force, declare a node |
| `file --name --kind --path` | declare a market data file or a calendar a job names, by its bytes |

## The truth layer is files {#the-truth-layer}

```
DV_SPINE_HOME/
  .writer.lock                            the writer's claim
  log/segment-00000001.jsonl              frames, one fsync per append, rolled past 64 MiB
  blobs/ab/cd/<sha256>                    content-addressed, write-once (blobs/tmp/ is scratch)
  keys/                                   blind.key, class_firm.key, checkpoint_signing.key, checkpoint_verify.key
  keys/seats/<sha256(subject)[:16]>.key   a seat's private key where the hub minted it
  names.json                              display names, outside the log
  index.json                              the head, offsets and tags at the last checkpoint: derivable, deletable
  seeds/<projector>-<version>-<lsn>.json  a fold cached at a close: derivable, deletable
```

A replica is `log/` and `blobs/` alone. A blob put fsyncs a scratch file, `os.replace`s it onto
its address and fsyncs the directory on POSIX (Windows has no directory handle). A newly rolled
segment's directory entry is not fsynced, so a power loss just after a roll can lose its name. No
fact cites a blob not on the platter; a blob no longer hashing to its address refuses on read; a
colliding put refuses rather than dedups; and nothing deletes - a blob class shrinks only through a
logged `retention_declared`. **Held by** `test_spine_store.py`,
`test_spine.py::test_an_event_citing_an_absent_blob_does_not_append`,
`::test_a_cited_blob_that_went_quietly_is_caught_by_the_manifest`.

## Hashes and sealing {#hashes}

A frame is an envelope of exactly twelve fields over a sealed body. `content_hash` rides inside the
body, a plaintext hash in a public envelope being a dictionary oracle for low-entropy bodies; the
envelope carries a keyed `idempotency_tag` [@rfc2104] instead, and `event_hash` is over the
ciphertext so a keyless replica re-derives every link. "JCS" is RFC 8785 [@rfc8785] as `canon.py`
emits it; "engine form" is `json.dumps(obj, sort_keys=True, separators=(',', ':'),
cls=CustomJsonEncoder)` in UTF-8 (`derivus.content_hash`), which an RFC 8785 library does not
reproduce. SHA-256 is FIPS 180-4 [@fips180-4]; digests are lowercase hex.

| value | bytes | function |
| --- | --- | --- |
| `content_hash` (inside the body) | JCS of `{actor, body, book, effective_time, type, version}` | SHA-256 |
| `idempotency_tag` (envelope) | the same JCS bytes | HMAC-SHA256 under `keys/blind.key` |
| `body` (envelope, base64) | plaintext: JCS of `{content_hash, payload}`; AAD: JCS of the nine fields `actor, book, effective_time, entitlement_class, event_type, event_version, idempotency_tag, prev_hash, record_time` | AES-256-GCM under `keys/class_firm.key`, fresh random 12-byte nonce; stored as `nonce ‖ ciphertext ‖ 16-byte tag` |
| `ciphertext_hash` (recomputed, not stored) | the base64-decoded `body` | SHA-256 |
| `event_hash` | JCS of `{ciphertext_hash, idempotency_tag, prev_hash, record_time}`; genesis `prev_hash` is sixty-four zeros | SHA-256 |
| a `checkpoint`'s `signature` | JCS of `{event_hash, lsn}` | Ed25519 under `keys/checkpoint_signing.key` |
| a blob's address | the blob's bytes as stored | SHA-256 |
| `cashflow_key`, `ticket`, `fill_key`, a policy or capabilities blob, a seed's `state_hash` | JCS of the object | SHA-256 |
| an instrument's address (`fill.instrument`, `amendment`), an agreement's `terms`, `plan_hash`, `values_hash`, a run's job, values and result blobs | engine form | SHA-256 |

The forms compose because a blob is named by the SHA-256 of the bytes it is handed: `values_hash`
and the stored values vector's address are one number, and so are a declared file's blob and the
digest a run reads it under in `Stats['Files']`.

The vendored canonicaliser is held to the RFC's vectors; the trap is ECMAScript number spelling
(`repr` writes `1e+16` where ES writes `10000000000000000`). Keys sort by UTF-16 code unit. An
integer past 2^53, a non-finite float and a lone surrogate refuse, having no single JSON spelling;
a float at or past 2^53 becomes an integer literal, so a re-parse passes `log.parse_number` as
`parse_int`. **Held by** `test_spine_canon.py`.

Through the AAD no envelope field moves without the body refusing to open, and the interior
binding catches an insider who reseals a payload. Random 96-bit nonces under one key are bounded to
2^32 invocations by NIST SP 800-38D §8.3 [@nist-sp800-38d]; the class key is never rotated and
nothing counts its invocations. One entitlement class exists (`vocabulary.classify`), so a second
desk's walls are a classification decision. Deleting `class_firm.key` crypto-shreds: the chain
verifies, no body opens. **Held by**
`test_spine.py::test_a_doctored_envelope_field_breaks_the_seal_the_chain_alone_would_miss`,
`::test_a_re_forged_tail_frame_is_caught_by_the_interior_binding`,
`::test_destroying_the_class_key_leaves_the_chain_green_and_the_bodies_gone`.

## The writer {#the-writer}

The first `append` locks `.writer.lock` exclusively and re-reads the head, since two writers would
assign one LSN twice; reading never claims, so a replica is never locked out. `SpineLog.append`
then runs in this order, so no refusal lands any part of the fact:

1. the vocabulary, the actor, the book, a `portfolio` outside the envelope's book, the time format;
2. authorisation: a refused seat lands a `capability_denied`, then raises; a capabilities
   declaration is parsed here, while the operator can still fix it;
3. `record_time`, the canonical tuple, `content_hash`, the tag;
4. a tag already held: the stored body decrypted and byte-compared - equal coalesces onto its LSN,
   different raises `CollisionRefusal`;
5. every cited blob present (`BLOB_FIELDS`); seal, `event_hash`, pending blobs put, one fsynced line.

`effective_time` is the caller's or null, never the writer's clock, because the tuple contains it:
a retry is the same fact only if arrival is not part of it. A null reads as of `record_time`.
**Held by** `test_spine.py::test_a_second_writer_is_refused_rather_than_left_to_corrupt_the_home`,
`::test_a_retry_that_says_nothing_about_when_is_still_the_same_fact`,
`::test_a_duplicate_tag_over_different_bytes_is_refused_by_name`.

The vocabulary is closed, in five parts by who speaks: trading facts, custody, provenance
(`run_completed`, `result_pinned`, `quote_filed`), reference (the paper) and the writer's
`capability_denied`; bodies are closed at the field level except `policy_declared`. `knocked_out`
does not exist: a knock is a fold, and storing one would be a second truth about the barrier.
`SpineLog.own`, the one ungated path, stamps the reserved actor `writer` on denials, attested runs,
snapshots and an automatic tier's approval; no seat files the first three or takes that name.
**Held by** `test_spine.py::test_the_vocabulary_is_closed_and_its_bodies_are_shaped`,
`test_spine_capability.py::test_the_writers_own_voice_is_no_seat_and_files_only_its_own`.

The torn tail is the one repair, made on every open: the newline is a write's last byte, so an
unparseable unterminated last line of the last segment was interrupted and is truncated, while an
unparseable line anywhere else the open reads was altered and raises `ChainBroken`, so the repair
cannot roll a log back past its checkpoints. Opens scan without the claim, so a reader opening
mid-append could truncate that append's bytes; no gate covers that interleaving. **Held by**
`test_spine.py::test_a_torn_final_line_is_truncated_and_the_next_append_chains_onto_the_head`,
`::test_a_terminated_line_that_will_not_parse_is_a_broken_chain_not_a_torn_tail`.

Where a checkpoint lands, the writer puts the head, the byte offset of every LSN, each segment's
first LSN and the tag index in `index.json` beside `log/` (`INDEX`), and an open restores them and
reads only the lines past them, paying for the frames since the last checkpoint, whose cadence is
the deployment's. The index is derived and verified like a [seed](#folds): its state must hash to
the stamp on its first line and its head must be the frame this log holds at the offset it names,
so one from another history, one left ahead of a log restored behind it, or one edited costs the
open its full scan and is never read. A line altered behind it is met not by an open but by
`verify_home`, which re-derives every line off the platter. **Held by**
`test_spine.py::test_a_line_altered_behind_the_index_is_refused_by_verification_not_by_the_open`,
`::test_an_index_of_another_history_behind_its_log_or_edited_is_rebuilt_never_trusted`,
`::test_an_open_from_the_index_answers_what_streaming_every_line_answers`.

## Checkpoints and verification {#verification}

Genesis writes the admin grant, the break-glass grant, the verifying key as a policy blob, and a
checkpoint. A `checkpoint` signs the head before it [@rfc8032] and verifies against the key in the
log, not `keys/`, so a copy holding no secret asserts authenticity; each verifies under the latest
`checkpoint_verifying_key` at or before it, so a rotation breaks no history. Only `init` and
`DV_Spine checkpoint` sign. **Held by**
`test_spine.py::test_the_verifying_key_comes_out_of_the_log_and_not_out_of_the_keys_directory`,
`::test_the_verifying_key_is_pinned_by_lsn_so_a_rotation_reads_both_sides`.

`verify_home` entitled checks the chain and every seal, binding, tag (where `blind.key` is present),
checkpoint and cited blob; chain-only checks the chain over ciphertext and reports checkpoints `not
assessed`, never a zero read as a count. Both refuse a thirteenth frame field, which no hash covers.

### Trust limits {#trust-limits}

| property | holds | does not hold |
| --- | --- | --- |
| Chain integrity | every `event_hash` recomputes and links, keyless | against anyone who can rewrite the whole home |
| Checkpoint authenticity | each verifies under the key in force at its LSN | a rotation is trusted on an intact chain; nothing asks that the previous key signed it |
| Tamper-evidence against the hub | against a genesis hash and key obtained out of band, or an agreeing replica | on the hub alone: its signing key is in its home, so write access re-signs a rewritten history |
| Signed history | up to a replica's last checkpoint | past it: chained, unsigned |
| Idempotency tags | recomputed where `blind.key` is present | elsewhere |
| Time | `record_time` is the hub's clock | no external timestamp or anchor; `DV_Spine status` prints the head to publish |
| Read revocation | a revoked seat gets no new wrap | forward-only: it keeps what its wrap opened; no class-key rotation exists |
| Who acted | with a key set, the verified token's subject | with none, the stated `actor` - attribution, not authentication; CORS admits any origin unless `--origin` narrows it |
| Confidentiality | bodies are sealed | envelopes go to any caller `/spine/frames` admits; it asks for no seat |

### What a replay tuple pins {#replay}

`(plan_hash, values_hash, engine_version, seed, quasi_seed)`. The two hashes cover the files a job
names by what they hold - a market data file's sections and its calendar in the plan, the file's
values in `values_hash` - so the tuple pins their content, never their path, and the digests of
the files a run read ride beside it rather than in it ([below](#lanes)); a replay reads a declared
file's bytes off the store ([Markets](#markets)).
`seed` is the `Random_Seed` a job states, null where it states none, a base valuation, a SIMM and
an SA-CCR declaring none; `quasi_seed` is the `Quasi_Seed` every calculation declares, its default where the
job states none (`spine.replay_seeds`). Neither is in `plan_hash`. **Held by**
`test_spine_engine.py::test_a_standing_run_attests_at_birth_and_the_other_lanes_mint_nothing`.
`engine_version` is the hand-set `derivus/_version.py`; no commit, torch or CUDA version or device
is recorded; and `Deterministic_Kernels` defaults to `No` (`Yes` calls
`torch.use_deterministic_algorithms(True, warn_only=True)`, which warns rather than refuses).
Bit-equality on replay is to be expected only on one build, stack and device, and for a GPU
gradient only under `Yes`; elsewhere a tolerance policy decides.

## Identity, capabilities and custody {#identity}

**Identity.** `identity.verify_id_token` checks an OIDC ID token [@openid] against a JWKS
[@rfc7519] handed in as data, refusing `none` and every HMAC before a key is selected, so the
alg-confusion forgery is unrepresentable, and holding `azp` so a co-audienced client cannot replay
its token. It answers `sub`; display names live in `names.json`, outside the chain. **Held by**
`test_spine_identity.py`.

Naming a key set (`DV_SPINE_JWKS`, with `DV_SPINE_ISSUER` and `DV_SPINE_AUDIENCE`) makes every request but the doorbell
carry a token, its subject set in the request's context by an async dependency (a sync one would
set a thread-pool copy). `spine.reader` answers that subject, refusing another name, else the stated
name, for a read and an act alike; `spine.actor` reads it, else, with no capabilities document, `DV_SPINE_ACTOR`; under one, an unnamed act refuses
rather than file a name nobody chose. **Held by**
`test_spine_engine.py::test_a_bearer_token_names_the_seat_and_nothing_else_does`,
`::test_a_read_naming_a_seat_its_token_does_not_prove_is_refused`. The web client signs every
request it sends (`web/src/api.ts`), and asks a file the service answers - the served job, a table
whole, a quote sheet - the same way, saving it under the name the answer gives (`saveFile`): a
link carries no token. **Held by** `web/scripts/desk_check.mjs`.

**Capabilities.** A canonical blob under the reserved name `capabilities`, each declaration a
complete replacement, folded at an LSN so "could X do Y in March" replays: `{"grants": [{subject,
verb, book}], "read": [{subject, class}], "verbs": {act: verb}}`. Nine verbs, none implying
another, each demanded by these acts under the vocabulary's map:

| verb | files |
| --- | --- |
| `validate` | nothing: work the queue admits |
| `book` | `fill`, `amendment`, `election`, `quote_filed` |
| `approve` | `approval`, `rejection` |
| `mark` | `market_written` (at its book), `market_declared`, `official_close_declared`, `fixing_observed`, `determination`, `file_declared`, `result_pinned` |
| `document` | `entity_declared`, `agreement_declared`, `policy_declared` of the credit `limits` |
| `settle` | `status_transition` paying: `settled` moving no money, a `payment`, a `premium` or a `fee` |
| `confirm` | `status_transition` matching a trade: `confirmed` |
| `collateral` | `status_transition` moving `collateral` or `margin` under an agreement |
| `admin` | `policy_declared` of every other policy, `portfolio_declared`, `retention_declared`, `rehash_declared`, `checkpoint`, `seat_enrolled`, `key_wrapped` |

A type missing from the map demands `admin`, so a forgotten entry costs governance, not an open
write. A transition is one type and three acts, read off its body (`capability.act_of`): a
`confirmed` status, money held under paper by its kind, `collateral` or `margin`, else a payment.
So a seat granted `settle` alone is refused a confirmation with the denial naming `confirm`, and
so for each pair - the separation of duties, which no grant implying another would keep. The
`lifecycle` fold keeps the two apart as well: a subject's `confirmed` stands under
`confirmations` and every other status a payment or a premium moves under `transitions`, so
neither seat's filing replaces the other's. **Held by**
`test_spine_verbs.py::test_confirm_and_settle_states_never_overwrite_each_other`.

A policy declaration is `admin`'s but one: the credit limits, read off its body as the act
`limits` (`capability.NARROWS`), demand `document`, so the seat that keeps the paper sets the
limits on the entities it declares and administers nothing else, every other policy, the
capabilities document among them, staying `admin`'s. A map declared before the vocabulary
narrowed an act out of its type does not name it and judges it as that type (`capability.demanded`),
so a home moves the limits to `document` at its next capabilities declaration and the oracle reads
a limit declared before that under `admin`. **Held by**
`test_spine_engine.py::test_the_seat_keeping_the_paper_declares_the_credit_limits_and_no_other_policy`.

**What the service asks where nothing is filed.** Three writes change what the book prices or
pays and append no event, so the service asks their verb itself (`spine.entitled`):
`POST /paths` and each beat of the scheduled tick ask `mark`, the beat of the hub's own seat
filing as `terminal_tick`, the act `POST /book/bloomberg` names; `POST /book/settlements` asks
`settle` over the book.
`POST /book/close` asks, over the firm and before it compiles anything, the verb its
declaration demands under the map in force, `mark` unless a document moves the act. The close and the
settlement file read the diary as the hub compiles it (`hub_diary`), so neither seat needs
`validate`. A tick the hub's seat may not mark submits nothing: the cadence warns once a beat,
naming the seat that can grant it, and beats on. **Held by**
`test_spine_engine.py::test_a_path_save_asks_mark_over_the_book`,
`::test_a_close_asks_mark_over_the_firm_before_its_verdict_and_never_validate`,
`::test_a_settlement_file_asks_settle_over_the_book_and_never_validate`,
`::test_a_tick_the_hub_may_not_mark_is_refused_and_the_cadence_lives`.

**What a refused seat is told.** A refusal speaks to someone at a desk. A seat without the grant
an act asks reads one sentence, whoever turns it away (`log.DENIED`): the seat, the verb, the
node, what did not happen, who puts it right (`log.UNGRANTED`, a seat holding `admin` over the
node) and, once it lands, the LSN its denial stands at (`log.RECORDED`). **Held by**
`test_spine_engine.py::test_under_a_document_the_queue_asks_before_the_executor_does`,
`test_service.py::test_the_market_is_the_marking_seats_on_a_recorded_desk`.

A seat that holds the verb an act demands at no node at all is told so before anything its
request names is read - the ticket, the quote, the deal or the subject of a settlement - in the
act's own words as the seat view says them at the book (`service.seated`, `spine.nowhere`,
`WHO_DOES`), its denial landed at the book served: signing or refusing a ticket, booking,
amending, accepting a quote, recording a settlement, a confirmation, collateral or margin, filing
a print, an election or a ruling, and declaring the close. Striking the settlement file is not
seated: it files no fact the map names, and asks `settle` over the book before it reads the request.
A seat holding the verb somewhere is judged where the act lands; a request naming no
seat, and one under no readable capabilities document, meet the act's own refusals. **Held by**
`test_mcp.py::test_a_seat_holding_an_act_s_verb_nowhere_is_told_so_before_what_it_named`,
`test_spine_engine.py::test_a_strip_row_names_the_trade_who_did_it_and_what_it_opens`,
`test_spine_game.py::test_every_red_objective_fails_and_is_readable_in_the_record`.

No sentence the service, the record or a quote's notes can say names a route, a query string, an
install line or an MCP tool: it says what did not happen and who puts it right - a seat holding a
verb, or whoever runs the desk. One naming a command line, a flag, a variable or a folder of the
home, or printing a path on the service's own disk (`SERVER_PATHS`), is listed with its reason
(`OPERATOR_SECOND`): no seat at a desk meets it. The words are one list,
`tests/fixtures/operator_words.json`, every MCP tool but the one a desk word names among them,
which the web's gate reads too, and no string or markup text a screen can show says any of them.
**Held by**
`test_service.py::test_no_sentence_a_desk_reads_names_a_route_and_an_operators_part_is_listed`,
`test_mcp.py::test_every_tool_is_registered_and_carries_its_contract`,
`web/scripts/words_check.mjs`.

`verbs` is the map in force, the verb each act demands. A declaration is stored with the
vocabulary's verb for every act it does not move, governance staying `admin`, so the map in force
at an LSN is the one of the day it was declared, and a vocabulary moving an act moves a home at its
next declaration; a document stored without a map reads the vocabulary's. Its one read is `capability.verb_for(event_type, body, document)`: the writer's
hook asks it under the document in force at the head, the oracle's seat invariant under the one in
force at each frame, so an old frame is judged by the map of its day, and the worklist narrows
each list by the verb its clearing act demands (`spine.demands`). `GET /book/seat` answers that
map as `demands` beside the nodes the seat holds each verb at - `*` over the firm, and an empty
list where it holds it nowhere - and as `firm` the acts of it judged
at the firm whatever node performs them (`capability.FIRM_TYPES`), a narrower act by the type it
narrows (`capability.NARROWS`). While no capabilities document is in force every verb reads `*`
and `capabilities` says that no seat is held to one, in the sentence `DV_Spine init` reports
(`capability.UNGOVERNED`); a seat never reads a verb as null. To a seat holding over the firm the
verb declaring a policy demands, `ungranted` names each act clearing a list of the worklist
(`service.WORKLIST`) that no grant of the document in force reaches where the record judges it
(`capability.scope_of`): an act on a trade at the grant's own node, a settlement, confirmation,
call or official run at the book, the firm's own facts at the firm. A `mark` granted over a node
marks no book and records no fixing, so both are named; what no seat can clear is a line on the
admin's screen beside its
grants (`MayHere` in `web/src/components/Desk.tsx`) before anything waits on it; it is empty to
every other seat and while no document is in force. **Held by**
`tests/test_spine_engine.py::test_a_seat_reads_what_it_may_do_and_where`,
`::test_a_mint_and_the_seat_view_say_the_same_of_a_home_no_policy_holds`. A screen holds a control by the
service's verdict on the act it performs (`may`, read by `heldBack` in `web/src/state.ts`) at its
node, computing none of its own: a node the answer does not name is offered, the act judged when
it is sent. The line saying what a tab's seat may do names an act held at the book and granted
under it under each node the answer grants it at (`mayUnder`, held by
`web/scripts/desk_check.mjs`), so a seat booking in one portfolio is not told booking is not for
it. An
acceptance files a quote and its fill, so its control is held where either is (`acceptHeld`).
What the client asks of its own accord that the queue admits as a what-if, the risk read and the
describe of the document on screen, waits on the seat's grants and is never sent for a seat held
from one (`runHeld`), whose ask would be refused and file a denial. A describe is of one document
and leaves when the book moves, so none outlives the book it was asked of; the header counts the
live book's trades and the netting sets they sit in off `GET /book/status`, the count the tools
give, never what the engine parsed (`tradesText` in `web/src/desk.ts`, held by
`web/scripts/desk_check.mjs`).
`may` answers the verdict itself, act -> node -> null where the record admits the act there and
else, in the act's own words, that this seat does not do it and the verb a seat that does holds
over that node, the firm for `*` and for an act judged at the firm (`service.who_does`, off the
label `/schema` serves for it) - the record's own denial left to the act, which names its remedy;
the worklist says why a seat may not sign in the same words, and the client spells no reason of
its own (`web/scripts/terms_check.mjs`). The verdict is the record's
(`spine.may`): the writer's (`SpineLog.denied`) for each act the
map has a seat's verb do, the queue's (`spine.admission`) for each run it admits (`RUNS`), at
the book, each node declared or holding a position, and each node above one; and each write of
the market by its name (`MARKET_WRITES`, which `marking` reads) at the node it is judged at,
the book served (`written`), the firm keyed `*` where none is. `sees` is null where the seat is
shown the whole book (`spine.reaches` there), else the nodes whose positions it is shown.
**Held by** `test_spine_engine.py::test_a_seat_reads_what_it_may_do_and_where`,
`::test_a_seat_reads_at_each_node_whether_it_may_act_and_who_does`,
`test_service.py::test_the_market_is_the_marking_seats_on_a_recorded_desk`,
`web/scripts/desk_check.mjs`,
`test_spine_verbs.py::test_the_back_office_is_three_seats_and_none_of_them_does_anothers_work`,
`test_spine_capability.py::test_every_verb_bearing_type_refuses_an_unscoped_actor_and_records_the_refusal`,
`::test_a_capabilities_document_that_cannot_be_evaluated_does_not_land`,
`test_spine_oracle.py::test_a_confirmation_under_a_seat_that_only_settles_is_named`,
`::test_a_confirmation_filed_under_the_map_of_its_day_reads_inside_its_seat`,
`test_pnl.py::test_the_worklist_names_what_waits_and_each_row_leaves_when_its_fact_lands`.

A grant's `book` is a node reaching every path below it: `BANK/FX` covers `BANK/FX/Options`, not
`BANK/FXO` or `BANK`. `capability.scope_of`, shared by writer and oracle, judges the firm's own
facts (policies, markets, prints, runs, the paper, custody) at the firm, which only `*` reaches; a
fill, restrike, election, quote or verdict at its `portfolio`; a declared node at its parent; else
the book. **Held by**
`test_spine_capability.py::test_a_grant_at_a_node_reaches_every_path_under_it_and_nothing_beside_it`,
`test_spine_oracle.py::test_the_firms_own_facts_are_judged_at_the_firm_whatever_their_envelope_names`.

An act on an instrument - a restrike, an election - is judged where its positions sit:
the deepest node holding every position in it under the book (`capability.judged_at`), read off
the positions fold and never stated by a caller. `spine.amend` and `spine.apply_lifecycle` file
that node as the body's `portfolio`, and the oracle names a frame judged narrower than what it
moved. An election of an instrument the record holds no position in, and one whose body names no
node, is judged at its book. Each position `GET /book/positions` answers names that node
(`judged_at`, `spine.standing`), null where nothing of its terms is held; the web client holds a
trade's amend at it. **Held by**
`test_spine_engine.py::test_an_election_is_judged_where_its_position_sits`,
`::test_a_declared_tree_is_where_a_book_books_and_a_restrike_is_judged`,
`test_spine_oracle.py::test_an_election_is_judged_at_the_node_its_body_names_and_else_at_its_book`,
`::test_a_restrike_judged_narrower_than_what_it_moved_is_named`.

!!! warning "Enforcement activates by declaration"
    With no capabilities document in force every append and queued job is admitted; once one
    stands, every verb asks it. Break-glass is gated from genesis instead, because a recovery a
    missing declaration opened to anyone would be no recovery. **Held by**
    `test_spine_capability.py::test_a_fresh_home_enforces_nothing_and_writes_exactly_as_increment_one_did`,
    `::test_the_break_glass_handle_is_gated_from_event_one_and_not_by_declaration`.

A document whose blob was altered or lost folds to `UNREADABLE` instead of raising, since a raise
inside the writer's hook would take the recovery with it: every verb refuses and break-glass still
answers, restoring admin until the next declaration by it or an admin over `*`. A node admin
replaces the document only where every grant it moves sits under its nodes and the `read` rows, each
a key to every body, and the map, the firm's, are unchanged (`capability.declarable`). **Held by**
`test_spine_capability.py::test_a_doctored_policy_blob_folds_to_unreadable_and_break_glass_walks_out_of_it`,
`::test_a_node_admin_declares_only_what_its_nodes_reach`.

**Custody.** The class key is wrapped to each `read` seat's X25519 [@rfc7748] key by ephemeral
ECDH, HKDF [@rfc5869] and AES-GCM with `{class, subject}` as AAD, so a misfiled wrap will not open.
`rewrap` is idempotent, `custody.materialize` entitles a replica without overwriting a key, and a
declared escrow key recovers the class key after a shred; `enroll --public-key` keeps a seat's
private key off the hub. **Held by** `test_spine_custody.py`.

## Lanes and attestation {#lanes}

A run is recorded if and only if a fact will cite it. `telemetry` (a tick) and `curiosity` (a
what-if, `/execute`'s default) mint nothing; `standing` mints `run_completed` in the writer's voice
with the replay tuple and the job, values and result, and `files`, the sha256 of each file its job
named as the load read it - the run's `Stats['Files']`, null where it named none - beside the tuple
and not in it, the two hashes already covering what the files hold; a pin files its claim's the
same way. Content addressing dedupes numbers, not standing: a standing run whose numbers exist
still attests, one coalescing onto a run in flight is promoted in `ComputeExecutor.submit`, and one
whose attestation is refused fails rather than serve an unbacked citation. It posts its document,
a `plan_id` naming only a parse. **Held by**
`test_spine_engine.py::test_a_synthetic_tick_sequence_mints_nothing_and_the_absence_is_asserted`,
`::test_a_standing_run_that_coalesces_onto_one_in_flight_is_attested_when_it_lands`,
`::test_an_attestation_the_record_refuses_fails_the_run_it_was_for`,
`::test_a_run_says_the_files_it_read_and_replays_to_the_byte`.

`pin_result` promotes a tuple this hub did not witness through an injected `executor`, the record
being unable to import the engine: a cache hit on a matching `run_completed`, bit-equality, or
`policy.compare`. The fold never reads `result_pinned`, so a promotion is never evidence for the
next, and the spine admits no tolerance of its own: a home declaring none pins nothing. **Held by**
`test_spine_verbs.py::test_a_pin_never_bootstraps_itself_off_another_pin`,
`::test_a_home_that_declared_no_tolerance_policy_pins_nothing_at_all`.

## Folds, seeds and fixings {#folds}

A projector is `initial`, `apply`, `rows` and the types it `reads`; `fold` opens only those bodies,
and rows are sorted canonical JSON, so a golden replay is a byte comparison. The fifteen:
`positions` (net per instrument × agreement × portfolio, clips under each ticket), `costs`, `cash`,
`lifecycle` (prints under `(index, date, source)`, elections, statuses), `markets`, `files`,
`attestations`, `decisions`, `quotes`, `denials`, `blotter`, `entities`, `agreements`,
`portfolios`, and `activity`, the strip, which opens no body so a keyless replica shows every LSN.

A keyed row stands by the as-of key `(effective_time, lsn)`, so a backdated restatement does not win
by arriving last, and what it beat stays readable; a second administrator's print is a second row. A
knock is read off the fold (`projections.knocked`), never filed. **Held by**
`test_spine_projections.py::test_every_projector_replays_to_its_committed_golden`,
`::test_a_republished_print_supersedes_by_as_of_key_and_the_first_is_still_read`.

A keyed declaration - a market name, a close under its market and day, a file, an entity, an
agreement, a quote, a print, a subject's state, a movement under its reference, a policy document
(the capabilities document and the escrow key among them, read off the `decisions` fold) and a
seat's key - takes effect when it returns to earlier content. `verbs.restated` files it over what
its own reader has standing under the key: the content in force declared again restates that body,
which the writer coalesces, and anything else names the declaration it replaced (`supersedes`). A
file, an entity and an agreement are restated so on every declaration. The rest are filed by
`verbs.keyed` as offered, at the cost of one tag lookup, and restated only where the log already
holds that very fact (`SpineLog.held`) - the one case the writer would coalesce a return onto an
older LSN - so the fold that finds what stands runs only then. With no effective time, a late retry
of an earlier content arriving after a later one is such a return. An amendment is filed the same
way over the fact that last moved its terms (`verbs.moved`), so terms restruck, restruck back and
restruck again are three facts and the position follows each. A confirmation is filed over the
later of the confirmation standing under its clip's key and the fill or restrike that clip was last
ticketed by (`verbs.confirmed_over`), so a trade confirmed, restruck and confirmed again in the
same words is two confirmations, the second clearing its row of the worklist, and those words said
once more are one. **Held by**
`test_spine_verbs.py::test_terms_amended_back_and_amended_again_move_the_position_each_time`,
`test_spine_engine.py::test_a_trade_restruck_back_and_restruck_again_stands_where_the_file_has_it`,
`::test_a_restrike_is_a_trade_and_the_position_reads_its_ticket`,
`test_spine_verbs.py::test_a_keyed_declaration_returned_to_earlier_content_is_a_new_fact_in_force`,
`test_spine_capability.py::test_an_earlier_document_restored_by_grant_revokes_what_the_one_it_replaced_granted`,
`test_spine_custody.py::test_a_seat_key_or_an_escrow_key_restored_is_the_key_in_force_and_its_wrap_opens`,
`test_spine_projections.py::test_restatements_filed_naming_nothing_they_replaced_still_read`.

**Seeds.** A seed is a fold's `(lsn, state)` written at an official close, where the desk agrees
what the day was, carrying the close's event hash, projector, version and state hash; one from
another home or version, torn, or edited refuses by name. `DV_Spine seed` mints all but the strip,
whose state is its history; readers start at the newest seed in `DV_SPINE_SEEDS` (else `seeds/`). A
projector bumps its `version` when rows change, so an old seed refuses. **Held by**
`test_spine_projections.py::test_a_seeded_fold_is_the_from_genesis_fold_byte_for_byte`,
`::test_a_projector_one_version_on_folds_the_same_bodies_and_a_seed_is_verified_not_trusted`.

`spine.advancing` advances each projector's `(lsn, state)` pair, kept by the served book
(`service.Book.folds`), so a booking pays for the events since the last, not the whole history;
pairs are keyed on the genesis hash, so a re-minted home is another record, and a copied home is
served with its own. **Held by**
`test_spine_engine.py::test_a_home_re_minted_where_the_last_one_stood_is_a_different_record`,
`::test_a_home_copied_from_another_is_its_own_record`.

`fixings_at` resolves prints by the source order the `fixings` policy declares per index, the first
source holding a print winning. Single prints (with optional OHLC `low`/`high` bounds) and bulk
print sheets (`file_prints`, citing a content-addressed blob) all land as `fixing_observed` facts
and fold through one `Lifecycle._observe` path. A sheet is keyed as a print is, by the cells it
states: filed again after a correction replaced it, it is a new fact and stands again.
`archive_at` / `spine.archive` materialises that
fold over a date window (layering `official_close_declared` closes) as a content-addressed table and
Excel-indexed DataFrame (`Config.load_archive_frame`). With no policy nothing resolves; under one,
an index asked for and not ordered refuses - a fixing nobody vouched for is not one a plan may use -
and one not asked for is left alone. **Held by**
`test_spine_projections.py::test_a_fixing_with_no_declared_source_refuses_and_the_order_is_the_authority`,
`test_unified_fixings.py::test_bulk_prints_bars_and_single_corrections_share_one_fold`,
`test_unified_fixings.py::test_a_print_sheet_returning_to_earlier_content_stands_again`,
`test_unified_fixings.py::test_archive_materialises_prints_and_official_closes_into_calibration_frame`.

## The plan as a fold {#the-plan}

`spine.compiled_job(document, lsn, strict, runs)` is the job a plan hashes: the document plus what
the record holds. `/execute`, `/prepare`, the diary, the marks and every valuing read compile first,
so a plan named once is the plan that runs and an auditor recompiles from what was printed.
**Held by** `test_spine_engine.py::test_the_plan_compiles_from_the_fold_rather_than_from_what_was_typed`.

Every write of a compile lands inside the deal tree, bar the book's credit run's calculation, which
it replaces rather than edits, so it copies `Calc.Deals` alone: the compiled job shares its market
with the document it was handed, which it leaves as read, and a caller that edits the job copies
the level it writes at, as `service.xva_document` and `service.consolidated_risk` do. **Held by**
`test_spine_engine.py::test_a_compile_copies_the_deal_tree_alone_and_loads_a_market_only_for_collateral_held`,
`test_service.py::test_a_set_s_xva_job_shares_the_book_s_market_and_writes_none_of_the_book`,
`::test_the_consolidated_risk_writes_nothing_on_the_document_it_values`.

- **Nets.** Each node the record holds a position in is written at its net over the agreement's
  set by `spine.scaled`: declared `sized` fields multiplied, a negative net taken as the mirror (a
  declared `side` flipped, else sizes signed). A swaption's underlying is its terms, never flipped.
  A zero net or a repeated node is ignored, not removed, so resolved paths stay valid. A block
  stating none of its amounts refuses rather than price one unit, and a structure held whole is one
  instrument, so a position in its leg too refuses. The risk answer shares each node's mark among
  the positions on it (`per_position`, `marked_positions`): `unit` the mark per unit of the terms
  as written, the P&L's own share of an amount among positions netting to it (`PnL.per_unit`),
  and `value` that times the position's quantity, both null at a net of nothing. **Held by**
  `test_spine_engine.py::test_the_book_prices_every_position_at_its_net`, `test_position_scaling.py`,
  `test_spine_engine.py::test_a_position_reads_its_own_share_of_its_deals_mark`.
- **Observations.** Where a type declares `observes` (`schema.OBSERVES`), `compiled_job` emits the
  resolved prints on or before the base date as static `Fixings.<index>` price factors
  (`riskfactors.Fixings`, `Values` declared `bind='value'`) in `ExplicitMarketData['Price Factors']`
  rather than mutating the deal's tables: booked deals stay untouched, daily prints move
  `values_hash` alone while leaving `plan_hash` constant, two deals on one index share one factor.
  Only a pair and a `Compo` cross are named against the market's base currency, so the compile of
  a book observing neither reads no market.
  `Deal.prints` is the one lookup of a deal's level on a day (an FX pair's the ratio of its legs'
  prints, a `Compo` payoff's the share's times the exchange rate its type's `compo` pair names,
  `schema.index_named`), and a deal carries the days it observes and no level: an option's expiry
  print is read through it where its compile reads its other factors (`instruments.expiry_fixing`)
  and by SA-CCR (`SACCR.underlying`, `SACCR.mean`); a discrete barrier's monitoring days on or
  before the base date are folded on their prints (`instruments.resolve_discrete_barrier`), a print
  at or past the barrier a crossing, and the diary's barrier rows read them (`Diary._barrier_rows`);
  an Asian's or an average price swap's `[day, weight]` samples behind the base date are fixed at
  theirs (`Deal.levels`, `Deal.sampled`); and so are a range accrual's observation days, an
  autocall's fixing days - the past coupons' windows read first, in order, so a note its history
  called is expired whatever printed after - and the fixings of a TARF's, an accumulator's and an
  extendable forward's `[fixing, settlement]` rows, those settling on or after the base date
  compiled as the strip its pricer walks and those settled before it as its history (`Deal.strip`),
  an extendable's fixings after its first recorded No never having fixed. A day that has fixed
  with no print refuses by name (`Deal.unprinted`), naming the deal, the day and the factor. A rate
  reset - a swap's, a cap's or floor's, an FRA's, a floating cashflow list's, its `Resets` rows
  `[fixing, rate start, rate end, year fraction]`, and a floating deposit's - reads the print dated
  its fixing day, in percent, through `Deal.fixed`, which both reset builders ask
  (`utils.TensorCashFlows.make_reset`) for a fixing on or before the base date: one on it with no
  print is forecast, and one behind it with none is fixed at 0% with a warning in `Deal.unprinted`'s
  sentence, its row in `Resets.unstated`, a print of 0.0 being a rate of 0% known. An autocall
  swap's floating period begun before the base date pays the amount its own `Autocall_Floating`
  states. An equity swaplet list's and an equity swap leg's start and end fixings read the share's
  print for their day (`Deal.levels`, handed to `utils.TensorCashFlows.equity_swaplet`): one behind
  the base date refuses by name where none is filed, and one on it reads its print where one is
  filed and the spot where not; a `Compo` level is the share's print times the exchange rate's, the
  list's `compo` pair `Equity_Currency` over `Currency` and the leg's `Currency` over
  `Payoff_Currency`. An inflation list's reference date on or before the base date reads its
  index's print for that day where one is filed, in place of the index lagged and interpolated
  from it, and the index where none is (`utils.TensorCashFlows.index`). A floating energy leg's and
  an energy option's samples behind the base date read their reference price's print dated their
  sample day, refused by name where none is (`utils.TensorCashFlows.energy`), and SA-CCR's average
  of an energy option reads the same prints. A barrier
  a print knocks in is the option it became, announced in the diary under the booked deal. A plain
  floating-rate coupon whose resets are all known is determined in `Diary._payment_rows`. A plan is
  `strict` and refuses an unordered index; a read names it on the row. **Held by**
  `test_spine_engine.py::test_a_print_dated_after_the_base_date_is_left_standing`,
  `test_diary.py::test_a_cross_is_the_ratio_of_its_legs_prints_and_waits_for_both`,
  `test_diary.py::test_every_fixing_names_the_index_its_type_declares`,
  `test_unified_fixings.py::test_fixings_factor_keeps_plan_hash_constant_and_prices_all_families_bit_identical`,
  `test_unified_fixings.py::test_a_print_is_the_level_a_deal_reads`,
  `test_unified_fixings.py::test_a_past_sample_or_fixing_nobody_printed_is_refused_by_name`,
  `test_interest_rate_prices.py::test_a_reset_fixed_by_the_base_date_reads_its_index_print`,
  `test_interest_rate_prices.py::test_a_print_of_zero_is_a_known_rate_of_zero_and_determines_its_coupon`,
  `test_rate_leg_conventions.py::test_a_floating_deposit_reads_its_index_print_for_a_period_begun`,
  `test_autocall_json.py::test_the_swap_leg_pays_what_it_declares_and_settles_on_its_own_rows`,
  `test_diary.py::test_a_print_the_record_holds_is_the_level_and_moves_the_mark_by_hand`,
  `test_diary.py::test_a_divisor_printing_zero_fixes_no_level`,
  `test_fx_tarf_json.py::test_a_fixing_whose_date_has_passed_with_no_print_is_refused_by_name`,
  `test_fx_tarf_json.py::test_a_fixing_observed_but_not_settled_banks_its_own_settlement`,
  `test_fx_accumulator_json.py::test_a_settled_fixing_beyond_the_barrier_kills_the_deal`,
  `test_fx_range_accrual_json.py::test_known_fixings_count_exactly_and_an_unprinted_one_refuses_by_name`,
  `test_extendable_forward_json.py::test_a_terminated_rolling_deal_needs_no_fabricated_lifecycle`,
  `test_autocall_json.py::test_a_note_a_past_print_called_is_expired_and_left_out`,
  `test_autocall_json.py::test_a_put_or_a_window_the_fixings_do_not_carry_refuses_by_name`,
  `test_option_settlement_json.py::test_expired_before_the_base_date_the_payoff_is_on_the_print_and_a_missing_one_refuses`,
  `test_saccr.py::test_an_fx_option_at_or_past_its_expiry_is_its_deltas_limit`,
  `test_saccr.py::test_an_asian_option_takes_its_delta_on_its_averages_current_value`,
  `test_barrier_fold_json.py::test_a_monitoring_date_by_the_base_date_with_no_print_refuses_by_name`,
  `test_barrier_fold_json.py::test_a_knocked_out_barrier_pays_its_rebate_on_the_crossing_date`,
  `test_compo_analytic_pricers.py::test_a_seasoned_compo_asian_samples_the_share_s_print_times_the_exchange_rate_s`,
  `test_compo_analytic_pricers.py::test_a_compo_barrier_folds_on_the_share_s_print_times_the_exchange_rate_s`,
  `test_unified_fixings.py::test_a_print_is_the_price_an_equity_swap_leg_fixes_at`,
  `test_compo_analytic_pricers.py::test_a_compo_and_a_quanto_price_return_swap_are_their_forwards_at_each_end`,
  `test_inflation_list.py::test_a_reference_date_is_read_off_the_index_and_a_printed_level_as_printed`,
  `test_energy_leg_fx.py::test_an_energy_option_its_realised_part_already_past_the_strike_is_its_forward_less_the_strike`,
  `test_saccr.py::test_an_energy_option_takes_its_delta_on_its_averages_current_value`,
  `test_unified_fixings.py::test_a_barrier_a_print_knocks_in_announces_the_vanilla_it_became`,
  `test_service.py::test_a_new_named_file_is_a_new_run_and_the_request_parses_neither`.
- **Deal tree & paper (`spine.hydrate_deals`).** For a recorded book, `Calc.Deals.Deals.Children`
  is composed purely from the record's folds: one `NettingCollateralSet` per agreement holding an
  open position (sorted by agreement id), carrying the standing `agreement_declared` terms at the
  compile's LSN, and under each its open positions in `(first_fill.lsn, instrument)` order scaled
  to their net quantities. Restating an agreement updates the projected book file automatically on
  the next read (`Book._project`), while a job compiled at an earlier LSN still prices the earlier
  paper. **Held by**
  `test_spine_engine.py::test_the_book_file_is_a_pure_projection_of_the_record`,
  `::test_a_corrected_agreement_is_the_paper_every_run_prices_from_the_event_that_recorded_it`.
- **Collateral balances**, for a run that reads one: [Collateral](#collateral).
- **The calculation**, for the served book's own credit run (`official`): the `calculation`
  policy's block over the document's own, the one write outside the deal tree
  ([the official calculation](#official-calculation)).

**The job a result ran.** The book file is not what an official run prices, so the job is handed
out by the result's id: `GET /results/{result_id}/job` (`service.result_job`, and the MCP's
`fetch_table` naming the table `job`) answers each job document a valuation or a credit charge
asked of the book, or one netting set's XVA recalc, loaded - kept when the run is queued
(`Job.ran`), compiled as it ran, the policy's block and the record's balances written in - each
standing alone (`service.standalone`): the market data file it names read in under its own block
entry by entry as a load merges one (`service.merged_section`) and named no more, the calendar
still named. Loaded alone into the engine it prices the result's numbers to the bit, on one build,
stack and device ([replay](#replay)). The answer is declared as `service.ResultJob`. The jobs are
held while the service runs; a job a seat posts whole is its own document. **Held by**
`test_spine_engine.py::test_the_job_a_result_ran_is_handed_out_whole_and_prices_its_numbers_alone`.

## The diary, projection and the close {#the-diary}

`spine.diary` runs the `Diary` calculation, reading what it bound through `utils.walk_schedules`
(the binding's own walk) and each amount through `pricing.fixed_payments` (the pricer's own line),
so the two cannot disagree. An amount resets will fix reads `amount: null`, never 0.0, a
settlement file saying zero being a wrong payment. What a deal settles without a schedule is
declared on its fields (`settles=schema.Cash(...)`); monitoring days are never payments. A
cash-settled option waits for its expiry fixing and its payoff; a cashflow list held to an
`Investment_Horizon` pays and fixes to that day and, where it pays after it, is closed out there
on its `Settlement` leg at a null amount the market decides; an unreadable deal is an
`unreadable` row. A deal settling in its children's place (`Deal.settles_children`, a price swap)
announces its own settlement at the amount the market decides, and its children only the fixings
they need to its last day, no payment and nothing after. A deal asks one fixing per named index
per day: where two of its reset schedules observe the same rate on the same day - a TARF's or an
accumulator's pricer grid over its fixing and settlement days beside its fixings alone - the
schedule observing fewer days lists it (`Diary._deal_rows`), every row the fixings' own; a cross
still asks each of its two legs, and a `Compo` the share and its exchange rate's legs. A row
carries its deal's `reference`,
its `deal_path` and the `netting_set` it
sits in, and takes the instrument booked at that path (`service.booked_instruments`), references
not being unique in a book: two live deals under one reference are two instruments, each row keyed
under its own, and a deal its history resolved (`became`) is read at its node's path. A row's key,
`cashflow_key(instrument, leg, kind, date)`, uses the date, since positions renumber as paid rows
drop. The record's answer (`service.answered`) adds the `agreement` the row's set is where the
record declares it - what a settlement of the row names - so one instrument under two agreements
is two rows under one key, each settled by a payment naming its own agreement once one against
the key names any.
**Held by** `test_diary.py::test_every_payment_the_diary_announces_is_the_run_s_own_cashflow`,
`::test_a_floating_amount_is_null_and_the_exporter_refuses_it_by_name`,
`::test_an_option_waits_for_its_fixing_and_its_settlement`,
`::test_a_derived_key_is_the_same_key_thirty_days_later`,
`::test_two_live_deals_under_one_reference_are_two_instruments_each_settled_on_its_own_key`,
`::test_a_barrier_its_history_knocked_in_is_read_as_the_vanilla_it_became`,
`test_pnl.py::test_a_payment_is_shared_within_the_agreement_it_names`,
`test_bond_holding_json.py::test_the_diary_of_a_holding_pays_to_its_horizon_and_settles_there_and_nothing_after`,
`test_price_swap_json.py::test_the_diary_announces_one_settlement_on_the_maturity_and_of_the_children_their_fixings_to_it`,
`test_diary.py::test_a_rate_observed_once_on_a_day_is_one_fixing`,
`test_compo_analytic_pricers.py::test_a_compo_barrier_folds_on_the_share_s_print_times_the_exchange_rate_s`.

The service compiles the book's diary on what it reads of the `Calculation` (`Diary.READS`: the base
date and the reporting currency, `service.diary_document`), at the record's nets and prints, on the
request thread (`service.diary_of`), and `service.diary_etag` stamps that compile and the prints it
states (`Fixings.*`), so a fill moving a net or a print moving a level moves the diary and the
settlement file read off it while the file's deals stand still, a tick moves nothing, and a
field only a valuation reads - a `Greeks` setting the engine refuses - neither refuses the diary
and the positions read off it nor moves its cache; a run of the book answers that refusal. A read
handing the etag it read the book at - the diary, the close, its check, the settlement file and
the XVA rows' `overdue` - is answered off that etag and where the record stands
(`spine.platter`), compiling nothing where neither moved, and never once either has.
**Held by**
`test_diary.py::test_a_diary_kept_for_a_book_is_never_served_once_its_text_or_its_record_moved`,
`::test_a_fill_moving_a_net_moves_the_diary_and_the_settlement_file`,
`::test_a_print_the_market_moves_is_another_diary`,
`::test_the_diary_never_runs_on_the_poll_path`,
`test_pnl.py::test_the_positions_compile_on_what_the_diary_reads_of_a_calculation_the_engine_refuses`.

**Premiums.** The book's diary also announces what its fills paid or received
(`service.announced`, `spine.premiums`): one `premium` row per fill of the book whose
consideration moves money - its quantity times its price not nothing - and whose own ticket stands,
its consideration from the bank's side - minus the quantity times the price - in the
`currency` the fill states, null on a fill stating none, due on the fill's `value_date`, keyed
`cashflow_key(instrument, execution_reference, 'premium', value_date)`. A priced fill stating no
value date is due on no day, its `reason` naming it, so no close names it; a fill with no price,
a price of nothing or no units announces none, and nor does one whose ticket the decisions fold
reads rejected (`spine.status_of`): a rejected trade stands, and instructs no payment. The
worklist lists a premium due by the book's day among its payments, the close names it unsettled
as it does a payment, the settlement file instructs it beside the day's payments, and a `premium`
settlement against its key settles it as a payment's settles a payment ([cash](#pnl)). The P&L
never reads these rows - its diary is the marks jobs' compile (`window_payments`) - so the
consideration is counted once, under `premiums` at the fill, and a premium settlement is no
payment it reads.
**Held by**
`test_diary.py::test_a_premium_is_due_on_its_value_date_until_a_premium_settles_it_into_cash`,
`::test_a_premium_with_no_value_date_is_due_on_no_day_and_one_with_no_price_is_none`,
`::test_a_fill_moving_no_money_or_under_a_rejected_ticket_instructs_no_premium`,
`test_pnl.py::test_a_premium_announced_and_settled_moves_no_figure_of_the_p_and_l`,
`test_mcp.py::test_a_booking_s_value_date_reaches_the_record_and_the_diary_announces_its_premium`,
`test_diary.py::test_a_premium_keeps_its_fill_s_currency_when_the_book_s_is_restated`.

The served book file is a pure projection of the record: `Book._project` re-hydrates
`Calc.Deals.Deals.Children` from `spine.hydrate_deals` whenever `spine.platter()` moves (or the
file text changes on disk), writing no `Spine` pin into `book.json`. A fill appended on the record
appears immediately on the next read, another book's fills never appear here, an amendment replaces
in place, and an offsetting fill netting to zero removes the node cleanly. **Held by**
`test_spine_engine.py::test_the_book_file_is_a_pure_projection_of_the_record`,
`::test_a_recorded_desk_refuses_file_delete_take_on_and_undeclared_agreement`,
`test_service.py::test_a_booking_into_one_set_leaves_another_set_s_xva_run_where_it_was`.

A close is legal when nothing that determines a value waits by its day (`service.close_verdict`,
its `outstanding`): a fixing nobody printed, an expiry vesting a choice nobody elected - one a
fixing determines holds nothing, its fixing and payment rows carrying it - or any `unreadable`
row. The verdict is taken over the diary of the one document the close is struck on, read once.
Money a party has not paid holds no close - it is carried, aged and shown: every payment and
premium due by the day and not settled, wholly or in part, is named under `unsettled` with what
is `outstanding` of it and its `age` in days from its due date to the day asked, and stays there,
on the worklist's `payments` and in every later day's settlement file until what is outstanding
has moved. A deal the compile left out is judged as what its history made it, so a barrier its
prints knocked out owes its rebate and nothing after. `GET /book/close/check?date=` answers that,
and `POST /book/close` refuses an illegal day
with nothing appended, naming what each row waits on in the sentence the worklist reads a payment
by (`service.waiting_on`) and the verb a seat holds to file it; a second close for a day
supersedes the first. The check names the `market` a close of the day is declared on - read
through the declaration's own owner (`service.official_market`), the one designated for `pnl` and
`official` where none is - and the `close` standing there: its position, the latest where the day
was declared again, blank where none stands, whether it is `marked` and whether it `owes` its marks
(`service.owes_marks`), which the Back Office's close panel says beside the control that declares
the day again (`closeMarks` in `web/src/spine.ts`); the XVA and P&L screens read `owes` too, a book
holding nothing owing no marks (`unmarked` in `web/src/client.ts`). The panel declares a day only
once asked again in words - the day, the market it lands on, what the check lists outstanding and
unsettled - and marks a close that owes its marks through the route the chat's tool takes
(`POST /book/marks`, `postMarks` in `web/src/api.ts`), a seat that may not run it told who may
(`CloseCheck` in `web/src/views/BackOfficeView.tsx`). **Held by**
`test_pnl.py::test_a_close_over_a_book_holding_nothing_owes_no_marks_until_it_holds_something`,
`::test_the_close_check_reads_the_close_on_the_market_the_declaration_lands_it`,
`web/scripts/client_check.mjs`,
`web/scripts/spine_check.mjs`. A close naming no market is
declared on the one the `tiers` policy designates for `pnl`, which the marks and the P&L read - a
desk has one official close - and on `official` where it designates none. `POST /book/settlements`
takes only `due_before`, a file being struck for a day, on the market the `tiers` policy
designates, so pointing it elsewhere is unrepresentable, and a home designating nothing, or a name
nothing stands under, is refused before anything is compiled. It instructs every payment and
premium due by that day that is not settled, at what it still owes (`spine.owed`) - a row part
paid at what is outstanding - totalled by currency, each row naming the `kind` its settlement is
filed under; a premium due on no day is never instructed.

Nothing unpaid drops off when the day closes. The compile reads a live deal's schedule from the
book's day on, so each official close carries what it leaves unpaid (`service.carrying`):
`POST /book/close` files the rows `unsettled` names, as the diary announced them, in a blob its
declaration cites (`unsettled`, `verbs.declare_close`). The diary announces every row of the latest
close on the desk's official market (`service.official_market`, `spine.carried`, `service.announced`)
that neither the compile nor the premiums announce, under its own key and due date, aged by the day
asked, instructed for what is outstanding, settled by a filing against its key, and in the XVA
view's `overdue`, until a later close finds it settled and carries it no further.
**Held by** `test_diary.py::test_the_close_check_is_the_catch_up_rule`,
`::test_a_live_deal_s_unpaid_payment_stays_on_the_diary_after_its_day_until_it_is_settled`,
`::test_an_unpaid_premium_holds_no_close_and_is_carried_aged_and_shown_to_credit`,
`::test_a_barrier_its_prints_knocked_out_owes_its_rebate_and_nothing_after`,
`::test_an_expiry_that_vests_a_choice_blocks_a_close_until_somebody_elects`,
`::test_a_cash_settled_expiry_never_vests_a_choice`,
`::test_a_close_is_declared_only_on_a_day_the_check_calls_legal`,
`::test_a_close_refused_names_what_each_row_waits_on_and_the_seat_that_files_it`,
`::test_the_settlement_file_is_struck_on_the_market_the_record_designates`,
`test_pnl.py::test_a_premium_announced_and_settled_moves_no_figure_of_the_p_and_l`,
`::test_a_close_naming_no_market_is_declared_on_the_market_the_p_and_l_reads`.

## The record's readers on the desk {#readers}

`GET /book/status` and `GET /book/risk` are polled, so each answer is kept on the served book
(`Book.polls`, one entry per read) under `service.poll_key`, read before anything is parsed or
opened: the text's hash
and the book it names (`Book.named`), the service's own files a read names with their
modification time and size - the XVA file for the status, keyed only once a clock tick has passed
since its last write - `spine.platter`, and today. A file the book names is a read-only input: a
new market is a new file the text names, a remap through `POST /paths`, which opens the book
anew, or an event on the record, so no key reads a named file. `spine.platter` is the
home and the size of each log segment: a segment is appended to and never rewritten, so it moves
exactly when a frame lands and costs no open. A poll with nothing moved is a lookup
(`service.polled`), and an answer is kept only where its key still stands once it is worked out.
The risk asks admission before either of its two levels on every poll, and keeps its second level,
the hash of its `Calc` (`service.risk_etag`), so a frame that moves none of it runs
nothing. The status's
`spine.paper` is the LSN of the last entity or agreement declaration standing (`spine.papered`):
what a client holding the paper re-reads it on, the web client its entities and agreements
(`paperOwed` in `web/src/state.ts`), a booking moving its holdings alone. Its `close`, beside
`paper`, is the market the `tiers` policy designates for the P&L, null where none is, and whether
an official close `stands` declared on it (`service.spine_block`), and whether the book is
`marked` on it for its own base day (`service.pnl_marks`, read only where a close stands) and
whether the close standing for that day `owes` its marks (`service.owes_marks`), never over a book
holding nothing: what a read of a marked close needs, as fields, so a client tells "no close
stands" and "not marked" without reading a refusal's words. `tolerance` says whether the tolerance
policy names an epsilon for the P&L (`spine.tolerances`, `oracle.PNL`); where it names none the
P&L screen lists it among what the set-up lacks, the act that declares it and the service's word
on who may (`untolerated` in `web/src/client.ts`), and no default epsilon stands in.
`GET /book/xva` keeps its answer under the same key over the XVA file's stamp (`service.xva_view`),
so a poll with nothing moved parses no file, each set's `recalc` read beside it off the queue
(`ComputeExecutor.xva_pending`), which a book served anew still reads: the rows, and
`funding`, the two curves a recalc asked
now would fund its FVA at (`service.funded`), read through `spine.official_calculation` as the run
reads them, a null for one the calculation does not state. The view does not go down with the
policy: where the record refuses that calculation the rows answer as ever and `funding` carries two
nulls beside `refused`, the sentence in the list a write's refusal answers. Its `limits` are the
[credit limits](#credit-limits) held against those same rows: what they read of the record
(`service.credit_limits`) is kept under the key, and each sum is of the rows the answer carries,
so a restated limit reads at the next poll and nothing runs. A row's `moved` says where its run
priced a book other than the one standing (`service.moved_since`): the plan a recalc asked now would
run, composed over the book's official compile, is not the one the row names - the day it ran on
beside the book's where its profile starts on another, and else that the book has been written
since, or in the refusal's words that this is not known where the book refuses a credit run - and
nothing runs for it; the XVA table and the chat say it beside the numbers, and every other read
repeating a run's numbers carries it too, `/book/status`'s `xva` rows and a set's exposure profile
(`XvaProfile`). It compares the job's
hash, so a write leaving every value as it was still counts, and reads no file the job names: a
row's `values_hash` is the digests of those files, a read-only input, and the market and date the
book states over them are in its `plan_hash`. A row is the set's last close-of-business credit run,
`never run` until one is filed; the XVA tab says which seats may ask for one (`runHeld`), gives a
seat that may a control asking for every set on a second press, and reads the view again when a run
lands, the status carrying each set's last run (`xvaClock` in `web/src/state.ts`). A recalc says of
each set in words whether it runs now or stands on an earlier run of the same inputs, off the status
the queue answers for the set's content address (`service.RECALC_SAID`, each set's `run` in
`RecalcQueued`, which
`test_spine_engine.py::test_every_xva_answer_carries_what_its_declaration_names` holds the answer
to), and the XVA table says
under a run's age that it priced the book as it stands where `moved` is blank and no trade was
booked since (`standsText`). The web client
says what the next run funds at beside every FVA it shows - the XVA table, a client's rows, a credit
charge - off that answer alone (`fundedAt` in `web/src/client.ts`), and each credit limit on its
entity's row and page and under a credit charge: the limit, the usage of the sets run, the headroom
where every set has run, a flag where it is breached, and for a charge the usage without the trade
ahead of the usage with it (`limitRead`). The sets left out of the usage, those run on a book that
has moved and the entities a parent's covers are counted under the limit's declared keys
(`unrun`, `stale`, `clients`), each read through `Term`, so the key's sentence says what it counts.
A client's readiness names each limit it draws on and whose it is, its own or one an entity above
it holds (`CreditLimit.clients`), and says as a note, never a want, that none covers it; an entity
holding a limit over entities under it with no agreement of its own is that group's holder and
asks for no agreement or credit curve (`groupLimit`).
Who may act is the service's sentence on any screen (`clearsNone`, `heldBack`), and where a close is
declared names the act by its declared label (`declaredOn`). A set a row answers `never run` is
among what the XVA table has a credit officer act on whatever is booked under it (`wrongWith`), so
the table says nothing is to act on only where every set's run is done. Each row's `trades`,
`waiting` and `rejected` are what stands under its set on the record, what waits on a second seat
and what stands on a rejected ticket, counted off the positions' own tickets for every seat alike
(`service.tickets_under`), never the positions a seat is shown; a waiting or rejected trade is
flagged to every seat on its set's trades and among what is wrong, the waiting one a seat's to act
on only where its worklist lists one under the set waiting on it to sign (`may` null) and the
rejected one where one waits on it to close, who does said where none waits on it by the `may` of
a row it is shown and nothing where it is shown none (`wrongWith`), and where nothing is to act
on the table counts
the sets booked, those with a run that is done and the trades waiting (`nothingWrong`). **Held by**
`web/scripts/paper_check.mjs`, `web/scripts/client_check.mjs`, `web/scripts/terms_check.mjs`,
`test_spine_engine.py::test_the_xva_read_counts_each_set_s_trades_and_those_waiting_for_every_seat`,
`web/scripts/spine_check.mjs`,
`test_spine_engine.py::test_the_xva_view_names_the_curves_a_credit_run_would_fund_at_and_keeps_the_answer`,
`::test_the_xva_view_answers_its_rows_while_the_policy_in_force_cannot_be_read`,
`::test_the_limits_are_kept_under_the_poll_s_key_and_a_restated_one_is_read_at_once`,
`test_service.py::test_a_status_poll_with_nothing_moved_is_a_lookup_and_all_it_reads_is_in_its_key`,
`::test_an_xva_poll_with_nothing_moved_is_a_lookup_and_a_row_landing_is_read_at_once`,
`::test_a_row_run_on_another_market_or_day_than_the_book_stands_on_says_so`,
`::test_a_booking_into_one_set_leaves_another_set_s_xva_run_where_it_was`,
`::test_the_xva_projection_is_a_mosaic_a_partial_recalc_moves_one_row_of`,
`test_spine_engine.py::test_a_status_poll_is_answered_anew_once_the_record_moves_and_the_paper_has_its_own_stamp`,
`::test_the_status_says_which_market_the_p_and_l_reads_and_whether_a_close_stands_on_it`,
`test_pnl.py::test_a_close_over_a_book_holding_nothing_owes_no_marks_until_it_holds_something`,
`test_spine_engine.py::test_a_risk_poll_with_nothing_moved_is_a_lookup_and_a_frame_that_moves_no_number_runs_nothing`,
`::test_the_consolidated_risk_and_the_explain_ask_the_queue_s_question`,
`::test_a_recalc_in_flight_is_read_while_the_desk_remaps_where_it_reads_its_files`.

Credit sees what a client has not paid: each row of `GET /book/xva` carries `overdue`
(`service.overdue`), what that set's client owes the bank past its due date on the book's day -
every row the close names `unsettled` at an age of a day or more whose outstanding money the bank
receives, `amounts` by currency and `days` the oldest age - shown beside the exposure and the
limit usage and added to neither. It reads the book's diary without waiting on the one worker
(`service.diary_of`), so it is null until that compile has landed, and is kept under the book's
poll key once read. **Held by**
`test_diary.py::test_an_unpaid_premium_holds_no_close_and_is_carried_aged_and_shown_to_credit`.

`GET /book/activity` is the strip: with `?since=` the oldest rows after it, the cursor the last
delivered, so a capped walk loses nothing, and a `since` that is no position of nought or more is
refused by name there and on `GET /spine/frames` (`service.read_lsn`, **Held by**
`test_service.py::test_a_position_below_nought_is_refused_by_both_reads_that_walk_the_record`).
The status's `head_lsn` (`service.spine_block`) is
where the log stands, and the web's beat asks the strip for a page on its first paint and after it
only where that head moved from the cursor it holds - from the cursor where the head stands past
it, from the start where it fell below it, the rows past it dropped (`stripFrom`, `readRecord` in
`web/src/spine.ts`) - so a beat with nothing moved reads no log. A client's and a trade's history
are read the same way (`useRecordRows` in `web/src/state.ts`), keyed on the seat asking and, for a
trade, the book's text its path is read against (`recordKey`): each question's rows are held with
its cursor, a moved
head reads on from the cursor and appends, and another question starts from nothing (`readOn` in
`web/src/trade.ts`). **Held by** `web/scripts/spine_check.mjs`, `web/scripts/trade_check.mjs`,
`test_spine_engine.py::test_a_status_poll_is_answered_anew_once_the_record_moves_and_the_paper_has_its_own_stamp`.
The fold reads envelopes alone; the service opens the
bodies of the page it answers (`told`), so each row's `summary` names the trade and client, the
agreement or the entity it is about (a filing of the credit limits its act's declared words and
what it moved, below), `by` says who did it - the seat a denial refused, the tier
an automatic signature came from - and `deal_path`, `agreement` and `entity` are what it opens, a
restruck deal opening the terms the file holds now.
`GET /book/worklist` lists what waits on somebody that the asking seat is shown, `seat` null
where none was named. Its lists are declared once (`service.WORKLIST`): each with the acts that
clear a row of it, the first the one a row is judged on, and the words a screen heads it with and
counts its rows in, served beside them as `lists` in the order a screen reads them, so no screen
spells a list, its act or its words. **An open item is owned by the act that clears it**, and
ownership is declared nowhere else: a list holds every row the seat READS (`spine.visible` and
`service.sighted` asked no verb, a close where it reads the book), and each row says in `may`
whether this seat clears it - null where it may perform the list's first act where the record
judges that act (`spine.may` at `capability.scope_of`: a ticket's verdict or close-out where the
ticket books, `service.filed_at`; a settlement, a confirmation or a call at the book; a run at the
book), else the act's own sentence naming the verb a seat that does holds there, as
`GET /book/seat` says it (`service.who_does`) - the grants read once for every list. A pending
ticket the seat's grant lets it sign says after that its tier's four eyes (`tiers.refuses`), so a
maker reads its own ticket waiting on a checker, never as its to sign. `counts` is the rows whose
`may` is null - what waits on THIS seat, which the banner counts - and a list cut to its newest
rows keeps this seat's own before another's. A box with no capabilities policy, and a read no seat
signs, answer every row `may` null. The collateral calls alone stay cut by the verb that clears
them (`service.collateral_calls`): read for every seat reading an agreement's positions they cost
each reader the close's P&L. What a close of the book's day waits on is a list too,
`outstanding`: the rows its check names (`service.close_verdict` over the same diary as the
payments), a fixing no declared source printed, a choice nobody elected and a deal nobody can
read, each judged on the act its kind names (`service.CLEARED_BY`) - a print over the firm, an
election or an amendment where the trade is held. The close panel keeps reading the check, and
says beside each row it names who files it, off the worklist's own row for it (`openItems` in
`web/src/spine.ts`), so the two never count apart. Each row is keyed by what its clearing fact is
filed against, a call's naming the kinds of money it settles as (`settles_as`, the record's
`HELD`), and a ticket's
row naming its trade, booker,
tier, booked price and the tier's sentence for why it waits. A fill's confirmation is one of two
declared states filed against its key under the act of confirming (`verbs.CONFIRMATION`):
`confirmed`, or `disputed` with the `reason` the client's confirmation differs, refused by name
without one; the later stands (`spine.confirmation`, off the `lifecycle` fold), so a confirmation
clears a dispute. A clip nothing was filed against since its ticket is `unconfirmed`, its row
saying where a restrike overtook the match it had; a disputed one is listed apart under
`disputed` with its reason; each position and ticket of `GET /book/positions` says the same as its
`confirmation`, which the Blotter shows. A subject cut short is refused naming where the whole key
is read (`verbs.WHOLE_KEY`). Each position's ticket says what it `does` to the position
(`spine.DOES`): books it, adds to it, reduces it, closes it out or restrikes it. **Held by**
`test_spine_engine.py::test_a_signer_reads_the_rejected_trade_it_may_not_close_and_a_close_out_says_so`,
`test_pnl.py::test_a_collateral_call_is_read_on_a_marked_close_and_settled_as_a_movement`,
`test_pnl.py::test_a_disputed_confirmation_says_why_to_the_seat_that_confirms_and_the_seat_that_booked`,
`test_spine_engine.py::test_a_page_walks_the_record_forward_one_event_at_a_time`,
`::test_a_strip_row_names_the_trade_who_did_it_and_what_it_opens`,
`::test_the_strip_says_a_limits_filing_in_its_act_s_words`,
`::test_a_client_s_history_holds_the_collateral_settled_under_its_agreement`,
`::test_the_worklist_names_each_ticket_and_the_seat_it_waits_on`,
`test_pnl.py::test_the_worklist_names_what_waits_and_each_row_leaves_when_its_fact_lands`,
`test_diary.py::test_a_close_refused_names_what_each_row_waits_on_and_the_seat_that_files_it`,
`web/scripts/spine_check.mjs`.

What two statements of terms differ on has one owner, `service.moved_fields`: each term read as
its type declares it - a container's terms by their dotted path through it
(`Credit_Support_Amounts.Minimum_Posted`), a term not stated as its declared default, a table of
no rows (`'null'` or `[]`) as nothing - and a path its caller names never a change. A restrike's
row on the strip carries what it moved (`changed`, `service.restrike`), each term with what it read
and reads, its sentence naming them with their two values where they are few and saying no term
moved where the two read alike. **Held by**
`test_spine_engine.py::test_two_statements_of_terms_differ_on_what_they_read_differently`,
`::test_a_restrike_row_says_what_it_moved`,
`::test_the_first_booking_under_a_declared_agreement_brings_its_set`.
A restatement of an agreement says what it changed by the same owner (`service.agreement_moved`),
each set of terms read as paper says it (`spine.paper`) and the terms the service fills
(`service.AGREEMENT_FILLED`) never a change: `POST /book/agreements` answers `changed`, each term
the declaration moved of the terms in force, none on a first declaration (`AgreementDeclared`);
its row on the strip carries the same, its sentence naming the terms with their two values where
they are few; and each agreement `GET /book/agreements` answers carries what its declaration moved
of the one it restated (`changed`, beside its `lsn` and `supersedes_lsn`), which the Paper
workspace shows under the agreement (`MovedTerms` in `web/src/components/Record.tsx`, a trade's
history showing a restrike's by it too). **Held by**
`test_spine_engine.py::test_a_restated_agreement_says_what_it_moved_wherever_it_is_read`.

The web client reads the worklist ONCE per head and seat into its store (`worklistAt` keys both),
and the banner, the Back Office and the approval queue count from that one answer. The Back
Office workspace (`web/src/views/BackOfficeView.tsx`) is the seat that signs, pays, confirms and
posts, and draws every list the worklist declares (`lists`), in its order, under its title: the
`pending` tickets whose `may` is null with approve and refuse-with-a-reason, the rest read only
beside the row's `may`, why this seat does not sign them, then each other list - the acts that
clear it each a chip of its declared label apart from the title (`Clears`) - every row beside the
control of the act that clears it where the Back Office files that act (`Clearing`), a row the
seat does not clear read only beside its `may` - said once where every row of the list says it
(`heldOnce` in `web/src/spine.ts`) - and a list holding only other seats' rows saying so in its
head rather than counting them as this seat's (`listHead`), a
fill to confirm offering `disputed` with its reason beside `confirmed`, a trade's row reading its
trade's ticket line as the Tickets list does (`ticketWords` in
`web/src/trade.ts`) and its reference opening the trade's page, and every row its whole key to
copy, with the day's close check and the close behind its verdict; the banner counts and lists
only what waits on this seat, each list in the words `lists` declares, disputes apart
(`worklistLine` in `web/src/spine.ts`). A list the seat clears at no node (every `may` of its one
act refused) counts nothing, every row of it read beside why, and says so once in the service's
sentence at the book (`clearsNone`), and so do the close card
and the Paper workspace's entity and agreement forms, a seat that may not declare them told which
verb does over the firm; the client builds no sentence of its own. A list of rows held for one
reason says it once, each row's control keeping the sentence on its hover alone (`Gated`'s
`repeated`): the tickets, each list the back office clears, and the amend beside each agreement
on Paper and on a client's page. Each payment
row (`Clearing` in `web/src/views/BackOfficeView.tsx`) says what the worklist states of it - what
it still owes and how long past due (`WorkRow.amount`, `WorkRow.age`, the age in words `pastDue`
in `web/src/desk.ts`), and the hold over one the bank pays, its reason, since when and the
seat that filed it (`WorkRow.held`) - and the XVA table says beside each set what its client
owes the bank overdue as its row states it, added into nothing (`XvaRow.overdue`, its amounts
each in its currency by
`amountsText` in `web/src/client.ts`). A ticket's paper is its agreement, the document it is and
its collateral, an agreement the record never declared said so, and only its name while the
agreements are still being read (`paperLine` in `web/src/client.ts`). Under the head of the
`payments` list, every seat that reads the book reads the week ahead off the diary
(`GET /book/diary` due on or before `weekAhead` in `web/src/spine.ts`, its rows still to move
`coming`): each row's day, which way the money moves and how much, its client, its trade and a
hold over it, as the diary's row states them (`Coming`); the list's own rows and acts stay the
settling seat's. Below it a seat that may strike the day's settlement file (`settlement_export`,
`settle` over the book served, `service.EXPORT`, which the seat's view answers for) strikes it
(`POST /book/settlements`) and reads its rows, its totals and the rows a hold keeps out, and saves
the answer as it came; a seat that may not is told which seat does in the service's sentence
(`Strike`). **Held by** `web/scripts/desk_check.mjs`, `web/scripts/client_check.mjs`,
`web/scripts/spine_check.mjs`, `web/scripts/positions_check.mjs`,
`test_pnl.py::test_a_seat_that_does_not_settle_reads_the_week_ahead_and_is_told_who_strikes_the_file`.
The Paper workspace
(`web/src/views/PaperView.tsx`) lists the entities and the agreements with their terms and
declares both, an agreement's terms the netting set rendered off the `NettingCollateralSet`
declaration `/schema` publishes, and opens on what a row of the strip names. A term the service
fills from the declaration - the set's `Reference` its agreement, its counterparty its entity
(`service.AGREEMENT_FILLED`, `filled` on the read) - the form shows filled rather than asking for,
and a collateral table or the bank's curve left out means none, so no form asks for it. A term
stated blank or null shows its declared default, as one left out does and as the engine reads it
(`shownValue` in `web/src/tokens.ts`, **Held by** `web/scripts/tokens_check.mjs`). A
restatement's form names the terms filing it would move of those in force as the service reads
them, asked of the owner a filed restatement's answer reads with nothing judged or filed
(`POST /book/agreements/moved`, `service.book_agreement_moved`, `TermsMoved`), so the form
computes no difference of its own (**Held by**
`test_spine_engine.py::test_what_a_restatement_would_move_is_asked_before_it_is_filed`). Every input
of a deal's fields carries its field's name as its accessible label (`EditableScalar` in
`web/src/components/FieldView.tsx`), a table's cell its table, column and row, and each
agreement's amend its id. What a
set's terms
mean outside a calculation is the record's reading (`CSA.collateralised`, `CSA.balance_currency`):
`Collateralized` stated `'True'` alone collateralises a set, and its balance is kept in its stated
`Balance_Currency` where it does and in none where it does not, the agreement's currency no
fallback. Which way a collateralised set's collateral moves is the service's one reading of its
thresholds (`service.collateral_moves`, `moves`): a threshold at a level no value reaches closes its
side, so a one-way annex reads only the client posts or only the bank posts, on the client's page
and in `describe_agreements` alike.
The service serves it and reads it through `spine.package()`, never the web's reading of
the flag: `collateralized` and `balance_currency` on each agreement `GET /book/agreements` answers,
and on each row of `GET /book/xva` `collateralized` beside `held`, the set's stated holding and the
currency it is kept in (nothing where its terms collateralise nothing), and the record's balances.
The engine parses both fields as stated for its own calculations
(`NettingCollateralSet.collateralised`, the `collateralized_sets` a job's `/describe` names): `Collateralized` is required of every set and `Balance_Currency` of a collateralised one,
terms breaking either refused by name when an agreement is declared, at a booking and by the run.
No screen shows a
set's own `Funding_Rate`, the term of its collateral adjustment: every view of a deal's fields
leaves it out (`onScreen` in `web/src/tokens.ts`), a set stating it keeps it through an edit, and
the curve it names is still among what its terms lack where the market does not carry it: the
engine's walk of each set's terms alone, every set over one load (`service.terms_read`), `lacks` on
each agreement and on each XVA row, which a client's readiness reads. Each posts under the
acting seat and shows a refusal in the service's own words. **Held by** what they read,
`test_pnl.py::test_the_worklist_names_what_waits_and_each_row_leaves_when_its_fact_lands`,
`test_diary.py::test_a_close_is_declared_only_on_a_day_the_check_calls_legal` and
`test_spine_engine.py::test_the_paper_is_declared_and_a_booking_names_the_agreement_it_sits_under`,
`::test_the_agreements_read_says_whether_a_run_collateralises_each`,
`::test_the_agreements_read_says_which_way_each_s_collateral_moves`,
`::test_the_agreements_read_names_the_factors_each_names_that_the_market_lacks`,
`::test_the_agreements_read_names_the_terms_the_service_fills`,
`test_service.py::test_a_set_reads_collateralised_exactly_as_a_run_prices_it`,
`::test_a_set_holds_what_its_terms_state_as_they_state_it`,
`test_collateral.py::test_a_set_states_whether_it_is_collateralised_and_a_collateralised_one_its_balance_currency`,
`::test_each_set_row_names_the_factors_its_terms_name_that_the_market_lacks`,
`web/scripts/paper_check.mjs`, `web/scripts/client_check.mjs` and `web/scripts/trade_check.mjs`
for what no screen shows, and
the web's type check; the rest of the rendering is **Not gated**. The declare form names the
settlement state its terms leave out (`AgreementsView.settlement_state`) each through `Term`, a
collateral column under the first of the set's tables declaring it (`heldAt` in
`web/src/tokens.ts`). **Held by** `web/scripts/terms_check.mjs`. A client's page says whether it
is a declared legal entity, naming no seat as the one that declares it, and the Clients screen of a
desk with none yet says so and that one is declared on Paper, by the act's declared label, beside
the service's sentence where the seat may not (`noEntity` in `web/src/client.ts`). **Held by**
`web/scripts/client_check.mjs`.

## Policies {#policies}

A policy is canonicalised, so one policy is one blob however spelled, and parsed at the
declaration, so one nobody could read never lands; the last declaration stands (`policy.in_force`).

| name | shape | absent means |
| --- | --- | --- |
| `capabilities` | `{grants, read, verbs}`, [above](#identity) | no enforcement |
| `tolerance` | `{"tolerances": {class: epsilon}}`, absolute, per top-level result class; a change of shape departs at any epsilon | nothing is pinned, and the oracle holds the P&L's sums to the bit |
| `firmness` | `{"pillar_seconds": s}`, how old a quote's board may have been | nothing refused on staleness |
| `fixings` | `{"sources": {index: [source, ...]}}`, ordered | no index resolves |
| `tiers` | `{"tiers": [...], "designations": {process: market}}`, [below](#tiers) | fills land unsigned |
| `calculation` | `{"calculations": {type: block}}`, a block of the engine's own fields per calculation type, [below](#official-calculation) | a credit run reads its own document |
| `limits` | `{"limits": {entity: {"amount": a, "currency": c}}}`, a credit limit per legal entity, [below](#credit-limits) | no exposure is held against anything |

**Held by** `test_spine_verbs.py::test_a_policy_document_is_closed_at_the_field_level_and_refuses_where_it_is_declared`,
`::test_the_tolerance_comparison_is_structural_first_and_numeric_second`,
`test_spine_oracle.py::test_a_pnl_held_to_no_epsilon_says_what_to_declare_and_where`.

### The official calculation {#official-calculation}

What the live book's credit run runs at is policy, never a screen edit: the `calculation` policy
states, per calculation type, a block of that type's own fields in the engine's names. The record
checks the shape and knows no field (`policy.parse_calculation`), and refuses a type no official
run reads (`policy.OFFICIAL_RUNS`, `CreditMonteCarlo` alone): a block nothing reads is a rule nobody
enforces. The engine judges the fields. `spine.declare_calculations`, behind
`POST /book/calculations` and the `declare_official_calculation` tool, judges each block against its
type's declarations (`spine.judge_calculation`, the type token `Object` being the key and no field)
before anything appends, and reads no market: a curve the book does not carry fails the run that
reads it. `GET /book/calculations` answers the document in force with its blob and its position.
A document for an official run of 20 batches of 1,024 paths, both funding curves named over the
risk-free curve they are spreads over, as `DV_Spine declare calculation` takes it and as the route
takes its one section beside `actor`:

```json
{"calculations": {"CreditMonteCarlo": {
  "Batch_Size": 1024, "Simulation_Batches": 20,
  "Funding_Valuation_Adjustment": {
    "Risk_Free_Curve": "USD-OIS",
    "Funding_Cost_Interest_Curve": "USD-FUNDING",
    "Funding_Benefit_Interest_Curve": "USD-OIS"}}}}
```

**Held by**
`test_spine_verbs.py::test_a_calculation_policy_is_a_block_per_official_run_and_the_record_checks_its_shape_alone`,
`test_spine_engine.py::test_the_official_calculation_is_judged_by_the_engine_before_the_record_takes_it`,
`test_mcp.py::test_the_official_calculation_reaches_a_model_as_the_record_declares_it`.

`spine.official_calculation(document, runs, lsn)` is the one reader: the block standing at `lsn`
laid over the document's own key by key, so a container the policy states replaces the document's
whole. [`compiled_job`](#the-plan) writes it where its caller says the compile is the served
book's own run (`official`, which `service.priced` passes and nothing else) and the job runs as a
credit run; it sits there because that function already holds what a job runs as and the position
it is compiled at. So the XVA recalc, the increment, a named credit calculation and a what-if
naming the type all start from it, a seat's own dials (`service.with_overrides`) going over it and
never official. Every other compile reads none: a job a seat posts whole to `/execute` or
`/prepare` states its own calculation, and a base valuation, the marks, a roll, a replay and a
diary are none of them the book's credit run, so a declaration moves none of their plans. A
recalc's own floor (`service.xva_document`) sits under both. A block declared past the judge, through
`DV_Spine declare`, is judged where it is read and refuses the run by name, in a sentence saying
that a seat holding `admin` declares it again and naming no route. Where the policy states no
block for the type, the document's own is the official calculation. **Held by**
`test_spine_engine.py::test_a_credit_run_under_the_policy_is_the_run_of_the_same_block_written_in_the_book_file`,
`::test_the_policy_stands_over_the_book_file_which_stands_where_the_policy_says_nothing`,
`::test_a_field_an_adjustment_block_states_stands_over_the_recalc_s_floor`,
`::test_a_declaration_moves_no_plan_but_a_credit_run_s`,
`::test_a_restated_policy_is_a_new_plan_and_a_job_compiled_before_it_is_the_earlier_run`,
`::test_a_credit_job_a_seat_posts_whole_runs_at_its_own_calculation_under_any_policy`,
`::test_the_increment_and_the_credit_charge_start_from_the_policy`,
`::test_a_seat_s_own_credit_calculation_goes_over_the_policy`,
`::test_a_block_declared_past_the_engine_s_judge_refuses_the_credit_run_by_name`,
`test_service.py::test_a_desk_with_no_calculation_policy_funds_at_what_its_document_states`.

### Credit limits {#credit-limits}

The convention. A counterparty credit limit is set per legal entity, and for a group on its
parent, on potential future exposure at a high percentile. Exposure nets inside a netting set and
adds across sets, the netting set being the unit of netting (the Basel Framework's counterparty
credit risk standard, CRE). Usage against a limit is monitored after each run and checked before a
trade: a trade that would take usage over the limit needs a credit officer's approval, and an
excess that market moves cause is reported and managed, not blocked (the interagency supervisory
guidance on counterparty credit risk management; the Basel Committee's guidelines for counterparty
credit risk management).

The `limits` policy declares the limits: per legal entity an amount above zero and the currency it
is an amount of, filed by a seat holding `document` over the firm, the credit function's verb for
the paper, unless a map moves the act ([the map](#identity)). The record checks the shape and
never whether it holds the entity (`policy.parse_limits`). The declaring verb judges that:
`spine.declare_limits`, behind `POST /book/limits` and the `declare_credit_limits` tool, refuses
by name a limit on an entity the record does not hold before anything appends, a limit on one
being a rule nothing enforces (`spine.declared_entities`, the check an agreement's entity and a
survival curve's counterparty meet).
`GET /book/limits` answers the document in force with its blob and its position. The last
declaration stands whole. A document limiting a group on its parent and one member on its own, as
`DV_Spine declare limits` takes it and as the route takes its one section beside `actor`:

```json
{"limits": {
  "LEI-GROUP": {"amount": 25000000, "currency": "USD"},
  "LEI-A": {"amount": 10000000, "currency": "USD"}}}
```

**Held by**
`test_spine_verbs.py::test_a_limits_policy_is_a_credit_limit_per_legal_entity_and_the_record_checks_its_shape_alone`,
`test_spine_engine.py::test_a_limit_is_declared_on_a_legal_entity_the_record_holds_and_on_no_other`,
`::test_the_seat_keeping_the_paper_declares_the_credit_limits_and_no_other_policy`,
`test_mcp.py::test_the_credit_limits_reach_a_model_as_the_record_declares_them`.

A filing says what it did, by entity, off the owner of what two statements differ on
(`service.limits_restated` over `service.moved_fields`): `POST /book/limits` answers `changed`
(`LimitsDeclared`), each limit the document moved, newly set or withdrew by leaving it out of
those in force, with the limit it was and became, a side with none null; the filing's row on the
strip carries the same against the limits standing at the position before it (`spine.limits`),
its sentence naming each by its client's name with its limits where they are few - `set the credit
limits: Client A 5,000,000 USD to 3,000,000 USD; Client B withdrawn` - and else counting the
entities the document limits. **Held by**
`test_spine_engine.py::test_the_strip_says_a_limits_filing_in_its_act_s_words`.

`service.limit_usage` is the one owner of usage. An entity's usage is the sum, over the netting
sets the book carries against it and against every entity under it by the record's `parent` chain
(`service.credit_limits`, the walk `service.clients_under` makes), of each set's peak in the
highest-percentile `PFE_` column its standing XVA row carries (`service.draws_on`,
`service.pfe_column`), a peak off the set's run with the CVA alone on and so not weighted by its
counterparty's survival, as a run with the FVA on weights it (`service.xva_runs`). A set is its
counterparty's, the `Credit_Support_Amounts.Counterparty` an agreement's terms write as its
entity. The rules:

- A peak below nothing counts as nothing: a set that owes the desk nothing takes none of another
  set's exposure away.
- A set with no run that is done, or whose run's peak is not a number, is not guessed at. `sets`
  counts the sets summed and `unrun` the
  rest. Where every set is unrun nothing is measured: `usage` and `breached` are null too. An
  entity with no set at all uses 0.0.
- A set whose row the book has moved under since its run (`service.moved_since`) still counts, at
  its last peak, in the usage and the headroom alike, and `stale` counts it among `sets`.
  `headroom`, the limit less the usage, is stated only where `unrun` is nothing.
- A limit in another currency than the rows' is not converted, the position a tier's size check
  takes of a notional, and peaks at different percentiles are not added, a charge asked at
  another percentile than the rows' among them: the entry states no usage and `not_comparable`
  says so naming both.
- `breached` is usage above the limit. Nothing is blocked and nothing runs.
- `clients` is the entities the usage covers, the limit's own among them, so a reader never walks
  the parent chain again.

`GET /book/xva` answers one entry per limited entity under `limits`, beside its rows
([the readers](#readers)). The credit charge, `POST /book/price` with `xva_increment`, answers the
same entry under `stats.Increment.limits` for each limit its set draws on, its counterparty's and
each above it (`service.limits_against`): this set's peak is the run's own in place of its row's,
so `usage`, `headroom` and `breached` are with the trade, and `usage_without` and
`breached_without` are the same sum and the same test at the peak of the run without it. What the other sets draw is read where the charge is asked and its
hash is part of what the result is named by, so the charge asked again after a limit is restated
or another row moves runs again. A set drawing on no limit is named and answered as it was. No
tier reads a limit: a breach is reported and
[the approval it needs](#open) is not built. **Held by**
`test_spine_engine.py::test_usage_against_a_limit_is_the_peak_exposure_of_the_entity_s_sets_and_of_those_under_it`,
`::test_a_limit_on_an_entity_with_no_set_uses_nothing`,
`::test_the_limits_are_kept_under_the_poll_s_key_and_a_restated_one_is_read_at_once`,
`::test_a_credit_charge_holds_each_limit_its_set_draws_on_against_the_usage_with_the_trade`,
`::test_a_set_whose_peak_is_not_a_number_is_unrun_against_the_limit_a_charge_reads`,
`::test_a_set_the_book_has_moved_under_counts_at_its_last_peak_in_usage_and_headroom`,
`::test_a_stale_set_stands_in_a_limit_s_usage_and_headroom_alike`,
`test_service.py::test_a_desk_with_no_credit_limits_declared_claims_none`,
`::test_a_set_s_exposure_is_its_cva_run_s_unweighted_by_survival_and_its_fva_its_funding_run_s`.

## Tiers and tickets {#tiers}

`spine.ticket(plan_hash, trade)` hashes the plan the book has once a trade lands with the trade's
fields as filed, so a retried fill or restrike coalesces and a changed plan needs a new approval.
The first tier whose `scope` covers the ticket and whose every declared check passes applies.
`max_notional` is `{amount, currency}` against the size the service reads off the deal as booked,
times the fill's quantity, and crosses at the book's spots (`service.ticket_terms`): what its type
declares for SA-CCR (`schema.Exposure`), an FX trade's larger side as SA-CCR reads its other one
(`Exposure.against`: an option's amount at its strike), a strip's amount at every
fixing still to come, a container's largest child; a restrike's is taken at every unit of the
positions it moves (`spine.amend`). A mandate reads the notional a trade is done on, so an
acceptance is sized at no less than the notional its quote was struck on, in that notional's
currency: a range accrual's leg is paid in its notional and carries only its payoff, while a
strip's legs carry theirs at every fixing, with its leverage. No check reads a market, and a
currency the ticket carries no size in - a type declaring none, a cross the book cannot value -
fails that tier, and a ticket over the cap fails it in a sentence saying the cap and the size as
money (`verbs.money`), as every sentence the record files says an amount, and how that size was
measured - as do the declared sentences of a ticket's `size`;
`max_tenor_years` reads the latest day the type declares (`schema.tenor_fields`), in years of 30/360
from the base date as SA-CCR counts a trade's (`SACCR.year_fraction`); `market`
requires the quote's values to stand under that name. A tier is automatic - the hub's approval in
the writer's voice - unless it declares `four_eyes`; staleness is `firmness`'s alone. **Held by**
`test_spine_tiers.py`,
`test_spine_engine.py::test_a_strip_is_sized_at_its_amount_at_every_fixing_still_to_come`,
`::test_an_acceptance_is_sized_at_no_less_than_the_notional_its_quote_was_struck_on`,
`::test_a_structure_is_its_largest_leg_and_an_fx_trade_its_larger_side`,
`::test_an_fx_option_is_its_amount_or_its_amount_at_its_strike_as_sa_ccr_reads_it`,
`::test_a_tenor_is_counted_in_the_years_sa_ccr_counts_so_five_years_over_a_leap_day_are_five`,
`::test_a_fill_is_its_quantity_times_the_instrument_and_an_undeclared_type_no_size`,
`::test_a_restrike_is_sized_at_every_unit_of_the_positions_it_moves`.

A booking is routed in one act (`spine.routed`): `SpineLog.admits` asks vocabulary and scope
writing nothing, then the ticket, an acceptance's `quote_filed`, the route, an automatic approval,
the event - so every refusal precedes the hub's signature, and only a crash between approval and
event leaves one alone, until retried. Under four eyes the trade lands pending (it prices and
settles; status is workflow); a ticket no tier admits writes nothing; nothing rejects automatically.
A currency the book cannot value is left off the ticket, so its cap fails rather than break the act.
**Held by**
`test_spine_engine.py::test_every_booking_is_a_ticket_the_tiers_route`,
`::test_every_refusal_a_booking_meets_comes_before_the_hub_signs`,
`::test_a_four_eyes_acceptance_books_pending_and_reads_the_verdict_that_stands`.

The trade names the tier it fell in (`tier`, beside its ticket, which is taken over the trade as
built) and `size`, `{currency: amount}`, the notional the last cap on its route read, which the
booking's answer, a position's ticket and the worklist's pending row carry whether or not it broke
the cap, null where no tier read one. So the record itself says which tickets the hub signs: the
oracle holds an approval in the writer's voice to an automatic tier its trade names, and a copy
forging one over a trade that fell in a four-eyes tier is named by the record alone. A copy
rewriting the trade too has rewritten history, which only a checkpoint or an agreeing copy catches
([trust limits](#trust-limits)); a trade naming no tier was routed before trades named one.
**Held by**
`test_spine_oracle.py::test_the_hubs_approval_of_a_ticket_its_trade_routed_to_four_eyes_is_forged`,
`test_spine_engine.py::test_an_automatic_tier_is_the_hubs_own_approval_between_the_quote_and_the_fill`,
`::test_a_retry_lands_every_event_on_the_lsn_it_already_has`,
`::test_an_acceptance_is_sized_at_no_less_than_the_notional_its_quote_was_struck_on`,
`::test_a_booker_reads_why_its_ticket_waits_on_the_position`.

The latest verdict stands, none being withdrawn; under four eyes the booker's own are not read
(`tiers.refuses`). `verbs.approve` and `verbs.reject` file via `keyed` over the seat's latest
verdict on the plan, so a seat can reverse its own rejection by filing a new approval superseding
it while an immediate retry coalesces.
`POST /book/approve` and `/reject` file at the deepest node holding the ticket's positions, read off
the record, so an approver cannot sign another node's ticket. A rejected trade stands: it happened.
A trade sent again under its key is answered `{written: false, booked}`, other fields refused.
**Held by**
`test_spine_tiers.py::test_the_latest_verdict_stands_and_four_eyes_reads_who_filed_it`,
`test_spine_engine.py::test_a_verdict_is_filed_where_its_ticket_books`,
`::test_a_seat_can_reverse_its_own_rejection_on_a_ticket`,
`::test_a_trade_sent_again_is_answered_where_it_stands`.

A position reads the first of `spine.STATUSES` among its tickets (`spine.standing`), and a
rejected ticket holding no quantity of it decides nothing about it (`spine.decides`): the one rule
the worklist's `rejected` list reads too, which lists a rejected ticket only where it holds
quantity in a position netting to something. **Held by**
`test_spine_engine.py::test_a_rejected_ticket_holding_no_quantity_decides_nothing_about_its_position`.

## Quotes and acceptance {#acceptance}

A quote records nothing; the record cares about the price a client takes. Under a home the pending
file ([Structures](structures.md#the-quote-lifecycle)) adds `pinned`: the book's `plan_hash`, the
`values_hash` taken after the live spot lands so `quote_filed` records the exact market vector the
salesperson priced on, and the board's age at `quoted_at`. The values vector behind
`values_hash` is kept once per market under that hash beside the pending files, and read through
`service.pinned_values`. On every
desk it pins `terms` (`service.quoted_terms`): the mirror, the netting set and the model pin the acceptance
books. `values_hash` drops every clock (`schema.without_clocks`), so a board re-read
at the same prices is one market, and the age is the oldest of those clocks. **Held by**
`test_spine_engine.py::test_a_quote_records_nothing_and_files_what_the_acceptance_will`,
`::test_a_quote_pins_the_live_spot_market_it_priced_on`,
`::test_a_pending_quote_keeps_its_vector_apart_and_one_filed_with_it_is_refused`.

`POST /book/quote` checks, in order and before anything appends: `firm_seconds`, the desk's promise;
the `terms`, refused where an edited file no longer hashes to them, whatever the book did; the
plan, refused where the book moved under the solve and no `Quote Policy` is declared; and the
pillar age past `pillar_seconds`, the plan, the pillar and the market read under the book lock off
the document the trade lands in (`service.check_pins`), since a read before the lock speaks of a
book nobody booked into. The market is reported as
`{pinned, current, moved}`, never refused, the desk's window bounding it, and inside that window so
is a moved plan: the quote books as priced, `quote_filed` keeping the plan it was priced on and its
ticket the one it lands in. The price of that promise grows with the book and with how fast the
market moves. Then one act:
`quote_filed` under the acceptor, the tier step, one unit of the mirror filled under the quote id
at minus the premium the client pays, in the currency it is paid in (`service.mirror_price`
reading the quote's `premium`, [Structures](structures.md#two-sided)) - the premium a ticket
states where its recipe solved a parameter to it, nothing on a zero-cost structure, the `net`
where nothing was solved - value dated on the pair's spot date for the trade day
(`service.spot_day`, the spot rule `structures.tenor_dates` dates the legs with), the file. A
quote filed before a tier refuses stands; the client took the price. A pending file lacking what
the runner files on every quote - its stamp, its terms pin, its premium, its values kept apart - is
refused by name wherever it is read, the acceptance among them, with nothing written: quote again
(`service.book_quote_pending`). **Held by**
`test_spine_engine.py::test_a_booking_between_the_quote_and_the_acceptance_refuses_with_nothing_appended`,
`::test_a_moved_market_between_the_quote_and_the_acceptance_books_and_says_so`,
`::test_a_booking_elsewhere_inside_the_firm_window_is_read_as_a_market_move`,
`::test_an_edited_quote_refuses_whether_or_not_the_book_moved`,
`::test_an_accepted_premium_settles_on_the_pair_s_spot_date`,
`::test_an_accepted_quote_books_what_the_client_pays_whatever_it_solved`.

!!! warning "An edit that appends before it writes takes `Book.transact`"
    The acceptance, and `/book/deals` under a home, run under the book lock in one pass, because
    `Book.mutate` redoes a losing edit and a redone append would leave a fill for a write that lost.
    A write behind the service takes no lock and is overwritten on the next read by `Book._project`.
    **Held by**
    `test_spine_engine.py::test_a_write_racing_the_acceptance_leaves_no_half_act_in_either_order`,
    `::test_a_booking_raced_by_a_lockless_write_files_its_fill_exactly_once`.

## Markets, closes and marks {#markets}

Officialness belongs to a name, moved under `mark`; `private/<subject>/<name>` is one seat's own
proposal or board, which any enrolled or granted seat may file for a market or file without `mark`
(`capability.private_proposal`) and which no other subject may declare or close. `spine.resolve_market`
answers a name's latest declaration or close, refusing an undeclared name rather than fall back on
the loaded market. A market stands on its latest close by day, so a past day restated never unseats
a later one.
**Held by** `test_spine_engine.py::test_a_market_resolves_by_name_and_a_private_one_resolves_for_its_owner`,
`::test_an_enrolled_seat_proposes_a_file_or_market_under_its_private_name`,
`test_spine_verbs.py::test_a_private_market_is_declared_by_the_seat_its_name_names`,
`test_pnl.py::test_a_past_day_restated_after_today_s_close_restates_that_day_alone`.

`POST /book/marks` values one unit of each instrument the book holds or traded since its last marks
(`service.owed_marks`), refusing where it has none, on the close standing under the market
designated for `pnl`, as a standing run named `marks:<book>@<cut>`. A day behind the last marked
refuses - marks run forward, so a struck day never
moves - and the marks close the day where they read the book, so a ticket booked while the run waits
is the next day's. Every read of the marks - the marks, the P&L, the calls, the worklist, the status
- takes the designated market, its closes and the book's marks on them from one place
(`service.pnl_marks`), the closes walked once a request; the market resolves to a position and a
hash, its vector read only by the one that patches it. Whether a close owes marks is one predicate
(`service.owes_marks`): none stand on its values, its day is not behind the last marked, and the
book has something to mark - so a close over a book holding nothing, which the marks refuse and the
oracle's `every_close_marked` excuses, is listed unmarked nowhere and the status says it owes none.
**Held by** `test_pnl.py::test_a_ticket_booked_while_the_marks_wait_is_the_next_day_s_and_marks_run_forward`,
`::test_a_close_over_a_book_holding_nothing_owes_no_marks_until_it_holds_something`,
`test_spine_engine.py::test_a_market_resolves_by_name_and_a_private_one_resolves_for_its_owner`.

**Local working-market writes.** Every write of the book's working market or its local base date -
a tick, a patch, the date, a curve, a credit curve, a configuration entry, a terminal tick, a
set-up, a spot model - passes `service.marking`, which enforces `mark` at the book. Working-market
edits and local date rolls stay in local working state and file nothing onto the record; official
market values reach the record through `POST /book/markets`, `POST /book/close`, and accepted
quotes. **Held by**
`test_spine_engine.py::test_a_market_write_files_its_seat_its_act_what_it_moved_and_the_market_either_side`,
`::test_a_synthetic_tick_sequence_mints_nothing_and_the_absence_is_asserted`.

**The files a job names.** A job names its market data file and its calendar by path and a job
standing alone runs off what they hold; the record declares their content. `file_declared`
(`mark`, judged at the firm) files a file's bytes under a name the desk gives it, its `kind`
`market` or `calendar`, its `blob` their sha256 - the digest `Context.digest` takes and a run
reports under `Stats['Files']`, one number. One name stands at a time, the latest by LSN, the body
naming the declaration whose content it replaced (`supersedes`), so a rollback to an older blob is
a new fact while the standing content declared again coalesces (the `files` fold).
`POST /book/files` declares the bytes at a path on the service's box and `GET /book/files` lists
what stands, each beside the file the live book names that holds its content now (`DV_Spine file`;
a file's content is also addressable directly on disk via `BlobStore.path` across the local and
shared blob stores).

**Full record-only job hydration (`books` policy).** The `books` policy (`policy.BOOKS_POLICY`,
`POST /book/books`, `GET /book/books`, `spine.declare_books`, `spine.books`) binds each book name
to `{calculation, market_file?, calendar_file?, stressed_market_file?, market?}` with no new event
type (`policy_declared`, `admin` scope). Each calculation block is judged against its declared type
and every named market or calendar file must already be declared with matching kind.
`spine.hydrate` composes a complete runnable job purely from the record at any LSN: declared file
names resolve directly to their content-addressed `BlobStore.path` paths (including composite
`MarketDataFiles` lists referencing member section blobs by 64-hex SHA-256 digest via
`Context._blob_member`, with zero `derivus.spine` import in `Context.market_files`), standing market
values overlay onto `ExplicitMarketData`, any seat-local
`market_overlay` sits on top, and `compiled_job` hydrates positions, collateral balances, official
calculation overrides, and observations. When `service.open_book` opens a path with no file on disk
yet, it projects the declared book via `spine.hydrate` rather than writing a blank book. **Held by**
`test_spine_engine.py::test_a_book_policy_hydrates_a_complete_job_from_the_record_alone`,
`test_spine_follows.py::test_engine_has_no_spine_import_and_resolves_shared_section_blobs`.
the MCP's `declare_file` and `book_files`). Named files are immutable by name, so `spine.executor`
and every reader of a past marks job (`service.diary_rows`, `sensed`, `rolled`, `quote_run`,
`curve_edit`, `Collateral.calls`) load off the paths the document names, while `Stats['Files']`
and `GET /book/files` verify that the files on disk match what the record declared. **Held by**
`test_spine_verbs.py::test_a_file_is_declared_by_its_bytes_and_the_latest_under_a_name_stands`,
`test_spine_projections.py::test_the_file_standing_under_a_name_is_its_latest_declaration_by_lsn`,
`test_spine_engine.py::test_a_run_says_the_files_it_read_and_replays_to_the_byte`,
`test_mcp.py::test_the_file_the_book_names_is_declared_and_listed_through_the_binding`.

## Queue admission {#admission}

`ComputeExecutor.submit` asks before anything runs: `mark` over its book for a standing run,
`validate` over the book or a node under it otherwise; a refusal files a denial and queues nothing.
A result is read as its job was asked (`service.kept_result`): the seat a read of a result, its
table or its job names or proves is admitted in the lane and over the book its job was queued
under, a read naming none on a desk checking no token being answered. The store keeps a result a
replay tuple names while the service runs, rows and marks citing it, and of an act's - a job
stating none - the latest `service.ACTS` read (`ComputeExecutor.filed`). **Held by**
`test_spine_engine.py::test_a_result_is_read_by_a_seat_the_queue_would_run_its_job_for`,
`::test_an_act_s_result_is_kept_among_the_latest_acts_and_a_run_s_while_the_service_runs`.
A posted job is asked that question before it is loaded or compiled - `/execute` in its own lane,
`/validate`, `/describe` and `/prepare` as a what-if - so a seat refused costs the box nothing and
a job it could not load is its refusal, never the document's. The reads that value on the
request thread, `/book/risk` and a P&L read to now or with its
`explain` (`PNL_RUNS`, which a seat's `may` reads too), ask a what-if's question before
they value. A posted tick and a securities verification
queue under the seat that asked; the poll paths (a read's diary, the metronome's beat) run under
`spine.hub()`, `DV_SPINE_ACTOR`, which a ticking desk must grant `validate`. Admission precedes the
risk and diary caches, so no cached answer depends on who asked first. The web client reads the
service's verdict on every read and run the queue admits before it asks (`heldBack` of `run`), a
refused ask filing a denial: a credit charge, a calculation run, a quote, and a tick or a
verification after its write's own verdict, each control saying what holds it; every write of
the market by its route's own name (`market_tick`, `curve` and the rest); and the risk and a P&L
to now or explained (`pnlHeld`, the service's verdict on that run), which a held seat is not sent,
that line standing in the read's place with nothing another seat read (`readAs`, `bookRisk` in
`web/src/state.ts`). The
P&L page opens such a seat on the last two marked days, a window that asks no what-if (`opensOn`),
on the one marked day read since the book began where only one is, and reads
again for another seat (`pnlRead`). Neither read is asked, and no such run is offered (`runHeld`),
before the grants are read for the seat on screen (`grantsOwed`), the book loading with where the record stands (`readBook`).
**Held by** `web/scripts/desk_check.mjs`, `web/scripts/pnl_check.mjs`,
`test_spine_engine.py::test_under_a_document_the_queue_asks_before_the_executor_does`,
`::test_the_poll_paths_own_jobs_are_admitted_under_the_deployments_seat`,
`::test_the_consolidated_risk_and_the_explain_ask_the_queue_s_question`,
`::test_the_tick_and_the_verification_queue_under_the_seat_that_asked`,
`::test_a_refusal_names_its_kind_beside_its_sentence`.

## The replica and the doorbell {#replica}

`SpineLog.accept` is a replica's whole write path: the twelve fields, the next position, the link,
a recomputing event hash. It skips the vocabulary, so a replica of a newer hub still chains, and
authorisation, the hub's question. There are no peer writes and no failover. `GET /spine/frames`
serves ciphertext; `/spine/blobs/{digest}` serves a `read` seat. `DV_Spine follow` pulls until a
page is empty, `--once` only to the first reported head since a busy hub never yields one; it
verifies the whole chain once and each landed range after. **Held by**
`test_spine_doorbell.py::test_a_replica_chains_an_event_type_it_has_never_heard_of`,
`::test_a_one_shot_sync_returns_against_a_hub_that_never_stops_writing`.

`GET /spine/doorbell` is an event stream [@whatwg-sse] of `{lsn, head}` per durable append. A beat
is a notification, never a delivery: the pull asks from where the replica stands, so a dropped beat
is covered by the next. Its generator is async, so an open stream holds no shared worker thread. **Held by** `test_spine_doorbell.py::test_a_dropped_duplicated_or_reordered_doorbell_converges_every_replica`,
`::test_fifty_open_doorbells_park_no_worker_thread_and_leave_no_listener`.

A home with a `follows` file at its root (`log.FOLLOWS`, read by `log.follows_url` and
`spine.follows`) follows the hub URL written inside it: one program runs everywhere, and that one
file is the whole difference between an owned home and a seat's instance. Local `SpineLog.append`
and `SpineLog.own` (including official run completion `verbs.complete_run` / `spine.complete_run`)
refuse outright (`ReplicaWriteRefused`) so a following home can neither fork the chain nor attest
an official run in `WRITER`'s voice, while `SpineLog.accept` still lands frames authored by the
hub. Every write verb opens through `spine.writing` / `spine.write`, which wraps the local log in
`replica.FollowingLog`: reads stay local, `FollowingLog.held` checks without `blind.key`, and
`FollowingLog.append` sends the fact, any `pending` blob bytes (retrying once with locally stored
cited blobs only if the hub reports one missing, so hub-held blobs are never re-uploaded), the
request's bearer token (`spine.BEARER_TOKEN`), and the replica's head to `POST /spine/append`
(`replica.Hub.append` -> `spine.hub_append`). Under its exclusive writer claim, the hub checks
`expected_head` and answers 409 (`HeadBehind`) if its head moved ahead; `spine.write` catches
`HeadBehind`, pulls frames and blobs via `replica.catch_up`, and retries up to
`spine.FOLLOW_RETRIES` times against the newer state. When the hub accepts, it returns the
envelope beside the verbatim sealed frame (or both frames where `spine._auto_tier` — sharing
`tiers.is_automatic` with `tiers.assess` — verifies that a forwarded fill or amendment routes to
an automatic tier in force and signs in `WRITER`'s own voice atomically before chaining the fill),
which `FollowingLog.append` lands locally through `SpineLog.accept`; a local read/curiosity
admission refusal (`spine.deny`) on a following home raises `NOT_GRANTED` directly without writing
to the replica, and `DV_Service` starts `spine.Follower` on a following home to keep the replica
current between writes. **Held by**
`test_spine_follows.py::test_a_following_home_refuses_direct_local_append_while_accept_still_lands`,
`::test_verbs_on_a_following_home_forward_to_the_hub_and_land_locally`,
`::test_a_behind_follower_catches_up_and_retries_against_the_newer_hub_head`,
`::test_hub_capability_denial_and_follower_loop_propagation`,
`::test_bearer_token_is_forwarded_and_enforced_by_the_hub`,
`::test_automatic_tier_booking_and_local_denial_on_a_following_home`,
`::test_following_log_avoids_reuploading_hub_held_blobs_and_refuses_official_run`.

A local scratch home is seeded from any prefix (`1..cutoff`, by LSN or `YYYY-MM-DD` record date) of
a hub or entitled replica via `replica.scratch` (`DV_Spine scratch`): it copies the prefix frames
verbatim via `SpineLog.accept` (preserving LSNs, `record_time`s, and checkpoints), unions the
source's `blobs/` read-only behind its own store through `log.SHARED_BLOBS`
(`log.shared_blob_homes`, `BlobStore`), copies the class key beside the source's `blind.key` (or a
fresh `blind.key` plus `log.FORK_LSN` / `log.fork_lsn` when seeding from a replica without
`blind.key`, so `verify_home` enforces `blind_tag` for `lsn > fork_lsn` while verifying chain
hashes, GCM seals, content hashes, checkpoints, and blob closure across `1..head`), and grants the
seat full local admin in scratch while leaving the source untouched. **Held by**
`test_spine_follows.py::test_blob_store_unions_shared_homes_read_only`,
`::test_scratch_seeds_a_writable_local_prefix_with_local_admin_and_one_home_detection`.

## Where a position sits {#where-a-position-sits}

The `document` verb declares the paper: `entity_declared`, and `agreement_declared` whose terms are
the netting set its positions compile into, judged by the engine first, the agreement's entity its
counterparty (`Credit_Support_Amounts.Counterparty`). A later declaration under one id names the
one whose content it replaced (`supersedes`), as a file's does, so a return to earlier content is a
new fact while the content in force declared again coalesces. An entity's name identifies one
entity: `verbs.declare_entity` refuses, by name, a declaration whose name stands under another id,
compared as a person reads it, case and spacing set aside, and the fold reads two ids a log already
holds under one name as it did. An
agreement's id belongs to one entity: `verbs.declare_agreement` refuses, by name, a declaration
under an id standing under another entity, and the fold reads an agreement a log already holds
moved to another as it did. A fill's `quantity` is the signed
change in units; its optional `agreement`, `portfolio` and `price` say where and at what. A price
names the `currency` it is stated in, the book's reporting currency where a booking names none
(`service.consideration`), one in another currency the `rate` it was crossed at, and
`value_date` the day its consideration settles; a currency, rate or value date without a price,
and a price without a currency, are refused by name. One
instrument under two agreements is two positions, credit exposure being per agreement; in two
portfolios, two. The first booking or quote under a declared agreement splices its set from the
declared terms, and every compile writes the terms standing at its LSN over it
([the plan](#the-plan)). **Held by** `test_spine_paper.py::test_a_position_is_keyed_where_it_sits`,
`test_spine_verbs.py::test_a_consideration_carries_its_currency_and_rate_and_a_close_its_day`,
`test_spine_paper.py::test_a_return_to_earlier_paper_is_a_new_fact_and_a_repeat_of_the_standing_paper_is_one`,
`::test_a_name_identifies_one_legal_entity`,
`::test_an_agreement_s_id_belongs_to_one_legal_entity`,
`test_spine_engine.py::test_the_first_booking_under_a_declared_agreement_brings_its_set`,
`::test_the_set_s_counterparty_is_the_agreement_s_entity`,
`::test_paper_restated_and_then_restored_stands_restored`,
`::test_a_name_another_entity_holds_is_refused_in_the_record_s_words`,
`::test_an_agreement_id_another_entity_holds_is_refused_in_the_record_s_words`.

`portfolio_declared` is judged at its parent. Once any node of a book stands, a fill books into the
book or a declared node. `GET /book/positions` answers each standing position beside the file's
nodes, an expired one until it settles and one netted to nothing at a quantity of nothing, its
`status` `closed` whatever its tickets read (`spine.CLOSED`, set in `spine.standing`). That status
is the one owner of a closed trade: a screen calls a trade closed where every position of it reads
so (`closed` in `web/src/positions.ts`), never by netting positions itself, and `read_book` marks
each node of the file every position under which holds nothing (`closed`). Each
names the fill that opened it (`first_fill`, which a restrike carries onto the new terms), the
one owner of who booked a trade: the Blotter's "Booked by" and its own-trades filter
(`bookedBy` in `web/src/positions.ts`), the trade's page and a position's first fill read it, and
never a ticket's seat, which a restrike signs again. A seat with grants at nodes reads only the
rows under them (`spine.visible`), totals summed over those - presentation while one class key
opens every body. A Blotter row's next date is the first date on or after the book's date that its
deal carries and that falls due, never the trade date a deal keeps as a record (`RECORD_DATES` in
`web/src/blotter.ts`), and a reference too long for its cell is clipped at its tail beside its
caret and read whole on its hover.
A client's pending quote is shown the same way, by the `portfolio` it books under, a quote being
confidential to those who need it (FX Global Code, Principle 19): `GET /book/quotes` lists, and
`GET /book/quote/{id}` and its sheet answer, the quotes under the seat's nodes and the quotes the
seat gave itself (`quotes_shown`), one the seat is not shown answering as an id the desk holds
nothing under. The seat a read is made as is its token's, another name refused, else the one it
names (`spine.reader`), which `spine.sight` and the worklist read too.
A trade's page tells a seat shown no position in it, no fill of it, no quote that landed at it or
no row of its history that the record holds none only where `GET /book/seat` answers that the
seat is shown the whole book (`sees` null), and else that the seat is shown none, with the nodes it
sees; the record's strip says the same to a seat shown no
row (`noneShown` in `web/src/state.ts`). What the page says the record holds is each position's
own answer - `closed` or the `quantity` it holds, its portfolio where the trade sits in more than
one, and the `pending` quantity waiting on a second seat - nothing netted (`heldLines` in
`web/src/positions.ts`). The book marks a node two positions hold at their net, and
a screen showing one of them shows the risk answer's own share of that mark for the position
(`per_position`, read by `markShown` in `web/src/trade.ts`), off a risk read of the book as it
stands (`riskNow` in `web/src/state.ts`). The page says why no mark is read (`noMark`); its
amend shows, takes and hints a strike, a barrier or a rate on a pair on the pair's
axis through the leg table's own road (`levelOn` in `web/src/blotter.ts`, `EditableScalar`'s
`turn`), filing the deal's own figure, the control that files it beside the input and the
restrike's sentence after it; its history says each term a restrike moved in a line - its
declared name, what it was and became, a level on the pair's axis, a leg's under its place in the
structure (`Moved.leg`, `service.moved_legs`) - the documents it moved whole behind a disclosure.
**Held by** `test_spine_engine.py::test_a_declared_tree_is_where_a_book_books_and_a_restrike_is_judged`,
`::test_a_seat_reads_the_rows_under_the_nodes_it_acts_at`,
`::test_a_seat_is_shown_the_quotes_booking_under_the_nodes_it_acts_at`,
`::test_a_seat_is_shown_the_quotes_it_gave`,
`::test_a_token_s_seat_is_shown_the_quotes_it_gave`,
`::test_a_position_netted_to_nothing_reads_closed_where_it_sat`,
`::test_a_restruck_leg_says_the_field_it_moved_under_its_place_in_the_structure`,
`web/scripts/desk_check.mjs`, `web/scripts/trade_check.mjs`, `web/scripts/positions_check.mjs`,
`web/scripts/blotter_check.mjs`.

A row's side and size have one owner in the web client (`sizeOf` in `web/src/blotter.ts`), which
the blotter, a client's positions and a trade's and a quote's ticket words read: the first side
the deal states, else, for a deal exchanging the cash its `settles` declare on a pair the market
says (`pairOf`), the amount in the pair's base currency, bought where the desk receives it and
sold where it pays it, else the first amount its type declares.
**Held by** `web/scripts/blotter_check.mjs`, `web/scripts/trade_check.mjs`.

**A booking.** `POST /book/deals` lands its change on a copy of the book validated whole and
writes it only where nothing is newly said (`service.deal_verdict`): no message against the
changed deal, against a deal the book carried no message about, or about market data the book did
not already lack, so a book failing elsewhere does not block a correct change; an acceptance and the
candidate of a what-if or a solve land through the same seam (`service.deal_edit`). An amendment
naming a field
the type it leaves does not declare is refused by name, and a `reference` beside a `deal_path`
names the deal the client read there, so an act on whoever now sits at the path is refused by name;
amendments and held-trade XVA increments (`POST /book/price`) also accept a stable
`execution_reference` or `(agreement, instrument)` address (`service.resolve_deal_path`), which
follows amendments and survives positional path shifts while refusing unknown or closed trades.
A fill states its `quantity` and `execution_reference` and sits directly under the set of a
declared agreement (`POST /book/agreements`), whose entity it takes - each refused by name where
missing - so no leg is booked into a structure, while a leg amended restrikes the structure.
`action='delete'` is refused: a trade closes by booking an offsetting fill.
**Held by** `test_service.py::test_a_malformed_booking_is_refused_by_name_and_writes_nothing`,
`::test_an_increment_of_a_held_trade_refuses_by_name`,
`test_spine_engine.py::test_a_booking_through_the_book_verb_writes_the_event_before_the_file`,
`::test_an_amendment_naming_a_field_its_type_does_not_declare_is_refused_and_files_nothing`,
`::test_the_paper_is_declared_and_a_booking_names_the_agreement_it_sits_under`,
`::test_a_structure_is_held_whole`,
`::test_a_recorded_desk_refuses_file_delete_take_on_and_undeclared_agreement`,
`::test_a_recorded_trade_is_addressed_by_execution_reference_or_instrument`. **Not gated:** a
book already failing elsewhere booking a correct change.

## Cash, cost and P&L {#pnl}

A `settled` transition may carry a signed `amount` (received positive), `asset`, `kind` and the
settlement system's `reference`: a `payment` settles its diary row and a `premium` a fill's premium
row, the two kinds that move a row's state; a `fee` sits on its instrument; `collateral` and
`margin` move a balance under a declared agreement. The reference is the movement,
so a correction under it restates the amount. A payment or a fee may name the declared `agreement`
it was paid under, and `POST /book/transition` refuses a payment naming none by name where its
key is due under more than one netting set: the P&L shares a movement among the positions under
the agreement it names alone, a position no movement on its row reached reading that payment
unknown until its own lands. **Held by**
`test_pnl.py::test_a_payment_is_shared_within_the_agreement_it_names`.

A row reads what the filing standing against its key says (`verbs.settlement`, which
`service.answered` and the oracle's twelfth read): a filing that moved no money as filed, so a bare
`settled` settles the row as due; one that moved money settles a row of a determined amount once
the movements in its currency under its agreement, a restated one standing in place of the one it
restates, reach that amount in whole minor units (`verbs.minor`, ISO 4217's places in
`verbs.MINOR_UNITS`, two where it names none), an overpayment included. Until then the row reads
`due` carrying what is `settled` and what is `outstanding`: the worklist lists, the close names
and the settlement file instructs what is outstanding. A sentence states an amount as
`verbs.money` writes it, in its currency's minor units grouped in thousands, its places written
only where it holds part of a unit, while a row carries the number. Money in no currency the row
is due in is compared with nothing, and the filing reads as filed - the P&L lists it as a break.
A row settled in parts is one settlement everywhere: the oracle's twelfth holds the payments
standing against a row to its amount summed (`verbs.paid`), more being a row paid twice and less
naming what is outstanding, and the P&L reads the money standing against a determined payment as
one settlement (`PnL._breaks`). **Held by**
`test_diary.py::test_a_premium_settled_in_part_is_due_for_the_rest_and_money_compares_in_minor_units`,
`test_spine_oracle.py::test_a_row_settled_in_parts_is_one_settlement_and_one_in_part_names_what_is_outstanding`,
`test_pnl.py::test_a_payment_settled_in_two_parts_is_one_settlement_and_breaks_nothing`.

With no hold filed the bank pays as due. A hold is a fact a seat files: the status `held` against
an agreement the record declares, with its `reason`, and `released`, with its own, lets it go
(`verbs.transition`, `verbs.ON_HOLD`, `verbs.RELEASED`) - the `settle` seat's act at the book, as
every settlement is, an agreement having no node of its own. A second hold restates the reason; a
hold on paper nobody declared and a release with no hold standing refuse by name. While a hold
stands (`spine.holds`), each payment or premium the bank owes under the agreement carries `held`,
`{reason, since}`, on the diary and the worklist (`service.answered`), and the settlement file
lists it apart under `held`, instructing none of it and counting it in no total
(`spine.export_settlements`); what the client owes the bank under it is instructed as ever. The
strip tells a hold and a release under the agreement, each with its reason (`verbs.moved_under`).
**Held by**
`test_diary.py::test_a_hold_keeps_the_bank_s_payments_under_an_agreement_out_of_the_file_until_released`.

A diary row moving money says who pays whom, its `direction` - `receives`, the client pays the
bank; `pays`, the bank pays the client (`verbs.direction`, `verbs.DIRECTIONS`) - and, on a desk
keeping a record, the `counterparty` of its netting set as the file holds it and that `client`'s
declared name (`service.announced`, over `service.held_at` and `service.client_names`). The
settlement file carries each, with the trade's `reference`, on its rows
(`spine.export_settlements`), its totals unmoved. It carries no account, bank or routing: the
bank's payment system owns each client's standing settlement instructions. A sentence saying who
pays whom writes it with `verbs.who_pays`, the strip's priced fill among them. **Held by**
`test_pnl.py::test_a_settlement_row_names_its_trade_its_client_and_who_pays_whom`.

`costs` keeps the open `basis` at average cost and what reductions `realised`; a fill with no
price leaves the basis unknown, never zero. **Held by**
`test_spine_verbs.py::test_a_settlement_that_moved_money_says_how_much_and_the_cash_fold_keeps_it`,
`test_spine_projections.py::test_a_position_costs_its_average_and_a_reduction_realises_against_it`.

`GET /book/pnl` reads, per position between two days' marks or to now,
`value_end - value_start + premiums + payments + fees`:

- the close is the end of the day, so a value is quantity times unit mark less what the unit paid
  that day, the engine valuing a payment into its due day's marks;
- a payment is the diary's amount times what the position held at the end of its due day, and
  money standing against it in its currency that is not that amount, or any in another, is a
  break, never an unknown: listed under `breaks` with what was determined in its `currency` and
  what settled in its `asset`, which the P&L screen shows beneath the positions, each by the
  reference the blotter names its position by, off the window's rows else the record's positions
  (`breakPosition` in `web/src/pnl.ts`); the money against a payment is one settlement however
  many filings moved it;
- a filing counts in the window it was filed in, as the record stood that day, converted at that
  day's close, so a struck day never moves and every figure but the new-deal split is additive;
- a settlement against a payment the window's diary has dropped is matched in the latest earlier
  marks whose diary still announces it, however late it settled;
- a payment is read on the market of the marks its position was dealt in: what the start held off
  the start's job, a trade or a restrike in the window off the first marks after it
  (`service.window_payments`); a structure held whole is paid through its legs, keyed as the
  book's diary keys them, and ends with the last of them, its legs read in groups no two
  structures share (`PnL.apart`);
- a position whose last day falls in the window closes there, its basis released;
- what nobody can know is named under `unknown`, and a total over it is null.

A window asked with no start opens on the last marks before its end, and where none stand, since
the book began (`PnL.beginning`, its `start` saying `beginning`): before its first fill a book
holds nothing and is worth nothing, so every start value is zero and every fill, premium, payment
and fee since the record began is in the window, read on the end's job and close; a start named
on a day with no marks is refused. **Held by**
`test_pnl.py::test_a_book_s_first_day_is_read_since_it_began_and_adds_up_with_the_next`,
`::test_the_book_makes_its_marks_move_plus_its_cash_and_a_month_is_its_days` (to now with nothing
marked).

A window is stated in the currency its start's marks report in (`currency`), and one whose end
reports in another, the book restated between them, is refused by name with each end's currency
and the first day the book reads in the new one: the P&L is read up to the last marks before that
day and from it on, each in its own currency. **Held by**
`test_pnl.py::test_a_window_across_a_restated_reporting_currency_is_refused_by_name`.

`explain` splits it into carry, market (factor moves times the start's sensitivities, per quote) and
residual. Its runs compile the record where each close's marks stand (`service.explaining`): the
start at its `lsn`, the end and the start rolled onto the end's day at the end's, which for a live
end is the head it was read at. So a struck window's explain never moves, a print restated after
its end is read by the windows ending after the restatement, and a live window reads the print
standing. **Held by**
`test_pnl.py::test_the_book_makes_its_marks_move_plus_its_cash_and_a_month_is_its_days`,
`::test_a_struck_window_s_explain_never_moves_and_a_live_one_reads_the_print_standing`,
`::test_a_payment_on_a_marked_day_is_that_day_s_cash_and_out_of_its_marks`,
`::test_money_nobody_can_place_is_named`,
`::test_a_settlement_eight_business_days_late_is_matched_to_the_row_it_settles`,
`::test_a_settlement_moving_another_amount_is_a_break_and_the_p_l_books_the_diary_s`,
`::test_a_trade_is_read_on_the_market_it_was_done_on`,
`::test_a_structure_held_whole_is_paid_through_its_legs_and_ends_with_the_last`,
`web/scripts/pnl_check.mjs`.

## Collateral {#collateral}

The record keeps the facts a call reads: whether a set's terms collateralise it
(`CSA.collateralised`), the currency its balance is kept in (`CSA.balance_currency`) and what is
held under each agreement, collateral and margin apart (`CSA.held`). The arithmetic is the
engine's: the bridge constructs the netting set an agreement's terms declare as the engine
constructs any deal (`Collateral.agreement`) and reads its answers. The support required at a value
is the recursion's `At` (`NettingCollateralSet.required`); a holding is worth what the bank holds at
face and what it posted at one less the `Haircut_Posted` of its cash row
(`NettingCollateralSet.valued`, over `NettingCollateralSet.cash`); and the call moves the balance
as one step of the recursion moves it (`collateral_bands`, `scan_collateral_balance`), only
strictly past the minimum transfer on its side (`NettingCollateralSet.call`). `Haircut_Received` is
the closeout's credit on what is held (`collateral_credit`), which no call reads. Margin is a
separate balance. The oracle holds each call a seat read to what the record can know - the holding
the `cash` fold gives at its position and day, under terms collateralising there - and works none
of the arithmetic, which reads the close's market (`the_call_reads_the_record_s_holding`, **Held
by** `test_spine_oracle.py::test_a_call_reporting_a_holding_the_record_does_not_hold_is_named`).
`GET /book/collateral` answers each agreement on a marked close, its exposure the P&L's value of its
positions - a pending one among them, and one held through its last day - with the day's payment
added back where the set holds it, its own `Exclude_Paid_Today`
off (`Collateral.paid_today`); an unknown mark makes the call null, never zero. The balance is held
as of the call's day - the movements the record holds at its head value dated on or before it - so
a read replays, and the worklist's call is that same call of the book's day
(`service.collateral_calls`), so a settlement filed for a later day leaves it waiting until then.
A call is a payment instruction: the record states the engine's transfer struck in the
minor units of the agreement's currency (`Collateral.calls`, `verbs.struck`), one striking to
nothing moving nothing on either side, so a seat recording exactly what it was asked leaves
nothing to call that day. The engine's own call and its simulated recursion strike nothing.
Beside the engine's figures (`CSA.WORKED`) a call states its `shortfall` - what the terms ask
beyond the balance once the call moves, struck the same way, positive where the client owes it -
and, where something stands short and nothing moves, `uncalled`: what the terms ask, what is held,
who is short or holds more by how much and the minimum transfer of the side it falls on, which it
is below (`spine.SHORT`, `spine.uncalled`); the XVA view says so beside a nil call. `moves` says in
a word what a call does - the bank `calls`, `is returned` what it posted, `returns` what it holds
or `posts` - a move toward the side the terms ask nothing of being a return (`spine.moves`), and
the worklist's call row reads it; `requires` says how the terms reach the required from the
exposure, each threshold and the independent amount, or none (`spine.requires`). The worklist lists
only calls that move or nobody can work out, so a shortfall below the minimum waits on no seat; the
Back Office's collateral card lists every agreement under its calls, its exposure, required, held,
minimum transfer, the word and the call, and what stands short or over, with those sentences.
`GET /book/cash` names on each movement the agreement it moved under (`verbs.moved_under`).
**Held by**
`test_collateral.py::test_a_difference_below_the_minimum_transfer_says_who_is_short_and_why_nothing_moves`,
`::test_a_call_says_in_a_word_what_moves_and_how_the_terms_reach_what_they_require`,
`test_spine_engine.py::test_the_money_a_settlement_moved_reads_back_as_balances`,
`test_pnl.py::test_a_collateral_call_is_read_on_a_marked_close_and_settled_as_a_movement`,
`test_collateral.py::test_the_call_the_record_states_is_struck_in_minor_units_and_recording_it_leaves_nothing`,
`::test_the_support_required_is_the_engine_s_own_at`,
`::test_a_call_clears_its_minimum_strictly_on_the_side_it_falls`,
`::test_what_the_bank_holds_counts_at_face_and_what_it_posted_one_less_its_haircut`,
`::test_each_side_is_cut_by_its_own_haircut_and_the_call_is_the_engine_s_transfer`,
`::test_a_mark_nobody_has_is_named_and_calls_nothing`.

`compiled_job` writes a collateralised set's `Opening_Balance` - collateral held by the base date,
counted as the call counts it, in its `Balance_Currency` - for a run with a collateral recursion; a
base valuation has none, so a settlement moves neither its plan nor its cache. An asset without a
spot refuses every valuing compile rather than count as zero. **Held by**
`test_collateral.py::test_the_record_s_balance_opens_the_engine_s_recursion_and_the_call_is_its_transfer`.
Not carried: interest, securities as collateral, rating-dependent support, and the hedge
simulation's opening state.

## The oracle {#the-oracle}

`oracle.py` reads a home as a replica and re-runs the writer's decisions through its own functions,
so an answer is a property of the bytes; the script of what was asked, the diary's rows and the P&L
are handed in. Each invariant answers `{held, evidence}`, `held` null - never a pass - where the
question could not be put.

| invariant | holds where |
| --- | --- |
| 1 copies agree | two homes share head hash and rows at the shallower head |
| 2 nothing outside its seat | every frame's seat held the verb its act demanded under the map in force when it landed; the writer's voice said only its own |
| 3 every refusal is a denial | denials equal the refusals the script says reached the writer |
| 4 an amended plan is a new approval | each ticket is one trade's; a restrike has its own |
| 5 closes superseded, never edited | no close the vocabulary would refuse |
| 6 every number's replay tuple | attestations are exactly the standing runs asked for |
| 7 the diary equals the filings | each settlement names a diary row or clip |
| 8 no delete | positions dense, cited blobs present |
| 9 duplicates coalesce | each tag on one line |
| 10 nothing outside its scope | each node-judged frame held its verb there |
| 11 the P&L is additive | days sum to windows and portfolios to the book within the `pnl` tolerance, to the bit where none is declared, the evidence then naming the policy to declare (`oracle.UNTOLERATED`) |
| 12 cash reconciles | payments match the diary, a row is paid once under each agreement, and every row a settlement file instructed is settled as the diary reads it |
| 13 every close marked | each `pnl` close has marks while the book held anything |
| 14 the call reads the record's holding | each call read reports the `cash` fold's holding at its position and day, under terms collateralising there; one nobody could work out carries no numbers |
| 15 files declared | each file an attested run read is a blob a `file_declared` at or before it cites; not asked where runs read files and none is declared |

A keyless copy answers 1, 8, 9 and half of 2 and names the rest not assessed. **Held by**
`test_spine_oracle.py`. `gates/spine_game/` plays a bank through the MCP binding over three closes
beside an adversary and scripted faults; its roles are callables, so a model host can play them.
**Held by** `test_spine_game.py`.

## Writing a new gate

- Doctor data, not code: the fault as bytes on disk or a fact through the writer.
- Assert absence on the head, not a filtered count; age by a declared zero window, not a sleep.
- A new fact type needs a validator, `EVENT_VERB`, `BLOB_FIELDS` and `SUMMARIES` entries; the
  closure gates stay red until all exist.

## Defaults {#defaults}

| setting | default | where |
| --- | --- | --- |
| Segment roll | 64 MiB | `log.SEGMENT_LIMIT` |
| Service bind, port; CORS | `127.0.0.1`, 8000; any origin | `DV_Service --bind`, `--port`, `--origin` |
| ID-token leeway; algorithms | 60 s; RS256, ES256 | `identity.LEEWAY_SECONDS`, `ALGORITHMS` |
| Replica page; read timeout | 500 frames; 30 s | `service.REPLICA_PAGE`, `replica.PAGE`, `replica.TIMEOUT` |
| Doorbell heartbeat; fallback interval | 15 s; 2 s | `service.DOORBELL_SECONDS`, `replica.INTERVAL` |
| Activity page; worklist rows | 200 | `book_activity(limit=)`, `service.WORKLIST_ROWS` |
| Quote firmness | 600 s | `Quote Policy.firm_seconds` |
| Pillar staleness, tolerance, capabilities, the official calculation, credit limits | none declared | `policy.py`, `capability.py` |

## Open {#open}

Unbuilt parts of the design: the deal tree is the book file with nets and paper written on, not
composed from the fold; a print is not yet one fact feeding both a calibration's archive and a
deal's fixings ([designed, not built](roadmap.md#designed-not-built)); and a trade that would
breach a [credit limit](#credit-limits) is reported, with no approval routed to a credit officer.
The rotation and replay limits are
[trust limits](#trust-limits) and the replay tuple's reach is on
[Model Limitations](../limitations.md#the-engine); which verbs take a seat and whether a rotation
is signed by the key it retires are
[desk decisions](../limitations.md#decisions-waiting-on-the-desk).
