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

"""What the log is allowed to say, and what each saying of it demands of the sayer.

The vocabulary is CLOSED, which is the facts-only law with teeth: `knocked_out` is not a type the
writer declines to validate, it is a type that does not exist. Knocks, expiries, accruals, positions
and lifecycle state are folds over what is here - observations of the world and acts of judgment or
governance.

Three validation rules. BULK NEVER INLINES: a field naming a surface, a plan, a values vector or a
policy document is 64 lowercase hex and the object lives once in the blob store. Surplus keys are
refused everywhere except `policy_declared`, whose shape is versioned by the policy itself. Every
declared string must be non-empty.

A KEYED declaration, the latest under its key standing, may carry `supersedes`: the LSN of the
declaration whose content it replaced, so a return to earlier content is a new fact
(`verbs.restated`). A body filed without it validates as it always did.

`BLOB_FIELDS` declares which of a body's hashes name bytes in the store, so referential closure is
asked the same way by the writer and by a verifier over a log it did not write - not every 64-hex
field is a blob. The closed set is in five parts by what each says (`FACT_TYPES`,
`CUSTODY_TYPES`, `PROVENANCE_TYPES`, `REFERENCE_TYPES`, `WRITER_TYPES`), `EVENT_TYPES` is the
union `validate` consults, and `EVENT_VERB` names the capability verb each type demands - a
transition's narrowed by its body - with
`break_glass_used` answering to the genesis seat alone, and the types only the writer files, in
its own voice (`WRITER`), never gated and never a seat's, wherever their part puts them.
`classify` derives the entitlement class from provenance, so a reclassification is one declaration.
"""
import math

from .errors import MalformedEvent, UnknownEventType

HEX_DIGITS = frozenset('0123456789abcdef')


def is_hash(value):
    """Whether `value` is a content address: 64 lowercase hex."""
    return isinstance(value, str) and len(value) == 64 and HEX_DIGITS.issuperset(value)


def is_text(value):
    """Whether `value` is a non-empty string - a name that names nothing is not a name."""
    return isinstance(value, str) and value != ''


def is_number(value):
    """Whether `value` is a finite JSON number. `bool` is not one, though it is an `int`."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def is_integer(value):
    """Whether `value` is a whole number - an LSN, a position. Floats are refused, not rounded."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_maybe_integer(value):
    """Whether `value` is a whole number or null.

    The one nullable kind, for the replay tuple's `seed`: a job naming no `Random_Seed` is hashed
    with a null, so substituting a zero would record a tuple no result was filed under.
    """
    return value is None or is_integer(value)


def is_coordinates(value):
    """Whether `value` is an object of name -> finite number - a solved coordinate set.

    Closed to finite numbers: a coordinate is a number a desk dealt at, and anything richer is a
    document belonging in the store under its hash.
    """
    return (isinstance(value, dict)
            and all(is_text(name) and is_number(number) for name, number in value.items()))


def is_path(value):
    """Whether `value` is a node of the desk's tree: named segments joined by `/`, a book first."""
    return is_text(value) and '' not in value.split('/')


def is_digests(value):
    """Whether `value` is an object of name -> content hash or null - the files a run read, each
    by what it held, null where the job names none."""
    return (isinstance(value, dict)
            and all(is_text(name) and (digest is None or is_hash(digest))
                    for name, digest in value.items()))


def is_texts(value):
    """Whether `value` is a list of non-empty strings - sentences in their order, perhaps none."""
    return isinstance(value, list) and all(is_text(text) for text in value)


#: `(description, predicate)` per field kind, spelled once so every refusal words it the same way.
#: Appended to, never reordered - the constants below are indexes into this tuple.
KINDS = (
    ('a content hash (64 lowercase hex)', is_hash),
    ('a non-empty string', is_text),
    ('a finite number', is_number),
    ('a whole number', is_integer),
    ('a whole number or null', is_maybe_integer),
    ('an object of name -> finite number', is_coordinates),
    ('a path of named segments', is_path),
    ('an object of name -> content hash or null', is_digests),
    ('a list of non-empty strings', is_texts),
)
HASH, TEXT, NUMBER, INTEGER, MAYBE_INTEGER, COORDINATES, PATH, DIGESTS, TEXTS = range(9)
#: The optional field a keyed declaration names the declaration it replaced by.
SUPERSEDES = ('supersedes', INTEGER)


def _validator(event_type, fields, open_body=False, optional=()):
    """Build the validator for one event type: every field in `fields` present and of its kind,
    and - unless `open_body` - nothing beyond `fields` and `optional`.

    An `optional` field may be absent but is checked exactly as a declared one when present. It is
    still named in this vocabulary, so the surplus rule stays closed.
    """
    declared = tuple(name for name, _ in fields)
    known = declared + tuple(name for name, _ in optional)

    def validate(body):
        if not isinstance(body, dict):
            raise MalformedEvent(
                '{}: the body is {}, not a JSON object - an event body is an object whose fields '
                'are {}'.format(event_type, type(body).__name__, ', '.join(known)))
        for name, kind in fields:
            if name not in body:
                raise MalformedEvent(
                    '{0}: the body has no {1} - a {0} declares {2}; supply {1} or file the fact '
                    'under a type that does not need it'.format(
                        event_type, name, ', '.join(declared)))
            description, check = KINDS[kind]
            if not check(body[name]):
                raise MalformedEvent(
                    '{}: {} is {!r}, which is not {} - correct the field at the submitter; the '
                    'record does not coerce'.format(event_type, name, body[name], description))
        for name, kind in optional:
            if name not in body:
                continue
            description, check = KINDS[kind]
            if not check(body[name]):
                raise MalformedEvent(
                    '{}: {} is {!r}, which is not {} - correct the field at the submitter; the '
                    'record does not coerce'.format(event_type, name, body[name], description))
        if not open_body:
            surplus = sorted(set(body) - set(known))
            if surplus:
                raise MalformedEvent(
                    '{}: the body carries {} beyond {} - the vocabulary is closed at the field '
                    'level too; drop the key, or add it to the type in a versioned amendment of '
                    'this vocabulary'.format(
                        event_type, ', '.join(surplus), ', '.join(known)))

    validate.__name__ = 'validate_' + event_type
    validate.__doc__ = 'Validate a {} body: {}.'.format(event_type, ', '.join(known))
    return validate


_validate_single_fixing = _validator(
    'fixing_observed', (('index', TEXT), ('date', TEXT), ('source', TEXT), ('value', NUMBER)),
    optional=(('low', NUMBER), ('high', NUMBER), SUPERSEDES))
_validate_bulk_fixing = _validator(
    'fixing_observed', (('source', TEXT), ('blob', HASH)), optional=(SUPERSEDES,))


def _validate_fixing_observed(body):
    """Validate a `fixing_observed` body: either one cell `(index, date, source, value[, low, high])`
    or a bulk print blob `(source, blob)` of dated rows."""
    if isinstance(body, dict) and 'blob' in body:
        _validate_bulk_fixing(body)
    else:
        _validate_single_fixing(body)


#: type -> validate(body). The trading vocabulary: observations, then judgment, then governance.
FACT_TYPES = {
    # A fill carries a SIGNED quantity - the position CHANGE in units of the instrument, 1 being the
    # instrument as written - never a position, and an execution reference so a retry is the same
    # fact by construction while two identical clips are two facts. `agreement` and `portfolio` are
    # where the position sits and `price` what it was done at, with the `currency` it was stated in
    # and the `rate` the booking crossed it at where that is not the book's own and the
    # `value_date` its consideration settles on, `ticket` the plan an approval of it signs, `tier`
    # the tier its route fell in, `fell_past` the sentences each tier read before it failed on and
    # `size` the notional the last cap it met read, by its currency; a body carrying none of them
    # validates as it did before.
    'fill': _validator('fill', (
        ('instrument', HASH), ('quantity', NUMBER), ('counterparty', TEXT),
        ('netting_set', TEXT), ('execution_reference', TEXT)),
        optional=(('price', NUMBER), ('agreement', TEXT), ('portfolio', PATH),
                  ('currency', TEXT), ('rate', NUMBER), ('value_date', TEXT), ('ticket', HASH),
                  ('tier', TEXT), ('fell_past', TEXTS), ('size', COORDINATES))),
    # Economics are never edited: an amendment is a new instrument hash linked to the old one,
    # judged at the deepest node holding every position in it, and a trade of its own - `ticket`,
    # `tier`, `fell_past` and `size`, as a fill's.
    'amendment': _validator('amendment', (
        ('instrument', HASH), ('amended_to', HASH)),
        optional=(('portfolio', PATH), ('ticket', HASH), ('tier', TEXT), ('fell_past', TEXTS),
                  ('size', COORDINATES), SUPERSEDES)),
    # A holder's choice, judged as an amendment is: `portfolio` is the deepest node holding every
    # position in the instrument, and a body carrying none is judged at its book.
    'election': _validator('election', (
        ('instrument', HASH), ('choice', TEXT)), optional=(('portfolio', PATH),)),
    # Keyed by (index, date, source), so an administrator's print and a vendor snap are different
    # facts and a republication is a new row under the same key rather than an edit. One fact also
    # carries a bulk blob of dated rows (`{source, blob}`) or single-day OHLC bounds (`low`, `high`).
    'fixing_observed': _validate_fixing_observed,
    # A determination is a fact about a ruling, attributed to the actor the contract vests it in.
    'determination': _validator('determination', (
        ('subject', TEXT), ('ruling', TEXT))),
    # A settlement that moved money says how much, of what, what kind of movement it was, the
    # settlement system's own reference and the agreement it was paid under where it names one; a
    # hold on the payments under an agreement, and its release, the reason; a body carrying none
    # of them validates as it did.
    'status_transition': _validator('status_transition', (
        ('subject', TEXT), ('status', TEXT)),
        optional=(('amount', NUMBER), ('asset', TEXT), ('kind', TEXT), ('reference', TEXT),
                  ('agreement', TEXT), ('reason', TEXT), SUPERSEDES)),
    # A write of the book's market: the act that wrote it, what it moved by name and never a value,
    # and the market's stamp before and after, so a value moved before any declaration has a trail;
    # one moving the book's day carries the rows it leaves unpaid as a close does, to `date`.
    'market_written': _validator('market_written', (
        ('act', TEXT), ('touched', TEXTS), ('before', HASH), ('after', HASH)),
        optional=(('date', TEXT), ('unsettled', HASH))),
    # A market is a name resolved by a fold over these; officialness is a property of the name.
    'market_declared': _validator('market_declared', (
        ('name', TEXT), ('values_hash', HASH)), optional=(SUPERSEDES,)),
    'official_close_declared': _validator('official_close_declared', (
        ('market', TEXT), ('values_hash', HASH)),
        optional=(('date', TEXT), ('unsettled', HASH), SUPERSEDES)),
    # A file a job names, declared by its content under a name the desk gives it. `supersedes` is
    # the declaration whose content this one replaced, so a rollback to an older blob is a new
    # fact while a repeat of the standing one restates its body and coalesces.
    'file_declared': _validator('file_declared', (
        ('name', TEXT), ('kind', TEXT), ('blob', HASH), ('supersedes', MAYBE_INTEGER))),
    # A decision over a plan HASH, so an amended plan is a new hash needing new approval, judged
    # at the portfolio the ticket books into where one is named.
    'approval': _validator('approval', (('plan_hash', HASH),),
                           optional=(('portfolio', PATH), SUPERSEDES)),
    'rejection': _validator('rejection', (('plan_hash', HASH), ('reason', TEXT)),
                            optional=(('portfolio', PATH), SUPERSEDES)),
    'snapshot_registered': _validator('snapshot_registered', (('blob', HASH),)),
    # No blob class reduces or expires except through one of these.
    'retention_declared': _validator('retention_declared', (
        ('blob_class', TEXT), ('policy_blob', HASH))),
    'rehash_declared': _validator('rehash_declared', (('algorithm', TEXT),)),
    'break_glass_used': _validator('break_glass_used', (('reason', TEXT),)),
    # Open-bodied: a policy document's shape is versioned by the policy itself.
    'policy_declared': _validator('policy_declared', (('policy', TEXT),), open_body=True,
                                  optional=(SUPERSEDES,)),
    # A node of the desk's tree, declared at its parent: a book's own path is the firm's to declare.
    'portfolio_declared': _validator('portfolio_declared', (('path', PATH),)),
    'checkpoint': _validator('checkpoint', (
        ('lsn', INTEGER), ('event_hash', HASH), ('signature', TEXT))),
}


#: What the record says about WHICH NUMBERS - the types that pin replay coordinates, said by the
#: thing that produced them rather than by the desk that books against them. A synthetic book is
#: made of `FACT_TYPES`; a provenance chain is made of these.
PROVENANCE_TYPES = {
    # The standing lane's attestation at birth: the replay tuple plus the three objects that make
    # it checkable - the job the plan recompiles from, the values vector, and the result. `lane` is
    # on the row so the record is self-describing, and the verb refuses any lane but standing.
    # `files` is the sha256 of each file the job named as the run read it, beside the tuple.
    'run_completed': _validator('run_completed', (
        ('plan_hash', HASH), ('values_hash', HASH), ('engine_version', TEXT),
        ('seed', MAYBE_INTEGER), ('quasi_seed', INTEGER), ('lane', TEXT), ('job', HASH),
        ('result', HASH)), optional=(('files', DIGESTS),)),
    # Promotion across lanes after the fact: a tuple the hub did not witness, attested only once it
    # re-executed and the bytes reproduced within `tolerance_policy`, which names the hashed policy
    # the comparison was held to. Whether the pin was a cache hit is a fold, not a body field.
    'result_pinned': _validator('result_pinned', (
        ('plan_hash', HASH), ('values_hash', HASH), ('engine_version', TEXT),
        ('seed', MAYBE_INTEGER), ('quasi_seed', INTEGER), ('job', HASH), ('result', HASH),
        ('tolerance_policy', HASH)), optional=(('files', DIGESTS),)),
    # The quoting act, filed when the client ACCEPTS the price. It pins two hashes: the values
    # vector it was struck on, which the booking reports, and the book plan its marginal charge was
    # solved against, which refuses where the book moved outside a firm window. `request` is the
    # relayed client utterance, optional and erased by shredding the class key; `ticket` is the plan
    # the book has once this acceptance lands - the mirror spliced in AND the quote's model pin
    # merged - which is what an approval signs; `portfolio` is where it books.
    'quote_filed': _validator('quote_filed', (
        ('quote_id', TEXT), ('structure', TEXT), ('plan_hash', HASH), ('values_hash', HASH),
        ('solved', COORDINATES), ('edge', NUMBER)),
        optional=(('request', TEXT), ('ticket', HASH), ('portfolio', PATH), SUPERSEDES)),
}


#: The custody vocabulary - what per-seat keys and class-key wrapping put in the record. Ordinary
#: submitted facts, both speaking of bytes by hash rather than carrying them.
CUSTODY_TYPES = {
    # A seat exists because its public key was published. The private half never appears here, and
    # the subject is the pseudonymous reference identity yields, never a name.
    'seat_enrolled': _validator('seat_enrolled', (
        ('subject', TEXT), ('algorithm', TEXT), ('public_key', HASH)), optional=(SUPERSEDES,)),
    # The class key wrapped to one seat. Rewrap on grant change adds one of these; revocation is
    # forward-only, so nothing here ever unwraps.
    'key_wrapped': _validator('key_wrapped', (
        ('class', TEXT), ('subject', TEXT), ('wrap', HASH))),
}

#: The reference vocabulary - who the book trades with and under what paper, said by the seat that
#: keeps the legal documents rather than by the desk that books against them.
REFERENCE_TYPES = {
    # A legal entity is a counterparty the credit unit is; `parent` groups entities, nothing more. A
    # later declaration under one id restates it as a file's does, `supersedes` naming the
    # declaration whose content it replaced - absent from a first declaration, which replaced none.
    'entity_declared': _validator('entity_declared', (
        ('entity', TEXT), ('name', TEXT)), optional=(('parent', TEXT), SUPERSEDES)),
    # An agreement's terms are an instrument - a netting set's, validated by the engine that prices
    # it - cited by address. `kind` is the document's label as its declarer states it. It restates
    # as an entity does; a balance is never here, being settlement.
    'agreement_declared': _validator('agreement_declared', (
        ('agreement', TEXT), ('entity', TEXT), ('kind', TEXT), ('terms', HASH)),
        optional=(SUPERSEDES,)),
}

#: The writer's own type: a denial is a decision and so is appended rather than logged. Said by the
#: writer about a submitter, so the public append refuses this type by name (log.py) and only the
#: writer's own voice, `SpineLog.own`, files it under the actor `writer`.
WRITER_TYPES = {
    'capability_denied': _validator('capability_denied', (
        ('subject', TEXT), ('verb', TEXT), ('book', TEXT), ('attempted_type', TEXT))),
}

#: The closure, total: every type this writer will validate. The parts stay separately named so
#: code meaning "a trading fact" need not mean "anything the writer can hold".
EVENT_TYPES = dict(FACT_TYPES)
EVENT_TYPES.update(CUSTODY_TYPES)
EVENT_TYPES.update(PROVENANCE_TYPES)
EVENT_TYPES.update(REFERENCE_TYPES)
EVENT_TYPES.update(WRITER_TYPES)

#: The capability verbs a policy document grants, spelled once. `validate` names work that happens
#: before the log - the queue asks for it - so no event type demands it. Each is an ACT: who
#: performs it is the deployment's grant, never a name here.
VALIDATE, BOOK, APPROVE, MARK, DOCUMENT, SETTLE, CONFIRM, COLLATERAL, ADMIN = (
    'validate', 'book', 'approve', 'mark', 'document', 'settle', 'confirm', 'collateral', 'admin')
VERBS = (VALIDATE, BOOK, APPROVE, MARK, DOCUMENT, SETTLE, CONFIRM, COLLATERAL, ADMIN)

#: The two authorizations that come from no policy document, named as pseudo-verbs so one evaluator
#: answers every append. `RECOVERY` is the break-glass path, declared at genesis and answerable to
#: the seat genesis named; `WRITER` is the pseudo-verb of the types only the writer files and the
#: actor its own voice uses - a name no seat may take.
RECOVERY = 'break_glass'
WRITER = 'writer'

#: The class every event carries in phase 1. One trading unit, one class; the mechanism ships
#: dormant, and `classify` is where it wakes up.
FIRM_CLASS = 'firm'

#: type -> the verb an append of it demands. Closed over the closed vocabulary: a type with no verb
#: here would be a write nobody could be scoped for or refused for.
EVENT_VERB = {
    # book: putting paper on the record, and everything that moves a position or its terms.
    'fill': BOOK,
    'amendment': BOOK,
    'election': BOOK,
    'quote_filed': BOOK,
    # settle: what the back office pays. A transition's body narrows it - a confirmation is
    # `confirm`, money held under paper `collateral` - read in one place, `capability.verb_for`.
    'status_transition': SETTLE,
    # approve: the second pair of eyes, and the only verb whose refusal is also a decision.
    'approval': APPROVE,
    'rejection': APPROVE,
    # mark: what the market is said to be - the verb mismark monitoring watches.
    'result_pinned': MARK,              # a tuple the hub did not witness, given standing
    'market_written': MARK,             # the book's market written, judged at its book
    'market_declared': MARK,
    'official_close_declared': MARK,
    'fixing_observed': MARK,
    'determination': MARK,              # a ruling where the contract vests the call in an agent
    'file_declared': MARK,              # a market data file or a calendar, by its content
    # document: the paper the book trades under - its counterparties, their agreements and, read
    # off a policy declaration's body (`capability.act_of`), the credit limits set on them.
    'entity_declared': DOCUMENT,
    'agreement_declared': DOCUMENT,
    # admin: governance, custody and the deployment attesting to its own position.
    'policy_declared': ADMIN,           # every policy but the credit limits, `document`'s (act_of)
    'portfolio_declared': ADMIN,        # at the parent of its path - `capability.scope_of`
    'retention_declared': ADMIN,
    'rehash_declared': ADMIN,
    'checkpoint': ADMIN,
    'seat_enrolled': ADMIN,
    'key_wrapped': ADMIN,
    # Outside the document verbs, and outside any document.
    'break_glass_used': RECOVERY,       # the genesis seat's, doc or no doc; anyone else's is denied
    'capability_denied': WRITER,        # never gated, or a denial could itself be denied
    'run_completed': WRITER,            # the hub attesting the runs it executed
    'snapshot_registered': WRITER,      # and the snapshots it took
}

#: type -> what a reader calls an append of it, in a few words, and what it does, in one sentence
#: a reader of the record needs no code for.
EVENT_MEANING = {
    'fill': ('book a trade', "Books a change of a position: a signed quantity of a trade's "
             'terms, under an agreement and in a portfolio, at the price it was done at'),
    'amendment': ('amend a trade', "Restrikes a trade's terms, the position moving onto the new "
                  'terms as a trade of its own'),
    'election': ('elect at expiry', 'Files the choice a holder makes where an expiry vests one, '
                 'such as delivery'),
    'quote_filed': ('accept a quote', 'Files a quote the client accepted, with the market values '
                    'and the book plan it was struck on'),
    'status_transition': ('record a settlement', 'Moves where a payment, a trade or an agreement '
                          'stands: a payment settled, a trade confirmed, money moved under an '
                          "agreement, the bank's payments under an agreement held or released"),
    'approval': ('sign a ticket', "Signs a trade's ticket, the second pair of eyes on it"),
    'rejection': ('refuse a ticket', "Refuses a trade's ticket with the reason why, the trade "
                  'still standing'),
    'result_pinned': ('give a run standing', "Gives a run's numbers standing once the record has "
                      'run them again and they reproduced within the tolerance policy'),
    'market_written': ('write the market', "Files a write of the book's market: who wrote it, "
                       'what it moved by name and the market as it stood before and after'),
    'market_declared': ('name a market', 'Points a market name at a set of market values'),
    'official_close_declared': ('declare the close', "Declares a market's official close for a "
                                'day on the values it stands on'),
    'fixing_observed': ('record a fixing', "Files an index's print for a day, as a source "
                        'published it'),
    'determination': ('record a determination', 'Files a ruling where the contract vests the '
                      'call in an agent'),
    'file_declared': ('declare a data file', 'Declares a market data file or a calendar a job '
                      'names, by its content'),
    'entity_declared': ('declare a legal entity', 'Declares a legal entity the book trades with, '
                        'and the entity it is grouped under'),
    'agreement_declared': ('declare an agreement', 'Declares an agreement with a legal entity, its '
                           "terms a netting set's"),
    'policy_declared': ('declare a policy', 'Declares a policy of the desk - who may do what, the '
                        'approval tiers, the fixings sources, the credit limits, the official '
                        'calculation'),
    'portfolio_declared': ('declare a portfolio', "Declares a node of the book's tree, where a "
                           'position may sit'),
    'retention_declared': ('set a retention period', 'Declares how long a class of stored '
                           'content is kept'),
    'rehash_declared': ('change the hash algorithm', 'Declares the hash algorithm the record '
                        'moves to'),
    'checkpoint': ('sign a checkpoint', 'Files a signed attestation of the record up to its '
                   'latest fact'),
    'seat_enrolled': ('enrol a seat', 'Enrols a seat by publishing what checks its signature'),
    'key_wrapped': ('let a seat read content', 'Lets a seat read a class of encrypted content, '
                    'sealing what unlocks it to that seat'),
    'break_glass_used': ('break the glass', 'Acts through the break-glass path, outside any '
                         'capabilities document, as the seat the record was founded under'),
    'capability_denied': ('record a refusal', "Files, in the record's own voice, the refusal of "
                          'an act a seat holds no grant for'),
    'run_completed': ('attest a run', 'Attests a standing run the desk executed, with what makes '
                      'it replayable'),
    'snapshot_registered': ('register a snapshot', 'Registers a snapshot the desk took of the '
                            'record'),
}

#: Everything the writer's own voice says: the types only it files, and an automatic tier's
#: approval - which the workflow an admin declared decides, rather than a seat.
WRITER_VOICE = tuple(sorted(name for name, verb in EVENT_VERB.items() if verb == WRITER)) + (
    'approval',)

#: What a submitter may name, and what an unknown-type refusal lists: never a type only the
#: writer's own voice files, which would advertise a door that is bolted.
SUBMITTABLE = tuple(sorted(name for name, verb in EVENT_VERB.items() if verb != WRITER))


def classify(event_type, book):
    """The entitlement class of one event, derived from its provenance.

    Declared limitation: phase 1 is one trading unit and one class, so this answers `FIRM_CLASS` for
    every event and the classified-log mechanism ships dormant. The seam lives here rather than at
    the call site, so a second desk is a reclassification through this function's inputs rather than
    a per-object ACL migration.
    """
    return FIRM_CLASS


#: type -> the fields whose value is an address in the blob store. `policy_declared` is listed for
#: its `blob` alone; the rest of an open policy body is the policy's own business.
BLOB_FIELDS = {
    # A trade's own terms. `book` and `amend` fsync the canonical instrument into the store and
    # cite its address, so closure reaches what a position is made of and a replica pulling blobs
    # holds the terms behind every row it folds.
    'fill': ('instrument',),
    'amendment': ('instrument', 'amended_to'),
    'fixing_observed': ('blob',),
    'snapshot_registered': ('blob',),
    'market_declared': ('values_hash',),
    # What a close stands on, and the diary rows it leaves unsettled.
    'official_close_declared': ('values_hash', 'unsettled'),
    # A file's bytes, so a replay of a run that read them reads them off the store.
    'file_declared': ('blob',),
    'retention_declared': ('policy_blob',),
    'policy_declared': ('blob',),
    # Durability ordering binds these like any other citation: no enrollment appends before the key
    # it publishes is fsynced.
    'seat_enrolled': ('public_key',),
    'key_wrapped': ('wrap',),
    # `job` and `result` are bulk. `values_hash` is here because the engine's values hash IS the
    # SHA-256 of that vector's canonical bytes, so citation and address are one number. `plan_hash`
    # is absent because a plan is re-derivable by recompiling `job` at the recorded LSN.
    'run_completed': ('job', 'result', 'values_hash'),
    'result_pinned': ('job', 'result', 'values_hash', 'tolerance_policy'),
    # A quote cites the board it was struck on; the solved coordinates and the edge ride in the body
    # and the plan is re-derivable.
    'quote_filed': ('values_hash',),
    # An agreement's terms, so a replica pulling blobs holds the netting set every position under
    # the agreement is compiled into.
    'agreement_declared': ('terms',),
}


def cited_blobs(event_type, body):
    """`(field, blob id)` for every store address `body` names.

    A field that is absent or is not an address yields nothing rather than raising: body shape is
    the validator's question, and a v1 event must stay verifiable under a later vocabulary.
    """
    if not isinstance(body, dict):
        return ()
    return tuple((name, body[name]) for name in BLOB_FIELDS.get(event_type, ())
                 if is_hash(body.get(name)))


def validate(event_type, body):
    """Raise `UnknownEventType` if `event_type` is outside the closed vocabulary, then
    `MalformedEvent` if `body` is not that type's shape. The type check comes first."""
    check = EVENT_TYPES.get(event_type)
    if check is None:
        raise UnknownEventType(
            'the vocabulary is closed and {!r} is not in it - the log records facts, never '
            'computable consequences, so a knock, an expiry or an accrual is a projection over '
            'what is already here; the types are {}'.format(
                event_type, ', '.join(SUBMITTABLE)))
    check(body)
