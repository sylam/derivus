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

"""The acts a desk performs on the record - booking, amending, lifecycle, decisions, marks, the
files a job names, quotes and runs - and the paper it trades under: its counterparties and their
agreements.

The logic lives here and the engine holds thin delegators, so no module under `derivus/` learns
about users, workflow or storage: everything below takes plain data and injected callables.
`pin_result` therefore takes an EXECUTOR rather than importing one, and the record checks what came
back rather than trusting who ran it, the engine version included. No verb here carries an
authorization check - the writer evaluates capability and lands the refusal as `capability_denied`,
and a second check is a second place to get it wrong. Three verbs do restate a refusal the writer
would give anyway, each on its own arm and each saying so in its own docstring: `apply_lifecycle`,
`complete_run` and `declare_market`.

DECLARED LIMITATION: the desk's `book.json` is still the edge's own file, written after the event
lands. Its rehoming as an LSN-pinned projection is not built, so the log is what is true and the
file is an interim stand-in.
"""
import decimal
import json

from .canon import canonical_bytes, content_hash
from .errors import MalformedEvent, ReplayRefused, UnknownEventType
from .policy import PRIVATE_MARKET, compare, tolerances_in_force
from .vocabulary import is_hash, is_integer, is_number, is_text

#: The three attestation lanes, which are the three answers to "will this output be cited by a
#: fact". `telemetry` is a repaint, superseded before anything could cite it; `curiosity` is a
#: what-if nobody will cite either; `standing` is a run a fact is about to name.
TELEMETRY = 'telemetry'
CURIOSITY = 'curiosity'
STANDING = 'standing'
LANES = (TELEMETRY, CURIOSITY, STANDING)
#: The lanes that mint an event. A tuple rather than an equality test, so admitting a second lane
#: moves nothing else.
MINTING = (STANDING,)

#: What `apply_lifecycle` may file: the holder's act, the world's observation, and a ruling a
#: contract vests in an agent. A knock, an expiry or an accrual is a consequence of terms plus one
#: of these, so it is a projection rather than a fact.
LIFECYCLE_TYPES = ('election', 'fixing_observed', 'determination')

#: The five coordinates a reported number replays from, named here so the claim a verb is handed
#: and the body it writes cannot part company. The files a run read ride beside them, never in
#: them: `plan_hash` already covers a file's sections and `values_hash` its values.
REPLAY_FIELDS = ('plan_hash', 'values_hash', 'engine_version', 'seed', 'quasi_seed')

#: What a declared file is to a job naming it: its market data file, or its calendar.
FILE_KINDS = ('market', 'calendar')

#: What a settlement may move, and the one status money moves under. A `payment` settles the diary
#: row its subject keys, as a bare `settled` does, under the agreement it names where it names one,
#: and a `premium` the row a priced fill's consideration is announced as; a `fee` is money a trade
#: cost that no row announced, filed on its instrument; `collateral` and `margin` move a balance
#: held under an agreement. Only the two that settle a row move a state (`SETTLES`) - the others
#: move money and nothing else. A trade matched with its counterparty is `confirmed`, and one whose
#: counterparty's confirmation states other terms `disputed` with its reason, each filed against its
#: fill key, the later standing (`CONFIRMATION`).
PAYMENT, FEE, COLLATERAL, MARGIN, PREMIUM = 'payment', 'fee', 'collateral', 'margin', 'premium'
MOVEMENTS = (PAYMENT, FEE, COLLATERAL, MARGIN, PREMIUM)
HELD = (COLLATERAL, MARGIN)
SETTLES = (PAYMENT, PREMIUM)
SETTLED, CONFIRMED, DISPUTED = 'settled', 'confirmed', 'disputed'
CONFIRMATION = (CONFIRMED, DISPUTED)
#: A hold on the bank's payments under an agreement, and its release: statuses filed against the
#: agreement, each stating its reason.
ON_HOLD, RELEASED = 'held', 'released'
HOLDS = (ON_HOLD, RELEASED)
#: Where a transition's whole subject is read, said where a shortened one is refused.
WHOLE_KEY = (" - name the whole of it: a row's or a fill's is the `key` its worklist or diary row "
             "carries, a fee's its trade's `instrument`")
#: Which way money moves by the sign of its amount from the bank's side, and who pays whom.
RECEIVES, PAYS = 'receives', 'pays'
DIRECTIONS = {RECEIVES: '{} pays the bank', PAYS: 'the bank pays {}'}
#: ISO 4217's minor units where a currency's are not two: the places its cash moves in.
MINOR_UNITS = dict(
    dict.fromkeys(('BIF', 'CLP', 'DJF', 'GNF', 'ISK', 'JPY', 'KMF', 'KRW', 'PYG', 'RWF', 'UGX',
                   'UYI', 'VND', 'VUV', 'XAF', 'XOF', 'XPF'), 0),
    **dict.fromkeys(('BHD', 'IQD', 'JOD', 'KWD', 'LYD', 'OMR', 'TND'), 3), CLF=4, UYW=4)

#: The book a marks job is filed under - `marks:<book>@<lsn>`, a name no book carries so a compile
#: writes no position into it, the position its cut read the book at following the LAST '@'.
MARKS = 'marks:'


def marks_name(book, cut=None):
    """The name a marks job of `book` is filed under, cut at the position `cut` where one is
    named."""
    return MARKS + book + ('' if cut is None else '@{}'.format(cut))


def marks_of(reference):
    """`(book, cut)` for the name a marks job is filed under - `cut` None where it names no
    position - or None where `reference` names no marks job."""
    if not isinstance(reference, str) or not reference.startswith(MARKS):
        return None
    book, at, cut = reference[len(MARKS):].rpartition('@')
    return (book, int(cut)) if at and cut.isdigit() else (reference[len(MARKS):], None)


def fill_key(instrument, execution_reference):
    """The stable id of one fill, which a confirmation is filed against: the content hash of its
    instrument and the reference it was executed under."""
    return content_hash({'instrument': instrument, 'execution_reference': execution_reference})


def moved_under(body):
    """The agreement a transition's `body` moved under: the subject of a balance held under one
    (`HELD`) or of a hold on its payments (`HOLDS`), else the agreement it names, or None."""
    return body.get('subject') if body.get('kind') in HELD or body.get('status') in HOLDS else \
        body.get('agreement')


def minor(amount, currency):
    """`amount` of `currency` in whole minor units (`MINOR_UNITS`, two places where it names none):
    the shortest decimal the number reads as, rounded half to even."""
    return int(decimal.Decimal(repr(float(amount))).scaleb(MINOR_UNITS.get(currency, 2))
               .to_integral_value(decimal.ROUND_HALF_EVEN))


def struck(amount, currency):
    """`amount` of `currency` struck in its whole minor units (`minor`): the amount that moves."""
    return minor(amount, currency) / 10 ** MINOR_UNITS.get(currency, 2)


def money(amount, currency):
    """`amount` of `currency` as a sentence states it: struck in whole minor units (`minor`),
    grouped in thousands, its places written where it holds part of a unit, and the currency
    named after it - `80,000 USD`, `1,208,326.67 USD`."""
    places, units = MINOR_UNITS.get(currency, 2), minor(amount, currency)
    whole, part = divmod(abs(units), 10 ** places)
    return '{}{:,}{} {}'.format('-' if units < 0 else '', whole,
                                '.{:0{}d}'.format(part, places) if part else '', currency)


def direction(amount):
    """Which way `amount`, signed from the bank's side, moves (`DIRECTIONS`): None where it moves
    nothing or is not known."""
    return None if not amount else RECEIVES if amount > 0 else PAYS


def who_pays(amount, currency, client=None):
    """`amount` of `currency`, signed from the bank's side, as who pays whom and how much
    (`DIRECTIONS`, `money`) - `the client pays the bank 375,969.22 USD`, the client by the name
    `client` where one is given."""
    return '{} {}'.format(DIRECTIONS[direction(amount)].format(client or 'the client'),
                          money(abs(amount), currency)) if amount else 'no money moves'


def paid(amount, currency, movements, agreement=None):
    """`(settled, outstanding)` - the money standing in `movements` (`cash` rows) against a row
    owing `amount` of `currency`, signed from the bank's side: what they moved in its currency
    under its `agreement` - every one where it names none - summed in whole minor units (`minor`),
    and what of the amount that leaves, negative past it. None where the amount is not determined
    or no money in its currency stands against it: money is compared in the currency it is owed in
    or not at all."""
    counted = [row['amount'] for row in movements if row['asset'] == currency
               and (agreement is None or row['agreement'] in (None, agreement))]
    if amount is None or not counted:
        return None
    places, owed = MINOR_UNITS.get(currency, 2), minor(amount, currency)
    settled = sum(minor(moved, currency) for moved in counted)
    return settled / 10 ** places, (owed - settled) / 10 ** places


def settlement(amount, currency, filed, movements, agreement=None):
    """`(status, paid)` - what the record reads of a row owing `amount` of `currency`, signed from
    the bank's side: `filed` is the transition standing against its key (a `lifecycle` row, None
    where none stands) and `movements` the `cash` rows of the kinds that settle a row against it.

    A filing that moved no money reads as filed, so a bare `settled` settles the row as due. One
    that moved money settles a row of a determined amount once what moved in its currency reaches
    it (`paid`), an overpayment included; until then `status` is None, the row reading as due, and
    `paid` says what is `settled` and what is `outstanding`. Money in no currency the row is due in
    is compared with nothing, and the filing reads as filed.
    """
    if filed is None:
        return None, {}
    reading = paid(amount, currency, movements, agreement)
    if reading is None or filed['lsn'] not in {row['lsn'] for row in movements}:
        return filed['status'], {}
    settled, outstanding = reading
    if outstanding * amount <= 0:
        return SETTLED, {}
    return None, {'settled': settled, 'outstanding': outstanding}


def check_lane(lane):
    """`lane` if it is one of `LANES`, otherwise `MalformedEvent` naming them."""
    if lane not in LANES:
        raise MalformedEvent(
            'lane {!r} is not one of {} - a run is recorded IFF its output will be cited by a '
            'fact, so a lane is that decision written down: {} for a reading that is superseded '
            'before anything could cite it, {} for a what-if, {} for a run a fact is about to name'
            .format(lane, ', '.join(LANES), TELEMETRY, CURIOSITY, STANDING))
    return lane


def mints(lane):
    """Whether a run in `lane` appends anything at all. Telemetry and curiosity mint nothing, since
    an event about a number no fact will cite is a row every later fold must read."""
    return check_lane(lane) in MINTING


def book(log, actor, instrument, quantity, counterparty, netting_set, execution_reference,
         book=None, effective_time=None, price=None, agreement=None, portfolio=None,
         currency=None, rate=None, ticket=None, value_date=None):
    """Book a fill, returning the envelope plus the instrument's address.

    `instrument` is the canonical JSON of the deal's terms as bytes - the caller canonicalises,
    since the spelling of an instrument is the engine's own - and its hash is the instrument id, so
    booking the same strike twice files two events against one store row.

    `execution_reference` is required and has no default. It is what makes a retry the same fact by
    construction, coalescing onto the LSN it already has, and two legitimately identical clips two
    facts. `quantity` is the signed position CHANGE in units of the instrument - 1 is the instrument
    as written, -1 closes it, -0.5 unwinds half - never a position: position is a fold. `agreement`
    and `portfolio` say where the position sits and `price` what it was done at, each filed only
    where stated. A price names the `currency` it is stated in, and one stated in another currency
    than the book's the `rate` the booking crossed it at - units of the book's currency per unit of
    it - so the consideration is on the record as it was agreed and as it was booked, and
    `value_date` the day it settles. `ticket` is what an approval of this booking signs. The
    instrument blob is fsynced before the event citing it appends.
    """
    body = fill(log, instrument, quantity, counterparty, netting_set, execution_reference,
                price=price, agreement=agreement, portfolio=portfolio, currency=currency,
                rate=rate, value_date=value_date)
    if ticket is not None:
        body['ticket'] = _pinned(ticket, 'ticket')
    envelope = log.append('fill', body, actor=actor, book=book, effective_time=effective_time)
    return dict(envelope, instrument=body['instrument'])


def fill(log, instrument, quantity, counterparty, netting_set, execution_reference, price=None,
         agreement=None, portfolio=None, currency=None, rate=None, value_date=None):
    """The body `book` files, every field it asserts checked and the instrument blob fsynced -
    what a caller routing the fill first asks the writer about before anything appends."""
    address = _blob(log, instrument, 'the canonical instrument')
    if not is_number(quantity):
        raise MalformedEvent(
            'book: quantity is {!r} - a fill carries a SIGNED quantity of the instrument, as a '
            'finite number; a position is the sum of its fills, never stated'.format(quantity))
    body = {'instrument': address, 'quantity': quantity,
            'counterparty': _name(counterparty, 'counterparty', 'book'),
            'netting_set': _name(netting_set, 'netting_set', 'book'),
            'execution_reference': _name(execution_reference, 'execution_reference', 'book')}
    if price is not None:
        if not is_number(price):
            raise MalformedEvent(
                'book: price is {!r} - what a fill was done at is a finite number in the '
                'instrument\'s own quote, or it is left out'.format(price))
        body['price'], body['currency'] = price, _name(currency, 'currency', 'book')
    if price is None and (currency, rate) != (None, None) or rate is not None and not (
            is_number(rate) and rate > 0):
        raise MalformedEvent(
            'book: a `currency` is what a price is stated in, and a `rate` what one in another '
            'currency was crossed at, a positive number - this states price {!r}, currency {!r} '
            'and rate {!r}'.format(price, currency, rate))
    if rate is not None:
        body['rate'] = rate
    if value_date is not None:
        if price is None:
            raise MalformedEvent(
                'book: value_date {!r} is the day a fill\'s consideration settles, and this fill '
                'states no price - there is no consideration to date'.format(value_date))
        body['value_date'] = day(value_date)
    return _placed(body, 'book', agreement=agreement, portfolio=portfolio)


def amend(log, actor, instrument, amended_to, book=None, effective_time=None, portfolio=None):
    """Amend a booked deal: a new instrument hash linked to the old one. Returns the envelope plus
    both addresses.

    Economics are never edited, so this is a second row saying these terms became those. Both
    instruments are registered because both are cited; the old one dedups to the address it already
    has, so a deal booked before this home existed still closes referentially. Terms that
    canonicalise to the same hash raise `MalformedEvent`. `portfolio` is the deepest node holding
    every position in the terms, which is where it is judged. A restrike the log already holds,
    since undone, is a new fact naming what moved the terms last (`moved`).
    """
    from .projections import PROJECTORS, fold

    body = amendment(log, instrument, amended_to, portfolio=portfolio)
    envelope = keyed(log, 'amendment', body, lambda: moved(
        fold(log, PROJECTORS['positions']), body['instrument']), actor, book=book,
        effective_time=effective_time)
    return dict(envelope, instrument=body['instrument'], amended_to=body['amended_to'])


def moved(positions, instrument):
    """The LSN of the fact that last moved a position in `instrument`, read off the `positions`
    fold's state, or None where it holds none."""
    return max((row['last_lsn'] for under in positions.get(instrument, {}).values()
                for row in under.values()), default=None)


def amendment(log, instrument, amended_to, portfolio=None):
    """The body `amend` files, both instruments' blobs fsynced and terms that did not move
    refused - what a caller routing the restrike first asks the writer about."""
    was = _blob(log, instrument, 'the canonical instrument as it was')
    now = _blob(log, amended_to, 'the canonical instrument as amended')
    if was == now:
        raise MalformedEvent(
            'amend: the amended terms canonicalise to the same instrument {} - an amendment is a '
            'NEW instrument hash linked to the old one, so terms that did not move are not an '
            'amendment; file the operational fact as a status_transition instead'.format(was))
    return _placed({'instrument': was, 'amended_to': now}, 'amend', portfolio=portfolio)


def apply_lifecycle(log, actor, event_type, body, book=None, effective_time=None):
    """File one lifecycle fact - an election, a fixing observation, or a determination.

    Anything outside `LIFECYCLE_TYPES` raises `UnknownEventType`, restating the closure on this
    verb's own arm: the writer would refuse a knock as an unknown type but would accept a `fill`
    submitted here. A knock, an expiry or an accrual is a consequence of terms plus one of the three
    and is read off a projection. A determination is a fact about a ruling, not about the touch it
    rules on. A print is keyed by its `(index, date, source)`, a sheet of prints by the cells it
    states, and both are filed by `keyed`. An election's `portfolio`, where its body carries one,
    is the node it is judged at, as an amendment's is.
    """
    if event_type not in LIFECYCLE_TYPES:
        raise UnknownEventType(
            'apply_lifecycle does not file {!r}: it files {} and nothing else, because those are '
            'the three lifecycle FACTS - the holder\'s act, the world\'s observation, and a ruling '
            'a contract vests in an agent. Everything else a lifecycle produces - a knock, an '
            'expiry, an accrual - is a CONSEQUENCE of terms plus one of those three, so it is '
            'derived by a fold over what is already here and never stored; storing it would be a '
            'second source of truth about whether the barrier fired. File the observation the '
            'consequence follows from, and read the consequence off the projection. An operational '
            'state a party MOVED - a settlement paid, a confirmation matched - is a fact rather '
            'than a consequence, and `transition` files it'.format(
                event_type, ', '.join(LIFECYCLE_TYPES)))
    if event_type == 'fixing_observed':
        if isinstance(body, dict) and 'blob' in body:
            return keyed(log, event_type, body, lambda: _sheet_standing(log, body), actor,
                         book=book, effective_time=effective_time)
        _check_bar(body)
        return keyed(log, event_type, body, lambda: standing_under(
            log, 'lifecycle', 'fixings', *(body[field] for field in ('index', 'date', 'source'))),
            actor, book=book, effective_time=effective_time)
    return log.append(event_type, body, actor=actor, book=book, effective_time=effective_time)


def _sheet_standing(log, body):
    """The latest LSN the fold has in force under any cell the print sheet `body` states, or None:
    what a sheet filed again restates itself over, as a single print does over its own cell."""
    cells = standing_under(log, 'lifecycle', 'fixings', state=True)
    return max((cell['lsn'] for row in json.loads(log.store.get(body['blob']))['rows']
                for cell in [cells.get(row['index'], {}).get(row['date'], {}).get(body['source'])]
                if cell is not None), default=None)


def _check_bar(row, where='fixing_observed'):
    """Validate optional `low`/`high` bar bounds beside `value` (`low <= value <= high`)."""
    if not isinstance(row, dict):
        return
    value = row.get('value')
    if not is_number(value):
        return
    low, high = row.get('low'), row.get('high')
    if low is not None and is_number(low) and float(low) > float(value):
        raise MalformedEvent('{}: low ({!r}) exceeds value ({!r})'.format(where, low, value))
    if high is not None and is_number(high) and float(high) < float(value):
        raise MalformedEvent('{}: high ({!r}) is below value ({!r})'.format(where, high, value))


def file_prints(log, actor, source, rows, book=None, effective_time=None):
    """File a batch of dated prints (close plus optional `low`/`high` bar bounds) from `source` as
    one `fixing_observed` fact citing a content-addressed blob. Every row folds into the same
    `(index, date, source)` state as a single `fixing_observed` fact."""
    if not is_text(source):
        raise MalformedEvent('file_prints: source must be a non-empty string, not {!r}'.format(source))
    if not isinstance(rows, (list, tuple)) or not rows:
        raise MalformedEvent('file_prints: rows must be a non-empty list of print dicts')
    normalised = []
    allowed = {'index', 'date', 'value', 'low', 'high'}
    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            raise MalformedEvent('file_prints: row {} is not an object'.format(pos))
        extra = sorted(set(row) - allowed)
        if extra:
            raise MalformedEvent('file_prints: row {} carries unexpected keys {}'.format(
                pos, ', '.join(extra)))
        if not is_text(row.get('index')) or not is_text(row.get('date')) or not is_number(row.get('value')):
            raise MalformedEvent(
                'file_prints: row {} must state text index, text date and finite value'.format(pos))
        for bound in ('low', 'high'):
            if bound in row and not is_number(row[bound]):
                raise MalformedEvent('file_prints: row {} {} must be a finite number'.format(pos, bound))
        _check_bar(row, 'file_prints row {}'.format(pos))
        clean = {'index': row['index'], 'date': row['date'], 'value': float(row['value'])}
        if 'low' in row:
            clean['low'] = float(row['low'])
        if 'high' in row:
            clean['high'] = float(row['high'])
        normalised.append(clean)
    digest = log.store.put(canonical_bytes({'rows': normalised}))
    return apply_lifecycle(log, actor, 'fixing_observed', {'source': source, 'blob': digest},
                           book=book, effective_time=effective_time)


def transition(log, actor, subject, status, book=None, effective_time=None, amount=None,
               asset=None, kind=None, reference=None, agreement=None, reason=None):
    """Move the operational state a party put a subject in - a settlement paid, a confirmation
    matched - and return the envelope.

    `subject` is an ADDRESS: the derived cashflow key a diary row carries, or the instrument a
    trade books under. The vocabulary takes any name there, because a later subject may be keyed
    another way, and this verb is the narrower one - a state filed against something nobody can
    resolve is a state nobody can read back.

    WHETHER THE BOOK ANNOUNCES A ROW under that key is not asked here. The record holds what it was
    told and a fold says what answers for it, so a transition against a key the diary has dropped
    is a FACT this verb files and an invariant the oracle reads, never a refusal at the writer.

    A SETTLEMENT THAT MOVED MONEY SAYS HOW MUCH: the signed `amount` from the bank's side -
    received positive, paid or posted negative - the `asset` it is an amount of, its `kind`, and
    the settlement system's own `reference`, under which a retry is the same fact, two identical
    movements are two, and a corrected amount restates the one it corrects; and the `agreement` it
    was paid under, which the cash fold shares it within. See `_movement`.

    A HOLD ON THE BANK'S PAYMENTS is the status `held` filed against an agreement the record
    declares, with its `reason`, and `released` its release, with its own; a second hold restates
    the reason, and a release with no hold standing refuses. See `_hold`. A DISPUTED CONFIRMATION
    states its `reason` too, and a later `confirmed` against its fill key clears it.

    A state is keyed by its subject and a movement by its reference, each filed by `keyed`, and a
    confirmation or a dispute over what it answers to (`confirmed_over`).
    """
    body = {'subject': subject, 'status': _name(status, 'status', 'transition')}
    if reason is not None and status not in HOLDS + (DISPUTED,):
        raise MalformedEvent(
            'transition: a reason is what a hold on payments, its release and a disputed '
            'confirmation state, and this says {!r} - file the state without one'.format(status))
    if status == DISPUTED and not is_text(reason):
        raise MalformedEvent(
            "transition: a confirmation is disputed for a reason - what the counterparty's "
            'confirmation states other than the ticket - and this states none: file it with one')
    if amount is None:
        stated = [field for field, value in (('asset', asset), ('kind', kind),
                                             ('reference', reference), ('agreement', agreement))
                  if value is not None]
        if stated:
            raise MalformedEvent(
                'transition: {} describe money that moved and no amount was stated - file the '
                'amount with them, or none of them for a state that moved no money'.format(
                    ', '.join(stated)))
        if status in HOLDS:
            body.update(_hold(log, subject, status, reason))
        else:
            body['subject'] = _pinned(subject, 'subject', WHOLE_KEY)
            if status == DISPUTED:
                body['reason'] = reason
        key = ('lifecycle', 'transitions', subject)
    else:
        body.update(_movement(log, subject, status, amount, asset, kind, reference,
                              effective_time, agreement))
        key = ('cash', reference)
    return keyed(log, 'status_transition', body, lambda: confirmed_over(log, subject)
                 if status in CONFIRMATION else standing_under(log, *key), actor, book=book,
                 effective_time=effective_time)


def confirmed_over(log, subject):
    """The LSN a confirmation or a dispute of `subject` said again is filed over (`keyed`): the one
    standing under it, or the fill or restrike its clip was last ticketed by where that is later.
    So a confirmation of terms restruck since is a new fact naming the restrike, and one of the
    terms in force coalesces."""
    from .projections import PROJECTORS, fold

    answered = [standing_under(log, 'lifecycle', 'confirmations', subject)] + [
        clip['lsn'] for instrument in fold(log, PROJECTORS['positions']).values()
        for under in instrument.values() for row in under.values() for clip in row['tickets']
        if fill_key(clip['instrument'], clip['execution_reference']) == subject]
    return max((lsn for lsn in answered if lsn is not None), default=None)


def _last_verdict(log, plan_hash, actor):
    """The LSN of `actor`'s latest verdict (`approval` or `rejection`) on `plan_hash`, or None."""
    rows = standing_under(log, 'decisions', 'plans', plan_hash, state=True) or ()
    return max((row['lsn'] for row in rows if row['actor'] == actor), default=None)


def approve(log, actor, plan_hash, book=None, effective_time=None, portfolio=None):
    """Sign a plan: an approval over the hash that identifies the ticket, judged at the `portfolio`
    the ticket books into where one is named.

    Retried while already the seat's latest verdict it coalesces onto the LSN it already has; after
    an intervening rejection by the same seat it appends a new approval superseding that rejection.
    An amended plan is a different hash and so is a different signature.
    """
    body = _placed({'plan_hash': _pinned(plan_hash, 'plan_hash')}, 'approve', portfolio=portfolio)
    return keyed(log, 'approval', body, lambda: _last_verdict(log, body['plan_hash'], actor),
                 actor, book=book, effective_time=effective_time)


def reject(log, actor, plan_hash, reason, book=None, effective_time=None, portfolio=None):
    """Refuse a plan, with the reason on the row, judged where `approve` is.

    The reason is required and has no default: a verdict is never withdrawn, so a rejection nobody
    can read the grounds of is one nothing can be filed against later. Retried while already the
    seat's latest verdict it coalesces; after an intervening approval it appends a new rejection.
    """
    body = _placed({'plan_hash': _pinned(plan_hash, 'plan_hash'),
                    'reason': _name(reason, 'reason', 'reject')}, 'reject', portfolio=portfolio)
    return keyed(log, 'rejection', body, lambda: _last_verdict(log, body['plan_hash'], actor),
                 actor, book=book, effective_time=effective_time)


def declare_portfolio(log, actor, path, effective_time=None):
    """Declare a node of the desk's tree - a path whose top node is the book it is filed under -
    and return the envelope. Judged at its parent, so `admin` at `BANK/FX` declares
    `BANK/FX/Options` and a book itself is the firm's to declare. One path declared twice by one
    seat is one fact."""
    return log.append('portfolio_declared', {'path': path}, actor=actor,
                      book=_name(path, 'path', 'declare_portfolio').split('/')[0],
                      effective_time=effective_time)


def declare_market(log, actor, name, values, effective_time=None):
    """Point a market name at a values vector, returning the envelope plus the vector's address.

    Officialness is a property of the name, never of the data: every values vector lives identically
    in the store, and `official` moves onto one only by a declaration from a `mark`-scoped actor. A
    `private/<subject>/<name>` scratch market is the same call under a different name, with one
    rule: SELF-DECLARED MEANS SELF-DECLARED, so the subject in the name must be the seat declaring
    it. Otherwise a seat could mint a market inside another's namespace and own it while the named
    seat was refused their own prefix, and a reader would have two answers to who owns one board.
    A name is filed by `keyed`. Firm-level, so it carries no book.
    """
    name = _own(_name(name, 'name', 'declare_market'), actor, 'declare_market')
    address = _blob(log, values, 'the values vector')
    envelope = keyed(log, 'market_declared', {'name': name, 'values_hash': address},
                     lambda: standing_under(log, 'markets', 'names', name), actor,
                     effective_time=effective_time, blob_refs=(address,))
    return dict(envelope, name=name, values_hash=address)


def declare_close(log, actor, market, values, effective_time=None, date=None, unsettled=None):
    """Declare the official close on `market` over a values vector, returning the envelope plus the
    vector's address.

    The values are blobbed exactly as `declare_market` blobs them, so a close and the mark it stands
    on are one address. A SECOND close on one market supersedes the first rather than correcting it
    - the `markets` fold names the LSN it stands over - so a day restated is two facts and an as-at
    read taken before the restatement still reads what it read. A close is keyed by its market and
    day and filed by `keyed`. Firm-level, so it carries no book.

    The owner rule is `declare_market`'s and is asked here for the same reason: a close is one way
    of declaring what a name stands on, and one landing inside another seat's `private/` namespace
    would be a board its owner never declared and the only reader who can resolve it.

    `date` is the calendar day the close is declared FOR (`YYYY-MM-DD`), which is what a cash
    movement on that day is converted at - a close struck the next morning is still that day's.
    `unsettled` is the canonical bytes of the diary rows due by that day and not settled, which the
    close carries, blobbed and cited, so a row the book's diary stops reading is still read.
    """
    from .log import now_stamp

    address = _blob(log, values, 'the values vector this close stands on')
    body = {'market': _own(_name(market, 'market', 'declare_close'), actor, 'declare_close'),
            'values_hash': address}
    if date is not None:
        body['date'] = day(date)
    if unsettled is not None:
        body['unsettled'] = _blob(log, unsettled, 'the rows this close leaves unsettled')
    # the markets fold files a close under its date, else the day it is true on
    envelope = keyed(log, 'official_close_declared', body, lambda: standing_under(
        log, 'markets', 'days', body['market'], date or (effective_time or now_stamp())[:10]),
        actor, effective_time=effective_time,
        blob_refs=(address,) + ((body['unsettled'],) if unsettled is not None else ()))
    return dict(envelope, market=market, values_hash=address)


def declare_file(log, actor, name, kind, data):
    """Declare `data`, the bytes of a file a job names, under `name` as its `kind`, returning the
    envelope plus their address - the sha256 of the bytes, the digest a run of the job reports
    reading and a replay of that run reads them by.

    One name stands at a time, the latest. The body names the declaration whose content this one
    replaced (`supersedes`), so a rollback to an older blob is a new fact, and a repeat of the
    standing blob restates the standing body, which the writer coalesces. Firm-level, so it carries
    no book.
    """
    if kind not in FILE_KINDS:
        raise MalformedEvent(
            'a declared file\'s kind is {!r}, not one of {} - a job names a market data file and '
            'a calendar'.format(kind, ', '.join(FILE_KINDS)))
    name = _own(_name(name, 'name', 'declare_file'), actor, 'declare_file')
    address = _blob(log, data, 'the file')
    body = restated(log, standing_under(log, 'files', name),
                    {'name': name, 'kind': kind, 'blob': address, 'supersedes': None})
    envelope = log.append('file_declared', body, actor=actor, blob_refs=(address,))
    return dict(envelope, name=name, blob=address)


def declare_entity(log, actor, entity, name, parent=None, effective_time=None):
    """Declare a legal entity the book may trade with, and return the envelope.

    `entity` is its id as the deployment's legal system knows it and `name` what a reader is shown,
    which identifies one entity: a name standing under another id, read as a person reads it with
    case and spacing set aside, raises `MalformedEvent`.
    `parent` groups it under another entity and says nothing else. A second declaration under one
    id restates it as `declare_file` restates a file: a return to earlier content is a new fact
    naming the one it replaced, and a repeat of the content in force coalesces. Firm-level, so it
    carries no book.
    """
    body = {'entity': _name(entity, 'entity', 'declare_entity'),
            'name': _name(name, 'name', 'declare_entity')}
    if parent is not None:
        body['parent'] = _name(parent, 'parent', 'declare_entity')
    standing = standing_under(log, 'entities', state=True)

    def read(text):
        return ' '.join(text.split()).casefold()

    holder = next((held for held, row in standing.items()
                   if held != entity and read(row['name']) == read(name)), None)
    if holder is not None:
        raise MalformedEvent(
            'declare_entity: the name {!r} stands under entity {!r}, and a name identifies one '
            'legal entity - restate {!r} if this is that entity, or give {!r} a name of its '
            'own'.format(standing[holder]['name'], holder, holder, entity))
    return log.append('entity_declared', restated(
        log, standing.get(entity, {}).get('lsn'), body), actor=actor,
        effective_time=effective_time)


def declare_agreement(log, actor, agreement, entity, kind, terms, effective_time=None):
    """Declare an agreement with a legal entity, returning the envelope plus the terms' address.

    `terms` is the canonical JSON of the netting set the agreement's positions are compiled into,
    as bytes - the caller canonicalises and validates, the engine knowing what a netting set may
    say - and `kind` the document's label as its declarer states it. The id belongs to one entity:
    an id standing under another entity raises `MalformedEvent`. A second declaration under one id
    restates the agreement as `declare_entity` restates an entity. Firm-level, so it carries no
    book.
    """
    standing = standing_under(log, 'agreements', agreement, state=True) or {}
    if standing and standing['entity'] != entity:
        raise MalformedEvent(
            "the agreement {!r} stands under entity {!r}, and an agreement's "
            'id belongs to one legal entity - declare the agreement with {!r} under an id of its '
            'own'.format(agreement, standing['entity'], entity))
    address = _blob(log, terms, 'the canonical agreement terms')
    body = restated(log, standing.get('lsn'), {
        'agreement': _name(agreement, 'agreement', 'declare_agreement'),
        'entity': _name(entity, 'entity', 'declare_agreement'),
        'kind': _name(kind, 'kind', 'declare_agreement'), 'terms': address})
    envelope = log.append('agreement_declared', body, actor=actor, effective_time=effective_time,
                          blob_refs=(address,))
    return dict(envelope, agreement=agreement, terms=address)


def file_quote(log, actor, quote_id, structure, plan_hash, values, solved, edge,
               request=None, ticket=None, book=None, effective_time=None, portfolio=None):
    """File a quote: two hashes pinned, what was solved, and what the desk took for it.

    Two hashes because a quote goes stale in two unrelated ways (see `firmness`). `values` is the
    vector the quote was struck on, as bytes, and its address becomes the pinned `values_hash`.
    `plan_hash` is the book plan the marginal charge was solved against and is not stored, since a
    plan recompiles.

    `request` is the relayed client utterance - free text, optional and erasable: the body is sealed
    under its class key, so shredding that key erases the utterance while the chain still verifies.
    The same string in the envelope would be permanent.

    `ticket` is the plan an approval of this quote would sign, a different hash for every quote,
    and `portfolio` the node it books into. Optional, because a body filed before them validates
    exactly as it did. A quote is keyed by its id and filed by `keyed`.
    """
    address = _blob(log, values, 'the values vector this quote was struck on')
    body = {'quote_id': _name(quote_id, 'quote_id', 'file_quote'),
            'structure': _name(structure, 'structure', 'file_quote'),
            'plan_hash': _pinned(plan_hash, 'plan_hash'), 'values_hash': address,
            'solved': solved, 'edge': edge}
    if request is not None:
        body['request'] = request
    if ticket is not None:
        body['ticket'] = _pinned(ticket, 'ticket')
    envelope = keyed(log, 'quote_filed', _placed(body, 'file_quote', portfolio=portfolio),
                     lambda: standing_under(log, 'quotes', body['quote_id']), actor, book=book,
                     effective_time=effective_time, blob_refs=(address,))
    return dict(envelope, quote_id=quote_id, plan_hash=body['plan_hash'], values_hash=address)


def complete_run(log, lane, claim, job, values, result, book=None, effective_time=None,
                 files=None):
    """The standing lane's attestation at birth, in the writer's own voice: the hub that executed
    the run is what says it ran. Returns the envelope plus the three addresses.

    `claim` is the replay tuple as the engine reports it; `job`, `values` and `result` are the three
    objects that make it checkable, as bytes. The values address is checked against the claimed
    `values_hash` rather than believed. `plan_hash` is not checked here, since checking it means
    compiling; an auditor recompiles it from the `job` blob at this LSN. `files` is the sha256 of
    each file the job names as the run read it, filed beside the tuple where stated. A lane that
    mints nothing raises `MalformedEvent` rather than being dropped silently.
    """
    if not mints(lane):
        raise MalformedEvent(
            'complete_run was asked to attest a {} run: only the {} lane mints, because a run is '
            'recorded IFF its output will be cited by a fact - a repaint and a what-if are '
            'superseded before anything cites them. Run it and report it; do not record it'.format(
                lane, STANDING))
    body = dict(_claim(claim), lane=lane)
    body['job'] = _blob(log, job, 'the job document')
    body['result'] = _blob(log, result, 'the result')
    body['values_hash'] = _values(log, values, body['values_hash'])
    if files is not None:
        body['files'] = files
    envelope = log.own('run_completed', body, book=book, effective_time=effective_time,
                       blob_refs=(body['job'], body['result'], body['values_hash']))
    return dict(envelope, **body)


def pin_result(log, actor, claim, job, values, result, executor, book=None, effective_time=None,
               files=None):
    """Promote a tuple this hub did not witness, returning the envelope, the addresses, and the
    `resolution` that reached it. `files` is the sha256 of each file the claim's job read, filed
    beside the tuple where stated, as `complete_run` files it.

    A cache hit is a `run_completed` at or before this head carrying the same five coordinates; if
    that attestation names a different result the claim is refused, since one replay tuple cannot
    have two. Otherwise the injected `executor` is called as `executor(job, values, engine_version)`
    and must answer `(version it ran at, result bytes)`, a version mismatch refusing by name.
    Bit-equality is the fast path; anything else falls to `policy.compare` against the declared
    tolerance policy, read before anything runs, so a home that declares none refuses on every path
    including the cache hit.

    Nothing is appended on a refusal. A pin that succeeds twice coalesces on its idempotency tag.
    """
    tolerance_blob, tolerances = tolerances_in_force(log)
    body = _claim(claim)
    body['job'] = _blob(log, job, 'the job document')
    body['result'] = _blob(log, result, 'the claimed result')
    body['values_hash'] = _values(log, values, body['values_hash'])
    body['tolerance_policy'] = tolerance_blob
    if files is not None:
        body['files'] = files

    attested = attestation(log, claim)
    if attested is not None:
        if attested['result'] != body['result']:
            raise ReplayRefused(
                'this hub already attested {} at LSN {} with result {}, and the claim names {}: '
                'one replay tuple cannot have two results, so this is a claim about another '
                'history rather than a promotion of this one. Compare the two results out of band '
                'and pin the tuple the run actually produced'.format(
                    _coordinates(claim), attested['lsn'], attested['result'], body['result']))
        resolution = 'cache hit'
    else:
        version, produced = _executed(executor, job, values, claim['engine_version'])
        if version != claim['engine_version']:
            raise ReplayRefused(
                'the claim is at engine version {!r} and the executor ran at {!r}: a replay claim '
                'is a claim AT the recorded version, and agreement at another version is a '
                'statement about different software. Re-execute on a build of {!r}, or file the '
                'run this build produced as its own attestation'.format(
                    claim['engine_version'], version, claim['engine_version']))
        if produced != bytes(result):
            departures = compare(_document(result, 'the claimed result'),
                                 _document(produced, 'the replayed result'), tolerances)
            if departures:
                raise ReplayRefused(
                    'the replay of {} does not reproduce the claimed result within the tolerance '
                    'policy {} in force here: {}. Nothing is pinned - the record attests what '
                    'reproduces, and this does not'.format(
                        _coordinates(claim), tolerance_blob, '; '.join(departures)))
        resolution = 'reproduced'

    envelope = log.append('result_pinned', body, actor=actor, book=book,
                          effective_time=effective_time,
                          blob_refs=(body['job'], body['result'], body['values_hash'],
                                     body['tolerance_policy']))
    return dict(envelope, resolution=resolution, **body)


def attestation(log, claim, lsn=None):
    """The `run_completed` body carrying `claim`'s five coordinates at or before `lsn`, with the LSN
    it sits at, or None.

    Located by envelope - only `run_completed` rows are opened - so this costs the length of the
    attestation history. `result_pinned` rows are not read: a pin is by definition a claim the hub
    did not witness, and reading them would let one promotion become evidence for the next.
    """
    coordinates = _coordinates(claim)
    for frame in log.frames(end_lsn=lsn):
        if frame['event_type'] != 'run_completed':
            continue
        body = log.open_body(frame)
        if isinstance(body, dict) and _coordinates(body) == coordinates:
            return dict(body, lsn=frame['lsn'])
    return None


# ------------------------------------------------------------------------------------------------
# The pieces every verb above is made of.

def _claim(claim):
    """`claim` checked and returned as a body's five `REPLAY_FIELDS`. A claim is five coordinates
    and no sixth."""
    if not isinstance(claim, dict):
        raise MalformedEvent(
            'the replay claim is {}, not the {} tuple every reported number replays from'.format(
                type(claim).__name__, ', '.join(REPLAY_FIELDS)))
    surplus = sorted(set(claim) - set(REPLAY_FIELDS))
    if surplus:
        raise MalformedEvent(
            'the replay claim carries {} beyond {}: a tuple with a sixth coordinate is not the '
            'tuple a result was filed under'.format(', '.join(surplus), ', '.join(REPLAY_FIELDS)))
    body = {}
    for field in REPLAY_FIELDS:
        if field not in claim:
            raise MalformedEvent(
                'the replay claim has no {}: the five coordinates are {}, and a tuple missing one '
                'of them names no result at all'.format(field, ', '.join(REPLAY_FIELDS)))
        body[field] = claim[field]
    for field in ('plan_hash', 'values_hash'):
        _pinned(body[field], field)
    if not is_text(body['engine_version']):
        raise MalformedEvent(
            'the replay claim names engine_version {!r}: a replay is at a VERSION, and an unnamed '
            'one cannot be re-executed at the version it was recorded at'.format(
                body['engine_version']))
    if body['seed'] is not None and not is_integer(body['seed']):
        raise MalformedEvent(
            'the replay claim names seed {!r}: a seed is a whole number, or null where the job '
            'declared none - a substituted zero would record a tuple no result was filed '
            'under'.format(body['seed']))
    if not is_integer(body['quasi_seed']):
        raise MalformedEvent(
            'the replay claim names quasi_seed {!r}: every calculation declares one, so it is a '
            'whole number and never null'.format(body['quasi_seed']))
    return body


def _coordinates(claim):
    """The five coordinates as a comparable, printable tuple - what a cache hit matches on."""
    return tuple(claim.get(field) for field in REPLAY_FIELDS)


def _executed(executor, job, values, engine_version):
    """Call the injected executor and return `(version, result bytes)`, checking the shape of what
    came back so a broken executor raises `ReplayRefused` rather than a TypeError."""
    if not callable(executor):
        raise ReplayRefused(
            'pin_result was handed {} as its executor: re-execution is the one thing this package '
            'cannot do - the truth layer does not import the engine it records - so the caller '
            'passes a function taking (job, values, engine_version) and answering (version, result '
            'bytes)'.format(type(executor).__name__))
    answered = executor(bytes(job), bytes(values), engine_version)
    if not (isinstance(answered, tuple) and len(answered) == 2):
        raise ReplayRefused(
            'the executor answered {!r} rather than (version, result bytes): the version is what '
            'the claim is checked against, so an executor that does not report the version it ran '
            'at cannot be told apart from one that ran at the wrong one'.format(answered))
    version, produced = answered
    if not isinstance(produced, (bytes, bytearray)):
        raise ReplayRefused(
            'the executor answered a {} result rather than bytes: the fast path is a BYTE '
            'comparison against the claimed result, so the replay has to arrive as the bytes it '
            'would have been stored as'.format(type(produced).__name__))
    return version, bytes(produced)


def _document(raw, what):
    """One result blob read back as JSON, for the tolerance comparison. Bytes that will not read
    raise `ReplayRefused` rather than counting as a departure - there is nothing to compare."""
    try:
        return json.loads(bytes(raw).decode('utf-8'))
    except (TypeError, UnicodeDecodeError, ValueError):
        raise ReplayRefused(
            '{} is not UTF-8 JSON, so there is nothing here to compare: a result is a document of '
            'result classes, and bytes that are not one cannot be held to a per-class '
            'tolerance'.format(what))


def _blob(log, data, what):
    """Fsync `data` into the store and return its address, so no verb above can append an event
    citing bytes that are not yet on the platter. `what` names it in refusals."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise MalformedEvent(
            '{} is {}, not bytes: the record addresses what it is handed, so canonicalise the '
            'object at the caller - the spelling of an engine object is the engine\'s own and this '
            'package does not have an opinion about it'.format(what, type(data).__name__))
    return log.store.put(bytes(data))


def _values(log, values, claimed):
    """File the values vector and return its address, asserting it equals `claimed`.

    The engine's `values_hash` is the SHA-256 of this vector's canonical bytes, so citation and
    store address are one number; a disagreement means the vector handed in is not the one the run
    read.
    """
    address = _blob(log, values, 'the values vector')
    if address != claimed:
        raise MalformedEvent(
            'the claim names values_hash {} and the vector handed in addresses {}: the engine\'s '
            'values hash IS the hash of that vector\'s canonical bytes, so these are two spellings '
            'of one number and they disagree - hand in the vector the run actually read'.format(
                claimed, address))
    return address


def _pinned(value, field, where=''):
    """`value` asserted to be a content hash, the refusal adding `where` the whole one is read. A
    pin that is not a content address is not a pin."""
    if not is_hash(value):
        raise MalformedEvent(
            '{} is {!r}, which is not a content hash: every reference this record makes to another '
            'object is 64 lowercase hex{}'.format(field, value, where))
    return value


def _name(value, field, verb):
    """`value` asserted to be a non-empty string, checked at the verb rather than only at the
    validator so the refusal names `verb`."""
    if not is_text(value):
        raise MalformedEvent(
            '{}: {} is {!r}, and a name that names nothing is not a name'.format(verb, field, value))
    return value


def _placed(body, verb, **named):
    """`body` with every name in `named` that is stated - where a fact sits, filed only where the
    caller said, each asserted to name something."""
    body.update((field, _name(value, field, verb)) for field, value in named.items()
                if value is not None)
    return body


def restated(log, standing, body):
    """`body` as a keyed declaration files it over `standing`, the LSN of the declaration its own
    reader has in force under its key, or None: that declaration's own body where `body` repeats
    its content, which the writer coalesces, otherwise `body` naming it as the one replaced
    (`supersedes`), so a return to earlier content is a new fact. A first declaration is `body` as
    handed in."""
    if standing is None:
        return body
    held = log.open_body(log.frame_at(standing))
    return held if dict(held, supersedes=None) == dict(body, supersedes=None) else dict(
        body, supersedes=standing)


def keyed(log, event_type, body, standing, actor, book=None, effective_time=None, **appended):
    """Append the keyed declaration `body` and return the envelope: as offered, unless the log
    already holds this very fact - the one case the writer would coalesce a return to earlier
    content onto an older LSN - when it is `restated` over `standing()`, the LSN in force under
    its key, asked only then."""
    if log.held(event_type, body, actor, book, effective_time) is not None:
        body = restated(log, standing(), body)
    return log.append(event_type, body, actor=actor, book=book, effective_time=effective_time,
                      **appended)


def standing_under(log, projector, *key, state=False):
    """The LSN of the declaration `projector`'s fold has standing under `key`, a path into its
    state, or None where none stands there - its row's, or the LSN the fold files there itself -
    or, with `state`, what the fold holds there."""
    from .projections import PROJECTORS, fold

    held = fold(log, PROJECTORS[projector])
    for name in key:
        held = held.get(name) if isinstance(held, dict) else None
    return held['lsn'] if isinstance(held, dict) and not state else held


def _hold(log, subject, status, reason):
    """The field a hold on the bank's payments under an agreement, or its release, adds to its
    body, asserted: its `reason`, the subject an agreement THE RECORD DECLARES, and for a release a
    hold standing on it."""
    from .projections import PROJECTORS, fold

    if _name(subject, 'subject', 'transition') not in fold(log, PROJECTORS['agreements']):
        raise MalformedEvent(
            'transition: a hold is placed on the payments under an agreement, and {!r} is none '
            'the record declares - declare the agreement first'.format(subject))
    standing = standing_under(log, 'lifecycle', 'transitions', subject, state=True) or {}
    if status == RELEASED and standing.get('status') != ON_HOLD:
        raise MalformedEvent(
            'transition: no hold stands on the payments under {!r}, so there is nothing to '
            'release'.format(subject))
    return {'reason': _name(reason, 'reason', 'transition')}


def _movement(log, subject, status, amount, asset, kind, reference, effective_time, agreement):
    """The fields a settlement that moved money adds to its body, each asserted.

    Money moves under `settled` alone, on a value date the settlement states and never on the day
    the record heard about it. A `payment` or a `fee` names an address - the diary row it settles,
    or the instrument a fee was paid on - and `collateral` or `margin` names an agreement THE RECORD
    DECLARES, the one place such a balance is held, as is the `agreement` a payment or a fee names:
    an id nothing declared is money nobody can read back under the paper it moved under.
    """
    if not is_number(amount) or amount == 0:
        raise MalformedEvent(
            'transition: amount is {!r} - money that moved is a finite, non-zero number, signed from '
            "the bank's side: received positive, paid or posted negative".format(amount))
    if status != SETTLED:
        raise MalformedEvent(
            'transition: money moves under {!r} alone and this says {!r} - file the state without '
            'an amount, or the amount once it settled'.format(SETTLED, status))
    if kind not in MOVEMENTS:
        raise MalformedEvent(
            'transition: kind is {!r}, not one of {} - a {} settles a diary row, a {} the row a '
            'fill\'s consideration is announced as, a {} is money a trade cost on its instrument, '
            'and {} and {} move a balance held under an agreement'.format(
                kind, ', '.join(MOVEMENTS), PAYMENT, PREMIUM, FEE, COLLATERAL, MARGIN))
    if effective_time is None:
        raise MalformedEvent(
            'transition: money moves on a value date, and this movement states none - file it with '
            'the effective time it settled on')
    paper = _name(subject, 'subject', 'transition') if kind in HELD else agreement
    if kind not in HELD:
        _pinned(subject, 'subject', WHOLE_KEY)
    if paper is not None:
        from .projections import PROJECTORS, fold

        if _name(paper, 'agreement', 'transition') not in fold(log, PROJECTORS['agreements']):
            raise MalformedEvent(
                'transition: a {} moves under an agreement and {!r} is none the record declares - '
                'declare the agreement first, since money is read back under the paper it moved '
                'under'.format(kind, paper))
    moved = {'amount': amount, 'asset': _name(asset, 'asset', 'transition'), 'kind': kind,
             'reference': _name(reference, 'reference', 'transition')}
    return moved if agreement is None else dict(moved, agreement=agreement)


def day(value):
    """`value` asserted to be a calendar day, exactly `YYYY-MM-DD`: two spellings of one day would
    be two facts, a time on it names an instant rather than a close, and `2024` a year. The one
    rule a day is read by, the record's verbs and the service's reads alike."""
    import datetime

    try:
        if isinstance(value, str) and datetime.date.fromisoformat(value).isoformat() == value:
            return value
    except ValueError:
        pass
    raise MalformedEvent('{!r} is not a day: a close is declared for a calendar date and money '
                         'settles on one, so a date here is exactly YYYY-MM-DD - no time, no '
                         'partial year'.format(value))


def _own(name, actor, verb):
    """A `private/` market name asserted to name its own declarer. `verb` names the caller.

    The name carries the owner and the fold carries the declarer; binding them here makes them one
    seat, so a reader may resolve ownership off either and get the same answer. EVERY verb that
    moves what a name stands on asks it - a close is one way of declaring a market, so a close
    inside another seat's namespace would be the second answer the rule exists to prevent.
    """
    parts = name.split('/')
    if parts[0] + '/' == PRIVATE_MARKET and (len(parts) < 2 or parts[1] != actor):
        raise MalformedEvent(
            '{}: {!r} is a {} market of {!r} and {!r} is declaring it - a private '
            'market is one seat\'s own board, so the subject in the name IS the seat that declares '
            'it. Declare {}{}/... , or drop the prefix and name a market the firm holds'.format(
                verb, name, PRIVATE_MARKET, parts[1] if len(parts) > 1 else '(nobody)', actor,
                PRIVATE_MARKET, actor))
    return name
