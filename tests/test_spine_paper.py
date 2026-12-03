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

"""Where a position sits, the paper it sits under, and the seed a reader starts from.

A fill says where its position sits - an agreement and a portfolio - and the positions fold keys by
both, so one instrument under two agreements, or in two portfolios, is two rows; a fill filed
before either existed sits under its netting set and its book. Legal entities and agreements are
declared facts, folded by their ids, a restatement standing by the as-of key and an agreement
citing its terms by address. And a seed filed in a folder the deployment names is where a reader
starts: the newest one at or behind its head, verified, its own projector's version only.

Every gate drives a real home in a temp directory through the ordinary writer; nothing is patched.
"""
import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from derivus_spine import MalformedEvent, SpineLog, SpineRefusal, canonical_bytes, verify_home
from derivus_spine import cli, oracle
from derivus_spine.projections import (
    PROJECTORS, SEEDS, UNSEEDED, close_on, fold, fold_from, latest_seed, read_seed, seed_at)
from derivus_spine.verbs import book, declare_agreement, declare_close, declare_entity

from test_spine import (ACTOR, BOOK, INSTRUMENT, MON, OTHER, TERMS, TUE, WED, fill, seeded,
                        synthetic_book)

#: The first official close of the synthetic book and the close that restates it, both true at
#: the same instant on the same day.
FIRST_CLOSE, RESTATED_CLOSE, CLOSE_DAY = 15, 17, '2026-08-26'
#: A netting set's terms as the store holds them - bytes the record addresses and never reads.
PAPER = b'{"Netted":"True","Object":"NettingCollateralSet","Reference":"ISDA-A"}'
RESTRUCK = b'{"Netted":"True","Object":"NettingCollateralSet","Reference":"ISDA-A","Settlement_Period":2}'


def keyed(rows):
    """The positions rows as `(instrument, agreement, portfolio, quantity, clips, amended_to)`."""
    return [(row['instrument'], row['agreement'], row['portfolio'], row['quantity'], row['clips'],
             row['amended_to']) for row in rows]


def test_a_position_is_keyed_where_it_sits(tmp_path):
    """One instrument, five clips, four positions - and an amendment carrying all four forward.

    A clip filed before the key existed sits under its netting set and its book. Two agreements are
    two positions however the portfolio reads, credit exposure being per agreement - which is what a
    back-to-back pair is, one instrument long under the client's paper and short under the
    dealer's. Two portfolios are two positions under one agreement. A partial unwind is a clip of
    the same key and nets it. The amendment moves every row under its own key, the old rows standing
    at zero naming where they went.

    Killing mutations: the key dropped back to the instrument alone folds the whole instrument into
    one row of 1.5; the agreement fallback to the netting set removed files the first clip under
    `None`; the portfolio fallback to the book removed files it under an empty key.
    """
    home = seeded(tmp_path, clips=())
    emerging, g10 = BOOK + '/Rates/EM', BOOK + '/Rates/G10'
    log = SpineLog(home)
    log.append('fill', fill('EXEC-V1', quantity=1.0), actor=ACTOR, book=BOOK, effective_time=MON)
    for reference, quantity, agreement, portfolio in (
            ('EXEC-OPEN', 1.0, 'ISDA-A', emerging),
            ('EXEC-UNWIND', -0.5, 'ISDA-A', emerging),
            ('EXEC-DEALER', -1.0, 'ISDA-B', emerging),
            ('EXEC-G10', 1.0, 'ISDA-A', g10)):
        book(log, ACTOR, TERMS, quantity, 'LEI-5493001KJTIIGC8Y1R12', agreement, reference,
             book=BOOK, effective_time=TUE, price=101.25, currency='USD', agreement=agreement,
             portfolio=portfolio)
    positions = PROJECTORS['positions']
    assert keyed(positions.rows(fold(log, positions))) == [
        (INSTRUMENT, 'CSA-0007', BOOK, 1.0, 1, None),
        (INSTRUMENT, 'ISDA-A', emerging, 0.5, 2, None),
        (INSTRUMENT, 'ISDA-A', g10, 1.0, 1, None),
        (INSTRUMENT, 'ISDA-B', emerging, -1.0, 1, None)]

    log.append('amendment', {'instrument': INSTRUMENT, 'amended_to': OTHER},
               actor=ACTOR, book=BOOK, effective_time=WED)
    moved = keyed(positions.rows(fold(log, positions)))
    assert moved == [
        (INSTRUMENT, 'CSA-0007', BOOK, 0.0, 0, OTHER),
        (INSTRUMENT, 'ISDA-A', emerging, 0.0, 0, OTHER),
        (INSTRUMENT, 'ISDA-A', g10, 0.0, 0, OTHER),
        (INSTRUMENT, 'ISDA-B', emerging, 0.0, 0, OTHER),
        (OTHER, 'CSA-0007', BOOK, 1.0, 1, None),
        (OTHER, 'ISDA-A', emerging, 0.5, 2, None),
        (OTHER, 'ISDA-A', g10, 1.0, 1, None),
        (OTHER, 'ISDA-B', emerging, -1.0, 1, None)], 'a row is never dropped'

    # the price rides the fill it was dealt on, and a body without the three validates as before
    bodies = [log.open_body(frame) for frame in log.frames() if frame['event_type'] == 'fill']
    assert [body.get('price') for body in bodies] == [None, 101.25, 101.25, 101.25, 101.25]
    assert set(bodies[0]) == {'instrument', 'quantity', 'counterparty', 'netting_set',
                              'execution_reference'}
    log.close()


def test_the_paper_folds_by_its_ids_and_a_restatement_names_what_it_stood_over(tmp_path):
    """An entity and an agreement are facts folded under their ids. A second declaration restates,
    standing by the as-of key, so a BACKDATED one lands on the platter and displaces nothing; an
    agreement's restatement names the declaration it stood over, as a close does, and its terms are
    a citation - the store holds them and a whole-home verification resolves them.

    Killing mutations: `_stand` bypassed for entities lets the backdated name win; the terms dropped
    from `BLOB_FIELDS` leaves the verification passing over an address nothing resolves.
    """
    home = seeded(tmp_path, clips=())
    log = SpineLog(home)
    declare_entity(log, ACTOR, 'LEI-PARENT', 'A group', effective_time=MON)
    declare_entity(log, ACTOR, 'LEI-X', 'A counterparty', parent='LEI-PARENT', effective_time=TUE)
    declare_entity(log, ACTOR, 'LEI-X', 'A counterparty, renamed', parent='LEI-PARENT',
                   effective_time=WED)
    declare_entity(log, ACTOR, 'LEI-X', 'a name backdated behind the one in force',
                   effective_time=MON)
    first = declare_agreement(log, ACTOR, 'ISDA-A', 'LEI-X', 'ISDA 2002 with CSA', PAPER,
                              effective_time=TUE)
    second = declare_agreement(log, ACTOR, 'ISDA-A', 'LEI-X', 'ISDA 2002 with CSA', RESTRUCK,
                               effective_time=WED)

    entities = PROJECTORS['entities'].rows(fold(log, PROJECTORS['entities']))
    assert [(row['entity'], row['name'], row['parent']) for row in entities] == [
        ('LEI-PARENT', 'A group', None),
        ('LEI-X', 'A counterparty, renamed', 'LEI-PARENT')]
    agreements = PROJECTORS['agreements'].rows(fold(log, PROJECTORS['agreements']))
    assert [(row['agreement'], row['entity'], row['kind'], row['terms'], row['supersedes_lsn'])
            for row in agreements] == [
        ('ISDA-A', 'LEI-X', 'ISDA 2002 with CSA', hashlib.sha256(RESTRUCK).hexdigest(),
         first['lsn'])]
    assert second['terms'] == hashlib.sha256(RESTRUCK).hexdigest()
    # as at the first declaration, the agreement reads the terms it was first declared under
    at_first = PROJECTORS['agreements'].rows(fold(log, PROJECTORS['agreements'], lsn=first['lsn']))
    assert at_first[0]['terms'] == first['terms'] and at_first[0]['supersedes_lsn'] is None
    assert log.store.get(first['terms']) == PAPER
    log.close()
    assert verify_home(home)['events'] == second['lsn']
    # a citation is a closure the verification holds: the terms gone, the home no longer verifies
    first_terms = first['terms']
    (home / 'blobs' / first_terms[:2] / first_terms[2:4] / first_terms).unlink()
    with pytest.raises(SpineRefusal) as lost:
        verify_home(home)
    assert first_terms in str(lost.value)


def test_a_return_to_earlier_paper_is_a_new_fact_and_a_repeat_of_the_standing_paper_is_one(
        tmp_path):
    """An entity or an agreement declared again under its id names the declaration whose content it
    replaced (`supersedes`), a first declaration naming none and carrying no such field. So A then A
    is one fact; A, B, A is three, A standing and the third naming B's, and A once more coalesces
    onto the third; A, B, B is two. A name backdated behind the one in force stands over nothing, so
    the name in force declared again is the fact already standing. The oracle and the verification
    hold over the log this leaves.

    Killing mutations: the body no longer carrying `supersedes`, so the return to A coalesces onto
    the first and B stays in force; a repeat filed as handed in rather than as the standing body,
    so A once more answers the first declaration's LSN; the standing declaration read as the last
    LSN under the id, so the name in force declared after the backdated one is a new fact.
    """
    home = seeded(tmp_path, clips=())
    log = SpineLog(home)

    def body(envelope):
        return log.open_body(log.frame_at(envelope['lsn']))

    for declare, projector, field, a, b in (
            (lambda key, name: declare_entity(log, ACTOR, key, name + ' ' + key),
             PROJECTORS['entities'], 'name', 'A counterparty', 'A counterparty, renamed'),
            (lambda key, terms: declare_agreement(log, ACTOR, key, 'LEI-X', 'ISDA 2002', terms),
             PROJECTORS['agreements'], 'terms', PAPER, RESTRUCK)):
        once, again = (declare('AA', content) for content in (a, a))
        assert (again['lsn'], again['coalesced']) == (once['lsn'], True)
        assert 'supersedes' not in body(once)
        first, second, back, repeat = (declare('ABA', content) for content in (a, b, a, a))
        assert [at['coalesced'] for at in (first, second, back, repeat)] == [
            False, False, False, True]
        assert (back['lsn'], repeat['lsn']) == (second['lsn'] + 1, second['lsn'] + 1)
        assert body(second)['supersedes'] == first['lsn']
        assert body(back) == dict(body(first), supersedes=second['lsn'])
        standing = fold(log, projector)['ABA']
        assert (standing['lsn'], standing[field]) == (back['lsn'], body(first)[field])
        _, held, kept = (declare('ABB', content) for content in (a, b, b))
        assert (kept['lsn'], kept['coalesced']) == (held['lsn'], True)
    assert standing['supersedes_lsn'] == second['lsn'], 'the agreement names what it stood over'

    first = declare_entity(log, ACTOR, 'LEI-B', 'A counterparty')
    declare_entity(log, ACTOR, 'LEI-B', 'a name backdated behind the one in force',
                   effective_time=MON)
    assert declare_entity(log, ACTOR, 'LEI-B', 'A counterparty')['lsn'] == first['lsn']
    head = log.head()[0]
    log.close()
    assert verify_home(home)['events'] == head
    answers = oracle.report(home)
    assert oracle.failed(answers) == [] and answers['duplicates_coalesce']['held'], answers


def test_a_name_identifies_one_legal_entity(tmp_path):
    """A name stands under one id. A declaration whose name stands under ANOTHER id - a first
    declaration or a rename onto it - is refused in the record's words, naming the name, the id it
    stands under and the remedy, and appends nothing. Under the id that holds the name nothing
    moves: a repeat coalesces and a new parent is a new fact. The name is compared as a person
    reads it, so another case or other spacing is the same name, which the refusal names as it
    stands, and a name its entity was renamed away from is free. Two ids a log already holds under
    one name fold as they did, the refusal being the verb's alone.

    Killing mutations: the check dropped, which files `LEI-C` under `LEI-A`'s name; the check
    refusing the id that holds the name too, which refuses `LEI-A`'s own repeat; the name compared
    as written, which files `LEI-C` as `CLIENT A` beside `LEI-A`'s `Client A`.
    """
    log = SpineLog(seeded(tmp_path, clips=()))
    first = declare_entity(log, ACTOR, 'LEI-A', 'Client A')
    head = declare_entity(log, ACTOR, 'LEI-B', 'Client B')['lsn']
    for entity, name in (('LEI-C', 'Client A'), ('LEI-B', 'Client A'), ('LEI-C', 'CLIENT A'),
                         ('LEI-C', ' client  a ')):
        with pytest.raises(MalformedEvent) as refused:
            declare_entity(log, ACTOR, entity, name)
        assert str(refused.value) == (
            "declare_entity: the name 'Client A' stands under entity 'LEI-A', and a name "
            "identifies one legal entity - restate 'LEI-A' if this is that entity, or give "
            '{!r} a name of its own'.format(entity))
    assert log.head()[0] == head, 'a refused declaration appended'

    assert declare_entity(log, ACTOR, 'LEI-A', 'Client A')['lsn'] == first['lsn']
    filed = [declare_entity(log, ACTOR, entity, name, parent=parent)['lsn']
             for entity, name, parent in (('LEI-A', 'Client A', 'LEI-GROUP'),
                                          ('LEI-A', 'Client A plc', 'LEI-GROUP'),
                                          ('LEI-B', 'client a', None))]
    assert filed == [head + 1, head + 2, head + 3]
    log.append('entity_declared', {'entity': 'LEI-D', 'name': 'Client A'}, actor=ACTOR)
    rows = PROJECTORS['entities'].rows(fold(log, PROJECTORS['entities']))
    assert [(row['entity'], row['name']) for row in rows] == [
        ('LEI-A', 'Client A plc'), ('LEI-B', 'client a'), ('LEI-D', 'Client A')]
    log.close()


def test_an_agreement_s_id_belongs_to_one_legal_entity(tmp_path):
    """An agreement's id stands under one entity. A declaration under a standing id naming ANOTHER
    entity is refused in the record's words, naming the id, the entity it stands under and the
    remedy, and appends nothing. Under the entity that holds the id nothing moves: a repeat
    coalesces, and new terms or a new kind is a new fact. An agreement a log already holds moved
    to another entity folds as it did, the refusal being the verb's alone, and then stands under
    that one.

    Killing mutations: the check dropped, which moves `ISDA-A` to `LEI-Y`; the check refusing the
    entity that holds the id too, which refuses `LEI-X`'s own repeat.
    """
    log = SpineLog(seeded(tmp_path, clips=()))
    first = declare_agreement(log, ACTOR, 'ISDA-A', 'LEI-X', 'ISDA 2002', PAPER)
    head = log.head()[0]
    with pytest.raises(MalformedEvent) as refused:
        declare_agreement(log, ACTOR, 'ISDA-A', 'LEI-Y', 'ISDA 2002', PAPER)
    assert str(refused.value) == (
        "the agreement 'ISDA-A' stands under entity 'LEI-X', and an "
        "agreement's id belongs to one legal entity - declare the agreement with 'LEI-Y' under an "
        'id of its own')
    assert log.head()[0] == head == first['lsn'], 'a refused declaration appended'

    assert declare_agreement(log, ACTOR, 'ISDA-A', 'LEI-X', 'ISDA 2002', PAPER)['lsn'] == head
    filed = [declare_agreement(log, ACTOR, agreement, entity, kind, terms)['lsn']
             for agreement, entity, kind, terms in (
                 ('ISDA-A', 'LEI-X', 'ISDA 2002', RESTRUCK),
                 ('ISDA-A', 'LEI-X', 'ISDA 2002 with CSA', RESTRUCK),
                 ('ISDA-B', 'LEI-Y', 'ISDA 2002', PAPER))]
    assert filed == [head + 1, head + 2, head + 3]
    log.append('agreement_declared', {'agreement': 'ISDA-A', 'entity': 'LEI-Y', 'kind': 'ISDA 2002',
                                      'terms': first['terms']}, actor=ACTOR,
               blob_refs=(first['terms'],))
    rows = PROJECTORS['agreements'].rows(fold(log, PROJECTORS['agreements']))
    assert [(row['agreement'], row['entity']) for row in rows] == [
        ('ISDA-A', 'LEI-Y'), ('ISDA-B', 'LEI-Y')]
    log.close()


def test_a_reader_starts_at_the_newest_seed_a_named_folder_holds(tmp_path):
    """A seed filed where the deployment says - a folder every seat reads, not the home's own - is
    where a reader starts: the newest at or behind its head, verified, and the state it advances to
    is the from-genesis state byte for byte. A position behind every seed folds from genesis. A
    seed of another version is not a candidate, since a shared folder may hold two releases'; a
    close past the log's head is not one a copy behind it can stand at; and a seed of this version
    that does not verify refuses by name rather than being stepped over.

    Killing mutation: a close past the reader's head taken as a seed it can stand at.
    """
    home, log, marks = synthetic_book(tmp_path)
    shared = tmp_path / 'shared'
    positions = PROJECTORS['positions']
    first = seed_at(log, positions, FIRST_CLOSE, shared)
    second = seed_at(log, positions, RESTATED_CLOSE, shared)
    assert not (home / SEEDS).exists(), 'a named folder is where the seed went'

    assert latest_seed(log, positions, shared) == second
    assert latest_seed(log, positions, shared, lsn=16) == first
    assert latest_seed(log, positions, shared, lsn=FIRST_CLOSE - 1) is None
    for lsn in (None, 16, FIRST_CLOSE - 1):
        assert canonical_bytes(fold_from(log, positions, lsn=lsn, folder=shared)) == \
            canonical_bytes(fold(log, positions, lsn=lsn))

    named = 'positions-{}-{}.json'.format(positions.version, RESTATED_CLOSE)
    (shared / 'positions-99-{}.json'.format(RESTATED_CLOSE)).write_bytes(
        (shared / named).read_bytes())
    (shared / 'positions-{}-999.json'.format(positions.version)).write_bytes(
        (shared / named).read_bytes())
    assert latest_seed(log, positions, shared) == second, 'another version and a later close'

    (shared / named).write_bytes(b'{"projector": "positions", "vers')
    with pytest.raises(SpineRefusal) as torn:
        latest_seed(log, positions, shared)
    assert 'is not JSON' in str(torn.value)
    log.close()


def test_the_seed_verb_files_every_fold_but_the_strip_at_a_named_day(tmp_path, capsys):
    """`DV_Spine seed --at <day> --out <folder>` stands at the close standing for the last day on or
    before it - the restated one, which stands where two share a day - and files every projector's
    seed but the strip's, whose state is its history. A day with no close, and an `--at` that is
    neither a day nor a position, refuse by name and write nothing. A past day closed after a later
    one stands for its own day and never the later's.

    Killing mutation: the close read by its as-of key, which puts the past day's close over the
    later day's and finds none for the day it is for.
    """
    home, log, marks = synthetic_book(tmp_path)
    assert close_on(log, CLOSE_DAY) == RESTATED_CLOSE and close_on(log) == RESTATED_CLOSE
    assert close_on(log, '2026-08-25') is None
    log.close()
    shared = tmp_path / 'shared'

    assert cli.main(['seed', '--home', str(home), '--at', CLOSE_DAY, '--out', str(shared)]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer['close_lsn'] == RESTATED_CLOSE and answer['folder'] == str(shared)
    wanted = sorted(name for name in PROJECTORS if name not in UNSEEDED)
    assert [seed['projector'] for seed in answer['seeds']] == wanted
    reader = SpineLog(home)
    for name in wanted:
        assert read_seed(reader, PROJECTORS[name], RESTATED_CLOSE, shared) is not None, name
    reader.close()

    assert cli.main(['seed', '--home', str(home), '--at', '2026-08-25', '--out',
                     str(tmp_path / 'none')]) == 1
    assert 'no official close on or before 2026-08-25' in capsys.readouterr().err
    assert cli.main(['seed', '--home', str(home), '--at', 'yesterday']) == 1
    assert 'neither an LSN nor a day' in capsys.readouterr().err
    assert not (tmp_path / 'none').exists()

    log = SpineLog(home)
    try:
        past = declare_close(log, ACTOR, 'official', b'{"EURUSD":1.0849}', date='2026-08-25')
        assert close_on(log) == RESTATED_CLOSE and close_on(log, '2026-08-25') == past['lsn']
    finally:
        log.close()
