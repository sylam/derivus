// Drives `src/spine.ts` where the eye cannot: the page a poll merges onto the strip it holds, the
// strip under a doorbell stream whose beats are dropped, duplicated and reordered, the verdict the
// banner reads off the reconcile lists and the rows it opens, what a fold at the head is asked for,
// the two transitions the store holds it by, the shape the markets panel renders, when the
// worklist is asked for - at which head, for which seat - and what its banner says, which
// served book the beat asks at all, when it fetches the book, that it runs one at a time, and the
// one transition a beat is to the store. Every check names the MUTATION
// it kills - the change to the module that would still typecheck, still render, and still be
// wrong.
//
//   node web/scripts/spine_check.mjs         # exits 1 on a miss
//
// The shapes are the service's own answers on the design's synthetic home - `GET /book/activity`,
// `GET /book/markets` and `GET /book/reconcile` - with the rows trimmed to the ones a check turns
// on. The module is bundled rather than transformed, because it reads `src/desk.ts` rather than
// spelling a plural twice.

import { check, done, load } from './check.mjs';

const spine = await load('spine');
const state = await load('state');

// ---- the service's shapes ------------------------------------------------------------------------

const ACTOR = 'subject-desk-one';

function row(lsn, event_type, summary, book = 'FX-VANILLA') {
  return { lsn, record_time: `2026-08-26T08:0${lsn % 10}:00.000000Z`, effective_time: null,
           actor: ACTOR, event_type, book, summary };
}

// the head of the synthetic home's strip: a fill, the close that restated the day, and the two
// firm-level facts under it
const HELD = [row(18, 'official_close_declared', 'the official close was declared', null),
              row(19, 'rehash_declared', 'a hash algorithm was declared', null),
              row(20, 'snapshot_registered', 'a snapshot was registered')];
const PAGE = { lsn: 22, rows: [row(21, 'break_glass_used', 'the recovery seat was used', null),
                               row(22, 'fill', 'a trade was booked')] };

// one row per market, which is what the fold answers, each list in the order the service sorts
// it: `official` restated by a second close, a second market closed once, two declared names and
// two snapshots - so a list left in the fold's own order is visible
const MARKETS = {
  lsn: 21,
  names: [{ name: 'eur-close', values_hash: '7e1686c9e58a2753', actor: ACTOR,
            effective_time: '2026-08-26T07:00:00.000000Z', lsn: 12 },
          { name: 'official', values_hash: '7e1686c9e58a2753', actor: ACTOR,
            effective_time: '2026-08-26T08:00:00.000000Z', lsn: 13 }],
  closes: [{ market: 'eur-close', values_hash: 'b471376808000000', date: '2026-08-26',
             supersedes_lsn: null, effective_time: '2026-08-26T14:00:00.000000Z', lsn: 14 },
           { market: 'official', values_hash: 'b4713768088f9a06', date: '2026-08-26',
             supersedes_lsn: 15, effective_time: '2026-08-26T16:30:00.000000Z', lsn: 17 }],
  snapshots: [{ blob: '70305a91ff4aa328', book: 'FX-VANILLA', lsn: 19 },
              { blob: '70305a91ff000000', book: 'FX-VANILLA', lsn: 20 }],
};

const ETAG = 'e1', MOVED = 'e2';
const PINNED = { lsn: 20, head: 'e3b0c44298fc1c14', events_behind: 0, positions_behind: 0 };
const BEHIND = { ...PINNED, events_behind: 2, positions_behind: 2 };
// the service's sentence for a book day moved by hand past what the record carried
const UNCARRIED = 'the book stands on 2027-02-07 and the record last carried what it leaves '
  + 'unpaid to 2027-02-03';
// a fixings policy past the pin: the record moved and no row can follow it
const POLICY = { ...PINNED, events_behind: 1, positions_behind: 0 };

const CLEAN = { lsn: 20, events_behind: 0, positions_behind: 0,
                in_record_not_in_file: [], in_file_not_in_record: [] };
const RECORD_ONLY = [{ instrument: 'a1d9443814bc', netting_set: 'CLIENT_A', quantity: 1.0,
                       last_lsn: 21, reference: 'CF-ONE', client: 'Client A Ltd' },
                     { instrument: 'a2000d85d29c', netting_set: 'CLIENT_A', quantity: 2.0,
                       last_lsn: 22, reference: null, client: 'Client A Ltd' }];
const AHEAD = { ...CLEAN, events_behind: 2, positions_behind: 2,
                in_record_not_in_file: RECORD_ONLY };
const DRIFTED = { ...AHEAD, in_file_not_in_record: [
  { instrument: 'b1', deal_path: '1/0', reference: 'BY_HAND', netting_set: 'CLIENT_B',
    client: 'CPTY_B' }] };
const OFF_PAPER = { ...CLEAN, terms_mismatch: [
  { agreement: 'ISDA-A', deal_path: '1', fields: ['Liquidation_Period'] }] };
// the desk's own delete verb: the record holds a live position the file has lost, and the pin has
// seen every event there is
const DELETED = { ...CLEAN, in_record_not_in_file: [RECORD_ONLY[0]] };

// ---- the checks ---------------------------------------------------------------------------------

const lsns = (rows) => rows.map((entry) => entry.lsn);

// --- mergeActivity
check('a page lands after the rows the strip already holds',
      'the page prepended, or the sort dropped, which reads the newest event as the oldest and '
      + 'puts a booking under the close that preceded it',
      lsns(spine.mergeActivity(HELD, PAGE)), [18, 19, 20, 21, 22]);
check('a row the client already holds is not held twice',
      'the merge concatenating, which renders one event once per poll for as long as a cursor '
      + 'answered off a fold that moved keeps repeating it',
      lsns(spine.mergeActivity(HELD, { lsn: 20, rows: HELD.slice(1) })), [18, 19, 20]);
check('a repeated row is the page\'s own, not the one held',
      'the map written before the held rows, which keeps a stale copy of a row the service '
      + 'answered again',
      spine.mergeActivity(HELD, { lsn: 20, rows: [{ ...HELD[2], actor: 'subject-desk-two' }] })[2]
        .actor, 'subject-desk-two');
check('the cap keeps the NEWEST rows',
      'the cap taken from the start (`slice(0, cap)`), which pins a strip to the genesis events '
      + 'and never shows a desk what just happened',
      lsns(spine.mergeActivity(HELD, PAGE, 2)), [21, 22]);
check('a page carrying nothing leaves the strip itself standing',
      'a new array built anyway, which is the same rows and a different object - and most beats '
      + 'of a poll bring no event, so the desk would repaint every two seconds for nothing',
      [spine.mergeActivity(HELD, null) === HELD,
       spine.mergeActivity(HELD, { lsn: 20, rows: [] }) === HELD], [true, true]);
check('the strip holds nothing until its first page is read, and a first page carrying nothing is '
      + 'a record read and holding none',
      'the first empty page left as nothing read, which says the record is being read forever on '
      + 'a desk where nothing is recorded yet; or no read taken as none, which tells a desk on a slow '
      + 'first load that nothing has been recorded',
      [spine.mergeActivity(null, null), spine.mergeActivity(null, { lsn: 0, rows: [] }),
       lsns(spine.mergeActivity(null, PAGE))], [null, [], [21, 22]]);
check('the pin reads as one comparable value, and no record as none',
      'the counts left out of it, after which a record moving past a standing pin is the same '
      + 'state and the banner never appears',
      [spine.pinnedAt(null), spine.pinnedAt(PINNED) === spine.pinnedAt(PINNED),
       spine.pinnedAt(BEHIND) === spine.pinnedAt(PINNED)], [null, true, false]);
check('a beat where only the days nobody carried moved is another state, carrying the sentence',
      'the sentence left out of the pin, after which a book day moved by hand - which moves no '
      + 'head - keeps the block of the last beat and the banner never says so',
      [spine.pinnedAt({ ...PINNED, uncarried: UNCARRIED }) === spine.pinnedAt(PINNED),
       spine.readRecord({ spine: PINNED, rows: null }, { ...PINNED, uncarried: UNCARRIED },
                        null).spine.uncarried], [false, UNCARRIED]);
check('the merge leaves the rows it was handed standing',
      'an in-place sort or push, which reorders the array the strip is rendering from',
      lsns(HELD), [18, 19, 20]);

// --- ringsAhead and the strip under a mutilated beat sequence
//
// The service's own answer, as data: a page is the oldest rows after the cursor, and the cursor a
// page answers is its last row. One beat per event, then the three faults a stream has - dropped,
// duplicated, and arriving out of order - each read by a client of its own off ONE hub.
const RUNG = [18, 19, 20, 21, 22].map((lsn) => ({ lsn, head: `h${lsn}` }));
const HISTORY = [...HELD, ...PAGE.rows];
const pageAfter = (since) => {
  const rows = HISTORY.filter((row) => row.lsn > since).slice(0, 2);
  return { lsn: rows.length ? rows[rows.length - 1].lsn : since, rows };
};

function reading(beats) {
  let rows = [];
  let cursor = 0;
  for (const beat of beats) {
    while (spine.ringsAhead(beat, cursor)) {
      const page = pageAfter(cursor);
      if (page.rows.length === 0) break;
      rows = spine.mergeActivity(rows, page);
      cursor = page.lsn;
    }
  }
  return { rows, cursor };
}

const every = reading(RUNG);
const dropped = reading(RUNG.filter((_, at) => at % 3 !== 2));
const shuffled = reading([RUNG[2], RUNG[0], RUNG[0], RUNG[4], RUNG[1], RUNG[4], RUNG[3]]);

check('a beat past the cursor is read and one at or behind it is not',
      'the comparison made `>=` or dropped, which reads the whole strip again on every duplicate '
      + 'a reconnecting stream replays, and on every beat that arrives out of order',
      [spine.ringsAhead(RUNG[4], 21), spine.ringsAhead(RUNG[4], 22), spine.ringsAhead(RUNG[4], 99)],
      [true, false, false]);
const standing = { ...PINNED, head_lsn: 22 };
check('a beat asks the strip from the start on its first paint, from the cursor where the head moved '
        + 'past it, from the start again where the head fell below it, and nowhere else',
      'the strip asked on every beat whatever the head did, a read of the log every two seconds '
        + 'with nothing moved; never asked on a first paint, which leaves the strip empty; or a '
        + 'head below the cursor read as nothing moved, which stops the strip for good',
      [spine.stripFrom(standing, null), spine.stripFrom(standing, 21), spine.stripFrom(standing, 22),
       spine.stripFrom(standing, 30), spine.stripFrom(null, null)],
      [null, 21, false, null, false]);
const fallen = spine.readRecord({ spine: standing, rows: [{ lsn: 21 }, { lsn: 25 }, { lsn: 30 }] },
                                standing, { lsn: 22, rows: [{ lsn: 22 }] });
check("rows past a head that fell below them are another record's and leave the strip",
      'the rows of the record before kept above the head, which shows events this record never held',
      fallen.rows.map((row) => row.lsn), [21, 22]);
check('a stream with every third beat dropped reads the same strip as one that lost none',
      'the page asked for from the BEAT\'s position rather than from the cursor the client holds, '
      + 'after which a dropped beat is an event this desk never sees at all',
      [lsns(dropped.rows), dropped.cursor], [lsns(every.rows), every.cursor]);
check('and so does one whose beats are duplicated and out of order',
      'the cursor advanced off the beat instead of off the page delivered, which walks the strip '
      + 'backwards on a beat that arrives late and skips what the client never read',
      [lsns(shuffled.rows), shuffled.cursor], [lsns(every.rows), every.cursor]);
check('a beat nobody rang leaves the strip exactly where the poll left it',
      'a read on every beat whatever it says, which turns a heartbeat into a fold of the record '
      + 'once per cadence on every desk that has a tab open',
      [lsns(reading([]).rows), reading([]).cursor], [[], 0]);

// --- reconcileVerdict: THE LISTS DECIDE
const none = spine.reconcileVerdict(null, null);
check('no record is a state of the screen and not an empty reconcile',
      'a null pin read as clean, which tells a desk that records nothing that its file agrees '
      + 'with a record it does not keep',
      [none.state, none.line], ['none', '']);
check('a file the three lists say nothing about is clean, whatever the counts say',
      'the verdict read off the counts, after which a fixings policy past the pin lights an amber '
      + 'banner on every screen of a desk whose file and record agree exactly',
      [spine.reconcileVerdict(PINNED, CLEAN).state, spine.reconcileVerdict(POLICY, CLEAN).state,
       spine.reconcileVerdict(PINNED, null).state,
       spine.reconcileVerdict(POLICY, CLEAN).line], ['clean', 'clean', 'clean', '']);
const behind = spine.reconcileVerdict(BEHIND, AHEAD);
check('rows the record holds and the pin accounts for are a LAG, and the banner says how far',
      '`positions_behind` read off `events_behind`, after which a policy or a fixing past the pin '
      + 'reads as two trades the file has lost - the two counts exist precisely so it does not',
      [behind.state, behind.line, behind.events, behind.positions, behind.recordOnly],
      ['behind', 'record ahead by 2 events (2 positions)', 2, 2, 2]);
check('one event past the pin reads as one event',
      'the plural spelled into the sentence, which says `1 events` at the one moment a desk is '
      + 'being told something it has to act on',
      spine.reconcileVerdict({ ...BEHIND, events_behind: 1, positions_behind: 1 },
                             { ...CLEAN, in_record_not_in_file: [RECORD_ONLY[0]] }).line,
      'record ahead by 1 event (1 position)');
const drifted = spine.reconcileVerdict(BEHIND, DRIFTED);
check('a deal the file holds that nobody booked is DRIFT, not a lag, and the line names the trades',
      'the drift read off `in_record_not_in_file` alone, which calls every record that is one '
      + 'trade ahead of its file a drift and leaves a desk no word for the edit it cannot undo; or '
      + 'the line counting lists, which names no trade a desk could go and look at',
      [drifted.state, drifted.line],
      ['drifted', 'The book file and the record disagree in 3 places: CF-ONE for Client A Ltd, '
        + 'a2000d85d29c… for Client A Ltd, BY_HAND for CPTY_B']);
check('a trade the file LOST under a pin that has seen everything is drift, said in full',
      'the `positions === 0` arm dropped, after which a deal deleted through the desk\'s own verb '
      + '- which records nothing and re-pins at the head - is invisible on every screen, forever; '
      + 'or a lone disagreement named without what is wrong with it',
      [spine.reconcileVerdict(PINNED, DELETED).state,
       spine.reconcileVerdict(PINNED, DELETED).line],
      ['drifted', 'The book file and the record disagree on CF-ONE for Client A Ltd: booked under '
        + 'CLIENT_A, quantity 1, and missing from the book file, so nothing prices it']);
check('more than three disagreements name three and count the rest',
      'every trade spelled into the one line, which runs a banner off the screen on the day a '
      + 'desk has most to read',
      spine.reconcileVerdict(PINNED, { ...DRIFTED, terms_mismatch: OFF_PAPER.terms_mismatch })
        .line.endsWith('BY_HAND for CPTY_B and 1 more'), true);

// --- divergences: each row a trade, what is wrong, what to do and what it opens
const rows = spine.divergences({ ...DRIFTED, terms_mismatch: OFF_PAPER.terms_mismatch });
check('a lost trade opens the position the record holds, a deal nobody booked its node, and a '
      + 'set off its paper the agreement',
      'the open target taken off the wrong list - a lost trade sent to a deal path the file no '
      + 'longer has, or a hand-placed deal to the record\'s position that does not exist',
      rows.map((row) => [row.trade, row.position ?? null, row.deal ?? null,
                         row.agreement ?? null]),
      [['CF-ONE for Client A Ltd', { instrument: 'a1d9443814bc', agreement: 'CLIENT_A' }, null,
        null],
       ['a2000d85d29c… for Client A Ltd', { instrument: 'a2000d85d29c', agreement: 'CLIENT_A' },
        null, null],
       ['BY_HAND for CPTY_B', null, '1/0', null], ['ISDA-A', null, null, 'ISDA-A']]);
check('each says what to do, and the deal nobody booked says where it sits',
      'one remedy for every list, which tells a desk to rebook a deal nobody ever booked; or the '
      + 'set dropped from the place, which leaves a copy under another client unexplained',
      [rows[0].todo.startsWith('send its booking again with the same execution reference'),
       rows[2].what, rows[2].todo, rows[3].what],
      [true, 'in the book file at 1/0 under CLIENT_B and booked by nobody there, so it prices as '
        + 'written', 'book it where it sits, or delete it from the file',
       'the netting set at 1 is off the paper legal declared: Liquidation_Period']);
check('a lost trade beside a lagging fill is still drift',
      'the drift arm asking for zero positions behind, so one late fill beside a deletion reads '
      + 'the deleted trade into the lag\'s own line',
      spine.reconcileVerdict({ ...PINNED, events_behind: 1, positions_behind: 1 },
                             { ...CLEAN, in_record_not_in_file: RECORD_ONLY }).state,
      'drifted');
check('a pin nothing has written reads clean rather than as a null lag',
      'the null counts read as anything but zero, which puts a banner naming `null events` over '
      + 'the one book that has nothing to compare',
      spine.reconcileVerdict(
        { lsn: null, head: null, events_behind: null, positions_behind: null }, null).state,
      'clean');

// --- wantsReconcile: what a fold at the head is asked for - the record's head, or the file, moved
// a declaration moves the head and no position: the restatement a Paper chip has to follow
const DECLARED = { ...PINNED, events_behind: 1 };
const READ = spine.reconcileAt(PINNED, ETAG);
check('the fold is asked for at every move of the record\'s head, a declaration included',
      'the ask gated on `positions_behind` - the counts - after which an agreement restated off '
      + 'the set the file holds leaves the Paper\'s chip reading `as declared` until a reload; or '
      + 'the head left out of `reconcileAt`, which asks only when the file moves',
      [spine.wantsReconcile(PINNED, READ, ETAG), spine.wantsReconcile(DECLARED, READ, ETAG),
       spine.wantsReconcile(BEHIND, READ, ETAG)], [false, true, true]);
check('and where the FILE has moved under the answer in hand, and a re-pin at the same head asks '
      + 'nothing',
      'the etag left out of `reconcileAt`, after which a hand edit or a delete - which move the '
      + 'file and no count - is never looked for; the key read off the pin, which re-folds on every '
      + 'tick that re-pins the file; or the answer never marked, which re-folds per beat',
      [spine.wantsReconcile(PINNED, null, ETAG), spine.wantsReconcile(PINNED, READ, MOVED),
       spine.wantsReconcile({ ...PINNED, lsn: 21, events_behind: 0 },
                            spine.reconcileAt(DECLARED, ETAG), ETAG)], [true, true, false]);
check('a desk that records nothing is never asked',
      'the null test dropped, which 404s once per beat on the owner\'s own book',
      [spine.wantsReconcile(null, null, ETAG), spine.wantsReconcile(null, ETAG, MOVED),
       spine.reconcileAt(null, ETAG)], [false, false, null]);

check('a netting set off its paper is drift, named by its agreement',
      'the paper mismatch left out of the drift test, which reads a client set a hand edit moved '
      + 'off its agreement as clean',
      [spine.reconcileVerdict(PINNED, OFF_PAPER).state, spine.reconcileVerdict(PINNED, OFF_PAPER)
        .line],
      ['drifted', 'The book file and the record disagree on ISDA-A: the netting set at 1 is off '
        + 'the paper legal declared: Liquidation_Period']);

// --- wantsWorklist and worklistLine: THE RECORD'S HEAD asks, and the counts say how much waits
// an approval moves the head and no position, which is exactly what a worklist row waits on; a
// write re-pins the file at the head the record already stood at, which a tick does all day
const SIGNED = { ...PINNED, events_behind: 1 };
const REPINNED = { ...SIGNED, lsn: SIGNED.lsn + 1, events_behind: 0 };
check('the worklist is asked for where the head moved, a verdict moving no position included',
      'the ask gated on `positions_behind` - the counts - after which a ticket signed, a payment '
      + 'settled or a close marked never leaves the banner, none of them moving a position',
      [spine.wantsWorklist(SIGNED, '', spine.worklistAt(PINNED)),
       spine.wantsWorklist(PINNED, '', spine.worklistAt(PINNED)),
       spine.wantsWorklist(null, '', null)],
      [true, false, false]);
check('a file written at the head the record stands at asks nothing',
      'the ask keyed on the file\'s pin or its etag, which re-reads the worklist on every tick - '
      + 'telemetry that moves no fact a row waits on',
      [spine.wantsWorklist(REPINNED, '', spine.worklistAt(SIGNED)),
       spine.worklistAt({ ...PINNED, lsn: null, events_behind: null })],
      [false, '|']);
check('another seat named asks again at the same head',
      'the seat left out of the key, after which every screen keeps counting what waited on the '
      + 'seat - or on nobody - that was named before, beside a Back Office read as the new one',
      [spine.wantsWorklist(PINNED, 'risk', spine.worklistAt(PINNED, 'fx-trader')),
       spine.wantsWorklist(PINNED, 'risk', spine.worklistAt(PINNED, 'risk')),
       spine.wantsWorklist(PINNED, 'risk', spine.worklistAt(PINNED))],
      [true, false, true]);
const ROW = (kind, key) => ({ kind, what: `${key} waits`, key, lsn: 7, since: '2024-06-28' });
// the lists as the service declares them (`service.WORKLIST`), in its order and words
const LISTS = [
  ['pending', ['approval', 'rejection'], 'Tickets to sign', 'ticket', 'to sign'],
  ['payments', ['status_transition'], 'Payments due', 'payment', 'due unsettled'],
  ['unconfirmed', ['confirmed'], 'Trades to confirm', 'fill', 'to confirm'],
  ['disputed', ['confirmed'], 'Disputed confirmations', 'disputed confirmation', 'to resolve'],
  ['calls', ['collateral'], 'Collateral calls', 'collateral call', 'due'],
  ['unmarked', ['standing'], 'Closes to mark', 'close', 'to mark'],
  ['outstanding', ['fixing_observed', 'election', 'amendment'], 'What the close waits on',
   'open item', 'the close waits on'],
  ['rejected', ['fill'], 'Rejected trades standing', 'rejected trade', 'standing'],
].map(([name, acts, title, noun, words]) => ({ name, acts, title, noun, words }));
const NOTHING = { date: '2024-06-28', seat: ACTOR, lists: LISTS,
                  ...Object.fromEntries(LISTS.map(({ name }) => [name, []])),
                  counts: Object.fromEntries(LISTS.map(({ name }) => [name, 0])) };
check('the banner counts what each list holds, in the words and the order the service declares '
      + 'them, and says nothing where none waits',
      'the line built from every list whatever it holds, which lights a banner reading `0 tickets '
      + 'to sign` over a desk with nothing to do; the rows counted in place of the counts, which '
      + 'says 200 where 2,000 wait; the plural spelled into the words; the collateral calls '
      + 'left out of the line, which hides a call due from the seat that settles it; or a list '
      + 'the service declares read in words of the client\'s own',
      [spine.worklistLine(NOTHING), spine.worklistLine(null), spine.worklistLine({
        ...NOTHING, pending: [ROW('pending', 't1'), ROW('pending', 't2')],
        calls: [ROW('call', 'CSA-A')], rejected: [ROW('rejected', 't3')],
        counts: { ...NOTHING.counts, pending: 2037, calls: 1, rejected: 1 } }),
       spine.worklistLine({ ...NOTHING, lists: [{ ...LISTS[4], noun: 'margin call', words: 'open' },
                                                ...LISTS.slice(0, 4)],
                            calls: [ROW('call', 'CSA-A')], counts: { ...NOTHING.counts, calls: 1,
                                                                     pending: 2 } })],
      ['', '', '2037 tickets to sign · 1 collateral call due · 1 rejected trade standing',
       '1 margin call open · 2 tickets to sign']);
check('a dispute is counted apart from the fills to confirm',
      'the disputed list left out of the line, which shows the booker of a trade its client disputes '
      + 'nothing and counts the confirming seat\'s disputes as nothing to resolve',
      spine.worklistLine({ ...NOTHING, unconfirmed: [ROW('unconfirmed', 'f1')],
                           disputed: [ROW('disputed', 'f2')],
                           counts: { ...NOTHING.counts, unconfirmed: 1, disputed: 1 } }),
      '1 fill to confirm · 1 disputed confirmation to resolve');
check('lists read with no seat named say they wait on anyone, and nothing waiting says nothing',
      'the seat the answer was read as left out of the line, which calls every seat to act on '
      + 'what waits on others',
      [spine.worklistLine({ ...NOTHING, seat: null, pending: [ROW('pending', 't1')],
                            counts: { ...NOTHING.counts, pending: 1 } }),
       spine.worklistLine({ ...NOTHING, seat: null })],
      ['no seat is named, so this is what waits on anyone: 1 ticket to sign', '']);

const [idle, file] = [spine.noWork(false, true), spine.noWork(false, false)];
check("a desk keeping no record is told so in the Paper tab's voice, and what a booking there "
      + 'does; a file opened here that nothing waits for it; a desk that records nothing in the '
      + "worklist's place; and nobody a flag or a home",
      'the state shown on a desk that records, which hides what waits on its seat; a file opened '
      + 'in this browser told a booking writes it; or the operator\'s words back, --book and a '
      + 'spine home',
      [spine.noWork(true, true), idle?.title, /^A booking here writes the book file/.test(idle?.hint),
       file?.title, /booking/.test(file?.hint),
       [idle, file].some((said) => /--book|spine|DV_|started with/.test(said?.title + said?.hint))],
      [null, 'This desk keeps no record, so nothing waits on a second seat.', true,
       'A file opened here has no record, so nothing waits on anyone for it.', false, false]);

// --- closeMarks: the close standing for the day, as the check answers it
const VERDICT = { date: '2026-11-30', legal: true, due: 0, outstanding: [], unsettled: [],
                  uncarried: null, close: null, marked: false, owes: false };
check('a close standing for the day is said where it stands and how it stands with its marks, as '
      + 'the check answers it; none standing says nothing',
      "the check's verdict on the marks dropped, which tells a desk whose book holds something "
      + 'that a close owes no marks, or one marked that it waits on them; or the position read '
      + 'where no close stands',
      [null, { close: 41 }, { close: 41, owes: true }, { close: 43, marked: true }]
        .map((standing) => spine.closeMarks({ ...VERDICT, ...standing })),
      [null, { lsn: 41, name: 'owes', said: 'owes no marks' },
       { lsn: 41, name: 'owes', said: 'waits on marks' },
       { lsn: 43, name: 'marked', said: 'marked' }]);

// --- listHead and heldOnce: a list's head counts what waits on this seat, never another seat's
const SETTLES = 'this seat does not record a settlement: a seat holding settle over HARBOUR does';
const PAY = (key, may) => ({ ...ROW('payment', key), may });
check("a list's head counts the rows waiting on this seat, and one holding only another seat's "
        + 'rows says so rather than counting them; rows held for one reason say it once, rows '
        + 'held for several or waiting on this seat each their own',
      "the rows a seat is shown counted as its own, which tells a seat that only reads that three "
        + 'payments wait on it; a list of other seats\' rows read as empty; or one reason read off '
        + "the first row, which holds this seat's own payment beside another seat's",
      [spine.listHead({ ...NOTHING, payments: [PAY('p1', SETTLES), PAY('p2', SETTLES)] },
                      'payments'),
       spine.listHead({ ...NOTHING, payments: [PAY('p1', SETTLES), PAY('p2', null)],
                        counts: { ...NOTHING.counts, payments: 1 } }, 'payments'),
       spine.listHead(NOTHING, 'payments'),
       [[PAY('p1', SETTLES), PAY('p2', SETTLES)], [PAY('p1', SETTLES), PAY('p2', null)],
        [PAY('p1', null)], []].map(spine.heldOnce)],
      [{ title: 'Payments due', count: 0, others: true },
       { title: 'Payments due', count: 1, others: false },
       { title: 'Payments due', count: 0, others: false }, [SETTLES, null, null, null]]);

// --- openItems: what the close waits on, as its check names it and as the worklist lists it - one
// fixture of the service's two answers off one diary, so the two are held to the same rows
const OPEN = [
  { kind: 'fixing', leg: 'Expiry', due_date: '2026-12-02', instrument: 'a1', reason: null,
    key: 'k-fix', reference: 'FXO-K' },
  { kind: 'expiry', leg: 'Expiry', due_date: '2026-12-02', instrument: 'a1', reason: null,
    key: 'k-exp', reference: 'FXO-K' },
  { kind: 'unreadable', leg: null, due_date: null, instrument: null, reason: 'BAD-1 is unread',
    key: null, reference: 'BAD-1' }];
const ITEM = (row, may) => ({ kind: row.kind, what: `${row.reference} waits`, key: row.key,
                              lsn: null, since: row.due_date, reference: row.reference, may });
const ELECTS = 'this seat does not elect at expiry: a seat holding book over HARBOUR/FX does';
const OPENED = { ...NOTHING, outstanding: [ITEM(OPEN[1], ELECTS), ITEM(OPEN[0], null),
                                           ITEM(OPEN[2], null)],
                 counts: { ...NOTHING.counts, outstanding: 2 } };
const CHECKED = { ...VERDICT, legal: false, outstanding: OPEN };
check("the close's open items and the worklist's are one set of rows: each row the check names "
        + "pairs with the worklist's own row, whose `may` says who files what it waits on, and the "
        + 'banner counts those waiting on this seat in the words the list is declared in',
      "the rows paired by their place in each answer, which tells the close panel that another "
        + 'seat files the print this seat files; a row read off another day or diary than the '
        + "check's, which pairs with nothing; or the open items left out of the banner",
      [spine.openItems(CHECKED, OPENED).map(({ row, item }) => [row.kind, item ? item.may : '-']),
       spine.openItems(CHECKED, { ...OPENED, outstanding: OPENED.outstanding.slice(1) })
         .map(({ item }) => item === null),
       spine.openItems(CHECKED, { ...OPENED, outstanding: [{ ...ITEM(OPEN[0], null),
                                                            since: '2026-12-01' }] })
         .map(({ item }) => item === null),
       spine.worklistLine(OPENED)],
      [[['fixing', null], ['expiry', ELECTS], ['unreadable', null]], [false, true, false],
       [true, true, true], '2 open items the close waits on']);

// --- the week ahead: how far the Back Office asks the diary, and the money it lists from it
check("the week ahead is the seventh day after the book's, across a month's end",
      "the day read in the browser's own zone, which asks a day short west of the meridian; or "
      + 'seven rows rather than seven days',
      ['2026-11-30', '2024-06-28'].map(spine.weekAhead), ['2026-12-07', '2024-07-05']);
const diaryRow = (kind, state, key) => ({ kind, state, key });
check('the money still to move is every payment and premium not read settled, in the order given',
      'a settled row listed, which tells a desk to pay what it paid; or a fixing listed as money',
      spine.coming([diaryRow('payment', 'settled', 'a'), diaryRow('fixing', 'due', 'b'),
                    diaryRow('premium', 'due', 'c'), diaryRow('payment', 'due', 'd')])
        .map((row) => row.key), ['c', 'd']);

// --- the store's two transitions, which are this module's and answer the SAME OBJECT
const held = { spine: PINNED, rows: HELD, reconcile: AHEAD, reconciledAt: ETAG };
check('a beat that moved neither the rows nor the pin answers the record it was handed',
      'the guard made vacuous, or dropped for a fresh object every time, which repaints the desk '
      + '- a vol surface included - every two seconds for as long as a tab is open',
      [spine.readRecord(held, { ...PINNED }, null) === held,
       spine.readRecord(held, { ...PINNED }, { lsn: 20, rows: [] }) === held,
       spine.readRecord(held, BEHIND, null) === held,
       spine.readRecord(held, PINNED, PAGE) === held],
      [true, true, false, false]);
check('and what it answers is the pin and the rows merged, the rest left standing',
      'the merge dropped or the pin not carried, which paints a strip that never moves',
      [spine.readRecord(held, BEHIND, PAGE).spine.events_behind,
       lsns(spine.readRecord(held, BEHIND, PAGE).rows),
       spine.readRecord(held, BEHIND, PAGE).reconciledAt],
      [2, [18, 19, 20, 21, 22], ETAG]);
check('a reconcile answer already in hand answers the record it was handed',
      'identity alone, which a fetched answer never has - every fold is a new object and the whole '
      + 'app repaints; or the etag dropped, which holds an answer about a file that has moved',
      [spine.reconciledRecord(held, JSON.parse(JSON.stringify(AHEAD)), ETAG) === held,
       spine.reconciledRecord(held, AHEAD, MOVED) === held,
       spine.reconciledRecord(held, DRIFTED, ETAG) === held,
       spine.reconciledRecord(held, DELETED, ETAG).reconcile === DELETED],
      [true, false, false, true]);

// --- marketsView
const view = spine.marketsView(MARKETS);
check('the closes read newest first',
      'the sort reversed or dropped, which puts the close a desk is looking for under the one it '
      + 'restated - and the service answers them by market, not by when',
      view.closes.map((close) => [close.lsn, close.supersedes]),
      [[17, 'supersedes LSN 15'], [14, 'the first close of its day']]);
check('a close that stands over nothing says so rather than naming nothing',
      'the supersedes line built unconditionally, which prints `supersedes LSN null` on the first '
      + 'close of every day this desk has ever declared',
      view.closes[1].supersedes, 'the first close of its day');
check('the names and the snapshots are shaped the same way',
      'either list left as the answer gave it (the fold sorts names by NAME and snapshots by when '
      + 'they were filed), which is the one ordering rule this panel has',
      [view.names.map((name) => name.lsn), view.snapshots.map((shot) => shot.lsn)],
      [[13, 12], [20, 19]]);
check('the shaping leaves the answer it was handed standing',
      'an in-place `sort`, which reorders the answer under a second reader of it',
      [MARKETS.closes.map((close) => close.lsn), MARKETS.names.map((name) => name.lsn),
       MARKETS.snapshots.map((shot) => shot.lsn)], [[14, 17], [12, 13], [19, 20]]);

// --- polled
check("the desk's own book is asked every beat whether it moved, a document opened from a file never",
      "the opened copy polled, which sends the whole document and reads the desk's status every "
      + 'two seconds for a file read once; or the test on `opened` inverted, after which a deal '
      + "another client books never reaches the desk's own screen",
      [spine.polled({ kind: 'book', etag: 'e', path: 'book.json' }),
       spine.polled({ kind: 'book', etag: 'e', path: 'inbox/job.json', opened: 'job.json' }),
       spine.polled({ kind: 'local', name: 'job.json' }), spine.polled(null)],
      [true, false, false, false]);

// --- bookOwed
const SERVED = { kind: 'book', etag: ETAG, path: 'book.json' };
check('a beat fetches the book only where the stamp the status read answers moved',
      'the stamp test dropped, which sends the whole document every two seconds whatever moved; '
      + 'or inverted, after which a deal another client books never reaches this screen; or the '
      + "opened copy asked, which the status of the desk's own book says nothing about",
      [spine.bookOwed(SERVED, ETAG), spine.bookOwed(SERVED, MOVED),
       spine.bookOwed({ ...SERVED, opened: 'job.json' }, MOVED), spine.bookOwed(null, MOVED)],
      [false, true, false, false]);

// --- single
const answers = [];
const once = spine.single(() => new Promise((resolve) => { answers.push(resolve); }));
const pair = [once(), once()];
answers.forEach((resolve) => resolve('read'));
const both = await Promise.all(pair);
const next = once();
answers.at(-1)('again');
check('a beat asked while one is in flight answers that one, and the next is read afresh',
      "the in-flight guard dropped, which stacks a beat's reads every two seconds behind a "
      + 'stalled service; or never released, after which the desk stops beating at the first read',
      [both, await next, answers.length], [['read', 'read'], 'again', 2]);

// --- untilAnswered: the schema read behind the "not answering" banner
const told = [];
let asked = 0;
spine.untilAnswered(
  () => (++asked < 3 ? Promise.reject(new Error('busy')) : Promise.resolve({ Answer: {} })),
  (schema) => told.push({ type: 'SCHEMA_LOADED', schema }),
  (error) => told.push({ type: 'SCHEMA_FAILED', error: error.message }), 0);
await new Promise((waited) => setTimeout(waited, 100));
const banner = told.map((action, at) => told.slice(0, at + 1)
  .reduce(state.reducer, state.INITIAL).schemaError);
check('a service that does not answer the first read is read again until it answers, and its '
      + '"not answering" clears with the read that does',
      'the read made once, which leaves "the service is not answering" over a desk that answers '
      + 'every beat; or a miss left uncleared by the answer',
      [asked, banner], [3, ['busy', 'busy', null]]);

// --- the store's BEAT: the book and the record in one step
const DOC = (n) => ({ Calc: { Deals: { Deals: { Children: [] } }, n } });
const LIVE = (etag) => ({ document: DOC(etag), etag, path: 'book.json' });
const desk = { ...state.INITIAL, record: { ...state.INITIAL.record, spine: PINNED, rows: HELD } };
const loaded = state.reducer(desk, state.bookLoaded(LIVE(ETAG)));
const booked = state.reducer(loaded, { type: 'BEAT', etag: MOVED, live: LIVE(MOVED),
                                       spine: BEHIND, page: PAGE });
check('a booking moves the book and where the record stands in ONE transition',
      'the document and the record dispatched as two transitions, which moves the clock twice and '
      + 'reads every slice of the store twice per booking; or the page dropped from the beat',
      [state.clockOf(loaded), state.clockOf(booked), booked.doc.Calc.n, lsns(booked.record.rows)],
      ['e1@20/0/0', 'e2@20/2/2', MOVED, [18, 19, 20, 21, 22]]);
check('a beat that moved nothing answers the store it was handed, the book it holds included',
      'a fresh store every beat, which repaints every screen every two seconds; or the book held '
      + "loaded again, which a write's read-back and a beat in flight both carry, and which reads "
      + 'the market, the paths and the description twice for one write',
      [state.reducer(booked, { type: 'BEAT', etag: MOVED, live: null, spine: { ...BEHIND },
                               page: null }) === booked,
       state.reducer(booked, { type: 'BEAT', etag: MOVED, live: LIVE(MOVED), spine: BEHIND,
                               page: null }) === booked], [true, true]);
check('a pin read against a book older than the one held waits a beat, and its rows land',
      "the stamp test dropped, which lets a beat in flight across this screen's own write set "
      + 'the pin back and move the clock twice more',
      [state.clockOf(state.reducer(booked, { type: 'BEAT', etag: ETAG, live: null,
                                             spine: PINNED, page: null })),
       lsns(state.reducer(loaded, { type: 'BEAT', etag: MOVED, live: null, spine: BEHIND,
                                    page: PAGE }).record.rows)],
      ['e2@20/2/2', [18, 19, 20, 21, 22]]);

// --- the XVA view's clock: a credit run landing while the book stands still
const RUN = { reference: 'NS_A', status: 'done', as_of: '2026-12-04T07:00:00', cva: 1.5, fva: 0 };
const ran = (from, xva) => state.reducer(from, { type: 'BEAT', etag: MOVED, live: null,
                                                 spine: BEHIND, page: null,
                                                 runs: state.ranAt({ etag: MOVED, xva }) });
const morning = ran(booked, [RUN]);
const landed = ran(morning, [{ ...RUN, as_of: '2026-12-04T18:00:00', cva: 2.5 }]);
check("a credit run landing while the book stands moves the clock the XVA view is read on, the "
      + "book's own clock staying, and a beat carrying the same runs moves nothing",
      "the view keyed on the book's clock alone, which keeps the morning's numbers on screen after "
      + 'a recalc asked through the chat has landed, until a reload; or the runs dropped by the '
      + 'beat',
      [state.clockOf(landed) === state.clockOf(morning),
       state.xvaClock(landed) === state.xvaClock(morning),
       ran(landed, [{ ...RUN, as_of: '2026-12-04T18:00:00', cva: 2.5 }]) === landed],
      [true, false, true]);

done();
