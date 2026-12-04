// Drives `src/positions.ts` and the blotter's grouped reading where the eye cannot: how the
// record's positions file under their portfolio path and under their client, and how a grouped
// blotter keys the rows of two positions holding one node of the file. Every check names the
// MUTATION it kills - the change that would still typecheck, still render, and still be wrong.
//
//   node web/scripts/positions_check.mjs          # exits 1 on a miss
//
// The record: one set of terms held in two portfolios of one agreement, a legacy netting set's
// position under a counterparty nobody declared - its set named as the agreement is - a position
// the file lost, a client grouped under a parent legal never declared, an agreement nothing is
// booked under, and a parent chain that loops.

import { check, done, load } from './check.mjs';

const positions = await load('positions');
const blotter = await load('blotter');
const tree = await load('tree');

// ---- the record -----------------------------------------------------------------------------------

const hash = (letter) => letter.repeat(64);
const row = (instrument, agreement, portfolio, counterparty, quantity, paths, reference, object) =>
  ({ instrument: hash(instrument), agreement, portfolio, book: 'desk', counterparty, quantity,
     clips: 1, first_lsn: 5, last_lsn: 5, first_fill: { actor: 'sales-1', lsn: 5, at: '' },
     deal_paths: paths, reference, object, expired: null, settles: null, tickets: [] });

const EM = row('a', 'ISDA-1', 'desk/Rates/EM', 'LEI-A', 1, ['1/0', '1/2'], 'COLLAR1',
               'StructuredDeal');
const TOP = row('a', 'ISDA-1', 'desk', 'LEI-A', 0.5, ['1/0'], 'COLLAR1', 'StructuredDeal');
const LEGACY = row('b', 'ISDA-1', 'desk/Rates', 'CPTY_B', -1, ['2/0'], 'FWD1', 'FXForwardDeal');
const LOST = row('c', 'ISDA-2', 'desk/FX', 'LEI-SUB', 2, [], null, null);
const POSITIONS = [EM, TOP, LEGACY, LOST];
const PAPER = {
  positions: POSITIONS,
  entities: [
    { entity: 'LEI-A', name: 'Client A', parent: 'LEI-GROUP' },
    { entity: 'LEI-SUB', name: 'Client Sub', parent: 'LEI-A' },
    { entity: 'LEI-IDLE', name: 'Idle Client', parent: null },
    { entity: 'LEI-X', name: 'Loop X', parent: 'LEI-Y' },
    { entity: 'LEI-Y', name: 'Loop Y', parent: 'LEI-X' }],
  agreements: [
    { agreement: 'ISDA-1', entity: 'LEI-A', kind: 'ISDA 2002' },
    { agreement: 'ISDA-3', entity: 'LEI-A', kind: 'ISDA 2002 with CSA' },
    { agreement: 'ISDA-2', entity: 'LEI-SUB', kind: 'ISDA 2002' }],
};

// ---- the checks ---------------------------------------------------------------------------------

/** A tree as nested `[label, hint | children]` - what a reader sees, in the order it is shown. */
const seen = (nodes) => nodes.map((node) => (node.group
  ? [node.label, seen(node.children)] : [node.label, node.hint]));

const ids = (nodes) => nodes.flatMap((node) => [node.id, ...ids(node.children ?? [])]);

// --- the portfolio tree
const PORTFOLIOS = positions.portfolioTree(POSITIONS);
check('a position files under a folder per segment of its path, folders ahead of positions',
      'a folder per whole path, which puts desk/Rates beside desk rather than in it; or the '
      + 'positions filed in a folder listed ahead of the folders under it',
      seen(PORTFOLIOS),
      [['desk', [
        ['FX', [['cccccccccccc…', '×2 · not in the file']]],
        ['Rates', [['EM', [['COLLAR1', '×1 · ISDA-1']]], ['FWD1', '×-1 · ISDA-1']]],
        ['COLLAR1', '×0.5 · ISDA-1']]]]);

check('a node the record declares is a folder whether or not anything is booked under it',
      'the declared nodes dropped, which shows a desk\'s own tree only where it already trades; '
      + 'or a declared node filed flat, which puts desk/FX/Options beside desk/FX',
      seen(positions.portfolioTree([], ['desk/FX/Options', 'desk/Credit'])),
      [['desk', [['Credit', []], ['FX', [['Options', []]]]]]]);

check('the same terms in two portfolios are two leaves with two ids',
      'a leaf keyed by its deal path, which gives both one id and selects them as one',
      [new Set(ids(PORTFOLIOS)).size === ids(PORTFOLIOS).length,
       positions.positionId(EM) !== positions.positionId(TOP)],
      [true, true]);

// --- the client tree
const CLIENTS = positions.clientTree(PAPER);
check('a client holds its agreements and then the entities declared under it, every declared one '
      + 'standing, a parent nobody declared a folder under its id',
      'the parent ignored, which puts Client A at the top; an agreement nothing is booked under '
      + 'dropped; the entities under a client listed ahead of its own paper; an undeclared parent '
      + 'dropped with everything under it; or an agreement folder keyed by its id alone, which files '
      + "the legacy set's position under the client the paper names",
      seen(CLIENTS),
      [['CPTY_B', [['ISDA-1', [['FWD1', '×-1 · desk/Rates']]]]],
       ['Idle Client', []],
       ['LEI-GROUP', [['Client A', [
         ['ISDA-1', [['COLLAR1', '×0.5 · desk'], ['COLLAR1', '×1 · desk/Rates/EM']]],
         ['ISDA-3', []],
         ['Client Sub', [['ISDA-2', [['cccccccccccc…', '×2 · not in the file']]]]]]]]],
       ['Loop X', []], ['Loop Y', []]]);

check('a client tree counts its positions and nothing else',
      'an agreement or a client counted as an item, which puts more positions on a desk than it holds',
      CLIENTS.reduce((sum, node) => sum + tree.leaves(node), 0), 4);

const SETTLING = { ...row('d', 'ISDA-1', 'desk/FX', 'LEI-A', 1, ['3/0'], 'BIN1',
                          'EquityBarrierBinaryOption'), expired: '2024-06-30', settles: '2024-07-02' };
check('an expired position still held says when it expired and when it settles',
      'the leaf read as a live one, which shows a deal past its expiry as if it were still running',
      seen(positions.portfolioTree([SETTLING])),
      [['desk', [['FX', [['BIN1', '×1 · ISDA-1 · expired 2024-06-30, settles 2024-07-02']]]]]]);

// --- the file's nodes
check('a node carries every position whose terms it holds first; a later clip and a lost one none',
      "a node's positions overwritten rather than gathered, which drops the second portfolio; or "
      + 'every node of the terms mapped, which shows the net twice where the book prices it once',
      [...positions.byPath(POSITIONS)].map(([path, held]) => [path, held.map((p) => p.portfolio)]),
      [['1/0', ['desk/Rates/EM', 'desk']], ['2/0', ['desk/Rates']]]);
check('a node reaches itself and every path under it, and none beside or above it',
      'a path matched by prefix, which reads desk/FX-2 as under desk/FX and a grant over one as '
      + 'reaching the other; a node not reaching itself; or the reach read upwards',
      [positions.under('desk/FX/Options', 'desk/FX'), positions.under('desk/FX', 'desk/FX'),
       positions.under('desk/FX-2', 'desk/FX'), positions.under('desk', 'desk/FX')],
      [true, true, false, false]);

check('a client is read by the name legal declared, else by the id the record holds',
      'the id shown where a name is declared, or a blank where none is',
      [positions.clientName(PAPER.entities, 'LEI-A'), positions.clientName(PAPER.entities, 'CPTY_B')],
      ['Client A', 'CPTY_B']);

// --- the grouped blotter
const deal = (object, reference, extra = {}) => ({ Instrument: { '.Deal': {
  Object: object, Reference: reference, ...extra } } });
const BOOK = blotter.toRows([
  deal('FixedCashflowDeal', 'CF1', { Payment_Date: { '.Timestamp': '2026-09-01' } }),
  { ...deal('NettingCollateralSet', 'ISDA-1'), Children: [
    { ...deal('StructuredDeal', 'COLLAR1'), Children: [
      deal('FXOptionDeal', 'PUT', { Expiry_Date: { '.Timestamp': '2026-05-01' } }),
      deal('FXOptionDeal', 'CALL', { Expiry_Date: { '.Timestamp': '2026-06-01' } })] }] },
  { ...deal('NettingCollateralSet', 'CSA-OLD'), Children: [
    deal('FXForwardDeal', 'FWD1', { Settlement_Date: { '.Timestamp': '2026-03-01' } })] }],
['NettingCollateralSet', 'StructuredDeal'], '2026-01-01');
const GROUPED = blotter.groupedRows(PORTFOLIOS, blotter.rowsByPath(BOOK), positions.byId(POSITIONS),
                                    '2026-01-01');
const flat = blotter.flatten(GROUPED, new Set());

check('two positions holding one node are keyed apart, legs included',
      'the file\'s rows reused as they are, which puts COLLAR1 and its legs in the table twice '
      + 'under one key',
      new Set(flat.map((r) => r.path)).size === flat.length, true);

check('every row of a position picks the position, a folder picks nothing',
      'a leg left picking its own deal path, which opens a leg the grouping never showed; or a '
      + 'folder picking its own id',
      flat.filter((r) => r.reference === 'PUT' || r.reference === 'COLLAR1' || r.object === '')
        .map((r) => [r.reference, r.target === null ? null : r.target === positions.positionId(EM)
          ? 'EM' : r.target === positions.positionId(TOP) ? 'TOP' : r.target]),
      [['desk', null], ['FX', null], ['Rates', null], ['EM', null], ['COLLAR1', 'EM'],
       ['PUT', 'EM'], ['COLLAR1', 'TOP'], ['PUT', 'TOP']]);

check('a folder rolls on the earliest thing under it, and a lost position says so',
      'a folder\'s roll left blank, which sorts the whole portfolio last; or a lost position dropped',
      [GROUPED[0].roll, GROUPED[0].days, flat.find((r) => r.target === positions.positionId(LOST))
        ?.object],
      ['2026-03-01', 59, 'not in the file']);

// --- the roll-off window
const held = (rows) => rows.map((r) => (r.children.length ? [r.reference, held(r.children)]
  : r.reference));
check('a row holding others survives a window with only what rolls under it',
      'a folder or a netting set surviving on the roll it inherits, which keeps every trade under '
      + 'it in a window only one of them rolls in',
      [held(blotter.filterRows(GROUPED, 60)), held(blotter.filterRows(BOOK, 60))],
      [[['desk', [['Rates', ['FWD1']]]]], [['CSA-OLD', ['FWD1']]]]);

check('the roll-off count counts trades, a structure once and what holds it never',
      'every row a window keeps counted, which puts the folders and netting sets above one '
      + "rolling trade into the count; or a structure's legs counted as trades, which counts a "
      + 'collar twice',
      [blotter.rollingCount(GROUPED, 60), blotter.rollingCount(BOOK, 60),
       blotter.rollingCount(GROUPED, 200), blotter.rollingCount(BOOK, 200)],
      [1, 1, 3, 2]);

// --- the status a row reads
const ticketed = (status, quantity, pending) => ({ ...TOP, status, quantity, pending });
check('a trade pending whole reads pending once, and a part awaiting a seat says how much',
      'the pending quantity printed beside its own status, which reads `pending · 1 pending` and '
      + 'is cut at 1600 px; or the part dropped, which hides an increase that waits on a seat',
      [positions.statusText([ticketed('pending', 1, 1)]),
       positions.statusText([ticketed('approved', 1.5, 0.5)]),
       positions.statusText([ticketed('approved', 1, 0), ticketed('rejected', -1, 0)])],
      ['pending', 'approved · 0.5 pending', 'approved, rejected']);

// --- the blotter's six record columns, as the table shows them and the export writes them
const by = (actor, lsn) => ({ ticket: `t${lsn}`, lsn, fill: lsn, actor, at: '', quantity: 1,
  execution_reference: '', status: 'approved', tier: null, fell_past: null, waits_on: null });
const matched = { status: 'confirmed', lsn: 33, reason: null, overtaken: null };
const booked = (position, actor, ...tickets) => ({ ...position, status: 'approved', pending: 0,
                                                  tickets, first_fill: { actor, lsn: 1, at: '' },
                                                  confirmation: matched });
check('a row held twice sums its quantity and names each portfolio and client once, by name, and '
      + 'each seat the record names as booking it once, a value under each of the record\'s heads '
      + 'before the mark; a row held by nothing has no quantity at all',
      'the quantity summed over nothing, which writes 0 beside a node the record holds none of - '
      + 'the reading of a trade closed out; the clients written by id; a ticket\'s seat named, '
      + 'which says whoever unwound or restruck a trade booked it; or a head with no value under '
      + 'it, every value after it then under the wrong head',
      [positions.heldColumns([booked(ticketed('approved', 1, 0), 'sales-1', by('ops', 10),
                                     by('ops', 31)),
                              booked(EM, 'sales-2', by('sales-2', 12)),
                              booked(LEGACY, 'sales-1', by('sales-2', 14), by('sales-2', 40))],
                             PAPER.entities),
       positions.heldColumns([], PAPER.entities), blotter.RECORD_HEADS],
      [[1, 'desk, desk/Rates/EM, desk/Rates', 'Client A, CPTY_B', 'approved',
        'confirmed at LSN 33', 'sales-1, sales-2'],
       [null, '', '', '', '', ''],
       ['Qty', 'Portfolio', 'Client', 'Status', 'Confirmed', 'Booked by', 'Mark']]);
check('a position says where its confirmation stands as its answer does: matched at its position, '
      + 'disputed with the reason, or not confirmed, each reading once',
      'a dispute read as not confirmed, which hides why the client will not match it; or the '
      + 'position of the match dropped, which leaves nothing to find the confirmation by',
      [positions.confirmationText([
        { ...EM, confirmation: { status: 'disputed', lsn: 40, reason: 'a rate of 7.10%',
                                 overtaken: null } },
        { ...LEGACY, confirmation: { status: 'unconfirmed', lsn: null, reason: null,
                                     overtaken: 33 } },
        { ...TOP, confirmation: matched }, { ...TOP, confirmation: matched }])],
      ['disputed: a rate of 7.10%, not confirmed, confirmed at LSN 33']);

// --- a position netted to nothing
const SHUT = { ...row('e', 'ISDA-1', 'desk/FX', 'LEI-A', 0, ['1/1'], 'CALL1', 'FXOptionDeal'),
               status: 'closed', pending: 0 };
const HELD = { ...SHUT, quantity: -0.5, status: 'approved' };
check('a trade is closed where every position of it reads closed, as the positions\' answer says '
      + 'one holding nothing does; a short, one held long in one portfolio and short in another, '
      + 'and a row the record holds no position of are not',
      'the web netting the positions itself, which closes a trade held in two portfolios; an '
        + 'unheld row read as closed, which shuts every trade on a desk keeping no record; or a '
        + 'short read as closed',
      [positions.closed([SHUT]), positions.closed([HELD]),
       positions.closed([{ ...HELD, quantity: 1 }, { ...HELD, quantity: -1 }]),
       positions.closed([]), positions.closed(undefined)], [true, false, false, false, false]);
check('a position netted to nothing reads closed in its leaf and in the blotter\'s status, a '
      + 'trade held in two portfolios what each reads',
      'the leaf saying ×0 and the status the tickets\' approved, which reads a closed trade as live',
      [seen(positions.portfolioTree([SHUT])), positions.heldColumns([SHUT], PAPER.entities)[3],
       positions.heldColumns([{ ...HELD, quantity: 1 }, { ...HELD, quantity: -1 }],
                             PAPER.entities)[3]],
      [[['desk', [['FX', [['CALL1', 'closed · ISDA-1']]]]]], 'closed', 'approved']);
const lines = (held) => positions.heldLines(held).map(({ id, ...line }) => line);
check('a trade page says what each position holds and what of it waits on a second seat as its '
      + 'answer reads them - a close-out waiting at the trade\'s own position closed with it '
      + 'pending, one waiting in another portfolio a line of its own - nothing netted',
      'the positions netted, which reads a trade held long here and short there as closed and '
        + 'hides the close-out waiting; or the pending dropped, which reads a close-out nobody '
        + 'signed as done',
      [lines([{ ...SHUT, pending: -1 }]),
       lines([{ ...HELD, quantity: 1, portfolio: 'desk/FX' },
              { ...HELD, quantity: -1, pending: -1, portfolio: 'desk', status: 'pending' }])],
      [[{ closed: true, quantity: 0, portfolio: null, pending: -1 }],
       [{ closed: false, quantity: 1, portfolio: 'desk/FX', pending: null },
        { closed: false, quantity: -1, portfolio: 'desk', pending: -1 }]]);
const ROLLING = blotter.heldRows(blotter.toRows([{ ...deal('NettingCollateralSet', 'ISDA-1'),
  Children: [deal('FXOptionDeal', 'CALL1', { Expiry_Date: { '.Timestamp': '2026-02-01' } }),
             deal('FXOptionDeal', 'CALL2', { Expiry_Date: { '.Timestamp': '2026-02-01' } })] }],
['NettingCollateralSet'], '2026-01-01'), new Map([['0/0', [SHUT]], ['0/1', [EM]]]));
check('a closed trade rolls off nobody\'s window',
      'a trade netted to nothing counted as rolling off, which tells a desk to act on what it '
        + 'no longer holds',
      blotter.rollingCount(ROLLING, 60), 1);

check('a position, or a row of the record naming one, reads by the reference it was booked under, '
      + 'else by the head of its address, cut short',
      'the address shown where a reference exists, which no desk can read; or the address cut with '
      + 'nothing saying so',
      [positions.positionName({ instrument: 'a'.repeat(64), reference: 'CF-A' }),
       positions.positionName({ instrument: 'b'.repeat(64), reference: null })],
      ['CF-A', `${'b'.repeat(12)}…`]);

done();
