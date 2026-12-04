// One client as an onboarding officer and a salesperson read it - pure, free of React and of the
// network, the way `blotter.ts` is for the blotter: whether it is ready to trade, its agreements'
// terms in words off the netting set's declaration, what the desk has on with it, and the record's
// rows and XVA rows that are its own - on a desk that records and on one that does not.

import type { Dispatch } from 'react';
import { fieldsOf, type BlotterRow } from './blotter';
import {
  SURVIVAL, entityText, instantMs, peaks, plural, type Peak,
} from './desk';
import {
  byPath, closed, type Agreement, type Entity, type Position,
} from './positions';
import { standing, type Action } from './state';
import {
  COLLATERAL, currencyOf, fieldName, formatNumber, isBlank, label, onScreen, token,
} from './tokens';
import { markOf } from './trade';
import type {
  ActivityRow, CollateralCall, CreditLimit, DealMark, Descriptor, Funding, JobDoc,
  Reconcile, Schema, SpineBlock, WorkRow, Worklist, XvaSet,
} from './types';

/** The screen a client's page is, and the store's pick of which client it shows. */
export const CLIENT = 'client';

/** Open one client's page. */
export function openClient(dispatch: Dispatch<Action>, id: string) {
  dispatch({ type: 'PICK', screen: CLIENT, id });
  dispatch({ type: 'TAB', tab: CLIENT });
}

/** A client's agreements: on a desk that records, the ones its record declares with the entity; on
 * one that does not, each set of the book the XVA read (`sets`) says names it as its counterparty -
 * a netting set's terms, its row of the book (`rowsByPath`, the caller's), being its agreement -
 * collateralised, lacking and holding its balance in a currency as that row says. */
export function agreementsOf(id: string, declared: Agreement[] | null,
                             rows: Map<string, BlotterRow>, sets: XvaSet[]): Agreement[] {
  if (declared) return declared.filter((row) => row.entity === id);
  return sets.filter((set) => set.counterparty === id && set.deal_path !== null).map((set) => ({
    agreement: set.reference, entity: id, kind: '', terms: rows.get(set.deal_path!)?.deal ?? {},
    collateralized: set.collateralized, moves: set.moves, lacks: set.lacks,
    balance_currency: set.held?.currency ?? null,
  }));
}

// ---- is it ready to trade ----------------------------------------------------------------------

/** A fact the page leads with: `ok` stands, `todo` is wanting, `warn` is wrong, `note` is how the
 * desk is; `fix` names where it is put right. */
export type Line = {
  tone: 'ok' | 'todo' | 'warn' | 'note'; text: string; fix?: 'entity' | 'agreement' | 'curve';
};

/** Whether a client is ready to trade, line by line, each a fact the service serves: its entity
 * declared, an agreement in force and where the book holds its netting set - each said on a desk
 * that records, the netting sets naming it on one that does not - its credit curve stated in the
 * market's `factors`, and each factor its agreements' terms name that the market lacks
 * (`Agreement.lacks`) but the credit curve, which has its line, or what refused that walk
 * (`unwalked`); on a desk that records, the credit limits it draws on (`limits`, the XVA read's)
 * or a note that none covers it. A group's holder (`groupLimit`) wants no paper or curve. */
export function readiness(id: string, entities: Entity[] | null, agreements: Agreement[],
                          doc: JobDoc | null, reconcile: Reconcile | null,
                          factors: Record<string, unknown> | undefined,
                          unwalked: string[] | null = null,
                          limits: CreditLimit[] | null = null): Line[] {
  const credit = `${SURVIVAL}.${id}`;
  const group = groupLimit(id, agreements, limits);
  const lines: Line[] = entities ? paperLines(id, entities, agreements, doc, reconcile, group) : [{
    tone: 'note', text: `This desk keeps no record: ${id} is the counterparty ${
      agreements.map((row) => row.agreement).join(', ')} name${agreements.length === 1 ? 's' : ''}.`,
  }];
  const wanting = agreements.flatMap((row) => (row.lacks ?? [])
    .filter((factor) => factor !== credit).map((factor): Line => ({
      tone: 'todo', text: `${row.agreement} names ${factor}, which the market does not hold.` })));
  const curve: Line[] = factors?.[credit]
    ? [{ tone: 'ok', text: `Its credit curve ${credit} is stated.` }]
    : group ? [] : [{ tone: 'todo', fix: 'curve',
                      text: `No credit curve ${credit}: its CVA cannot be read.` }];
  return [...lines, ...curve,
    ...wanting, ...(unwalked ? [{ tone: 'warn' as const, text: 'What its terms name that the '
      + `market lacks is not read, the book's calculation refusing it: ${unwalked.join('; ')}.` }]
      : []), ...(entities && limits && !group ? limitLines(id, entities, limits) : [])];
}

/** The credit limit entity `id` holds for the entities under it (`CreditLimit.clients`) where it
 * has no agreement of its own: a group's holder, which trades through them; undefined otherwise. */
export const groupLimit = (id: string, agreements: Agreement[],
                           limits: CreditLimit[] | null): CreditLimit | undefined =>
  (agreements.length ? undefined
    : limits?.find((row) => row.entity === id && row.clients.length > 1));

const limitAmount = ({ limit }: CreditLimit) =>
  `${formatNumber(limit.amount, 'money')} ${limit.currency}`;

const coveredText = (entities: Entity[], row: CreditLimit) =>
  row.clients.filter((client) => client !== row.entity)
    .map((client) => entityText(entities, client)).join(', ');

/** Each credit limit client `id` draws on, its own or one an entity above it holds, and whose -
 * or a note, never a want, that none is declared for it or any entity above it. */
function limitLines(id: string, entities: Entity[], limits: CreditLimit[]): Line[] {
  const drawn = limits.filter((row) => row.clients.includes(id));
  return !drawn.length
    ? [{ tone: 'note', text: 'No credit limit is declared for it or any entity above it.' }]
    : drawn.map((row): Line => ({ tone: 'ok', text: row.entity === id
      ? `It holds a credit limit of ${limitAmount(row)}${row.clients.length > 1
        ? `, covering ${coveredText(entities, row)} under it too` : ''}.`
      : `It draws on the credit limit of ${limitAmount(row)} that ${
        entityText(entities, row.entity)} holds for the entities under it.` }));
}

function paperLines(id: string, entities: Entity[], agreements: Agreement[], doc: JobDoc | null,
                    reconcile: Reconcile | null, group?: CreditLimit): Line[] {
  const entity = entities.find((row) => row.entity === id);
  const named = entity ? { tone: 'ok' as const, text: `${entityText(entities, id)} is declared as `
    + `a legal entity${entity.parent ? `, under ${entityText(entities, entity.parent)}` : ''}.` }
    : { tone: 'todo' as const, fix: 'entity' as const,
        text: `No legal entity ${id} is declared.` };
  if (group) {
    return [named, { tone: 'ok', text: `It holds a credit limit of ${limitAmount(group)} for the `
      + `entities under it, ${coveredText(entities, group)}, which trade on their own agreements: `
      + 'it wants no agreement or credit curve of its own.' }];
  }
  if (!agreements.length) {
    return [named, { tone: 'todo', fix: 'agreement', text: 'No agreement is in force.' }];
  }
  return [named, ...agreements.map((row): Line => {
    const { path, moved } = standing(doc, reconcile, row);
    const force = `${row.agreement} (${row.kind}) is in force`;
    return path === null ? { tone: 'note', text: `${force}; no trade is booked under it yet.` }
      : moved.length ? { tone: 'warn', text: `${force}, but its netting set in the book at ${path} `
        + `is off the paper on ${moved.join(', ')}: runs read the declared terms.` }
        : { tone: 'ok', text: `${force}, and the book holds its netting set at ${path} as declared.` };
  })];
}

/** What the Clients screen says on a desk that records before any legal entity is declared: that
 * none is, and that one is declared on Paper, by the act its declared `label` names - with the
 * service's sentence (`held`) where the seat may not. */
export const noEntity = (label?: string, held?: string | null): string =>
  `No legal entity is declared yet: one is declared on Paper${label ? ` (${label})` : ''}${
    held ? `; ${held}` : ''}.`;

/** Ready where nothing is wanting. */
export const ready = (lines: Line[]): boolean => !lines.some((line) => line.tone === 'todo');

// ---- an agreement as a credit officer says it --------------------------------------------------

/** One term as a credit officer reads it: its name in plain words, its value - a
 * credit support list's first amount, which a run reads - with the currency or unit its description
 * names, whether it stands at its default, and the side of the bank its description names -
 * what marks a collateral term, and no word on which way a set's collateral moves. */
export type Term = {
  key: string; words: string; value: string; unit: string; atDefault: boolean; side?: string;
};

/** Whether the terms state the collateral flag, the currency its collateral amounts are in, its
 * terms and those at their defaults apart. */
type TermsReading = {
  currency?: string; terms: Term[]; defaults: Term[];
};

/** The words a collateral term's declaration names the bank's side of it in. */
const SIDE = /\bthe bank (receives|posts)\b/;

function term(key: string, field: Descriptor, value: unknown,
              currency: (description: string) => string | undefined): Term {
  const held = !isBlank(value) ? value : field.value;
  const list = token(held, '.CreditSupportList');
  const amount = Array.isArray(list) ? (list[0] as unknown[])?.[1] : held;
  const phrase = /,\s*in ([^,:;]+)/.exec(field.description)?.[1] ?? '';
  return {
    key, words: fieldName(key.split('.').pop()!),
    value: typeof amount === 'number' ? formatNumber(amount, list ? 'money' : 'plain')
      : field.widget !== 'Table' ? label(amount) || 'none'
        : Array.isArray(held) ? plural(held.length, 'row') : 'none',
    unit: currency(field.description) ?? (phrase.startsWith('the ') ? '' : phrase),
    atDefault: isBlank(value), side: SIDE.exec(field.description)?.[1],
  };
}

/** An agreement's terms in words, off its type's own sections - a container's terms each a term
 * of its own: a set the service reads collateralised has every collateral term first, at its
 * default or not, then each other term stated, the rest at their defaults apart; a set whose
 * collateral is off only what it states, collateral it does not have meaning nothing. The flag
 * itself is the agreement's. */
export function termsReading({ terms, collateralized }: Agreement, schema: Schema): TermsReading {
  const { fields } = onScreen(fieldsOf(schema, String(terms.Object), true) ?? {}, terms);
  const currency = (description: string) =>
    currencyOf(description, Object.keys(fields), (key) => terms[key]);
  const all = Object.entries(fields).filter(([key]) => key !== COLLATERAL)
    .flatMap(([key, field]) => (field.sub_fields
      ? Object.entries(field.sub_fields).map(([inner, sub]) =>
        term(`${key}.${inner}`, sub, token(terms[key], inner), currency))
      : [term(key, field, terms[key], currency)]));
  const moving = all.filter((row) => row.side);
  const rest = all.filter((row) => !row.side);
  return {
    currency: moving.map((row) => row.unit).find(Boolean),
    terms: !collateralized ? all.filter((row) => !row.atDefault)
      : [...moving, ...rest.filter((row) => !row.atDefault)],
    defaults: !collateralized ? [] : rest.filter((row) => row.atDefault),
  };
}

// ---- what the desk has on with it -------------------------------------------------------------

/** One trade under a client's agreement: the file's row under its set, held at the position the
 * record files it as - CLOSED where that is netted to nothing, or where a desk that records holds no
 * position of it - or a position the file does not hold under the set, which has no row. */
export type Held = { row?: BlotterRow; position?: Position; closed: boolean };

/** The trades under the set at `path`, with `positions` - the agreement's own, null on a desk that
 * keeps no record, where each row stands as the file writes it. */
export function heldUnder(path: string | null, rows: Map<string, BlotterRow>,
                          positions: Position[] | null): Held[] {
  const children = (path === null ? undefined : rows.get(path))?.children ?? [];
  if (!positions) return children.map((row) => ({ row, closed: false }));
  const at = byPath(positions);
  const filed = new Set(children.map((row) => row.path));
  return [
    ...children.flatMap((row): Held[] => (at.has(row.path) ? at.get(row.path)!.map((position) => ({
      row: { ...row, units: position.quantity }, position, closed: closed([position]) }))
      : [{ row, closed: true }])),
    ...positions.filter((position) => !filed.has(position.deal_paths[0]))
      .map((position) => ({ position, closed: closed([position]) })),
  ];
}

// ---- what happened ----------------------------------------------------------------------------

/** A client's history off the record's reads asked for it - by its entity, its declarations, and
 * by each of its agreements, a booking, a signature, a restatement - each row once though two reads
 * answer it, newest first. */
export const touching = (reads: ActivityRow[][]): ActivityRow[] =>
  [...new Map(reads.flat().map((row) => [row.lsn, row])).values()].sort((a, b) => b.lsn - a.lsn);

/** How many trades were booked under a set since its run: the tickets filed under its agreement
 * after the run's instant, each once though a restrike books several positions under one. */
export function bookedSince(run: XvaSet, positions: Position[]): number {
  const ran = instantMs(run.as_of);
  return ran === undefined ? 0 : new Set(positions
    .filter((position) => position.agreement === run.reference).flatMap((position) => position.tickets)
    .filter((ticket) => (instantMs(ticket.at) ?? -Infinity) > ran).map((ticket) => ticket.ticket)).size;
}

/** The count in a run's cell, in the warn tone where it is any. */
export const bookedText = (count: number): string => `${plural(count, 'trade')} booked since`;

/** Under a run's age, that it priced the book as it stands: nothing moved under it (`moved`) and
 * no trade booked since; null where no run stands or it does not. */
export const standsText = (run: XvaSet | null, booked: number | null): string | null =>
  run?.as_of && !run.moved && !booked ? 'on the book as it stands' : null;

// ---- every client as a credit officer reads it ------------------------------------------------

/** One netting set a client trades under: where the book holds it, the paper it is under - its
 * agreement's kind, null where none is in force - and whether a run collateralises it, its paper's
 * verdict where it has one and else its row's, its last
 * run, its trades, those waiting on a second seat and those rejected and still standing - its run's
 * count of the record's, the same for every seat, where the desk records - its value to the desk
 * now in the risk's
 * currency, its call on the marked close - on a desk keeping no record, what its terms state it
 * holds (`XvaSet.held`) - and how many trades were booked under it since its run - null where the
 * record's positions are not read. */
export type CreditLine = {
  reference: string; path: string | null; paper: string | null; collateralised: boolean;
  run: XvaSet | null; trades: number; pending: number; rejected: number; value: number | null;
  call: Holding | null; booked: number | null;
};

/** What a line holds: a call on the marked close, or a set's stated holding, which works none. */
export type Holding = Pick<CollateralCall, 'agreement' | 'currency' | 'balance'>
  & Partial<CollateralCall>;

/** What the lines are read off: the projection's sets, the client's agreements (`agreementsOf`),
 * the file's rows, the risk's marks (`bookRisk`), none where it is not read, and - each null where
 * it is not read - the record's positions and the calls on the marked close. */
type CreditReads = {
  sets: XvaSet[]; agreements: Agreement[]; rows: Map<string, BlotterRow>;
  positions: Position[] | null; marks: DealMark[]; calls: Holding[] | null;
};

/** A client's lines: a set the book holds or held naming it, under its own agreement where one is
 * in force - its trades the file's at the units the record holds, or as the file writes them where
 * no agreement covers them - then every agreement nothing is booked under yet, worth nothing. */
export function creditLines(id: string, reads: CreditReads): CreditLine[] {
  const runs = reads.sets.filter((set) => set.counterparty === id);
  const line = (reference: string, run: XvaSet | null): CreditLine => {
    const signed = reads.agreements.find((row) => row.agreement === reference);
    const held = signed && reads.positions
      && reads.positions.filter((position) => position.agreement === reference);
    const path = run?.deal_path ?? null;
    return {
      reference, path, run, paper: signed ? signed.kind || 'its own terms' : null,
      collateralised: signed ? signed.collateralized : !!run?.collateralized,
      trades: run?.trades
        ?? heldUnder(path, reads.rows, held || null).filter((trade) => !trade.closed).length,
      pending: run?.waiting ?? 0,
      rejected: run?.rejected ?? 0,
      value: path === null ? (run ? null : 0) : markOf(reads.marks, path).own?.value ?? null,
      call: reads.calls?.find((call) => call.agreement === reference) ?? null,
      booked: run && reads.positions ? bookedSince(run, reads.positions) : null,
    };
  };
  return [...runs.map((run) => line(run.reference, run)),
          ...reads.agreements.filter((row) => !runs.some((run) => run.reference === row.agreement))
            .map((row) => line(row.agreement, null))];
}

/** Where a close is declared: on the Back Office, by the act its declared `label` names where the
 * declarations are read - who may do it being the service's to say - and on the market the desk
 * designates for its P&L, which the marks and the P&L read. */
export const declaredOn = (label?: string): string =>
  `A close is declared on the Back Office${label ? ` (${label})` : ''}, on the `
  + 'market the desk designates for its P&L. The book is then marked at it there or through the '
  + 'chat';

/** Why no close stands to read, and where it is put right: no market designated for the P&L,
 * none declared under that name, no marks for the day asked - or none owed, a book holding and
 * trading nothing since its last marks owing none. */
const UNMARKED = {
  undesignated: ['No market is designated for the P&L.', 'A close is marked on the market the desk '
    + 'designates for its P&L.'],
  undeclared: ['No close stands on the market designated for the P&L.', `${declaredOn()}.`],
  unmarked: ['The book is not marked for the day asked.',
    'The book is marked at a close on the Back Office or through the chat.'],
  owesNone: ['The book owes no marks for the day asked.',
    'A book holding nothing and trading nothing since its last marks owes none, so none are read.'],
};

/** What a read on a marked close - the P&L's days, a collateral call on the book's own day - says
 * in its place where no close stands to read, a state of the desk known before asking off the
 * record's `close`: that no market is designated for the P&L, no close declared on it, or, for a
 * read of the book's `day`, no marks for it. Null where the read may be asked, and on a desk
 * keeping no record. */
export function unmarked(spine: SpineBlock | null, day = false): { title: string; hint: string } | null {
  const [title, hint] = !spine ? [] : spine.close.market === null ? UNMARKED.undesignated
    : !spine.close.stands ? UNMARKED.undeclared
      : day && !spine.close.marked ? (spine.close.owes ? UNMARKED.unmarked : UNMARKED.owesNone)
        : [];
  return title ? { title, hint } : null;
}

/** What a record's set-up still lacks for the P&L where its tolerance policy names no epsilon for
 * it (`tolerance` on the record's `close`): a window and the sum of its days held equal to the
 * last bit. Null where one is named, and on a desk keeping no record. */
export const untolerated = (spine: SpineBlock | null): string | null =>
  (spine && !spine.close.tolerance ? 'No tolerance is declared for the P&L, so the record holds a '
    + 'window and the sum of its days equal to the last bit, which sums in two orders need not '
    + 'meet: an epsilon in the reporting currency is declared in the tolerance policy' : null);

/** What a collateral number is read on, in words: the close of `day`, that no close is marked
 * where that is why none is read (`noClose`, off `unmarked`), and else that it is `unread`. */
export const closeRead = (day: string | undefined, noClose: boolean, unread = 'unread'): string =>
  (day ? `close of ${day}` : noClose ? 'no close marked' : unread);

/** A sum over a client's lines where every one reads, and null where one does not: a client is
 * never said to owe less for a set nobody read. */
export const summed = (values: (number | null)[]): number | null =>
  (values.includes(null) ? null : values.reduce<number>((total, value) => total + value!, 0));

/** A client's figure off its book's own sets' runs - an adjustment, or the exposure after
 * collateral - in the one currency their runs reported in: null where none ran, where one has none
 * to add, or where two currencies would be added. */
export function runSum(lines: CreditLine[], key: 'cva' | 'fva' | 'after_collateral'):
  { value: number | null; currency: string | null } {
  const runs = lines.flatMap((line) => (line.run && !line.run.note ? [line.run] : []));
  const currencies = new Set(runs.map((run) => run.currency));
  return { currency: currencies.size === 1 ? [...currencies][0] : null,
           value: currencies.size === 1 ? summed(runs.map((run) => run[key])) : null };
}

/** What a set's paper reads: no agreement in force, or whether a run collateralises it. */
export const paperText = ({ paper, collateralised }: Pick<CreditLine, 'paper' | 'collateralised'>):
  string => (paper === null ? 'no agreement' : collateralised ? 'collateralised' : 'uncollateralised');

/** The paper a ticket books under in a line: the agreement and the document it is, and what its
 * paper reads (`paperText`) - collateral in the currency its balance is kept in; an agreement the
 * record never declared says so, and one whose `agreements` are not read yet (null) is its name. */
export function paperLine(set: string, agreements: Agreement[] | null): string {
  if (!agreements) return set;
  const paper = agreements.find((row) => row.agreement === set);
  if (!paper) return `${set}, which the record declares no agreement for`;
  const currency = paper.collateralized && paper.balance_currency;
  return `${set} (${paper.kind}), ${paperText({ paper: paper.kind, collateralised: paper.collateralized })}${
    currency ? ` in ${currency}` : ''}`;
}

/** The credit table as its export writes it, its heads first: a row per set under its client, a
 * client with none a row of its own; the trades it holds, waiting on a second seat and rejected
 * and still standing, as its XVA row counts them; every amount the number itself, its currency in
 * a column beside it - a run's in its run currency - and a peak's day in the next; a PFE column
 * per percentile the runs kept; the service's note on a set that has left the book; and the
 * client's credit limit, with the usage and the headroom it states (`limitRead`). A client's sums
 * are left to the reader. */
export function creditExport(
  clients: { name: string; spread?: [string, number]; lines: CreditLine[]; limit?: LimitRead }[],
  currency: string): unknown[][] {
  const kept = (line?: CreditLine) => peaks(line?.run?.peaks ?? null);
  const quantiles = [...new Set(clients.flatMap((client) => client.lines)
    .flatMap((line) => kept(line).pfe.map((peak) => peak.quantile)))].sort((a, b) => a - b);
  const peak = (found?: Peak) => [found?.value, found?.day];
  return [
    ['Client', 'Netting set', 'Spread bp', 'Spread tenor', 'Paper', 'Trades',
      'Waiting on a second seat', 'Rejected and still standing', 'Value to the desk', 'Ccy',
      'Collateral held', 'Call',
      'Collateral ccy', 'After collateral', 'Peak EE', 'Peak EE day',
      ...quantiles.flatMap((quantile) => [`Peak PFE ${quantile}`, `Peak PFE ${quantile} day`]),
      'CVA', 'FVA', 'Run ccy', 'Run', 'Note', 'Credit limit', 'Limit usage', 'Headroom',
      'Limit ccy'],
    ...clients.flatMap(({ name, spread, lines, limit }) => (lines.length ? lines : [undefined]).map((line) => {
      const held = line?.collateralised && typeof line.call?.balance === 'number' ? line.call : null;
      return [name, line?.reference, spread && spread[1], spread && spread[0],
        line && paperText(line), line?.trades, line?.pending, line?.rejected, line?.value,
        line && currency, held?.balance, held?.call, held?.currency, line?.run?.after_collateral,
        ...peak(kept(line).ee),
        ...quantiles.flatMap((quantile) => peak(kept(line).pfe.find((at) => at.quantile === quantile))),
        line?.run?.cva, line?.run?.fva, line?.run?.currency, line?.run?.as_of, line?.run?.note,
        limit?.limit, limit?.usage, limit?.headroom, limit?.currency];
    })),
  ];
}

/** What a row says to act on, worst first, and last a client over its credit limit - a breach is
 * reported. */
export const WRONG = {
  failed: 'run failed', unpapered: 'trading with no agreement in force',
  rejected: 'rejected and still standing', pending: 'waiting on a second seat', unrun: 'never run',
  breached: 'over its limit',
} as const;

/** One thing to act on under a set, in business words, who puts it right, and whether that is the
 * seat reading (`acts`): a ticket only a seat that may sign it acts on. `who` is null where the
 * worklist shows this seat no row saying who. */
export type Wrong = {
  kind: keyof typeof WRONG; reference: string; text: string; who: string | null; acts: boolean;
};

const RECALC = 'a recalc asked through the chat or on the XVA tab';

/** What every XVA row is, said once where the rows are read. */
export const RUNS = "each row is its set's last close-of-business credit run, standing until "
  + `${RECALC} files another, and never run until one does`;

/** What the next credit run funds its FVA at, said beside every FVA a screen shows, off the XVA
 * read's `funding` alone: the one curve where cost and benefit name the same, each where they
 * differ, the one stated where the other is not - a side stating none reads 0 - and the record's
 * own sentence where the calculation cannot be read. */
export function fundedAt({ cost, benefit, refused }: Funding): string {
  if (refused) return refused.join(' ');
  if (cost && benefit) {
    return cost === benefit ? `The next run funds its FVA at ${cost}.`
      : `The next run funds its FVA cost at ${cost} and its benefit at ${benefit}.`;
  }
  const [side, curve, other] = cost ? ['cost', cost, 'benefit'] : ['benefit', benefit, 'cost'];
  return !curve ? "No funding curve is stated, so the next run's FVA reads 0."
    : `The next run funds its FVA ${side} at ${curve}. No curve is stated for the ${other}, so `
      + `the ${other} reads 0.`;
}

/** What a credit limit's usage is and what a breach does, said where limits are first shown. */
export const LIMIT_USAGE = 'A credit limit is held against the peak exposure of every netting set '
  + "drawn on it, each at its run's highest PFE percentile, added: a breach is reported here, and "
  + 'nothing is blocked.';

/** One credit limit as a screen reads it: in the limit's `currency`, the limit, the usage and the
 * headroom where each is stated, and those amounts in reading order; the flag where usage is over
 * it; the counts its declared keys carry (`counts`, each read through `Term`) and the service's
 * sentence where its usage is not comparable (`said`). */
export type LimitRead = {
  currency: string; limit: number; usage: number | null; headroom: number | null;
  figures: { label: string; value: number }[]; flag: string | null;
  counts: { key: 'clients' | 'unrun' | 'stale'; count: number }[]; said: string | null;
};

/** A credit limit read off one entry of the XVA read's `limits`, or of a credit charge's, which
 * states the usage without the trade ahead of the usage with it. Usage is said only of sets that
 * have run and headroom only where every set has; the flag says a breach, of a charge whether the
 * trade makes it (`breached_without`); the counts are the entities it covers where `covers` asks
 * and more than one draws on it, the sets left out of the usage and those run on a book that has
 * moved since, as the service counts them. */
export function limitRead(entry: CreditLimit, covers = false): LimitRead {
  const { limit, sets, unrun, stale, usage, headroom, usage_without: without } = entry;
  const charge = without !== undefined;
  return {
    currency: limit.currency, limit: limit.amount, usage, headroom,
    figures: [
      { label: 'credit limit', value: limit.amount },
      ...(usage !== null && charge && without !== null
        ? [{ label: 'usage without the trade', value: without }] : []),
      ...(usage !== null ? [{ label: charge ? 'with it' : `usage of ${plural(sets, 'set')}`,
                              value: usage }] : []),
      ...(headroom !== null
        ? [{ label: charge ? 'headroom after it' : 'headroom', value: headroom }] : []),
    ],
    flag: !entry.breached ? null : !charge ? WRONG.breached
      : entry.breached_without ? 'over its limit with or without the trade'
        : 'the trade would take it over its limit',
    counts: [
      ...(covers && entry.clients.length > 1
        ? [{ key: 'clients' as const, count: entry.clients.length }] : []),
      ...(unrun ? [{ key: 'unrun' as const, count: unrun }] : []),
      ...(stale ? [{ key: 'stale' as const, count: stale }] : []),
    ],
    said: entry.not_comparable ?? null,
  };
}

/** The credit limit declared on entity `id` as its row and its page read it (`limitRead`), with
 * the entities its usage covers; undefined where none is declared on it. */
export function limitOf(id: string, limits: CreditLimit[]): LimitRead | undefined {
  const entry = limits.find((row) => row.entity === id);
  return entry && limitRead(entry, true);
}

/** Money an answer states per currency - what a set's client owes the bank overdue
 * (`XvaSet.overdue`), the notional a cap read a ticket at (`WorkRow.size`) - each amount in its
 * currency, the currencies in order and never summed; null where none is stated. */
export function amountsText(amounts: Record<string, number>): string | null {
  const owed = Object.entries(amounts).sort(([a], [b]) => a.localeCompare(b));
  return owed.length ? owed.map(([currency, amount]) =>
    `${formatNumber(amount, 'money')} ${currency}`).join(', ') : null;
}

/** Who puts a failed run right, off the factor its row says it wanted (`XvaSet.missing`): the
 * service's note saying who supplies it. */
export function fixedBy(missing: XvaSet['missing']): string {
  return !missing ? `read its sentence, then ${RECALC}` : `${missing.factor}: ${missing.note}`;
}

/** What is wrong under a client's lines, worst first - a set that has left the book reads its last
 * run and asks for nothing, and a set the service says never ran asks for its run whatever is on
 * it; an agreement with no set asks only where the record holds trades under it. Trades waiting
 * are the seat's to act on where its `worklist` lists one under the set waiting on it to sign
 * (`may` null), and trades rejected and still standing where one waits on it to close; where none
 * waits on it, who does is the `may` of a row it is shown, and nothing where it is shown none. */
export function wrongWith(lines: CreditLine[], worklist: Worklist | null = null): Wrong[] {
  const order = Object.keys(WRONG);
  // the row of a list under the set that says who acts: this seat's own first, else another's
  const under = (rows: WorkRow[] | undefined, reference: string) => (rows ?? [])
    .filter((row) => row.agreement === reference)
    .sort((a, b) => Number(a.may !== null) - Number(b.may !== null))[0];
  const acting = (row: WorkRow | undefined, own: string) => ({
    acts: row !== undefined && row.may === null, who: row === undefined ? null : row.may ?? own });
  return lines.filter((line) => !line.run?.note).flatMap(({
    reference, paper, run, trades, pending, rejected }) => [
    run?.status === 'failed' && { kind: 'failed' as const, reference, acts: true,
      text: run.error ?? 'its last run failed', who: fixedBy(run.missing) },
    trades > 0 && paper === null && { kind: 'unpapered' as const, reference, acts: true,
      who: 'its agreement is declared on Paper',
      text: `${plural(trades, 'trade')} under ${reference}, which no agreement in force covers` },
    rejected > 0 && { kind: 'rejected' as const, reference,
      ...acting(under(worklist?.rejected, reference), 'this seat closes it out on its trade'),
      text: `${plural(rejected, 'trade')} under it refused by a second seat, priced all the same` },
    pending > 0 && { kind: 'pending' as const, reference,
      ...acting(under(worklist?.pending, reference), 'this seat signs on the Back Office'),
      text: `${plural(pending, 'trade')} under it waiting on a second seat` },
    (run ? run.status === 'never run' : trades > 0) && {
      kind: 'unrun' as const, reference, acts: true, text: 'no XVA run yet', who: RECALC },
  ].filter((wrong): wrong is Exclude<typeof wrong, false> => !!wrong))
    .sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind));
}

/** What a client's row has to act on (`WRONG`): what is wrong under its sets that the seat reading
 * puts right (`wrongWith`), then its credit limit where usage is over it. */
export const actsOf = (client: { wrong: Wrong[]; limit?: LimitRead }): (keyof typeof WRONG)[] =>
  [...client.wrong.filter((wrong) => wrong.acts).map((wrong) => wrong.kind),
   ...(client.limit?.flag ? ['breached' as const] : [])];

/** What the XVA table says where nothing is the seat's to act on, counted off every client's
 * `lines` alike for every seat: how many of the sets booked have a run that is done, or that none
 * is booked, and on a desk that records how many trades wait on a second seat and how many
 * rejected stand. */
export function nothingWrong(lines: CreditLine[], recording: boolean): string {
  const sets = lines.filter((line) => line.run && !line.run.note);
  const done = sets.filter((line) => line.run!.status === 'done').length;
  const waiting = lines.reduce((sum, line) => sum + line.pending, 0);
  const rejected = lines.reduce((sum, line) => sum + line.rejected, 0);
  const runs = !sets.length ? 'No netting set is booked, so no set has a run to read'
    : `${done < sets.length ? `${done} of the ${plural(sets.length, 'set')}`
      : sets.length === 1 ? 'The one set' : `All ${done} sets`} booked ${
      done === 1 ? 'has' : 'have'} a run that is done`;
  return !recording ? runs : `${runs}, and ${!waiting ? 'no trade waits'
    : `${plural(waiting, 'trade')} ${waiting === 1 ? 'waits' : 'wait'}`} on a second seat${
    rejected ? `; ${plural(rejected, 'rejected trade')} still ${
      rejected === 1 ? 'stands' : 'stand'}` : ''}`;
}

/** What the clients have to act on (`actsOf`), counted kind by kind in `WRONG`'s order, each in its
 * own words: '2 run failed · 1 over its limit'. */
export function actsText(clients: { wrong: Wrong[]; limit?: LimitRead }[]): string {
  const acts = clients.flatMap(actsOf);
  return Object.entries(WRONG)
    .map(([kind, words]) => [acts.filter((act) => act === kind).length, words])
    .filter(([count]) => count).map(([count, words]) => `${count} ${words}`).join(' · ');
}

/** Clients in the order a credit officer works them: those with something to act on (`actsOf`),
 * then the largest exposure after collateral, an unread one last, then by name. */
export function actionFirst<T extends {
  name: string; wrong: Wrong[]; limit?: LimitRead; after: number | null;
}>(rows: T[]): T[] {
  return [...rows].sort((a, b) => Number(!actsOf(a).length) - Number(!actsOf(b).length)
    || (b.after ?? -1) - (a.after ?? -1) || a.name.localeCompare(b.name));
}
