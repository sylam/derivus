// The desk's P&L as a reader takes it in - pure, free of React and of the network, the way
// `positions.ts` and `blotter.ts` are. What the book made between two marked days, per position
// and in total, and the explain of what the held positions made: the carry, the market per risk
// factor, and the residual left over.

import { positionName, unrecorded, type Position } from './positions';

/** What the P&L page says in the P&L's place where no record is kept, null on a desk that
 * records: a P&L runs between marked closes, and where the `live` book's worth is read instead. */
export function noPnl(recording: boolean, live: boolean): { title: string; hint: string } | null {
  if (recording) return null;
  return {
    title: unrecorded(live, 'there is no P&L to read here', 'no P&L is read of it'),
    hint: `A P&L runs between two marked closes, and a close is marked on a record${
      live ? ': the Risk tab reads what the book is worth as it stands' : ''}.`,
  };
}

/** Something the P&L could not know, named. */
export type Unknown = { instrument: string | null; what: string };

/** One position's P&L between the two marks, as `GET /book/pnl` answers it. A unit mark is the
 * close's own number, and `paid_*` what the unit paid that day, which the value takes out. */
type PnlRow = {
  instrument: string; agreement: string; portfolio: string; counterparty: string | null;
  client?: string | null; status?: string | null; restruck_from?: string | null;
  restruck_to?: string | null;
  reference: string | null; quantity_start: number; quantity_end: number;
  unit_start: number | null; unit_end: number | null; paid_start: number | null;
  paid_end: number | null;
  value_start: number | null; value_end: number | null; premiums: number | null;
  payments: number | null; fees: number | null; existing: number | null;
  trading: number | null; pnl: number | null; realised: number | null;
  unrealised: number | null;
};

/** One risk factor the explain read: a quote the book's factors are built from, or a factor. */
type FactorMove = {
  block?: string; quote?: string; factor?: string; tenor?: number[];
  delta: number; start: number | null; end: number | null; move: number | null;
  pnl: number | null;
};

export type Explain = {
  existing: number | null; carry: number | null; market: number | null;
  residual: number | null; reserves: number | null; factors: FactorMove[]; unknown: Unknown[];
  note: string | null;
};

export type Marks = { day?: string; lsn: number; live?: boolean; beginning?: boolean };

/** A settlement that moved another amount than the payment it settles determines, the P&L
 * booking the determined one: each in its own currency, the difference null across two. */
export type Break = {
  key: string; instrument: string; determined: number; currency: string; settled: number;
  asset: string; difference: number | null; reference: string; value_date: string;
};

/** A total is null where any row's figure is - a sum over what nobody knows is no sum. */
export type Pnl = {
  note?: string | null; currency: string | null; start: Marks; end: Marks; rows: PnlRow[];
  total: Record<string, number | null>; complete: boolean; unknown: Unknown[];
  breaks: Break[]; realised_method: string; explain?: Explain;
};

/** The marked days a window can run between, on the market the desk designated for P&L. */
export type MarkedDays = { market: string; days: { day: string; lsn: number }[] };

/** A break's columns: the key of the declared `Break` each shows, and its head. */
export const BREAK_HEADS: [keyof Break, string][] = [['reference', 'Settlement'],
  ['instrument', 'Position'], ['value_date', 'Value date'], ['determined', 'Determined'],
  ['settled', 'Settled'], ['difference', 'Difference']];

/** An explained factor's columns: the key of the declared `FactorMove` each shows, and its head. */
export const FACTOR_HEADS: [keyof FactorMove, string][] = [['factor', 'Risk factor'],
  ['delta', 'Sensitivity'], ['start', 'Start'], ['end', 'End'], ['move', 'Move'], ['pnl', 'P&L']];

/** The figures a position row shows, in the order a reader reads them. */
export const FIGURES: { key: keyof PnlRow; label: string }[] = [
  { key: 'value_start', label: 'Value start' },
  { key: 'value_end', label: 'Value end' },
  { key: 'premiums', label: 'Premiums' },
  { key: 'payments', label: 'Payments' },
  { key: 'fees', label: 'Fees' },
  { key: 'existing', label: 'Existing' },
  { key: 'trading', label: 'Trading' },
  { key: 'pnl', label: 'P&L' },
  { key: 'realised', label: 'Realised' },
  { key: 'unrealised', label: 'Unrealised' },
];

/** The rows in the answer's order, each the terms a restrike replaced followed at once by the terms
 * it struck (`restruck_to`, `restruck_from`), so the pair reads together. */
export function restruckTogether<T extends Pick<PnlRow, 'reference' | 'agreement' | 'portfolio'
  | 'restruck_from' | 'restruck_to'>>(rows: T[]): T[] {
  const struck = (was: T) => (row: T) => !!was.restruck_to && row.restruck_from === was.reference
    && row.reference === was.restruck_to && row.agreement === was.agreement
    && row.portfolio === was.portfolio;
  const placed = rows.filter((row) => !row.restruck_from || !rows.some(
    (was) => struck(was)(row)));
  return placed.flatMap((row) => [row, ...rows.filter(struck(row))]);
}

/** The position a break's payment is of, by the reference the blotter names it by (`positionName`):
 * off the answer's `rows`, else the record's `positions`, holding one the window has no row of. */
export const breakPosition = (rows: PnlRow[], positions: Position[], entry: Break): string =>
  positionName([...rows, ...positions].find((row) => row.instrument === entry.instrument
    && row.reference !== null) ?? { instrument: entry.instrument, reference: null });

/** A risk factor as a reader knows it: the quote and the block it sits in, or the factor and its
 * coordinates - a spot carrying none. */
export function factorLabel(row: FactorMove): string {
  if (row.quote !== undefined) return `${row.block} · ${row.quote}`;
  return row.tenor?.length ? `${row.factor} · ${row.tenor.join(' × ')}` : row.factor ?? '';
}

/** The explain's lines in the order they add up: what the held positions made, and the three it
 * is taken apart into - which sum to it by construction, the residual being what is left. */
export function explained(explain: Explain): { label: string; value: number | null }[] {
  return [
    { label: 'Held positions', value: explain.existing },
    { label: 'Carry', value: explain.carry },
    { label: 'Market', value: explain.market },
    { label: 'Residual', value: explain.residual },
  ];
}

export type WaterfallStep = {
  label: string;
  base: number;
  value: number;
  tone: 'pos' | 'neg' | 'total';
};

/** Ordered waterfall steps for P&L attribution: Carry -> top N factor moves by |pnl| -> Other
 * factors (when more than `maxFactors` move) -> Residual -> Total. */
export function waterfallSteps(explain: Explain, maxFactors = 6): WaterfallStep[] {
  const parts: { label: string; value: number }[] = [];
  if (typeof explain.carry === 'number') parts.push({ label: 'Carry', value: explain.carry });
  const ranked = explain.factors
    .filter((row): row is FactorMove & { pnl: number } => typeof row.pnl === 'number' && row.pnl !== 0)
    .sort((a, b) => Math.abs(b.pnl) - Math.abs(a.pnl));
  const top = ranked.slice(0, maxFactors);
  for (const row of top) parts.push({ label: factorLabel(row), value: row.pnl });
  if (ranked.length > maxFactors) {
    const rest = ranked.slice(maxFactors).reduce((sum, row) => sum + row.pnl, 0);
    if (rest !== 0) parts.push({ label: 'Other factors', value: rest });
  }
  if (typeof explain.residual === 'number' && explain.residual !== 0) {
    parts.push({ label: 'Residual', value: explain.residual });
  }
  const steps: WaterfallStep[] = [];
  let running = 0;
  for (const part of parts) {
    const base = part.value >= 0 ? running : running + part.value;
    steps.push({
      label: part.label,
      base,
      value: Math.abs(part.value),
      tone: part.value >= 0 ? 'pos' : 'neg',
    });
    running += part.value;
  }
  const total = typeof explain.existing === 'number' ? explain.existing : running;
  steps.push({
    label: 'Held P&L',
    base: total >= 0 ? 0 : total,
    value: Math.abs(total),
    tone: 'total',
  });
  return steps;
}

/** The residual as a share of what the held positions made - null where either is unknown or
 * nothing was made, since a share of nothing is no reading. */
export function residualShare(explain: Explain): number | null {
  const { existing, residual } = explain;
  return existing === null || residual === null || existing === 0
    ? null : residual / Math.abs(existing);
}

/** Whether the reading in hand is behind the book: only a window ending now can be, since a day
 * struck never moves - and reading one again is a valuation of the whole book, so the screen
 * offers it rather than paying for it on every write. */
export function behind(end: string, readAt: string | undefined, now: string | undefined): boolean {
  return !end && readAt !== undefined && now !== readAt;
}

/** The window the page opens on, a blank being the service's own - the last marks before the end,
 * else since the book began, to now: both blank, and for a seat `held` from a read to now the last
 * two of the marked `days`, or the one day since the book began, which asks no what-if - null
 * where none is marked, when that seat has no window to read. */
export function opensOn(days: { day: string }[], held: boolean):
  { start: string; end: string } | null {
  if (!held) return { start: '', end: '' };
  const [start, end] = days.slice(-2).map((marked) => marked.day);
  if (start === undefined) return null;
  return end === undefined ? { start: '', end: start } : { start, end };
}

/** The marked `days` a window from `from` can end on, the start the reader chose rather than the
 * one answered: those after it, and every one where it is blank, the service's own start - the
 * last marks before the end, else since the book began - a blank sorting before every day. */
export const endsAfter = (days: { day: string }[], from: string): { day: string }[] =>
  days.filter((marked) => marked.day > from);

/** What one P&L read is of, asked again where it moves: the seat reading, which is shown the
 * positions under its own nodes, and the `query` asked (`pnlQuery`). */
export const pnlRead = (seat: string, query: string): string => `${seat}|${query}`;

/** The query `GET /book/pnl` is asked with: a blank end is the book as it stands now, and a
 * blank scope is the whole book. */
export function pnlQuery(start: string, end: string, scope: Record<string, string>,
                         explain: boolean): string {
  const params = new URLSearchParams();
  if (start) params.set('start', start);
  if (end) params.set('end', end);
  for (const [key, value] of Object.entries(scope)) if (value) params.set(key, value);
  if (explain) params.set('explain', 'true');
  return params.toString();
}
