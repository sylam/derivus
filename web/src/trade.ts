// One trade as a desk reads it - pure, free of React and the network, the way `blotter.ts` and
// `quote.ts` are: which node of the file a path's trade is, what it is worth, what happened to it
// on the record, and what an unwind of it files and leaves.

import {
  SET, cellText, currencyFor, dateOf, fieldsOf, levelOf, quoted, sideWords, sizeOf,
  type BlotterRow, type Picked, type Size,
} from './blotter';
import { instantMs, plural } from './desk';
import { type Position } from './positions';
import { salesNames, ticketFields } from './quote';
import {
  currencyOf, fieldName, formatNumber, isBlank,
} from './tokens';
import type {
  ActivityPage, ActivityRow, BookRisk, DealMark, DealNode, Descriptor, Market, Moved, PositionMark,
  Quote, QuoteGiven, Schema,
} from './types';

const POSITIONAL = /^\d+(?:\/\d+)*$/;

/** The trade a deal path OR stable record address names: a positional path (`0/1`), a fill's
 * `execution_reference`, an `instrument` digest (or `<agreement>/<instrument>`), or a unique deal
 * `Reference` fallback. Resolves to the outermost non-netting-set node beside its enclosing set's
 * reference (null at root), or undefined when absent or ambiguous. */
export function tradeAt(nodes: DealNode[], path: string, positions?: Position[]):
  { path: string; set: string | null } | undefined {
  if (POSITIONAL.test(path)) {
    let level = nodes;
    let at = '';
    let set: string | null = null;
    for (const step of path.split('/')) {
      const node = level[Number(step)];
      if (!node) return undefined;
      at = at ? `${at}/${step}` : step;
      const deal = node.Instrument['.Deal'];
      if (deal.Object !== SET) return { path: at, set };
      set = String(deal.Reference ?? '');
      level = node.Children ?? [];
    }
    return undefined;
  }
  if (positions?.length) {
    const pick = (matches: Position[]) =>
      matches.find((row) => row.deal_paths.length > 0 && row.quantity !== 0)
      ?? matches.find((row) => row.deal_paths.length > 0);
    const slash = path.indexOf('/');
    const matched = pick(positions.filter((row) =>
      row.tickets?.some((clip) => clip.execution_reference === path)))
      ?? (slash > 0 ? pick(positions.filter((row) =>
        row.agreement === path.slice(0, slash) && row.instrument === path.slice(slash + 1))) : undefined)
      ?? pick(positions.filter((row) => row.instrument === path));
    if (matched?.deal_paths.length) {
      return tradeAt(nodes, matched.deal_paths[0]);
    }
  }
  // unique Reference fallback (for local files or before positions resolve)
  const found: { path: string; set: string | null }[] = [];
  const walk = (level: DealNode[], prefix: string, set: string | null) => {
    level.forEach((node, index) => {
      const at = prefix ? `${prefix}/${index}` : String(index);
      const deal = node.Instrument['.Deal'];
      if (deal.Object === SET) {
        walk(node.Children ?? [], at, String(deal.Reference ?? ''));
      } else if (String(deal.Reference ?? '') === path) {
        found.push({ path: at, set });
      }
    });
  };
  walk(nodes, '', null);
  return found.length === 1 ? found[0] : undefined;
}

/** A trade's mark among the risk answer's rows: its own where they hold one - a top-level node's,
 * or a trade's a top-level set holds - and, below the top, the top-level row it sits inside, whose
 * net holds it. */
export function markOf(marks: DealMark[], path: string): { own?: DealMark; inside?: DealMark } {
  const top = path.split('/')[0];
  return { own: marks.find((row) => row.deal_path === path),
           inside: top === path ? undefined : marks.find((row) => row.deal_path === top) };
}

/** In whose favour a mark of `value` to the desk stands. */
export const favour = (value: number): string =>
  (value > 0 ? "in the desk's favour" : value < 0 ? "in the client's favour" : 'flat');

/** A mark as the desk says it: the amount in its currency, and in whose favour it stands. */
export const markText = (value: number, currency: string | null): string =>
  `${formatNumber(value, 'money')}${currency ? ` ${currency}` : ''}, ${favour(value)}`;

/** A `position`'s own row of the risk answer's `per_position` at the deal `path`. */
export const positionMark = (risk: { data: BookRisk | null }, path: string, position: Position):
  PositionMark | undefined => risk.data?.per_position.find((row) => row.deal_path === path
    && row.portfolio === position.portfolio && row.agreement === position.agreement);

/** The mark a row shows off the risk as its screen shows it (`bookRisk`): the deal's own at `path`
 * (`markOf`), and for one `position` held there its own (`positionMark`). */
export const markShown = (risk: { marks: DealMark[]; data: BookRisk | null }, path: string,
                          position?: Position): number | undefined => (position
  ? positionMark(risk, path, position)?.value ?? undefined : markOf(risk.marks, path).own?.value);

/** Why a trade's page reads no mark of the trade's `own` off the risk as its screen shows it
 * (`bookRisk`), null where it reads one: the line holding the seat from the read or the service's
 * refusal, that the book is pricing where nothing has answered, and else `none`, that the answer
 * holds no row of its own - the book marking a trade the record `shut` at nothing. */
export function noMark(risk: { data: unknown; error: string | null }, own?: DealMark, shut = false,
                       none = 'The risk answer holds no mark of this trade\'s own.'): string | null {
  if (risk.error) return risk.error;
  if (!risk.data) return 'pricing the book…';
  return own ? null : shut ? 'Closed: the record holds none of it, so the book marks it at nothing.'
    : none;
}

/** The rows each question to the record answers, under the `key` the questions are asked as, with
 * the cursor each was read to. */
export type RecordRows = { key: string; rows: ActivityRow[][]; since: number[] };

/** Every row each of `reads` answers, read on from `held` where it holds the same `key` and from
 * the first event where it does not: a page at a time, each asked from the cursor the one before
 * answered, until one comes back short of `size`, the rows appended to those held. */
export async function readOn(held: RecordRows | null, key: string,
                             reads: ((since: number) => Promise<ActivityPage>)[],
                             size = 200): Promise<RecordRows> {
  const from = held?.key === key ? held : { key, rows: reads.map(() => []), since: reads.map(() => 0) };
  const read = await Promise.all(reads.map(async (page, at) => {
    const rows = [...from.rows[at]];
    for (let since = from.since[at]; ;) {
      const answer = await page(since);
      rows.push(...answer.rows);
      if (answer.rows.length < size) return { rows, since: answer.lsn };
      since = answer.lsn;
    }
  }));
  return { key, rows: read.map((one) => one.rows), since: read.map((one) => one.since) };
}

/** What a held read of the record is keyed on: its questions, the seat asking, which is shown
 * its own rows, and the book's text a path is read against (`paths`), a delete renumbering them. */
export const recordKey = (questions: unknown[], seat: string, paths = ''): string =>
  JSON.stringify([questions, seat, paths]);

/** What happened to a trade, newest first, off the rows the record answers for it. */
export const historyOf = (rows: ActivityRow[]): ActivityRow[] =>
  [...rows].sort((a, b) => b.lsn - a.lsn);

/** A restrike's or a restatement's moved terms as the deal's terms read them: each by its name in
 * plain words, as the terms panel labels it, beside its declaration - a term inside a container
 * by its path through it - and the currency it is in: an amount's by the size's rule, else the
 * one its description names. */
export function movedTerms(changed: Moved[], deal: Record<string, unknown>,
                           schema: Schema | null):
  (Moved & { words: string; declared?: Descriptor; unit?: string })[] {
  const fields = fieldsOf(schema, String(deal.Object ?? '')) ?? {};
  return changed.map((moved) => {
    const declared = moved.field.split('.').reduce<Descriptor | undefined>(
      (at, key, depth) => (depth ? at?.sub_fields?.[key] : fields[key]), undefined);
    const description = declared?.description ?? moved.field;
    const unit = declared?.sized ? currencyFor(deal, moved.field, fields)?.value
      : currencyOf(description, Object.keys(fields), (key) => deal[key]);
    return { ...moved, declared, unit: unit === undefined ? undefined : String(unit),
             words: fieldName(moved.field) };
  });
}

/** The rows a trade's terms read as: its legs, or the deal itself where it has none. */
export const legsOf = (row: BlotterRow): BlotterRow[] => (row.children.length ? row.children
  : [row]);

/** The trade's size as written, on the pairs of `market`: its own, else the one size every leg
 * states - a collar's two options on one notional - else none. */
export function tradeSize(row: BlotterRow, market: Market | null, schema: Schema | null): Size {
  const own = sizeOf(row.deal, row.object, schema, market);
  if (own.amount || !row.children.length) return own;
  const legs = row.children.map((leg) => sizeOf(leg.deal, leg.object, schema, market));
  const said = (size: Size) => `${size.amount?.value} ${size.of?.value}`;
  return legs.every((leg) => leg.amount && said(leg) === said(legs[0]))
    ? { amount: legs[0].amount, of: legs[0].of } : {};
}

/** The trade's dates: every date a field of it or a leg states whole, each field once where
 * every leg agrees on it, in date order. */
export function datesOf(row: BlotterRow): { key: string; date: string }[] {
  const seen = new Map<string, { key: string; date: string }>();
  for (const deal of [row, ...row.children].map((one) => one.deal)) {
    for (const [key, value] of Object.entries(deal)) {
      const date = dateOf(value);
      if (date) seen.set(`${key} ${date}`, { key, date });
    }
  }
  return [...seen.values()].sort((a, b) => a.date.localeCompare(b.date)
    || a.key.localeCompare(b.key));
}

/** What one unit of a trade changes hands at: an amount in a currency, and the day it settles. */
export type Price = { amount: number; currency: string; day?: string };

/** What an unwind of `units` of a position holding `held` does: the fill's signed quantity,
 * taking the position toward nothing, what is left, and the cash the desk receives at `price`
 * per unit - the consideration from its own side, negative where it pays. */
export function unwindOf(held: number, units: number, price: number):
  { quantity: number; left: number; receives: number } {
  const quantity = -Math.sign(held) * units;
  return { quantity, left: held + quantity, receives: -quantity * price };
}

/** What an unwind's price is set against, in a line: the desk's mark of the `units` unwound - the
 * position's `unit` mark (`positionMark`) times them, from the side `held` - in its `currency` and
 * in whose favour it stands (`markText`) - and, once a `price` is typed in that currency, what the
 * desk makes at it over that mark - the cash it receives less the worth it parts with - or gives
 * up against it. Undefined where no units are. */
export function unwindAgainst(held: number, units: number, unit: number, currency: string,
                              price?: Price): string | undefined {
  if (!units) return undefined;
  const worth = unit * Math.sign(held) * units;
  const money = (value: number) => `${formatNumber(Math.abs(value), 'money')} ${currency}`.trim();
  const makes = price && unwindOf(held, units, price.amount).receives - worth;
  return `The desk marks the ${formatNumber(units)} unwound at ${markText(worth, currency)}${
    makes === undefined ? '.' : price!.currency !== currency
      ? `: a price in ${price!.currency || 'no currency'} is not set against it.`
      : makes === 0 ? ', and this price is that mark.'
        : `, so at this price it ${makes > 0 ? 'makes' : 'gives up'} ${money(makes)} against `
          + 'its mark.'}`;
}

/** The day an unwind's cash settles where none is typed: the spot date the service reads for the
 * pair the trade is `on` (`PairRisk.spot_date`), none where it reads none. */
export const spotDay = (pairs: { pair: string | null; spot_date: string | null }[] | undefined,
                        on: unknown): string =>
  pairs?.find((row) => !!on && row.pair === on)?.spot_date || '';

/** The fill an unwind posts: its signed quantity and its price a unit, settling on the price's day
 * - a price of nothing moves no cash and names no day. */
export function unwindFill(held: number, units: number, price: Price): Record<string, unknown> {
  return { quantity: unwindOf(held, units, price.amount).quantity, price: price.amount,
           price_currency: price.currency, ...(price.amount ? { value_date: price.day } : {}) };
}

/** The confirm an unwind asks: how much of what is held, at what price, who pays whom what on
 * which day, and what is left - in the trade's own size where it states one. */
export function unwindWords(held: number, units: number, size: Size, price: Price,
                            client: string): string {
  const { left, receives } = unwindOf(held, units, price.amount);
  const amount = size.amount?.value;
  const told = (count: number, short = count < 0) => `${formatNumber(Math.abs(count))}${
    typeof amount === 'number' ? ` (${[formatNumber(Math.abs(count) * amount, 'money'),
      size.of?.value].filter(Boolean).join(' ')})` : ''}${short ? ' short' : ''}`;
  const cash = `${formatNumber(Math.abs(receives), 'money')} ${price.currency}${
    price.day ? ` on ${price.day}` : ''}`;
  return `Unwind ${told(units, false)} of the ${told(held)} held, at `
    + `${formatNumber(price.amount, 'money')} ${price.currency} a unit: ${receives === 0
      ? 'no cash moves' : receives > 0 ? `${client} pays the bank ${cash}`
        : `the bank pays ${client} ${cash}`}, and ${left === 0 ? 'nothing is left'
      : `${told(left)} is left`}.`;
}

// ---- a ticket to sign ---------------------------------------------------------------------------

/** What a trade is in the market's words: a structure booked from a quote by its sales name and the
 * form it was dealt in, else its type - a structure's with how many legs it has. */
export function tradeName(row: BlotterRow, quote: Pick<QuoteGiven, 'structure' | 'variation'>
                          | undefined, schema: Schema | null): string {
  if (!quote) return row.children.length ? `${row.object} of ${row.children.length} legs` : row.object;
  const declared = schema?.Structure?.types[quote.structure];
  return `${declared ? salesNames(declared)[0] : quote.structure}${
    quote.variation ? ` · ${quote.variation}` : ''}`;
}

/** A side as the desk says it of itself (`sideWords`). */
const sideText = (side?: Picked): string | undefined => side && sideWords(side.value, 'desk');

/** A ticket in one line a desk reads aloud: what it is, the desk's side and its size in the
 * currency it is of, what it is on, its levels on the market's axis - a structure's leg by leg with
 * the desk's side of each - its terms, and the day it ends. */
export function ticketWords(row: BlotterRow, name: string, market: Market | null,
                            schema: Schema | null): string {
  const levels = (one: BlotterRow, legged: boolean) => {
    const read = quoted(one, market, schema);
    return [legged && sideText(sizeOf(one.deal, one.object, schema, market).side),
      legged && read.sense?.toLowerCase(),
      read.strike && `${legged ? '' : read.sense ? 'strike ' : 'at '}${cellText(read.strike.value)}`,
      read.barrier && `barrier ${cellText(read.barrier.value)}`].filter(Boolean).join(' ');
  };
  const read = quoted(row, market, schema);
  const size = tradeSize(row, market, schema);
  const end = row.expiry ?? row.roll;
  return [name,
    [sideText(size.side),
      size.amount && `${cellText(size.amount.value, 'money')} ${size.of?.value ?? ''}`.trim()]
      .filter(Boolean).join(' '),
    read.on && `on ${read.on.value}${read.sense ? ` ${read.sense.toLowerCase()}` : ''}`,
    row.children.length ? row.children.map((leg) => levels(leg, true)).join(', ')
      : levels(row, false),
    read.terms?.parts.join(', '), end && `expires ${end}`].filter(Boolean).join(' · ');
}

/** A structure's ticket in one line: its sales name and the terms the quote states, each under the
 * parameter name its structure declares, in the order declared - a table a row each. */
export function structureWords(name: string, quote: Pick<Quote, 'structure' | 'variation' | 'params'>,
                               schema: Schema | null): string {
  const declared = schema?.Structure?.types[quote.structure];
  const fields = declared && ticketFields(declared, quote.variation);
  const said = (key: string): string => {
    const value = quote.params[key];
    const columns = fields?.[key]?.columns?.map((column) => column.name) ?? [];
    return Array.isArray(value) ? value.map((row) => (Array.isArray(row)
      ? row.map((cell, at) => [columns[at] ?? '', cell]) : Object.entries(row ?? {}))
      .map(([cell, stated]) => `${fieldName(String(cell))} ${cellText(stated) ?? ''}`).join(' '))
      .join('; ') : cellText(value) ?? '';
  };
  return [name, ...Object.keys(fields ?? quote.params).filter((key) => !isBlank(quote.params[key]))
    .map((key) => `${fieldName(key)} ${said(key)}`)].join(' · ');
}

/** A restrike's moved fields in one line: each by its name, from what it stated to what it states,
 * a level on the pair's axis as the trade's level columns read it (`levelOf`). */
export const restruckWords = (changed: Moved[], deal: Record<string, unknown>,
                              market: Market | null, schema: Schema | null): string =>
  movedTerms(changed, deal, schema).map((moved) => `${moved.words} ${[moved.was, moved.became]
    .map((value) => cellText(levelOf(deal, moved.field, value, market, schema).value))
    .join(' → ')}`).join(', ');

/** The service's clock at `here` on this browser's: its stamp at a read (`asOf`), run on by what
 * this browser counted since it took the read at `read`, so a wait is measured on one clock. */
export const serviceNow = (asOf: string, read: number, here: number): number =>
  (instantMs(asOf) ?? read) + Math.max(0, here - read);

/** How long a ticket has waited for its signature at `now`, in words: minutes within the hour, then
 * hours on the day it was booked, then since yesterday, then days - every count floored, and the
 * days this browser's calendar ones. */
export function waitedText(since: string | null, now: number): string {
  const at = instantMs(since);
  if (at === undefined) return since ?? '';
  const minutes = Math.floor((now - at) / 60_000);
  const day = (ms: number) => {
    const date = new Date(ms);
    return Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 86_400_000;
  };
  const days = Math.round(day(now) - day(at));
  if (minutes < 1) return 'under a minute';
  if (minutes < 60) return plural(minutes, 'minute');
  if (days < 1) return plural(Math.floor(minutes / 60), 'hour');
  return days === 1 ? 'since yesterday' : plural(days, 'day');
}
