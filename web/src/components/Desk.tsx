// Shared desk primitives: back navigation, side/value/money cells, valuation strip, deal editor.

import { useId, useState, type ReactNode, type SyntheticEvent } from 'react';
import { amendDeal } from '../api';
import {
  cellText, describe, levelOn, quoted, sideWords, toRows, type Picked, type Quoted, type Size,
} from '../blotter';
import { LIMIT_USAGE, amountsText, type LimitRead } from '../client';
import { marketSource, stampText, valuationDay } from '../desk';
import { byPath } from '../positions';
import { verdictOf } from '../quote';
import {
  grantsRead, heldBack, marketOf, mayUnder, spineOf, useApp, written, type Act,
} from '../state';
import { declared, type TermOf } from '../state';
import { fieldName, formatNumber, ungrouped, type Kind } from '../tokens';
import { tradeAt } from '../trade';
import type { DealNode, JobDoc, Schema } from '../types';
import { DealPanels, type AmendField } from './FieldView';

/** Back button to the tab the current page was opened from, if any. */
export function Back() {
  const { state, dispatch, labels } = useApp();
  const back = state.back === null ? undefined : labels[state.back];
  return back ? (
    <button className="ghost" onClick={() => dispatch({ type: 'TAB', tab: state.back! })}>
      ‹ back to {back}
    </button>
  ) : null;
}

/** Tooltip explaining whose side the Side column states. */
export const SIDE = 'the desk\'s side of the trade, as the desk booked it: '
  + 'Sell is the desk selling, whatever the client calls the same trade';

/** Buy or sell chip, whatever field name the family uses, naming `who` holds the side
 * (`sideWords`): in the desk's frame, else in the one `whose` says. */
function Side({ side, whose = SIDE, who = 'desk' }: {
  side?: Picked; whose?: string; who?: 'desk' | 'client';
}) {
  const text = side ? cellText(side.value) : undefined;
  if (!text) return null;
  const short = ['Sell', 'Pay', 'Payer', 'Lender'].includes(text) ? 'sell' : 'buy';
  return (
    <span className={`side ${short}`} title={`${whose} (${side!.title ?? side!.key})`}>
      {sideWords(text, who)}</span>
  );
}

/** One picked numeric or scalar column cell, marked where a recipe `solved` it; complex shapes
 * show an expander hint. */
export function Value({ picked, object, schema, kind, solved = false }: {
  picked?: Picked; object: string; schema: Schema | null; kind?: Kind; solved?: boolean;
}) {
  const className = solved ? 'n solved' : 'n';
  if (!picked) return <td className={className} />;
  const text = cellText(picked.value, kind);
  const exact = typeof picked.value === 'number' ? `: ${picked.value}` : '';
  const title = picked.title ?? describe(schema, object, picked.key) + exact;
  if (text === undefined) {
    return <td className={className}><span className="hint" title={title}>{'{…}'}</span></td>;
  }
  return <td className={className} title={title}>{text}</td>;
}

/** A trade's cells as every table reads them: its side (`whose` frame, held by `who`), what it is
 * on with its sense, its amount then the currency it is in, its strike and barrier on the market's
 * axis - a level the recipe `solved` marked - and its terms; a closed trade's side and amount
 * blank. */
export function TradeCells({ size, read, object, schema, closed = false, solved, whose, who }: {
  size: Size; read: Quoted; object: string; schema: Schema | null; closed?: boolean;
  solved?: 'strike' | 'barrier'; whose?: string; who?: 'desk' | 'client';
}) {
  const level = (which: 'strike' | 'barrier') => (
    <Value picked={read[which]} object={object} schema={schema} solved={solved === which} />);
  return (
    <>
      <td>{!closed && <Side side={size.side} whose={whose} who={who} />}</td>
      <td title={read.on?.title ?? read.on?.key}>
        {read.on ? cellText(read.on.value) : ''}{read.sense && ` ${read.sense}`}</td>
      {closed ? <td className="n" />
        : <Value picked={size.amount} object={object} schema={schema} kind="money" />}
      <td title={size.of?.key}>{size.of ? cellText(size.of.value) ?? '' : ''}</td>
      {level('strike')}
      {level('barrier')}
      <td className="terms" title={read.terms?.title}>{read.terms?.parts.join(' · ')}</td>
    </>
  );
}

/** Formatted money figure: always amount followed by currency. */
export function Money({ value, currency, kind = 'money' }: {
  value: number; currency?: string | null; kind?: Kind;
}) {
  return (
    <>{formatNumber(value, kind)}{currency && <> <span className="unit">{currency}</span></>}</>
  );
}

/** One credit limit in a line (`limitRead`): whose it is where the line stands off its entity's
 * own row, its amounts, the flag where it is breached, each count under its declared key's name
 * and sentence, and the service's sentence where its usage is not comparable. */
export function LimitLine({ read, whose }: { read: LimitRead; whose?: string }) {
  return (
    <div className="ticketline limitline" title={LIMIT_USAGE}>
      {whose && <b>{whose}</b>}
      {read.figures.map((figure) => (
        <span key={figure.label}><span className="hint">{figure.label}</span>{' '}
          <b className={signed('', figure.value)}>
            <Money value={figure.value} currency={read.currency} kind="whole" /></b></span>
      ))}
      {read.flag && <span className="chip error">{read.flag}</span>}
      {read.counts.map(({ key, count }) => (
        <span key={key}><span className="hint">
          <Term of={{ answer: 'CreditLimit', name: key }}>{fieldName(key)}</Term></span> {count}
        </span>))}
      {read.said && <span className="hint">{read.said}</span>}
    </div>
  );
}

/** The notional the last cap on a ticket's route read it at, by currency, where a seat decides on
 * the ticket - `of` the key of the answer it is read off; nothing where no tier caps a notional. */
export function TicketSize({ size, of }: { size?: Record<string, number> | null; of: TermOf }) {
  const said = size && amountsText(size);
  return said ? <><Term of={of}>size</Term> {said}</> : null;
}

/** A figure's class (`value` on a stat tile, `n` in a table, none in a line), a negative one in the
 * loss colour. */
const signed = (kind: string, value: number | null) =>
  [kind, value !== null && value < 0 && 'neg'].filter(Boolean).join(' ') || undefined;

/** A stat tile: its label and an optional amount (money by default) in its currency, signed in
 * colour (`signed`), its exact figure on the hover unless `title` says otherwise; null shows a
 * dash. */
export function Stat({ label, value, currency, title, kind = 'money' }: {
  label: ReactNode; value: number | null; currency?: string | null; title?: string; kind?: Kind;
}) {
  return (
    <div className="stat" title={title ?? (value === null ? undefined : String(value))}>
      <div className="label">{label}</div>
      <div className={signed('value', value)}>
        {value === null ? '—' : <Money value={value} currency={currency} kind={kind} />}
      </div>
    </div>
  );
}

/** Table cell for an optional amount (whole units by default), signed in colour (`signed`), its
 * exact figure on the hover unless `title` says otherwise; null shows a dash under the hover
 * `absent`, and nothing where none is given. */
export function Amount({ value, currency, absent, title, kind = 'whole' }: {
  value: number | null; currency?: string | null; absent?: string; title?: string; kind?: Kind;
}) {
  return (
    <td className={signed('n', value)}
        title={value === null ? undefined : title ?? String(value)}>
      {value !== null ? <Money value={value} currency={currency} kind={kind} />
        : absent && <span className="hint" title={absent}>—</span>}
    </td>
  );
}

/** A control in its place: where the seat is held from it (`hold`), the control still there and
 * disabled, the record's own sentence on it and beside it, after its `label` where one is given -
 * on it alone where the control repeats beside every entry of a list (`repeated`); else the
 * control. The one way a control is held back from what `may` answers. */
export function Gated({ label, hold, repeated, children }: {
  label?: string; hold: string | null; repeated?: boolean; children?: ReactNode;
}) {
  if (!hold) return <>{children}</>;
  // held, a control stays where it is, disabled, with the record's own sentence on it and beside it
  return (
    <fieldset className="gated" disabled title={hold}>
      {label !== undefined && <span className="hint">{label}</span>}
      {children}
      {!repeated && <span className="held">{hold}</span>}
    </fieldset>
  );
}

/** A queued job's wait, and what ended it where that was a refusal (`useQueued`). */
export function Waiting({ run, error }: {
  run: { status: string; since: number } | null; error: string | null;
}) {
  return (
    <>
      {run && (
        <span className="chip running">
          pricing - {run.status}, {Math.floor((Date.now() - run.since) / 1000)} s
        </span>
      )}
      {error && <div className="error-box">{error}</div>}
    </>
  );
}

/** Header strip stating valuation day, timestamp, currency and market for a screen's numbers. */
export function OnStrip({ computed, title, currency, lagging, loading, doc, again }: {
  computed: ReactNode; title?: string; currency: ReactNode; lagging: boolean; loading: boolean;
  doc?: JobDoc; again?: string;
}) {
  const { state } = useApp();
  const on = doc ?? state.doc;
  const market = marketSource(on, marketOf(state));
  return (
    <div className={`onstrip${lagging ? ' behind' : ''}`}>
      <span><span className="k">valued on</span><b>{valuationDay(on) || '—'}</b></span>
      <span title={title}><span className="k">computed</span>{computed}</span>
      <span><span className="k">reported in</span><b>{currency || '—'}</b></span>
      <span>
        <span className="k">market</span>
        {market.file ? <><b>{market.file}</b> with the book's own block over it</>
          : <>the book's own block</>}
        {market.seen && <>, quotes last seen {stampText(market.seen)}</>}
      </span>
      {lagging && (
        <span className="lag">
          These numbers are of an earlier book: it or its record has moved since they were read.
          {again ?? (loading ? ' A fresh read is on its way.'
            : ' They are read again on the next poll.')}
        </span>
      )}
    </div>
  );
}

const RESTRIKE = 'Filing this restrikes the trade: its new terms are filed under a new instrument '
  + 'and go through approval again.';

/** Deal panels at `path` with market-quoted hints and live scalar editing (restrikes on record): a
 * strike, a barrier or a rate on a pair shown, typed and hinted on the pair's axis through the
 * leg table's own road (`levelOn`), the deal's own figure filed. */
export function DealEditor({ path, node }: { path: string; node: DealNode }) {
  const { state, dispatch } = useApp();
  const [said, setSaid] = useState<string[]>([]);
  const recording = spineOf(state) !== null;
  const row = toRows([node], state.schema?.Instrument.containers ?? [], undefined)[0];
  const read = quoted(row, marketOf(state));
  const axis = (key: string) => levelOn(row, marketOf(state), state.schema, key);
  // the positions of the trade the path names, a leg's being its structure's
  const trade = tradeAt(state.doc?.Calc.Deals.Deals.Children ?? [], path)?.path ?? path;
  const held = byPath(state.paper.data?.positions ?? []).get(trade) ?? [];
  const beside = (key: string, typed: string | null) => {
    const level = [read.strike, read.barrier].find((picked) => picked?.key === key);
    // what the input holds, read back as the deal writes it and on the axis again with its hover
    const figure = typed === null || typed.trim() === '' ? NaN : Number(ungrouped(typed.trim()));
    const on = axis(key);
    const title = on && isFinite(figure) ? on(on(figure).value as number).title : level?.title;
    if (title) return <span className="readas">the market quotes {title}</span>;
    if (key === 'Barrier_Type' && read.terms) {
      return <span className="readas">the market reads {read.terms.parts.join(' · ')}</span>;
    }
    return key === 'Option_Type' && read.on && read.sense && (
      <span className="readas">
        a {read.sense} on {String(read.on.value)} as the market quotes it</span>);
  };
  const onAmend: AmendField | undefined = state.source?.kind === 'book'
    ? async (key, wireValue) => {
      const answer = await amendDeal(path, { [key]: wireValue });
      setSaid(answer.written ? verdictOf(answer).words : []);
      return written(dispatch, answer);
    } : undefined;
  return (
    <>
      {said.map((words) => <div key={words} className="note">{words}</div>)}
      <DealPanels deal={node.Instrument['.Deal']} schema={state.schema} onAmend={onAmend}
                  hold={heldBack(state, 'amendment', held[0]?.judged_at)}
                  beside={beside} ask={recording ? RESTRIKE : undefined}
                  turned={(key) => {
                    const on = axis(key);
                    return on && ((level: number) => on(level).value as number);
                  }} />
    </>
  );
}

/** A label, a column's header, a status word or an act's name as the service declares it: the
 * declared sentence on hover and on keyboard focus, and a link to its own section of the served
 * documentation, the words shown staying the way to read the value - an act's declared label
 * where none are passed - and under the sentence, where the seat is held from the act, the
 * record's sentence why (`held`). Plain where nothing declares it. */
export function Term({ of, held, children }: {
  of: TermOf; held?: string | null; children?: ReactNode;
}) {
  const { state } = useApp();
  const id = useId();
  const { says, href, label } = declared(state.schema, of);
  const shown = children ?? label ?? ('act' in of ? of.act : of.name.split('.').pop());
  if (!says) return <>{shown}</>;
  // a click on the sentence or its link is the reader's, never the control's the term names
  return (
    <span className="term" tabIndex={0} aria-describedby={id} onMouseEnter={place}
          onFocus={place}>
      {shown}
      <span className="term-says" role="tooltip" id={id}
            onClick={(event) => event.stopPropagation()}>
        {says}{href && <> <a href={href} target="_blank" rel="noreferrer">more</a></>}
        {held && <span className="held">{held}</span>}
      </span>
    </span>
  );
}

/** Opens a term's sentence (its last child) fixed to the window, so no scrolling table or card
 * clips it: flush under the term, or over it where the window ends first, and never past the
 * window's right edge. */
function place(event: SyntheticEvent<HTMLElement>) {
  const term = event.currentTarget.getBoundingClientRect();
  const says = event.currentTarget.lastElementChild as HTMLElement;
  const below = term.bottom + says.offsetHeight <= innerHeight;
  says.style.left = `${Math.max(0, Math.min(term.left, innerWidth - says.offsetWidth))}px`;
  says.style.top = `${below ? term.bottom : term.top - says.offsetHeight}px`;
}

/** What the open tab does, for the seat on screen at this book, as a sentence: the acts it files
 * and runs it asks that the seat may perform, those it may only under a node of the book, each
 * node named (`mayUnder`), then those it may not, each by its declared label -
 * its meaning on hover and focus, and where held the record's own sentence under it (`heldBack`) -
 * and, to the seat declaring who may do what, each act clearing a worklist list that no grant
 * reaches where the record judges it (`ungranted`). Nothing off a desk that records, or until the
 * grants are read. */
export function MayHere({ acts }: { acts: Act[] }) {
  const { state } = useApp();
  if (!spineOf(state) || !grantsRead(state) || !acts.length) return null;
  const held = acts.filter((act) => heldBack(state, act));
  // an act held at the book and granted under it is said under the nodes that grant it
  const under = new Map<string, Act[]>();
  for (const act of held) {
    const nodes = mayUnder(state, act).join(', ');
    if (nodes) under.set(nodes, [...(under.get(nodes) ?? []), act]);
  }
  const nowhere = held.filter((act) => !mayUnder(state, act).length);
  const ungranted = (grantsRead(state)?.read?.ungranted ?? []) as Act[];
  const named = (some: Act[]) => some.map((act, at) => (
    <span key={act}>{at ? ', ' : ''}<Term of={{ act }} held={heldBack(state, act)} /></span>));
  return (
    <div className="mayhere">
      <span className="hint">{grantsRead(state)?.read?.seat} here</span>
      {held.length < acts.length && (
        <span>you may: {named(acts.filter((act) => !held.includes(act)))}</span>)}
      {[...under].map(([nodes, some]) => (
        <span key={nodes}>you may under {nodes}: {named(some)}</span>))}
      {nowhere.length > 0 && <span className="held">not for this seat: {named(nowhere)}</span>}
      {ungranted.length > 0 && (
        <span className="held"><Term of={{ answer: 'SeatView', name: 'ungranted' }}>
          no grant lets a seat</Term> {named(ungranted)}</span>)}
    </div>
  );
}
