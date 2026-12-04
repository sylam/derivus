import { Fragment, useMemo, useState } from 'react';
import { failure, fillDeal } from '../api';
import {
  baseDateOf, cellText, levelOn, nameOf, quoted, rowsByPath, sizeOf, toRows, type BlotterRow,
} from '../blotter';
import { EmptyState } from '../components/EmptyState';
import { FieldView } from '../components/FieldView';
import { reportCurrency, lagsBook, stampText } from '../desk';
import {
  NO_PAPER, byPath, clientName, closed, heldLines, netOf, nodeAt, type Position, type Ticket,
} from '../positions';
import { clientText, quoteAt, verdictOf, type Verdict } from '../quote';
import {
  bookRisk, clearsNone, clockOf, heldBack, marketOf, noneShown, readAs, riskNow, spineOf, unread,
  useApp, useQuoteList, useQuotes, useRecordRows, written, type TermOf,
} from '../state';
import { formatNumber, ungrouped } from '../tokens';
import {
  datesOf, favour, historyOf, legsOf, markOf, movedTerms, noMark, positionMark, spotDay,
  tradeAt, tradeName, tradeSize, unwindAgainst, unwindFill, unwindWords, type Price,
} from '../trade';
import type { Moved, QuoteGiven } from '../types';
import {
  Back, DealEditor, Gated, OnStrip, SIDE, Stat, Term, TicketSize, TradeCells,
} from '../components/Desk';
import { RecordRow } from '../components/Record';
import { CreditCharge, TicketCard } from '../components/TicketCard';

/** One trade's rows on the record, newest first, asked for by its path where the desk keeps one
 * and read on from where the last read stopped whenever the record's `head` moves
 * (`useRecordRows`), as a read (`unread`): the service's own sentence where it is refused, and no
 * rows until the read of this path lands. */
function useHistory(path: string | undefined, recording: boolean, head: number | null,
                    paths: string) {
  const read = useRecordRows(recording && path !== undefined ? [{ deal_path: path }] : null, head,
                             paths);
  return { ...read, data: read.data && historyOf(read.data[0]) };
}
type History = ReturnType<typeof useHistory>;

/** One trade on one page: what it is in the market's words, where it came from, what it is
 * worth, what happened to it on the record, and the amendment and the unwind - each part saying
 * what holds on this desk where it keeps no record. A leg opens its structure's page. */
export function TradeView() {
  const { state } = useApp();
  const { doc, schema } = state;
  const market = marketOf(state);
  const children = doc?.Calc.Deals?.Deals?.Children ?? [];
  const base = useMemo(() => (doc ? baseDateOf(doc, market) : undefined), [doc, market]);
  const rows = useMemo(() => rowsByPath(toRows(children, schema?.Instrument.containers ?? [], base)),
                       [children, schema, base]);
  const picked = state.selection.picks.trade;
  const trade = picked === undefined ? undefined : tradeAt(children, picked);
  const row = trade && rows.get(trade.path);
  const recording = spineOf(state) !== null;
  const history = useHistory(trade?.path, recording, state.record.spine?.head_lsn ?? null,
                             state.source?.kind === 'book' ? state.source.etag : '');
  const paper = state.paper.data ?? NO_PAPER;
  const held = (trade && byPath(paper.positions).get(trade.path)) || [];
  const units = netOf(held);
  const listed = useQuoteList();

  if (!doc) return null;
  if (!trade || !row) {
    return (
      <EmptyState title="No trade is open." hint={'A trade opens from its name in the blotter, its '
                  + 'node in the portfolio or a booked quote.'} />
    );
  }
  const quote = listed.data ? quoteAt(listed.data.quotes, trade.path, row.reference) ?? null
    : undefined;

  return (
    <div className="main">
      <div className="panel tradepage">
        <div className="pager"><Back /></div>
        <h2 className="tradetitle">{row.reference || '(no reference)'}
          <span className="hint" title="where the book file holds it">{row.object} at{' '}
            <span className="mono">{trade.path}</span></span></h2>
        <Terms row={row} set={trade.set} units={recording ? units ?? null : undefined} held={held}
               quote={quote ?? undefined} />
        <Origin recording={recording} held={held} quote={quote} />
        <Worth path={trade.path} reference={row.reference} legs={row.children.length}
               shut={closed(held)} />
        <History recording={recording} history={history} row={row} rows={rows} />
        <Actions key={`act ${trade.path}`} row={row} held={held} recording={recording} />
      </div>
    </div>
  );
}

/** What the trade is, as the market says it: the client, what it is and on what, how much of it
 * the record holds, its dates, and each leg's side, size and levels on the market's axis. */
function Terms({ row, set, units, held, quote }: {
  row: BlotterRow; set: string | null; units?: number | null; held: Position[];
  quote?: QuoteGiven;
}) {
  const { state } = useApp();
  const { schema } = state;
  const paper = state.paper.data ?? NO_PAPER;
  const market = marketOf(state);
  const shut = closed(held);
  // a trade the record holds nothing of, closed or at a net of none, reads at its sizes as written
  const scale = shut || !units ? undefined : units;
  const read = quoted(row, market, schema);
  const what = tradeName(row, quote, schema);
  const legs = legsOf(row);
  return (
    <section className="card ticket">
      <h3>What it is</h3>
      <div className="nested">
        <div className="ticketline">
          <b>{clientText(set, paper.entities, paper.agreements)}</b>
          <span title={row.object}>{what}</span>
          {read.on && (
            <span title={read.on.title ?? read.on.key}>on {cellText(read.on.value)}</span>
          )}
          {units !== undefined && (
            <span>
              {units === null ? unread(state.paper) ?? <>{noneShown(state)}: its sizes are as written</>
                : heldLines(held).map((line, at) => (
                  <Fragment key={line.id}>{at ? '; ' : ''}
                    {line.closed ? <><Term of={STATUS}><b>closed</b></Term>: holds nothing</>
                      : <><Term of={QUANTITY}>held</Term> <b>{formatNumber(line.quantity)}</b></>}
                    {line.portfolio && ` in ${line.portfolio}`}
                    {line.pending !== null && <>, <b>{formatNumber(line.pending)}</b>{' '}
                      <Term of={PENDING}>waiting on a second seat</Term></>}
                  </Fragment>))}
              {units !== null && (scale === undefined ? '; its sizes are as written'
                : ' of the trade as written')}
            </span>
          )}
        </div>
        <div className="stats">
          {datesOf(row).map(({ key, date }) => (
            <div key={`${key} ${date}`} className="stat">
              <div className="label">
                <Term of={{ store: 'Instrument', name: key, type: [row, ...row.children]
                  .find((one) => key in one.deal)?.object ?? row.object }}>
                  {key.replace(/_/g, ' ').toLowerCase()}
                </Term>
              </div>
              <div className="value">{date}</div>
            </div>
          ))}
        </div>
        <div className="tablewrap">
          <table className="data blotter ticketlegs">
            <thead>
              <tr>
                {row.children.length > 0 && <th>Leg</th>}
                <th title={SIDE}>Desk side</th><th>On</th>
                <th className="n">Amount</th><th>Ccy</th><th className="n">Strike</th>
                <th className="n">Barrier</th><th>Terms</th><th>Expiry</th>
              </tr>
            </thead>
            <tbody>
              {legs.map((leg) => {
                const size = sizeOf(leg.deal, leg.object, schema, market, scale);
                const levels = quoted(leg, market, schema);
                return (
                  <tr key={leg.path}>
                    {row.children.length > 0 && <td className="ref">{nameOf(leg)}</td>}
                    <TradeCells size={size} read={levels} object={leg.object} schema={schema} />
                    <td className="date">{leg.expiry ?? ''}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

const CHIP: Record<string, string> = { approved: 'done', pending: 'running', rejected: 'error' };

/** What the record holds of the trade, a key of the declared `Position`. */
const QUANTITY: TermOf = { answer: 'Position', name: 'quantity' };
const PENDING: TermOf = { answer: 'Position', name: 'pending' };
const STATUS: TermOf = { answer: 'Position', name: 'status' };

/** A node's mark, a key of the declared `DealMark` the risk answer's rows are. */
const MARK: TermOf = { answer: 'DealMark', name: 'value' };

/** A key of the declared `Ticket`, which a clip's row shows. */
const ofTicket = (name: string): TermOf => ({ answer: 'Ticket', name });

/** Where the trade came from: the quote that landed at it, on any desk, its ticket a click away;
 * and where the desk records, who booked it and when, and every clip with what its ticket reads -
 * the tier it fell in, while pending what it waits on, and each check it fell past, a line each, in
 * the service's words. */
function Origin({ recording, held, quote }: {
  recording: boolean; held: Position[]; quote: QuoteGiven | null | undefined;
}) {
  const { state } = useApp();
  const [showing, setShowing] = useState(false);
  const read = useQuotes(showing && quote ? [quote.quote_id] : [], quote ? [quote] : []);
  const pending = quote && read.data?.[quote.quote_id];
  // the trade's first fill: the earliest of those its positions name as booking each
  const [booked] = held.map((position) => position.first_fill).sort((a, b) => a.lsn - b.lsn);
  const tickets: Ticket[] = held.flatMap((position) => position.tickets)
    .sort((a, b) => a.fill - b.fill);
  // what stands where no fill is read, and the quote's line, said once where the two are one
  const unbooked = unread(state.paper)
    ?? noneShown(state, 'no fill on the record opens this trade');
  const unquoted = noneShown(state, 'No quote this desk gave landed here');
  return (
    <section className="card">
      <h3>Where it came from</h3>
      <div className="nested">
        {!recording ? (
          <div className="note">This desk keeps no record: nothing here files who booked this
            trade or a ticket for it.</div>
        ) : (
          <div className="ticketline">
            {booked ? (
              <span><Term of={{ answer: 'Position', name: 'first_fill.actor' }}>booked by</Term>{' '}
                <b>{booked.actor}</b> <Term of={{ answer: 'Position', name: 'first_fill.at' }}>at</Term>
                {' '}{stampText(booked.at)},{' '}
                <Term of={{ answer: 'Position', name: 'first_fill.lsn' }}>record position</Term>{' '}
                {booked.lsn}</span>
            ) : <span className="hint">{unbooked}</span>}
          </div>
        )}
        {quote ? (
          <div className="statusrow">
            <span>
              <Term of={{ answer: 'QuoteGiven', name: 'quote_id' }}>booked from quote</Term>{' '}
              <span className="mono" title={quote.quote_id}>
                {quote.quote_id.slice(0, 8)}…</span>,{' '}
              <Term of={{ answer: 'QuoteGiven', name: 'quoted_by' }}>quoted by</Term>{' '}
              <b>{quote.quoted_by ?? 'no seat named'}</b>{' '}
              <Term of={{ answer: 'QuoteGiven', name: 'quoted_at' }}>at</Term>{' '}
              {stampText(quote.quoted_at)}
            </span>
            <button className="ghost" onClick={() => setShowing(!showing)}>
              {showing ? 'hide its ticket' : 'show its ticket'}
            </button>
          </div>
        ) : quote === null && (booked || !recording || unquoted !== unbooked) && (
          <div className="hint">{unquoted}.</div>
        )}
        {showing && (read.error ? <div className="error-box">{read.error}</div>
          : pending ? <TicketCard pending={pending} />
            : <div className="hint">reading its ticket…</div>)}
        {recording && tickets.length > 0 && (
          <div className="tablewrap">
            <table className="data desk">
              <thead>
                <tr>
                  <th className="n"><Term of={ofTicket('fill')}>Fill</Term></th>
                  <th className="n"><Term of={ofTicket('quantity')}>Qty</Term></th>
                  <th><Term of={ofTicket('execution_reference')}>Execution</Term></th>
                  <th><Term of={ofTicket('actor')}>Ticket by</Term></th>
                  <th><Term of={ofTicket('at')}>At</Term></th>
                  <th><Term of={ofTicket('status')}>Ticket</Term></th>
                </tr>
              </thead>
              <tbody>
                {tickets.map((ticket) => (
                  <tr key={ticket.ticket}>
                    <td className="n">{ticket.fill}</td>
                    <td className="n">{formatNumber(ticket.quantity)}</td>
                    <td className="mono" title={ticket.execution_reference}>
                      {ticket.execution_reference === quote?.quote_id ? `quote ${
                        ticket.execution_reference.slice(0, 8)}…` : ticket.execution_reference}
                    </td>
                    <td>{ticket.actor}{ticket.lsn !== ticket.fill && (
                      <span className="hint"> · <Term of={ofTicket('lsn')}>restruck at</Term>{' '}
                        {ticket.lsn}</span>)}</td>
                    <td>{stampText(ticket.at)}</td>
                    <td className="prose">
                      <span className={`chip ${CHIP[ticket.status] ?? ''}`}>
                        <Term of={ofTicket('status')}>{ticket.status}</Term></span>
                      {ticket.tier && (
                        <span className="hint"> <Term of={ofTicket('tier')}>tier</Term>{' '}
                          <b>{ticket.tier}</b></span>
                      )}
                      {ticket.waits_on && <span className="hint">: {ticket.waits_on}</span>}
                      {(ticket.fell_past ?? []).map((sentence) => (
                        <div key={sentence} className="hint">
                          <Term of={ofTicket('fell_past')}>fell past</Term>: {sentence}</div>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

/** What the trade is worth to the desk, and what the number is on: its own mark where the risk
 * answer holds one, else the top-level node it sits inside, said as that - and, asked for, what
 * it adds to its client's credit numbers. */
function Worth({ path, reference, legs, shut }: {
  path: string; reference: string; legs: number; shut: boolean;
}) {
  const { state } = useApp();
  const risk = bookRisk(state);
  const body = () => {
    if (state.source?.kind !== 'book') {
      return <div className="note">A file opened in this browser is not marked: the risk is a
        reading of the live book.</div>;
    }
    if (risk.error) {
      return <div className={risk.tone}>{risk.error}</div>;
    }
    if (!risk.data) return <div className="hint">{noMark(risk)}</div>;
    const { own, inside } = markOf(risk.marks, path);
    const currency = risk.data.currency ?? '';
    return (
      <>
        <OnStrip computed={stampText(risk.data.as_of)} title={`risk etag ${risk.data.etag}`}
                 currency={currency} lagging={lagsBook(risk.clock, clockOf(state))}
                 loading={risk.loading} />
        <div className="stats">
          {own && <Stat label={<Term of={MARK}>worth to the desk, {favour(own.value)}</Term>}
                        value={own.value} currency={currency} />}
          {inside && (
            <Stat label={<Term of={MARK}>the net of {inside.reference}, which holds it</Term>}
                  value={inside.value} currency={currency} />
          )}
        </div>
        {!own && <div className="note">{noMark(risk, own, shut)}</div>}
        {legs > 0 && (
          <div className="hint">Its {legs} legs have no mark of their own: the book marks the
            structure whole.</div>
        )}
      </>
    );
  };
  return (
    <section className="card">
      <h3>What it is worth</h3>
      <div className="nested">
        {body()}
        {state.source?.kind === 'book' && (
          <CreditCharge key={path} ask={{ deal_path: path, reference: reference || undefined }} />
        )}
      </div>
    </section>
  );
}

/** What happened to the trade, newest first, as the record tells it: who did what and when, and a
 * restrike's each moved term in a line - its declared name, what it was and became, a level on its
 * pair's axis as the leg table reads it (`levelOn`) - the documents it moved whole behind a
 * disclosure. A leg's term reads off that leg (`leg`). */
function History({ recording, history, row, rows }: {
  recording: boolean; history: History; row: BlotterRow; rows: Map<string, BlotterRow>;
}) {
  const { state } = useApp();
  const { schema } = state;
  const market = marketOf(state);
  const moved = (change: Moved) => {
    const at = change.leg ? rows.get(`${row.path}/${change.leg}`) ?? row : row;
    const [term] = movedTerms([change], at.deal, schema);
    const on = levelOn(at, market, schema, change.field);
    const level = (value: unknown) => (on && typeof value === 'number' ? (
      <span className="num" title={on(value).title}>{formatNumber(on(value).value as number)}</span>
    ) : <FieldView value={value} descriptor={term.declared} />);
    return { at, term, level, whole: [change.was, change.became].some((value) => typeof value
      === 'object' && value !== null && !('.Timestamp' in value)) };
  };
  return (
    <section className="card">
      <h3>What happened to it</h3>
      <div className="nested">
        {!recording ? (
          <div className="note">This desk keeps no record: nothing says who booked or changed
            this trade.</div>
        ) : !history.data ? <div className={readAs(null, history).tone}>{unread(history)}</div> : (
          <div className="tablewrap">
            <table className="data desk">
              <tbody>
                {history.data.map((row) => (
                  <RecordRow key={row.lsn} row={row} under={row.changed && (
                    <dl className="signfacts moved">
                      {row.changed.map((change) => ({ change, ...moved(change) }))
                        .map(({ change, at, term, level, whole }) => (
                          <Fragment key={`${change.leg ?? ''} ${change.field}`}>
                            <dt><Term of={{ store: 'Instrument', type: at.object,
                                            name: change.field }}>{term.words}</Term>
                              {change.leg && <span className="hint"> of {nameOf(at)}</span>}</dt>
                            <dd>{whole ? (
                              <details className="fold"><summary>the documents as written</summary>
                                <FieldView value={change.was} descriptor={term.declared} />
                                {' → '}
                                <FieldView value={change.became} descriptor={term.declared} />
                              </details>) : <>{level(change.was)}{' → '}{level(change.became)}
                                {term.unit && <span className="hint"> {term.unit}</span>}</>}</dd>
                          </Fragment>
                        ))}
                    </dl>
                  )} />
                ))}
                {!history.data.length && (
                  <tr><td className="hint">
                    {noneShown(state, 'nothing on the record opens this trade')}.</td></tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

/** What can be done to the trade: its terms amended through the editor the portfolio uses, and
 * on a desk that records, the position unwound at a price - the service's answer kept in view
 * once the position it moved has gone. */
function Actions({ row, held, recording }: {
  row: BlotterRow; held: Position[]; recording: boolean;
}) {
  const { state } = useApp();
  const [editing, setEditing] = useState(false);
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const children = state.doc?.Calc.Deals.Deals.Children ?? [];
  const live = state.source?.kind === 'book';
  // each position is judged where it sits; a trade this seat is shown none of, at the book
  const hold = heldBack(state, 'fill');
  // a seat unwinding nowhere is told once, each position's control holding its own sentence
  const none = clearsNone(state, 'fill');
  const open = held.filter((position) => !closed([position]));
  return (
    <section className="card">
      <h3>What can be done</h3>
      <div className="nested">
        <div className="statusrow">
          <button className="ghost" onClick={() => setEditing(!editing)}>
            {editing ? 'close the terms' : live
              ? <Term of={{ act: 'amendment' }}>amend the terms</Term> : 'the terms as written'}
          </button>
          {!recording && (
            <span className="hint">{live ? 'an amendment rewrites the trade in the book file'
              : 'a file opened here amends nothing on the service'}</span>
          )}
        </div>
        {editing && [row, ...row.children].map((node, at) => {
          const deal = nodeAt(children, node.path);
          return deal && (at === 0 ? <DealEditor key={node.path} path={node.path} node={deal} /> : (
            <details key={node.path} className="fold">
              <summary>{nameOf(node)} · {node.object}</summary>
              <DealEditor path={node.path} node={deal} />
            </details>
          ));
        })}
        {!recording ? (
          <div className="note">This desk keeps no record, so nothing is unwound at a price here:
            an unwind is a fill, and a fill is filed on a desk that records.</div>
        ) : open.length ? <>
          {none && <div className="note">{none}</div>}
          {open.map((position) => {
            const key = `${position.agreement}/${position.portfolio}`;
            const kept = heldBack(state, 'fill', position.portfolio);
            return <Gated key={key} hold={kept} repeated={none !== null}><Unwind row={row}
              position={position} onVerdict={setVerdict} /></Gated>;
          })}
        </> : (
          <Gated hold={hold}><div className="note">{unread(state.paper) ?? `${held.length
            ? 'Closed: the record holds none of it' : noneShown(state)}, so there is nothing to unwind.`}
          </div></Gated>
        )}
        {verdict && (verdict.booked ? (
          <>
            <div className="statusrow">
              <span className="chip done">filed</span>
              <span>the unwind is on the record at position {verdict.booked.lsn ?? '—'}</span>
            </div>
            {verdict.words.filter(Boolean).map((words) => (
              <div key={words} className="note">{words}</div>
            ))}
            {verdict.size && (
              <div className="hint">
                <TicketSize size={verdict.size} of={{ answer: 'Booking', name: 'tier.size' }} />
              </div>
            )}
          </>
        ) : verdict.words.map((words) => <div key={words} className="error-box">{words}</div>))}
      </div>
    </section>
  );
}

/** One position unwound: how much of it - all of it unless typed - at what price, in which
 * currency and, where the price moves cash, settling on which day, asked once more in words saying
 * who pays whom what and when and what is left, then filed as a fill toward nothing under an
 * execution reference minted for that confirm. */
function Unwind({ row, position, onVerdict }: {
  row: BlotterRow; position: Position; onVerdict: (said: Verdict | null) => void;
}) {
  const { state, dispatch } = useApp();
  const held = position.quantity;
  const [units, setUnits] = useState(String(Math.abs(held)));
  const [price, setPrice] = useState('');
  const [currency, setCurrency] = useState(reportCurrency(state.doc));
  const [day, setDay] = useState('');
  const [asking, setAsking] = useState<string | null>(null);
  const [filing, setFiling] = useState(false);
  const count = Number(ungrouped(units.trim()));
  const at = Number(ungrouped(price.trim()));
  // the day the cash settles: as typed, else the spot date the service reads for the trade's pair
  const settles = day || spotDay(riskNow(state).data?.pairs,
                                 quoted(row, marketOf(state), state.schema).on?.value);
  const cost: Price = { amount: at, currency: currency.trim(), day: settles || undefined };
  const typed = units.trim() !== '' && price.trim() !== '' && isFinite(count) && isFinite(at);
  const size = tradeSize(row, marketOf(state), state.schema);
  const client = clientName(state.paper.data?.entities ?? [], position.counterparty)
    || 'the client';
  // the reference the price is typed beside: the desk's mark of these units, or why none is read
  const risk = riskNow(state);
  const unit = positionMark(risk, row.path, position)?.unit;
  const against = unit == null ? `the desk's mark of these units: ${noMark(risk)}`
    : unwindAgainst(held, count, unit, risk.data!.currency ?? '',
                    price.trim() !== '' && isFinite(at) ? cost : undefined);

  async function file(execution: string) {
    setFiling(true);
    try {
      const answer = await fillDeal(position.deal_paths[0], {
        reference: row.reference, execution_reference: execution, portfolio: position.portfolio,
        ...unwindFill(held, count, cost) });
      onVerdict(verdictOf(answer));
      if (answer.written) await written(dispatch, answer);
      setAsking(null);
    } catch (error) {
      onVerdict({ words: [failure(error).error], requote: false });
    } finally {
      setFiling(false);
    }
  }

  return (
    <div className="unwind">
      <div className="statusrow">
        <span className="hint">unwind</span>
        <input className="amount" type="text" inputMode="decimal" value={units}
               onChange={(event) => { setUnits(event.target.value); setAsking(null); }} />
        <button className={`ghost${count === Math.abs(held) ? ' on' : ''}`}
                onClick={() => { setUnits(String(Math.abs(held))); setAsking(null); }}>
          all of it
        </button>
        <span className="hint">of the {formatNumber(held)} <Term of={QUANTITY}>held</Term>
          {position.portfolio ? ` in ${position.portfolio}` : ''}, at</span>
        <input className="amount" type="text" inputMode="decimal" placeholder="price a unit"
               value={price}
               onChange={(event) => { setPrice(event.target.value); setAsking(null); }} />
        <input className="ccy" type="text" value={currency}
               onChange={(event) => { setCurrency(event.target.value); setAsking(null); }} />
        {at !== 0 && isFinite(at) && (
          <>
            <span className="hint">settling on</span>
            <input type="date" value={settles}
                   onChange={(event) => { setDay(event.target.value); setAsking(null); }} />
          </>
        )}
        <button className="primary" disabled={!typed || filing}
                onClick={() => {
                  onVerdict(null);
                  setAsking(`unwind ${new Date().toISOString()}`);
                }}>
          <Term of={{ act: 'fill' }}>unwind</Term>
        </button>
        <span className="hint">a unit is the trade as written, and the price is what one unit
          changes hands at</span>
      </div>
      {against && <div className="hint">{against}</div>}
      {asking && typed && (
        <div className="banner">
          {unwindWords(held, count, size, cost, client)}{' '}
          <button className="primary" disabled={filing} onClick={() => file(asking)}>
            {filing ? 'filing…' : <Term of={{ act: 'fill' }}>file the unwind</Term>}
          </button>{' '}
          <button className="ghost" onClick={() => setAsking(null)}>not yet</button>
          <div className="hint">filed as execution <span className="mono">{asking}</span></div>
        </div>
      )}
    </div>
  );
}
