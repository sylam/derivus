import { Fragment, useEffect, useMemo, useState } from 'react';
import {
  approveTicket, failure, getBookCollateral, getCloseCheck, getDiary, postClose, postMarks,
  postTransition, rejectTicket, saveBlob, strikeSettlements,
} from '../api';
import { baseDateOf, rowsByPath, toRows, type BlotterRow } from '../blotter';
import { amountsText, paperLine } from '../client';
import { Declared } from '../components/AgreementForm';
import { Gated, Term } from '../components/Desk';
import { EmptyState } from '../components/EmptyState';
import { pastDue, stampText } from '../desk';
import { NO_PAPER } from '../positions';
import { clientText, pricingNotes, quoteAt, spreadText } from '../quote';
import {
  closeMarks, coming, heldOnce, listHead, noWork, openItems, weekAhead,
} from '../spine';
import {
  type Act, clearsNone, heldBack, marketOf, opened, useApp, useQueued, useQuoteList, useQuotes,
  useRead,
} from '../state';
import { formatNumber, ungrouped } from '../tokens';
import {
  restruckWords, serviceNow, structureWords, ticketWords, tradeAt, tradeName, waitedText,
} from '../trade';
import type {
  CloseVerdict, Decided, ListDeclared, PendingQuote, SettlementFile, WorkRow, Worklist,
} from '../types';
import { TicketCard } from '../components/TicketCard';

/** The trade a worklist row names by its path, as the book file holds it now and read on the
 * market's pairs: what its ticket line reads (`ticketWords`). */
function useTrades() {
  const { state } = useApp();
  const { doc, schema } = state;
  const market = marketOf(state);
  const children = doc?.Calc.Deals?.Deals?.Children ?? [];
  const rows = useMemo(() => rowsByPath(toRows(children, schema?.Instrument.containers ?? [],
                                               doc ? baseDateOf(doc, market) : undefined)),
                       [children, schema, doc, market]);
  return (path?: string | null): BlotterRow | undefined => {
    const at = path ? tradeAt(children, path) : undefined;
    return at && rows.get(at.path);
  };
}

/** What waits on this seat: every list the service declares (`lists`), in its order, under its
 * title and the acts that clear it - the tickets it signs, the payments due, the trades
 * unconfirmed, the collateral the day's marks call and the rest - each row beside the fact that
 * clears it, and the book's day's close behind the check's own verdict. Read off the ONE worklist
 * the banner reads, so the two never count apart, and nothing kept here - a row leaves when its
 * fact lands. A refusal is the service's own sentence. */
export function BackOfficeView() {
  const { state } = useApp();
  const [scope, setScope] = useState<'all' | 'mine'>('all');
  const { spine, worklist, worklistError } = state.source?.kind === 'book'
    ? state.record : { spine: null, worklist: null, worklistError: null };
  // the day's close is checked again at every read of what waits, which is every head move
  const read = useRead(worklist ? () => getCloseCheck(worklist.date) : null, [worklist]);
  const trades = useTrades();

  const none = noWork(spine !== null, state.source?.kind === 'book');
  if (none) return <EmptyState {...none} />;
  const check = read.data;
  const error = worklistError ?? read.error;
  if (!worklist) {
    return error ? (
      <div className="main"><div className="panel"><div className="error-box">{error}</div></div></div>
    ) : <EmptyState title="Reading what waits…" hint="The tickets, the diary's payments, the fills, the day's calls." />;
  }
  const myTotal = worklist.lists.reduce(
    (sum, { name }) => sum + worklist[name].filter((row) => row.may === null).length, 0);
  const allTotal = worklist.lists.reduce((sum, { name }) => sum + worklist[name].length, 0);
  return (
    <div className="main">
      <div className="panel">
        <div className="ops-scope-bar">
          <button type="button" className={`ghost${scope === 'mine' ? ' on' : ''}`}
                  onClick={() => setScope('mine')}>
            My Actions ({myTotal})
          </button>
          <button type="button" className={`ghost${scope === 'all' ? ' on' : ''}`}
                  onClick={() => setScope('all')}>
            All Desk ({allTotal})
          </button>
          <span className="spacer" />
          <span className="hint">as of <span className="mono">{worklist.date}</span></span>
        </div>
        {error && <div className="error-box">{error}</div>}
        {check && <CloseCheck check={check} worklist={worklist} />}
        {worklist.lists.map((declared) => {
          const { name: list, title, acts } = declared;
          if (list === 'pending') {
            return <Tickets key={`${list}/${worklist.seat ?? ''}`} worklist={worklist}
                            declared={declared} mineOnly={scope === 'mine'} />;
          }
          // a list held for one reason - a refused read, the one act clearing it performed nowhere,
          // or every row's own `may` alike - says it once, each row's control on its hover; a list
          // of other seats' rows says so rather than counting them as this seat's
          const act = acts[0] as Act;
          const allRows = worklist[list];
          const rows = scope === 'mine' ? allRows.filter((row) => row.may === null) : allRows;
          if (scope === 'mine' && rows.length === 0) return null;
          const hold = acts.length > 1 && rows.length ? null : clearsNone(state, act);
          const once = hold ?? heldOnce(rows);
          const head = listHead(worklist, list);
          return (
            <section className="card" key={list}>
              <h3><Term of={{ answer: 'WorklistView', name: list }}>{title}</Term>
                {head.others && scope !== 'mine' ? <> · <Term of={{ answer: 'WorkRow', name: 'may' }}>
                  waiting on another seat</Term></>
                  : !hold && ` (${scope === 'mine' ? rows.length : head.count})`}<Clears acts={acts} /></h3>
              {list === 'payments' && <Coming worklist={worklist} />}
              {list === 'calls' && <Agreements worklist={worklist} />}
              {rows.length > 0 && (
                <div className="tablewrap">
                  <table className="data">
                    <tbody>
                      {rows.map((row, position) => (
                        <Clearing key={`${row.key}/${row.agreement ?? ''}/${position}`}
                                  act={act} hold={once ?? row.may} repeated={once !== null}
                                  row={row} day={worklist.date} trade={trades(row.deal_path)} />
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {(once || !rows.length) && (
                <div className="nested">{nothing(once, 'nothing waits on this seat')}</div>)}
              {list === 'payments' && <Strike day={worklist.date} />}
            </section>
          );
        })}
        {scope === 'mine' && myTotal === 0 && (
          <div className="card"><div className="nested hint">Nothing waits on this seat.</div></div>
        )}
      </div>
    </div>
  );
}

/** The acts that clear a list, each by its declared label in a chip apart from the list's title. */
const Clears = ({ acts }: { acts: string[] }) => (
  <>{acts.map((act) => <span key={act} className="chip clears"><Term of={{ act }} /></span>)}</>
);

/** A list held for one reason says it once (`hold`); an empty one that none waits. */
const nothing = (hold: string | null, none: string) =>
  <div className={hold ? 'note' : 'hint signing'}>{hold ?? none}</div>;

/** What a verdict answered, kept on the card once its ticket has left the list. */
type Said = { status: string | null; text: string };

/** The tickets waiting for a second seat: those this seat signs, each with its two verdicts, then
 * those it is shown waiting on another seat, each with its verdicts held by the record's sentence
 * why, which it reads and never clears. What a verdict answered stays after its row leaves, which
 * it does when the record's head moves past it. Titled and held as the list is declared, by its
 * first act. */
function Tickets({ worklist, declared, mineOnly }: {
  worklist: Worklist; declared: ListDeclared; mineOnly: boolean;
}) {
  const { state } = useApp();
  const trades = useTrades();
  const [said, setSaid] = useState<Said | null>(null);
  // live 1s tick while pending tickets wait, so waiting age never goes stale
  const [now, setNow] = useState(Date.now());
  const read = useMemo(() => Date.now(), [worklist]);
  useEffect(() => {
    if (!worklist.pending.length) return;
    const timer = setInterval(() => setNow(Date.now()), 1_000);
    return () => clearInterval(timer);
  }, [worklist.pending.length]);
  // the tickets this seat signs, and those it is shown waiting on another seat, by each one's `may`
  const signs = worklist.pending.filter((row) => row.may === null);
  const elsewhere = worklist.pending.filter((row) => row.may !== null);
  const positions = state.paper.data?.positions ?? [];
  const executions = new Map(positions.flatMap((position) => position.tickets)
    .map((ticket) => [ticket.ticket, ticket.execution_reference]));
  // each ticket's quote is the one that booked its trade, read whole for its margin and spread
  const desk = useQuoteList();
  const given = (row: WorkRow) => (desk.data && row.deal_path
    ? quoteAt(desk.data.quotes, row.deal_path, row.reference) : undefined);
  const quotes = useQuotes([...new Set(worklist.pending
    .flatMap((row) => given(row)?.quote_id ?? []))], desk.data?.quotes);
  // a row held where its whole list is says nothing beside its controls: the list says it once
  const signing = (row: WorkRow, hold: string | null, repeated: boolean) => {
    const quote = given(row);
    return (
      <Signing key={row.key} row={row} trade={trades(row.deal_path)}
               now={serviceNow(worklist.as_of, read, now)} hold={hold}
               repeated={repeated} execution={executions.get(row.key)}
               quote={!desk.data ? undefined : quote ? quotes.data?.[quote.quote_id] : null}
               onSaid={setSaid} />
    );
  };
  // what holds this seat from signing: the book's verdict, else each row's own
  const act = declared.acts[0] as Act;
  const hold = heldBack(state, act);
  const signsNone = clearsNone(state, act);
  return (
    <>
      <section className="card">
        <h3><Term of={{ answer: 'WorklistView', name: declared.name }}>{declared.title}</Term>
          {!signsNone && ` (${worklist.counts[declared.name]})`}<Clears acts={declared.acts} />
        </h3>
        <div className="nested">
          {(desk.error ?? quotes.error) && (
            <div className="error-box">
              the desk's quotes did not answer: {desk.error ?? quotes.error}
            </div>
          )}
          {said && (
            <div className="statusrow">
              <span className={`chip ${said.status === 'approved' ? 'done' : 'error'}`}>
                {said.status ?? 'filed'}</span>
              <span>{said.text}</span>
            </div>
          )}
          {signs.map((row) => signing(row, hold, true))}
          {(hold || !signs.length)
            && nothing(signsNone ?? hold, 'nothing waits on this seat to sign')}
        </div>
      </section>
      {!mineOnly && elsewhere.length > 0 && (
        <section className="card">
          <h3>
            <Term of={{ answer: 'WorkRow', name: 'may' }}>Waiting on another seat</Term>
            {' '}({elsewhere.length}) <span className="hint">read only</span></h3>
          <div className="nested">
            {elsewhere.map((row) => signing(row, hold ?? row.may ?? null, hold !== null))}
          </div>
        </section>
      )}
    </>
  );
}

/** One pending ticket as its signer reads it: the client, what the ticket does and the trade in one
 * line - a structure by the terms its quote states, a restrike with the terms it moves - its reference
 * opening its page; who booked it, when and how long it has waited; why it waits, in the tier's own
 * words, and each check that sent it past an earlier tier, a line each; what it was quoted at and
 * what the quote says of how it was priced (`pricingNotes`), its ticket a click away; the paper it books under - then its two verdicts, held where `hold` or the
 * seat's grant to refuse says, `hold` on the controls alone where its list says it (`repeated`).
 * Either refusal is the service's sentence, verbatim. */
function Signing({ row, trade, now, hold, repeated, execution, quote, onSaid }: {
  row: WorkRow; trade?: BlotterRow; now: number; hold: string | null; repeated: boolean;
  execution?: string; quote?: PendingQuote | null; onSaid: (said: Said) => void;
}) {
  const { state, dispatch } = useApp();
  const { schema } = state;
  const paper = state.paper.data ?? NO_PAPER;
  const [reason, setReason] = useState('');
  const [refused, setRefused] = useState<string | null>(null);
  const [filing, setFiling] = useState(false);
  const [showing, setShowing] = useState(false);
  const reference = row.reference ?? row.key.slice(0, 12);
  const client = clientText(row.agreement ?? null, paper.entities, paper.agreements);

  async function decide(verdict: () => Promise<Decided>, why?: string) {
    setFiling(true);
    try {
      const answer = await verdict();
      setRefused(null);
      onSaid({ status: answer.status, text: `${reference} for ${client}: ${answer.status}${
        why ? `, "${why}"` : ''}, on the record at position ${answer.recorded.lsn}.` });
    } catch (error) {
      setRefused(failure(error).error);
    } finally {
      setFiling(false);
    }
  }

  const quoted = () => {
    if (quote === undefined) return 'reading…';
    if (quote === null) return <>booked from no quote this desk gave{execution !== undefined && <>:
      its execution reference is <span className="mono">{execution}</span></>}</>;
    const { net, currency, margin } = quote.quote;
    return (
      <>
        <Term of={{ answer: 'PendingQuote', name: 'quote.net' }}>net</Term>{' '}
        <b>{formatNumber(net, 'money')} {currency}</b>
        {margin && <>
          , <Term of={{ answer: 'PendingQuote', name: 'quote.margin' }}>sales margin</Term>{' '}
          <b>{formatNumber(margin.amount, 'money')} {margin.currency}</b></>}
        , <Term of={{ answer: 'PendingQuote', name: 'quoted_by' }}>quoted by</Term>{' '}
        <b>{quote.quoted_by ?? 'no seat named'}</b> at {stampText(quote.quoted_at)}{' '}
        <button className="ghost" onClick={() => setShowing(!showing)}>
          {showing ? 'hide its ticket' : 'show its ticket'}
        </button>
        <div className="hint">{spreadText(quote.quote)}</div>
        {pricingNotes(quote.quote).map((note) => <div key={note} className="hint">{note}</div>)}
      </>
    );
  };

  return (
    <div className="signing">
      <div className="ticketline">
        <b>{client}</b>
        {row.does && <Term of={{ answer: 'WorkRow', name: 'does' }}>{row.does}</Term>}
        <span>{!trade ? `the book file holds no trade at ${row.deal_path ?? 'any path'}`
          : quote?.quote ? structureWords(tradeName(trade, quote.quote, schema), quote.quote, schema)
            : ticketWords(trade, tradeName(trade, undefined, schema), marketOf(state), schema)}</span>
        {trade && row.changed && <span>{restruckWords(row.changed, trade.deal, marketOf(state),
                                                      schema)}</span>}
        {row.pays && <Term of={{ answer: 'WorkRow', name: 'pays' }}>{row.pays}</Term>}
        <button className="tradelink ref" title="open the trade's page"
                onClick={() => opened(dispatch, state.doc, row.deal_path)}>{reference} ›</button>
      </div>
      <dl className="signfacts">
        <dt><Term of={{ answer: 'WorkRow', name: 'booker' }}>booked</Term></dt>
        <dd>by <b>{row.booker}</b> at {stampText(row.since)}
          {typeof row.price === 'number' && `, done at ${formatNumber(row.price, 'money')} ${
            row.currency ?? ''}`} · <b>waiting {waitedText(row.since, now)}</b></dd>
        <dt><Term of={{ answer: 'WorkRow', name: 'waits_on' }}>waits</Term></dt>
        <dd>{row.kind === 'rejected' ? <Term of={{ answer: 'WorkRow', name: 'kind' }}>{row.what}</Term>
          : row.tier ? <><Term of={{ answer: 'WorkRow', name: 'tier' }}>tier</Term>{' '}
          <b>{row.tier}</b>: {row.waits_on}</> : 'on a second seat'}</dd>
        {row.size && amountsText(row.size) && (
          <>
            <dt><Term of={{ answer: 'WorkRow', name: 'size' }}>size</Term></dt>
            <dd><b>{amountsText(row.size)}</b></dd>
          </>
        )}
        {!!row.fell_past?.length && (
          <>
            <dt><Term of={{ answer: 'WorkRow', name: 'fell_past' }}>fell past</Term></dt>
            <dd>{row.fell_past.map((sentence) => <div key={sentence}>{sentence}</div>)}</dd>
          </>
        )}
        <dt><Term of={{ answer: 'PendingQuote', name: 'quote' }}>quoted</Term></dt>
        <dd>{quoted()}</dd>
        <dt><Term of={{ answer: 'WorkRow', name: 'agreement' }}>paper</Term></dt>
        <dd>{row.agreement ? paperLine(row.agreement, state.paper.data?.agreements ?? null) : ''}
        </dd>
      </dl>
      {showing && quote && <TicketCard pending={quote} />}
      <div className="statusrow">
        {row.kind === 'rejected' ? <span className="held">{hold}</span> : <span className="editcell">
          <Gated hold={hold} repeated={repeated}>
            <button className="ghost" disabled={filing}
                    onClick={() => decide(() => approveTicket(row.key))}>
              <Term of={{ act: 'approval' }}>approve</Term></button>
            <Gated hold={hold ? null : heldBack(state, 'rejection')}>
              <input type="text" className="reason" placeholder="reason"
                     title="why it is refused - the record keeps it on the row" value={reason}
                     onChange={(event) => setReason(event.target.value)} />
              <button className="ghost" disabled={filing || !reason.trim()}
                      onClick={() => decide(() => rejectTicket(row.key, reason.trim()),
                                            reason.trim())}>
                <Term of={{ act: 'rejection' }}>refuse</Term></button>
            </Gated>
          </Gated>
          {refused && <span className="refusal">{refused}</span>}
        </span>}
      </div>
    </div>
  );
}

/** One row and the fact that clears it, by the act its list declares: a payment `settled` with its
 * money, under the agreement the row carries; a fill - its trade's ticket line (`ticketWords`) and
 * its reference opening its page - `confirmed`, or `disputed` with the reason the client's
 * confirmation differs, and a disputed one `confirmed`; a call `settled` as a kind the row says it
 * settles as, its agreement the subject; a row whose act has no control here - a close to mark, a
 * trade to close out - read as it stands, a trade's opening its page. The amount and the value
 * date start at the row's own, the reference is the settlement system's to state, and the whole
 * key is offered to copy. A row this seat does not clear (`hold`, its `may` or its list's) is read
 * only beside why, its controls held and asking nothing - the sentence on their hover alone
 * where its list says it once (`repeated`). */
function Clearing({ act, hold, repeated, row, day, trade }: {
  act: Act; hold: string | null; repeated: boolean; row: WorkRow; day: string; trade?: BlotterRow;
}) {
  const { state, dispatch } = useApp();
  const { schema } = state;
  const [amount, setAmount] = useState(row.amount === null || row.amount === undefined
    ? '' : String(row.amount));
  const paying = act === 'status_transition';
  const [valueDate, setValueDate] = useState(paying ? row.since ?? day : day);
  const [reference, setReference] = useState('');
  const [kind, setKind] = useState(row.settles_as?.[0] ?? '');
  const [reason, setReason] = useState('');
  const [refused, setRefused] = useState<string | null>(null);
  const [filing, setFiling] = useState(false);
  const moves = paying || act === 'collateral';
  const control = moves || act === 'confirmed';

  async function file(status?: 'disputed') {
    setFiling(true);
    try {
      await postTransition(moves ? {
        subject: row.key, status: 'settled', amount: Number(ungrouped(amount.trim())),
        asset: row.currency,
        kind: paying ? row.kind : kind, reference, value_date: valueDate,
        ...(row.agreement ? { agreement: row.agreement } : {}),
      } : status ? { subject: row.key, status, reason: reason.trim() }
        : { subject: row.key, status: 'confirmed' });
      setRefused(null);
    } catch (error) {
      setRefused(failure(error).error);
    } finally {
      setFiling(false);
    }
  }

  return (
    <tr>
      <td>
        {row.held && <span className="chip error">
          <Term of={{ answer: 'WorkRow', name: 'held' }}>held</Term></span>}
        {row.kind === 'disputed' && <span className="chip error">
          <Term of={{ answer: 'WorkRow', name: 'reason' }}>disputed</Term></span>} {row.what}
        {typeof row.amount === 'number' && row.age !== undefined && (
          <div className="hint">{formatNumber(Math.abs(row.amount), 'money')} {row.currency ?? ''}{' '}
            <Term of={{ answer: 'WorkRow', name: 'amount' }}>outstanding</Term>,{' '}
            <Term of={{ answer: 'WorkRow', name: 'age' }}>{pastDue(row.age)}</Term></div>)}
        {row.reference !== undefined && (
          <div className="ticketline">
            <span>{trade ? ticketWords(trade, tradeName(trade, undefined, schema), marketOf(state),
                                       schema)
              : `the book file holds no trade at ${row.deal_path ?? 'any path'}`}</span>
            {row.reference && (
              <button className="tradelink ref" title="open the trade's page"
                      onClick={() => opened(dispatch, state.doc, row.deal_path)}>
                {row.reference} ›</button>)}
          </div>)}
        {row.held && (
          <div className="hint">
            <Term of={{ answer: 'WorkRow', name: 'held.since' }}>held since</Term>{' '}
            {row.held.since} <Term of={{ answer: 'WorkRow', name: 'held.by' }}>by</Term>{' '}
            {row.held.by}: {row.held.reason}</div>)}
        {row.unknown?.map((named) => <div key={named.what} className="hint">{named.what}</div>)}
      </td>
      <td className="mono" title={row.key}>{row.key.slice(0, 12)}{' '}
        <button className="ghost" title={`copy the whole key, ${row.key}`}
                onClick={() => navigator.clipboard?.writeText(row.key)}>copy</button></td>
      <td>{row.agreement ?? ''}</td>
      {moves && !hold ? (
        <>
          <td>
            <input type="text" inputMode="decimal" placeholder="amount" value={amount}
                   onChange={(event) => setAmount(event.target.value)} /> {row.currency ?? ''}
          </td>
          <td>
            <input type="date" value={valueDate}
                   onChange={(event) => setValueDate(event.target.value)} />
          </td>
          <td>
            <input placeholder="reference" value={reference}
                   onChange={(event) => setReference(event.target.value)} />
          </td>
          <td>
            {row.settles_as && (
              <select value={kind} onChange={(event) => setKind(event.target.value)}>
                {row.settles_as.map((held) => <option key={held}>{held}</option>)}
              </select>
            )}
          </td>
        </>
      ) : <td colSpan={4} />}
      <td>
        {!control && hold && !repeated && <span className="held">{hold}</span>}
        {control && <span className="editcell">
          <Gated hold={hold} repeated={repeated}>
            <button className="ghost" disabled={filing} onClick={() => file()}>
              <Term of={{ act }}>{moves ? 'settled' : 'confirmed'}</Term>
            </button>
            {row.kind === 'unconfirmed' && <>
              <input type="text" className="reason" placeholder="reason"
                     title="what the client's confirmation states otherwise - the record keeps it"
                     value={reason} onChange={(event) => setReason(event.target.value)} />
              <button className="ghost" disabled={filing || !reason.trim()}
                      onClick={() => file('disputed')}>
                <Term of={{ answer: 'WorkRow', name: 'reason' }}>dispute</Term></button></>}
          </Gated>
          {refused && <span className="refusal">{refused}</span>}
        </span>}
      </td>
    </tr>
  );
}

/** A table's heads, each one's words through the key of `answer` it heads. */
const heads = (answer: string, named: [string, string][]) => named.map(([name, words]) => (
  <th key={name}><Term of={{ answer, name }}>{words}</Term></th>));

/** What falls due in the week ahead, to every seat that reads the book: each payment and premium
 * the diary answers by then that the record does not read settled (`coming`) - its day, which way
 * the money moves and how much, the client, the trade opening its page, and a hold standing over
 * it. Read again at every read of what waits, which is every head move; the seat that settles
 * clears them in the list below. */
function Coming({ worklist }: { worklist: Worklist }) {
  const { state, dispatch } = useApp();
  const until = weekAhead(worklist.date);
  const read = useRead(() => getDiary(until), [worklist]);
  const rows = coming(read.data?.rows ?? []);
  return (
    <div className="nested">
      <div className="hint">
        <Term of={{ answer: 'DiaryView', name: 'rows' }}>due on or before</Term> {until}
        {read.data && !rows.length && ': nothing'}</div>
      {read.error && <div className="error-box">{read.error}</div>}
      {rows.length > 0 && (
        <div className="tablewrap">
          <table className="data">
            <thead><tr>{heads('DiaryRow', [['due_date', 'due'], ['direction', 'the bank'],
              ['amount', 'amount'], ['client', 'client'], ['reference', 'trade'],
              ['held', 'held']])}</tr></thead>
            <tbody>
              {rows.map((row, position) => {
                const owed = row.outstanding ?? row.amount;
                return (
                  <tr key={`${row.key ?? ''}/${row.agreement ?? ''}/${position}`}>
                    <td>{row.due_date}</td>
                    <td>{row.direction ?? ''}</td>
                    <td className="num">{owed === null
                      ? <Term of={{ answer: 'DiaryRow', name: 'determined' }}>not determined</Term>
                      : `${formatNumber(Math.abs(owed), 'money')} ${row.currency ?? ''}`}</td>
                    <td>{row.client ?? ''}</td>
                    <td>{row.deal_path ? (
                      <button className="tradelink ref" title="open the trade's page"
                              onClick={() => opened(dispatch, state.doc, row.deal_path)}>
                        {row.reference} ›</button>) : row.reference}</td>
                    <td>{row.held && `since ${row.held.since} by ${row.held.by}: ${
                      row.held.reason}`}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** Every agreement whose terms collateralise, as the collateral read answers it on the book's day's
 * marks, to every seat that reads the book: its exposure, what the terms require and how they reach
 * it from the exposure, what is held, the minimum transfer, the call, nil or not, in a word which
 * way it moves, and what stands short or over, each in the agreement's currency as the service
 * signs it, with why nothing moves where something stands and what nobody can know. A day with no
 * marks says so in the service's sentence. */
function Agreements({ worklist }: { worklist: Worklist }) {
  const read = useRead(() => getBookCollateral(), [worklist]);
  const amount = (value: number | null | undefined, currency: string | null) => (
    <td className="num">{value === null || value === undefined ? ''
      : `${formatNumber(value, 'money')} ${currency ?? ''}`}</td>);
  return (
    <div className="nested">
      {read.error && <div className="hint">{read.error}</div>}
      {!!read.data?.calls.length && (
        <div className="tablewrap">
          <table className="data">
            <thead><tr>{heads('CollateralCall', [['agreement', 'agreement'],
              ['exposure', 'exposure'], ['required', 'required'], ['balance', 'held'],
              ['minimum_transfer', 'minimum transfer'], ['moves', 'the bank'], ['call', 'call'],
              ['shortfall', 'short or over']])}</tr></thead>
            <tbody>
              {read.data.calls.map((call) => (
                <Fragment key={call.agreement}>
                  <tr>
                    <td>{call.agreement}</td>
                    {amount(call.exposure, call.currency)}
                    {amount(call.required, call.currency)}
                    {amount(call.balance, call.currency)}
                    {amount(call.minimum_transfer, call.currency)}
                    <td>{call.moves ?? ''}</td>
                    {amount(call.call, call.currency)}
                    {amount(call.shortfall, call.currency)}
                  </tr>
                  {[call.requires && <>
                    <Term of={{ answer: 'CollateralCall', name: 'requires' }}>required</Term>:{' '}
                    {call.requires}</>, call.uncalled,
                    call.unknown?.map((named) => named.what).join('; ')].filter(Boolean)
                    .map((said, line) => (
                      <tr key={line}><td colSpan={8} className="hint">{said}</td></tr>))}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** The day's settlement file, struck where the seat may (`settlement_export`): its rows - the
 * trade, the client, which way and how much - its totals, the rows a hold keeps out of it, and the
 * answer as it came, to save. A seat that may not is told who may, in the service's words
 * (`clearsNone`); a refusal is the service's sentence. */
function Strike({ day }: { day: string }) {
  const hold = clearsNone(useApp().state, 'settlement_export');
  const [struck, setStruck] = useState<{ text: string; file: SettlementFile } | null>(null);
  const [refused, setRefused] = useState<string | null>(null);
  const [striking, setStriking] = useState(false);

  async function strike() {
    setStriking(true);
    try {
      const text = await strikeSettlements(day);
      setStruck({ text, file: JSON.parse(text) as SettlementFile });
      setRefused(null);
    } catch (error) {
      setRefused(failure(error).error);
    } finally {
      setStriking(false);
    }
  }

  const file = struck?.file;
  const listed = [...(file?.rows ?? []), ...(file?.held ?? [])];
  return (
    <div className="nested">
      <div className="statusrow">
        <Gated hold={hold}>
          <button className="ghost" disabled={striking} onClick={strike}>
            <Term of={{ act: 'settlement_export' }}>strike the settlement file</Term> for {day}
          </button>
        </Gated>
        {struck && (
          <button className="ghost" onClick={() => saveBlob(`settlements ${day}.json`,
            new Blob([struck.text], { type: 'application/json' }))}>
            download it as it came</button>)}
        {file && (
          <span className="hint">{file.count}{' '}
            <Term of={{ answer: 'SettlementFile', name: 'count' }}>instructed</Term>,{' '}
            <Term of={{ answer: 'SettlementFile', name: 'totals' }}>totals</Term>{' '}
            {Object.entries(file.totals ?? {}).map(([currency, total]) =>
              `${formatNumber(total as number, 'money')} ${currency}`).join(', ') || 'none'}
          </span>)}
      </div>
      {refused && <div className="error-box">{refused}</div>}
      {listed.length > 0 && (
        <div className="tablewrap">
          <table className="data">
            <thead><tr>{heads('SettlementRow', [['due_date', 'due'], ['kind', 'kind'],
              ['direction', 'the bank'], ['amount', 'amount'], ['client', 'client'],
              ['reference', 'trade'], ['agreement', 'agreement'], ['held', 'held']])}</tr></thead>
            <tbody>
              {listed.map((row, position) => (
                <tr key={`${row.key ?? ''}/${row.agreement ?? ''}/${position}`}>
                  <td>{row.due_date}</td>
                  <td>{row.kind}</td>
                  <td>{row.direction ?? ''}</td>
                  <td className="num">
                    {formatNumber(Math.abs(row.amount ?? 0), 'money')} {row.currency ?? ''}</td>
                  <td>{row.client ?? ''}</td>
                  <td>{row.reference ?? ''}</td>
                  <td>{row.agreement ?? ''}</td>
                  <td>{row.held && `since ${row.held.since} by ${row.held.by}: ${
                    row.held.reason}`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** The book's day's close behind the check's own verdict: legal, and declaring it is one act asked
 * once more in words - the day, the market it lands on and what the check lists outstanding and
 * unsettled - before it files; not, and what it waits on is listed - days the record never carried
 * in the service's own sentence. A close waiting on its marks is marked here through the route the
 * chat's tool takes, by the act that runs it (`standing`). A seat that may not do either is told
 * which seat does (`clearsNone`); the close and the marks refuse in their own words. Each row the
 * close waits on says, as the worklist's row for it does, who files what it waits on where it is
 * not this seat (`openItems`). */
function CloseCheck({ check, worklist }: { check: CloseVerdict; worklist: Worklist }) {
  const { state } = useApp();
  const hold = clearsNone(state, 'official_close_declared');
  const marking = useQueued(postMarks, 'marks', () => undefined);
  const marks = closeMarks(check);
  const [refused, setRefused] = useState<string | null>(null);
  const [closing, setClosing] = useState(false);
  const [asking, setAsking] = useState(false);

  async function close() {
    setAsking(false);
    setClosing(true);
    try {
      await postClose(check.date);
      setRefused(null);
    } catch (error) {
      setRefused(failure(error).error);
    } finally {
      setClosing(false);
    }
  }

  return (
    <section className="card">
      <h3><Term of={{ answer: 'CloseVerdict', name: 'date' }}>The close of</Term> {check.date}</h3>
      <div className="close-progress">
        <span className={`chip ${check.owes ? 'error' : 'done'}`}>
          {check.owes ? '✗ Marks owed' : '✓ Marks'}
        </span>
        <span className={`chip ${check.outstanding.length ? 'error' : 'done'}`}>
          {check.outstanding.length ? `✗ ${check.outstanding.length} outstanding` : '✓ 0 outstanding'}
        </span>
        <span className={`chip ${check.unsettled.length ? 'running' : 'done'}`}>
          {check.unsettled.length} unsettled
        </span>
      </div>
      <div className="statusrow">
        <span className={`chip ${check.legal ? 'done' : 'error'}`}>
          {check.legal ? <Term of={{ answer: 'CloseVerdict', name: 'legal' }}>legal</Term>
            : check.uncarried ? <Term of={{ answer: 'CloseVerdict', name: 'uncarried' }}>
              days never carried</Term> : <>
              <Term of={{ answer: 'CloseVerdict', name: 'outstanding' }}>waits on</Term>{' '}
              {check.outstanding.length}</>}
        </span>
        <span className="hint">{check.due}{' '}
          <Term of={{ answer: 'CloseVerdict', name: 'due' }}>due by the day</Term>,{' '}
          {check.unsettled.length}{' '}
          <Term of={{ answer: 'CloseVerdict', name: 'unsettled' }}>unsettled</Term></span>
        {marks && <>
          <Declared said={{ lsn: marks.lsn }} inline />
          <span className={`chip ${check.owes ? '' : 'done'}`}>
            <Term of={{ answer: 'CloseVerdict', name: marks.name }}>{marks.said}</Term></span></>}
        <Gated hold={hold}>
          <button className="ghost" disabled={!check.legal || closing || asking}
                  onClick={() => setAsking(true)}>
            <Term of={{ act: 'official_close_declared' }}>
              {marks ? 'declare it again' : 'declare the close'}</Term>
          </button>
        </Gated>
        {check.owes && (
          <Gated hold={clearsNone(state, 'standing')}>
            <button className="ghost" disabled={marking.run !== null}
                    onClick={() => void marking.start(null)}>
              <Term of={{ act: 'standing' }}>mark the book</Term></button>
          </Gated>)}
        {marking.run && <span className="hint">marking the book: {marking.run.status}</span>}
      </div>
      {asking && (
        <div className="banner">
          Declare the official close of <b>{check.date}</b> on{' '}
          <Term of={{ answer: 'CloseVerdict', name: 'market' }}><b>{check.market}</b></Term>:{' '}
          {check.outstanding.length ? `${check.outstanding.length} rows outstanding`
            : 'nothing outstanding'}, {check.unsettled.length}{' '}
          <Term of={{ answer: 'CloseVerdict', name: 'unsettled' }}>unsettled</Term>, which the
          close carries until the money moves.
          <button className="ghost" onClick={close}>declare it</button>
          <button className="ghost" onClick={() => setAsking(false)}>not now</button>
        </div>)}
      {refused && <div className="error-box">{refused}</div>}
      {marking.error && <div className="error-box">{marking.error}</div>}
      {check.uncarried && <div className="error-box">{check.uncarried}</div>}
      {check.outstanding.length > 0 && (
        <div className="tablewrap">
          <table className="data">
            <tbody>
              {openItems(check, worklist).map(({ row, item }, position) => (
                <tr key={position}>
                  <td><Term of={{ answer: 'DiaryRow', name: 'kind' }}>{row.kind}</Term></td>
                  <td>{row.leg}</td>
                  <td>{row.due_date
                    ?? <Term of={{ answer: 'DiaryRow', name: 'due_date' }}>every day</Term>}</td>
                  <td className="mono" title={row.instrument ?? ''}>
                    {row.instrument?.slice(0, 12) ?? ''}
                  </td>
                  <td>{row.reason ?? ''}</td>
                  <td className="hint">{item?.may ?? ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
