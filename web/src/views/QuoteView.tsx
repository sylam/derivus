import { useEffect, useState, type ReactNode } from 'react';
import { acceptQuote, failure, getQuoteSheet, quoteStructure, saveBlob } from '../api';
import { Gated, Money, Term, TicketSize, Waiting } from '../components/Desk';
import { EmptyState } from '../components/EmptyState';
import { DescriptorPanel } from '../components/FieldView';
import { Navigator } from '../components/Navigator';
import { offBook, stampText } from '../desk';
import { NO_PAPER, nodeAt } from '../positions';
import {
  bookingNodes, clients, clientText, directions, type Draft, draftOf, firmText, ticketFields, keep,
  type Kept, landedAt, pathWords, requestOf, salesName, salesNames, solving, STANDS, standingIn,
  bankText, upFrontText, type Verdict, verdictOf,
} from '../quote';
import {
  acceptHeld, actingSeat, openTrade, runHeld, useApp, useQueued, useQuoteList, useQuotes,
  useStanding, type TermOf,
} from '../state';
import type { PendingQuote, Quote, QuoteGiven, QuoteRead, StructureType } from '../types';
import { TicketCard, ofPending, ofQuote } from '../components/TicketCard';

/** The page listing the desk's quotes, and the one a new ticket is written on. */
const LIST = 'list';
const NEW = 'new';

/** Where this browser keeps the re-quotes it made, each with the quote it re-quotes, which the
 * service does not link - a convenience, so a storage that refuses costs the links alone. */
const KEPT = 'derivus.quotes';

function useKept() {
  const [list, setList] = useState<Kept[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(KEPT) ?? '[]');
    } catch {
      return [];
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(KEPT, JSON.stringify(list));
    } catch { /* kept for the session alone */ }
  }, [list]);
  return [list, setList] as const;
}

/** A quote id as a desk reads one on a screen: its first eight characters, whole on hover. */
const short = (id: string) => `${id.slice(0, 8)}…`;

/** The sales desk's ticket: a structure quoted off what `/schema` declares for it, the answer read
 * as one card a person reads to a client, and the acceptance that books it - beside every quote
 * the desk has given, newest first, a quote the chat gave opening by its id as the same card.
 * Every level reads on the market's axis by the blotter's rule. A quote is an act: changing one
 * quotes again, and the old one stands beside the new. */
export function QuoteView() {
  const { state, dispatch } = useApp();
  const { doc, schema } = state;
  const [links, setLinks] = useKept();
  // a quote made or typed here, until the desk's list holds it
  const [opened, setOpened] = useState<string[]>([]);
  const [again, setAgain] = useState(0);
  const listed = useQuoteList(again);
  const rows = listed.data?.quotes ?? [];
  const stands = useStanding(rows, listed.data?.as_of);

  if (!doc || !schema) return null;
  const structures = schema.Structure?.types ?? {};
  if (state.source?.kind !== 'book') {
    return <EmptyState {...offBook('what the desk has quoted, and the ticket a new quote is priced on')} />;
  }
  if (!Object.keys(structures).length) {
    return <EmptyState title="A quote prices against the desk's own book."
                       hint="This service publishes no structures to quote." />;
  }

  const open = (id: string, from?: string) => {
    if (from) setLinks((standing) => keep(standing, id, from));
    setOpened((standing) => [id, ...standing]);
    setAgain((count) => count + 1);
    dispatch({ type: 'PICK', screen: 'quote', id });
  };
  const ticket = (id: string) => (
    <Ticket id={id} rows={rows} from={links.find((entry) => entry.id === id)?.from}
            requotes={links.filter((entry) => entry.from === id).map((entry) => entry.id)}
            onMade={open} />
  );

  return (
    <Navigator
      screen="quote" side={<OpenById onOpen={(id) => open(id)} />}
      pages={[
        { id: LIST, label: "the desk's quotes",
          content: <QuoteList listed={listed} stands={stands} /> },
        { id: NEW, label: 'new quote', accent: true,
          content: <QuoteForm onQuoted={(id) => open(id)} /> },
        ...opened.filter((id) => !rows.some((row) => row.quote_id === id))
          .map((id) => ({ id, label: short(id), hint: 'opened by id', content: ticket(id) })),
        ...rows.map((row) => ({
          id: row.quote_id, label: row.unreadable ? short(row.quote_id)
            : `${salesName(schema, row.structure)} · ${row.netting_set ?? 'root'}`,
          hint: row.unreadable ? 'cannot be read' : stands(row), content: ticket(row.quote_id),
        })),
      ]}
    />
  );
}

const CHIP: Record<string, string> = {
  booked: 'done', firm: 'running', lapsed: 'error', refused: 'error',
};

/** A key of the declared `QuoteGiven`, which a row of the desk's quotes is. */
const ofGiven = (name: string): TermOf => ({ answer: 'QuoteGiven', name });

/** Where a quote stands, `word` as its read says it now: a word, the time its window closes or
 * closed, and the trade a booked one booked - where the file holds it now, opening its page. */
function Stands({ row, word }: { row: QuoteGiven; word: QuoteGiven['stands'] }) {
  const { state, dispatch } = useApp();
  const until = row.firm_until;
  const children = state.doc?.Calc.Deals?.Deals?.Children ?? [];
  const at = row.booked ? landedAt(children, row.booked, row.reference) : undefined;
  const named = row.booked && (row.reference ?? (at === undefined
    ? row.booked.deal_path : nodeAt(children, at)?.Instrument['.Deal'].Reference));
  return (
    <>
      <span className={`chip ${CHIP[word] ?? ''}`}>
        <Term of={ofGiven('stands')}>{STANDS[word]}</Term></span>
      {until && (
        <span className="hint">{' '}
          <Term of={ofGiven('firm_until')}>{word === 'firm' ? 'until' : 'since'}</Term>{' '}
          {stampText(until)}</span>
      )}
      {row.booked && (at === undefined ? (
        <span className="hint"> {String(named)}, which the book file holds no more</span>
      ) : (
        <button className="tradelink" title="open the trade's page"
                onClick={(event) => {
                  event.stopPropagation();
                  openTrade(dispatch, at);
                }}>
          {' '}{String(named ?? at)} ›
        </button>
      ))}
    </>
  );
}

/** The desk's quotes, newest first: when and by whom, what it is and for whom, what the client pays
 * in its currency and the term the desk's charge is carried on, and where it stands - a row opening
 * its ticket - filtered by where each stands, its declared states the open first (`standingIn`). */
function QuoteList({ listed, stands }: {
  listed: { data: (QuoteRead & { quotes: QuoteGiven[] }) | null; error: string | null };
  stands: (row: QuoteGiven) => QuoteGiven['stands'];
}) {
  const { state, dispatch } = useApp();
  const paper = state.paper.data ?? NO_PAPER;
  const [shown, setShown] = useState<string | null>(null);
  const { counts, rows } = standingIn(
    listed.data?.quotes ?? [], (row) => (row.unreadable ? null : stands(row)),
    state.schema?.Answer?.types.QuoteGiven?.stands?.values ?? [], shown);
  const pick = (at: string | null, label: ReactNode, count: number) => (
    <button key={at ?? ''} className={`ghost${shown === at ? ' on' : ''}`}
            onClick={() => setShown(at)}>{label} · {count}</button>);
  return (
    <section className="card">
      <h3><Term of={{ answer: 'QuotesView', name: 'quotes' }}>The desk's quotes</Term></h3>
      <div className="nested">
        {listed.error && <div className="error-box">{listed.error}</div>}
        {!listed.data && !listed.error && <div className="hint">reading the desk's quotes…</div>}
        {listed.data && !listed.data.quotes.length && (
          <div className="hint">This desk has given no quote yet.</div>
        )}
        {!!listed.data?.quotes.length && (
          <div className="blotterbar">
            {pick(null, 'every quote', listed.data.quotes.length)}
            {counts.filter(([at, count]) => count || at === shown).map(([at, count]) => pick(
              at, <Term of={ofGiven('stands')}>{STANDS[at as QuoteGiven['stands']]}</Term>, count))}
          </div>
        )}
        {rows.length > 0 && (
          <div className="tablewrap">
            <table className="data desk quotes">
              <thead>
                <tr>
                  <th><Term of={ofGiven('quoted_at')}>Quoted</Term></th>
                  <th><Term of={ofGiven('quoted_by')}>By</Term></th>
                  <th><Term of={ofGiven('structure')}>What</Term></th>
                  <th><Term of={ofGiven('netting_set')}>For</Term></th>
                  <th className="n"><Term of={ofGiven('premium')}>Client pays</Term></th>
                  <th><Term of={ofGiven('charged_on')}>Charge on</Term></th>
                  <th><Term of={ofGiven('stands')}>Where it stands</Term></th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => row.unreadable ? (
                  <tr key={row.quote_id} title={`quote ${row.quote_id}`}>
                    <td colSpan={7} className="refusal">{row.unreadable}</td>
                  </tr>
                ) : (
                  <tr key={row.quote_id} className="pick" title={`quote ${row.quote_id}`}
                      onClick={() => dispatch({ type: 'PICK', screen: 'quote', id: row.quote_id })}>
                    <td>{stampText(row.quoted_at)}</td>
                    <td>{row.quoted_by ?? <span className="hint">no seat named</span>}</td>
                    <td title={row.structure}>{salesName(state.schema, row.structure)}
                      {row.variation && ` · ${row.variation}`}</td>
                    <td>{clientText(row.netting_set, paper.entities, paper.agreements)}</td>
                    <td className="n">
                      <Money value={row.premium.amount} currency={row.premium.currency} /></td>
                    <td>{pathWords(row.charged_on)}</td>
                    <td><Stands row={row} word={stands(row)} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {listed.data && (
          <div className="hint">{firmText(listed.data, state.record.spine !== null)}</div>
        )}
      </div>
    </section>
  );
}

/** A quote given elsewhere - the chat, another browser - opened by the id it was filed under. */
function OpenById({ onOpen }: { onOpen: (id: string) => void }) {
  const [text, setText] = useState('');
  const open = () => { if (text.trim()) onOpen(text.trim()); setText(''); };
  return (
    <div className="quoteopen">
      <input type="text" value={text} placeholder="open a quote by its id"
             onChange={(event) => setText(event.target.value)}
             onKeyDown={(event) => { if (event.key === 'Enter') open(); }} />
      <button className="ghost" onClick={open} disabled={!text.trim()}>open</button>
    </div>
  );
}

/** A quote asked of the service under the acting seat (`useQueued`), answering the id of the
 * quote it filed. */
const useQuoting = (onQuoted: (id: string) => void) => useQueued(
  quoteStructure, 'Quote', (quote: Quote | undefined) => onQuoted(String(quote?.quote_id)));

const EMPTY: Draft = {
  structure: '', variation: null, values: {}, nettingSet: '', margin: { amount: '', currency: '' },
  portfolio: '',
};

/** A ticket written off what `/schema` declares for the structure picked: its forms as the
 * currency the client buys, its parameters in market terms - a blank the recipe solves offered as
 * one, and said - the client's netting set and the margin. `from` is the quote it changes. */
function QuoteForm({ draft: initial = EMPTY, from, onQuoted }: {
  draft?: Draft; from?: string; onQuoted: (id: string) => void;
}) {
  const { state } = useApp();
  const types = state.schema?.Structure?.types ?? {};
  const paper = state.paper.data ?? NO_PAPER;
  const [draft, setDraft] = useState<Draft>(initial);
  const quoting = useQuoting(onQuoted);
  const declared: StructureType | undefined = types[draft.structure];
  const edit = (change: Partial<Draft>) => setDraft((standing) => ({ ...standing, ...change }));
  const sets = clients(state.doc, paper.agreements);
  const book = String(state.doc?.Calc.Deals.Reference ?? '');
  const places = bookingNodes(paper.nodes, book);

  return (
    <section className="card quoteform">
      <h3>{from ? `Change quote ${short(from)} and quote again` : 'A new quote'}</h3>
      <div className="nested">
        <div className="statusrow">
          <span className="hint"><Term of={ofQuote('structure')}>structure</Term></span>
          <select value={draft.structure}
                  onChange={(event) => edit({ structure: event.target.value, variation: null })}>
            <option value="">pick what the client asked for</option>
            {Object.entries(types).map(([name, entry]) => {
              const [said, ...also] = salesNames(entry);
              return (
                <option key={name} value={name}>
                  {said}{also.length ? ` (${also.join(', ')})` : ''}
                </option>
              );
            })}
          </select>
        </div>
        {declared && (
          <>
            {declared.variations && (
              <div className="statusrow">
                <span className="hint"><Term of={ofQuote('client')}>the client buys</Term></span>
                {directions(declared, draft.values.pair).map(({ word, buys }) => (
                  <button key={word} className={`ghost${draft.variation === word ? ' on' : ''}`}
                          onClick={() => edit({ variation: word })}>
                    {buys} <span className="hint">· {word}</span>
                  </button>
                ))}
              </div>
            )}
            <DescriptorPanel
              title="Parameters, in market terms" tables
              fields={ticketFields(declared, draft.variation)} values={draft.values}
              of={{ store: 'Structure', type: draft.structure }}
              onAmend={async (key, wire) => {
                edit({ values: { ...draft.values, [key]: wire } });
                return null;
              }} />
            {solving(declared).map((said) => <div key={said} className="note">{said}</div>)}
            <div className="statusrow">
              <span className="hint"><Term of={ofQuote('netting_set')}>client</Term></span>
              <select value={draft.nettingSet}
                      onChange={(event) => edit({ nettingSet: event.target.value })}>
                <option value="">no netting set - books at the root</option>
                {sets.map((set) => (
                  <option key={set} value={set}>
                    {clientText(set, paper.entities, paper.agreements)}
                  </option>
                ))}
              </select>
              <span className="hint"><Term of={ofQuote('margin')}>sales margin</Term></span>
              <input className="amount" type="text" inputMode="decimal" placeholder="amount"
                     value={draft.margin.amount}
                     onChange={(event) => edit({ margin: { ...draft.margin,
                                                           amount: event.target.value } })} />
              <input className="ccy" type="text" placeholder="currency"
                     value={draft.margin.currency}
                     onChange={(event) => edit({ margin: { ...draft.margin,
                                                           currency: event.target.value } })} />
              {places.length > 0 && (
                <>
                  <span className="hint"><Term of={ofPending('portfolio')}>books at</Term></span>
                  <select value={draft.portfolio || book}
                          onChange={(event) => edit({ portfolio: event.target.value })}>
                    {places.map((node) => <option key={node} value={node}>{node}</option>)}
                  </select>
                </>
              )}
            </div>
          </>
        )}
        <div className="statusrow">
          <Gated hold={runHeld(state)}>
            <button className="primary" disabled={!declared || !!quoting.run}
                    onClick={() => declared && quoting.start(requestOf(draft, declared))}>
              {quoting.run ? 'pricing…'
                : <Term of={{ act: 'run' }}>{from ? 'quote again' : 'quote'}</Term>}
            </button>
          </Gated>
          <Waiting {...quoting} />
        </div>
      </div>
    </section>
  );
}

/** One quote as the card a salesperson reads to the client, and what can be done with it here:
 * the sheet, the acceptance, a re-quote. */
function Ticket({ id, rows, from, requotes, onMade }: {
  id: string; rows: QuoteGiven[]; from?: string; requotes: string[];
  onMade: (id: string, from?: string) => void;
}) {
  const { state, dispatch } = useApp();
  const [changing, setChanging] = useState(false);
  const [copied, setCopied] = useState(false);
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const quoting = useQuoting((made) => onMade(made, id));
  const read = useQuotes([id], rows);
  const pending = read.data?.[id];
  const pick = (other: string) => dispatch({ type: 'PICK', screen: 'quote', id: other });

  if (read.error) return <div className="error-box">{read.error}</div>;
  if (pending === undefined) return <div className="placeholder">reading quote {short(id)}…</div>;

  const { quote } = pending;
  const declared = state.schema?.Structure?.types[quote.structure];
  const again = declared && draftOf(quote, declared, pending.portfolio);
  const copyId = () => {
    navigator.clipboard?.writeText(id).catch(() => undefined);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };
  return (
    <>
      <div className="pager">
        <span className="mono" title={id}>quote {short(id)}</span>
        <button type="button" className="ghost" onClick={copyId} title={`Copy full quote ID: ${id}`}>
          {copied ? 'Copied' : 'Copy ID'}
        </button>
        {from && (
          <span>
            re-quotes <button className="ghost" onClick={() => pick(from)}>{short(from)}</button>,
            which stands as it was
          </span>
        )}
        {requotes.map((other) => (
          <span key={other}>quoted again as{' '}
            <button className="ghost" onClick={() => pick(other)}>{short(other)}</button></span>
        ))}
      </div>
      <TicketCard pending={pending} />
      <Acceptance id={id} pending={pending} verdict={verdict} quoting={quoting}
                  onVerdict={setVerdict}
                  onRequote={() => again && declared
                    && quoting.start(requestOf(again, declared))} />
      <div className="statusrow">
        <Sheet id={id} quote={quote} />
        {again && (
          <button className="ghost" onClick={() => setChanging(!changing)}>
            {changing ? 'leave it as quoted' : 'change and quote again'}
          </button>
        )}
      </div>
      {changing && again && (
        <QuoteForm draft={again} from={id} onQuoted={(made) => onMade(made, id)} />
      )}
    </>
  );
}

/** The spreadsheet a client is sent, saved by this browser - or, where the quote wrote none, the
 * reason it gave. */
function Sheet({ id, quote }: { id: string; quote: Quote }) {
  const [said, setSaid] = useState<string | null>(null);
  if (quote.files && !quote.files.sheet) {
    return (
      <span className="hint">
        <Term of={ofQuote('files')}>no quote sheet</Term>: {quote.files.sheet_note}</span>
    );
  }
  async function save() {
    setSaid(null);
    try {
      saveBlob(`quote ${id.slice(0, 8)}.xlsx`, await getQuoteSheet(id));
    } catch (error) {
      setSaid(failure(error).error);
    }
  }
  return (
    <>
      <button className="ghost" onClick={save}>download the quote sheet</button>
      {said && <span className="refusal">{said}</span>}
    </>
  );
}

/** The acceptance, asked for twice - the confirm naming the client, the structure, the premium up
 * front and what the trade is worth to the bank at the quote, each saying whose -
 * and what it answered: where the trade landed with its row in the blotter, or the service's own
 * words and the one thing to do next. A quote booked reads as booked, and books no more. */
function Acceptance({ id, pending, verdict, quoting, onVerdict, onRequote }: {
  id: string; pending: PendingQuote; verdict: Verdict | null;
  quoting: ReturnType<typeof useQuoting>; onVerdict: (said: Verdict) => void;
  onRequote: () => void;
}) {
  const { state, dispatch } = useApp();
  const [asking, setAsking] = useState(false);
  const [booking, setBooking] = useState(false);
  const paper = state.paper.data ?? NO_PAPER;
  const recording = state.record.spine !== null;
  const seat = actingSeat(state);
  const hold = acceptHeld(state, pending.portfolio);
  const { quote } = pending;
  const booked = pending.booked ?? verdict?.booked;

  async function accept() {
    setAsking(false);
    setBooking(true);
    try {
      onVerdict(verdictOf(await acceptQuote(id)));
    } catch (error) {
      onVerdict({ words: [failure(error).error], requote: true });
    } finally {
      setBooking(false);
    }
  }
  const blotter = (path: string) => {
    dispatch({ type: 'SELECT_DEAL', path });
    dispatch({ type: 'TAB', tab: 'blotter' });
  };

  return (
    <section className={`card acceptance${booked ? ' booked' : ''}`}>
      <div className="nested">
        {booked ? (
          <div className="statusrow">
            <span className="chip done"><Term of={ofPending('booked')}>booked</Term></span>
            <span><Term of={ofPending('booked.deal_path')}>at</Term>{' '}
              <span className="mono">{booked.deal_path}</span>
              {booked.lsn !== null ? <>, <Term of={ofPending('booked.lsn')}>record position</Term>
                {' '}{booked.lsn}</> : ', in the book file'}
            </span>
            <button className="ghost" onClick={() => blotter(booked.deal_path)}>
              open its row in the blotter
            </button>
            <button className="ghost" onClick={() => openTrade(dispatch, booked.deal_path)}>
              open the trade page ›
            </button>
          </div>
        ) : pending.accepted ? (
          <div className="statusrow">
            <span className="chip error">
              <Term of={ofPending('stands')}>accepted, not booked</Term></span>
            <span>The client's price stands on the record{' '}
              <Term of={ofPending('accepted.lsn')}>at position</Term> {pending.accepted.lsn}, and
              quoting again does not change that.</span>
          </div>
        ) : <Gated hold={hold}>{asking ? (
          <div className="banner">
            Book the {salesName(state.schema, quote.structure)} for{' '}
            <b>{clientText(quote.netting_set, paper.entities, paper.agreements)}</b>?{' '}
            <Term of={ofQuote('premium.amount')}>Up front</Term>, <b>{upFrontText(quote.premium)}</b>;
            {' '}<Term of={ofQuote('edge')}>worth to the bank at the quote</Term>,{' '}
            <b>{bankText(quote)}</b>.{' '}
            <button className="primary" onClick={accept}>
              <Term of={{ act: 'fill' }}>book it</Term></button>{' '}
            <button className="ghost" onClick={() => setAsking(false)}>not yet</button>
          </div>
        ) : (
          <div className="statusrow">
            <button className="primary" disabled={booking} onClick={() => setAsking(true)}>
              {booking ? 'booking…' : <Term of={{ act: 'quote_filed' }}>accept</Term>}
            </button>
            <span className="hint">
              {recording ? `This desk keeps a record: the acceptance files the quote and its fill${
                seat ? ` under ${seat}` : ', under the seat at the top right'}.`
                : 'This desk keeps no record: the acceptance writes the trade into the book file.'}
            </span>
          </div>
        )}</Gated>}
        {verdict?.words.filter(Boolean).map((words) => (
          <div key={words} className={verdict.booked ? 'note' : 'error-box'}>{words}</div>
        ))}
        {verdict?.size && (
          <div className="hint">
            <TicketSize size={verdict.size} of={{ answer: 'Booking', name: 'tier.size' }} /></div>
        )}
        {verdict && !verdict.booked && verdict.requote && (
          <div className="statusrow">
            <Gated hold={runHeld(state)}>
              <button className="primary" disabled={!!quoting.run} onClick={onRequote}>
                <Term of={{ act: 'run' }}>re-quote from the same parameters</Term>
              </button>
            </Gated>
            <Waiting {...quoting} />
          </div>
        )}
      </div>
    </section>
  );
}
