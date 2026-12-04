import { useEffect, useRef, useState } from 'react';
import { type About } from '../api';
import {
  MARKED, baseDateOf, quoted, rowsByPath, sizeOf, toRows, type BlotterRow,
} from '../blotter';
import {
  CLIENT, RUNS, agreementsOf, fundedAt, groupLimit, heldUnder, noEntity, readiness, ready,
  termsReading, touching,
  type Held, type Line, type Term as TermRead,
} from '../client';
import { EmptyState } from '../components/EmptyState';
import { Navigator } from '../components/Navigator';
import {
  SURVIVAL, creditCounterparties, entityText, offBook, plural, stampText,
} from '../desk';
import {
  positionName, statusText, type Agreement, type Entity, type Position,
} from '../positions';
import {
  bookRisk, clearsNone, heldBack, heldSpreads, marketOf, opened, readAs, riskNow, standing,
  unread, useApp, useRecordRows, type Act,
} from '../state';
import { formatNumber } from '../tokens';
import { markOf, markShown, markText, noMark } from '../trade';
import type { ActivityRow, Market, Schema, SettlementState } from '../types';
import { AgreementForm } from '../components/AgreementForm';
import { CreditCard, HeldCurve } from '../components/CreditCard';
import { Amount, Back, Gated, Term, TradeCells } from '../components/Desk';
import { RecordRow } from '../components/Record';
import { CreditTable, useCredit } from './XvaView';

/** What the page reads beside the store: on a desk that keeps one the record's paper, and the
 * consolidated risk for the marks. */
type Reads = {
  entities: Entity[] | null; agreements: Agreement[] | null; positions: Position[] | null;
  unstated: SettlementState | null; risk: ReturnType<typeof bookRisk>;
};

/** One page per client: whether it is ready to trade, its agreements in a credit officer's words,
 * its credit curve as stated, what the desk has on with it, its XVA and what happened to it. On a
 * desk that records, a client is a declared legal entity; on one that does not, a counterparty its
 * netting sets name. Everything here is a read; the two forms it opens are Paper's and the Curves
 * tab's own, each refusing in the service's words. */
export function ClientView() {
  const { state } = useApp();
  const { doc, schema, source } = state;
  const recording = state.record.spine !== null;
  const live = source?.kind === 'book';
  const { paper, xva } = state;
  const risk = bookRisk(state);

  if (!live) {
    return <EmptyState {...offBook('a page for each counterparty the book trades with')} />;
  }
  if (!schema || !doc) return null;
  // a desk keeping no record reads whether a set is collateralised off its XVA row
  const unanswered = recording ? unread(paper)
    : !xva.data && (xva.error ?? 'Reading the projection…');
  if (unanswered) {
    return <EmptyState title={unanswered} hint={recording
      ? 'The legal entities declared, their agreements and the positions under them.'
      : 'The netting sets each counterparty is named by, and the last run of each.'} />;
  }
  const held = recording ? paper.data : null;
  const reads: Reads = {
    entities: held?.entities ?? null, agreements: held?.agreements ?? null,
    unstated: held?.unstated ?? null, positions: held?.positions ?? null, risk,
  };
  const market = marketOf(state);
  const rows = rowsByPath(toRows(doc.Calc.Deals.Deals.Children, schema.Instrument.containers,
                                 baseDateOf(doc, market)));
  // every legal entity declared, every counterparty a netting set names, and the one opened
  const ids = new Set([...creditCounterparties(reads.entities, doc, {}),
                       ...creditCounterparties(null, doc, {}), state.selection.picks[CLIENT] ?? '']);
  const pages = [...ids].filter(Boolean).sort().map((id) => {
    const own = agreementsOf(id, reads.agreements, rows, xva.data?.sets ?? []);
    const limits = xva.data?.limits ?? null;
    const lines = readiness(id, reads.entities, own, doc, state.record.reconcile,
                            market?.['Price Factors'], recording ? paper.data?.lacksRefused ?? null
                              : xva.data?.lacks_refused ?? null, limits);
    return { id, lines, own, group: !!groupLimit(id, own, limits) };
  }).sort((a, b) => Number(ready(a.lines)) - Number(ready(b.lines)));

  return (
    <Navigator screen={CLIENT} empty={recording
      ? noEntity(schema.Act?.entity_declared?.label, clearsNone(state, 'entity_declared'))
      : 'No netting set in the book names a counterparty.'}
               pages={pages.map(({ id, lines, own, group }) => ({
                 id, folder: group ? 'holds a group limit'
                   : ready(lines) ? 'ready to trade' : 'not ready to trade',
                 label: entityText(reads.entities, id),
                 content: <ClientPage id={id} lines={lines} own={own} reads={reads} rows={rows}
                                      market={market} schema={schema} group={group} />,
               }))} />
  );
}

/** What a fix opens - Paper for an entity, Paper's agreement form, the Curves tab's credit form -
 * and the act that form files. */
const FIXES: Record<NonNullable<Line['fix']>, [string, Act]> = {
  entity: ['declare it on Paper', 'entity_declared'],
  agreement: ['declare an agreement', 'agreement_declared'],
  curve: ['state the curve', 'survival_curve'],
};

function ClientPage({ id, lines, own, reads, rows, market, schema, group }: {
  id: string; lines: Line[]; own: Agreement[]; reads: Reads; rows: Map<string, BlotterRow>;
  market: Market | null; schema: Schema; group: boolean;
}) {
  const { state, dispatch } = useApp();
  const [form, setForm] = useState<{ agreement?: Partial<Agreement>; curve?: boolean } | null>(null);
  const curveCard = useRef<HTMLDivElement>(null);
  useEffect(() => { if (form?.curve) curveCard.current?.scrollIntoView({ block: 'start' }); }, [form]);
  // a form opened holds the page on this client, whichever folder its filing moves it to
  useEffect(() => { if (form) dispatch({ type: 'PICK', screen: CLIENT, id }); }, [form]);
  const { entities } = reads;
  // its history asked for by its entity and by each of its agreements, where the desk records
  const asked: About[] = [{ entity: id }, ...own.map((row) => ({ agreement: row.agreement }))];
  const read = useRecordRows(entities ? asked : null, state.record.spine?.head_lsn ?? null);
  const history = { ...read, data: read.data && touching(read.data) };
  const entity = entities?.find((row) => row.entity === id);
  const below = (entities ?? []).filter((row) => row.parent === id);
  const name = entityText(entities, id);
  const todo = lines.filter((line) => line.tone === 'todo').length;
  const onPaper = () => opened(dispatch, state.doc, null, id);
  const fix = (line: Line) => (line.fix === 'entity' ? onPaper()
    : setForm(line.fix === 'curve' ? { curve: true } : { agreement: { entity: id } }));
  // a fix is held as the form it opens is held
  const holds = {
    entity: clearsNone(state, 'entity_declared'),
    agreement: clearsNone(state, 'agreement_declared'),
    curve: heldBack(state, 'survival_curve'),
  };

  return (
    <div className="clientpage">
      <div className="clienthead">
        <Back />
        <h2>{entity?.name ?? id}</h2>
        {entity && <span className="mono">{id}</span>}
        {entity?.parent && <span className="hint">
          <Term of={{ answer: 'Entity', name: 'parent' }}>under</Term>{' '}
          {entityText(entities!, entity.parent)}</span>}
        {below.length > 0 && (
          <span className="hint"><Term of={{ answer: 'Entity', name: 'parent' }}>over</Term>{' '}
            {below.map((row) => entityText(entities!, row.entity)).join(', ')}</span>
        )}
        {entity && <button className="ghost" onClick={onPaper}>open on Paper</button>}
      </div>

      <section className="card">
        <h3>Is it ready to trade</h3>
        <div className={`verdict ${todo ? 'not' : 'ready'}`}>
          {todo ? `Not ready to trade: ${plural(todo, 'thing')} to put right.`
            : group ? 'Holds a credit limit for the entities under it: nothing to put right.'
              : 'Ready to trade.'}
        </div>
        <ul className="facts">
          {lines.map((line, at) => (
            <li key={at} data-tone={line.tone}>
              {line.text}
              {line.fix && (
                <Gated hold={holds[line.fix]}>
                  <button className="ghost" onClick={() => fix(line)}>
                    <Term of={{ act: FIXES[line.fix][1] }}>{FIXES[line.fix][0]}</Term></button>
                </Gated>
              )}
            </li>
          ))}
        </ul>
      </section>

      <section className="card">
        <h3>{entities
          ? <Term of={{ answer: 'AgreementsView', name: 'agreements' }}>Agreements</Term>
          : <><Term of={{ answer: 'XvaRow', name: 'counterparty' }}>Netting sets naming</Term>
            {' '}{id}</>} ({own.length})</h3>
        {!entities && (
          <div className="note">This desk keeps no record: a netting set's own terms are the
            agreement, and they are amended on the set in the Portfolio.</div>
        )}
        {entities && !own.length && (
          <div className="note">No agreement is in force with {name}: declaring one opens Paper's
            form here, with {id} chosen.</div>
        )}
        {own.length > 0 && holds.agreement && <div className="note">{holds.agreement}</div>}
        {own.map((row) => (
          <AgreementCard key={row.agreement} agreement={row} schema={schema} hold={holds.agreement}
                         amend={entities ? () => setForm({ agreement: row }) : undefined} />
        ))}
      </section>
      {form?.agreement && entities && reads.agreements && reads.unstated && (
        <>
          <div className="statusrow">
            <span className="hint">Paper's agreement form, opened here</span>
            <button className="ghost" onClick={() => setForm(null)}>close the form</button>
          </div>
          <AgreementForm key={JSON.stringify(form.agreement)} schema={schema} entities={entities}
                         agreements={reads.agreements} unstated={reads.unstated}
                         from={form.agreement} />
        </>
      )}

      <div ref={curveCard}>
        {form?.curve ? (
          <>
            <div className="statusrow">
              <span className="hint">The Curves tab's credit form, opened here</span>
              <button className="ghost" onClick={() => setForm(null)}>close the form</button>
            </div>
            <CreditCard id={id} title={name} recording={!!entities} />
          </>
        ) : <CurveRead id={id} restate={() => setForm({ curve: true })} />}
      </div>

      <OnBook own={own} reads={reads} rows={rows} market={market} schema={schema} />
      <XvaRows id={id} />
      <Happened history={entities && history} />
    </div>
  );
}

/** An agreement as a credit officer says a CSA, every term off the netting set's declaration: the
 * collateral - whether it is held and which way it moves, both as the service reads them - then
 * each term with the currency or unit its description names, a term at its default marked so
 * and the rest of those folded away; `amend` held where the seat may not restate it (`hold`),
 * which the list of agreements says once. */
function AgreementCard({ agreement, schema, amend, hold }: {
  agreement: Agreement; schema: Schema; amend?: () => void; hold: string | null;
}) {
  const { state, dispatch } = useApp();
  const read = termsReading(agreement, schema);
  const { path, moved } = standing(state.doc, state.record.reconcile, agreement);
  return (
    <div className="agreement">
      <div className="pager">
        <b className="mono">{agreement.agreement}</b>
        {agreement.kind && <span>{agreement.kind}</span>}
        <span className={moved.length ? 'chip error' : 'chip'}>
          {path === null ? 'no trade booked under it yet'
            : moved.length ? `in the book at ${path}, off the paper on ${moved.join(', ')}`
              : `in the book at ${path}`}
        </span>
        {path !== null && (
          <button className="ghost" onClick={() => opened(dispatch, state.doc, path)}>open its set</button>
        )}
        {amend && (
          <Gated hold={hold} repeated>
            <button className="ghost" onClick={amend}>
              <Term of={{ act: 'agreement_declared' }}>amend</Term></button>
          </Gated>
        )}
      </div>
      <div className="csa">
        <Term of={{ answer: 'Agreement', name: 'collateralized' }}>
          {agreement.collateralized ? 'Collateralised' : 'Not collateralised'}</Term>
        {agreement.moves && <>,{' '}
          <Term of={{ answer: 'Agreement', name: 'moves' }}>{agreement.moves}</Term></>}
        {agreement.collateralized && read.currency && <>,{' '}
          <Term of={{ answer: 'Agreement', name: 'balance_currency' }}>every collateral amount
            in</Term> {read.currency}</>}.
      </div>
      <Terms terms={read.terms} type={String(agreement.terms.Object)} />
      {read.defaults.length > 0 && (
        <details className="fold">
          <summary>{plural(read.defaults.length, 'more term')} at {
            read.defaults.length === 1 ? 'its default' : 'their defaults'}</summary>
          <Terms terms={read.defaults} type={String(agreement.terms.Object)} />
        </details>
      )}
    </div>
  );
}

/** Each term in its declaration's words, a field of the agreement's `type` read as a field. */
function Terms({ terms, type }: { terms: TermRead[]; type: string }) {
  return (
    <div className="fields">
      {terms.map((term) => [
        <div key={`${term.key}k`} className="k" title={term.key}>
          <Term of={{ store: 'Instrument', type, name: term.key }}>{term.words}</Term></div>,
        <div key={`${term.key}v`} className={`v${term.atDefault ? ' atdefault' : ''}`}>
          {term.value}{term.unit && ` ${term.unit}`}
          {term.atDefault && <span className="hint">default</span>}
        </div>,
      ])}
    </div>
  );
}

/** The client's credit curve as its quotes state it, read as the Curves tab reads it. */
function CurveRead({ id, restate }: { id: string; restate: () => void }) {
  const { state } = useApp();
  const held = heldSpreads(state, `${SURVIVAL}.${id}`);
  return (
    <section className="card credit">
      <h3>Credit curve — {SURVIVAL}.{id}</h3>
      <HeldCurve id={id} />
      <div><Gated hold={heldBack(state, 'survival_curve')}>
        <button className="ghost" onClick={restate}>
          <Term of={{ act: 'survival_curve' }}>{held ? 'restate it' : 'state it'}</Term></button>
      </Gated></div>
    </section>
  );
}

/** What the desk has on with the client, agreement by agreement: each trade in the blotter's
 * reading with its own mark, the count, and the set's mark where the consolidated risk gives one -
 * in the risk's currency, said as the desk's side. A trade the record holds nothing of reads as
 * closed. */
function OnBook({ own, reads, rows, market, schema }: {
  own: Agreement[]; reads: Reads; rows: Map<string, BlotterRow>; market: Market | null;
  schema: Schema;
}) {
  const { state } = useApp();
  const risk = reads.risk.data;
  // a position's share is of the units held when its mark was read: none while the book has moved
  const now = riskNow(state);
  return (
    <section className="card">
      <h3>What the desk has on with it</h3>
      {!own.length && <div className="note">No agreement, so nothing on: a trade books under one.</div>}
      {own.map((agreement) => {
        const { path } = standing(state.doc, state.record.reconcile, agreement);
        const held = reads.positions && reads.positions.filter(
          (position) => position.agreement === agreement.agreement);
        const trades = heldUnder(path, rows, held);
        const closed = trades.filter((trade) => trade.closed).length;
        const mark = path !== null ? markOf(reads.risk.marks, path).own : undefined;
        return (
          <div key={agreement.agreement} className="agreement">
            <div className="pager">
              <b className="mono">{agreement.agreement}</b>
              <span>{plural(trades.length - closed, 'trade')} on
                {closed ? `, ${closed} closed` : ''}</span>
              <span>
                {mark ? <><Term of={{ answer: 'DealMark', name: 'value' }}>marked</Term>{' '}
                  <b>{markText(mark.value, risk!.currency)}</b>, read {stampText(risk!.as_of)}</>
                  : `no mark${reads.risk.joiner}${noMark(reads.risk, mark, false, path === null
                    ? 'nothing is booked under it' : 'the risk names no row for its set')}`}
              </span>
            </div>
            {trades.length > 0 && (
              <div className="tablewrap">
                <table className="data desk blotter">
                  <thead>
                    <tr>
                      <th><Term of={{ answer: 'DealMark', name: 'reference' }}>Reference</Term></th>
                      <th><Term of={{ answer: 'Position', name: 'object' }}>Type</Term></th>
                      <th>Desk side</th><th>On</th>
                      <th className="n">Amount</th><th>Ccy</th><th className="n">Strike</th>
                      <th className="n">Barrier</th><th>Terms</th><th>Expiry</th>
                      {reads.positions && <>
                        <th className="n">
                          <Term of={{ answer: 'Position', name: 'quantity' }}>Qty</Term></th>
                        <th><Term of={{ answer: 'Position', name: 'status' }}>Status</Term></th></>}
                      <th className="n">
                        <Term of={{ answer: reads.positions ? 'PositionMark' : 'DealMark',
                                    name: 'value' }}>{MARKED}</Term>
                        {risk?.currency ? ` (${risk.currency})` : ''}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trades.map((trade, at) => (
                      <TradeRow key={at} trade={trade} market={market} schema={schema}
                                recording={!!reads.positions}
                                mark={trade.row
                                  && markShown(now, trade.row.path, trade.position)} />
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}

/** One trade in the blotter's reading, in the blotter's own cells: its side and size as the desk
 * holds it, its levels on the market's axis and its expiry; a click opens the trade's page. */
function TradeRow({ trade, market, schema, recording, mark }: {
  trade: Held; market: Market | null; schema: Schema; recording: boolean; mark?: number;
}) {
  const { state, dispatch } = useApp();
  const { row, position, closed } = trade;
  if (!row) {
    return (
      <tr className="muted">
        <td className="ref">{positionName(position!)}</td>
        <td colSpan={9} className="hint">booked under this agreement and not in the book file under
          its set, so nothing prices it</td>
        <td className="n">{formatNumber(position!.quantity)}</td>
        <td><Term of={{ answer: 'Position', name: 'status' }}>{statusText([position!])}</Term></td>
        <td />
      </tr>
    );
  }
  return (
    <tr className={closed ? 'muted' : position?.pending ? 'pending' : undefined}
        onClick={() => opened(dispatch, state.doc, row.path)} title="open the trade's page">
      <td className="ref" title={row.reference}>{row.reference}
        {closed && <span className="badge">closed</span>}</td>
      <td className="type" title={row.object}>{row.object}</td>
      <TradeCells size={sizeOf(row.deal, row.object, schema, market, row.units)}
                  read={quoted(row, market, schema)} object={row.object} schema={schema}
                  closed={closed} />
      <td className="date">{row.expiry ?? ''}</td>
      {recording && (
        <>
          <td className="n">{closed ? '0' : formatNumber(position!.quantity)}</td>
          <td title={closed ? 'the record holds nothing of it' : undefined}>
            {closed ? 'closed' : <Term of={{ answer: 'Position', name: 'status' }}>
              {statusText([position!])}</Term>}</td>
        </>
      )}
      <Amount value={mark ?? null} kind="money" />
    </tr>
  );
}

/** The client's credit rows as the XVA table reads them (`useCredit`): each set's last run, its
 * value, collateral and peaks, and what is wrong under it. */
function XvaRows({ id }: { id: string }) {
  const { state } = useApp();
  const credit = useCredit();
  return (
    <section className="card">
      <h3>XVA</h3>
      {state.xva.error && <div className="error-box">{state.xva.error}</div>}
      {!credit ? !state.xva.error && <div className="hint">Reading the projection…</div> : (
        <>
          <CreditTable clients={[credit.client(id)]} reads={credit.reads} />
          <div className="note">In this table {RUNS}.{' '}
            <Term of={{ answer: 'XvaView', name: 'funding' }}>{fundedAt(credit.view.funding)}</Term>
          </div>
        </>
      )}
    </section>
  );
}

/** The client's own rows of the record, newest first, each opening what it names - null `history`
 * where the desk keeps no record. */
function Happened({ history }: {
  history: { data: ActivityRow[] | null; error: string | null } | null;
}) {
  if (!history?.data) {
    return (
      <section className="card">
        <h3>What happened</h3>
        {!history ? <div className="note">This desk keeps no record: nothing says who did what to
          this client, or when.</div>
          : <div className={readAs(null, history).tone}>{unread(history)}</div>}
      </section>
    );
  }
  const rows = history.data;
  return (
    <section className="card">
      <h3>What happened ({rows.length})</h3>
      <table className="data desk">
        <tbody>
          {rows.map((row) => <RecordRow key={row.lsn} row={row} />)}
        </tbody>
      </table>
    </section>
  );
}
