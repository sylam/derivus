import { Fragment, useMemo, useState, type ReactNode } from 'react';
import { EXPORTS, HEAD_TERMS, MARKED, saveCsv } from '../blotter';
import {
  OPEN_FILE, QUOTE_HEADS, bucketAxes, factorFamily, lagsBook, markHolds, marksExport,
  marksHeads, offBook, onPair, perOf, perUnitText, placeText, plural, positionsUnder,
  quoteView, quotesExport, readingExport, riskOf, riskReading, sharedPer, sortGreeks,
  stampText, tenorText, unpriced, valuationDay, waitingText, type GreekKey, type Ladder,
} from '../desk';
import { EmptyState } from '../components/EmptyState';
import { positionName, type Position } from '../positions';
import { bookRisk, clockOf, openTrade, useApp } from '../state';
import { axisText, formatNumber } from '../tokens';
import { tradeAt } from '../trade';
import type { BookRisk, GreekRow } from '../types';
import { Amount, OnStrip, Stat, Term } from '../components/Desk';

/** The consolidated risk: the book's own mark and its whole-book gradient, counterparty-blind.
 *
 * COUNTERPARTIES DO NOT ENTER HERE. This is the desk's risk across everything it holds, aggregated
 * over the entire book, which is why there is nothing on this screen to slice by - the per-set
 * reading is the XVA view, and it is a different kind of number for a different reason.
 *
 * READ IN A DESK'S UNITS: every row per the move its factor is quoted by - a spot per 1% of
 * itself, a curve per basis point, a vol per vol point - spots together, each curve by tenor, each
 * surface by expiry; the per-unit derivative a row was read from is its hover.
 */
export function RiskView() {
  const { state, dispatch } = useApp();
  const { source } = state;
  const risk = bookRisk(state);
  const [key, setKey] = useState<GreekKey>('magnitude');
  const [descending, setDescending] = useState(true);
  // the desk's grouped reading by default; the quote ladder, where the book's factors are built
  // from quotes, one click away
  const quotes = (risk.data?.quotes ?? []).length > 0 && state.selection.picks.risk === 'quotes';

  const rows = useMemo(
    () => (risk.data && quotes ? sortGreeks(quoteView(risk.data), key, descending)
      .map((row) => onPair(row, risk.data!.pairs)) : []),
    [risk.data, quotes, key, descending]);

  // the risk verb answers over the LIVE book; a document opened from a file has no server-side
  // book to differentiate, and saying so is better than showing another book's numbers under it
  if (source?.kind !== 'book') return <EmptyState {...offBook("the desk's own risk")} />;
  if (risk.status === 404) return <EmptyState title={risk.error!} hint={OPEN_FILE} />;
  // what holds the seat from the read, or the service's refusal verbatim, stands in place of the
  // numbers - nothing partial was served and nothing was cached, so there is nothing else to show
  if (risk.error) {
    return (
      <div className="main">
        <div className="panel">
          <div className={risk.tone}>{risk.error}</div>
          <div className="hint">
            {risk.held ? 'The risk is read as soon as the seat may ask it.'
              : unpriced(risk.code, source.opened) ??'The consolidated risk could not be read.'}
          </div>
        </div>
      </div>
    );
  }
  if (!risk.data) {
    return (
      <EmptyState
        title={risk.loading ? 'Pricing the book…' : 'No risk has been read yet.'}
        hint={risk.loading
          ? 'One base valuation with first-order greeks over the whole book. A standing book answers from the cache; a moved one is run.'
          : 'The risk is fetched off the book poll, when this view is the one being read.'}
      />
    );
  }

  const data = risk.data;
  const lagging = lagsBook(risk.clock, clockOf(state));
  const left = data.quotes.filter((row) => row.value === 0).length;
  const currency = data.currency ?? '';

  function sortBy(next: GreekKey) {
    if (next === key) setDescending(!descending);
    else { setKey(next); setDescending(true); }
  }

  return (
    <div className="main">
      <div className="panel">
        <OnStrip
          computed={stampText(data.as_of)} title={`risk etag ${data.etag}`} currency={currency}
          lagging={lagging} loading={risk.loading}
        />
        {data.quote_note && <div className="banner">{data.quote_note}</div>}

        {data.per_deal.length === 0 && data.greeks.length === 0 ? (
          <div className="note">
            Nothing was marked and nothing was differentiated — an empty book answers zeros
            without running, because there is no value to take a gradient of. Book a trade and the
            numbers appear here on the next tick.
          </div>
        ) : (
          <>
            <Marks risk={data} currency={currency} />
            <div className="blotterbar" style={{ marginTop: 18 }}>
              {data.quotes.length > 0 && [['factors', 'by factor'], ['quotes', 'by quote']].map(
                ([view, words]) => (
                  <button key={view} className={`ghost${(view === 'quotes') === quotes ? ' on' : ''}`}
                          onClick={() => dispatch({ type: 'PICK', screen: 'risk', id: view })}>
                    {words}
                  </button>
                ))}
              <span className="hint">
                {quotes ? (
                  <><Term of={{ answer: 'RiskView', name: 'quotes' }}><b>Risk in quotes</b></Term>
                    {' '}— a factor no quote builds keeps its own row
                    {left > 0 && `, and the ${plural(left, 'quote')} the book does not move with `
                      + `${left === 1 ? 'is' : 'are'} left off`}</>
                ) : (
                  <><Term of={{ answer: 'RiskView', name: 'greeks' }}>
                    <b>Risk as a desk reads it</b></Term> — hover a number for the derivative per
                    unit it was read from</>
                )}
              </span>
              <span className="spacer" />
              {risk.loading && <span className="hint">refreshing…</span>}
              <button className="ghost" title={EXPORTS} onClick={() => saveCsv(
                `risk ${quotes ? 'by quote' : 'by factor'} ${valuationDay(state.doc) || 'undated'}`,
                quotes ? quotesExport(rows, state.schema, currency)
                  : readingExport(data, state.schema, currency))}>
                export CSV
              </button>
            </div>
            {quotes ? (
              <div className="tablewrap">
                <table className="data desk">
                  <thead>
                    <tr>
                      <SortTh
                        label={<Either head={QUOTE_HEADS[0]} quote="block" factor="factor" />}
                        mine="factor" key_={key} descending={descending} onSort={sortBy}
                        title="sorted by name, each factor's coordinates in curve order beneath it"
                      />
                      <th><Either head={QUOTE_HEADS[1]} quote="quote" factor="tenor" /></th>
                      <SortTh
                        label={<><Term of={{ answer: 'QuoteRisk', name: 'risk' }}>
                          {QUOTE_HEADS[2]}</Term>{currency ? ` (${currency})` : ''}</>}
                        mine="magnitude" key_={key} descending={descending} onSort={sortBy} numeric
                        title="sorted by size of exposure per each row's move, sign carried but not sorted on"
                      />
                      <th>
                        <Term of={{ answer: 'QuoteRisk', name: 'per' }}>{QUOTE_HEADS[3]}</Term></th>
                    </tr>
                  </thead>
                  <tbody>
                    {(() => {
                      const maxAbs = Math.max(...rows.map((r) => Math.abs(riskOf(r))), 0);
                      return rows.map((row, position) => (
                        <tr key={`${row.factor}:${tenorText(row.tenor)}:${position}`}>
                          <FactorCell factor={row.factor} pair={row.pair} />
                          <td className="tenor" title={row.quote ?? row.tenor?.join(' / ')}>
                            {placeText(row, state.schema)}
                          </td>
                          <Risk row={row} maxAbs={maxAbs} />
                          <td className="hint">{perOf(row)}</td>
                        </tr>
                      ));
                    })()}
                    {rows.length === 0 && (
                      <tr><td colSpan={4} className="hint">this run moved with no quote.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            ) : (
              <DeskReading risk={data} currency={currency} />
            )}
          </>
        )}
      </div>
    </div>
  );
}

/** The gradient as a desk reads it, every number per the move its factor is quoted by: the spot
 * deltas together, each curve by tenor, each vol surface by expiry with its nodes a click away, and
 * whatever has no declared move per unit, apart. */
function DeskReading({ risk, currency }: { risk: BookRisk; currency: string }) {
  const { state } = useApp();
  const rows = risk.greeks;
  const reading = useMemo(() => riskReading(rows, state.schema, risk.vegas),
                          [rows, state.schema, risk.vegas]);
  const unit = currency ? ` (${currency})` : '';
  if (rows.length === 0) {
    return (
      <div className="hint">
        this run reported no gradient — the book marks, but nothing in it moves with a factor.
      </div>
    );
  }
  const per = sharedPer(reading.spots);
  const spots = reading.spots.map((row) => onPair(row, risk.pairs));
  return (
    <>
      {spots.length > 0 && (
        <section className="card ladder">
          <h3>Spot delta{spots.some((row) => row.pair) && (
            <span className="hint">an FX spot reads on its pair as the market quotes it, and its
              delta per 1% of that pair</span>)}</h3>
          <table className="data desk">
            <thead>
              <tr>
                <th><Term of={{ answer: 'FactorRisk', name: 'factor' }}>Factor</Term></th>
                <th className="n">
                  <Term of={{ answer: 'FactorRisk', name: 'level' }}>Level</Term></th>
                <th className="n">
                  <Term of={{ answer: 'FactorRisk', name: 'risk' }}>{`Delta ${per ?? ''}`}</Term>
                  {unit}</th>
              </tr>
            </thead>
            <tbody>
              {(() => {
                const maxAbs = Math.max(...spots.map((r) => Math.abs(riskOf(r))), 0);
                return spots.map((row) => (
                  <tr key={row.factor}>
                    <FactorCell factor={row.factor} pair={row.pair}
                                per={per ? undefined : perOf(row)} />
                    <td className="n">{row.level === null || row.level === undefined
                      ? '' : formatNumber(row.level)}</td>
                    <Risk row={row} maxAbs={maxAbs} />
                  </tr>
                ));
              })()}
            </tbody>
          </table>
        </section>
      )}
      {([['Curves, by tenor', reading.curves], ['Vol surfaces, vega by expiry', reading.surfaces]] as
        [string, Ladder[]][]).map(([title, ladders]) => ladders.length > 0 && (
          <Fragment key={title}>
            <h4 className="ladders-title">{title}</h4>
            <div className="ladders">
              {ladders.map((ladder) => (
                <LadderCard key={ladder.factor} ladder={ladder} unit={unit} />
              ))}
            </div>
          </Fragment>
        ))}
      {reading.units.length > 0 && (
        <section className="card ladder">
          <h3>Read per unit — no move is declared for these</h3>
          <table className="data desk">
            <thead>
              <tr>
                <th><Term of={{ answer: 'FactorRisk', name: 'factor' }}>Factor</Term></th>
                <th><Term of={{ answer: 'FactorRisk', name: 'tenor' }}>Coordinates</Term></th>
                <th className="n">
                  <Term of={{ answer: 'FactorRisk', name: 'value' }}>per unit</Term>{unit}</th>
              </tr>
            </thead>
            <tbody>
              {reading.units.map((row, position) => (
                <tr key={`${row.factor}:${position}`}>
                  <FactorCell factor={row.factor} />
                  <td className="tenor">{placeText(row, state.schema)}</td>
                  <Risk row={row} />
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  );
}

/** One curve's ladder or one surface's buckets: a row per tenor or expiry, the total its parallel
 * move, and a surface bucket opening onto the nodes it sums. */
function LadderCard({ ladder, unit }: { ladder: Ladder; unit: string }) {
  const { dispatch } = useApp();
  const [opened, setOpened] = useState<string | null>(null);
  const summed = ladder.buckets.some((bucket) => bucket.nodes.length > 1);
  const axes = bucketAxes(ladder);
  const maxAbs = Math.max(...ladder.buckets.map((bucket) => Math.abs(bucket.risk)), 0);
  const openMarket = () => {
    dispatch({ type: 'PICK', screen: 'market', id: ladder.factor });
    dispatch({ type: 'TAB', tab: 'market' });
  };
  return (
    <section className="card ladder">
      <h3 title={`${ladder.factor} — click to inspect in Market Data`}>
        <button type="button" className="tradelink" onClick={openMarket}>
          <span className="family">{factorFamily(ladder.factor)}</span>
          {ladder.factor.slice(factorFamily(ladder.factor).length)}
        </button>
      </h3>
      <table className="data desk">
        <thead>
          <tr>
            <th><Term of={{ answer: 'FactorRisk', name: 'tenor' }}>
              {axes.join(' / ') || 'coordinates'}</Term></th>
            <th className="n">
              <Term of={{ answer: 'FactorRisk', name: 'risk' }}>{ladder.per ?? 'risk'}</Term>
              {unit}</th>
            {summed && <th className="n">nodes</th>}
          </tr>
        </thead>
        <tbody>
          {ladder.buckets.map((bucket) => {
            const id = JSON.stringify(bucket.key);
            return (
              <Fragment key={id}>
                <tr className={summed ? 'pick' : undefined}
                    onClick={() => summed && setOpened(opened === id ? null : id)}>
                  <td className="tenor">{tenorText(bucket.key, axes)}</td>
                  {bucket.nodes.length === 1 ? <Risk row={bucket.nodes[0]} maxAbs={maxAbs} /> : (
                    <RiskBar value={bucket.risk} maxAbs={maxAbs}
                             title={`the ${bucket.nodes.length} nodes at this expiry summed`} />
                  )}
                  {summed && (
                    <td className="n hint">{opened === id ? '▾' : '▸'} {bucket.nodes.length}</td>
                  )}
                </tr>
                {opened === id && bucket.nodes.map((node) => (
                  <tr key={JSON.stringify(node.tenor)} className="node">
                    <td className="tenor">{ladder.axes[ladder.across]}{' '}
                      {axisText(ladder.axes[ladder.across], node.tenor![ladder.across])}</td>
                    <Risk row={node} maxAbs={maxAbs} />
                    <td />
                  </tr>
                ))}
              </Fragment>
            );
          })}
          <tr className="total">
            <td>{summed ? 'parallel, every node' : 'parallel, every tenor'}</td>
            <Amount value={ladder.total} kind="money" />
            {summed && <td />}
          </tr>
        </tbody>
      </table>
    </section>
  );
}

/** A factor by its name, or an FX spot by the pair it is read on with its name beside. */
function FactorCell({ factor, per, pair }: { factor: string; per?: string; pair?: string }) {
  const { dispatch } = useApp();
  const jump = () => {
    dispatch({ type: 'PICK', screen: 'market', id: factor });
    dispatch({ type: 'TAB', tab: 'market' });
  };
  return (
    <td title={`${factor} — click to inspect in Market Data`}>
      <button type="button" className="tradelink" onClick={jump}>
        {pair ? <><b>{pair}</b> <span className="hint">{factor}</span></> : <>
          <span className="family">{factorFamily(factor)}</span>
          {factor.slice(factorFamily(factor).length)}</>}
      </button>
      {per && <span className="hint"> {per}</span>}
    </td>
  );
}

/** A numeric risk cell with an inline proportional magnitude bar behind the figure. */
function RiskBar({ value, maxAbs, title }: { value: number; maxAbs?: number; title?: string }) {
  const pct = maxAbs && maxAbs > 0 ? Math.min(100, (Math.abs(value) / maxAbs) * 100) : 0;
  const tone = value > 0 ? 'pos' : value < 0 ? 'neg' : '';
  return (
    <td className={`n risk-bar-cell${tone ? ` ${tone}` : ''}`} title={title}>
      {pct > 0 && <span className={`risk-bar ${tone}`} style={{ width: `${pct.toFixed(1)}%` }} />}
      <span className="risk-val">{formatNumber(value, 'money')}</span>
    </td>
  );
}

/** A row's risk per its move, the per-unit derivative it was read from on the hover. */
function Risk({ row, maxAbs }: { row: GreekRow; maxAbs?: number }) {
  return <RiskBar value={riskOf(row)} maxAbs={maxAbs} title={perUnitText(row)} />;
}

/** The per-deal marks, the desk's side of each: one row per TOP-LEVEL trade, so a structure or a
 * netting set appears once with its net and `mtm` is exactly this column's total. The legs are not
 * here on purpose - they are inside the row their container reports, and adding them again would
 * double the book. On a desk that records, a row names the clients it is against and the trades
 * in it that wait on a second seat. A trade's row opens its page; a set's picks it here. */
function Marks({ risk, currency }: { risk: BookRisk; currency: string }) {
  const { state, dispatch } = useApp();
  const recording = state.record.spine !== null;
  const positions = state.paper.data?.positions;
  const under = positionsUnder(risk.per_deal, positions ?? []);
  const holds = (path: string | null) => markHolds(
    (path === null ? undefined : under.get(path)) ?? [], state.paper.data?.entities ?? []);
  const waiting = risk.per_deal.flatMap((row) => holds(row.deal_path).pending);
  const refused = risk.per_deal.flatMap((row) => holds(row.deal_path).rejected);
  const nodes = state.doc?.Calc.Deals.Deals.Children ?? [];

  return (
    <>
      <div className="stats">
        <Stat label={<Term of={{ answer: 'RiskView', name: 'mtm' }}>Book MTM</Term>}
              value={risk.mtm} currency={currency} />
        <div className="stat">
          <div className="label">
            <Term of={{ answer: 'RiskView', name: 'per_deal' }}>Marked</Term></div>
          <div className="value">
            {risk.per_deal.length}<span className="unit">
              top-level {risk.per_deal.length === 1 ? 'row' : 'rows'}</span>
          </div>
        </div>
        {recording && (
          <div className={`stat${waiting.length || refused.length ? ' warn' : ''}`}>
            <div className="label">
              <Term of={{ answer: 'Position', name: 'status' }}>Pending or rejected</Term></div>
            <div className="value">
              {positions ? waiting.length : '…'}<span className="unit">
                {positions ? `pending, ${refused.length} rejected and standing, inside these marks`
                  : 'reading the record'}</span>
            </div>
          </div>
        )}
      </div>
      <div className="blotterbar">
        <span className="hint">
          <Term of={{ answer: 'RiskView', name: 'per_deal' }}><b>Per-deal marks</b></Term>
        </span>
        <span className="spacer" />
        <button className="ghost" title={EXPORTS} onClick={() => saveCsv(
          `risk marks ${valuationDay(state.doc) || 'undated'}`,
          marksExport(risk, recording ? holds : undefined))}>
          export CSV
        </button>
      </div>
      <div className="tablewrap">
        <table className="data desk marks">
          <thead>
            <tr>
              {marksHeads(recording).map((head) => (
                <th key={head} className={head === MARKED ? 'n' : undefined}>
                  {HEAD_TERMS[head] ? <Term of={HEAD_TERMS[head]}>{head}</Term> : head}
                  {head === MARKED && currency ? ` (${currency})` : ''}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {risk.per_deal.map((row, position) => {
              const { clients, pending: held, rejected } = holds(row.deal_path);
              return (
                <tr
                  key={`${row.deal_path ?? '?'}:${position}`}
                  className={`${row.deal_path ? 'pick ' : ''}${held.length ? 'pending ' : ''}${
                    row.deal_path !== null && state.selection.deal === row.deal_path ? 'selected' : ''}`}
                  onClick={() => row.deal_path && (tradeAt(nodes, row.deal_path)
                    ? openTrade(dispatch, row.deal_path)
                    : dispatch({ type: 'SELECT_DEAL', path: row.deal_path }))}
                >
                  <td>{row.reference || <span className="hint">(no reference)</span>}</td>
                  {recording && (
                    <td>{positions ? clients.join(', ')
                      || <span className="hint">—</span> : <span className="hint">…</span>}</td>
                  )}
                  <td className="path">
                    {row.deal_path ?? (
                      <span className="hint">
                        <Term of={{ answer: 'DealMark', name: 'deal_path' }}>not unique</Term>
                      </span>
                    )}
                  </td>
                  {recording && <td><PendingCell held={held} rejected={rejected} /></td>}
                  <Amount value={row.value} kind="money" />
                </tr>
              );
            })}
            {risk.per_deal.length === 0 && (
              <tr><td colSpan={recording ? 5 : 3} className="hint">this book marks nothing.</td></tr>
            )}
            <tr className="total">
              <td><Term of={{ answer: 'RiskView', name: 'mtm' }}>Book</Term></td>
              <td />
              {recording && <><td /><td /></>}
              <Amount value={risk.mtm} kind="money" />
            </tr>
          </tbody>
        </table>
      </div>
    </>
  );
}

function PendingCell({ held, rejected }: { held: Position[]; rejected: Position[] }) {
  if (!held.length && !rejected.length) return <span className="hint">—</span>;
  return (
    <>
      {held.length > 0 && (
        <span className="badge pending">
          {plural(held.length, 'trade')}{' '}
          <Term of={{ answer: 'Position', name: 'status' }}>pending</Term>
          : {held.map(waitingText).join(', ')}
        </span>)}{' '}
      {rejected.length > 0 && (
        <span className="badge pending">
          {plural(rejected.length, 'trade')}{' '}
          <Term of={{ answer: 'Position', name: 'status' }}>rejected</Term> and standing:{' '}
          {rejected.map(positionName).join(', ')}
        </span>)}
    </>
  );
}

/** A quote ladder's head, its rows a quote's or a factor's no quote builds (`quoteView`): each half
 * of it by the key it names in the answer of its kind. */
function Either({ head, quote, factor }: { head: string; quote: string; factor: string }) {
  const [first, second] = head.split(' · ');
  return (
    <><Term of={{ answer: 'QuoteRisk', name: quote }}>{first}</Term>{' · '}
      <Term of={{ answer: 'FactorRisk', name: factor }}>{second}</Term></>
  );
}

function SortTh({ label, mine, key_, descending, onSort, numeric, title }: {
  label: ReactNode; mine: GreekKey; key_: GreekKey; descending: boolean;
  onSort: (key: GreekKey) => void; numeric?: boolean; title: string;
}) {
  const on = key_ === mine;
  return (
    <th
      className={`sort${numeric ? ' n' : ''}`}
      onClick={() => onSort(mine)}
      title={title}
    >
      {label}
      <span className="arrow">{on ? (descending ? '▼' : '▲') : ''}</span>
    </th>
  );
}
