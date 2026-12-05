import { useEffect, useMemo, useRef, useState } from 'react';
import {
  EXPORTS, HEADS, HEAD_TERMS, MARKED, RECORD_HEADS, UNMARKED, WINDOWS, baseDateOf, exported,
  filterRows, flatten, groupedRows, heldRows, holdsTrades, inWindow, keptRows, markPath, nameOf,
  quoted, rollingCount, rowsByPath, saveCsv, searchRows, sizeOf, sortRows, toRows, tradesOf,
  type BlotterRow, type SortKey,
} from '../blotter';
import { DealPanels } from '../components/FieldView';
import {
  GROUPINGS, NO_PAPER, POSITION, bookedBy, byId, byPath, clientTree, closed, heldColumns,
  portfolioTree, type Paper, type Position,
} from '../positions';
import {
  actingSeat, marketOf, openTrade, riskNow, spineOf, unread, useApp,
} from '../state';
import { formatNumber } from '../tokens';
import { markShown } from '../trade';
import type { Market, Schema } from '../types';
import { Amount, SIDE, Term, TradeCells } from '../components/Desk';

const SORT_BY_HEAD: Record<string, SortKey> = {
  Reference: 'reference',
  Type: 'type',
  Expiry: 'expiry',
  Days: 'days',
};

/** The desk blotter: one row per booked deal over the live book, with instant search, multi-column
 * sort, sticky summary footer, and a slide-over trade inspector drawer that keeps blotter filters
 * and scroll position intact. */
export function BlotterView() {
  const { state, dispatch } = useApp();
  const { doc, schema, selection } = state;
  const [horizonId, setHorizonId] = useState('all');
  const [sort, setSort] = useState<{ key: SortKey; dir: 'asc' | 'desc' }>({ key: 'days', dir: 'asc' });
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [inspected, setInspected] = useState<string | null>(null);
  const [drawerTab, setDrawerTab] = useState<'terms' | 'record'>('terms');
  const [query, setQuery] = useState('');
  const [mine, setMine] = useState(false);
  const [copied, setCopied] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);

  const market = marketOf(state);
  const base = useMemo(() => (doc ? baseDateOf(doc, market) : undefined), [doc, market]);
  // an empty book is a book: a document carrying no Deals block still renders the empty blotter
  const book = useMemo(() => (doc
    ? toRows(doc.Calc.Deals?.Deals?.Children ?? [], schema?.Instrument.containers ?? [], base)
    : []), [doc, schema, base]);
  // the record's columns and groupings are the live book's: a copy opened from a file has none
  const recording = spineOf(state) !== null;
  const grouping = recording ? state.grouping : 'book';
  const paper = state.paper.data ?? NO_PAPER;
  const heldAt = useMemo(() => byPath(paper.positions), [paper]);
  const positions = useMemo(() => byId(paper.positions), [paper]);
  const tree = useMemo(() => (grouping !== 'book' ? groupedRows(
    grouping === 'portfolio' ? portfolioTree(paper.positions, paper.nodes) : clientTree(paper),
    rowsByPath(book), byId(paper.positions), base) : recording ? heldRows(book, heldAt) : book),
  [grouping, book, paper, base, recording, heldAt]);

  const heldOf = (row: BlotterRow): Position[] | null => (!recording ? null
    : row.position ? [row.position] : grouping === 'book' ? heldAt.get(row.path) ?? [] : []);
  // what the seat this client acts as booked, on a desk that records
  const seat = recording ? actingSeat(state) : '';
  const own = mine && seat
    ? keptRows(tree, (row) => bookedBy(heldOf(row) ?? []).includes(seat)) : tree;
  const searched = useMemo(() => searchRows(own, query, (row) => {
    const held = heldOf(row);
    if (!held?.length) return '';
    return heldColumns(held, paper.entities).filter(Boolean).join(' ');
  }), [own, query, recording, grouping, heldAt, paper.entities]);
  const horizon = WINDOWS.find((w) => w.id === horizonId)?.days ?? null;
  const filtered = filterRows(searched, horizon);
  const rows = flatten(sortRows(filtered, sort.key, sort.dir), collapsed);
  const selectable = useMemo(() => rows.filter((row) => !holdsTrades(row)), [rows]);
  const inspectedRow = inspected ? rows.find((row) => row.path === inspected) ?? null : null;

  // the deal path a trade's row opens its page at: its own, or the node its position is held at
  const tradeOf = (row: BlotterRow): string | undefined => (holdsTrades(row) ? undefined
    : row.target!.startsWith(POSITION) ? positions.get(row.target!)?.deal_paths[0] : row.target!);

  const copyRef = (text: string) => {
    navigator.clipboard?.writeText(text).catch(() => undefined);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  // keyboard flow: `/` focuses search, ArrowUp/ArrowDown steps drawer, Enter opens full trade, c copies ref
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || event.ctrlKey || event.metaKey || event.altKey) {
        if (event.key === 'Escape' && event.target === searchRef.current) {
          setQuery('');
          searchRef.current?.blur();
        }
        return;
      }
      if (event.key === '/') {
        event.preventDefault();
        searchRef.current?.focus();
      } else if (event.key === 'Escape' && inspected) {
        setInspected(null);
      } else if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && selectable.length) {
        event.preventDefault();
        const at = selectable.findIndex((row) => row.path === inspected);
        const next = event.key === 'ArrowDown'
          ? (at < 0 ? 0 : Math.min(at + 1, selectable.length - 1))
          : (at <= 0 ? 0 : at - 1);
        setInspected(selectable[next].path);
      } else if (event.key === 'Enter' && inspectedRow) {
        const dest = tradeOf(inspectedRow);
        if (dest) openTrade(dispatch, dest);
      } else if (event.key === 'c' && inspectedRow?.reference) {
        copyRef(inspectedRow.reference);
      }
    };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, [inspected, inspectedRow, selectable, dispatch, positions]);

  if (!doc) return null;

  // the deal COUNT is /describe's answer and the header already states it - this bar states only
  // what is the blotter's own reading, the roll-off
  const rolling = rollingCount(filtered, 30);
  const visibleTrades = tradesOf(filtered).length;
  const heads = recording ? [...HEADS, ...RECORD_HEADS] : HEADS;
  // a mark is of the book it was read on: the risk in the store, where the book has not moved since
  const risk = riskNow(state);
  const markOn = (row: BlotterRow): number | undefined =>
    markShown(risk, markPath(row), row.position);
  const currency = risk.marks.length ? risk.data?.currency : null;
  const totalMark = currency
    ? tradesOf(filtered).reduce((sum, row) => sum + (markOn(row) ?? 0), 0)
    : null;

  function toggle(path: string) {
    setCollapsed((current) => {
      const next = new Set(current);
      if (next.has(path)) next.delete(path); else next.add(path);
      return next;
    });
  }

  function clickSort(key: SortKey) {
    setSort((current) => (current.key === key
      ? { key, dir: current.dir === 'asc' ? 'desc' : 'asc' }
      : { key, dir: 'asc' }));
  }

  /** The rows as shown, in the columns shown, saved as CSV: a mark's currency in its own column. */
  const download = () => saveCsv(`blotter ${base ?? 'undated'}`, [
    [...heads, ...(recording ? [`${MARKED} ccy`] : [])],
    ...rows.map((row) => [...exported(row, market, schema), ...(recording ? [
      ...heldColumns(heldOf(row)!, paper.entities), markOn(row),
      markOn(row) !== undefined && currency] : [])])]);

  return (
    <div className="main">
      <div className="blotter-layout">
        <div className="panel blotter-main">
          <div className="blotterbar">
            <div className="search-wrap">
              <input
                ref={searchRef}
                type="search"
                className="blotter-search"
                placeholder="Filter trades, clients, pairs… (/)"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              {query && (
                <button type="button" className="ghost search-clear" onClick={() => setQuery('')}
                        title="Clear filter">×</button>
              )}
            </div>
            {recording && GROUPINGS.map((choice) => (
              <button key={choice.id} className={`ghost${grouping === choice.id ? ' on' : ''}`}
                      onClick={() => dispatch({ type: 'GROUP', grouping: choice.id })}>
                {choice.label}
              </button>
            ))}
            {recording && (
              <button className={`ghost${mine && seat ? ' on' : ''}`} disabled={!seat}
                      onClick={() => setMine(!mine)}
                      title={seat ? `only what ${seat} booked` : 'set a seat in the box at the top '
                        + 'right to see only what it booked'}>
                mine
              </button>
            )}
            <span className="hint">roll-off</span>
            {WINDOWS.map((window) => (
              <button
                key={window.id}
                className={`ghost${horizonId === window.id ? ' on' : ''}`}
                onClick={() => setHorizonId(window.id)}
              >
                {window.label}
              </button>
            ))}
            <span className="spacer" />
            <span className="hint">
              base <span className="mono">{base ?? 'not stated'}</span>
            </span>
            <button className="ghost" onClick={download} title={EXPORTS}>CSV</button>
          </div>

          {!base && (
            <div className="banner">
              This book states no <b>Base_Date</b> — the date columns still read, but days-to-roll
              cannot be computed against anything, so the window filter shows everything.
            </div>
          )}

          <div className="tablewrap">
            <table className="data blotter">
              <thead>
                <tr>
                  {heads.map((head) => {
                    // a mark is a node's own under the file's nesting, else a position's share of it
                    const term = head === MARKED && grouping !== 'book'
                      ? { answer: 'PositionMark', name: 'value' } : HEAD_TERMS[head];
                    const words = head === MARKED && currency ? `${head} (${currency})` : head;
                    const sortKey = SORT_BY_HEAD[head];
                    const activeSort = sortKey && sort.key === sortKey;
                    return (
                      <th key={head}
                          className={`${NUMERIC.includes(head) ? 'n ' : ''}${sortKey ? 'sortable' : ''}`}
                          onClick={sortKey ? () => clickSort(sortKey) : undefined}
                          title={head === 'Amount' && !recording ? undefined : TITLES[head]}>
                        {term ? <Term of={term}>{words}</Term> : words}
                        {activeSort && <span className="sort-ind">{sort.dir === 'asc' ? ' ↑' : ' ↓'}</span>}
                      </th>
                    );
                  })}
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <Row
                    key={row.path}
                    row={row}
                    schema={schema}
                    market={market}
                    held={heldOf(row)}
                    mark={markOn(row)}
                    unmarked={risk.data ? undefined : UNMARKED}
                    entities={paper.entities}
                    selected={inspected === row.path || (row.target !== null && selection.deal === row.target)}
                    emphasised={horizon !== null ? inWindow(row, horizon) : inWindow(row, 7)}
                    collapsed={collapsed.has(row.path)}
                    opened={inspected === row.path}
                    onToggle={() => toggle(row.path)}
                    onOpen={() => setInspected(inspected === row.path ? null : row.path)}
                    onSelect={() => {
                      if (row.target !== null) dispatch({ type: 'SELECT_DEAL', path: row.target });
                      if (!holdsTrades(row)) setInspected(row.path);
                    }}
                    trade={tradeOf(row)}
                  />
                ))}
                {rows.length === 0 && (
                  <tr><td colSpan={heads.length + 1} className="hint">
                    {(recording && unread(state.paper)) || (query.trim()
                      ? `no trades match “${query.trim()}”.`
                      : mine && seat ? `${seat} booked nothing${
                        horizon === null ? '' : ' that rolls off in this window'}.`
                        : 'nothing rolls off in this window.')}
                  </td></tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="blotter-foot">
            <span><b>{visibleTrades}</b> {visibleTrades === 1 ? 'trade' : 'trades'}</span>
            <span className="hint" title={'a trade rolls off on its own expiry; a fixing or a payment '
                                           + 'before it is its next date, and does not roll it'}>
              <b>{rolling}</b> rolling ≤30d
            </span>
            {totalMark !== null && currency && (
              <span>Total {MARKED}: <b className="mono">{formatNumber(totalMark, 'money')} {currency}</b></span>
            )}
            <span className="spacer" />
            <span className="hint">↑↓ inspect · Enter open · c copy ref</span>
          </div>
        </div>

        {inspectedRow && (
          <aside className="blotter-drawer">
            <div className="drawer-head">
              <div>
                <div className="drawer-title">{nameOf(inspectedRow) || '(no reference)'}</div>
                <div className="hint mono">{inspectedRow.object} · {inspectedRow.path}</div>
              </div>
              <div className="drawer-actions">
                {inspectedRow.reference && (
                  <button type="button" className="ghost" onClick={() => copyRef(inspectedRow.reference)}
                          title="Copy trade reference (c)">
                    {copied ? 'Copied' : 'Copy ref'}
                  </button>
                )}
                {tradeOf(inspectedRow) && (
                  <button type="button" className="ghost"
                          onClick={() => openTrade(dispatch, tradeOf(inspectedRow)!)}
                          title="Open full trade page (Enter)">
                    Open ↗
                  </button>
                )}
                <button type="button" className="ghost" onClick={() => setInspected(null)}
                        title="Close drawer (Esc)">×</button>
              </div>
            </div>
            {recording && (
              <div className="drawer-tabs">
                <button type="button" className={drawerTab === 'terms' ? 'on' : ''}
                        onClick={() => setDrawerTab('terms')}>Terms</button>
                <button type="button" className={drawerTab === 'record' ? 'on' : ''}
                        onClick={() => setDrawerTab('record')}>Record</button>
              </div>
            )}
            <div className="drawer-body">
              {drawerTab === 'record' && recording ? (
                <DrawerRecord held={heldOf(inspectedRow) ?? []} entities={paper.entities}
                              mark={markOn(inspectedRow)} currency={currency ?? null} />
              ) : (
                <DealPanels deal={inspectedRow.deal} schema={schema} />
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}

function DrawerRecord({ held, entities, mark, currency }: {
  held: Position[]; entities: Paper['entities']; mark?: number; currency: string | null;
}) {
  const [quantity, portfolios, clients, status, confirmed, booked] = heldColumns(held, entities);
  return (
    <dl className="signfacts">
      <dt>Quantity</dt><dd className="mono">{quantity === undefined ? '—' : formatNumber(quantity)}</dd>
      <dt>Portfolio</dt><dd>{portfolios || '—'}</dd>
      <dt>Client</dt><dd>{clients || '—'}</dd>
      <dt>Status</dt><dd>{status || '—'}</dd>
      <dt>Confirmed</dt><dd>{confirmed || '—'}</dd>
      <dt>Booked by</dt><dd>{booked || '—'}</dd>
      <dt>{MARKED}</dt>
      <dd className="mono">{mark !== undefined ? `${formatNumber(mark, 'money')} ${currency ?? ''}` : '—'}</dd>
    </dl>
  );
}

const HELD = 'under a position, the written amount times the units the record holds of it';

const LEVELS = 'an FX level as the market quotes its pair, base then quote';

/** The heads the blotter reads off the file itself, saying more on hover; the ones whose column is
 * a number. */
const TITLES: Record<string, string> = {
  'Desk side': SIDE,
  On: 'what the trade is on - the pair as the market writes it, else the commodity, equity or '
    + 'index it names - and an option\'s sense on it',
  Amount: HELD,
  Strike: `${LEVELS}; a forward's outright, a swap's far one`,
  Barrier: LEVELS,
  Days: 'days to the roll: the expiry, else the next date',
  [MARKED]: 'off the risk last read - blank until Risk is read on the book as it stands',
};
const NUMERIC = ['Amount', 'Strike', 'Barrier', 'Days', 'Qty', MARKED];

function Row(props: {
  row: BlotterRow; schema: Schema | null; market: Market | null; held: Position[] | null;
  mark?: number; unmarked?: string;
  entities: Paper['entities']; selected: boolean; emphasised: boolean; collapsed: boolean;
  opened: boolean; onToggle: () => void; onOpen: () => void; onSelect: () => void;
  trade?: string;
}) {
  const { dispatch } = useApp();
  const { row, schema, selected, emphasised, collapsed, opened } = props;
  const size = sizeOf(row.deal, row.object, schema, props.market, row.units);
  const read = quoted(row, props.market, schema);
  const shut = !!row.closed;

  return (
    <tr
      className={`${emphasised && !shut ? 'rolling ' : ''}${selected ? 'selected ' : ''}${
        row.ignored || shut ? 'muted ' : ''}${row.container ? 'group' : ''}`}
      onClick={props.onSelect}
    >
      <td className="ref" style={{ paddingLeft: 10 + row.depth * 18 }} title={row.reference}>
        <span
          className="caret"
          onClick={(e) => { e.stopPropagation(); props.onToggle(); }}
        >
          {row.children.length ? (collapsed ? '▸' : '▾') : ''}
        </span>
        {props.trade !== undefined ? (
          <button className="tradelink" title="open the trade's page"
                  onClick={(e) => { e.stopPropagation(); openTrade(dispatch, props.trade!); }}>
            {nameOf(row) || '(no reference)'}
          </button>
        ) : nameOf(row) || <span className="hint">(no reference)</span>}
        {row.ignored && <span className="badge">ignored</span>}
        {shut && !!props.held?.length && (
          <span className="badge"><Term of={HEAD_TERMS.Qty}>closed</Term></span>
        )}
      </td>
      <td className="type" title={row.object}>{row.object}</td>
      <TradeCells size={size} read={read} object={row.object} schema={schema} />
      {/* a container carrying no dates of its own shows the roll it INHERITS, marked, so the
          days beside it are never a number with nothing behind it */}
      <td className="date">
        {row.expiry ?? (!row.next && row.roll ? <span className="hint">↳ {row.roll}</span> : '')}
      </td>
      <td className="date">{row.next && row.next !== row.expiry ? row.next : ''}</td>
      <Days row={row} />
      {props.held && <Held held={props.held} entities={props.entities} />}
      {props.held && <Amount value={props.mark ?? null} kind="money" absent={props.unmarked} />}
      <td className="opener">
        <span onClick={(e) => { e.stopPropagation(); props.onOpen(); }} title="Inspect trade">
          {opened ? '×' : '⋯'}
        </span>
      </td>
    </tr>
  );
}

/** What the record holds of a row: the net quantity, the portfolios and clients it sits under,
 * what its tickets read with the quantity awaiting a second seat - or that it closed, a net of
 * none - where its confirmations stand and who booked it: one position where the book is grouped
 * by the record, every one the file's node holds where it is not. */
function Held({ held, entities }: { held: Position[]; entities: Paper['entities'] }) {
  const [quantity, portfolios, clients, status, confirmed, booked] = heldColumns(held, entities);
  return (
    <>
      <td className="n">{quantity === undefined ? '' : formatNumber(quantity)}</td>
      <td className="clip" title={portfolios}>{portfolios}</td>
      <td className="clip" title={clients}>{clients}</td>
      <td className={held.some((row) => row.status === 'rejected') ? 'rejected' : ''}>
        {status && <Term of={closed(held) ? HEAD_TERMS.Qty : HEAD_TERMS.Status}>
          {status}</Term>}
      </td>
      <td className={`clip${held.some((row) => row.confirmation?.status === 'disputed')
        ? ' rejected' : ''}`} title={confirmed}>{confirmed}</td>
      <td>{booked}</td>
    </>
  );
}

/** Days to roll: past is spent, this week is hot, the month is warm, undated is silent. */
function Days({ row }: { row: BlotterRow }) {
  if (row.days === undefined) return <td className="n hint">—</td>;
  const tone = row.days < 0 ? 'past' : row.days <= 7 ? 'hot' : row.days <= 30 ? 'warm' : '';
  return <td className={`n days ${tone}`} title={row.roll}>{row.days}</td>;
}
