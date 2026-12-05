import { useMemo, useRef, useState } from 'react';
import { getMarkedDays, getPnl } from '../api';
import { chartPalette, useChart } from '../charts/useChart';
import { declaredOn, unmarked, untolerated } from '../client';
import { Amount, Gated, Money, Stat, Term } from '../components/Desk';
import { EmptyState } from '../components/EmptyState';
import {
  BREAK_HEADS, FACTOR_HEADS, behind, breakPosition, endsAfter, explained, factorLabel, FIGURES,
  noPnl, opensOn, pnlQuery, pnlRead, residualShare, restruckTogether, waterfallSteps, type Pnl,
} from '../pnl';
import {
  clearsNone, heldBack, noPositions, pnlHeld, readAs, runHeld, spineOf, useApp, useRead,
} from '../state';
import { formatNumber } from '../tokens';
import { entityText } from '../desk';
import { NO_PAPER, positionName } from '../positions';

/** What a figure nobody can know says on its dash. */
const UNKNOWN = 'not known: the lines above name what is missing';

/** The desk's P&L between two marked days, or from the last marks to the book as it stands - per
 * position and in total, narrowed by portfolio, agreement or client - and, asked for, the explain
 * of what the held positions made: the carry, the market per risk factor, and the residual.
 *
 * A READING OF THE RECORD. The marks are the closes' own numbers and nothing here writes; a figure
 * nobody can know is named rather than shown as a zero, and the explain is three more valuations
 * run only when it is asked for. */
export function PnlView() {
  const { state } = useApp();
  const recording = spineOf(state) !== null;
  const etag = state.source?.kind === 'book' ? state.source.etag : undefined;
  const [start, setStart] = useState('');
  const [end, setEnd] = useState('');
  const [scope, setScope] = useState({ portfolio: '', agreement: '', client: '' });
  // a path is typed a letter at a time and read once, where the reader commits it
  const [path, setPath] = useState('');
  const commit = () => { if (path !== scope.portfolio) setScope({ ...scope, portfolio: path }); };
  const [explain, setExplain] = useState(false);
  // the book as it stood when the answer in hand was read, and a count the reader bumps to read
  // again: a window ending now values the whole book, so a write offers a re-read, never runs one
  const current = useRef(etag);
  current.current = etag;
  const [again, setAgain] = useState(0);

  // no market designated, or no close declared on it, is known before anything is asked
  const closed = unmarked(spineOf(state));
  // the marked days are read again whenever the record moves, a new marks among what moved it
  const marked = useRead(recording && !closed ? getMarkedDays : null,
                         [recording, closed?.title, spineOf(state)?.head_lsn]);
  const days = marked.data;
  const paper = state.paper.data ?? NO_PAPER;
  // a what-if's work - a read to now, an explain - only of a seat that may ask one: a seat held
  // from it opens on the last two marked days, and reads no window where fewer are marked
  const toNow = pnlHeld(state, '', false);
  const opens = opensOn(days?.days ?? [], toNow !== null);
  const [from, to] = [start || opens?.start || '', end || opens?.end || ''];
  const hold = pnlHeld(state, to, explain);
  // read again whenever the seat, the window or the scope moves, or the reader asks, with the
  // book it was read at
  const query = pnlQuery(from, to, scope, explain);
  const waits = runHeld(state, hold);
  const read = readAs(hold, useRead(recording && days && opens && !waits ? async () => ({
    asked: current.current, answer: await getPnl(query) }) : null,
  [recording, days, pnlRead(state.seat, query), again, waits]));
  const { answer, asked: readAt } = read.data ?? {};
  const { loading } = read;
  const error = marked.error ?? read.error;

  const none = noPnl(recording, state.source?.kind === 'book') ?? closed;
  if (none) return <EmptyState {...none} />;
  if (days && !opens) {
    // the act by its declared label, and the service's sentence where this seat may not do it
    const held = clearsNone(state, 'official_close_declared');
    return (
      <EmptyState
        title="No close has been marked yet."
        hint={`A P&L this seat reads runs to a marked close on '${days.market}'. ${declaredOn(
          state.schema?.Act?.official_close_declared?.label)
        }: the first marks end the first, read since the book began${held ? `; ${held}` : ''}.`}
      />
    );
  }
  if (!answer) {
    return error ? (
      <div className="main"><div className="panel">
        <div className={marked.error ? 'error-box' : read.tone}>{error}</div>
      </div></div>
    ) : <EmptyState title="Reading the P&L…" hint="The marks of both days, the trades and the cash between them." />;
  }

  const currency = answer.currency ?? '';
  const later = endsAfter(days?.days ?? [], from);
  // the book's beginning, named in the declared word wherever the window names its start
  const began = <Term of={{ answer: 'PnlMarks', name: 'beginning' }}>since the book began</Term>;
  // a set-up still naming no epsilon for the P&L, what declares one and the service's word on who
  const lacks = untolerated(spineOf(state));
  const declares = heldBack(state, 'policy_declared');
  return (
    <div className="main">
      <div className="panel">
        {lacks && (
          <div className="note">{lacks} - <Term of={{ act: 'policy_declared' }} held={declares} />
            {declares ? `: ${declares}` : ', which this seat may do'}.</div>)}
        <div className="blotterbar">
          <label className="hint"><Term of={{ answer: 'PnlView', name: 'start' }}>From</Term>{' '}
            <select value={from || answer.start.day || ''}
                    onChange={(event) => setStart(event.target.value)}>
              {answer.start.beginning && <option value="">since the book began</option>}
              {(days?.days ?? []).slice(0, toNow ? -1 : undefined).map((marked) => (
                <option key={marked.day} value={marked.day}>{marked.day}</option>))}
            </select>
          </label>
          <label className="hint"><Term of={{ answer: 'PnlView', name: 'end' }}>to</Term>{' '}
            <select value={to} onChange={(event) => setEnd(event.target.value)}>
              {!toNow && <option value="">now</option>}
              {later.map((marked) => <option key={marked.day} value={marked.day}>{marked.day}</option>)}
            </select>
          </label>
          {toNow && (
            <Gated hold={toNow}>
              <span className="hint"><Term of={{ act: 'pnl_to_now' }}>to now</Term></span>
            </Gated>
          )}
          <input placeholder="portfolio path" value={path}
                 onChange={(event) => setPath(event.target.value)} onBlur={commit}
                 onKeyDown={(event) => { if (event.key === 'Enter') commit(); }} />
          <select value={scope.agreement}
                  onChange={(event) => setScope({ ...scope, agreement: event.target.value })}>
            <option value="">every agreement</option>
            {paper.agreements.map((row) => (
              <option key={row.agreement} value={row.agreement}>{row.agreement}</option>))}
          </select>
          <select value={scope.client}
                  onChange={(event) => setScope({ ...scope, client: event.target.value })}>
            <option value="">every client</option>
            {paper.entities.map((row) => (
              <option key={row.entity} value={row.entity}>{entityText(paper.entities, row.entity)}
              </option>))}
          </select>
          <Gated hold={pnlHeld(state, to, true)}>
            <button className={`ghost${explain ? ' on' : ''}`} onClick={() => setExplain(!explain)}>
              <Term of={{ act: 'pnl_explain' }}>explain</Term>
            </button>
          </Gated>
          <span className="spacer" />
          {!loading && behind(to, readAt, etag) && (
            <Gated hold={waits}>
              <button className="ghost" onClick={() => setAgain(again + 1)}>
                the book has moved -{' '}
                <Term of={{ act: explain ? 'pnl_explain' : 'pnl_to_now' }}>read again</Term>
              </button>
            </Gated>
          )}
          {loading && <span className="hint">reading…</span>}
        </div>
        {error && <div className="error-box">{error}</div>}

        {answer.note && <div className="note">
          <Term of={{ answer: 'PnlView', name: 'note' }}>{answer.note}</Term></div>}
        <div className="stats">
          {(['pnl', 'realised', 'unrealised', 'existing', 'trading'] as const).map((figure) => (
            <Stat key={figure} value={answer.total[figure] ?? null} currency={currency}
                  label={<Term of={{ answer: 'PnlView', name: `total.${figure}` }}>{figure === 'pnl'
                    ? 'P&L' : figure[0].toUpperCase() + figure.slice(1)}</Term>} />
          ))}
          <div className="stat">
            <div className="label">Window</div>
            <div className="value">
              {answer.start.beginning ? began : answer.start.day} →{' '}
              {answer.end.live ? <Term of={{ answer: 'PnlMarks', name: 'live' }}>now</Term>
                : answer.end.day}
            </div>
          </div>
          <div className="stat">
            <div className="label">
              <Term of={{ answer: 'PnlView', name: 'complete' }}>Complete</Term></div>
            <div className="value">{answer.complete ? 'yes' : 'no'}</div>
          </div>
        </div>
        <div className="hint">
          <Term of={{ answer: 'PnlView', name: 'realised_method' }}>Realised at</Term>{' '}
          {answer.realised_method}.</div>
        {answer.unknown.map((named) => (
          <div className="banner" key={`${named.instrument}:${named.what}`}>{named.what}</div>))}

        {!answer.rows.length ? <div className="note">{noPositions(state)}.</div> : (
        <div className="tablewrap">
          <table className="data desk">
            <thead>
              <tr>
                <th><Term of={{ answer: 'PnlRow', name: 'reference' }}>Position</Term></th>
                <th><Term of={{ answer: 'PnlRow', name: 'portfolio' }}>Portfolio</Term></th>
                <th><Term of={{ answer: 'PnlRow', name: 'agreement' }}>Agreement</Term></th>
                <th><Term of={{ answer: 'PnlRow', name: 'client' }}>Client</Term></th>
                <th><Term of={{ answer: 'PnlRow', name: 'status' }}>Status</Term></th>
                <th><Term of={{ answer: 'PnlRow', name: 'quantity_start' }}>Quantity start</Term>
                  {' → '}<Term of={{ answer: 'PnlRow', name: 'quantity_end' }}>end</Term></th>
                {FIGURES.map((figure) => (
                  <th key={figure.key}>
                    <Term of={{ answer: 'PnlRow', name: figure.key }}>{figure.label}</Term></th>))}
              </tr>
            </thead>
            <tbody>
              {restruckTogether(answer.rows).map((row) => (
                <tr key={`${row.instrument}:${row.agreement}:${row.portfolio}`}>
                  <td title={row.instrument}>{positionName(row)}
                    {row.restruck_to && <span className="hint"> · <Term of={{ answer: 'PnlRow',
                      name: 'restruck_to' }}>restruck to</Term> {row.restruck_to}</span>}
                    {row.restruck_from && <span className="hint"> · <Term of={{ answer: 'PnlRow',
                      name: 'restruck_from' }}>restruck from</Term> {row.restruck_from}</span>}</td>
                  <td>{row.portfolio}</td>
                  <td>{row.agreement}</td>
                  <td>{row.client ?? ''}</td>
                  <td>{row.status && <Term of={{ answer: 'PnlRow', name: 'status' }}>{row.status}
                  </Term>}</td>
                  <td className="n">
                    {formatNumber(row.quantity_start)} → {formatNumber(row.quantity_end)}
                  </td>
                  {FIGURES.map((figure) => (
                    <Amount key={figure.key} value={row[figure.key] as number | null} kind="money"
                            absent={UNKNOWN} />))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        )}

        {answer.breaks.length > 0 && (
          <>
            <h3><Term of={{ answer: 'PnlView', name: 'breaks' }}>Breaks</Term></h3>
            <div className="tablewrap">
              <table className="data desk">
                <thead>
                  <tr>
                    {BREAK_HEADS.map(([name, head]) => (
                      <th key={name}><Term of={{ answer: 'Break', name }}>{head}</Term></th>))}
                  </tr>
                </thead>
                <tbody>
                  {answer.breaks.map((entry) => (
                    <tr key={`${entry.key}:${entry.reference}`}>
                      <td>{entry.reference}</td>
                      <td title={entry.instrument}>
                        {breakPosition(answer.rows, paper.positions, entry)}</td>
                      <td>{entry.value_date}</td>
                      <td className="n"><Money value={entry.determined} currency={entry.currency} /></td>
                      <td className="n"><Money value={entry.settled} currency={entry.asset} /></td>
                      <td className="n">{entry.difference === null ? (
                        <span className="hint"><Term of={{ answer: 'Break', name: 'difference' }}>
                          in another currency</Term></span>
                      ) : <Money value={entry.difference} currency={entry.currency} />}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {answer.explain && <Explained explain={answer.explain} currency={currency} />}
      </div>
    </div>
  );
}

/** Interactive ECharts P&L attribution waterfall: Carry -> top factor moves -> Residual -> Total. */
function PnlWaterfall({ explain, currency }: {
  explain: NonNullable<Pnl['explain']>; currency: string;
}) {
  const steps = useMemo(() => waterfallSteps(explain), [explain]);
  const option = useMemo(() => {
    const palette = chartPalette();
    return {
      animation: false,
      grid: { top: 18, right: 16, bottom: 52, left: 68 },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: { dataIndex: number }[]) => {
          const step = steps[params[0]?.dataIndex ?? 0];
          if (!step) return '';
          const signed = step.tone === 'neg' ? -step.value : step.tone === 'total' && step.base < 0 ? -step.value : step.value;
          return `${step.label}<br/><b>${formatNumber(signed, 'money')} ${currency}</b>`;
        },
      },
      xAxis: {
        type: 'category',
        data: steps.map((s) => s.label),
        axisLabel: { color: palette.text, fontSize: 11, interval: 0, rotate: steps.length > 5 ? 18 : 0 },
        axisLine: { lineStyle: { color: palette.axis } },
      },
      yAxis: {
        type: 'value',
        axisLabel: { color: palette.text, fontSize: 11 },
        splitLine: { lineStyle: { color: palette.axis } },
      },
      series: [
        {
          type: 'bar',
          stack: 'wf',
          silent: true,
          itemStyle: { color: 'transparent' },
          data: steps.map((s) => s.base),
        },
        {
          type: 'bar',
          stack: 'wf',
          barMaxWidth: 42,
          data: steps.map((s) => ({
            value: s.value,
            itemStyle: {
              color: s.tone === 'total' ? palette.accent : s.tone === 'pos' ? '#16a34a' : '#dc2626',
              borderRadius: [3, 3, 0, 0],
            },
          })),
        },
      ],
    };
  }, [steps, currency]);
  const ref = useChart(option);
  if (steps.length < 2) return null;
  return <div className="pnl-waterfall" ref={ref} />;
}

/** What the held positions made, taken apart: the carry, the market per risk factor off the
 * start's own sensitivities, and the residual neither explains. */
function Explained({ explain, currency }: { explain: NonNullable<Pnl['explain']>; currency: string }) {
  const share = residualShare(explain);
  return (
    <>
      <h3><Term of={{ answer: 'PnlView', name: 'explain' }}>Explain</Term></h3>
      <div className="stats">
        {explained(explain).map((line) => (
          <Stat key={line.label} label={line.label} value={line.value} currency={currency} />
        ))}
        <Stat label="Residual share" value={share === null ? null : 100 * share} kind="percent" />
      </div>
      <PnlWaterfall explain={explain} currency={currency} />
      <div className="hint">
        The carry is the start's book rolled to the end's day at the start's own quotes; the
        market is each risk factor's move times the start's sensitivity to it. Reserves are not
        carried.
      </div>
      {explain.note && <div className="banner">{explain.note}</div>}
      {explain.unknown.map((named) => (
        <div className="banner" key={named.what}>{named.what}</div>))}
      <div className="tablewrap">
        <table className="data desk">
          <thead>
            <tr>
              {FACTOR_HEADS.map(([name, head]) => (
                <th key={name}><Term of={{ answer: 'FactorMove', name }}>{head}</Term></th>))}
            </tr>
          </thead>
          <tbody>
            {explain.factors.map((row) => (
              <tr key={factorLabel(row)}>
                <td>{factorLabel(row)}</td>
                <Amount value={row.delta} kind="money" />
                {[row.start, row.end, row.move].map((value, at) => (
                  <Amount key={at} value={value} kind="plain" absent={UNKNOWN} />))}
                <Amount value={row.pnl} kind="money" absent={UNKNOWN} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
