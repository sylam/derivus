import { useState } from 'react';
import { tickBloomberg, tickMarket } from '../api';
import { DataTable } from '../components/DataTable';
import { Gated, Term } from '../components/Desk';
import { DescriptorPanel, EditableScalar } from '../components/FieldView';
import { Navigator } from '../components/Navigator';
import { Whose } from '../components/Whose';
import { factorFamily } from '../desk';
import {
  blockHint, heldBack, marketOf, runHeld, useApp, useQueued, written,
} from '../state';
import { isObject } from '../tokens';
import type { Descriptor, Schema, Section } from '../types';

/** A quote row's columns: a table declares them by name, a container by its sub-fields - the two
 * `Points` families declare the same row both ways. A container sub-field is the INSTRUMENT the
 * quote is a price for, structure rather than a column, and the row's `Descriptor` names it. */
const columnsOf = (declared: Descriptor) =>
  declared.col_names ?? Object.entries(declared.sub_fields ?? {})
    .filter(([, sub]) => sub.widget !== 'Container').map(([key]) => key);

/** One quote column's descriptor: a container declares its sub-field outright, and a table
 * publishes a rendering type per column, which names the same scalar form. */
function columnDescriptor(declared: Descriptor, column: string): Descriptor {
  const sub = declared.sub_fields?.[column];
  if (sub) return sub;
  const kind = (declared.sub_types?.[columnsOf(declared).indexOf(column)] ?? {}) as
    { type?: string };
  return {
    widget: kind.type === 'date' ? 'DatePicker' : kind.type === 'numeric' ? 'Float' : 'Text',
    description: column, value: null,
  };
}

/** The block's own quote ladder: the declared field whose ROW declares every value column. That
 * predicate is the engine's own (`quote_containers`), read off the store the service publishes
 * rather than spelled as a table name here. */
function quoteField(fields: Section | undefined, values: string[]) {
  return Object.entries(fields ?? {}).find(([, declared]) =>
    values.every((name) => columnsOf(declared).includes(name)));
}

/** One `Market Prices` block: the quote ladder under its declared columns with the VALUE columns
 * editable, and its family's declarations over the rest folded beneath. An edit posts the WHOLE
 * block back through the tick verb, which moves a quoted value, its two-way and its timestamp and
 * refuses a structural change by name; a refusal renders verbatim and a success re-reads the book. */
function MarketPriceBlock({ schema, name, block, live }: {
  schema: Schema; name: string; block: unknown; live: boolean;
}) {
  const { dispatch } = useApp();
  const fields = schema.MarketPrices.types[factorFamily(name)];
  const instrument = isObject(block) ? block['instrument'] : undefined;
  if (!fields || !isObject(instrument)) {
    return <DescriptorPanel title={name} values={isObject(block) ? block : { value: block }} />;
  }
  const quotes = quoteField(fields, schema.MarketPrices.values);
  const ladder = quotes && instrument[quotes[0]];
  const rows = Array.isArray(ladder) ? ladder as Record<string, unknown>[] : [];
  const columns = quotes ? columnsOf(quotes[1]) : [];
  const editable = new Set(live ? schema.MarketPrices.values : []);

  async function save(row: number, column: string, wire: unknown) {
    const next = JSON.parse(JSON.stringify(block)) as { instrument: Record<string, unknown> };
    (next.instrument[quotes![0]] as Record<string, unknown>[])[row][column] = wire;
    return written(dispatch, await tickMarket({ [name]: next }));
  }

  // the ladder is the page and the block's settings fold under it; the ladder is left out of the
  // settings' VALUES as well as their fields, or it renders a second time as JSON
  const unladdered = <T,>(record: Record<string, T>) =>
    Object.fromEntries(Object.entries(record).filter(([key]) => key !== quotes?.[0]));
  const settings = (
    <DescriptorPanel title={name} values={unladdered(instrument)} fields={unladdered(fields)} />
  );
  if (!rows.length) return settings;
  return (
    <>
      <section className="card">
        <h3>{name} —{' '}
          <Term of={{ store: 'MarketPrices', type: factorFamily(name), name: quotes![0] }} />
          {' '}({rows.length})</h3>
        <DataTable
          columns={columns} index={[]}
          data={rows.map((row) => columns.map((column) => row[column]))}
          cell={(r, c) => (editable.has(columns[c]) ? (
            <EditableScalar
              key={`${r}.${columns[c]}`} name={columns[c]}
              descriptor={columnDescriptor(quotes![1], columns[c])}
              value={rows[r][columns[c]]}
              onAmend={(column, wire) => save(r, column, wire)} />
          ) : undefined)} />
      </section>
      <details className="fold">
        <summary>settings</summary>
        {settings}
      </details>
    </>
  );
}

/** The terminal round trip as one button: a queued job, polled the way an execute is, its outcome
 * read off the run's own stats - held, disabled under what holds the seat from the queue.
 * Nothing here names a pair - the scope defaults to the desk's. */
function BloombergTick() {
  const { state, dispatch } = useApp();
  const [outcome, setOutcome] = useState<Record<string, unknown> | null>(null);
  const asking = useQueued<void, Record<string, unknown> | undefined>(tickBloomberg, 'Bloomberg',
                                                                      (answer) => {
    setOutcome(answer ?? {});
    written(dispatch, { written: true }).catch(() => undefined);
  });
  const tick = () => {
    setOutcome(null);
    asking.start();
  };

  const named = (key: string) => (outcome?.[key] ?? []) as string[];
  const status = asking.run?.status ?? (asking.error ? 'error' : outcome && 'done');
  return (
    <>
      <div className="statusrow">
        <Gated hold={runHeld(state)}>
          <button className="ghost" onClick={tick} disabled={!!asking.run}>
            <Term of={{ act: 'terminal_tick' }}>tick from Bloomberg</Term>
          </button>
        </Gated>
        {status && (
          <span className={`chip ${status === 'done' ? 'done'
            : status === 'error' ? 'error' : 'running'}`}>{status}</span>
        )}
        {asking.run?.progress && <span className="mono">{asking.run.progress.note}</span>}
        {['installed', 'updated', 'new_factors'].map((key) => named(key).length > 0 && (
          <span key={key} className="chip on">{key}: {named(key).join(', ')}</span>
        ))}
      </div>
      {[...named('refused'), ...(asking.error ? [asking.error] : [])].map((message, i) => (
        <div key={i} className="error-box">{message}</div>
      ))}
    </>
  );
}

/** The quotes half of the market data: every `Market Prices` block of the market the book prices
 * on, filed under its family and marked whose it is, its values editable over the live book - an
 * edit to a file's block landing on the block - and one button that fetches the desk's own; where
 * the seat may not mark, that button disabled under what it needs. */
export function MarketPricesView() {
  const { state } = useApp();
  const { doc, schema } = state;
  const market = marketOf(state);
  if (!doc || !schema || !market) return null;

  const blocks = market['Market Prices'] ?? {};
  // a seat held from writing the blocks is told why they read only, where the tick would stand
  const held = heldBack(state, 'market_tick');
  const live = state.source?.kind === 'book' && !held;

  return (
    <Navigator
      screen="prices"
      head={<Gated hold={held ?? heldBack(state, 'terminal_tick')}><BloombergTick /></Gated>}
      empty="this book quotes nothing"
      pages={Object.keys(blocks).sort().map((name) => {
        const [family, ...rest] = name.split('.');
        return {
          id: name, folder: family, label: rest.join('.') || family,
          hint: blockHint(doc, ['Market Prices', name]),
          content: <>
            <div className="pager"><Whose path={['Market Prices', name]} /></div>
            <MarketPriceBlock schema={schema} name={name} block={blocks[name]} live={live} />
          </>,
        };
      })} />
  );
}
