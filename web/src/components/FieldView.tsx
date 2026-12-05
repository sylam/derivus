import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { failure } from '../api';
import { factorNames } from '../desk';
import { splitDefaults } from '../route';
import { declared, marketOf, useApp, type TermOf } from '../state';
import {
  SUPPORT_ROW, blankShape, choiceText, currencyOf, curveOf, defaultText, editRaw, encodeScalar,
  fieldName, formatNumber, inputType, isBlank, isEditableScalar, isObject, isScalarToken, kindOf,
  label,
  modelRoutes, offsetText, onScreen, owed, sharedSections, shownValue, token, ungrouped,
} from '../tokens';
import type { Descriptor, Schema, Section } from '../types';
import { curvePoints, quotesNormal } from '../vols';
import { CurveChart } from './CurveChart';
import { DataTable } from './DataTable';
import { Gated, Term } from './Desk';
import { JsonView } from './JsonView';
import { VolSurface } from './VolSurface';

/** One field, read-only, dispatched on the VALUE first and the descriptor second. The value is
 * authoritative: a document may carry a key the schema does not declare, and a viewer that hides
 * such a key is a viewer nobody can trust. The descriptor refines - table columns, dropdown
 * hints, formatting - and its absence only ever downgrades to the JSON fallback, never to
 * nothing. A `.Curve` branches on ROW ARITY, because the widget token folds Surface and Space;
 * `normal` is a surface of absolute normal vols; `term` is a table's declaration, heading it. */
export function FieldView({ value, descriptor, normal, term }: {
  value: unknown; descriptor?: Descriptor; normal?: boolean; term?: TermOf;
}) {
  const head = headsOf(descriptor?.col_names ?? [], term);
  // --- wire tokens ---
  const curve = curveOf(value);
  if (curve) {
    const arity = curve.data[0]?.length ?? 0;
    if (arity === 2) {
      // the points the curve states beside its line, so a number can be read and checked
      const { heads, rows } = curvePoints(curve.data, descriptor?.description);
      return (
        <div className="curveread">
          <CurveChart data={curve.data} description={descriptor?.description} />
          <div className="points">
            <table className="data">
              <thead><tr><th>{heads[0]}</th><th className="n">{heads[1]}</th></tr></thead>
              <tbody>{rows.map(([x, y], at) => (
                <tr key={at}><td>{x}</td><td className="n num">{y}</td></tr>))}</tbody>
            </table>
          </div>
        </div>
      );
    }
    if (arity === 3 || arity === 4) {
      return <VolSurface data={curve.data} descriptor={descriptor} normal={normal} />;
    }
    return <JsonView value={value} />;
  }
  if (isScalarToken(value)) return <span className="num">{label(value)}</span>;
  const grid = token(value, '.Grid');
  if (Array.isArray(grid)) {
    return <span className="num">{grid.map(offsetText).join(' ')}</span>;
  }
  for (const list of ['.DateList', '.DateEqualList'] as const) {
    const rows = token(value, list);
    if (Array.isArray(rows)) {
      return <DataTable columns={descriptor?.col_names ?? []} index={[]} data={rows} head={head} />;
    }
  }
  const support = token(value, '.CreditSupportList');
  if (Array.isArray(support)) {
    return (
      <>
        <DataTable columns={descriptor?.col_names ?? []} index={[]} data={support} head={head} />
        <div className="hint">{SUPPORT_ROW}</div>
      </>
    );
  }
  // 'null' is the wire blank of every table, what a table widget writes for an empty one
  if (value === 'null' && descriptor?.widget === 'Table') {
    return <DataTable columns={descriptor.col_names ?? []} index={[]} data={[]} head={head} />;
  }
  // the process each factor type is simulated with, as the legacy notebook's table read it
  const routes = modelRoutes(value);
  if (routes) {
    return <DataTable columns={['Risk_Factor.Stochastic_Process', 'Where', 'Equals']} index={[]}
                      data={routes.map((rule) => [`${rule.factor}.${rule.method}`, rule.where,
                                                  rule.equals])} />;
  }
  const descriptorToken = token(value, '.Descriptor');
  if (descriptorToken !== undefined) return <span className="num">{String(descriptorToken)}</span>;
  const deal = token(value, '.Deal');
  if (isObject(deal)) return <JsonView value={deal} />;
  if (isObject(value) && Object.keys(value).some((key) => key.startsWith('.'))) {
    return <JsonView value={value} />; // an unknown token must still be visible
  }

  // --- plain shapes, refined by the descriptor ---
  if (Array.isArray(value)) {
    if (descriptor?.widget === 'Table' || value.every((row) => Array.isArray(row))) {
      const names = descriptor?.col_names ?? [];
      // a declared table's rows travel as dicts, and the declared column ORDER is what makes one
      // a row: a quote ladder reads as its own columns rather than as JSON
      const rows = names.length > 0 && value.every(isObject)
        ? value.map((row) => names.map((name) => (row as Record<string, unknown>)[name]))
        : value;
      return <DataTable columns={names} index={[]} data={rows} head={head} />;
    }
    return <JsonView value={value} />;
  }
  if (isObject(value)) return <JsonView value={value} />;

  // --- scalars ---
  if (isBlank(value) || blankShape(descriptor, value)) {
    return <span className="hint">—</span>;
  }
  if (typeof value === 'boolean') return <span>{value ? '✓ true' : '✗ false'}</span>;
  if (typeof value === 'number') {
    return (
      <span className="num" title={String(value)}>{formatNumber(value, kindOf(descriptor))}</span>
    );
  }
  return (
    <span>
      {String(value)}
      {descriptor?.values && descriptor.values.length > 1 && (
        <span className="hint">({descriptor.values.map(choiceText).join(' | ')})</span>
      )}
    </span>
  );
}

/** Save one field's wire value; resolves to refusal messages, or null on success. */
export type AmendField = (key: string, wireValue: unknown) => Promise<string[] | null>;

/** A number a field holds turned onto the axis a desk reads it on, and - its own inverse - a figure
 * typed there turned back to the one the field holds. */
export type Turn = (value: number) => number;

/** One card of labelled fields: declared descriptors in declaration order with the document's
 * values over them, then every UNDECLARED key of the value dict - visible, marked, at the end.
 * With `onAmend`, declared SCALAR fields grow inputs (shapes and tables stay read-only), and a
 * container's own scalars edit THROUGH the container: the amendment names the container and
 * carries it whole, its other keys standing, because an amendment merges top-level keys and a
 * container is one of them. `editable` narrows WHICH declared fields may edit - the market view
 * passes the bind='value' test, so structure stays read-only where the engine says it must.
 * `aside` is what a top-level field's label carries beside it - whose the entry is. `ask` is
 * what filing an edit does, where that is more than a save: a changed field asks it first.
 * `tables` edits a table too, a cell at a time; `currency` reads the currency an amount's
 * description names, a container's children reading their deal's. `beside` is what a top-level
 * field's value carries beside it - how a desk reads it, given what its input holds - and `turned`
 * the axis a top-level level is shown, typed and filed on (`Turn`). `of` is what the fields are
 * declared as -
 * a type of a store, or an answer - each label, a container's own fields' under it (`under`, the
 * dotted path above them), its field's name in plain words with its sentence behind `Term`.
 * `filled` is what a field the service fills, by its dotted path, says in place of an input. */
export function DescriptorPanel({ title, fields, values, onAmend, editable, aside, beside, ask,
                                  tables, currency, of, under = '', filled, turned }: {
  title: ReactNode;
  fields?: Record<string, Descriptor>;
  values: Record<string, unknown>;
  onAmend?: AmendField;
  editable?: (key: string, descriptor: Descriptor) => boolean;
  aside?: (key: string) => ReactNode;
  beside?: (key: string, typed: string | null) => ReactNode;
  ask?: string;
  tables?: boolean;
  currency?: (description: string) => string | undefined;
  of?: { store: string; type: string } | { answer: string };
  under?: string;
  filled?: Record<string, ReactNode>;
  turned?: (key: string) => Turn | undefined;
}) {
  const termOf = (key: string): TermOf | undefined => of && { ...of, name: under + key };
  const declared = Object.entries(fields ?? {});
  // a key nothing declares holding nothing states nothing, as a routing that routes nothing is not
  // drawn (`sectionAs`): a bootstrapped vol block's empty legacy `Property_Aliases` among them
  const undeclared = Object.keys(values)
    .filter((key) => !(fields ?? {})[key] && values[key] !== null && values[key] !== undefined);
  const { primary, defaults } = splitDefaults(declared, values, isBlank);
  if (!primary.length && !defaults.length && !undeclared.length) return null;
  const inCurrency = currency ?? ((description: string) => currencyOf(
    description, [...declared.map(([key]) => key), ...undeclared],
    (key) => values[key] ?? fields?.[key]?.value));

  const renderEntry = (key: string, descriptor: Descriptor | undefined) => {
    const value = shownValue(values[key], descriptor);
    // a container's children are stated only where it states them
    const whole = isObject(values[key]) ? values[key] as Record<string, unknown> : {};
    return descriptor?.widget === 'Container' ? (
      <div key={key} style={{ gridColumn: '1 / -1' }}>
        <DescriptorPanel
          title={<>
            <Labelled name={key} descriptor={descriptor} term={termOf(key)} />
            {!descriptor.required && values[key] === undefined ? ' · default' : ''}</>}
          fields={descriptor?.sub_fields} of={of} under={`${under}${key}.`}
          values={whole} editable={editable} ask={ask} tables={tables} currency={inCurrency}
          filled={filled}
          onAmend={onAmend && (!editable || editable(key, descriptor!))
            ? (field, wire) => onAmend(key, { ...whole, [field]: wire }) : undefined}
        />
      </div>
    ) : (
      <FieldRow key={key} name={key} descriptor={descriptor} value={value}
                term={descriptor && termOf(key)} stated={!isBlank(values[key])}
                declared={!!descriptor || !undeclared.includes(key)} tables={tables}
                currency={descriptor && inCurrency(descriptor.description)}
                onAmend={onAmend && !filled?.[under + key]
                  && (!descriptor || !editable || editable(key, descriptor))
                  ? onAmend : undefined} aside={aside?.(key)}
                beside={beside && ((typed) => beside(key, typed))} turn={turned?.(key)}
                filled={filled?.[under + key]}
                normal={quotesNormal(fields, values)} ask={ask} />
    );
  };

  const preview = defaults.slice(0, 3).map(([key, desc]) =>
    `${fieldName(key)}: ${defaultText(desc) || '—'}`).join(' · ');

  return (
    <section className="card">
      <h3>{title}</h3>
      {primary.length > 0 && (
        <div className="fields">
          {primary.map(([key, descriptor]) => renderEntry(key, descriptor))}
        </div>
      )}
      {defaults.length > 0 && (
        <details className="defaults-fold">
          <summary>
            <b>{defaults.length} at default</b>
            {preview && <span className="hint"> ({preview}{defaults.length > 3 ? ' …' : ''})</span>}
          </summary>
          <div className="fields">
            {defaults.map(([key, descriptor]) => renderEntry(key, descriptor))}
          </div>
        </details>
      )}
      {undeclared.length > 0 && (
        <div className="fields undeclared-footer">
          {undeclared.map((key) => renderEntry(key, undefined))}
        </div>
      )}
    </section>
  );
}

/** A deal as its type declares it: a card per section holding what a screen shows - its `own`
 * alone, the sections every type shares left out - each label its field's declaration (`Term`),
 * then every key no section covers, the viewer's honesty panel; a type nobody declared is one card
 * whole. `cut` narrows a section's fields, and `hold` - what holds the seat from amending - holds
 * every input (`Gated`). */
export function DealPanels({ deal, schema, own, cut = (fields) => fields, hold, onAmend,
                             ...panel }: {
  deal: Record<string, unknown>; schema: Schema | null; own?: boolean;
  cut?: (fields: Section) => Section; hold?: string | null;
  onAmend?: AmendField; ask?: string; tables?: boolean;
  beside?: (key: string, typed: string | null) => ReactNode;
  filled?: Record<string, ReactNode>;
  turned?: (key: string) => Turn | undefined;
}) {
  const object = String(deal.Object ?? '?');
  const sections = schema?.Instrument.types[object];
  if (!schema || !sections) {
    return <DescriptorPanel title={`${object} (undeclared type)`} values={deal} />;
  }
  const shared = own ? sharedSections(schema.Instrument.types) : [];
  const inSection = (section: string) => schema.Instrument.sections[section] ?? {};
  const extra = Object.fromEntries(Object.entries(deal)
    .filter(([key]) => !sections.some((section) => key in inSection(section))));
  return (
    <Gated hold={hold ?? null}>
      {sections.filter((section) => !shared.includes(section)).map((section) => {
        const { fields, values } = onScreen(inSection(section), deal);
        return (
          <DescriptorPanel key={section} title={schema.Instrument.titles?.[section] ?? section}
                           fields={cut(fields)} values={values} onAmend={onAmend}
                           of={{ store: 'Instrument', type: object }} {...panel} />
        );
      })}
      <DescriptorPanel title="Fields the engine does not know" values={extra} />
    </Gated>
  );
}

/** A field's label: its name in plain words, its declared sentence behind `Term` where `term`
 * names its declaration - with its link to the documentation - else its descriptor's on the hover.
 * The sentence is never the label. */
function Labelled({ name, descriptor, term }: {
  name: string; descriptor?: Descriptor; term?: TermOf;
}) {
  const { schema } = useApp().state;
  return term && declared(schema, term).says !== null ? <Term of={term}>{fieldName(name)}</Term>
    : <span title={descriptor?.description}>{fieldName(name)}</span>;
}

/** `stated` is whether the DOCUMENT says this key, which is not whether the row has a value: a
 * field that must be stated and is not says so, in red, which is the difference between a term the
 * author wrote and a placeholder standing in for one - and only while its input holds nothing
 * (`owed`), so a field typed in stops saying it before it is saved. A `null` or a blank is what a form
 * round-trips for nothing, so it is not a statement here either - which is what the engine's own
 * booking verdict says. A field not `required` left unstated reads as its declared default,
 * lighter, its hint saying so with the value (`defaultText`); `currency` is the amount's. Its label
 * is `term`'s where one names its declaration, the sentence on it. */
function FieldRow({ name, descriptor, value, stated, declared, onAmend, aside, beside, normal, ask,
                    tables, currency, term, filled, turn }: {
  name: string; descriptor?: Descriptor; value: unknown; stated?: boolean; declared: boolean;
  onAmend?: AmendField; aside?: ReactNode; beside?: (typed: string | null) => ReactNode;
  normal?: boolean; ask?: string; tables?: boolean; currency?: string; term?: TermOf;
  filled?: ReactNode; turn?: Turn;
}) {
  const editable = onAmend !== undefined && descriptor !== undefined &&
    isEditableScalar(descriptor, value);
  const atDefault = descriptor !== undefined && !descriptor.required && !stated;
  // what the field's input holds, null where it has none
  const [typed, setTyped] = useState<string | null>(null);
  return (
    <>
      <div className="k">
        <Labelled name={name} descriptor={descriptor} term={term} />
        {owed(descriptor, !!stated, editable ? typed : null) && (
          filled ? <> {filled}</> : <> <span className="required">must be stated</span></>)}
        {currency && <> <span className="chip">{currency}</span></>}
        {atDefault && <> <span className="hint">{defaultText(descriptor!)}</span></>}
        {!declared && <> <span className="hint">(the engine has no such field)</span></>}
        {aside}
      </div>
      <div className={atDefault ? 'v atdefault' : 'v'}>
        {tables && onAmend && descriptor?.widget === 'Table'
          ? <TableEdit name={name} declared={descriptor} value={value} onAmend={onAmend}
                       term={term} />
          : editable
            ? <EditableScalar name={name} descriptor={descriptor!} value={value} onAmend={onAmend!}
                              ask={ask} onRaw={setTyped} turn={turn} />
            : <FieldView value={value} descriptor={descriptor} normal={normal} term={term} />}
        {beside?.(editable ? typed : null)}
      </div>
    </>
  );
}

/** A table's column heads where `term` names its declaration in a store: each column's name in
 * plain words, its declared sentence behind `Term`, as a market table heads its quotes. */
function headsOf(columns: string[], term?: TermOf): ((c: number) => ReactNode) | undefined {
  return term && 'store' in term ? (c) => (
    <Term of={{ ...term, name: `${term.name}.${columns[c]}` }}>{fieldName(columns[c])}</Term>)
    : undefined;
}

/** One table edited a cell at a time - a credit support list or a list of collateral - its
 * columns and their forms the declaration's own, headed by `term`'s (`headsOf`), a row added blank
 * and the last one dropped. */
function TableEdit({ name, declared, value, onAmend, term }: {
  name: string; declared: Descriptor; value: unknown; onAmend: AmendField; term?: TermOf;
}) {
  const columns = declared.col_names ?? [];
  const support = declared.obj === 'CreditSupportList';
  const forms = support ? ['Integer', 'Float'] : (declared.obj ?? []) as string[];
  const rows: unknown[][] = support
    ? (token(value, '.CreditSupportList') ?? []) as unknown[][]
    : (Array.isArray(value) ? value : []).map((row) => columns.map(
      (column) => (row as Record<string, unknown>)[column]));
  const file = (next: unknown[][]) => onAmend(name, support
    ? { '.CreditSupportList': next }
    : next.map((row) => Object.fromEntries(columns.map((column, at) => [column, row[at]]))));
  const cell = (form: string, column: string): Descriptor => ({
    widget: ['Float', 'Percent'].includes(form) ? 'Float' : form === 'Integer' ? 'Integer' : 'Text',
    obj: form, description: column, value: null,
    factors: (declared.factors as Record<string, string[]> | undefined)?.[column],
  });
  return (
    <div>
      <DataTable columns={columns} index={[]} data={rows} head={headsOf(columns, term)}
                 cell={(r, c) => (
        <EditableScalar name={columns[c]} descriptor={cell(forms[c], columns[c])} value={rows[r][c]}
                        label={`${fieldName(name.split('.').pop()!)}, ${fieldName(columns[c])}, `
                          + `row ${r + 1}`}
                        onAmend={(_, edited) => file(rows.map((row, at) => (at === r
                          ? row.map((held, column) => (column === c ? edited : held)) : row)))} />
      )} />
      {support && <div className="hint">{SUPPORT_ROW}</div>}
      <div className="statusrow">
        <button className="ghost" onClick={() => void file([...rows, columns.map(() => null)])}>
          add a row
        </button>
        {rows.length > 0 && (
          <button className="ghost" onClick={() => void file(rows.slice(0, -1))}>
            drop the last row
          </button>
        )}
      </div>
    </div>
  );
}

/** One scalar input, saved on Enter or on leaving it where its VALUE changed - `2000000.00` over
 * `2000000` is no change - and with `ask` only on the confirm beside the input, the control that
 * files it first and the sentence after it, declining restoring the value held. A save refreshes the book and the effect below re-syncs: the file is the truth. A
 * refusal renders verbatim over the value that stands, until the next edit. A field naming price
 * factors offers the market's of its types, and takes a name typed; `onRaw` hears what it holds.
 * Its accessible label is its field's name (`fieldName`), or `label` where a cell says more.
 * With `turn` a number shows and takes the figure on a desk's axis and files the field's own.
 * Exported because a quote ladder's value cells are the same input. */
export function EditableScalar({ name, descriptor, value, onAmend, ask, onRaw, label, turn }: {
  name: string; descriptor: Descriptor; value: unknown; onAmend: AmendField; ask?: string;
  onRaw?: (raw: string) => void; label?: string; turn?: Turn;
}) {
  const offered = factorNames(descriptor, marketOf(useApp().state));
  const list = useId();
  const incoming = editRaw(turn && typeof value === 'number' ? turn(value) : value);
  const [raw, setRaw] = useState(incoming);
  const [refused, setRefused] = useState<string[] | null>(null);
  const [saving, setSaving] = useState(false);
  const [asking, setAsking] = useState(false);
  const [editing, setEditing] = useState(false);
  // a ref, not state: the blur a browser fires on an input disabled mid-save reads it current
  const filing = useRef(false);
  useEffect(() => { setRaw(incoming); setRefused(null); setAsking(false); }, [incoming]);
  useEffect(() => onRaw?.(raw), [raw]);

  const numeric = ['Float', 'Integer'].includes(descriptor.widget)
    || descriptor.obj === 'Percent' || descriptor.obj === 'Basis';
  const wire = (text: string) => JSON.stringify(encodeScalar(descriptor, text));
  const restore = () => { setRaw(incoming); setAsking(false); };
  // a refused value goes back to the one standing, the refusal kept beside it
  const refuse = (said: string[] | null) => { if (said) restore(); setRefused(said); };
  const edit = (text: string) => { setRaw(text); setRefused(null); };

  function commit(typed: string) {
    const text = numeric ? ungrouped(typed.trim()) : typed;
    if (numeric && text !== '' && !isFinite(Number(text))) {
      refuse([`${text} is not a number: write it with a decimal point, as 1234.5 or 1,234.5`]);
    } else if (wire(text) === wire(incoming)) restore();
    else if (ask) setAsking(true);
    else void save(text);
  }

  async function save(text: string) {
    if (filing.current) return;
    filing.current = true;
    setAsking(false);
    setSaving(true);
    try {
      refuse(await onAmend(name, turn && text.trim() !== ''
        ? turn(Number(ungrouped(text.trim()))) : encodeScalar(descriptor, text)));
    } catch (error) {
      refuse([failure(error).error]);
    } finally {
      filing.current = false;
      setSaving(false);
    }
  }

  const suffix = descriptor.obj === 'Percent' ? ' %' : descriptor.obj === 'Basis' ? ' bp' : '';
  const named = label ?? fieldName(name);
  let input;
  if (descriptor.widget === 'Dropdown') {
    input = (
      <select value={raw} disabled={saving} aria-label={named}
              onChange={(e) => { edit(e.target.value); commit(e.target.value); }}>
        {/* what the block states where it is no option - blank where a required menu is unset */}
        {!(descriptor.values ?? []).includes(raw) && <option value={raw}>{raw}</option>}
        {(descriptor.values ?? []).map((option) => (
          <option key={option} value={option}>{choiceText(option)}</option>))}
      </select>
    );
  } else if (descriptor.widget === 'Checkbox') {
    input = (
      <input type="checkbox" checked={raw === 'true'} disabled={saving} aria-label={named}
             onChange={(e) => { edit(String(e.target.checked));
                                commit(String(e.target.checked)); }} />
    );
  } else {
    // a number reads as the desk reads one until it is edited, and then as the exact value
    const shown = numeric && !editing && raw === incoming && raw !== ''
      ? formatNumber(Number(raw), descriptor.sized ? 'money' : 'plain') : raw;
    input = (
      <input
        type={inputType(descriptor, incoming, editing)}
        list={offered.length ? list : undefined}
        inputMode={numeric ? 'decimal' : undefined} value={shown} disabled={saving}
        aria-label={named}
        onFocus={() => setEditing(true)}
        onChange={(e) => edit(e.target.value)}
        onBlur={() => { setEditing(false); commit(raw); }}
        onKeyDown={(e) => { if (e.key === 'Enter') commit(raw); }}
      />
    );
  }
  return (
    <span className="editcell">
      {input}{suffix && <span className="hint">{suffix}</span>}
      {offered.length > 0 && (
        <datalist id={list}>
          {offered.map((option) => <option key={option} value={option} />)}
        </datalist>
      )}
      {saving && <span className="hint">saving…</span>}
      {asking && (
        <span className="asks">
          <button className="primary" onClick={() => void save(raw)}>file it</button>
          <button className="ghost" onClick={restore}>keep it as it was</button>
          <span>{ask}</span>
        </span>
      )}
      {refused && refused.map((message, i) => (
        <span key={i} className="refusal">{message}</span>
      ))}
    </span>
  );
}
