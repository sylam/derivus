import type { ReactNode } from 'react';
import { stampText } from '../desk';
import { axisText, label } from '../tokens';

/** Runs of equal adjacent values, for the top row of a two-level header. */
function runs(values: string[]): { text: string; span: number }[] {
  const out: { text: string; span: number }[] = [];
  for (const text of values) {
    const last = out[out.length - 1];
    if (last && last.text === text) last.span += 1;
    else out.push({ text, span: 1 });
  }
  return out;
}

/** A number reads as its column names it - an expiry or a tenor as one, a date column's day as its
 * date, an amount in cents where its column is `cents` - and a stamp as every time on screen reads
 * (`stampText`), each with the stated value its hover. */
function Cell({ value, column, cents }: { value: unknown; column: unknown; cents: boolean }) {
  if (value === null || value === undefined) return <td className="n">—</td>;
  if (typeof value === 'number') {
    const name = label(Array.isArray(column) ? column[column.length - 1] : column);
    return (
      <td className="n" title={String(value)}>
        {axisText(name, value, cents ? 'money' : 'plain')}</td>
    );
  }
  const stated = label(value);
  const read = stampText(stated);
  return <td title={read === stated ? undefined : stated}>{read}</td>;
}

/** Any frame the wire carries: `columns` may be plain labels or same-length tuples (a MultiIndex
 * renders as a two-row header), `index` labels the leading column when present, and a row may be
 * a plain scalar (a serialised vector). `cell` replaces one cell's content by (row, column) -
 * which is what makes a quote ladder's value columns editable without a second table renderer -
 * and `head` a one-level header's, where a column is a declared one a reader names in words. */
export function DataTable({ columns, index, data, cell, head }: {
  columns: unknown[]; index: unknown[]; data: unknown[];
  cell?: (row: number, column: number) => ReactNode | undefined;
  head?: (column: number) => ReactNode;
}) {
  const twoLevel = columns.length > 0 &&
    columns.every((c) => Array.isArray(c) && c.length >= 2);
  const hasIndex = index.length > 0;
  const rows = data.map((row) => (Array.isArray(row) ? row : [row]));
  const replaced = rows.map((row, r) => row.map((_, c) => cell?.(r, c)));
  // a column holding an amount in the thousands reads every value in cents, its decimals in line
  const cents = (rows[0] ?? []).map((_, c) => rows.some((row) => {
    const value = row[c];
    return typeof value === 'number' && Math.abs(value) >= 1000;
  }));
  // a heading sits over its numbers, which are set right; a replaced cell sets its own
  const side = (c: number) =>
    (typeof rows[0]?.[c] === 'number' && replaced[0][c] === undefined ? 'n' : undefined);

  return (
    <div className="tablewrap">
      <table className="data">
        <thead>
          {twoLevel ? (
            <>
              <tr>
                {hasIndex && <th />}
                {runs(columns.map((c) => label((c as unknown[])[0]))).map((run, i) => (
                  <th key={i} colSpan={run.span}>{run.text}</th>
                ))}
              </tr>
              <tr>
                {hasIndex && <th />}
                {columns.map((c, i) => (
                  <th key={i} className={side(i)}>{label((c as unknown[]).slice(1))}</th>
                ))}
              </tr>
            </>
          ) : (
            <tr>
              {hasIndex && <th />}
              {columns.map((c, i) => (
                <th key={i} className={side(i)}>{head ? head(i) : label(c)}</th>))}
            </tr>
          )}
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r}>
              {hasIndex && <td>{label(index[r])}</td>}
              {row.map((value, c) => (replaced[r][c] === undefined
                ? <Cell key={c} value={value} column={columns[c]} cents={cents[c]} />
                : <td key={c}>{replaced[r][c]}</td>))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
