import { useState } from 'react';
import { failure, getBookStatus, postValidate } from '../api';
import { tradesText } from '../desk';
import { clockOf, runHeld, useApp, useRead } from '../state';
import { Gated } from './Desk';

/** The one-line read on the loaded document: on the live book its trades and the netting sets they
 * sit in as `GET /book/status` and the tools count them, the engine's parse by type behind it, and
 * on a file that parse alone; both halves of the factor
 * universe, the calculation, the queue's cost class - `/describe`'s answer, which App refreshes
 * whenever the document moves. Validate on demand - admitted as a what-if is, so held where a run
 * is (`runHeld`), a refusal said in its place - messages verbatim: they are the engine's own
 * words and reformatting them would put a second author between the engine and the reader. A file
 * the book names that does not read on this box fails the job whole, so it is named first, with
 * the way to the card that maps it. */
export function JobHeader() {
  const { state, dispatch } = useApp();
  const { doc, describe, validate } = state;
  // a refusal is the document's it was asked of, and leaves when the document moves
  const [asked, setRefused] = useState<{ of: typeof doc; said: string } | null>(null);
  const live = state.source?.kind === 'book';
  const status = useRead(live ? getBookStatus : null, [clockOf(state)]);
  if (!doc) return null;
  const refused = asked?.of === doc ? asked.said : null;

  const parsed = describe
    && Object.entries(describe.deals).map(([t, n]) => `${n} ${t}`).join(', ');
  const unread = state.paths.data?.named.filter((named) => named.unread) ?? [];

  return (
    <div className="jobbar">
      {unread.length > 0 && (
        <span className="bad">
          not read on this box: {unread.map((named) => named.name).join(', ')}{' '}
          <button className="ghost" onClick={() => dispatch({ type: 'TAB', tab: 'settings' })}>
            map in Settings
          </button>
        </span>
      )}
      {live && status.data && (
        <span title={parsed ? `the engine parsed ${parsed}` : undefined}>
          {tradesText(status.data)}</span>
      )}
      {describe && (
        <>
          {!live && <span className="hint">parsed {parsed}</span>}
          <span><b>{describe.factors.resolved.length}</b> factors resolved</span>
          {describe.factors.missing.length > 0 && (
            <span className="bad"><b>{describe.factors.missing.length}</b> missing:{' '}
              {describe.factors.missing.join(', ')}</span>
          )}
          <span>calc <b>{String(describe.calculation.Object ?? '')}</b></span>
          {describe.cost && (
            <span title={describe.cost.basis}>
              cost class <b>{describe.cost.class}</b> · est <b>{describe.cost.estimate}</b>
            </span>
          )}
        </>
      )}
      <Gated hold={runHeld(state)}>
        <button
          className="ghost"
          onClick={async () => {
            setRefused(null);
            try {
              dispatch({ type: 'VALIDATED', validate: await postValidate(doc) });
            } catch (error) {
              setRefused({ of: doc, said: failure(error).error });
            }
          }}
        >
          validate
        </button>
      </Gated>
      {refused && <span className="bad">not validated: {refused}</span>}
      {validate && !refused && (
        Object.keys(validate.deals).length === 0 && validate.factors.length === 0
          && validate.calculation.length === 0
          ? <span style={{ color: 'var(--good)' }}>✓ validates clean</span>
          : <span className="bad">
              {validate.calculation.length > 0 && `calculation: ${validate.calculation.join('; ')} · `}
              {Object.entries(validate.deals).map(([ref, messages]) =>
                `${ref}: ${messages.join('; ')}`).join(' · ')}
              {validate.factors.length > 0 && ` · no market data: ${validate.factors.join(', ')}`}
            </span>
      )}
    </div>
  );
}
