import { Fragment, useEffect, useState, type ReactNode } from 'react';
import { SEAT, TOKEN, failure, getBookReconcile, getWorklist, stored } from '../api';
import { stampText } from '../desk';
import { positionId } from '../positions';
import {
  divergences, reconcileAt, reconcileVerdict, wantsReconcile, wantsWorklist, worklistAt,
  worklistLine,
} from '../spine';
import { grantsRead, noneShown, opened, spineOf, unread, useApp } from '../state';
import { isScalarToken } from '../tokens';
import { movedTerms } from '../trade';
import type { ActivityRow, Moved, Reconcile } from '../types';
import { Term } from './Desk';
import { FieldView } from './FieldView';

/** Where the book FILE stands against the record, in the app frame beside the book's own header.
 *
 * Nothing at all when the two agree or when this desk records nothing - a banner that said `clean`
 * on every screen would be a banner nobody reads. `behind` is a lag the next write closes;
 * `drifted` is the two disagreeing about a trade, which no beat of the poll will close. A book day
 * moved past what the record carried is one line above it, in the service's own sentence.
 */
export function ReconcileBanner() {
  const { state, dispatch } = useApp();
  const [open, setOpen] = useState(false);
  const spine = spineOf(state);
  const { reconcile, reconciledAt } = state.record;
  const verdict = reconcileVerdict(spine, reconcile);
  const etag = state.source?.kind === 'book' ? state.source.etag : null;
  const at = reconcileAt(spine, etag);

  // WHAT the two disagree about costs a fold at the head: asked where the record's head or the
  // FILE moved under the answer in hand - a declaration among them - and never on the beat
  useEffect(() => {
    if (!wantsReconcile(spine, reconciledAt, etag)) return;
    let live = true;
    getBookReconcile()
      .then((answer) => { if (live) dispatch({ type: 'RECONCILED', reconcile: answer, at }); })
      .catch(() => undefined);
    return () => { live = false; };
    // where the answer in hand was read is not a dependency: it moves BECAUSE of this fetch
  }, [at, dispatch]);

  const uncarried = spine?.uncarried
    ? <div className="recordbar drifted"><span>{spine.uncarried}</span></div> : null;
  if (verdict.state === 'none' || verdict.state === 'clean') return uncarried;

  return (
    <>
      {uncarried}
      <div className={`recordbar ${verdict.state}`}>
        <span>{verdict.line}</span>
        {reconcile && verdict.state === 'drifted' && (
          <button className="ghost" onClick={() => setOpen(!open)}>
            {open ? 'hide' : 'show'} which, and what to do
          </button>
        )}
        <span className="spacer" />
        <span className="mono">file pinned at LSN {spine?.lsn ?? '—'}</span>
        {open && reconcile && <Divergences reconcile={reconcile} />}
      </div>
    </>
  );
}

/** What waits on this seat, beside the reconcile banner, read ONCE for every screen that counts
 * it: the lists the service declares, read off what stands, so a row leaves the moment its fact
 * lands, held in the store
 * and asked again where the record's head or the seat moved (`wantsWorklist`), never on the beat
 * or the file alone - the answer compiles the diary. Nothing at all where nothing waits; a read
 * that failed says so. A row opens where it is cleared - the Back Office, the P&L, the trade. */
export function WorklistBanner() {
  const { state, dispatch } = useApp();
  const [open, setOpen] = useState(false);
  const spine = spineOf(state);
  const { worklist, worklistAt: heldAt, worklistError } = state.record;
  const at = worklistAt(spine, state.seat);

  useEffect(() => {
    if (!wantsWorklist(spine, state.seat, heldAt)) return;
    let live = true;
    getWorklist()
      .then((read) => {
        if (live) dispatch({ type: 'WORKLISTED', at, worklist: read, error: null });
      })
      .catch((error) => {
        if (live) dispatch({ type: 'WORKLISTED', at, worklist: null, error: failure(error).error });
      });
    return () => { live = false; };
    // the answer's own position is not a dependency: it moves BECAUSE of this fetch
  }, [at, dispatch]);

  if (worklistError) {
    return <div className="recordbar drifted"><span>worklist unread: {worklistError}</span></div>;
  }
  const line = worklistLine(worklist);
  if (!line || !worklist) return null;
  const clearedOn: Record<string, string> = { unmarked: 'pnl' };
  return (
    <div className="recordbar behind">
      <span>{line}</span>
      <button className="ghost" onClick={() => setOpen(!open)}>
        {open ? 'hide' : 'show'} what waits
      </button>
      {open && (
        <div className="rows">
          <table className="data">
            <tbody>
              {worklist.lists.flatMap(({ name: list }) => worklist[list]
                .filter((row) => row.may === null).map((row) => (
                <tr key={`${row.kind}/${row.key}/${row.lsn}`} className="pick"
                    onClick={() => (list === 'rejected' ? opened(dispatch, state.doc, row.deal_path)
                      : dispatch({ type: 'TAB', tab: clearedOn[list] ?? 'backoffice' }))}>
                  <td><Term of={{ answer: 'WorkRow', name: 'kind' }}>{row.kind}</Term></td>
                  <td>{row.what}</td>
                  <td>{stampText(row.since)}</td>
                </tr>
              )))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** Who this browser acts as where the service checks no token: the seat a write is filed under
 * and a read narrowed to, kept in this browser and in the store once committed - on leaving the
 * box or Enter - so every read waiting on it asks again once, not at each letter. A stored sign-in
 * token names the seat instead. */
export function SeatControl() {
  const { state, dispatch } = useApp();
  const [seat, setSeat] = useState(state.seat);
  // signed in, the seat is the one the service files this desk's acts under, as it answers it
  const named = grantsRead(state)?.read?.seat;
  if (stored(TOKEN)) {
    return <span className="hint">{named ? <>signed in as <b>{named}</b></> : 'signed in'}</span>;
  }
  const commit = () => {
    if (seat === state.seat) return;
    try {
      localStorage.setItem(SEAT, seat);
    } catch { /* storage blocked: the seat lasts the page */ }
    dispatch({ type: 'SEAT', seat });
  };
  return (
    <input className="seat" placeholder="seat" value={seat} title="the seat this desk acts as"
           onChange={(event) => setSeat(event.target.value)} onBlur={commit}
           onKeyDown={(event) => { if (event.key === 'Enter') commit(); }} />
  );
}

/** The disagreements as a desk reads them: the trade, what is wrong, what to do - each row opening
 * the deal the file holds, the position the record holds, or the agreement. */
function Divergences({ reconcile }: { reconcile: Reconcile }) {
  const { state, dispatch } = useApp();
  const positions = state.paper.data?.positions ?? [];
  return (
    <div className="rows">
      <table className="data">
        <tbody>
          {divergences(reconcile).map((row) => {
            const held = row.position && positions.find((position) => (
              position.instrument === row.position!.instrument
              && position.agreement === row.position!.agreement));
            return (
              <tr key={row.key} className="pick"
                  onClick={() => opened(dispatch, state.doc, held ? positionId(held) : row.deal,
                                        row.agreement ?? row.position?.agreement)}>
                <td>{row.trade}</td>
                <td>{row.what}</td>
                <td>{row.todo}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** The record's strip at the foot of the frame: one line per event, newest first, as far back as
 * this client has merged - each the service's sentence for what it is about and who did it, and a
 * row naming a deal, an agreement or an entity opens it. Every type shows, including one this
 * deployment has no sentence for, which renders its own name. Collapsed it is the last thing that
 * happened; expanded it is the sequence. A seat shown no row is told so, not that none is recorded.
 */
export function ActivityStrip() {
  const { state } = useApp();
  const [open, setOpen] = useState(false);
  if (spineOf(state) === null) return null;

  const rows = [...state.record.rows ?? []].reverse();
  const newest = rows[0];

  return (
    <div className="recordbar foot">
      <button className="ghost" onClick={() => setOpen(!open)}>
        {open ? '▾' : '▸'} the record
      </button>
      {newest ? (
        <span>
          <b className="mono"><Term of={{ answer: 'ActivityRow', name: 'lsn' }}>LSN</Term>{' '}
            {newest.lsn}</b> {newest.by}: {newest.summary}
          {' · '}{stampText(newest.record_time)}
        </span>
      ) : <span>{unread({ data: state.record.rows })
        ?? noneShown(state, 'nothing has been recorded here yet')}</span>}
      <span className="spacer" />
      {newest && <span className="mono">{rows.length} rows held</span>}
      {open && (
        <div className="rows">
          <table className="data">
            <tbody>
              {rows.map((row) => <RecordRow key={row.lsn} row={row} />)}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** One row of the record as every screen lists it: its position, when it was filed - when the
 * fact is true on the hover - who did it and the service's sentence, with what `under` adds; a row
 * naming a deal, an agreement or an entity opens it. */
export function RecordRow({ row, under }: { row: ActivityRow; under?: ReactNode }) {
  const { state, dispatch } = useApp();
  const opens = row.deal_path ?? row.agreement ?? row.entity;
  return (
    <tr className={opens ? 'pick' : ''} title={opens ? `open ${opens}` : undefined}
        onClick={() => opened(dispatch, state.doc, row.deal_path, row.agreement ?? row.entity)}>
      <td className="n mono">{row.lsn}</td>
      <td title={row.effective_time ? stampText(row.effective_time) : undefined}>
        {stampText(row.record_time)}</td>
      <td>{row.by}</td>
      <td className="prose">{row.summary}{under}</td>
    </tr>
  );
}

/** What a restrike or a restatement moved of `deal`'s terms, as the service read it: each term by
 * its name as the terms panel labels it, its sentence behind `Term`, what it read and what it
 * reads (`movedTerms`) - a structure's leg's term off that leg where `leg` names it, a value as
 * `level` reads it where it reads one, and a document moved whole behind a disclosure. */
export function MovedTerms({ changed, deal, leg, level }: {
  changed: Moved[]; deal: Record<string, unknown>;
  leg?: (change: Moved) => { deal: Record<string, unknown>; name: string } | undefined;
  level?: (change: Moved, value: unknown) => ReactNode | undefined;
}) {
  const { schema } = useApp().state;
  return (
    <dl className="signfacts moved">
      {changed.map((change) => {
        const on = leg?.(change);
        const terms = on?.deal ?? deal;
        const [moved] = movedTerms([change], terms, schema);
        const read = (value: unknown) => level?.(change, value)
          ?? <FieldView value={value} descriptor={moved.declared} />;
        const whole = [change.was, change.became].some((value) => typeof value === 'object'
          && value !== null && !isScalarToken(value));
        return (
          <Fragment key={`${change.leg ?? ''} ${change.field}`}>
            <dt><Term of={{ store: 'Instrument', type: String(terms.Object ?? ''),
                            name: change.field }}>{moved.words}</Term>
              {on && <span className="hint"> of {on.name}</span>}</dt>
            <dd>{whole ? (
              <details className="fold"><summary>the documents as written</summary>
                <FieldView value={change.was} descriptor={moved.declared} />
                {' → '}
                <FieldView value={change.became} descriptor={moved.declared} />
              </details>) : <>{read(change.was)}{' → '}{read(change.became)}
                {moved.unit && <span className="hint"> {moved.unit}</span>}</>}</dd>
          </Fragment>
        );
      })}
    </dl>
  );
}
