import { Fragment, useEffect, useState, type ReactNode } from 'react';
import { SEAT, TOKEN, failure, getWorklist, stored } from '../api';
import { stampText } from '../desk';
import { wantsWorklist, worklistAt, worklistLine } from '../spine';
import { grantsRead, noneShown, opened, spineOf, unread, useApp } from '../state';
import { isScalarToken } from '../tokens';
import { movedTerms } from '../trade';
import type { ActivityRow, Moved } from '../types';
import { Term } from './Desk';
import { FieldView } from './FieldView';

/** A book day moved past what the record carried, in the service's own sentence; nothing otherwise. */
export function ReconcileBanner() {
  const spine = spineOf(useApp().state);
  return spine?.uncarried
    ? <div className="recordbar drifted"><span>{spine.uncarried}</span></div> : null;
}

/** Count of worklist items waiting on this seat (where `may === null`). */
export function waitingCount(worklist: ReturnType<typeof useApp>['state']['record']['worklist']): number {
  if (!worklist) return 0;
  return worklist.lists.reduce(
    (sum, { name }) => sum + worklist[name].filter((row) => row.may === null).length, 0);
}

/** Compact top-bar pill for items waiting on this seat, fetching the worklist once per head/seat
 * move (`wantsWorklist`) and revealing actionable rows in a lightweight popover on click. */
export function WorklistPill() {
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
  }, [at, dispatch]);

  if (worklistError) {
    return (
      <span className="topbar-pill warn" title={`worklist unread: ${worklistError}`}>
        worklist unread
      </span>
    );
  }
  const count = waitingCount(worklist);
  const line = worklistLine(worklist);
  if (!count || !worklist) return null;
  const clearedOn: Record<string, string> = { unmarked: 'pnl' };
  return (
    <div className="popover-anchor">
      <button type="button" className="topbar-pill waiting" title={line ?? undefined}
              onClick={() => setOpen((was) => !was)}>
        {count} waiting
      </button>
      {open && (
        <div className="popover-panel">
          <div className="popover-head">
            <span>{line}</span>
            <button type="button" className="ghost" onClick={() => setOpen(false)}>×</button>
          </div>
          <table className="data">
            <tbody>
              {worklist.lists.flatMap(({ name: list }) => worklist[list]
                .filter((row) => row.may === null).map((row) => (
                <tr key={`${row.kind}/${row.key}/${row.lsn}`} className="pick"
                    onClick={() => {
                      setOpen(false);
                      if (list === 'rejected') opened(dispatch, state.doc, row.deal_path);
                      else dispatch({ type: 'TAB', tab: clearedOn[list] ?? 'backoffice' });
                    }}>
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

/** Compact top-bar record LSN pill that opens the docked Activity Drawer on demand. */
export function RecordPill({ open, onToggle }: { open: boolean; onToggle: () => void }) {
  const { state } = useApp();
  const spine = spineOf(state);
  if (spine === null) return null;
  return (
    <button type="button" className={`topbar-pill record${open ? ' active' : ''}`}
            title={`Record head LSN ${spine.head_lsn} — click to toggle activity log`}
            onClick={onToggle}>
      <span className="dot" /> LSN {spine.head_lsn}
    </button>
  );
}

/** Collapsible docked Activity Drawer toggled from `RecordPill`. */
export function ActivityDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { state } = useApp();
  if (!open || spineOf(state) === null) return null;
  const rows = [...state.record.rows ?? []].reverse();
  return (
    <div className="activity-drawer">
      <div className="activity-drawer-head">
        <b>Record Activity</b>
        <span className="mono hint">{rows.length} rows held</span>
        <span className="spacer" />
        <button type="button" className="ghost" onClick={onClose}>Close</button>
      </div>
      <div className="activity-drawer-body">
        {rows.length > 0 ? (
          <table className="data">
            <tbody>
              {rows.map((row) => <RecordRow key={row.lsn} row={row} />)}
            </tbody>
          </table>
        ) : (
          <div className="hint" style={{ padding: '8px 14px' }}>
            {unread({ data: state.record.rows })
              ?? noneShown(state, 'nothing has been recorded here yet')}
          </div>
        )}
      </div>
    </div>
  );
}

/** What waits on this seat, kept exported for callers needing the inline banner. */
export function WorklistBanner() {
  return null;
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
