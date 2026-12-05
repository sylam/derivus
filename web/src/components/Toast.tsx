import { useEffect, useRef, useState } from 'react';
import { opened, spineOf, useApp } from '../state';
import type { ActivityRow } from '../types';

const TTL_MS = 6000;
const MAX_TOASTS = 3;

/** Live non-blocking toast stack announcing newly recorded events as the SSE doorbell advances the
 * record head after initial load, with one-click navigation to the affected trade or client. */
export function ActivityToasts() {
  const { state, dispatch } = useApp();
  const [toasts, setToasts] = useState<ActivityRow[]>([]);
  const seenRef = useRef<number | null>(null);
  const rows = state.record.rows;
  const recording = spineOf(state) !== null;

  useEffect(() => {
    if (!recording || !rows?.length) return;
    const latest = rows[rows.length - 1].lsn;
    if (seenRef.current === null) {
      seenRef.current = latest;
      return;
    }
    if (latest <= seenRef.current) return;
    const fresh = rows.filter((row) => row.lsn > seenRef.current!).slice(-MAX_TOASTS);
    seenRef.current = latest;
    if (!fresh.length) return;
    setToasts((current) => [...current, ...fresh].slice(-MAX_TOASTS));
    const lsns = new Set(fresh.map((row) => row.lsn));
    const timer = setTimeout(() => {
      setToasts((current) => current.filter((row) => !lsns.has(row.lsn)));
    }, TTL_MS);
    return () => clearTimeout(timer);
  }, [recording, rows]);

  if (!toasts.length) return null;

  const dismiss = (lsn: number) =>
    setToasts((current) => current.filter((row) => row.lsn !== lsn));

  return (
    <div className="toast-stack" role="status" aria-live="polite">
      {toasts.map((row) => {
        const opens = row.deal_path ?? row.agreement ?? row.entity;
        return (
          <div key={row.lsn} className="toast">
            <div className="toast-meta">
              <span className="mono">LSN {row.lsn}</span>
              <b>{row.by}</b>
              <span className="spacer" />
              {opens && (
                <button type="button" className="ghost" onClick={() => {
                  opened(dispatch, state.doc, row.deal_path, row.agreement ?? row.entity);
                  dismiss(row.lsn);
                }}>Inspect</button>
              )}
              <button type="button" className="ghost" onClick={() => dismiss(row.lsn)}>×</button>
            </div>
            <div className="toast-body">{row.summary}</div>
          </div>
        );
      })}
    </div>
  );
}
