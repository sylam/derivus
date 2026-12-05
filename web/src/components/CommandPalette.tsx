import { useEffect, useMemo, useRef, useState } from 'react';
import { WORKSPACES } from '../registry';
import { marketOf, opened, useApp } from '../state';
import type { DealNode } from '../types';

type Hit = {
  id: string;
  kind: 'View' | 'Trade' | 'Client' | 'Factor';
  label: string;
  detail: string;
  run: () => void;
};

/** Zero-endpoint `Ctrl+K` omni-palette indexing loaded views, trades, clients, and market factors. */
export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { state, dispatch } = useApp();
  const [query, setQuery] = useState('');
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setCursor(0);
      setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  const items = useMemo<Hit[]>(() => {
    if (!open) return [];
    const list: Hit[] = WORKSPACES.map((w) => ({
      id: `view:${w.id}`, kind: 'View', label: w.label, detail: w.domain,
      run: () => dispatch({ type: 'TAB', tab: w.id }),
    }));
    if (state.doc) {
      const walk = (nodes: DealNode[], prefix: string) => {
        nodes.forEach((node, index) => {
          const path = prefix ? `${prefix}/${index}` : String(index);
          const deal = node.Instrument?.['.Deal'] ?? {};
          const ref = String(deal.Reference ?? '');
          const obj = String(deal.Object ?? '');
          if (ref && obj !== 'NettingCollateralSet') {
            list.push({
              id: `trade:${path}`, kind: 'Trade', label: ref, detail: obj,
              run: () => opened(dispatch, state.doc, path),
            });
          }
          if (node.Children?.length) walk(node.Children, path);
        });
      };
      walk(state.doc.Calc?.Deals?.Deals?.Children ?? [], '');
    }
    for (const entity of state.paper.data?.entities ?? []) {
      list.push({
        id: `client:${entity.entity}`, kind: 'Client', label: entity.name, detail: entity.entity,
        run: () => {
          dispatch({ type: 'PICK', screen: 'client', id: entity.entity });
          dispatch({ type: 'TAB', tab: 'client' });
        },
      });
    }
    const factors = marketOf(state)?.['Price Factors'] ?? {};
    for (const factor of Object.keys(factors).sort()) {
      list.push({
        id: `factor:${factor}`, kind: 'Factor', label: factor, detail: 'Price Factor',
        run: () => {
          dispatch({ type: 'PICK', screen: 'market', id: factor });
          dispatch({ type: 'TAB', tab: 'market' });
        },
      });
    }
    return list;
  }, [open, state.doc, state.paper.data?.entities, state.market.data, dispatch]);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items.slice(0, 18);
    return items.filter((item) =>
      item.label.toLowerCase().includes(q) || item.detail.toLowerCase().includes(q)
      || item.kind.toLowerCase().includes(q)).slice(0, 24);
  }, [items, query]);

  if (!open) return null;

  const choose = (hit: Hit | undefined) => {
    if (!hit) return;
    hit.run();
    onClose();
  };

  return (
    <div className="palette-backdrop" onClick={onClose}>
      <div className="palette" onClick={(e) => e.stopPropagation()}
           onKeyDown={(e) => {
             if (e.key === 'Escape') onClose();
             else if (e.key === 'ArrowDown') {
               e.preventDefault();
               setCursor((c) => Math.min(c + 1, Math.max(matches.length - 1, 0)));
             } else if (e.key === 'ArrowUp') {
               e.preventDefault();
               setCursor((c) => Math.max(c - 1, 0));
             } else if (e.key === 'Enter') {
               e.preventDefault();
               choose(matches[cursor]);
             }
           }}>
        <input
          ref={inputRef}
          className="palette-input"
          placeholder="Jump to view, trade, client, or factor…"
          value={query}
          onChange={(e) => { setQuery(e.target.value); setCursor(0); }}
        />
        <div className="palette-list">
          {matches.length === 0 ? (
            <div className="palette-empty">No matches for “{query}”.</div>
          ) : matches.map((hit, idx) => (
            <button
              key={hit.id}
              type="button"
              className={`palette-item${idx === cursor ? ' active' : ''}`}
              onMouseEnter={() => setCursor(idx)}
              onClick={() => choose(hit)}
            >
              <span className="palette-kind">{hit.kind}</span>
              <span className="palette-label">{hit.label}</span>
              <span className="palette-detail">{hit.detail}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
