import { DescriptorPanel } from '../components/FieldView';
import { Tree, type TreeNode } from '../components/Tree';
import {
  GROUPINGS, NO_PAPER, POSITION, byId, byPath, clientName, clientTree, closed, nodeAt,
  portfolioTree, type Paper, type Position,
} from '../positions';
import { openTrade, spineOf, unread, useApp } from '../state';
import { tradeAt } from '../trade';
import type { DealNode, Descriptor } from '../types';
import { DealEditor } from '../components/Desk';

/** A tree node's id is its POSITIONAL path ('0/2/1') - the same identity the service's
 * `deal_path` uses, because references are not unique in a book. */
function toTree(nodes: DealNode[], containers: string[], path = ''): TreeNode[] {
  return nodes.map((node, position) => {
    const id = path ? `${path}/${position}` : String(position);
    const deal = node.Instrument['.Deal'];
    const type = String(deal.Object ?? '?');
    return {
      id,
      type,
      label: String(deal.Reference ?? ''),
      muted: node.Ignore === 'True',
      badge: containers.includes(type) ? 'group' : undefined,
      children: node.Children ? toTree(node.Children, containers, id) : undefined,
    };
  });
}

/** The book as a tree beside the deal picked. Where the desk keeps a record the tree groups by
 * the book file's own nesting, by portfolio or by client, and a position picked in either of the
 * last two shows the deal the file holds for it. */
export function PortfolioView() {
  const { state, dispatch } = useApp();
  const { doc, schema, selection } = state;
  if (!doc || !schema) return null;

  const children = doc.Calc.Deals.Deals.Children;
  // the grouped trees are the record's, and a copy opened from a file has none
  const recording = spineOf(state) !== null;
  const grouping = recording ? state.grouping : 'book';
  const paper = state.paper.data ?? NO_PAPER;
  const nodes = grouping === 'book' ? toTree(children, schema.Instrument.containers)
    : grouping === 'portfolio' ? portfolioTree(paper.positions, paper.nodes) : clientTree(paper);

  // a picked position stands for the first node the file holds it at; a picked node for itself
  const picked = selection.deal;
  const position = picked?.startsWith(POSITION) ? byId(paper.positions).get(picked) : undefined;
  const dealPath = position ? position.deal_paths[0] : picked ?? undefined;
  const held = position ? [position] : (dealPath && byPath(paper.positions).get(dealPath)) || [];
  const selected = dealPath !== undefined ? nodeAt(children, dealPath) : undefined;
  const deal = selected?.Instrument['.Deal'];
  const trade = dealPath !== undefined ? tradeAt(children, dealPath) : undefined;

  return (
    <div className="main">
      <div className="sidebar">
        {recording && (
          <div className="sidehead">
            {GROUPINGS.map((choice) => (
              <button key={choice.id} className={grouping === choice.id ? 'on' : ''}
                      onClick={() => dispatch({ type: 'GROUP', grouping: choice.id })}>
                {choice.label}
              </button>
            ))}
          </div>
        )}
        {grouping !== 'book' && unread(state.paper) && (
          <div className="empty">{unread(state.paper)}</div>
        )}
        <Tree
          id={`portfolio.${grouping}`}
          nodes={nodes}
          selected={selection.deal}
          onSelect={(id) => dispatch({ type: 'SELECT_DEAL', path: id })}
        />
      </div>
      <div className="panel">
        {trade && (
          <div className="statusrow">
            <button className="ghost" onClick={() => openTrade(dispatch, trade.path)}>
              open the trade page ›
            </button>
          </div>
        )}
        {!deal && !held.length && <div className="placeholder">select a deal</div>}
        {held.map((row) => <Held key={`${row.agreement}/${row.portfolio}`} position={row}
                                 paper={paper} />)}
        {position && !deal && (
          <div className="banner">
            The record holds this position and the book file does not hold its instrument under
            this agreement - the banner above names where the two disagree.
          </div>
        )}
        {selected && <DealEditor path={dealPath!} node={selected} />}
      </div>
    </div>
  );
}

/** A line of a position's card: the words it reads by, which a description this short is, and
 * the form of its value. */
const line = (words: string, widget: string): Descriptor =>
  ({ widget, description: words, value: null });

/** What a position's card states, by the key of the declared `Position` each line shows. */
const HELD: Record<string, Descriptor> = {
  quantity: line('Quantity', 'Float'),
  agreement: line('Agreement', 'Text'),
  counterparty: line('Counterparty', 'Text'),
  clips: line('Clips', 'Float'),
  first_fill: line('First fill', 'Text'),
  last_lsn: line('Last moved', 'Text'),
};

/** What an expired position still held adds: the day it expired, and the day it settles. */
const SETTLING: Record<string, Descriptor> = {
  expired: line('Expired', 'Text'),
  settles: line('Settles', 'Text'),
};

/** Where one position sits and how big it is, as the record says - or that it closed - each line
 * carrying its key's sentence. */
function Held({ position, paper }: { position: Position; paper: Paper }) {
  return (
    <DescriptorPanel title={`Position in ${position.portfolio || 'no portfolio'}${
                       closed(position.quantity) ? ', closed: the record holds none of it' : ''}`}
                     fields={position.expired ? { ...HELD, ...SETTLING } : HELD}
                     of={{ answer: 'Position' }}
                     values={{
                       quantity: position.quantity,
                       agreement: position.agreement,
                       counterparty: clientName(paper.entities, position.counterparty),
                       clips: position.clips,
                       first_fill: `LSN ${position.first_fill.lsn}`,
                       last_lsn: `LSN ${position.last_lsn}`,
                       ...(position.expired
                         ? { expired: position.expired, settles: position.settles } : {}),
                     }} />
  );
}
