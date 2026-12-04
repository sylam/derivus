import { useState } from 'react';
import { failure, retireMarket } from '../api';
import { heldBack, holds, marketOf, useApp, written } from '../state';
import { Gated, Term } from './Desk';

/** Whose an entry of the market is, `path` naming it from its section down: the block's where the
 * document's own explicit block states it, else the file's where the book names one and the market
 * holds it, else nothing - the engine's own value. On the live book the block's entry over a file
 * retires: deleted from the block, the file's standing again and the market re-bootstrapped, or
 * the service's refusal in its own words; held, the control stays, disabled, the record's sentence
 * on it alone, since it stands beside every entry. */
export function Whose({ path }: { path: string[] }) {
  const { state, dispatch } = useApp();
  const [refused, setRefused] = useState<string[] | null>(null);
  const merge = state.doc?.Calc.MergeMarketData;
  const file = merge?.MarketDataFile;
  const block = holds(merge?.ExplicitMarketData, path);
  if (!block && !(file && holds(marketOf(state), path))) return null;
  const hold = heldBack(state, 'market_tick');

  async function retire() {
    try {
      setRefused(await written(dispatch, await retireMarket([path])));
    } catch (error) {
      setRefused([failure(error).error]);
    }
  }

  return (
    <span className="editcell">
      <WhoseChip block={!!block} file={file} />
      {block && file && state.source?.kind === 'book' && (
        <Gated hold={hold} repeated>
          {/* held, the record's sentence Gated puts on the control is the one it carries */}
          <button className="ghost"
                  title={hold ? undefined : `delete the block's entry - ${file}'s stands again`}
                  onClick={() => void retire()}>
            <Term of={{ act: 'market_tick' }}>retire</Term></button>
        </Gated>
      )}
      {refused?.map((message, i) => <span key={i} className="refusal">{message}</span>)}
    </span>
  );
}

/** Whose an entry is, in words rather than a word a reader takes for a control: set in the book's
 * own explicit block, or read from the market `file`, which its hover names. */
export function WhoseChip({ block, file }: { block: boolean; file?: string }) {
  return (
    <span className={block ? 'chip on' : 'chip'} title={block
      ? "the book's own explicit block states this, over the market file"
      : `${file} states this, or the engine's own value stands`}>
      {block ? 'set in the book' : 'from the market file'}</span>
  );
}
