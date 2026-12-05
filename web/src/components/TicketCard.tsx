// Quote ticket card and its expandable leg table.

import { useEffect, useMemo, useRef, useState } from 'react';
import { askCharge } from '../api';
import { dateOf } from '../blotter';
import { fundedAt, limitRead } from '../client';
import { lagsBook, stampText } from '../desk';
import { NO_PAPER } from '../positions';
import {
  STANDS, chargeAsk, chargeLines, clientText, countdownText, defaultedText, firmText,
  onMarketAxis, pricingNotes, remainingSeconds, salesName, solvedNumbers, spreadText, ticketLegs,
  type TicketLeg,
} from '../quote';
import {
  clockOf, declared, marketOf, runHeld, useApp, useQueued, useStanding, type TermOf,
} from '../state';
import { formatNumber } from '../tokens';
import { serviceNow, tradeAt } from '../trade';
import type { ChargeAsk, Increment, PendingQuote, Schema } from '../types';
import { Gated, LimitLine, Money, Term, TradeCells, Waiting } from './Desk';
import { DealPanels, FieldView } from './FieldView';

/** A key of the declared `Quote`: what a quote states. */
export const ofQuote = (name: string): TermOf => ({ answer: 'Quote', name });

/** A key of the declared `PendingQuote`: a quote read by its id, beside where it stands. */
export const ofPending = (name: string): TermOf => ({ answer: 'PendingQuote', name });

/** A key of the declared `Increment`: what a trade does to its netting set's credit numbers. */
const ofCharge = (name: string): TermOf => ({ answer: 'Increment', name });

/** Quote ticket card: client, solved terms, net, market axis levels, spread, margin and window. */
export function TicketCard({ pending }: { pending: PendingQuote }) {
  const { state } = useApp();
  const { schema } = state;
  const paper = state.paper.data ?? NO_PAPER;
  const { quote } = pending;
  const legs = ticketLegs(quote, pending.deal, schema, marketOf(state));
  const first = legs[0]?.row.deal ?? {};
  const surface = first.FX_Volatility;
  const spot = onMarketAxis(quote.spot.value_market, quote.params.pair, surface);
  const forward = onMarketAxis(quote.forward, quote.params.pair, surface);
  const standing = { ...pending, quote_id: quote.quote_id };
  const word = useStanding([standing], pending.as_of)(standing);
  const [tickNow, setTickNow] = useState(Date.now());
  const readAt = useMemo(() => Date.now(), [pending.as_of, pending.firm_until]);
  useEffect(() => {
    if (!pending.firm_until || word !== 'firm') return;
    const timer = setInterval(() => setTickNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [pending.firm_until, word]);
  const secsLeft = pending.firm_until && word === 'firm'
    ? remainingSeconds(pending.firm_until, serviceNow(pending.as_of, readAt, tickNow))
    : null;
  const countdown = secsLeft !== null ? countdownText(secsLeft) : null;
  const delivery = dateOf(first.Delivery_Date);
  const nodes = state.doc?.Calc.Deals?.Deals?.Children ?? [];
  const charge = chargeAsk(pending, nodes, state.tab === 'trade'
    ? tradeAt(nodes, state.selection.picks.trade ?? '')?.path : undefined);
  const level = (on: { pair: string; level: number } | undefined, raw: number) =>
    (on ? `${on.pair} ${formatNumber(on.level)}` : formatNumber(raw));

  return (
    <section className="card ticket">
      <h3 title={quote.structure}>
        {salesName(schema, quote.structure)}{quote.variation && ` · ${quote.variation}`}
      </h3>
      <div className="nested">
        <div className="ticketline">
          <b>{clientText(quote.netting_set, paper.entities, paper.agreements)}</b>
          {quote.client && (
            <span><Term of={ofQuote('client')}>the client buys</Term> {quote.client.buys},
              sells {quote.client.sells}</span>
          )}
          <span>{String(quote.params.pair)} · {String(quote.params.expiry)}
            {legs[0]?.row.expiry && ` · expires ${legs[0].row.expiry}`}
            {delivery && <> · <Term of={{ store: 'Instrument', type: legs[0].row.object,
                                          name: 'Delivery_Date' }}>delivers</Term> {delivery}</>}
          </span>
        </div>
        <div className="stats">
          {/* unsigned on purpose: the net's sign is the client's direction, not a loss */}
          <div className="stat">
            <div className="label"><Term of={ofQuote('net')}>net, in the client's sign</Term></div>
            <div className="value">
              <Money value={quote.net} currency={quote.currency} />
            </div>
          </div>
          {solvedNumbers(legs).map((solved) => (
            <div key={solved.what} className="stat solved">
              <div className="label">
                <Term of={{ answer: 'QuotedLeg', name: 'solved' }}>solved</Term> · {solved.what}
              </div>
              <div className="value">
                {solved.on ? `${solved.on} ` : ''}{formatNumber(solved.value)}
              </div>
            </div>
          ))}
          <div className="stat">
            <div className="label">
              <Term of={ofQuote('spot')}>
                spot · {quote.spot.source === 'terminal' ? 'live' : "book's"}
              </Term>
            </div>
            <div className="value">{level(spot, quote.spot.value_market)}</div>
          </div>
          <div className="stat">
            <div className="label">
              <Term of={ofQuote('forward')}>outright forward</Term>
              {delivery ? ` to ${delivery}` : ''}
            </div>
            <div className="value">{level(forward, quote.forward)}</div>
          </div>
          {pending.firm_until && (
            <div className={`stat${word === 'lapsed' || countdown?.tone === 'warn' ? ' warn' : ''}`}>
              <div className="label">{word === 'lapsed'
                ? <Term of={ofPending('stands')}>{STANDS.lapsed}</Term>
                : <Term of={ofPending('firm_until')}>firm until</Term>}</div>
              <div className="value">
                {stampText(pending.firm_until)}
                {countdown && (
                  <span className={`countdown-pill ${countdown.tone}`}> {countdown.text}</span>
                )}
              </div>
            </div>
          )}
        </div>
        <TicketLegs legs={legs} currency={quote.currency} />
        <div className="note">{spreadText(quote)}</div>
        {defaultedText(quote) && (
          <div className="note">
            <Term of={ofQuote('defaulted')}>By default</Term> {defaultedText(quote)}
          </div>
        )}
        {quote.margin && (
          <div className="note">
            <Term of={ofQuote('margin')}>Sales margin</Term>{' '}
            {formatNumber(quote.margin.amount, 'money')} {quote.margin.currency},{' '}
            {formatNumber(quote.margin.value, 'money')} {quote.margin.pricing_currency} at the
            book's spot, charged where the spread is.
          </div>
        )}
        {pricingNotes(quote).map((note) => <div key={note} className="hint ticketnote">{note}</div>)}
        <div className="ticketline">
          <span><Term of={ofPending('quoted_by')}>quoted by</Term>{' '}
            <b>{pending.quoted_by ?? 'no seat named'}</b>{' '}
            <Term of={ofPending('quoted_at')}>at</Term> {stampText(pending.quoted_at)}</span>
          <span className="hint">{firmText(pending, state.record.spine !== null)}</span>
        </div>
        {charge && <CreditCharge key={JSON.stringify(charge)} ask={charge} />}
      </div>
    </section>
  );
}

/** What a trade does to its client's credit numbers, asked on demand and never on a poll - of a
 * quote's trade before it books, of a trade the book holds from then: its netting set's CVA, FVA
 * and peak exposures with the trade and without it, both runs on the same paths, or the service's
 * own sentence. A what-if, held from a seat that may run none. */
export function CreditCharge({ ask }: { ask: ChargeAsk }) {
  const { state } = useApp();
  const [read, setRead] = useState<{ answer: Increment; clock: string | null } | null>(null);
  const asked = useRef<string | null>(null);
  const asking = useQueued(askCharge, 'Increment',
                           (answer: Increment) => setRead({ answer, clock: asked.current }));
  const start = () => {
    asked.current = clockOf(state);
    setRead(null);
    asking.start(ask);
  };
  return (
    <>
      <div className="statusrow">
        <Gated hold={runHeld(state)}>
          <button className="ghost" disabled={!!asking.run} onClick={start}>
            <Term of={{ act: 'run' }}>credit charge</Term>
          </button>
          <Waiting {...asking} />
        </Gated>
      </div>
      {read && (
        <>
          <div className="tablewrap">
            <table className="data desk">
              <thead>
                <tr>
                  <th><Term of={ofCharge('netting_set')}>{read.answer.netting_set}</Term></th>
                  <th className="n"><Term of={ofCharge('cva.with')}>With the trade</Term></th>
                  <th className="n"><Term of={ofCharge('cva.without')}>Without it</Term></th>
                  <th className="n"><Term of={ofCharge('cva.increment')}>The trade</Term></th>
                </tr>
              </thead>
              <tbody>
                {chargeLines(read.answer).map((line) => (
                  <tr key={line.what}>
                    <td>{line.what}
                      {line.plus && <span className="hint"> · {line.plus}</span>}</td>
                    {(['with', 'without'] as const).map((run) => (
                      <td key={run} className="n">
                        <Money value={line[run]} currency={read.answer.currency}
                               kind={line.kind} />
                        {line.days && <div className="hint">{line.days[run]}</div>}
                      </td>
                    ))}
                    <td className="n">{line.moves}{line.by !== 0 && (
                      <> <Money value={line.by} currency={read.answer.currency}
                                kind={line.kind} /></>
                    )}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {read.answer.limits?.map((entry) => (
            <LimitLine key={entry.entity} read={limitRead(entry)}
                       whose={entry.name ?? entry.entity} />
          ))}
          <div className="hint">
            Both runs drew the same {formatNumber(read.answer.paths.count, 'whole')}{' '}
            <Term of={ofCharge('paths.count')}>paths</Term>
            {lagsBook(read.clock, clockOf(state))
              && ': the book or its record has moved since, so ask again'}.
            {state.xva.data && ` ${fundedAt(state.xva.data.funding)}`}
          </div>
        </>
      )}
    </>
  );
}

/** A key of the declared `QuotedLeg`, which a row of the ticket's legs is. */
const ofLeg = (name: string): TermOf => ({ answer: 'QuotedLeg', name });

/** Expandable table of quoted legs in the client's frame with solved levels highlighted. */
function TicketLegs({ legs, currency }: { legs: TicketLeg[]; currency: string }) {
  const { state } = useApp();
  const [opened, setOpened] = useState<string | null>(null);
  return (
    <div className="tablewrap">
      <table className="data blotter ticketlegs">
        <thead>
          <tr>
            <th><Term of={ofLeg('role')}>Leg</Term></th>
            <th><Term of={ofLeg('buy_sell')}>Client</Term></th><th>On</th>
            <th className="n">Amount</th><th>Ccy</th><th className="n">Strike</th>
            <th className="n">Barrier</th><th>Terms</th>
            <th className="n"><Term of={ofLeg('premium')}>At mid {currency}</Term></th><th />
          </tr>
        </thead>
        <tbody>
          {legs.map((leg) => (
            <TicketLegRow key={leg.leg.reference} leg={leg}
                          opened={opened === leg.leg.reference} schema={state.schema}
                          onOpen={() => setOpened(opened === leg.leg.reference ? null
                            : leg.leg.reference)} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TicketLegRow({ leg, opened, schema, onOpen }: {
  leg: TicketLeg; opened: boolean; schema: Schema | null; onOpen: () => void;
}) {
  return (
    <>
      <tr onClick={onOpen}>
        <td className="ref">{leg.leg.role}</td>
        {/* a leg is the client's paper: its side chip says so in the key's declared words */}
        <TradeCells size={leg.size} read={leg.read} object={leg.row.object} schema={schema}
                    solved={leg.solved} whose={declared(schema, ofLeg('buy_sell')).says ?? ''}
                    who="client" />
        <td className="n">{formatNumber(leg.leg.premium, 'money')}</td>
        <td className="opener"><span>{opened ? '×' : '⋯'}</span></td>
      </tr>
      {leg.schedule && (
        <tr className="schedule">
          <td />
          <td colSpan={9}>
            <FieldView value={leg.schedule.value} descriptor={leg.schedule.declared} />
          </td>
        </tr>
      )}
      {opened && (
        <tr className="detail">
          <td colSpan={10}><DealPanels deal={leg.row.deal} schema={schema} /></td>
        </tr>
      )}
    </>
  );
}
