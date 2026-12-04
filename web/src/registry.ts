// The workspace registry: every view is an entry, and a future one - a SACCR screen, a backtest,
// a market-data archive browser - is a NEW ENTRY, not a refactor. The house pattern (registries,
// not functions) moved into the client.

import type { ComponentType } from 'react';
import type { Act } from './state';
import { BackOfficeView } from './views/BackOfficeView';
import { BlotterView } from './views/BlotterView';
import { BootstrapperView } from './views/BootstrapperView';
import { CalculationView } from './views/CalculationView';
import { CLIENT } from './client';
import { ClientView } from './views/ClientView';
import { CurvesView } from './views/CurvesView';
import { MarketDataView } from './views/MarketDataView';
import { MarketPricesView } from './views/MarketPricesView';
import { PaperView } from './views/PaperView';
import { PnlView } from './views/PnlView';
import { PortfolioView } from './views/PortfolioView';
import { QuoteView } from './views/QuoteView';
import { RiskView } from './views/RiskView';
import { SecuritiesView } from './views/SecuritiesView';
import { SettingsView } from './views/SettingsView';
import { TradeView } from './views/TradeView';
import { XvaView } from './views/XvaView';

/** A tab: its view, and `acts`, each act it files and run it asks, which the tab shows the seat
 * on screen may or may not do here (`MayHere`) - a market entry's retire (`Whose`) files a tick. */
type Workspace = { id: string; label: string; view: ComponentType; acts: Act[] };

export const WORKSPACES: Workspace[] = [
  { id: 'portfolio', label: 'Portfolio', view: PortfolioView, acts: ['amendment', 'run'] },
  { id: 'blotter', label: 'Blotter', view: BlotterView, acts: ['fill', 'amendment', 'run'] },
  // the sales desk's ticket: a structure quoted, read to the client and accepted onto the book
  { id: 'quote', label: 'Quote', view: QuoteView, acts: ['run', 'quote_filed', 'fill'] },
  // one trade whole: its terms as the market says them, where it came from, what it is worth,
  // what happened to it, and the amendment and the unwind
  { id: 'trade', label: 'Trade', view: TradeView, acts: ['fill', 'amendment', 'run'] },
  // the desk's data views, beside the blotter they belong to: what the book is worth and what it
  // moves with, what it costs per counterparty, and what it made between two marked closes
  { id: 'risk', label: 'Risk', view: RiskView, acts: ['run'] },
  { id: 'xva', label: 'XVA', view: XvaView, acts: ['run'] },
  { id: 'pnl', label: 'P&L', view: PnlView, acts: ['pnl_to_now', 'pnl_explain'] },
  // the back office's seat over what waits on it and the day's close, and the paper the book trades
  // under - its counterparties and their agreements
  { id: 'backoffice', label: 'Back Office', view: BackOfficeView,
    acts: ['approval', 'rejection', 'status_transition', 'confirmed', 'collateral',
           'official_close_declared', 'standing'] },
  { id: 'paper', label: 'Paper', view: PaperView, acts: ['entity_declared', 'agreement_declared'] },
  // one client whole: whether it is ready to trade, its paper, its curve, its trades and its XVA
  { id: CLIENT, label: 'Clients', view: ClientView,
    acts: ['agreement_declared', 'survival_curve', 'run', 'market_tick'] },
  // the market, in the order it is built: the quotes, the benchmark rows a curve is set up from,
  // the dials that turn them into factors, the factors themselves
  { id: 'prices', label: 'Market Prices', view: MarketPricesView,
    acts: ['market_tick', 'terminal_tick'] },
  { id: 'curves', label: 'Curves', view: CurvesView, acts: ['curve', 'market_tick'] },
  { id: 'bootstrap', label: 'Bootstrapper', view: BootstrapperView,
    acts: ['market_configuration', 'market_tick'] },
  // the tickers underneath all of it: what this desk could quote, what a terminal verified about
  // those claims, and which print every knot was solved from
  { id: 'securities', label: 'Securities', view: SecuritiesView,
    acts: ['ticker_vocabulary', 'security_map'] },
  { id: 'market', label: 'Market Data', view: MarketDataView,
    acts: ['market_tick', 'survival_curve'] },
  { id: 'calculation', label: 'Calculation', view: CalculationView, acts: ['run'] },
  { id: 'settings', label: 'Settings', view: SettingsView, acts: ['paths', 'market_tick'] },
];
