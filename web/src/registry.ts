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

/** Domain groups for the collapsible left rail, in desk workflow order. */
export const DOMAINS = ['Desk', 'Risk', 'Ops', 'Markets', 'System'] as const;
export type Domain = (typeof DOMAINS)[number];

/** A tab: its view, domain group, short rail badge, and `acts`, each act it files and run it asks,
 * which the tab shows the seat on screen may or may not do here (`MayHere`). */
export type Workspace = {
  id: string; label: string; short: string; domain: Domain; view: ComponentType; acts: Act[];
};

export const WORKSPACES: Workspace[] = [
  { id: 'blotter', label: 'Blotter', short: 'Bl', domain: 'Desk', view: BlotterView,
    acts: ['fill', 'amendment', 'run'] },
  { id: 'quote', label: 'Quotes', short: 'Qt', domain: 'Desk', view: QuoteView,
    acts: ['run', 'quote_filed', 'fill'] },
  { id: CLIENT, label: 'Clients', short: 'Cl', domain: 'Desk', view: ClientView,
    acts: ['agreement_declared', 'survival_curve', 'run', 'market_tick'] },
  { id: 'portfolio', label: 'Portfolio', short: 'Pf', domain: 'Desk', view: PortfolioView,
    acts: ['amendment', 'run'] },
  { id: 'trade', label: 'Trade', short: 'Tr', domain: 'Desk', view: TradeView,
    acts: ['fill', 'amendment', 'run'] },
  { id: 'risk', label: 'Risk', short: 'Rk', domain: 'Risk', view: RiskView, acts: ['run'] },
  { id: 'xva', label: 'XVA', short: 'XV', domain: 'Risk', view: XvaView, acts: ['run'] },
  { id: 'pnl', label: 'P&L', short: 'PL', domain: 'Risk', view: PnlView,
    acts: ['pnl_to_now', 'pnl_explain'] },
  { id: 'calculation', label: 'Calculations', short: 'Ca', domain: 'Risk', view: CalculationView,
    acts: ['run'] },
  { id: 'backoffice', label: 'Ops Inbox', short: 'Op', domain: 'Ops', view: BackOfficeView,
    acts: ['approval', 'rejection', 'status_transition', 'confirmed', 'collateral',
           'official_close_declared', 'standing'] },
  { id: 'paper', label: 'Paper', short: 'Pa', domain: 'Ops', view: PaperView,
    acts: ['entity_declared', 'agreement_declared'] },
  { id: 'prices', label: 'Market Prices', short: 'Pr', domain: 'Markets', view: MarketPricesView,
    acts: ['market_tick', 'terminal_tick'] },
  { id: 'curves', label: 'Curves', short: 'Cu', domain: 'Markets', view: CurvesView,
    acts: ['curve', 'market_tick'] },
  { id: 'market', label: 'Market Data', short: 'Md', domain: 'Markets', view: MarketDataView,
    acts: ['market_tick', 'survival_curve'] },
  { id: 'bootstrap', label: 'Bootstrapper', short: 'Bs', domain: 'Markets', view: BootstrapperView,
    acts: ['market_configuration', 'market_tick'] },
  { id: 'securities', label: 'Securities', short: 'Se', domain: 'Markets', view: SecuritiesView,
    acts: ['ticker_vocabulary', 'security_map'] },
  { id: 'settings', label: 'Settings', short: 'St', domain: 'System', view: SettingsView,
    acts: ['paths', 'market_tick'] },
];
