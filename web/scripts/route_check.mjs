// Pure checks for `web/src/route.ts`: structured hash deep-link parsing, target picking, and
// environment/brand CSS variable derivation.
//
//   node web/scripts/route_check.mjs

import { check, done, load } from './check.mjs';

const route = await load('route');
const TABS = ['portfolio', 'blotter', 'quote', 'trade', 'risk', 'xva', 'pnl', 'backoffice',
              'paper', 'client', 'market'];

check(
  'parseHash reads legacy #tab and structured #/surface/target?query links, mapping ops to backoffice',
  'parseHash dropping the leading slash or target decode, which breaks MCP deep links',
  [
    route.parseHash('#risk', TABS),
    route.parseHash('#/trade/ZCC%202026%2F041?view=terms', TABS),
    route.parseHash('#/ops?scope=mine', TABS),
    route.parseHash('#/unknown/1', TABS),
  ],
  [
    { tab: 'risk', target: null, params: {} },
    { tab: 'trade', target: 'ZCC 2026/041', params: { view: 'terms' } },
    { tab: 'backoffice', target: null, params: { scope: 'mine' } },
    null,
  ],
);

check(
  'pickScreen extracts pickable target ids and ignores non-pickable tabs',
  'pickScreen picking a risk tab target instead of trade/client/quote/paper/market',
  [
    route.pickScreen(route.parseHash('#/trade/T-1', TABS)),
    route.pickScreen(route.parseHash('#/client/LEI-1', TABS)),
    route.pickScreen(route.parseHash('#/risk/foo', TABS)),
  ],
  [{ screen: 'trade', id: 'T-1' }, { screen: 'client', id: 'LEI-1' }, null],
);

check(
  'themeVars maps named tones and custom hex tones/accents and ignores invalid strings',
  'themeVars ignoring custom brand accent or failing on unknown tone',
  [
    route.themeVars({ environment: { name: 'PROD', tone: 'prod' }, brand: { name: 'Bank', accent: '#1e6f5c' } }),
    route.themeVars({ environment: { name: 'SCRATCH', tone: 'scratch' }, brand: { name: 'derivus', accent: null } }),
    route.themeVars({ environment: { name: 'CUSTOM', tone: '#abcdef' }, brand: { name: 'derivus', accent: 'not-hex' } }),
  ],
  [
    { '--env-stripe': '#16803c', '--accent': '#1e6f5c' },
    { '--env-stripe': '#b42318' },
    { '--env-stripe': '#abcdef' },
  ],
);

done();
