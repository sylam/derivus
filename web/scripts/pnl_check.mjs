// Drives `src/pnl.ts` where the eye cannot: how the P&L screen names a position and a risk factor,
// what it asks the verb for and when it asks again, and how it reads the explain. Every check names
// the MUTATION it kills - the change that would still typecheck, still render, and still be wrong.
//
//   node web/scripts/pnl_check.mjs          # exits 1 on a miss

import { check, done, load } from './check.mjs';

const pnl = await load('pnl');

const [desk, file] = [pnl.noPnl(false, true), pnl.noPnl(false, false)];
check("a desk keeping no record is told so in the Paper tab's voice, and where the book's worth "
      + 'is read; a file opened here that no P&L is read of it; a desk that records nothing in '
      + "the P&L's place; and nobody a flag, a route or a variable",
      "the state dropped, which shows the service's refusal of a read no such desk answers, a "
      + "route and a variable in a red box; the state shown on a desk that records; or the "
      + "operator's words back, --book and a spine home",
      [pnl.noPnl(true, true), desk.title, /Risk tab/.test(desk.hint), file.title,
       /Risk tab/.test(file.hint),
       [desk, file].some((said) => /--book|spine|DV_|\/book|the service/.test(said.title + said.hint))],
      [null, 'This desk keeps no record, so there is no P&L to read here.', true,
       'A file opened here has no record, so no P&L is read of it.', false, false]);

const moved = (named) => ({ delta: 2, start: 1, end: 1.5, move: 0.5, pnl: 1, ...named });

check('a risk factor reads as its quote in its block, or as the factor at its coordinates',
      'a quote shown by its block alone, which files every rung of a curve under one name; or a '
      + "spot given an empty coordinate, which reads as a curve's front point",
      [pnl.factorLabel(moved({ block: 'InterestRatePrices.ZAR', quote: '3Y' })),
       pnl.factorLabel(moved({ factor: 'InterestRate.ZAR', tenor: [0.5] })),
       pnl.factorLabel(moved({ factor: 'FXVol.ZAR', tenor: [1, 0.25] })),
       pnl.factorLabel(moved({ factor: 'FxRate.ZAR', tenor: [] }))],
      ['InterestRatePrices.ZAR · 3Y', 'InterestRate.ZAR · 0.5', 'FXVol.ZAR · 1 × 0.25',
       'FxRate.ZAR']);

const EXPLAIN = { existing: -200, carry: 5, market: -190, residual: -15, reserves: null,
                  factors: [], unknown: [], note: null };
check('the explain reads in the order it adds up, the residual last',
      'the lines reordered or one dropped, which leaves a reader summing three numbers to a fourth '
      + 'that is not theirs',
      pnl.explained(EXPLAIN).map((line) => [line.label, line.value]),
      [['Held positions', -200], ['Carry', 5], ['Market', -190], ['Residual', -15]]);

check("the residual's share is of what the held positions made, whatever its sign, and none "
      + 'where nothing was made or either is unknown',
      "a share of a signed P&L, which flips a loss day's residual; or a share of nothing, "
      + 'which reads as infinite',
      [pnl.residualShare(EXPLAIN), pnl.residualShare({ ...EXPLAIN, existing: 0 }),
       pnl.residualShare({ ...EXPLAIN, residual: null }),
       pnl.residualShare({ ...EXPLAIN, existing: null })],
      [-0.075, null, null, null]);

check('the verb is asked for the window and the scope stated, a blank end being now',
      "a blank end sent as `end=`, which the verb refuses as no day; a blank scope sent, which "
      + 'narrows the book to a portfolio named nothing; or the explain asked for unasked, which '
      + 'costs three valuations',
      [pnl.pnlQuery('2024-07-01', '', { portfolio: '', agreement: 'ISDA-1', client: '' }, false),
       pnl.pnlQuery('', '2024-07-02', { portfolio: 'desk/FX' }, true)],
      ['start=2024-07-01&agreement=ISDA-1', 'end=2024-07-02&portfolio=desk%2FFX&explain=true']);

// what leaves for the service, caught by a fetch stub: nothing leaves this process
const api = await load('api');
const wire = async (seat, query) => {
  let asked;
  globalThis.localStorage = { getItem: (key) => (key === 'derivus.seat' ? seat : null) };
  globalThis.fetch = async (url) => { asked = url; return { ok: true, json: async () => ({}) }; };
  await api.getPnl(query);
  return asked;
};
check('the P&L is asked on the wire with its query and the seat joined by one `&`, the seat alone '
      + 'after the `?` where the query is empty, and the bare path where neither is',
      'the seat joined with `&` to a query asking nothing, `?&actor=` on the wire; a `?` left '
      + 'on a path that asks nothing; or the seat dropped from a read that is shown by seat',
      [await wire('sales-1', pnl.pnlQuery('', '', {}, false)),
       await wire('', pnl.pnlQuery('', '', {}, false)),
       await wire('sales-1', pnl.pnlQuery('2024-07-01', '', {}, false)),
       await wire('', pnl.pnlQuery('2024-07-01', '', {}, false))],
      ['/book/pnl?actor=sales-1', '/book/pnl', '/book/pnl?start=2024-07-01&actor=sales-1',
       '/book/pnl?start=2024-07-01']);

const DAYS = ['2024-06-28', '2024-07-01', '2024-07-02'].map((day) => ({ day, lsn: 1 }));
const opens = (days, held) => {
  const window = pnl.opensOn(days, held);
  return window && [window.start, window.end];
};
check('the page opens to now from the service\'s own start for a seat that may ask a what-if; for '
      + 'a seat held from one it opens on the last two marked days, a window that asks none, on '
      + 'the one day marked since the book began, and on no window where none is marked',
      'the held seat still opened to now, which holds it from every window the page could show '
      + 'it; its window opened on the first two days marked; or one marked day read as no window, '
      + 'which hides the first day\'s P&L from a seat that may read it',
      [opens(DAYS, false), opens(DAYS, true), opens(DAYS.slice(0, 1), true), opens([], true)],
      [['', ''], ['2024-07-01', '2024-07-02'], ['', '2024-06-28'], null]);
check('a window from a marked day ends on a later one, and one from the service\'s own start on '
      + 'any marked day, the first read since the book began',
      'a blank start offering no end, which leaves the first day marked no end to choose once '
      + 'the page opens on it to now; or the chosen start offered as its own end, which the '
      + 'service refuses as running backwards',
      [pnl.endsAfter(DAYS, '').map((marked) => marked.day),
       pnl.endsAfter(DAYS, '2024-07-01').map((marked) => marked.day)],
      [['2024-06-28', '2024-07-01', '2024-07-02'], ['2024-07-02']]);

const QUERY = pnl.pnlQuery('2024-07-01', '2024-07-02', {}, false);
check('a P&L read is of the seat reading and the query asked: another seat reads again, and so '
      + 'does another window',
      "the seat left out of the key, which leaves the last seat's rows and totals under the "
      + 'seat now named in the header; or the query left out, which reads no window chosen',
      [pnl.pnlRead('sales-1', QUERY) === pnl.pnlRead('sales-9', QUERY),
       pnl.pnlRead('sales-1', QUERY) === pnl.pnlRead('sales-1', pnl.pnlQuery('2024-06-28', '', {}, false)),
       pnl.pnlRead('sales-1', QUERY) === pnl.pnlRead('sales-1', QUERY)],
      [false, false, true]);

check('only a window ending now falls behind the book, and only once the book has moved',
      'a struck day offered a re-read, which never moves; or every write reading the window again, '
      + 'which values the whole book per tick',
      [pnl.behind('', 'e1', 'e1'), pnl.behind('', 'e1', 'e2'), pnl.behind('2024-07-02', 'e1', 'e2'),
       pnl.behind('', undefined, 'e2')],
      [false, true, false, false]);

const ROWS = [{ instrument: 'a'.repeat(64), reference: 'CF-A' },
              { instrument: 'c'.repeat(64), reference: 'CF-C' }];
const HELD = [{ instrument: 'e'.repeat(64), reference: 'CF-E' },
              { instrument: 'c'.repeat(64), reference: 'CF-C' }];
check("a break names the position its payment is of, by that position's reference - off the "
      + "window's rows, else the record's positions - and by its address only where neither "
      + 'holds it',
      "the first row's name on every break, which files a break against a position it is not of; "
      + 'or the address shown where the answer carries the position, which no desk can read; or '
      + 'the rows alone read, which shows 5fdbe13c98ef… for a payment of a position the window '
      + 'holds no row of',
      [pnl.breakPosition(ROWS, HELD, { instrument: 'c'.repeat(64) }),
       pnl.breakPosition(ROWS, HELD, { instrument: 'e'.repeat(64) }),
       pnl.breakPosition(ROWS, HELD, { instrument: 'd'.repeat(64) })],
      ['CF-C', 'CF-E', `${'d'.repeat(12)}…`]);

const PAIRED = [
  { reference: 'FXO-1', agreement: 'K', portfolio: 'B/FX', restruck_from: 'FXO-1', instrument: 'b' },
  { reference: 'CF-1', agreement: 'K', portfolio: 'B/FX', instrument: 'c' },
  { reference: 'FXO-1', agreement: 'K', portfolio: 'B/FX', restruck_to: 'FXO-1', instrument: 'a' },
  { reference: 'FXO-2', agreement: 'K', portfolio: 'B/FX', restruck_from: 'FXO-9', instrument: 'd' }];
check('a restrike\'s two rows read together, the terms it replaced first and the ones it struck '
        + 'at once after, a row whose partner is not read keeping its place',
      'the rows in the answer\'s order, the old and the new terms of one trade apart as two trades; '
        + 'or a row paired to a partner under another agreement',
      pnl.restruckTogether(PAIRED).map((row) => row.instrument), ['c', 'a', 'b', 'd']);

check('waterfallSteps builds cumulative carry, top factor moves, folded tail, residual, and total',
      'negative steps starting above the running total or tail factors dropped instead of folded',
      pnl.waterfallSteps({
        existing: 120,
        carry: 50,
        market: 60,
        residual: 10,
        factors: [
          { factor: 'FxRate.USD', pnl: 100 },
          { factor: 'InterestRate.ZAR', pnl: -50 },
          { factor: 'FXVol.USD.ZAR', pnl: 10 },
        ],
        unknown: [],
      }, 2),
      [
        { label: 'Carry', base: 0, value: 50, tone: 'pos' },
        { label: 'FxRate.USD', base: 50, value: 100, tone: 'pos' },
        { label: 'InterestRate.ZAR', base: 100, value: 50, tone: 'neg' },
        { label: 'Other factors', base: 100, value: 10, tone: 'pos' },
        { label: 'Residual', base: 110, value: 10, tone: 'pos' },
        { label: 'Held P&L', base: 0, value: 120, tone: 'total' },
      ]);

done();
