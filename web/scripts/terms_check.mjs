// Holds the screens to what the service declares: every term a view names resolves to a key of an
// answer, an act or a field the service's own declarations state, read off the store the schema
// emits (`schema.mapping` and the acts, asked of the engine itself, never a copy kept here); every
// column a table heads, in words or from a column list, goes through `Term`, or is one of the
// headers waiting on a declaration below; no view explains a declared term in its own words beside
// it; and every act a tab shows, or holds a control back on, is declared.
//
//   node web/scripts/terms_check.mjs [src]   # src defaults to web/src; exits 1 on a miss

import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { check, done, load } from './check.mjs';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const SRC = process.argv[2] ?? fileURLToPath(new URL('../src/', import.meta.url));

/** The declarations as the service serves them: the emitted stores, `Answer` among them, and every
 * act a seat's `may` names - read off the engine, as `GET /schema` reads them. */
const schema = JSON.parse(execFileSync('python', ['-X', 'dvjob', '-c', [
  'import json', 'from derivus import service', 'from derivus.config import as_json',
  'print(json.dumps(dict(as_json(service.mapping), Act=service.acts(), docs=None), default=str))',
].join('\n')], { cwd: ROOT, env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1', PYTHONPATH: ROOT },
                 maxBuffer: 1 << 28 }).toString());
const { declared } = await load('state', SRC);
const tokens = await load('tokens', SRC);
const { HEADS, RECORD_HEADS, HEAD_TERMS } = await load('blotter', SRC);
const { marksHeads } = await load('desk', SRC);
const { BREAK_HEADS, FACTOR_HEADS, FIGURES } = await load('pnl', SRC);

/** Every `.tsx`/`.ts` file under `src`, by its path under it, with its text. */
function sources(dir, under = '') {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => entry.isDirectory()
    ? sources(`${dir}/${entry.name}`, `${under}${entry.name}/`)
    : /\.tsx?$/.test(entry.name) ? [[`${under}${entry.name}`, readFileSync(`${dir}/${entry.name}`, 'utf8')]]
      : []);
}
const files = sources(SRC.replace(/[\\/]$/, ''));

/** Headers a table states in words no declaration covers, by file: a column of the book file's
 * rows showing a different field per type - the side, the amount, its currency, a level, the
 * expiry, each cell's hover its own field's sentence - or one the client works out (what a trade
 * is on, its terms, its next date); each is struck off here once it goes through `Term`. */
const UNDECLARED = {
  'components/CreditCard.tsx': ['Tenor', 'Spread, bp'],
  'components/TicketCard.tsx': ['Terms', 'Strike', 'On', 'Ccy', 'Barrier', 'Amount'],
  'views/BlotterView.tsx': ['Desk side', 'On', 'Amount', 'Ccy', 'Strike', 'Barrier', 'Terms',
                            'Expiry', 'Next date', 'Days'],
  'views/ClientView.tsx': ['Terms', 'Strike', 'On', 'Expiry', 'Desk side', 'Ccy', 'Barrier',
                           'Amount'],
  'views/MarketDataView.tsx': ['Values', 'Stands over', 'Official close', 'Market', 'LSN'],
  'views/RiskView.tsx': ['nodes'],
  'views/TradeView.tsx': ['Terms', 'Strike', 'On', 'Leg', 'Expiry', 'Desk side', 'Ccy',
                          'Barrier', 'Amount'],
  'views/XvaView.tsx': ['Trades', 'Spread'],
};

/** The heads a table draws from a column list, by file, read off the module the view draws them
 * from: each goes through `Term` where `HEAD_TERMS` names the key its column shows. */
const LISTED = {
  'views/BlotterView.tsx': [...HEADS, ...RECORD_HEADS],
  'views/RiskView.tsx': marksHeads(true),
};
/** The heads a table draws through `Term` from a module's own list of the keys its columns show,
 * by file: the P&L's breaks, explained factors and figures, and the risk's two-way heads. */
const KEYED = {
  'views/PnlView.tsx': [...BREAK_HEADS.map(([name]) => ({ answer: 'Break', name })),
                        ...FACTOR_HEADS.map(([name]) => ({ answer: 'FactorMove', name })),
                        ...FIGURES.map(({ key }) => ({ answer: 'PnlRow', name: key }))],
};
for (const [path, text] of files) {
  for (const match of text.matchAll(/<Either\b[^>]*\bquote="(\w+)"[^>]*\bfactor="(\w+)"/g)) {
    (KEYED[path] ??= []).push({ answer: 'QuoteRisk', name: match[1] },
                              { answer: 'FactorRisk', name: match[2] });
  }
}
/** Where a table heads a frame the service sends with the frame's own columns, not a view's. */
const FRAMES = ['components/DataTable.tsx'];

// --- every term named in literal words, or by a column list's head, resolves to a declaration
const named = files.flatMap(([path, text]) => [...text.matchAll(/<Term\s+of=\{\{([^}]*)\}\}/g)]
  .map((match) => {
    const said = Object.fromEntries([...match[1].matchAll(/(\w+):\s*'([^']*)'/g)]
      .map((part) => [part[1], part[2]]));
    const whole = 'act' in said || ('answer' in said && 'name' in said)
      || ('store' in said && 'type' in said && 'name' in said);
    return whole ? [path, said] : null;
  }).filter(Boolean)).concat(Object.entries(LISTED).flatMap(([path, heads]) => heads
    .filter((head) => HEAD_TERMS[head]).map((head) => [path, HEAD_TERMS[head]])))
  .concat(Object.entries(KEYED).flatMap(([path, terms]) => terms.map((of) => [path, of])));
check('every term a view names in literal words is a key of an answer, an act or a field the '
      + 'service declares',
      'a term naming a key no answer declares (a misspelt or retired key), which shows no sentence '
      + 'and links nowhere',
      named.filter(([, of]) => declared(schema, of).says === null)
        .map(([path, of]) => `${path}: ${JSON.stringify(of)}`), []);
check("a term through a key naming another answer reads that answer's key and links under it",
      "the walk reading a key's own sub-fields alone, which finds no sentence past a reference",
      [declared(schema, { answer: 'XvaView', name: 'sets.reference' }).says,
       declared({ ...schema, docs: { answers: 'a', acts: 'b', types: {} } },
                { answer: 'XvaView', name: 'sets.reference' }).href],
      [schema.Answer.types.XvaRow.reference.description, 'a#XvaRow.reference']);
check('the terms are read: views name declared terms in literal words',
      'the scan reading nothing, which passes every view vacuously',
      named.length > 100, true);

// --- a table heads its columns through Term, or waits on a declaration listed above
const headed = Object.fromEntries(files.map(([path, text]) => [path, [...[...text.matchAll(
  /<th\b[^>]*>([^<{}=()]*[A-Za-z][^<{}=()]*)</g)].map((match) => match[1].trim()),
  ...(LISTED[path] ?? []).filter((head) => !HEAD_TERMS[head])]])
  .filter(([, heads]) => heads.length));
check('every header a table draws from a list is read here: through a literal Term, off a column '
      + "list above, or a frame's own columns",
      'a header drawn from a list in plain words, which the scan of literal words never sees',
      files.filter(([path, text]) => !LISTED[path] && !FRAMES.includes(path)
        && /<th\b[^>]*\bkey=[^>]*>\s*(?!<Term\s+of=\{\{)\S/.test(text)).map(([path]) => path), []);
check('every column a table heads in plain words is one waiting on a declaration, and no header '
      + 'waiting is now declared',
      'a column header written in plain words where its answer declares the key, which shows a '
      + 'reader no meaning; or a header struck through Term and still listed',
      Object.fromEntries(Object.entries(headed).map(([path, heads]) => [path, heads.sort()])),
      Object.fromEntries(Object.entries(UNDECLARED).map(([path, heads]) => [path, [...heads].sort()])));

// --- no view explains a declared term in its own words beside it
check('no view explains a declared term in its own words beside it',
      'a title restating what a key means on the element that names it through Term, a second '
      + 'author beside the declaration',
      files.flatMap(([path, text]) => text.split('\n').map((line, at) => [path, at + 1, line]))
        .filter(([, , line]) => /<Term\b/.test(line) && /\btitle=(["']|\{["'`])/.test(line))
        .map(([path, at]) => `${path}:${at}`), []);

// --- a row a view declares for a panel reads its sentence off a declaration, never its own
check("no view writes a field's sentence of its own: a row it declares for a panel says the "
      + "declaration's",
      "the sentence of the curve's own scheme written in the Curves view, a second author beside "
        + 'the section that files the rule; or that section stating none',
      files.filter(([, text]) => /description:\s*["'`][^"'`\n]*\s[^"'`\n]*\s[^"'`\n]*\s/.test(text))
        .map(([path]) => path)
        .concat(Object.entries(schema.Configuration).filter(([, section]) => section.menu
          && !section.description).map(([name]) => name)), []);

// --- the paper's settlement state is named through Term, a column under its declaring table
const SET = 'NettingCollateralSet';
const setFields = Object.assign({}, ...schema.Instrument.types[SET]
  .map((section) => schema.Instrument.sections[section]));
check("the paper names each settlement-state field and collateral column through Term, a column "
        + "by the first of the set's collateral tables declaring it",
      'the names printed with spaces for underscores, no sentence behind them; or a column read as '
        + "a field of the set's own, which no declaration covers",
      ['Opening_Balance', 'Amount', 'Units', 'Principal']
        .map((key) => tokens.heldAt(setFields, key))
        .filter((name) => !name || !declared(schema, { store: 'Instrument', type: SET, name }).says)
        .concat(files.filter(([path, text]) => path === 'components/AgreementForm.tsx'
          && /replace\(\/_\/g, ' '\)/.test(text)).map(([path]) => path)), []);

// --- why a seat may not act is the service's sentence (`may`), never one built here
check("no view builds why a seat may not act, or who may: the reason is the service's own sentence",
      'a reason spelled in the client beside the one `GET /book/seat` and the worklist serve, a '
      + 'second author of who may; or a hint naming the verb a seat must hold, as the credit '
      + 'curve card and a close declared on the Back Office did',
      files.filter(([path, text]) => path !== 'answers.ts'
        && /does not[^'`"\n]*: a seat holding|\ba seat holding\b/.test(
          text.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, ''))).map(([path]) => path), []);

// --- a list says the act that clears it by its declared label, never the verb the act demands
check('no view prints the verb an act demands where the act that clears a list is said',
      'a heading reading "Payments due (3) settle": a permission word against the title where '
      + "the act's own label, through Term, says what clears the list",
      files.filter(([, text]) => /\.demands\[/.test(text)).map(([path]) => path), []);

// --- where a write landed on the record is said as the strip says it, its position through Term
check("no view says where a write landed on the record as a bare 'LSN' in its own sentence",
      'a declaration answering "declared at LSN 31": jargon with no sentence behind it, where '
      + 'the record strip names the position through Term',
      files.filter(([, text]) => /LSN \$\{[^}]*recorded\.lsn/.test(text)).map(([path]) => path), []);

// --- a field's label is its name in plain words, its sentence one hover away through Term
check("no panel labels a field with its sentence or a piece of it: the label is the field's name",
      'a twenty-five word sentence printed as the row\'s label, or its first clause standing in '
      + 'for the name, the sentence then said twice on the page',
      files.filter(([, text]) => /description\.(?:length\s*[<>]|split\(|slice\()/.test(text))
        .map(([path]) => path), []);

// --- a field left out reads at its default, the word the declarations use
const DEFAULTED = ['components/FieldView.tsx', 'views/ClientView.tsx',
                   'components/AgreementForm.tsx'];
check('no panel rendering declared fields calls a default a convention',
      'a hint reading "convention" beside a field left out, a word no declaration states, where '
      + 'the hint says default and the value',
      files.filter(([path, text]) => DEFAULTED.includes(path)
        && /\bconventions?\b/.test(text.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, '')))
        .map(([path]) => path), []);

// --- the desk's quotes say what the client pays and what carries the charge, not the quote's net
check("the quotes list reads each quote by what its client pays and the term carrying the desk's "
      + 'charge, never by its net',
      "a net column back on the list, a figure no cash equals on a solved structure, beside the "
      + 'premium the client pays',
      files.filter(([path, text]) => path === 'views/QuoteView.tsx'
        && /ofGiven\('net'\)|row\.net\b/.test(text)).map(([path]) => path), []);

// --- where a seat decides on a ticket it reads the size the last cap read it at
check('the size a cap read a ticket at is shown where a seat decides on it: the tickets to sign '
      + "and a booking's result",
      'the size the service states on the worklist row and the booking dropped from the screen, '
      + 'which signs a ticket without the notional its tier was judged on',
      ['views/BackOfficeView.tsx', 'views/QuoteView.tsx'].filter((path) =>
        !/name: '(?:tier\.)?size'/.test(files.find(([at]) => at === path)?.[1] ?? '')), []);

// --- the XVA view reads a row as the service serves it, and the row's own counterparty
check("the XVA view reads no shape of a row an older service filed, and a set's client off its "
      + "row's counterparty",
      'a branch for a done row lacking its peaks, its currency or its FVA, which the service now '
      + "serves as failed; or the book's own credit support read for whose a set is, beside the "
      + "service's reading",
      files.filter(([path, text]) => ['views/XvaView.tsx', 'client.ts'].includes(path)
        && /Credit_Support_Amounts, 'Counterparty'|not kept|currency unknown|countedFva/.test(text))
        .map(([path]) => path), []);

// --- a row's side and size are the declarations' own, never a list of names kept here
check("the blotter reads a row's side and size off the fields its type declares `side` and "
      + '`sized`, keeping no list of names',
      'a list of side or amount names standing in for the flags, which goes out of date as types '
      + "are declared - a side it lists no type has, sides and amounts it does not list",
      files.filter(([path, text]) => path === 'blotter.ts'
        && /SIDE_FIELDS|AMOUNT_FIELDS/.test(text))
        .map(([path]) => path), []);

// --- a quote table heads each declared column with its name in words, its sentence behind Term
check("a term through a table's field names its column, read off the column's own declaration",
      "the walk reading a container's sub-fields alone, which finds no sentence for a column",
      declared(schema, { store: 'MarketPrices', type: 'InterestRatePrices',
                         name: 'Points.Quoted_Market_Value' }).says,
      schema.MarketPrices.types.InterestRatePrices.Points.columns
        .find((column) => column.name === 'Quoted_Market_Value').description);
check('the market price and curve tables head every quote column with its name in plain words '
      + 'through Term, never its raw key',
      'a ladder headed Quoted_Market_Value: a key no reader names, its declared sentence nowhere',
      files.filter(([path, text]) => ['views/MarketPricesView.tsx', 'views/CurvesView.tsx']
        .includes(path) && (text.match(/<DataTable\b/g) ?? []).length
          !== (text.match(/\bhead=\{\(c\)/g) ?? []).length).map(([path]) => path), []);

// --- every act a tab shows, or holds a control back on, is declared
const registry = files.find(([path]) => path === 'registry.ts')[1];
const acts = new Set([...registry.matchAll(/acts:\s*\[([^\]]*)\]/g)]
  .flatMap((match) => [...match[1].matchAll(/'([^']+)'/g)].map((part) => part[1])));
for (const [, text] of files) {
  for (const match of text.matchAll(/(?:heldBack|clearsNone)\(\s*state,\s*'([^']+)'/g)) acts.add(match[1]);
}
// a tab showing a market entry's retire (`Whose`, a credit card holding one) files a tick
const RETIRES = /<(?:Whose|CreditCard)\b/;
check("every tab showing a market entry's retire lists the tick it files among its acts",
      'a retire control on a tab whose acts do not name what it files, so the seat is told nothing '
      + 'of whether it may press it',
      [...registry.matchAll(
        /id: (?:'(\w+)'|CLIENT), label: '[^']*', view: (\w+),\s*acts: \[([^\]]*)\]/g)]
        .filter(([, , view, listed]) => RETIRES.test(files.find(([path]) =>
          path === `views/${view}.tsx`)?.[1] ?? '') && !listed.includes("'market_tick'"))
        .map(([, id, view]) => id ?? view), []);
check('every act a tab shows the seat, or holds a control back on, says what it does',
      "an act a tab lists or a control is held on that no declaration names, whose chip and hold "
      + 'explain nothing',
      [...acts].filter((act) => !schema.Act[act]).sort(), []);

done();
