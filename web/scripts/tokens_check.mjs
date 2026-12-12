// Drives `src/tokens.ts`'s one reading of a number, a tenor and an excel day where the eye cannot.
// Every check names the MUTATION it kills - the change that would still typecheck, still render,
// and still be wrong.
//
//   node web/scripts/tokens_check.mjs          # exits 1 on a miss
//
// The machine is set to German before the module loads, so a format that follows the machine's
// locale reads `1.060,56` here, whatever this box is set to.

import { check, done, drawer, load } from './check.mjs';

const Native = Intl.NumberFormat;
Intl.NumberFormat = function (locales, options) { return new Native(locales ?? 'de-DE', options); };
Number.prototype.toLocaleString = function (locales, options) {
  return new Native(locales ?? 'de-DE', options).format(this);
};

const tokens = await load('tokens');
const { formatNumber: f } = tokens;

check('a number reads with a decimal point and commas between thousands on any machine',
      "the machine's locale read, which prints `1 060,555542` on one desk and `1.060,56` here",
      [f(1060.555542), f(-492851.709951, 'money'), f(60000000, 'money')],
      ['1,060.56', '-492,851.71', '60,000,000']);

check('money is to the cent, a whole amount without its cents, a large table in whole units',
      'six decimals on money; cents printed on a whole notional; or a sensitivity rounded to the '
      + 'cent where the table reads in units, or to a negative zero',
      [f(291.418121, 'money'), f(-239195.2, 'money'), f(4000000, 'money'),
       f(-228761191.758549, 'whole'), f(-0.4, 'whole'), f(-0.004, 'money')],
      ['291.42', '-239,195.20', '4,000,000', '-228,761,192', '0', '0.00']);

check('a plain number carries six significant digits and no float noise',
      'a fixed count of decimals, which prints `0,000299999999999999` and a strike as `0.05`; or '
      + "significant digits taken left of the point, which reads a 228m delta as 228,762,000",
      [f(0.000299999999999999), f(0.05128205128205128), f(17.284859), f(7.578220835818276),
       f(152.4), f(228761191.758549), f(0), f(1.2e-9)],
      ['0.0003', '0.0512821', '17.2849', '7.57822', '152.4', '228,761,191.76', '0', '1.200e-9']);

check('a percent and a basis point read with their unit',
      'the token read as a bare number, which drops the unit; or six decimals on a percent',
      [tokens.label({ '.Percent': 7.578220835818276 }), tokens.label({ '.Basis': 12.5 }),
       f(12.3456789, 'percent')],
      ['7.5782 %', '12.5 bp', '12.3457 %']);

check('an edit holds the exact value, whatever the display rounds it to',
      'the input started from the display, which files 0.0003 over 0.000299999999999999 on a '
      + 'blur that changed nothing',
      tokens.encodeScalar({ widget: 'Float', description: '', value: 0 },
                          tokens.editRaw(0.000299999999999999)),
      0.000299999999999999);

check('a declared date is edited in a day picker where it holds a day, or nothing once it is '
        + 'being edited, a stamp with a time as the text it holds, and an unset one as nothing',
      'every declared date put in a day picker, which shows a quote stamped 2026-11-30 16:30 '
        + 'blank; none, which takes the picker from a bare day; or an unset one in a picker '
        + 'before anyone edits it, which shows a quote stamped nothing as yyyy/mm/dd',
      [{ '.Timestamp': '2026-11-30' }, '2026-11-30 16:30:00+00:00', { '.Timestamp': '' }, null]
        .flatMap((held) => [false, true].map((editing) => tokens.inputType(
          { widget: 'DatePicker', description: '', value: null }, tokens.editRaw(held), editing)))
        .concat(tokens.inputType({ widget: 'Text', description: '', value: null }, '2026-11-30',
                                 true)),
      ['date', 'date', 'text', 'text', 'text', 'date', 'text', 'date', 'text']);

check('a number typed with the grouping the screens show is that number, any other comma left alone',
      'every comma stripped, which files 2,5 as 25; or none stripped, which refuses the 61,000,000 '
      + 'a reader copies off the screen',
      ['61,000,000', '-1,234.5', '2,5', '1,23,456', '1234.5'].map(tokens.ungrouped),
      ['61000000', '-1234.5', '2,5', '1,23,456', '1234.5']);

check('a tenor reads as a dealer says it',
      "the nearest of a fixed table, which reads 4M as `0.33Y`; or a tolerance in percent, which "
      + "misses a 28-day month and a 7-year point stamped from dates",
      [0, 2 / 365, 0.019178, 14 / 365, 28 / 365, 0.0833333, 0.166667, 0.25, 4 / 12, 0.75, 1, 1.5,
       7.005479, 30.0192, 1.37].map(tokens.tenorLabel),
      ['0D', '2D', '1W', '2W', '1M', '1M', '2M', '3M', '4M', '9M', '1Y', '18M', '7Y', '30Y',
       '1.37Y']);

check('a tenor axis ticks at a whole count of months leaving two to eight ticks, each reading as '
      + 'a tenor; a span too short or too long for one, and an axis of no tenors, keep their own',
      'the chart left to tick a tenor axis at round fractions of a year, a 0.3Y beside an 18M; a '
      + 'step set under a two-week curve, which ticks it once; or a step set on a moneyness axis',
      [[1.98, 10, 30, 0.04, 100].map(tokens.tenorStep),
       [1, 2, 3, 4, 5, 6, 7, 8].map((tick) => tokens.tenorLabel(tick * tokens.tenorStep(1.98))),
       ['tenor', ' Expiry ', 'moneyness', 'excel date'].map(tokens.readsTenors)],
      [[0.25, 2, 5, null, null], ['3M', '6M', '9M', '1Y', '15M', '18M', '21M', '2Y'],
       [true, true, false, false]]);

check('a coordinate reads as its axis is named: a date as its date, an expiry as a tenor',
      'a date read off any name holding the letters, which turns an `Update_Count` into a date; or '
      + 'the excel day printed as `46,339`',
      [tokens.axisText('excel date', 46339), tokens.axisText('Payment_Date', 46316),
       tokens.axisText('Expiry', 0.25), tokens.axisText('tenor', 7.005479),
       tokens.axisText('moneyness', -0.0625), tokens.axisText('Update_Count', 3)],
      ['2026-11-13', '2026-10-21', '3M', '7Y', '-0.0625', '3']);

check("a declared field's number is money where the declaration sizes the instrument",
      "every field read plain, which prints a notional's cents to six digits; or a sized flag "
      + 'read off a Percent',
      [tokens.kindOf({ widget: 'Float', description: '', value: 0, sized: true }),
       tokens.kindOf({ widget: 'Float', description: '', value: 0, obj: 'Percent' }),
       tokens.kindOf({ widget: 'Float', description: '', value: 0 })],
      ['money', 'percent', 'plain']);

check("a field's label is its name in plain words whatever its sentence says, the sentence being "
      + "the term's",
      'a sentence printed in the label column, the row reading as a paragraph; or the name left '
      + 'with its underscores',
      [tokens.fieldName('Buy_Amount'), tokens.fieldName('Strike_Price'), tokens.fieldName('Note')],
      ['Buy Amount', 'Strike Price', 'Note']);

check('a field left out says default and the value its declaration means by that: a number as '
      + 'the field reads one, a date, a menu choice, blank for none and for a table of no rows',
      'the old word, convention, which no declaration states any more; the value left off, which '
      + 'reads a blank and a zero alike; or a date or a percent said as its token',
      [tokens.defaultText({ widget: 'Float', value: 0, description: '' }),
       tokens.defaultText({ widget: 'Float', value: 0.25, obj: 'Percent', description: '' }),
       tokens.defaultText({ widget: 'Dropdown', value: 'European', description: '' }),
       tokens.defaultText({ widget: 'DatePicker', value: { '.Timestamp': '2027-01-04' },
                            description: '' }),
       tokens.defaultText({ widget: 'Text', value: null, description: '' }),
       tokens.defaultText({ widget: 'Table', value: 'null', description: '' }),
       tokens.defaultText({ widget: 'Container', value: {}, description: '' })],
      ['default 0', 'default 0.25 %', 'default European', 'default 2027-01-04', 'default blank',
       'default blank', 'default']);

const CLOSEOUT = { widget: 'Dropdown', value: 'No', values: ['No'], description: '' };
check('a field stated blank or null shows its declared default as one left out does, and a field '
      + 'stated shows what it states, a zero among them',
      "only a field left out read as its default, which shows an agreement's closeout stated "
      + 'blank as blank where its default is No; or a zero read as blank, which shows a stated '
      + "zero as the field's default",
      [tokens.shownValue('', CLOSEOUT), tokens.shownValue(null, CLOSEOUT),
       tokens.shownValue(undefined, CLOSEOUT), tokens.shownValue('No', CLOSEOUT),
       tokens.shownValue(0, { widget: 'Float', value: 10, description: '' }),
       tokens.shownValue('', undefined)],
      ['No', 'No', 'No', 'No', 0, '']);

const field = await drawer('FieldView');
const CURVE = { widget: 'Curve', value: '[{"label":"None", "data":[[0.0,0.0]]}]', description: '' };
const SURFACE = { widget: 'Surface', value: '[[0.0,1.0], [1.0,0.0]]', description: '' };
const NAME = { widget: 'Text', value: 'USD', description: '' };
check('a curve or a surface left at its declared blank says so in words, beside it and as its '
        + 'value, and a text field still shows its text',
      'the blank read as text, which prints [{"label":"None", "data":[[0.0,0.0]]}] as an ATM '
        + 'vol\'s default; or any text under a shape taken for none, or any text at all',
      [CURVE, SURFACE].map(tokens.defaultText).concat([CURVE, SURFACE, NAME].map(
        (declared) => field('FieldView', { value: declared.value, descriptor: declared }))),
      ['default blank', 'default blank', '<span class="hint">—</span>',
       '<span class="hint">—</span>', '<span>USD</span>']);

const NEAR = { widget: 'Dropdown', value: '', values: ['', 'HermiteRT', 'Linear'],
               description: '' };
check("a menu's blank choice reads blank, among its choices and as an option to pick",
      'the empty choice joined as it is, which opens the menu hint "( | HermiteRT" and offers an '
        + 'option saying nothing',
      [field('FieldView', { value: 'Linear', descriptor: NEAR }), tokens.choiceText('Linear')],
      ['<span>Linear<span class="hint">(blank | HermiteRT | Linear)</span></span>', 'Linear']);

const OWED = { widget: 'Text', required: true, value: null, description: '' };
const words = (markup) => markup.replace(/<[^>]+>/g, '');
const panel = await drawer('FieldView', { state: { schema: null }, dispatch: () => {} });
check('a required field says it must be stated only while its input holds nothing - typed in, it '
        + 'stops before it is saved - and its label and every word beside it read apart',
      'the hint read off the saved document alone, which keeps "must be stated" beside a field '
        + 'filled in until it is left; or the label run into its hint, "expirymust be stated"',
      [[[false, null], [false, '3M'], [true, ''], [true, null], [false, '  ']].map(
        ([stated, typed]) => tokens.owed(OWED, stated, typed)),
       tokens.owed({ ...OWED, required: false }, false, ''),
       words(panel('DescriptorPanel', { title: 'T', values: {}, fields: {
         expiry: OWED, notional_currency: { ...OWED, required: false, value: 'USD' } } }))],
      [[true, false, true, false, true], false,
       'Texpiry must be stated—notional currency default USDUSD']);

const ROUTED = { '.ModelParams': { modeldefaults: { FxRate: 'GBMAssetPriceModel' },
  modelfilters: { InterestRate: [[['id', 'ZAR'], 'HullWhite2FactorModel']] } } };
const ROUTED_DRAWN = field('FieldView', { value: ROUTED });
check('a section nothing declares is drawn as what it is: a model routing as the process each '
        + 'factor type, then each named factor, is simulated with, one routing nothing not at '
        + 'all, and plain entries as fields',
      'the token taken for a field, which reads ".ModelParams (the engine has no such field)"; '
        + 'the routing dumped as JSON under its two keys; or one routing nothing drawn as a card',
      [[ROUTED, { '.ModelParams': { modeldefaults: {}, modelfilters: {} } },
        { Base_Currency: 'USD' }].map(tokens.sectionAs),
       (ROUTED_DRAWN.match(/<td[^>]*>[^<]*<\/td>/g) ?? []).map((td) => td.replace(/<[^>]+>/g, '')),
       /modeldefaults|modelfilters|\{/.test(ROUTED_DRAWN)],
      [['value', null, 'fields'],
       ['FxRate.GBMAssetPriceModel', '', '', 'InterestRate.HullWhite2FactorModel', 'id', 'ZAR'],
       false]);

const VOL = { Surface_Type: { widget: 'Text', value: '', description: '' } };
check('a key nothing declares that holds nothing is not drawn, as a routing that routes nothing '
        + 'is not, while one holding a value still reads as a field the engine lacks',
      "every null key drawn, which shows a bootstrapped vol block's empty legacy Property_Aliases "
        + 'as "Property Aliases (the engine has no such field)"; or every undeclared key dropped, '
        + 'which hides what a document says that the engine does not read',
      [/Property/.test(words(panel('DescriptorPanel', { title: 'T', fields: VOL,
         values: { Surface_Type: 'Explicit', Property_Aliases: null } }))),
       /Legacy[^(]*\(the engine has no such field\)/.test(words(panel('DescriptorPanel', {
         title: 'T', fields: VOL, values: { Surface_Type: 'Explicit', Legacy: 'kept' } })))],
      [false, true]);

const CASH = { widget: 'Table', value: 'null', col_names: ['Currency', 'Haircut_Posted'],
               obj: ['Text', 'Percent'], description: 'Cash held as collateral',
               columns: [{ name: 'Currency', type: 'Text', description: 'Where the cash is held' },
                         { name: 'Haircut_Posted', type: 'Percent',
                           description: 'The haircut where the bank posts it' }] };
const ASSETS = { Collateral_Assets: { widget: 'Container', value: null, description: 'Assets',
                                      sub_fields: { Cash_Collateral: CASH } } };
const PAPER = { Instrument: { types: { NettingCollateralSet: ['Paper'] },
                              sections: { Paper: ASSETS } }, docs: null };
const papered = await drawer('FieldView', { state: { schema: PAPER }, dispatch: () => {} });
const heads = (edits) => (papered('DescriptorPanel', {
  title: 'T', fields: ASSETS, of: { store: 'Instrument', type: 'NettingCollateralSet' },
  values: { Collateral_Assets: { Cash_Collateral: [{ Currency: 'USD', Haircut_Posted: 2 }] } },
  tables: edits, onAmend: edits ? async () => null : undefined,
}).match(/<th[^>]*>.*?<\/th>/g) ?? []).map(words);
check("a collateral table's columns are headed by their names in words, each its declared "
        + 'sentence behind it, on the paper form and read back alike',
      'the raw keys as heads, "Haircut_Posted" with nothing behind it; or the table\'s own '
        + 'sentence under every column, its declaration named without the column',
      [heads(true), heads(false)],
      [['CurrencyWhere the cash is held', 'Haircut PostedThe haircut where the bank posts it'],
       ['CurrencyWhere the cash is held', 'Haircut PostedThe haircut where the bank posts it']]);

done();
