// Drives `src/vols.ts` where the eye cannot: the expiries a surface carries, their tenor labels,
// how many nodes each smile stands on, and the column a term structure reads.
//
//   node web/scripts/vols_check.mjs [surface.json]
//
// The file is `{description, data}` - a `.Curve` payload's own two halves, as `GET /book` serves
// them. With none, only the synthetic arity-4 space below runs.

import { readFileSync } from 'node:fs';
import { check, done, load } from './check.mjs';

const vols = await load('vols');
const { tenorLabel } = await load('tokens');

function read(title, description, data) {
  const arity = data[0].length;
  const axes = vols.axisNames(description, arity);
  const keys = vols.sliceKeys(data);
  console.log(`\n== ${title}: ${data.length} rows, arity ${arity}, axes ${axes.join(' / ')}`);
  if (keys.length) console.log(`   ${axes[2]} slices: ${keys.join(', ')}`);
  for (const key of keys.length ? keys : [undefined]) {
    const shaped = vols.shape(vols.triples(data, key));
    const grid = vols.mesh(shaped);
    const x = vols.neutralX(shaped.xs);
    if (key !== undefined) console.log(`   -- ${axes[2]} = ${key}`);
    console.log(`   expiries ${shaped.expiries.length}: ` + shaped.smiles
      .map((s) => `${s.label}(${s.expiry.toFixed(4)}, ${s.points.length} nodes)`).join(' '));
    console.log(`   x grid ${shaped.xs.length}: ${shaped.xs[0]} .. ${shaped.xs[shaped.xs.length - 1]}`);
    console.log(`   mesh ${grid.expiries.length}x${grid.xs.length}, ${grid.filled} of ` +
      `${grid.expiries.length * grid.xs.length} cells filled between nodes`);
    console.log(`   term structure at ${axes[0]} ${x}: ` + vols.termStructure(shaped, x)
      .map(([e, v]) => `${tenorLabel(e)} ${(v * 100).toFixed(3)}%`).join('  '));
  }
}

// a two-dimensional space: two slices, three expiries, four x nodes, every cell quoted
const SPACE = [];
for (const tenor of [1, 5]) {
  for (const expiry of [7 / 365, 0.5, 2]) {
    for (const x of [-0.2, 0, 0.2, 0.4]) {
      SPACE.push([x, expiry, tenor, 0.2 + 0.01 * tenor + 0.3 * x * x - 0.02 * expiry]);
    }
  }
}

const file = process.argv[2];
if (file) {
  const surface = JSON.parse(readFileSync(file, 'utf8'));
  read(file, surface.description, surface.data);
}
read('synthetic Space', '(moneyness, expiry, tenor, volatility) quads', SPACE);

// --- a normal vol reads in basis points. Each check names the MUTATION it kills.
const DECLARED = { Distribution_Type: { widget: 'Dropdown', value: 'Lognormal' } };
check('a surface quoting normal vols reads in basis points, a lognormal one in percent',
      'every vol read per unit as a percent, a normal 0.85% where a desk quotes 85bp; the block\'s '
      + 'own Distribution_Type left unread; or a surface declaring none read as normal',
      [[DECLARED, { Distribution_Type: 'Normal' }], [DECLARED, {}], [undefined, {}]]
        .map(([fields, values]) => vols.volText(0.0085, vols.quotesNormal(fields, values))),
      ['85 bp', '0.85 %', '0.85 %']);
check("a curve stated as values reads as its points beside its line: each tenor as a desk says it "
      + 'and each value as the curve states it, under the names its declaration gives them',
      "the table dropped for the line alone, which leaves a desk no number to check a curve by; or "
      + "the tenor shown as the engine's year fraction; or the values reordered against the tenors",
      [vols.curvePoints([[0.25, 0.0712], [2, 0.0735], [10, 0.08]],
                        'The zero curve as (tenor, rate) pairs'),
       vols.curvePoints([[1, 0.5]]).heads],
      [{ heads: ['tenor', 'rate'], rows: [['3M', '0.0712'], ['2Y', '0.0735'], ['10Y', '0.08']] },
       ['tenor', 'value']]);
check('a curve stepping a day after a tenor reads the far side of each step in days, so the two '
      + 'points of a step are told apart; a curve repeating no tenor reads every one as a desk does',
      'both sides of a step read as the one tenor, two rows named 1W with two values; every tenor '
      + 'read in days; or a date repeated on a date axis read as a count of days',
      [vols.curvePoints([[7 / 365, 0.14], [8 / 365, 0.15], [1, 0.15], [366 / 365, 0.19]]).rows
        .map(([tenor]) => tenor),
       vols.curvePoints([[46237, 1], [46237, 2]], 'prices as (excel date, price) pairs').rows
        .map(([date]) => date)],
      [['1W', '8D', '1Y', '366D'], ['2026-08-03', '2026-08-03']]);
done();
