# API

Everything in Derivus is based off a *Context*. All calculations are constructed with reference
to one.

!!! note "Curve convention"
    Interest rate curves typically start one day from now, i.e. $1/365\approx 0.00274$. A curve
    without a knot at time 0 flat-extrapolates its first rate back. A knot at time 0 is harmless
    under the `Linear` and `Hermite` interpolations (the job skeleton carries one, under the default
    `Linear`), but under `LinearRT` and `HermiteRT` the rate is recovered by dividing by the query
    tenor, so a query at exactly 0 on such a curve has no rate (0/0) - see
    [Price Factor Interpolation](json/model_configuration.md#price-factor-interpolation).

## The Context

A `Context` holds the loaded JSON config, market data, deal hierarchy, and calendar metadata. All
calculations read from it. Once a context is loaded, you can reuse it for multiple calculations
(e.g. revalue, then run a Monte Carlo simulation, then run a hedge optimisation) without re-parsing
the JSON.

```python
import derivus as rf

cx = rf.Context()
cx.load_json('fxfwd.json')
```

(The alias is arbitrary: these pages use `rf`, the README `dv`.)

A context can hold *multiple* loaded configurations — `cx.parsed` holds one `Config` per content
of a `MergeMarketData.MarketDataFile` a job referenced, keyed by the sha256 of the file's bytes and
parsed only on a miss for those bytes, and `cx.digests` the digest each named file last read;
`cx.held` maps a name to the bytes it is read as in place of its path's, which a replay fills
with the content the record holds for a run.
`cx.load_json(job, parses=store)` takes each parse from a `utils.LRUCache` outliving the context,
pickled there under its digest and unpickled into the context's own copy, which is how the
service's live book parses a file once for every request over it. A job
carrying only inline `ExplicitMarketData` builds a fresh `Config` that is never cached, and a job
with no `MergeMarketData` block reuses `cx.current_cfg` and mutates it in place. The most recently
loaded config is always `cx.current_cfg`. All
calculation methods read from `cx.current_cfg`, so to switch which configuration is active you
re-load (or assign `cx.current_cfg` directly to a previously-cached `Config`).

The active configuration exposes:

- `cx.current_cfg.params` — the merged market-data dictionary (`'System Parameters'`,
  `'Price Factors'`, `'Price Models'`, `'Correlations'`, etc.). Mutate this directly to override
  loaded market data.
- `cx.current_cfg.deals` — the deal hierarchy (`'Calculation'`, `'Deals'`, `'Attributes'`).
- `cx.current_cfg.holidays` — the calendar definitions parsed from the XML calendar file the job
  named, kept in `cx.parsed` by the file's sha256 like a market data file, since calendars are
  shared across configurations.

## Running a calculation

Six calculation types are supported. Three have an explicit method, and all six run from the
JSON-driven dispatcher; every field each reads is in the [Calculations](json/calculations.md)
reference:

| Method | JSON `Calculation.Object` | Purpose |
|---|---|---|
| `cx.Base_Valuation(overrides)` | `BaseValuation` | Single-point MTM revaluation |
| `cx.run_job(overrides)` | `ScenarioValuation` | One date against each of a batch of given markets, the scenarios priced together in passes |
| `cx.Credit_Monte_Carlo(overrides)` | `CreditMonteCarlo` | Path-dependent simulation (CVA / FVA / PFE) |
| `cx.Hedge_Monte_Carlo(overrides)` | `HedgeMonteCarlo` | Same simulation engine, used to solve a dynamic hedging problem (DiffSolver) |
| `derivus.run_simm(cx.current_cfg, overrides)` | `SIMM` | ISDA SIMM sensitivities (a CRIF) by bump and revaluation, the book compiled once and its market moves the scenarios of one scenario valuation, or under `Method: Graph` each row the move's derivative off one backward pass per trade, and each netting set's margin off it |
| `derivus.run_saccr(cx.current_cfg, overrides)` | `SACCR` | The SA-CCR exposure at default of each netting set, off one base valuation of the book and each trade's declared terms |
| `cx.run_job(overrides)` | (any of the above) | Runs the class the loaded JSON's `Calculation.Object` names through its `run`, which each method above is one line onto |
| `cx.validate()` | (any of the above) | Reports what would stop the loaded job running, without running it |
| `cx.describe()` | (any of the above) | Reports what the engine made of the loaded job, without running it |

Use `run_job()` when the JSON itself fully specifies which calculation to run:

```python
cx = rf.Context()
cx.load_json('BaseValuation.Test1.json')
calc, out = cx.run_job(overrides={})
```

Use the explicit methods when you want to run a different calculation than the JSON specifies (for
example, running a Credit Monte Carlo against a JSON originally written for Base Valuation).

Each method returns a `(calc, out)` tuple — the calculation object (useful for inspecting state
post-run) and the output. `out` is a dict for `Base_Valuation` and `Credit_Monte_Carlo`; for
`Hedge_Monte_Carlo` it is a `HedgeRuntimeExecutionResult` attribute object, not a dict (below).

### Base Valuation

A single-point theoretical price, the cheapest calculation.

```python
calc, out = cx.Base_Valuation(overrides={'Run_Date': '2024-08-01', 'Currency': 'USD'})
out['Results']['mtm']
```

returns a pandas DataFrame:

```
Test	NettingCollateralSet	0.0
	341	FXNonDeliverableForward	-343.123474121
```

So the market value at 1 August 2024 of the forward is -343 USD. The output structure depends on
the deals loaded; `out['Results'].keys()` enumerates everything that's available.

When `Greeks` is set on the calculation, additional dataframes appear in `out['Results']` for
first-order (and optionally second-order) sensitivities by risk factor.

### Credit Monte Carlo

Monte Carlo simulation over a configurable time grid. Used for path-dependent metrics like
exposure profiles, CVA, FVA.

```python
params = {
    'Time_grid': '0d 2d 1w(1w) 3m(1m) 2y(3m)',
    'Run_Date': '2024-08-01',
    'Currency': 'ZAR',
    'Simulation_Batches': 2,
    'Batch_Size': 512,
    'Random_Seed': 6126,
    'Calc_Scenarios': 'No',
    'Generate_Cashflows': 'Yes',
    'Dynamic_Scenario_Dates': 'Yes',
}
calc, out = cx.Credit_Monte_Carlo(overrides=params)
```

```python
out['Results']['exposure_profile']
```

```
             EE        ENE      PFE_95
2024-08-01    0.000000   0.000000    0.000000
2024-08-03    1.809047  -1.712285    0.000000
2024-08-08   25.414378 -23.905112  201.102859
...
```

**EE** is the Expected Exposure (the mean of the mark clipped at 0 below), **ENE** the Expected
Negative Exposure (the mean clipped at 0 above, so never positive). The peak column is named for
its percentile — one `PFE_<p>` per entry in the calculation's `Percentile` field, default `95`,
comma-separated for several — so there is no column called plain `PFE`. The result is a pandas
DataFrame and so can be plotted via `.plot()`.

!!! note "Sharding with `runparallel`"
    `Credit_Monte_Carlo(runparallel=True)`, or `run_job(runparallel=True)` on a `CreditMonteCarlo`
    job, runs one worker process per visible CUDA device (one on a box without CUDA); an integer
    asks for exactly that many workers, sharing devices. Workers take contiguous ranges of the
    batches and every batch is seeded from its global index, so the result
    does not depend on the worker count; a remainder of `Simulation_Batches` that does not divide
    by the worker count is not run. It returns a dict of LISTS, one entry per worker under each of
    `Results`, `Stats`, `Params`, `Reference` and `Job`, rather than `(calc, out)`: pool the `mtm`
    and re-summarize, since `EE`/`ENE` average over equal shards and a `PFE_<p>` percentile does
    not.

### Hedge Monte Carlo

A specialisation of Credit Monte Carlo wired into a differential-ML hedging solver (DiffSolver).
The same scenario engine generates trajectories which are consumed by a backward-DP value-function
solver that hedges a portfolio of liabilities by trading a configured set of futures or other
instruments. See [Hedging](hedging/overview.md) for the `Hedging_Problem` configuration contract.

```python
calc, result = cx.Hedge_Monte_Carlo(overrides={'Random_Seed': 42})
result.policy_artifact
```

`Hedge_Monte_Carlo` returns `(calc, result)` where `result` is a `HedgeRuntimeExecutionResult`
(`hedge_bundle.py`) — a plain attribute object with `bundle`, `runtime`, `evaluation_summary` and
`policy_artifact`, and **no** `__getitem__`, so `result['Results']` raises `TypeError`.

When `Execution_Mode` is `solve_hedge`, the solver fits the value function in-process:
`result.policy_artifact` is the fitted value function, `result.evaluation_summary` the held-out
verdict with the solver's own numbers (`diagnostics`, `comparison`, `ladder`). When `Execution_Mode` is
`simulate_only`, only the scenario bundle is computed and the no-trade baseline is run (useful for
offline analysis).

## Checking a job before running it

`cx.validate()` reads the loaded job and returns what would stop it running, as a JSON-serializable
dict. It runs nothing, prices nothing and changes nothing:

```python
cx = rf.Context()
cx.load_json('fxfwd.json')
cx.validate()
{'deals': {'FWD1': ['Sell_Discount_Rate is required']}, 'factors': ['InterestRate.ZAR'],
 'calculation': []}
```

- `'deals'` — the authoring messages of every deal in the book, keyed by the deal's `Reference`
  (the walk position, as `#3`, where that is blank or repeated). These are the rules a deal states
  about itself: a field it cannot price without, a value that is not what that field declares —
  a number, a `{".Timestamp": ...}` date, one of a menu's own strings — or a rule spanning
  several of its fields.
- `'factors'` — every price factor the book names that the market data has no `Price Factors` block
  for, spelled as the key you would add. A factor with no block is never built, so the deals that
  reference it are dropped from the portfolio when the run reaches them.
- `'calculation'` — what the `Calculation` block's own declarations say against it, or that its
  `Object` names no calculation: a field it must state (`Currency is required`) or a value that
  is not what its field declares. A run refuses the block by name for the same messages, and a
  refused block is not walked, so `'factors'` is empty beside it.

All three empty means nothing here can tell you the job will fail. A field a deal's declarations
require left out, stated null or blank (a zero is a number stated) stops that deal pricing: the
run's compile drops it, or keeps it at zero under `Exclude_Deals_With_Missing_Market_Data: No`,
and counts it under `Deals Skipped`, its reason the sentence naming the deal and the field
(`FXO: Strike_Price is required`), the rest of the book priced. A netting set or a structure
holding children that leaves one out stops every run of the job, refused by name before anything
compiles, since nothing can price around it. Any other message never stops a deal pricing: the
engine still fails exactly where it always failed, and this says so first. **Held by**
`tests/test_declared_defaults.py::test_a_deal_leaving_a_term_out_prices_nothing`,
`tests/test_fork_pricing_failures.py::test_a_document_saying_no_keeps_every_deal_its_compile_could_not_read_at_zero`,
`tests/test_service.py::test_a_book_leaving_a_required_field_unstated_is_refused_by_name_by_each_of_its_runs`.

`cx.describe()` answers the other question — not what is wrong with the job, but what the engine
made of it. Also read-only, on the same discovery walk:

```python
cx.describe()
{'deals': {'FXForwardDeal': 2, 'NettingCollateralSet': 1},
 'collateralized_sets': [],
 'factors': {'resolved': ['FxRate.USD', 'FxRate.ZAR', 'InterestRate.USD'],
             'missing': ['InterestRate.ZAR']},
 'calculation': {'Object': 'BaseValuation', 'Base_Date': Timestamp('2024-06-28'), ...}}
```

- `'deals'` — the book counted by the `Object` each deal was constructed from. A node whose `Object`
  names no deal type is counted under nothing: it keeps that name and nothing else, and
  `validate()` is where it is reported, by its walk position and the name as authored.
- `'collateralized_sets'` — the `Reference` of every netting set a run collateralises: one stating
  `Collateralized` as `'True'`, and no other spelling.
- `'factors'` — the same walk as `validate()`, both halves this time: `resolved` is what a run would
  build, and `missing` is the want-list `validate()` returns on its own. Under a refused
  `Calculation` block both are empty and its messages sit beside them under `'calculation'`.
- `'calculation'` — the `Calculation` block as loaded.

## Patching market values and replaying a run

The market data splits in two. A price factor field declared `bind='value'` is one whose CONTENT
the engine reads and nothing else depends on — a spot, the rate column of a curve, the vol column of
a surface, a calibrated model parameter, a market implied correlation, a recovery rate. Everything
else is STRUCTURAL: change it and the job is a different program. A curve splits *inside* itself,
since its knots size the tenor grid while its rate column is content.

```python
patch = cx.market_patch()          # {factor_name: {field: content}} - the values half, all of it
patch['FxRate.ZAR']['Spot'] = 1 / 19.0   # base currency per rand: USDZAR at 19.0 on a USD book
cx.patch_market(patch)             # applied in place; anything structural raises, naming it
```

The values half spans BOTH market sections. A `Market Prices` quote block contributes the
rows of its own quote table (`Points` for a curve strip or an FX smile, `European_Options` for an
option ladder) — the mid, the two-way, the timestamp — as `{block_name: {table: [{...} per row]}}`,
index-aligned with the block's own row order (which is structural, so a changed row count refuses
naming both lengths). Per row the patch is a delta: a named field replaces, an omitted field keeps,
a JSON `null` clears a two-way side or a timestamp and refuses on the mid — a mid is moved, never
cleared. A `null` in the DOCUMENT is an absence, so `patch_market(market_patch())` is the identity:
neither hash moves. A patched quote re-bootstraps nothing — the written factors stand, `values_hash`
records the board honestly, and the consumer that reads quotes at execute time is
`Quote_Propagation`'s ride. The live book is deliberately stricter: `/book/market` refuses a
quote-values patch and names the quote-update path (which bootstraps atomically) as the remedy.

`patch_market` takes what `market_patch` emits. Two verbs hash the two halves:

| Verb | What it hashes |
|---|---|
| `cx.plan_hash()` | the program — `params` and `deals`, less every value-bound field, `Random_Seed` and `Quasi_Seed`, and the calendar's weekend rules and holidays |
| `cx.values_hash()` | what `cx.market_patch()` emits less its clocks, so a board re-read at the same prices is one market |

Both are sha256 over a canonical dump and pure functions of the loaded config: they run nothing,
price nothing and change nothing. The plan covers the `Calculation` block too, so `Batch_Size` and
`Simulation_Batches` move it — they change the realized numbers.

A reported number is replayable from five coordinates:

```python
calculation = cx.current_cfg.deals['Calculation']
(cx.plan_hash(), cx.values_hash(), rf.__version__, calculation.get('Random_Seed'),
 out['Stats']['Quasi_Seed'])    # the Quasi_Seed the run read: stated, else its default
```

`rf.__version__` is the engine version, and the two seeds are coordinates of their own because
they belong to neither hash: `Random_Seed` seeds a credit or hedging Monte Carlo's scenarios, null
for a base or a scenario valuation, a SIMM and an SA-CCR, which declare none, and `Quasi_Seed`, which every calculation
declares, its quasi-random draws, a pricer's inner paths among them. Two runs agreeing on all five
report the same numbers, so one plan can be compiled once and re-run against many value sets — and
a run whose engine version differs is not a replay, because a code change may legitimately
reassign the RNG substreams.

## Overrides

Every calculation method accepts an `overrides` dict that updates the JSON's `Calculation` section
just before execution. Common overrides:

- `Run_Date` — switch the valuation date without editing the JSON. The runner sets it from the
  document's `Base_Date` before overrides apply, so overriding `Base_Date` alone does not move the
  date (a `SIMM` or an `SACCR` run is the exception: each reads `Base_Date`)
- `Currency` — change the reporting currency
- `Quasi_Seed`, `Random_Seed`, `Batch_Size`, `Simulation_Batches` — control Monte Carlo
  reproducibility and size, `Quasi_Seed` a pricer's inner paths under every calculation and
  `Random_Seed` a Monte Carlo's scenarios;
  on a CUDA device a credit Monte Carlo reports what it held at its peak beside what the device
  has (`Stats.Device_Memory`), and warns where the peak passed the device, since the driver pages
  such a batch over the bus rather than refusing it
- `Greeks` — Base Valuation sensitivities (`'No'` / `'First'` / `'All'`); a Monte Carlo turns
  gradients on per sub-block (`Gradient`) and picks its variables with `Gradient_Variables`
  (`'All'` / `'Factors'` / `'Implied'`); `Gradient_Total: 'Yes'` reports the blocks' gradients
  as one sum, `grad_xva`
- `Time_grid` — re-shape the simulation time grid (Credit Monte Carlo reads it as `Time_grid`,
  Hedge Monte Carlo as `Time_Grid`)

Overrides merge **deeply** into the loaded `Calculation` object: a nested dict is merged key by key,
so `{'Hedging_Problem': {'Solver': {'Object': …}}}` changes exactly that entry and leaves the rest
of the block alone. Only non-mapping values replace — a sub-dict never wholesale-replaces its
target, so keys you meant to drop by passing a complete sub-dict survive the merge.

## Inspecting and modifying loaded data

`cx.current_cfg.params` exposes the full market-data tree of the active configuration as nested
dicts. To override a single price factor's spot before running a calculation:

```python
cx.current_cfg.params['Price Factors']['EquityPrice.AAPL']['Spot'] = 200.0
calc, out = cx.run_job(overrides={'Run_Date': '2024-08-01'})
```

Similarly, `cx.current_cfg.deals['Deals']['Children']` is a list of deal definitions you can
append to or mutate. Calling `cx.run_job()` after mutating either of these picks up the changes —
there's no implicit cache that needs to be invalidated.

## Output structure

A base or a scenario valuation returns `(calc, out)` where `out` is a dict with three top-level keys, as
does a credit Monte Carlo; a `SIMM` or an `SACCR` run returns `Stats` and `Results` only.
(A hedge run returns a
`HedgeRuntimeExecutionResult` instead of a dict — see [Hedge Monte Carlo](#hedge-monte-carlo).)

- `'Netting'` — the internal `DealStructure` tree. Useful for developers walking the hierarchy.
- `'Stats'` — a dict of timing and counter statistics from the run, under `Files` the sha256 of
  the market data file and the calendar the job named, and of the `Mapping` and `Parameters` a
  SIMM or SA-CCR calculation names, and the `Quasi_Seed` it drew on beside the
  `Random_Seed` a Monte Carlo reports.
- `'Results'` — the user-facing dataframes / arrays. Keys vary by calculation type; see the
  [Output](output.md) page.

## The same verbs over HTTP

One vocabulary, two bindings. Everything above is the in-process binding; `derivus.service` is the
same verbs over HTTP. The pass-through reading holds for `/validate` — build a
`Context` from the posted job, call `validate()`, serialise what comes back — while `/schema` and
`/schema/job` serve the declarations and the job skeleton as data; it does not hold for the rest:
`/describe` adds its own cost estimate, each price factor's process as a run resolves it
(`processes`) and each interpolated type's scheme (`interpolation`), `/execute` its lanes, queue and attestation, and the book,
projection and queue verbs are a layer of logic and state that exists only here (the plan cache, the
compute executor's priority queue and result store, the risk cache, `DV_HOME/xva.json`, the
Bloomberg job, the metronome tick). A browser SPA, an MCP binding, a marimo notebook and an Excel
add-in are clients of the same endpoints, so nothing specific to any one of them belongs on the
surface. `fastapi` and `uvicorn` are the `service` extra, imported only there, so `import derivus`
needs neither:

```
pip install derivus[service]
DV_Service --port 8000
```

Every route, its method and what it does is on [HTTP API](http_api.md), generated from the
service's own declarations; a running service describes each in full at `/docs` and
`/openapi.json`. What follows is the contract those routes share.

THE BLOTTER'S TWO DATA VIEWS are `/book/risk` and `/book/xva`, and they are not the same kind of
thing. Risk is whole-book and counterparty-blind, answered inline and cached on the content of
everything the run reads, so a client polls it on the same beat it polls `/book`; it is read in the
quotes the book's factors are built from, refitted once per market and kept by the market's hash, so
a booking does not refit, and a block that cannot carry a quote derivative is named in
`quote_note` and read on its factors while the rest stays in quotes. Each FX spot is read on its
pair as the market's vol surfaces order it, and each vol surface's vega by expiry
(`service.read_on_pairs`), the one reading the Risk tab and `book_risk_summary` show (**Held by**
`tests/test_service.py::test_the_risk_reads_the_rand_on_usdzar_and_the_surface_s_vega_by_expiry`).
A book in which nothing
prices - closed out, of sets and structures holding nothing, or of a cap on its optionlet list or a
swaption on its legs whose every child is ignored - reads as an empty book with no run
(`schema.live_deals`; **Held by**
`tests/test_service.py::test_what_holds_trades_all_ignored_reads_as_an_empty_book`). XVA is per
netting set and a CACHED PROJECTION: a credit Monte Carlo simulates the whole set and must never
ride a tick, so `DV_HOME/xva.json` holds the last recalc of each set — written atomically, one row
at a time — and a desk asks for a FULL or PARTIAL recalc when it wants the file to move. Every
set is run twice: as written with the CVA alone on, off which its row reads every number but the
FVA, its exposure and peaks unweighted by survival, and with the FVA alone on, off which it reads
the FVA, a collateralised set with a margin period of risk at both periods 0 so it funds what its
collateral leaves rather than its closeout; its increment reads it the same way. Where the
calculation states no funding curve the set funds at no spread and is run once, with the CVA
alone on, its FVA 0.0. The
projection is a mosaic on purpose: each row carries its own `as_of`, a partial recalc moves only
the rows it names, and staleness is data rather than a failure. Each row carries `held`, what its
set's terms say the bank holds as they state it - its `Opening_Balance` in its `Balance_Currency`,
null where they do not collateralise it; `after_collateral`, its last run's expected exposure on
the base date, the profile's first row, where the set's value is net of the collateral it holds
(a received haircut taken off), in the run's `currency` and null where it never ran; and a failed
row `missing`, the price factor its run wanted with what supplies it, as `/book/dependencies`
answers one. A run that reports an exposure, a CVA or an FVA that is not a number is a failed run,
as one that skipped a deal is: its row lands `failed` naming what it reported as no number, a
credit charge fails saying the same, and the view answers. A row lacking a column every run files
is no row this version filed: it reads `failed`, saying so and to recalc the set, and none of its
numbers is read (`service.projection_entry`). **Held by**
`tests/test_service.py::test_a_run_that_reports_no_number_lands_failed_saying_which_and_the_view_answers`,
`::test_a_row_lacking_a_column_every_run_files_is_not_read_until_its_set_is_recalced`,
`::test_a_set_holds_what_its_terms_state_as_they_state_it`,
`::test_a_set_s_exposure_after_collateral_is_its_run_s_expected_exposure_on_its_first_day`,
`::test_a_set_s_exposure_is_its_cva_run_s_unweighted_by_survival_and_its_fva_its_funding_run_s`,
`::test_a_set_funded_at_no_curve_is_run_once_and_reads_as_its_two_runs_to_the_bit`,
`::test_a_margined_set_s_row_reads_its_fva_off_the_set_at_both_periods_0`,
`::test_a_margined_set_s_increment_reads_its_fva_off_the_runs_at_both_periods_0`.
What ONE trade does to a set's
XVA is the what-if's question instead - `POST /book/price` with `xva_increment: true` and a
candidate, a `quote_id`, or the `deal_path` of a trade the book already holds, which splices
nothing - answered under `stats.Increment` as with, without and the increment
for the CVA, the FVA and, under `peaks`, the peak of each exposure column, each side
`{value, day}` as on a row's `peaks`: the set's credit Monte Carlo run
on the same paths with the trade and with the trade beside its mirror, held short as the record
holds a short - a pair worth nothing on every path.
Against the set's row the difference would carry the set's own Monte Carlo noise, a trade dated
where the set's grid has no row reshaping every path the run draws. Both sides therefore run on
the dates of the set with the trade in it and are read as a difference: the side without the trade
is not the set's row, which runs on the set's own dates, and a limit's headroom on the charge is not
the row's headroom less the increment.

WHAT A CREDIT RUN RUNS AT is its calculation: the book file's `Calculation` block and, on a desk
that records, the `calculation` policy's `CreditMonteCarlo` block laid over it key by key, a
container it states replacing the file's whole. That is the OFFICIAL calculation - on a desk that
keeps no record it comes with the document - and the recalc, the increment and every other credit
run of the live book start from it, while a credit job posted whole to `/execute` or `/prepare`
states its own and reads no policy; a recalc lays its own floor under both - deterministic
deflation and hazard rates, no gradient - and switches on, against the set's counterparty, the
one adjustment each of its two runs reads, and one stating no path count runs at the engine's
declared default,
1,024 paths in one batch. `POST /book/calculations` `{calculations, actor}`
declares the policy under `admin`, each block judged against its type's declarations before
anything is filed, and `GET /book/calculations` answers the one in force with its `blob` and
`lsn`, nulls where none is declared. A seat's own dials - a named calculation, the
`calculation_overrides` of a what-if - go over the official calculation and are not official.
`GET /book/xva` answers beside its rows `funding`, `{cost, benefit}`: the two curves a recalc asked
now would fund its FVA at, a null for one its calculation does not state, which the engine reads as
the risk-free curve, so it funds at no spread. A row says what its own run cost; `funding` says
what the next one funds at. Where the policy in force states a block the engine refuses, the
recalc refuses by name and the view still answers its rows, `funding` carrying two nulls and the
sentence under `refused`.

A COUNTERPARTY CREDIT LIMIT is declared on a desk that records: `POST /book/limits`
`{limits, actor}` declares the `limits` policy under `document`, `{entity: {amount, currency}}` with
the amount above zero, an entity the record does not hold refused by name, the document stated
whole so a limit left out is withdrawn, and the answer `{recorded, blob, changed}` listing each
limit the filing moved, set or withdrew as `{field: entity, was, became}`; `GET /book/limits`
answers the one in force with its `blob` and `lsn`, nulls where none is declared. `GET /book/xva`
then answers `limits` beside its rows, one entry per limited entity:
`{entity, name, limit, clients, usage, headroom, sets, unrun, stale, breached, not_comparable}`.
`usage` is the sum of the peak PFE of every netting set the book carries against the entity or an
entity under it, `clients` those entities, the limit's own among them, `sets` how many it sums,
`stale` how many of those the book has moved under since their run (the row's `moved`), each at
its last peak, and `unrun` how many have no finished run or a peak that is not a number; where any
is unrun `headroom` is null, a stale one standing in both at its last peak, where every set is
unrun `usage` and `breached` are null too,
and an entity with no set uses 0.0. A limit in another currency than the rows', or rows at
different percentiles, are not added: `usage`, `headroom` and `breached` are null and
`not_comparable` says why.
An increment whose set draws on a limit answers the entries under `stats.Increment.limits`, each
at the usage with the trade beside `usage_without` and `breached_without`, the usage without it
and whether that is above the limit, null where not comparable. A breach is reported and nothing
is blocked. On a desk keeping no record the list is empty and both routes
answer 404.

THE POLL IS `GET /book/status`. Its `etag` names the book's text, so a client fetches the book only
where it moved, and under a spine home its `spine.paper` is the LSN of the last entity or agreement
declaration standing, so a client holding the paper re-reads it only where that moved, and its
`spine.close` is `{market, stands}`: the market the record designates for the P&L, null where it
designates none, and whether an official close is declared on it. A poll with
nothing moved - the book's text, the files it names, the XVA file, the record and the day - parses
and opens nothing, and so does one of `/book/risk`, which asks its seat's admission first all the
same; `/book/xva` keeps its `funding` the same way and reads its rows on every ask.
`GET /book/quote/{quote_id}` answers a pending quote's pins without the values vector behind
them, which the service keeps once per market beside the pending files.

The book's FILE is the source of truth: every client — the web UI, an MCP tool, the Excel add-in —
reads and writes it through these verbs, so a deal booked by one appears to the others on their
next etag poll. Deals are addressed by positional `deal_path` (`"0/2/1"`), because references are
not unique in a book. A write is read-edit-write AGAINST THE ETAG IT READ, and the edit runs
outside the book's lock: a read or a booking never waits behind a tick's bootstrap, and a write
that lands in between costs the edit a redo on the document that now stands rather than costing
the other client its wait — three passes, the last of them under the lock, so an edit that keeps
losing to shorter ones still lands. An edit that APPENDS to the record before it writes — the
acceptance always, `POST /book/deals` under a spine home — takes the lock for the whole act
instead, a redo being a second run of what the first pass already filed.

UNDER A SPINE HOME THE BOOK PRICES AT ITS NET. The verbs that price the live book - `/book/risk`,
`/book/xva`, `/book/price`, `/calculations/run` and a quote's risk-impact step, beside `/execute`
and `/prepare` - price it compiled: every position the record holds written at its net, the same
terms' second node under one set ignored as the first one's clip, every print the declared
sources order filled in, and every netting set a declared agreement materialises on the terms the
record holds for it, the file's own copy being what `GET /book/reconcile` compares; a credit run of
the live book is written the `calculation` policy's block over the file's own as well, which a job
posted to `/execute` or `/prepare` is not. A deal the file holds that nobody booked prices as written, one unit,
outside the P&L until `POST /book/deals` `{action: 'fill', deal_path}` takes it on, a fill of one
under its own reference that moves no number; `GET /book/reconcile` names each such deal under
`in_file_not_in_record`, on a file nothing has pinned as on any other. Every deal type declares which of its fields are
amounts (`sized` on the descriptor, `magnitude` for an amortisation step, which scales and never
takes a short's sign),
which says the side a short flips (`side`), and which dates settle cash it builds no schedule for
(`settles`, each payment's currency, amount and sign, which the diary announces); a structure's legs carry its size, and a block stating
none of its type's amounts refuses a position other than one unit by name.

`mapping['Instrument']` also publishes `containers` — the deal types that accept `Children`
(`Deal.accepts_children` emitted into the store), so a client can tell a leaf from a structure
without importing the engine. `mapping['Structure']` publishes the desk's quotable structures —
the vernacular a salesperson says, the parameters, the legs and the recipe — which is what
`POST /book/structure` runs and a client renders a quote ticket from.

A posted job is a job *file* — the same document `load_json` reads, parsed by the same decoder, so
its `.Curve`, `.Timestamp` and `.DateList` tokens travel as themselves. Beside `Calc`, `/execute`
reads four top-level keys — `Patch`, `plan_id` (below), `lane` (`telemetry | curiosity |
standing`, default `curiosity`) and `actor`, the seat the QUEUE admits the job under where a spine
home carries a capabilities document; the lane decides the scope asked for, a standing run being
the only one that files anything. **`actor` rides every verb that queues work for a caller** —
`/book/price`, `/calculations/run`, `/book/solve`, `/book/model`, `/book/xva`, `/book/setup`,
`/book/structure`, `/book/marks`, `/book/close`, `/book/settlements`, `/book/bloomberg` and
`/book/securities/verify`, and as `?actor=` the reads that value, `/book/risk` and `/book/pnl` read
to now or with `explain=true`, which are admitted as a what-if is — and the poll paths (the diary
read, the metronome's tick) name none and run under `DV_SPINE_ACTOR`. An `actor?` is optional only
on a home declaring no capabilities document, where an unnamed request runs under `DV_SPINE_ACTOR`;
under one, a request naming no seat is refused 422:

```json
{"Calc": {"...": "..."}, "Patch": {"FxRate.ZAR": {"Spot": 0.05263}}}
```

`Patch` is a values delta, exactly what `patch_market` accepts (the spot above is USDZAR at 19.0
on a USD book, 1/19.0), and it is applied *before* the hashes are taken — so `values_hash`
describes what actually ran.

**Who is asking.** The reads by node — `/book/positions`, `/book/pnl`, `/book/cash`,
`/book/collateral`, `/book/reconcile`, `/book/diary`, `/book/activity` and `/book/worklist` —
take the seat reading as `?actor=` - a seat that may act at a node sees the rows it acts on,
whichever verb it holds there: the positions and the P&L under its nodes, every total summed over
them alone, the diary and the reconcile rows of the instruments held there - their amounts the
book's own compile at the instrument's net, presentation and not a per-node compile - the calls
of the agreements a position there sits under, and the money and the strip of the books it holds
a grant at, so a node seat reads neither; one reading unnamed on a box
checking no token is the deployment's own view, the whole book. A read runs under no requester:
the diary it compiles is the hub's own cache, admitted under `DV_SPINE_ACTOR`, so no read files
a denial. This is presentation while one class key opens every body. A deployment naming a key
set has every request but the doorbell carry an ID token whose subject is the seat
([Security](deployment.md#security)).

**The back office and the paper.** `POST /book/transition` files what the back office moved - a
payment, a premium or a fee under `settle`, a confirmation under `confirm`, collateral or margin
under `collateral`, the record reading which act a transition is off its body - and a payment names the
declared `agreement` it was paid under, the one its diary row carries, which the service requires
where the row's key is due under more than one netting set. Money settles a row once what moved
against it in its currency reaches its amount, compared in that currency's minor units; less leaves
the row `due` with what is `settled` and what is `outstanding`, which `/book/worklist`,
`/book/close/check` and `/book/settlements` read as what it still owes, and a `settled` stating no
amount settles it whole. Money a party has not paid holds no close: `/book/close/check` names it
under `unsettled` with what is `outstanding` and its `age` in days, and it stays on the diary -
the official close carrying it once the book's day has passed it - on the worklist and in every
later day's settlement file until it moves, each `/book/xva` row carrying what its
client owes overdue (`overdue`) beside its exposure, and the positions standing under its set,
those waiting on a second seat and those rejected and still standing (`trades`, `waiting`,
`rejected`), counted for every seat alike. A `held` status
filed against a declared
agreement with a `reason` holds the bank's payments under it - `/book/settlements` lists them
apart under `held` and instructs none of them - until `released`, with its own reason, lets them
go. A fill whose quantity or price is nothing,
or whose ticket is rejected, announces no premium; an accepted quote books what the client pays,
its `premium`, in the currency it is paid in. The web client's Back Office
workspace works `/book/worklist`, `/book/close/check` and `/book/close` under the acting seat, and
its Paper workspace `/book/entities` and `/book/agreements` - which names under
`settlement_state` the balance and the holdings no agreement's terms state, under `filled` the
terms the service fills from the declaration, and on each agreement
whether its terms collateralise it and the currency its balance is kept in, the record's reading
(`collateralized`, `balance_currency`, none where it is not collateralised), which way its
collateral moves under its thresholds (`moves`, the same on each `/book/xva` row), and the price
factors
its terms name that the served book's market lacks (`lacks`, the engine's walk of the terms alone,
null where no book is served or the book's calculation refuses the walk, that refusal stated once
under `lacks_refused`; each `/book/xva` row says the same of its set) - an agreement's terms
rendered off the `NettingCollateralSet` declaration `/schema` publishes.

**The files a job names.** A job names its market data file and its calendar by path
(`MergeMarketData.MarketDataFile`, `CalendDataFile`), and a job document standing alone runs off
what they hold; the record declares their content. `POST /book/files` `{name, kind, path, actor}`
files the bytes at `path` on the service's box under `name`, `kind` `market` or `calendar`, the
act `mark`, the latest declaration under a name standing; `GET /book/files` lists what stands,
each row's `matches` naming the file the live book names - `MarketDataFile` or `CalendDataFile` -
that holds its content now. A standing run's attestation carries the sha256 of each file it read
beside its replay tuple, and a replay of it reads a declared file's bytes off the record. Where a
named file lives is the workstation's own: `DV_HOME/paths.json` maps the folder a job writes and
the file name it writes to where this box keeps them, and every `Context` built with no maps of its
own reads it, the job's path never rewritten. `GET /paths` answers the two maps and, per file the
live book names, the `folder` and `file` they are looked up by, the `path` this box reads, and the
sha256 of what it holds as `digest` or the refusal to read it as `unread`; `POST /paths`
`{path_transform, file_transform}` replaces both maps and answers the same, asked of a seat
holding `mark` on a desk that records.

**The envelope, from the service.** `/schema` describes what goes *in* a `Calculation` block, a
`Price Factors` block and a deal; it cannot describe where those blocks go, and that is not
guessable from them — market data lives under `MergeMarketData.ExplicitMarketData` (or behind a
`MarketDataFile` path instead of it), and a deal is a `.Deal` token inside
`Deals.Deals.Children[].Instrument`, nested by each node's own `Children`. `GET /schema/job` serves
a minimal job with exactly that shape, and it is a job rather than a description of one: post it to
`/validate` or `/execute` unedited and it loads, validates clean and prices. A live book naming a
`MarketDataFile` is read as the engine loads it: every `/book` verb answers its market questions -
the base currency and date, the factors, the quotes, the configuration - off the file's sections
with the explicit block merged over them, and a verb that writes the market writes into the block
what it moved, the factors a patch states and the ones its bootstrap changed, and never a factor of
the file's that stood still. `GET /book/market` answers that market itself, which the web client's
market screens show, an entry the document's own block states marked as the block's.
`POST /book/survival` `{counterparty, spread, currency, discount_rate, recovery?}` writes the CVA
desk's spreads for a counterparty as its quotes block, `SurvivalProbPrices.<counterparty>`: a
`Par_Spread` row per tenor - one flat spread a 1Y row - its default swaps struck in `currency` and
discounting on `discount_rate`, both required, at `recovery`, the family's convention where unstated.
The engine solves `SurvivalProb.<counterparty>` from it in the same write, the family's
`Bootstrapper Configuration` entry added where the book has none, its last hazard carried past its
last quote; a solve that fails writes nothing and answers `{written: false, refused}` in the
engine's words, as every write of the market answers its bootstrap's refusal. A credit curve
is read off that block as its family reads it, and `GET /book/market` serves the reading under
`credit` (`service.held_credit`): the recovery, the currency and discount curve, and the tenor,
quote and type of each row the solve uses, each row completed by its declarations. One the market
holds with no block has no quotes to read. **Held by**
`tests/test_service.py::test_a_credit_curve_is_solved_by_the_engine_from_the_quotes_the_cva_desk_states`,
`::test_a_credit_curve_is_read_back_as_its_family_reads_its_quotes`.
`POST /book/market` with `retire: [[section, key, ...]]` deletes such an entry by its path, so the
file's stands again, and re-bootstraps the market; the system date retired moves the calculation's
date back with it, as `POST /book/date` does. The answer carries the `stamp` of what the market is
read from - the document less its deals, the files it names by content, the day - and
`GET /book/market?stamp=` naming the current one answers `market` and `credit` null, so a client
polling it re-reads the market only where the stamp moved.

**A document from another system.** `POST /book/open` `{name, document}` files a job document
another system wrote in `DV_HOME/inbox/` under the base name of `name` and serves that copy as the
live book: every book verb works on it, an edit lands on the copy, and `GET /book` names it under
`opened`. `{name}` serves the copy already filed, `{}` the desk's own book again; each answers
`{path, etag}`, and a document filed over a copy of another text answers `replaced` too, the etag
of the copy it overwrote, null where that copy would not read as text. Under a spine home it is
refused 422 before anything is filed, the desk's book being the record's fold. `GET /book/document` answers the served book as the file it is, byte for byte
and under its own name: the desk's own, or an opened copy with every edit made to it.

**Plan then patch.** `POST /prepare` parses a job and keeps the parse under `plan_id`, the content
hash of its `plan_hash` and its `values_hash`, all three in the answer, so `/execute` takes either
the whole document or the plan:

```json
{"plan_id": "89db21b1…", "Patch": {"FxRate.ZAR": {"Spot": 0.05263}}}
```

A `Patch` is a delta over the copy prepared, so the id names its values as well as its plan: one
structure prepared at two markets is two ids, and each runs on its own. **Held by**
`tests/test_service.py::test_a_plan_prepared_again_at_other_values_leaves_the_first_where_it_was`,
`::test_a_plan_id_execute_is_the_document_execute`.
`/validate` and `/describe` take `{"plan_id": …}` the same way. An unknown `plan_id` is a `404`. A job a
verb reads - `/describe`, `/prepare`, `/execute` - is refused `422` where a deal leaves a field its
declarations require unstated, naming the deal and the field (`NS_1: Collateralized is required`),
since no read of it survives; `/validate` names it among the rest, and a run of the live book - a
what-if, its risk, an XVA set - refuses a netting set or a structure leaving one out in the same
words, its calculation's name first, and a deal leaving one out as the skip it is
([`Exclude_Deals_With_Missing_Market_Data`](json/system_parameters.md)). **Held by**
`tests/test_service.py::test_a_job_leaving_a_required_field_unstated_is_refused_by_name_by_each_verb_reading_it`,
`::test_a_book_leaving_a_required_field_unstated_is_refused_by_name_by_each_of_its_runs`.
Content addressing does not care how the job arrived: a plan-id execute with no patch reports the
same `result_id` as a full-document execute of the same job. The cache is bounded (32) and
least-recently-used, and every read of it is a deep copy — two executes off one plan cannot
contaminate each other or the plan they came from. What is cached is the **parse**, not the compile.

**Always a result_id.** There is no sync/async split at the API level. `/execute` answers
immediately with an id and a status for every calculation, and a base valuation is simply `done` by
the first poll. That is the one contract an Excel RTD cell and a browser poll loop can both be
written against.

**One compute lane.** All pricing goes through a single background worker. There is no cpu lane,
because a base valuation *is* a Monte Carlo for an autocall or a TARF book; device selection stays
where it already is, in the engine. What the queue orders is cost CLASS, read off
`Calculation.Object`: a base valuation jumps a simulation among the jobs still **waiting**, within a
class it is first in first out, and a running job is never preempted. `/schema`, `/schema/job`,
`/validate`, `/describe` and `/prepare` run nothing, so they answer inline and never reach the
queue. `/describe` reports that class under `cost`, with a crude size estimate beside it —
`Batch_Size × Simulation_Batches ×` the segments of `Time_Grid`, each as the job states it or else
as the calculation declares it, which is a proxy for the scenario grid and labelled as an estimate
because that is what it is.

**One job, one execution.** `result_id` is the content hash of the replay tuple `(plan_hash,
values_hash, engine_version, seed, quasi_seed)`. Submitting the same job twice returns the same id without
re-running — while it is still queued, while it is running, and after it has finished — so dedupe
and retry-idempotency are one feature, and two clients patching to the same market share a result.

**What is kept.** A result is kept while the service runs, but an act's - a tick, a quote, a set-up,
a verification, a fit, a diary: a job stating no replay tuple, read by the caller it answered - of
which the latest 64 read are kept, a settled one dropped past them; the job documents a run of the
book loaded likewise. A result not kept answers `404` saying so: ask for it again. On a desk
keeping a record the seat a read names or its token proves is admitted as the queue admitted the
job, so a seat the queue would refuse is refused the result, its denial filed.

**Never the whole cube.** A `done` result is a SUMMARY: the five replay coordinates, the run's
`Stats` under `stats`, and every table the run produced named with its row count and column labels;
a queued or running one carries its `progress`, `{done, total, note}`, where the job reports one. No
cells — a credit Monte Carlo's exposure is dates by scenarios and does not fit in an answer anyone
wants to hold. A client reads the shapes and fetches the one table it is showing:

```
GET /results/{result_id}
{"status": "done", "plan_hash": …, "values_hash": …, "engine_version": …, "seed": null,
 "quasi_seed": 1234, "stats": {…},
 "tables": {"mtm": {"rows": 240, "columns": ["Reference", "Object", "Value", …]}}}

GET /results/{result_id}/mtm?offset=0&limit=100
{"name": "mtm", "rows": 240, "columns": [...], "offset": 0, "index": [...], "data": [[...], …]}
```

`rows` is the whole table's count; `data` is the page. `limit` defaults to the rest of the
table and an offset past the end is an empty page. `width` caps the leading columns a page
carries, and `columns` then names those: a simulation's `mtm` has a column a path. `format=csv`
answers the same page as the file `DataFrame.to_csv` writes, every number at full precision, an
attachment named by the table and the run (`mtm.<result_id, 12 characters>.csv`). A group of tables — `cashflows`, `scenarios` —
is flattened to the path that names each one (`cashflows/ZAR`), because a group has no page. An
unknown table, like an unknown result, is a `404`. An `error` result carries the message the run
failed with, and nothing else. A run that skipped a deal or a structure it could not price, a
`Stats` count ending `Skipped`, is an `error` naming the counts and the engine's own sentences, so a
partly priced book is never answered as the book; a verb that values inline, `/book/risk` or a P&L
read, refuses `422` in the same words. A node stated `Ignore: 'True'` is counted under `Ignored`
and an expired deal nowhere, and neither fails the run. A request meeting a failure no verb refuses
by name answers `500` with `{detail, code}`, `detail` naming the exception's type and message and
`code` `error`, and the service logs it with its traceback.

**The job behind a number.** `GET /results/{result_id}/job` answers `{result_id, jobs}` for a run
of the book - a valuation or a credit charge asked of it, an XVA recalc of one netting set: each
job document the run loaded, as it ran and standing alone, its market data file read in and named
no more, so the JSON loaded into the engine with nothing else prices the result's numbers. A run
whose job the service holds none of, a job posted whole among them, is a `404`.

**A refusal names its kind.** Every refusal answers `{detail, code}`: its status, its sentence, and
`code`, a short stable name a client branches on rather than the words — `no_actor` (an act no
seat signs), `not_granted` (a seat without the grant the act asks), `unpriced` (`/book/risk` on a
book that will not price), `recorded` (`/book/open` on a desk that keeps a record, nothing filed
or served), the request field a refused credit curve names - `counterparty`, `spread`,
`recovery`, `currency` or `discount_rate` (`/book/survival`) - and `refused` for every other kind,
a body or a query that does
not read among them, whose sentence names each part that did not, a body or a book leaving out a
key its verb reads, named, and a wire tag holding what it does not read, saying what the tag holds
(`config.decode_wire`). **Held by**
`test_spine_engine.py::test_a_refusal_names_its_kind_beside_its_sentence`,
`test_service.py::test_a_book_holding_a_deal_it_cannot_price_has_no_consolidated_risk`,
`::test_a_refused_survival_curve_names_the_field_it_is_about`,
`::test_a_failure_no_verb_refuses_answers_its_type_and_message`,
`::test_a_request_not_stating_what_its_verb_reads_is_refused_by_name`,
`::test_a_book_leaving_out_what_a_calibration_reads_is_refused_saying_so`,
`::test_a_wire_tag_holding_what_it_does_not_read_is_refused_saying_what_it_holds`.

**Generating a client.** The service publishes its own OpenAPI document at
`http://localhost:8000/openapi.json`, with a summary and a description on every endpoint. An SPA
generates its TypeScript client straight from it — `npx openapi-typescript
http://localhost:8000/openapi.json -o src/api/derivus.ts` for types alone, or
[openapi-generator](https://openapi-generator.tech/) (`-g typescript-fetch`) for types plus a
fetch layer. The result payloads are deliberately typed as objects rather than pinned to response
models: a `Results` tree's tables are named by the calculation that ran, so a schema restating them
would be a second copy to keep in step.

**Tokens where named, open CORS.** The service is a **trusted-network** deployment. Unless a key
set is named (above) nothing authenticates a request, and `Access-Control-Allow-Origin` is `*` so a
browser client can call it at all; put it behind something that terminates TLS, or narrow the
origins with `DV_Service --origin https://app.internal` (repeatable)
([Security](deployment.md#security)). Budget caps are on the roadmap, not in the service.

---
