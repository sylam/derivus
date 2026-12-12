# Running Calculations

The web UI served by `DV_Service` is the desk's interface over the live book: it shows the book's
positions, market data, risk, XVA, and named calculations, runs valuations in the curiosity lane,
and exports any named calculation over the live book (whole or narrowed to one subtree) as a
standalone JSON job. It is a client only — what it runs is the same job document
[Getting Started](getting_started.md#three-lines-of-python) runs in three lines, and no calculation
needs the UI.

## Start the service

Install `derivus[service]` and run `DV_Service` (see [Deployment](deployment.md)). The built web UI
is served at `/ui`, and the HTTP endpoints are documented in [API Overview](api_overview.md).

| Screen | What it holds |
|---|---|
| Risk / Positions | the book's positions hydrated from the record, consolidated risk, and trade detail |
| Market | price factors, market prices, curves, surfaces, and live bootstrap controls |
| Calculations | the book's own calculation and workstation-local named calculations (`GET/POST /calculations`), with `Run` (`POST /calculations/run`) and `export job` (`GET /calculations/{name}/job`) |
| XVA | per-netting-set CVA/FVA/CollVA/PFE projections and limit headroom |
| Settings | `System Parameters`, `Model Configuration`, `Price Factor Interpolation`, and workstation file-path maps |

## Named calculations and standalone job export

A named calculation lives in `DV_HOME/calculations.json` (workstation-local, never written into the
book or the record). Each named calculation states its `Object` and any dials that differ from the
book's own `Calculation`; omitted dials inherit from the book at run time.

- **Run:** executes the live book (or one selected top-level netting set / deal via `deal_path`)
  under the named calculation in the curiosity lane.
- **Export job (`GET /calculations/{name}/job`):** composes the exact same job document, flattens
  any `MarketDataFile` / `MarketDataFiles` into `ExplicitMarketData` (`standalone`), and downloads
  it as `<name>.json` so it runs unchanged anywhere.

## Simulating through time

A base valuation prices the book at the base date. A Monte Carlo through time also needs a
stochastic process for each simulated factor, assigned in the market data's
[`Model Configuration`](json/model_configuration.md) section, for example routing both the FX rates
and the equity prices to `GBMAssetPriceModel`.

The calculation's fields are in the [Calculations](json/calculations.md) reference and its methods
in [API & Usage](api_usage/calculations.md). A process's parameters and the `Correlations` between
factors can be estimated from an archive of historical data rather than typed in:
see [Historical Calibration](calibration/general.md).

## Results {#results}

Each result renders under its calculation with its replay tuple (`plan_hash`, `values_hash`,
`seed`, `quasi_seed`), stat tiles, time-series charts, and paged tables. Every table offers a
`download CSV` button (`GET /results/{id}/{table}?format=csv`) at full precision. The tables
themselves are described in [Understanding Output](output.md).
