## xVA: what a credit Monte Carlo reports

A `CreditMonteCarlo` calculation (in `calculation.py`) simulates the book's
value along $N$ paths and reduces those paths to an exposure profile and two adjustments: the
credit valuation adjustment (CVA) and the funding valuation adjustment (FVA), each switched on by its
own block in the `Calculation`. The `Collateral_Valuation_Adjustment` and `Initial_Margin` blocks are
experimental and are not specified here. This page states what each reduction computes, as the code computes it, so a
validator can rebuild the number from the simulated paths. The simulation itself (grids, random
numbers, correlation) is on [Calc Lifecycle](../developer/calc_lifecycle.md); the collateral
mechanics are on [Container](../valuation/container.md#nettingcollateralset).

**Scope of one run.** One run is one counterparty. Every top-level structure under `Deals` (normally
one `NettingCollateralSet` per agreement) is summed path by path into one book value before any
reduction, so several sets in one run are netted against each other. A book facing several
counterparties is run once per counterparty. The adjustments are **unilateral**: only the
counterparty defaults; the bank's own default, and with it DVA, is not modelled.

### Notation and the grid

| symbol | meaning |
| --- | --- |
| $t_0<t_1<\dots<t_m$ | the report rows: $t_0$ the base date, then every date a top-level structure reports, an uncollateralised one every MTM date to its last revaluation and a collateralised set those of its own dates whose settlement and liquidation dates are its own, read elsewhere on the straight line between them and as nothing after its last ([Grids](../developer/calc_lifecycle.md#grids)); $\Delta_i=t_i-t_{i-1}$ |
| $N$ | paths, `Batch_Size` $\times$ `Simulation_Batches` (with or without `Antithetic`) |
| $V_k(t)$ | the book's value on path $k$ in the reporting currency (`Currency`): the sum of every top-level structure's reported value, a collateralised set's after collateral |
| $X_k(t)$ | the reporting-to-base FX rate on path $k$; $X(0)$ today's |
| $D_k(t)$ | the deflator, off the base currency's own curve (below) |
| $I(t)$ | the counterparty's log-survival curve, $I(t)=-\log S(0,t)$, the `SurvivalProb` factor named by the block's `Counterparty` ([Survival Rates](survival_rates.md)); past its last knot its last hazard continues |
| $R$ | that factor's `Recovery_Rate`, a constant |

Every reported adjustment is a mean over batches of the per-batch estimate; with equal batches this
is the mean over all $N$ paths. Amounts are in the reporting currency at today's FX.

**The deflator.** $V_k(t)X_k(t)$ is an amount in the base currency (`System Parameters`
`Base_Currency`), the numeraire, so the deflation curve is the base currency's own: the curve its
`FxRate` names, its own code where it names none. It is no setting of the run. With `Deflate_Stochastically: No`, $D(t_i)=P(0,t_i)$, today's discount factor off the deflation
curve, the same on every path. With `Yes`,

$$D_k(t_i)=\exp\Big(-\sum_{j=1}^{i}y_k(t_j;\Delta_j)\,\Delta_j\Big),\qquad D_k(t_0)=1,$$

where $y_k(t;\tau)$ is the deflation curve's zero rate for tenor $\tau$ as it stands on path $k$ at
row $t$, read for a tenor equal to the interval's length. `Yes` needs a model on the deflation
curve, and without one the run fails naming the switch and the curve.

### Exposure profile

`Results['mtm']` holds $V_k(t_i)$ for every path and report row; `Results['exposure_profile']`
summarises it per row, undeflated:

$$\mathrm{EE}(t_i)=\frac1N\sum_k\max\big(V_k(t_i),0\big),\qquad
\mathrm{ENE}(t_i)=\frac1N\sum_k\min\big(V_k(t_i),0\big),\qquad
\mathrm{PFE}_q(t_i)=Q_q\big(\{V_k(t_i)\}_k\big),$$

$Q_q$ the empirical $q$-th percentile (linear interpolation) of the **signed** value, one column per
entry of `Percentile` (default `95`). With FVA on, every set's value is multiplied by its
counterparty's survival $S(0,t)$ before it reaches `mtm` (see FVA), so the profile is then
survival-weighted. A run with FVA off reports the unweighted profile, the one to read an exposure
or a PFE off.

### Credit valuation adjustment

$$\widehat{\mathrm{CVA}}=(1-R)\sum_{i=1}^{m}\frac1N\sum_{k=1}^{N}
\frac{E^*_k(t_{i-1})+E^*_k(t_i)}{2}\,\big(H_k(t_{i-1})-H_k(t_i)\big),\qquad
E^*_k(t)=\frac{\max\big(V_k(t)\,X_k(t)\,D_k(t),\,0\big)}{X(0)}.$$

This is the trapezoid discretisation of $(1-R)\,\mathbb E\big[\int_0^T E^*(t)\,(-dH(t))\big]$
[@gregory2020; @brigo2013]: the deflated positive exposure averaged over
each interval's two ends, times the probability of default in the interval. The path mean is taken
per interval and then summed, an order the code keeps so the reported float does not move.

| `Stochastic_Hazard_Rates` | $H_k(t_i)$ |
| --- | --- |
| `No` | $\exp(-I(t_i))$, today's survival, the same on every path |
| `Yes` | $\exp\big(-\sum_{j=1}^{i} I_k(t_j;\Delta_j)\big)$, $I_k(t;\tau)$ the simulated log-survival from $t$ over tenor $\tau$, read as the deflator is |

`Yes` needs a model on the survival curve, and without one the run fails by name, as the
deflator's does.

Default is independent of exposure unless the survival curve is simulated (`HWHazardRateModel`),
`Stochastic_Hazard_Rates` is `Yes` and `Correlations` declares a correlation between the hazard's
innovation and a market factor, or the book's own deals read that hazard (a credit default swap);
those are the only routes to wrong-way risk.

### Funding valuation adjustment

With $U_k(t)=V_k(t)X_k(t)D_k(t)/X(0)$ signed, $U^{+}=\max(U,0)$ and $U^{-}=\max(-U,0)$,

$$\widehat{\mathrm{FVA}}=\frac1N\sum_{k}\sum_{i=1}^{m}\Big[s^{c}_k(i)\,\frac{U^{+}_k(t_{i-1})+U^{+}_k(t_i)}{2}
-s^{b}_k(i)\,\frac{U^{-}_k(t_{i-1})+U^{-}_k(t_i)}{2}\Big]=\mathrm{FCA}-\mathrm{FBA},$$

reported as `fva`, positive for a net funding cost. An interval charges the spread accrued over it
and nothing else: the funding curve's exponent over the interval less the risk-free one's, read at
the interval's **start**; on flat curves, the spread times $\Delta_i$:

| `Deflate_Stochastically` | $s^{c}_k(i)$ (`Funding_Cost_Interest_Curve` $c$ over `Risk_Free_Curve` $f$) |
| --- | --- |
| `No` | $\log\dfrac{P_c(0,t_{i-1})}{P_c(0,t_i)}-\log\dfrac{P_f(0,t_{i-1})}{P_f(0,t_i)}$ |
| `Yes` | $\big(y^c_k(t_{i-1};\Delta_i)-y^f_k(t_{i-1};\Delta_i)\big)\Delta_i$ |

$s^{b}$ is the same with `Funding_Benefit_Interest_Curve`. The risk-free curve $f$ is a funding
term, the curve the cost and the benefit are spreads over in the currency the book is funded in,
and has no part in the deflation: a desk funding in rand over its rand swap curve names that curve,
which need not be the rand's own. Blank, it is the base currency's own curve; a blank cost or
benefit curve is $f$, so it funds at no spread. Under `Calculate: Yes` a block naming a funding
curve and no `Risk_Free_Curve` takes a spread over nothing, and `validate` and the run refuse it by
name. **Held by** `tests/test_credit_json.py::test_a_book_funded_in_rand_takes_its_spreads_over_the_risk_free_curve_it_states`
(a rand risk-free curve no deal reads, each interval's spread accrued over it, to a hand value,
deflated on today's curve and along the path),
`::test_a_benefit_funded_at_the_risk_free_curve_earns_nothing` (named and blank, on today's curve
and simulated) and `::test_a_funding_curve_stated_beside_no_risk_free_curve_is_refused_by_name`.

**A collateralised set is funded at the exposure it reports.** The FVA integrates each set's value
as the set reports it, so a collateralised set enters $U$ at its closeout exposure, over its
`Liquidation_Period` and `Settlement_Period`, as the CVA reads it. Funding sees no closeout, the
margin period of risk assuming the counterparty's default, so a run reading the funding FVA states
both periods at 0: the set then reports its value less the collateral it holds on each report
date, the balance of its own recursion on that date, a posting counted at its full worth and
collateral held at one less `Haircut_Received`, as a closeout credits it; `Forward_Looking_Closeout`
reads the same at 0. A positive `Settlement_Period` alone still reads the least balance and the
cash settled over its days. A run asking for the FVA over a collateralised set stating either
period above 0 logs one WARNING naming the set and its periods, its first worker
before anything prices (`CreditMonteCarlo.update_factors`). **Held by**
`tests/test_credit_json.py::test_a_set_at_a_zero_period_funds_its_value_less_the_collateral_it_holds`
(no threshold and a received one, by hand, and no warning) and
`::test_a_run_funding_a_set_at_its_closeout_says_so_once`; **Not gated:** one warning across
workers, which no test runs. The service's XVA table and its XVA increment run every set twice
(`service.xva_runs`): as written with the CVA alone on, off which they read every number but the
FVA, so the exposure they show is not survival-weighted, and with the FVA alone on, off which they
read the FVA, a set the warning names (`NettingCollateralSet.margined`) at both periods 0. A
calculation stating no funding curve funds at no spread, so each set is run once, with the CVA
alone on, and its FVA is 0.0.
**Held by**
`tests/test_service.py::test_a_set_s_exposure_is_its_cva_run_s_unweighted_by_survival_and_its_fva_its_funding_run_s`,
`::test_a_set_funded_at_no_curve_is_run_once_and_reads_as_its_two_runs_to_the_bit`,
`::test_a_margined_set_s_row_reads_its_fva_off_the_set_at_both_periods_0`
and `::test_a_margined_set_s_increment_reads_its_fva_off_the_runs_at_both_periods_0`.

FVA weights the exposure by the
counterparty's survival: while the block is on, every netting set multiplies its reported value by
$S(0,t)$ of its own `Credit_Support_Amounts.Counterparty` (a set naming none is left at 1 with a
WARNING). Summed at the root, $U$ is then $\sum_s S_s(0,t)V_s(t)$, the bank-wide form of the
API page ([`CreditMonteCarlo`](../api_usage/calculations.md#creditmontecarlo)). A CVA in the
same run divides its exposure by the CVA counterparty's $S(0,t)$ to undo the scaling - the run's one
counterparty (see the scope above). The block's `Counterparty` only adds that
survival curve to the factor universe; `Bank` and `Stochastic_Funding` are not read. Funding
adjustments of this shape are derived by Burgard and Kjaer [@burgard2011] and Green [@green2015].

### Inputs and defaults

The xVA blocks of the `Calculation`, with the declared defaults. A block the job writes in part
reads the default of every field it omits, so a CVA or FVA block omitting
`Deflate_Stochastically` deflates on today's curve and needs no model on the deflation curve.

| block | field | default | read as |
| --- | --- | --- | --- |
| `Credit_Valuation_Adjustment` | `Calculate`, `Counterparty` | `No`, blank | the `SurvivalProb` factor's name |
| | `Deflate_Stochastically` | `No` | the deflator above |
| | `Stochastic_Hazard_Rates` | `No` | $H$ above |
| | `Gradient`, `Hessian` | `No`, `No` | Sensitivities below |
| | `CDS_Tenors` | `[]` | years; par CDS rates and the CS01 map |
| | `Bank` | blank | not read |
| `Funding_Valuation_Adjustment` | `Risk_Free_Curve` | blank | $f$, the base currency's own curve where blank; required beside a stated funding curve |
| | `Funding_Cost_Interest_Curve`, `Funding_Benefit_Interest_Curve` | blank | $c$, $b$, each $f$ where blank, so a blank one funds at no spread |
| | `Deflate_Stochastically`, `Gradient` | `No`, `No` | as above |
| | `Counterparty`, `Bank`, `Stochastic_Funding` | blank, blank, `No` | see FVA |
| top level | `Batch_Size`, `Simulation_Batches`, `Random_Seed`, `Antithetic` | 1024, 1, 5120, `No` | paths and seed |
| | `Quasi_Seed` | 1234 | the quasi-random draws: a pricer's inner paths and the Sobol-driven processes |
| | `Time_Grid`, `Dynamic_Scenario_Dates` | `0d 2d 1w(1w) 3m(1m) 2y(3m)`, `Yes` | the grids |
| | `MCMC_Simulations` | 2048 | inner paths of a Monte Carlo pricer |
| | `Currency`, `Percentile` | required, `95` | the reporting currency, the PFE |
| | `NoModel`, `Gradient_Variables` | `Constant`, `All` | unmodelled factors; which leaves are differentiated |
| | `Gradient_Total` | `No` | the gradients asked for, reported as one sum |
| | `Boundary_AAD_Bandwidth`, `Boundary_AAD_Margin_Calls` | 0.01, `No` | the boundary correction's kernel width, and whether margin calls register for it |

The closeout conventions of a collateralised set are the set's own fields (`Liquidation_Period`,
`Settlement_Period`, integers in calendar days, default 0, so the default margin period of risk is
zero) and three options in the market data's `Valuation Configuration` under
`NettingCollateralSet`: `Cash_Settlement_Risk` (0 received only, the default; 1 paid only; 2 all),
`Forward_Looking_Closeout` and `Exclude_Paid_Today` (both off). Each collateralised set closes out
over its own $(\delta_l,\delta_s)$ on its own dates, whatever else the job holds. On the margin
period of risk itself see Andersen, Pykhtin and Sokol [@andersen2017].

### Sensitivities

`Gradient: Yes` on a block differentiates that block's scalar by reverse-mode algorithmic
differentiation [@capriotti2011; @griewank2008]: one backward pass per batch against
every leaf `Gradient_Variables` selects (today's curve knots, vols, spots and calibrated model
parameters; `Implied` or `Factors` narrows it), averaged over batches and reported as `grad_cva`
or `grad_fva`. `Gradient_Total: Yes` differentiates the CVA and the FVA asking as one sum, one
pass a batch where two blocks apart take two, and reports `grad_xva` in their place: the
sensitivities of the whole adjustment a desk hedges. A leaf the library calibrated carries the
graph of the quotes it was solved from, so the same sweep yields quote-space risk
([Quote Sensitivities](../developer/quote_sensitivities.md)).
A correlation is not a leaf; its delta is a bump ([decision 12](../limitations.md#decisions-waiting-on-the-desk)).

- **Decisions on simulated state.** A barrier crossing, an autocall trigger, an exercise or a
  collateral transfer clearing its minimum adds a term worth exactly zero in value that restores the
  derivative pathwise AAD drops at the jump; it is assembled against the CVA and the FVA objectives
  ([Boundary corrections](../developer/calc_lifecycle.md#boundary-corrections-the-sensitivity-subsystem)).
- **CS01.** With `CDS_Tenors`, the run reports par CDS rates off the counterparty and deflation
  curves under the standard CDS model (piecewise-constant hazard and forward rates, quarterly
  standard coupons, accrual on default; [@okane2008]) and, per tenor, the log-survival curve a 1bp
  bump of that tenor's rate implies (`Results['CS01']`), to map `grad_cva`'s survival rows onto CDS
  quotes.
- **Hessian.** `Hessian: Yes` (with `Gradient: Yes`) reports the CVA's full second-derivative
  matrix, `grad_cva_hessian`, by a second differentiation of the first. Second-order AAD drops
  $\delta(V)\,V_\theta V_\theta^{\top}$ at the exposure's $\max(\cdot,0)$; a term worth zero in value
  and at first order restores it, with a Gaussian kernel at Silverman's width
  $\varepsilon=1.06\,\hat\sigma\,(N)^{-1/5}$ per report row [@silverman1986]. A row whose density
  estimate at zero climbs by 2x or more across widths $(2,1,\tfrac12,\tfrac14)\varepsilon$ is a
  point mass and is refused by name, and the run refuses outright on a book that registered a
  decision correction, a collateralised set included. Gated in `tests/test_cva_gamma_kink.py`: on a
  forward at 65,536 paths the gamma and vanna land on common-random-number ladders of the reported
  delta within 5% and 10%, and asking for the Hessian moves no reported number.

### What is and is not modelled

| modelled | not modelled |
| --- | --- |
| counterparty default, deterministic or simulated hazard | the bank's own default: no DVA, no bilateral CVA |
| wrong-way risk through a declared correlation with a simulated hazard | wrong-way risk with a deterministic hazard, or any jump-at-default |
| netting of everything in the run | several counterparties in one run |
| thresholds, minimum transfers, independent amount, cash, bond and equity collateral, a haircut per direction (collateral posted delivered at face over one less `Haircut_Posted`, collateral held credited at one less `Haircut_Received`), a margin period of risk split into settlement and liquidation | `Commodity_Collateral`, `Netted`, `Apply_Closeout_When_Uncollateralized`; rating-dependent CSA amounts (the first entry is read); interest on collateral over the closeout |
| funding cost and benefit over a risk-free curve, survival-weighted | funding of initial margin (MVA), capital (KVA) |
| exposure, PFE and CVA off one outer model, the run's `Model Configuration` | a historical outer for PFE beside a risk-neutral one for CVA in the same run ([decision 7](../limitations.md#decisions-waiting-on-the-desk)) |

### Known limitations

| limitation | size |
| --- | --- |
| collateral is called only on simulation dates | unmeasured; a finer grid reduces it ([Container](../valuation/container.md#nettingcollateralset)) |
| a margin call's transfer decision carries no boundary term unless `Boundary_AAD_Margin_Calls` asks | the value is unmoved; under a minimum transfer large against the exposure, the CVA's spot delta reads 78% and the funding benefit's 47% short of their bumps on one synthetic document ([Model Limitations](../limitations.md#the-xva-outer-and-the-correlation)) |

The trapezoid's error in the report-grid spacing is unmeasured on the library's grids.
