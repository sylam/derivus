# Market Prices

`Market Prices` holds the quotes a market factor or a model is fitted to; `Price Factors` holds what
the fits write. A *price family*, one class in `derivus/bootstrappers.py`, turns each of its blocks
into one price factor, and `Config.bootstrap` runs the configured families in the order their reads
demand. A family is a set of declarations because the same declarations publish the schema, drive
the web screens and order the run, so the three cannot drift. Each family's method is on its
[Bootstrapping](../bootstrapping/general.md) page; this page is how the framework works and why.

| where | what |
| --- | --- |
| `bootstrappers.py` | the families, `FAMILIES`, `family_class`, `bootstrap_order`, `bootstrap_dependents` |
| `config.py` | `Config.bootstrap(only, wanted)` |
| `schema.py` | `emit_market_prices`, `emit_configuration`, `MARKET_QUOTE_VALUES`, `update_market_quote` |
| `service.py` | the verbs that author market data ([below](#verbs)) |
| `derivus_bloomberg/` | the seed, the security map, the curve strip, the CDS and inflation swap quotes, the surface and chain fetch |
| `derivus_bootstrap.py` | the multiprocessing launcher |

A rule marked **Held by** goes red under that test if it is broken.

## A quote is an instrument, a quote type and a number {#a-quote}

| | |
| --- | --- |
| **the instrument** | a declared instrument type, the thing the number is a price *for* |
| **`Quote_Type`** | what kind of number is quoted, and so what "reprices to the quote" means |
| **`Quoted_Market_Value`** | the number |

A quote never restates an instrument's fields: it names a declared type and carries a block of it,
so the `Instrument` declarations are its schema and the two cannot drift. `Quote_Type` is per family
because one name would ask three questions: the energy family takes vols, the option family a vol
or a premium, a curve a par rate.
**Held by** `test_schema_emission.py::test_a_quote_type_means_different_things_to_different_families`.

**Values and plan.** A quote row's `Quoted_Market_Value`, `Quoted_Bid`, `Quoted_Ask` and `Timestamp`
(`schema.MARKET_QUOTE_VALUES`) are values; everything else in a block is plan. A row joins the value
plane by declaring all four: `Points` and `European_Options` do, so the curve, FX smile and
LogVar2FJ families tick as values and the other three are wholly plan-side. An absent value key is
dropped rather than shadowed, because a pillar that starts being quoted two-sided is the same node
of the same plan. `schema.update_market_quote` refuses an update moving anything plan-side, a moved
node being a new plan and a recompile, and `values_hash` is taken with the clocks projected out
(`schema.without_clocks`), a market's identity being its numbers. **Held by**
`test_market_prices_partition.py::test_the_tick_guard_and_the_partition_draw_the_same_line`,
`test_market_prices_partition.py::test_a_quote_tick_moves_the_values_hash_and_leaves_the_plan_bit_identical`.
What the split buys is on [Quote Propagation](quote_propagation.md#protocol).

## A family maps a quote set to what it calibrates {#a-family}

A family subclasses `Construction` (a closed form or a square system of roots, repricing its quotes
exactly) or `ImpliedCalibration` (a least-squares fit); both are `Family`, which completes the
configured entry from the declarations. The eight are tabled on [General](../bootstrapping/general.md).
A family is named for the `Price Factors` type it writes under each block's name, which is its
`Bootstrapper Configuration` key, and declares:

| attribute | what |
| --- | --- |
| `market_factor_type` | the `Market Prices` type it reads; declared because it differs from the class name |
| `reads` | the factor types it prices on, which order a run |
| `fields` | the block's schema as `schema.F`, the quote table included |
| `quote_instruments` | the instrument types a quote may be, where quotes are instruments |
| `documentation` | its generated methodology page |

A fit that draws declares a seed per stream in `fields`: `Random_Seed` for pseudo-random draws, and
`Quasi_Seed` for quasi-random ones, its convention `schema.QUASI_SEED` as on a calculation, handed
to what draws: the Hull-White two-factor Monte Carlo pricing of the benchmarks and a LogVar2FJ
fit's fixed paths under `Sampling: Sobol`. A fit drawing nothing declares neither. Both are the
block's, so either moves the plan and neither a value. **Held by**
`test_hw2f_analytic.py::test_the_monte_carlo_objective_prices_on_paths_its_quasi_seed_scrambles`,
`test_logvar2fj_json.py::test_a_fit_walking_sobol_draws_is_scrambled_by_its_quasi_seed_alone`,
`test_market_prices_partition.py::test_re_authoring_a_quote_set_moves_the_plan`.

`mapping['MarketPrices']` carries the families and the value plane, so a client ticks what the guard
admits without spelling it; `mapping['Configuration']` is one entry per family, keyed by its name,
its dials the declarations less the quote block's Tables and Containers. **Held by**
`test_schema_emission.py::test_the_configuration_store_is_the_families_own_declarations`.

**Extending.** Name the class for the type it writes, declare the attributes, implement
`bootstrap(...)` writing `price_factors['<ClassName>.<name>']`, and add the class to `FAMILIES`,
which `family_class` and the schema read. Read the family's own written factor as its [warm
start](#warm-starts); declare `bootstrappers.QUOTE_TWO_WAY` beside `Quoted_Market_Value` on the quote row
if a tick should move it without a recompile; for `Quote_Sensitivity`, leave the connected
parameters in `calibrated` and the leaves in `quote_leaves` for `Config.bootstrap` to harvest. The
schema gates are parametrised over families
(`test_schema_emission.py::test_the_quote_block_declares_what_the_bootstrapper_reads`); the
partition gate spells them by hand and fails until the new one is added
(`test_market_prices_partition.py::test_every_family_partitions_by_the_one_rule_and_round_trips_exactly`).

## Warm starts {#warm-starts}

A family's own written factor is its warm start, and no field declares it: a written factor is the
evidence that a basin was found, so an implied calibration skips the search and solves from it.

| family | cold | warm |
| --- | --- | --- |
| Hull-White | basin hopping, then least squares | the least squares alone |
| Clewlow-Strickland | L-BFGS-B from `Seed` | from the factor, clipped into the boxes |
| LogVar2FJ | the staged search | the joint polish alone ([below](#logvar2fj)) |
| `FXVolPrices` | a refined grid | the [pinned grid](#fxvolprices) |
| `InterestRatePrices` | the par rates | none; the written curve is returned where it is the root |
| `SurvivalProbPrices` | the quotes as flat hazards | none, as the curve family |
| `InflationRatePrices` | the breakevens as continuous rates | none, as the curve family |

**Held by** `test_warm_starts.py::test_the_written_hull_white_factor_skips_the_search`,
`test_warm_starts.py::test_the_written_energy_factor_seeds_the_minimisation`.

**A curve family takes its written curve only where it is the root.** A reported number replays
from the plan and values hashes, the engine version and the two seeds, so a solve must not depend
on which curve stood on the context when it ran, and the written curve is no warm start.
`InterestRate.seed_factor` is the one spelling the three families seed through: it writes the
cold seed and gives back the curve standing in `Price Factors` where its knots are the solve's,
the held knots aside, which `damped_newton` tests before any step. Where the test passes, the
curve is returned as written in no iteration, so a curve quoted off itself (`knot_prices`)
returns itself to the bit where from the cold seed it lands within the solve's rounding of it,
about 2e-14 relative, in three or four; that factor is part of the market the job states. Where
it fails, the solve runs from the cold seed and never from it, bit-identical to a solve with
nothing standing: a tick costs the one Jacobian spent on the test, a held-out quote or a moved
knot is not tested, and neither moves a number. The test enters neither `plan_hash` nor the
artifact's slot.
**Held by** `test_interest_rate_prices.py::test_a_curve_quoted_off_itself_solves_to_itself_in_no_iteration`,
`::test_a_curve_whose_knots_moved_seeds_cold`,
`test_credit_prices.py::test_a_curve_quoted_off_itself_solves_to_itself_in_no_iteration`,
`test_inflation_prices.py::test_a_curve_quoted_off_itself_solves_to_itself_in_no_iteration`,
`test_quote_propagation.py::test_a_ticked_curve_solves_cold_and_lands_on_the_cold_solve_to_the_bit`.

## `Bootstrapper Configuration` {#bootstrapper-configuration}

A quote block carries quotes and the factors they price against; every other dial a family reads
is a hyperparameter, stated once per book in the family's entry. The author's rules are on
[the JSON page](../json/bootstrapper_configuration.md); this is the mechanism.

**Two levels.** A family is built from its entry's dials (`Family.dials`, the entry less its
`Prices` routing key) completed by its declarations (`schema.declared_defaults`), and each of its
blocks is read under them, the block winning: `Family.blocks` is that reading, the one every
family's run, the dependency walk (`bootstrappers.block_readers`), the curve ride and its slot
(`InterestRate.propagate`, `plan_key`), SIMM's moves (`SIMM.bumps`, `requoted`, `configured`) and
the service's credit view (`service.held_credit`) take, and the option families' ladder reads the
same dials (`OptionQuoteFamily.fx_ladder`).
Construction types every dial, so a malformed value refuses by name before a quote is read and
`Config.bootstrap` raises naming the entry: a bad entry writes no factor rather than a wrong one.
**Held by** `test_loud_refusals.py::test_a_family_refusing_at_construction_is_refused_by_name`,
and the reading by `test_credit_prices.py::test_the_solver_knobs_are_read_off_the_block_and_its_entry`,
`test_interest_rate_prices.py::test_the_solver_knobs_are_read_off_the_block`,
`test_gbm_term_structure.py::test_a_block_s_surface_wins_over_the_one_its_family_entry_names`,
`test_quote_propagation.py::test_a_ride_reads_its_blocks_under_their_family_entry`,
`test_simm.py::test_a_curve_discounting_on_an_unquoted_one_is_refused_by_name_wherever_it_says_so` and
`test_service.py::test_a_credit_curve_is_read_back_as_its_family_reads_its_quotes`.

**Keyed by what a family writes** (`InterestRate`, `FXVol`, `LogVar2FJModelParameters`), the
family's class name, so a section reads as the factors a run writes, and an entry keyed by a name no
family owns refuses the bootstrap by name (`bootstrappers.family_class`). **Held by**
`test_interest_rate_prices.py::test_an_entry_keyed_by_a_name_no_family_owns_is_refused_by_name`,
`test_service.py::test_a_configured_dial_re_bootstraps_the_factor_it_sizes`. `Prices` is the
stem of the `Market Prices` type an entry routes on: `derivus_bootstrap` routes blocks to workers
off it and refuses an entry without it, while in process a missing one is a warning, the family
knowing its type.

**The order is a topological sort.** `bootstrap_order` sorts the entries over what each writes
against what it `reads`, so a curve is solved before the swaption fit on it and a surface before the
fits reading it, whatever the file's order; both paths take it. Independent entries keep the file's
order and a cycle refuses. The curve family solves each block after every block building a curve
its `Discount_Rate` or its benchmark deals name. **Held by**
`test_interest_rate_prices.py::test_the_blocks_are_solved_in_dependency_order`,
`test_interest_rate_prices.py::test_a_forward_block_authored_before_the_curve_its_other_leg_needs_still_solves`.

**Each family is handed only its own blocks** (`market_prices_for`), and a block no family reads
refuses the bootstrap. A block naming a factor that is absent or will not construct fails the
bootstrap, the Clewlow-Strickland family's on the `KeyError` naming the factor; the Hull-White
family alone logs and skips it. On the service an ERROR refuses the write ([below](#verbs)).
**Held by**
`test_loud_refusals.py::test_an_energy_block_naming_an_absent_surface_is_refused_by_name`,
`test_loud_refusals.py::test_a_term_structure_block_whose_surface_will_not_construct_fails_the_bootstrap`.

**A run narrows to what moved.** `Config.bootstrap(only=…)` covers the blocks whose numbers moved
plus every block reading one of them (`bootstrap_dependents`): a family's `reads`, and for curves the
very curve a block names, so a curve re-solves the curves discounting on it and no others; a
survival or inflation block reads the curve its swaps discount on, its `Discount_Rate`, and no
other. Each block is read as its family reads it, completed by the entry,
so a `Discount_Rate` the entry states couples as one the block states. `wanted=` narrows to what
named factors stand on, so a calculation bootstraps only what its book reads. A write narrows the
same way (`service.bootstrap_selection`): the blocks it installed or ticked, every block of a
family whose entry it added (`service.configure`), nothing having solved them, and what reads
them; a patch of a factor a family reads, a retire, or nothing moved re-solves the whole market.
A move of the book's date (`service.curve_edit`) re-authors every curve block it can read on the
new day and re-solves every block of every other family, which a credit or inflation curve's solve
and an option fit read whatever curve they discount on, no family declaring it - a surface, quoted
in years from the day, solving as it did. **Held by**
`test_service.py::test_a_date_move_re_solves_every_block_whose_solve_reads_the_date`,
`test_service.py::test_a_moved_curve_re_solves_what_reads_it_and_nothing_else`,
`test_service.py::test_a_block_written_re_solves_itself_what_reads_it_and_a_family_newly_configured`,
`test_service.py::test_a_discount_curve_stated_on_the_entry_re_solves_what_discounts_on_it`,
`test_simm.py::test_a_survival_curve_reads_the_curve_its_default_swaps_discount_on_and_no_other`,
`test_inflation_prices.py::test_a_curve_move_re_solves_the_inflation_curve_solved_on_it_and_no_other`.

**Outside `bootstrap`** a block is read by `Family.blocks` too, so the declared default is the
fallback everywhere. A quote ROW is read the same way: `schema.quote_table`, the one read of a block's
table, hands each row back completed by the row its family declares there, so a row leaving its
conventions out solves as the row stating them does, and no reader spells a default of its own.
The quote and, on a curve's row, the instrument it prices - `Quoted_Market_Value` and `Deal` -
are the row's own and declared required, so nothing completes them: a row leaving either out is
refused naming it, and a quote of 0.0 is a quote, nothing judging a row by its values. A credit or
an inflation row's `Deal` states only the terms that differ from the block's standard contract,
none where it is left out.
**Held by** `test_credit_prices.py::test_a_block_of_bare_rows_solves_as_its_rows_stated_whole`,
`test_structures.py::test_a_book_that_never_states_use_quotes_rather_than_raising`,
`test_service.py::test_a_quote_row_leaving_its_quote_out_is_refused_by_name_and_a_zero_quote_solves`,
`::test_a_set_up_a_bootstrap_complains_about_writes_nothing`.

## The verbs that author market data {#verbs}

The [MCP tools](mcp.md#the-tools) and the web screens call these same verbs. Every verb asks its
market questions of the market the book prices on, the file it names with its explicit block merged
over it (`structures.market_of`, which the service hands the live book's parses, the quote
runner and the record reaching it too), and asks the block only what the book itself states; a
tick judges a quote block against the market's. **Held by**
`test_service.py::test_a_book_naming_a_market_data_file_is_read_off_the_file`,
`::test_a_tick_of_the_files_own_quotes_is_an_update_as_on_its_explicit_twin`,
`::test_a_quote_on_a_book_naming_a_file_is_the_quote_on_its_explicit_twin`,
`::test_a_spot_model_fitted_on_a_book_naming_a_file_is_the_fit_on_its_explicit_twin`,
`test_mcp.py::test_the_book_read_lists_the_factors_of_the_file_it_names`. The web's Market Data,
Market Prices, Curves, Bootstrapper and Settings screens and the blotter's base date show that
market as `GET /book/market` answers it, and mark an entry as the block's where the document's
explicit block states it, a key test on the document `GET /book` serves; each screen writes
through the verbs below, so an edit to a file's entry lands on the block. **Held by**
`test_service.py::test_the_market_a_book_naming_a_file_answers_is_the_files_with_its_blocks_entries_over_it`
and the web's type check; the rendering is **Not gated**. A writing verb holds four invariants:

- **One atomic write.** Blocks, entries, spots, dates and the bootstrap land in one `Book.mutate`
  edit, so the file never holds quotes and factors from two states.
- **The bootstrap judges.** `market_edit` captures the bootstrap's ERROR channel
  (`utils.CapturedErrors`) and what it raises, and either refuses the whole write: a book never
  carries a market its own bootstrap complained about. Every verb answers that refusal alike,
  `{written: false, refused}` in the bootstrap's words with the file untouched and no trail filed,
  `written` being whether the write landed (`Book._land`), and a queued job's Stats answer it in
  the shape of a write that lands (`service.job_edit`). A request refused before the bootstrap is
  a 422 `{detail, code}`: its seat, a key it does not state, a value, a structure or a dial the
  verb does not take, a book whose market states no date or no bootstrapper, a curve its book
  rolled past. **Held by**
  `test_service.py::test_a_bootstrap_that_complains_writes_nothing`,
  `::test_every_market_write_answers_a_refused_write_alike`,
  `::test_a_set_up_a_bootstrap_complains_about_writes_nothing`.
- **A terminal trip is an act.** The tick, a verification and a set-up are queued jobs whose id
  hashes the submission clock, so two asks are two trips.
- **A write-back is what moved.** `market_edit` writes into the explicit block the factors the patch
  states and the ones the bootstrap changed (`service.rewrote`), never a factor of the file's that
  stood still, and a configuration entry is merged over the market's and written where that moves
  it, a type's rules emptied over a file's stated as an empty list. **Held by**
  `test_service.py::test_a_spot_patched_on_a_book_naming_a_file_writes_back_what_moved`,
  `::test_an_entry_configured_on_a_book_naming_a_file_is_merged_over_the_files`. A tick's
  `written` is the write, so one moving nothing answers it false with the file untouched (**Held
  by** `::test_a_tick_says_written_where_it_writes_and_only_there`). A block a verb authors again
  in place of the one standing - a curve whose plan moved, a credit curve, a spot model's ladder -
  is named `authored` to `market_edit`, which drops it and installs it, answered under `installed`
  (**Held by** `::test_a_block_authored_again_is_installed_as_every_market_verb_installs_one`).
  A retire takes an
  entry back off the block: it deletes each path it names from the section down, the section with
  its last entry, so the file's stands again, and re-solves the whole market where the market
  declares a bootstrapper, a retire the bootstrap cannot stand on writing nothing. The block's
  system date retired, by its path or with its section, is the date verb back to the file's day
  before the rest of the edit, so `Calculation.Base_Date` moves with it and every curve block is
  re-authored there: the book's two dates are never apart. **Held by**
  `::test_a_retired_override_restores_the_files_entry_and_the_market_re_bootstraps`,
  `::test_a_retire_reaches_into_a_section_and_re_solves_the_whole_market`,
  `::test_a_retire_the_market_cannot_stand_on_writes_nothing`,
  `::test_a_retired_system_date_is_the_date_verb_back_to_the_files_day`. A market stating no date
has none: `GET /book/status` and `GET /book/curve` answer its `base_date` null (`service.market_day`),
every verb authoring or rolling a curve reads the day through `service.book_base_date`, which
refuses by name saying which field to state where, and the date verb, which states it, reads no
day of its own. **Held by**
`::test_a_book_whose_market_states_no_date_shows_none_and_a_curve_verb_names_it`.

| verb | what it does | its own rule |
| --- | --- | --- |
| `POST /book/market` | installs or value-updates quote blocks, bootstraps what moved, retires the block's own entries | a quote moves under `quotes`, never as a values patch, which nothing would re-solve |
| `POST /book/configure` | merges `fields` into one entry of either configuration section | validated by constructing the family; the market re-bootstraps |
| `POST /book/curve` | authors an `InterestRatePrices` block from benchmark rows | the tenor says what a row is |
| `POST /book/date` | moves both base dates, re-authoring every curve block | goes back as well as forward |
| `POST /book/bloomberg`, `DV_Service --tick` | the tick: surfaces, curve rows and routed spots | freshness first; a routine beat never provisions |
| `/book/securities` | the ticker vocabulary, the verified map, each knot's print | only a terminal writes the map |
| `/book/dependencies` | the factor walk, each missing factor with what would supply it | writes nothing |
| `POST /book/setup` | builds the market a pair, a deal or a subtree needs | nothing lands that depends on a block the write will not carry |
| `POST /book/model` | fits one pair's spot model off its built surface | on request, never on the tick |

**The tick** re-prices every curve block's rows as values and re-crosses each routed
`FxRate.<ccy>.Spot` onto the engine's axis, never triangulating a cross. Every wanted security is
screened by `security_map.stale` before anything is fetched, and one late print refuses the trip,
because a dead series keeps answering with a plausible number. A curve row the screen refuses is
held out with `Use` No, by name: one dead ticker is one knot fewer. A block the emitter cannot read
is named once under `held_out` and left as it stands, a roll onto a new day included. **Held by**
`test_service.py::test_a_stale_quote_refuses_the_tick_by_name`,
`test_service.py::test_a_spot_print_the_terminal_will_not_stand_behind_refuses_the_tick`,
`test_service.py::test_the_tick_values_the_books_curve_rows_and_holds_a_dead_one_out`,
`test_service.py::test_a_tick_rolling_the_book_names_a_block_it_cannot_read_once`.

**The snap sets the date.** A row priced off a terminal carries the print's clock, so the curve
verb, the tick and a set-up author on the latest print of the whole trip, a set-up's new strip and
its roll's rows alike; where that is after the book's day, both base dates roll onto it and every
other curve block is re-authored there, two curves dated differently being one solved for a day
nobody asked about. A snap never rolls a book back: an old print is evidence about a quote, not a
valuation date. A row the screen held out keeps its number and its stamp and dates nothing.
**Held by**
`test_service.py::test_a_later_print_rolls_the_books_date_through_the_tick_and_an_older_one_does_not`,
`test_service.py::test_a_row_the_screen_held_out_dates_nothing`,
`test_service.py::test_a_roll_re_prices_the_market_the_book_already_carried`,
`test_service.py::test_a_tick_landing_while_the_terminal_priced_the_rows_refuses_rather_than_rolling_back`,
`test_service.py::test_the_date_verb_sets_both_dates_and_re_rolls_every_curve_onto_them`.

**Vocabulary and evidence.** The seed (`$DV_HOME/seed.json`) names what a desk could quote, read
once as the packaged questionnaire with the desk's file over it entry by entry (`desk_seed`) by
every verb that reads it, so the strip a set-up prices is the one the Curves screen offers and the
leverage prior a fit takes is the one the Securities screen shows, a fit's id keyed on both files'
stamps as on the book's (`vocabulary_files`), so a fit asked again under another prior runs again;
the map (`$DV_HOME/security_map.json`) is what a terminal verified, beside a `rejected` ledger
verification re-asks, a rejection being one day's answer; `used` joins each curve row to that
evidence. A map of another schema, or an entry without its evidence, is refused saying so and never
where the map sits (`security_map.load`). An entry written to the seed, as a calculation saved under
a name, reads, edits and writes its file under the one lock over the desk's files (`DESK_LOCK`), so
edits landing together each keep the others'. **Held by**
`test_service.py::test_a_vocabulary_entry_is_merged_kept_and_refused_by_name`,
`test_service.py::test_a_map_of_another_schema_is_refused_without_saying_where_it_sits`,
`test_bloomberg_discover.py::test_a_map_entry_without_evidence_is_refused_by_name`,
`test_service.py::test_edits_of_the_desks_files_landing_together_each_keep_the_others`,
`test_cross_spot_model.py::test_both_spellings_of_one_pair_calibrate_to_one_law`,
`test_service.py::test_a_calibration_asked_again_under_another_leverage_prior_is_a_second_fit`,
`test_service.py::test_a_set_up_reads_the_curve_its_own_seed_verified`,
`test_service.py::test_every_knot_names_the_print_it_was_solved_from`.

**Set-up.** The want-list is the dependency walk; for a pair a vanilla on it is walked, so each leg's
spot reads the curve its own `FxRate` discounts on. The map is written as it is gathered, before the
book, so a refused set-up leaves a grown map and an unmoved book. Every wanted print is screened for
freshness before any is fetched, as the tick's are, and a new currency's spot lands on the engine's
axis, one unit of it in the book's base. Where the prints roll the date, the
market already carried is re-priced in the same session (`market_fetch`), so the book never holds
two days of quotes. **Nothing lands that depends on a block the write will not carry**: a new
currency's spot and curve land together or not at all, the curve's fit reading the `FxRate` that
discounts on it, and a surface is held with whichever leg is not coming; the rest lands.
**Held by** `test_service.py::test_a_set_up_installs_no_curve_the_book_does_not_discount_on`,
`test_service.py::test_what_the_write_can_complete_still_lands`,
`test_service.py::test_a_surface_is_held_with_the_leg_it_cannot_stand_on`,
`test_service.py::test_a_roll_re_prices_the_market_the_book_already_carried`.

## `InterestRatePrices` — a curve solved from its quotes {#interestrateprices}

The residual, solver and refusals are on
[Interest Rates](../bootstrapping/interest_rates.md#interestrate).

**The block is the curve's definition.** Beside the quotes it declares the conventions they were
authored under (`Calendar`, `Spot_Days`, each leg's frequency and day count, `Compounding`), and
each `Points` row its `Tenor` (`ON`, `3M`, `1Mx4M` a FRA, `6M1M` a swap starting in six months) and
`Security`. The solve reads none of it, but it lets a strip re-roll on a later date from the block
alone. A blank `Discount_Rate` builds a self-discounting curve.

**The quotes.** Each point carries a `Deal` authored as in `Trade Data`, its `DealType`, `Quote_Type`
(`Par_Rate`: held at PV zero), the number and `Use`, which holds a quote out without deleting it. The
family stamps `Discount_Rate` on every leg, what the set discounts on being stated once. Where the
number lands is the instrument type's own declaration (`Deal.quoted`, `Deal.quote`), so a new
quotable instrument declares itself.

**A forward outright as a benchmark.** An `FXForwardDeal`'s quote is the outright, landing as
`Buy_Amount = quote × Sell_Amount`, which keeps PV affine in the quote. Covered interest parity is
written nowhere: the residual is the forward's own pricer held at zero, the other leg's curve and
both spots entering as constants. `Quote_Sensitivity` and `Quote_Propagation` refuse such a block,
because a quote derivative rides cashflow-schedule columns and an outright moves none; the refusal
is measured, not a branch on the type. **Held by**
`test_interest_rate_prices.py::test_a_forward_curve_reprices_the_outrights_it_was_solved_from`,
`test_interest_rate_prices.py::test_a_forward_block_refuses_quote_sensitivity`,
`test_interest_rate_prices.py::test_the_refusal_is_measured_and_leaves_the_rate_quotes_carrying`.

**The knot rule.** One knot per used quote, at its last cashflow date in the block's `Day_Count`: the
only placement that makes the system square, since a knot nothing matures at is unidentified and two
instruments between two knots leave the curve under-determined. A quote held out drops its knot, one
at the base date refuses, and the output grid is the knot grid, because an interpolated curve no
longer reprices its quotes. **Held by** `test_interest_rate_prices.py::test_a_held_out_quote_leaves_the_solve`,
`test_interest_rate_prices.py::test_a_benchmark_matured_at_the_base_date_refuses_by_name`.

**Interpolation** comes from `Price Factor Interpolation`, the rule naming this curve's `id` else the
`InterestRate` method ([Conventions](conventions.md#registries-not-functions)), except
`Near_Interpolation` up to `Near_Tenor`, which the block owns for a near end quoted in another
instrument; the solve reads both segments. A method a segment's knots cannot carry refuses in a
sentence wherever the curve is built (`Factor1D.check_interpolation`): a Hermite slope takes three
knots, and an RT method's rate times tenor is nothing at a knot at tenor zero. **Held by**
`test_interest_rate_prices.py::test_the_near_split_is_written_through_and_every_quote_still_reprices`,
`test_interest_rate_prices.py::test_a_curves_own_rule_builds_it_and_leaves_its_neighbour_on_the_default`,
`test_service.py::test_a_curve_its_interpolation_cannot_read_or_a_solve_that_does_not_converge_refuses`.
The Curves screen says a curve's own rule in the sentence the section declares (`description` of
`mapping['Configuration']['Price Factor Interpolation']`), and a menu's blank choice, as
`Near_Interpolation` offers, reads `blank` (`choiceText` in `web/src/tokens.ts`). **Held by**
`web/scripts/terms_check.mjs`, `web/scripts/tokens_check.mjs`.

**The solve** is a damped Newton in float64 on the host [@dennis1996], from the par rates, the
curve written on its knots returned where it is the root ([warm starts](#warm-starts)), its
Jacobian AAD through the engine's own pricers: the derivative
[Quote Sensitivities](quote_sensitivities.md#the-ift-contract) carries the other way into `dV/dq`,
so the residual is written once and differentiated twice. A discount curve is solved before the
projection curve on it [@ametrano2013]; where a quote derivative or a ride asks, blocks reading each
other's curves solve as one system ([multi-curve](quote_propagation.md#multi-curve)). **Held by**
`test_interest_rate_prices.py::test_the_bootstrap_recovers_the_curve_its_quotes_came_from`.

## `SurvivalProbPrices` — a survival curve solved from CDS quotes {#survivalprobprices}

The residual, solver and refusals are on [Credit](../bootstrapping/credit.md#survivalprob).

**A row is a tenor on the block's standard contract.** The block declares the contract its quotes
are on - `Currency`, `Discount_Rate`, `Recovery_Rate`,
`Standard_Coupon`, `Pay_Frequency`, `Accrual_Day_Count` - and `SurvivalProb.contracts` authors each
used row as that `DealDefaultSwap`, bought from the base date to the standard quarterly date its
`Tenor` reaches (`utils.cds_dates`) with the accrued paid on default, on the curve the block is filed
under, the row's own `Deal` replacing any term. The plan names no date, so a tick on a later day is
a values patch, and a quote is still an instrument whose schema is its type's declarations. **Held
by** `test_credit_prices.py::test_the_bootstrap_recovers_the_survival_curve_its_quotes_came_from`.

**Two quote types, one landing each.** `Par_Spread` is the coupon in basis points with no upfront,
`Upfront` the percent of principal the buyer pays on the effective date at `Standard_Coupon`.
`DealDefaultSwap.quoted` names the field and its unit by quote type, which `Deal.quote` takes, and
the value is affine in either. A conventional spread is no third type: stated as a `Par_Spread` it
is an approximation its author owns. A type the default swap declares no landing for is logged by
name and left out, the curve family's `takes`. **Held by**
`test_credit_prices.py::test_a_quote_type_the_family_does_not_take_is_refused_by_name_and_left_out`.

**The knot rule, anchored.** One knot per used quote at its contract's maturity on the factor's
ACT/365 axis (`InterestRate.live_knots`), so the system is square: a contract maturing on or
before the base date refuses by name, and so do two maturing on one day. The curve's last hazard
runs on past its last knot in the credit Monte Carlo (`CurveTenor.get_index`'s `Hazard` read), so a
flat 1Y quote defaults over a ten-year set. The desk's `POST /book/survival` writes a block of
`Par_Spread` rows and the curve is solved from it in the same write. A cumulative hazard is zero at
tenor zero and a `SurvivalProb`
curve is flat below its first knot, so the written curve carries that anchor, which
`BenchmarkInstruments` holds (`held`): theta is the knots after it and the static buffer the whole
curve. **Held by** `test_credit_prices.py::test_a_quote_maturing_at_the_base_date_refuses_by_name`,
`test_service.py::test_a_credit_curve_is_solved_by_the_engine_from_the_quotes_the_cva_desk_states`.

**The solve is the curve family's**: `utils.CalibrationSolve` over `damped_newton` in float64 on the
host under the same `N_Iter`, `Tol` and `Damping_Halvings` declarations, seeded at each row's
running spread as a flat hazard, the written curve tested first as the curve family tests its own
([warm starts](#warm-starts)). The family `reads` `InterestRate`, so `bootstrap_order` solves the
curves it discounts on first. A solve that does not converge says so in a sentence, which a write
answers as its refusal. **Held by**
`test_credit_prices.py::test_the_solver_knobs_are_read_off_the_block_and_its_entry`,
`test_credit_prices.py::test_a_block_discounting_on_a_curve_another_family_solves_is_solved_after_it`,
`test_service.py::test_a_curve_its_interpolation_cannot_read_or_a_solve_that_does_not_converge_refuses`.

**The contract is the engine's, not the standard model's.** The default swap prices protection in
the midpoint form, counts the maturity day in its last accrual and accrues its first coupon from the
base date, so the ISDA standard model the credit Monte Carlo's `CDS_Tenors` runs reads the solved
curve's par spreads within 5e-3 of their quotes on a block accruing on its ACT/365 year, the maturity
day the most of it. **Held by**
`test_credit_prices.py::test_the_standard_model_reprices_the_solved_curves_quotes_to_its_conventions`.

**`Quote_Sensitivity`** leaves the connected curve, its anchor first, and the quote leaf for
`Config.bootstrap` to harvest, as the curve family does; there is no `Quote_Propagation`, the ride
being the curve family's. **Held by**
`test_credit_prices.py::test_the_quote_derivative_is_the_re_bootstrapped_difference`,
`test_credit_prices.py::test_a_default_swap_on_the_name_reports_its_quote_delta_beside_its_factor_greek`.
The solve reads a connected discount curve through its graph, so a curve quote's `dV/dq` on a deal
reading the survival curve carries its re-solve: on the gate's world a sold 4.5-year default swap's
delta to the 5Y swap quote is -1,747.40 and to the 10Y quote 4.14, the re-solve a fifth of the first
and all of the second. **Held by**
`test_credit_prices.py::test_a_default_swaps_delta_to_a_swap_quote_carries_the_survival_curves_re_solve`.

**The emitter** (`derivus_bloomberg.cds`) authors a block off the verified map: an `Upfront` row
where the terminal answers `CDS_QUOTED_PRICE`, a hundred less the price, a `Par_Spread` row where it
answers the spread alone, a print against a coupon other than the seed's refused `off-coupon` by
name, and the seed's conventions beside the rows. **Held by**
`test_credit_prices.py::test_the_terminal_authors_the_blocks_the_family_solves`,
`test_credit_prices.py::test_a_re_tick_is_a_values_patch_and_a_row_changing_its_type_a_new_plan`,
`test_credit_prices.py::test_a_seed_entry_without_its_conventions_refuses_by_name`.

## `InflationRatePrices` — an inflation curve solved from zero-coupon swap breakevens {#inflationrateprices}

The residual, solver and refusals are on [Inflation](../bootstrapping/inflation.md#inflationrate).

**A row is a tenor on the block's standard swap.** The block declares what its quotes are on -
`Currency`, `Discount_Rate`, `Price_Index`, and the reference rule
`Months_Lag` and `Reference_Type`, three months interpolated by convention and spelt as a
`YieldInflationCashflowListDeal`'s `Index_Reference`, which `reference_rule` reads - and
`InflationRate.contracts` authors each used row as a `StructuredDeal` over the engine's own two
legs, its `Tenor` whole years from the base date: an inflation list row paying a million grown by
the index ratio from the base date's reference to the maturity's, against a compounding
`CFFixedInterestListDeal` paying the million times $(1+b)^T$, both on the maturity. The row's own
`Deal` replaces any term of the structure, its legs under `Children` included. The plan names no
date, so a tick on a later day is a values patch. **Held by**
`test_inflation_prices.py::test_the_bootstrap_recovers_the_inflation_curve_its_breakevens_came_from`,
`::test_the_linker_on_the_solved_curve_marks_as_on_the_curve_it_came_from`.

**The quote lands on a column the overlay carries.** `Breakeven` is the swap's fixed rate in
percent, written by `CFFixedInterestListDeal.quote` on every annual row, a column affine in the
quote; the list's own compounding raises it to the power on the tape. A fixed amount of
$(1+b)^T$ would not be affine, and `_carry_quotes` would carry a one-percent secant for the
derivative. **Held by** `test_inflation_prices.py::test_the_quote_derivative_is_the_re_bootstrapped_difference`.

**The knot rule, on the index's clock.** One knot per used quote, at the latest month its final
reference reads with a weight, on the block's `Day_Count` from the index's `Last_Period_Start`, the
origin `pv_index_cashflows` projects from, so the system is square and lower triangular. The
curve is flat below its first knot as the curve family's is: at the last print the growth is one
whatever the rate, so no knot is held where a survival curve holds its zero hazard. A quote whose
final reference reads only printed months is a stated level that identifies nothing and refuses
by name, as does a `Price_Index` the market carries no `PriceIndex` for. **Held by**
`test_inflation_prices.py::test_a_quote_referencing_only_printed_months_is_refused_by_name`,
`::test_a_price_index_the_market_does_not_carry_is_refused_by_name`.

**The solve is the curve family's**, seeded at each breakeven as a continuous rate, $\log(1+b)$,
the written curve tested first as the curve family tests its own ([warm starts](#warm-starts)).
The family `reads` `InterestRate` and `PriceIndex`, so `bootstrap_order` solves the curves it
discounts on first and a patched print re-solves it. Where the base reference is the last print
and the final one reads one month, the root is the closed form $r(\tau)=T\log(1+b)/\tau$; under
the declared three-month interpolated rule the base reference reads May and June, 0.187% under the
last print on the gate's world, and the closed form misses the solve by up to 2.0e-4. **Held by**
`test_inflation_prices.py::test_the_bootstrap_recovers_the_inflation_curve_its_breakevens_came_from`,
`::test_a_block_discounting_on_a_curve_another_family_solves_is_solved_after_it`.

**The discount curve does not reach the curve.** Both legs pay on one day, so the discount factor
multiplies the residual and a swap prices the index ratio whatever it discounts on. Under
`Quote_Sensitivity` the solve reads the discount curve connected, as the credit family's does, and
its term in the chain rule is the residual itself, zero at the root: a swap quote's delta on a
linker is the linker's own discounting. **Held by**
`test_inflation_prices.py::test_a_linker_reports_its_quote_delta_beside_its_factor_greek`,
`::test_a_linkers_delta_to_a_swap_quote_is_both_curves_refitted`. There is no
`Quote_Propagation`, as the credit family declares none. Under `SIMM` a basis point of inflation
is one on the breakevens the curve is defined by, which here are the block's quotes: every one a
basis point up and the block re-solved, one row ([Calc Lifecycle](calc_lifecycle.md)). **Held by**
`test_simm.py::test_a_quoted_inflation_curve_moves_on_its_blocks_breakevens_re_solved`.

**The emitter** (`derivus_bloomberg.inflation`) authors a block and the `PriceIndex` it reads off
the verified map in one trip: a `Breakeven` row per believed swap in percent as the terminal prints
it, a swap answering nothing held out with `Use` No, the seed's conventions beside the rows, and
the index's prints from the first month the base date's reference reads to the last, the
terminal's next release its `Next_Publication_Date`. A late swap print or an index whose next
release is due refuses the trip by name. **Held by**
`test_inflation_prices.py::test_the_terminal_authors_the_block_and_the_index_the_family_solves`,
`::test_a_re_tick_is_a_values_patch_and_a_moved_tenor_a_new_plan`.

## `LogVar2FJModelPrices` — a smile fit with a forward-skew term {#logvar2fj}

The model is on [the theory page](../theory/stochastic_volatility.md); the stages, objective rows,
prior weights and report on [its Bootstrapping page](../bootstrapping/fx_and_equity.md#logvar2fjmodelparameters);
this is why it is built so.

**The block** is `OptionQuoteFamily`'s quote preparation plus this family's dials.
`derivus_bloomberg.equity_chain` emits one off a listed chain as premiums; `fx_surface_block` authors
the FX one off a built surface: two delta pillars at four wing expiries, because a `Bootstrap`
bucket frees one parameter per wing quote, and at least eight distinct contracts after snapping,
because a repeated contract is a weight, not an observation. **Held by**
`test_market_prices_partition.py::test_the_ladder_is_the_entrys_and_the_contract_floor_is_a_declared_lever`.
Its strikes are placed in log-moneyness and each vol is read where the pricer reads the surface's
type, through the family's `moneyness`: a Malz surface at that log-moneyness, an Explicit one at
the ratio of forward to strike, a Relative_Forward one at the strike's distance from the forward,
so a ratio surface is read on its own nodes. **Held by**
`test_cross_spot_model.py::test_the_emitter_reads_a_surface_on_its_own_axis`.

**The fit's forward is the pricer's.** `OptionQuoteFamily.expiry_forward` grows the spot at
`effective_yield`'s `r − q` between the spot dates of the base date and of each expiry, counted
under the convention a deal on the same underlying counts (`OptionQuoteFamily.spot_convention`:
the `Underlying` priced in `Priced_In`, else in the base, through `instruments.spot_convention`);
no days is no lag and no roll. `fx_surface_block` places its strikes at the same forward. The
lag rides in on `q` as the funding basis does, so the walk's carry and the premium's parity read
the same forward, while the premium discounts and the vol runs to the expiry itself. **Held by**
`test_equity_chain.py::test_the_calibrated_forward_is_the_priced_forward_at_every_pillar`,
`test_market_prices_partition.py::test_the_surface_blocks_forward_is_the_priced_forward_at_every_pillar`.

**A quote nothing prices is dropped.** The residual is a premium miss over the quote's Black vega at
its own vol, so the fit drops, with a warning naming its strike, a quote whose vega is not positive.
A quote expiring on the base date is one under either quote type, a premium's vol reading zero over
zero time. **Held by** `test_equity_chain.py::test_a_premium_quote_expiring_on_the_base_date_is_dropped`.

**ξ is stored and the level derived.** The factor stores `ξ(t) = E₀[h_t]` and derives
`L*(t) = log ξ(t) − ½Var(ℓ_t + s_t)`, so `E₀[h_t] = ξ(t)` whatever the vol-of-vol; a stored level
would drag the ATM level with every vol-of-vol move. ξ is flat forward variance between ATM expiries,
the shape a variance-swap strip is quoted in [@demeterfi1999], so every ATM reprices exactly
([theory](../theory/stochastic_volatility.md#the-forward-variance-curve)).

**The residual is NIG on the variance clock, its drift forced**
([theory](../theory/stochastic_volatility.md#the-residual); [@barndorffnielsen1998]): no intensity,
no compensator, no parameter the greeks cannot reach. `Alpha` and `Beta` are fitted in unconstrained
coordinates that stay admissible at every iterate, and the factor asserts admissibility at load. A
written pair is read back into those coordinates at any `Alpha`, the softplus inverse taken where
`expm1` stays finite (`utils.LogVar2FJ.ab_inv`). **Held by**
`test_logvar2fj_json.py::test_a_warm_start_at_a_large_alpha_writes_it_back`.
`Residual_Law: Gaussian` is a limit and test mode whose `Alpha` and `Beta` report zero rows, so the
sensitivity set does not depend on the mode. **Held by** `test_logvar2fj_json.py::test_the_gbm_limit_reproduces_the_gbm_arm`.
The fit prices the law its block declares in both estimators: the walk draws the kit's own residual
(`pricing.LogVar2FJKit.residual`) and the quadrature drops the mixer under `Gaussian`. What a law
reads is said once (`LVFit.reads`), and under `Gaussian` nothing reads `Alpha` or `Beta`: no stage
fits them, no prior row, shape floor or conditioning-share penalty holds them, a warm start leaves
them unread (a Gaussian factor may omit them), no guard, report line or reserve line reads them
(its `Beta` entry is zero) and the factor is written without them, the price factor filling its
own. So the family's forward-smile reader at a Gaussian factor reads the smile that factor prices,
the NIG law's limit as `Alpha` grows, and a Gaussian block writes the same factor whatever
admissible value it states of the pair; a pair setting outside its declared range is refused by
name whatever the law reads (`utils.LogVar2FJ.typed`). **Held by**
`test_logvar2fj_json.py::test_the_gaussian_law_is_the_nig_laws_limit_as_alpha_grows`,
`::test_a_gaussian_block_writes_the_same_factor_whatever_admissible_pair_settings_it_states`.

**ξ is re-solved at every outer iterate**, segment by segment against each ATM premium (triangular:
an option to T never reads ξ beyond T), so every candidate reprices the ATM term structure exactly
and is judged on the smile alone. Each segment is a damped Newton (`Xi_Solve_Iterations`,
`Xi_Solve_Damping`, `Pillar_Tolerance`) returning one Newton step at its root,
`x* − F/detach(∂F/∂x)`, so `dξ/dθ` and `dξ/dq` ride the tape and the outer `least_squares`
[@branch1999] keeps an exact Jacobian. **Held by**
`test_logvar2fj_json.py::test_the_fit_reprices_its_atm_strip_fits_its_wings_and_writes_every_field`.

**The walk is a closed form on the quotes' own grid.** Both factors are linear in their shocks, so a
block's path is one prefix sum of its shocks, a product with a triangular ones matrix
(`utils.LogVar2FJ.ou_path`); under `Invert_Spot` the measure shift
is the state's own `√V`, so that case keeps the recursion. A block ends at every quoted maturity,
forward window end and bucket knot, so the fit reads at a maturity what a pricer reads there.

**`Vanilla_Pricer: Quadrature`, the default, is a surrogate**: Gauss-Hermite [@golub1969] over a
lognormal clock matched on its moments and the exact mixer, with no seed and no sampling noise. θ\*
fitted under it is used by pricers that walk; the gap is on the Bootstrapping page. Forward-start
rows walk either way. Quadrature refuses a `Cap_A` level and a second calendar bucket, its moments
needing an uncapped exponential, one leverage share and, under NIG, one mixer. **Held by**
`test_logvar2fj_json.py::test_a_second_calendar_bucket_under_quadrature_refuses_saying_why_under_either_law`.
`Cap_A` null is the family's convention, omitted or stated: the fit runs uncapped and writes the corner `LVFit.cap_level` reads off the fitted stationary law, which
a level is raised to. **Held by** `test_logvar2fj_json.py::test_a_null_cap_fits_as_omitted_and_writes_the_corner`.
The walk's draws are fixed for the fit, so `Paths` is the noise floor under θ\*, not a confidence
interval.

**Where it runs.** A fit that walks nothing (quadrature, no forward block) runs on the host, its
tensors too small for a card; a walk runs on the job's device, its draws made on the host so a seed names one draw on any device.
`Calculation.factor_leaf` moves θ onto the calculation's device before splicing it, so `dV/dq`
crosses the boundary. **Held by**
`test_logvar2fj_json.py::test_the_quote_switch_writes_the_same_factor_and_publishes_its_leaves`.

**A previous factor is the warm start**: every parameter its law reads and the ξ strip seed at it
and the fit is the joint polish alone, the staged search existing to find a basin a written factor
names. `Fit_Mode: Bootstrap` stays cold, having no joint stage; a factor carrying a retired key or
the other `Residual_Law` refuses by name. **Held by** `test_logvar2fj_json.py::test_a_previous_factor_makes_the_fit_the_polish_alone`,
`test_logvar2fj_json.py::test_a_warm_start_off_the_other_residual_law_refuses_by_name`.

### What is fitted, and from what {#logvar2fj-sources}

The quotes fit; a history is a soft prior row and never a pin; the structure is declared. Under
`Fit_Mode: Global` each fitted pair has its own stage and moves again in the joint polish, a pinned
slow pair excepted:

| Written field | Set by | What a history contributes |
| --- | --- | --- |
| `Xi_Curve` | the ATM quote at each expiry, exactly, by the inner solve at every outer iterate | nothing |
| `Alpha`, `Beta` | the quotes to `Stage_Horizons`' first entry (0.25y), beside two soft rows on `log α` and `β/α`; under `Residual_Law: Gaussian` nothing, the pair unwritten and the factor filling its own | the rows' target where its standard error is at or under the class spread and its clock share is clean, else the class default (`LVPriors.residual_hierarchy`) |
| `Rho_S`, `Sigma_S` | the quotes to its second entry (1y) and the forward rows, beside two soft rows on `ρ_s` and `ρ_s σ_s` | the rows' target where the block declares none (`LVPriors.leverage_prior`) |
| `Rho_L`, `Sigma_L` | the quotes past a year where a wing reaches `Slow_Horizon`; otherwise pinned at `Slow_Factor_Prior`, else the class default signed by the fitted `ρ_s` | a soft row where the ladder fits the pair; never the pin (`LVPriors.slow_prior`) |
| `Kappa_L`, `Kappa_S`, `C_Min`, `Steps_Per_Year`, `Residual_Law`, `Stickiness_Band` | the block's declarations, copied | nothing |
| `Cap_A`, `On_Guard`, `Skew_Gradient` | derived or read off the fit at θ\* | nothing |

A history is the `LogVar2FJImpliedSpotModel.<name>` block `LogVar2FJCalibration` writes in
`Price Models`, every estimate beside its `_SE` (`utils.LogVar2FJ.SLOW_HISTORY`); it is the
historical measure's, so it enters as a prior and the quotes still move every coordinate it
touches, which stays in θ\*, the Jacobian and the quote contraction. A block missing an estimate or
its standard error refuses by name. **Held by**
`test_cross_spot_model.py::test_the_history_a_cross_reads_is_its_own_axis`. **Not gated:** the
hierarchy's choice between a history and the class default.

### The solver and a failed fit {#logvar2fj-solver}

**Each stage is one `least_squares` call**, `method='trf'` (a trust-region reflective method for
bounds [@branch1999]) with `x_scale='jac'` and the exact vmapped Jacobian (`LVFit.jacobian`), boxed
by `LVFit.bounds_of`: the block's `*_Bounds`, `Alpha` and `Beta` in the unconstrained coordinates
`utils.LogVar2FJ.ab` maps inside the residual's admissible set, and `Rho_S` within
±√(1 − ρ_ℓ² − `C_Min`), one-sided under `Model_Priors: Off`. A stage stops at `Tolerance` (scipy's
`ftol`, 1e-8), `Step_Tolerance` (`xtol`, 1e-12), scipy's own gradient test (`gtol`, 1e-8, which the
block does not declare) or `Max_Iterations` evaluations (`max_nfev`, 150), and its log line names
the rule by scipy's status (`LVFit.STOPS`). A stage that spends its budget is logged `CAPPED at
Max_Iterations` and the fit goes on; under `Quote_Sensitivity: Yes` a last stage so stopped
refuses, θ\* being no stationary point, and one meeting a rule on its last allowed evaluation
does not. **Held by** `test_logvar2fj_json.py::test_each_stage_names_the_rule_that_ended_it`,
each rule driven by its own field. The search starts once, from the priors' seed or a previous
factor; nothing restarts it from elsewhere.

**What counts as identified.** `LVFit.prior_ratios` reads, per fitted coordinate, the norm of its
prior rows' column over one quote row's (the data column's norm over the root of its row count):
past `LVFit.PRIOR_RATIO` quote rows the coordinate is the prior's, and where the data column is
under `Jacobian_Rcond` of the prior's the quotes are silent on it. Both land in `On_Guard`.

**A fit that fails writes nothing.** `LVFit.verify` refuses, by name and with its remedy, before
the factor is written: an ATM pillar the ξ solve leaves more than `Atm_Miss_Max` (1e-4) relative
off; a bucket on the `C_Min` box under `Idiosyncratic_Share: Refuse`; a stationary log-vol sd
outside `Log_Vol_Sd_Band` under `Stationary_Spread: Refuse`; more than `Cap_Headroom_Max` (1e-5) of
the fit's path-days at or above the corner it writes. `Floor`, on either declared guard, takes the
fit and says so in the report. The refusal raises out of the bootstrap. **Held by**
`test_logvar2fj_json.py::test_the_stationary_guard_refuses_the_same_surface_by_name`,
`test_logvar2fj_json.py::test_a_flat_surface_is_reproduced_floored_and_written_off_guard`.
**Not gated:** the ATM, `C_Min` and headroom refusals.

### Priors and guards {#logvar2fj-priors}

Whatever the ladder cannot identify
([what the vanillas identify](../theory/stochastic_volatility.md#what-the-vanillas-identify)) carries
a prior row.

| choice | why |
| --- | --- |
| a prior is a soft row, never a pin | a pin leaves θ\*, the Jacobian and the quote contraction |
| one standard error costs one quote missing by one vol point | scaled otherwise, a row is a pin or nothing |
| the leverage prior is two rows, `ρ_s` and `ρ_s σ_s`, on the engine's axis | one row alone is evaded through the other factor |
| a prior reads the block, else a history, else the class default | a desk's view, then an estimate, then a convention |
| the residual rows are on `log α` and `β/α` | a row on β alone is obeyed by running α to its ceiling |
| a history counts only where its SE beats the class spread | otherwise it says less than the default |
| a history number is clipped into the fit's box | outside it, it crushes the derived boxes |
| `Residual_Shape_Floor` softly floors `α·δ_A` | nothing else bounds α below |
| the `ρ_s` box is symmetric with priors on | which way a smile leans is the prior's statement |
| the slow pair is pinned without a wing at `Slow_Horizon`, signed by the fitted `ρ_s` | the slow skew must not oppose the fast |
| `Model_Priors: Off` is the vanilla-only fit | the switch a bit-identity gate runs under |

**Held by** `test_logvar2fj_json.py::test_two_class_tables_disagreeing_in_sign_refuse`,
`test_logvar2fj_json.py::test_a_withdrawn_declaration_refuses_by_name`,
`test_logvar2fj_json.py::test_a_priors_off_fit_is_bit_identical_to_its_banked_reading`.

**Guards are readings, never re-solves.** `On_Guard` names every guard θ\* sits on (a box edge, a
share near its bound, a prior row past `LVFit.PRIOR_RATIO` quote rows, a coordinate the quotes are
silent on) and is collected into the mark's `Stats`, so a price carries the flag. No guard moves
θ\*, which keeps the quote contraction where it was taken. **Held by**
`test_logvar2fj_json.py::test_a_fit_forced_onto_a_box_names_it_and_the_mark_reports_it`,
`test_logvar2fj_json.py::test_a_ladder_with_no_wings_reads_its_skew_as_silent`,
`test_logvar2fj_json.py::test_the_stationary_guard_refuses_the_same_surface_by_name`.

### Crosses and the axis {#logvar2fj-crosses}

An `FxRate` is a currency priced in the base, so a desk's leverage view can carry the other sign
here; `security_map.leverage_prior` turns the seed's view onto the axis the book fits. A cross is
fitted on its alphabetically later token priced in the earlier, however the deal or surface is
written, so one pair has one law ([the pair's key](structures.md#accrual)). The block's `Priced_In`
is a resolved `FxRate` reference and the spot is `FxRate.<Underlying> / FxRate.<Priced_In>`, blank
being the base's rate of one, so the ratio is the only spelling. Each leg's carry is the curve its
own `FxRate` names, so the fit's forward is the deal's. The block is filed `<later>.<earlier>`, never
as a two-token `FxRate`, which discovery reads as a spot plus a basis tail. **Held by**
`test_cross_spot_model.py::test_the_fit_is_the_same_on_either_base`,
`test_cross_spot_model.py::test_the_axis_is_the_pairs_not_the_surfaces_spelling`,
`test_cross_spot_model.py::test_the_seed_prior_arrives_on_the_fitted_axis`.

### The forward block and the reserve {#logvar2fj-forward}

The split between β and `ρ_s σ_s` is what a forward smile sees and an autocall reads.
`Forward_Smile_Source` is `None`, `Quotes` (traded forward-starts) or `Reference` (a reference
model's forward smiles), both off `Forward_Smiles`. A view fitted as a target is paid for in vanilla
fit, so `Prior` is withdrawn. A source enters at stage 3, which fits `(ρ_s, σ_s)`, and moves the
later buckets of `β(t)` and `ρ_s(t)`: a smile at T never reads a bucket past T while a forward smile
reads nothing else.

- **The targets are differences**, forward slope and butterfly less the market's spot ones. A ratio
  would divide by a spot quantity near zero on a symmetric smile and fit noise.
- **An unreachable tenor is dropped by name**: a row whose nearest rung is more than
  `Spot_Rung_Tolerance` of Δ away would difference against the wrong maturity.
- **A short Δ identifies the residual pair**: over a quarter the residual is nearly Gaussian.
  **Held by** `test_logvar2fj_json.py::test_the_forward_block_identifies_the_residual_pair_the_vanillas_leave_at_its_prior`.

**Where the forward smile is not quoted, the factor carries a reserve line**, `Skew_Gradient` and
`Stickiness_Band`, from which a deal reporting `Greeks: First` composes `Skew_Reserve`, the parameter
move being the minimum-norm one, per deal and for the set, the set's being its deals contracted
rather than summed. A deal's reserve is one reverse sweep per deal against every leaf, run only
where a line is written. The fit's own reported rows sit on grid block ends, since a window end off
one splits a mixer and moves θ\*; the factor's line is read again at the declared window off θ\*.
**Held by** `test_logvar2fj_json.py::test_the_skew_reserve_is_the_minimum_norm_contraction`,
`test_logvar2fj_json.py::test_the_reserve_is_per_deal_beside_the_portfolio`,
`test_logvar2fj_json.py::test_the_per_deal_sweep_runs_only_on_a_written_line_and_holds_no_tape`
(CUDA only).

**Under `Fit_Mode: Bootstrap`** the ladder's wing expiries are the buckets: bucket k is fitted to
expiry k's wings given the buckets before it, and a lever its wings do not free is tied to the
bucket before. A forward source is `Global` only, so one the block states refuses by name
(`LogVar2FJModelParameters.fit_for`), while the family's reader
(`LogVar2FJModelParameters.forward_smiles`) still reads the forward smile a Bootstrap factor
prices. The reserve line reads no declared window: the block-end rows stand, differentiated in the
last bucket's own `Beta` and `Rho_S`, a tie never overwriting a coordinate the line moves
(`LVFit.build`). **Held by**
`test_logvar2fj_json.py::test_a_bootstrap_fit_writes_its_factor_and_its_reserve_line_under_either_law`.

### Quote-space risk {#logvar2fj-quote-risk}

`Quote_Sensitivity: Yes` is the Gauss-Newton contraction at the stationary point through
`utils.LeastSquaresSolve`, over the coordinates no box holds, on the column-scaled Jacobian cut at
`Jacobian_Rcond` [@hansen1987]. Each market premium carries its quote as a splice worth zero
forward, so the switch cannot move a fitted digit. It refuses where a stage stopped off stationarity
and under `Fit_Mode: Bootstrap`, whose θ\* is a stationary point of no single objective
([the stationarity contract](quote_sensitivities.md#the-stationarity-contract)). **Held by**
`test_logvar2fj_json.py::test_the_quote_switch_writes_the_same_factor_and_publishes_its_leaves`.

### The quanto drift is inside the walk {#logvar2fj-quanto}

The GBM arm applies a quanto as one carry off an implied ATM vol; a walking kit has none, so it is
handed the correlation and the walk adds `−q_k √V_k` a day, `q_k = ρ_q σ_FX,k √δ_k`, the drift
following the variance path ([theory](../theory/stochastic_volatility.md#equity-and-fx)). `ρ_q` is the marked equity/FX
correlation read as a total-return correlation; applied to the day's total sd it already is the
framework's correlation given the mixer, so it is not divided by the mixer's dilution. Only the
autocall passes the loading; `Compo` is refused, and so is a quanto naming no correlation. A
correlation mints no leaf, so its delta is a common-random-number bump (`Correlation_Bump`).
**Held by** `test_logvar2fj_json.py::test_the_quanto_loading_is_off_at_zero_correlation`,
`test_logvar2fj_json.py::test_the_quanto_gbm_limit_reproduces_the_gbm_quanto_deal`.

### What the quotes cannot say {#what-the-quotes-cannot-say}

Limits of the market data available, not of the engine:

- **A tight declared standard error is a pin**; `On_Guard` flags it, and `Leverage_Prior_SE` is
  where a desk states its own spread.
- **The skew-share prior's width is asserted, not measured**: an uncontaminated history would measure
  it, and an index history is contaminated by its leverage.
- **Vanillas alone do not pin α**: on the fixture's model-owned ladder the fit lands on the class
  prior, and one-month `Reference` rows recover the world's α. A vendor chain quotes no forward-start.
- **A closes-only archive attenuates the estimator's cross-name shock correlations**, a smoothed
  shock being a functional of one name's noisy closes.
- **A ladder shorter than `Slow_Horizon` cannot reach the flat limit**, the pinned slow pair
  injecting skew a flat surface does not want.
- **`Kappa_L` and `Kappa_S` are declared, never fitted**, and they move a mark. On the fifteen-quote
  ladder of `tests/fixtures/data/logvar2fj_world.json`, cold fits at `Kappa_S` 3, 6 and 12 by
  `Kappa_L` 0.25, 0.5 and 1.0 leave a vanilla RMSE rising with both speeds from 0.550 to 0.959 vol
  points (0.7291 at the declared 6 and 0.5). Against the declared pair, (3, 0.25) moves a 7-month
  85% put, a 12-month at-the-money put knocking in at 75% and a two-year autocall by +7.4%, +5.5%
  and +10.5%, and (12, 1.0) by -9.2%, -6.6% and -10.1%, at 65,536 paths over three seeds agreeing
  within 0.4 points.
- **The default vanilla pricer is a surrogate**, and the forward-start rows carry the walk's
  small-sample bias at `Paths` ([limitations](../limitations.md#the-calibration)).

## `FXVolPrices` — a smile quoted in delta {#fxvolprices}

An FX smile ticks in as ATM, risk-reversal and butterfly quotes by delta, and the pricers read a
log-moneyness surface; this family converts one into the other
([specification](../bootstrapping/fx_and_equity.md#fxvol)).

**The grid is pinned, because refinement is compile-time work.** The solve refines a log-moneyness
grid until it resolves the smile to `Grid_Tolerance`, so the grid is a function of the quotes;
refined at factor construction, every vol tick would move a node, a new plan and a recompile. So the
bootstrap refines once and writes the grid with the factor, and a re-bootstrap finding its own
surface at the same expiries and tolerance reuses it (`pinned_grid`), moving only the vols.
`Factor2D.solves_delta_surface` is what lets a solved surface keep its grid. Below 1e-8 the
refinement does not terminate, so that bound is `Grid_Tolerance`'s declared domain, not a dial.

**Each convention offers one value**, because the solve implements one: a premium-adjusted forward
delta and the delta-neutral straddle ATM [@reiswich2010]. `BF` is the smile strangle; a broker's
market strangle is a different number [@clark2011]. "Malz" is a label: the wings are piecewise linear
in delta, not Malz's quadratic [@malz1997]. The family writes its surface with `Premium_Adjusted:
Yes`; an authored `Delta_Surface` states its own on the factor, the asset class's convention by
default — `Yes` on `FXVol`, the plain forward delta `No` on `EquityPriceVol` and
`CommodityPriceVol` ([the two conventions](../theory/asset_pricing.md#delta-convention)).
**Held by** `tests/test_delta_convention.py::test_a_commodity_delta_surface_is_placed_by_a_plain_delta_unless_it_states_otherwise`,
`::test_a_commodity_delta_surface_stating_a_premium_adjusted_delta_is_placed_by_it`,
`::test_a_plain_atm_node_sits_at_a_true_half_delta`,
`::test_an_fx_delta_surface_keeps_the_premium_adjusted_delta`.

**The ATM row is the surface's ATM vol.** `Factor2D.malz_skew` places it at the delta-neutral
straddle strike, so the written ATM vol is the quoted number, and `GBMAssetPriceTSModelPrices` takes
those rows as its ATM column wherever this family wrote the surface, evidenced by the fingerprint
`pinned_grid` reads, never by the name, and reads any other surface at the ATM coordinate of its
type ([the two sources](quote_sensitivities.md#the-atm-column)). **Held by**
`tests/test_gbm_term_structure.py::test_a_surface_is_read_at_the_atm_coordinate_of_its_type`.
`Quote_Sensitivity` leaves the surface connected to its quotes, bit-identical either way
([the delta solve](quote_sensitivities.md#the-delta-solve)). A share's quanto correlation pairs the
currency its `EquityPrice` states (`get_currency`) with the base, so a market carrying no share, or
one stating no `Currency`, fails the fit naming what it lacks. **Held by**
`tests/test_gbm_term_structure.py::test_the_share_s_currency_is_read_as_its_factor_states_it`.

!!! warning "One ATM quote, two families, two partial derivatives"
    This block's ATM row is also `GBMAssetPriceTSModelPrices`' ATM column, so with **both** blocks
    asking for `Quote_Sensitivity` one JSON number reaches a valuation through two maps and its
    `dV/dq` arrives split over two `quote_leaves` entries under the *same* descriptor. Each half is
    correct and neither is the total: a consumer must group by descriptor across blocks and **sum**
    ([the attachment](quote_sensitivities.md#the-attachment)).

**A point may carry a two-way, and the bootstrap never reads it.** Every read here is of
`Quoted_Market_Value`, so the surface and every mark are the mid's; the one reader of
`Quoted_Bid`/`Quoted_Ask` is [`derivus.structures`](structures.md#two-sided), which charges each leg
the pillar's half-spread times its vega to that pillar. *The spread is the quote's; the mid is the
book's.* **Held by** `test_service.py::test_a_two_way_ticks_beside_the_mid_and_a_moved_pillar_still_refuses`,
`test_structures.py::test_a_book_with_no_two_way_quotes_exactly_as_it_always_did`.

**Timestamps are stored, never priced**; what counts as too old is the consumer's policy.
`config.CustomJsonEncoder` writes a midnight stamp as a date and any other in ISO form, so intraday
snapshots survive a save. The web edits a declared date in a day picker only where it holds a day
or nothing, and a stamp with a time as the text it holds (`inputType` in `web/src/tokens.ts`).
**Held by** `web/scripts/tokens_check.mjs`.

A curve or surface field the market leaves at its declared blank (the shape's `blank` in
`schema.TYPES`) reads `default blank`, its value a dash, as any blank field does, rather than the
blank's text (`blankShape` in `web/src/tokens.ts`). **Held by** `web/scripts/tokens_check.mjs`.
A required field says `must be stated` only while its input holds nothing, or, read only, while the
document states nothing for it (`owed`), so a field typed in stops saying it before it is saved,
and a label reads apart from each word beside it. **Held by** `web/scripts/tokens_check.mjs`.

The Settings screen draws a section nothing declares as what it is (`sectionAs` in
`web/src/tokens.ts`): `Model Configuration` as the process each factor type, then each named
factor, is simulated with (`modelRoutes`), in the table the Bootstrapper's interpolation rules read
as, and not at all where it routes nothing; any other section as its entries. **Held by**
`web/scripts/tokens_check.mjs`.

## Open

The surrogate vanilla pricer ([limitations](../limitations.md#the-calibration)); the tick, which
re-prices curve blocks through `service.curve_quotes` and no credit or inflation block; whether a
missing `Prices` refuses in process, the nominal leverage weight, the correlation as a leaf ([desk
decisions](../limitations.md#decisions-waiting-on-the-desk)).
