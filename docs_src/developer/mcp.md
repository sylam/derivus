# MCP Binding

`derivus_mcp/server.py` serves the derivus verbs as MCP tools, so a model can book, quote and value
in plain language. It is a client of `DV_Service` beside the web UI and the Excel add-in, and owns
no logic: each tool adapts one or two endpoints, so anything a tool needs that no endpoint answers
is a missing verb on the service, never code here. It sits outside the `derivus` package because
importing the engine pulls torch into a process that only speaks HTTP.

| where | what |
| --- | --- |
| `derivus_mcp/server.py` | the tools, prompts and resources on `MCP`, the host-facing `INSTRUCTIONS` and `RECORD`, `main` (stdio) |
| `Service`, `configure` | the HTTP client; `session` is the transport seam a test drives in process |
| `_await_result` | the poll loop every waiting tool rides, reporting progress on each poll |
| `_summary`, `_booking` | a run trimmed to its replay tuple and table shapes, or to the job's own outcome a `stat` names; a booking answer to that booking |
| `derivus/service.py` | the endpoints, and `Metronome` behind `--tick` |

Tests named below are in `tests/test_mcp.py` unless another module is given; they drive the tool
functions against the in-process service (`configure(session=TestClient(service.app))`). The module
imports only `asyncio`, `os`, `time`, `requests`, `mcp` and `mcp_types`. **Held by**
`test_the_mcp_server_imports_neither_the_engine_nor_the_add_in`.

## Running it

```
pip install 'derivus[desk]'                     # service, binding and quote sheet; python 3.10+
DV_Service --book path/to/job.json
claude mcp add derivus -- DV_MCP
claude mcp add derivus --env RF_SERVICE_URL=http://host:8000 -- DV_MCP   # a service elsewhere
```

`RF_SERVICE_URL` (default `http://127.0.0.1:8000`) is the variable the Excel add-in reads, so one
setting configures every client; `DV_SPINE_TOKEN`, where set, is sent as the bearer on every call.
No `.mcp.json` is tracked, because it would pin one machine's paths into the repo.

## The instructions

A host shows the server's `instructions` to the model once per session, before any call, so they
are the desk's orientation and the module docstring stays the maintainer's. A desk has two modes
and no roles, so the orientation is composed from the mode its service is in (`orientation`).
`INSTRUCTIONS` is the part every desk reads: start with `desk_status`, a deal states its terms and
leaves conventions to their declared defaults, the wire forms (`{".Timestamp": "YYYY-MM-DD"}`,
`{".Percent": 2.5}`), an FX `Strike_Price` is on the engine axis, a refusal is an answer, quoting
is not booking, and how the market is worked. `RECORD` is what a desk that keeps a record adds:
the ticket a booking is and its second seat, the record's reads and declarations, the paper. It
names every tool the service answers its 404 for on a desk that keeps none, and `INSTRUCTIONS`
names none of them. `orient` reads the mode off `GET /book/status` as the server starts, `spine`
being null on a desk that keeps no record, and a service that does not answer then leaves the
recording desk's orientation standing. **Held by**
`test_the_instructions_a_host_shows_are_the_desks_orientation`,
`test_a_desk_that_keeps_no_record_is_told_so_and_oriented_without_its_tools`,
`test_a_host_is_shown_the_orientation_of_the_mode_its_service_is_in`; **Not gated:** `main`
calling `orient`.

## The tools

A tool's docstring is the contract the model reads, and every read carries the read-only hint so a
host runs discovery without asking to write. **Held by**
`test_every_tool_is_registered_and_carries_its_contract`, which holds the registry to exactly these
tools and the writers to exactly those without the hint. A tool describing one named type or
structure takes it as `name`. **Held by**
`test_every_describe_tool_takes_the_name_of_what_it_describes_as_name`.

| tool | endpoint: what |
| --- | --- |
| `desk_status` | `GET /book/status`: date, currency, every curve the market holds and its surfaces with their snap times, models, netting sets, last XVA, terminal |
| `list_instrument_types`, `describe_instrument_type` | `GET /schema`: the bookable types; one type's declared fields, a non-type answered with close matches |
| `describe_structure`, `describe_calculation_type`, `describe_factor_type`, `describe_configuration` | `GET /schema`: a structure, calculation, price factor, or the bootstrap dials |
| `describe_answer` | `GET /schema`: what each key of one answer the service gives means (`Answer`), or on a desk keeping a record what one act a seat's `may` names is called (`label`) and does (`description`) (`Act`); a tool whose answer a reader asks about points here rather than restating its keys |
| `job_skeleton` | `GET /schema/job`: a minimal job that loads |
| `read_book`, `read_deal` | `GET /book`: one row per deal with its `deal_path`, and the factors `GET /book/market` says the market carries; one deal verbatim |
| `book_deal`, `amend_deal` | `POST /book/deals`: add or close via offsetting fill; merge fields at `deal_path`, `execution_reference`, or `(agreement, instrument)` |
| `validate_book`, `describe_book` | `POST /validate`, `/describe` over the live book |
| `describe_portfolios`, `declare_portfolio` | `GET`/`POST /book/portfolios`: the declared tree |
| `price_candidate` | `POST /book/price`: the book with a candidate or a quote, or alone, a request naming both refused (**Held by** `test_a_what_if_naming_a_deal_and_a_quote_refuses_by_name`); nothing written |
| `xva_increment` | `POST /book/price` with `xva_increment`: what a candidate, a quote or a trade the book holds (`deal_path` with `reference`, `execution_reference`, or `(agreement, instrument)`) adds to its netting set's CVA, FVA and peak exposure, with and without it on the same paths; nothing written |
| `describe_calculations`, `configure_calculation`, `run_calculation` | `GET`/`POST /calculations`, `POST /calculations/run`: the desk's named calculations |
| `solve_deal` | `POST /book/solve`: one field solved to a target, the deal ready to book |
| `solve_structure`, `book_quote` | `POST /book/structure`, `/book/quote`: a quote filed pending; its acceptance |
| `list_quotes` | `GET /book/quotes`: every quote given that the seat `actor` is shown, newest first, with where each stands |
| `approve_ticket`, `reject_ticket` | `POST /book/approve`, `/book/reject`: a second seat's verdict on a ticket, named by it or by an accepted quote's id |
| `worklist` | `GET /book/worklist`: what waits on the seat asking |
| `describe_seat` | `GET /book/seat`: the nodes the seat asking holds each verb at, and the verb each act demands under the map in force |
| `poll_result`, `fetch_table`, `deal_values` | `GET /results/{id}[/{table}]`: status and shapes, or the outcome a `stat` names; one capped page; the book's `total` and its `deals` in book order, each `{reference, value}` |
| `update_market_quotes`, `patch_market_values`, `retire_market_overrides` | `POST /book/market`: quote blocks ticked and bootstrapped; values patched; the block's own entries retired, the file's standing again |
| `configure_book` | `POST /book/configure`: one bootstrap dial, the market re-bootstrapped |
| `describe_curve`, `configure_curve` | `GET`/`POST /book/curve`: curves as definitions; a curve authored from its rows |
| `set_base_date` | `POST /book/date`: both dates moved, every curve re-rolled |
| `tick_market_from_bloomberg` | `POST /book/bloomberg`: surfaces, curve rows and spots off this terminal |
| `describe_securities`, `configure_securities`, `verify_securities` | `GET`/`POST /book/securities`, `POST /book/securities/verify`: the ticker seed, map and IPV join |
| `book_dependencies`, `setup_market` | `GET`/`POST /book/dependencies`, `POST /book/setup`: what a trade needs; that market built |
| `calibrate_spot_model` | `POST /book/model`: one pair's spot model fitted, never on the tick |
| `declare_survival_curve` | `POST /book/survival`: a counterparty's curve solved from the CVA desk's spreads, written as its quotes |
| `book_risk_summary` | `GET /book/risk`: the mark and its largest quote and factor rows |
| `xva_view`, `recalc_xva` | `GET /book/xva`, `/book/xva/{reference}/profile`, `POST /book/xva`: the cached projection per netting set, or one set's row with its exposure profile; the verb that moves it |
| `book_diary` | `GET /book/diary`: every payment, fixing and expiry, and each booking's premium |
| `close_check`, `declare_close` | `GET /book/close/check`, `POST /book/close`: whether a close is legal; the close |
| `book_markets`, `declare_market` | `GET`/`POST /book/markets`: the closes, names and snapshots; a name declared |
| `book_files`, `declare_file` | `GET`/`POST /book/files`: the files the record declares by content, beside the ones the book names by path; a file declared |
| `book_activity` | `GET /book/activity`: the record's strip |
| `export_settlements` | `POST /book/settlements`: the settlement file for a day, its payments and premiums each with its kind, trade, client and who pays whom; no standing settlement instructions, which the bank's payment system owns |
| `file_status`, `file_lifecycle` | `POST /book/transition`, `/book/lifecycle`: a payment, a premium or a fee under the agreement it names, a confirmation, collateral moved - `settle`, `confirm`, `collateral`; a fixing, a ruling, or an election, which asks `book` at the node its position sits at |
| `book_cash`, `collateral_calls` | `GET /book/cash`, `/book/collateral`: money moved; what each CSA calls |
| `mark_book`, `book_pnl` | `POST /book/marks`, `GET /book/pnl`: the close's marks; the P&L between them |
| `book_positions` | `GET /book/positions`: positions under agreement and portfolio |
| `declare_legal_entity`, `declare_agreement`, `describe_agreements` | `/book/entities`, `/book/agreements`: the paper the book trades under |
| `describe_official_calculation`, `declare_official_calculation` | `GET`/`POST /book/calculations`: what the desk's official credit run runs at, the `calculation` policy |
| `describe_credit_limits`, `declare_credit_limits` | `GET`/`POST /book/limits`: the credit limit each legal entity is held to, the `limits` policy |
| `web_view` | `GET /schema` (`service.desk_identity`): builds a hash-routed deep link into the web examiner (`web/src/route.ts`) for the bound environment (**Held by** `test_mcp.py::test_web_view_builds_encoded_deep_links_with_environment`, `test_service.py::test_schema_publishes_desk_environment_and_brand_from_home_config`) |

A tool of the record answers the service's 404 on a desk that keeps none, never an empty answer a
model would read as agreement, in the seam's one sentence (`spine.NO_RECORD`): what the desk
cannot do, and that whoever runs it gives it a record. **Held by**
`test_a_desk_that_keeps_no_record_is_told_so_and_oriented_without_its_tools`.

## Prompts and resources

A host offers prompts as commands and resources as documents, so both are contract. Two prompts,
each a numbered walk: `quote_a_structure` and `morning_desk_check`. Four resources: `derivus://book` (the job
document), `derivus://schema/{store}` (any store `/schema` serves, as it serves it),
`derivus://quote/{quote_id}` (the pending trade) and `derivus://quote/{quote_id}/sheet` (the
`.xlsx`, so the client's workbook travels as a file rather than a path on the service's disk); a
quote answers with those two URIs under `resources`. **Held by**
`test_the_host_is_offered_three_walks_and_four_documents`. **Not gated:** what each walk says, the
gate reading the prompts' arguments; that a quote's two resources, naming no seat, read it as the
seat the server's token names is shown it.

## The contracts

### Validate before write {#validate-before-write}

`book_deal`, `amend_deal` and `book_quote` write only if the edited copy says nothing new about the
deal, about a deal the book carried no message for, or about market data the book did not already
lack, because a deal the book cannot price loads and is then dropped by discovery. A refusal is a
normal return, `{written: false, refused: [...]}`, because the model's next move is to fix what it
names; a tool error means the call cannot proceed (the service down, a parent that takes no
children, a quote id with nothing filed). A tool error relays the service's refusal whole, its
`code` and then its sentence, never the method or the route - a failure the service has no
refusal for arrives as `error: ` and the exception's type and message - and a request the service
took and never answered is told that what it asked may still land. A read (`GET`) whose
connection drops before it is answered is sent once more on a fresh connection before the service
is called unreachable; a write never is, since the first may have landed - and `excel_integration`'s
client does the same. `DV_Service` keeps an idle connection open 75 seconds: while a pricing
thread holds the interpreter the event loop pauses, and a shorter keep-alive comes due inside the
pause and closes the connection ahead of a request waiting in it. The web reads `GET /schema`
until it answers, its "not answering" line
clearing with the read that does (`untilAnswered` in `web/src/spine.ts`, **Held by**
`web/scripts/spine_check.mjs`). `price_candidate` and `solve_deal` run the same check before they
queue. **Held by**
`test_a_rejected_booking_is_an_answer_that_wrote_nothing`,
`test_a_parent_that_takes_no_children_is_refused`,
`test_the_service_being_down_names_dv_service`,
`test_a_read_whose_connection_drops_is_sent_again_and_a_write_never`,
`test_a_failure_the_service_has_no_refusal_for_reaches_a_model_as_its_type_and_message`,
`test_a_refusal_reaches_a_model_whole_after_its_kind`,
`test_service.py::test_a_failure_no_verb_refuses_answers_its_type_and_message`,
`test_service.py::test_a_malformed_booking_is_refused_by_name_and_writes_nothing`,
`::test_a_deal_missing_a_term_is_refused_by_name_and_a_convention_is_not`,
`::test_a_candidate_naming_market_data_the_book_lacks_is_refused`,
`::test_a_solve_on_a_candidate_naming_market_data_the_book_lacks_is_refused`,
`::test_an_unknown_quote_id_is_refused_by_its_id_and_names_no_path`.

### A refusal names the thing and the remedy

A wrong argument refuses by name before anything prices, because the alternative is a solver's or
a tensor's exception naming neither the field nor the deal: a solve naming no deal or no field, a
solve on an undeclared field, a `bounds` that is not a pair or an unreachable target; a
calculation override the calculation does not declare, which would otherwise be ignored, or one
that is not what it declares; an amendment
naming a field its deal's type does not declare, refused before it merges and files nothing, while
a booking still carries one; a quote for
a netting set the book never opened; a credit Monte Carlo
with no model or no live deal; a node whose `Object` names no type, by walk position, a name the
deal module holds that is no deal's among them (`schema.deal_class`). **Held by**
`test_an_amendment_naming_a_field_its_type_does_not_declare_is_an_answer_naming_it`,
`test_spine_engine.py::test_an_amendment_naming_a_field_its_type_does_not_declare_is_refused_and_files_nothing`,
`test_service.py::test_a_solve_refuses_a_field_and_a_bounds_the_deal_cannot_carry`,
`::test_a_solve_naming_no_deal_or_no_field_is_refused_by_name_before_it_queues`,
`::test_a_calculation_override_is_judged_against_its_own_declarations`,
`::test_a_credit_monte_carlo_this_book_cannot_frame_refuses_before_it_draws`,
`::test_a_book_carrying_an_unnamed_deal_names_it_rather_than_dying`,
`::test_a_booking_naming_what_is_no_deal_type_is_refused_as_a_misspelt_type_is`,
`::test_a_quote_for_a_client_the_book_never_opened_refuses_at_the_ask`.

A call whose arguments do not read, one left out or stated as what it does not take, runs nothing
and is refused naming each, any name the tool does not take, and every argument the tool takes with
what it is, read off the tool's own input schema (`DeskServer.call_tool`), where the framework
answers its validator's dump. A name the tool does not take is named only there: a call that
otherwise reads runs without it. **Held by**
`test_a_call_whose_arguments_do_not_read_is_refused_naming_each_and_what_it_takes`.

### A recorded desk books through these tools

Under `DV_SPINE_HOME` a booking also needs a signed `quantity` (the position change in units of the
deal), an `execution_reference` and an enclosing `NettingCollateralSet` naming a counterparty, and
every write files under the seat in `actor`. They are optional in the schema because one schema
serves a desk with a record and one without; the service's refusal names a missing one. A delete
files nothing and asks `book` where the deal is held, so it takes `actor` too, and every write of
the market or the date asks `mark`. Under a capabilities document the queue admits only a named
seat, so every tool whose endpoint asks one takes `actor` as `run_calculation` does
(`price_candidate`, `xva_increment`, `solve_deal`, `book_risk_summary`,
`recalc_xva`, `calibrate_spot_model`, `setup_market`, `tick_market_from_bloomberg`,
`verify_securities`), and one naming none is refused in the service's words; a terminal's tools are
gated on the two refusals alone, never on an admitted trip.
`describe_instrument_type` marks the fields a position scales (`sized`), flips (`side`) and settles
cash on (`settles`). **Held by** `test_a_recorded_desk_books_and_accepts_through_the_binding`,
`test_a_tool_that_asks_the_queue_answers_the_seat_it_names_and_refuses_none`,
`test_service.py::test_the_market_is_the_marking_seats_on_a_recorded_desk`; **Not gated:** those
three marks.

### Deals are addressed by position or record identity {#positional-addressing}

`deal_path` (`"0/2/1"`) addresses a node by position because references are not unique in a book.
Another host's booking moves positions under a path, so `amend_deal` and `xva_increment` also
accept stable record identity (`execution_reference` or `(agreement, instrument)`) and refuse when
a positional `deal_path` no longer holds the `reference` read there. A trade on the record is never
deleted — close or cancel it with an offsetting fill. **Held by**
`test_spine_engine.py::test_a_recorded_trade_is_addressed_by_execution_reference_or_instrument`,
`test_service.py::test_a_tick_that_keeps_losing_to_bookings_lands_on_its_last_pass`.

### Answers are summaries and pointers

The model's context is a budget. A run comes back as its replay tuple, stats and one line per table
(`"250 rows x 4 columns"`); a booking answer counts the book's other troubles and points at
`validate_book`; `fetch_table` pages at most `MAX_PAGE_ROWS` (200) and refuses a table wider than
`MAX_TABLE_COLUMNS` (60) unfetched; `deal_values` reads the shape first and refuses a cube or more
than 500 rows; `solve_structure` answers the `spread` rows of a leg that a vega reaches, the quote
resource keeping every quoted pillar. **Held by** `test_a_run_comes_back_as_shapes_never_cells`,
`test_fetch_table_is_capped_and_a_cube_is_refused`, `test_deal_values_refuses_a_cube_without_fetching`,
`test_a_booking_answer_is_the_booking_not_the_book`,
`test_a_quote_answers_the_pillars_a_vega_reaches_and_its_resource_every_one`.

Risk is whole-book and counterparty-blind, one base valuation cached on the book's content; XVA is
a projection per netting set in `DV_HOME/xva.json`, each row with its `as_of`, moved only by
`recalc_xva` because a credit Monte Carlo is too slow to ride a tick. The docstrings say so, so a
model neither reads an old CVA as live nor runs a simulation to answer a delta. `xva_view` lists
each row with its peaks and, asked for one set by `reference`, answers that row with its exposure
profile; the list never says where the projection sits on the server. What one trade adds
to its client's XVA is `xva_increment`, never a difference against a row: the row's run draws on
another grid. Its runs are one market under other deal trees and calculations, each loaded whole
off the parse the book keeps of the file it names (`service.load`); a set reads its FVA, in the
row and the increment alike, off a run with the FVA alone on, at both periods 0 where it has a
margin period of risk, and every other number off a run with the CVA alone on
(`service.xva_runs`), a calculation stating no funding curve running the second not at all and
reading the FVA as 0.0. A set's stored result keeps the credit run's tables and the funding run's
`fva` alone (`service.xva_results`), so a gradient asked of the FVA is not kept. Asked
of a trade the book holds, by its `deal_path`, the run with the trade is the set as it prices and
nothing is spliced, so the answer is the one the trade gave as a candidate. What a credit run of
the book runs at is the book's calculation under, on a recording desk, the `calculation` policy
`declare_official_calculation` declares
([the official calculation](spine.md#official-calculation)); a named calculation's dials go over
it and are the seat's own. `xva_view`'s list carries `funding`, the two curves a recalc asked now
would fund its FVA at, and `limits`, each [credit limit](spine.md#credit-limits)
`declare_credit_limits` declares against the usage the rows add up to; `xva_increment` answers
what its trade does to each limit its set draws on. Neither tool adds a call for it. **Held by**
`test_the_official_calculation_reaches_a_model_as_the_record_declares_it`,
`test_the_credit_limits_reach_a_model_as_the_record_declares_them`,
`test_spine_engine.py::test_the_xva_view_names_the_curves_a_credit_run_would_fund_at_and_keeps_the_answer`,
`test_the_increment_tool_answers_the_services_own_increment`,
`test_the_xva_view_answers_one_set_s_row_with_its_profile_and_no_place_on_the_server`,
`test_the_increment_tool_asks_of_a_trade_the_book_holds_by_its_path`,
`test_service.py::test_a_held_trades_increment_is_the_one_it_answered_as_a_candidate`,
`::test_an_increment_of_a_held_trade_refuses_by_name`,
`::test_a_margined_set_s_row_reads_its_fva_off_the_set_at_both_periods_0`,
`::test_a_margined_set_s_increment_reads_its_fva_off_the_runs_at_both_periods_0`.

### Solves run in the service

`solve_deal` runs the root find server-side (brentq inside `bounds`, else a secant, exact in two
pricings for an affine field) and the service answers the deal ready to book under
`stats.Solved.deal`, so no pricing loop runs through the conversation and nothing is composed in the
binding. A money `target` is crossed at the book's spots and recorded as `Sales_Margin` by the rule
a quote's composed deal records it by (`structures.margined`). **Held by**
`test_a_margin_target_is_money_and_the_deal_records_what_was_charged`,
`test_service.py::test_a_solve_takes_its_target_as_money_in_a_currency_the_book_carries`,
`::test_a_solve_brackets_a_nonlinear_strike`.

### Structures are declared

A structure is a class in `derivus/structures.py` served by `describe_structure`, so what a collar
is never depends on which model is driving. The model fills its parameters with strikes in market
terms, and the runner crosses the axis and selects the [variation](structures.md#variations) or
refuses ([Structures](structures.md)). Every FX `Strike_Price` and `Barrier_Price` declaration names
its axis for a model booking an option directly. **Held by**
`test_the_structure_store_is_the_quoting_menu`,
`test_the_fx_strike_axis_is_published_on_the_field_a_model_fills_in`.

### Quoting is not booking

`solve_structure` prices the legs at mid, charges the [two-way](structures.md#two-sided) and margin,
files the pending trade under `DV_HOME/tmp/<quote_id>` with its sheet where `xlsxwriter` is
installed, and records nothing: a desk quotes many times and the record holds what the client
takes. It prices on the live spot where this terminal answers, else the book's, and says which.
`book_quote` is the acceptance, on the client's word: it books the mirror (the quote is client
paper, the book the bank's side) under the quote's netting set through `book_deal`'s seam and keeps
the pending file as the audit trail. Past a declared `Quote Policy.firm_seconds` it refuses. Under a
record a moved market is reported, never refused, as a moved book is inside that window, and a
tier wanting a second seat books the trade pending until `approve_ticket` names the quote.
**Held by** `test_the_quoting_day_runs_from_a_structure_name_to_a_booked_collar`,
`test_a_recorded_desk_books_and_accepts_through_the_binding`,
`test_structures.py::test_a_quote_is_an_act_not_a_lookup`,
`test_service.py::test_a_quote_is_firm_only_for_the_window_the_book_declares`.

A what-if of a quote prices the book with the quote's trade and the spot models it pinned, and a
pin is per deal TYPE: where it puts a type the book holds on another model than the book's,
`price_candidate` answers `notes` saying the run re-marks the book's trades of that type too, the
model each side prices on and how many, so the change in the book's total is not the candidate's
alone (`service.pin_notes`, the two `Valuation Configuration` entries read as they stand). **Held
by** `test_service.py::test_a_what_if_of_a_quote_pinning_a_model_the_book_does_not_says_it_re_marks_the_book`.

### A waiting tool speaks while it waits {#progress}

A desktop host cuts a call that stays quiet for about a minute and resets that clock on every
progress notification, and several runs take minutes. So each tool that sits on a run
(`price_candidate`, `xva_increment`, `run_calculation`, `solve_deal`,
`solve_structure`, `recalc_xva`, `calibrate_spot_model`, `tick_market_from_bloomberg`,
`verify_securities`, `setup_market`, `mark_book`) is `async`, threads its blocking calls, and
waits in `_await_result`, which reports the seconds waited, the `wait_seconds` and the run's own
`progress` note on every poll: a quarter second apart for two seconds, then a second. `ctx` never
appears in a schema, since a host would try to fill it. A settled run answers as
`poll_result(result_id, stat)` reads it: a tool whose answer is its job's own outcome names that
outcome's `stat` (`Increment`, `Solved`, `Quote`, `Setup`, `Bloomberg`, `Securities`,
`SpotModel`) and answers it with `result_id` and `status` beside it, every other the run's
summary. Past `wait_seconds` the answer is `{result_id, status, hint}`, the hint naming that
`poll_result` call, and the run carries on. **Held by**
`test_every_waiting_tool_is_async_and_takes_the_context` (its list omits `run_calculation`),
`test_no_tool_advertises_the_context_the_sdk_injects`,
`test_a_waiting_tool_notifies_the_host_the_whole_time_it_waits`,
`test_a_margin_target_is_money_and_the_deal_records_what_was_charged`,
`test_a_bloomberg_tick_returns_the_finished_payload`,
`test_a_market_is_set_up_from_what_a_trade_needs`,
`test_pnl.py::test_the_marking_tool_waits_for_the_marks_a_pnl_then_reads`.

### First use provisions the desk

On a fresh workstation `tick_market_from_bloomberg` is the setup: it creates `DV_HOME`, copies the
packaged seed in and verifies every candidate against this terminal before fetching, since a retired
series keeps quoting a plausible price and only its update date says so. Its answer is the
provisioning's own, not a run summary. **Held by**
`test_a_bloomberg_tick_returns_the_finished_payload`,
`test_service.py::test_the_bloomberg_verb_provisions_fetches_and_ticks_the_book`,
`::test_a_stale_quote_refuses_the_tick_by_name`,
`test_bloomberg_discover.py::test_first_use_provisions_once_and_the_second_run_probes_nothing`.

### A ticking service refreshes itself

`DV_Service --tick SECONDS` (`TICK_SECONDS`, 30, with no value) runs a `Metronome` submitting the
job `POST /book/bloomberg` submits, so a beat serialises with pricings and lands atomically. It
never stacks (a beat whose predecessor is in flight is skipped), never provisions (verifying a
workstation is a person's decision), and never dies: a failed beat is one warning and an untouched
book, and `TICK_FAILURES` (3) in a row stretch the interval `TICK_STRETCH` (5) times. `--tick` is a
usage error without `blpapi` or beside `--no-book`. **Held by**
`test_service.py::test_the_metronome_skips_the_beat_its_last_tick_is_still_in_flight`,
`::test_a_routine_tick_refuses_an_unprovisioned_home_and_leaves_the_book_alone`.

### A market is set up from what a trade needs

`book_dependencies` walks a candidate spliced as the what-if splices one, so the answer is that
trade's want-list, and names the seed entry that would supply each missing factor; `setup_market`
builds it in one call. It discovers only names the map has never heard of, checks every print for
freshness before fetching, and installs surface, spots and curves in one write the bootstrap
judges. A new currency lands as a pair or not at all, because its curve values its benchmarks in
the book's base through its `FxRate`; what can complete still lands, and `not_supplied` says why
the rest did not. A candidate `book_deal` would refuse is refused in its words, so a misspelt type
never reads "nothing is missing". **Held by** `test_a_market_is_set_up_from_what_a_trade_needs`,
`test_service.py::test_a_surface_is_held_with_the_leg_it_cannot_stand_on`,
`::test_what_the_write_can_complete_still_lands`, `::test_a_late_print_refuses_the_whole_set_up`.

### A curve is set up from its instruments

`configure_curve` takes the rows a desk quotes (tenor, security, number), and the tenor says what
each instrument is (`1Mx4M` a FRA, `6M1M` a forward-starting swap), so a model never authors the
instruments. The block is re-authored whole in one write, which is why this is not
`update_market_quotes`: a benchmark set is structure, and structure is never a tick. A terminal
print later than the book's date rolls both dates onto it, here and on the tick, and re-authors
every other curve there, so no two curves stand on different days; `set_base_date` moves the date
anywhere. **Held by** `test_a_curve_is_described_set_up_and_read_back`,
`test_the_date_is_set_by_name_and_the_curve_follows_it`,
`test_service.py::test_a_curve_set_up_off_a_later_print_rolls_the_book_and_every_other_curve`.

### Market data moves on the engine's terms

`update_market_quotes` may move only each row's `schema.MARKET_QUOTE_VALUES`, a changed pillar or
convention refusing as a re-authoring, and any bootstrap error refuses the whole write, so the book
never carries a market its bootstrap complained about. `patch_market_values` rides the
`bind='value'` seam, which refuses a structural key, a mistyped value, a number patched null or
a name the market does not hold, each in one sentence of the engine's, a curve's or a surface's
patch being its value column, one number per row its coordinates hold (`schema.value_message`),
and refuses a
`Market Prices` block naming `update_market_quotes`, because a patched quote would leave the written
factors stale against it. **Held by** `test_service.py::test_a_quote_update_may_move_only_the_numbers`,
`::test_a_market_values_patch_reaches_the_file_and_a_structural_one_is_refused`,
`::test_a_curve_patched_in_any_shape_but_its_rate_column_is_refused_saying_what_it_takes`,
`::test_a_bootstrap_that_complains_writes_nothing`. `retire_market_overrides` posts the retire the
web's market screens post, each path from the section down, so the file's entry stands again under
the service's rule ([Market Prices](market_prices.md)), and a path the block does not state is the
service's 422. **Held by** `test_a_model_retires_an_override_and_the_files_entry_stands_again`.

## Open and non-goals

Progress over SSE, and a screen for the dependency walk and the set-up, are on the
[roadmap](roadmap.md#designed-not-built). The binding serves stdio only, which is what a desktop
host launches.
