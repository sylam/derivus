# derivus web UI

A client over the derivus HTTP service: the portfolio tree, the **blotter** (the same tree read
as a desk list — one row per deal, containers holding their legs, sorted by days-to-roll against
the book's `Base_Date`, with a roll-off window filter), the blotter's two data views — **risk**
and **XVA** — the **market prices** (the quote ladders, edited and ticked), the **curves** (the
benchmark rows one is set up from), the **bootstrapper** (the dials each price family is fitted
with), the market data (curves plotted, a vol surface read four ways), the calculation, and a
run's results.
**View + run + scalar edit**: over the live book,
declared scalar fields (amounts, dates, rates, dropdowns) edit in place — saved through the
service's validate-before-write `amend` verb, refusals rendered verbatim, the etag poll doing the
repaint, so there is no client-side edit state at all. A quote ladder's VALUE columns edit the same
way — the schema publishes which columns those are (`MarketPrices.values`) and the tick verb posts
the whole block, so structure stays where the engine refuses it. Everything else stays read-only;
booking new deals goes through the `/book` verbs (the MCP tools, or Excel).

**A job file opened is served as the book.** "open a job file" posts the document to
`POST /book/open`, which files a copy and serves it in the book's place, so every screen, edit and
run works on it exactly as on the desk's own; the chip names the file, and "back to book" serves
the desk's own again, a refusal shown verbatim with the opened document standing. "download
job" beside it saves the served document as the file it is (`GET /book/document`), every edit
made on these screens in it. Where the service
will not serve it (a desk that keeps a record refuses), the file opens as a view in this browser
that nothing amends, the service's sentence above it, until the desk steps back to the book. The
poll tells the two moves apart: an etag moved under the same path is the book edited, the place
kept; a moved path is another document, opened by any client, and loads as one. The poll is over
the desk's own book. A document opened from a file is read once, and again after each write this
screen makes, so a write to that copy by another client shows with the next of them.

**Where a named file lives is this workstation's fact, never the job's.** A job names its market
data file and its calendar by path, as the system that wrote it saw them; the service reads each
through two maps it keeps on this box (`GET`/`POST /paths`) — a folder as written to a folder here,
a file name to a file name — and writes neither into the job. Settings opens on that card,
whatever the market answered: the files the served book names, where this box reads each and its
digest or the operating system's refusal, then the two maps, every entry and every named key still
unmapped one row, edited in place and posted with both maps whole, an emptied entry removed and
the book re-read so every screen follows the new reading. A file that does not read fails the job
whole — the market, the description and the record's status answer an error — so the job bar names
it and points at the card. The rows and the edit are `src/files.ts`, checked by
`scripts/files_check.mjs`.

**The market screens navigate by a tree.** Market Prices, Curves, Bootstrapper, Securities and
Market Data file their blocks in a sidebar by what they are — a quote block under its family, a
curve under its currency, an entry under its section, a vocabulary entry or a map block under its
risk factor, a price factor under its type — and show the one picked, a quote block its points
with its settings folded beneath. A folder of more than twelve stands closed until opened, a tree
of more than twelve carries a filter, and what a desk opened is remembered on that browser. The
grouping, the filter and which folders stand open are `src/tree.ts`, checked by
`scripts/tree_check.mjs`; `src/components/Navigator.tsx` is the one screen shape.

**The market shown is the one the book prices on.** Every market screen, Settings and the blotter's
base date read `GET /book/market` — the file the book names with its explicit block merged over it
— and `src/components/Whose.tsx` marks each entry `block` where the document's own block states it
and `file` where the file does; an edit lands on the block, and a `block` entry over a file
retires, deleted there so the file's stands again and the market re-bootstrapped. The market is
named by a stamp and asked for with the one held: an answer naming the same stamp carries no
market and the one on screen stands, so a large market data file crosses the wire only when it
moved.

A `Surface`-shaped price factor renders as four views over one pure module (`src/vols.ts`): the
**smiles**, one line per expiry over the x coordinate; the **term structure** at one x; the
**surface**, a rotatable 3-D mesh whose `echarts-gl` code is a lazy chunk the base bundle does not
carry; and the **heatmap**, on numeric axes. The axis names are the factor's own declaration — the
tuple its descriptor opens with — so nothing here knows what a moneyness is. A one-dimensional
curve renders as its line with the points it states in a table beside it (`curvePoints`), each
tenor as a desk says it, so a curve stated as values has numbers to check. **Held by**
`scripts/vols_check.mjs`.

**Curves** is a quote ladder one level up: the instruments a curve is solved from, and the card is
the editor of it. One card per curve block the service reads back as the definition it is — the
rows under `tenor / security / quote / use`, the conventions they were authored under as a
descriptor panel off the family's own declarations plus the curve's own interpolation, which is a
rule in a section rather than a column of the block and so comes off what the answer names, and
that factor beside them where the market data store holds it. **There is no set-up button**: every
COMMIT — a field's blur or Enter, a row added or removed, a use toggled — folds into the card and
posts the whole curve through `/book/curve` once the burst has gone quiet, so a desk typing through
a ladder pays for one solve; the verb authors the block, solves it and bootstraps the market in one
atomic write, answering with the knots and the price factors the run rewrote, or refusing in its
own words with the file untouched and the edited values standing until the next commit. The etag
poll repaints the block the service wrote. `Near_Interpolation` and `Near_Tenor` show as one pair —
the near scheme is the whole curve's, and not the desk's to state, until a tenor stops it — which
is the pairing the emitter refuses half of, applied before the post rather than seen as a refusal.
The last card is a NEW curve: a seeded entry pre-fills its rows and conventions, and the commit
that gives it a name, a currency and a row naming a tenor is the one that creates it. The commits,
the debounce's decision, the near pair and the request are `src/curves.ts`, checked by
`scripts/curves_check.mjs`.

**Securities** is the vocabulary those rows are quoted off, one read (`GET /book/securities`) in
three panes. *The vocabulary* is what this desk CLAIMS it could quote — the packaged questionnaire
with the desk's own file over it — one card per key each block files an entry by, every field
edited in the shape it already stands in and merged by one button, a refusal rendered verbatim with
the form standing. *The evidence* is what a terminal ANSWERED: each verified entry under the path a
drift is named by, the ledger of what was rejected and why, and a verify button per block and one
for the whole map, the queued job's progress off the results poll and its verdicts rendered where
it lands; a workstation with no terminal refuses at submission, and that sentence is a notice
rather than an error, since the vocabulary reads perfectly well without one. *Every knot* is the
IPV read: one row per quote row the book carries — tenor, security, quote and the print's own
timestamp — with the name a terminal gave that security and when it was verified, the verdict that
rejected it, or `unmapped`, coloured by the service's word and never by a rule of the client's. The
entry edits, the two requests and the join are `src/securities.ts`, checked by
`scripts/securities_check.mjs`.

**The two data views are reads.** *Risk* is `GET /book/risk`: the
book's consolidated mark and its whole-book gradient, counterparty-blind — a headline strip, the
risk read in QUOTES by default (per unit of each benchmark and smile quote the book's factors are
built from, with a factor nothing quotes, a spot, on its own row) or in factors a click away,
sortable by size of exposure or read in curve order, and the per-deal marks, one row per
top-level trade, whose total is the headline. The verb computes on a cache miss and
answers from the cache after, so this view rides the etag the book poll already moves and says
plainly when the book has moved out from under the numbers on screen. *XVA* is `GET /book/xva`:
one row per netting set, its last close-of-business credit run over what the book says the set is
now — a CVA, its age, its status (done / failed with the engine's wording / never run / a recalc in
flight), and the replay tuple in an expander — read again when the clock moves or a run lands, the
status carrying each set's last run (`xvaClock`). Recalcs are asked through the MCP verbs
(`recalc_xva`), or on this screen for every set at once by a seat that may run one, and only on a
second press: a credit Monte Carlo is minutes of device time, and one click would start one by
accident. A seat that may not reads the service's sentence naming who may in the control's place.

*Calculation* is the book's own calculation, read-only, beside the desk's NAMED calculations
(`/calculations`, kept in `DV_HOME`): filed by type, each its dials over the book's own, a dial it
does not state shown at the book's and marked `book` because that is what it runs at, with every
edit saved whole — a container's scalars through the container — a Run over the whole book or one
top-level node, and the run's results under the page that asked for it. A table shows its first
200 rows and 50 columns and says so, and "download CSV" beside its name is the whole of it at
full precision, the file the service answers (`?format=csv`).

The arithmetic behind both — ages, sorts, totals, staleness, the quote reading — is `src/desk.ts`,
pure and free of React, the way `src/blotter.ts` is for the blotter; the quote reading and the
dials a named calculation takes from the book are checked by `scripts/desk_check.mjs`.

**A table a desk takes to a spreadsheet saves as CSV through one writer** (`csvText` and `saveCsv`
in `src/blotter.ts`): the blotter, the marks, the gradient as it is being read - by factor or by
quote - and the credit table, one row per netting set, its trades waiting on a second seat and
those rejected and still standing each a column as its XVA row counts them. The rows are the ones
shown under the screen's own heads, every number the one behind its cell with no grouping and no
rounding, and a currency in a column of its own. Checked per export by `scripts/blotter_check.mjs`,
`scripts/desk_check.mjs` and `scripts/client_check.mjs`.

The UI is optional to the core library. Nothing here enters the `derivus` package: it is a client
of the same endpoints every other client uses, built separately and handed to the service as a
directory of static files.

```
npm ci
npm run build                                        # -> dist/
DV_Service --ui web/dist --book path/to/job.json     # serve API + UI + a live book
# open http://127.0.0.1:8000/ui/
```

Development: `DV_Service --book path/to/job.json` in one terminal, `npm run dev` in another —
vite proxies every API path to `127.0.0.1:8000`.

Design notes: the app renders **from the schema** (`GET /schema`) — panels, dropdown values and
table columns are the engine's own declarations, so a new deal type or calculation appears here by
being declared on its class. Views are entries in a workspace registry (`src/registry.ts`); a
future SACCR / backtest / market-archive screen is a new entry, not a refactor. Results render by
SHAPE (date-indexed frame → chart, frame → table, scalar → stat), never by result name. A screen
speaks to a reader at a desk, so no string or markup text names a command-line flag, an
environment variable, a route or an install: `scripts/words_check.mjs` reads them off the parsed
source, comments apart.

A declared table, such as a netting set's collateral, heads each column with its name in words, its
declared sentence behind it (`headsOf` in `src/components/FieldView.tsx`), and a key nothing
declares that holds nothing is not drawn, as a routing that routes nothing is not. **Held by**
`scripts/tokens_check.mjs`.
