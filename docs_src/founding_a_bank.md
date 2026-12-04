# Founding a bank on the spine

This page founds a small bank on a book of record, from an empty folder to two marked days, a P&L
and the record's own check of itself, with `DV_Spine` and `DV_Service` alone. Every document below
is shown whole and is accepted as shown; every command is typed from the folder that holds them.
The install is the `desk` and `enterprise` extras ([Deployment](deployment.md#components)).

The bank is HARBOUR: one book, `HARBOUR`, with one desk under it, `HARBOUR/FX`, dealing EUR/USD
forwards with one client, Kestrel Shipping Ltd. Its seats are names the bank chooses:

| seat | who | does |
| --- | --- | --- |
| `admin` | the operator | mints the record, declares the policies, signs checkpoints |
| `hub` | the service itself (`DV_SPINE_ACTOR`) | runs the jobs no request signs, such as the diary read |
| `fx-trader` | the FX desk | books trades |
| `fx-approver` | the FX desk's head | signs the tickets a tier sends to a second seat |
| `control` | product control | the market, the closes, the marks, the clients' credit curves |
| `legal` | legal | declares clients and agreements |
| `back-office` | operations | confirms trades, settles payments, moves collateral |
| `auditor` | internal audit | reads the record's sealed contents on its own copy |

## The folders

```
harbour/
  desk/       the desk's files (DV_HOME): the book file and its market data file
  record/     the record (DV_SPINE_HOME), minted by DV_Spine init
  policies/   the documents declared on the record
```

Every `DV_Spine` and `DV_Service` process below runs with the same three variables:

```
export DV_HOME=$PWD/desk DV_SPINE_HOME=$PWD/record DV_SPINE_ACTOR=hub
```

`DV_SPINE_ACTOR` is the seat the service files its own work under. Under a capabilities document
it needs `validate` over the book ([Deployment](deployment.md#security)), which step 3 grants it.

## 1. The book file, before anything else

The book file is a job document ([JSON](json/index.md)) and its name is the bank's: the book is
named by `Calc.Deals.Reference`, and that name is the top node of every grant, every tier's scope
and every booking. A service that finds no book file in `DV_HOME` serves a blank book named
`skeleton`, and grants written for `HARBOUR` then reach nothing it holds. So the desk's market data
file and the book file naming it are written first.

`desk/market.json`, the market the book prices on:

```json
{
  "MarketData": {
    "System Parameters": {"Base_Currency": "USD", "Base_Date": {".Timestamp": "2026-11-16"}},
    "Price Factors": {
      "FxRate.USD": {"Interest_Rate": "USD-OIS", "Spot": 1.0},
      "FxRate.EUR": {"Interest_Rate": "EUR-OIS", "Spot": 1.0525},
      "InterestRate.USD-OIS": {
        "Currency": "USD", "Day_Count": "ACT_365", "Sub_Type": null,
        "Curve": {".Curve": {"meta": [], "data": [[0.0, 0.043], [10.0, 0.041]]}}},
      "InterestRate.EUR-OIS": {
        "Currency": "EUR", "Day_Count": "ACT_365", "Sub_Type": null,
        "Curve": {".Curve": {"meta": [], "data": [[0.0, 0.021], [10.0, 0.024]]}}}
    }
  }
}
```

`desk/book.json`, the book, holding no trade yet and naming the market file by the path this box
keeps it at:

```json
{
  "Calc": {
    "Calculation": {
      "Object": "BaseValuation", "Base_Date": {".Timestamp": "2026-11-16"}, "Currency": "USD"},
    "Deals": {"Reference": "HARBOUR", "Deals": {"Children": []}},
    "MergeMarketData": {"MarketDataFile": "/srv/harbour/desk/market.json",
                        "ExplicitMarketData": {}}
  }
}
```

## 2. Mint the record

```
DV_Spine init --actor admin
```

`init` writes the record's keys and its first facts and signs them: the seat it names keeps the
break-glass handle. It answers the head it wrote, and that no seat is held to a policy yet:

```json
{"actor": "admin", "events": 4, "head_lsn": 4, "home": "...", "head_hash": "...",
 "checkpoint_verifying_key": "...",
 "capabilities": "no capabilities policy is in force, so no seat is held to one: ..."}
```

Until a capabilities document is declared every act is admitted, and a seat's view says so in the
same words, every verb held at `*`; from the moment one is, every act asks it, and the seat `init`
named holds what the document grants it.

## 3. Who may do what

`policies/capabilities.json`:

```json
{
  "grants": [
    {"subject": "admin", "verb": "admin", "book": "*"},
    {"subject": "hub", "verb": "validate", "book": "HARBOUR"},
    {"subject": "fx-trader", "verb": "book", "book": "HARBOUR/FX"},
    {"subject": "fx-trader", "verb": "validate", "book": "HARBOUR/FX"},
    {"subject": "fx-approver", "verb": "approve", "book": "HARBOUR/FX"},
    {"subject": "fx-approver", "verb": "validate", "book": "HARBOUR/FX"},
    {"subject": "control", "verb": "mark", "book": "*"},
    {"subject": "control", "verb": "validate", "book": "HARBOUR"},
    {"subject": "legal", "verb": "document", "book": "*"},
    {"subject": "back-office", "verb": "settle", "book": "HARBOUR"},
    {"subject": "back-office", "verb": "confirm", "book": "HARBOUR"},
    {"subject": "back-office", "verb": "collateral", "book": "HARBOUR"}
  ],
  "read": [
    {"subject": "auditor", "class": "firm"}
  ]
}
```

```
DV_Spine grant --file policies/capabilities.json --actor admin
```

- A `grants` row is exactly `{subject, verb, book}`: the seat, one of the nine verbs, and the node
  it holds it at. A node reaches every path under it - `HARBOUR` covers `HARBOUR/FX` - and `*` is
  the firm, which reaches every node.
- The firm's own acts are judged at the firm, so their verbs are granted over `*`: declaring
  clients, agreements and credit limits (`document`), the market, the closes, the prints and the
  files (`mark`), and the other policies and the checkpoints (`admin`).
- A `read` row is exactly `{subject, class}`, and the class is `firm`, the record's one class. It
  names a seat that opens the record's sealed contents itself, on a copy of its own.
- The document is the whole of the grants: each declaration replaces the last, so the operator's
  own `admin` row is in it.
- A third section, `verbs`, moves an act to another verb; left out, each act asks the verb this
  table gives.

| verb | lets a seat |
| --- | --- |
| `validate` | run what the queue admits: a what-if, the risk, a P&L to now |
| `book` | book, amend and close out trades, and accept quotes |
| `approve` | sign or reject a ticket |
| `mark` | declare a market or a close, write the market, run the marks, print a fixing, declare a file |
| `document` | declare a client, an agreement and the credit limits |
| `settle` | file a payment, a premium or a fee as settled |
| `confirm` | file a trade as confirmed |
| `collateral` | file collateral or margin moved under an agreement |
| `admin` | declare every other policy and the nodes, sign checkpoints, enrol seats |

`grant` answers, beside the declaration, the `read` seats it found unenrolled:

```json
{"entitled": ["auditor"], "unenrolled": ["auditor"], "rewrap_owed": [], "wrapped": [], ...}
```

**Enrolment.** A seat working through the service - the web client, a model host over `DV_MCP`, a
script calling the HTTP verbs - needs its grants and nothing else: none of the seats above but the
auditor is ever enrolled. A seat in a `read` row is enrolled, and the record's key is wrapped to it:

```
DV_Spine enroll --subject auditor --actor admin
DV_Spine rewrap --actor admin
```

`enroll` mints the seat's key pair and keeps the private half in `record/keys/seats/` (with
`--public-key` the seat keeps its own); `rewrap` answers the seats it wrapped the key to.

**The tree.** A node a trade books into is declared at its parent:

```
DV_Spine portfolio HARBOUR/FX --actor admin
```

## 4. Tiers, and the market each process reads

The tiers policy routes every booking and restrike, and it designates the market the closes, the
marks, the P&L and the settlement file read. `policies/tiers.json`:

```json
{
  "tiers": [
    {"name": "desk", "scope": "HARBOUR/FX", "market": "official",
     "max_notional": {"amount": 5000000, "currency": "USD"}, "max_tenor_years": 2},
    {"name": "second-signature", "four_eyes": true, "scope": "HARBOUR"}
  ],
  "designations": {"pnl": "official", "settlement_export": "official"}
}
```

```
DV_Spine declare tiers policies/tiers.json --actor admin
```

A ticket falls in the first tier whose every stated check passes, and a check a tier leaves out is
not made, so a list ends at a tier stating none but its scope, as `second-signature` does.

| field | what it is |
| --- | --- |
| `name` | the tier's name, unique in the list; a booking answers the tier it fell in |
| `four_eyes` | `true`: the trade books pending until a seat other than its booker approves it. Left out, `false`: the record signs it as it books |
| `scope` | the node the tier covers: a ticket booking at that node or under it |
| `max_notional` | `{"amount", "currency"}`: the trade's size as booked, in that currency, at most the amount - an accepted quote's no less than the notional it was quoted on. A trade with no size in that currency fails the tier, and a booking answers the size the last cap read under `size` |
| `max_tenor_years` | the years from the book's date to the trade's last date, at most this |
| `market` | the trade's market must be the one standing under this name |

| designation | the market that |
| --- | --- |
| `pnl` | a close is declared on, the marks value on and the P&L reads |
| `settlement_export` | the settlement file is struck on |

A record designating no market refuses the marks and the settlement file by name:

```
this record designates no market for 'pnl', so there is no market to price it on: a seat holding
admin designates one on the tiers policy ({"designations": {"pnl": "official"}})
```

## 5. Fixings and tolerance

`policies/fixings.json` names, per index a deal fixes on, the sources its prints come from, in the
order they are believed - the first source named that holds a print is the fixing in force:

```json
{"sources": {"FxRate.EUR": ["ECB", "BFIX"]}}
```

```
DV_Spine declare fixings policies/fixings.json --actor admin
```

`policies/tolerance.json` states, per class of result, how far two figures may differ and still be
one answer: an absolute amount, here a cent of the book's currency for its P&L. The record admits no
tolerance of its own. The oracle (step 9) holds the P&L's days to the window over them and its
portfolios to the book within the `pnl` epsilon, and with none declared, to the last bit - which a
P&L summed in two orders need not meet.

```json
{"tolerances": {"pnl": 0.01}}
```

```
DV_Spine declare tolerance policies/tolerance.json --actor admin
```

`DV_Spine policy` prints every policy in force, with the document, its blob and where it was
declared, and nulls for one never declared.

## 6. The market data file, by its content

```
DV_Spine file --name harbour-market --kind market --path desk/market.json --actor control
```

The record keeps the file's bytes under their sha256; the book still names the file by its path.
The oracle (step 9) holds that every file a recorded run read was declared.

## 7. Start the service

```
DV_Service
```

It serves `desk/book.json` on `127.0.0.1:8000` (`--port` for another). The steps below are the
requests it takes, each naming the seat that acts in `actor`.

## 8. The first days

**The client.** Legal declares the client and the agreement it trades under. The agreement's terms
are the netting set every trade under it is priced in:

```
POST /book/entities {"entity": "KESTREL", "name": "Kestrel Shipping Ltd", "actor": "legal"}
POST /book/agreements {"agreement": "KESTREL-ISDA", "entity": "KESTREL", "kind": "ISDA 2002",
  "terms": {"Object": "NettingCollateralSet", "Netted": "True", "Collateralized": "False"},
  "actor": "legal"}
```

A trade under a netting set needs its client's credit curve in the market: without it the first
booking is refused with `no market data for SurvivalProb.KESTREL`. Product control writes it from
the client's spread, in basis points:

```
POST /book/survival {"counterparty": "KESTREL", "spread": 150, "currency": "USD",
  "discount_rate": "USD-OIS", "actor": "control"}
```

**The official market.** The `desk` tier reads the market standing under `official`, so product
control declares it over the book's market before the first trade:

```
POST /book/markets {"name": "official", "actor": "control"}
```

**Trades.** The trader books each forward under the agreement, at the desk's node, one unit of the
deal as written, with an execution reference of the desk's own:

```
POST /book/deals {"action": "add", "agreement": "KESTREL-ISDA", "portfolio": "HARBOUR/FX",
  "quantity": 1, "execution_reference": "FWD-003", "actor": "fx-trader",
  "deal": {"Object": "FXForwardDeal", "Reference": "FWD-003",
           "Buy_Currency": "EUR", "Buy_Amount": 6000000,
           "Sell_Currency": "USD", "Sell_Amount": 6343200.0,
           "Settlement_Date": {".Timestamp": "2027-03-18"},
           "Buy_Discount_Rate": "EUR-OIS", "Sell_Discount_Rate": "USD-OIS"}}
```

FWD-001 (EUR 2,000,000) and FWD-002 (EUR 3,500,000) fell in `desk` and were signed as they booked.
FWD-003 is over the cap, so it fell past `desk` to `second-signature` and waits:

```json
{"written": true, "deal_path": "0/2",
 "tier": {"name": "second-signature", "four_eyes": true, "approval_lsn": null,
          "fell_past": ["the 'desk' tier caps max_notional at 5,000,000 USD and this ticket is 6,343,200 USD of it, its largest amount crossed at the book's spots and times its quantity (an FX trade's either side, a strip's times its fixings still to come, a quote's never below the notional it was struck on) - split the clip, or a seat holding admin raises the cap"],
          "size": {"USD": 6343200.0}},
 "waits_on": "no verdict is filed against this ticket, and the 'second-signature' tier wants a seat other than the booker to sign it"}
```

**Approval and confirmation.** Each seat reads its own worklist - every row it is shown, each
saying in `may` whether it waits on this seat and, where not, which grant clears it - and clears
the rows that wait on it by the `key` each row carries:

```
GET /book/worklist?actor=fx-approver
POST /book/approve {"ticket": "<the pending row's key>", "actor": "fx-approver"}
GET /book/worklist?actor=back-office
POST /book/transition {"subject": "<an unconfirmed row's key>", "status": "confirmed",
  "actor": "back-office"}
```

**The close and the marks.** A close is legal on a day when nothing due by it waits - a payment or
a premium nobody settled, a fixing nobody printed, a choice nobody made. Product control asks,
declares the close on the designated market, and marks the book on it:

```
GET /book/close/check?date=2026-11-16
POST /book/close {"actor": "control"}
POST /book/marks {"actor": "control"}
```

```json
{"legal": true, "date": "2026-11-16", "due": 0, "outstanding": []}
{"market": "official", "date": "2026-11-16", "recorded": {"lsn": 25}, "supersedes_lsn": null, ...}
{"market": "official", "close_lsn": 25, "instruments": 3, "result_id": "4e38...", "status": "queued"}
```

The marks are a run; `GET /results/<result_id>` answers `done` when they stand.

**The next day.** Product control moves the book to the day, writes the day's market, and closes
and marks it as before:

```
POST /book/date {"base_date": "2026-11-17", "actor": "control"}
POST /book/market {"patch": {"FxRate.EUR": {"Spot": 1.0548}}, "actor": "control"}
GET /book/close/check?date=2026-11-17
POST /book/close {"actor": "control"}
POST /book/marks {"actor": "control"}
```

HARBOUR did the same for 2026-11-18 at a spot of 1.0519. `GET /book/marks` then names the three
days marked.

**The settlement file** instructs what is due by a day that nobody settled; these forwards settle
next year, so it is empty:

```
POST /book/settlements {"due_before": "2026-11-18", "actor": "back-office"}
```

```json
{"count": 0, "due_before": "2026-11-18", "rows": [], "totals": {},
 "market": {"name": "official", "lsn": 29, "values_hash": "..."}}
```

**The P&L** between two marked days:

```
GET /book/pnl?start=2026-11-16&end=2026-11-18&actor=control
```

```json
{"total": {"value_start": 35509.85314748855, "value_end": 27248.686661195476,
           "premiums": 0.0, "payments": 0.0, "fees": 0.0, "pnl": -8261.166486293077, ...}, ...}
```

## 9. The record's check of itself

At the end of the day the operator signs the head and verifies the record:

```
DV_Spine checkpoint
DV_Spine verify
```

```json
{"mode": "entitled", "events": 31, "head_lsn": 31, "checkpoints_verified": 2, "head_hash": "..."}
```

`DV_Spine oracle` answers the record's invariants, each `held` true, false, or null where it was
not given what to ask; it exits 1 where one fails. The P&L is a computation of the book and not
part of the record, so the operator hands it in: `pnl.json` is
`{"window": ..., "days": [...], "portfolios": [...]}`, each the answer `GET /book/pnl` gave - the
window over the days, each day inside it in order, and the window read for each node partitioning
the book (here `&portfolio=HARBOUR/FX`).

```
DV_Spine oracle --pnl pnl.json
```

```json
"the_pnl_is_additive": {
  "held": true,
  "evidence": ["2 day(s) and 1 portfolio(s) held to 2026-11-16 to 2026-11-18 under a tolerance of 0.01; the ends, quantities and premiums held to the record, the marks, payments and spots the engine's"]
}
```

On HARBOUR's record ten invariants held and five were not assessed: those that compare a second
copy (`--against`), the script of what a day asked (`--script`) and the diary (`--diary`).

## The order of a first day

1. Write the market data file and the book file naming the book.
2. `DV_Spine init`.
3. `DV_Spine grant`, `portfolio`, `declare tiers`, `declare fixings`, `declare tolerance`, `file`;
   `enroll` and `rewrap` for a `read` seat.
4. Start `DV_Service`.
5. Legal: the client and its agreement. Product control: the client's credit curve and the
   `official` market.
6. Trades; approvals; confirmations.
7. The close check, the close, the marks; each day after, the date and the market first.
8. The settlement file, the P&L.
9. `DV_Spine checkpoint`, `verify`, `oracle`.
