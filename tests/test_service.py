"""One vocabulary, two bindings - and the gates are what says the second one owns no logic.

`derivus.service` is `Context` over HTTP, so the decisive gate is PARITY: the same job over HTTP
produces the same numbers as `load_json` + `run_job` in process. `/schema`, `/schema/job`,
`/validate` and `/describe` are that claim for the read verbs.

The dispatcher makes four promises. Ordering: one pricing worker, so a base valuation jumps a
simulation among the jobs still WAITING and a running job is never preempted. Identity: a
`result_id` is the hash of the replay tuple, so the same job twice is one execution - and it holds
while the first is still running. Survival: an engine failure is a result like any other. And
`plan_id`: how a job ARRIVED cannot change what it reports.

The Bloomberg verbs are gated at their seams (`discover.provision`, `security_map.stale`,
`fetch_fx_vol` monkeypatched; the job's lazy imports are what lets a patch reach it), and the
session itself is a canned terminal, a fake blpapi entered where the package imports it whose
answers are declared as data, so no SDK, socket or map file is needed. `--tick`'s metronome rides
the same seam.

`/book/model` is gated on the emitter, the round trip and the refusal; `/book/structure` +
`/book/quote` on the two halves being one trade - the collar nets to zero and the BOOK marks the
deal it wrote at zero. `DV_HOME` is the declared surface for where those files land.

Ordering and dedupe are deterministic without a clock: a first job blocks inside `run_job` and
announces it through an `Event`, so the others are provably queued before it is released.
`Queue.join` is the barrier everywhere else.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ast
import asyncio
import datetime
import hashlib
import io
import json
import logging
import re
import reprlib
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import derivus
from derivus import service, spine, structures, utils
from derivus.config import CustomJsonEncoder, as_json
from derivus.schema import deal_at, partition_market_price
from test_bloomberg_session import canned_terminal
from test_declared_defaults import printed

BASE = pd.Timestamp('2024-06-28')
RATE = 0.02
SPOT = 18.5
AMOUNT = 1_000_000.0
EQ_SPOT = 100.0
VOL = 0.25
JSON = {'content-type': 'application/json'}

CLIENT = TestClient(service.app)

#: A two-year ZAR cashflow reported in USD, so one number rides a curve's rate column and a spot at
#: once, and the closed form is `amount x spot x exp(-rate x 2)`.
CASHFLOW = {'Object': 'FixedCashflowDeal', 'Reference': 'CF1', 'Currency': 'ZAR',
            'Discount_Rate': 'ZAR', 'Calendars': None, 'Amount': AMOUNT,
            'Payment_Date': BASE + pd.DateOffset(years=2)}

#: `Payoff` IS this binary's notional, so the declaration makes it required and leaving it out
#: is an authoring message rather than a missing factor.
BINARY = {'Object': 'EquityBinaryOption', 'Reference': 'BIN1', 'Currency': 'USD',
          'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'USD',
          'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
          'Strike_Price': EQ_SPOT, 'Expiry_Date': BASE + pd.DateOffset(years=1),
          'Settlement_Date': BASE + pd.DateOffset(years=1)}

FACTORS = {
    'FxRate.USD': {'Domestic_Currency': None, 'Interest_Rate': 'USD', 'Spot': 1.0},
    'FxRate.ZAR': {'Domestic_Currency': None, 'Interest_Rate': 'ZAR', 'Spot': SPOT},
    'InterestRate.USD': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, RATE], [5.0, RATE]])},
    'InterestRate.ZAR': {'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                         'Curve': utils.Curve([], [[0.0, RATE], [5.0, RATE]])}}

EQUITY = {
    'EquityPrice.EQ': {'Spot': EQ_SPOT, 'Currency': 'USD', 'Interest_Rate': 'USD', 'Issuer': '',
                       'Respect_Default': 'No', 'Jump_Level': 0.0},
    'DividendRate.EQ': {'Currency': 'USD', 'Curve': utils.Curve([], [[0.0, 0.0], [5.0, 0.0]])},
    'EquityPriceVol.EQ': {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
                          'Surface': utils.Curve([], [[m, t, VOL] for m in (0.8, 1.0, 1.2)
                                                      for t in (0.02, 2.0)])}}


def job(deals=(CASHFLOW,), factors=FACTORS, sections={}, **calculation):
    """A job document, authored as the objects a market data file holds. Dumped through
    `CustomJsonEncoder`, so the `.Curve`/`.Timestamp` tokens the endpoint receives are the ones a
    file carries. `sections` adds further market-data sections.
    """
    return {'Calc': {
        'Calculation': dict({'Object': 'BaseValuation', 'Base_Date': BASE, 'Currency': 'USD',
                             'MCMC_Simulations': 1, 'Quasi_Seed': 1}, **calculation),
        'Deals': {'Reference': 'service',
                  'Deals': {'Children': [{'Instrument': {'.Deal': deal}} for deal in deals]}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': dict({
            'System Parameters': {'Base_Currency': 'USD', 'Base_Date': BASE},
            'Price Factors': factors}, **sections)}}}


def dump(document):
    return json.dumps(document, cls=CustomJsonEncoder)


def in_process(document):
    """The other binding: the same text, the same decoder, no HTTP."""
    return derivus.Context().load_json((dump(document), 'posted'))


def submit(document):
    return CLIENT.post('/execute', content=dump(document), headers=JSON).json()


def run(document):
    """Submit, wait for the one worker to drain the queue, and read the summary back with the id it
    was filed under."""
    submitted = submit(document)
    service.EXECUTOR.queue.join()
    return submitted['result_id'], CLIENT.get('/results/{}'.format(submitted['result_id'])).json()


def fetch(result_id, table, **paging):
    return CLIENT.get('/results/{}/{}'.format(result_id, table), params=paging).json()


def mtm(result_id):
    """`{Reference: Value}` out of the `mtm` table, fetched the way a client fetches one."""
    table = fetch(result_id, 'mtm')
    reference, value = table['columns'].index('Reference'), table['columns'].index('Value')
    return {row[reference]: row[value] for row in table['data']}


class Held:
    """A Context as far as the executor is concerned - it calls `run_job()` and reads nothing else.

    That one verb is the whole seam between the queue and the engine, so ordering and dedupe are
    observable by handing the executor one of these, and a `Results` tree no calculation produces
    can be put through the store. Nothing is patched; `hold` makes the worker's occupancy an event
    rather than a race.
    """

    def __init__(self, name, ran, hold=None, results={}):
        self.name, self.ran, self.hold, self.results = name, ran, hold, results
        self.started = threading.Event()

    def run_job(self):
        self.started.set()
        if self.hold is not None:
            self.hold.wait(timeout=30)
        self.ran.append(self.name)
        return None, {'Results': self.results}


def test_a_job_priced_over_http_is_the_job_priced_in_process():
    """The decisive gate: identical results, table for table and cell for cell.

    Summary shapes and drill-down cells are both held against the same in-process run. The closed
    form (`amount x spot x exp(-rate x 2)`) is asserted too, so the comparison cannot pass by both
    sides being empty.
    """
    document = job()
    result_id, result = run(document)
    _, out = in_process(document).run_job()
    expected = json.loads(json.dumps(out['Results'], cls=CustomJsonEncoder))

    assert result['status'] == 'done'
    assert set(result['tables']) == set(expected)
    for name, table in expected.items():
        page, frame = fetch(result_id, name), table['.DataFrame']
        assert result['tables'][name] == {'rows': len(frame['data']), 'columns': frame['columns']}
        assert (page['index'], page['data']) == (frame['index'], frame['data'])
    assert mtm(result_id)['CF1'] == pytest.approx(AMOUNT * SPOT * np.exp(-RATE * 2.0), rel=1e-9)


def test_the_result_carries_the_replay_tuple():
    """The five replay coordinates travel with the result, and the two hashes are the loaded job's
    own rather than something the service re-derived: a base valuation's `seed` null, since it
    declares no `Random_Seed`, and its `quasi_seed` the one it states."""
    context = in_process(job())
    _, result = run(job())

    assert result['plan_hash'] == context.plan_hash()
    assert result['values_hash'] == context.values_hash()
    assert result['engine_version'] == derivus.__version__
    assert result['seed'] is None and result['quasi_seed'] == 1


def test_the_schema_endpoint_is_the_declarations_plus_the_version():
    """The endpoint is `schema.mapping` plus the version that emitted it and where the
    documentation is served, null on a desk mounting none - what lets a front end render panels,
    tables and enums without restating them.

    Killing mutation: `/schema` published without the engine version that emitted it.
    """
    published = CLIENT.get('/schema').json()

    assert published.pop('engine_version') == derivus.__version__
    assert published.pop('docs') is None
    assert published.pop('environment')['name'] == 'LEGACY'
    assert published.pop('brand') == {'name': 'derivus', 'logo_url': None, 'accent': None}
    assert published == json.loads(json.dumps(derivus.schema.mapping, cls=CustomJsonEncoder))
    # not vacuous: this is the declaration a client reads to know which fields it may patch
    assert published['Factor']['types']['FxRate']['Spot']['bind'] == 'value'


def test_schema_publishes_desk_environment_and_brand_from_home_config(tmp_path, monkeypatch):
    """`GET /schema` publishes `environment` (`name`, `tone`, `follows`, `editable_market`) and
    `brand` (`name`, `logo_url`, `accent`), deriving honest defaults from the home posture and
    merging optional `DV_HOME/desk.json` overrides without a rebuild.

    Killing mutations: `desk_identity` ignoring `desk.json` overrides; or `editable_market`
    defaulting True for `prod` tone.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    monkeypatch.delenv('DV_SPINE_HOME', raising=False)
    legacy = CLIENT.get('/schema').json()
    assert legacy['environment'] == {
        'name': 'LEGACY', 'tone': 'legacy', 'follows': None, 'editable_market': True}
    assert legacy['brand'] == {'name': 'derivus', 'logo_url': None, 'accent': None}

    (tmp_path / 'desk.json').write_text(json.dumps({
        'environment': {'name': 'PROD', 'tone': 'prod'},
        'brand': {'name': 'Harbour Bank', 'logo_url': '/ui/harbour.svg', 'accent': '#1e6f5c'},
    }), encoding='utf-8')
    branded = CLIENT.get('/schema').json()
    assert branded['environment'] == {
        'name': 'PROD', 'tone': 'prod', 'follows': None, 'editable_market': False}
    assert branded['brand'] == {
        'name': 'Harbour Bank', 'logo_url': '/ui/harbour.svg', 'accent': '#1e6f5c'}

    (tmp_path / 'desk.json').write_text('{damaged', encoding='utf-8')
    bad = CLIENT.get('/schema')
    assert bad.status_code == 422 and 'desk identity' in bad.json()['detail']


def test_the_schema_publishes_which_deals_take_children():
    """`containers` is `Deal.accepts_children` emitted into the store, so a client answers "may this
    take children" without importing the engine. Held to the accessor over EVERY declared type,
    both directions, non-vacuously."""
    published = CLIENT.get('/schema').json()['Instrument']
    accessor = sorted(t for t in published['types']
                      if derivus.schema.deal_class(t).accepts_children)

    assert published['containers'] == accessor
    assert 'NettingCollateralSet' in published['containers']
    assert 'FixedCashflowDeal' not in published['containers']
    # a container the create menu does not offer is bookable over MCP and uncreatable in every UI
    menued = {t for members in published['groups'].values() for t in members}
    assert set(published['containers']) <= menued


def test_an_agreements_amounts_say_whose_they_are_and_the_currency_they_are_in():
    """A credit officer reads a netting set's terms off `/schema`: each one-sided amount says it is
    the bank's and that it is in the agreement currency, the words the client reads that
    currency's value by, and each period its unit - the margin period of risk stated whole in
    `Liquidation_Period`, the settlement lag no SA-CCR read. The engine reads no description.

    Killing mutations: a description left to default to the field name, which reads 'Minimum
    Received 100,000' with no currency and no side, and 'Liquidation Period 10' with no unit; the
    two periods said only to add up, which leaves a 10-day margin period split between them and
    SA-CCR reading part of it.
    """
    terms = CLIENT.get('/schema').json()['Instrument']['sections']['NettingCollateralSet.Fields']
    support = terms['Credit_Support_Amounts']['sub_fields']
    said = {key: field['description'] for key, field in {**terms, **support}.items()}

    for key in ('Independent_Amount', 'Minimum_Received', 'Minimum_Posted', 'Received_Threshold',
                'Posted_Threshold'):
        assert 'the bank' in said[key] and 'in the agreement currency' in said[key], key
    assert 'the bank holds, in the balance currency' in said['Opening_Balance']
    assert all('calendar days' in said[key] for key in ('Liquidation_Period', 'Settlement_Period'))
    assert 'a 10-day margin period of risk is 10 here with Settlement_Period at 0' in said[
        'Liquidation_Period'] and 'SA-CCR does not read' in said['Settlement_Period']


def test_a_done_result_carries_the_run_stats():
    """`Stats` - timings, deals loaded, calibration provenance - rides the summary as a flat dict,
    never through `tables_of` (which would flatten `Calibrations` into a fake table path). A
    calculation reporting none reads as `{}` rather than a KeyError."""
    _, result = run(job())

    assert result['stats']['Deals loaded'] == 1
    assert 'stats' not in result['tables'] and 'Stats' not in result['tables']

    service.EXECUTOR.submit(service.Job('statless', Held('statless', [], results={}), {}),
                            service.HEAVY)
    service.EXECUTOR.queue.join()
    assert CLIENT.get('/results/statless').json()['stats'] == {}


#: A cash flow discounted on a curve the market data has no block for: its compile cannot read it.
UNREAD = dict(CASHFLOW, Reference='CF_GAP', Discount_Rate='ZAR-SWAP')


@pytest.mark.parametrize('switch', ['Yes', 'No'])
def test_a_run_that_skipped_a_deal_is_an_error_naming_it(switch):
    """Beside an unreadable cash flow, under either `Exclude_Deals_With_Missing_Market_Data`, the
    engine completes counting it under `Deals Skipped` and the service answers `error` naming the
    deal and the curve. Killing mutation: `work` running the job without `run_whole` - done."""
    document = job(deals=(CASHFLOW, UNREAD))
    document['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters'][
        'Exclude_Deals_With_Missing_Market_Data'] = switch
    _, result = run(document)
    assert result['status'] == 'error', result
    assert '1 Deals Skipped' in result['error'] and 'CF_GAP' in result['error'], result['error']
    assert 'InterestRate.ZAR-SWAP' in result['error'], result['error']
    _, out = in_process(document).run_job()
    assert (out['Stats']['Deals loaded'], out['Stats']['Deals Skipped']) == (1, 1), out['Stats']


def test_a_run_s_errors_reach_the_log_as_well_as_its_refusal(caplog):
    """A RUN LOGS AS IT RUNS: what a run says at ERROR is captured for its refusal and reaches every
    other handler on the root logger too, the deployment's log among them - a read alone withholds
    it (`CapturedErrors(withheld=True)`). The unreadable cash flow's skip names it in the refusal
    and in the log.

    Killing mutation: `CapturedErrors` withholding by default, which leaves the log silent on every
    run while the refusal still names the skip.
    """
    # a reference of its own: a run another test filed is answered from the store, which logs nothing
    with caplog.at_level(logging.ERROR):
        _, result = run(job(deals=(CASHFLOW, dict(UNREAD, Reference='CF_LOGGED'))))
    assert result['status'] == 'error' and 'CF_LOGGED' in result['error'], result
    assert any('CF_LOGGED' in record.getMessage() for record in caplog.records), caplog.text


def test_a_node_the_document_ignores_fails_nothing():
    """The unreadable cash flow's node stated `Ignore: 'True'`: done, counted under `Ignored`, its
    root the book's without the node to the bit. Killing mutation: `run_whole` reading `Ignored` as
    a skip - the run errors."""
    document = job(deals=(CASHFLOW, UNREAD))
    document['Calc']['Deals']['Deals']['Children'][1]['Ignore'] = 'True'
    result_id, result = run(document)
    assert result['status'] == 'done' and result['stats']['Ignored'] == 1, result
    assert 'Deals Skipped' not in result['stats'], result['stats']
    assert mtm(result_id)['root'] == mtm(run(job())[0])['root'] != 0.0


def test_a_set_holding_no_deal_marks_nothing_and_fails_no_run():
    """Beside a netting set nothing is booked under: done, no `Deals Skipped`, the set's row zero
    and the root the book's without it to the bit. Killing mutation: the set with no valuation of
    its own - counted as a deal skipped, the run an error."""
    empty = {'Object': 'NettingCollateralSet', 'Reference': 'EMPTY_SET', 'Netted': 'True',
             'Collateralized': 'False'}
    result_id, result = run(job(deals=(CASHFLOW, empty)))
    assert result['status'] == 'done' and 'Deals Skipped' not in result['stats'], result
    values = mtm(result_id)
    assert values['EMPTY_SET'] == 0.0 and values['root'] == mtm(run(job())[0])['root'] != 0.0


def test_a_set_holding_no_deal_moves_no_number_of_a_credit_monte_carlo(tmp_path, monkeypatch):
    """A SET HOLDING NO DEAL MARKS NOTHING under a credit Monte Carlo too: beside a set holding the
    bought call, a set stating no deal runs, and the book's CVA is the call's set's alone to the
    bit whichever of the two is listed first, with both sets uncollateralised and with both
    collateralised over a ten-day liquidation.

    Killing mutations: no children read as given, which fails the run on `'NoneType' object is not
    iterable`; the set's dates finalised over the book's own, which moves the collateralised CVA
    where the set holding nothing is listed second.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    calculation = {'Object': 'CreditMonteCarlo', 'Batch_Size': 256, 'Simulation_Batches': 1,
                   'Credit_Valuation_Adjustment': {
                       'Calculate': 'Yes', 'Counterparty': 'CPTY_A',
                       'Deflate_Stochastically': 'No', 'Stochastic_Hazard_Rates': 'No'}}
    collateralised = {'Collateralized': 'True', 'Liquidation_Period': 10, 'Settlement_Period': 2}
    try:
        for terms in ({}, collateralised):
            held, empty = (netting_set(reference, counterparty, deals) for reference, counterparty,
                           deals in (('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
                                     ('NS_EMPTY', 'CPTY_B', [])))
            for node in (held, empty):
                node['Instrument']['.Deal'].update(terms)
            cvas = []
            for sets in ([held], [held, empty], [empty, held]):
                document = json.loads(xva_book(tmp_path, sets).read_text())
                document['Calc']['Calculation'].update(calculation)
                out = in_process(document).run_job()[1]
                assert not [key for key in out['Stats'] if 'Skipped' in key], out['Stats']
                cvas.append(float(out['Results']['cva']))
            assert cvas[0] == cvas[1] == cvas[2] > 0.0, (terms, cvas)
    finally:
        service.BOOK = None


def test_the_ui_is_mounted_only_when_it_is_built(tmp_path):
    """The UI is an optional CLIENT, so the mount is a flag over a directory and an empty one
    refuses. The 404 on `/ui/portfolio` is pinned deliberately: `StaticFiles(html=True)` has no SPA
    fallback, which is what the front end's no-router decision rests on."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient as Client

    assert service.mount_ui(FastAPI(), str(tmp_path)) is False

    (tmp_path / 'index.html').write_text('<!doctype html><title>derivus</title>UI-MARKER')
    mounted = FastAPI()
    assert service.mount_ui(mounted, str(tmp_path)) is True
    ui = Client(mounted)
    assert 'UI-MARKER' in ui.get('/ui/').text
    assert ui.get('/ui', follow_redirects=False).status_code in (301, 307)
    assert ui.get('/ui/portfolio').status_code == 404


def test_the_documentation_is_served_under_docs_beside_the_routes_own_page(tmp_path):
    """A built documentation site mounts under `/docs/` as the UI mounts under `/ui/`, so a screen
    links a key to its own section - `/docs/answers/#XvaRow.cva` - with no internet; `/docs` with
    no slash stays the page describing the routes, and `/schema`'s `docs` says where each
    declaration's section is, null where nothing is served. Killing mutations: the site mounted at
    `/ui` whatever it is asked to mount at (`mount_ui` dropping `at`), where `/docs/answers/` is
    404; `docs` answered whether or not a site is mounted (`documented`)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient as Client

    (tmp_path / 'answers').mkdir()
    (tmp_path / 'index.html').write_text('<!doctype html><title>derivus</title>HOME-MARKER')
    (tmp_path / 'answers' / 'index.html').write_text('<a id="XvaRow.cva"></a>ANSWER-MARKER')
    mounted = FastAPI()
    assert service.mount_ui(mounted, str(tmp_path), '/docs') is True
    site = Client(mounted)
    assert 'ANSWER-MARKER' in site.get('/docs/answers/').text
    assert 'HOME-MARKER' in site.get('/docs/').text
    assert 'swagger' in site.get('/docs').text.lower()
    # where a screen links each declaration, said by the service and null where nothing is served
    linked = service.documented(mounted)
    assert (linked['answers'], linked['acts'], linked['types']['Instrument']) == (
        '/docs/answers/', '/docs/acts/', '/docs/json/trade_data/')
    assert service.documented(FastAPI()) is None
    assert CLIENT.get('/schema').json()['docs'] is None


#: One client call in `web/src/api.ts` - the method, and the path up to its query string, with the
#: template holes left in. `call<T>` itself is not a call site, so the lookbehind drops it.
API_CALL = re.compile(r"(?<!function )call<[^(]*\(\s*'(GET|POST|PUT|DELETE)',\s*['`]([^'`?]*)")

#: A path the client opens as a link or a stream and does not call: an exported constant or
#: builder in `api.ts` whose value is a path, which a browser asks for with a GET.
API_LINK = re.compile(r"export const \w+ = (?:\([^)]*\) => )?['`](/[^'`?]*)")

#: A path PARAMETER on either side - `${id}` as the client writes it, `{table:path}` as the route
#: declares it - so the two spellings of the same hole compare equal.
PATH_HOLE = re.compile(r'\$\{[^}]*\}|\{[^}]*\}')


def test_every_path_the_web_client_names_is_a_route_this_service_declares():
    """The client renders from `/schema`, so the ONE thing it cannot read off a declaration is the
    endpoint list - which makes a renamed route the one drift nothing catches until a desk clicks.
    Here it is a gate: every `call(method, path)` in `api.ts` against `app.routes`, path parameters
    normalised so the client's `/results/${id}` is the declared `/results/{result_id}`, and every
    path it exports for a link or a stream to open (`API_LINK`) as a GET.

    The web tree is optional to the library - a wheel carries the BUILD, not the source - so this
    skips where it is absent rather than failing a package that never had it.
    """
    source = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'web', 'src', 'api.ts')
    if not os.path.exists(source):
        pytest.skip('web/src is not in this tree: the UI ships as a built directory')
    with open(source, encoding='utf-8') as handle:
        text = handle.read()

    called = {(method, PATH_HOLE.sub('{}', path)) for method, path in API_CALL.findall(text)}
    # a regex that stopped matching would pass an empty set against anything
    assert len(called) == len(re.findall(r'(?<!function )call<', text))
    links = API_LINK.findall(text)
    assert {'/spine/doorbell', '/book/document'} <= set(links)
    called |= {('GET', PATH_HOLE.sub('{}', path)) for path in links}
    declared = {(method, PATH_HOLE.sub('{}', route.path)) for route in service.app.routes
                for method in getattr(route, 'methods', None) or ()}
    assert sorted(called - declared) == []


#: The modules a desk is refused or noted in: the service, the read of the desk's own files, its seam
#: onto the record, the record's own refusals and the notes on a quote.
SPOKEN = ('derivus/service.py', 'derivus/__init__.py', 'derivus/spine.py', 'derivus/structures.py',
          'derivus_spine/log.py', 'derivus_spine/capability.py', 'derivus_spine/tiers.py',
          'derivus_spine/policy.py', 'derivus_spine/verbs.py')

#: An operator's words, the one list both wording gates read (`web/scripts/words_check.mjs`): what
#: only an operator acts on, and what no reader at a desk acts on at all.
with open(os.path.join(os.path.dirname(__file__), 'fixtures', 'operator_words.json'),
          encoding='utf-8') as handle:
    OPERATOR_WORDS = json.load(handle)

#: What only an operator can act on: a command line, a flag, a variable, a folder of the home.
OPERATORS_PART = re.compile('|'.join(OPERATOR_WORDS['operator'].values()))

#: The calls answering a path on the service's own disk, which a sentence printing one names.
SERVER_PATHS = ('dv_home', 'quote_dir', 'dirname', 'abspath')

#: The sentences an operator's part rightly stands in, each by a phrase of its own and why: no seat
#: at a desk meets the sentence.
OPERATOR_SECOND = {
    'is not admitted to read the': 'a replica pulling the store, whose reader runs the replica',
    'the capabilities blob is not': 'met declaring a capabilities document, a command line act',
    'a spine home is log/ and blobs/': 'the home configured is not a home: logged, a desk reading '
                                       '`spine.UNMINTED`',
    'will not READ': 'the capabilities document is damaged in the store: an integrity report',
    'or declare a replacement': 'a policy is damaged in the store: an integrity report'}


def spoken_words(tree, named):
    """`(line, words)` for everything `tree` can say to a desk: each string constant holding a
    space, outside docstrings, route decorators and the command line's own `main`, and each
    `.format` call with the strings of every module constant it names in `named`, which is how a
    variable's name reaches a sentence."""
    unspoken = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node.body[0], ast.Expr):
                unspoken.add(id(node.body[0].value))
            parts = list(getattr(node, 'decorator_list', ()))
            if getattr(node, 'name', None) == 'main':
                parts.append(node)
            unspoken.update(id(inner) for part in parts for inner in ast.walk(part))
    for node in ast.walk(tree):
        if id(node) in unspoken:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and ' ' in node.value:
            yield node.lineno, node.value
        elif isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'format':
            names = [getattr(inner, 'id', getattr(inner, 'attr', None)) for inner in ast.walk(node)]
            yield node.lineno, ' '.join(constant_strings(node.func.value) + [
                word for name in names for word in named.get(name, ())])


def constant_strings(node):
    """Every string constant under `node`."""
    return [inner.value for inner in ast.walk(node)
            if isinstance(inner, ast.Constant) and isinstance(inner.value, str)]


def test_no_sentence_a_desk_reads_names_a_route_and_an_operators_part_is_listed():
    """A REFUSAL SPEAKS TO SOMEONE AT A DESK, read off the SOURCE so the next route cannot creep
    back unseen: every sentence the service, its record seam, the record and a quote's notes can
    say (`SPOKEN`, `spoken_words`). None names a route of this service, a query string, an install
    line or an MCP tool, which no reader at a desk can act on. One naming an operator's part - a
    command line, a flag, a variable, a folder of the home (`OPERATORS_PART`), or printing a path on
    the service's own disk (`SERVER_PATHS`) - is on `OPERATOR_SECOND` by a phrase of its own with
    its reason, no seat at a desk meeting it, and every phrase there still excuses a sentence. The
    words are the list the web's wording gate reads too (`OPERATOR_WORDS`).

    Killing mutations: `GET /book/dependencies` put back into the candidate walk's refusal;
    `DV_Spine grant --file` put into the missing-grant sentence (`log.UNGRANTED`), on no list; the
    folder `quote_dir()` answers printed again by the unknown-quote sentence; `read_book` put back
    into the moved-path refusal; `DV_Service` and `--book` put back into the no-book sentence, on
    no list; and a word a desk reads added to the list, which this gate and the web's both refuse.
    """
    from derivus_spine import log, tiers

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    trees = {}
    for name in SPOKEN:
        with open(os.path.join(root, name), encoding='utf-8') as handle:
            trees[name] = ast.parse(handle.read())
    named = {}
    for tree in trees.values():
        for node in tree.body:
            for target in node.targets if isinstance(node, ast.Assign) else ():
                paired = isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple)
                for name, value in (zip(target.elts, node.value.elts) if paired
                                    else [(target, node.value)]):
                    if isinstance(name, ast.Name) and name.id.isupper():
                        named.setdefault(name.id, []).extend(constant_strings(value))
    # a sentence printing a path on the service's own disk says a folder of the home
    named.update(dict.fromkeys(SERVER_PATHS, ['DV_HOME']))
    said = [(name, line, words) for name, tree in trees.items()
            for line, words in spoken_words(tree, named)]
    # a collector that stopped collecting would pass anything: a module constant, a table of
    # sentences, a refusal's own literal and a quote's note are each among what it read
    read = {words for _, _, words in said}
    assert {spine.NO_RECORD, log.DENIED, 'a solve names the field it moves',
            *tiers.FAILED.values()} <= read
    assert any('there is no charge to tighten' in words for words in read)

    roots = {route.path.split('/')[1] for route in service.app.routes} - {''}
    # a path of this service and a query string are read here alone: the web's strings are requests
    route = re.compile('|'.join([*OPERATOR_WORDS['never'].values(), r'\?\w+=', r'/(?:{})\b'.format(
        '|'.join(sorted(map(re.escape, roots))))]))
    assert [site for site in said if route.search(site[2])] == []

    excused = {site: [phrase for phrase in OPERATOR_SECOND if phrase in site[2]]
               for site in said if OPERATORS_PART.search(site[2])}
    assert [site for site, phrases in excused.items() if not phrases] == []
    assert sorted(set(OPERATOR_SECOND) - {phrase for phrases in excused.values()
                                          for phrase in phrases}) == []


#: What a client books into the live book: the same cashflow shape, its own reference and size.
BOOKED = dict(CASHFLOW, Reference='CF2', Amount=250_000.0)

#: Default agreement and entity used by scratch test books.
DEFAULT_SET = 'DESK'
DEFAULT_ENTITY = 'CPTY_DESK'


@pytest.fixture(autouse=True)
def _isolate_spine_env():
    """Keep any scratch spine env vars set by a test from leaking to the next."""
    saved = {k: os.environ.get(k) for k in ('DV_SPINE_HOME', 'DV_SPINE_ACTOR', 'DV_HOME')}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def seed_book(path, document=None, monkeypatch=None, *, indent=4, actor='desk', home=None):
    """Initialize a local scratch spine home for `path` (reusing an existing non-scratch spine
    home if one is already active), declare every agreement and book every deal in `document` (or
    `path`'s current JSON) onto the record, and return `service.Book`."""
    from pathlib import Path
    import uuid

    path = Path(path)
    existing = os.environ.get('DV_SPINE_HOME') or ''
    external = spine.configured() and '_spine_' not in os.path.basename(existing)
    if not external:
        home = Path(home or (path.parent / ('_spine_' + uuid.uuid4().hex[:8])))
        if monkeypatch is not None:
            monkeypatch.setenv('DV_SPINE_HOME', str(home))
            monkeypatch.setenv('DV_SPINE_ACTOR', actor)
        else:
            os.environ['DV_SPINE_HOME'] = str(home)
            os.environ['DV_SPINE_ACTOR'] = actor
        if not (home / 'log').is_dir():
            home.mkdir(parents=True, exist_ok=True)
            spine.package().init_home(str(home), actor)
    else:
        actor = spine.hub() or actor
    wire = json.loads(dump(document)) if document is not None else json.loads(path.read_text())
    path.write_text(json.dumps(wire, indent=indent), newline='\n')
    book_id = service.book_name(wire)
    if not external:
        declared_entities = {row['entity'] for row in spine.entities()}
        declared_agreements = {row['agreement'] for row in spine.agreements()}

        def ensure_entity(entity):
            if entity not in declared_entities:
                spine.declare_entity(entity, entity, actor_name=actor)
                declared_entities.add(entity)

        def ensure_agreement(agreement, entity, terms=None):
            ensure_entity(entity)
            if agreement not in declared_agreements:
                if terms is None:
                    clean = {'Object': 'NettingCollateralSet', 'Reference': agreement,
                             'Netted': 'True', 'Collateralized': 'False',
                             'Credit_Support_Amounts': {'Counterparty': entity}}
                else:
                    clean = {k: v for k, v in terms.items() if k != 'Children'}
                    clean.setdefault('Object', 'NettingCollateralSet')
                    clean['Reference'] = agreement
                    csa = dict(clean.get('Credit_Support_Amounts') or {})
                    csa.setdefault('Counterparty', entity)
                    clean['Credit_Support_Amounts'] = csa
                spine.declare_agreement(agreement, entity, 'ISDA', clean, actor_name=actor)
                declared_agreements.add(agreement)

        for idx, entry in enumerate(wire['Calc']['Deals']['Deals']['Children']):
            deal = entry['Instrument']['.Deal']
            if deal.get('Object') == 'NettingCollateralSet':
                ref = deal['Reference']
                cpty = ((deal.get('Credit_Support_Amounts') or {}).get('Counterparty')
                        or ('CPTY_' + ref))
                ensure_agreement(ref, cpty, deal)
                for cidx, child in enumerate(entry.get('Children') or ()):
                    spine.book(service.instrument_of(child), 1.0, cpty, ref,
                               'SEED-{}-{}-{}'.format(book_id, idx, cidx), actor_name=actor,
                               book_name=book_id)
            else:
                ensure_agreement(DEFAULT_SET, DEFAULT_ENTITY)
                spine.book(service.instrument_of(entry), 1.0, DEFAULT_ENTITY, DEFAULT_SET,
                           'SEED-{}-{}'.format(book_id, idx), actor_name=actor, book_name=book_id)
        if not wire['Calc']['Deals']['Deals']['Children']:
            ensure_agreement(DEFAULT_SET, DEFAULT_ENTITY)
    served = service.Book(str(path))
    if not external:
        served.read()
    return served


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A live book over a temp copy of the one-cashflow job backed by a local scratch home.
    Written at indent 4, not the 2 a rewrite falls back on, so a write at a fixed indent rather
    than the file's own is a reformat the byte gates see."""
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(), monkeypatch, indent=4)
    yield path
    service.BOOK = None


def test_a_missing_book_file_starts_blank_and_takes_its_first_booking(tmp_path, monkeypatch):
    """`--book` at an empty path creates the blank book and auto-initializes a local scratch home:
    no deals, dated today, the skeleton's USD market data aboard - which is what lets the first
    booking validate rather than be refused for market data a bare file would lack."""
    import datetime
    monkeypatch.delenv('DV_SPINE_HOME', raising=False)
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = tmp_path / 'desk.json'
    service.BOOK = service.open_book(str(path))
    try:
        live = CLIENT.get('/book').json()
        assert live['document']['Calc']['Deals']['Deals']['Children'] == []
        assert live['document']['Calc']['Calculation']['Base_Date'] == {
            '.Timestamp': datetime.date.today().strftime('%Y-%m-%d')}
        assert CLIENT.post('/validate', json=live['document']).json() == {
            'deals': {}, 'factors': [], 'calculation': []}

        assert CLIENT.post('/book/entities', json={'entity': 'CPTY_1', 'name': 'Client 1'}
                           ).status_code == 200
        assert CLIENT.post('/book/agreements', json={
            'agreement': 'ISDA-1', 'entity': 'CPTY_1', 'kind': 'ISDA',
            'terms': {'Object': 'NettingCollateralSet', 'Reference': 'ISDA-1', 'Netted': 'True',
                      'Collateralized': 'False',
                      'Credit_Support_Amounts': {'Counterparty': 'CPTY_1'}}}).status_code == 200
        first = CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'agreement': 'ISDA-1', 'quantity': 1.0,
            'execution_reference': 'EXEC-FIRST', 'deal': {
                'Object': 'FixedCashflowDeal', 'Reference': 'FIRST', 'Currency': 'USD',
                'Discount_Rate': 'USD', 'Calendars': None, 'Amount': 1000.0,
                'Payment_Date': BASE + pd.DateOffset(years=1)}}), headers=JSON).json()
        assert first['written'] is True and first['deal_path'] == '0/0'
        assert json.loads(path.read_text())['Calc']['Deals']['Deals']['Children'][0]['Children'][0][
            'Instrument']['.Deal']['Reference'] == 'FIRST'
        # reopening an existing book must never overwrite it
        service.BOOK = service.open_book(str(path))
        assert len(CLIENT.get('/book').json()['document']['Calc']['Deals']['Deals'][
            'Children'][0]['Children']) == 1
    finally:
        service.BOOK = None


def test_a_desk_naming_no_home_records_in_its_default_home_on_every_start(tmp_path, monkeypatch):
    """WITH `DV_HOME` UNSET THE DESK'S HOME IS `~/.derivus`, AND THAT ONE FOLDER IS ITS RECORD. A
    first start mints the record there under the seat `desk` and takes a declaration no request
    signs. A second start, in an environment naming no home and no seat, finds that record, files
    nothing of its own on it and takes the next declaration under the same seat.

    Killing mutations: `spine.home` reading the `DV_HOME` variable where it reads `dv_home`, which
    refuses the first start as a desk keeping no record; `open_book` naming the seat only on the
    start that mints, which refuses the second start's declaration for want of an actor.
    """
    for name in ('DV_HOME', 'DV_SPINE_HOME', 'DV_SPINE_ACTOR'):
        # set, then removed, so what a start writes to the environment goes with the test
        monkeypatch.setenv(name, '')
        monkeypatch.delenv(name)
    for name in ('USERPROFILE', 'HOME'):
        monkeypatch.setenv(name, str(tmp_path))
    home = tmp_path / '.derivus'
    path = home / 'book.json'

    def declared():
        return {row['entity']: row['actor']
                for row in CLIENT.get('/book/entities').json()['entities']}

    try:
        service.BOOK = service.open_book(str(path))
        assert spine.home() == str(home) and (home / 'log').is_dir()
        assert CLIENT.post('/book/entities', json={'entity': 'CPTY_1', 'name': 'Client 1'}
                           ).status_code == 200
        minted = CLIENT.get('/spine/frames', params={'limit': 1}).json()

        # the restart: a new process inherits no seat the first one named for itself
        monkeypatch.delenv('DV_SPINE_ACTOR')
        service.BOOK = service.open_book(str(path))
        again = CLIENT.get('/spine/frames', params={'limit': 1}).json()
        assert (again['frames'], again['head']) == (minted['frames'], minted['head'])
        answer = CLIENT.post('/book/entities', json={'entity': 'CPTY_2', 'name': 'Client 2'})
        assert answer.status_code == 200, answer.json()
        assert declared() == {'CPTY_1': 'desk', 'CPTY_2': 'desk'}
    finally:
        service.BOOK = None


def test_without_a_book_the_book_verbs_are_a_404():
    """A miss is a refusal naming who puts it right, never a book invented in memory that no file
    backs.

    Killing mutation: a missing book read through rather than refused, which 500s every book verb.
    """
    assert CLIENT.get('/book').status_code == 404
    assert CLIENT.get('/book').json()['detail'].endswith('until whoever runs the desk serves one')


def test_a_booking_lands_in_the_file_and_every_client_sees_it(book):
    """The booked deal is in the answer, in the file on disk and in the next GET, with a moved
    etag."""
    before = CLIENT.get('/book').json()
    outcome = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BOOKED, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-CF2'}), headers=JSON).json()
    after = CLIENT.get('/book').json()
    on_disk = json.loads(book.read_text())

    assert outcome['written'] is True and outcome['deal_path'] == '0/1'
    assert before['etag'] != after['etag'] == outcome['etag']
    assert after['document'] == on_disk
    assert on_disk['Calc']['Deals']['Deals']['Children'][0]['Children'][1][
        'Instrument']['.Deal']['Reference'] == 'CF2'
    # and the written file is still a job the other binding loads and validates clean
    assert in_process(on_disk).validate()['deals'] == {}


def test_a_book_edited_twice_inside_one_stamp_reads_back_the_second_edit(book):
    """A hand edit landing inside the modification time's own granularity is still an edit: the
    book is edited, read, and edited again to the same size under one whole-second stamp - forced,
    as a filesystem stamping whole seconds leaves both - and the next read answers the second edit.
    An in-place save caught half written answers a read the text in hand rather than a 500, and
    refuses a write, which never lands over a file it could not read; left standing past the time
    a save takes, it is the 500.

    Killing mutations: the cache keyed on the stamp, which answers the first edit again; a whole
    second stamp read as a fine clock's, which trusts the stamp a tick after it; a read that will
    not parse raised, which is the 500 mid-save; a write's read served the text in hand, which
    writes over the save; a text that does not parse served at any age, which hides a broken book.
    """
    stamp = time.time_ns() // 1_000_000_000 * 1_000_000_000

    def edited(spot):
        document = json.loads(book.read_text())
        document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
            'FxRate.ZAR']['Spot'] = spot
        book.write_text(json.dumps(document, indent=2), newline='\n')
        os.utime(book, ns=(stamp, stamp))

    edited(19.0)
    first = CLIENT.get('/book').json()
    edited(20.0)
    second = CLIENT.get('/book').json()

    assert [answer['document']['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'FxRate.ZAR']['Spot'] for answer in (first, second)] == [19.0, 20.0]
    assert first['etag'] != second['etag']
    book.write_text(book.read_text()[:2000], newline='\n')
    half = book.read_bytes()
    assert CLIENT.get('/book').json()['etag'] == second['etag']
    refused = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BOOKED, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-HALF'}), headers=JSON)
    assert refused.status_code == 422 and book.read_bytes() == half, refused.json()
    with pytest.raises(ValueError):
        service.BOOK.transact(lambda document, etag: (True, {}))
    assert book.read_bytes() == half
    os.utime(book, ns=(stamp - 10_000_000_000, stamp - 10_000_000_000))
    with pytest.raises(ValueError):
        CLIENT.get('/book')


@pytest.mark.skipif(os.name != 'nt', reason="a share mode is a Windows open's")
def test_a_program_takes_the_book_to_itself_while_the_book_is_read_in_a_tight_loop(tmp_path):
    """A program opening a 3 MB book to itself - sharing nothing, as a Windows save in place or a
    backup does - gets it 200 times of 200 while the service reads the book in a tight loop,
    as every GET does, and no read fails - none a GET would answer 500: once a read has begun a
    clock tick after the book's stamp, the book is stat'ed and never held open. A replace is
    refused over a stat's own handle too, which no reader that looks at the file avoids.

    Killing mutation: the text read on every call, which holds the book open through the loop -
    nearly every open refused.
    """
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    document = json.loads(dump(job()))
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'InterestRate.PAD'] = {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                               'Curve': {'.Curve': {'meta': [], 'data': [
                                   [round(0.001 * knot, 6), 0.0123456789]
                                   for knot in range(33_825)]}}}
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    stamp = os.stat(path).st_mtime_ns
    settled = stamp + (service.TICK_NS if stamp % 1_000_000_000 else service.COARSE_TICK_NS)
    stop, begun, failed, refused = [], [0], [], []

    def read():
        while not stop:
            started = time.time_ns()
            try:
                service.BOOK.read()
                begun[0] = started
            except Exception as error:  # what a GET answers 500 over
                failed.append(error)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        deadline = time.monotonic() + 10
        while begun[0] < settled and not failed:
            assert time.monotonic() < deadline, 'the reader stopped reading'
            time.sleep(0.001)
        for _ in range(200):
            # GENERIC_READ, sharing nothing, OPEN_EXISTING
            handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)
            if handle == wintypes.HANDLE(-1).value:
                refused.append(ctypes.get_last_error())
            else:
                kernel.CloseHandle(handle)
    finally:
        stop.append(True)
        reader.join()
        service.BOOK = None

    assert (len(refused), len(failed)) == (0, 0), (refused[:1], failed[:1])


def test_a_rejected_booking_touches_nothing(book):
    """Validate-before-write, refused on both counts at once: an authoring message and market data
    the book does not carry. File bytes and etag stand still, and the refusal is an ANSWER carrying
    the messages.

    Killing mutation: validate-before-write switched off, which writes a deal the book refuses.
    """
    before = book.read_bytes()
    etag = CLIENT.get('/book').json()['etag']
    outcome = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BINARY, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-BIN'}), headers=JSON).json()

    assert outcome['written'] is False
    assert 'Payoff is required' in outcome['refused']
    assert any('EquityPrice.EQ' in message for message in outcome['refused'])
    assert book.read_bytes() == before
    assert CLIENT.get('/book').json()['etag'] == etag


#: A ZAR swap on the book's own curve, stating its TERMS and no convention at all: what it is, in
#: which currency, between which dates, which way round, at what rate and for how much.
SWAP = {'Object': 'SwapInterestDeal', 'Reference': 'SW1', 'Currency': 'ZAR',
        'Discount_Rate': 'ZAR', 'Interest_Rate': 'ZAR', 'Effective_Date': BASE,
        'Maturity_Date': BASE + pd.DateOffset(years=2), 'Pay_Rate_Type': 'Fixed',
        'Swap_Rate': 8.0, 'Principal': 1_000_000.0}


@pytest.mark.parametrize('key', ['Swap_Rate', 'Pay_Rate_Type', 'Principal'])
def test_a_deal_missing_a_term_is_refused_by_name_and_a_convention_is_not(book, key):
    """A DECLARED DEFAULT IS A CONVENTION OR A PLACEHOLDER, and the booking is where the difference
    is paid. A swap states seven things and inherits forty-one; drop one of the seven and the
    booking refuses BY NAME, the file untouched - and a `null` under that key says the same
    nothing, which is what a form and a host both round-trip for one. Drop every convention and it
    books and prices, because the declaration says what each one means.

    KILLING MUTATION: the absence check dropped from `schema.validate_instrument`. The swap books
    with no fixed rate, compiles, prices at 0% and the job reports success - which is the failure
    the whole flag exists to end. The swap that states its rate marks -2,168,937.57 here and the
    same swap at a zero rate marks +725,395.38, so a completed placeholder does not even keep its
    sign.

    SECOND KILLING MUTATION: the check reading FALSITY rather than what the document says
    (`not deal.field.get(key)`). Every refusal above still fires, and the benchmark below stops
    booking - `Swap_Rate: 0.0` is the rate every curve strip's swap carries, so a verdict that
    refuses it refuses the bootstrap's own instruments.
    """
    before = book.read_bytes()
    for idx, absent in enumerate(({k: v for k, v in SWAP.items() if k != key}, dict(SWAP, **{key: None}))):
        outcome = CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'deal': absent, 'agreement': DEFAULT_SET, 'quantity': 1.0,
            'execution_reference': 'EXEC-ABS-{}'.format(idx)}), headers=JSON).json()
        assert outcome['written'] is False, outcome
        assert '{} is not stated'.format(key) in outcome['refused'], outcome['refused']
        assert book.read_bytes() == before

    # a STATED zero is a statement: it is what a benchmark's fixed leg carries, and it books
    zero_deal = dict(SWAP, Reference='SW0', Swap_Rate=0.0)
    zero = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': zero_deal, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-SW0'}), headers=JSON).json()
    assert zero['written'] is True, zero

    # and an AMENDMENT cannot put the nothing back that the booking refused
    amended = CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': zero['deal_path'], 'reference': 'SW0',
        'fields': {key: None}}).json()
    assert amended['written'] is False
    assert '{} is not stated'.format(key) in amended['refused'], amended['refused']

    CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': zero_deal, 'agreement': DEFAULT_SET, 'quantity': -1.0,
        'execution_reference': 'EXEC-SW0-CLOSE'}), headers=JSON)
    assert book.read_bytes() == before

    # and the same swap stating its terms alone - every convention left unsaid - books and prices
    booked = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': SWAP, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-SW1'}), headers=JSON).json()
    assert booked['written'] is True
    assert json.loads(book.read_text())['Calc']['Deals']['Deals']['Children'][0]['Children'][1][
        'Instrument']['.Deal'].keys() == SWAP.keys()

    submitted = CLIENT.post('/book/price', content=dump({}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    priced = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    assert priced['status'] == 'done', priced
    assert mtm(submitted['result_id'])['SW1'] == pytest.approx(-2_168_937.571277)


def test_a_booking_naming_market_data_the_book_lacks_is_refused(book):
    """A deal naming a curve the book has no block for would load and then be silently DROPPED by
    discovery, so the DELTA of missing factors refuses it by name. The book's pre-existing gaps do
    not block - only what this booking adds.

    Killing mutation: validate-before-write switched off, which writes a deal the book refuses.
    """
    outcome = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-GBP',
        'deal': dict(CASHFLOW, Reference='CF9', Currency='GBP', Discount_Rate='GBP')}),
        headers=JSON).json()

    assert outcome['written'] is False
    assert 'no market data for InterestRate.GBP' in outcome['refused']


def test_a_malformed_booking_is_refused_by_name_and_writes_nothing(book):
    """Nothing malformed reaches the file. A misspelt `Object`, a missing one, an amount authored
    as text, a date authored as a bare string and a percentage where a curve's name belongs are
    each an ANSWER naming the field and the form it takes, and the file stands still through all.

    KILLING MUTATION: every one of these was WRITTEN with `book_issues: 1` - the first two loading
    as a node carrying no deal at all, the string amount making every later validate of the book
    die `can only concatenate str (not "float") to str`, and the bare date answering a 500 out of
    `discover_factors` comparing a Timestamp with a str. Judging a field naming a price factor as
    any other Text in `schema.value_message` answers the percentage a 500, `AttributeError: 'Percent'
    object has no attribute 'split'`, out of the same walk.
    """
    before = book.read_bytes()
    refused = {}
    for label, deal in [('typo', dict(BOOKED, Object='FixedCashflwDeal')),
                        ('nameless', {'Reference': 'CF3', 'Amount': 1.0}),
                        ('text amount', dict(BOOKED, Amount='1e6')),
                        ('bare date', dict(BOOKED, Payment_Date='2027-01-15')),
                        ('rate as a percent', dict(BOOKED, Discount_Rate=utils.Percent(3.8)))]:
        answer = CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'deal': deal, 'agreement': DEFAULT_SET, 'quantity': 1.0,
            'execution_reference': 'EXEC-' + label}), headers=JSON)
        assert answer.status_code == 200, (label, answer.text)
        refused[label] = answer.json()

    assert not any(outcome['written'] for outcome in refused.values())
    assert "Object is 'FixedCashflwDeal'" in refused['typo']['refused'][0]
    assert 'names no deal type' in refused['nameless']['refused'][0]
    assert refused['text amount']['refused'] == ["Amount must be a number, not '1e6'"]
    assert refused['bare date']['refused'] == [
        'Payment_Date must be {".Timestamp": "2027-01-15"}, not \'2027-01-15\'']
    assert refused['rate as a percent']['refused'] == [
        'Discount_Rate must be the name of a price factor (InterestRate), not 3.8%']
    # A DEAL IS AN OBJECT: no deal at all, a string and a list are each refused by name rather
    # than reaching the splice - a 500 out of `dict.update`, or a 200 that wrote nothing
    for body in ({'deal': None}, {'deal': 'EURZAR'}, {'deal': []}):
        answer = CLIENT.post('/book/deals', json=body)
        assert answer.status_code == 422 and answer.json()['detail'] == (
            'a booking is a deal - post it under `deal`'), body
    assert book.read_bytes() == before


def test_a_container_booked_with_one_unnamed_child_refuses_whole(book):
    """A legacy import lands as ONE node - a set carrying a converted export - so a misspelt type
    among its children refuses the whole batch, naming that child by its walk position.

    KILLING MUTATION: a 500, `AttributeError: 'dict' object has no attribute 'field'`, out of
    `compress_deal_data`, which walks a container's children as the document loads.
    """
    before = book.read_bytes()
    batch = {'Object': 'StructuredDeal', 'Reference': 'BATCH', 'Currency': 'ZAR', 'Children': [
        {'Instrument': {'.Deal': BOOKED}},
        {'Instrument': {'.Deal': dict(BOOKED, Reference='CF3', Object='FixedCashflwDeal')}}]}
    answer = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': batch, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-BATCH'}), headers=JSON)

    assert answer.status_code == 200, answer.text
    assert answer.json()['written'] is False
    assert answer.json()['refused'] == [
        "deal at position 4 names no deal type - Object is 'FixedCashflwDeal'; name a declared "
        'type or delete the deal']
    assert book.read_bytes() == before


def test_a_book_carrying_an_unnamed_deal_names_it_rather_than_dying(tmp_path):
    """A file a booking can no longer write - a legacy import, a hand edit - is NAMED at the first
    verb that compiles it, with the walk position and the `Object` as authored.

    KILLING MUTATION: `AttributeError: 'dict' object has no attribute 'base_currency' and no
    __dict__ for setting new attributes` in `Calculation.set_deal_structures` - the whole book
    unpriceable, under every verb, with nothing naming the deal that did it.
    """
    document = json.loads(dump(job(deals=(CASHFLOW, dict(
        CASHFLOW, Reference='CF3', Object='FixedCashflwDeal')))))
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        submitted = CLIENT.post('/book/price', content=dump({}), headers=JSON).json()
        service.EXECUTOR.queue.join()
        priced = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
        risk = CLIENT.get('/book/risk')
        named_hydrated = ("deal at position 2 names no deal type - Object is 'FixedCashflwDeal'; "
                          'name a declared type or delete the deal')
        named_raw = ("deal at position 1 names no deal type - Object is 'FixedCashflwDeal'; name a "
                     'declared type or delete the deal')

        assert priced['status'] == 'error' and priced['error'] == named_hydrated
        assert risk.status_code == 422 and named_hydrated in risk.json()['detail']
        assert CLIENT.post('/validate', content=dump(document), headers=JSON).json() == {
            'deals': {'#1': [named_raw]}, 'factors': [], 'calculation': []}
    finally:
        service.BOOK = None


def test_a_value_outside_its_own_declaration_is_an_authoring_message():
    """A field declaring `values` accepts nothing else, so a misspelt menu value is a message
    rather than a deal priced as something.

    KILLING MUTATION: `validate_instrument` read the required fields and nothing else, so
    `Option_Type: 'Putt'` was written and priced, the pricer's own `== 'Call'` making it a put.
    """
    document = job(deals=[dict(BINARY, Payoff=100.0, Option_Type='Putt')],
                   factors=dict(FACTORS, **EQUITY))

    assert CLIENT.post('/validate', content=dump(document), headers=JSON).json()['deals'] == {
        'BIN1': ["Option_Type is 'Putt', not one of Call, Put"]}


def test_booking_then_closing_offset_restores_the_file_bytes(book):
    """The rewrite keeps the file's own indent, so booking and closing with an offsetting fill is
    a no-op to the byte and a booking is reviewable as the diff of the deal and nothing else.

    Killing mutation: the file rewritten at a fixed indent rather than its own, which turns every
    write into a reformat.
    """
    before = book.read_bytes()
    booked = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BOOKED, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-OPEN'}), headers=JSON).json()
    closed = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BOOKED, 'agreement': DEFAULT_SET, 'quantity': -1.0,
        'execution_reference': 'EXEC-CLOSE'}), headers=JSON).json()

    assert booked['written'] and closed['written']
    assert book.read_bytes() == before


def test_a_parent_must_exist_be_unique_and_take_children(book):
    """Booking under an undeclared or non-agreement parent refuses naming it and writes nothing."""
    under_leaf = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BOOKED, 'parent_reference': 'CF1', 'quantity': 1.0,
        'execution_reference': 'EXEC-LEAF'}), headers=JSON)
    unknown = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': BOOKED, 'parent_reference': 'GHOST', 'quantity': 1.0,
        'execution_reference': 'EXEC-GHOST'}), headers=JSON)

    assert under_leaf.status_code == 422 and 'CF1' in under_leaf.json()['detail']
    assert unknown.status_code == 422 and 'GHOST' in unknown.json()['detail']
    assert len(CLIENT.get('/book').json()['document']['Calc']['Deals']['Deals']['Children'][0][
        'Children']) == 1


def test_a_booking_nests_under_a_container(book):
    """A container books whole with its children under an agreement at the positional `deal_path`
    every client shares."""
    structure = {'Object': 'StructuredDeal', 'Reference': 'STR1', 'Currency': 'ZAR',
                 'Children': [{'Instrument': {'.Deal': BOOKED}}]}
    booked = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': structure, 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-STR1'}), headers=JSON).json()
    node = json.loads(book.read_text())['Calc']['Deals']['Deals']['Children'][0]['Children'][1]

    assert booked['written'] and booked['deal_path'] == '0/1'
    assert node['Instrument']['.Deal']['Reference'] == 'STR1'
    assert node['Children'][0]['Instrument']['.Deal']['Reference'] == 'CF2'


def test_an_amendment_lands_in_the_file(book):
    """Merge one field into a deal at its path, validated first, written atomically, etag moved."""
    etag = CLIENT.get('/book').json()['etag']
    outcome = CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': '0/0', 'fields': {'Amount': 750_000.0}}).json()
    on_disk = json.loads(book.read_text())

    assert outcome['written'] is True and outcome['deal_path'] == '0/0'
    assert outcome['etag'] != etag
    assert on_disk['Calc']['Deals']['Deals']['Children'][0]['Children'][0][
        'Instrument']['.Deal']['Amount'] == 750_000.0
    assert in_process(on_disk).validate()['deals'] == {}


def test_a_bad_amendment_touches_nothing(book):
    """The same validate-delta rule as a booking, on the amend branch.

    Killing mutation: validate-before-write switched off, which writes a deal the book refuses.
    """
    before = book.read_bytes()
    outcome = CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': '0/0', 'fields': {'Discount_Rate': 'GBP'}}).json()

    assert outcome['written'] is False
    assert 'no market data for InterestRate.GBP' in outcome['refused']
    assert book.read_bytes() == before


def test_amending_back_is_byte_identical(book):
    """An edit undone leaves no trace, not even a reformat.

    Killing mutation: the file rewritten at a fixed indent rather than its own, which turns every
    write into a reformat.
    """
    before = book.read_bytes()
    original = json.loads(book.read_text())['Calc']['Deals']['Deals']['Children'][0]['Children'][0][
        'Instrument']['.Deal']['Amount']
    CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': '0/0', 'fields': {'Amount': 1.0}})
    CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': '0/0', 'fields': {'Amount': original}})
    assert book.read_bytes() == before


def test_a_booking_naming_what_is_no_deal_type_is_refused_as_a_misspelt_type_is(book):
    """A name the deal module holds that is no deal, `Row`, names no deal type: a booking and an
    amendment stating it are each answered as the same request stating a misspelt type is, the
    verdict refusing it by name with nothing written, and the file stands still.

    Killing mutations: the amendment's type looked up as a bare attribute of the deal module, which
    reads `Row`'s declarations and answers a 500 `TypeError`; the constructor taking any name the
    module holds, which builds a `Row` and answers the booking a 500 `TypeError`.
    """
    before = book.read_bytes()

    def answered(name):
        asked = [CLIENT.post('/book/deals', content=dump(body), headers=JSON) for body in (
            {'action': 'add', 'deal': dict(BOOKED, Object=name), 'agreement': DEFAULT_SET,
             'quantity': 1.0, 'execution_reference': 'EXEC-' + name},
            {'action': 'amend', 'deal_path': '0/0', 'fields': {'Object': name}})]
        return [(answer.status_code, answer.json()['written'], [
            sentence.replace(repr(name), '<type>') for sentence in answer.json()['refused']])
            for answer in asked]

    misspelt = answered('FixedCashflwDeal')
    assert answered('Row') == misspelt
    assert [(status, written) for status, written, _ in misspelt] == [(200, False)] * 2
    assert all(any('names no deal type - Object is <type>' in sentence for sentence in refused)
               for _, _, refused in misspelt), misspelt
    assert book.read_bytes() == before


def test_an_amendment_needs_a_real_path(book):
    """An unknown path is a 422 naming it; a NEGATIVE path refuses rather than resolving from the
    end, which would quietly amend a different deal."""
    unknown = CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': '7', 'fields': {'Amount': 1.0}})
    negative = CLIENT.post('/book/deals', json={
        'action': 'amend', 'deal_path': '-1', 'fields': {'Amount': 1.0}})
    assert unknown.status_code == 422 and '7' in unknown.json()['detail']
    assert negative.status_code == 422
    assert json.loads(book.read_text())['Calc']['Deals']['Deals']['Children'][0]['Children'][0][
        'Instrument']['.Deal']['Amount'] == AMOUNT


def test_a_what_if_prices_the_candidate_and_writes_nothing(book):
    """The book plus a candidate priced off an in-memory copy, the file never moving. The
    candidate's value comes back through the ordinary result surface."""
    before = book.read_bytes()
    submitted = CLIENT.post('/book/price', content=dump({'deal': BOOKED}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()

    assert result['status'] == 'done'
    assert mtm(submitted['result_id'])['CF2'] == pytest.approx(
        BOOKED['Amount'] * SPOT * np.exp(-RATE * 2.0), rel=1e-3)
    assert book.read_bytes() == before


def test_a_failure_no_verb_refuses_answers_its_type_and_message(book, caplog):
    """A request the service has no refusal for - a candidate posted in the wire's `{".Deal":
    ...}` shape - answers 500 with the exception's type and message as its `detail` and `code`
    `error`, read through a client that does not raise what the server raised, and is logged with
    its traceback; the file never moves.

    Killing mutations: the handler removed, which answers the bare text `Internal Server Error`;
    the 500 answered without its `code`.
    """
    before = book.read_bytes()
    with caplog.at_level(logging.ERROR, logger='derivus.service'):
        answer = TestClient(service.app, raise_server_exceptions=False).post(
            '/book/price', content=dump({'deal': {'.Deal': BOOKED}}), headers=JSON)
    assert (answer.status_code, answer.json()) == (500, {
        'detail': "AttributeError: 'DeferredDeal' object has no attribute 'get'", 'code': 'error'})
    assert [record.exc_info[0] for record in caplog.records
            if record.name == 'derivus.service'] == [AttributeError]
    assert book.read_bytes() == before


def test_a_request_not_stating_what_its_verb_reads_is_refused_by_name(recorded, book):
    """A body that leaves out a key its verb reads, or states one the verb cannot read, answers a
    422 naming it with its kind - a credit curve's the field it refuses - never the bare key or a
    500, and nothing is written."""
    service.BOOK.read()
    recorded_before = book.read_bytes()
    asked = [CLIENT.post(route, json=body) for route, body in (
        ('/book/survival', {'counterparty': ['CPTY_A'], 'spread': 150.0}),
        ('/book/agreements', {'agreement': 'CSA-X', 'entity': ['LEI-A'], 'kind': 'ISDA',
                              'terms': {}}),
        ('/book/configure', {}), ('/paths', {}), ('/book/curve', {'curve': 'ZAR', 'rows': []}),
        ('/book/date', {}), ('/book/model', {'pair': 'USDZAR', 'family': 7}),
        ('/execute', {'Calc': {key: section for key, section in json.loads(dump(job()))[
            'Calc'].items() if key != 'Calculation'}}),
        ('/book/deals', {'action': 'amend', 'deal_path': '0/0'}))]
    stranger = "{} ['{}'] is no legal entity the record declares - it declares none: declare the " \
               'entity first'.format
    stated = '{!r} is not stated, and nothing is done without it'.format
    assert [(answer.status_code, answer.json()['code'], answer.json()['detail'])
            for answer in asked] == [(422, 'counterparty', stranger('counterparty', 'CPTY_A'))] + [
                (422, 'refused', detail) for detail in (stranger('entity', 'LEI-A'),
                stated('section'), stated('path_transform'), stated('currency'),
                stated('base_date'), '7 names no spot model this verb calibrates - '
                '7ModelParameters authors no quote block off a built surface. The model this book '
                "pins is 'LogVar2FJ'", stated('Calculation'),
                "no deal at path '0/0'")]
    assert book.read_bytes() == recorded_before


def test_a_calculation_override_is_judged_against_its_own_declarations(book):
    """An override is a dial of a declared calculation, so a field it does not declare - a base
    valuation's `Random_Seed` among them, its draws being `Quasi_Seed`'s - a value outside that
    field's menu - a blank among them, which overwrites the book's - and a date posted as a bare
    string each refuse 422 naming it, and the book still prices with the dials it does declare.

    KILLING MUTATIONS: the first two RAN, the value simply ignored, so a model asking for Greeks got
    a run with no gradient in it and no way to tell; a blank override read against nothing, under
    which it queues; the verb judging menus alone, under which the bare date queues and the run
    dies on it (`'str' object has no attribute 'strftime'`); the base valuation declaring
    `Random_Seed` again, under which the seed queues and the run ignores it.
    """
    unknown = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Nope': 1}}), headers=JSON)
    seeded = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Random_Seed': 1}}), headers=JSON)
    outside = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Greeks': 'Maybe'}}), headers=JSON)
    blank = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Greeks': ''}}), headers=JSON)
    bare = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Base_Date': '2029-01-01'}}), headers=JSON)
    declared = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Greeks': 'First'}}), headers=JSON)
    service.EXECUTOR.queue.join()

    assert unknown.status_code == 422 and 'BaseValuation declares no Nope' in unknown.json()[
        'detail']
    assert seeded.status_code == 422 and 'BaseValuation declares no Random_Seed' in seeded.json()[
        'detail']
    assert outside.status_code == 422
    assert outside.json()['detail'] == "Greeks is 'Maybe', not one of All, First, No"
    assert blank.json() == {'detail': 'Greeks is blank, not one of All, First, No',
                            'code': 'refused'}
    assert bare.status_code == 422 and bare.json()['detail'].startswith('Base_Date must be')
    assert declared.status_code == 200
    assert CLIENT.get('/results/{}'.format(
        declared.json()['result_id'])).json()['status'] == 'done'


def test_a_book_pointed_at_another_calendar_is_not_answered_from_the_diary_s_cache(tmp_path):
    """The diary compile reads the calendar the book names, so its cache is keyed by the calendar
    the book names as well as the deals and the calculation: the book pointed at a calendar with a
    holiday added moves the diary's etag and the diary is compiled anew.

    Killing mutation: the diary keyed by the deals and the calculation alone, which answers the
    old calendar's compile under the old etag.
    """
    def written(name, holidays):
        calendar = tmp_path / name
        calendar.write_text('<Calendars>\n  <Calendar Location="Testland" Weekends="Saturday '
                            'and Sunday" Holidays="{}"/>\n</Calendars>\n'.format(holidays))
        return str(calendar)

    document = json.loads(dump(job()))
    document['Calc']['CalendDataFile'] = written('calendars.xml', '')
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        before = CLIENT.get('/book/diary').json()['etag']
        document['Calc']['CalendDataFile'] = written('holidays.xml', '2025-01-01|New Year')
        path.write_text(json.dumps(document, indent=2), newline='\n')
        after = CLIENT.get('/book/diary').json()['etag']
    finally:
        service.BOOK = None
    assert before != after


def test_the_risk_is_kept_under_all_it_reads(book):
    """Nothing the engine reads is the clock, so the consolidated risk is kept under the hash of
    the whole `Calc`, which names the files it reads, worked by hand below, and a new day over an
    unmoved book is the same key.

    Killing mutation: the risk keyed beside today's date again, another key each day.
    """
    document = json.loads(book.read_text())
    assert CLIENT.get('/book/risk').json()['etag'] == derivus.content_hash(
        {'calc': document['Calc']})


def test_a_book_pointed_at_another_calendar_refits_the_quotes_the_risk_is_read_in(book, tmp_path):
    """The quote-space refit reads the calendar the book names, so it is kept under that calendar
    beside the market: the rand curve set up from its rows, its deposit and FRA paying on a
    calendar the book names, and the book pointed at a calendar with a holiday on each of their
    dates, the served book's risk is the one a book served afresh reads - the deposit's derivative
    moves from about 3,031 to 2,995 per unit of its quote.

    Killing mutation: the files the fit loaded dropped from its key, which reads the old
    calendar's fit.
    """
    assert set_up_curve().status_code == 200

    def written(name, days):
        calendar = tmp_path / name
        calendar.write_text('<Calendars>\n  <Calendar Location="Testland" Weekends="Saturday and '
                            'Sunday" Holidays="{}"/>\n</Calendars>\n'.format(
                                ', '.join(day + '|H' for day in days)))
        return str(calendar)

    def risk():
        answer = CLIENT.get('/book/risk')
        assert answer.status_code == 200, answer.text
        return answer.json()

    document = json.loads(book.read_text())
    points = document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices'][
        CURVE_BLOCK]['instrument']['Points']
    dated = {'DepositDeal': 'Payment_Calendars', 'FRADeal': 'Calendars'}
    for point in points:
        if point['DealType'] in dated:
            point['Deal'][dated[point['DealType']]] = 'Testland'
    document['Calc']['CalendDataFile'] = written('calendars.xml', [])
    book.write_text(json.dumps(document, indent=4), newline='\n')
    assert CLIENT.post('/book/market', json={'bootstrap': 'Yes'}).json()['written'] is True
    before = risk()

    document = json.loads(book.read_text())
    document['Calc']['CalendDataFile'] = written('holidays.xml', sorted({
        value['.Timestamp'][:10] for point in points if point['DealType'] in dated
        for value in point['Deal'].values()
        if isinstance(value, dict) and '.Timestamp' in value} - {str(BASE.date())}))
    book.write_text(json.dumps(document, indent=4), newline='\n')
    served = risk()
    service.BOOK = service.Book(str(book))
    fresh = risk()
    assert served['quotes'] == fresh['quotes'] != before['quotes']
    assert served['mtm'] == fresh['mtm'] != before['mtm']


def test_what_holds_trades_all_ignored_reads_as_an_empty_book(tmp_path):
    """WHAT HOLDS CHILDREN PRICES WHAT THEY PRICE (`schema.live_deals`). A cap on its optionlet
    list and a swaption on its legs, each with every child ignored, price nothing, so the
    consolidated risk of a book of either reads as an empty book's. A cap stated by its terms
    alone prices them, and a price swap whose bond is ignored still pays its strike, settling in
    its children's place (`Deal.settles_children`).

    Killing mutations: only netting sets and structures read as frames, under which the cap on its
    ignored list answers 422 (`stack expects a non-empty TensorList`); every type accepting
    children read as a frame, under which the cap stated by its terms reads as an empty book;
    `settles_children` not read, under which the price swap reads as an empty book.
    """
    import test_declared_defaults as defaults
    import trial_rates

    def risk(deal, ignored=False):
        job = defaults.book([deal] if deal else [])
        job['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(
            trial_rates.FACTORS)
        for node in job['Calc']['Deals']['Deals']['Children'][0].get('Children', ()) if ignored \
                else ():
            node['Ignore'] = 'True'
        path = tmp_path / 'risk.json'
        path.write_text(json.dumps(job, cls=CustomJsonEncoder, indent=2), newline='\n')
        service.BOOK = seed_book(path, indent=2)
        try:
            answer = CLIENT.get('/book/risk')
        finally:
            service.BOOK = None
        assert answer.status_code == 200, answer.text
        return {key: value for key, value in answer.json().items() if key not in ('as_of', 'etag')}

    empty = risk(None)
    assert empty['per_deal'] == [] and empty['mtm'] == 0.0
    swaption = next(deal for deal in trial_rates.DEALS if deal['Reference'] == 'SWPT_AMORT')
    for held in (trial_rates.optioned('CapDeal', 'HELD', 2.0), swaption):
        got = risk(held, ignored=True)
        assert got['per_deal'] == [] and got['mtm'] == 0.0, held['Reference']
    terms = next(deal for deal in defaults.BOOK if deal['Reference'] == 'CAP')
    swap = next(deal for deal in trial_rates.DEALS if deal['Reference'] == 'PRICE_SWAP')
    for deal, ignored in ((terms, False), (swap, True)):
        priced = risk(deal, ignored)
        assert [row['reference'] for row in priced['in_sets']] == [deal['Reference']]
        assert priced['mtm'] == priced['in_sets'][0]['value'] != 0.0


def test_a_saved_calculation_is_judged_as_a_run_reads_its_wire_tags(tmp_path, monkeypatch):
    """A saved block is judged as a run decodes it: a `Base_Date` posted as `{".Timestamp": ...}`,
    the form `/book` answers it in, is a date, while a tag naming nothing is refused by name.

    Killing mutation: the block judged as posted with its tags undecoded, which refuses the date.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    dated = {'Object': 'BaseValuation', 'Base_Date': {'.Timestamp': '2024-06-28'}}
    answer = CLIENT.post('/calculations', json={'name': 'dated', 'calculation': dated}).json()
    assert answer['written'] is True, answer
    junk = dict(dated, Base_Date={'.Nonsense': '2024-06-28'})
    answer = CLIENT.post('/calculations', json={'name': 'junk', 'calculation': junk}).json()
    assert answer['written'] is False and 'Base_Date' in answer['refused'][0], answer


def test_a_wire_tag_holding_what_it_does_not_read_is_refused_saying_what_it_holds(
        book, monkeypatch):
    """A `.Grid`, a `.Curve` and a `.Percent` holding what none of them reads are each refused by
    name, the sentence saying what the tag holds: a calculation saved holding one answers unwritten
    with that sentence, and a run of one a hand edit left in the desk's file is refused with it,
    the file and the book standing still.

    Killing mutation: the tags decoded bare (`config.decode_wire`), where the saves answer 500 and
    the runs 500 or the key a curve lacks named bare.
    """
    monkeypatch.setenv('DV_HOME', str(book.parent))
    malformed = {'grid': {'.Grid': {}}, 'curve': {'.Curve': {}}, 'percent': {'.Percent': None}}
    said = {'grid': 'a .Grid tag holds a list of periods, each one period or a pair of them, '
                    'not {}',
            'curve': 'a .Curve tag holds {"meta": [...], "data": [[point, value], ...]}, not {}',
            'percent': 'a .Percent tag holds a number of percent, not null'}
    before = book.read_bytes()
    saved = {name: CLIENT.post('/calculations', json={'name': name, 'calculation': {
        'Object': 'BaseValuation', 'Base_Date': tag}}).json() for name, tag in malformed.items()}

    assert saved == {name: {'written': False, 'name': name, 'refused': [said[name]]}
                     for name in malformed}
    assert not (book.parent / service.CALCULATIONS_FILE).exists()
    (book.parent / service.CALCULATIONS_FILE).write_text(json.dumps({'calculations': {
        name: {'Object': 'BaseValuation', 'Base_Date': tag} for name, tag in malformed.items()}}))
    ran = {name: CLIENT.post('/calculations/run', json={'name': name}) for name in malformed}

    assert {name: (answer.status_code, answer.json()['detail']) for name, answer in ran.items()} \
        == {name: (422, sentence) for name, sentence in said.items()}
    assert book.read_bytes() == before


def test_a_calculation_stating_no_currency_is_refused_by_validate():
    """`/validate` says what a job's `Calculation` block's own declarations say against it under
    `calculation`, and walks no factor for a block stating no `Currency`, the walk having no report
    currency to name; the skeleton stating one validates clean.

    KILLING MUTATIONS: the base valuation's `Currency` declared with a default again, which judges
    the block clean and walks it; the factor walk run on the refused block. Each dies on
    `KeyError: 'Currency'`.
    """
    skeleton = CLIENT.get('/schema/job').json()
    assert CLIENT.post('/validate', json=skeleton).json()['calculation'] == []

    del skeleton['Calc']['Calculation']['Currency']
    assert CLIENT.post('/validate', json=skeleton).json() == {
        'deals': {}, 'factors': [], 'calculation': ['Currency is required']}


def test_a_credit_monte_carlo_this_book_cannot_frame_refuses_before_it_draws(book):
    """A book with no `Price Models` gives a credit Monte Carlo nothing to simulate, and a book
    whose deals all matured gives it no grid to grow: each refuses naming which.

    KILLING MUTATION: `RuntimeError: cannot reshape tensor of 0 elements into shape [0, 16, -1]`
    for the first and `ValueError: max() iterable argument is empty` for the second - dying on the
    tensor with nothing said about the book.
    """
    submitted = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Object': 'CreditMonteCarlo'}}), headers=JSON).json()
    matured = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': {'Object': 'CreditMonteCarlo',
                                   'Base_Date': BASE + pd.DateOffset(years=5)}}),
        headers=JSON).json()
    service.EXECUTOR.queue.join()
    modelless = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    gridless = CLIENT.get('/results/{}'.format(matured['result_id'])).json()

    assert modelless['status'] == 'error'
    assert modelless['error'].startswith('no factor of this book has a model')
    assert gridless['status'] == 'error'
    assert gridless['error'].startswith('no deal of this book has a date after the base date')


def test_a_candidate_naming_market_data_the_book_lacks_is_refused(book):
    """The what-if validates its candidate before it queues, in the booking's own words.

    A candidate naming a curve the book has no block for LOADS and is then dropped by discovery, so
    unchecked it would queue a run that fails on `Deals Skipped: 1`. The same candidate on a curve
    the book carries queues and prices, which is what says the check reads the DELTA: a what-if is
    no more blocked by the book's own gaps than a booking is.

    Killing mutation: validate-before-write switched off, which writes a deal the book refuses.
    """
    candidate = dict(CASHFLOW, Reference='CF9', Amount=100_000.0)
    absent = CLIENT.post('/book/price', content=dump(
        {'deal': dict(candidate, Discount_Rate='ZAR-SWAP')}), headers=JSON)
    carried = CLIENT.post('/book/price', content=dump({'deal': candidate}), headers=JSON)
    service.EXECUTOR.queue.join()

    assert absent.status_code == 422
    assert absent.json()['detail'] == 'no market data for InterestRate.ZAR-SWAP'
    assert carried.status_code == 200
    assert mtm(carried.json()['result_id'])['CF9'] == pytest.approx(
        candidate['Amount'] * SPOT * np.exp(-RATE * 2.0), rel=1e-3)


def fx_vol_snapshot(pair='USDZAR'):
    """A snapshot through the Bloomberg package's own normalization - canned observations standing
    in for the terminal, everything downstream the real pipeline. One object, so the
    `/book/market` and `/book/bloomberg` gates tick the same numbers; `pair` is what a set-up
    fetches a surface for a second pair with."""
    from derivus_bloomberg import (FXQuoteSecurity, FXVolDefinition, RawBloombergObservation,
                                   normalize_fx_vol)
    raw = {('3M', 'ATM', None): 14.0, ('3M', 'RR', 0.25): -1.2, ('3M', 'BF', 0.25): 0.35,
           ('1Y', 'ATM', None): 15.0, ('1Y', 'RR', 0.25): -1.6, ('1Y', 'BF', 0.25): 0.45}
    definition = FXVolDefinition(
        pair=pair, surface_name=pair[:3] + '.' + pair[3:], currency=pair[:3],
        expiries={'3M': 0.25, '1Y': 1.0}, pillars=(0.25,),
        securities={coordinate: FXQuoteSecurity('{} {} {} {}'.format(pair, *coordinate))
                    for coordinate in raw})
    observations = [
        RawBloombergObservation(expiry, quote_type, pillar,
                                '{} {} {} {}'.format(pair, expiry, quote_type, pillar),
                                'PX_LAST', value)
        for (expiry, quote_type, pillar), value in raw.items()]
    return normalize_fx_vol(definition, observations, pd.Timestamp('2024-06-28 16:30'))


def fx_vol_quotes():
    """That snapshot as the `Market Prices` block a quote source posts to `/book/market`."""
    from derivus_bloomberg import to_market_prices_block
    return {'FXVolPrices.USD.ZAR': to_market_prices_block(fx_vol_snapshot())}


FX_OPTION = {'Object': 'FXOptionDeal', 'Reference': 'OPT1', 'Currency': 'USD',
             'Underlying_Currency': 'ZAR', 'Underlying_Amount': 1_000_000.0,
             'Strike_Price': SPOT, 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
             'Option_Style': 'European', 'Expiry_Date': BASE + pd.DateOffset(years=1),
             'Delivery_Date': BASE + pd.DateOffset(years=1), 'FX_Volatility': 'USD.ZAR', 'Discount_Rate': 'USD'}


def test_a_bloomberg_snapshot_reaches_a_solved_strike(tmp_path):
    """The practical loop end to end: canned Bloomberg observations normalized, `/book/market`
    installs and bootstraps the `FXVol` surface into the book file, `/book/solve` finds the strike
    at which an option on it marks at the target premium. The before/after validate pins the
    surface as load-bearing - the option is unpriceable until the tick lands."""
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(
        sections={'Bootstrapper Configuration': {'FXVol': {}}}))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        with_option = json.loads(dump(job(
            deals=(CASHFLOW, FX_OPTION),
            sections={'Bootstrapper Configuration': {'FXVol': {}}})))
        assert 'FXVol.USD.ZAR' in CLIENT.post('/validate', json=with_option).json()['factors']

        ticked = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                             headers=JSON).json()
        on_disk = json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

        assert ticked['written'] is True
        assert ticked['installed'] == ['FXVolPrices.USD.ZAR']
        assert 'FXVol.USD.ZAR' in ticked['new_factors']
        assert on_disk['Price Factors']['FXVol.USD.ZAR']['Surface_Type'] == 'Malz'
        assert 'FXVolPrices.USD.ZAR' in on_disk['Market Prices']

        target = 500_000.0
        submitted = CLIENT.post('/book/solve', content=dump({
            'deal': FX_OPTION, 'field': 'Strike_Price', 'target': target,
            'bounds': [12.0, 30.0]}), headers=JSON).json()
        service.EXECUTOR.queue.join()
        result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
        solved = result['stats']['Solved']

        assert result['status'] == 'done'
        assert 12.0 < solved['value'] < 30.0 and abs(solved['residual']) <= 0.01
        assert mtm(submitted['result_id'])['OPT1'] == pytest.approx(target, abs=0.01)
    finally:
        service.BOOK = None


def test_gamma_travels_the_served_path(tmp_path):
    """The SERVED second-order route (`test_base_valuation_gamma` owns the oracles): a what-if with
    `calculation_overrides` returns `Greeks_Second`, its cells are the in-process run's to the bit,
    the spot diagonal is a live positive gamma and the vanna cross carries real weight.

    Killing mutation: the summary shaping its first table alone.
    """
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(
        sections={'Bootstrapper Configuration': {'FXVol': {}}}))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}), headers=JSON)
        submitted = CLIENT.post('/book/price', content=dump({
            'deal': FX_OPTION, 'calculation_overrides': {'Greeks': 'All'}}), headers=JSON).json()
        service.EXECUTOR.queue.join()
        summary = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
        served = fetch(submitted['result_id'], 'Greeks_Second')

        # the other binding, over the identical document the what-if built
        document = json.loads(path.read_text())
        document['Calc']['Deals']['Deals']['Children'].append(
            {'Instrument': {'.Deal': json.loads(dump(FX_OPTION))}})
        document['Calc']['Calculation']['Greeks'] = 'All'
        _, out = in_process(document).run_job()
        frame = out['Results']['Greeks_Second']

        assert summary['status'] == 'done' and 'Greeks_Second' in summary['tables']
        assert (served['rows'], len(served['columns'])) == frame.shape
        for served_row, true_row in zip(served['data'], frame.values):
            assert served_row == pytest.approx(list(true_row), rel=1e-12)
        spot = [i for i, label in enumerate(served['index']) if 'FxRate.ZAR' in label][0]
        spot_col = [i for i, label in enumerate(served['columns']) if 'FxRate.ZAR' in label][0]
        assert served['data'][spot][spot_col] > 0, 'the spot diagonal is a real gamma'
        vanna = [abs(cell) for i, row in enumerate(served['data']) for j, cell in enumerate(row)
                 if i != j]
        assert max(vanna) > 0, 'the off-diagonal block is empty - crosses were dropped'
    finally:
        service.BOOK = None


def test_a_quote_update_may_move_only_the_numbers(book):
    """The structure guard: a re-post moving only `Quoted_Market_Value`/`Timestamp` updates; one
    moving a pillar refuses by name with the file untouched - a moved node is a new plan, never a
    tick.

    The stamp MOVES here because it is the one member of `schema.MARKET_QUOTE_VALUES` nothing else
    in the repo re-posts through the guard: a guard misspelling `Timestamp` otherwise passes 118
    tests across three files."""
    quotes = fx_vol_quotes()
    doc = json.loads(book.read_text())
    doc['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Bootstrapper Configuration'] = {'FXVol': {}}
    book.write_text(json.dumps(doc, indent=2), newline='\n')

    first = CLIENT.post('/book/market', content=dump({'quotes': quotes}), headers=JSON).json()
    assert first['installed'] == ['FXVolPrices.USD.ZAR']

    ticked = json.loads(dump(fx_vol_quotes()))
    later = json.loads(dump({'stamp': pd.Timestamp('2024-06-28 17:45')}))['stamp']
    for point in ticked['FXVolPrices.USD.ZAR']['instrument']['Points']:
        point['Timestamp'] = later
        if point['Quote_Type'] == 'ATM':
            point['Quoted_Market_Value'] += 0.01
    assert all(point['Timestamp'] != later for point in
               json.loads(dump(fx_vol_quotes()))['FXVolPrices.USD.ZAR']['instrument']['Points']), (
        'the stamp was posted back at the one it already carried')
    before = book.read_bytes()
    second = CLIENT.post('/book/market', content=dump({'quotes': ticked}), headers=JSON).json()
    assert second['updated'] == ['FXVolPrices.USD.ZAR'] and second['written'] is True

    moved = json.loads(dump(fx_vol_quotes()))
    for point in moved['FXVolPrices.USD.ZAR']['instrument']['Points']:
        point['Pillar'] = 0.1
    after_update = book.read_bytes()
    refused = CLIENT.post('/book/market', content=dump({'quotes': moved}), headers=JSON)
    assert refused.status_code == 422 and 'structure differs' in refused.json()['detail']
    assert book.read_bytes() == after_update != before


def test_a_two_way_ticks_beside_the_mid_and_a_moved_pillar_still_refuses(book):
    """The same guard with a two-way on the point: `Quoted_Bid`/`Quoted_Ask` are on the VALUE side
    of the line the mid is on, so a re-post moving bid, ask and mid together is a tick and the file
    takes it. A moved `Pillar` still refuses in the identical wording.

    The bootstrap runs on every one of these posts and builds its surface from
    `Quoted_Market_Value` alone, so a block carrying the sides ticks exactly as a mid-only one does.
    """
    quotes = json.loads(dump(fx_vol_quotes()))
    for point in quotes['FXVolPrices.USD.ZAR']['instrument']['Points']:
        point['Quoted_Bid'] = point['Quoted_Market_Value'] - 0.002
        point['Quoted_Ask'] = point['Quoted_Market_Value'] + 0.002
    doc = json.loads(book.read_text())
    doc['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Bootstrapper Configuration'] = {'FXVol': {}}
    book.write_text(json.dumps(doc, indent=2), newline='\n')

    installed = CLIENT.post('/book/market', content=dump({'quotes': quotes}), headers=JSON).json()
    assert installed['installed'] == ['FXVolPrices.USD.ZAR'] and installed['written'] is True

    ticked = json.loads(json.dumps(quotes))
    for point in ticked['FXVolPrices.USD.ZAR']['instrument']['Points']:
        if point['Quote_Type'] == 'ATM':
            point['Quoted_Market_Value'] += 0.01
            point['Quoted_Bid'] += 0.008
            point['Quoted_Ask'] += 0.012
    second = CLIENT.post('/book/market', content=dump({'quotes': ticked}), headers=JSON).json()
    on_disk = json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    atm = [point for point in on_disk['Market Prices'][
        'FXVolPrices.USD.ZAR']['instrument']['Points'] if point['Quote_Type'] == 'ATM']

    assert second['updated'] == ['FXVolPrices.USD.ZAR'] and second['written'] is True
    assert all(point['Quoted_Ask'] - point['Quoted_Bid'] == pytest.approx(0.008) for point in atm), (
        'the widened two-way did not reach the file')

    moved = json.loads(json.dumps(ticked))
    for point in moved['FXVolPrices.USD.ZAR']['instrument']['Points']:
        point['Pillar'] = 0.1
    before = book.read_bytes()
    refused = CLIENT.post('/book/market', content=dump({'quotes': moved}), headers=JSON)

    assert refused.status_code == 422 and 'structure differs' in refused.json()['detail']
    assert book.read_bytes() == before


def test_a_tick_says_written_where_it_writes_and_only_there(book):
    """A tick's `written` is the write: one moving nothing answers `written: false` with the file
    untouched, and a quote block installed with the bootstrap deferred lands and answers `written:
    true`.

    Killing mutation: the route answering `market_edit`'s own `written`, whose branch for a tick
    that bootstraps nothing states `True`, so `{}` says it wrote what it did not.
    """
    before = book.read_bytes()
    empty = CLIENT.post('/book/market', json={}).json()

    assert (empty['written'], empty['installed'], empty['updated']) == (False, [], [])
    assert book.read_bytes() == before

    deferred = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes(),
                                                         'bootstrap': 'No'}), headers=JSON).json()
    on_disk = json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

    assert (deferred['written'], deferred['installed']) == (True, ['FXVolPrices.USD.ZAR'])
    assert 'FXVolPrices.USD.ZAR' in on_disk['Market Prices']


def test_a_market_values_patch_reaches_the_file_and_a_structural_one_is_refused(book):
    """A spot tick lands in the file through the engine's own values seam; a structural key, a
    mistyped value and a name the market does not hold are refused by the engine's own raise, each
    in one sentence. The service adds no judgment."""
    ticked = CLIENT.post('/book/market', json={
        'patch': {'FxRate.ZAR': {'Spot': 19.25}}}).json()
    on_disk = json.loads(book.read_text())

    assert ticked['written'] is True and ticked['patched'] == ['FxRate.ZAR']
    assert on_disk['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Price Factors']['FxRate.ZAR']['Spot'] == 19.25

    before = book.read_bytes()
    structural = CLIENT.post('/book/market', json={
        'patch': {'FxRate.ZAR': {'Interest_Rate': 'GBP'}}})
    assert structural.status_code == 422
    assert book.read_bytes() == before

    # KILLING MUTATION: the patch was WRITTEN and the book's spot became the string 'high', which
    # every pricer then read as a number
    typed = CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 'high'}}})
    assert typed.status_code == 422
    assert typed.json()['detail'] == "FxRate.ZAR: Spot must be a number, not 'high'"
    assert book.read_bytes() == before

    # KILLING MUTATION: a number patched null read as nothing stated, which wrote the book's spot
    # as null for every pricer to read
    nulled = CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': None}}})
    assert (nulled.status_code, nulled.json()['detail']) == (
        422, 'FxRate.ZAR: Spot must be a number, not null')
    assert book.read_bytes() == before

    # KILLING MUTATION: `Context.patch_market` raising its sentence as a KeyError, which the
    # service read as a key nothing stated and wrapped in a second sentence
    unheld = CLIENT.post('/book/market', json={'patch': {'FxRate.CHF': {'Spot': 1.1}}})
    assert unheld.status_code == 422 and unheld.json()['detail'] == (
        'FxRate.CHF is neither a price factor nor a market price in this market, and a patch '
        'moves only the values of a block it holds')
    assert book.read_bytes() == before


def test_a_curve_patched_in_any_shape_but_its_rate_column_is_refused_saying_what_it_takes(book):
    """A curve's patch is its rate column, one number per knot its coordinates hold: the rand's
    two-knot curve patched with two numbers lands, and patched with a pair per knot, numbers
    spelled as text, too few or too many, a row keyed by its tenor, ragged rows, a whole tagged
    curve, a string, a number or null is refused saying what it takes, the file standing still.

    Killing mutation: a shaped field's patch judged as any other value (`schema.value_message`
    reading no `rows`), which writes the pairs as a curve of three columns and the text as a curve
    of strings, and answers the rest in the array library's words.
    """
    def patched(curve):
        return CLIENT.post('/book/market', json={'patch': {'InterestRate.ZAR': {'Curve': curve}}})

    before = book.read_bytes()
    wrong = [[[0.0, 0.03], [5.0, 0.03]], ['0.03', '0.03'], [0.03], [0.03] * 3, {'0.0': 0.03},
             [[0.0, 0.03], [5.0]], {'.Curve': {'meta': [], 'data': [[0.0, 0.03], [5.0, 0.03]]}},
             '3%', 0.03, None, [True, 0.03]]
    for curve in wrong:
        answer = patched(curve)
        assert (answer.status_code, answer.json()['detail']) == (422, (
            'InterestRate.ZAR: Curve is patched as its value column, 2 numbers - one for each row '
            'its coordinates hold - not {}'.format(reprlib.repr(curve)))), curve
    assert book.read_bytes() == before

    assert patched([0.03, 0.035]).json()['written'] is True
    assert json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Price Factors']['InterestRate.ZAR']['Curve'] == {
            '.Curve': {'meta': [], 'data': [[0.0, 0.03], [5.0, 0.035]]}}


#: A Hull-White block over a swaption surface the book does not carry: the family skips it and
#: writes no factor, which is a configured fit complaining with a block to fit.
UNFITTABLE = {'HullWhite2FactorModelPrices.ZAR': {'instrument': {'Swaption_Volatility': 'ZAR'}}}


def test_a_bootstrap_that_complains_writes_nothing(book):
    """A bootstrap that reports an ERROR refuses the WHOLE write with its own messages - the good
    half of the tick with it, because a book must never carry a market its bootstrap complained
    about. Both refusals, and the file untouched by either.

    THE COMPLAINT is a configured family that writes no factor: the USDZAR surface ticks in
    perfectly well and the Hull-White fit declared beside it is handed, in the same write, a block
    it cannot fit, so the run says so and the whole edit is dropped.

    THE ORPHAN is a block no configured family READS, which never reaches a bootstrapper at all -
    `Config.bootstrap` raises its refusal by name, with the families it does read, and the write
    answers it as it answers a complaint.

    Killing mutations: a bootstrap's ERROR left uncaptured, which writes a market the bootstrap
    complained about; a refusal the bootstrap raises left to the verb's catch-all, a 422.
    """
    doc = json.loads(book.read_text())
    doc['Calc']['MergeMarketData']['ExplicitMarketData'].update({
        'Bootstrapper Configuration': {'FXVol': {},
                                       'HullWhite2FactorModelParameters': {}}})
    book.write_text(json.dumps(doc, indent=2), newline='\n')
    before = book.read_bytes()

    outcome = CLIENT.post('/book/market', content=dump(
        {'quotes': dict(fx_vol_quotes(), **UNFITTABLE)}), headers=JSON).json()

    assert outcome['written'] is False
    assert any('wrote no' in message for message in outcome['refused'])
    assert book.read_bytes() == before

    ghost = {'GhostPrices.NOWHERE': {'instrument': {'Points': []}}}
    orphan = CLIENT.post('/book/market', content=dump({'quotes': ghost}), headers=JSON)

    assert orphan.status_code == 200 and orphan.json()['written'] is False
    said = '; '.join(orphan.json()['refused'])
    assert 'GhostPrices' in said, 'a refusal that does not name the block'
    assert 'FXVolPrices' in said, 'a refusal that does not say what is read'
    assert book.read_bytes() == before


def test_every_market_write_answers_a_refused_write_alike(recorded, book):
    """A WRITE THE BOOTSTRAP REFUSES IS AN ANSWER, alike on every verb that writes the market. On a
    book configuring a Hull-White fit beside a block it cannot fit, the market bootstrapped whole,
    the fit's entry set, a curve set up and the date moved each re-solve that block, a block no
    family reads is ticked and a credit curve discounts on a curve the market lacks: each answers
    200 `{written: false, refused}` in the bootstrap's words - the error it reported, the refusal
    it raised, the block it asked for - the book's bytes standing and no `market_written` filed. A
    request refused before the bootstrap is a 422: a structural patch here, and a seat the record
    does not grant at each of the five (`test_the_market_is_the_marking_seats_on_a_recorded_desk`).
    On the book without the fit the five land, each answering `written: true` and filing its
    trail, and a tick moving nothing answers `written: false` and files none.

    Killing mutations: one verb left raising a refused write as a 422; the landing not stating
    `written` on a write it did not make; a refusal the bootstrap raises left to the verb's
    catch-all, a 422.
    """
    from derivus_spine import SpineLog

    def trail():
        log = SpineLog(recorded)
        try:
            return [log.open_body(frame)['act'] for frame in log.frames()
                    if frame['event_type'] == 'market_written']
        finally:
            log.close()

    def posted(route, body):
        return CLIENT.post(route, content=dump(body), headers=JSON)

    assert posted('/book/entities', {'entity': 'CP_A', 'name': 'CP A'}).status_code == 200
    service.BOOK.read()
    clean = book.read_bytes()
    document = json.loads(clean)
    document['Calc']['MergeMarketData']['ExplicitMarketData'].update({
        'Bootstrapper Configuration': {'HullWhite2FactorModelParameters': {}},
        'Market Prices': UNFITTABLE})
    book.write_text(json.dumps(document, indent=4), newline='\n')
    before = book.read_bytes()
    credit = {'counterparty': 'CP_A', 'spread': 150.0, 'currency': 'USD', 'discount_rate': 'USD'}
    curve = {'curve': 'ZAR', 'currency': 'ZAR', 'rows': CURVE_ROWS}
    refused = [posted(route, body) for route, body in (
        ('/book/market', {'bootstrap': 'Yes'}),
        ('/book/configure', {'section': 'Bootstrapper Configuration',
                             'entry': 'HullWhite2FactorModelParameters', 'fields': {}}),
        ('/book/curve', curve), ('/book/date', {'base_date': '2024-07-01'}),
        ('/book/market', {'quotes': {'GhostPrices.NOWHERE': {'instrument': {'Points': []}}}}),
        ('/book/survival', dict(credit, discount_rate='NOSUCH')))]

    assert [(answer.status_code, answer.json()['written']) for answer in refused] == [
        (200, False)] * 6, [answer.text for answer in refused]
    assert [answer.json()['refused'] for answer in refused[:4]] == [[
        'Bootstrapper HullWhite2FactorModelParameters wrote no HullWhite2FactorModelParameters.* '
        'price factor - check the Market Prices section']] * 4
    assert refused[4].json()['refused'][0].startswith('Market Prices carries GhostPrices')
    assert refused[5].json()['refused'] == [
        'the bootstrap asked for InterestRate.NOSUCH and this market does not carry it']
    structural = posted('/book/market', {'patch': {'FxRate.ZAR': {'Interest_Rate': 'GBP'}}})
    assert structural.status_code == 422, structural.text
    assert book.read_bytes() == before and trail() == []

    book.write_bytes(clean)
    landed = [posted(route, body) for route, body in (
        ('/book/curve', curve),
        ('/book/configure', {'section': 'Price Factor Interpolation', 'entry': 'InterestRate',
                             'fields': {'method': 'Linear'}}),
        ('/book/survival', credit), ('/book/date', {'base_date': '2024-07-01'}),
        ('/book/market', {'patch': {'FxRate.ZAR': {'Spot': 19.0}}}))]
    standing = book.read_bytes()
    nothing = posted('/book/market', {})

    assert [(answer.status_code, answer.json()['written']) for answer in landed] == [
        (200, True)] * 5, [answer.text for answer in landed]
    assert (nothing.status_code, nothing.json()['written']) == (200, False)
    assert book.read_bytes() == standing
    assert trail() == []


def configured_book(path, entries):
    """A live book carrying the USDZAR smile as a quote block that states NO `Grid_Tolerance`, so
    the SECTION's own dial is what the surface is refined to, plus the entries the gate configures.
    The Bloomberg emitter writes that field into every block it emits, which is what a section dial
    is read over, so the gate drops it rather than authoring a second smile."""
    quotes = json.loads(dump(fx_vol_quotes()))
    del quotes['FXVolPrices.USD.ZAR']['instrument']['Grid_Tolerance']
    service.BOOK = seed_book(path, job(sections={
        'Bootstrapper Configuration': entries, 'Market Prices': quotes}), indent=2)


def surface_nodes(path):
    """How many (moneyness, expiry, vol) rows the written `FXVol` surface carries - what
    `Grid_Tolerance` SIZES, and the only thing on the file that moves when it does."""
    surface = json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Price Factors'].get('FXVol.USD.ZAR')
    return surface and len(surface['Surface']['.Curve']['data'])


def test_a_configured_dial_re_bootstraps_the_factor_it_sizes(tmp_path):
    """The write half of `/book/configure`: a dial merged into the family's entry, the market
    re-bootstrapped in the same atomic write, and the answer naming what moved.

    `Grid_Tolerance` sizes the log-moneyness grid the FX surface is refined to, so it is the one
    dial whose effect is countable on the file, and it lands in the one entry the book keys `FXVol`.
    A family the book carries no quotes for writes no price factor and refuses in the bootstrap's
    own words, the file untouched.

    Killing mutation: the verb's own check dropped, which writes an entry nothing fits now that the
    bootstrap passes over a family with no quote block.
    """
    path = tmp_path / 'book.json'
    configured_book(path, {'FXVol': {}})
    try:
        fine = CLIENT.post('/book/configure', json={
            'section': 'Bootstrapper Configuration', 'entry': 'FXVol',
            'fields': {'Grid_Tolerance': 1e-4}}).json()

        assert fine['written'] is True and fine['entry'] == 'FXVol'
        assert fine['rewrote'] == ['FXVol.USD.ZAR'], 'the re-bootstrap did not reach the surface'
        assert fine['dials'] == {'Prices': 'FXVol', 'Grid_Tolerance': 1e-4}
        refined = surface_nodes(path)

        coarse = CLIENT.post('/book/configure', json={
            'section': 'Bootstrapper Configuration', 'entry': 'FXVol',
            'fields': {'Grid_Tolerance': 0.5}}).json()

        assert coarse['rewrote'] == ['FXVol.USD.ZAR']
        assert surface_nodes(path) < refined, (
            'a tenfold looser tolerance refined the same grid - the dial did not reach the fit')
        assert json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
            'Bootstrapper Configuration'] == {'FXVol': {'Prices': 'FXVol', 'Grid_Tolerance': 0.5}}

        before = path.read_bytes()
        unquoted = CLIENT.post('/book/configure', json={
            'section': 'Bootstrapper Configuration', 'entry': 'HullWhite2FactorModelParameters',
            'fields': {}}).json()
        assert unquoted['written'] is False and unquoted['refused'] == [
            'Bootstrapper HullWhite2FactorModelParameters wrote no '
            'HullWhite2FactorModelParameters.* price factor - check the Market Prices section']
        assert path.read_bytes() == before
    finally:
        service.BOOK = None


def test_a_malformed_dial_refuses_by_name_before_a_quote_is_read(tmp_path):
    """Constructing the family IS the validation, which is why the refusal is the family's own
    sentence and not the bootstrap's: `Sigma_L_Bounds` reversed is refused at construction, before
    a quote is read, and the file is untouched - entry and all, the entry being created only if
    what it says builds."""
    path = tmp_path / 'book.json'
    configured_book(path, {'FXVol': {}})
    try:
        before = path.read_bytes()
        refused = CLIENT.post('/book/configure', json={
            'section': 'Bootstrapper Configuration', 'entry': 'LogVar2FJModelParameters',
            'fields': {'Sigma_L_Bounds': '2.0,0.3'}})

        assert refused.status_code == 422
        assert refused.json()['detail'].startswith('Sigma_L_Bounds'), (
            'the refusal is the bootstrap\'s, so a quote was read before the dial was judged')
        assert 'lower < upper' in refused.json()['detail']
        assert path.read_bytes() == before

        # KILLING MUTATION: `could not convert string to float: 'tight'` out of the cast, naming
        # neither the dial nor the entry it was posted to
        typed = CLIENT.post('/book/configure', json={
            'section': 'Bootstrapper Configuration', 'entry': 'InterestRate',
            'fields': {'Tol': 'tight'}})
        assert typed.status_code == 422
        assert typed.json()['detail'].endswith("Tol must be a number, not 'tight'")
        assert path.read_bytes() == before
    finally:
        service.BOOK = None


def test_an_interpolation_the_engine_routes_nowhere_refuses_by_name(tmp_path):
    """The second section, keyed by the routed factor TYPE: `method` is what every factor of it is
    built with, and an `id` names ONE factor to carry a scheme of its own - a `modelfilters` rule
    the engine's own `ModelParams.search` resolves AHEAD of the default, which is what lets two
    curves be built two ways. A blank method clears the rule. A type nothing routes and a method
    nothing implements are both refused by name, because neither raises anywhere downstream - the
    factor is silently interpolated the default way instead.

    Killing mutations: the rule written into `modeldefaults` beside the type's own method, which
    `search` then answers for every curve; a blank method leaving the rule standing, which is a
    curve no screen can put back onto the default; an entry stating neither, which would write an
    empty rule nothing resolves.
    """
    path = tmp_path / 'book.json'
    configured_book(path, {'FXVol': {}})
    try:
        written = CLIENT.post('/book/configure', json={
            'section': 'Price Factor Interpolation', 'entry': 'InterestRate',
            'fields': {'method': 'HermiteRT'}}).json()
        ruled = CLIENT.post('/book/configure', json={
            'section': 'Price Factor Interpolation', 'entry': 'InterestRate',
            'fields': {'id': 'ZAR-ZARONIA', 'method': 'LinearRT'}}).json()

        assert written['written'] is True and written['dials'] == {'method': 'HermiteRT',
                                                                   'rules': {}}
        assert ruled['dials'] == {'method': 'HermiteRT', 'rules': {'ZAR-ZARONIA': 'LinearRT'}}
        document = json.loads(path.read_text())
        assert document['Calc']['MergeMarketData']['ExplicitMarketData'][
            'Price Factor Interpolation'] == {'.ModelParams': {
                'modeldefaults': {'InterestRate': 'HermiteRT'},
                'modelfilters': {'InterestRate': [[['id', 'ZAR-ZARONIA'], 'LinearRT']]}}}
        section = in_process(document).current_cfg.params['Price Factor Interpolation']
        assert section.search(utils.Factor('InterestRate', ('ZAR',)), {}, True) == 'HermiteRT'
        assert section.search(
            utils.Factor('InterestRate', ('ZAR-ZARONIA',)), {}, True) == 'LinearRT'

        cleared = CLIENT.post('/book/configure', json={
            'section': 'Price Factor Interpolation', 'entry': 'InterestRate',
            'fields': {'id': 'ZAR-ZARONIA'}}).json()
        assert cleared['dials'] == {'method': 'HermiteRT', 'rules': {}}
        assert json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
            'Price Factor Interpolation']['.ModelParams']['modelfilters'] == {}

        before = path.read_bytes()
        for entry, fields, named in (('FxRate', {'method': 'HermiteRT'}, 'FxRate'),
                                     ('InterestRate', {'method': 'Cubic'}, 'Cubic'),
                                     ('InterestRate', {'id': 'ZAR', 'method': 'Cubic'}, 'Cubic'),
                                     ('InterestRate', {}, 'id')):
            refused = CLIENT.post('/book/configure', json={
                'section': 'Price Factor Interpolation', 'entry': entry, 'fields': fields})
            assert refused.status_code == 422 and named in refused.json()['detail']
            assert 'InterestRate' in refused.json()['detail'], 'a refusal naming no menu'
        assert path.read_bytes() == before
    finally:
        service.BOOK = None


#: A ZAR curve as a desk states it: a 3M JIBAR deposit at the front, a FRA beside it and the swap
#: strip beyond, each row naming the security it is quoted off. The LEVELS are invented and only
#: have to be plausibly shaped - what is asserted is the authoring, never the market.
CURVE_ROWS = [{'tenor': '3M', 'security': 'JIBA3M Index', 'quote': 7.41},
              {'tenor': '1Mx4M', 'security': 'SAFR0AD Curncy', 'quote': 7.35},
              {'tenor': '1Y', 'security': 'SASW1 BGN Curncy', 'quote': 7.62},
              {'tenor': '2Y', 'security': 'SASW2 BGN Curncy', 'quote': 7.94},
              {'tenor': '5Y', 'security': 'SASW5 BGN Curncy', 'quote': 8.55},
              {'tenor': '10Y', 'security': 'SASW10 BGN Curncy', 'quote': 8.83}]

CURVE_BLOCK = 'InterestRatePrices.ZAR'

#: A second curve for the gates that need two on one book: the seed's USD entry is an overnight
#: front and an OIS strip, and every row here is quoted BY HAND, so no terminal is in the picture.
USD_ROWS = [{'tenor': 'ON', 'quote': 5.33}, {'tenor': '1Y', 'quote': 5.05},
            {'tenor': '2Y', 'quote': 4.55}, {'tenor': '5Y', 'quote': 4.05}]


def set_up_curve(rows=None, **request):
    return CLIENT.post('/book/curve', content=dump(dict(
        {'curve': 'ZAR', 'currency': 'ZAR', 'rows': CURVE_ROWS if rows is None else rows},
        **request)), headers=JSON)


def curve_block(path, curve='ZAR'):
    return json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Market Prices']['InterestRatePrices.{}'.format(curve)]['instrument']


def par_residuals(path, curve='ZAR', interp=None):
    """Every benchmark of the written block repriced off the curve the bootstrap solved, AS OF THE
    DAY THE BOOK IS DATED - the par vector, which is zero iff the knot grid is square and the dates
    the emitter rolled are the ones the solve used. A million of notional, so 1e-6 is a thousandth
    of a basis point of principal.

    Read under the book's OWN `Price Factor Interpolation` unless `interp` names another, so a
    curve solved under one scheme and read under a second says so in the residual."""
    import copy

    import torch
    from derivus.bootstrappers import BenchmarkInstruments, author_quote
    from derivus.instruments import deal_node
    from derivus.schema import completed
    from derivus.config import Config, ModelParams

    market = Config().read_json(str(path))['Calc']['MergeMarketData']['ExplicitMarketData']
    block = market['Market Prices']['InterestRatePrices.{}'.format(curve)]['instrument']
    nodes = []
    for point in block['Points']:
        if point['Use'] != 'Yes':      # a held-out row was not solved for and never reprices
            continue
        # `completed` because a quote WRITER reads the block's conventions and a benchmark states
        # only what differs from its declaration - the same seam `quote_nodes` builds through
        deal = completed(dict(copy.deepcopy(point['Deal']), Object=point['DealType']))
        author_quote(deal, point['Quoted_Market_Value'], curve, point['Quote_Type'])
        nodes.append(deal_node(deal, {}))
    return BenchmarkInstruments(
        nodes, market['Price Factors'],
        interp or market.get('Price Factor Interpolation') or ModelParams(),
        market['System Parameters']['Base_Date'], block['Currency'], {}, [],
        torch.device('cpu'))({}).detach().numpy()


def test_a_curve_set_up_from_its_rows_solves_at_par(book):
    """THE VERB IS THE AUTHORING ACT. A desk states a tenor, the security it is quoted off and a
    number; the block is authored from the seed's conventions for that curve, the `InterestRate`
    bootstrapper entry is added because this book configures none, and the whole market is
    re-bootstrapped in ONE write - so the file carries the solved curve and the block that made it.

    THE BLOCK IS THE CURVE'S DEFINITION, so the conventions ride beside the quotes and every row
    carries its tenor and its security; and EVERY BENCHMARK REPRICES AT PAR off what the run wrote,
    which is what says the knot grid is square and the rolled dates are the ones that were solved.
    """
    answer = set_up_curve()
    outcome = answer.json()
    market = json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    block = curve_block(book)

    assert answer.status_code == 200, outcome
    assert outcome['written'] is True and outcome['block'] == CURVE_BLOCK
    assert outcome['knots'] == [row['tenor'] for row in CURVE_ROWS]
    assert outcome['rewrote'] == ['InterestRate.ZAR']
    assert market['Bootstrapper Configuration']['InterestRate']['Prices'] == 'InterestRate'
    assert 'Price Factor Interpolation' not in market, 'a curve stating no scheme wrote a section'
    assert block['Spot_Days'] == 0 and block['Compounding'] == 'None'
    assert block['Fixed_Frequency'] == {'.DateOffset': '3M'} and block['Day_Count'] == 'ACT_365'
    assert [row['Tenor'] for row in block['Points']] == [row['tenor'] for row in CURVE_ROWS]
    assert [row['Security'] for row in block['Points']] == [row['security'] for row in CURVE_ROWS]
    # the shape of each row came off its own TENOR - nothing in the request said `deposit`
    assert [row['DealType'] for row in block['Points']] == [
        'DepositDeal', 'FRADeal'] + ['SwapInterestDeal'] * 4
    assert abs(par_residuals(book)).max() < 1e-6, 'a benchmark the solved curve does not reprice'


def test_a_block_authored_again_is_installed_as_every_market_verb_installs_one(book):
    """A block a verb authors again in place of the one standing is installed, whichever verb
    authors it: the curve set up again with a benchmark held out re-authors its block and lists it
    `installed`, as a credit curve written again does, and nothing lists either `updated`.

    Killing mutation: the curve edit installing its re-authored block ahead of the market edit
    rather than naming it `authored` to it, which then reads it standing and lists it `updated`.
    """
    assert set_up_curve().json()['installed'] == [CURVE_BLOCK]
    again = set_up_curve(rows=[dict(row, use='No') if row['tenor'] == '5Y' else row
                               for row in CURVE_ROWS]).json()
    assert CLIENT.post('/book/entities', json={'entity': 'CPTY_A', 'name': 'CPTY_A'}).status_code == 200
    credit = [CLIENT.post('/book/survival', json={'counterparty': 'CPTY_A', 'spread': spread,
                                                  'currency': 'USD', 'discount_rate': 'USD'}).json()
              for spread in (150.0, 120.0)]

    assert (again['reauthored'], again['installed'], again['updated']) == (
        [CURVE_BLOCK], [CURVE_BLOCK], [])
    assert [(answer['installed'], answer['updated']) for answer in credit] == [
        (['SurvivalProbPrices.CPTY_A'], [])] * 2


def test_a_curve_states_its_own_interpolation_and_the_read_verb_resolves_it(book):
    """A CURVE'S SCHEME IS A RULE IN `Price Factor Interpolation`, not a field of its block. The
    verb writes the rule in the same atomic write as the block and BEFORE the bootstrap, so the
    curve is SOLVED under what it will be read under; a second curve set up beside it with no
    scheme takes the routed type's own. The read verb resolves both the way `construct_factor`
    does and says which of the two answered.

    MEASURED, on a million of notional: the ZAR strip solved under its HermiteRT rule reprices its
    own benchmarks to **5.82e-11** and, read under the Linear default instead, to **690.14** - the
    swap rows, whose every coupon reads the curve between the knots the ladder carries.

    Killing mutations: the rule written after the bootstrap, which leaves the curve fitted under
    the default and off par by that second number; the read verb answering the type default alone,
    which cannot tell the two curves apart; a blank `interpolation` leaving the rule standing.
    """
    from derivus.config import ModelParams

    assert set_up_curve(interpolation='HermiteRT').status_code == 200
    # read before the USD set-up, whose whole-market solve re-fits ZAR under the rule standing
    assert abs(par_residuals(book)).max() < 1e-6, 'the rule was not what the curve was solved under'
    assert abs(par_residuals(book, interp=ModelParams())).max() > 1e-4
    assert set_up_curve(rows=USD_ROWS, curve='USD', currency='USD').status_code == 200
    market = json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    answer = CLIENT.get('/book/curve').json()['curves']

    assert market['Price Factor Interpolation']['.ModelParams'] == {
        'modeldefaults': {}, 'modelfilters': {'InterestRate': [[['id', 'ZAR'], 'HermiteRT']]}}
    assert (answer[CURVE_BLOCK]['interpolation'],
            answer[CURVE_BLOCK]['interpolation_source']) == ('HermiteRT', 'curve')
    assert answer[CURVE_BLOCK]['conventions']['interpolation'] == 'HermiteRT'
    assert (answer['InterestRatePrices.USD']['interpolation'],
            answer['InterestRatePrices.USD']['interpolation_source']) == ('Linear', 'default')

    # the rows re-stated with nothing said about the scheme: the rule stands (killing mutation: an
    # absent field read as a blank one, which clears the rule under every re-statement)
    assert set_up_curve().status_code == 200
    standing = CLIENT.get('/book/curve', params={'curve': 'ZAR'}).json()['curves'][CURVE_BLOCK]
    assert (standing['interpolation'], standing['interpolation_source']) == ('HermiteRT', 'curve')

    assert set_up_curve(interpolation='').status_code == 200
    assert json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Price Factor Interpolation']['.ModelParams']['modelfilters'] == {}
    cleared = CLIENT.get('/book/curve', params={'curve': 'ZAR'}).json()['curves'][CURVE_BLOCK]
    assert (cleared['interpolation'], cleared['interpolation_source']) == ('Linear', 'default')


def test_the_status_verb_says_what_the_desk_is_set_up_with(book, tmp_path, monkeypatch):
    """The read a client opens with, composed out of the readers beside it: the book's date and
    currency, what it holds, every curve with the knots it solved on, the latest print its rows
    carry and any benchmark held out, and what this workstation could fetch if asked. The book's
    two curves are price factors no quote block solved, so each is listed by name with no knots
    until its rows are set up.

    `DV_HOME` is the gate's own tmp, so `provisioned` and the XVA rows are this book's and not
    the workstation's, and `blpapi` does not import (`None` in `sys.modules`) - no session is opened
    either way, the import being the whole question.

    Killing mutations: `held_out` partitioning on the rows in USE, which the read-back block
    carries either way so only the split says which; `terminal.present` reading anything but this
    workstation's own import, which the absent module then does not move; the curves read off the
    quote blocks alone, which lists none on a book that prices on two.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    monkeypatch.setitem(sys.modules, 'blpapi', None)
    bare = CLIENT.get('/book/status').json()

    assert set(bare) == {'etag', 'base_date', 'base_currency', 'calculation', 'deals',
                         'netting_sets', 'curves', 'surfaces', 'models', 'xva', 'spine',
                         'terminal'}
    assert isinstance(bare['spine'], dict) and bare['spine']['head_lsn'] > 0
    assert bare['base_date'] == '2024-06-28' and bare['base_currency'] == 'USD'
    assert {key: bare['calculation'][key] for key in ('Object', 'Currency', 'paths')} == {
        'Object': 'BaseValuation', 'Currency': 'USD', 'paths': 1}
    # a served book whose count cannot price a simulated deal is NAMED, with the field, the number
    # the declaration states and where a desk sets it - never healed behind the desk
    assert 'MCMC_Simulations is 1' in bare['calculation']['paths_note']
    assert '{:,}'.format(structures.declared_paths()) in bare['calculation']['paths_note']
    assert 'marks on its own' in bare['calculation']['paths_note']
    assert structures.thin_paths({}) is None, 'a book stating nothing takes the declaration'
    assert structures.thin_paths(
        {'MCMC_Simulations': structures.declared_paths()}) is None
    assert (bare['deals'], bare['netting_sets']) == (1, [DEFAULT_SET])
    unquoted = [{'curve': name, 'currency': name, 'snapped': '', 'interpolation': 'Linear',
                 'knots': [], 'held_out': []} for name in ('USD', 'ZAR')]
    assert (bare['curves'], bare['surfaces'], bare['models'], bare['xva']) == (
        unquoted, [], [], [{'reference': DEFAULT_SET, 'status': 'never run', 'as_of': None,
                            'cva': None, 'fva': None, 'moved': None}])
    assert bare['terminal'] == {'present': False, 'ticking': None, 'provisioned': False}
    assert bare['etag'] == CLIENT.get('/book').json()['etag']

    held = [dict(row, use='No') if row['tenor'] == '10Y' else row for row in CURVE_ROWS]
    assert set_up_curve(held).status_code == 200
    status = CLIENT.get('/book/status').json()

    assert status['curves'] == [unquoted[0], {
        'curve': 'ZAR', 'currency': 'ZAR', 'snapped': '2024-06-28', 'interpolation': 'Linear',
        'knots': [row['tenor'] for row in CURVE_ROWS[:-1]], 'held_out': ['10Y']}]


def test_the_status_says_the_market_s_day_and_the_day_the_book_is_valued_as_of(tmp_path,
                                                                               monkeypatch):
    """A BOOK CARRIES TWO DAYS AND THE STATUS SAYS BOTH. A book whose market is dated 28 June 2024
    and whose calculation values it as of 1 July answers `base_date` 2024-06-28, the market's, and
    `calculation.Base_Date` 2024-07-01; moved by the date verb to 30 September, it answers that day
    for both.

    Killing mutation: the calculation's day read off the market's, which answers 2024-06-28 for a
    book valued as of 1 July.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(Base_Date=pd.Timestamp('2024-07-01')))),
                               indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)

    def days():
        status = CLIENT.get('/book/status').json()
        return status['base_date'], status['calculation']['Base_Date']

    try:
        assert days() == ('2024-06-28', '2024-07-01')
        assert CLIENT.post('/book/date', json={'base_date': '2024-09-30'}).json()['written']
        assert days() == ('2024-09-30', '2024-09-30')
    finally:
        service.BOOK = None


def test_the_status_counts_the_trades_a_book_holds(tmp_path, monkeypatch):
    """`deals` is the trades the file holds: the root's cashflow, and a client's structure of two
    legs counted once with its legs - six nodes, one of them an empty set, two trades by hand.

    Killing mutation: every node of the tree counted, which reads 6.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    legs = [dict(CASHFLOW, Reference='LEG-A'), dict(BOOKED, Reference='LEG-B')]
    structure = {'Instrument': {'.Deal': {'Object': 'StructuredDeal', 'Reference': 'ST1',
                                          'Currency': 'USD', 'Net_Cashflows': 'No'}},
                 'Children': [{'Instrument': {'.Deal': leg}} for leg in legs]}
    client = netting_set('CLIENT_A', 'CPTY_A', [])
    client['Children'].append(structure)
    document = job()
    document['Calc']['Deals']['Deals']['Children'] += [client, netting_set('EMPTY', 'CPTY_B', [])]
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(document)), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        status = CLIENT.get('/book/status').json()
        assert len(list(service.walk_job_deals(json.loads(path.read_text())))) == 6
        assert (status['deals'], status['netting_sets']) == (2, ['CLIENT_A', DEFAULT_SET, 'EMPTY'])
    finally:
        service.BOOK = None


def poll_kept(read, key):
    """What the served book keeps for the poll `read` under `key`, None where it keeps another
    key or nothing (`service.polled`)."""
    held, answer = service.BOOK.polls.get(read, (None, None))
    return answer if held == key else None


def done_row(**columns):
    """A done XVA row carrying every column a run files, `columns` stated and the rest null."""
    return dict(dict.fromkeys(service.XVA_COLUMNS + ('profile', 'missing')), status='done',
                **columns)


def test_a_status_poll_with_nothing_moved_is_a_lookup_and_all_it_reads_is_in_its_key(file_book):
    """`GET /book/status` is kept on the book under `poll_key`, worked by hand: the text's hash,
    the book it names, the XVA file with its stamp - none yet - no record on a desk keeping none,
    and today. A file the book names is read-only, so its name in the text is its content and the
    key reads no file. A second poll is answered what the first was kept as, its `terminal` read
    beside it. Each thing the answer reads is in that key, so moving it is a new answer: the book
    pointed at another market data file a day on; a row landing in the XVA file; and an edit of
    the book. An XVA file inside a clock tick of its last write has no stamp, and a poll over it
    keeps nothing.

    Killing mutations: an answer never kept, where the lookup finds none; the etag left out of the
    key, where the book pointed at another file still reads 2024-06-28; the XVA file's stamp left
    out, where its row never shows; the day left out, where the key by hand has one part more; the
    tick not waited for, where a file written this instant is stamped.
    """
    book, market = file_book

    def status():
        return CLIENT.get('/book/status').json()

    def rested(path):
        """`path` stamped a minute ago, as a file nothing is still writing."""
        stamp = time.time_ns() - 60_000_000_000
        os.utime(path, ns=(stamp, stamp))

    xva = service.xva_path()
    key = service.poll_key(service.BOOK, xva)
    assert key == (derivus.content_hash(book.read_text()), 'service', ((xva, ()),),
                   spine.platter(), datetime.date.today().isoformat())
    first = status()
    kept = poll_kept('status', key)
    assert kept == {name: value for name, value in first.items() if name != 'terminal'}
    assert status() == first and poll_kept('status', key) is kept
    assert first['base_date'] == '2024-06-28'

    text = market.read_text()
    assert text.count('"Base_Date": {".Timestamp": "2024-06-28') == 1
    other = market.with_name('other.json')
    other.write_text(text.replace('"Base_Date": {".Timestamp": "2024-06-28',
                                  '"Base_Date": {".Timestamp": "2024-06-29'))
    document = json.loads(book.read_text())
    document['Calc']['MergeMarketData']['MarketDataFile'] = str(other)
    book.write_text(json.dumps(document, indent=2), newline='\n')
    assert status()['base_date'] == '2024-06-29'

    service.write_row('GONE', done_row(cva=1.5))
    rested(xva)
    assert [(row['reference'], row['cva']) for row in status()['xva']] == [
        (DEFAULT_SET, None), ('GONE', 1.5)]
    assert service.poll_key(service.BOOK, xva)[2] == ((xva, (
        os.stat(xva).st_mtime_ns, os.stat(xva).st_size)),)

    amended = CLIENT.post('/book/deals', json={'action': 'amend', 'deal_path': '0/0',
                                               'fields': {'Amount': 2e6}}).json()
    assert amended['written'] is True and status()['etag'] == amended['etag'] != first['etag']

    standing = service.BOOK.polls['status']
    now = time.time_ns()
    os.utime(xva, ns=(now + 1_000_000_000, now + 1_000_000_000))
    assert service.settled(xva) is None and service.poll_key(service.BOOK, xva) is None
    assert status()['etag'] == amended['etag'] and service.BOOK.polls['status'] is standing


def test_an_xva_poll_with_nothing_moved_is_a_lookup_and_a_row_landing_is_read_at_once(file_book):
    """`GET /book/xva` keeps its rows, its funding and its limits on the book under `poll_key` over
    the stamps of the XVA file and the desk's vocabulary, so a second poll with nothing moved is
    answered off what the first kept and the file is not parsed: a row restated with the file's
    size and modified time held reads as kept. Each set's `recalc` is read beside the kept rows. A
    row landing in the file moves the key and is read at the next poll.

    Killing mutation: the rows read off the file on every poll, outside the key, which reads the
    restated row on the poll a lookup answers.
    """
    xva = service.xva_path()

    def rested():
        stamp = time.time_ns() - 60_000_000_000
        os.utime(xva, ns=(stamp, stamp))
        return stamp

    def cva():
        return {entry['reference']: entry['cva'] for entry in CLIENT.get('/book/xva').json()['sets']}

    def kept():
        return poll_kept('xva', service.poll_key(service.BOOK, xva, *service.vocabulary_files()))

    service.write_row('GONE', done_row(cva=1.5))
    stamp = rested()
    assert kept() is None and cva()['GONE'] == 1.5
    view = kept()
    assert [entry['reference'] for entry in view['sets']][-1] == 'GONE'
    assert cva()['GONE'] == 1.5 and kept() is view

    text = open(xva, encoding='utf-8').read()
    with open(xva, 'w', encoding='utf-8', newline='') as handle:
        handle.write(text.replace('"cva": 1.5', '"cva": 2.5'))
    os.utime(xva, ns=(stamp, stamp))
    assert cva()['GONE'] == 1.5, 'a poll with nothing moved parsed the XVA file'

    service.write_row('MORE', done_row(cva=0.5))
    rested()
    assert kept() is None and {name: cva()[name] for name in ('GONE', 'MORE')} == {
        'GONE': 2.5, 'MORE': 0.5}


def test_the_curve_verb_refuses_by_name_and_the_file_stands_still(book, monkeypatch):
    """THREE REFUSALS, each naming the thing to fix, each writing nothing.

    An unquoted row and no terminal to price it off - a workstation whose blpapi does not import,
    which the session's start says with `BloombergUnavailable`. A tenor the emitter's grammar
    cannot read, which is the one thing a desk can spell wrong that no convention would catch. Both
    are the request's and refused 422. And a bootstrap that complains, which refuses the WHOLE
    write the way a tick's does and answers it so, `{written: false, refused}`: the
    `HullWhite2FactorModelParameters` entry configured beside the curve has a block it cannot fit.

    Killing mutations: a bootstrap's ERROR left uncaptured, which writes a market the bootstrap
    complained about; the session's own error carried into the unquoted row's refusal, which tells
    a desk to install the SDK.
    """
    monkeypatch.setitem(sys.modules, 'blpapi', None)
    before = book.read_bytes()

    unquoted = set_up_curve(rows=[dict(CURVE_ROWS[0], quote=None)] + CURVE_ROWS[1:])
    assert unquoted.status_code == 422
    assert '3M' in unquoted.json()['detail'] and 'no terminal' in unquoted.json()['detail']
    assert 'Install' not in unquoted.json()['detail'], 'a desk was told to install the SDK'
    assert book.read_bytes() == before

    unreadable = set_up_curve(rows=[dict(row, tenor='3Q') if row['tenor'] == '5Y' else row
                                    for row in CURVE_ROWS])
    assert unreadable.status_code == 422 and "'3Q'" in unreadable.json()['detail']
    assert book.read_bytes() == before

    document = json.loads(book.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData'].update({
        'Bootstrapper Configuration': {'HullWhite2FactorModelParameters': {}},
        'Market Prices': UNFITTABLE})
    book.write_text(json.dumps(document, indent=2), newline='\n')
    before = book.read_bytes()

    complained = set_up_curve()
    assert complained.status_code == 200 and complained.json()['written'] is False
    assert any('wrote no' in said for said in complained.json()['refused']), complained.json()
    assert book.read_bytes() == before, 'a bootstrap that complained still wrote the block'


#: The OIS strip the three gates below tick: long enough that its solve is seconds rather than
#: milliseconds, which is what a desk's own curve costs and what makes a bootstrap worth not
#: holding a lock across.
OIS_ROWS = ([{'tenor': 'ON', 'quote': 7.30}]
            + [{'tenor': tenor, 'quote': 7.35 + 0.01 * n}
               for n, tenor in enumerate(('1M', '2M', '3M', '6M', '9M'), 1)]
            + [{'tenor': tenor, 'quote': 7.55 + 0.03 * n}
               for n, tenor in enumerate(('1Y', '2Y', '3Y', '4Y', '5Y', '6Y', '7Y', '8Y', '9Y',
                                          '10Y', '12Y', '15Y', '20Y', '25Y', '30Y'), 1)])

#: What a verb answers inside while a bootstrap runs beside it. A blotter polls the book on a
#: cadence a person can feel, and the solve it polls beside is measured in seconds.
LOCK_BUDGET = 0.2


@pytest.fixture
def desk_curves(book, monkeypatch):
    """A desk-shaped curve set on one book: `ZAR-ZARONIA` off the OIS strip, `ZAR` discounting on
    it - `CURVE_ROWS` without its deposit, which a foreign discount curve does not identify - and
    `USD`, which nothing here reads. Every row is quoted by hand and `DV_HOME` is the gate's own
    tmp, so neither a terminal nor a desk file is in the picture."""
    monkeypatch.setenv('DV_HOME', str(book.parent))
    assert set_up_curve(rows=OIS_ROWS, curve='ZAR-ZARONIA', currency='ZAR').status_code == 200
    assert set_up_curve(rows=CURVE_ROWS[1:], discount_rate='ZAR-ZARONIA').status_code == 200
    assert set_up_curve(rows=USD_ROWS, curve='USD', currency='USD').status_code == 200
    return book


def moved_quotes(path, curve, by=0.005):
    """One `InterestRatePrices` block as it stands in the book with every quote moved - the body of
    a values tick, which is the one thing a desk posts between authorings."""
    block = {'instrument': curve_block(path, curve)}
    for point in block['instrument']['Points']:
        point['Quoted_Market_Value'] = round(point['Quoted_Market_Value'] + by, 6)
    return {'InterestRatePrices.{}'.format(curve): block}


def written_factors(path):
    """Every price factor of the book as the BYTES it stands in the file as."""
    return {name: json.dumps(block, sort_keys=True) for name, block in json.loads(
        path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
            'Price Factors'].items()}


def under_a_tick(quotes, during):
    """Post a values tick from another thread and run `during` while it bootstraps: the tick's
    `(start, end)`, its answer, and whatever `during` gave back.

    The window is what the callers assert the overlap against, so a tick too fast to overlap fails
    the gate rather than passing it vacuously. The sleep is the tick's head start and nothing is
    asserted on it.
    """
    window, answered = [], []

    def tick():
        start = time.perf_counter()
        posted = CLIENT.post('/book/market', content=dump({'quotes': quotes}), headers=JSON)
        window.append((start, time.perf_counter()))
        answered.append(posted.json())

    thread = threading.Thread(target=tick)
    thread.start()
    time.sleep(0.4)
    ran = during()
    thread.join()
    return window[0], answered[0], ran


def test_a_read_and_a_booking_answer_while_a_tick_bootstraps(desk_curves):
    """A READ NEVER WAITS BEHIND A BOOTSTRAP. `Book.mutate` reads under the lock, runs the edit
    outside it and takes the lock again only to write, so the seconds a curve solve costs are not
    seconds every other verb waits: a `GET /book` and a `POST /book/deals` issued while the tick is
    bootstrapping both answer inside the budget, and both are asserted to have run INSIDE the
    tick's own window - a tick that answered first fails this gate rather than passing it.

    Killing mutation: the lock held across the edit again - the read waits the whole solve out,
    0.86s against the 0.007s and the booking's 0.022s here, and both miss the tick's window.
    """
    def read_and_book():
        started = time.perf_counter()
        read = CLIENT.get('/book')
        halfway = time.perf_counter()
        booked = CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
            'execution_reference': 'EXEC-TICK-1', 'deal': BOOKED}), headers=JSON)
        return started, halfway, time.perf_counter(), read, booked

    window, ticked, (started, halfway, done, read, booked) = under_a_tick(
        moved_quotes(desk_curves, 'ZAR-ZARONIA'), read_and_book)

    assert ticked['written'] is True and read.status_code == 200
    assert booked.json()['written'] is True
    assert halfway - started < LOCK_BUDGET, 'the read waited on the bootstrap'
    # a recorded booking fsyncs its blob and log frame under GIL contention with the solve, still
    # finishing well inside the tick's own window
    assert done - halfway < (window[1] - window[0]) / 2, 'the booking waited on the bootstrap'
    assert window[0] < started and done < window[1], 'the calls did not overlap the bootstrap'


def test_a_booking_landing_mid_tick_costs_the_tick_a_redo_and_both_edits_land(desk_curves):
    """TWO EDITS, ONE FILE, BOTH LANDING. The booking lands inside the tick's window, so the tick's
    edit ran against a document that no longer stands: its write is refused by the etag it read and
    the edit RE-RUNS on the document the booking wrote. The file carries both afterwards - the
    booked deal and the moved quotes - and the tick's answer names the etag the book now has.

    Killing mutation: the etag check dropped in `Book.mutate` - the tick writes the document it
    read and the deal booked inside its window is gone from the file it lands in.
    """
    def book_a_deal():
        started = time.perf_counter()
        answer = CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
            'execution_reference': 'EXEC-TICK-2', 'deal': BOOKED}), headers=JSON)
        return started, time.perf_counter(), answer.json()

    moved = moved_quotes(desk_curves, 'ZAR-ZARONIA')
    window, ticked, (started, done, booked) = under_a_tick(moved, book_a_deal)
    document = json.loads(desk_curves.read_text())

    assert window[0] < started and done < window[1], 'the booking did not land inside the tick'
    assert booked['written'] is True and ticked['written'] is True
    assert booked['etag'] != ticked['etag'] == CLIENT.get('/book').json()['etag']
    assert [node['Instrument']['.Deal']['Reference']
            for node in document['Calc']['Deals']['Deals']['Children'][0]['Children']] == [
                'CF1', 'CF2']
    assert [row['Quoted_Market_Value'] for row in curve_block(desk_curves, 'ZAR-ZARONIA')[
        'Points']] == [row['Quoted_Market_Value'] for row in
                       moved['InterestRatePrices.ZAR-ZARONIA']['instrument']['Points']]


def test_a_tick_that_keeps_losing_to_bookings_lands_on_its_last_pass(desk_curves):
    """AN EDIT THAT KEEPS LOSING TO SHORTER ONES LANDS. Three hosts booking and offsetting as fast
    as the service answers rewrite the file faster than a curve solve can re-run, so the tick's
    write is refused by its etag pass after pass; the last pass runs under the lock and lands, with
    every booking landed beside it - measured under three concurrent hosts, where a tick refused
    after three open passes.

    Each host closes each booking with an offsetting fill so the file ends with the one deal it
    started with.

    Killing mutation: the last pass run outside the lock like the others - the tick refuses after
    its passes and the moved quotes never reach the file.
    """
    def landed():
        market = CLIENT.get('/book').json()['document']['Calc']['MergeMarketData']
        return [row['Quoted_Market_Value'] for row in market['ExplicitMarketData'][
            'Market Prices']['InterestRatePrices.ZAR-ZARONIA']['instrument']['Points']] == target

    def hammer(host, tally):
        # until the tick lands, however many passes it loses: a fixed spell ends before a slow
        # box's third pass, which then lands unopposed outside the lock
        deadline = time.perf_counter() + 30.0
        try:
            while not landed() and time.perf_counter() < deadline:
                reference = 'H{}_{}'.format(host, tally[host])
                deal = dict(BOOKED, Reference=reference)
                booked = CLIENT.post('/book/deals', content=dump({
                    'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
                    'execution_reference': reference, 'deal': deal}), headers=JSON).json()
                tally[host] += 1
                if booked.get('written'):
                    closed = CLIENT.post('/book/deals', content=dump({
                        'action': 'add', 'agreement': DEFAULT_SET, 'quantity': -1.0,
                        'execution_reference': reference + '-CLOSE', 'deal': deal}),
                        headers=JSON).json()
                    if not closed.get('written'):
                        tally['wrong'] += 1
        except Exception as error:  # a thread's failure is the gate's, not the log's
            tally['errors'].append(repr(error))

    def three_hosts():
        tally = {0: 0, 1: 0, 2: 0, 'wrong': 0, 'errors': []}
        threads = [threading.Thread(target=hammer, args=(host, tally)) for host in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return tally

    moved = moved_quotes(desk_curves, 'ZAR-ZARONIA')
    target = [row['Quoted_Market_Value']
              for row in moved['InterestRatePrices.ZAR-ZARONIA']['instrument']['Points']]
    window, ticked, tally = under_a_tick(moved, three_hosts)

    assert ticked['written'] is True, ticked
    assert ticked['bootstrapped'] == ['InterestRatePrices.ZAR', 'InterestRatePrices.ZAR-ZARONIA']
    assert tally[0] + tally[1] + tally[2] > 10 and tally['wrong'] == 0, tally
    assert tally['errors'] == [], tally['errors']
    assert [row['Quoted_Market_Value'] for row in curve_block(desk_curves, 'ZAR-ZARONIA')[
        'Points']] == target
    assert [node['Instrument']['.Deal']['Reference'] for node in json.loads(
        desk_curves.read_text())['Calc']['Deals']['Deals']['Children'][0]['Children']] == ['CF1']


def test_a_moved_curve_re_solves_what_reads_it_and_nothing_else(desk_curves):
    """A VALUE TICK RE-SOLVES WHAT IT MOVED, and what reads what it moved.

    The OIS curve's quotes move: it re-solves, and so does the projection curve naming it in
    `Discount_Rate` - the coupling read off the block itself, never a list kept beside it. The
    third curve is left exactly as it stands, asserted on the BYTES of its price factor while its
    own quotes stand moved and UNSOLVED, posted with `bootstrap: 'No'`: a run that covered it would
    solve those quotes and move the factor. Ticking that block then re-solves it alone.

    Killing mutation: the selection dropped at either end - `market_edit` not narrowing, or
    `Config.bootstrap` running its whole section - and the deferred curve re-solves under the OIS
    tick, so its bytes move and `bootstrapped` names all three blocks.
    """
    deferred = CLIENT.post('/book/market', content=dump(
        {'quotes': moved_quotes(desk_curves, 'USD'), 'bootstrap': 'No'}), headers=JSON).json()
    standing = written_factors(desk_curves)
    ticked = CLIENT.post('/book/market', content=dump(
        {'quotes': moved_quotes(desk_curves, 'ZAR-ZARONIA')}), headers=JSON).json()
    after = written_factors(desk_curves)

    assert deferred['updated'] == ['InterestRatePrices.USD'] and 'bootstrapped' not in deferred
    assert ticked['bootstrapped'] == ['InterestRatePrices.ZAR', 'InterestRatePrices.ZAR-ZARONIA']
    assert after['InterestRate.USD'] == standing['InterestRate.USD'], 'a curve nothing reads solved'
    assert after['InterestRate.ZAR'] != standing['InterestRate.ZAR'], 'what discounts on it stood'
    assert after['InterestRate.ZAR-ZARONIA'] != standing['InterestRate.ZAR-ZARONIA']

    standing = written_factors(desk_curves)
    alone = CLIENT.post('/book/market', content=dump(
        {'quotes': moved_quotes(desk_curves, 'USD')}), headers=JSON).json()
    after = written_factors(desk_curves)

    assert alone['bootstrapped'] == ['InterestRatePrices.USD']
    assert after.pop('InterestRate.USD') != standing.pop('InterestRate.USD')
    assert after == standing, 'a tick of one curve rewrote another'


def test_a_block_written_re_solves_itself_what_reads_it_and_a_family_newly_configured(
        desk_curves):
    """AN INSTALL RE-SOLVES WHAT IT INSTALLED, as a tick re-solves what it moved. On the three
    curves standing, one counterparty's credit quotes held unsolved - posted with the bootstrap
    declined, no family configured for them - are solved with the next counterparty's, whose write
    adds the family's entry and so covers its every block; a third counterparty's write, the entry
    standing, re-solves its own curve alone, every other factor standing to the bytes. The market
    re-solved whole afterwards moves no factor: the narrowed writes wrote what the whole market
    writes, to the bit.

    Killing mutations: a block installed re-solving the whole market again (`bootstrap_selection`
    answering None for it), which names no `bootstrapped` blocks; the added entry's family left out
    of the selection, which leaves the held counterparty's curve unsolved.
    """
    def credit(counterparty, spread):
        assert CLIENT.post('/book/entities', json={
            'entity': counterparty, 'name': counterparty}).status_code == 200
        return CLIENT.post('/book/survival', content=dump({
            'counterparty': counterparty, 'spread': spread, 'currency': 'USD',
            'discount_rate': 'USD'}), headers=JSON).json()

    held = {'SurvivalProbPrices.CP_A': {'instrument': {
        'Currency': 'USD', 'Discount_Rate': 'USD', 'Recovery_Rate': 0.4, 'Points': [{
            'Use': 'Yes', 'Descriptor': 'CP_A 1Y', 'Tenor': '1Y', 'DealType': 'DealDefaultSwap',
            'Quote_Type': 'Par_Spread', 'Quoted_Market_Value': 120.0, 'Deal': {}}]}}}
    assert CLIENT.post('/book/market', content=dump({'quotes': held, 'bootstrap': 'No'}),
                       headers=JSON).json()['installed'] == ['SurvivalProbPrices.CP_A']
    first = credit('CP_B', 150.0)
    standing = written_factors(desk_curves)
    second = credit('CP_C', 200.0)
    narrowed = written_factors(desk_curves)
    whole = CLIENT.post('/book/market', content=dump({'bootstrap': 'Yes'}), headers=JSON).json()

    assert first['bootstrapped'] == ['SurvivalProbPrices.CP_A', 'SurvivalProbPrices.CP_B'], first
    assert {'SurvivalProb.CP_A', 'SurvivalProb.CP_B'} <= set(standing)
    assert second['bootstrapped'] == ['SurvivalProbPrices.CP_C'], second
    assert {name: block for name, block in narrowed.items() if name != 'SurvivalProb.CP_C'} == \
        standing, 'a credit write rewrote another'
    assert whole['written'] is True and 'bootstrapped' not in whole, whole
    assert written_factors(desk_curves) == narrowed, 'the whole market wrote another market'


def test_a_date_move_re_solves_every_block_whose_solve_reads_the_date(desk_curves):
    """A MOVED DATE MOVES EVERY SOLVE THAT READS IT. A credit curve's default swaps run to the
    standard dates its tenors reach from the book's day, so its solve reads the date, which its
    family declares no read of; discounting on a curve the book holds as a factor alone, it reads
    none of the curve blocks the date verb re-authors. Moving the day re-solves it all the same,
    with every block of every family but the curves', its factor rewritten on the new day.

    Killing mutation: a date move narrowed to the curve blocks it re-authors and what reads them,
    which leaves the credit curve solved on the old day.
    """
    body = json.loads(desk_curves.read_text())
    factors = body['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    factors['InterestRate.FLAT'] = json.loads(dump({
        'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
        'Curve': utils.Curve([], [[0.0, RATE], [10.0, RATE]])}))
    desk_curves.write_text(json.dumps(body, indent=2), newline='\n')
    assert CLIENT.post('/book/entities', json={'entity': 'CP_F', 'name': 'CP_F'}).status_code == 200
    assert CLIENT.post('/book/survival', content=dump({
        'counterparty': 'CP_F', 'spread': 150.0, 'currency': 'USD', 'discount_rate': 'FLAT'}),
        headers=JSON).json()['written'] is True
    standing = written_factors(desk_curves)
    dated = CLIENT.post('/book/date', json={'base_date': '2024-07-01'}).json()

    assert dated['written'] is True and 'SurvivalProbPrices.CP_F' in dated['bootstrapped'], dated
    assert written_factors(desk_curves)['SurvivalProb.CP_F'] != standing['SurvivalProb.CP_F']


def test_a_quote_row_leaving_its_quote_out_is_refused_by_name_and_a_zero_quote_solves(
        desk_curves):
    """A ROW WITH NO NUMBER IDENTIFIES NO KNOT. `Quoted_Market_Value` is required of a curve's
    row, so an overnight deposit leaving it out is refused naming it and nothing is written, as no
    default stands in for a quote; the same deposit quoting 0.0 states one - a par rate of
    nothing - and its block solves, nothing judging a quote's truth by its value.

    Killing mutation: the quote's 0.0 default put back on the `InterestRate` row, which solves the
    unquoted deposit at a zero rate and writes the block.
    """
    def posted(name, edit):
        block = {'instrument': curve_block(desk_curves, 'USD')}
        block['instrument']['Points'] = block['instrument']['Points'][:1]
        for row in block['instrument']['Points']:
            edit(row)
        return CLIENT.post('/book/market', content=dump({'quotes': {name: block}}),
                           headers=JSON).json()

    before = desk_curves.read_bytes()
    unquoted = posted('InterestRatePrices.USD-BARE', lambda row: row.pop('Quoted_Market_Value'))
    assert (unquoted['written'], desk_curves.read_bytes() == before) == (False, True), unquoted
    assert any('Quoted_Market_Value' in said for said in unquoted['refused']), unquoted
    zero = posted('InterestRatePrices.USD-ZERO', lambda row: row.update(Quoted_Market_Value=0.0))
    assert zero['written'] is True and zero['bootstrapped'] == ['InterestRatePrices.USD-ZERO'], zero
    assert 'InterestRate.USD-ZERO' in written_factors(desk_curves)


def test_a_discount_curve_stated_on_the_entry_re_solves_what_discounts_on_it(desk_curves):
    """`Discount_Rate` stated on the curve family's entry rather than the blocks: the OIS tick
    re-solves the curve discounting on it, which then stands as a whole bootstrap solves it.

    Killing mutation: the tick's coupling read off the bare block, the entry unread."""
    document = json.loads(desk_curves.read_text())
    prices = document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices']
    for curve in ('ZAR', 'ZAR-ZARONIA'):
        del prices['InterestRatePrices.' + curve]['instrument']['Discount_Rate']
    desk_curves.write_text(json.dumps(document, indent=4), newline='\n')
    assert CLIENT.post('/book/configure', json={
        'section': 'Bootstrapper Configuration', 'entry': 'InterestRate',
        'fields': {'Discount_Rate': 'ZAR-ZARONIA'}}).status_code == 200

    ticked = CLIENT.post('/book/market', content=dump(
        {'quotes': moved_quotes(desk_curves, 'ZAR-ZARONIA')}), headers=JSON).json()
    whole = derivus.Context().load_json(str(desk_curves))
    whole.bootstrap()

    assert ticked['bootstrapped'] == ['InterestRatePrices.ZAR', 'InterestRatePrices.ZAR-ZARONIA']
    assert written_factors(desk_curves)['InterestRate.ZAR'] == json.dumps(json.loads(dump(
        whole.current_cfg.params['Price Factors']['InterestRate.ZAR'])), sort_keys=True)


#: What a run says of each cash flow it cannot read (`UNREAD`), on the channel `CapturedErrors`
#: listens to.
SKIPPED_CASHFLOW = ' - Skipped'

#: The density knob: one ERROR per unread deal per priced run.
NOISY_DEALS = 40


def bare_netting_set(reference):
    return {'Object': 'NettingCollateralSet', 'Reference': reference, 'Netted': 'True',
            'Collateralized': 'False', 'Settlement_Currency': ''}


class Chatter(logging.Handler):
    """Counts the PRICED run's ERROR lines by message, not by thread - `TestClient` runs a sync
    endpoint on an anyio worker thread this gate never sees. Read as a delta across each POST, so
    each tick answers for its own window.
    """

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record):
        if SKIPPED_CASHFLOW in record.getMessage():
            self.count += 1


def test_a_concurrent_runs_critical_does_not_refuse_an_innocent_tick(tmp_path):
    """`market_edit` captures the root logger around `context.bootstrap()`, and the root logger is
    every thread's - so a queued `/book/price` logging an ERROR inside that window turned a good
    tick into `written: False` with a FOREIGN run's message as the reason. `record.thread` against
    the constructing thread's ident is the fix, and it is a comparison rather than a timing window.

    The recipe: a real book (one cashflow, the FX vol bootstrapper, a real USDZAR block, 40 cash
    flows the run cannot read), a background thread keeping `/book/price` queued, 25 ticks each
    moving the ATM.

    The OVERLAP is asserted per POST, so a quiet worker fails the gate rather than passing it
    vacuously: measured 25 of 25 ticks carry a foreign ERROR in their own window, over ~15,000
    records. MUTANT (thread test removed): 8 and 10 of 25 ticks written across two runs; with it
    in place, 25 of 25 three times over.

    The negative arm is `test_a_bootstrap_that_complains_writes_nothing`: an error on the tick's OWN
    thread still refuses the whole write.
    """
    deals = [CASHFLOW] + [dict(UNREAD, Reference='GAP{}'.format(i)) for i in range(NOISY_DEALS)]
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(deals=deals, sections={
        'Bootstrapper Configuration': {'FXVol': {}}}))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    chatter = Chatter()
    stop = threading.Event()
    submitted = []

    def keep_pricing():
        """One `/book/price` after another, each at its own seed so nothing coalesces onto the
        last."""
        seed = 0
        while not stop.is_set():
            seed += 1
            submitted.append(CLIENT.post('/book/price', content=dump(
                {'calculation_overrides': {'Quasi_Seed': seed}}), headers=JSON).json()['status'])
            time.sleep(0.001)

    pricer = threading.Thread(target=keep_pricing, daemon=True)
    try:
        installed = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                                headers=JSON).json()
        assert installed['installed'] == ['FXVolPrices.USD.ZAR'] and installed['written'] is True

        logging.getLogger().addHandler(chatter)
        pricer.start()
        # let the worker get into the book first, so the loop opens against a busy queue
        waited = time.monotonic() + 30
        while chatter.count == 0 and time.monotonic() < waited:
            time.sleep(0.005)

        ticks = []
        for n in range(25):
            moved = json.loads(dump(fx_vol_quotes()))
            for point in moved['FXVolPrices.USD.ZAR']['instrument']['Points']:
                if point['Quote_Type'] == 'ATM':
                    point['Quoted_Market_Value'] += 0.0001 * n
            before = chatter.count
            outcome = CLIENT.post('/book/market', content=json.dumps({'quotes': moved}),
                                  headers=JSON).json()
            ticks.append((outcome, chatter.count - before))
    finally:
        stop.set()
        pricer.join(timeout=60)
        service.EXECUTOR.queue.join()
        logging.getLogger().removeHandler(chatter)
        service.BOOK = None

    assert len(submitted) > 20 and set(submitted) <= {'queued', 'running', 'done'}, submitted
    assert chatter.count > 1000, (
        'the priced runs emitted {} CRITICAL lines - the worker was not talking and this gate is '
        'measuring nothing'.format(chatter.count))
    overlapped = [delta for _, delta in ticks if delta > 0]
    assert len(overlapped) >= 15, (
        'only {} of {} ticks had a foreign CRITICAL land inside their own window - the interleaving '
        'this gate exists for did not happen'.format(len(overlapped), len(ticks)))

    refused = [(outcome.get('refused'), delta) for outcome, delta in ticks
               if outcome.get('written') is not True]
    assert refused == [], (
        '{} of {} innocent ticks were refused by another thread\'s run: {}'.format(
            len(refused), len(ticks), refused[:2]))
    assert all(outcome['updated'] == ['FXVolPrices.USD.ZAR'] for outcome, _ in ticks), (
        'a tick wrote without moving the quote it posted')


def built_surface(path, quotes=None):
    """A live book carrying a BUILT `FXVol.USD.ZAR`: the file declares the surface bootstrapper and
    the surface arrives by POSTing a quote block to `/book/market`. So the spot-model gates start
    from a surface the engine built, never one written by hand."""
    path.write_text(json.dumps(json.loads(dump(job(sections={
        'Bootstrapper Configuration': {'FXVol': {}}}))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    ticked = CLIENT.post('/book/market', content=dump(
        {'quotes': quotes if quotes is not None else fx_vol_quotes()}), headers=JSON).json()
    assert ticked['written'] is True and 'FXVol.USD.ZAR' in ticked['new_factors']
    return path


def desk_smile():
    """A USDZAR smile at 1M, 2M, 3M and 6M, as the `FXVolPrices` block a quote source posts.

    FOUR PILLARS: every ladder rung the surface does not carry snaps onto one it does, and the
    canned two-pillar surface collapses ten rungs onto FOUR distinct contracts - too few for five
    parameters. Four pillars are the fewest giving the ATM term structure three expiries AND the
    two wing pairs two different ones (eight contracts, measured).

    THE RISK REVERSAL IS NEGATIVE in pair terms, the sign USDZAR trades at. On the `FxRate.ZAR`
    axis the model is fitted on that is a smile RISING with strike, which a strictly positive
    `Gamma_Star` cannot represent - so this fixture is what proves the signed leverage share.

    Expiries stop at 6M for the clock: fit cost is linear in the longest expiry's step count (252
    GARCH steps a year per L-BFGS-B evaluation), and the 3M/1Y canned surface ran past 21 minutes.
    """
    return {'FXVolPrices.USD.ZAR': {'instrument': {
        'Currency': 'USD', 'Delta_Type': 'Forward', 'Premium_Adjusted': 'Yes',
        'ATM_Convention': 'Delta_Neutral_Straddle', 'Grid_Tolerance': 1e-4,
        'Quote_Sensitivity': 'No',
        'Points': [{'Use': 'Yes', 'Expiry': expiry, 'Pillar': pillar, 'Quote_Type': quote_type,
                    'Quoted_Market_Value': value,
                    'Timestamp': pd.Timestamp('2024-06-28 16:30')}
                   for expiry, atm, rr, bf in ((1.0 / 12.0, 0.140, -0.010, 0.0030),
                                               (2.0 / 12.0, 0.142, -0.011, 0.0032),
                                               (0.25, 0.145, -0.012, 0.0035),
                                               (0.5, 0.150, -0.014, 0.0040))
                   for pillar, quote_type, value in ((0.0, 'ATM', atm), (0.25, 'RR', rr),
                                                     (0.25, 'BF', bf))]}}}


def spot_model_block(path):
    """The emitter, run the way the verb runs it: off a Context over the book file on disk."""
    from derivus.bootstrappers import LogVar2FJModelParameters

    config = in_process(json.loads(path.read_text())).current_cfg
    params = config.params
    return LogVar2FJModelParameters.fx_surface_block(
        'USD.ZAR', params['Price Factors'], params['System Parameters'],
        params['Price Factor Interpolation'], config.holidays)


def test_the_fx_ladder_is_vega_weighted_points_on_the_surfaces_own_strikes(tmp_path):
    """The desk's ladder off the built surface: one ATM rung per `ATM_Expiries` plus both wings at
    each `Wing_Pillars` on each `Wing_Expiries`, nothing past a year.

    THE COUNT IS THE FAMILY'S OWN DECLARATION, not a number written here - a family that widens its
    wings widens this gate with it. What is asserted is what makes them the SURFACE'S points rather
    than a moneyness grid laid over it. The expiries are the surface's own (1M/2M/3M/6M here), so
    the rungs past that move to the nearest quoted one at or under a year and `Quote_Source` SAYS
    SO - the difference between a substitution and a silent interpolation, which is also why the
    distinct-contract count is BELOW the rung count. The weights are normalised Black vega, so they
    sum to one and the back ATM outweighs the front, which stops an unweighted fit abandoning the
    front end. And the wings straddle the spot.
    """
    from derivus.bootstrappers import LogVar2FJModelParameters as Family

    name, block = spot_model_block(built_surface(tmp_path / 'book.json',
                                                 json.loads(dump(desk_smile()))))
    try:
        instrument = block['instrument']
        points = instrument['European_Options']
        expiries = sorted({point['Expiry_Date'] for point in points})

        assert name == 'LogVar2FJModelPrices.ZAR'
        ladder = Family.fx_ladder()
        rungs = len(ladder.atm) + 2 * len(ladder.wings) * len(ladder.pillars)
        assert len(points) == rungs, 'the emitter did not write its own declared ladder'
        # the surface carries 1/12, 2/12, 0.25 and 0.5 in years, and nothing else
        assert [str(x.date()) for x in expiries] == [
            '2024-07-28', '2024-08-28', '2024-09-27', '2024-12-27']
        contracts = len({(point['Expiry_Date'], point['Strike']) for point in points})
        assert ladder.minimum <= contracts < rungs, (
            'the ladder collapsed further than the fixture says it does, or not at all')
        assert 'moved to the nearest quoted' in instrument['Quote_Source']
        for moved in ('ATM 0.75 -> 0.5', 'ATM 1 -> 0.5'):
            assert moved in instrument['Quote_Source'], moved
        # the surface's own as-of travels onto the block, to the minute - staleness is data
        assert '2024-06-28' in str(instrument['Quote_Timestamp'])
        assert '16:30' in str(instrument['Quote_Timestamp'])

        # the ATM rungs are emitted in ladder order, then the wing pairs
        n_atm = len(ladder.atm)
        atm, wings = points[:n_atm], points[n_atm:]
        assert sum(point['Weight'] for point in points) == pytest.approx(1.0)
        assert {point['Expiry_Date'] for point in atm} == set(expiries)
        assert atm[0]['Weight'] < atm[-1]['Weight'], 'the front ATM outweighs the back one'
        assert atm[0]['Expiry_Date'] == expiries[0] and atm[-1]['Expiry_Date'] == expiries[-1]

        below = [point for point in wings if point['Option_Type'] == 'Put']
        above = [point for point in wings if point['Option_Type'] == 'Call']
        assert len(below) == len(above) == len(wings) // 2, 'a wing lost its pair'
        assert all(point['Strike'] < SPOT for point in below)
        assert all(point['Strike'] > SPOT for point in above)
        # the wings carry the smile, not the ATM vol repeated - and this pair's RISES with strike
        # in the underlying's own units, which is the sign a one-signed Gamma_Star could not fit
        assert below[0]['Quoted_Market_Value'] < above[0]['Quoted_Market_Value']

        # the block resolves: every reference the fit hard-reads types off the book's own factors
        from derivus import riskfactors

        params = in_process(json.loads((tmp_path / 'book.json').read_text())).current_cfg.params
        factors, interp = params['Price Factors'], params['Price Factor Interpolation']
        assert [Family.resolve(instrument, field, factors)
                for field in ('Underlying', 'Volatility', 'Discount_Rate', 'Yield')] == [
            utils.Factor('FxRate', ('ZAR',)), utils.Factor('FXVol', ('USD', 'ZAR')),
            utils.Factor('InterestRate', ('USD',)), utils.Factor('InterestRate', ('ZAR',))]
        # the surface's axis is log(F/K) on the PAIR, so the lookup is against the forward and
        # inverted - the same pair of switches an FXOptionDeal on this surface sets
        assert (instrument['Use_Forward'], instrument['Invert_Moneyness']) == ('Yes', 'Yes')

        # THE CONVENTION CHAIN: each emitted strike back through the family's OWN moneyness
        # dispatch, off the switches the block declares, must return the vol the block carries -
        # what fails first if the orientation, the forward or the inversion is wrong.
        #
        # THE VOL IS READ AT THE PILLAR, the strike hangs off the DATE. `Expiry_Date` is the pillar
        # rounded to whole days and the fit reads its accrual back off it, so the forward is that
        # accrual's; under a curve that is not ACT_365 the pillar is a different number
        base = params['System Parameters']['Base_Date']
        surface = riskfactors.construct_factor(
            utils.Factor('FXVol', ('USD', 'ZAR')), factors, interp)
        curve = lambda name: riskfactors.construct_factor(
            utils.Factor('InterestRate', (name,)), factors, interp)
        discount, carry = curve('USD'), curve('ZAR')
        spot = float(riskfactors.construct_factor(
            utils.Factor('FxRate', ('ZAR',)), factors, interp).current_value()[0])
        for point in points:
            days = (point['Expiry_Date'] - base).days
            t = discount.get_day_count_accrual(base, days)
            pillar, _ = Family.fx_surface_expiry(
                surface, days / ladder.days, max(ladder.atm), ladder.tolerance)
            forward = spot * np.exp(
                (float(discount.current_value(t)) - float(carry.current_value(t))) * t)
            moneyness = Family.moneyness(
                point['Strike'], spot, forward, surface, True, True)
            assert float(surface.current_value([[moneyness, pillar]])[0]) == pytest.approx(
                point['Quoted_Market_Value'], rel=1e-9)
    finally:
        service.BOOK = None


def hand_authored_block(vols):
    """A `LogVar2FJModelPrices.ZAR` block with nine quotes at one, two and three weeks.

    The shift gate needs the fit's ARITHMETIC, not its ladder, so the expiries are the shortest
    that still make three step counts and the gate runs in seconds instead of the emitter ladder's
    quarter hour. `Stationary_Spread` is `Floor` because a three-week smile fits a vol-of-vol the
    VIX band does not carry (sd 0.287 against 0.4), and the band is not what is measured here.
    Everything else is the block the emitter writes.
    """
    return {'instrument': {
        'Underlying': 'ZAR', 'Underlying_Type': 'FxRate',
        'Volatility': 'USD.ZAR', 'Volatility_Type': 'FXVol',
        'Discount_Rate': 'USD', 'Discount_Rate_Type': 'InterestRate',
        'Yield': 'ZAR', 'Yield_Type': 'InterestRate',
        'Quote_Type': 'Implied_Volatility', 'Use_Forward': 'Yes', 'Invert_Moneyness': 'Yes',
        'Stationary_Spread': 'Floor',
        'Steps_Per_Year': 252.0, 'Max_Iterations': 2, 'Paths': 1024,
        'European_Options': [
            {'Expiry_Date': BASE + pd.DateOffset(days=days), 'Strike': SPOT * ratio,
             'Option_Type': 'Call' if ratio >= 1.0 else 'Put', 'Units': 1.0, 'Weight': 1.0 / 9.0,
             'Quoted_Market_Value': vol}
            for days in (7, 14, 21)
            for ratio, vol in zip((0.95, 1.0, 1.05), vols)]}}


def fitted_scalars(path, block, delta):
    """Every fitted curve value a book lands on for `block` at `Volatility_Delta` `delta` - through
    the market seam, off the file, exactly as a tick calibrates.

    THE FIT IS THE CURVES. `LogVar2FJ.PARAM_NAMES` are structural priors a ladder does not identify and
    sit at their declared defaults whatever the quotes say, so what is read is `LogVar2FJ.CURVE_NAMES`.
    And the previously written factor is DROPPED first, because a fit warm starts off one: three
    comparable fits have to be three cold ones.
    """
    document = json.loads(path.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['System Parameters']['Volatility_Delta'] = delta
    market['Bootstrapper Configuration'] = {'LogVar2FJModelParameters': {}}
    market.get('Market Prices', {}).pop('LogVar2FJModelPrices.ZAR', None)
    market['Price Factors'].pop('LogVar2FJModelParameters.ZAR', None)
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    written = CLIENT.post('/book/market', content=dump(
        {'quotes': {'LogVar2FJModelPrices.ZAR': block}}), headers=JSON).json()
    assert written['written'] is True, written
    factor = derivus.Context().load_json(str(path)).current_cfg.params[
        'Price Factors']['LogVar2FJModelParameters.ZAR']
    return [float(value) for name in utils.LogVar2FJ.CURVE_NAMES
            for value in factor[name].array[:, 1]]


def test_a_volatility_delta_moves_the_fitted_world_once(tmp_path):
    """A scenario shift must reach the fitted world exactly once. It used to reach it twice:
    `fx_surface_block` folded `Volatility_Delta` into every emitted vol and `bootstrap` added
    `vol_surface.delta` again, so a 1-vol-point scenario calibrated a 2-vol-point world.

    Two halves. The emitter is delta-BLIND: a block authored at 0.01 is the block authored at 0.0
    bit for bit, because a quote block is a QUOTE. And the fit applies the shift ONCE: fitting
    unshifted quotes under a 0.01 scenario lands on the same fitted curves as fitting HAND-BUMPED
    quotes under none. The third fit rules out a shift that did nothing.
    """
    path = built_surface(tmp_path / 'book.json', json.loads(dump(desk_smile())))
    try:
        unshifted = spot_model_block(path)[1]['instrument']['European_Options']
        document = json.loads(path.read_text())
        document['Calc']['MergeMarketData']['ExplicitMarketData'][
            'System Parameters']['Volatility_Delta'] = 0.01
        path.write_text(json.dumps(document, indent=2), newline='\n')
        service.BOOK = seed_book(path, indent=2)
        shifted = spot_model_block(path)[1]['instrument']['European_Options']

        assert [point['Quoted_Market_Value'] for point in shifted] == [
            point['Quoted_Market_Value'] for point in unshifted], (
            'the emitted block moved with a scenario shift - the block is a quote')
        assert [point['Strike'] for point in shifted] == [
            point['Strike'] for point in unshifted], 'the strikes moved with the shift'

        vols = (0.14, 0.145, 0.15)
        scenario = fitted_scalars(path, hand_authored_block(vols), 0.01)
        by_hand = fitted_scalars(path, hand_authored_block(
            tuple(vol + 0.01 for vol in vols)), 0.0)
        unmoved = fitted_scalars(path, hand_authored_block(vols), 0.0)

        # MEASURED bit-identical across the seven curve values, the shift itself moving each of
        # them by 8.1 to 26.1%. The band is a fit's noise floor, not what was read
        assert scenario == pytest.approx(by_hand, rel=1e-6), (
            'a 1 vol point scenario did not fit the world 1 vol point away')
        assert scenario != pytest.approx(unmoved, rel=1e-3), (
            'the shift moved nothing, so the identity above is vacuous')
    finally:
        service.BOOK = None


def test_a_collapsed_ladder_refuses_and_nothing_past_a_year_is_ever_snapped_to(tmp_path):
    """The two things an unconditional argmin does not do, both silent when they happen.

    A COLLAPSED LADDER. The canned surface carries 3M and 1Y; move the 1Y pillar to 2Y and 3M is
    the only one inside the ladder's own cap, so twenty-two rungs land on FIVE distinct contracts -
    one ATM and one expiry's four wings - and the later buckets of `Rho_S` and `Beta` are
    identified by nothing. The emitter refuses, naming the pillars, the ladder, the count and the
    remedy. The `expiry.size < 2` guard cannot see this: the surface IS a grid.

    NOTHING PAST A YEAR. Snapping is an argmin over every pillar, so a surface quoting 2Y answers
    the 1Y rung with 2Y and a sub-year fit borrows from a smile nobody quotes. Here the four-pillar
    surface carries a 2Y pillar the ladder must not touch: every emitted expiry is inside the year,
    the 9M and 1Y rungs land on 6M, and the block says so.
    """
    from derivus.bootstrappers import LogVar2FJModelParameters as Family

    collapsed = json.loads(dump(fx_vol_quotes()))
    for point in collapsed['FXVolPrices.USD.ZAR']['instrument']['Points']:
        if point['Expiry'] == 1.0:
            point['Expiry'] = 2.0
    with pytest.raises(ValueError) as refusal:
        spot_model_block(built_surface(tmp_path / 'canned.json', collapsed))
    service.BOOK = None
    assert '5 distinct contracts' in str(refusal.value)
    assert 'FXVol.USD.ZAR carries pillars 0.25/2' in str(refusal.value)
    assert 'term structure' in str(refusal.value), 'a refusal that does not say what was lost'
    assert 'more expiries' in str(refusal.value), 'a refusal without a remedy'

    long_dated = json.loads(dump(desk_smile()))
    points = long_dated['FXVolPrices.USD.ZAR']['instrument']['Points']
    for pillar, quote_type, value in ((0.0, 'ATM', 0.170), (0.25, 'RR', -0.020),
                                      (0.25, 'BF', 0.0055)):
        points.append(dict(points[0], Expiry=2.0, Pillar=pillar, Quote_Type=quote_type,
                           Quoted_Market_Value=value))

    name, block = spot_model_block(built_surface(tmp_path / 'book.json', long_dated))
    try:
        instrument = block['instrument']
        emitted = sorted({point['Expiry_Date'] for point in instrument['European_Options']})
        year = BASE + pd.DateOffset(days=int(Family.fx_ladder().days))

        assert name == 'LogVar2FJModelPrices.ZAR'
        assert emitted[-1] <= year, 'the ladder snapped onto a pillar past its own cap'
        assert str(emitted[-1].date()) == '2024-12-27', 'the back rungs left the 6M pillar'
        assert 'ATM 1 -> 0.5' in instrument['Quote_Source']
        assert '-> 2' not in instrument['Quote_Source'], 'a 2Y pillar reached the ladder'
    finally:
        service.BOOK = None

    # where NOTHING is admissible every rung is DROPPED rather than snapped past the cap, and the
    # refusal says which rung did what
    past_the_cap = json.loads(dump(desk_smile()))
    for point in past_the_cap['FXVolPrices.USD.ZAR']['instrument']['Points']:
        point['Expiry'] += 2.0
    with pytest.raises(ValueError) as dropped:
        spot_model_block(built_surface(tmp_path / 'past.json', past_the_cap))
    service.BOOK = None
    assert '0 distinct contracts' in str(dropped.value)
    assert 'ATM 1 DROPPED - no pillar at or under 1' in str(dropped.value)
    assert '0.25/0.1d 0.5 DROPPED' in str(dropped.value)


# THE ROUND TRIP - the verb authoring a block, installing it through the market seam,
# bootstrapping, and the model repricing the quotes it was fitted to - is a MINUTES-LONG fit, so
# it is read as a document outside the suite: one `/book/model` call landing
# `LogVar2FJModelParameters.ZAR` off the banked USDZAR surface.


def test_a_pair_with_no_built_surface_refuses_at_the_verb(tmp_path):
    """A calibration against a surface the book does not carry is refused ON THE REQUEST THREAD, by
    name and with the remedy - never queued as a minutes-long job whose answer is a typo."""
    path = built_surface(tmp_path / 'book.json')
    try:
        before = path.read_bytes()
        refused = CLIENT.post('/book/model', json={'pair': 'EUR.USD'})
        unnamed = CLIENT.post('/book/model', json={})

        assert refused.status_code == 422
        assert 'FXVol.EUR.USD' in refused.json()['detail']
        assert 'FXVolPrices' in refused.json()['detail'], 'the refusal must name the remedy'
        assert unnamed.status_code == 422 and 'pair' in unnamed.json()['detail']
        # ONE PAIR GRAMMAR across the verbs: the quote verbs' USDZAR and USD/ZAR name the same
        # surface the factor spells USD.ZAR (killing mutation: read the pair as a factor name
        # alone, and 'EURUSD' is refused as the surface FXVol.EURUSD, which nothing writes)
        for spelling in ('EURUSD', 'EUR/USD'):
            other = CLIENT.post('/book/model', json={'pair': spelling})
            assert other.status_code == 422 and 'FXVol.EUR.USD' in other.json()['detail'], spelling
        assert path.read_bytes() == before
    finally:
        service.BOOK = None


def test_a_book_leaving_out_what_a_calibration_reads_is_refused_saying_so(tmp_path, monkeypatch):
    """A key the book leaves out that a calibration reads is refused saying it is not stated, never
    as the bare key, and nothing is queued or written: a calibration on a book whose rand states no
    spot.

    Killing mutation: the verb answering the `KeyError` itself, which says `'Spot'`.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = built_surface(tmp_path / 'book.json', desk_smile())
    try:
        document = json.loads(path.read_text())
        del document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
            'FxRate.ZAR']['Spot']
        path.write_text(json.dumps(document, indent=2), newline='\n')
        before = path.read_bytes()
        answer = CLIENT.post('/book/model', json={'pair': 'USDZAR'})

        assert (answer.status_code, answer.json()['detail']) == (
            422, "'Spot' is not stated, and nothing is done without it")
        assert path.read_bytes() == before
    finally:
        service.BOOK = None


def test_a_calibration_asked_again_under_another_leverage_prior_is_a_second_fit(
        tmp_path, monkeypatch):
    """The desk's leverage prior is an input to the fit, so a calibration asked again once the seed
    states another is a second execution under its own id on an unmoved book, while one asked again
    over both unmoved is the first. The worker is held for the asks, and the fits queued behind it
    find a book declaring no bootstrapper and refuse rather than run for minutes.

    Killing mutation: the id keyed on the book and the pair alone, which answers the second prior
    the first's id, so the fit it asks for never runs.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = built_surface(tmp_path / 'book.json', desk_smile())
    hold = threading.Event()
    held = Held('held', [], hold)
    try:
        service.EXECUTOR.submit(service.Job('held-{}'.format(id(held)), held, {}), service.HEAVY)
        held.started.wait(timeout=30)
        first = CLIENT.post('/book/model', json={'pair': 'USDZAR'}).json()
        again = CLIENT.post('/book/model', json={'pair': 'USDZAR'}).json()
        assert CLIENT.post('/book/securities', json={
            'block': 'fx_vol', 'key': 'leverage_prior', 'entry': {'USDZAR': -0.25}}).json()[
                'written'] is True
        moved = CLIENT.post('/book/model', json={'pair': 'USDZAR'}).json()

        assert first['result_id'] == again['result_id'] != moved['result_id']
        assert moved['status'] == 'queued'
    finally:
        path.write_text(json.dumps(json.loads(dump(job())), indent=2), newline='\n')
        hold.set()
        service.EXECUTOR.queue.join()
        service.BOOK = None


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A live book declaring the `FXVol` bootstrapper - what a market tick needs to turn quotes into
    price factors."""
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(sections={'Bootstrapper Configuration': {'FXVol': {}}}),
                             monkeypatch, indent=2)
    yield path
    service.BOOK = None


def canned_map():
    """The verified security map `discover.provision` hands back: one USDZAR block with its
    evidence, spelled the way discovery spells the broker grid."""
    def entry(security):
        return {'security': security, 'name': security, 'last_update': '2024-06-28',
                'verified': '2024-06-28'}

    quotes = {label: {'ATM': entry('USDZARV{} BGN Curncy'.format(label)),
                      'RR_0.25': entry('USDZAR25R{} BGN Curncy'.format(label)),
                      'BF_0.25': entry('USDZAR25B{} BGN Curncy'.format(label))}
              for label in ('3M', '1Y')}
    return {'schema': 'derivus-bloomberg-map/1', 'generated': '2024-06-28', 'rejected': {},
            'blocks': {'fx_vol': {'USDZAR': {'expiries': {'3M': 0.25, '1Y': 1.0},
                                             'quotes': quotes}}}}


def bloomberg_seams(monkeypatch, provision=None, stale=None, refdata={}, answering=None):
    """Every seam between the verb and the terminal replaced, the session by a canned terminal
    answering `refdata` (`answering()` run as each request lands). The lazy imports inside
    `BloombergJob.run` are what lets a patch reach the job: each name is bound off the package
    when the WORKER runs. Returns the terminal, `fetched` on it the definitions the fetch was
    handed."""
    import derivus_bloomberg
    from derivus_bloomberg import discover, security_map

    terminal = canned_terminal(monkeypatch, refdata, answering)
    terminal.fetched = []

    def fetch_fx_vol(source, definition):
        terminal.fetched.append(definition)
        return fx_vol_snapshot()

    monkeypatch.setattr(derivus_bloomberg, 'fetch_fx_vol', fetch_fx_vol)
    monkeypatch.setattr(security_map, 'stale', stale or (lambda source, securities: {}))
    monkeypatch.setattr(discover, 'provision', provision or (
        lambda source, as_of, on_batch=None: (canned_map(), False)))
    return terminal


def ticked(request={}):
    """POST the verb, drain the worker, read the outcome off the result the way a poller does - the
    book write rides the run's own Stats, as a solve's coordinates do."""
    submitted = CLIENT.post('/book/bloomberg', json=request).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    return result, result.get('stats', {}).get('Bloomberg', {})


def test_the_bloomberg_verb_provisions_fetches_and_ticks_the_book(desk, monkeypatch):
    """The verb end to end on a machine with no terminal: the map is provisioned, its scope (every
    fx_vol pair at the expiries it verified, at the default pillar) is what the fetch is asked for,
    and what comes back is installed and bootstrapped in one atomic write - so the file carries the
    `FXVol` surface a pricer reads, not just the quotes."""
    fetched = bloomberg_seams(monkeypatch).fetched
    result, outcome = ticked()
    on_disk = json.loads(desk.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

    assert result['status'] == 'done'
    assert outcome['written'] is True
    assert outcome['installed'] == ['FXVolPrices.USD.ZAR']
    assert 'FXVol.USD.ZAR' in outcome['new_factors']
    assert on_disk['Price Factors']['FXVol.USD.ZAR']['Surface_Type'] == 'Malz'
    assert 'FXVolPrices.USD.ZAR' in on_disk['Market Prices']
    # the scope came off the map, which is what "defaults to the desk's own" has to mean
    assert [definition.pair for definition in fetched] == ['USDZAR']
    assert sorted(fetched[0].expiries) == ['1Y', '3M'] and fetched[0].pillars == (0.25,)


def test_a_stale_quote_refuses_the_tick_by_name(desk, monkeypatch):
    """A retired series keeps answering with a plausible price, so the update date is the only thing
    that says so: one late quote refuses the WHOLE tick by name, before anything is fetched, and
    the book's bytes stand still."""
    before = desk.read_bytes()
    fetched = bloomberg_seams(monkeypatch, stale=lambda source, securities: {
        'USDZARV3M BGN Curncy': '2015-01-02'}).fetched
    result, outcome = ticked()

    assert result['status'] == 'done'
    assert outcome['written'] is False
    assert any('USDZARV3M BGN Curncy' in message and '2015-01-02' in message
               for message in outcome['refused'])
    assert fetched == [], 'a late quote must refuse BEFORE anything is fetched'
    assert desk.read_bytes() == before


def test_progress_is_readable_while_the_fetch_runs(desk, monkeypatch):
    """A terminal round trip is minutes behind one `result_id`, so the job publishes progress and
    `/results/{id}` carries it while the job runs - on the running result the executor keeps.
    Held on an Event, so the worker is provably mid-provision at the poll; the progress is gone
    once the result carries its outcome, the finished result replacing the running one.

    Killing mutation: `ComputeExecutor.progressed` writing nothing, and the poll reads no bar."""
    started, release = threading.Event(), threading.Event()

    def provision(source, as_of, on_batch=None):
        on_batch(1, 3)
        started.set()
        release.wait(timeout=30)
        return canned_map(), True

    bloomberg_seams(monkeypatch, provision=provision)
    submitted = CLIENT.post('/book/bloomberg', json={}).json()
    assert started.wait(timeout=30)
    running = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    release.set()
    service.EXECUTOR.queue.join()
    done = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()

    assert submitted['status'] == 'queued'
    assert running['status'] == 'running'
    assert running['progress'] == {'done': 1, 'total': 3, 'note': 'verifying securities'}
    assert done['status'] == 'done' and 'progress' not in done
    assert done['stats']['Bloomberg']['written'] is True
    assert done['stats']['Bloomberg']['provisioned'] is True


def test_a_quote_whose_bootstrap_asks_for_a_block_the_market_lacks_is_refused_naming_it(tmp_path):
    """A BOOTSTRAP'S MISSING BLOCK IS A REFUSED WRITE NAMING IT, as any refused bootstrap is: a
    credit block discounting on a curve the market does not carry, and one naming none, each tick
    `written: false` with the block the bootstrap asked for, the book's bytes standing still.

    Killing mutation: the `KeyError` left to the verb's catch-all, which answers a 422 saying the
    request did not state the key.
    """
    import test_credit_prices as credit
    document = job(sections={'Bootstrapper Configuration': {'SurvivalProb': {}}})
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(document)), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    before = path.read_bytes()
    try:
        answers = [CLIENT.post('/book/market', content=dump({'quotes': {credit.BLOCK: credit.block(
            'Par_Spread', Discount_Rate=curve)}}), headers=JSON) for curve in ('NOPE', '')]
    finally:
        service.BOOK = None
    assert [(answer.status_code, {key: answer.json().get(key) for key in ('written', 'refused')})
            for answer in answers] == [
        (200, {'written': False, 'refused': [
            'the bootstrap asked for {} and this market does not carry it'.format(curve)]})
        for curve in ('InterestRate.NOPE', 'InterestRate.')]
    assert path.read_bytes() == before


def test_a_tick_a_bootstrapper_refuses_lands_refused_rather_than_raising(desk, monkeypatch):
    """A REFUSAL IS AN OUTCOME OF THE JOB, never an exception out of it.

    `Config.bootstrap` wraps only the CONSTRUCTION of a family, so a family that constructs, runs
    and then refuses by name raises out of the bootstrap, and `market_edit` answers it as the
    refusal it returns for a complaint, on the queued path as on every route.

    `Metronome.cause` reads `refused` off `stats.Bloomberg` and logs one warning; an `error` status
    is a different branch. So the SHAPE is pinned - a `done` job, `written` false, the engine's own
    wording carried through - and the book's bytes standing still.
    """
    document = json.loads(desk.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Bootstrapper Configuration']['LogVar2FJModelParameters'] = {}
    # a ONE-TOKEN name, the rand priced in this book's base: a two-token block name says what its
    # underlying is priced in and is refused where its `Priced_In` does not say the same, which
    # would refuse before the Quote_Type this gate is about
    market.setdefault('Market Prices', {})['LogVar2FJModelPrices.ZAR'] = {
        'instrument': {'Quote_Type': 'Nonsense', 'Underlying': 'ZAR', 'Discount_Rate': 'USD',
                       'Volatility': 'USD.ZAR', 'European_Options': []}}
    desk.write_text(json.dumps(document, indent=2), newline='\n')
    before = desk.read_bytes()

    bloomberg_seams(monkeypatch)
    result, outcome = ticked()

    assert result['status'] == 'done', result
    assert 'error' not in result, result
    assert outcome['written'] is False
    assert any('Nonsense' in message and 'LogVar2FJModelPrices.ZAR' in message
               for message in outcome['refused']), outcome
    assert desk.read_bytes() == before, 'a refused tick moved the book'


def test_the_bloomberg_verb_needs_a_book_and_a_bootstrapper(book):
    """The market verbs' own refusals, in the same words: no book is a 404 naming the flag that
    opens one, no bootstrapper is a 422. Neither reaches the terminal or the queue.

    Killing mutation: a missing book read through rather than refused, which 500s the market verb.
    """
    bare = CLIENT.post('/book/bloomberg', json={})
    service.BOOK = None
    missing = CLIENT.post('/book/bloomberg', json={})

    assert bare.status_code == 422
    assert 'Bootstrapper Configuration' in bare.json()['detail']
    assert missing.status_code == 404 and 'this desk serves no book' in missing.json()['detail']


def test_the_metronome_skips_the_beat_its_last_tick_is_still_in_flight():
    """A terminal round trip can outlast an interval, and the result id's clock stamp means two
    ticks never coalesce - so only the metronome stops a slow terminal accumulating a queue.

    The decision is read off the executor's REAL store, so this needs no terminal and no patch: a
    job holding the worker is queued, then running, then done, and `pending_status` is that word
    each time. Non-vacuous by construction - no book is open, so a beat that did NOT skip would
    reach `live_book()` and raise the 404.

    Killing mutation: the metronome submitting while its last tick is still in flight.
    """
    metronome = service.Metronome(60.0)
    assert metronome.pending_status() is None, 'nothing submitted yet is nothing to wait on'

    hold = threading.Event()
    held = Held('metronome-tick', [], hold=hold)
    service.EXECUTOR.submit(service.Job('metronome-tick', held, {}), service.HEAVY)
    assert held.started.wait(timeout=30)
    metronome.pending = 'metronome-tick'

    assert metronome.pending_status() == 'running'
    assert metronome.beat() is None
    assert metronome.pending == 'metronome-tick', 'the beat stacked a tick on a running one'

    hold.set()
    service.EXECUTOR.queue.join()
    assert metronome.pending_status() == 'done'


def test_a_routine_tick_refuses_an_unprovisioned_home_and_leaves_the_book_alone(
        desk, tmp_path, monkeypatch, caplog):
    """The metronome does not provision: verifying a workstation's vocabulary is minutes of terminal
    time and a person's decision.

    `DV_HOME` names a directory with no `security_map.json`. The beat submits through the real
    queue, the job refuses BEFORE it opens a session - which is what makes this reachable with no
    terminal - saying which seat's act verifies the securities, in the sentence a quote's live
    spot says it in, and naming no path on the service's own disk. The book's bytes stand still,
    and the second beat is the failure discipline: exactly ONE warning carrying that cause.

    Killing mutation: the refusal naming the home it looked in, or a command for it again.
    """
    import logging

    # DV_HOME is the declared surface for a desk's files, so pointing it at a directory holding no
    # map IS an unprovisioned workstation - nothing is patched
    home = tmp_path / 'unprovisioned'
    monkeypatch.setenv('DV_HOME', str(home))
    before = desk.read_bytes()
    metronome = service.Metronome(60.0)

    metronome.beat()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(metronome.pending)).json()
    outcome = result['stats']['Bloomberg']

    assert result['status'] == 'done'
    assert outcome['written'] is False
    assert outcome['refused'] == [service.UNPROVISIONED.format('a routine tick')]
    assert 'holding mark' in outcome['refused'][0] and str(home) not in outcome['refused'][0]
    assert desk.read_bytes() == before

    # the next beat judges the one that refused: ONE warning line, and it carries the cause
    with caplog.at_level(logging.WARNING, logger='derivus.service'):
        metronome.beat()
    service.EXECUTOR.queue.join()
    warned = [record.getMessage() for record in caplog.records
              if record.name == 'derivus.service' and record.levelno == logging.WARNING]

    assert len(warned) == 1 and outcome['refused'][0] in warned[0]
    assert metronome.failures == 1
    assert desk.read_bytes() == before


#: What a terminal answers for a security it refuses: the `securityError`, in Bloomberg's words.
REFUSED = 'BAD_SEC: Unknown/Invalid security'


def canned(prints, dead=(), stamp='2024-06-27', stamps={}, names={}):
    """A canned terminal's `refdata`: every security in `prints` answering its NAME (`names`
    renaming one, the drift a recorded entry cannot see for itself), the mid with both sides and
    the print's own date - `stamp`, the SNAP a curve is dated by and what a freshness check reads,
    `stamps` dating one differently, which is how a dead series is put among live ones - and every
    name in `dead` refused."""
    quoted = {name: {'NAME': names.get(name, name), 'PX_LAST': value, 'PX_BID': value - 0.01,
                     'PX_ASK': value + 0.01, 'LAST_UPDATE_DT': stamps.get(name, stamp)}
              for name, value in prints.items()}
    return dict(quoted, **dict.fromkeys(dead, REFUSED))


def curve_map():
    """A verified map carrying no `fx_vol` pair at all, so the only work a tick has is the book's
    own curve blocks - which is what makes this reachable with one canned answer."""
    return dict(canned_map(), blocks={'fx_vol': {}})


def curve_tick(monkeypatch, refdata, answering=None):
    """A tick against a terminal answering `refdata`: the result, its outcome and every security
    the terminal was asked about."""
    terminal = bloomberg_seams(monkeypatch, refdata=refdata, answering=answering,
                               provision=lambda source, as_of, on_batch=None: (curve_map(), False))
    return ticked() + (terminal.asked,)


@pytest.fixture
def curve_desk(book):
    """A live book carrying a solved ZAR curve - the verb's own output, which is what a tick keeps
    valued."""
    assert set_up_curve().status_code == 200
    return book


def test_the_tick_values_the_books_curve_rows_and_holds_a_dead_one_out(curve_desk, monkeypatch):
    """THE TICK COVERS THE CURVES, through the same queued job the metronome beats. It asks the
    terminal about the securities the book's OWN rows name, moves the numbers as VALUES - the plan
    standing, so the block is `updated` and nothing is re-authored - and the curve is re-solved in
    the same atomic write, which is why the benchmarks still reprice at par afterwards.

    A security the screen refuses is a different act: the row keeps the number it had, is held out
    with `Use` No and is NAMED in `held_out`, and THAT is a re-authoring, because `Use` is
    structure and no tick may move it. The rest of the strip still solves, one dead ticker being
    one knot fewer where a refused strip would be no curve at all.
    """
    prints = {row['security']: row['quote'] + 0.1 for row in CURVE_ROWS}
    before = partition_market_price(json.loads(curve_desk.read_text())['Calc'][
        'MergeMarketData']['ExplicitMarketData']['Market Prices'][CURVE_BLOCK])[0]['instrument']

    result, outcome, asked = curve_tick(monkeypatch, canned(prints))
    block = curve_block(curve_desk)

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['updated'] == [CURVE_BLOCK] and outcome['reauthored'] == []
    assert outcome['held_out'] == [] and outcome['rewrote'] == ['InterestRate.ZAR']
    assert sorted(asked) == sorted(prints), 'the rows name what the tick asks about'
    assert [row['Quoted_Market_Value'] for row in block['Points']] == list(prints.values())
    assert all(row['Timestamp'] == {'.Timestamp': '2024-06-27'} for row in block['Points'])
    assert partition_market_price({'instrument': block})[0]['instrument'] == before, (
        'a value tick moved the plan')
    assert abs(par_residuals(curve_desk)).max() < 1e-6

    result, outcome, _ = curve_tick(monkeypatch, canned(prints, dead=['SASW5 BGN Curncy']))
    block = curve_block(curve_desk)

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['reauthored'] == [CURVE_BLOCK]
    assert any('SASW5 BGN Curncy' in message and 'invalid' in message
               for message in outcome['held_out']), outcome
    assert [(row['Tenor'], row['Use']) for row in block['Points']] == [
        (row['tenor'], 'No' if row['tenor'] == '5Y' else 'Yes') for row in CURVE_ROWS]
    assert outcome['rewrote'] == ['InterestRate.ZAR'], 'the strip without it did not re-solve'

    # a block this emitter cannot read - an older book's, authored before the conventions rode
    # beside the quotes - is NAMED and left standing rather than taking the whole tick down
    values = [row['Quoted_Market_Value'] for row in block['Points']]
    document = json.loads(curve_desk.read_text())
    del document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices'][
        CURVE_BLOCK]['instrument']['Spot_Days']
    curve_desk.write_text(json.dumps(document, indent=2), newline='\n')

    result, outcome, asked = curve_tick(monkeypatch, canned(
        {security: value + 1.0 for security, value in prints.items()}))

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['held_out'] == ["{} left as it stands - 'Spot_Days'".format(CURVE_BLOCK)]
    assert asked == [], 'a block with no conventions to re-roll under was still asked about'
    assert [row['Quoted_Market_Value'] for row in curve_block(curve_desk)['Points']] == values


def test_a_tick_rolling_the_book_names_a_block_it_cannot_read_once(curve_desk, monkeypatch):
    """A BLOCK THE EMITTER CANNOT READ IS NAMED ONCE on a tick whose prints roll the book: the trip
    names it, the roll re-reading every block onto the new day names it again, and `held_out`
    carries the one line.

    Killing mutation: `curve_edit` joining the caller's held rows and the roll's without
    `dict.fromkeys`, so the ZAR block is named twice.
    """
    dollars = [dict(row, security='USD{} Curncy'.format(row['tenor'])) for row in USD_ROWS]
    assert set_up_curve(rows=dollars, curve='USD', currency='USD').status_code == 200
    document = json.loads(curve_desk.read_text())
    del document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices'][
        CURVE_BLOCK]['instrument']['Spot_Days']
    curve_desk.write_text(json.dumps(document, indent=2), newline='\n')

    result, outcome, _ = curve_tick(monkeypatch, canned(
        {row['security']: row['quote'] for row in dollars}, stamp='2024-07-05'))

    assert result['status'] == 'done' and outcome['written'] is True, outcome
    assert outcome['base_date'] == '2024-07-05'
    assert outcome['held_out'] == ["{} left as it stands - 'Spot_Days'".format(CURVE_BLOCK)]


def test_a_rolled_base_date_re_authors_the_curve_rather_than_refusing(curve_desk, monkeypatch):
    """A TICK CANNOT CARRY A ROLLED DATE. `Effective_Date` and `Maturity_Date` are structure, so
    the value guard refuses them - rightly, since it cannot tell a rolled date from a mis-authored
    one - and the block is RE-AUTHORED from its own rows and conventions instead, which is what
    putting the conventions on the block bought. The strip three days later is the same benchmarks
    on new dates, and it solves.
    """
    document = json.loads(curve_desk.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    before = [row['Deal']['Maturity_Date'] for row in market['Market Prices'][
        CURVE_BLOCK]['instrument']['Points']]
    market['System Parameters']['Base_Date'] = {'.Timestamp': '2024-07-01'}
    document['Calc']['Calculation']['Base_Date'] = {'.Timestamp': '2024-07-01'}
    curve_desk.write_text(json.dumps(document, indent=2), newline='\n')

    result, outcome, _ = curve_tick(monkeypatch, canned(
        {row['security']: row['quote'] for row in CURVE_ROWS}))
    block = curve_block(curve_desk)

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['reauthored'] == [CURVE_BLOCK] and outcome['held_out'] == []
    assert [row['Deal']['Maturity_Date'] for row in block['Points']] != before
    assert [row['Deal']['Effective_Date'] for row in block['Points'][2:]] == [
        {'.Timestamp': '2024-07-01'}] * 4, 'a spot swap that did not re-roll onto the new base date'
    assert outcome['rewrote'] == ['InterestRate.ZAR']


def test_the_date_verb_sets_both_dates_and_re_rolls_every_curve_onto_them(curve_desk):
    """A DESK SETS THE DATE TO ANYTHING. The book carries it twice - the day a curve's benchmarks
    roll off and the day the pricers run on - and this verb moves both together, forward as readily
    as back, re-authoring every curve block on the new day from its own rows and conventions. The
    same benchmarks and the same quotes on new dates, and the strip still solves at par as of the
    day the book now claims, which is what says the re-roll and the re-solve agree.

    A block too old to carry the conventions it was authored under has nothing to re-roll with: it
    is NAMED and left exactly as it stands, the refusal the tick answers with.

    Killing mutations: stamping one of the two dates and not the other (`Calculation.Base_Date` or
    `System Parameters.Base_Date` stands at the old day); handing `curve_quotes` no date, so the
    blocks are re-authored on the day the book already had and the maturities never move.
    """
    before = [row['Deal']['Maturity_Date'] for row in curve_block(curve_desk)['Points']]

    for day in ('2024-09-30', '2024-01-15'):
        answer = CLIENT.post('/book/date', json={'base_date': day})
        outcome = answer.json()
        document = json.loads(curve_desk.read_text())
        block = curve_block(curve_desk)

        assert answer.status_code == 200, outcome
        assert outcome['written'] is True and outcome['base_date'] == day
        assert outcome['reauthored'] == [CURVE_BLOCK] and outcome['held_out'] == []
        assert outcome['rewrote'] == ['InterestRate.ZAR']
        assert document['Calc']['Calculation']['Base_Date'] == {'.Timestamp': day}
        assert document['Calc']['MergeMarketData']['ExplicitMarketData'][
            'System Parameters']['Base_Date'] == {'.Timestamp': day}
        assert [row['Tenor'] for row in block['Points']] == [row['tenor'] for row in CURVE_ROWS]
        assert [row['Quoted_Market_Value'] for row in block['Points']] == [
            row['quote'] for row in CURVE_ROWS], 'a re-roll that moved a quote'
        assert [row['Deal']['Maturity_Date'] for row in block['Points']] != before
        assert abs(par_residuals(curve_desk)).max() < 1e-6

    points = curve_block(curve_desk)['Points']
    document = json.loads(curve_desk.read_text())
    del document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices'][
        CURVE_BLOCK]['instrument']['Spot_Days']
    curve_desk.write_text(json.dumps(document, indent=2), newline='\n')
    standing = CLIENT.post('/book/date', json={'base_date': {'.Timestamp': '2024-01-10'}}).json()

    assert standing['held_out'] == ["{} left as it stands - 'Spot_Days'".format(CURVE_BLOCK)]
    assert standing['reauthored'] == [] and standing['base_date'] == '2024-01-10'
    assert curve_block(curve_desk)['Points'] == points, 'a block with no conventions was re-rolled'


@pytest.mark.parametrize('fixture, rewrote', [
    ('desk', []), ('book', []), ('curve_desk', ['InterestRate.ZAR'])])
def test_the_date_verb_solves_only_what_the_book_quotes(fixture, rewrote, request):
    """A family declared before its first quote block has nothing to fit and a book declaring no
    bootstrapper solves nothing: each moves both dates and keeps every factor it carries, while a
    book with a curve block re-solves it.

    Killing mutations: the bootstrap's no-factor error unguarded (`wrote no FXVol.* price factor`);
    the roll asking a book declaring none to bootstrap (`declares no Bootstrapper Configuration`).
    """
    path = request.getfixturevalue(fixture)
    before = json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    answer = CLIENT.post('/book/date', json={'base_date': '2024-07-01'})
    document = json.loads(path.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']

    assert answer.status_code == 200, answer.json()
    assert answer.json()['rewrote'] == rewrote
    assert document['Calc']['Calculation']['Base_Date'] == market['System Parameters'][
        'Base_Date'] == {'.Timestamp': '2024-07-01'}
    assert sorted(market['Price Factors']) == sorted(before['Price Factors']), 'a factor dropped'
    assert sorted(name for name, factor in market['Price Factors'].items()
                  if before['Price Factors'][name] != factor) == rewrote


def test_a_later_print_rolls_the_books_date_through_the_tick_and_an_older_one_does_not(
        curve_desk, monkeypatch):
    """WHEN WE BOOTSTRAP THE CURVE WE KNOW WHEN IT WAS SNAPPED. The tick authors on the latest
    print it came back with: where that is later than the day the book stands at, both of the
    book's dates roll onto it and the block is RE-AUTHORED there rather than value-ticked, so a
    book fetched with Friday's quotes is dated Friday and its benchmarks mature off Friday.

    An older print is evidence about a QUOTE and never a valuation date, so the second tick moves
    the values alone and leaves the dates where the first one put them - the block `updated`, its
    plan standing.

    Killing mutations: dropping the book's own date from `snap_date`'s floor, so the second tick
    rolls the book back onto 2024-07-02; authoring on the book's date rather than on the snap, so
    the first tick leaves both dates at 2024-06-28 and reports no re-authoring at all.
    """
    prints = {row['security']: row['quote'] for row in CURVE_ROWS}
    before = [row['Deal']['Maturity_Date'] for row in curve_block(curve_desk)['Points']]

    result, outcome, _ = curve_tick(monkeypatch, canned(prints, stamp='2024-07-05'))
    document = json.loads(curve_desk.read_text())
    block = curve_block(curve_desk)

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['base_date'] == '2024-07-05' and outcome['reauthored'] == [CURVE_BLOCK]
    assert document['Calc']['Calculation']['Base_Date'] == {'.Timestamp': '2024-07-05'}
    assert document['Calc']['MergeMarketData']['ExplicitMarketData'][
        'System Parameters']['Base_Date'] == {'.Timestamp': '2024-07-05'}
    assert all(row['Timestamp'] == {'.Timestamp': '2024-07-05'} for row in block['Points'])
    assert [row['Deal']['Maturity_Date'] for row in block['Points']] != before
    assert abs(par_residuals(curve_desk)).max() < 1e-6

    moved = {security: value + 0.1 for security, value in prints.items()}
    result, outcome, _ = curve_tick(monkeypatch, canned(moved, stamp='2024-07-02'))

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['base_date'] == '2024-07-05' and outcome['reauthored'] == []
    assert outcome['updated'] == [CURVE_BLOCK], 'a print older than the book re-authored it'
    assert [row['Quoted_Market_Value'] for row in curve_block(curve_desk)['Points']] == list(
        moved.values())
    assert json.loads(curve_desk.read_text())['Calc']['Calculation']['Base_Date'] == {
        '.Timestamp': '2024-07-05'}


def test_a_row_the_screen_held_out_dates_nothing(curve_desk, monkeypatch):
    """A HELD-OUT ROW KEEPS THE NUMBER IT HAD AND DATES NOTHING: the snap is taken over the rows
    that priced. The book is stated back to 2024-06-20 under rows stamped 2024-06-28; a tick whose
    prints come back on 2024-06-25 with the 5Y refused dates the write 2024-06-25, the 5Y held out
    under its own stamp.

    Killing mutation: `snap_date` reading every row it is handed (`if ir_curve.asked(row)`
    dropped), so the held-out 5Y's 2024-06-28 dates the write.
    """
    assert CLIENT.post('/book/date', json={'base_date': '2024-06-20'}).status_code == 200
    result, outcome, _ = curve_tick(monkeypatch, canned(
        {row['security']: row['quote'] for row in CURVE_ROWS}, dead=['SASW5 BGN Curncy'],
        stamp='2024-06-25'))
    points = {row['Tenor']: row for row in curve_block(curve_desk)['Points']}

    assert result['status'] == 'done' and outcome['written'] is True, outcome
    assert outcome['base_date'] == '2024-06-25', 'a row that did not price dated the write'
    assert (points['5Y']['Use'], points['5Y']['Timestamp']) == ('No', {'.Timestamp': '2024-06-28'})


def test_a_curve_set_up_off_a_later_print_rolls_the_book_and_every_other_curve(
        curve_desk, monkeypatch):
    """A SNAP IS A DATE, through the verb as through the tick. The desk sets the ZAR curve up
    again quoting no row itself, so the terminal prices every one of them; the prints come back
    dated after the day the book stands at, the book rolls onto them, and the USD curve beside it
    is RE-AUTHORED there too in the same write - two curves dated differently being one of them
    solved for a day nobody asked about. Both still reprice at par afterwards.

    Killing mutations: leaving the other blocks where they stood on a roll, so the USD strip keeps
    its June maturities under a July book; taking the snap off the book's date rather than off the
    prints, so nothing rolls and the ZAR block is authored in June.
    """
    assert set_up_curve(rows=USD_ROWS, curve='USD', currency='USD').status_code == 200
    dollars = [row['Deal']['Maturity_Date'] for row in curve_block(curve_desk, 'USD')['Points']]
    canned_terminal(monkeypatch, canned(
        {row['security']: row['quote'] for row in CURVE_ROWS}, stamp='2024-07-05'))

    answer = set_up_curve(rows=[{'tenor': row['tenor'], 'security': row['security']}
                                for row in CURVE_ROWS])
    outcome = answer.json()
    document = json.loads(curve_desk.read_text())

    assert answer.status_code == 200, outcome
    assert outcome['base_date'] == '2024-07-05' and outcome['block'] == CURVE_BLOCK
    assert outcome['reauthored'] == ['InterestRatePrices.USD', CURVE_BLOCK]
    # the USD FACTOR is unmoved: a week's roll leaves an ON/1Y/2Y/5Y strip on the same year
    # fractions off the same quotes, so a curve is a function of its tenors and not of its dates
    assert outcome['rewrote'] == ['InterestRate.ZAR'] and outcome['held_out'] == []
    assert document['Calc']['Calculation']['Base_Date'] == {'.Timestamp': '2024-07-05'}
    assert [row['Deal']['Maturity_Date']
            for row in curve_block(curve_desk, 'USD')['Points']] != dollars
    assert abs(par_residuals(curve_desk, 'USD')).max() < 1e-6
    assert abs(par_residuals(curve_desk)).max() < 1e-6

    # the read verb says both: the day every block is authored on, and the day each was snapped
    read = CLIENT.get('/book/curve', params={'curve': 'USD'}).json()
    assert read['base_date'] == '2024-07-05'
    assert read['curves']['InterestRatePrices.USD']['snapped'] == '2024-06-28'


@pytest.mark.parametrize('verb', ['curve', 'tick'])
def test_a_tick_landing_while_the_terminal_priced_the_rows_refuses_rather_than_rolling_back(
        curve_desk, monkeypatch, verb):
    """A SNAP NEVER ROLLS A BOOK BACK, and the terminal round trip is the one window where it
    could: the curve verb or the tick reads the book, spends minutes pricing its rows, and writes
    against a book a tick may have rolled since. Rather than stamping the day it read, the write
    refuses BY NAME with both days in it and touches nothing - a curve dated behind its own book
    has a front whose accrual already started, which is no benchmark at all. One rule, in the
    edit both write through (`curve_edit`).

    The seam is the terminal itself: this one rolls the book forward as the request lands, which
    is a tick landing mid-trip with nothing threaded.

    Killing mutation: stamp the day the rows were authored on, and both of the book's dates go
    back to 2024-07-05 with every other block re-rolled onto it.
    """
    def tick():
        document = json.loads(curve_desk.read_text())
        stamp = {'.Timestamp': '2024-08-01'}
        document['Calc']['MergeMarketData']['ExplicitMarketData'][
            'System Parameters']['Base_Date'] = stamp
        document['Calc']['Calculation']['Base_Date'] = stamp
        curve_desk.write_text(json.dumps(document, indent=2), newline='\n')

    prints = canned({row['security']: row['quote'] for row in CURVE_ROWS}, stamp='2024-07-05')
    points = curve_block(curve_desk)['Points']
    if verb == 'curve':
        canned_terminal(monkeypatch, prints, tick)
        answer = set_up_curve(rows=[{'tenor': row['tenor'], 'security': row['security']}
                                    for row in CURVE_ROWS])
        assert answer.status_code == 422, answer.json()
        detail = answer.json()['detail']
    else:
        result, outcome, _ = curve_tick(monkeypatch, prints, tick)
        assert result['status'] == 'done' and outcome['written'] is False, outcome
        detail = '; '.join(outcome['refused'])
    document = json.loads(curve_desk.read_text())

    assert '2024-08-01' in detail and '2024-07-05' in detail and 'post it again' in detail
    # the book stands where the TICK left it, the refused set-up having written nothing
    assert document['Calc']['Calculation']['Base_Date'] == {'.Timestamp': '2024-08-01'}
    assert curve_block(curve_desk)['Points'] == points


#: A curve nothing packaged seeds, so a gate's own scope is its own: two swap years and an
#: overnight fixing, each spelled the way the strip grammar spells one.
GATE_CURVE = {'prefix': 'GATE', 'expect': 'GATE', 'currency': 'ZAR', 'years': [1, 2],
              'overnight': {'security': 'GATEON Index', 'expect': 'GATEON'}}


@pytest.fixture
def vocabulary(tmp_path, monkeypatch):
    """A `DV_HOME` of the gate's own carrying neither seed nor map - so what is read is the
    PACKAGED questionnaire and an unverified home, never this workstation's own files."""
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    if not spine.configured():
        scratch = tmp_path / '_spine_vocab'
        spine.package().init_home(scratch, 'desk')
        monkeypatch.setenv('DV_SPINE_HOME', str(scratch))
        monkeypatch.setenv('DV_SPINE_ACTOR', 'desk')
    return tmp_path / 'home'


def author_map(home, verified, rejected={}):
    """A security map the gate authors: `{path: security}` entered under its own path carrying its
    evidence, and a ledger keyed by ticker - the shape `discover.build_map` writes."""
    document = {'schema': 'derivus-bloomberg-map/1', 'generated': '2024-06-28',
                'blocks': {}, 'rejected': rejected}
    for path, security in verified.items():
        node = document['blocks']
        for part in path.split('/')[:-1]:
            node = node.setdefault(part, {})
        node[path.rsplit('/', 1)[-1]] = {'security': security, 'name': security,
                                         'last_update': '2024-06-27', 'verified': '2024-06-28'}
    os.makedirs(home, exist_ok=True)
    (home / 'security_map.json').write_text(json.dumps(document, indent=1), newline='\n')
    return document


def test_the_vocabulary_reads_back_on_a_home_that_has_never_been_verified(book, vocabulary):
    """THE VOCABULARY IS READABLE WITHOUT A TERMINAL. A home carrying neither file reads the
    packaged questionnaire completed the way a curve's conventions are, an EMPTY map rather than a
    refusal, and `provisioned` False - which is what says the candidates are a desk's claim and
    nothing has evidenced them.

    Killing mutations: `provisioned` read off the seed rather than off the map on disk, which a
    packaged-only home then reads as verified; the seed read off the desk's own file alone, which
    a home with none answers empty.
    """
    answer = CLIENT.get('/book/securities').json()

    assert answer['provisioned'] is False and answer['home'] == str(vocabulary)
    assert answer['map'] == {'generated': None, 'blocks': {}, 'rejected': {}}
    assert answer['used'] == [], 'a book with no curve block has no knot to evidence'
    assert answer['seed']['rates']['ZAR']['conventions']['front'] == 'fixings/3M'
    assert 'ZAR-ZARONIA' in answer['seed']['rates'] and 'USDZAR' in answer['seed']['fx_vol']['pairs']

    narrowed = CLIENT.get('/book/securities', params={'block': 'rates'}).json()

    assert set(narrowed['seed']) == {'rates'} and set(narrowed['map']['blocks']) == {'rates'}
    assert narrowed['seed']['rates'] == answer['seed']['rates']


def test_a_map_of_another_schema_is_refused_without_saying_where_it_sits(book, vocabulary):
    """A SECURITY MAP THIS PACKAGE DOES NOT READ IS REFUSED BY WHAT IT IS: the vocabulary read
    answers 422 naming the desk's security map, the schema it states and the one it wants, and
    what a seat does about it - never the folder of the home it sits in nor its file name, which no
    reader at a desk can act on.

    Killing mutation: the map's path put back into the refusal.
    """
    os.makedirs(vocabulary, exist_ok=True)
    (vocabulary / 'security_map.json').write_text(json.dumps(
        {'schema': 'other', 'blocks': {}}), newline='\n')
    answer = CLIENT.get('/book/securities')
    said = answer.json()['detail']

    assert answer.status_code == 422 and "the desk's security map" in said, answer.text
    assert "'other'" in said and 'a seat holding mark verifies the securities' in said, said
    assert str(vocabulary) not in said and 'security_map.json' not in said, said


def test_every_knot_names_the_print_it_was_solved_from(book, vocabulary):
    """THE IPV JOIN: a curve set up from hand-quoted rows, read back against a map authored here,
    so each knot carries the security it is quoted off, the print's own timestamp and whatever the
    terminal ever answered about that security - an entry's evidence, the verdict that rejected it,
    or `unmapped` where the map has never heard of it.

    Killing mutations: the join keyed by tenor rather than by security, which the rejected ledger
    then cannot reach since it is keyed by ticker; `unmapped` collapsed into an empty evidence
    block, which reads as a verified quote with nothing recorded.
    """
    assert set_up_curve().status_code == 200
    author_map(vocabulary,
               {'rates/ZAR/fixings/3M': 'JIBA3M Index', 'rates/ZAR/strip/1Y': 'SASW1 BGN Curncy'},
               {'SASW5 BGN Curncy': {'verdict': 'dead', 'name': 'ZAR SWAP QTR (VS 3M) 5Y',
                                     'last_update': '2007-03-26', 'error': None}})
    answer = CLIENT.get('/book/securities').json()
    used = {row['security']: row for row in answer['used']}

    assert answer['provisioned'] is True
    assert [row['tenor'] for row in answer['used']] == [row['tenor'] for row in CURVE_ROWS]
    assert used['JIBA3M Index'] == {
        'curve': 'ZAR', 'tenor': '3M', 'security': 'JIBA3M Index', 'quote': 7.41,
        'timestamp': '2024-06-28', 'use': 'Yes',
        'evidence': {'name': 'JIBA3M Index', 'last_update': '2024-06-27',
                     'verified': '2024-06-28'}}
    assert used['SASW5 BGN Curncy']['evidence'] == {
        'verdict': 'dead', 'name': 'ZAR SWAP QTR (VS 3M) 5Y', 'last_update': '2007-03-26',
        'error': None}
    assert used['SASW10 BGN Curncy']['evidence'] == {'verdict': 'unmapped'}
    assert answer['map']['blocks']['rates']['ZAR']['strip']['1Y']['security'] == 'SASW1 BGN Curncy'


def test_a_vocabulary_entry_is_merged_kept_and_refused_by_name(vocabulary):
    """A SEED ENTRY IS AN AUTHORING ACT on the desk's own file: the packaged questionnaire is the
    base a desk with none starts from, the entry is merged into it, and the answer carries the
    tickers that block now spells. The file a write replaces is kept beside it, and a spec the
    grammar cannot spell refuses BY NAME with the file untouched.

    Killing mutations: the merge validated by json alone, which lets `{'prefix': 'X'}` through and
    breaks the next verification instead; the write landing on the packaged file, which the second
    read then answers as the desk's own.
    """
    written = CLIENT.post('/book/securities', json={'block': 'rates', 'key': 'GATE',
                                                    'entry': GATE_CURVE}).json()
    seed = json.loads((vocabulary / 'seed.json').read_text())

    assert written['written'] is True and written['backup'] is None
    assert {'GATE1 BGN Curncy', 'GATE2 BGN Curncy', 'GATEON Index'} <= set(written['candidates'])
    assert seed['rates']['GATE'] == GATE_CURVE
    assert seed['rates']['ZAR']['prefix'] == 'SASW', 'the packaged questionnaire is the base'

    moved = CLIENT.post('/book/securities', json={'block': 'fx_vol', 'key': 'pillars',
                                                  'entry': [0.25]}).json()
    kept = json.loads(open(moved['backup'], encoding='utf-8').read())

    assert json.loads((vocabulary / 'seed.json').read_text())['fx_vol']['pillars'] == [0.25]
    assert kept['rates']['GATE'] == GATE_CURVE and kept['fx_vol']['pillars'] == [0.1, 0.25]

    before = (vocabulary / 'seed.json').read_bytes()
    malformed = CLIENT.post('/book/securities', json={'block': 'rates', 'key': 'BAD',
                                                      'entry': {'prefix': 'X', 'years': [1]}})
    unknown = CLIENT.post('/book/securities', json={'block': 'curves', 'key': 'ZAR', 'entry': {}})
    nameless = CLIENT.post('/book/securities', json={'entry': {}})

    assert malformed.status_code == 422 and 'rates/BAD' in malformed.json()['detail']
    assert "'expect'" in malformed.json()['detail'], 'a refusal naming no field'
    assert unknown.status_code == 422 and 'fx_vol' in unknown.json()['detail']
    assert nameless.status_code == 422 and '`block`' in nameless.json()['detail']
    assert (vocabulary / 'seed.json').read_bytes() == before

    removed = CLIENT.post('/book/securities', json={'block': 'rates', 'key': 'GATE'}).json()

    assert 'GATE' not in json.loads((vocabulary / 'seed.json').read_text())['rates']
    assert not [name for name in removed['candidates'] if name.startswith('GATE')]


def test_edits_of_the_desks_files_landing_together_each_keep_the_others(vocabulary):
    """A desk file is read, edited and written whole, so edits landing at once each keep the
    others': eight calculations saved under eight names and eight curves entered in the seed, each
    from its own thread and all released together, stand in the files afterwards beside the
    thousand calculations the desk already kept, which make each save's read and write long enough
    for the eight to meet. Every seed it replaced is kept beside it, the seven backups within one
    second each under a name of its own.

    Killing mutations: the desk-file lock dropped from either verb, so an edit meets another's write
    half-way and fails, or writes the file back without what the other wrote; a backup named to the
    second, which keeps one of the seven.
    """
    vocabulary.mkdir()
    kept = {'kept{}'.format(n): {'Object': 'BaseValuation'} for n in range(1000)}
    (vocabulary / 'calculations.json').write_text(json.dumps({'calculations': kept}))
    names = ['SEAT{}'.format(n) for n in range(8)]
    asks = [('/calculations', {'name': name, 'calculation': {'Object': 'BaseValuation'}})
            for name in names] + [('/book/securities', {'block': 'rates', 'key': name,
                                                        'entry': GATE_CURVE}) for name in names]
    together, written = threading.Barrier(len(asks)), []

    def ask(route, body):
        together.wait(timeout=30)
        written.append(CLIENT.post(route, json=body).json()['written'])

    threads = [threading.Thread(target=ask, args=edit) for edit in asks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert written == [True] * len(asks)
    assert set(CLIENT.get('/calculations').json()['calculations']) == set(kept).union(names)
    assert set(names) <= set(json.loads((vocabulary / 'seed.json').read_text())['rates'])
    assert len(list(vocabulary.glob('seed.json.bak_*'))) == len(names) - 1


def verified(request={}):
    """POST the verify verb, drain the worker, read the outcome off the result the way a poller
    does - the map write rides the run's own Stats, as a tick's book write does."""
    submitted = CLIENT.post('/book/securities/verify', json=request).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    return result, result.get('stats', {}).get('Securities', {})


def test_a_verification_needs_a_terminal_and_re_verifies_the_scope_it_is_given(
        vocabulary, monkeypatch):
    """ONLY A TERMINAL WRITES THE MAP, so a workstation whose blpapi does not import refuses at
    submission naming the seat that verifies on a terminal - no session, no queue, no file.

    With one answering, the scope is the whole act: the entry the map already carries is re-probed
    and its DRIFT named by its own path, the two names the seed spells that the map has never heard
    of are probed once and entered with their evidence, and nothing outside the scope is asked
    about at all. A second run naming securities re-asks about those and grows nothing.

    Killing mutations: the scope dropped, and the whole packaged vocabulary is re-probed - which
    `asked` measures; the recheck reading the entry's own recorded name rather than the terminal's,
    which then never drifts; the refusal naming `describe_securities` again, a tool no reader
    at a desk can call.
    """
    monkeypatch.setitem(sys.modules, 'blpapi', None)
    refused = CLIENT.post('/book/securities/verify', json={'block': 'rates'})

    assert refused.status_code == 422 and 'blpapi' in refused.json()['detail']
    assert 'a seat holding mark verifies the securities' in refused.json()['detail']
    assert '/book/' not in refused.json()['detail']
    assert not (vocabulary / 'security_map.json').exists()

    terminal = canned_terminal(monkeypatch, canned(
        {'GATE1 BGN Curncy': 7.6, 'GATE2 BGN Curncy': 7.9, 'GATEON Index': 7.3},
        names={'GATE1 BGN Curncy': 'GATE 1Y RENAMED'}, stamp=datetime.date.today().isoformat()))
    assert CLIENT.post('/book/securities', json={'block': 'rates', 'key': 'GATE',
                                                 'entry': GATE_CURVE}).status_code == 200
    author_map(vocabulary, {'rates/GATE/strip/1Y': 'GATE1 BGN Curncy'})
    result, outcome = verified({'block': 'rates', 'key': 'GATE'})
    document = json.loads((vocabulary / 'security_map.json').read_text())
    strip = document['blocks']['rates']['GATE']

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is True and outcome['verified'] == ['GATE1 BGN Curncy']
    assert outcome['added'] == {'GATE2 BGN Curncy': 'live', 'GATEON Index': 'live'}
    assert 'renamed' in outcome['drifted']['rates/GATE/strip/1Y']['drift']
    assert sorted(terminal.asked) == ['GATE1 BGN Curncy', 'GATE2 BGN Curncy', 'GATEON Index']
    assert strip['strip']['2Y']['name'] == 'GATE2 BGN Curncy'
    assert strip['strip']['2Y']['verified'] == datetime.date.today().isoformat()
    assert strip['strip']['1Y']['name'] == 'GATE1 BGN Curncy', 'a recheck rewrote the evidence'
    assert outcome['map'] == str(vocabulary / 'security_map.json')

    terminal.asked.clear()
    result, outcome = verified({'securities': ['GATE2 BGN Curncy', 'NOPE Index']})

    assert result['status'] == 'done' and outcome['added'] == {}
    assert outcome['verified'] == ['GATE2 BGN Curncy'] and outcome['unknown'] == ['NOPE Index']
    assert terminal.asked == ['GATE2 BGN Curncy'], 'a named ticker grew the map'


def test_a_rejected_ticker_is_asked_again_and_a_revived_one_lands_in_the_map(
        vocabulary, monkeypatch):
    """A REJECTION IS ONE DAY'S ANSWER AND NOT A RETIREMENT - a terminal that priced nothing that
    morning, or a name since fixed on its own side, would otherwise never be asked about again.

    So the ledger is re-probed beside the map's own entries, in the same scope: a name that prices
    now moves off the ledger into `blocks` under the path its seed spells, carrying the evidence
    that put it there and named under `revived`, and one that still fails keeps its row rewritten
    from the FRESH answer rather than the one it was rejected on.

    Killing mutations: the recheck scoped to `entries(document)` alone, which leaves `revived`
    empty and the ticker on the ledger; the ledger asked UNSCOPED, which the ZAR row outside the
    scope measures.
    """
    today = datetime.date.today().isoformat()
    stale = {'verdict': 'invalid', 'name': None, 'last_update': None, 'error': 'nothing that day'}
    terminal = canned_terminal(monkeypatch, canned(
        {'GATE1 BGN Curncy': 7.6, 'GATE2 BGN Curncy': 7.9}, dead=['GATEON Index'], stamp=today))
    assert CLIENT.post('/book/securities', json={'block': 'rates', 'key': 'GATE',
                                                 'entry': GATE_CURVE}).status_code == 200
    author_map(vocabulary, {'rates/GATE/strip/1Y': 'GATE1 BGN Curncy'},
               rejected={'GATE2 BGN Curncy': dict(stale), 'GATEON Index': dict(stale),
                         'SASW30 BGN Curncy': dict(stale)})
    result, outcome = verified({'block': 'rates', 'key': 'GATE'})
    document = json.loads((vocabulary / 'security_map.json').read_text())

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['revived'] == {'rates/GATE/strip/2Y': 'GATE2 BGN Curncy'}
    assert document['blocks']['rates']['GATE']['strip']['2Y'] == {
        'security': 'GATE2 BGN Curncy', 'name': 'GATE2 BGN Curncy',
        'last_update': today, 'verified': today}
    assert 'GATE2 BGN Curncy' not in document['rejected'], 'revived and still rejected'
    assert document['rejected']['GATEON Index'] == {
        'verdict': 'invalid', 'name': None, 'last_update': None,
        'error': REFUSED}, 'a stale ledger row survived its own probe'
    assert document['rejected']['SASW30 BGN Curncy'] == stale
    assert 'SASW30 BGN Curncy' not in terminal.asked, 'the ledger was asked outside the scope'
    # the entry half is quiet while the ledger moves, and a revived name is not then grown again
    assert outcome['drifted'] == {} and outcome['added'] == {}


#: A EUR/JPY cross-currency swap on a USD book: every factor it reaches is one the book lacks, and
#: none of them is a factor the book's own cashflow reaches - which is what a candidate walk has to
#: answer for and a whole-book walk cannot.
XCCY = {'Object': 'MtMCrossCurrencySwapDeal', 'Reference': 'XC1', 'MtM_Side': 'Pay',
        'Pay_Currency': 'EUR', 'Pay_Interest_Rate': 'EUR', 'Pay_Discount_Rate': 'EUR',
        'Pay_Rate_Type': 'Floating', 'Receive_Currency': 'JPY', 'Receive_Interest_Rate': 'JPY',
        'Receive_Discount_Rate': 'JPY', 'Receive_Rate_Type': 'Floating',
        'Principal_Exchange': 'Start_Maturity', 'Effective_Date': BASE,
        'Maturity_Date': BASE + pd.DateOffset(years=3)}

#: The equity binary completed, so it is a deal the booking would take - which is what makes its
#: three unseeded factors a VOCABULARY answer rather than an authoring one.
EQUITY_DEAL = dict(BINARY, Payoff=AMOUNT)


def dependencies(**request):
    """The walk over a CANDIDATE, as a model asks for it."""
    return CLIENT.post('/book/dependencies', content=dump(request), headers=JSON).json()


def factor_rows(answer):
    return {row['factor']: row for row in answer['factors']}


def test_the_walk_names_what_a_trade_needs(book, vocabulary):
    """THE WALK IS THE ENGINE'S OWN DISCOVERY, re-emitted: a candidate spliced the way the what-if
    splices one, its subtree walked against the book's market data, and every factor answered with
    the seed entry that would supply it - the block, the key, how many securities the seed spells
    and how many a terminal has verified. Nothing is priced and nothing is written.

    A factor type this desk's vocabulary spells nothing for is reported as honestly: `supply` null
    and a note, never a guess at an equity's ticker; one the seed supplies carries the note saying
    who sets it up off which entry.

    Killing mutations: the walk reading the whole book instead of the candidate - `InterestRate.ZAR`
    and `FxRate.ZAR` are the book's own cashflow's; the pair looked up in one spelling only, which
    leaves `FxRate.JPY` unsuppliable because the seed spells `USDJPY` and not `JPYUSD`; a supplied
    factor's note left for a client to word.
    """
    before = book.read_bytes()
    answer = dependencies(deal=XCCY)
    rows = factor_rows(answer)

    assert answer['base_currency'] == 'USD' and answer['deal_path'] == '1'
    assert [name for name, row in rows.items() if row['status'] == 'missing'] == [
        'FxRate.EUR', 'FxRate.JPY', 'InterestRate.EUR', 'InterestRate.JPY']
    assert rows['InterestRate.EUR']['supply'] == {
        'block': 'rates', 'key': 'EUR', 'securities': 24, 'verified': 0, 'conventions': True}
    assert rows['InterestRate.EUR']['note'] == (
        "a seat holding mark sets it up off the desk's rates entry EUR")
    # the pair is the one that ROUTES the currency against the base, either spelling of it
    assert rows['FxRate.EUR']['supply'] == {
        'block': 'fx_spot', 'key': 'EURUSD', 'securities': 1, 'verified': 0}
    assert rows['FxRate.JPY']['supply']['key'] == 'USDJPY'
    assert rows['FxRate.USD'] == {'factor': 'FxRate.USD', 'status': 'resolved', 'supply': None}
    assert 'InterestRate.ZAR' not in rows, 'the walk answered for the book, not the candidate'
    assert book.read_bytes() == before

    equity = factor_rows(dependencies(deal=json.loads(dump(EQUITY_DEAL))))

    assert equity['EquityPrice.EQ']['supply'] is None
    assert 'EquityPrice' in equity['EquityPrice.EQ']['note']

    # a curve entry a desk spells without its conventions cannot be authored, and the walk says so
    # rather than answering `true` for a questionnaire nobody wrote
    assert CLIENT.post('/book/securities', json={
        'block': 'rates', 'key': 'GATE', 'entry': GATE_CURVE}).status_code == 200
    gated = dict(json.loads(dump(XCCY)), Pay_Interest_Rate='GATE', Pay_Discount_Rate='GATE')
    supply = factor_rows(dependencies(deal=gated))['InterestRate.GATE']['supply']

    assert supply['conventions'] is False and supply['block'] == 'rates'
    assert book.read_bytes() == before


def test_the_walk_refuses_by_name_what_it_cannot_walk(book, vocabulary):
    """A REFUSAL NAMES THE THING AND THE REMEDY, and a 500 is neither. The candidate body is the
    whole surface: no `deal`, a null one, a `deal_path` beside it, and a deal whose `Object` names
    no type - which `POST /book/deals` refuses in words this verb hands back verbatim, since a
    misspelt type reaches nothing and a walk that answered it would tell a model the market is fine.

    Killing mutations: `request['deal']` unguarded, which is a `TypeError` out of the walk and a
    bare `'deal'` for an empty body; the `deal_path` in a POST body ignored, which makes two verbs
    a model uses back to back disagree about one request; the authoring verdict skipped, which
    walks a `CrossCurrencySwap` clean.
    """
    before = book.read_bytes()
    malformed = {'Object': 'CrossCurrencySwap', 'Reference': 'T', 'Pay_Currency': 'EUR'}
    answers = {name: CLIENT.post('/book/dependencies', content=dump(body), headers=JSON)
               for name, body in (('empty', {}), ('null', {'deal': None}),
                                  ('both', {'deal': XCCY, 'deal_path': '0'}),
                                  ('nameless', {'deal': malformed}))}

    for name, answer in answers.items():
        assert answer.status_code == 422, (name, answer.json())
    assert '`deal`' in answers['empty'].json()['detail']
    assert 'what the book itself needs is read without one' in answers['null'].json()['detail']
    assert 'names both' in answers['both'].json()['detail']
    assert answers['nameless'].json()['detail'] == CLIENT.post(
        '/book/deals', content=dump({
            'agreement': DEFAULT_SET, 'quantity': 1.0, 'execution_reference': 'EXEC-MAL',
            'deal': malformed}), headers=JSON).json()['refused'][0]
    assert 'CrossCurrencySwap' in answers['nameless'].json()['detail']
    assert book.read_bytes() == before


def test_a_subtree_is_a_portfolio(tmp_path, vocabulary):
    """`?deal_path=` IS THE PORTFOLIO. One netting set of a two-set book answers that set's factors
    and no others, which is what makes the walk usable per counterparty rather than per book.

    Killing mutation: the path ignored - both sets then answer the union, and the ZAR set claims
    the USD deal's discount curve.
    """
    document = json.loads(dump(job(deals=())))
    for name in ('CPTY_CP1', 'CPTY_CP2'):
        document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
            'SurvivalProb.' + name] = json.loads(dump({
                'Recovery_Rate': 0.4, 'Curve': utils.Curve([], [[0.0, 0.0], [10.0, 0.2]])}))
    document['Calc']['Deals']['Deals']['Children'] = [
        {'Instrument': {'.Deal': bare_netting_set(reference)},
         'Children': [{'Instrument': {'.Deal': json.loads(dump(deal))}}]}
        for reference, deal in (('CP1', CASHFLOW),
                                ('CP2', dict(CASHFLOW, Reference='CF2', Currency='USD',
                                             Discount_Rate='USD')))]
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        zar = CLIENT.get('/book/dependencies', params={'deal_path': '0'}).json()
        usd = CLIENT.get('/book/dependencies', params={'deal_path': '1'}).json()
        whole = CLIENT.get('/book/dependencies').json()

        assert sorted(factor_rows(zar)) == ['FxRate.USD', 'FxRate.ZAR', 'InterestRate.USD',
                                            'InterestRate.ZAR', 'SurvivalProb.CPTY_CP1']
        assert sorted(factor_rows(usd)) == ['FxRate.USD', 'InterestRate.USD',
                                            'SurvivalProb.CPTY_CP2']
        assert sorted(factor_rows(whole)) == sorted(set(factor_rows(zar)) | set(factor_rows(usd)))
        assert all(row['status'] == 'resolved' for row in whole['factors'])
    finally:
        service.BOOK = None


def seeded_map(home, *scopes, rejected={}):
    """A security map carrying every candidate the seed spells for each `(block, key)` scope,
    built by the emitter a discovery run builds one with - a workstation whose terminal has already
    answered for exactly those names, so a set-up over them probes nothing. `rejected` puts named
    candidates on the ledger instead, which is what a re-ask is measured against."""
    from derivus_bloomberg import discover

    document = {'schema': 'derivus-bloomberg-map/1', 'generated': '2024-06-28',
                'blocks': {}, 'rejected': {}}
    for scope in scopes:
        seed = service.scoped_seed(service.desk_seed(), *scope)
        grown = discover.build_map(seed, [
            discover.Verdict(candidate, 'rejected' if candidate.security in rejected else 'live',
                             candidate.security, '2024-06-27', None)
            for candidate in discover.candidates_from_seed(seed)], '2024-06-28')
        for block, section in grown['blocks'].items():
            document['blocks'].setdefault(block, {}).update(section)
        document['rejected'].update(grown['rejected'])
    os.makedirs(home, exist_ok=True)
    (home / 'security_map.json').write_text(json.dumps(document, indent=1), newline='\n')
    return document


def seeded_candidates(*scopes):
    """Every security the seed spells in the named scopes, with the NAME a terminal would have to
    answer for each to verify - the `expect` fragments `discover.verify` holds a name to."""
    from derivus_bloomberg import discover

    return {candidate.security: ' '.join(candidate.expect) for scope in scopes
            for candidate in discover.candidates_from_seed(
                service.scoped_seed(service.desk_seed(), *scope))}


def seeded_rows_of(curve):
    """The seeded benchmark rows of one curve, in the order the strip is spelled - what a gate
    names when it wants a ticker of its own to kill."""
    from derivus_bloomberg import ir_curve

    return ir_curve.seeded_rows(service.desk_seed(), curve)


def setup_terminal(monkeypatch, *scopes, stamps={}, dead=(), answering=None, **prints):
    """The seams a set-up meets, canned: a terminal answering every security the seed spells in
    `scopes` - at the NAME each candidate expects, so a probe verifies rather than mismatching, and
    at today's clock unless `stamps` dates one of them back - with `prints` naming the spots, `dead`
    refused and `answering()` run as each request lands, and the surface fetch handed back the
    gate's own snapshot for the pair it was asked about.

    THE FRESHNESS CHECK IS NOT STUBBED: `security_map.stale` runs against this terminal's own
    `LAST_UPDATE_DT`, so a set-up gate pays for the check a late print has to trip. `asked` is
    every security the job handed over and `fetched` every surface it took.
    """
    import derivus_bloomberg

    named = seeded_candidates(*scopes)
    terminal = canned_terminal(monkeypatch, canned(
        dict({security: 3.0 for security in named}, **prints), dead=dead,
        stamp=datetime.date.today().isoformat(), stamps=stamps, names=named), answering)
    terminal.fetched = []
    monkeypatch.setattr(derivus_bloomberg, 'fetch_fx_vol', lambda source, definition: (
        terminal.fetched.append(definition.pair) or fx_vol_snapshot(definition.pair)))
    return terminal


@pytest.fixture
def desk_setup(tmp_path, monkeypatch):
    """A USD-base book a market can be set up onto: the one-cashflow market with the FX vol
    bootstrapper declared, and a `DV_HOME` of the gate's own carrying neither seed nor map - so the
    vocabulary read is the PACKAGED questionnaire and this workstation's own files are never
    touched."""
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(sections={'Bootstrapper Configuration': {'FXVol': {}}}),
                             monkeypatch, indent=2)
    yield path
    service.BOOK = None


def set_up(request):
    """POST the set-up verb, drain the worker, read the outcome off the result the way a poller
    does - the book write rides the run's own Stats, as a tick's does."""
    submitted = CLIENT.post('/book/setup', json=request).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    return result, result.get('stats', {}).get('Setup', {})


def test_a_pair_is_set_up_and_then_quotes(desk_setup, tmp_path, monkeypatch):
    """THE WHOLE MOVE IN ONE VERB. A desk names a pair the book has no market for; what comes back
    is a book that quotes it - the surface, the new currency's spot and its curve installed and
    bootstrapped in ONE write, and a collar on that pair solved to zero off what was written.

    THE SPOT IS ON THE ENGINE'S AXIS, and both directions are gated: `EURUSD` prices one euro in
    dollars, so `FxRate.EUR.Spot` IS the print, while `USDJPY` prices one dollar in yen, so
    `FxRate.JPY.Spot` is its reciprocal. `check` names what a trader should look at - a curve set
    up on conventions nobody here declared, and a surface the base currency is neither leg of.

    A second set-up of the same pair asks no terminal and writes nothing: the want-list is empty.
    A pair stated in any spelling of it reaches the same seed entry.

    Killing mutations: the spot installed un-crossed, which puts 157.25 on `FxRate.JPY` and makes
    a yen worth 157 dollars; the walk not narrowed to the pair, which installs the whole book's
    want-list; the check rows dropped, which is a curve priced off conventions nobody read; the
    pair not normalised, which sends `eurzar` to a seed that spells `EURZAR`; the cross's row
    naming `POST /book/model` for the tool that fits it, a route its reader cannot post to.
    """
    home = tmp_path / 'home'
    seeded_map(home, ('fx_vol', 'EURZAR'), ('fx_vol', 'USDJPY'), ('fx_spot', 'EURUSD'),
               ('fx_spot', 'USDJPY'), ('rates', 'EUR'), ('rates', 'JPY'))
    terminal = setup_terminal(
        monkeypatch, ('fx_vol', 'EURZAR'), ('fx_vol', 'USDJPY'), ('fx_spot', 'EURUSD'),
        ('fx_spot', 'USDJPY'), ('rates', 'EUR'), ('rates', 'JPY'),
        **{'EURUSD BGN Curncy': 1.0855, 'USDJPY BGN Curncy': 157.25})
    before = CLIENT.get('/book').json()['etag']

    result, outcome = set_up({'pair': 'eur/zar'})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is True and outcome['refused'] == []
    assert outcome['installed'] == ['FXVol.EUR.ZAR', 'FxRate.EUR', 'InterestRate.EUR']
    assert outcome['not_supplied'] == [] and outcome['held_out'] == []
    assert outcome['discovered'] == {'added': {}, 'revived': {}}
    assert sorted(market['Market Prices']) == ['FXVolPrices.EUR.ZAR', 'InterestRatePrices.EUR']
    assert market['Price Factors']['FxRate.EUR'] == {'Spot': 1.0855, 'Interest_Rate': 'EUR'}
    assert market['Bootstrapper Configuration']['InterestRate']['Prices'] == 'InterestRate'
    assert abs(par_residuals(desk_setup, 'EUR')).max() < 1e-6, 'a benchmark that does not reprice'
    assert any('EUR was set up on the conventions this build ships' in row
               for row in outcome['check']), outcome['check']
    assert ('FXVol.EUR.ZAR is a cross - USD is neither leg, so its spot model is fitted for the '
            'pair: a seat holding mark calibrates it for EUR.ZAR') in outcome['check']
    # ONE write: the etag the job answers with is the file's, and nothing else moved it
    assert outcome['etag'] == CLIENT.get('/book').json()['etag'] != before

    result, outcome = set_up({'pair': 'USDJPY'})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['installed'] == ['FXVol.USD.JPY', 'FxRate.JPY', 'InterestRate.JPY']
    assert market['Price Factors']['FxRate.JPY']['Spot'] == pytest.approx(1.0 / 157.25)
    assert not [row for row in outcome['check'] if 'cross' in row], 'a USD leg read as a cross'

    terminal.asked.clear()
    standing = desk_setup.read_bytes()
    result, quiet = set_up({'pair': 'EUR.ZAR'})

    assert result['status'] == 'done' and quiet['written'] is False and quiet['installed'] == []
    # EVERY answer carries the same keys, so a refusal is read exactly as a landing is
    assert quiet['refused'] == [] and quiet['not_supplied'] == [] and quiet['held_out'] == []
    assert quiet['check'] == [] and quiet['discovered'] == {'added': {}, 'revived': {}}
    assert terminal.asked == [], 'a set-up with nothing missing asked the terminal'
    assert desk_setup.read_bytes() == standing

    # and the market that was set up prices the trade it was set up for
    spot = (market['Price Factors']['FxRate.EUR']['Spot']
            / market['Price Factors']['FxRate.ZAR']['Spot'])
    quote = quote_of('ZeroCostCollar', {'pair': 'EURZAR', 'expiry': '1Y', 'notional': AMOUNT,
                                        'notional_currency': 'EUR', 'floor': spot * 0.95})

    assert len(quote['legs']) == 2 and quote['legs'][0]['strike_market'] == pytest.approx(
        spot * 0.95)
    assert abs(quote['net']) < max(abs(leg['premium']) for leg in quote['legs']) * 1e-4


def test_a_set_up_a_bootstrap_complains_about_writes_nothing(desk_setup, tmp_path, monkeypatch):
    """A COMPLAINT REFUSES THE WHOLE WRITE and hands its messages back verbatim - the surface, the
    spot and the curve all fetched and authored, and the file byte-identical afterwards. Which is
    also what says the install is ONE write: a set-up that landed the spots or the curve before it
    bootstrapped would leave that half on disk.

    The complaint is a configured family whose quote block the engine cannot read, so the run says
    so in its own words. The map is not rewritten either - this desk's terminal had already
    verified every name in scope, and a map whose content would not change is left alone, which is
    read off its MTIME because two writers of the same document produce the same bytes.

    AND A BARE `KeyError` IS STILL A SENTENCE: a standing block the emitter cannot read is held out
    by name and still reaches the bootstrap, which asks for a key nothing wrote.

    Killing mutation: that error handed back as its repr, which names a model nothing to act on.
    """
    home = tmp_path / 'home'
    mapped = (home / 'security_map.json')
    seeded_map(home, ('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    setup_terminal(monkeypatch, ('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'),
                   **{'EURUSD BGN Curncy': 1.0855})
    document = json.loads(desk_setup.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Bootstrapper Configuration']['LogVar2FJModelParameters'] = {}
    market.setdefault('Market Prices', {})['LogVar2FJModelPrices.ZAR'] = {
        'instrument': {'Quote_Type': 'Nonsense', 'Underlying': 'ZAR', 'Discount_Rate': 'USD',
                       'Volatility': 'USD.ZAR', 'European_Options': []}}
    desk_setup.write_text(json.dumps(document, indent=2), newline='\n')
    before, stamped = desk_setup.read_bytes(), mapped.stat().st_mtime_ns

    result, outcome = set_up({'pair': 'EURZAR'})

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is False and outcome['installed'] == []
    assert any('Nonsense' in message and 'LogVar2FJModelPrices.ZAR' in message
               for message in outcome['refused']), outcome
    assert outcome['check'] == [], 'a set-up that wrote nothing told a trader to go and look'
    assert desk_setup.read_bytes() == before, 'a refused set-up moved the book'
    assert mapped.stat().st_mtime_ns == stamped, 'a map with nothing to add was rewritten'

    del market['Bootstrapper Configuration']['LogVar2FJModelParameters']
    del market['Market Prices']['LogVar2FJModelPrices.ZAR']
    # an older book's curve block: no conventions beside the quotes and no deal under the row
    market['Market Prices']['InterestRatePrices.OLD'] = {'instrument': {
        'Currency': 'USD', 'Discount_Rate': '', 'Points': [
            {'Tenor': '1Y', 'Security': 'NOSUCH Index', 'Quoted_Market_Value': 1.0,
             'Use': 'Yes'}]}}
    desk_setup.write_text(json.dumps(document, indent=2), newline='\n')
    before = desk_setup.read_bytes()

    result, outcome = set_up({'pair': 'EURZAR'})

    assert result['status'] == 'done' and outcome['written'] is False, result
    assert outcome['refused'] == ['the bootstrap asked for Deal and this market does not carry it']
    assert [row for row in outcome['held_out'] if row.startswith('InterestRatePrices.OLD left as')]
    assert desk_setup.read_bytes() == before, 'a refused set-up moved the book'


def test_a_late_print_refuses_the_whole_set_up(desk_setup, tmp_path, monkeypatch):
    """A LATE PRINT REFUSES THE TRIP, as it does on the tick. The check runs over every wanted
    surface AND every wanted spot BEFORE anything is fetched, so a dead series never reaches a
    book: `written` false, the refusal naming the security and its date, nothing fetched, and the
    file byte-identical - not a curve and a spot installed beside a surface that never arrived.

    The spot half is gated the same way, since a spot is the number every deal in the book
    reprices off.

    Killing mutation: the freshness check deleted, or moved after the fetch - the curve and the
    spot then install and the answer reads `written: true` with a `refused` list beside it.
    """
    home = tmp_path / 'home'
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    seeded_map(home, *scopes)
    spot = {'EURUSD BGN Curncy': 1.0855}
    terminal = setup_terminal(monkeypatch, *scopes, stamps={'EURZAR25R1Y BGN Curncy': '2019-01-01'},
                              **spot)
    before = desk_setup.read_bytes()

    result, outcome = set_up({'pair': 'EURZAR'})

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is False and outcome['installed'] == []
    assert outcome['refused'] == ['EURZAR25R1Y BGN Curncy is stale - 2019-01-01']
    assert terminal.fetched == [], 'a surface was fetched off a book that was never written'
    assert desk_setup.read_bytes() == before

    terminal = setup_terminal(monkeypatch, *scopes, stamps={'EURUSD BGN Curncy': '2019-01-01'},
                              **spot)
    result, outcome = set_up({'pair': 'EURZAR'})

    assert result['status'] == 'done' and outcome['written'] is False
    assert outcome['refused'] == ['EURUSD BGN Curncy is stale - 2019-01-01']
    assert terminal.fetched == [] and desk_setup.read_bytes() == before


def test_a_want_nothing_seeds_is_named_beside_what_was_installed(desk_setup, tmp_path,
                                                                 monkeypatch):
    """THE ANSWER'S THREE FACTS ARE INDEPENDENT. A deal reaching a euro cashflow and an equity:
    the euro half can be supplied and is installed, the equity half cannot and is named under
    `not_supplied` with the factor and the reason, and `refused` stays empty because the WRITE was
    not refused. `installed` is exactly what landed - the equity is not in it.

    THE TWO KINDS OF `not_supplied` ARE BOTH HERE: a factor nothing in the vocabulary spells at
    all, and one it spells but cannot author - a curve entry a desk wrote as a spelling with no
    conventions, which the seed's own reader refuses naming every field it lacks. The second is
    the one `installed` can lie about, because it HAS a supply and so is on the want-list.

    Killing mutations: `installed` listing the whole want-list, which claims a curve the book does
    not carry; the unsuppliable rows folded into `refused`, which tells a model the file did not
    move when it did.
    """
    assert CLIENT.post('/book/securities', json={
        'block': 'rates', 'key': 'GATE', 'entry': GATE_CURVE}).status_code == 200
    scopes = (('fx_spot', 'EURUSD'), ('rates', 'EUR'), ('rates', 'GATE'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes, **{'EURUSD BGN Curncy': 1.0855})
    euro = dict(json.loads(dump(CASHFLOW)), Reference='CFE', Currency='EUR', Discount_Rate='EUR')
    gated = dict(json.loads(dump(CASHFLOW)), Reference='CFG', Discount_Rate='GATE')
    mixed = {'Object': 'NettingCollateralSet', 'Reference': 'MIX', 'Netted': 'True',
             'Collateralized': 'False', 'Settlement_Currency': '',
             'Children': [{'Instrument': {'.Deal': deal}} for deal in
                          (euro, gated, json.loads(dump(EQUITY_DEAL)))]}

    result, outcome = set_up({'deal': mixed})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is True and outcome['refused'] == []
    assert outcome['installed'] == ['FxRate.EUR', 'InterestRate.EUR']
    assert sorted(reasons) == ['DividendRate.EQ', 'EquityPrice.EQ', 'EquityPriceVol.EQ',
                               'InterestRate.GATE']
    assert 'this desk seeds no EquityPrice' in reasons['EquityPrice.EQ']
    assert 'GATE' in reasons['InterestRate.GATE'] and 'spot_days' in reasons['InterestRate.GATE']
    assert 'EquityPrice.EQ' not in market['Price Factors']
    assert 'InterestRate.GATE' not in market['Price Factors'], 'a curve nobody could author'
    assert sorted(market['Market Prices']) == ['InterestRatePrices.EUR']


def test_a_set_up_holds_out_the_benchmark_the_screen_refuses(desk_setup, tmp_path, monkeypatch):
    """ONE DEAD TICKER IS ONE KNOT FEWER, never a refused strip: the row keeps its place, is held
    out by name in `held_out`, and the curve solves on what is left - the curve verb's own rule,
    and the reason a benchmark is screened rather than checked for freshness with the surfaces.

    Killing mutation: `held_out` dropped from the answer, which leaves a desk no way to know the
    curve it just set up is a knot short.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes, dead=['EESWE10 BGN Curncy'],
                   **{'EURUSD BGN Curncy': 1.0855})

    result, outcome = set_up({'pair': 'EURZAR'})
    block = curve_block(desk_setup, 'EUR')

    assert result['status'] == 'done' and outcome['written'] is True, outcome
    assert outcome['installed'] == ['FXVol.EUR.ZAR', 'FxRate.EUR', 'InterestRate.EUR']
    assert [row for row in outcome['held_out'] if 'EESWE10 BGN Curncy' in row], outcome['held_out']
    assert [(row['Tenor'], row['Use']) for row in block['Points'] if row['Use'] != 'Yes'] == [
        ('10Y', 'No')]
    assert any('held out' in row for row in outcome['check'])
    assert abs(par_residuals(desk_setup, 'EUR')).max() < 1e-6, 'the strip without it did not solve'


def test_the_snap_sets_the_date_for_a_set_up(desk_setup, tmp_path, monkeypatch):
    """THE SNAP SETS THE DATE. A curve authored off a terminal carries the print's own clock, so a
    book standing BEHIND those prints rolls onto them - both of its dates - and every curve block
    it already carries is re-authored there in the same write. A book standing AHEAD of them does
    not roll back: an old print is evidence about a quote, not a valuation date.

    And a book that rolls forward WHILE the terminal is pricing refuses by name rather than
    stamping the day it read, which is the one window where a set-up could date a curve behind its
    own book.

    Killing mutations: the snap never advancing the date, so the block is authored on the day the
    book stood at; the roll-back guard removed, which stamps 2024-06-28 onto a book at 2030.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    wider = scopes + (('fx_vol', 'USDZAR'), ('fx_vol', 'USDJPY'), ('fx_spot', 'USDJPY'),
                      ('rates', 'JPY'), ('rates', 'ZAR'))
    spots = {'EURUSD BGN Curncy': 1.0855, 'USDJPY BGN Curncy': 157.25}
    seeded_map(tmp_path / 'home', *scopes, ('fx_vol', 'USDZAR'))
    setup_terminal(monkeypatch, *wider, **spots)
    assert set_up_curve().status_code == 200, 'a standing curve for the roll to re-author'
    snapped = datetime.date.today().isoformat()

    result, outcome = set_up({'pair': 'EURZAR'})
    document = json.loads(desk_setup.read_text())
    stamps = document['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters']

    assert result['status'] == 'done' and outcome['written'] is True, result
    assert outcome['base_date'] == snapped
    assert stamps['Base_Date'] == {'.Timestamp': snapped}
    assert document['Calc']['Calculation']['Base_Date'] == {'.Timestamp': snapped}
    assert 'InterestRatePrices.ZAR' in outcome['reauthored'], 'a standing curve left behind'

    # a book that rolls FORWARD while the terminal is pricing: the write refuses by name with both
    # days in it rather than stamping the day it read
    seeded_map(tmp_path / 'home', *wider)
    setup_terminal(monkeypatch, *wider, answering=lambda: CLIENT.post(
        '/book/date', json={'base_date': '2030-01-02'}), **spots)
    result, outcome = set_up({'pair': 'USDJPY'})

    assert result['status'] == 'done' and outcome['written'] is False, outcome
    assert any('2030-01-02' in message and snapped in message
               for message in outcome['refused']), outcome['refused']

    # and a book standing AHEAD of the prints keeps its own day
    setup_terminal(monkeypatch, *wider, **spots)
    result, outcome = set_up({'pair': 'USDZAR'})

    assert result['status'] == 'done' and outcome['written'] is True, outcome
    assert outcome['base_date'] == '2030-01-02', 'a snap rolled the book backwards'


def test_a_set_up_reads_the_curve_its_own_seed_verified(desk_setup, tmp_path, monkeypatch):
    """ONE SEED READER. A desk that restates a curve's SPELLING without restating its conventions
    is the legacy case the seed's own fallback exists for, and it is exactly where two readings
    diverge: the want, the count, the discovery, the strip that is PRICED and the strip the Curves
    screen pre-fills must all be the one merged entry (`desk_seed`) - the desk's spelling over the
    packaged conventions - or the map is grown with one family of tickers and the curve built out
    of another, which the Securities screen then reads as `unmapped` for every knot.

    Killing mutations: the strip, or `GET /book/curve`'s `seeded`, read off the packaged entry
    where the desk's declares no conventions - the map holds `EUSA*` and the block is authored, or
    offered, from `EESWE*`.
    """
    assert CLIENT.post('/book/securities', json={
        'block': 'rates', 'key': 'EUR', 'entry': {'prefix': 'EUSA', 'expect': 'EUR SWAP (ESTR)',
                                                  'years': [1, 2, 5, 10], 'weeks': ['1W'],
                                                  'overnight': {'security': 'ESTRON Index',
                                                                'expect': 'ESTR'}}}).status_code \
        == 200
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    seeded_map(tmp_path / 'home', *scopes)
    terminal = setup_terminal(monkeypatch, *scopes, **{'EURUSD BGN Curncy': 1.0855})

    result, outcome = set_up({'pair': 'EURZAR'})
    rows = curve_block(desk_setup, 'EUR')['Points']

    assert result['status'] == 'done' and outcome['written'] is True, outcome
    assert {row['Security'] for row in rows} <= set(terminal.refdata), 'a ticker never verified'
    assert [row['Security'] for row in rows if row['Tenor'] == '10Y'] == ['EUSA10 BGN Curncy']
    assert not [row for row in rows if row['Security'].startswith('EESWE')]
    # the conventions are the packaged ones the desk did not restate, which is what makes the
    # spelling it DID restate usable at all
    assert curve_block(desk_setup, 'EUR')['Compounding'] == 'OIS'
    # and the Curves screen pre-fills off the same entry, so the strip it offers is the one priced
    seeded = CLIENT.get('/book/curve').json()['seeded']['EUR']
    assert [row['security'] for row in seeded['rows'] if row['tenor'] == '10Y'] == [
        'EUSA10 BGN Curncy']
    assert seeded['conventions']['compounding'] == 'OIS'


def test_a_set_up_installs_no_curve_the_book_does_not_discount_on(tmp_path, monkeypatch):
    """A PAIR'S WANT-LIST IS THE WALK, not a name. The book discounts its rand on `ZAR-ZARONIA`,
    so a EURZAR set-up needs the euro's market and nothing else: reading `InterestRate.ZAR` off the
    currency code would install a second rand curve nothing reads and pay the terminal for a whole
    strip to do it.

    Killing mutation: the want-list computed from `Price Factors` membership rather than from the
    engine's own walk of a vanilla option on the pair.
    """
    factors = dict(FACTORS, **{
        'FxRate.ZAR': dict(FACTORS['FxRate.ZAR'], Interest_Rate='ZAR-ZARONIA'),
        'InterestRate.ZAR-ZARONIA': FACTORS['InterestRate.ZAR']})
    del factors['InterestRate.ZAR']
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(deals=(), factors=factors, sections={
        'Bootstrapper Configuration': {'FXVol': {}}}))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'), ('rates', 'ZAR'))
        seeded_map(tmp_path / 'home', *scopes)
        terminal = setup_terminal(monkeypatch, *scopes, **{'EURUSD BGN Curncy': 1.0855})

        result, outcome = set_up({'pair': 'EURZAR'})
        market = json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

        assert result['status'] == 'done' and outcome['written'] is True, outcome
        assert outcome['installed'] == ['FXVol.EUR.ZAR', 'FxRate.EUR', 'InterestRate.EUR']
        assert 'InterestRate.ZAR' not in market['Price Factors'], 'a second rand curve'
        assert sorted(market['Market Prices']) == ['FXVolPrices.EUR.ZAR',
                                                   'InterestRatePrices.EUR']
        assert not [name for name in terminal.asked if name.startswith('SASW')], \
            'the terminal was asked for a whole rand strip nothing reads'
    finally:
        service.BOOK = None


def test_a_set_up_discovers_only_what_the_map_has_never_heard_of(desk_setup, tmp_path,
                                                                 monkeypatch):
    """DISCOVERY IS SCOPED TO WHAT WOULD SUPPLY THE WANT. A home whose map has never heard of the
    pair probes exactly the names the seed spells for its three supplying entries - the surface,
    the spot pair and the curve - and no others, which is the difference between one pair's names
    and the six hundred the packaged questionnaire spells.

    A home that already holds them probes NONE and does not rewrite the map; one holding a REJECTED
    name in scope re-asks exactly that name, because a rejection is one day's answer.

    Killing mutations: the unscoped seed handed to `discover.extend` - `asked` then carries
    `USDZARV1W BGN Curncy` and every swaption the questionnaire names; the map rewritten when
    nothing was discovered, which is invisible in the bytes and plain in the mtime.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    scoped = seeded_candidates(*scopes)
    terminal = setup_terminal(monkeypatch, ('fx_vol', 'USDZAR'), *scopes,
                              **{'EURUSD BGN Curncy': 1.0855})
    # the home already carries USDZAR: what the EURZAR set-up probes is its OWN scope regardless
    mapped = tmp_path / 'home' / 'security_map.json'
    seeded_map(tmp_path / 'home', ('fx_vol', 'USDZAR'))

    result, outcome = set_up({'pair': 'EURZAR'})
    grown = json.loads(mapped.read_text())

    assert result['status'] == 'done' and outcome['written'] is True, result
    assert set(terminal.asked) == set(scoped), 'the unscoped vocabulary reached the terminal'
    assert len(outcome['discovered']['added']) == len(scoped)
    assert set(grown['blocks']['fx_vol']['EURZAR']['quotes']['1Y']) == {
        'ATM', 'RR_0.10', 'BF_0.10', 'RR_0.25', 'BF_0.25'}
    # a grown pair lands READABLE: `expiries` is the block's own metadata rather than an entry, and
    # a surface fetch reads it before it reads a quote
    assert grown['blocks']['fx_vol']['EURZAR']['expiries']['1Y'] == 1.0

    terminal.asked.clear()
    stamped = mapped.stat().st_mtime_ns
    result, again = set_up({'pair': 'USDZAR'})

    assert result['status'] == 'done' and again['installed'] == ['FXVol.USD.ZAR'], again
    assert again['discovered'] == {'added': {}, 'revived': {}}, 'a verified map was re-probed'
    assert [name for name in terminal.asked if name.startswith('USDZARV')], 'no freshness check'
    assert not [name for name in terminal.asked if name.endswith('Curncy')
                and 'USDZAR' not in name], 'a name outside the scope was probed'
    assert mapped.stat().st_mtime_ns == stamped, 'a map with nothing to add was rewritten'


def test_a_rejected_name_in_scope_is_asked_again(desk_setup, tmp_path, monkeypatch):
    """A REJECTION IS ONE DAY'S ANSWER. A map that holds every name of the scope but carries one on
    its ledger re-asks exactly that one - not the verified entries beside it, and nothing outside
    the scope - and a name that prices now lands in the map under `revived`.

    Killing mutation: the ledger asked only where the entries are incomplete, which leaves a
    rejection standing forever on a scope that is otherwise fully verified.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    dead = 'EESWE10 BGN Curncy'
    mapped = tmp_path / 'home' / 'security_map.json'
    seeded_map(tmp_path / 'home', *scopes, ('fx_vol', 'USDZAR'), rejected={dead})
    terminal = setup_terminal(monkeypatch, ('fx_vol', 'USDZAR'), *scopes,
                              **{'EURUSD BGN Curncy': 1.0855})

    result, outcome = set_up({'pair': 'EURZAR'})
    grown = json.loads(mapped.read_text())

    assert result['status'] == 'done' and outcome['written'] is True, outcome
    assert outcome['discovered']['revived'] == {'rates/EUR/strip/10Y': dead}
    assert dead not in grown['rejected'] and outcome['discovered']['added'] == {}
    assert dead in terminal.asked
    assert not [name for name in terminal.asked if name.startswith('USDZAR')], 'out of scope'


def test_a_set_up_refuses_at_submission_and_a_routine_tick_never_discovers(
        desk_setup, tmp_path, monkeypatch):
    """ONLY A TERMINAL SETS A MARKET UP, so a workstation whose blpapi does not import refuses at
    SUBMISSION by name - no session, no queue, nothing written. A pair this desk's vocabulary does
    not spell refuses there too, naming the seat that adds it, and one stated BACKWARDS is told the
    spelling the seed carries rather than sent to add a duplicate. A `deal` the booking verb would
    refuse is refused there, in its words.

    AND A ROUTINE TICK NEVER GROWS THE MAP. The cadence values the book's spots off the pairs the
    map already carries; a currency it verified none for is named under `unrouted` and keeps the
    spot it had, and the map file does not move.
    """
    home = tmp_path / 'home'
    seeded_map(home, ('fx_vol', 'EURZAR'))
    before, stamped = desk_setup.read_bytes(), (home / 'security_map.json').stat().st_mtime_ns
    monkeypatch.setitem(sys.modules, 'blpapi', None)
    refused = CLIENT.post('/book/setup', json={'pair': 'EURZAR'})

    assert refused.status_code == 422 and 'blpapi' in refused.json()['detail']
    assert desk_setup.read_bytes() == before

    canned_terminal(monkeypatch, {})
    unseeded = CLIENT.post('/book/setup', json={'pair': 'EURNOK'})
    backwards = CLIENT.post('/book/setup', json={'pair': 'ZAREUR'})
    ambiguous = CLIENT.post('/book/setup', json={'pair': 'EURZAR', 'deal_path': '0'})
    nameless = CLIENT.post('/book/setup', content=dump(
        {'deal': {'Object': 'CrossCurrencySwap', 'Reference': 'T'}}), headers=JSON)

    assert unseeded.status_code == 422 and 'EURNOK' in unseeded.json()['detail']
    assert 'a seat holding mark names it among' in unseeded.json()['detail']
    assert '/book/' not in unseeded.json()['detail']
    assert backwards.status_code == 422
    assert backwards.json()['detail'] == 'this desk seeds EURZAR rather than ZAREUR - ask for that'
    assert ambiguous.status_code == 422 and 'deal_path' in ambiguous.json()['detail']
    assert nameless.status_code == 422 and 'CrossCurrencySwap' in nameless.json()['detail']

    bloomberg_seams(monkeypatch, provision=lambda source, as_of, on_batch=None: (
        json.loads((home / 'security_map.json').read_text()), False))
    metronome = service.Metronome(60.0, {'pairs': []})
    metronome.beat()
    service.EXECUTOR.queue.join()
    outcome = CLIENT.get('/results/{}'.format(metronome.pending)).json()['stats']['Bloomberg']

    assert outcome['written'] is True and outcome['spots'] == {}
    assert any('ZAR against USD' in message for message in outcome['unrouted']), outcome
    assert (home / 'security_map.json').stat().st_mtime_ns == stamped


def routed_prints(pair='USDZAR', value=19.0):
    """A number for every security `routed_map` verifies - the freshness check asks about the
    surface's names beside the route's, and a terminal answers for what it is asked."""
    from derivus_bloomberg.security_map import entries

    return {entry['security']: value for _, entry in entries(routed_map(pair))}


def today():
    import datetime

    return datetime.date.today().isoformat()



def test_nothing_lands_that_would_depend_on_a_block_the_write_will_not_carry(
        desk_setup, tmp_path, monkeypatch):
    """THE HOLD RULE. A curve the terminal leaves under the emitter's floor is `not_supplied` in
    the SCREEN's own words; the currency's spot is held with it, and the surface that leg belongs
    to is held with the spot. Nothing lands, because nothing left could stand on its own: a book
    that took the spot would carry an `FxRate` pointing at a curve it does not have, and the deal
    the set-up was asked to build a market for still would not book.

    Killing mutations: the hold not carried from the curve to the spot, which installs a dangling
    `FxRate.EUR`; the sub-floor strip reported as a refusal of the write rather than as a row, which
    loses the reason with it.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    seeded_map(tmp_path / 'home', *scopes)
    # every EUR benchmark but one is dead: one believed point against a floor of two
    setup_terminal(monkeypatch, *scopes,
                   dead=[row['security'] for row in seeded_rows_of('EUR')[1:]],
                   **{'EURUSD BGN Curncy': 1.0855})
    before = desk_setup.read_bytes()

    result, outcome = set_up({'pair': 'EURZAR'})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is False and outcome['installed'] == []
    assert outcome['refused'] == [], 'a want that cannot be supplied is not a refused write'
    assert sorted(reasons) == ['FXVol.EUR.ZAR', 'FxRate.EUR', 'InterestRate.EUR']
    assert 'kept 1 of 24 seeded benchmarks' in reasons['InterestRate.EUR']
    assert reasons['FxRate.EUR'] == 'held with InterestRate.EUR'
    assert reasons['FXVol.EUR.ZAR'] == 'held with FxRate.EUR'
    assert 'FxRate.EUR' not in market['Price Factors'], 'a spot against a currency with no curve'
    assert 'FXVolPrices.EUR.ZAR' not in market.get('Market Prices', {})
    assert desk_setup.read_bytes() == before


def test_what_the_write_can_complete_still_lands(desk_setup, tmp_path, monkeypatch):
    """AND THE OTHER HALF OF THE RULE: a deal wanting two currencies where one strip is dead lands
    the other one COMPLETE. The yen's curve and spot install; the euro's curve is `not_supplied`
    and its spot is held with it, so the book gains a market it can price rather than two halves.

    Killing mutation: the hold taken as a refusal of the whole write, which leaves the yen market
    unbuilt because the euro's strip was dead.
    """
    scopes = (('fx_spot', 'EURUSD'), ('rates', 'EUR'), ('fx_spot', 'USDJPY'), ('rates', 'JPY'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes,
                   dead=[row['security'] for row in seeded_rows_of('EUR')[1:]],
                   **{'EURUSD BGN Curncy': 1.0855, 'USDJPY BGN Curncy': 157.25})
    deals = [dict(json.loads(dump(CASHFLOW)), Reference='CF' + currency, Currency=currency,
                  Discount_Rate=currency) for currency in ('EUR', 'JPY')]

    result, outcome = set_up({'deal': {
        'Object': 'NettingCollateralSet', 'Reference': 'TWO', 'Netted': 'True',
        'Collateralized': 'False', 'Settlement_Currency': '',
        'Children': [{'Instrument': {'.Deal': deal}} for deal in deals]}})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is True and outcome['refused'] == []
    assert outcome['installed'] == ['FxRate.JPY', 'InterestRate.JPY']
    assert sorted(reasons) == ['FxRate.EUR', 'InterestRate.EUR']
    assert reasons['FxRate.EUR'] == 'held with InterestRate.EUR'
    assert sorted(market['Market Prices']) == ['InterestRatePrices.JPY']
    assert 'FxRate.EUR' not in market['Price Factors']
    assert market['Price Factors']['FxRate.JPY']['Interest_Rate'] == 'JPY'


def test_a_surface_is_held_with_the_leg_it_cannot_stand_on(desk_setup, tmp_path, monkeypatch):
    """THE HOLD READS THE WHOLE WANT-LIST, not only what this call trimmed, and A NEW CURRENCY IS
    A PAIR: a leg's spot can be missing before any route exists - the map verified no pair for it,
    or this desk's seed spells none - and then its CURVE cannot be fitted either, because the fit
    values that strip's own deals in the book's base and reads the `FxRate` block to do it. Spot,
    curve and the surface over them are held together, each naming what it waits on.

    Each half holds the other: on a book carrying the yen spot and no yen curve the surface waits
    on the curve, on one carrying the euro curve and no euro spot it waits on the spot, and the row
    says which.

    Killing mutations: the hold gathered from the trimmed spots alone, which lands the curve and
    the surface against a spot that is not coming - the fit then indexes `FxRate.EUR`, and the
    whole write refuses with a bare `KeyError` naming a key rather than a sentence; the curve half
    of the surface's hold dropped, which lands a surface on a leg nothing discounts.
    """
    scopes = (('fx_vol', 'EURZAR'), ('rates', 'EUR'))
    seeded_map(tmp_path / 'home', *scopes)
    # the terminal answers for EURUSD under a name no candidate expects, so the probe rejects it
    # and the map verifies no spot for the pair - the shape a desk meets before any verification
    setup_terminal(monkeypatch, *scopes, **{'EURUSD BGN Curncy': 1.0855})
    before = desk_setup.read_bytes()

    result, outcome = set_up({'pair': 'EURZAR'})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is False and outcome['installed'] == [], outcome
    assert outcome['refused'] == [], 'a want that cannot be supplied is not a refused write'
    assert sorted(reasons) == ['FXVol.EUR.ZAR', 'FxRate.EUR', 'InterestRate.EUR']
    assert 'the map verified no spot for EUR against USD' in reasons['FxRate.EUR']
    assert reasons['InterestRate.EUR'] == 'held with FxRate.EUR'
    assert reasons['FXVol.EUR.ZAR'] == 'held with FxRate.EUR'
    assert 'InterestRatePrices.EUR' not in market.get('Market Prices', {})
    assert desk_setup.read_bytes() == before

    # the other way in: the seed spells no pair for that leg at all, so the walk itself diverts it
    assert CLIENT.post('/book/securities', json={
        'block': 'fx_spot', 'key': 'pairs', 'entry': ['USDJPY', 'USDZAR']}).status_code == 200
    result, outcome = set_up({'pair': 'EURZAR'})
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and outcome['written'] is False, result
    assert outcome['refused'] == [] and outcome['installed'] == []
    assert sorted(reasons) == ['FXVol.EUR.ZAR', 'FxRate.EUR', 'InterestRate.EUR']
    assert 'the seed spells no fx_spot pair for EURUSD or USDEUR' in reasons['FxRate.EUR']
    assert reasons['FXVol.EUR.ZAR'] == 'held with FxRate.EUR'
    assert desk_setup.read_bytes() == before

    # a book carrying one half of each pair: a yen spot whose curve is dead, a euro curve whose
    # spot nothing supplies - so the surface over each is held with the other half by name
    document = json.loads(before)
    carried = document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    carried['FxRate.JPY'] = {'Domestic_Currency': None, 'Interest_Rate': 'JPY',
                             'Spot': 1.0 / 157.25}
    carried['InterestRate.EUR'] = dict(carried['InterestRate.ZAR'], Currency='EUR')
    desk_setup.write_text(json.dumps(document, indent=2), newline='\n')
    scopes = (('fx_vol', 'USDJPY'), ('rates', 'JPY'), ('fx_vol', 'EURZAR'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes,
                   dead=[row['security'] for row in seeded_rows_of('JPY')[1:]],
                   **{'EURUSD BGN Curncy': 1.0855})
    standing = desk_setup.read_bytes()

    result, outcome = set_up({'pair': 'USDJPY'})
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and outcome['written'] is False, result
    assert outcome['refused'] == [], 'the surface reached a bootstrap it cannot stand in'
    assert sorted(reasons) == ['FXVol.USD.JPY', 'InterestRate.JPY']
    assert reasons['FXVol.USD.JPY'] == 'held with InterestRate.JPY'
    assert desk_setup.read_bytes() == standing

    expiry = {'.Timestamp': (datetime.date.today() + datetime.timedelta(365)).isoformat()}
    result, outcome = set_up({'deal': dict(
        service.PAIR_PROBE, Reference='OPT', Currency='ZAR', Underlying_Currency='EUR',
        FX_Volatility='EUR.ZAR', Discount_Rate='EUR', Expiry_Date=expiry,
        Delivery_Date=expiry)})
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and outcome['written'] is False, result
    assert outcome['refused'] == [], 'the surface reached a bootstrap it cannot stand in'
    assert sorted(reasons) == ['FXVol.EUR.ZAR', 'FxRate.EUR']
    assert reasons['FXVol.EUR.ZAR'] == 'held with FxRate.EUR'
    assert desk_setup.read_bytes() == standing


def test_two_wanted_curves_of_one_currency_answer_an_outcome(desk_setup, tmp_path, monkeypatch):
    """TWO WANTED CURVES CAN BE ONE CURRENCY - this desk's own vocabulary spells three for the rand
    - and what a queued job owes its caller is an OUTCOME. Both strips are built and land, the spot
    the book already carries keeps the curve IT names, and `check` names both. Where that spot
    cannot be supplied, BOTH are held with it and nothing lands.

    Killing mutations: each curve's currency read off a map keyed by CURRENCY, which collapses the
    two - as a repr it lost `written`, `refused` and `not_supplied` to a bare `KeyError` the job
    could not answer with at all, and as a lookup it leaves the collapsed curve unheld, landing it
    against a spot the book will not carry.
    """
    scopes = (('fx_spot', 'USDZAR'), ('rates', 'ZAR'), ('rates', 'ZAR-ZARONIA'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes, **{'USDZAR BGN Curncy': 18.5})
    document = json.loads(desk_setup.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].pop(
        'InterestRate.ZAR')
    desk_setup.write_text(json.dumps(document, indent=2), newline='\n')
    legs = [dict(json.loads(dump(CASHFLOW)), Reference=reference, Discount_Rate=curve)
            for reference, curve in (('A', 'ZAR'), ('B', 'ZAR-ZARONIA'))]
    both = {'deal': {'Object': 'NettingCollateralSet', 'Reference': 'TWO', 'Netted': 'True',
                     'Collateralized': 'False', 'Settlement_Currency': '',
                     'Children': [{'Instrument': {'.Deal': leg}} for leg in legs]}}

    result, outcome = set_up(both)
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is True and outcome['refused'] == [], outcome
    assert outcome['installed'] == ['InterestRate.ZAR', 'InterestRate.ZAR-ZARONIA']
    assert outcome['not_supplied'] == [] and outcome['held_out'] == []
    assert sorted(market['Market Prices']) == ['InterestRatePrices.ZAR',
                                               'InterestRatePrices.ZAR-ZARONIA']
    assert market['Price Factors']['FxRate.ZAR']['Interest_Rate'] == 'ZAR'
    assert len([row for row in outcome['check'] if 'conventions this build ships' in row]) == 2

    assert CLIENT.post('/book/securities', json={
        'block': 'fx_spot', 'key': 'pairs', 'entry': ['EURUSD']}).status_code == 200
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].pop('FxRate.ZAR')
    desk_setup.write_text(json.dumps(document, indent=2), newline='\n')
    before = desk_setup.read_bytes()

    result, outcome = set_up(both)
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and outcome['written'] is False, result
    assert outcome['refused'] == [] and outcome['installed'] == []
    assert sorted(reasons) == ['FxRate.ZAR', 'InterestRate.ZAR', 'InterestRate.ZAR-ZARONIA']
    assert reasons['InterestRate.ZAR'] == 'held with FxRate.ZAR'
    assert reasons['InterestRate.ZAR-ZARONIA'] == 'held with FxRate.ZAR'
    assert desk_setup.read_bytes() == before


def test_a_surface_is_held_with_the_curve_its_leg_actually_discounts_on(desk_setup, tmp_path,
                                                                        monkeypatch):
    """A LEG'S CURVE IS THE ONE ITS OWN `FxRate` BLOCK NAMES, not the one a set-up would have built
    it against. A book whose rand spot discounts on `ZAR-ZARONIA` and whose `ZAR-ZARONIA` entry
    declares no conventions cannot have that curve supplied, so the EURZAR surface is held with it
    by name, and the set-up lands what it could beside them - the euro's spot and curve.

    Killing mutation: the leg's curve read off the currency alone, which asks whether
    `InterestRate.ZAR` is missing while `InterestRate.ZAR-ZARONIA` is the one that is - the surface
    lands against a currency with no curve, and the book then prices a EURZAR collar with the
    engine quietly skipping the missing discount curve.
    """
    from derivus_bloomberg import security_map

    packaged = security_map.read_seed(security_map.packaged_seed())['rates']['ZAR-ZARONIA']
    assert CLIENT.post('/book/securities', json={
        'block': 'rates', 'key': 'ZAR-ZARONIA',
        'entry': dict(packaged, conventions={})}).status_code == 200
    document = json.loads(desk_setup.read_text())
    factors = document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    factors.pop('InterestRate.ZAR')
    factors['FxRate.ZAR'] = dict(factors['FxRate.ZAR'], Interest_Rate='ZAR-ZARONIA')
    document['Calc']['Deals']['Deals']['Children'] = []
    desk_setup.write_text(json.dumps(document, indent=2), newline='\n')
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'),
              ('rates', 'ZAR-ZARONIA'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes, **{'EURUSD BGN Curncy': 1.0855,
                                            'USDZAR BGN Curncy': 18.5})

    result, outcome = set_up({'pair': 'EURZAR'})
    market = json.loads(desk_setup.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    reasons = {row['factor']: row['reason'] for row in outcome['not_supplied']}

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is True and outcome['refused'] == []
    assert outcome['installed'] == ['FxRate.EUR', 'InterestRate.EUR']
    assert reasons['FXVol.EUR.ZAR'] == 'held with InterestRate.ZAR-ZARONIA'
    assert 'ZAR-ZARONIA declares no curve_day_count' in reasons['InterestRate.ZAR-ZARONIA']
    assert 'FXVol.EUR.ZAR' not in market['Price Factors'], 'a surface with no rand curve under it'


def test_a_book_ahead_of_its_prints_is_told_which_day_to_roll(desk_setup, tmp_path, monkeypatch):
    """A BOOK VALUED FORWARD OF ITS MARKET IS A LEGAL STATE, and the set-up screens its prints
    exactly as the tick screens the book's own rows - against the book's date. So a book six days
    ahead of its prints keeps every benchmark out, and what the answer owes is the WAY OUT: the
    book's date, the print's date and the seat that moves one. It never reads "nothing refused"
    beside two dozen held-out rows, which is what the emitter's own census says when the rows were
    held rather than rejected.

    Killing mutations: the emitter's sentence handed back verbatim, which counts the rejections it
    never made; and the way out said as `POST /book/date`, a route its reader cannot post to.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'))
    seeded_map(tmp_path / 'home', *scopes)
    setup_terminal(monkeypatch, *scopes, **{'EURUSD BGN Curncy': 1.0855})
    ahead = (datetime.date.today() + datetime.timedelta(6)).isoformat()
    assert CLIENT.post('/book/date', json={'base_date': ahead}).status_code == 200

    result, outcome = set_up({'pair': 'EURZAR'})
    reason = {row['factor']: row['reason'] for row in outcome['not_supplied']}['InterestRate.EUR']

    assert result['status'] == 'done' and outcome['written'] is False, outcome
    assert 'kept 0 of 24 seeded benchmarks' in reason and '24 stale' in reason
    assert ahead in reason and 'a seat holding mark rolls the book' in reason
    assert '/book/' not in reason and 'set_base_date' not in reason
    # the screen does not keep a rejected print's own date, so the window it judged by stands in
    assert 'no print more than 5 days older than that' in reason
    assert 'nothing refused' not in reason, 'the emitter counted rejections it never made'


def test_an_installed_spot_names_the_curve_that_was_built(desk_setup, tmp_path, monkeypatch):
    """A SPOT DISCOUNTS ON THE CURVE THAT LANDED, not on its own currency code. The shipped
    `ZAR-ZARONIA` entry is the shape that tells them apart - a curve keyed by its own name and
    declaring `currency: ZAR` - so a book set up through it must carry an `FxRate.ZAR` pointing at
    `ZAR-ZARONIA`, the block the write actually made.

    Killing mutation: the block authored with `Interest_Rate: currency`, which points a rand spot
    at a rand curve nothing wrote.
    """
    factors = {name: block for name, block in FACTORS.items() if 'ZAR' not in name}
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(deals=(), factors=factors, sections={
        'Bootstrapper Configuration': {'InterestRate': {'Prices': 'InterestRate'}}}))),
        indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    try:
        scopes = (('fx_spot', 'USDZAR'), ('rates', 'ZAR-ZARONIA'))
        seeded_map(tmp_path / 'home', *scopes)
        setup_terminal(monkeypatch, *scopes, **{'USDZAR BGN Curncy': 18.5})
        rand = dict(json.loads(dump(CASHFLOW)), Discount_Rate='ZAR-ZARONIA')

        result, outcome = set_up({'deal': rand})
        market = json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

        assert result['status'] == 'done' and outcome['written'] is True, outcome
        assert outcome['installed'] == ['FxRate.ZAR', 'InterestRate.ZAR-ZARONIA']
        assert market['Price Factors']['FxRate.ZAR']['Interest_Rate'] == 'ZAR-ZARONIA'
        assert sorted(market['Market Prices']) == ['InterestRatePrices.ZAR-ZARONIA']
    finally:
        service.BOOK = None


@pytest.mark.parametrize('euro_back, rand_back', [(0, 3), (3, 0)])
def test_a_roll_re_prices_the_market_the_book_already_carried(desk_setup, tmp_path, monkeypatch,
                                                              euro_back, rand_back):
    """WHEN THE PRINTS MOVE THE DATE, THE SET-UP IS A TICK AS WELL. A book ten days behind its
    prints gains a new market AND has the one it already carried re-priced off the terminal in the
    same session, landing in the same write - the standing surface, the standing curve's rows and
    the routed spots - otherwise it would hold two days of quotes under one date, the standing
    curve re-authored forward on numbers nobody re-fetched.

    THE NUMBER IS WHAT SAYS SO: the euro benchmarks print somewhere new, and the block that lands
    carries the new print rather than the one it was authored on. The write is dated by the whole
    trip - the roll's own snap, or the new strip's where that is the later one - and EVERY block in
    it is authored on that day, so re-dating the book onto the day it landed re-authors nothing.
    The roll's held-out rows travel in `held_out`, `check` names every standing block that moved
    under the desk's feet, and a standing currency's `FxRate` keeps the curve IT discounts on
    rather than the one this set-up built.

    A book already standing on the prints' day asks the terminal about nothing standing: only the
    wants are fetched.

    Killing mutations: the roll dropped, or fetched and never merged into the write, which
    re-authors the standing curve on stale numbers while `check` announces it was re-priced; the
    write's date ignoring the day the roll's own prints were snapped; the roll authored on its own
    snap rather than on the trip's (`market_fetch` handed no `as_of`), which dates the euro curve
    behind the write when the rand strip printed later and the set-up refuses; the roll's held
    rows dropped; no standing SURFACE re-priced at all; every spot authored as a new block, which
    re-points a standing spot at the curve this set-up happened to install.
    """
    scopes = (('fx_vol', 'EURZAR'), ('fx_spot', 'EURUSD'), ('rates', 'EUR'),
              ('fx_spot', 'USDZAR'), ('rates', 'ZAR-ZARONIA'), ('fx_spot', 'USDCHF'),
              ('rates', 'CHF'))
    seeded_map(tmp_path / 'home', *scopes)
    euro = [row['security'] for row in seeded_rows_of('EUR')]
    day = lambda back: (datetime.date.today() - datetime.timedelta(back)).isoformat()
    stamps = dict({row['security']: day(rand_back) for row in seeded_rows_of('ZAR-ZARONIA')},
                  **dict.fromkeys(euro, day(euro_back)))
    spots = {'EURUSD BGN Curncy': 1.0855, 'USDZAR BGN Curncy': 18.5, 'USDCHF BGN Curncy': 0.79}
    # the euro curve is first authored four days back, so the row the roll holds out keeps a stamp
    # older than either of the trip's own snaps
    setup_terminal(monkeypatch, *scopes, stamps=dict.fromkeys(euro, day(4)), **spots)
    assert set_up({'pair': 'EURZAR'})[1]['written'] is True
    assert CLIENT.post('/book/date', json={'base_date': day(10)}).status_code == 200
    terminal = setup_terminal(monkeypatch, *scopes, stamps=stamps, dead=euro[-1:],
                              **dict(spots, **dict.fromkeys(euro, 3.25)))

    result, outcome = set_up({'deal': dict(json.loads(dump(CASHFLOW)),
                                           Discount_Rate='ZAR-ZARONIA')})
    factors = json.loads(desk_setup.read_text())['Calc']['MergeMarketData'][
        'ExplicitMarketData']['Price Factors']
    points = curve_block(desk_setup, 'EUR')['Points']

    assert result['status'] == 'done' and outcome['written'] is True, result
    assert outcome['installed'] == ['InterestRate.ZAR-ZARONIA']
    assert set(euro) <= set(terminal.asked), 'the standing euro curve was not re-priced'
    # THE MERGE IS THE POINT: the standing block carries the print the roll came back with, and
    # the one row the screen refused keeps the number it had under `Use` No
    assert {row['Quoted_Market_Value'] for row in points if row['Use'] == 'Yes'} == {3.25}
    assert outcome['base_date'] == datetime.date.today().isoformat(), 'the roll did not date it'
    assert 'FXVolPrices.EUR.ZAR' in outcome['updated']
    assert 'InterestRatePrices.EUR' in outcome['reauthored']
    assert sorted(row.split(' ', 1)[0] for row in outcome['check'] if 're-priced onto' in row) == [
        'FXVolPrices.EUR.ZAR', 'InterestRatePrices.EUR'], outcome['check']
    assert [row for row in outcome['held_out'] if euro[-1] in row], outcome['held_out']
    assert factors['FxRate.ZAR']['Interest_Rate'] == 'ZAR', 'a standing spot took the new curve'
    assert factors['FxRate.ZAR']['Spot'] == pytest.approx(1.0 / 18.5)
    redated = CLIENT.post('/book/date', json={'base_date': outcome['base_date']}).json()
    assert redated['reauthored'] == [], 'a block of the write was authored off its day'

    terminal.asked.clear()
    result, again = set_up({'deal': dict(json.loads(dump(CASHFLOW)), Reference='CFC',
                                         Currency='CHF', Discount_Rate='CHF')})

    assert result['status'] == 'done' and again['written'] is True, result
    assert again['installed'] == ['FxRate.CHF', 'InterestRate.CHF']
    assert not (set(euro) & set(terminal.asked)), 'a book on its prints re-priced what stood anyway'
    assert not [row for row in again['check'] if 're-priced onto' in row]


def routed_map(pair='USDZAR'):
    """The canned map with an `fx_spot` block beside its surface - a desk whose terminal verified
    the one pair that prices the book's rand against its dollars."""
    document = dict(canned_map())
    document['blocks'] = dict(document['blocks'], fx_spot={pair: {
        'security': '{} BGN Curncy'.format(pair), 'name': pair, 'last_update': '2024-06-28',
        'verified': '2024-06-28'}})
    return document


def test_the_tick_moves_the_books_spots(desk, monkeypatch):
    """THE TICK VALUES THE BOOK'S SPOTS, in the same atomic write as the surfaces it fetches. The
    map says which verified pair prices each currency against the base, and the print is crossed
    onto the ENGINE's axis - `USDZAR` is rand per dollar, so `FxRate.ZAR` is its reciprocal, one
    rand in dollars.

    A currency the map verified no pair for is named under `unrouted` and keeps the spot it had: a
    spot is never triangulated through a third currency, that being a market view rather than a
    tick.

    Killing mutation: the spot patched un-crossed, which writes 19.0 onto `FxRate.ZAR` and marks
    one rand at nineteen dollars.
    """
    document = json.loads(desk.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors']['FxRate.CHF'] = {'Domestic_Currency': None, 'Interest_Rate': 'USD',
                                             'Spot': 1.1}
    desk.write_text(json.dumps(document, indent=2), newline='\n')
    terminal = bloomberg_seams(monkeypatch, refdata=canned({'USDZAR BGN Curncy': 19.0}),
                               provision=lambda source, as_of, on_batch=None: (routed_map(), False))

    result, outcome = ticked()
    factors = json.loads(desk.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Price Factors']

    assert result['status'] == 'done' and outcome['written'] is True
    assert outcome['spots'] == {'FxRate.ZAR': 1.0 / 19.0}
    assert factors['FxRate.ZAR']['Spot'] == pytest.approx(1.0 / 19.0)
    assert factors['FxRate.USD']['Spot'] == 1.0, 'the base leg moved'
    assert factors['FxRate.CHF']['Spot'] == 1.1, 'an unrouted currency was moved anyway'
    assert any('CHF against USD' in message for message in outcome['unrouted']), outcome
    assert terminal.asked == ['USDZAR BGN Curncy'], 'the tick asked about more than the routes'
    # the same write as the surface: one outcome, one etag, both on the file
    assert 'FXVol.USD.ZAR' in factors and outcome['installed'] == ['FXVolPrices.USD.ZAR']
    assert outcome['etag'] == CLIENT.get('/book').json()['etag']


def test_a_spot_print_the_terminal_will_not_stand_behind_refuses_the_tick(desk, monkeypatch):
    """A SPOT GOES THROUGH THE SAME SCREEN AS A SURFACE. A vol quote five days old refuses the
    whole tick by name; a spot print from 2019 is the same trap and the same refusal, because a
    dead series keeps answering with a plausible number and every deal in the book reprices off a
    spot. A ticker that does not answer at all is a named refusal too - `written: false` with the
    engine's own words - never an `error` status the metronome cannot read a cause off.

    Killing mutations: the spot securities left out of the freshness call, which writes a
    two-year-old print straight onto the book; the dead-print error left to escape the job, which
    reaches a poller as `status: error` and a blank outcome.
    """
    from derivus_bloomberg import security_map

    document = json.loads(desk.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']['FxRate.CHF'] = {
        'Domestic_Currency': None, 'Interest_Rate': 'USD', 'Spot': 1.1}
    desk.write_text(json.dumps(document, indent=2), newline='\n')
    before = desk.read_bytes()
    stale = bloomberg_seams(
        monkeypatch, stale=security_map.stale,
        refdata=canned(routed_prints(), stamp=today(), stamps={'USDZAR BGN Curncy': '2019-01-01'}),
        provision=lambda source, as_of, on_batch=None: (routed_map(), False)) is not None

    result, outcome = ticked()

    assert stale and result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is False
    assert outcome['refused'] == ['USDZAR BGN Curncy is stale - 2019-01-01']
    # the answer carries the same keys on this path as on a landing: a desk reading `unrouted`
    # must not have to know which branch answered it
    assert any('CHF against USD' in message for message in outcome['unrouted']), outcome
    assert outcome['held_out'] == [] and outcome['spots'] == {}
    assert desk.read_bytes() == before

    bloomberg_seams(monkeypatch, provision=lambda source, as_of, on_batch=None: (
        routed_map(), False), refdata=canned(
            routed_prints(), dead=['USDZAR BGN Curncy'], stamp=today()))
    result, outcome = ticked()

    assert result['status'] == 'done' and 'error' not in result, result
    assert outcome['written'] is False
    assert any('USDZAR BGN Curncy' in message for message in outcome['refused']), outcome
    assert service.Metronome(60.0).cause(result), 'the metronome could read no cause'
    assert desk.read_bytes() == before


def test_a_solve_lands_an_affine_field_in_a_handful_of_pricings(book):
    """Solve a cashflow's Amount to a target. A secant is exact where the value is affine in the
    field, so the pricing count is small, the residual is inside tolerance, and the tables are the
    run AT the solved value rather than an extrapolation. The book file never moves."""
    before = book.read_bytes()
    submitted = CLIENT.post('/book/solve', content=dump({
        'deal': dict(CASHFLOW, Reference='SLV1'), 'field': 'Amount',
        'target': 123_456.0}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    solved = result['stats']['Solved']

    assert result['status'] == 'done'
    assert solved['value'] == pytest.approx(123_456.0 / (SPOT * np.exp(-RATE * 2.0)), rel=1e-6)
    assert abs(solved['residual']) <= 0.01 and solved['evaluations'] <= 4
    assert mtm(submitted['result_id'])['SLV1'] == pytest.approx(123_456.0, abs=0.01)
    assert book.read_bytes() == before


def test_a_solve_brackets_a_nonlinear_strike(tmp_path):
    """A digital's value is nonlinear and monotone in its strike, so brentq inside declared bounds
    finds the strike that marks at the target - and the pricing count says it genuinely iterated
    rather than taking the affine two-step."""
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(factors=dict(FACTORS, **EQUITY)))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        submitted = CLIENT.post('/book/solve', content=dump({
            'deal': dict(BINARY, Payoff=100_000.0, Reference='SLV2'),
            'field': 'Strike_Price', 'target': 40_000.0, 'bounds': [80.0, 120.0]}),
            headers=JSON).json()
        service.EXECUTOR.queue.join()
        result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
        solved = result['stats']['Solved']

        assert result['status'] == 'done'
        assert 80.0 < solved['value'] < 120.0 and solved['evaluations'] > 3
        assert abs(solved['residual']) <= 0.01
        assert mtm(submitted['result_id'])['SLV2'] == pytest.approx(40_000.0, abs=0.01)
    finally:
        service.BOOK = None


def test_a_solve_that_cannot_reach_its_target_says_so(book):
    """An unreachable target is an error result carrying the solver's words, never a number clamped
    to a bound."""
    submitted = CLIENT.post('/book/solve', content=dump({
        'deal': dict(CASHFLOW, Reference='SLV3'), 'field': 'Amount',
        'target': 1_000_000.0, 'bounds': [1.0, 2.0]}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()

    assert result['status'] == 'error' and result['error']


def test_a_solve_refuses_a_field_and_a_bounds_the_deal_cannot_carry(book):
    """What a model gets wrong about a solve is named instead of being handed to scipy: a field the
    deal's type does not declare, a `bounds` that is not a pair, and a target the field cannot
    reach - the first two before anything prices at all.

    KILLING MUTATION: `RuntimeError: Tolerance ... Failed to converge` for the unknown field and
    the unreachable target, and `IndexError: list index out of range` for the one-ended bounds -
    three sentences naming neither the field nor the deal.
    """
    answers = {}
    for label, solve in [('field', {'field': 'Nope', 'target': 0.0}),
                         ('bounds', {'field': 'Amount', 'target': 0.0, 'bounds': [1.0]}),
                         ('reach', {'field': 'Amount', 'target': 1e300})]:
        submitted = CLIENT.post('/book/solve', content=dump(dict(
            solve, deal=dict(CASHFLOW, Reference='SLV_' + label))), headers=JSON).json()
        service.EXECUTOR.queue.join()
        answers[label] = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()

    assert all(answer['status'] == 'error' for answer in answers.values())
    assert answers['field']['error'].startswith('Nope is not a field of FixedCashflowDeal')
    assert 'Payment_Date' in answers['field']['error']
    assert answers['bounds']['error'] == (
        'bounds is a pair [low, high] of numbers with low below high, not [1.0]')
    assert answers['reach']['error'].startswith('solve for Amount never reached 1e+300')


def test_a_solve_naming_no_deal_or_no_field_is_refused_by_name_before_it_queues(book):
    """A solve names the deal it solves and the field it moves; one naming either not is refused
    by name with its code, before anything queues, never a 500 naming a missing key.

    Killing mutation: the deal read off the request unchecked, which answers 500 `KeyError: 'deal'`.
    """
    for request, said in (({'field': 'Amount'}, 'a solve names the deal it solves'),
                          ({'deal': dict(CASHFLOW, Reference='SLV_NONE')},
                           'a solve names the field it moves')):
        refused = CLIENT.post('/book/solve', content=dump(request), headers=JSON)
        assert (refused.status_code, refused.json()) == (422, {'detail': said, 'code': 'refused'})


def test_a_solve_on_a_candidate_naming_market_data_the_book_lacks_is_refused(book):
    """The solve validates its candidate before it queues, in the booking's own words - the
    what-if's check. Without it the candidate LOADS, discovery drops it on the first iterate, the
    marks frame carries no row under its reference and the loop dies reading one: an error result
    saying `single positional indexer is out-of-bounds`, the market data never named.

    Killing mutation: validate-before-write switched off, which writes a deal the book refuses.
    """
    absent = CLIENT.post('/book/solve', content=dump({
        'deal': dict(CASHFLOW, Reference='SLV4', Discount_Rate='ZAR-SWAP'), 'field': 'Amount',
        'target': 1.0}), headers=JSON)

    assert absent.status_code == 422
    assert absent.json()['detail'] == 'no market data for InterestRate.ZAR-SWAP'


def test_validate_over_http_is_the_verb_verbatim():
    """Both halves of the want-list: a deal that breaks an authoring rule, and one naming a curve
    the market data has no block for."""
    document = job(deals=(dict(CASHFLOW, Discount_Rate='GBP'), BINARY),
                   factors=dict(FACTORS, **EQUITY))
    over_http = CLIENT.post('/validate', content=dump(document), headers=JSON).json()

    assert over_http == in_process(document).validate()
    assert over_http == {'deals': {'BIN1': ['Payoff is required']},
                         'factors': ['InterestRate.GBP'], 'calculation': []}


def test_a_job_leaving_a_required_field_unstated_is_refused_by_name_by_each_verb_reading_it():
    """A JOB NO READ SURVIVES IS REFUSED BY NAME. A netting set leaving `Collateralized` unstated is
    named by `/validate` among the rest, and refused 422 naming the set and the field by
    `/describe`, which reads whether a run collateralises the set, by `/prepare` before it keeps a
    plan and by `/execute` before it queues a run.

    Killing mutation: `context_for` answering the parse alone (`parsed`), which answers `/describe`
    a 500 on `KeyError: 'Collateralized'`, keeps the plan and queues the run.
    """
    node = netting_set('NS_X', 'CPTY_A', [])
    del node['Instrument']['.Deal']['Collateralized']
    document = job(deals=())
    document['Calc']['Deals']['Deals']['Children'] = [node]

    assert CLIENT.post('/validate', content=dump(document), headers=JSON).json()['deals'] == {
        'NS_X': ['Collateralized is required']}
    for verb in ('/describe', '/prepare', '/execute'):
        answer = CLIENT.post(verb, content=dump(document), headers=JSON)
        assert (answer.status_code, answer.json()) == (422, {
            'detail': 'NS_X: Collateralized is required', 'code': 'refused'}), verb


def test_a_browser_is_allowed_to_call_the_service_at_all():
    """Without the CORS header a browser discards the answer before the SPA sees it. Both halves:
    the preflight a POST of JSON provokes, and the header on the answer itself.

    Killing mutation: no browser origin allowed, which a browser reads as no answer at all.
    """
    origin = {'Origin': 'http://localhost:4200'}
    preflight = CLIENT.options('/execute', headers=dict(
        origin, **{'Access-Control-Request-Method': 'POST'}))

    assert preflight.headers['access-control-allow-origin'] == '*'
    assert CLIENT.get('/schema/job', headers=origin).headers['access-control-allow-origin'] == '*'


def test_the_job_skeleton_is_a_job_that_loads():
    """The envelope is the one piece of contract `/schema` cannot state, so what is published has to
    BE a job: it goes back over `/validate` and `/execute` unedited. The price is asserted too - a
    skeleton that validates clean but does not price would pass on the want-list alone.
    """
    skeleton = CLIENT.get('/schema/job').json()
    result_id, result = run(skeleton)
    payment = skeleton['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']

    assert CLIENT.post('/validate', json=skeleton).json() == {
        'deals': {}, 'factors': [], 'calculation': []}
    assert result['status'] == 'done'
    assert mtm(result_id)['CF1'] == pytest.approx(
        payment['Amount'] * np.exp(-0.02 * 2.0), rel=1e-3)


def test_describe_is_the_parse_and_it_never_runs_anything():
    """The book by type, both sides of the factor universe, the calculation block as loaded, and
    what the queue would make of it.

    NON-MUTATING is the claim that matters, because describing walks the deal tree and calls
    `reset` on every instrument. So it is described off a PLAN and that plan is then executed: a
    describe that wrote to what it read would move the plan and the id would stop agreeing.

    A node whose `Object` names no deal type is counted under nothing - `construct_instrument`
    logged it and returned the bare `{'Object': name}`, and `/validate` is where that node is
    reported.
    """
    document = job(deals=(CASHFLOW, dict(CASHFLOW, Reference='CF2')), Quasi_Seed=23)
    described = CLIENT.post('/describe', content=dump(document), headers=JSON).json()
    plan_id = CLIENT.post('/prepare', content=dump(document), headers=JSON).json()['plan_id']
    from_document, _ = run(document)

    assert CLIENT.post('/describe', json={'plan_id': plan_id}).json() == described
    assert CLIENT.post('/describe', json={'plan_id': plan_id}).json() == described
    from_plan = CLIENT.post('/execute', json={'plan_id': plan_id}).json()
    service.EXECUTOR.queue.join()

    unknown = CLIENT.post('/describe', content=dump(
        job(deals=(CASHFLOW, dict(CASHFLOW, Object='NoSuchDeal')))), headers=JSON).json()

    assert described['deals'] == {'FixedCashflowDeal': 2}
    assert unknown['deals'] == {'FixedCashflowDeal': 1}
    assert described['factors'] == in_process(document).describe()['factors']
    assert described['factors']['resolved'] == sorted(FACTORS)
    assert described['factors']['missing'] == []
    assert described['calculation']['Object'] == 'BaseValuation'
    assert described['cost']['class'] == service.COST_CLASS['BaseValuation']
    assert from_plan['result_id'] == from_document
    assert mtm(from_document)['CF1'] == pytest.approx(AMOUNT * SPOT * np.exp(-RATE * 2.0), rel=1e-9)


def test_describe_names_the_process_each_factor_is_simulated_with_as_a_run_resolves_it(caplog):
    """THE PROCESS IS THE ENGINE'S ANSWER, which the Market Data screen reads rather than resolving
    one itself. `Model Configuration` routes every rate and every FX rate; the rand's spot carries
    its `Price Models` block and is simulated on it, the rand curve is routed to a process with no
    block and is static, and the dollar - the base currency - is static whatever block stands for
    it, a block no run reads. The describe is a read and files none of the errors a run logs for
    the unparameterised process.

    Killing mutations: the process read off `Model Configuration` alone, which names the rand
    curve's unparameterised process and the base currency's; a `Price Models` block taken as the
    process wherever one is keyed, which names the dollar's; `factor_processes` capturing what
    `find_models` logs without withholding it (`CapturedErrors()`), so the describe logs each
    curve's `Risk Factor ... missing in Price Models section`.
    """
    document = job(sections={
        'Price Models': {'GBMAssetPriceModel.ZAR': {'Vol': VOL, 'Drift': 0.0},
                         'GBMAssetPriceModel.USD': {'Vol': VOL, 'Drift': 0.0}},
        'Model Configuration': {'.ModelParams': {'modelfilters': {}, 'modeldefaults': {
            'FxRate': 'GBMAssetPriceModel',
            'InterestRate': 'HullWhite1FactorInterestRateModel'}}}})

    with caplog.at_level(logging.WARNING):
        described = CLIENT.post('/describe', content=dump(document), headers=JSON).json()

    assert described['processes'] == {'FxRate.ZAR': 'GBMAssetPriceModel'}
    assert [record.getMessage() for record in caplog.records] == []


def test_describe_names_the_scheme_each_interpolated_type_takes_where_no_rule_names_one():
    """THE TYPE'S SCHEME IS THE ENGINE'S ANSWER, which the Curves and Bootstrapper screens read
    rather than resolving it. A type the section gives a default takes the scheme the engine builds
    that method under - `HermiteRTInterpolationCurveGetValue` is `HermiteRT`; one it states blank,
    or states nothing for, takes the engine's own fallback - a blank names no scheme.

    Killing mutations: a stated default taken as it stands, blank or not, which answers the blank
    inflation default as the scheme and leaves a curve of that type on a scheme nobody named; the
    section's method served unmapped, `HermiteRTInterpolationCurveGetValue` for the rate type.
    """
    document = job(sections={'Price Factor Interpolation': {'.ModelParams': {
        'modelfilters': {}, 'modeldefaults': {'InterestRate': 'HermiteRTInterpolationCurveGetValue',
                                              'InflationRate': ''}}}})

    schemes = CLIENT.post('/describe', content=dump(document), headers=JSON).json()['interpolation']

    assert schemes['InterestRate'] == 'HermiteRT'
    assert schemes['InflationRate'] == service.riskfactors.INTERPOLATION_DEFAULT
    assert set(schemes) == set(service.mapping['Interpolation_factor_map'])


def test_the_cost_estimate_counts_paths_by_grid_points():
    """The class orders the queue; the estimate is the size beside it and must move with all three
    fields. A base valuation carries none of them - the case the `or 1` exists for."""
    heavy = {'Object': 'CreditMonteCarlo', 'Batch_Size': 512, 'Simulation_Batches': 4,
             'Time_Grid': '0d 2d 1w(1w) 3m(1m) 2y(3m)'}

    assert service.cost(heavy) == dict(
        service.cost(heavy), **{'class': service.HEAVY, 'estimate': 512 * 4 * 5})
    assert service.cost(dict(heavy, Batch_Size=256))['estimate'] == 256 * 4 * 5
    assert service.cost(dict(heavy, Time_Grid='0d 1d(1d)'))['estimate'] == 512 * 4 * 2
    assert service.cost({'Object': 'BaseValuation'}) == dict(
        service.cost(heavy), **{'class': 0, 'estimate': 1})


def test_a_simulation_stating_no_batch_or_grid_is_estimated_at_its_declared_ones():
    """`/describe` estimates a job off its calculation completed by the declarations, so a credit
    Monte Carlo stating no `Batch_Size`, `Simulation_Batches` or `Time_Grid` costs what the same
    job stating their declared values by hand costs, 1024 paths over five grid segments. A job
    naming no calculation is still described, the refusal its data and the block read as written.

    Killing mutations: `cost` reading the raw block, which estimates the silent job at 1; `cost`
    completing a block naming no calculation, which raises out of `/describe`.
    """
    stated = {'Batch_Size': 1024, 'Simulation_Batches': 1,
              'Time_Grid': '0d 2d 1w(1w) 3m(1m) 2y(3m)'}
    silent, by_hand = (
        CLIENT.post('/describe', content=dump(job(Object='CreditMonteCarlo', **calculation)),
                    headers=JSON).json()['cost']
        for calculation in ({}, stated))

    assert silent == by_hand
    assert by_hand['estimate'] == 1024 * 5
    assert CLIENT.post('/describe', content=dump(job(Object='NoSuchCalculation')),
                       headers=JSON).json()['cost']['estimate'] == 1


def test_a_plan_id_execute_is_the_document_execute():
    """Content addressing does not care how the job arrived: `/prepare` names the parse by its plan
    at its values, and executing that name unpatched lands on the id the whole document landed on.

    Killing mutation: every submission queued anew, which runs one job twice under one name.
    """
    document = job(Quasi_Seed=13)
    prepared = CLIENT.post('/prepare', content=dump(document), headers=JSON).json()
    from_document, _ = run(document)
    from_plan = CLIENT.post('/execute', json={'plan_id': prepared['plan_id']}).json()

    assert prepared['plan_hash'] == in_process(document).plan_hash()
    assert prepared['values_hash'] == in_process(document).values_hash()
    assert from_plan['result_id'] == from_document
    assert from_plan['status'] == 'done'


def test_a_plan_prepared_again_at_other_values_leaves_the_first_where_it_was():
    """A PLAN ID NAMES THE COPY IT WAS PREPARED AT, plan and values both: one structure prepared at
    two spots is two names, so executing the first after the second was prepared runs the first
    document - the id its whole document lands on - and the second its own, the two sharing one
    `plan_hash`.

    Killing mutation: the plan id keyed on `plan_hash` alone, under which the second prepare files
    over the first and the first's id runs on the second's values.
    """
    first = job(Quasi_Seed=19)
    second = job(factors=dict(FACTORS, **{'FxRate.ZAR': dict(FACTORS['FxRate.ZAR'],
                                                              Spot=SPOT * 2)}), Quasi_Seed=19)
    prepared = [CLIENT.post('/prepare', content=dump(document), headers=JSON).json()
                for document in (first, second)]
    ran = [CLIENT.post('/execute', json={'plan_id': answer['plan_id']}).json()['result_id']
           for answer in prepared]

    assert ran == [run(first)[0], run(second)[0]] and ran[0] != ran[1]
    assert prepared[0]['plan_id'] != prepared[1]['plan_id']
    assert prepared[0]['plan_hash'] == prepared[1]['plan_hash'] == in_process(first).plan_hash()


def test_a_patched_execute_leaves_the_plan_as_it_found_it():
    """The cache holds a PRISTINE parse and hands out deep copies, so a patch reaches one execute
    and not the plan - asserted by executing the same plan unpatched afterwards, which a shared
    Context would answer with the patched id.

    Killing mutation: the plan cache handing out its own parse rather than a copy, which lets a
    patch reach the plan.
    """
    document = job(Quasi_Seed=17)
    plan_id = CLIENT.post('/prepare', content=dump(document), headers=JSON).json()['plan_id']
    unpatched_id, _ = run(document)

    patched = CLIENT.post('/execute', json={
        'plan_id': plan_id, 'Patch': {'FxRate.ZAR': {'Spot': SPOT * 2}}}).json()
    service.EXECUTOR.queue.join()
    after = CLIENT.post('/execute', json={'plan_id': plan_id}).json()
    service.EXECUTOR.queue.join()

    assert patched['result_id'] != unpatched_id
    assert mtm(patched['result_id'])['CF1'] == pytest.approx(2 * mtm(unpatched_id)['CF1'], rel=1e-9)
    assert after['result_id'] == unpatched_id
    assert mtm(after['result_id'])['CF1'] == pytest.approx(mtm(unpatched_id)['CF1'], rel=1e-9)


def test_a_plan_falls_out_of_the_cache_least_recently_used_first():
    """Reading a plan is a USE, so the one read stays and the one merely older goes.

    The three jobs differ by a deal REFERENCE and not by the seed, which is a replay coordinate
    deliberately outside the plan - three seeds would have been one plan and measured nothing.

    Killing mutation: a plan read not counted as a use, which evicts the plan just read.
    """
    plans = [in_process(job(deals=(dict(CASHFLOW, Reference=name),)))
             for name in ('CF1', 'CF2', 'CF3')]
    cache = service.PlanCache(size=2)

    def put(plan):
        return cache.put(plan, plan.plan_hash(), plan.values_hash())

    first, second = put(plans[0]), put(plans[1])
    cache.get(first)
    third = put(plans[2])

    assert cache.get(first) is not None
    assert cache.get(second) is None
    assert cache.get(third) is not None


def test_an_unknown_plan_result_or_table_is_a_404():
    """A name the service does not hold is a 404, never an empty answer a client would render as a
    blank grid.

    Killing mutation: an unknown result read through rather than refused, which 500s a client asking
    after a run the service never held.
    """
    result_id, _ = run(job(Quasi_Seed=19))

    assert CLIENT.post('/execute', json={'plan_id': 'nosuchplan'}).status_code == 404
    assert CLIENT.post('/describe', json={'plan_id': 'nosuchplan'}).status_code == 404
    assert CLIENT.get('/results/nosuchresult').status_code == 404
    assert CLIENT.get('/results/{}/nosuchtable'.format(result_id)).status_code == 404
    assert CLIENT.get('/results/{}/mtm'.format(result_id)).status_code == 200


def test_a_result_publishes_the_shape_of_every_table_and_pages_each_one():
    """A summary carries shapes, never cells; one table comes back a page at a time. Held through
    the executor because no calculation in the suite produces the interesting tree - a group of
    tables, a vector and a scalar beside a frame.

    A group is not a table and has no page, so `cashflows` arrives flattened to the path naming
    each one. The paging assertions stop `limit` being read as an end index.

    Killing mutation: a page served from the first row whatever its offset.
    """
    frame = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
    results = {'mtm': frame, 'cashflows': {'ZAR': frame}, 'collva_t': np.arange(4.0), 'cva': 1.25}
    service.EXECUTOR.submit(service.Job('shapes', Held('shapes', [], results=results), {}),
                            service.HEAVY)
    service.EXECUTOR.queue.join()
    summary = CLIENT.get('/results/shapes').json()

    assert summary['tables'] == {'mtm': {'rows': 3, 'columns': ['a', 'b']},
                                 'cashflows/ZAR': {'rows': 3, 'columns': ['a', 'b']},
                                 'collva_t': {'rows': 4, 'columns': []},
                                 'cva': {'rows': 1, 'columns': []}}
    assert fetch('shapes', 'cashflows/ZAR')['data'] == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert fetch('shapes', 'collva_t') == {
        'name': 'collva_t', 'rows': 4, 'columns': [], 'offset': 0, 'index': [],
        'data': [0.0, 1.0, 2.0, 3.0]}
    assert fetch('shapes', 'cva')['data'] == [1.25]
    assert fetch('shapes', 'mtm', offset=1, limit=1) == {
        'name': 'mtm', 'rows': 3, 'columns': ['a', 'b'], 'offset': 1, 'index': [1],
        'data': [[2.0, 5.0]]}
    assert fetch('shapes', 'mtm', offset=2)['data'] == [[3.0, 6.0]]
    assert fetch('shapes', 'mtm', offset=99)['data'] == []


def test_a_table_is_answered_as_a_csv_file_at_full_precision_and_a_page_caps_its_columns():
    """`format=csv` answers a table as the file `DataFrame.to_csv` writes - each date its own text
    down the leading column, every number the digits that read back the same float, a missing
    cell empty - as an attachment named by the table and the run, a group's slash an underscore.
    `width` caps the leading columns a page carries and `columns` names those, as JSON and as
    the file, under the same `offset` and `limit`.

    Killing mutations: the file written at a display precision, which reads `0.1 + 0.2` back as
    another number; the index left off the file, which loses the dates; `width` cutting the
    cells and not their labels; `width` or the paging read by the JSON page alone, which sends
    a cube whole as a file.
    """
    dates = [BASE + pd.DateOffset(days=day) for day in range(3)]
    frame = pd.DataFrame(
        {0: [0.1 + 0.2, 1 / 3, None], 1: [1e-17, -2.5e9, 7.0], 2: [1.0, 2.0, 3.0]}, index=dates)
    results = {'mtm': frame, 'cashflows': {'ZAR': frame}}
    service.EXECUTOR.submit(service.Job('csvpage', Held('csvpage', [], results=results), {}),
                            service.HEAVY)
    service.EXECUTOR.queue.join()

    def saved(table, **page):
        answer = CLIENT.get('/results/csvpage/{}'.format(table), params=dict(page, format='csv'))
        assert answer.headers['content-type'].startswith('text/csv')
        return (answer.headers['content-disposition'], pd.read_csv(
            io.StringIO(answer.text), index_col=0, parse_dates=True, float_precision='round_trip'))

    name, whole = saved('mtm')
    assert name == 'attachment; filename="mtm.csvpage.csv"'
    assert list(whole.index) == dates and list(whole.columns) == ['0', '1', '2']
    assert np.array_equal(whole.to_numpy(), frame.to_numpy(dtype=float), equal_nan=True)
    assert saved('cashflows/ZAR')[0] == 'attachment; filename="cashflows_ZAR.csvpage.csv"'

    assert fetch('csvpage', 'mtm', width=2, offset=1) == {
        'name': 'mtm', 'rows': 3, 'columns': [0, 1], 'offset': 1,
        'index': [{'.Timestamp': date.strftime('%Y-%m-%d')} for date in dates[1:]],
        'data': [[1 / 3, -2.5e9], [None, 7.0]]}
    cut = saved('mtm', width=1, offset=1, limit=1)[1]
    assert (list(cut.index), cut.to_numpy().tolist()) == ([dates[1]], [[1 / 3]])


def test_a_patch_reaches_the_number_and_moves_the_result_id():
    """A patch is applied before the hashes are taken, so it reaches the price AND the identity. A
    spot is market VALUES, so the values hash moves and the plan hash does not; an id taken before
    the patch would collide with the unpatched run.

    Killing mutation: the patch applied after the hashes are taken, which reports a patched run
    under the unpatched identity.
    """
    patch = {'FxRate.ZAR': {'Spot': SPOT * 1.1}}
    plain_id, plain = run(job())
    patched_id, patched = run(dict(job(), Patch=patch))

    context = in_process(job())
    context.patch_market(patch)
    _, out = context.run_job()
    expected = json.loads(json.dumps(out['Results']['mtm'], cls=CustomJsonEncoder))['.DataFrame']

    assert patched_id != plain_id
    assert patched['values_hash'] != plain['values_hash']
    assert patched['plan_hash'] == plain['plan_hash']
    assert fetch(patched_id, 'mtm')['data'] == expected['data']
    assert mtm(patched_id)['CF1'] == pytest.approx(mtm(plain_id)['CF1'] * 1.1, rel=1e-9)


def test_an_identical_submission_is_one_result_id():
    """The same job names the same result, and the second submission already holds the finished
    one.

    Killing mutation: every submission queued anew, which runs one job twice under one name.
    """
    document = job(Quasi_Seed=11)
    first, _ = run(document)
    second = submit(document)

    assert second['result_id'] == first
    assert second['status'] == 'done'


def test_a_submission_arriving_mid_run_coalesces_onto_the_first():
    """Dedupe holds while the first job is still QUEUED or RUNNING, not only once it is filed.
    Counted at the executor, because a second run would overwrite the store with the same content
    and leave no trace.

    Killing mutation: every submission queued anew, which runs one job twice under one name.
    """
    executor = service.ComputeExecutor()
    ran, release = [], threading.Event()
    blocker = Held('blocker', ran, hold=release)
    once = Held('once', ran)

    executor.submit(service.Job('blocker', blocker, {}), service.HEAVY)
    assert blocker.started.wait(timeout=30)
    assert executor.submit(service.Job('same', once, {}), service.HEAVY) == 'queued'
    assert executor.submit(service.Job('same', once, {}), service.HEAVY) == 'queued'
    release.set()
    executor.queue.join()

    assert ran == ['blocker', 'once']


def test_a_light_job_jumps_a_heavy_one_that_is_still_waiting():
    """Cost class orders what is waiting, arrival orders within a class, the running job is left
    alone. All three are queued before the blocker is released, so the queue and not arrival order
    decides what runs next.

    Killing mutation: every job queued at one cost class, which leaves a light job behind a heavy
    one.
    """
    executor = service.ComputeExecutor()
    ran, release = [], threading.Event()
    blocker = Held('blocker', ran, hold=release)
    heavy, light = service.COST_CLASS['CreditMonteCarlo'], service.COST_CLASS['BaseValuation']

    executor.submit(service.Job('blocker', blocker, {}), heavy)
    assert blocker.started.wait(timeout=30)
    for name, cost in [('heavy_1', heavy), ('light', light), ('heavy_2', heavy)]:
        executor.submit(service.Job(name, Held(name, ran), {}), cost)
    release.set()
    executor.queue.join()

    assert ran == ['blocker', 'light', 'heavy_1', 'heavy_2']


def test_a_failing_job_is_an_error_status_and_the_worker_survives():
    """Reporting in a currency with no FX rate fails inside the run, so this is the engine failing
    rather than the wrapper refusing. The message travels, nothing else does, and the next job
    still prices."""
    _, failed = run(job(Currency='GBP'))
    after_id, after = run(job(Quasi_Seed=7))

    assert failed['status'] == 'error'
    assert 'FxRate.GBP' in failed['error']
    assert 'tables' not in failed
    assert after['status'] == 'done'
    assert mtm(after_id)['CF1'] == pytest.approx(AMOUNT * SPOT * np.exp(-RATE * 2.0), rel=1e-9)


#: USDZAR as THIS book quotes it. `FxRate.ZAR.Spot` is one ZAR in base-currency units (18.5 here),
#: so the market pair - ZAR per USD - is its reciprocal. Striking the collar at 18.5 instead would
#: ask for a floor deep in the money and read the runner's bracket refusal as a service bug.
USDZAR = 1.0 / SPOT

#: The zero-cost collar as a sales desk asks for it: parameters in MARKET terms, the floor given
#: and the cap left for the recipe to solve. The keys are the structure's own declared `fields`.
#: The floor sits 5% out of the money, so the bought put is cheap enough for a solved cap to fund
#: it well inside the runner's bracket.
COLLAR = {'pair': 'USDZAR', 'expiry': '1Y', 'notional': AMOUNT,
          'notional_currency': 'USD', 'floor': USDZAR * 0.95}


@pytest.fixture
def quoting(tmp_path, monkeypatch):
    """A desk that can be quoted at: the one-cashflow book with the FX vol bootstrapper declared, a
    real USDZAR surface ticked in, and `DV_HOME` at the gate's own tmp. The service reads `DV_HOME`
    per call, so the worker thread that files the quote sees this directory.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(sections={'Bootstrapper Configuration': {'FXVol': {}}}),
                             monkeypatch, indent=2)
    ticked = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                         headers=JSON).json()
    assert ticked['written'] is True, ticked
    yield path
    service.BOOK = None


def quote_of(structure, params, **extra):
    """Ask for a quote and drain the worker - the outcome under `stats.Quote`, where a solve's
    coordinates sit under `stats.Solved`. `extra` is the rest of the ask."""
    submitted = CLIENT.post('/book/structure', content=dump(
        dict({'structure': structure, 'params': params}, **extra)), headers=JSON).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    assert result['status'] == 'done', result.get('error')
    return result['stats']['Quote']


def test_a_quoted_collar_is_filed_pending_and_books_at_zero(quoting, tmp_path):
    """The sales loop through one service: a structure comes back solved, the pending trade is on
    disk under its quote id, the approval books it through the hand-booking seam, and the book then
    MARKS it at zero.

    The last step cannot be faked: `net` is what the runner computed while solving, and the book's
    value is the engine on the composed deal actually written, priced from the file. Zero is
    asserted against a leg premium - a net of zero means nothing if both legs are worth nothing.
    The desk records nothing, and the quote resource still says who quoted it.

    Killing mutations: the approval booking the quote as client paper rather than its mirror, which
    books the bank's side the wrong way round; `quoted_by` written only under a record, which reads
    null here.
    """
    quote = quote_of('ZeroCostCollar', COLLAR, actor='desk-a', netting_set=DEFAULT_SET)
    premium = max(abs(leg['premium']) for leg in quote['legs'])

    assert quote['structure'] == 'ZeroCostCollar'
    # the level the ticket named is what says which way round a collar is dealt, and the answer
    # reports the variation it priced rather than leaving a reader to infer it from the legs
    assert quote['variation'] == 'floor' and quote['client'] == {'buys': 'ZAR', 'sells': 'USD'}
    assert len(quote['legs']) == 2 and premium > 0.0
    assert [leg['deal_type'] for leg in quote['legs']] == ['FXOptionDeal'] * 2
    assert {leg['buy_sell'] for leg in quote['legs']} == {'Buy', 'Sell'}
    assert sum(leg['solved'] is not None for leg in quote['legs']) == 1
    assert abs(quote['net']) < premium * 1e-4

    pending = tmp_path / 'tmp' / (quote['quote_id'] + '.json')
    assert quote['files']['quote'] == str(pending)
    filed = json.loads(pending.read_text())
    assert filed['deal'] == quote['deal']
    assert filed['quote']['quote_id'] == quote['quote_id'] and 'deal' not in filed['quote']
    assert CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()['quoted_by'] == 'desk-a'

    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    on_disk = json.loads(quoting.read_text())
    node = deal_at(on_disk, booked['deal_path'])

    assert booked['written'] is True
    assert node['Instrument']['.Deal']['Object'] == 'StructuredDeal'
    assert [child['Instrument']['.Deal']['Reference'] for child in node['Children']] == [
        leg['reference'] for leg in quote['legs']]
    # the quote is client paper and the book holds the bank's position, so the approval books the
    # MIRROR: every booked leg carries the opposite side from the one quoted
    assert [child['Instrument']['.Deal']['Buy_Sell'] for child in node['Children']] == [
        {'Buy': 'Sell', 'Sell': 'Buy'}[leg['buy_sell']] for leg in quote['legs']]
    # the file is the audit trail of what was quoted at what market - booking does not consume it
    assert pending.is_file()

    marked_id, marked = run(on_disk)
    assert marked['status'] == 'done', marked.get('error')
    assert mtm(marked_id)[node['Instrument']['.Deal']['Reference']] == pytest.approx(
        0.0, abs=premium * 1e-4)


#: The IMPORTER's forward extra as a desk asks for it: the cap the client will pay for dollars,
#: with no direction stated at all. The level is what says which way round it is dealt, and a
#: booking is what it has to come back as.
IMPORTER = {'pair': 'USDZAR', 'expiry': '1Y', 'notional': AMOUNT, 'notional_currency': 'USD',
            'cap': USDZAR * 1.03}


def test_a_quoted_forward_extra_says_which_way_it_was_dealt_and_books_that(quoting, tmp_path):
    """One structure, two BOOKINGS, and the whole loop on the one the ticket meant.

    A cap is the importer's forward extra: the client buys the dollars, so they buy the call and
    sell the knock-in put below it. Nothing in the ask says a direction - the level says it - and
    the answer reports back both the `variation` it priced and the client's own two cashflows, so
    a salesperson reading the sheet and the engine pricing the legs cannot disagree about which
    trade this is. The pending file carries the same two facts, being the audit trail.

    Then the approval books the MIRROR of exactly those legs, which is the claim a price alone
    cannot make: the bank sells the call it was asked for and buys the down-and-in put.

    Killing mutation: the approval booking the quote as client paper rather than its mirror, which
    books the bank's side the wrong way round.
    """
    quote = quote_of('ForwardExtra', IMPORTER, netting_set=DEFAULT_SET)

    assert quote['variation'] == 'cap'
    assert quote['client'] == {'buys': 'USD', 'sells': 'ZAR'}
    assert [(leg['role'], leg['deal_type'], leg['buy_sell']) for leg in quote['legs']] == [
        ('protection', 'FXOptionDeal', 'Buy'), ('reversion', 'FXBarrierOption', 'Sell')]
    assert quote['legs'][1]['barrier_market'] < IMPORTER['cap'], (
        'the knock-in that reverts an importer to their cap sits BELOW it')

    filed = json.loads((tmp_path / 'tmp' / (quote['quote_id'] + '.json')).read_text())
    assert (filed['quote']['variation'], filed['quote']['client']) == ('cap', quote['client'])

    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    node = deal_at(json.loads(quoting.read_text()), booked['deal_path'])
    legs = [child['Instrument']['.Deal'] for child in node['Children']]

    assert booked['written'] is True
    assert [(block['Object'], block['Option_Type'], block.get('Barrier_Type'), block['Buy_Sell'])
            for block in legs] == [('FXOptionDeal', 'Call', None, 'Sell'),
                                   ('FXBarrierOption', 'Put', 'Down_And_In', 'Buy')]


#: The desk's charge through the verb, and the notional it is quoted against. This book's
#: `FxRate.ZAR` carries 18.5 DOLLARS per rand, so 50,000 rand is 925,000 dollars - which is a sales
#: margin against the notional below and the whole trade against `COLLAR`'s.
MARGIN = {'amount': 50_000.0, 'currency': 'ZAR'}
MARGIN_COLLAR = dict(COLLAR, notional=AMOUNT * 200)


def test_a_collar_quoted_at_a_margin_books_the_bank_at_plus_it(quoting, tmp_path):
    """The margin through the whole loop, and the sign read from both ends of it.

    The quote is CLIENT paper, so the cap the recipe solves funds the bought put and the charge
    together and `net` comes back at minus the margin - converted at the quote's own spot, minus
    50,000 rand. What BOOKS is the mirror, and the book then marks it at plus the margin's dollar
    value, which is the engine on the deal actually written rather than anything the runner said.
    The ticket records what was agreed, in the currency it was agreed in.

    Killing mutation: the approval booking the quote as client paper rather than its mirror, which
    books the bank's side the wrong way round.
    """
    plain = quote_of('ZeroCostCollar', MARGIN_COLLAR, netting_set=DEFAULT_SET)
    quote = quote_of('ZeroCostCollar', MARGIN_COLLAR, margin=MARGIN, netting_set=DEFAULT_SET)
    charge = quote['margin']

    assert charge == {'amount': 50_000.0, 'currency': 'ZAR', 'pricing_currency': 'USD',
                      'value': pytest.approx(50_000.0 * SPOT, rel=1e-12)}
    assert quote['net'] * quote['spot']['value_market'] == pytest.approx(-50_000.0, abs=0.01)
    assert quote['legs'][1]['strike_market'] < plain['legs'][1]['strike_market'], (
        'the financing strike did not move for the margin')
    assert (quote['deal']['Sales_Margin'],
            quote['deal']['Sales_Margin_Currency']) == (50_000.0, 'ZAR')

    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    on_disk = json.loads(quoting.read_text())
    node = deal_at(on_disk, booked['deal_path'])

    assert booked['written'] is True
    assert node['Instrument']['.Deal']['Sales_Margin'] == 50_000.0
    assert [child['Instrument']['.Deal']['Buy_Sell'] for child in node['Children']] == [
        {'Buy': 'Sell', 'Sell': 'Buy'}[leg['buy_sell']] for leg in quote['legs']]

    marked_id, marked = run(on_disk)
    assert marked['status'] == 'done', marked.get('error')
    assert mtm(marked_id)[node['Instrument']['.Deal']['Reference']] == pytest.approx(
        charge['value'], abs=1.0), 'the book does not hold the margin the desk charged'


#: The desk's two-way as a book carries one: 0.4 vol points on the ATM rows and half that on the
#: wings, written around each quote's own mid. The bootstrap never reads these sides - the surface
#: stays the one the mid built - so what they buy is the quote's own CHARGE.
QUOTE_SPREAD = 0.004


@pytest.fixture
def quoting_two_way(quoting):
    """The same desk, quoting a two-way: bid and ask around every quote's mid on the served book."""
    document = json.loads(quoting.read_text())
    points = document['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Market Prices']['FXVolPrices.USD.ZAR']['instrument']['Points']
    for point in points:
        half = 0.5 * QUOTE_SPREAD * (1.0 if point['Quote_Type'] == 'ATM' else 0.5)
        point['Quoted_Bid'] = point['Quoted_Market_Value'] - half
        point['Quoted_Ask'] = point['Quoted_Market_Value'] + half
    quoting.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting))
    return quoting


def test_a_two_way_quote_books_the_mirror_at_the_margin_and_the_spread(quoting_two_way):
    """The quoting day on a book that quotes a two-way, with the desk's whole take read off the
    ENGINE rather than off the runner.

    Every leg is priced at the mid and what the market charges for the spread is levied on the
    coordinate the recipe solves, so the client is quoted minus the MARGIN alone - the spread being
    inside the terms rather than on the ticket - while the trade MARKS at minus the margin and the
    edge together. The book holds the bank's side of that paper, so once the approval books the
    mirror a base valuation of the book reports plus both, to the solve's own tolerance.

    And `edge` is the charge and nothing else: the sum of the legs' own `spread_charge`, each of
    them a number rather than a null, each saying where its vega was read.

    Killing mutation: the approval booking the quote as client paper rather than its mirror, which
    books the bank's side the wrong way round.
    """
    quote = quote_of('ZeroCostCollar', MARGIN_COLLAR, margin=MARGIN, netting_set=DEFAULT_SET)
    charge = quote['margin']['value']

    assert quote['edge'] > 0.0
    assert quote['edge'] == pytest.approx(
        sum(leg['spread_charge'] for leg in quote['legs']), rel=1e-12)
    assert {leg['spread_source'] for leg in quote['legs']} == {'surface'}
    assert quote['spread_note'] is None, 'the book quotes a two-way; there is no absence to name'
    assert quote['net'] == pytest.approx(-charge, abs=0.01)
    assert quote['net_mid'] == pytest.approx(-(charge + quote['edge']), abs=0.01)

    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    on_disk = json.loads(quoting_two_way.read_text())
    node = deal_at(on_disk, booked['deal_path'])
    assert booked['written'] is True

    marked_id, marked = run(on_disk)
    assert marked['status'] == 'done', marked.get('error')
    assert mtm(marked_id)[node['Instrument']['.Deal']['Reference']] == pytest.approx(
        charge + quote['edge'], abs=1.0), (
        'the book does not hold the margin and the spread the desk charged')


def test_a_fitted_structure_books_and_marks_at_the_margin_and_the_spread(quoting_two_way, recorded):
    """The one path where the PIN is load-bearing for the mark, walked end to end.

    A strip quoted on a fitted book prices under the fitted law, and its two-way charge comes off
    the lognormal reading of the same leg because a fitted leg publishes no quote sensitivity. Book
    it, and the book has to mark it the way it was dealt: `/book/quote` merges the quote's own
    `valuation_configuration` inside the same edit closure that splices the deal, and only then
    does a base valuation of the book report the bank at plus the margin and the edge.

    Without that merge the mirror is marked as a lognormal and the number is not the desk's take at
    all - a plausible mark on a trade nobody dealt at it.

    AND THE TICKET IS THAT PLAN. This is the one path where a pin moves it, so this is where the
    law is held: the `quote_filed` the acceptance files carries a `ticket`, and that hash is the
    plan hash of the book the booking left - the mirror spliced in AND the pin merged. A ticket
    taken without the pin is a plan no booking reaches, and a decision filed over it would sign
    nothing. The home is this gate's own, a copy of the session's under tmp: the rest of this file
    runs with none, and `derivus_spine` is imported HERE for the reason the service imports it
    inside the function.

    THE BOOK STATES THE DECLARED PATH COUNT, because the mark is an ordinary base valuation of the
    book and a strip walking a fitted law solves a strike 2.8e-2 per path wide: the identity below
    holds when the two readings share a count and a seed, and a book stating fewer than the quote
    is floored onto marks its own trade on a different estimator - at 1,024 paths this mark lands
    4.6% off the take it was quoted at, which is what `/book/status` names.

    Killing mutation: the approval booking the quote as client paper rather than its mirror, which
    books the bank's side the wrong way round.
    """
    from derivus_spine import SpineLog

    home = recorded
    document = json.loads(quoting_two_way.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors']['LogVar2FJModelParameters.ZAR'] = json.loads(dump(CALIBRATED))
    document['Calc']['Calculation']['MCMC_Simulations'] = structures.declared_paths()
    quoting_two_way.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting_two_way))
    # a fill carries a counterparty and a netting set on the row, so a recorded desk books the
    # strip under the client it was quoted for
    declared('CPTY_A', 'CLIENT_A', json.loads(dump(netting_set(
        'CLIENT_A', 'CPTY_A', [])))['Instrument']['.Deal'])

    quote = quote_of('Accumulator', ACCUMULATOR, margin=MARGIN, netting_set='CLIENT_A')
    charge = quote['margin']['value']
    take = charge + quote['edge']

    assert quote['legs'][0]['note'] is None, 'the leg did not join the calibration'
    assert quote['legs'][0]['spread_source'] == 'lognormal reading'
    assert quote['valuation_configuration'] == {
        'FXAccumulatorOptionDeal': {'SpotModel': 'LogVar2FJ'}}
    assert quote['edge'] > 0.0 and quote['charged_on'] == 'Strike_Price'
    assert quote['net'] == pytest.approx(-charge, abs=0.01)

    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    on_disk = json.loads(quoting_two_way.read_text())
    node = deal_at(on_disk, booked['deal_path'])

    assert booked['written'] is True
    assert on_disk['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Valuation Configuration'] == quote['valuation_configuration']

    log = SpineLog(home)
    try:
        filed, (fill,) = ([log.open_body(frame) for frame in log.frames()
                           if frame['event_type'] == kind] for kind in ('quote_filed', 'fill'))
    finally:
        log.close()
    assert len(filed) == 1 and filed[0]['quote_id'] == quote['quote_id']
    assert filed[0]['ticket'] == booked['ticket'] == service.spine.ticket(
        service.load(on_disk).plan_hash(), {key: value for key, value in fill.items()
                                            if key != 'ticket'}), \
        'the ticket is not the plan this booking left the book at, its model pin included'

    marked_id, marked = run(on_disk)
    assert marked['status'] == 'done', marked.get('error')
    assert mtm(marked_id)[node['Instrument']['.Deal']['Reference']] == pytest.approx(
        take, rel=1e-3), 'the fitted book does not hold the margin and the spread it charged'


def test_a_margin_in_a_currency_the_book_cannot_cross_refuses_at_the_verb(quoting):
    """A margin nobody can value is a price nobody can quote, and the salesperson finds out on the
    call rather than off a failed job: the verb refuses 422, naming the rate the book would need."""
    refused = CLIENT.post('/book/structure', content=dump(
        {'structure': 'ZeroCostCollar', 'params': MARGIN_COLLAR,
         'margin': {'amount': 50_000.0, 'currency': 'JPY'}}), headers=JSON)

    assert refused.status_code == 422
    assert 'FxRate.JPY' in refused.json()['detail']


def test_a_solve_takes_its_target_as_money_in_a_currency_the_book_carries(quoting):
    """The same margin on the deal verb. `target` is a number in the run's own currency or an
    amount in one the book carries a rate for; this book reports dollars and the ask is in rand, so
    the verb crosses it at the book's own spot and solves against THAT. The deal being solved is
    the one the desk books, so it marks at PLUS the margin - the opposite side from the client
    paper a structure quote hands back, and the same number. The answer is the deal as asked with
    the strike solved, recording the margin as agreed, which is the deal that books.

    Killing mutations: the solved deal left as asked, which books the trial strike; or recorded
    without its margin, which books a ticket that never says what was charged."""
    submitted = CLIENT.post('/book/solve', content=dump({
        'deal': FX_OPTION, 'field': 'Strike_Price', 'target': MARGIN,
        'bounds': [12.0, 30.0]}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
    solved = result['stats']['Solved']

    assert result['status'] == 'done', result.get('error')
    assert solved['target'] == pytest.approx(50_000.0 * SPOT, rel=1e-12), (
        'the solve ran against the amount rather than the money')
    assert solved['margin'] == {'amount': 50_000.0, 'currency': 'ZAR',
                                'pricing_currency': 'USD', 'value': solved['target']}
    assert mtm(submitted['result_id'])['OPT1'] == pytest.approx(50_000.0 * SPOT, abs=0.01)
    assert solved['deal'] == dict(json.loads(dump(FX_OPTION)), Strike_Price=solved['value'],
                                  Sales_Margin=50_000.0, Sales_Margin_Currency='ZAR')


#: A calibrated spot-model factor for the rand, as `/book/model` writes one: the ladder
#: `fx_surface_block` authors off this file's own bootstrapped `FXVol.USD.ZAR`, fitted through
#: `Config.bootstrap` at 2,048 paths and pasted here. The gate is about the MODEL reaching the book
#: with the trade, so what it needs of the fit is that the engine wrote it.
CALIBRATED = {
    'Property_Aliases': None, 'Kappa_L': 0.5, 'Sigma_L': 0.5, 'Rho_L': 0.2, 'Kappa_S': 6.0,
    'Cap_A': 4.605170185988092, 'Steps_Per_Year': 252.0, 'C_Min': 0.12,
    'Residual_Law': 'NIG', 'On_Guard': '', 'Stickiness_Band': 0.5,
    'Skew_Gradient': '-0.0222277544361,-2.12183436316',
    'Xi_Curve': utils.Curve([], [[0.0, 0.020733491013238004],
                                 [0.2493150684931507, 0.02438547422614177]]),
    'Rho_S': utils.Curve([], [[0.0, 0.08094527234766719]]),
    'Beta': utils.Curve([], [[0.0, -10.934407669066678]]),
    'Sigma_S': utils.Curve([], [[0.0, 2.256886996797385]]),
    'Alpha': utils.Curve([], [[0.0, 60.24372735960779]])}

#: An accumulator on the RAND: the orientation whose underlying IS the token a spot model is keyed
#: on, so it rides the fit as written and crosses no axis. The keying's own gates are in
#: `test_structures.py` and `test_fx_accumulator_json.py`.
#: An accrual strip is dealt both ways off one knock-out level, so the ask states its direction:
#: buying USD at every fixing is the accumulator, selling it the decumulator.
ACCUMULATOR = {'pair': 'USDZAR', 'expiry': '3M', 'notional': AMOUNT, 'notional_currency': 'ZAR',
               'buy_currency': 'USD', 'fixing_frequency': '1M', 'knockout': USDZAR * 1.10}


def test_a_leg_quoted_under_a_model_books_into_a_book_that_marks_it(quoting):
    """The model books WITH the trade, in the same atomic write, or the desk marks a trade at a
    price it was never dealt at.

    `structures.spot_model` pins the desk's family on the QUOTE's copy of the document, and that copy is
    thrown away when the answer is published - so an approval booking only the deal would leave a
    leg priced under a GARCH in a book whose `Valuation Configuration` says nothing, and the next
    mark would price it as a lognormal. So the quote REPORTS what it pinned, the pending file
    records it, and `/book/quote` merges it inside the same edit closure that splices the deal.
    What this gate reads is the FILE afterwards.

    And the approval REFUSES where the calibration went away between quote and approval: booking a
    switch over a factor nobody carries would skip the deal in the dependency loop and mark the
    trade at nothing.
    """
    document = json.loads(quoting.read_text())
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors']['LogVar2FJModelParameters.ZAR'] = json.loads(dump(CALIBRATED))
    document['Calc']['Calculation']['MCMC_Simulations'] = structures.declared_paths()
    quoting.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting))

    quote = quote_of('Accumulator', ACCUMULATOR, netting_set=DEFAULT_SET)
    pinned = {'FXAccumulatorOptionDeal': {'SpotModel': 'LogVar2FJ'}}

    assert quote['legs'][0]['note'] is None, 'the leg did not join the calibration'
    assert quote['valuation_configuration'] == pinned
    # the pending file is the record of what was quoted, model included
    filed = json.loads((quoting.parent / 'tmp' / (quote['quote_id'] + '.json')).read_text())
    assert filed['quote']['valuation_configuration'] == pinned

    before = json.loads(quoting.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    assert 'Valuation Configuration' not in before, 'the quote wrote on the book'

    # the calibration goes away between the quote and the approval: the approval refuses, the
    # book is untouched, and the message names the factor and the remedy
    dropped = json.loads(quoting.read_text())
    dropped['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].pop(
        'LogVar2FJModelParameters.ZAR')
    quoting.write_text(json.dumps(dropped, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting))
    unbookable = json.dumps(dropped, indent=2)
    refused = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']})

    assert refused.status_code == 422
    assert 'LogVar2FJModelParameters.ZAR' in refused.json()['detail']
    assert 're-quote' in refused.json()['detail'], 'a refusal without a remedy'
    assert quoting.read_text() == unbookable, 'a refused approval wrote'

    quoting.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting))
    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    after = json.loads(quoting.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']

    assert booked['written'] is True and booked['valuation_configuration'] == pinned
    assert after['Valuation Configuration'] == pinned, (
        'the book marks under a model the leg was not quoted under')


def test_a_what_if_of_a_quote_pinning_a_model_the_book_does_not_says_it_re_marks_the_book(quoting):
    """A pin is per deal TYPE, so a what-if of a quote pinning LogVar2FJ on its accumulator leg
    prices every accumulator the book holds under that model, where the book prices them
    lognormal. The answer says so beside its run: the type, the model each side prices on, how many
    standing trades it re-marks, and that the change in the book's total is not the candidate's
    alone. The same trade asked as a plain deal pins nothing and says nothing.

    Killing mutation: the book's models read after the quote's pins are merged in, which finds the
    type already under the quote's model and says nothing.
    """
    document = json.loads(quoting.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'LogVar2FJModelParameters.ZAR'] = json.loads(dump(CALIBRATED))
    document['Calc']['Calculation']['MCMC_Simulations'] = structures.declared_paths()
    quoting.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting))
    quote = quote_of('Accumulator', ACCUMULATOR)
    trade = structures.mirror(CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()['deal'])
    standing = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-STANDING', 'deal': trade}), headers=JSON).json()
    assert standing['written'] is True, standing

    def notes(**body):
        answer = CLIENT.post('/book/price', content=dump(body), headers=JSON).json()
        service.EXECUTOR.queue.join()
        return answer.get('notes')

    assert notes(quote_id=quote['quote_id']) == [
        'the quote pins FXAccumulatorOptionDeal to LogVar2FJ, where the book prices it lognormal, '
        "pinning no spot model: the run with the candidate re-marks the book's 1 standing "
        "FXAccumulatorOptionDeal under LogVar2FJ as well, so the change in the book's total is not "
        "the candidate's alone"]
    assert notes(deal=trade) is None


def test_a_leg_under_a_fitted_law_is_said_to_show_the_surface_no_vega(quoting_two_way):
    """A strip quoted on a fitted book walks the fitted law, which reads nothing off the surface's
    quotes, so the risk the quote measures shows the surface no vega from it and its spread is
    charged on a lognormal reading of the same leg: the quote says so in words beside the numbers.
    A what-if of that quote asking its greeks says the same of every accumulator its run prices
    under the law; one asking none says nothing of vega. No number moves.

    Killing mutation: the quote's sentence keyed on a leg read off the surface, which says nothing
    of the fitted leg.
    """
    document = json.loads(quoting_two_way.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'LogVar2FJModelParameters.ZAR'] = json.loads(dump(CALIBRATED))
    document['Calc']['Calculation']['MCMC_Simulations'] = structures.declared_paths()
    quoting_two_way.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting_two_way))
    quote = quote_of('Accumulator', ACCUMULATOR)

    def notes(**overrides):
        answer = CLIENT.post('/book/price', content=dump(dict(
            quote_id=quote['quote_id'], **overrides)), headers=JSON).json()
        service.EXECUTOR.queue.join()
        return answer.get('notes')

    assert quote['legs'][0]['spread_source'] == 'lognormal reading'
    assert quote['notes'] == [
        'the accumulator leg is priced under a fitted spot model, which reads nothing off the '
        "surface's quotes, so the risk the quote measures shows no vega to the surface from it, "
        'and its spread is charged on a lognormal reading of the same leg']
    assert notes(calculation_overrides={'Greeks': 'First'}) == [
        'every FXAccumulatorOptionDeal in the run, 1 of them, is priced under LogVar2FJ and shows '
        "no vega to the volatility surface: a fitted spot model reads nothing off the surface's "
        'quotes']
    assert notes() is None


def test_a_quote_and_a_solve_say_which_spot_model_priced_a_leg(quoting):
    """On a book carrying the USDZAR LogVar2FJ parameters and pinning no model, a quoted
    accumulator's leg says it priced under LogVar2FJ, the pin its quote writes on its own copy,
    while a solve of the same leg's terms says it priced lognormal, the book's own pins naming no
    model for the type.

    Killing mutation: the quote's legs read off the market before its passes pinned, which says
    the quoted leg priced lognormal.
    """
    document = json.loads(quoting.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'LogVar2FJModelParameters.ZAR'] = json.loads(dump(CALIBRATED))
    document['Calc']['Calculation']['MCMC_Simulations'] = structures.declared_paths()
    quoting.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(quoting))

    quote = quote_of('Accumulator', ACCUMULATOR)
    leg = quote['deal']['Children'][0]['Instrument']['.Deal']
    submitted = CLIENT.post('/book/solve', content=dump({
        'deal': dict(leg, Reference='SLV-ACC'), 'field': 'Underlying_Amount'}),
        headers=JSON).json()
    service.EXECUTOR.queue.join()
    result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()

    assert [row['model'] for row in quote['legs']] == ['priced under LogVar2FJ']
    assert result['stats']['Solved']['models'] == {'SLV-ACC': 'priced lognormal'}, result.get(
        'error')


def test_a_quote_with_no_map_prices_on_the_book_and_names_the_spot_it_used(quoting, tmp_path):
    """A quote prices on the LIVE spot when the terminal is up; the fallback when it is not IS the
    old path, said float for float.

    This `DV_HOME` holds no security map - a fresh desk, and the one live-spot refusal reachable
    with no terminal, since a quote never provisions. So the quote runs on the book's own ticked
    spot, says what is missing and the verb that provisions it - never the server's own path - and
    comes out identical to the same structure quoted through `structures.quote`. Close would not
    do: a fallback that moved a price would be the live-spot feature firing where there is no live
    spot.

    The book file is untouched either way - a spot is `bind='value'` data patched onto the JOB's
    copy, and a quote is not a trade.

    Killing mutation: the note naming the home it looked in, a path on the service's own disk.
    """
    before = quoting.read_bytes()
    quote = quote_of('ZeroCostCollar', COLLAR)
    document, _ = service.BOOK.read()
    unchanged = structures.quote(document, 'ZeroCostCollar', COLLAR)

    assert quote['spot']['source'] == 'book'
    note = quote['spot']['note']
    assert 'no security map' in note and 'holding mark' in note, note
    assert str(tmp_path) not in note, 'the note leaks a path on the service\'s own disk'
    assert quote['spot']['value_market'] == USDZAR

    assert (quote['net'], quote['net_mid']) == (unchanged['net'], unchanged['net_mid'])
    for row, same in zip(quote['legs'], unchanged['legs']):
        assert (row['premium'], row['strike_market'], row['solved']) == (
            same['premium'], same['strike_market'], same['solved']), row
    assert quoting.read_bytes() == before


def test_a_terminal_that_failed_a_live_spot_is_not_asked_again_inside_the_backoff(
        quoting, tmp_path, monkeypatch):
    """A LIVE SPOT THAT REACHED THE TERMINAL AND FAILED IS LEARNED ONCE. On a verified desk whose
    terminal refuses the USDZAR spot, the first quote asks it and prices on the book's spot naming
    the refusal; the next, inside `SPOT_BACKOFF_SECONDS`, prices the same way under the same note
    without asking, so a dead terminal costs one quote its timeout rather than every quote.

    Killing mutation: `live_spot_crosses` reading no remembered failure, so the second quote asks
    the terminal again.
    """
    seeded_map(tmp_path, ('fx_spot', 'USDZAR'))
    terminal = canned_terminal(monkeypatch, canned({}, dead=['USDZAR BGN Curncy']))
    first, second = (quote_of('ZeroCostCollar', COLLAR)['spot'] for _ in range(2))

    assert first['source'] == second['source'] == 'book'
    assert first['note'] == second['note'] and 'USDZAR BGN Curncy' in first['note'], first
    assert terminal.asked == ['USDZAR BGN Curncy'], 'the backoff asked the terminal again'


def test_an_unknown_quote_id_is_refused_by_its_id_and_names_no_path(quoting):
    """A quote id nobody gave is a 404 naming the id and what is true for the seat asking - the
    desk holds no quote under it, or none it is shown - and no folder on the service's own disk,
    which nobody at a desk can act on. Nothing is written.

    Killing mutation: the folder the pending files are kept in printed by the refusal."""
    before = quoting.read_bytes()
    answer = CLIENT.post('/book/quote', json={'quote_id': 'nosuchquoteid'})

    assert answer.status_code == 404
    assert 'nosuchquoteid' in answer.json()['detail']
    assert 'holds no quote under that id' in answer.json()['detail']
    assert str(quoting.parent) not in answer.json()['detail']
    assert quoting.read_bytes() == before


def test_a_pending_trade_the_book_would_refuse_is_refused_in_the_booking_wording(quoting,
                                                                                 tmp_path):
    """An approval is a BOOKING, so it is refused on what it would land in and in the same words as
    `test_a_bad_amendment_touches_nothing` - one validate-before-write seam, or the two paths have
    drifted. The pending file is authored here with what the runner files on every quote - its
    stamp, its terms pinned as a quote pins them and what the client pays - because that is the
    only way to reach the refusal branch without asking the runner for a quote it would rightly
    decline.

    Killing mutation: validate-before-write switched off, which writes a deal the book refuses.
    """
    before = quoting.read_bytes()
    pending = tmp_path / 'tmp'
    pending.mkdir(parents=True, exist_ok=True)
    broken = json.loads(dump(dict(CASHFLOW, Reference='BROKEN', Currency='GBP',
                                  Discount_Rate='GBP')))
    ctx = service.load(service.BOOK.read()[0])
    values_bytes = spine.values_of(ctx)
    values_hash = ctx.values_hash()
    (pending / (values_hash + service.VALUES_SUFFIX)).write_bytes(values_bytes)
    (pending / 'authored.json').write_text(json.dumps({
        'quote': {'quote_id': 'authored', 'netting_set': DEFAULT_SET,
                  'premium': {'amount': 0.0, 'currency': 'GBP'}},
        'deal': broken, 'terms': service.quoted_terms(broken, DEFAULT_SET, None),
        'pinned': {'values_hash': values_hash, 'plan_hash': ctx.plan_hash()},
        'quoted_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=2),
        newline='\n')

    refused = CLIENT.post('/book/quote', json={'quote_id': 'authored'}).json()

    assert refused['written'] is False
    assert 'no market data for InterestRate.GBP' in refused['refused']
    assert quoting.read_bytes() == before
    # a refusal is an answer, not a deletion: the pending trade is still there to be corrected
    assert (pending / 'authored.json').is_file()


def test_the_quote_sheet_lands_beside_the_pending_trade(quoting, tmp_path):
    """The sheet is a real xlsx workbook next to the quote file, under the same id. Skipped rather
    than faked when the `quote` extra is absent. `derivus.quote_sheet` owns what is inside the
    three sheets; this owns the wiring - the job reaches the writer, names the file, wrote a
    workbook.
    """
    pytest.importorskip('derivus.quote_sheet',
                        reason='the quote extra is not installed - there is no sheet to find')
    quote = quote_of('ZeroCostCollar', COLLAR)
    sheet = tmp_path / 'tmp' / (quote['quote_id'] + '.xlsx')

    assert quote['files']['sheet'] == str(sheet)
    assert 'sheet_note' not in quote['files']
    assert zipfile.is_zipfile(str(sheet))


def test_a_pending_quote_and_its_sheet_are_read_back_by_id(quoting, tmp_path):
    """A quote is filed as a FILE on the service's disk, so a client that is not on that machine
    needs the two reads: the pending trade as JSON, and the sheet as the spreadsheet itself rather
    than a path nothing else can open.

    Killing mutations: the sheet verb answering the JSON's bytes (the zip signature is what says
    it is a workbook); the id checked by anything but a basename, which the backslashed path then
    reads out of the desk's own tmp.
    """
    pytest.importorskip('derivus.quote_sheet',
                        reason='the quote extra is not installed - there is no sheet to read')
    quote = quote_of('ZeroCostCollar', COLLAR)

    pending = CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()
    sheet = CLIENT.get('/book/quote/{}/sheet'.format(quote['quote_id']))

    filed = json.loads((tmp_path / 'tmp' / (quote['quote_id'] + '.json')).read_text())
    assert {key: pending[key] for key in filed} == filed and pending['stands'] == 'quoted'
    assert pending['deal'] == quote['deal'] and pending['quoted_at']
    assert sheet.status_code == 200 and sheet.content[:2] == b'PK'
    assert sheet.headers['content-type'] == service.QUOTE_SHEET_MIME

    unknown = CLIENT.get('/book/quote/nosuchquoteid')
    assert unknown.status_code == 404 and 'holds no quote under that id' in unknown.json()['detail']
    assert str(tmp_path) not in unknown.json()['detail'], 'the refusal names a path on the disk'
    escaping = CLIENT.get('/book/quote/..%5C..%5Cbook')
    assert escaping.status_code == 422 and 'is not a quote id' in escaping.json()['detail']


def test_a_quote_given_with_no_sheet_writer_says_what_the_desk_lacks(quoting, tmp_path):
    """A sheet is the `quote` extra's and a quote never fails for want of one, so the read refuses
    404 carrying the quote's OWN `sheet_note` - what the desk lacks, not a bare miss. Authored here
    because that is the only way to reach the branch on a workstation that has the writer.

    Killing mutation: the refusal saying 'no sheet' without the note, which leaves a desk with
    nothing to do about it.
    """
    quote_id = quote_of('ZeroCostCollar', COLLAR)['quote_id']
    filed = tmp_path / 'tmp' / (quote_id + '.json')
    pending = json.loads(filed.read_text())
    pending['quote']['files'] = {'sheet': None,
                                 'sheet_note': 'this desk has no spreadsheet writer'}
    filed.write_text(json.dumps(pending), newline='\n')
    filed.with_suffix('.xlsx').unlink(missing_ok=True)

    answer = CLIENT.get('/book/quote/{}/sheet'.format(quote_id))

    assert answer.status_code == 404
    assert 'this desk has no spreadsheet writer' in answer.json()['detail']
    assert CLIENT.get('/book/quote/' + quote_id).json()['quote']['files']['sheet'] is None


def test_a_composed_candidate_prices_its_legs_not_an_empty_container(book):
    """A composed StructuredDeal arriving with node-shaped children prices as the sum of those legs.
    MUTATION: `splice_deal` dropping the composed children back to an empty list prices the
    container at 0.0 with nothing said against it. Non-vacuity is each leg carrying a real value."""
    legs = [dict(CASHFLOW, Reference='CMP_A'), dict(BOOKED, Reference='CMP_B')]
    composed = {'Object': 'StructuredDeal', 'Reference': 'CMP1', 'Currency': 'USD',
                'Net_Cashflows': 'No',
                'Children': [{'Instrument': {'.Deal': json.loads(dump(leg))}} for leg in legs]}
    run = CLIENT.post('/book/price', content=dump({'deal': composed}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    values = mtm(run['result_id'])

    expected = {leg['Reference']: leg['Amount'] * SPOT * np.exp(-RATE * 2.0) for leg in legs}
    for reference, value in expected.items():
        assert abs(value) > 1.0  # a leg worth nothing would make the sum check vacuous
        assert values[reference] == pytest.approx(value, rel=1e-9)
    assert values['CMP1'] == pytest.approx(sum(expected.values()), rel=1e-9)


# --------------------------------------------------------------------------------------------
# the blotter's two data views: consolidated risk, and the XVA projection
# --------------------------------------------------------------------------------------------
def test_the_consolidated_risk_is_the_book_priced_once_and_it_follows_a_booking(quoting):
    """`/book/risk` on the quoting book. COHERENCE: `mtm` is the sum of `per_deal`, and each
    per-deal value is what the ORDINARY `/book/price` run reports, so the view is not a second
    opinion. WARMTH: the same book answers the identical object off the cache, etag and `as_of`
    included. FOLLOWING: a booking moves the etag with the answer behind it.

    The book carries a real USDZAR surface, so the gradient is not vacuous: the FX option puts
    `FXVol.USD.ZAR` rows in `greeks` on TWO tenor coordinates - the surface-node case the
    flattening exists for - beside one-coordinate curve rows and a no-coordinate spot. Its quotes
    are vols, so each reads per vol point; killing mutation: a vol quote read per unit.
    """
    before = CLIENT.get('/book/risk').json()
    assert CLIENT.get('/book/risk').json() == before, 'a warm hit re-ran the book'
    assert before['mtm'] == pytest.approx(sum(row['value'] for row in before['per_deal']))

    booked = CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-OPT1', 'deal': FX_OPTION}), headers=JSON).json()
    assert booked['written'] is True, booked
    after = CLIENT.get('/book/risk').json()

    assert after['etag'] != before['etag'], 'a booking left the risk etag standing'
    assert [row['reference'] for row in after['in_sets']] == ['CF1', 'OPT1']
    assert [row['deal_path'] for row in after['in_sets']] == ['0/0', '0/1']
    assert after['mtm'] == pytest.approx(sum(row['value'] for row in after['in_sets']))
    assert after['currency'] == 'USD'

    # the decisive half: the same numbers the ordinary pricing path reports for the same book
    priced = CLIENT.post('/book/price', content=dump({}), headers=JSON).json()
    service.EXECUTOR.queue.join()
    values = mtm(priced['result_id'])
    for row in after['in_sets']:
        assert abs(row['value']) > 1.0, 'a deal worth nothing makes the comparison vacuous'
        assert row['value'] == pytest.approx(values[row['reference']], rel=1e-9)

    greeks = {row['factor']: row for row in after['greeks']}
    assert 'FxRate.ZAR' in greeks and 'tenor' not in greeks['FxRate.ZAR'], 'a spot has no tenor'
    assert len(greeks['InterestRate.ZAR']['tenor']) == 1, 'a curve point is one coordinate'
    assert len(greeks['FXVol.USD.ZAR']['tenor']) == 2, 'a surface node is two'
    assert any(row['factor'] == 'FXVol.USD.ZAR' and row['value'] for row in after['greeks']), \
        'the option booked no vega - the gradient is vacuous'
    # the surface is built from the book's own FX vol quotes, so its risk is read on them too
    assert after['quoted'] == ['FXVol.USD.ZAR'] and after['quote_note'] is None
    assert {row['block'] for row in after['quotes']} == {'FXVolPrices.USD.ZAR'}
    assert max(abs(row['value']) for row in after['quotes']) > 1.0
    # a vol quote is in the surface's own units, so it reads per vol point as the surface does
    assert {row['per'] for row in after['quotes']} == {'per vol point'}
    assert all(row['risk'] == row['value'] * 0.01 for row in after['quotes'])


def test_the_risk_reads_the_rand_on_usdzar_and_the_surface_s_vega_by_expiry(quoting):
    """`/book/risk` reads the rand spot on USDZAR, the pair `FXVol.USD.ZAR` orders: its level the
    factor's reciprocal, its delta per 1% of the pair minus the factor's, its derivative per unit
    of the pair the factor's times minus the level squared, its spot date two business days after
    the book's Friday; the surface's vega at each expiry is its nodes there summed.

    Killing mutations: the level left as the factor's own, the rand's price in dollars; the spot
    date read as the book's own day.
    """
    for deal in (FX_OPTION, dict(FX_OPTION, Reference='OPT2', Strike_Price=SPOT * 1.05,
                                 Expiry_Date=BASE + pd.DateOffset(months=6),
                                 Delivery_Date=BASE + pd.DateOffset(months=6))):
        assert CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
            'execution_reference': 'EXEC-' + deal['Reference'], 'deal': deal}),
            headers=JSON).json()['written'] is True
    risk = CLIENT.get('/book/risk').json()
    spot = next(row for row in risk['greeks'] if row['factor'] == 'FxRate.ZAR')
    assert risk['pairs'] == [{
        'pair': 'USDZAR', 'factor': 'FxRate.ZAR', 'level': 1.0 / spot['level'],
        'value': -spot['value'] * spot['level'] ** 2, 'risk': -spot['risk'], 'per': 'per 1%',
        'spot_date': '2024-07-02'}]
    nodes = {}
    for row in risk['greeks']:
        if row['factor'] == 'FXVol.USD.ZAR':
            nodes.setdefault(row['tenor'][1], []).append(row['risk'])
    assert len(nodes) > 1 and any(len(risks) > 1 for risks in nodes.values()), nodes
    assert risk['vegas'] == [{'surface': 'FXVol.USD.ZAR', 'expiry': expiry, 'vega': sum(risks)}
                             for expiry, risks in sorted(nodes.items())]


def test_the_risk_reads_each_factor_per_the_move_a_desk_quotes_and_that_move_reprices_to_it(book):
    """`/book/risk` reads every row per the move its factor's class declares - a spot per 1% of its
    level, a curve point per basis point, a surface node per vol point, a type declaring none per
    unit, as is each parameter of an SVI surface, which is no vol - `value` and `level` standing as
    they were. BY HAND: each move bumped on the live book through `POST /book/market`, up and down -
    the ZAR and equity spots by 1% of themselves, every knot of the ZAR curve by a basis point,
    every node of the equity surface by a vol point - moves `mtm` by that factor's rows' `risk`
    summed, to first order (a central difference).

    Killing mutations: a relative move read without its level, `risk` = value x 0.01, which reads
    the ZAR spot 18.5 times small; a curve read per unit, its basis point dropped; `level` taken
    as the factor's own for the absolute moves too, which scales the curve by its 2% rate; and a
    surface's parameter read per vol point, its own field names unread.
    """
    svi = dict({'Surface_Type': 'SVI', 'Moneyness_Rule': 'Sticky_Moneyness'}, **{
        name: utils.Curve([], [[t, value] for t, value in zip((0.4, 1.5), values)])
        for name, values in (('ATM_Ref', (SPOT, SPOT)), ('a', (0.018, 0.016)), ('b', (0.06, 0.04)),
                             ('rho', (-0.4, -0.3)), ('m', (0.03, 0.05)), ('sigma', (0.15, 0.25)))})
    document = json.loads(book.read_text())
    document['Calc']['Deals']['Deals']['Children'] += [{'Instrument': {'.Deal': json.loads(
        dump(deal))}} for deal in (dict(BINARY, Payoff=1_000_000.0), FX_OPTION)]
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'].update(
        json.loads(dump(dict(EQUITY, **{'FXVol.USD.ZAR': svi}))))
    service.BOOK = seed_book(book, document, indent=4)
    risk = CLIENT.get('/book/risk').json()
    factors = {}
    for row in risk['greeks']:
        factors.setdefault(row['factor'], []).append(row)
    parameters = [row for row in risk['greeks'] if row['factor'].startswith('FXVol.USD.ZAR.')]
    assert parameters and all(row['per'] == 'per unit' and row['risk'] == row['value']
                              for row in parameters), parameters
    assert {name: {row['per'] for row in rows} for name, rows in factors.items()
            if not name.startswith('FXVol.')} == {
        'FxRate.ZAR': {'per 1%'}, 'EquityPrice.EQ': {'per 1%'}, 'InterestRate.ZAR': {'per bp'},
        'InterestRate.USD': {'per bp'}, 'DividendRate.EQ': {'per bp'},
        'EquityPriceVol.EQ': {'per vol point'}}
    assert factors['FxRate.ZAR'][0]['level'] == SPOT

    def moved(name, field, shift):
        standing = document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
            name][field]
        marks = []
        for sign in (1.0, -1.0, 0.0):
            assert CLIENT.post('/book/market', json={'patch': {name: {field: shift(
                standing, sign)}}}).json()['written'] is True
            marks.append(CLIENT.get('/book/risk').json()['mtm'])
        return (marks[0] - marks[1]) / 2.0

    def shifted(by):
        # a shape's values patch is its last column, the coordinates standing
        return lambda shape, sign: [row[-1] + sign * by for row in shape['.Curve']['data']]

    for name, field, shift, tolerance in (
            ('FxRate.ZAR', 'Spot', lambda spot, sign: spot * (1.0 + 0.01 * sign), 1e-3),
            ('EquityPrice.EQ', 'Spot', lambda spot, sign: spot * (1.0 + 0.01 * sign), 1e-3),
            ('InterestRate.ZAR', 'Curve', shifted(1e-4), 1e-6),
            ('EquityPriceVol.EQ', 'Surface', shifted(0.01), 1e-3)):
        read = sum(row['risk'] for row in factors[name])
        assert abs(read) > 10.0, '{} barely moves the book, so the comparison is vacuous'.format(
            name)
        assert moved(name, field, shift) == pytest.approx(read, rel=tolerance), name
    assert CLIENT.get('/book/risk').json()['mtm'] == risk['mtm'], 'the bumps were not put back'


def test_a_swaption_vol_reads_per_unit_its_distribution_being_each_surface_s_own(tmp_path):
    """`/book/risk` reads a swaption vol space per unit: `Distribution_Type` is the surface's own,
    and a vol point of a Normal space is 100bp of normal vol, so no move suits the class. The
    declared-defaults world's swaption, served as the book, reads its `InterestYieldVol` rows so.

    Killing mutation: `InterestYieldVol` left at the vol point `Factor3D` declares.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_declared_defaults as declared

    swaption = dict(next(deal for deal in declared.BOOK if deal['Reference'] == 'SWPT'))
    legs = swaption.pop('Children')
    document = json.loads(dump(job(
        deals=(swaption,), factors=declared.world(), Base_Date=declared.WORLD_BASE,
        sections={'System Parameters': {'Base_Currency': 'USD', 'Base_Date': declared.WORLD_BASE}})))
    document['Calc']['Deals']['Deals']['Children'][0]['Children'] = [
        {'Instrument': {'.Deal': json.loads(dump(leg))}} for leg in legs]
    (tmp_path / 'book.json').write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(tmp_path / 'book.json', indent=2)
    try:
        greeks = CLIENT.get('/book/risk').json()['greeks']
    finally:
        service.BOOK = None
    vols = [row for row in greeks if row['factor'] == 'InterestYieldVol.USD-PROJ']
    assert vols and all(row['per'] == 'per unit' and row['risk'] == row['value']
                        for row in vols), vols


def test_a_book_holding_a_deal_it_cannot_price_has_no_consolidated_risk(quoting, tmp_path):
    """`/book/risk` over a book holding the unreadable cash flow answers 422 in the skip's words,
    its kind `unpriced`, with its surface refitted from its quotes and on its factors alike.
    Killing mutations: either run of `quote_run` without `utils.run_whole` - 200, the book without
    CF_GAP; the refusal raised with no kind of its own, which answers `refused`."""
    quoted = json.loads(quoting.read_text())
    quoted['Calc']['Deals']['Deals']['Children'] += [
        {'Instrument': {'.Deal': json.loads(dump(deal))}} for deal in (FX_OPTION, UNREAD)]
    plain = json.loads(dump(job(deals=(CASHFLOW, UNREAD))))
    for path, document in ((quoting, quoted), (tmp_path / 'plain.json', plain)):
        path.write_text(json.dumps(document, indent=2), newline='\n')
        service.BOOK = seed_book(path, indent=2)
        answer = CLIENT.get('/book/risk')
        assert (answer.status_code, answer.json().get('detail'), answer.json().get('code')) == (
            422, "the book will not price a consolidated risk run: the run skipped what it could "
            "not price (1 Deals Skipped): FixedCashflowDeal CF_GAP Cannot find "
            "InterestRate.ZAR-SWAP - Skipped", 'unpriced'), (path.name, answer.json())


def test_a_book_whose_value_no_factor_reaches_answers_its_risk_or_names_what_it_skipped(tmp_path):
    """NOTHING MOVES A BOOK NO FACTOR REACHES, AND THAT IS ITS RISK. `/book/risk` over a book whose
    one cash flow paid last week answers no mark and no greek, and over one whose one cash flow
    discounts on a curve the market lacks names the skip - whatever `Greeks` the book's own block
    states, the read running its own.

    Killing mutation: `pricing.greeks` differentiating a value no leaf reaches, which answers both
    422 in the backward's words, `element 0 of tensors does not require grad`.
    """
    answers = []
    for name, deal in (('paid', dict(CASHFLOW, Payment_Date=BASE - pd.DateOffset(days=5))),
                       ('unread', dict(CASHFLOW, Discount_Rate='GBP'))):
        path = tmp_path / (name + '.json')
        path.write_text(json.dumps(json.loads(dump(job(deals=(deal,), Greeks='Yes'))), indent=2),
                        newline='\n')
        service.BOOK = seed_book(path, indent=2)
        try:
            answers.append(CLIENT.get('/book/risk'))
        finally:
            service.BOOK = None
    paid, unread = answers
    assert paid.status_code == 200 and (
        paid.json()['mtm'], paid.json()['in_sets'], paid.json()['greeks']) == (0.0, [], []), paid.text
    assert (unread.status_code, unread.json()['detail']) == (
        422, 'the book will not price a consolidated risk run: the run skipped what it could not '
             'price (1 Deals Skipped): FixedCashflowDeal CF1 Cannot find InterestRate.GBP - '
             'Skipped'), unread.text


def curve_book(path, bootstrapper=True):
    """A book reading ONE curve - a four-year swap forecasting and discounting on `USD-3M` - whose
    block is solved against `USD-OIS`, the multi-curve world's own quotes and true curves standing
    as its market data. The book's own FX rate names `USD-3M` too, so `USD-OIS` reaches the book
    through the FIT and nothing else: the coupling a factor-space gradient cannot show."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rates_world import BASE as CURVE_BASE, par_swap
    from test_interest_rate_prices import authored_world

    market_prices, factors, _ = authored_world('usd')
    factors['FxRate.USD']['Interest_Rate'] = 'USD-3M'
    sections = {'System Parameters': {'Base_Currency': 'USD', 'Base_Date': CURVE_BASE},
                'Market Prices': market_prices}
    if bootstrapper:
        sections['Bootstrapper Configuration'] = {'InterestRate': {'Prices': 'InterestRate'}}
    document = json.loads(dump(job(
        deals=(par_swap('SWP_4Y', 'USD', 'USD-3M', 'USD-3M', 4, 3.9),), factors=factors,
        sections=sections, Base_Date=CURVE_BASE)))
    path.write_text(json.dumps(document, indent=2), newline='\n')
    return document


def refitted_value(document):
    """The book re-bootstrapped from its quotes and priced, by the ordinary path and in process."""
    context = in_process(document)
    context.bootstrap()
    _, out = context.run_job()
    frame = out['Results']['mtm']
    return float(frame.loc[frame['Reference'] == 'SWP_4Y', 'Value'].iloc[0])


def test_the_consolidated_risk_is_read_on_the_quotes_the_curves_are_built_from(tmp_path):
    """`/book/risk` in QUOTE space. The book reads `USD-3M` alone; its block discounts on `USD-OIS`,
    so an OIS quote moves the book through the fit and the factor-space gradient has no row for it.
    Every quote of BOTH blocks is a row, once, filed under its own block, and the row IS the move of
    the book re-bootstrapped with that quote bumped - a central difference, which is what a
    desk's own bump-and-refit would read.

    KILLING MUTATIONS, each red: the coupled set's leaf read under each member's name, which files
    every row twice; the blocks the book reads refitted without the blocks they stand on, which
    drops the OIS rows, the OIS curve then a constant of the 3M fit; the blocks solved one at a
    time under a quote derivative, which leaves the OIS leaf with no gradient at all - the curve
    family formed its coupled sets for a ride alone; a family nothing fits going unsaid; and a rate
    quote read per its curve's basis point, its unit being the quote's own and no decimal rate.
    """
    document = curve_book(tmp_path / 'book.json')
    service.BOOK = seed_book(tmp_path / 'book.json', indent=2)
    try:
        risk = CLIENT.get('/book/risk').json()
    finally:
        service.BOOK = None

    prices = document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices']
    assert risk['quote_note'] is None
    assert risk['quoted'] == ['InterestRate.USD-3M', 'InterestRate.USD-OIS']
    assert 'InterestRate.USD-OIS' not in {row['factor'] for row in risk['greeks']}, (
        'the book reads the OIS curve directly, so the gate no longer measures the coupling')
    rows = {}
    for row in risk['quotes']:
        assert (row['block'], row['quote']) not in rows, 'a quote reported twice'
        assert (row['per'], row['risk']) == ('per unit', row['value']), row
        rows[row['block'], row['quote']] = row['value']
    for block, market_price in prices.items():
        assert [quote for name, quote in rows if name == block] == [
            point['Descriptor'] for point in market_price['instrument']['Points']]

    for block in prices:
        points = prices[block]['instrument']['Points']
        largest = max(range(len(points)), key=lambda i: abs(rows[block, points[i]['Descriptor']]))
        reported = rows[block, points[largest]['Descriptor']]
        assert abs(reported) > 1.0, 'a quote the book does not move with makes the check vacuous'
        moved = []
        for step in (0.01, -0.01):
            bumped = json.loads(json.dumps(document))
            bumped['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices'][block][
                'instrument']['Points'][largest]['Quoted_Market_Value'] += step
            moved.append(refitted_value(bumped))
        assert reported == pytest.approx((moved[0] - moved[1]) / 0.02, rel=1e-6), block

    # a book whose quotes fit nothing - no bootstrapper configured - reads on its factors, SAYING so
    curve_book(tmp_path / 'bare.json', bootstrapper=False)
    service.BOOK = seed_book(tmp_path / 'bare.json', indent=2)
    try:
        bare = CLIENT.get('/book/risk').json()
    finally:
        service.BOOK = None
    assert bare['quotes'] == [] and bare['quoted'] == []
    assert all(block in bare['quote_note'] for block in prices), bare['quote_note']
    assert bare['greeks'] and bare['mtm'] == pytest.approx(risk['mtm'], rel=1e-9)


def test_the_consolidated_risk_writes_nothing_on_the_document_it_values(tmp_path):
    """The consolidated risk run restates the calculation and switches `Quote_Sensitivity` on in
    each block it refits, both on copies of the levels it writes at and of nothing else: the
    document it is handed hashes after the run as before it, on a book whose curves are built from
    quotes, and the answer is the one `/book/risk` gives over the same file.

    Killing mutations, each red on the hash: the calculation updated where it stands, which leaves
    the document a base valuation with greeks on; the `Market Prices` written into the document's
    own explicit block, which leaves its quotes carrying the switch.
    """
    curve_book(tmp_path / 'book.json')
    service.BOOK = seed_book(tmp_path / 'book.json', indent=2)
    try:
        document = service.BOOK.read()[0]
        before = derivus.content_hash(document)
        answer = service.consolidated_risk(document)
        assert derivus.content_hash(document) == before, 'the risk run wrote the document it read'
        read = CLIENT.get('/book/risk').json()
    finally:
        service.BOOK = None
    shown = {key: value for key, value in read.items()
             if key not in ('as_of', 'etag', 'per_position')}
    assert len(read['per_position']) == 1 and answer['quotes'] and shown == {
        key: value for key, value in answer.items() if key != 'as_of'}


def cold_read(path):
    """`/book/risk` off a newly served book over `path`, which keeps no refit yet, `as_of` aside."""
    service.BOOK = service.Book(str(path))
    return {key: value for key, value in CLIENT.get('/book/risk').json().items() if key != 'as_of'}


def test_a_booking_is_valued_on_the_markets_kept_refit_to_the_bit_of_a_cold_book(quoting):
    """`/book/risk` keeps the refit by the MARKET and not the book. The quoting book, an FX option
    booked, refits its surface connected once; a second option booked moves the deals and leaves
    the market, so the read after it is valued on that same kept refit - and reads, to the bit,
    what a newly served book over the same file reads by refitting. A tick moves the market: the
    read after it refits, and again reads what a cold book reads.

    KILLING MUTATIONS, each red: the refit kept by the deals as well (a second refit after the
    booking); kept by the blocks alone (the tick valued on the stale surface, its vega rows the
    old ones); the kept quotes' gradient not reset (every quote row doubled); and the kept refit
    valuing its own deals rather than the request's (the second option missing from `per_deal`).
    """
    def read():
        return {key: value for key, value in CLIENT.get('/book/risk').json().items()
                if key != 'as_of'}

    assert CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-OPT1', 'deal': FX_OPTION}), headers=JSON).json()['written'] is True
    first = read()
    kept = list(service.BOOK.calibrations.entries.values())
    assert len(kept) == 1 and first['quotes'], first['quote_note']

    put = dict(FX_OPTION, Reference='OPT2', Option_Type='Put', Strike_Price=SPOT * 0.95)
    assert CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'agreement': DEFAULT_SET, 'quantity': 1.0,
        'execution_reference': 'EXEC-OPT2', 'deal': put}), headers=JSON).json()['written'] is True
    booked = read()
    assert list(service.BOOK.calibrations.entries.values()) == kept, 'a booking refitted'
    assert [row['reference'] for row in booked['in_sets']] == ['CF1', 'OPT1', 'OPT2']
    assert booked['quotes'] != first['quotes'], 'the put moved no vega - the gate is vacuous'
    assert booked == cold_read(quoting)

    quotes = fx_vol_quotes()
    quotes['FXVolPrices.USD.ZAR']['instrument']['Points'][3]['Quoted_Market_Value'] += 0.005
    assert CLIENT.post('/book/market', content=dump({'quotes': quotes}),
                       headers=JSON).json()['written'] is True
    ticked = read()
    assert len(service.BOOK.calibrations.entries) == 2, 'a tick valued on the refit before it'
    assert ticked['quotes'] != booked['quotes']
    assert ticked == cold_read(quoting)


def forward_book(path, deals):
    """A ZAR book whose `USD-OIS` curve is solved from par quotes and whose ZAR curve from USDZAR
    outrights - the block no quote derivative can be carried through, the outright landing in an
    amount rather than a schedule - both curves standing in `Price Factors` as solved."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rates_world import BASE as CURVE_BASE
    from test_interest_rate_prices import fx_bootstrapped, fx_world

    document = json.loads(dump(job(
        deals=deals, factors=fx_bootstrapped(fx_world()),
        sections={'System Parameters': {'Base_Currency': 'ZAR', 'Base_Date': CURVE_BASE},
                  'Market Prices': fx_world(),
                  'Bootstrapper Configuration': {'InterestRate': {'Prices': 'InterestRate'}}},
        Base_Date=CURVE_BASE, Currency='ZAR')))
    path.write_text(json.dumps(document, indent=2), newline='\n')
    return document


def test_a_block_that_cannot_carry_a_quote_derivative_is_named_and_the_rest_stays_in_quotes(
        tmp_path):
    """`/book/risk` RETRIES A REFUSING BLOCK OFF ITS QUOTES. The book holds a USD swap on `USD-OIS`
    and a ZAR cashflow on the curve solved from USDZAR outrights, whose block refuses
    `Quote_Sensitivity` by name. That block is refitted with the switch off and named with its own
    refusal, its curve read on its factor, while every `USD-OIS` quote is a row once, to the bit
    the row the swap reads alone, and the marks are the ordinary pricing run's.

    KILLING MUTATION: one refusal reading the whole book on its factors, which leaves no quote row
    at all.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rates_world import BASE as CURVE_BASE, par_swap
    from test_interest_rate_prices import USD_CURVE, ZAR_CURVE

    swap = par_swap('USW_2Y', 'USD', USD_CURVE, USD_CURVE, 2, 4.0)
    cash = dict(CASHFLOW, Reference='ZCF', Discount_Rate=ZAR_CURVE,
                Payment_Date=CURVE_BASE + pd.DateOffset(months=9))
    document = forward_book(tmp_path / 'book.json', (swap, cash))
    forward_book(tmp_path / 'swap.json', (swap,))
    try:
        service.BOOK = seed_book(tmp_path / 'swap.json', indent=2)
        alone = cold_read(tmp_path / 'swap.json')
        service.BOOK = seed_book(tmp_path / 'book.json', indent=2)
        risk = cold_read(tmp_path / 'book.json')
        priced = CLIENT.post('/book/price', content=dump({}), headers=JSON).json()
        service.EXECUTOR.queue.join()
        values = mtm(priced['result_id'])
    finally:
        service.BOOK = None

    refusing, carrying = ('InterestRatePrices.' + name for name in (ZAR_CURVE, USD_CURVE))
    assert risk['quoted'] == ['InterestRate.' + USD_CURVE], risk['quote_note']
    assert risk['quote_note'].startswith(refusing + ' is read on its factors')
    assert 'FXForwardDeal' in risk['quote_note'] and carrying not in risk['quote_note']
    assert 'InterestRate.' + ZAR_CURVE in {row['factor'] for row in risk['greeks']}
    points = document['Calc']['MergeMarketData']['ExplicitMarketData']['Market Prices'][
        carrying]['instrument']['Points']
    assert [(row['block'], row['quote']) for row in risk['quotes']] == [
        (carrying, point['Descriptor']) for point in points]
    assert max(abs(row['value']) for row in risk['quotes']) > 1.0
    assert [row['value'] for row in risk['quotes']] == [row['value'] for row in alone['quotes']]
    for row in risk['per_deal']:
        assert abs(row['value']) > 1.0
        assert row['value'] == pytest.approx(values[row['reference']], rel=1e-9)


#: A netting set's CSA tables, at zero thresholds - the shape the engine's own CVA fixtures use.
CSA = {'.CreditSupportList': [[0.0, 0.0]]}

#: The vanilla the sets hold: a one-year equity call, priced on the GBM the book declares - which
#: is what gives a credit Monte Carlo an exposure PROFILE rather than a constant.
VANILLA = {'Object': 'EquityOptionDeal', 'Currency': 'USD', 'Payoff_Currency': 'USD',
           'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'USD', 'Equity_Volatility': 'EQ',
           'Buy_Sell': 'Buy', 'Option_Type': 'Call', 'Option_Style': 'European', 'Units': 1000.0,
           'Strike_Price': EQ_SPOT, 'Expiry_Date': BASE + pd.DateOffset(years=1)}


def netting_set(reference, counterparty, deals, funding_rate='USD'):
    """One uncollateralised `NettingCollateralSet` over its deals.
    `Credit_Support_Amounts.Counterparty` IS the `SurvivalProb` factor the CVA discounts by, which
    is why the recalc reads it from there and nowhere else. `funding_rate` is the set's own
    `Funding_Rate`, its collateral adjustment's term: no FVA funds at it."""
    return {'Instrument': {'.Deal': {
        'Object': 'NettingCollateralSet', 'Reference': reference, 'Netted': 'True',
        'Collateralized': 'False', 'Agreement_Currency': 'USD', 'Balance_Currency': 'USD',
        'Funding_Rate': funding_rate, 'Liquidation_Period': 0.0, 'Settlement_Period': 0.0,
        'Credit_Support_Amounts': {
            'Counterparty': counterparty, 'Received_Threshold': CSA, 'Posted_Threshold': CSA,
            'Independent_Amount': CSA, 'Minimum_Received': CSA, 'Minimum_Posted': CSA}}},
        'Children': [{'Instrument': {'.Deal': deal}} for deal in deals]}


#: A funding curve ABOVE the book's USD curve, so a book funding at it carries a real spread over
#: risk-free. Without one, FCA and FBA are zero by construction and the FVA column cannot be told
#: from an unimplemented one.
FUNDING_RATE = 0.05

#: What a book's calculation states to fund both legs of its FVA at that curve, over the dollar
#: curve, the base currency's own.
FUNDED = {'Risk_Free_Curve': 'USD', 'Funding_Cost_Interest_Curve': 'FUND',
          'Funding_Benefit_Interest_Curve': 'FUND'}


def xva_book(tmp_path, sets, counterparties=('CPTY_A', 'CPTY_B'), funding=FUNDED, monkeypatch=None, prints=None):
    """A live book of netting sets: a survival curve per counterparty, a GBM for the equity, a
    funding curve above risk-free and a calculation stating `funding`, the curves its FVA funds
    at - no block where that is empty - and the `Fixings` `prints` files. The hazard rises with
    each counterparty, so the two sets' numbers are separable rather than coincidentally equal."""
    factors = dict(FACTORS, **EQUITY, **(prints or {}))
    factors['InterestRate.FUND'] = {
        'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
        'Curve': utils.Curve([], [[0.0, FUNDING_RATE], [5.0, FUNDING_RATE]])}
    for index, counterparty in enumerate(counterparties):
        factors['SurvivalProb.' + counterparty] = {
            'Recovery_Rate': 0.4,
            'Curve': utils.Curve([], [[0.0, 0.0], [10.0, 0.2 + 0.3 * index]])}
    document = job(deals=(), factors=factors, sections={
        'Price Models': {'GBMAssetPriceModel.EQ': {'Vol': VOL, 'Drift': 0.0}},
        'Model Configuration': {'.ModelParams': {
            'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'}, 'modelfilters': {}}}},
        **({'Funding_Valuation_Adjustment': funding} if funding else {}))
    document['Calc']['Deals']['Deals']['Children'] = sets
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, document, monkeypatch, indent=2)
    return path


@pytest.fixture
def desk_xva(tmp_path, monkeypatch):
    """Two counterparties, one vanilla each - the smallest book with a mosaic to keep, with
    `DV_HOME` at the gate's tmp so the projection is readable.

    Both sets fund at `FUND`, the curve the book's calculation states: a real adjustment on each
    row of one projection."""
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    yield xva_book(tmp_path, [
        netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
        netting_set('NS_B', 'CPTY_B', [dict(VANILLA, Reference='OPT_B')])],
        monkeypatch=monkeypatch)
    service.BOOK = None


def recalc(netting_sets=None):
    """Ask for a recalc and wait for the one worker to drain every set it queued."""
    answer = CLIENT.post('/book/xva', content=json.dumps({'netting_sets': netting_sets}),
                         headers=JSON).json()
    service.EXECUTOR.queue.join()
    return answer


def stood(answer):
    """`answer` as a recalc of the same sets over unmoved inputs answers once they have run."""
    return {'queued': [dict(entry, run=service.RECALC_SAID['done']) for entry in answer['queued']]}


def xva_rows():
    return {entry['reference']: entry for entry in CLIENT.get('/book/xva').json()['sets']}


def test_a_service_stamp_names_the_offset_it_was_taken_at(desk_xva):
    """A read's `as_of` is the service's clock with its offset, the instant it was read. Killing
    mutation: the stamp naive - a reader on another clock places it hours out."""
    import datetime

    stamp = datetime.datetime.fromisoformat(CLIENT.get('/book/xva').json()['as_of'])
    assert stamp.utcoffset() is not None, stamp
    assert abs(datetime.datetime.now(datetime.timezone.utc) - stamp) < datetime.timedelta(minutes=1)


#: An equity autocall whose first coupon, half a year behind the book's date, printed exactly on its
#: trigger: the note called then, its own history ending it with its last coupon still to come. And
#: the equity's prints.
CALLED = {'Object': 'QEDI_CustomAutoCallSwap', 'Reference': 'AC_CALLED', 'Currency': 'USD',
          'Payoff_Currency': 'USD', 'Equity': 'EQ', 'Dividends': 'EQ', 'Discount_Rate': 'USD',
          'Equity_Volatility': 'EQ', 'Buy_Sell': 'Buy', 'Strike_Price': EQ_SPOT, 'Units': 10.0,
          'Barrier': 0.7, 'Expiry_Date': BASE + pd.DateOffset(days=2),
          'Price_Fixing': [BASE - pd.DateOffset(days=183), BASE - pd.DateOffset(days=1)],
          'Autocall_Coupons': [[BASE - pd.DateOffset(days=180), 0.04],
                               [BASE + pd.DateOffset(days=2), 0.04]],
          'Autocall_Thresholds': [[BASE - pd.DateOffset(days=180), 1.0],
                                  [BASE + pd.DateOffset(days=2), 1.0]],
          'Barrier_Dates': [BASE - pd.DateOffset(days=183), BASE - pd.DateOffset(days=1)]}
CALLED_PRINTS = printed('EquityPrice.EQ', (BASE - pd.DateOffset(days=183), EQ_SPOT),
                        (BASE - pd.DateOffset(days=1), 60.0))


def test_a_deal_its_history_ended_is_expired_and_fails_no_run(tmp_path, monkeypatch):
    """The called note beside the cash flow is done, no `Deals Skipped`, its root the cash flow's
    alone to the bit; beside a vanilla in a netting set its xVA row lands done. Killing mutation:
    the expired note counted under `Deals Skipped` - both fail."""
    factors = dict(FACTORS, **EQUITY, **CALLED_PRINTS)
    held, result = run(job(deals=(CASHFLOW, CALLED), factors=factors))
    assert result['status'] == 'done' and 'Deals Skipped' not in result['stats'], result
    assert mtm(held)['root'] == mtm(run(job(factors=factors))[0])['root'] != 0.0
    assert 'AC_CALLED' not in mtm(held)

    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A'), CALLED])],
             prints=CALLED_PRINTS)
    try:
        recalc(['NS_A'])
        row = xva_rows()['NS_A']
    finally:
        service.BOOK = None
    assert row['status'] == 'done' and row['cva'] > 0.0, row


def test_a_named_calculation_is_the_desks_own_and_prices_what_it_is_pointed_at(desk_xva):
    """The desk's own NAMED CALCULATIONS: saved in `DV_HOME`, judged against their own type's
    declarations, and run over the live book - whole, or one subtree.

    IDENTITY, NOT A SECOND PATH: a named credit Monte Carlo stating what the XVA recalc states for
    `NS_A`, pointed at `NS_A`, prices the recalc's own numbers - both columns to the bit, the
    recalc's id being stamped off the set's document and files where this one is the replay tuple -
    and a named base valuation with Greeks is the what-if verb's run with the same overrides. The
    run answers the job it prices, which executed whole is that run. A judged block is a normal
    answer naming what to fix, one level into a container included, with the file untouched; a
    name nobody saved refuses naming the ones there are; and the book never moves.

    KILLING MUTATIONS: the saved block merged anywhere but over the book's own calculation, or the
    subtree left whole, which moves the numbers off the recalc's; the book answered as the job,
    another run's id; a container's keys unjudged, which saves `Calculate: 'Maybe'` and dies
    inside the Monte Carlo instead.
    """
    book = desk_xva.read_bytes()
    cva_a = {'Object': 'CreditMonteCarlo',
             'Credit_Valuation_Adjustment': dict(
                 service.XVA_CVA_BLOCK, Calculate='Yes', Counterparty='CPTY_A'),
             'Funding_Valuation_Adjustment': dict(
                 service.XVA_FVA_BLOCK, Calculate='Yes', Counterparty='CPTY_A', **FUNDED)}
    greeks = {'Object': 'BaseValuation', 'Greeks': 'First'}

    def save(name, calculation):
        return CLIENT.post('/calculations', content=json.dumps(
            {'name': name, 'calculation': calculation}), headers=JSON).json()

    def run_named(name, **scope):
        return CLIENT.post('/calculations/run', content=json.dumps(dict(scope, name=name)),
                           headers=JSON)

    assert CLIENT.get('/calculations').json() == {'calculations': {}}
    assert save('CVA on A', cva_a)['written'] and save('Greeks', greeks)['written']
    assert CLIENT.get('/calculations').json() == {
        'calculations': {'CVA on A': cva_a, 'Greeks': greeks}}

    recalc(['NS_A'])
    row = xva_rows()['NS_A']
    assert row['cva'] > 0.0, 'a CVA of nothing makes the identity vacuous'
    named = run_named('CVA on A', deal_path='0').json()
    assert derivus.content_hash(service.replay(in_process(named['document']))) == named[
        'result_id'], 'the document answered is not the job the run prices'
    service.EXECUTOR.queue.join()
    assert service.XvaJob.adjustments(service.EXECUTOR.result(named['result_id'])['tables']) == {
        'cva': row['cva'], 'fva': row['fva']}

    priced = CLIENT.post('/book/price', content=dump(
        {'calculation_overrides': greeks}), headers=JSON).json()
    whole = run_named('Greeks').json()
    assert whole['result_id'] == priced['result_id']
    assert CLIENT.post('/execute', content=dump(whole['document']), headers=JSON).json()[
        'result_id'] == whole['result_id']
    service.EXECUTOR.queue.join()
    assert CLIENT.get('/results/{}'.format(priced['result_id'])).json()['status'] == 'done'

    # Exporting a named calculation returns a standalone JSON job attachment matching `/calculations/run`.
    exported_a = CLIENT.get('/calculations/CVA%20on%20A/job', params={'deal_path': '0'})
    assert exported_a.status_code == 200
    assert 'CVA on A.json' in exported_a.headers['content-disposition']
    assert exported_a.json()['Calc']['MergeMarketData'].get('MarketDataFile', '') == ''
    assert derivus.content_hash(service.replay(in_process(exported_a.json()))) == named['result_id']
    exported_whole = CLIENT.get('/calculations/Greeks/job')
    assert exported_whole.status_code == 200
    assert CLIENT.post('/execute', content=exported_whole.content, headers=JSON).json()[
        'result_id'] == whole['result_id']
    assert CLIENT.get('/calculations/nope/job').status_code == 422

    before = (desk_xva.parent / 'calculations.json').read_bytes()
    unknown = save('bad', {'Object': 'CreditMonteCarlo', 'Nope': 1})
    inner = save('bad', {'Object': 'CreditMonteCarlo',
                         'Credit_Valuation_Adjustment': {'Calculate': 'Maybe'}})
    nothing = save('bad', {'Object': 'Nothing'})
    assert unknown['written'] is False and 'CreditMonteCarlo declares no Nope' in unknown[
        'refused'][0]
    assert inner['refused'] == ["Calculate is 'Maybe', not one of Yes, No"], inner
    assert nothing['written'] is False and "'Nothing' is no calculation" in nothing['refused'][0]
    assert (desk_xva.parent / 'calculations.json').read_bytes() == before

    missing = run_named('nope')
    assert missing.status_code == 422 and 'CVA on A, Greeks' in missing.json()['detail']
    assert save('Greeks', None)['calculations'] == {'CVA on A': cva_a}
    assert desk_xva.read_bytes() == book, 'a named calculation moved the book'


def test_the_xva_projection_is_a_mosaic_a_partial_recalc_moves_one_row_of(desk_xva, tmp_path):
    """The XVA lifecycle: never run, recalced, filed, then partially recalced.

    A CMC is minutes of device time, so this view is a CACHED PROJECTION and every claim is about
    the FILE. A full recalc queues one job per set, each writing a real `cva` and the replay tuple
    that names the run it came from, and `xva.json` on disk carries the same rows.

    Then the mosaic: a deal booked into ONE set with only THAT set recalced moves its row - new
    plan, new id, later stamp, bigger number - and leaves the other byte for byte, `as_of`
    included. Staleness is data, and a partial recalc is a partial WRITE.

    Each set says in words whether it runs now or stands on an earlier run of the same inputs.

    Killing mutations: every submission queued anew, which runs one job twice under one name; a set
    standing on its earlier run said to run now.
    """
    assert {reference: entry['status'] for reference, entry in xva_rows().items()} == {
        'NS_A': 'never run', 'NS_B': 'never run'}

    # a run is filed under what it priced, so one this process ran before on the same inputs stands
    known = {result_id: result['status'] for result_id, result in service.EXECUTOR.results.items()}
    queued = recalc()['queued']
    assert [entry['reference'] for entry in queued] == ['NS_A', 'NS_B']
    assert [entry['run'] for entry in queued] == [
        service.RECALC_SAID[known.get(entry['result_id'], 'queued')] for entry in queued]
    before = xva_rows()
    for entry in queued:
        row = before[entry['reference']]
        assert row['status'] == 'done', row['error']
        assert row['cva'] > 0.0, 'a CVA of nothing makes every comparison below vacuous'
        assert row['result_id'] == entry['result_id']
        assert row['plan_hash'] and row['values_hash'] and row['quasi_seed'] == 1
    assert before['NS_A']['counterparty'] == 'CPTY_A'
    assert before['NS_A']['collateralized'] is False
    assert before['NS_B']['cva'] > before['NS_A']['cva'], 'the worse credit must cost more'

    # the projection IS the file, not anything held in memory
    filed = json.loads((tmp_path / 'xva.json').read_text())['sets']
    assert {reference: filed[reference]['cva'] for reference in filed} == {
        reference: before[reference]['cva'] for reference in filed}
    assert filed['NS_A']['as_of'] == before['NS_A']['as_of']

    # an identical recalc over an unmoved book computes nothing and must AGE nothing: `as_of` is
    # when the number was computed
    repeat = recalc(None)['queued']
    assert {entry['result_id'] for entry in repeat} == {
        row['result_id'] for row in before.values()}
    assert {entry['run'] for entry in repeat} == {service.RECALC_SAID['done']}, repeat
    unmoved = xva_rows()
    assert unmoved == before, 'a no-op recalc re-aged the projection'

    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': dict(VANILLA, Reference='OPT_A2', Units=5000.0),
         'parent_reference': 'NS_A', 'quantity': 1.0,
         'execution_reference': 'EXEC-OPT_A2'}), headers=JSON).json()
    assert booked['written'] is True, booked

    partial = recalc(['NS_A'])['queued']
    assert [entry['reference'] for entry in partial] == ['NS_A']
    after = xva_rows()
    assert after['NS_A']['plan_hash'] != before['NS_A']['plan_hash']
    assert after['NS_A']['result_id'] == partial[0]['result_id']
    assert after['NS_A']['cva'] > before['NS_A']['cva'], 'a bigger position must cost more'
    assert after['NS_A']['as_of'] > before['NS_A']['as_of']
    assert dict(after['NS_B'], overdue=None) == dict(before['NS_B'], overdue=None), \
        'a partial recalc touched a row it was not asked for'


#: What a row says where its run priced the book on another day, and on the same day before it
#: moved: the words a desk reads beside the numbers.
RUN_ON_ANOTHER_DAY = ('run on the book of 2024-06-28, which now stands on 2024-07-01: these '
                      "numbers are not the book's as it stands, and a recalc prices the set on it")
RUN_ON_A_MOVED_BOOK = ('the book has been written since this run - its market, its calculation, '
                       'the trades under the set or its collateral, even by a write that left '
                       'every value as it was, such as a quote ticked back under a new time - so '
                       "these numbers may not be the book's as it stands, and a recalc prices the "
                       'set on it')


def test_a_row_run_on_another_market_or_day_than_the_book_stands_on_says_so(desk_xva):
    """A row is the number of the book its run priced, and says so where that is not the book as
    it stands. Read as its recalc lands, no row says anything: the plan each set would run now is
    the plan its row names. A spot moved, each row says the book has moved since its run; the
    book's day moved on, each says the day it was run on and the day the book stands on. Its
    numbers stand as they were through both - a read runs nothing.

    Killing mutation: the run's day compared with the book's alone, which reads a spot moved on
    the run's own day as a book that has not moved.
    """
    recalc()
    ran = xva_rows()
    assert {reference: row['moved'] for reference, row in ran.items()} == {
        'NS_A': None, 'NS_B': None}, ran

    patched = CLIENT.post('/book/market', json={'patch': {'EquityPrice.EQ': {'Spot': 101.0}}})
    assert patched.json()['written'] is True, patched.text
    assert {reference: row['moved'] for reference, row in xva_rows().items()} == {
        'NS_A': RUN_ON_A_MOVED_BOOK, 'NS_B': RUN_ON_A_MOVED_BOOK}

    rolled = CLIENT.post('/book/date', json={'base_date': '2024-07-01'})
    assert rolled.json()['written'] is True, rolled.text
    now = xva_rows()
    assert {reference: row['moved'] for reference, row in now.items()} == {
        'NS_A': RUN_ON_ANOTHER_DAY, 'NS_B': RUN_ON_ANOTHER_DAY}
    kept = ('status', 'cva', 'fva', 'as_of', 'result_id', 'plan_hash', 'peaks')
    assert [{key: now[reference][key] for key in kept} for reference in ('NS_A', 'NS_B')] == [
        {key: ran[reference][key] for key in kept} for reference in ('NS_A', 'NS_B')]


def test_every_read_repeating_a_run_says_what_its_row_says_of_it(desk_xva):
    """Wherever a run's numbers are answered, what the XVA view's row says of the run travels with
    them: the desk status's `xva` rows and a set's exposure profile read nothing on the book it
    priced, and once the book's day rolls each says the day it ran on, its numbers as they were.

    Killing mutation: the status's `xva` rows trimmed to their numbers alone, which repeats
    yesterday's credit charge under no word.
    """
    recalc()
    ran = {row['reference']: row for row in CLIENT.get('/book/status').json()['xva']}
    assert [(ran[reference]['moved'], CLIENT.get(f'/book/xva/{reference}/profile').json()['moved'])
            for reference in ('NS_A', 'NS_B')] == [(None, None), (None, None)], ran

    rolled = CLIENT.post('/book/date', json={'base_date': '2024-07-01'})
    assert rolled.json()['written'] is True, rolled.text
    now = {row['reference']: row for row in CLIENT.get('/book/status').json()['xva']}
    assert [(now[reference]['moved'], CLIENT.get(f'/book/xva/{reference}/profile').json()['moved'])
            for reference in ('NS_A', 'NS_B')] == [(RUN_ON_ANOTHER_DAY, RUN_ON_ANOTHER_DAY)] * 2
    assert [{**now[reference], 'moved': None} for reference in ('NS_A', 'NS_B')] == [
        ran[reference] for reference in ('NS_A', 'NS_B')]


def test_a_set_reads_collateralised_exactly_as_a_run_prices_it(tmp_path):
    """A set's `Collateralized` is declared text and a run collateralises it on `'True'` alone, so
    the XVA list reads a set authored `'True'` collateralised and those authored `'true'`, blank or
    a JSON `true` - which the run prices uncollateralised - not, the row saying what the run prices;
    and the job's description, which refuses the blank set by name, names the one set its run
    collateralises among the other three.

    Killing mutations: the text read case-insensitively, which calls the `'true'` set
    collateralised; the description naming every netting set, which names all three.
    """
    cf = json.loads(dump(CASHFLOW))
    document = json.loads(dump(job(deals=())))
    document['Calc']['Deals']['Deals']['Children'] = [
        dict(node, Instrument={'.Deal': dict(node['Instrument']['.Deal'], Collateralized=said)})
        for said, node in (('True', netting_set('UPPER', 'CP', [dict(cf, Reference='CF_U')])),
                           ('true', netting_set('LOWER', 'CP', [dict(cf, Reference='CF_L')])),
                           ('', netting_set('BLANK', 'CP', [dict(cf, Reference='CF_B')])),
                           (True, netting_set('JSON', 'CP', [dict(cf, Reference='CF_J')])))]
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        sets = {row['reference']: row['collateralized']
                for row in CLIENT.get('/book/xva').json()['sets']}
    finally:
        service.BOOK = None
    assert sets == {'UPPER': True, 'LOWER': False, 'BLANK': False, 'JSON': False}
    refused = CLIENT.post('/describe', content=dump(document), headers=JSON)
    assert (refused.status_code, refused.json()['detail']) == (
        422, 'BLANK: Collateralized is required'), refused.text
    del document['Calc']['Deals']['Deals']['Children'][2]
    described = CLIENT.post('/describe', content=dump(document), headers=JSON).json()
    assert described['collateralized_sets'] == ['UPPER'], described


def test_a_book_leaving_a_required_field_unstated_is_refused_by_name_by_each_of_its_runs(
        tmp_path, monkeypatch):
    """EVERY RUN JUDGES THE BOOK. A live book whose netting set leaves `Collateralized` unstated
    prices nothing: the what-if's valuation, the consolidated risk and the set's XVA run each refuse
    naming the set and the field, as a verb reading a posted job does.

    Killing mutation: `Calculation.parameters` judging the block alone (`cls.judged(params)`),
    which fails all three on the bare `KeyError: 'Collateralized'`.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    node = netting_set('NS_X', 'CPTY_A', [dict(VANILLA, Reference='OPT_X')])
    del node['Instrument']['.Deal']['Collateralized']
    xva_book(tmp_path, [node])
    said = 'NS_X: Collateralized is required'
    try:
        priced = CLIENT.post('/book/price', content=dump({}), headers=JSON).json()
        service.EXECUTOR.queue.join()
        result = CLIENT.get('/results/{}'.format(priced['result_id'])).json()
        risk = CLIENT.get('/book/risk')
        recalc()
        row = xva_rows()['NS_X']
    finally:
        service.BOOK = None
    assert result['error'] == 'BaseValuation: ' + said, result
    assert (risk.status_code, risk.json()['detail']) == (
        422, 'the book will not price a consolidated risk run: BaseValuation: ' + said), risk.text
    assert row['error'] == 'CreditMonteCarlo: ' + said, row


def test_an_xva_row_says_the_currency_its_own_run_reported_in(desk_xva, tmp_path):
    """A row states the currency ITS OWN run reported in. NS_A run on the USD book reads USD and
    NS_B, never run, none. The book opened again in ZAR and NS_B run there reads ZAR beside NS_A's
    USD - a row is never relabelled by the book that is open - and a row stating none is not read,
    standing failed and saying so.

    Killing mutations: the currency read off the open book rather than the row, which labels NS_A's
    USD number ZAR; a row lacking a column read for the rest, its numbers beside no currency.
    """
    recalc(['NS_A'])
    rows = xva_rows()
    assert (rows['NS_A']['currency'], rows['NS_B']['currency']) == ('USD', None), rows

    zar = json.loads(desk_xva.read_text())
    zar['Calc']['Calculation']['Currency'] = 'ZAR'
    desk_xva.write_text(json.dumps(zar, indent=2), newline='\n')
    recalc(['NS_B'])
    rows = xva_rows()
    assert (rows['NS_A']['currency'], rows['NS_B']['currency']) == ('USD', 'ZAR'), rows

    projection = json.loads((tmp_path / 'xva.json').read_text())
    del projection['sets']['NS_A']['currency']
    (tmp_path / 'xva.json').write_text(json.dumps(projection, indent=2), newline='\n')
    assert {key: xva_rows()['NS_A'][key] for key in ('status', 'error', 'cva', 'currency')} == {
        'status': 'failed', 'error': service.FOREIGN_ROW, 'cva': None, 'currency': None}


def test_a_set_s_xva_job_shares_the_book_s_market_and_writes_none_of_the_book(desk_xva):
    """A set's XVA job is composed over the document it is handed and copies only what it writes,
    the root of the deal tree and the calculation: its market IS the document's, it hashes as the
    job composed over a copy of the document does, the row its recalc files names that hash as its
    plan, and composing it leaves the document as it was read.

    Killing mutation: the calculation updated where it stands rather than copied, which leaves the
    book's own calculation a `CreditMonteCarlo` and moves the document's hash; or the document
    copied whole again, where the market is no longer the document's own.
    """
    import copy

    document = service.BOOK.read()[0]
    before = derivus.content_hash(document)
    rows = (recalc(), xva_rows())[1]
    for _, node in service.netting_sets(document):
        counterparty = service.set_terms(node['Instrument']['.Deal'])[0]
        job = service.xva_document(document, node, counterparty)
        assert job['Calc']['MergeMarketData'] is document['Calc']['MergeMarketData']
        assert derivus.content_hash(job) == derivus.content_hash(service.xva_document(
            copy.deepcopy(document), copy.deepcopy(node), counterparty)) == rows[
                node['Instrument']['.Deal']['Reference']]['plan_hash']
        assert derivus.content_hash(document) == before, 'composing a set\'s job wrote the book'


def test_a_recalc_of_sets_already_run_writes_no_row_and_writes_up_one_the_file_lost(
        desk_xva, tmp_path):
    """A recalc asked again over an unmoved book hands back the ids of the first and writes
    nothing: the projection file stands byte for byte, each row keeping the `as_of` its run landed
    at. A row the file has lost is written up from the result the store holds, the same id and the
    same CVA with no second run, and the row beside it is left as it stood.

    Killing mutations: every set already run written again, where the file's bytes move with the
    `as_of`; the file's first read trusted for a row it did not find, where the lost row stays lost.
    """
    path = tmp_path / service.XVA_FILE
    first = recalc()
    before, rows = path.read_bytes(), xva_rows()
    assert recalc() == stood(first) and path.read_bytes() == before

    kept = json.loads(before)
    del kept['sets']['NS_B']
    path.write_text(json.dumps(kept, indent=2))
    assert recalc() == stood(first)
    again = xva_rows()
    assert again['NS_A'] == rows['NS_A']
    assert {key: again['NS_B'][key] for key in ('status', 'result_id', 'cva', 'fva')} == {
        key: rows['NS_B'][key] for key in ('status', 'result_id', 'cva', 'fva')}


def test_a_booking_into_one_set_leaves_another_set_s_xva_run_where_it_was(recorded, tmp_path):
    """On a recording desk a booking into NS_A advances the record's head and moves NS_A's plan,
    leaving NS_B's xVA row the same row to the byte, `as_of` included - its recalc answered by the
    run already filed. A row read as its recalc lands says nothing moved, and between the second
    fill and its recalc NS_A's row says the book has moved since its run while NS_B's says nothing.

    Killing mutation: the record's head left in the xVA job, which hashes NS_B to a new plan and
    runs it again.
    """
    xva_book(tmp_path, [])

    def booked(reference, units, agreement='NS_A'):
        answer = CLIENT.post('/book/deals', content=dump(
            {'action': 'add', 'deal': dict(VANILLA, Reference=reference, Units=units),
             'parent_reference': agreement, 'quantity': 1.0,
             'execution_reference': 'EXEC-' + reference}), headers=JSON).json()
        assert answer['written'] is True, answer
        return record_head(recorded)

    try:
        for entity, agreement, reference in (('CPTY_A', 'NS_A', 'OPT_A'),
                                             ('CPTY_B', 'NS_B', 'OPT_B')):
            declared(entity, agreement, json.loads(dump(
                netting_set(agreement, entity, [])))['Instrument']['.Deal'])
            booked(reference, VANILLA['Units'], agreement)
        head = record_head(recorded)
        assert booked('OPT_A2', 5000.0) == head + 1
        recalc()
        before = xva_rows()
        assert booked('OPT_A3', 2000.0) == head + 2
        between = xva_rows()
        recalc()
        after = xva_rows()
    finally:
        service.BOOK = None
    assert {(row['status'], row['moved']) for row in before.values()} == {('done', None)}, before
    assert (between['NS_A']['moved'], between['NS_B']['moved']) == (RUN_ON_A_MOVED_BOOK, None)
    # what the client owes is read beside the row once the book's diary compiles, not filed on it
    assert dict(after['NS_B'], overdue=None) == dict(before['NS_B'], overdue=None), \
        'a booking into NS_A ran NS_B again'
    assert after['NS_A']['plan_hash'] != before['NS_A']['plan_hash']


def test_an_unknown_set_refuses_by_name_and_a_missing_survival_curve_lands_in_the_row(
        tmp_path, monkeypatch):
    """Two refusals, neither losing the projection.

    An unknown reference is a 422 NAMING what was asked for and what the book holds, and it queues
    nothing at all - not even the set spelled correctly, since a desk asking for two and getting
    one would have to diff the answer to find out.

    A counterparty with no `SurvivalProb` block is the other kind: the ENGINE has the objection, so
    the row lands `failed` carrying its wording, and under `missing` the factor it wanted and who
    supplies it - the seed none, the CVA desk from its spread - as `/results` names the factor. One
    set failing is one row, not a lost projection, and a desk vocabulary that does not read while
    the run fails does not keep its row from landing: the row files the factor, the read says who.

    Killing mutations: `missing_factor` answering None, which leaves the row and the result naming
    no factor and a desk parsing the sentence for it; who supplies the factor read in the failure
    path, which the broken vocabulary takes down with the row.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
                        netting_set('NS_GHOST', 'GHOST', [dict(VANILLA, Reference='OPT_G')])])
    try:
        assert recalc(['NS_A'])['queued'][0]['reference'] == 'NS_A'
        xva_rows()
        service.EXECUTOR.queue.join()
        standing = xva_rows()['NS_A']
        assert standing['status'] == 'done' and standing['cva'] > 0.0

        refused = CLIENT.post('/book/xva', content=json.dumps(
            {'netting_sets': ['NS_A', 'NOT_A_SET']}), headers=JSON)
        assert refused.status_code == 422
        assert 'NOT_A_SET' in refused.json()['detail']
        assert 'NS_GHOST' in refused.json()['detail'], 'the refusal names the sets the book holds'
        assert xva_rows()['NS_A'] == standing, 'a refused recalc queued a set anyway'

        (tmp_path / 'seed.json').write_text('not a vocabulary')
        recalc(['NS_GHOST'])
        (tmp_path / 'seed.json').unlink()
        rows = xva_rows()
        assert rows['NS_GHOST']['status'] == 'failed'
        assert rows['NS_GHOST']['cva'] is None
        assert rows['NS_GHOST']['fva'] is None, 'a failed run filed a funding number anyway'
        assert 'GHOST' in rows['NS_GHOST']['error']
        assert rows['NS_GHOST']['missing'] == {
            'factor': 'SurvivalProb.GHOST', 'status': 'missing', 'supply': None,
            'note': 'this desk seeds no SurvivalProb - the CVA desk writes it from its spread, or '
                    'its SurvivalProbPrices block of CDS quotes bootstraps it'}
        assert CLIENT.get('/results/{}'.format(rows['NS_GHOST']['result_id'])).json()[
            'missing'] == 'SurvivalProb.GHOST'
        assert rows['NS_A'] == standing, "a failed set took another set's row with it"
    finally:
        service.BOOK = None


def test_who_supplies_a_failed_run_s_factor_is_read_once_per_market_and_vocabulary(
        tmp_path, monkeypatch):
    """WHO SUPPLIES THE FACTOR A FAILED RUN WANTED IS KEPT UNDER WHAT IT IS READ FROM: the book's
    market, the desk's seed and its security map by their stamps, and the factor. NS_G's option
    discounts on a GATE curve the market lacks, so its run fails wanting `InterestRate.GATE`, which
    the seed declares no rates entry for. A GATE entry written to the seed moves its stamp, and the
    next read says that entry sets it up. The seed then overwritten unreadable at its own size and
    time, and the book moved under the read, the read answers as before: nothing reads a seed
    whose stamp stands.

    Killing mutations: the join worked out on every poll miss, which reads the broken seed and
    fails the read; the seed's stamp left out of the read's keys, which answers the entry's
    absence after it is written.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    book = xva_book(tmp_path, [netting_set('NS_G', 'CPTY_A', [dict(
        VANILLA, Reference='OPT_G', Discount_Rate='GATE')])])
    # each file a read is keyed on stamped past a tick, on no whole second, so the read is kept
    stamp = time.time_ns() - 10 ** 10 + 1
    seed, projection = tmp_path / 'seed.json', tmp_path / 'xva.json'
    try:
        recalc()
        os.utime(projection, ns=(stamp, stamp))
        assert xva_rows()['NS_G']['missing'] == {
            'factor': 'InterestRate.GATE', 'status': 'missing', 'supply': None,
            'note': "the seed declares no rates entry for GATE - a seat holding mark names one "
                    "among the desk's securities and verifies it"}

        assert CLIENT.post('/book/securities', json={'block': 'rates', 'key': 'GATE',
                                                     'entry': GATE_CURVE}).json()['written']
        os.utime(seed, ns=(stamp, stamp))
        supplied = xva_rows()['NS_G']['missing']
        assert (supplied['supply']['key'], supplied['note']) == (
            'GATE', "a seat holding mark sets it up off the desk's rates entry GATE")

        seed.write_bytes(b'x' * seed.stat().st_size)
        os.utime(seed, ns=(stamp, stamp))
        book.write_text(book.read_text() + '\n', newline='\n')
        assert xva_rows()['NS_G']['missing'] == supplied
    finally:
        service.BOOK = None


def test_a_deal_its_compile_skips_names_itself_and_the_factor_it_wanted_in_its_set_s_row(
        tmp_path, monkeypatch):
    """A DEAL THE COMPILE SKIPS IS AMONG WHAT THE RUN COULD NOT VALUE, by name and cause. A set
    whose only option names a vol surface the market lacks lands failed, its error naming the
    option and `Cannot find` the surface, and `missing` the surface; a set holding that option
    beside one the market prices lands failed for the skip, naming both the same way. A set whose
    only cashflow discounts on a curve the market lacks reaches no factor the book models, and is
    refused for the skip all the same, before the run asks for a model: `missing` the curve.

    Killing mutations: the surface's lookup raising a bare `Exception`, which names no factor; the
    compile guard leaving the skipped deal out of what the run could not value, which leaves the
    lone option's refusal naming nothing and both rows no factor; `refuse_unframed` not asking
    `refuse_unvalued` first, which refuses the cashflow's set for having no factor with a model and
    names no factor missing.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    unread = dict(VANILLA, Reference='OPT_V', Equity_Volatility='NOVOL')
    xva_book(tmp_path, [netting_set('NS_V', 'CPTY_A', [unread]),
                        netting_set('NS_P', 'CPTY_B', [dict(VANILLA, Reference='OPT_P'),
                                                       dict(unread, Reference='OPT_PV')]),
                        netting_set('NS_C', 'CPTY_A', [dict(CASHFLOW, Discount_Rate='GATE')])])
    try:
        recalc()
        rows = xva_rows()
    finally:
        service.BOOK = None
    assert 'OPT_V - Cannot find EquityPriceVol.NOVOL' in rows['NS_V']['error'], rows['NS_V']
    assert 'OPT_PV Cannot find EquityPriceVol.NOVOL - Skipped' in rows['NS_P']['error'], rows['NS_P']
    assert rows['NS_C']['error'] == ('Nothing in the book was valued (1 Deals Skipped), so the run '
                                     'has nothing to report: CF1 - Cannot find InterestRate.GATE')
    assert [(rows[reference]['status'], rows[reference]['missing']['factor'])
            for reference in ('NS_V', 'NS_P', 'NS_C')] == [
        ('failed', 'EquityPriceVol.NOVOL')] * 2 + [('failed', 'InterestRate.GATE')]


def test_a_run_that_reports_no_number_lands_failed_saying_which_and_the_view_answers(
        tmp_path, monkeypatch):
    """A RUN THAT PRODUCED NO NUMBER IS A FAILED RUN, as one that skipped a deal is. NS_N holds a
    call at so many units that its value overflows the run's single precision, so its expected
    exposure is infinite from some day on and its PFE no number; NS_R's counterparty states its
    recovery as no number, so its CVA is none over an exposure that is a number. Each row lands
    failed, naming what its run reported as no number and filing none, beside NS_A's done row,
    and the XVA view answers all three; a credit charge into NS_R fails saying the same, and one
    into NS_N fails, the engine refusing its run without the trade, whose mirror's overflow nets
    to no number at all.

    Killing mutations: the exposure read as it stands (`exposure`), which fails NS_N on a
    comparison of a null rather than by name; the adjustments read as they stand
    (`XvaJob.adjustments`), which files NS_R done on a CVA that is no number and takes the view
    down with a 500.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = xva_book(tmp_path, [
        netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
        netting_set('NS_N', 'CPTY_A', [dict(VANILLA, Reference='OPT_N', Units=1e37)]),
        netting_set('NS_R', 'CPTY_B', [dict(VANILLA, Reference='OPT_R')])])
    document = json.loads(path.read_text())
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'SurvivalProb.CPTY_B']['Recovery_Rate'] = float('nan')
    path.write_text(json.dumps(document, indent=2), newline='\n')
    try:
        recalc()
        view = CLIENT.get('/book/xva')
        charged = [increment(deal=SHORT_CALL, parent_reference=reference)[1]
                   for reference in ('NS_N', 'NS_R')]
    finally:
        service.BOOK = None
    assert view.status_code == 200, view.text
    rows = {row['reference']: row for row in view.json()['sets']}
    head, tail = service.NOT_A_NUMBER.split('{}')
    assert rows['NS_A']['status'] == 'done', rows['NS_A']['error']
    assert re.fullmatch(re.escape(head + 'EE exposure on ') + r'\d{4}-\d\d-\d\d' + re.escape(
        tail), rows['NS_N']['error']), rows['NS_N']['error']
    assert [(rows[reference]['status'], rows[reference]['peaks'], rows[reference]['cva'])
            for reference in ('NS_N', 'NS_R')] == [('failed', None, None)] * 2
    assert rows['NS_R']['error'] == charged[1]['error'] == service.NOT_A_NUMBER.format('CVA')
    assert [charge['status'] for charge in charged] == ['error'] * 2


def test_a_set_holds_what_its_terms_state_as_they_state_it(tmp_path, monkeypatch):
    """WHAT A SET'S TERMS SAY IT HOLDS, read on every XVA row with nothing run: where they
    collateralise it, its `Opening_Balance`, nought by convention where unstated, in its
    `Balance_Currency`, crossed into no other; where they do not, nothing. 1,000 rand are 1,000
    rand though the market quotes the rand at 18.5, a set stating no balance holds nought dollars,
    one held in euros, which the market has no spot for, nought euros, and the 1,000 rand an
    uncollateralised set states are nothing it holds.

    Killing mutations: the balance crossed at the market's spots into the reporting currency, which
    reads the rand as 18,500 dollars and the euros as unread; a set its terms do not collateralise
    read as holding its balance.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    sets = [netting_set(reference, 'CPTY_A', [dict(CASHFLOW, Reference='CF_' + reference)])
            for reference in ('NS_ZAR', 'NS_USD', 'NS_EUR', 'NS_NONE')]
    for node, currency in zip(sets, ('ZAR', 'USD', 'EUR', 'ZAR')):
        node['Instrument']['.Deal'].update(Collateralized='True', Balance_Currency=currency)
    for node in (sets[0], sets[3]):
        node['Instrument']['.Deal']['Opening_Balance'] = 1000.0
    sets[3]['Instrument']['.Deal']['Collateralized'] = 'False'
    xva_book(tmp_path, sets)
    try:
        held = {reference: row['held'] for reference, row in xva_rows().items()}
    finally:
        service.BOOK = None
    assert held == {'NS_ZAR': {'currency': 'ZAR', 'balance': 1000.0},
                    'NS_USD': {'currency': 'USD', 'balance': 0.0},
                    'NS_EUR': {'currency': 'EUR', 'balance': 0.0}, 'NS_NONE': None}


def test_a_set_s_exposure_after_collateral_is_its_run_s_expected_exposure_on_its_first_day(
        tmp_path, monkeypatch):
    """THE EXPOSURE AFTER COLLATERAL IS THE ENGINE'S. A set's XVA row carries the expected exposure
    of the first day of its last run's profile, the base date, in the run's currency: where its
    terms collateralise it, its value there net of the balance they state, the received haircut
    taken off. Two sets holding the same option, one holding 1,000 dollars cut by a quarter, read
    750 apart (to two single-precision steps at their size), and a set never run reads null.

    Killing mutations: the figure read off the profile's last row rather than its first; the
    received haircut left out of the closeout's credit (`collateral_credit`), which reads them
    1,000 apart.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    sets = [netting_set(reference, counterparty, [dict(VANILLA, Reference='OPT_' + reference)])
            for reference, counterparty in (('NS_C', 'CPTY_A'), ('NS_U', 'CPTY_B'), ('NS_N', 'CPTY_B'))]
    sets[0]['Instrument']['.Deal'].update(
        Collateralized='True', Balance_Currency='USD', Opening_Balance=1000.0,
        Collateral_Assets={'Cash_Collateral': [{'Currency': 'USD', 'Amount': 1.0,
                                                'Haircut_Received': {'.Percent': 25.0}}]})
    xva_book(tmp_path, sets)
    try:
        recalc(['NS_C', 'NS_U'])
        rows = xva_rows()
        profiles = {reference: CLIENT.get('/book/xva/{}/profile'.format(reference)).json()['profile']
                    for reference in ('NS_C', 'NS_U')}
    finally:
        service.BOOK = None
    for reference, profile in profiles.items():
        assert profile['index'][0] == BASE.strftime('%Y-%m-%d')
        assert rows[reference]['after_collateral'] == profile['data'][0][
            profile['columns'].index('EE')], reference
        assert rows[reference]['currency'] == 'USD'
    assert rows['NS_U']['after_collateral'] - rows['NS_C']['after_collateral'] == pytest.approx(
        750.0, abs=2e-3)
    assert (rows['NS_N']['status'], rows['NS_N']['after_collateral']) == ('never run', None)


def test_each_set_row_names_the_factors_its_terms_name_that_the_market_lacks(tmp_path, monkeypatch):
    """THE SET ROWS SAY WHAT THEIR TERMS LACK, read with nothing run on a desk keeping no record,
    as the paper read says it on one that keeps one: the engine's walk of each set's terms alone,
    nothing under it. A set funding at a curve the market does not carry names it; one funding at
    the dollar names nothing, its counterparty's credit curve being in the market.

    Killing mutation: the rows' `lacks` left off, which leaves a desk keeping no record no gap to
    read.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
                        netting_set('NS_B', 'CPTY_B', [dict(CASHFLOW, Reference='CF_B')],
                                    funding_rate='NOPE')])
    try:
        assert {reference: row['lacks'] for reference, row in xva_rows().items()} == {
            'NS_A': [], 'NS_B': ['InterestRate.NOPE']}
    finally:
        service.BOOK = None


def test_a_calculation_its_declarations_refuse_leaves_the_gaps_unread_and_says_why(
        tmp_path, monkeypatch):
    """THE WALK CANNOT BE ASKED OF A REFUSED CALCULATION, AND NOTHING ELSE GOES DOWN WITH IT. The
    XVA read answers each set's holding and no gaps, the calculation's refusal stated once by name
    beside the rows, and the status read, which joins no terms, answers as ever.

    Killing mutation: the refusal raised, which takes the XVA read down.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    held = netting_set('NS_A', 'CPTY_A', [dict(CASHFLOW, Reference='CF_A')])
    held['Instrument']['.Deal'].update(Collateralized='True', Balance_Currency='USD')
    book = xva_book(tmp_path, [held])
    document = json.loads(book.read_text())
    document['Calc']['Calculation']['Greeks'] = 'Maybe'
    book.write_text(json.dumps(document), newline='\n')
    try:
        xva, status = CLIENT.get('/book/xva'), CLIENT.get('/book/status')
    finally:
        service.BOOK = None
    assert (xva.status_code, status.status_code) == (200, 200), (xva.text, status.text)
    assert xva.json()['lacks_refused'] == ["Greeks is 'Maybe', not one of All, First, No"]
    [row] = xva.json()['sets']
    assert (row['lacks'], row['held']) == (None, {'currency': 'USD', 'balance': 0.0})


def test_a_damaged_desk_file_is_refused_by_its_role_and_never_read_as_none(desk_xva, tmp_path):
    """A DAMAGED DESK FILE IS NOT AN ABSENT ONE. An `xva.json` that does not parse, or parses
    holding no `sets`, is refused 422 naming the XVA projection - by the view and by a recalc,
    which queues nothing - never read as no XVA and never a 500; a `calculations.json` and a
    `paths.json` holding none of what their readers read are refused the same way, by the
    calculations read and the paths read. No refusal names the file or where it sits, and every
    file's bytes stand.

    Killing mutations: the desk file handed back holding none of the keys its reader holds, which
    the view reads as no XVA and the recalc, the calculations read and the paths read each answer
    with a 500; the parse's own error left unanswered.
    """
    queued = dict(service.EXECUTOR.results)
    for text in ('{"sets": ', '{"rows": {}}', '[]'):
        (tmp_path / 'xva.json').write_text(text, newline='\n')
        for answer in (CLIENT.get('/book/xva'),
                       CLIENT.post('/book/xva', content=dump({}), headers=JSON)):
            said = answer.json()['detail']
            assert answer.status_code == 422 and "the desk's XVA projection" in said, answer.text
            assert 'xva.json' not in said and str(tmp_path) not in said, said
        assert (tmp_path / 'xva.json').read_text() == text
    assert dict(service.EXECUTOR.results) == queued, 'a recalc over a damaged projection queued'
    for name, path, role in (('calculations.json', '/calculations', 'saved calculations'),
                             ('paths.json', '/paths', 'where it keeps the files a job names')):
        for text in ('{"rows": {}}', '[]'):
            (tmp_path / name).write_text(text, newline='\n')
            answer = CLIENT.get(path)
            said = answer.json()['detail']
            assert answer.status_code == 422 and role in said, answer.text
            assert name not in said and str(tmp_path) not in said, said
            assert (tmp_path / name).read_text() == text
        os.remove(tmp_path / name)


def test_a_credit_curve_is_read_back_as_its_family_reads_its_quotes(book):
    """THE SERVICE READS A CREDIT CURVE'S QUOTES, the web shows them. `GET /book/market` serves under
    `credit` each `SurvivalProbPrices` block as its family reads it: a row stating no `Use` used as
    its declaration says, one held out left out, and the recovery the block states, its declared
    convention where the block states none; and no credit while the client's market is current.

    Killing mutation: `held_credit` reading the rows as authored rather than as the family uses
    them, which reads the held-out row as a quote.
    """
    def row(tenor, spread, **said):
        return dict({'Tenor': tenor, 'Quoted_Market_Value': spread, 'Deal': {}}, **said)

    def block(rows, **said):
        return {'instrument': dict({'Currency': 'USD', 'Discount_Rate': 'USD', 'Points': rows},
                                   **said)}

    assert CLIENT.post('/book/market', content=dump({'bootstrap': 'No', 'quotes': {
        'SurvivalProbPrices.CP_A': block([row('1Y', 100.0), row('3Y', 150.0, Use='No')],
                                         Recovery_Rate=0.35),
        'SurvivalProbPrices.CP_B': block([row('1Y', 120.0, Use='Yes', Quote_Type='Par_Spread')])}}),
        headers=JSON).json()['written'] is True
    read = CLIENT.get('/book/market').json()

    assert read['credit'] == {
        'SurvivalProb.CP_A': {'recovery': 0.35, 'currency': 'USD', 'discount_rate': 'USD',
                              'rows': [{'tenor': '1Y', 'quote': 100.0, 'type': 'Par_Spread'}]},
        'SurvivalProb.CP_B': {'recovery': 0.4, 'currency': 'USD', 'discount_rate': 'USD',
                              'rows': [{'tenor': '1Y', 'quote': 120.0, 'type': 'Par_Spread'}]}}
    assert CLIENT.get('/book/market', params={'stamp': read['stamp']}).json()['credit'] is None


def test_a_credit_curve_is_solved_by_the_engine_from_the_quotes_the_cva_desk_states(
        recorded, tmp_path):
    """`POST /book/survival` writes the CVA desk's spreads as the counterparty's quotes block,
    `SurvivalProbPrices.<counterparty>` - a `Par_Spread` row per tenor at the recovery stated, the
    default swaps struck in the currency and discounting on the curve stated - and the engine
    solves `SurvivalProb.<counterparty>` from it in the same write, the family's `Bootstrapper
    Configuration` entry added on a book declaring none; `GET /book/market` serves the block as it
    serves the market, and no spreads beside it. 150bp flat at 40%, coupons on ACT/360, is a hazard
    of 0.015 x 365/360 / 0.6 = 0.025347 to the 1Y contract's standard date, 20 September 2025, 449
    days out - to 1e-3, the default swap's own reading. The agreement's five-year set whose CVA
    failed for want of the curve prices after it to the CVA of that curve's last hazard written on
    by hand to ten years: the credit Monte Carlo defaults past the last quote. A term structure,
    stated in any order, restates the block whole. A solve that fails - a discount curve the market
    lacks, two quotes on one day - writes nothing and answers `{written: false, refused}` in the
    engine's words, and a seat holding no `mark` over the book is refused, the denial landed.

    Killing mutations: the block standing under a restatement left in place, which refuses the term
    structure as a moved plan; the family's entry left unwritten, which refuses the first write for
    want of a bootstrapper; two quotes on one day let through the knot rule, a 500 on a non-square
    solve; the simulation's cumulative hazard read flat past its last knot (`CurveTenor.get_index`
    clamping a `Hazard` read at the last tenor), which prices the set's CVA at 454 against 1,564.
    """
    from derivus_spine import SpineLog
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    seat, home = 'subject-desk-one', recorded
    ghost = netting_set('NS_GHOST', 'GHOST', [dict(VANILLA, Reference='OPT_G',
                                                   Expiry_Date=BASE + pd.DateOffset(years=5))])
    book = xva_book(tmp_path, [])
    struck = {'counterparty': 'GHOST', 'currency': 'USD', 'discount_rate': 'USD'}

    def survival(**body):
        return CLIENT.post('/book/survival', content=dump(dict(struck, **body)), headers=JSON)

    def market():
        return CLIENT.get('/book/market').json()

    try:
        for path, body in (('/book/entities', {'entity': 'GHOST', 'name': 'Ghost Ltd'}),
                           ('/book/agreements', {'agreement': 'NS_GHOST', 'entity': 'GHOST',
                                                 'kind': 'ISDA 2002',
                                                 'terms': ghost['Instrument']['.Deal']}),
                           ('/book/deals', {'action': 'add', 'agreement': 'NS_GHOST',
                                            'quantity': 1.0, 'execution_reference': 'EXEC-OPT_G',
                                            'deal': ghost['Children'][0]['Instrument']['.Deal']})):
            assert CLIENT.post(path, content=dump(body), headers=JSON).status_code == 200
        recalc(['NS_GHOST'])
        assert xva_rows()['NS_GHOST']['status'] == 'failed'

        assert survival(spread=150.0, recovery=0.4).json()['factor'] == 'SurvivalProb.GHOST'
        read = market()
        assert sorted(read) == ['credit', 'etag', 'market', 'stamp']
        block = read['market']['Market Prices']['SurvivalProbPrices.GHOST']['instrument']
        assert (block['Currency'], block['Discount_Rate'], block['Recovery_Rate']) == (
            'USD', 'USD', 0.4)
        assert [(row['Tenor'], row['Quote_Type'], row['Quoted_Market_Value'])
                for row in block['Points']] == [('1Y', 'Par_Spread', 150.0)]
        assert read['market']['Bootstrapper Configuration']['SurvivalProb'] == {
            'Prices': 'SurvivalProb'}
        (_, _), (year, hazard) = read['market']['Price Factors']['SurvivalProb.GHOST']['Curve'][
            '.Curve']['data']
        assert year == 449 / 365.0
        assert hazard / year == pytest.approx(0.015 * 365 / 360 / 0.6, rel=1e-3)

        recalc(['NS_GHOST'])
        solved = xva_rows()['NS_GHOST']
        body = json.loads(book.read_text())
        body['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
            'SurvivalProb.GHOST'] = json.loads(dump({'Recovery_Rate': 0.4, 'Curve': utils.Curve(
                [], [[0.0, 0.0], [10.0, 10.0 * hazard / year]])}))
        book.write_text(json.dumps(body, indent=2), newline='\n')
        recalc(['NS_GHOST'])
        assert (solved['status'], solved['cva']) == (
            'done', pytest.approx(xva_rows()['NS_GHOST']['cva'], rel=1e-6))

        assert survival(spread=[{'tenor': '5Y', 'spread': 200.0}, {'tenor': '1Y', 'spread': 100.0}],
                        recovery=0.35).json()['written']
        read = market()['market']
        assert [(row['Tenor'], row['Quoted_Market_Value']) for row in read['Market Prices'][
            'SurvivalProbPrices.GHOST']['instrument']['Points']] == [('5Y', 200.0), ('1Y', 100.0)]
        assert [knot for knot, _ in read['Price Factors']['SurvivalProb.GHOST']['Curve'][
            '.Curve']['data']] == [0.0, 449 / 365.0, 1910 / 365.0]

        before = book.read_bytes()
        for said, body in (
                ('the bootstrap asked for InterestRate.NOSUCH and this market does not carry it',
                 {'spread': 150.0, 'discount_rate': 'NOSUCH'}),
                ('SurvivalProbPrices.GHOST: GHOST 1Y, GHOST 12M mature on one day, so each '
                 'identifies the knot another does. Hold all but one out with Use No',
                 {'spread': [{'tenor': '1Y', 'spread': 100.0}, {'tenor': '12M', 'spread': 120.0}]})):
            refused = survival(**body)
            assert (refused.status_code, refused.json()['written'], refused.json()['refused']) == (
                200, False, [said]), refused.text
        assert book.read_bytes() == before, 'a refused curve was written'

        raw = canonical_document({'grants': [{'subject': seat, 'verb': verb, 'book': '*'}
                                             for verb in ('admin', 'mark')], 'read': []})
        log = SpineLog(home)
        try:
            log.append('policy_declared', {'policy': CAPABILITIES_POLICY,
                                           'blob': hashlib.sha256(raw).hexdigest()},
                       actor=seat, pending=(raw,))
        finally:
            log.close()
        denied = survival(spread=150.0, actor='subject-desk-two')
        assert denied.status_code == 422 and 'holds no mark scope' in denied.json()['detail']
        log = SpineLog(home)
        try:
            assert [log.open_body(frame) for frame in log.frames()
                    if frame['event_type'] == 'capability_denied'] == [
                {'subject': 'subject-desk-two', 'verb': 'mark', 'book': 'service',
                 'attempted_type': 'survival_curve'}]
        finally:
            log.close()
    finally:
        service.BOOK = None


def test_a_refused_survival_curve_names_the_field_it_is_about(recorded, book, monkeypatch):
    """Each cause a credit curve is refused for is a sentence of its own, opening with the field it
    is about and what it stated, then what holds, the field its `code`: a counterparty the record
    does not declare, a spread that is not a positive number - negative, `true`, a row of nothing -
    a recovery outside [0, 1), one or `false`, and a currency or a discount curve not stated; and,
    on a desk that records nothing, a counterparty naming nobody. Nothing is written.

    Killing mutations: the recovery read inside the spread's check, which answers a recovery of one
    with the spread's sentence; the record's refusal of a stranger passed on as its own, which
    codes it `refused` and leaves a form to place it by its words; the discount curve left to the
    solve, which refuses it in the bootstrap's words coded `refused`.
    """
    assert CLIENT.post('/book/entities', content=dump({'entity': 'GHOST', 'name': 'Ghost Ltd'}),
                       headers=JSON).status_code == 200
    spread = ('spread {} is no positive spread: a credit spread is basis points over nothing, one '
              'flat or rows [{{tenor, spread}}] of them')
    recovery = ('recovery {} is outside [0, 1): it is the share of a claim recovered on default, '
                '0.4 by convention')
    struck = ('{} {!r} names nothing: the default swaps a credit curve is solved from are {} the '
              'desk states')
    service.BOOK.read()
    before = book.read_bytes()
    for body, code, said in (
            ({'counterparty': 'NOBODY', 'spread': 150.0}, 'counterparty',
             "counterparty 'NOBODY' is no legal entity the record declares - it declares GHOST: "
             "declare the entity first"),
            ({'counterparty': 'GHOST', 'spread': -5.0}, 'spread', spread.format(-5.0)),
            ({'counterparty': 'GHOST', 'spread': True}, 'spread', spread.format(True)),
            ({'counterparty': 'GHOST', 'spread': [{'tenor': '5Y', 'spread': 0.0}]}, 'spread',
             spread.format([{'tenor': '5Y', 'spread': 0.0}])),
            ({'counterparty': 'GHOST', 'spread': 150.0, 'recovery': 1.0}, 'recovery',
             recovery.format(1.0)),
            ({'counterparty': 'GHOST', 'spread': 150.0, 'recovery': False}, 'recovery',
             recovery.format(False)),
            ({'counterparty': 'GHOST', 'spread': 150.0, 'discount_rate': 'USD'}, 'currency',
             struck.format('currency', None, 'struck in the currency')),
            ({'counterparty': 'GHOST', 'spread': 150.0, 'currency': 'USD', 'discount_rate': ''},
             'discount_rate', struck.format('discount_rate', '', 'discounted on the curve'))):
        refused = CLIENT.post('/book/survival', content=dump(body), headers=JSON)
        assert (refused.status_code, refused.json()) == (422, {'detail': said, 'code': code}), body

    refused = CLIENT.post('/book/survival', content=dump({'counterparty': '', 'spread': 150.0}),
                          headers=JSON)
    assert (refused.status_code, refused.json()) == (422, {
        'detail': "counterparty '' is no legal entity the record declares - it declares GHOST: "
                  "declare the entity first", 'code': 'counterparty'})
    assert book.read_bytes() == before, 'a refused curve was written'


def test_a_curve_its_interpolation_cannot_read_or_a_solve_that_does_not_converge_refuses(desk):
    """A credit curve discounting on the dollar curve, two knots from tenor zero, is refused in a
    sentence with nothing written where that curve is routed Hermite, whose slope takes a third
    knot, or LinearRT, whose rate times tenor is nothing at tenor zero; a rate curve solved from
    two rows routed Hermite is refused in the same sentence; and a credit curve restated under one
    Newton iteration, which a seed off its new spread cannot reach, says it did not converge.

    Killing mutations: the three-knot check dropped, a 500 out of the Hermite slope's third knot;
    the tenor-zero check dropped, the solve's not-a-number residual answered in its place; the
    solve's statement raised as a bare exception again, a 500.
    """
    assert CLIENT.post('/book/entities', json={'entity': 'CP_X', 'name': 'CP_X'}).status_code == 200
    credit = {'counterparty': 'CP_X', 'spread': 150.0, 'currency': 'USD', 'discount_rate': 'USD'}
    hermite = ('Hermite interpolation takes a slope through three knots, and a curve routed to it '
               'holds 2: route that curve Linear, or give it a third knot')

    def refused(verb, body, said):
        before = desk.read_bytes()
        answer = CLIENT.post(verb, content=dump(body), headers=JSON)
        assert (answer.status_code, answer.json()['written'], answer.json()['refused']) == (
            200, False, [said]), answer.text
        assert desk.read_bytes() == before, 'a refused curve was written'

    assert configure('Price Factor Interpolation', 'InterestRate', method='Hermite')['written']
    refused('/book/survival', credit, hermite)
    refused('/book/curve', {'curve': 'ZAR', 'currency': 'ZAR', 'rows': CURVE_ROWS[2:4]}, hermite)
    assert configure('Price Factor Interpolation', 'InterestRate', method='LinearRT')['written']
    refused('/book/survival', credit, (
        'LinearRT interpolation reads a rate times its tenor, which is nothing at a knot at tenor '
        'zero whatever its rate, so a curve routed to it with a knot there reads no rate there: '
        'route that curve Linear or Hermite, or start it after tenor zero'))

    assert configure('Price Factor Interpolation', 'InterestRate', method='Linear')['written']
    assert CLIENT.post('/book/survival', content=dump(credit), headers=JSON).json()['written']
    assert configure('Bootstrapper Configuration', 'SurvivalProb', N_Iter=1)['written']
    refused('/book/survival', dict(credit, spread=200.0), (
        'Curve bootstrap: 1 Newton iterations without converging: state quotes a curve can hold, '
        'or more N_Iter'))


#: Every verb that writes market data or its set-up, a body it would act on, and the act its denial
#: names. The terminal verbs' bodies refuse on their own past the seat, so none can ever queue.
MARKET_WRITES = (
    ('/book/market', {'patch': {'FxRate.ZAR': {'Spot': 19.25}}}, 'market_tick'),
    ('/book/configure', {'section': 'Price Factor Interpolation', 'entry': 'InterestRate',
                         'fields': {'method': 'Hermite'}}, 'market_configuration'),
    ('/book/curve', {'curve': 'ZAR', 'currency': 'ZAR', 'rows': CURVE_ROWS}, 'curve'),
    ('/book/date', {'base_date': '2024-07-01'}, 'base_date'),
    ('/book/survival', {'counterparty': 'GHOST', 'spread': 150.0}, 'survival_curve'),
    ('/book/bloomberg', {}, 'terminal_tick'),
    ('/book/setup', {}, 'market_setup'),
    ('/book/model', {'pair': 'USDZAR'}, 'spot_model'),
    ('/book/securities', {'block': 'fx_vol', 'key': 'pillars', 'entry': [0.25]},
     'ticker_vocabulary'),
    ('/book/securities/verify', {'block': 'nonsense'}, 'security_map'),
    ('/paths', {'path_transform': {}, 'file_transform': {}}, 'paths'))


def test_the_market_is_the_marking_seats_on_a_recorded_desk(recorded, book, tmp_path):
    """ON A RECORDED DESK THE MARKET IS THE MARKING SEAT'S. Under a capabilities document a seat
    holding `book` and `validate` but no `mark` asks each of the eleven verbs that write market data
    or its set-up - every write the service names, the metronome's beat filing as the tick - and
    each refuses in the record's one sentence naming what is not written, its denial landed in
    turn, where its seat read said before (`may`) that it does not do that write and a seat
    holding `mark` over the book does - the book, the desk's seed and the market's trail on the
    record untouched. A request naming no seat is refused at each before anything is recorded. The marking seat then
    sets the curve up naming itself, and patches the spot to 19.25.

    The terminal verbs are asked of a book configuring no bootstrapper, for a vocabulary block the
    seed does not carry and a pair with no built surface, so each refuses on its own before anything
    queues even where the seat is not asked.

    Killing mutations: `/book/market` asking no `mark`, which writes the spot the unscoped seat
    patched; `actor` read as a curve convention, which refuses the marking seat's own curve; and
    the sentence naming `DV_Spine grant --file` for its remedy, a command no seat at a desk runs;
    a write left out of the service's table, which its route and the seat read cannot name; a
    second name for the tick (`bloomberg_tick`) in that table, which no route asks.
    """
    from derivus_spine import SpineLog
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    desk, trader = 'subject-desk-one', 'subject-trader'
    raw = canonical_document({'grants': [{'subject': desk, 'verb': verb, 'book': '*'} for verb in (
        'admin', 'mark', 'book', 'validate')] + [{'subject': trader, 'verb': verb, 'book': '*'}
                                                 for verb in ('book', 'validate')], 'read': []})
    log = SpineLog(recorded)
    try:
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY,
                                       'blob': hashlib.sha256(raw).hexdigest()},
                   actor=desk, pending=(raw,))
    finally:
        log.close()

    def filed(kind):
        log = SpineLog(recorded)
        try:
            return [(frame['lsn'], log.open_body(frame)) for frame in log.frames()
                    if frame['event_type'] == kind]
        finally:
            log.close()

    assert {name for _, _, name in MARKET_WRITES} == set(service.MARKET_WRITES)
    may = CLIENT.get('/book/seat', params={'actor': trader}).json()['may']
    before = book.read_bytes()
    said = [CLIENT.post(route, content=dump(dict(body, actor=trader)), headers=JSON)
            for route, body, _ in MARKET_WRITES]
    landed = filed('capability_denied')
    assert [body for _, body in landed] == [
        {'subject': trader, 'verb': 'mark', 'book': 'service', 'attempted_type': attempted}
        for _, _, attempted in MARKET_WRITES]
    assert [answer.status_code for answer in said] == [422] * len(MARKET_WRITES)
    for answer, (_, _, attempted), (lsn, _) in zip(said, MARKET_WRITES, landed):
        detail = answer.json()['detail']
        # the seat, the verb, the node and what was not written; who grants it, and no command
        assert detail.startswith("actor 'subject-trader' holds no mark scope over 'service', so "
                                 'no {} is written: '.format(attempted.replace('_', ' '))), detail
        assert "a seat holding admin over 'service' can grant it" in detail, detail
        assert detail.endswith('recorded at LSN {}'.format(lsn)) and 'DV_Spine' not in detail
        assert may[attempted]['service'] == 'this seat does not {}: a seat holding mark over '             'service does'.format(service.MARKET_MEANING[attempted][0]), may[attempted]
    unsigned = [CLIENT.post(route, content=dump(body), headers=JSON)
                for route, body, _ in MARKET_WRITES]
    assert {(answer.status_code, answer.json()['detail']) for answer in unsigned} == {
        (422, spine.UNNAMED.format(spine.SPINE_ACTOR))}
    assert filed('capability_denied') == landed, 'an unsigned call recorded a denial'
    assert book.read_bytes() == before and not (tmp_path / 'seed.json').exists()
    assert filed('market_written') == [], 'a refused write filed its trail'

    curve = CLIENT.post('/book/curve', content=dump(dict(MARKET_WRITES[2][1], actor=desk)),
                        headers=JSON)
    assert curve.status_code == 200 and curve.json()['block'] == CURVE_BLOCK, curve.json()
    assert CLIENT.post('/book/market', content=dump(dict(MARKET_WRITES[0][1], actor=desk)),
                       headers=JSON).json()['written'] is True
    assert json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
        'Price Factors']['FxRate.ZAR']['Spot'] == 19.25


def test_fva_is_a_column_of_the_same_row_off_the_same_run(desk_xva, tmp_path):
    """CVA and FVA are two columns of ONE row from ONE credit Monte Carlo, sharing the row's
    identity: one `as_of`, one `result_id`, one `plan_hash`. That is what makes them addable - two
    reductions of the same exposure cube at the same market.

    The NUMBER is funded at the curves the book's calculation states. Both sets fund at `FUND`, a
    spread over risk-free, and each carries a real adjustment whatever its own `Funding_Rate` says.

    Then the mosaic on both columns: a deal booked into NS_A with only NS_A recalced moves cva AND
    fva together under one new stamp, and leaves NS_B byte for byte.
    """
    queued = recalc()['queued']
    before = xva_rows()
    for entry in queued:
        row = before[entry['reference']]
        assert row['status'] == 'done', row['error']
        assert row['result_id'] == entry['result_id'], 'the row names a run it did not come from'
        assert row['cva'] > 0.0
        assert row['fva'] > 0.0, 'a set of a book funding above risk-free paid nothing to fund'

    # the two columns are one run: the same stamp, and the same stamp on disk
    filed = json.loads((tmp_path / 'xva.json').read_text())['sets']
    for reference, row in before.items():
        assert filed[reference]['fva'] == row['fva'] and filed[reference]['cva'] == row['cva']
        assert filed[reference]['as_of'] == row['as_of'] == before[reference]['as_of']

    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': dict(VANILLA, Reference='OPT_A2', Units=5000.0),
         'parent_reference': 'NS_A', 'quantity': 1.0,
         'execution_reference': 'EXEC-OPT_A2'}), headers=JSON).json()
    assert booked['written'] is True, booked

    recalc(['NS_A'])
    after = xva_rows()
    assert after['NS_A']['cva'] > before['NS_A']['cva'], 'a bigger position must cost more credit'
    assert after['NS_A']['fva'] > before['NS_A']['fva'], 'a bigger position must cost more to fund'
    assert after['NS_A']['as_of'] > before['NS_A']['as_of']
    assert dict(after['NS_B'], overdue=None) == dict(before['NS_B'], overdue=None), \
        'a partial recalc touched a row it was not asked for'


def test_an_fva_funds_at_the_curves_its_calculation_states_whatever_a_set_states(
        tmp_path, monkeypatch):
    """The book's calculation states both funding curves, and different: the cost at `FUND`, the
    benefit at the dollar curve the exposure deflates on. NS_A holds a bought call; NS_B a bought
    call beside a sold put, worth either sign, so its benefit leg reads a real exposure. With each
    set stating a `Funding_Rate` of its own, `USD` and `FUND`, the recalc lands, and each set's CVA
    and FVA are, to the bit, those of the same book with every set's `Funding_Rate` blank, priced
    as another run.

    Killing mutations: the set's `Funding_Rate` passed as both curves beside the authored block,
    under which the recalc dies of a `TypeError`; the set's curve written over the calculation's,
    which funds NS_A at no spread and pays NS_B a benefit.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    stated = dict(FUNDED, Funding_Benefit_Interest_Curve='USD')
    either = [dict(VANILLA, Reference='OPT_B'),
              dict(VANILLA, Reference='PUT_B', Option_Type='Put', Buy_Sell='Sell')]
    priced, runs = [], []
    try:
        for a, b in (('USD', 'FUND'), ('', '')):
            xva_book(tmp_path, [
                netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')], funding_rate=a),
                netting_set('NS_B', 'CPTY_B', either, funding_rate=b)], funding=stated)
            recalc()
            assert {row['status'] for row in xva_rows().values()} == {'done'}, xva_rows()
            priced.append(adjustments())
            runs.append({row['result_id'] for row in xva_rows().values()})
    finally:
        service.BOOK = None
    assert priced[0] == priced[1] and not runs[0] & runs[1]
    assert all(row['cva'] > 0.0 and row['fva'] > 0.0 for row in priced[0].values()), priced[0]


def test_a_calculation_stating_no_funding_curve_funds_every_set_at_no_spread(
        tmp_path, monkeypatch):
    """A book whose calculation states no funding curve funds at the curve it deflates on: beside
    a real CVA every set's FVA is exactly 0.0 whatever the set states - NS_A naming `FUND`, a
    curve above risk-free, as its own `Funding_Rate`, NS_B the dollar curve and NS_C none.

    Killing mutation: the set's `Funding_Rate` read as the curve its FVA funds at, which charges
    NS_A a spread.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [
        netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')], funding_rate='FUND'),
        netting_set('NS_B', 'CPTY_B', [dict(VANILLA, Reference='OPT_B')]),
        netting_set('NS_C', 'CPTY_A', [dict(VANILLA, Reference='OPT_C')], funding_rate='')],
        funding=None)
    try:
        recalc()
        rows = xva_rows()
    finally:
        service.BOOK = None
    assert {row['status'] for row in rows.values()} == {'done'}, rows
    assert all(row['cva'] > 0.0 for row in rows.values())
    assert [row['fva'] for row in rows.values()] == [0.0, 0.0, 0.0], rows


def test_a_desk_with_no_calculation_policy_funds_at_what_its_document_states(
        tmp_path, monkeypatch):
    """With no calculation policy declared on the record, the XVA view's `funding` is the
    document's own block: both curves where its calculation states both, a null benefit where it
    states the cost alone, two nulls where it states no block - and its recalc funds there, a real
    FVA at `FUND`. On a `--no-book` box with no home, both verbs of the `calculation` policy answer
    the no-record sentence, a 404."""
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    sets = [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')])]
    funding = []
    try:
        for stated in (None, {'Risk_Free_Curve': 'USD', 'Funding_Cost_Interest_Curve': 'FUND'}, FUNDED):
            xva_book(tmp_path, sets, funding=stated)
            funding.append(CLIENT.get('/book/xva').json()['funding'])
        recalc()
        row = xva_rows()['NS_A']
    finally:
        service.BOOK = None
    assert funding == [{'cost': None, 'benefit': None}, {'cost': 'FUND', 'benefit': None},
                       {'cost': 'FUND', 'benefit': 'FUND'}]
    assert row['status'] == 'done' and row['fva'] > 0.0, row
    with monkeypatch.context() as bare:
        bare.delenv('DV_SPINE_HOME', raising=False)
        refused = [CLIENT.get('/book/calculations'),
                   CLIENT.post('/book/calculations', json={'calculations': {}})]
    assert [(answer.status_code, answer.json()['detail']) for answer in refused] == [
        (404, spine.NO_RECORD)] * 2


def test_a_desk_with_no_credit_limits_declared_claims_none(desk_xva, monkeypatch):
    """With no credit limits declared on the record, the XVA view's `limits` is empty over a row
    that ran, and a credit charge answers naming no limit. On a `--no-book` box with no home, both
    verbs of the `limits` policy answer the no-record sentence, a 404."""
    recalc(['NS_A'])
    view = CLIENT.get('/book/xva').json()
    assert view['limits'] == [] and xva_rows()['NS_A']['peaks']['PFE_95']['value'] > 0.0
    _, result = increment(deal=SHORT_CALL, parent_reference='NS_A')
    assert result['status'] == 'done', result.get('error')
    assert 'limits' not in result and 'limits' not in result['stats']['Increment']
    assert set(result) >= {'with', 'without'} and result['stats']['Increment']['peaks']['PFE_95']
    service.BOOK = None
    with monkeypatch.context() as bare:
        bare.delenv('DV_SPINE_HOME', raising=False)
        refused = [CLIENT.get('/book/limits'),
                   CLIENT.post('/book/limits', json={'limits': {'CPTY_A': {
                       'amount': 5e6, 'currency': 'USD'}}})]
    assert [(answer.status_code, answer.json()['detail']) for answer in refused] == [
        (404, spine.NO_RECORD)] * 2


def test_an_xva_row_keeps_its_peaks_and_one_set_s_profile_is_read_by_itself(desk_xva, tmp_path):
    """A ROW KEEPS WHAT ITS RUN SHOWED, AND THE LIST CARRIES ITS PEAKS ALONE. Each row a run files
    keeps its `exposure_profile` - on this desk 26 days by `EE`, `ENE` and `PFE_95` - in the
    projection's file, and its `peaks`: the largest `EE` and `PFE_95` with the first day each falls
    on, read here off the run's own table cell for cell. The list answers each row's peaks and no
    profile; the profile read answers one set's table under the run it came from. A set never run,
    and a row lacking a column every run files, read null peaks on the list - the second standing
    failed and saying so - and 404 on the profile read.

    Killing mutations: the exposure left off a fresh run's row, which loses the peaks with the
    service's memory; the list carrying each row's profile, which every screen's poll pays for; and
    the profile read asking only whether the set has a row, which fails a row without a profile
    with a 500 rather than saying so.
    """
    def held(result_id):
        page = fetch(result_id, 'exposure_profile')
        peaks = {column: {'value': max(row[at] for row in page['data']),
                          'day': page['index'][[row[at] for row in page['data']].index(
                              max(row[at] for row in page['data']))]['.Timestamp']}
                 for at, column in enumerate(page['columns']) if column != 'ENE'}
        return peaks, {'columns': page['columns'], 'data': page['data'],
                       'index': [label['.Timestamp'] for label in page['index']]}

    def profile_of(reference):
        return CLIENT.get('/book/xva/{}/profile'.format(reference))

    unrun = 'no exposure profile is filed for {!r}: it has no run that completed - recalc the set'
    (first,) = recalc(['NS_A'])['queued']
    assert xva_rows()['NS_B']['peaks'] is None
    assert (profile_of('NS_B').status_code, profile_of('NS_B').json()['detail']) == (
        404, unrun.format('NS_B'))
    (second,) = recalc(['NS_B'])['queued']

    rows, filed = xva_rows(), json.loads((tmp_path / 'xva.json').read_text())['sets']
    for entry in (first, second):
        reference = entry['reference']
        peaks, profile = held(entry['result_id'])
        assert (len(profile['index']), profile['columns']) == (26, ['EE', 'ENE', 'PFE_95'])
        assert 'profile' not in rows[reference], 'the list carries a whole profile per row'
        assert (rows[reference]['peaks'], filed[reference]['peaks'],
                filed[reference]['profile']) == (peaks, peaks, profile), reference
        assert profile_of(reference).json() == {
            'reference': reference, 'result_id': entry['result_id'],
            'as_of': rows[reference]['as_of'], 'moved': None, 'profile': profile}

    # a row lacking the exposure every run files, for a set the book no longer holds
    projection = json.loads((tmp_path / 'xva.json').read_text())
    projection['sets']['NS_OLD'] = {'status': 'done', 'cva': 1.0, 'result_id': 'f' * 64,
                                    'as_of': '2026-11-01T18:00:00.000+02:00'}
    (tmp_path / 'xva.json').write_text(json.dumps(projection), newline='\n')
    assert {key: xva_rows()['NS_OLD'][key] for key in ('status', 'error', 'cva', 'peaks')} == {
        'status': 'failed', 'error': service.FOREIGN_ROW, 'cva': None, 'peaks': None}
    assert (profile_of('NS_OLD').status_code, profile_of('NS_OLD').json()['detail']) == (
        404, unrun.format('NS_OLD'))


def credit_job(document, node, cva, fva):
    """The book `document` over the netting set `node` alone as a credit Monte Carlo against the
    set's counterparty, the CVA and the FVA each switched on as `cva` and `fva` say."""
    counterparty = node['Instrument']['.Deal']['Credit_Support_Amounts']['Counterparty']
    calculation = dict(document['Calc']['Calculation'], Object='CreditMonteCarlo')
    calculation['Credit_Valuation_Adjustment'] = {'Calculate': cva, 'Counterparty': counterparty}
    calculation['Funding_Valuation_Adjustment'] = dict(
        calculation.get('Funding_Valuation_Adjustment') or {}, Calculate=fva,
        Counterparty=counterparty)
    return {'Calc': dict(document['Calc'], Calculation=calculation, Deals=dict(
        document['Calc']['Deals'], Deals={'Children': [node]}))}


def test_a_set_s_exposure_is_its_cva_run_s_unweighted_by_survival_and_its_fva_its_funding_run_s(
        desk_xva):
    """THE DESK'S EXPOSURE IS NOT WEIGHTED BY SURVIVAL. A credit run with the FVA on reports each
    set's value multiplied by its counterparty's survival, the profile summarised off it. Each
    row's `peaks`, `after_collateral` and profile are, to the bit, those of a credit Monte Carlo of
    its set with the CVA alone on, and each peak stands above that of the run with both on, by
    the survival at its day: 2% and 5% hazards. Its `cva` is the run with both on's, to the bit,
    the CVA integrand taking the survival back out, and its `fva` the run with the FVA alone on's,
    which is the run with both on's to the bit. A credit charge of the trade NS_A holds, by its
    path, reads the row's peaks as its `with`.

    Killing mutation: the FVA switched on in a set's first run (`xva_document`), where every peak
    and the profile are the run with both on's.
    """
    with open(service.BOOK.path) as handle:
        document = json.load(handle)
    recalc()
    rows = xva_rows()
    held = answered(deal_path='0/0', reference='OPT_A')
    for node in document['Calc']['Deals']['Deals']['Children']:
        reference = node['Instrument']['.Deal']['Reference']
        row, profile = rows[reference], CLIENT.get(
            '/book/xva/{}/profile'.format(reference)).json()['profile']
        ran = {name: in_process(credit_job(document, node, *switched)).run_job()[1]['Results']
               for name, switched in (('credit', ('Yes', 'No')), ('both', ('Yes', 'Yes')),
                                      ('funding', ('No', 'Yes')))}
        credit, both = exposure_of(ran['credit']), exposure_of(ran['both'])
        assert row['status'] == 'done', row['error']
        assert (row['peaks'], row['after_collateral'], profile) == (
            credit['peaks'], credit['after_collateral'], credit['profile']), reference
        assert all(both['peaks'][column]['value'] < peak['value']
                   for column, peak in row['peaks'].items()), (reference, both['peaks'])
        assert row['cva'] == float(ran['both']['cva']) == float(ran['credit']['cva']) > 0.0
        assert row['fva'] == float(ran['funding']['fva']) == float(ran['both']['fva']) > 0.0
    assert {column: peak['with'] for column, peak in held['peaks'].items()} == rows['NS_A']['peaks']


def test_a_set_funded_at_no_curve_is_run_once_and_reads_as_its_two_runs_to_the_bit(
        tmp_path, monkeypatch):
    """A CALCULATION STATING NO FUNDING CURVE FUNDS AT NO SPREAD, SO A SET IS RUN ONCE. Each row
    is, to the bit in every column, what the set's run with the CVA alone on and its run with the
    FVA alone on read, built by hand off the book, its `fva` exactly 0.0; its stamp names the first
    and no funding plan, and a row the file lost is written up from the store as it stood. A
    credit charge into NS_A reads an FVA of 0.0 with and without the trade, its stamps naming no
    funding plan. The book restated to fund at `FUND`, each set is run twice again.

    Killing mutations: a funding run made where nothing funds (`xva_runs`), whose plan the stamp
    names; the funding run skipped where a funding curve is stated, where every FVA reads 0.0.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    sets = [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
            netting_set('NS_B', 'CPTY_B', [dict(VANILLA, Reference='OPT_B')])]
    document = json.loads(xva_book(tmp_path, sets, funding=None).read_text())
    filed = tmp_path / service.XVA_FILE
    try:
        recalc()
        rows, lost = xva_rows(), json.loads(filed.read_text())
        profiles = {reference: CLIENT.get('/book/xva/{}/profile'.format(reference)).json()[
            'profile'] for reference in rows}
        stamps = {reference: CLIENT.get('/results/{}'.format(row['result_id'])).json()
                  for reference, row in rows.items()}
        stood = lost['sets'].pop('NS_B')
        filed.write_text(json.dumps(lost, indent=2), newline='\n')
        recalc()
        written_up = json.loads(filed.read_text())['sets']['NS_B']
        charged = increment(deal=SHORT_CALL, parent_reference='NS_A')[1]
        xva_book(tmp_path, sets)
        recalc()
        funded = xva_rows()
        restamped = [CLIENT.get('/results/{}'.format(row['result_id'])).json()
                     for row in funded.values()]
    finally:
        service.BOOK = None

    for node in document['Calc']['Deals']['Deals']['Children']:
        reference = node['Instrument']['.Deal']['Reference']
        credit, funding = (in_process(credit_job(document, node, *switched)).run_job()[1][
            'Results'] for switched in (('Yes', 'No'), ('No', 'Yes')))
        read = exposure_of(credit)
        row = rows[reference]
        assert row['status'] == 'done', row['error']
        assert (row['cva'], row['fva'], row['peaks'], row['after_collateral'],
                profiles[reference]) == (float(credit['cva']), float(funding['fva']),
                                         read['peaks'], read['after_collateral'], read['profile'])
        assert repr(row['fva']) == repr(float(funding['fva'])) == '0.0', funding['fva']
        stamp = {key: value for key, value in stamps[reference].items()
                 if key not in ('status', 'tables', 'stats')}
        assert 'funding_plan_hash' not in stamp and row['result_id'] == derivus.content_hash(
            stamp), stamp
    assert dict(written_up, as_of=None) == dict(stood, as_of=None)
    assert charged['status'] == 'done', charged.get('error')
    assert charged['stats']['Increment']['fva'] == {'with': 0.0, 'without': 0.0, 'increment': 0.0}
    assert [side for side in ('with', 'without') if 'funding_plan_hash' in charged[side]] == []
    assert [('funding_plan_hash' in stamp, row['fva'] > 0.0)
            for stamp, row in zip(restamped, funded.values())] == [(True, True)] * 2


def test_a_book_filing_its_curves_under_other_names_lands_both_columns(tmp_path, monkeypatch):
    """A book whose rates name `USD-OIS` and `ZAR-OIS` and which files no curve under a bare
    currency, its deals naming the dollar curve as the book files it, its sets leaving their funding
    curves blank and its calculation
    stating no deflation curve and no funding curve: the recalc lands both columns of each set, a
    real CVA beside an FVA of exactly zero, and the run it builds names no deflation, risk-free or
    funding curve, the engine deflating and funding on the base currency's own.

    Killing mutation: the engine deflating on the base currency's code, `USD`, which this book does
    not carry, so both rows land failed.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    vanilla = dict(VANILLA, Discount_Rate='USD-OIS')
    path = xva_book(tmp_path, [
        netting_set('NS_A', 'CPTY_A', [dict(vanilla, Reference='OPT_A')], funding_rate=''),
        netting_set('NS_B', 'CPTY_B', [dict(vanilla, Reference='OPT_B')], funding_rate='')],
        funding=None)
    document = json.loads(path.read_text())
    factors = document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    for currency in ('USD', 'ZAR'):
        factors['InterestRate.{}-OIS'.format(currency)] = factors.pop('InterestRate.' + currency)
        factors.update({key: dict(block, Interest_Rate=currency + '-OIS') for key, block
                        in factors.items() if block.get('Interest_Rate') == currency})
    path.write_text(json.dumps(document, indent=2), newline='\n')
    try:
        recalc()
        rows = xva_rows()
        assert all(row['status'] == 'done' and row['cva'] > 0.0 for row in rows.values()), [
            row['error'] for row in rows.values()]
        assert rows['NS_A']['fva'] == rows['NS_B']['fva'] == 0.0, rows
        for _, node in service.netting_sets(document):
            run = service.xva_document(document, node, '')['Calc']['Calculation']
            funding = run['Funding_Valuation_Adjustment']
            assert 'Deflation_Interest_Rate' not in run
            assert not [field for field in FUNDED if funding.get(field)], funding
    finally:
        service.BOOK = None


def test_a_row_lacking_a_column_every_run_files_is_not_read_until_its_set_is_recalced(desk_xva,
                                                                                      tmp_path):
    """A ROW THIS VERSION DID NOT FILE IS NOT READ. Each set's row stripped of its `fva` - authored
    here, as no verb files one - reads `failed` in one sentence naming the remedy, none of its
    numbers read. Recalculating one set files its row again, every column read, and leaves the
    other set's row refused until it is recalculated too.

    Killing mutation: a row lacking a column read for the rest (`projection_entry`), which reads a
    credit number beside a funding number nothing ran.
    """
    recalc()
    projection = json.loads((tmp_path / 'xva.json').read_text())
    standing = {reference: dict(row) for reference, row in projection['sets'].items()}
    for reference, row in projection['sets'].items():
        row.pop('fva')
        row['plan_hash'] = row['result_id'] = 'a-plan-with-no-funding-block'
    (tmp_path / 'xva.json').write_text(json.dumps(projection, indent=2), newline='\n')

    old = xva_rows()
    for reference, row in old.items():
        assert {key: row[key] for key in ('status', 'error', 'cva', 'fva', 'peaks')} == {
            'status': 'failed', 'error': service.FOREIGN_ROW, 'cva': None, 'fva': None,
            'peaks': None}, reference

    fresh = recalc(['NS_A'])['queued']
    rows = xva_rows()
    assert rows['NS_A']['result_id'] == fresh[0]['result_id'], 'the old row was left standing'
    assert rows['NS_A']['fva'] == pytest.approx(standing['NS_A']['fva'], rel=1e-12)
    assert rows['NS_A']['cva'] == pytest.approx(standing['NS_A']['cva'], rel=1e-12)
    assert rows['NS_B'] == old['NS_B'], 'a partial recalc read a row it was not asked for'


#: Seven months out: NS_A's year-long call never settles there, so a candidate dated on it adds a
#: day to the grid a run of the set alone simulates on.
SEVEN_MONTHS = BASE + pd.DateOffset(months=7)
SHORT_CALL = dict(VANILLA, Reference='OPT_C', Expiry_Date=SEVEN_MONTHS)

#: Dollars on the dollar curve, which no model drives: worth the same on every path.
SURE_CASH = {'Object': 'FixedCashflowDeal', 'Reference': 'CF_C', 'Currency': 'USD',
             'Discount_Rate': 'USD', 'Calendars': None, 'Amount': 10_000.0,
             'Payment_Date': SEVEN_MONTHS}

#: The unit roundoff of the float32 a credit Monte Carlo runs in.
FLOAT32_U = 2.0 ** -24


def rounding(paths):
    """gamma_n = n u / (1 - n u), the most a run's reported CVA or FVA is off in float32 relative
    to the summed size of its parts (`magnitude`): a term passes n = B + T + 9 roundings - at most
    10 per path and date (two adds over a set of three deals, the trade's own value at twice its
    units, the survival scale and its unscaling, the report rate, the deflator and today's rate,
    the trapezoid's add and the default probability), B over the paths' mean, T - 2 over the dates
    and the recovery's one."""
    n = paths['count'] + paths['dates'] + 9
    return n * FLOAT32_U / (1.0 - n * FLOAT32_U)


def magnitude(answer, name):
    """The summed size of both runs' parts, on a set and a trade each of one sign: the set and the
    trade in 'with', the set, the trade and its mirror in 'without' - the bound's base."""
    return answer[name]['with'] + answer[name]['without'] + 2.0 * abs(answer[name]['increment'])


def increment(**body):
    """An XVA increment asked through the what-if verb, the worker drained: `(result_id, result)`."""
    submitted = CLIENT.post('/book/price', content=dump(dict(body, xva_increment=True)),
                            headers=JSON).json()
    service.EXECUTOR.queue.join()
    return submitted['result_id'], CLIENT.get('/results/{}'.format(
        submitted['result_id'])).json()


def answered(**body):
    """The increment's answer, the run having succeeded."""
    _, result = increment(**body)
    assert result['status'] == 'done', result.get('error')
    return result['stats']['Increment']


def record_head(home):
    """The record's head LSN, read on a handle of its own."""
    from derivus_spine import SpineLog

    log = SpineLog(home)
    try:
        return log.head()[0]
    finally:
        log.close()


def test_both_runs_of_an_increment_draw_one_grid_on_one_factor_list(desk_xva):
    """SAME PATHS. A credit Monte Carlo draws its normals in one block shaped by the factors it
    simulates and the days it simulates on, so a candidate settling on a day NS_A's own call never
    reaches moves every path a run of the set alone draws: the recalc's row runs on 26 days, the
    set with the seven-month call on 27. Both runs of the increment draw those 27 days on the one
    factor, `EquityPrice.EQ`, at one seed and one path count, the call beside its mirror carrying
    the call's days - read off the two runs' own exposure profiles, the same 27 days, the row's
    plus the call's one.

    Killing mutation: the 'without' run the set alone, the call and its mirror left out - the two
    unrelated runs - which refuses naming 26 days against 27.
    """
    recalc(['NS_A'])
    alone = fetch(xva_rows()['NS_A']['result_id'], 'exposure_profile')['index']
    result_id, result = increment(deal=SHORT_CALL, parent_reference='NS_A')
    assert result['status'] == 'done', result.get('error')
    days = {run: fetch(result_id, run + '/exposure_profile')['index']
            for run in ('with', 'without')}

    assert result['stats']['Increment']['paths'] == {
        'seed': 5120, 'count': 1024, 'dates': 27, 'factors': ['EquityPrice.EQ']}
    assert days['with'] == days['without'] and len(days['with']) == 27
    assert len(alone) == 26 and len([day for day in days['with'] if day not in alone]) == 1


def test_an_increment_is_linear_in_the_trade_on_a_set_that_never_goes_negative(desk_xva):
    """LINEARITY ON THE SAME PATHS. NS_A holds a bought call and the candidate is a bought call: a
    bought option is worth its premium or more on every path, so the set is never negative,
    `max(V, 0)` is `V`, and CVA - (1 - R) times the deflated trapezoid of the expected positive
    value against the default probabilities - is linear in what the set holds; so is FVA, its
    benefit reading `max(-V, 0) = 0`. On one set of paths the call at twice its units therefore
    adds twice what it adds at its units.

    THE BOUND IS FLOAT32'S, NOT 1e-12: the run reduces in float32, the precision
    `CreditMonteCarlo.run` defaults to and no calculation field sets, so each reported number is
    off by at most gamma (`rounding`: n = 1024 + 27 + 9, gamma = 6.32e-5) of the summed size of
    its parts, and the residual by gamma times the four runs' `magnitude`s, the call's twice: 0.086
    for the CVA, 7.6e-6 measured; 0.215 for the FVA, 0 measured.

    Killing mutation: the two runs on different seeds, which leaves the set's own seed-to-seed
    noise in the residual: 2.45 at seeds 5120 and 99, on a CVA of 118.
    """
    once = answered(deal=SHORT_CALL, parent_reference='NS_A')
    twice = answered(deal=dict(SHORT_CALL, Units=2 * SHORT_CALL['Units']), parent_reference='NS_A')
    assert once['cva']['increment'] > 1.0 and once['fva']['increment'] > 1.0, 'a vacuous identity'
    for name in ('cva', 'fva'):
        bound = rounding(once['paths']) * (2.0 * magnitude(once, name) + magnitude(twice, name))
        residual = twice[name]['increment'] - 2.0 * once[name]['increment']
        assert abs(residual) <= bound, (name, residual, bound)


def test_a_trade_beside_its_mirror_is_worth_nothing_on_every_path(tmp_path, monkeypatch):
    """THE 'WITHOUT' RUN'S PAIR. Held short by the record's rule (`spine.scaled` at -1) the bought
    call is the same call sold, and the pricer multiplies a value by its side, so the mirror is
    the call's exact negative on every path and date: a set holding only the two is worth 0.0 in
    every cell of its exposure cube, and its CVA, FVA and every exposure peak read 0.0 exactly.
    The increment into that set is the call's own numbers, to the bit.

    FLAT AT ITS PEAK, THE FIRST DAY. A profile that is nothing on every day reaches its peak on
    each of them, and the day reported is the first: on the charge's 'without' run, and on the
    XVA row of NS_F, a set the book carries holding a call beside the same call sold.

    Killing mutations: the mirror left out of the 'without' run, which reads the call's own
    numbers; the last day a peak is reached answered (`exposure`), where both read the day the
    profile ends.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    pair = [dict(VANILLA, Reference='OPT_L'), dict(VANILLA, Reference='OPT_S', Buy_Sell='Sell')]
    xva_book(tmp_path, [netting_set('NS_E', 'CPTY_A', []), netting_set('NS_F', 'CPTY_A', pair)])
    try:
        result_id, result = increment(deal=SHORT_CALL, parent_reference='NS_E')
        recalc(['NS_F'])
        flat = xva_rows()['NS_F']
        days = CLIENT.get('/book/xva/NS_F/profile').json()['profile']['index']
    finally:
        service.BOOK = None
    assert result['status'] == 'done', result.get('error')
    answer, cube = result['stats']['Increment'], fetch(result_id, 'without/mtm')
    stepped = dict(answer['peaks'], cva=answer['cva'], fva=answer['fva'])
    assert {cell for row in cube['data'] for cell in row} == {0.0}
    for name in ('cva', 'fva', 'EE', 'PFE_95'):
        with_, without = (row['value'] if isinstance(row, dict) else row
                          for row in (stepped[name]['with'], stepped[name]['without']))
        assert without == 0.0 and stepped[name]['increment'] == with_ > 0.0, name

    charged = [label['.Timestamp'] for label in fetch(
        result_id, 'without/exposure_profile')['index']]
    assert len(charged) > 1 and {stepped[name]['without']['day'] for name in ('EE', 'PFE_95')} == {
        charged[0]}
    assert len(days) > 1 and (flat['status'], flat['peaks']) == ('done', dict.fromkeys(
        ('EE', 'PFE_95'), {'value': 0.0, 'day': days[0]}))


def margined_book(tmp_path):
    """A funded book of three sets, each holding a call: NS_L collateralised stating a
    `Liquidation_Period` of 10 alone, NS_S collateralised stating a `Settlement_Period` of 2 alone,
    and NS_U uncollateralised."""
    sets = [netting_set(reference, counterparty, [dict(VANILLA, Reference='OPT_' + reference)])
            for reference, counterparty in (('NS_L', 'CPTY_A'), ('NS_S', 'CPTY_B'),
                                            ('NS_U', 'CPTY_A'))]
    for node, period in zip(sets, ({'Liquidation_Period': 10}, {'Settlement_Period': 2})):
        deal = node['Instrument']['.Deal']
        del deal['Liquidation_Period'], deal['Settlement_Period']
        deal.update(Collateralized='True', **period)
    return xva_book(tmp_path, sets)


def exposure_of(results):
    """What a set's row reads off a run's exposure profile (`exposure`), off its `Results`."""
    return service.exposure(as_json(results['exposure_profile']))


#: The adjustment a set's second run switches on alone (`xva_document`).
FUNDING = 'Funding_Valuation_Adjustment'


def funding_of(job):
    """The credit job `job` with the FVA alone switched on: what it funds over the same set."""
    calculation = job['Calc']['Calculation']
    return dict(job, Calc=dict(job['Calc'], Calculation=dict(calculation, **{
        name: dict(calculation[name], Calculate=switch) for name, switch in (
            ('Credit_Valuation_Adjustment', 'No'), (FUNDING, 'Yes'))})))


def test_a_margined_set_s_row_reads_its_fva_off_the_set_at_both_periods_0(tmp_path, monkeypatch):
    """A SET WITH A MARGIN PERIOD OF RISK IS FUNDED AT BOTH PERIODS 0. NS_L, collateralised over a
    `Liquidation_Period` of 10, and NS_S, over a `Settlement_Period` of 2 alone, each read `fva` off
    their funding job (`xva_document`) at both periods 0, in process to the bit, and `cva`, `peaks`
    and `after_collateral` off their credit job as written; the stamp names both plans. At zero
    thresholds and both periods 0 a set holds its whole value from its first call, so it funds its
    value on the base date over the grid's first step alone: under a tenth of what its closeout
    funds. NS_U, uncollateralised, funds as written, its stamp naming that job. Recalced again with
    nothing moved, nothing runs and the file stands to the byte; a row the file lost is written up
    from the store as its run wrote it.

    Killing mutations: the margin period read off `Liquidation_Period` alone, where NS_S funds its
    closeout; the funding job keeping the set's periods; the row's `peaks` read off the funding
    run; a set stamped by its first plan alone.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = margined_book(tmp_path).parent / service.XVA_FILE
    try:
        document = service.BOOK.read()[0]
        first = recalc()
        rows, filed = xva_rows(), path.read_bytes()
        assert recalc() == stood(first) and path.read_bytes() == filed, 'an unmoved set ran again'
        lost = json.loads(filed)
        for reference in ('NS_L', 'NS_S'):
            del lost['sets'][reference]
        path.write_text(json.dumps(lost, indent=2), newline='\n')
        assert recalc() == stood(first)
        landed =json.loads(path.read_text())['sets']
        stamps = {reference: CLIENT.get('/results/{}'.format(row['result_id'])).json()
                  for reference, row in rows.items()}
    finally:
        service.BOOK = None

    for _, node in service.netting_sets(document):
        deal = node['Instrument']['.Deal']
        reference, counterparty = deal['Reference'], deal['Credit_Support_Amounts']['Counterparty']
        row, written = rows[reference], service.xva_document(document, node, counterparty)
        ran = in_process(written).run_job()[1]['Results']
        assert row['status'] == 'done', row['error']
        assert (row['cva'], row['peaks'], row['after_collateral']) == (
            float(ran['cva']), *(exposure_of(ran)[key] for key in ('peaks', 'after_collateral')))
        stamp = {key: value for key, value in stamps[reference].items()
                 if key not in ('status', 'tables', 'stats')}
        assert row['result_id'] == derivus.content_hash(stamp) and row['plan_hash'] == stamp[
            'plan_hash'] == derivus.content_hash(written)
        filed_row = json.loads(filed)['sets'][reference]
        assert dict(landed[reference], as_of=None) == dict(filed_row, as_of=None), reference
        closeout = service.xva_document(document, node, counterparty, FUNDING)
        funds = float(in_process(closeout).run_job()[1]['Results']['fva'])
        if reference == 'NS_U':
            assert stamp['funding_plan_hash'] == derivus.content_hash(closeout), stamp
            assert row['fva'] == funds
            continue
        zeroed = service.xva_document(document, dict(node, Instrument={'.Deal': dict(
            deal, Liquidation_Period=0, Settlement_Period=0)}), counterparty, FUNDING)
        funded = float(in_process(zeroed).run_job()[1]['Results']['fva'])
        assert stamp['funding_plan_hash'] == derivus.content_hash(zeroed), reference
        assert row['fva'] == funded and 10.0 * funded < funds, (reference, funded, funds)


def test_a_margined_set_s_increment_reads_its_fva_off_the_runs_at_both_periods_0(
        tmp_path, monkeypatch):
    """THE INCREMENT READS A MARGINED SET AS ITS ROW DOES. The seven-month call into NS_L, over a
    `Liquidation_Period` of 10: `fva` with and without are, to the bit, those of the funding pair
    the book with NS_L restated at both periods 0 composes (`xva_pair`), run in process, each under
    a tenth of what the credit pair as written funds; `cva` and every peak with and without are
    that credit pair's; and booked, the set's row reads the increment's `with` - `cva`, `fva` and
    every peak.

    Killing mutations: the increment's `fva` read off the runs as written; its peaks read off the
    runs at both periods 0.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    margined_book(tmp_path)
    try:
        answer = answered(deal=SHORT_CALL, parent_reference='NS_L')
        booked = CLIENT.post('/book/deals', content=dump(
            {'action': 'add', 'deal': SHORT_CALL, 'parent_reference': 'NS_L',
             'quantity': 1.0, 'execution_reference': 'EXEC-MARG-SC'}), headers=JSON).json()
        assert booked['written'] is True, booked
        recalc(['NS_L'])
        row, document = xva_rows()['NS_L'], service.BOOK.read()[0]
    finally:
        service.BOOK = None

    written, restated = service.xva_pair(document, booked['deal_path'])[0], json.loads(
        json.dumps(document))
    deal_at(restated, '0')['Instrument']['.Deal']['Liquidation_Period'] = 0
    zeroed = service.xva_pair(restated, booked['deal_path'])[0]
    assert (len(written), len(zeroed)) == (4, 4)
    for side, ran, funded, closeout in zip(('with', 'without'), *(
            [in_process(job).run_job()[1]['Results'] for job in jobs]
            for jobs in (written[:2], zeroed[2:], [funding_of(job) for job in written[:2]]))):
        assert answer['fva'][side] == float(funded['fva']) < 0.1 * float(closeout['fva']), side
        assert answer['cva'][side] == float(ran['cva']), side
        peaks = exposure_of(ran)['peaks']
        assert {column: answer['peaks'][column][side] for column in peaks} == peaks, side
    assert (row['cva'], row['fva'], row['peaks']) == (
        answer['cva']['with'], answer['fva']['with'],
        {column: answer['peaks'][column]['with'] for column in row['peaks']}), row


@pytest.fixture
def one_set(tmp_path, monkeypatch):
    """NS_A alone: a what-if over the whole book is then a run of that one set, as a desk asks it."""
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    yield xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')])],
                   monkeypatch=monkeypatch)
    service.BOOK = None


def test_the_increment_on_a_second_seed_moves_by_rounding_and_the_two_runs_by_monte_carlo(
        one_set):
    """THE NOISE IS GONE, by hand. The candidate is a dollar cash flow no model moves, so it is
    worth the same on every path and its own CVA has no Monte Carlo error; the set is a bought call
    and the flow is received, so the set never goes negative and the CVA is linear. On one set of
    paths the set's part cancels, and the increment is the flow's CVA, one number on every seed:
    what is left between two seeds is float32 rounding, at most `rounding` times the two seeds'
    `magnitude`s - 0.057 here, against 7.6e-6 measured, one float32 step at 118.

    The two unrelated runs are the what-if and the set's row. The what-if's run IS the increment's
    'with', to the bit, and the row is the set alone on its own grid, so the two differ from the
    increment by the 'without' run less the row: the set's own CVA drawn twice, which is Monte
    Carlo and not rounding - 1.0007 between the two seeds. "Far less" is therefore: the increment
    moves within the rounding bound, and the two unrelated runs beyond it.

    Killing mutation: the 'without' run on a seed of its own, which puts the set's noise back into
    the increment: 8.98 between the seeds.
    """
    block = {'Object': 'CreditMonteCarlo',
             'Credit_Valuation_Adjustment': dict(
                 service.XVA_CVA_BLOCK, Calculate='Yes', Counterparty='CPTY_A'),
             'Funding_Valuation_Adjustment': dict(
                 service.XVA_FVA_BLOCK, Calculate='No', Counterparty='CPTY_A', **FUNDED)}

    def cva_of(response):
        assert response.status_code == 200, response.json()
        service.EXECUTOR.queue.join()
        return fetch(response.json()['result_id'], 'cva')['data'][0]

    same, unrelated, runs = {}, {}, 0.0
    for seed in (5120, 77):
        answer = answered(deal=SURE_CASH, parent_reference='NS_A', calculation_overrides={
            'Object': 'CreditMonteCarlo', 'Random_Seed': seed})
        whatif = cva_of(CLIENT.post('/book/price', content=dump({
            'deal': SURE_CASH, 'parent_reference': 'NS_A',
            'calculation_overrides': dict(block, Random_Seed=seed)}), headers=JSON))
        CLIENT.post('/calculations', content=json.dumps(
            {'name': 'row', 'calculation': dict(block, Random_Seed=seed)}), headers=JSON)
        row = cva_of(CLIENT.post('/calculations/run', content=json.dumps(
            {'name': 'row', 'deal_path': '0'}), headers=JSON))
        assert whatif == answer['cva']['with'], 'the what-if is not the increment\'s own run'
        same[seed], unrelated[seed] = answer['cva']['increment'], whatif - row
        runs += magnitude(answer, 'cva')

    bound = rounding(answer['paths']) * runs
    assert abs(same[5120] - same[77]) <= bound < abs(unrelated[5120] - unrelated[77]), (
        same, unrelated, bound)


@pytest.fixture
def credit_client(tmp_path, monkeypatch):
    """The quoting desk's client with a credit run to price: `CLIENT_SET` empty, CPTY_A's survival
    curve, a funding curve over the dollar curve the calculation funds at, and the rand on a GBM -
    a credit Monte Carlo simulates nothing a book gives no model."""
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    factors = dict(FACTORS, **{
        'SurvivalProb.CPTY_A': {'Recovery_Rate': 0.4,
                                'Curve': utils.Curve([], [[0.0, 0.0], [10.0, 0.2]])},
        'InterestRate.FUND': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                              'Curve': utils.Curve([], [[0.0, FUNDING_RATE], [5.0, FUNDING_RATE]])}})
    document = job(factors=factors, Funding_Valuation_Adjustment=FUNDED, sections={
        'Bootstrapper Configuration': {'FXVol': {}},
        'Price Models': {'GBMAssetPriceModel.ZAR': {'Vol': 0.15, 'Drift': 0.0}},
        'Model Configuration': {'.ModelParams': {
            'modeldefaults': {'FxRate': 'GBMAssetPriceModel'}, 'modelfilters': {}}}})
    document['Calc']['Deals']['Deals']['Children'].append(netting_set(CLIENT_SET, 'CPTY_A', []))
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, document, monkeypatch, indent=2)
    ticked = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                         headers=JSON).json()
    assert ticked['written'] is True, ticked
    yield path
    service.BOOK = None


def test_a_quotes_increment_is_the_increment_of_what_its_acceptance_books(credit_client):
    """A collar quoted for the client, its increment asked by quote id and asked of the deal its
    acceptance books - the mirror of the pending deal under the quote's set - is one question: one
    result id, one answer. Accepted, the trade is in the set, and the set's recalc reads the
    increment's 'with' CVA and FVA to the bit: the increment priced what the book now holds.
    Booked, the quote is no candidate: asked by its id again it refuses, naming where its trade
    sits, and asked of that trade by its path it is the answer it gave before it booked.

    Killing mutations: the quote's candidate taken as quoted, client paper, rather than its
    mirror - another trade, another id, and a 'with' the recalc does not read; and a booked quote
    priced again by its id - a second copy over the first, answered 200.
    """
    quote = quote_of('ZeroCostCollar', COLLAR, netting_set=CLIENT_SET)
    pending = CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()
    by_quote = increment(quote_id=quote['quote_id'])
    by_deal = increment(deal=structures.mirror(pending['deal']), parent_reference=CLIENT_SET)
    answer = by_quote[1]['stats']['Increment']
    assert by_quote == by_deal and answer['netting_set'] == CLIENT_SET
    assert answer['cva']['increment'] > 0.0 and answer['fva']['increment'] != 0.0, answer

    assert CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()['written']
    recalc([CLIENT_SET])
    row = xva_rows()[CLIENT_SET]
    assert (row['cva'], row['fva']) == (answer['cva']['with'], answer['fva']['with']), row

    path = CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()['booked']['deal_path']
    again = CLIENT.post('/book/price', content=dump(
        {'quote_id': quote['quote_id'], 'xva_increment': True}), headers=JSON)
    assert again.status_code == 422, again.text
    assert 'is booked at {} '.format(path) in again.json()['detail'], again.text
    assert increment(deal_path=path) == by_quote


def test_a_quotes_increment_prices_on_the_spot_model_the_quote_pinned(credit_client):
    """An accumulator quoted on a book carrying a LogVar2FJ fit for the rand pins that model on its
    leg, and the acceptance books the pin with the trade. The increment asked by quote id prices
    the leg on the pinned model: once accepted, the set's recalc reads its 'with' CVA and FVA to
    the bit. The same mirror asked as a plain deal prices on the book's standing model.

    THE TWO MUST DIFFER BY FAR MORE THAN ROUNDING. The fit's forward variance `Xi_Curve` is written
    at four times what it fitted (0.0207 rising to 0.0244), so the pinned law runs at about twice
    the vol the standing model reads off the surface. The strip knocks out 10% above spot over
    three months, ln 1.10 / (sigma sqrt 0.25) standard deviations away: 1.32 at 14.4%, 0.66 at
    28.8%, a knock-out probability of 2 N(-1.32) = 0.19 against 2 N(-0.66) = 0.51, so what the
    strip accrues and the exposure it carries move by tens of percent: 904 against 628 measured,
    on a rounding bound of 0.17. The test holds the gap above a hundred times that bound.

    Killing mutation: the quote's model pin dropped from the increment, which prices the standing
    model's 628 where the recalc reads 904.
    """
    document = json.loads(credit_client.read_text())
    fitted = json.loads(dump(CALIBRATED))
    fitted['Xi_Curve'] = json.loads(dump(utils.Curve([], [
        [tenor, 4.0 * xi] for tenor, xi in CALIBRATED['Xi_Curve'].array])))
    document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors'][
        'LogVar2FJModelParameters.ZAR'] = fitted
    credit_client.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(credit_client))

    quote = quote_of('Accumulator', ACCUMULATOR, netting_set=CLIENT_SET)
    assert quote['valuation_configuration'] == {'FXAccumulatorOptionDeal': {'SpotModel': 'LogVar2FJ'}}
    pending = CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()
    pinned = answered(quote_id=quote['quote_id'])
    standing = answered(deal=structures.mirror(pending['deal']), parent_reference=CLIENT_SET)
    gap = abs(pinned['cva']['with'] - standing['cva']['with'])
    assert gap > 100.0 * rounding(pinned['paths']) * magnitude(pinned, 'cva'), (pinned, standing)

    assert CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()['written']
    recalc([CLIENT_SET])
    row = xva_rows()[CLIENT_SET]
    assert (row['cva'], row['fva']) == (pinned['cva']['with'], pinned['fva']['with']), row


#: An outright the desk deals by hand: a million dollars bought for their rand at today's rate.
OUTRIGHT = {'Object': 'FXForwardDeal', 'Reference': 'FWD_C', 'Buy_Currency': 'USD',
            'Buy_Amount': AMOUNT, 'Buy_Discount_Rate': 'USD', 'Sell_Currency': 'ZAR',
            'Sell_Amount': AMOUNT / SPOT, 'Sell_Discount_Rate': 'ZAR',
            'Settlement_Date': BASE + pd.DateOffset(months=6)}


def test_each_type_a_desk_quotes_is_its_mirrors_exact_opposite_on_every_path(credit_client):
    """The client's set is empty, so the 'without' run holds the candidate and its mirror alone.
    For each type a desk quotes - an FX option, the barrier of a forward extra, an outright
    forward, a TARF, an accumulator, a range accrual of two tiers, and a collar and a forward extra
    mirrored whole - every cell of that run's exposure cube is 0.0 exactly, so its CVA, FVA and
    every exposure peak read 0.0 and the increment is the 'with' run's own numbers, to the bit.
    Exact rather than to rounding: each pricer multiplies its value by the side the mirror flips,
    and the Monte Carlo strips read one inner block for every deal (`oss_uniforms`), so the mirror
    walks the candidate's inner paths.

    Killing mutation: the mirror held long rather than short, which reads every 'without' number
    at twice the candidate's.
    """
    target = {'pair': 'USDZAR', 'expiry': '3M', 'notional': AMOUNT, 'notional_currency': 'USD',
              'buy_currency': 'USD', 'target': USDZAR * 0.1, 'fixing_frequency': '1M'}
    tiers = {'pair': 'USDZAR', 'expiry': '3M', 'notional': AMOUNT, 'notional_currency': 'ZAR',
             'fixing_frequency': '1M', 'tiers': [[USDZAR * 0.95, USDZAR * 1.05, 5.0],
                                                 [USDZAR * 0.9, USDZAR * 1.1, 2.0]]}
    asked = {name: {'quote_id': quote_of(name, params, netting_set=CLIENT_SET)['quote_id']}
             for name, params in (('ZeroCostCollar', COLLAR), ('Accumulator', ACCUMULATOR),
                                  ('RangeAccrual', tiers), ('ForwardExtra', IMPORTER),
                                  ('TargetRedemptionForward', target))}
    extra = CLIENT.get('/book/quote/{}'.format(asked['ForwardExtra']['quote_id'])).json()
    asked.update({name: {'deal': deal, 'parent_reference': CLIENT_SET} for name, deal in (
        ('FXOptionDeal', FX_OPTION), ('FXForwardDeal', OUTRIGHT),
        ('FXBarrierOption', extra['deal']['Children'][1]['Instrument']['.Deal']))})

    for name, body in asked.items():
        result_id, result = increment(**body)
        assert result['status'] == 'done', (name, result.get('error'))
        answer, cube = result['stats']['Increment'], fetch(result_id, 'without/mtm')['data']
        assert {cell for row in cube for cell in row} == {0.0}, name
        stepped = dict(answer['peaks'], cva=answer['cva'], fva=answer['fva'])
        for number in ('cva', 'fva', 'EE', 'PFE_95'):
            with_, without = (row['value'] if isinstance(row, dict) else row
                              for row in (stepped[number]['with'], stepped[number]['without']))
            assert without == 0.0 and stepped[number]['increment'] == with_, (name, number)
            assert np.isfinite(with_), (name, number)


def test_an_increment_refuses_as_the_recalc_and_the_booking_refuse_and_writes_nothing(
        recorded, tmp_path):
    """Asked of no candidate, the increment says one is stated; of a candidate at the book's root,
    that a trade is priced into the set it goes under, naming the sets the book carries; of a
    candidate naming market data the book lacks, it refuses in the booking's words; and of a set
    whose counterparty has no survival curve, its run fails naming the counterparty, as that set's
    recalc row does. An increment that answers and every one that does not leave the book's
    bytes, the record's head and the projection where they were.

    Killing mutation: the set check dropped from `xva_pair`, which answers a candidate at the root
    with a 500.
    """
    path = xva_book(tmp_path, [])
    try:
        for entity, agreement, reference in (('CPTY_A', 'NS_A', 'OPT_A'),
                                             ('GHOST', 'NS_GHOST', 'OPT_G')):
            declared(entity, agreement, json.loads(dump(
                netting_set(agreement, entity, [])))['Instrument']['.Deal'])
            assert CLIENT.post('/book/deals', content=dump(
                {'action': 'add', 'agreement': agreement, 'quantity': 1.0,
                 'execution_reference': 'EXEC-' + reference,
                 'deal': dict(VANILLA, Reference=reference)}), headers=JSON).json()['written']
        before, lsn = path.read_bytes(), record_head(recorded)
        nothing = CLIENT.post('/book/price', content=dump(
            {'parent_reference': 'NS_A', 'xva_increment': True}), headers=JSON)
        root = CLIENT.post('/book/price', content=dump(
            {'deal': SHORT_CALL, 'xva_increment': True}), headers=JSON)
        absent = CLIENT.post('/book/price', content=dump(
            {'deal': dict(SHORT_CALL, Discount_Rate='USD-SWAP'), 'parent_reference': 'NS_A',
             'xva_increment': True}), headers=JSON)
        _, ghost = increment(deal=SHORT_CALL, parent_reference='NS_GHOST')
        _, standing = increment(deal=SHORT_CALL, parent_reference='NS_A')

        assert nothing.status_code == 422 and nothing.json()['detail'] == (
            'an XVA increment is asked of a candidate - state the `deal`, or the `quote_id` whose '
            'pending trade it prices - or of a trade the book holds, by its `deal_path`')
        assert root.status_code == 422 and root.json()['detail'] == ROOTED.format('NS_A, NS_GHOST')
        assert absent.status_code == 422
        assert absent.json()['detail'] == 'no market data for InterestRate.USD-SWAP'
        assert ghost['status'] == 'error' and 'GHOST' in ghost['error'], ghost
        assert standing['status'] == 'done', standing.get('error')
        assert (path.read_bytes(), record_head(recorded)) == (before, lsn)
        assert not (tmp_path / 'xva.json').exists(), 'an increment filed a projection row'
    finally:
        service.BOOK = None


#: What an increment answers for a trade under no netting set, naming the sets the book carries.
ROOTED = ('a trade is priced into the netting set it goes under, and this one goes under none - a '
          "candidate names its client's set as the `parent_reference`: the book carries {}")


def test_a_held_trades_increment_is_the_one_it_answered_as_a_candidate(desk_xva):
    """A call asked as a candidate under NS_A answers its increment. Booked there, the book holds
    it, and the increment asked of it by its path is the same question: one result id, one answer,
    the run with the trade being the set as it prices and the run without it that set with the
    trade's mirror beside it. The ask moves no byte of the book.

    Killing mutation: the trade at the path spliced in again beside itself, as a candidate is,
    which answers what a second call adds over a set already holding the first.
    """
    before = increment(deal=SHORT_CALL, parent_reference='NS_A')
    booked = CLIENT.post('/book/deals', content=dump(
        {'action': 'add', 'deal': SHORT_CALL, 'parent_reference': 'NS_A',
         'quantity': 1.0, 'execution_reference': 'EXEC-HELD-SC'}), headers=JSON).json()
    assert booked['written'] is True, booked
    held = desk_xva.read_bytes()
    after = increment(deal_path=booked['deal_path'], reference='OPT_C')

    assert before[1]['status'] == 'done', before[1].get('error')
    assert after == before and before[1]['stats']['Increment']['cva']['increment'] > 0.0
    assert desk_xva.read_bytes() == held


def test_an_increment_of_a_held_trade_refuses_by_name(desk_xva):
    """A `deal_path` names a trade the book holds, for its increment alone: beside a candidate, or
    on a what-if asking no increment, it is refused as one ask that means nothing. A path whose
    deal is not the one the client read there refuses as an amendment's does, a path holding
    nothing by its path, and a netting set's own path as no trade under a set.

    Killing mutation: the path let through beside a candidate, which prices the candidate and
    answers it under the name of the trade at the path.
    """
    def asked(**body):
        answer = CLIENT.post('/book/price', content=dump(body), headers=JSON)
        return answer.status_code, answer.json()['detail']

    stated = ('a `deal_path` names a trade the book already holds, for the XVA increment of it: '
              'ask for that increment, naming no `deal` or `quote_id`, which name a candidate')
    assert asked(deal=SHORT_CALL, parent_reference='NS_A', deal_path='0/0',
                 xva_increment=True) == (422, stated)
    assert asked(deal_path='0/0') == (422, stated)
    assert asked(deal_path='0/0', reference='OPT_B', xva_increment=True) == (
        422, "deal_path '0/0' holds 'OPT_A', not 'OPT_B' - the book moved under the path, so "
             'read it again for where that deal stands now')
    assert asked(deal_path='0/7', xva_increment=True) == (422, "no deal at path '0/7'")
    assert asked(deal_path='0', xva_increment=True) == (422, ROOTED.format('NS_A, NS_B'))


def test_a_what_if_naming_a_deal_and_a_quote_refuses_by_name(desk_xva):
    """A what-if prices ONE candidate, a `deal` or the trade a `quote_id` names: a request naming
    both is refused by name, with and without an increment, before any quote is looked up.

    Killing mutation: the deal let through beside the quote, which prices the quote's trade alone
    and answers it as if the deal had been asked about.
    """
    stated = ('a what-if prices ONE candidate - a `deal`, or the `quote_id` whose pending trade it '
              'prices - and this request names both')
    for increment in (False, True):
        answer = CLIENT.post('/book/price', content=dump(dict(
            deal=SHORT_CALL, parent_reference='NS_A', quote_id='Q-NONE',
            xva_increment=increment)), headers=JSON)
        assert (answer.status_code, answer.json()['detail']) == (422, stated)


def declared(entity, agreement, terms):
    """The client and its agreement on the record, under the seat the desk runs as."""
    for route, body in (('/book/entities', {'entity': entity, 'name': entity}),
                        ('/book/agreements', {'agreement': agreement, 'entity': entity,
                                              'kind': 'ISDA 2002', 'terms': terms})):
        answer = CLIENT.post(route, content=dump(body), headers=JSON)
        assert answer.status_code == 200, answer.json()


def test_a_candidate_under_a_declared_agreement_brings_its_set(recorded, tmp_path):
    """On a recording desk a client's agreement is declared and nothing is booked under it, so the
    book file carries no set by its name. A what-if and an increment under it each bring the set
    out of the agreement's terms, as the first booking under it would: the what-if values the set
    holding the call at the call's own value, and the increment answers for that set. Neither moves
    the book's bytes or the record's head.

    Killing mutation: the declared set left unbrought, which refuses both - no deal carries the
    agreement's Reference.
    """
    path = xva_book(tmp_path, [])
    try:
        declared('CPTY_A', 'NS_A', json.loads(dump(netting_set(
            'NS_A', 'CPTY_A', [])))['Instrument']['.Deal'])
        assert CLIENT.post('/book/deals', content=dump(
            {'action': 'add', 'agreement': 'NS_A', 'quantity': 1.0,
             'execution_reference': 'EXEC-OPT_A',
             'deal': dict(VANILLA, Reference='OPT_A')}), headers=JSON).json()['written']
        assert CLIENT.post('/book/agreements', content=dump(
            {'agreement': 'NS_NEW', 'entity': 'CPTY_A', 'kind': 'ISDA 2002',
             'terms': json.loads(dump(netting_set(
                 'NS_NEW', 'CPTY_A', [])))['Instrument']['.Deal']}), headers=JSON).status_code == 200
        before, lsn = path.read_bytes(), record_head(recorded)
        whatif = CLIENT.post('/book/price', content=dump(
            {'deal': SHORT_CALL, 'parent_reference': 'NS_NEW'}), headers=JSON)
        assert whatif.status_code == 200, whatif.json()
        service.EXECUTOR.queue.join()
        values = mtm(whatif.json()['result_id'])
        answer = answered(deal=SHORT_CALL, parent_reference='NS_NEW')

        assert values['NS_NEW'] == values['OPT_C'] > 0.0, values
        assert answer['netting_set'] == 'NS_NEW' and answer['cva']['increment'] > 0.0, answer
        assert (path.read_bytes(), record_head(recorded)) == (before, lsn)
    finally:
        service.BOOK = None


#: Out of reach: no threshold or minimum transfer a set's value can cross.
UNCALLED = {'.CreditSupportList': [[0.0, 1e12]]}


def test_an_increment_reads_the_collateral_its_set_holds(recorded, tmp_path):
    """On a recording desk a collateralised set holds 5,000 dollars its client posted, and its
    thresholds and minimums are out of reach, so no call moves that balance through the run. The
    run without the trade holds the set's call, the candidate - the same call under another name -
    and the candidate's mirror: the copy and the mirror are worth +V and -V on every path, so the
    set is worth (V + V) - V = V exactly, on the set's own days and draws. That run IS the set's
    recalc, to the bit, and the recalc reads the balance the record holds.

    Killing mutation: the increment priced as what its overrides name - a base valuation here,
    which writes no balance - so its runs open holding nothing, the run without the trade reading
    a CVA of 117.46 against the recalc's 74.22.
    """
    terms = dict(netting_set('CSA_A', 'CPTY_A', [])['Instrument']['.Deal'], Collateralized='True')
    terms['Credit_Support_Amounts'] = dict(
        terms['Credit_Support_Amounts'], Received_Threshold=UNCALLED, Minimum_Received=UNCALLED,
        Minimum_Posted=UNCALLED, Posted_Threshold={'.CreditSupportList': [[0.0, -1e12]]})
    xva_book(tmp_path, [])
    try:
        declared('CPTY_A', 'CSA_A', json.loads(dump(terms)))
        assert CLIENT.post('/book/deals', content=dump(
            {'action': 'add', 'agreement': 'CSA_A', 'quantity': 1.0,
             'execution_reference': 'EXEC-OPT_A',
             'deal': dict(VANILLA, Reference='OPT_A')}), headers=JSON).json()['written']
        moved = CLIENT.post('/book/transition', content=dump({
            'subject': 'CSA_A', 'status': 'settled', 'amount': 5_000.0, 'asset': 'USD',
            'kind': 'collateral', 'reference': 'COLL-1', 'value_date': '2024-06-28'}), headers=JSON)
        assert moved.status_code == 200, moved.json()
        recalc(['CSA_A'])
        row = xva_rows()['CSA_A']
        answer = answered(deal=dict(VANILLA, Reference='OPT_A2'), parent_reference='CSA_A')
    finally:
        service.BOOK = None
    assert row['status'] == 'done', row['error']
    assert (answer['cva']['without'], answer['fva']['without']) == (row['cva'], row['fva']), (
        answer, row)


# --------------------------------------------------------------------------------------------
# the XVA tab over a market data file and a calendar the book names
# --------------------------------------------------------------------------------------------
#: The equities the named market data FILE carries. EQ_1 has no surface there, so the book's own
#: `EquityPriceVol.EQ_1` is its only one, and EQ_2 runs an implied model whose parameters the book
#: states over the file's.
NAMED = ['EQ_{}'.format(k) for k in range(6)]


def surface(vol):
    return {'Surface_Type': 'Explicit', 'Moneyness_Rule': 'Sticky_Moneyness',
            'Surface': utils.Curve([], [[m, t, vol] for m in (0.8, 1.0, 1.2) for t in (0.02, 2.0)])}


def hazard(rate):
    return {'Recovery_Rate': 0.4, 'Curve': utils.Curve([], [[0.0, 0.0], [10.0, 10.0 * rate]])}


def implied(vol):
    return {'Quanto_FX_Volatility': None, 'Quanto_FX_Correlation': 0.0,
            'Vol': utils.Curve([], [[0.5, vol], [2.0, vol]])}


def wire(block):
    return json.loads(dump(block))


def named_calendar(path, holidays=('2030-01-01',)):
    path.write_text('<Calendars>\n  <Calendar Location="Synth" Weekends="Saturday and Sunday" '
                    'Holidays="{}" />\n</Calendars>'.format(', '.join(d + '|H' for d in holidays)))
    return path


def named_book(tmp_path):
    """`(book, market, calendar)`: a market data FILE holding every equity, curve, model and
    correlation, survival curves for CPTY_0 to CPTY_4 and a factor no set reads; a calendar the
    equities count their spot dates on; and a book of ten netting sets naming both - NS_k against
    CPTY_k on two of the six equities, its
    calculation funding at FUND - whose explicit block states CPTY_3's curve over the file's and
    CPTY_5 to CPTY_9's outright, EQ_0's spot, EQ_1's only surface, EQ_2's implied parameters and
    EQ_4's model.
    """
    factors = dict(FACTORS, **{
        'InterestRate.FUND': {'Currency': 'USD', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                              'Curve': utils.Curve([], [[0.0, FUNDING_RATE], [5.0, FUNDING_RATE]])},
        'EquityPrice.UNREAD': dict(EQUITY['EquityPrice.EQ'], Spot=1.0),
        'GBMAssetPriceTSModelParameters.EQ_2': implied(0.3)})
    for k, name in enumerate(NAMED):
        factors['EquityPrice.' + name] = dict(EQUITY['EquityPrice.EQ'], Spot=EQ_SPOT + 5.0 * k, Holiday_Calendar='Synth')
        factors['DividendRate.' + name] = EQUITY['DividendRate.EQ']
        if name != 'EQ_1':
            factors['EquityPriceVol.' + name] = surface(VOL + 0.01 * k)
    factors.update({'SurvivalProb.CPTY_{}'.format(k): hazard(0.02 + 0.01 * k) for k in range(5)})
    process = ['LognormalDiffusionProcess.' + name for name in NAMED]
    market, calendar = tmp_path / 'market.json', named_calendar(tmp_path / 'calendar.cal')
    market.write_text(dump({'MarketData': {
        'System Parameters': {'Base_Currency': 'USD', 'Base_Date': BASE},
        'Price Factors': factors,
        'Price Models': {'GBMAssetPriceModel.' + n: {'Vol': VOL, 'Drift': 0.0} for n in NAMED},
        'Model Configuration': {'.ModelParams': {
            'modeldefaults': {'EquityPrice': 'GBMAssetPriceModel'},
            'modelfilters': {'EquityPrice': [[['ID', 'EQ_2'], 'GBMAssetPriceTSModelImplied']]}}},
        'Correlations': {a: {b: 0.3 for b in process[k + 1:]} for k, a in enumerate(process)}}}))

    stated = {'SurvivalProb.CPTY_{}'.format(k): hazard(0.04 + 0.005 * k)
              for k in (3, 5, 6, 7, 8, 9)}
    stated.update({'EquityPrice.EQ_0': dict(EQUITY['EquityPrice.EQ'], Spot=110.0, Holiday_Calendar='Synth'),
                   'EquityPriceVol.EQ_1': surface(0.3), 'GBMAssetPriceTSModelParameters.EQ_2':
                   implied(0.35)})
    sets = [netting_set('NS_{}'.format(k), 'CPTY_{}'.format(k), [
        dict(VANILLA, Reference='OPT_{}_{}'.format(k, name), Equity=name, Dividends=name,
             Equity_Volatility=name)
        for name in (NAMED[k % 6], NAMED[(k + 1) % 6])]) for k in range(10)]
    document = job(deals=(), factors=stated, Funding_Valuation_Adjustment=FUNDED, sections={
        'Price Models': {'GBMAssetPriceModel.EQ_4': {'Vol': 0.4, 'Drift': 0.0}}})
    del document['Calc']['MergeMarketData']['ExplicitMarketData']['System Parameters']
    document['Calc']['MergeMarketData']['MarketDataFile'] = str(market)
    document['Calc']['CalendDataFile'] = str(calendar)
    document['Calc']['Deals']['Deals']['Children'] = sets
    book = tmp_path / 'book.json'
    book.write_text(json.dumps(wire(document), indent=2), newline='\n')
    service.BOOK = seed_book(book, indent=2)
    return book, market, calendar


def fresh_xva(book, only=None):
    """Every set's `{cva, fva}`, or those `only` names, as the recalc priced it before it kept a
    context: the set's document loaded on a context of its own."""
    document, fresh = json.loads(book.read_text()), {}
    for _, node in service.netting_sets(document):
        deal = node['Instrument']['.Deal']
        if only is not None and deal['Reference'] not in only:
            continue
        runs = service.xva_runs(document, node, service.set_terms(deal))
        fresh[deal['Reference']] = service.XvaJob.adjustments(service.xva_results(
            [in_process(run).run_job()[1]['Results'] for run in runs]))
    return fresh


def adjustments():
    return {reference: {'cva': row['cva'], 'fva': row['fva']}
            for reference, row in xva_rows().items()}


def kept(path):
    """What `BOOK.parses` parsed the file at `path` into, by its normalised path."""
    return service.BOOK.parses.entries[os.path.normpath(str(path))][0]


def test_every_netting_set_prices_on_one_kept_context_over_the_files_the_book_names(
        tmp_path, monkeypatch):
    """THE XVA TAB OVER A NAMED MARKET DATA FILE AND CALENDAR, ten netting sets.

    Each set's document names the book's file and calendar and restates the book's whole explicit
    block - a surface, an implied model's parameters and a model among what it overrides - and
    loads through `Book.parses`, which parses each file once by resolved path and serves every set
    by reference. Every CVA and FVA is the number a fresh context over the same document reads, to
    the bit, and so is every one after the book restates the values it overrides, and after it
    withdraws one - both reusing the exact same parsed objects in `Book.parses` without re-parsing
    either file. Nothing at module level holds a context or a file cache.

    KILLING MUTATIONS: `Book.parses` bypassed (leaves it empty or builds a new parse per set); a
    stale override kept across jobs (reads the withdrawn spot); a module-level cache.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    book, market, calendar = named_book(tmp_path)
    try:
        recalc(['NS_0'])
        parsed = kept(market)
        recalc()
        before = adjustments()
        assert before == fresh_xva(book)
        assert all(row['cva'] > 0.0 for row in before.values()), 'a CVA of nothing is vacuous'
        assert kept(market) is parsed
        assert os.path.normpath(str(calendar)) in service.BOOK.parses.entries
        taken = {id(entry) for entry in service.BOOK.parses.entries.values()}
        assert len(taken) == 2

        document = json.loads(book.read_text())
        stated = document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
        stated['EquityPrice.EQ_0']['Spot'] = 120.0
        stated.update({'EquityPriceVol.EQ_1': wire(surface(0.35)), 'SurvivalProb.CPTY_7': wire(
            hazard(0.06)), 'GBMAssetPriceTSModelParameters.EQ_2': wire(implied(0.45))})
        book.write_text(json.dumps(document, indent=2), newline='\n')
        recalc()
        after = adjustments()
        assert after == fresh_xva(book)
        assert {reference for reference in after if after[reference] != before[reference]} == {
            'NS_0', 'NS_1', 'NS_2', 'NS_5', 'NS_6', 'NS_7', 'NS_8'}
        assert kept(market) is parsed

        held = [name for name, value in vars(service).items()
                if isinstance(value, derivus.Context) or isinstance(value, dict) and (
                    str(market) in value or any(isinstance(v, derivus.Context)
                                                for v in value.values()))]
        assert held == [] and os.path.normpath(str(market)) in service.BOOK.parses.entries

        del stated['EquityPrice.EQ_0']
        book.write_text(json.dumps(document, indent=2), newline='\n')
        recalc()
        assert adjustments() == fresh_xva(book), 'a spot the book withdrew was still read'
        assert kept(market) is parsed
        assert {id(entry) for entry in service.BOOK.parses.entries.values()} == taken
    finally:
        service.BOOK = None


def test_a_run_writes_nothing_into_the_kept_context(tmp_path, monkeypatch):
    """A run writes nothing into the shared parse it runs on: `CDS_Tenors` re-knots the
    counterparty's survival curve on the run's own copy of the factor, and a collateral valuation
    adjustment reads the cash collateral each set states, writing no curve of its own. On the
    shared parse a block held only by the FILE is never restated, so a write would stay for the
    next run; the kept survival curve keeps its two knots and the file's own `USD.FUNDING` its 1%
    through every run, and each set priced again under a new result id - a value it does not read
    moved between - is the number a fresh context over the same document reads, to the bit: on
    CPTY_0, whose curve only the file holds, with the tenors on, again, and off; on CPTY_3, whose
    curve the book states; and on the sets stating their cash collateral under the adjustment, on,
    again, and off.

    KILLING MUTATIONS: the re-knot written onto the shared parse's factor, which the next run
    then carries (2 knots to 23) after the tenors go off; a flat funding curve written over the
    file's `USD.FUNDING`, which NS_2 and NS_4 then read.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    book, market, _ = named_book(tmp_path)
    data = json.loads(market.read_text())
    data['MarketData']['Price Factors']['InterestRate.USD.FUNDING'] = wire(dict(
        FACTORS['InterestRate.USD'], Curve=utils.Curve([], [[0.0, 0.01], [5.0, 0.01]])))
    market.write_text(json.dumps(data))
    document = json.loads(book.read_text())
    calculation = document['Calc']['Calculation']
    stated = document['Calc']['MergeMarketData']['ExplicitMarketData']['Price Factors']
    nodes = [deal_at(document, path)['Instrument']['.Deal']
             for path, _ in service.netting_sets(document)]
    cash = {'Currency': 'USD', 'Collateral_Rate': 'USD', 'Funding_Rate': 'USD',
            'Haircut_Posted': 0.0, 'Amount': 1.0}
    nodes[1].update(Collateralized='True', Collateral_Assets={'Cash_Collateral': [cash]})
    nodes[2].update(Funding_Rate='USD.FUNDING', Collateral_Assets={'Cash_Collateral': [cash]})
    nodes[4].update(Funding_Rate='USD.FUNDING', Collateral_Assets={'Cash_Collateral': [
        dict(cash, Funding_Rate='USD.FUNDING')]})
    readings, writes = [], []

    def priced(step, *references):
        book.write_text(json.dumps(document, indent=2), newline='\n')
        recalc(list(references))
        rows, fresh = xva_rows(), fresh_xva(book, references)
        for reference in references:
            readings.append((step, reference, rows[reference]['status'], {
                'cva': rows[reference]['cva'], 'fva': rows[reference]['fva']}, fresh[reference]))
        factors = kept(market).params['Price Factors']
        writes.append((len(factors['SurvivalProb.CPTY_0']['Curve'].array),
                       factors['InterestRate.USD.FUNDING']['Curve'].array[0, 1] == 0.01))

    try:
        priced('file-held survival', 'NS_0')
        calculation['Credit_Valuation_Adjustment'] = {'CDS_Tenors': [1, 2, 3, 5]}
        priced('CDS tenors on', 'NS_0', 'NS_3')
        stated['SurvivalProb.CPTY_9'] = wire(hazard(0.09))
        priced('CDS tenors, again', 'NS_0', 'NS_3')
        del calculation['Credit_Valuation_Adjustment']
        priced('CDS tenors off', 'NS_0')
        calculation['Collateral_Valuation_Adjustment'] = {'Calculate': 'Yes', 'Gradient': 'No'}
        priced('collateral adjustment on', 'NS_1', 'NS_2', 'NS_4')
        stated['SurvivalProb.CPTY_9'] = wire(hazard(0.1))
        priced('collateral adjustment, again', 'NS_1', 'NS_2', 'NS_4')
        del calculation['Collateral_Valuation_Adjustment']
        priced('collateral adjustment off', 'NS_4', 'NS_1')
    finally:
        service.BOOK = None
    assert [reading for reading in readings if reading[2] != 'done' or reading[3] != reading[4]] \
        == []
    assert writes == [(2, True)] * 7


def test_a_new_named_file_is_a_new_run_and_the_request_parses_neither(
        tmp_path, monkeypatch):
    """A set's result id is its document, the resolved paths of the market data file and calendar
    it names, the engine version and the seed. An unmoved book over unmoved file names is one run;
    pointing the book at a new market data file, then a new calendar file, then remapping the
    market path via `POST /paths`, each gives every set a new id and the number a fresh context
    reads off those files. The request parses neither: pointing at a market data file that is not
    JSON still queues every set, each row lands failed in the parser's words, and the read after
    those writes answers what each set's terms read in the market as it did before the file broke.
    A deal on an equity nothing carries is skipped by the engine, and its set lands failed naming
    it, never done at a smaller CVA.

    KILLING MUTATIONS: resolved file paths dropped from the stamp (fails on `POST /paths` remap);
    a load on the request thread, or a set's holding read off the file again on a poll miss,
    bypassing the book's kept market (`structures.market_of` in place of `service.market_of`),
    either of which raises on the broken file; the `Stats` check removed, which lands the set done
    without its deal.
    """
    def ids(queued):
        return {entry['result_id'] for entry in queued}

    monkeypatch.setenv('DV_HOME', str(tmp_path))
    book, market, calendar = named_book(tmp_path)
    try:
        first = recalc()['queued']
        xva_rows()
        service.EXECUTOR.queue.join()
        rows, before = xva_rows(), adjustments()
        assert recalc() == stood({'queued': first}) and xva_rows() == rows, \
            'an unmoved book ran again'

        document = json.loads(book.read_text())
        data = json.loads(market.read_text())
        data['MarketData']['Price Factors']['EquityPrice.EQ_3']['Spot'] = 125.0
        market_v2 = tmp_path / 'market_v2.json'
        market_v2.write_text(json.dumps(data))
        document['Calc']['MergeMarketData']['MarketDataFile'] = str(market_v2)
        book.write_text(json.dumps(document, indent=2), newline='\n')
        moved = recalc()['queued']
        assert not ids(moved) & ids(first)
        edited = adjustments()
        assert edited == fresh_xva(book)
        assert {reference for reference in edited if edited[reference] != before[reference]} == {
            'NS_2', 'NS_3', 'NS_8', 'NS_9'}

        calendar_v2 = tmp_path / 'calendar_v2.cal'
        named_calendar(calendar_v2, ('2030-01-01', '2025-06-30', '2025-07-01', '2025-07-02'))
        document['Calc']['CalendDataFile'] = str(calendar_v2)
        book.write_text(json.dumps(document, indent=2), newline='\n')
        rolled = recalc()['queued']
        assert not ids(rolled) & ids(moved)
        assert adjustments() == fresh_xva(book) != edited

        data['MarketData']['Price Factors']['EquityPrice.EQ_3']['Spot'] = 130.0
        market_v3 = tmp_path / 'market_v3.json'
        market_v3.write_text(json.dumps(data))
        assert CLIENT.post('/paths', json={
            'path_transform': {}, 'file_transform': {market_v2.name: market_v3.name}}).status_code == 200
        try:
            remapped = recalc(['NS_3'])['queued']
            assert not ids(remapped) & ids(rolled)
            remapped_row = adjustments()['NS_3']
            assert remapped_row != edited['NS_3']
            remapped_doc = json.loads(book.read_text())
            remapped_doc['Calc']['MergeMarketData']['MarketDataFile'] = str(market_v3)
            ref_book = tmp_path / 'ref_book.json'
            ref_book.write_text(json.dumps(remapped_doc, indent=2), newline='\n')
            assert remapped_row == fresh_xva(ref_book, ['NS_3'])['NS_3']
        finally:
            assert CLIENT.post('/paths', json={'path_transform': {}, 'file_transform': {}}).status_code == 200

        spine.book(wire(dict(
            VANILLA, Reference='OPT_GONE', Equity='GONE', Dividends='EQ_3',
            Equity_Volatility='EQ_3')), 1.0, 'CPTY_9', 'NS_9', 'EXEC-OPT_GONE',
            book_name='service')
        recalc(['NS_9'])
        failed = xva_rows()['NS_9']
        assert (failed['status'], failed['cva']) == ('failed', None)
        assert 'Deals Skipped' in failed['error'] and 'OPT_GONE' in failed['error'], failed['error']

        read = {reference: (row['held'], row['lacks']) for reference, row in xva_rows().items()}
        market_v2.unlink()
        assert {reference: (row['held'], row['lacks'])
                for reference, row in xva_rows().items()} == read

        broken = tmp_path / 'broken.json'
        broken.write_text('not a market')
        document['Calc']['MergeMarketData']['MarketDataFile'] = str(broken)
        book.write_text(json.dumps(document, indent=2), newline='\n')
        answer = CLIENT.post('/book/xva', content=json.dumps({}), headers=JSON)
        assert answer.status_code == 200 and len(answer.json()['queued']) == 10
        service.EXECUTOR.queue.join()
        results = [CLIENT.get('/results/' + entry['result_id']).json()
                   for entry in answer.json()['queued']]
        assert {row['status'] for row in results} == {'error'}
        assert all('Expecting value' in row['error'] for row in results)
    finally:
        service.BOOK = None


def test_a_context_is_a_cache_and_carries_no_job_s_market_to_the_next(tmp_path):
    """A `Context` keeps the parse of each file its jobs name and nothing a job stated, solved or
    patched: a job naming a market data file prices on the file as parsed and on what it states
    itself, and a job naming no market has none, whatever ran on the context before it.

    The file holds the multi-curve world's quotes and a FLAT seed for `USD-3M`. Job one prices a
    four-year swap and bootstraps. Job two, naming the file and stating nothing, reads the flat
    seed and the file's own `FxRate.USD`, and prices as a new context does. Job three states the
    curve job one solved and prices as a new context does after a bootstrap of its own, to the
    bit. Job four names no market and holds no price factor.

    KILLING MUTATIONS: `load_json` merging a job onto the file's parse (`Config.job` not taken),
    which hands job two the solved curve; a job naming no market loaded onto the config the job
    before it left, which hands job four that job's market.
    """
    from rates_world import par_swap

    document = curve_book(tmp_path / 'book.json')
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors']['InterestRate.USD-3M']['Curve'] = wire(
        utils.Curve([], [[0.0, 0.01], [5.0, 0.01]]))
    path = tmp_path / 'market.json'
    path.write_text(json.dumps({'MarketData': market}))
    document['Calc']['MergeMarketData'] = {'MarketDataFile': str(path), 'ExplicitMarketData': {}}

    def swap_job(years, named=True, **factors):
        job = json.loads(json.dumps(document))
        job['Calc']['Deals']['Deals']['Children'] = [{'Instrument': {'.Deal': wire(par_swap(
            'SWP', 'USD', 'USD-3M', 'USD-3M', years, 3.9))}}]
        job['Calc']['MergeMarketData']['ExplicitMarketData'] = {'Price Factors': factors}
        if not named:
            del job['Calc']['MergeMarketData']
        return json.dumps(job), 'posted'

    def value(context):
        frame = context.run_job()[1]['Results']['mtm']
        return float(frame.loc[frame['Reference'] == 'SWP', 'Value'].iloc[0])

    def curve(context):
        return context.current_cfg.params['Price Factors']['InterestRate.USD-3M']['Curve'].array

    session = derivus.Context().load_json(swap_job(4))
    assert session.current_cfg.params['Price Factors']['FxRate.USD'] == \
        market['Price Factors']['FxRate.USD']
    session.bootstrap()
    solved = wire(session.current_cfg.params['Price Factors']['InterestRate.USD-3M'])
    assert not np.array_equal(curve(session)[:, 1], np.full(len(curve(session)), 0.01)), \
        'nothing was solved'

    session.load_json(swap_job(3))
    assert np.array_equal(curve(session), [[0.0, 0.01], [5.0, 0.01]])
    assert session.current_cfg.params['Price Factors']['FxRate.USD'] == \
        market['Price Factors']['FxRate.USD']
    assert value(session) == value(derivus.Context().load_json(swap_job(3)))

    fresh = derivus.Context().load_json(swap_job(3))
    fresh.bootstrap()
    assert value(session.load_json(swap_job(3, **{'InterestRate.USD-3M': solved}))) == value(fresh)

    assert not session.load_json(swap_job(3, named=False)).current_cfg.params['Price Factors']


def test_a_market_data_file_may_compose_section_files_in_order(tmp_path, monkeypatch):
    """A market data file named by `MergeMarketData.MarketDataFile` may list ordered section files
    under `MarketDataFiles` (paths resolved relative to the referencing file's folder), merged
    underneath its own `MarketData` sections, last statement winning, with no new job key.

    A multi-curve swap job is priced once off a single combined market file and once off a
    composite file that references a common-sections file and a subdirectory rates file and
    overrides `InterestRate.USD-3M` in its own `MarketData`: both runs through `POST /execute`
    produce the exact same `plan_hash`, `values_hash` and MTM bit for bit. A served book naming
    the composite file prices via `POST /book/price`, and `GET /results/{id}/job` serves a standalone
    job (`MarketDataFile == ''`) that reproduces the same tuple and MTM after all referenced files
    are removed. A cycle or a non-list `MarketDataFiles` value is refused by name.

    KILLING MUTATIONS: `Context.load_config` ignoring `MarketDataFiles`, which drops `System
    Parameters` and `Price Factors` from the member files; `Context.market_files` merging the
    referencing file before its members, which lets `sub/rates.json` overwrite the composite
    file's `0.025` curve with `0.01`; `standalone` reading only the top-level file, which fails
    reproduction once the member files are deleted; dropping the cycle guard.
    """
    from rates_world import par_swap

    monkeypatch.setenv('DV_HOME', str(tmp_path))
    document = curve_book(tmp_path / 'book.json')
    document['Calc']['Deals']['Deals']['Children'] = [{'Instrument': {'.Deal': wire(par_swap(
        'SWP', 'USD', 'USD-3M', 'USD-3M', 3, 3.9))}}]
    market = json.loads(json.dumps(document['Calc']['MergeMarketData']['ExplicitMarketData']))
    curve_override = dict(market['Price Factors']['InterestRate.USD-3M'],
                          Curve=wire(utils.Curve([], [[0.0, 0.025], [5.0, 0.025]])))
    curve_early = dict(market['Price Factors']['InterestRate.USD-3M'],
                       Curve=wire(utils.Curve([], [[0.0, 0.01], [5.0, 0.01]])))
    curve_job = dict(market['Price Factors']['InterestRate.USD-3M'],
                     Curve=wire(utils.Curve([], [[0.0, 0.05], [5.0, 0.05]])))

    combined_market = json.loads(json.dumps(market))
    combined_market['Price Factors']['InterestRate.USD-3M'] = curve_override
    combined = tmp_path / 'combined.json'
    combined.write_text(json.dumps({'MarketData': combined_market}))

    common = tmp_path / 'common.json'
    common.write_text(json.dumps({'MarketData': {
        k: v for k, v in market.items() if k != 'Price Factors'}}))
    sub = tmp_path / 'sub'
    sub.mkdir()
    rates = sub / 'rates.json'
    rates_factors = json.loads(json.dumps(market['Price Factors']))
    rates_factors['InterestRate.USD-3M'] = curve_early
    rates.write_text(json.dumps({'MarketData': {'Price Factors': rates_factors}}))
    composite = tmp_path / 'composite.json'
    composite.write_text(json.dumps({
        'MarketDataFiles': ['common.json', 'sub/rates.json'],
        'MarketData': {'Price Factors': {'InterestRate.USD-3M': curve_override}},
    }))

    def run(market_file, explicit=None):
        job = json.loads(json.dumps(document))
        job['Calc']['MergeMarketData'] = {
            'MarketDataFile': str(market_file) if market_file else '',
            'ExplicitMarketData': explicit or {},
        }
        posted = CLIENT.post('/execute', content=json.dumps(job), headers=JSON)
        assert posted.status_code == 200, posted.text
        result_id = posted.json()['result_id']
        service.EXECUTOR.queue.join()
        summary = CLIENT.get('/results/' + result_id).json()
        return result_id, summary

    def mtm(result_id):
        table = CLIENT.get('/results/{}/mtm'.format(result_id)).json()
        rows = [dict(zip(table['columns'], row)) for row in table['data']]
        return {row['Reference']: row['Value'] for row in rows}['SWP']

    combined_id, combined_res = run(combined)
    composite_id, composite_res = run(composite)
    assert combined_res['status'] == composite_res['status'] == 'done'
    assert composite_res['plan_hash'] == combined_res['plan_hash']
    assert composite_res['values_hash'] == combined_res['values_hash']
    assert mtm(composite_id) == mtm(combined_id)

    # job ExplicitMarketData still overrides the composite file's own MarketData
    explicit = {'Price Factors': {'InterestRate.USD-3M': curve_job}}
    explicit_comb_id, explicit_comb = run(combined, explicit)
    explicit_comp_id, explicit_comp = run(composite, explicit)
    assert explicit_comp['values_hash'] == explicit_comb['values_hash']
    assert mtm(explicit_comp_id) == mtm(explicit_comb_id) != mtm(composite_id)

    # served book naming the composite file: GET /results/{id}/job flattens all member files
    book_doc = json.loads(json.dumps(document))
    book_doc['Calc']['MergeMarketData'] = {'MarketDataFile': str(composite), 'ExplicitMarketData': {}}
    book_path = tmp_path / 'served.json'
    with monkeypatch.context() as mp:
        try:
            service.BOOK = seed_book(book_path, book_doc, mp, indent=2)
            started = CLIENT.post('/book/price', content=json.dumps({}), headers=JSON)
            assert started.status_code == 200, started.text
            book_run_id = started.json()['result_id']
            service.EXECUTOR.queue.join()
            book_mtm = mtm(book_run_id)
            repro = CLIENT.get('/results/{}/job'.format(book_run_id)).json()['jobs'][0]
        finally:
            service.BOOK = None
    assert repro['Calc']['MergeMarketData']['MarketDataFile'] == ''
    for f in (common, rates, composite):
        f.unlink()
    repro_id, repro_res = run('', repro['Calc']['MergeMarketData']['ExplicitMarketData'])
    assert repro_res['status'] == 'done'
    assert repro_res['plan_hash'] == combined_res['plan_hash']
    assert repro_res['values_hash'] == combined_res['values_hash']
    assert mtm(repro_id) == mtm(combined_id) == book_mtm

    # cycle and malformed list refuse by name on POST /execute
    def post_file(market_file):
        job = json.loads(json.dumps(document))
        job['Calc']['MergeMarketData'] = {'MarketDataFile': str(market_file), 'ExplicitMarketData': {}}
        return CLIENT.post('/execute', content=json.dumps(job), headers=JSON)

    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    a.write_text(json.dumps({'MarketDataFiles': ['b.json']}))
    b.write_text(json.dumps({'MarketDataFiles': ['a.json']}))
    cycle_resp = post_file(a)
    assert cycle_resp.status_code == 422 and 'MarketDataFiles cycle' in cycle_resp.json()['detail']

    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'MarketDataFiles': 'a.json'}))
    bad_resp = post_file(bad)
    assert bad_resp.status_code == 422 and 'MarketDataFiles' in bad_resp.json()['detail']


def test_split_market_files_resolve_embedded_deals_against_merged_valuation_config(tmp_path):
    """`.Deal` blocks inside a market data file (or inside any member of a `MarketDataFiles` list)
    stay deferred until the merged `Valuation Configuration` is known, so a single combined file
    and a split file — whether `Valuation Configuration` appears before or after the `.Deal` rows —
    construct identical deals carrying the non-default valuation options.

    KILLING MUTATIONS: `Config.parse_json` decoding `.Deal` eagerly during `json.loads` (single
    file and deals-before-options split drop `val_opts` and disagree with options-before-deals);
    `Context.load_config` resolving deals per member instead of once after merging all members.
    """
    deal_block = {'.Deal': {'Object': 'FixedCashflowDeal', 'Reference': 'BM-CF',
                            'Currency': 'USD', 'Amount': 100.0, 'Payment_Date': '2026-06-01'}}
    val_opts = {'FixedCashflowDeal': {'Custom_Mode': 'NonDefault'}}
    prices_block = {'InterestRate.USD': {'instrument': {'Benchmark_Deal': deal_block}}}

    combined = tmp_path / 'combined.json'
    combined.write_text(json.dumps({'MarketData': {
        'Market Prices': prices_block,
        'Valuation Configuration': val_opts,
    }}))

    opts_file = tmp_path / 'opts.json'
    opts_file.write_text(json.dumps({'MarketData': {'Valuation Configuration': val_opts}}))
    prices_file = tmp_path / 'prices.json'
    prices_file.write_text(json.dumps({'MarketData': {'Market Prices': prices_block}}))

    opts_first = tmp_path / 'opts_first.json'
    opts_first.write_text(json.dumps({'MarketDataFiles': ['opts.json', 'prices.json']}))
    deals_first = tmp_path / 'deals_first.json'
    deals_first.write_text(json.dumps({'MarketDataFiles': ['prices.json', 'opts.json']}))

    ctx = derivus.Context()
    loaded = [ctx.load_config(str(p), p.read_bytes()) for p in (combined, opts_first, deals_first)]
    constructed = [cfg.params['Market Prices']['InterestRate.USD']['instrument']['Benchmark_Deal']
                   for cfg in loaded]
    for inst in constructed:
        assert isinstance(inst, derivus.instruments.FixedCashflowDeal)
        assert inst.options == {'Custom_Mode': 'NonDefault'}
    assert all(inst.field == constructed[0].field for inst in constructed[1:])


# --------------------------------------------------------------------------------------------
# a book naming a market data file is answered off the file
# --------------------------------------------------------------------------------------------
def outright(months, rate):
    """One benchmark of a ZAR curve implied off USDZAR outrights: a million USD sold for ZAR at
    `months`, at the outright a ZAR rate of `rate` implies over the book's own spot and USD curve.
    Its forward reads `FxRate.ZAR`, so a moved spot re-solves the curve."""
    forward = (1.0 + (rate - RATE) * months / 12.0) / SPOT
    return {'Use': 'Yes', 'Descriptor': 'USDZAR {}M outright'.format(months),
            'DealType': 'FXForwardDeal', 'Quote_Type': 'Par_Rate', 'Quoted_Market_Value': forward,
            'Deal': {'Reference': 'FWD_{}M'.format(months), 'Sell_Currency': 'USD',
                     'Sell_Amount': 1e6, 'Buy_Currency': 'ZAR', 'Buy_Amount': forward * 1e6,
                     'Settlement_Date': BASE + pd.DateOffset(months=months),
                     'Buy_Discount_Rate': 'ZAR-FX', 'Sell_Discount_Rate': 'USD'}}


def file_world(tmp_path, monkeypatch=None):
    """`(book, market)` in `tmp_path`, the book served: the one-cashflow book's own world - its ZAR
    curve set up from its rows, a ZAR curve implied off three outrights beside it, the USDZAR
    surface ticked in, the surface's family configured to a 0.001 grid tolerance and the ZAR curve
    to a HermiteRT rule, each solved through the verbs - written to a market data FILE, and the
    book naming it with an EMPTY explicit block."""
    book, market = tmp_path / 'book.json', tmp_path / 'market.json'
    implied = {'InterestRatePrices.ZAR-FX': {'instrument': {
        'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Discount_Rate': '',
        'Points': [outright(months, rate) for months, rate in ((3, 0.07), (6, 0.072), (12, 0.075))]},
        'Children': []}}
    service.BOOK = seed_book(book, job(sections={'Bootstrapper Configuration': {'FXVol': {}},
                                                 'Market Prices': implied}), monkeypatch, indent=2)
    assert set_up_curve().status_code == 200
    assert CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                       headers=JSON).json()['written'] is True
    assert configure('Bootstrapper Configuration', 'FXVol', Grid_Tolerance=0.001)['written'] is True
    assert configure('Price Factor Interpolation', 'InterestRate', id='ZAR',
                     method='HermiteRT')['written'] is True
    document = json.loads(book.read_text())
    market.write_text(json.dumps({'MarketData': document['Calc']['MergeMarketData'][
        'ExplicitMarketData']}))
    document['Calc']['MergeMarketData'] = {'MarketDataFile': str(market), 'ExplicitMarketData': {}}
    book.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(book))
    return book, market


@pytest.fixture
def file_book(tmp_path, monkeypatch):
    """`file_world` under the gate's own `DV_HOME`, taken down after."""
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    try:
        yield file_world(tmp_path, monkeypatch)
    finally:
        service.BOOK = None


def block_of(book):
    """What the book's own explicit block states."""
    return json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']


def configure(section, entry, **fields):
    """`POST /book/configure` of `fields` into one entry of `section`, answered."""
    return CLIENT.post('/book/configure', json={'section': section, 'entry': entry,
                                                'fields': fields}).json()


def twin(book, market):
    """The explicit TWIN of a book naming `market`: the same document stating the whole file in
    its explicit block and naming none, written beside it."""
    document = json.loads(book.read_text())
    document['Calc']['MergeMarketData'] = {
        'MarketDataFile': '', 'ExplicitMarketData': json.loads(market.read_text())['MarketData']}
    path = book.with_name('twin.json')
    path.write_text(json.dumps(document, indent=2), newline='\n')
    return path


def on_each(books, ask):
    """`ask()` answered on each of `books` served in turn, its etags and record LSNs dropped - one
    book's state against another's is a different hash/lsn of the same answer."""
    answers = []
    for path in books:
        service.BOOK = service.Book(str(path))
        answers.append(json.loads(json.dumps(ask()), object_hook=lambda block: {
            key: value for key, value in block.items() if key not in ('etag', 'recorded')}))
    return answers


def test_a_book_naming_a_market_data_file_is_read_off_the_file(file_book):
    """A book stating NOTHING over the market data file it names is answered off the file: the
    status names the file's base currency and date, both its quoted curves beside the USD curve no
    block solved, and its surface; the curve verb lists both quoted curves; the consolidated risk reads the cashflow's six ZAR quotes off the
    file's strip; and a counterparty's survival curve and the date verb answer as they do on the
    book's explicit twin, the survival curve its quotes block, the family's entry and the one
    factor solved from them the bare block states, and the roll re-authoring the file's ZAR strip
    on the new day into it, re-solving that curve and the credit curve, whose default swaps run
    from the day, and naming the implied one as left standing. Before, each read the block: the status and the curve
    verb died on `KeyError: 'System Parameters'`, the risk read no quote, the survival curve
    refused `'Price Factors'` and the roll `'System Parameters'`.

    KILLING MUTATIONS: `book_base_date` back on the explicit block, which raises the status's
    `KeyError` again; the risk's quote blocks read off the explicit block, which reads none; the
    roll's re-authoring judged off the explicit block, which refuses the file's strip as a moved
    plan.
    """
    book, market = file_book
    status = CLIENT.get('/book/status').json()
    assert (status['base_currency'], status['base_date']) == ('USD', '2024-06-28')
    assert [(entry['curve'], entry['interpolation'], bool(entry['knots']))
            for entry in status['curves']] == [
        ('USD', 'Linear', False), ('ZAR', 'HermiteRT', True), ('ZAR-FX', 'Linear', True)]
    assert [entry['name'] for entry in status['surfaces']] == ['FXVol.USD.ZAR']
    assert sorted(CLIENT.get('/book/curve').json()['curves']) == [
        'InterestRatePrices.ZAR', 'InterestRatePrices.ZAR-FX']
    risk = CLIENT.get('/book/risk').json()
    assert (risk['quoted'], risk['quote_note']) == (['InterestRate.ZAR'], None)
    assert [row['block'] for row in risk['quotes']] == ['InterestRatePrices.ZAR'] * 6

    assert CLIENT.post('/book/entities', json={'entity': 'CPTY_A', 'name': 'Client A'}
                       ).status_code == 200
    explicit, named = on_each((twin(book, market), book), lambda: [
        CLIENT.post('/book/survival', json={'counterparty': 'CPTY_A', 'spread': 100.0,
                                            'currency': 'USD', 'discount_rate': 'USD'}).json(),
        CLIENT.post('/book/date', json={'base_date': '2024-07-01'}).json()])
    assert named == explicit
    survival, rolled = named
    assert survival['written'] is True and rolled['written'] is True
    assert (rolled['installed'], rolled['reauthored'], rolled['rewrote']) == (
        ['InterestRatePrices.ZAR'], ['InterestRatePrices.ZAR'],
        ['InterestRate.ZAR', 'SurvivalProb.CPTY_A'])
    assert rolled['held_out'] == ["InterestRatePrices.ZAR-FX left as it stands - 'Spot_Days'"]
    assert CLIENT.get('/book/status').json()['base_date'] == '2024-07-01'
    assert {section: sorted(stated) for section, stated in block_of(book).items()} == {
        'Price Factors': ['InterestRate.ZAR', 'SurvivalProb.CPTY_A'],
        'System Parameters': ['Base_Date'], 'Bootstrapper Configuration': ['SurvivalProb'],
        'Market Prices': ['InterestRatePrices.ZAR', 'SurvivalProbPrices.CPTY_A']}


def test_a_spot_patched_on_a_book_naming_a_file_writes_back_what_moved(file_book):
    """A spot patched on a book naming a market data file writes what moved into its block and
    nothing of the file's that stood still. Patched alone, the block states `FxRate.ZAR` at its
    new spot and nothing else; patched and bootstrapped, it states the spot and
    `InterestRate.ZAR-FX`, the curve the outrights re-solve off it - the 3M rate 6.93% to 22.70% -
    and none of the file's four other factors or three quote blocks. Before, the plain patch
    wrote all six of the file's factors and all three of its quote blocks into the block, and the
    bootstrapped one refused as declaring no `Bootstrapper Configuration`.

    KILLING MUTATIONS: the loaded config's whole `Price Factors` written back, six factors; the
    patch written back alone, which leaves the market reading the file's ZAR-FX curve.
    """
    book, market = file_book
    filed = json.loads(market.read_text())['MarketData']['Price Factors']
    patched = CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.0}}})
    assert patched.json()['written'] is True
    assert block_of(book) == {'Price Factors': {'FxRate.ZAR': dict(filed['FxRate.ZAR'], Spot=19.0)}}

    ticked = CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.25}},
                                               'bootstrap': 'Yes'})
    assert ticked.json()['written'] is True
    factors = block_of(book)['Price Factors']
    assert sorted(block_of(book)) == ['Price Factors']
    assert sorted(factors) == ['FxRate.ZAR', 'InterestRate.ZAR-FX']
    assert factors['FxRate.ZAR']['Spot'] == 19.25
    front = [factors['InterestRate.ZAR-FX']['Curve']['.Curve']['data'][0][1],
             filed['InterestRate.ZAR-FX']['Curve']['.Curve']['data'][0][1]]
    assert [round(rate, 4) for rate in front] == [0.2270, 0.0693]


def test_an_entry_configured_on_a_book_naming_a_file_is_merged_over_the_files(file_book):
    """A configuration entry is merged over the one the book's MARKET states. The file configures
    the surface's family to a 0.001 grid tolerance and the ZAR curve under a HermiteRT rule; on
    the bare block a `Delta_Type` lands beside the tolerance, a Linear rule for ZAR-FX beside the
    ZAR rule with no curve re-solved, and clearing both leaves the block stating an empty list for
    the type, which the ZAR curve is re-solved and read under. Before, each was merged over the
    block's nothing: the tolerance went, the ZAR-FX rule replaced the file's ZAR rule and
    re-solved ZAR under the Linear default, and both clears answered no rule while the file's
    HermiteRT rule stood.

    KILLING MUTATIONS: `bootstrapper_entry` merging over the block's entry; the rules kept off the
    block's; the emptied list popped rather than stated, which leaves the file's HermiteRT rule
    standing under the block.
    """
    book, _ = file_book
    dial = configure('Bootstrapper Configuration', 'FXVol', Delta_Type='Forward')
    assert dial['dials'] == {'Prices': 'FXVol', 'Grid_Tolerance': 0.001, 'Delta_Type': 'Forward'}
    assert block_of(book)['Bootstrapper Configuration'] == {'FXVol': dial['dials']}

    added = configure('Price Factor Interpolation', 'InterestRate', id='ZAR-FX', method='Linear')
    assert (added['dials']['rules'], added['rewrote']) == (
        {'ZAR': 'HermiteRT', 'ZAR-FX': 'Linear'}, [])
    assert configure('Price Factor Interpolation', 'InterestRate', id='ZAR-FX',
                     method='')['dials']['rules'] == {'ZAR': 'HermiteRT'}
    cleared = configure('Price Factor Interpolation', 'InterestRate', id='ZAR', method='')
    assert (cleared['dials']['rules'], cleared['rewrote']) == ({}, ['InterestRate.ZAR'])
    assert block_of(book)['Price Factor Interpolation']['.ModelParams']['modelfilters'] == {
        'InterestRate': []}
    zar = CLIENT.get('/book/curve', params={'curve': 'ZAR'}).json()['curves'][
        'InterestRatePrices.ZAR']
    assert (zar['interpolation'], zar['interpolation_source']) == ('Linear', 'default')


def test_a_tick_of_the_files_own_quotes_is_an_update_as_on_its_explicit_twin(file_book):
    """The USDZAR smile the file carries ticked again through `/book/market` is an UPDATE of that
    block, bootstrapping what reads it alone, as the same tick on the book's explicit twin answers;
    the bare block afterwards states the ticked block and nothing else, the surface it re-solves
    standing where it stood. Before, the tick refused: "the book declares no Bootstrapper
    Configuration - nothing can turn quotes into price factors".

    KILLING MUTATION: the tick judged against the explicit block alone, which answers `installed`
    with no narrowing - unchecked against the file's structure and re-solving the whole market.
    """
    book, market = file_book
    explicit, named = on_each((twin(book, market), book), lambda: CLIENT.post(
        '/book/market', content=dump({'quotes': fx_vol_quotes()}), headers=JSON).json())
    assert named == explicit
    assert (named['installed'], named['updated'], named['bootstrapped']) == (
        [], ['FXVolPrices.USD.ZAR'], ['FXVolPrices.USD.ZAR'])
    assert {section: sorted(stated) for section, stated in block_of(book).items()} == {
        'Market Prices': ['FXVolPrices.USD.ZAR']}


#: A LogVar2FJ ladder short enough to fit in seconds: ATM and the 25-delta wings at the canned
#: surface's own two expiries, two iterations, weekly steps.
SHORT_LADDER = {'Prices': 'LogVar2FJModel', 'ATM_Expiries': '3,12', 'Wing_Expiries': '3,12',
                'Wing_Pillars': '0.25', 'Minimum_Contracts': 6, 'Max_Iterations': 2,
                'Paths': 1024, 'Steps_Per_Year': 52.0, 'Stationary_Spread': 'Floor'}


def test_a_quote_on_a_book_naming_a_file_is_the_quote_on_its_explicit_twin(file_book):
    """A collar quoted on a book naming a market data file is the collar its explicit twin quotes,
    leg for leg to the bit - sides, market strikes, premiums, the solved cap, the net and the spot
    it was struck on - and its quote sheet's Market tab carries the file's own ZAR spot and the
    ZAR curve's front rate. Before, the quote failed: "the book carries no explicit Price Factors
    - a quote reads the spot off them to bracket its solves".

    KILLING MUTATIONS: `structures.market_data` back on the explicit block, which refuses the
    quote again; the sheet handed the explicit block, which carries no factor.
    """
    pytest.importorskip('derivus.quote_sheet', reason='the quote extra is not installed')
    from test_quote_sheet import holds, numbers

    book, market = file_book

    def terms():
        quote = quote_of('ZeroCostCollar', COLLAR)
        return [[(leg['role'], leg['buy_sell'], leg['strike_market'], leg['premium'], leg['solved'])
                 for leg in quote['legs']], quote['net'], quote['net_mid'],
                quote['spot']['value_market'], quote['files']['sheet']]

    explicit, named = on_each((twin(book, market), book), terms)
    assert named[:-1] == explicit[:-1]
    assert sum(leg[4] is not None for leg in named[0]) == 1 and abs(named[1]) < 1e-2
    filed = json.loads(market.read_text())['MarketData']['Price Factors']
    tab = numbers(named[-1], 'Market')
    assert holds(tab, filed['FxRate.ZAR']['Spot'])
    assert holds(tab, filed['InterestRate.ZAR']['Curve']['.Curve']['data'][0][1])


def test_a_spot_model_fitted_on_a_book_naming_a_file_is_the_fit_on_its_explicit_twin(file_book):
    """The LogVar2FJ family declared in the market data FILE on a short ladder, `/book/model`
    fits USDZAR on a book naming the file to the parameters its explicit twin lands, and the bare
    block afterwards states the block fitted and the factor written and nothing of the file's.
    Before, the named book's fit failed: "the book declares no Bootstrapper Configuration -
    nothing can turn quotes into price factors".

    KILLING MUTATION: the spot model's configuration read off the explicit block, which refuses
    the fit again.
    """
    book, market = file_book
    data = json.loads(market.read_text())
    data['MarketData']['Bootstrapper Configuration']['LogVar2FJModelParameters'] = SHORT_LADDER
    market.write_text(json.dumps(data))

    def fitted():
        submitted = CLIENT.post('/book/model', json={'pair': 'USDZAR'}).json()
        service.EXECUTOR.queue.join()
        return CLIENT.get('/results/{}'.format(submitted['result_id'])).json()['stats']['SpotModel']

    explicit, named = on_each((twin(book, market), book), fitted)
    for answer in (explicit, named):
        answer.pop('seconds')
    assert named == explicit
    assert named['written'] is True and named['installed'] == ['LogVar2FJModelPrices.ZAR']
    assert named['quotes'] == 6 and named['parameters']['Alpha']
    assert {section: sorted(stated) for section, stated in block_of(book).items()} == {
        'Market Prices': ['LogVar2FJModelPrices.ZAR'],
        'Price Factors': ['LogVar2FJModelParameters.ZAR']}


def usdzar_strip(kind, reference, table, **fields):
    """A three-fixing USDZAR strip of the deal type `kind`, its fixings in `table`."""
    dates = [BASE + pd.DateOffset(months=months) for months in (1, 2, 3)]
    return dict({'Object': kind, 'Reference': reference, 'Currency': 'ZAR',
                 'Underlying_Currency': 'USD', 'Discount_Rate': 'ZAR', 'FX_Volatility': 'USD.ZAR',
                 'Buy_Sell': 'Sell', 'Option_Type': 'Call', 'Strike_Price': 19.0,
                 'Underlying_Amount': 1e5, 'LeverageNotional': 2e5,
                 table: [[date, date] for date in dates]}, **fields)


def test_a_fit_says_which_deal_types_on_its_pair_it_prices_and_which_stay_lognormal(
        tmp_path, monkeypatch):
    """A USDZAR fit on a book pinning `FXTARFOptionDeal` to LogVar2FJ and holding one TARF and two
    accumulators on USDZAR answers under `reach` that the TARF is pinned and priced under the fit,
    the two accumulators not pinned and staying on the lognormal reading, and that a quote made now
    prices under the family and accepting it pins its deal type for the whole book.

    Killing mutation: the type read as priced under the fitted family whatever the book pins, which
    calls the accumulators pinned.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = built_surface(tmp_path / 'book.json', desk_smile())
    try:
        document = json.loads(path.read_text())
        document['Calc']['Deals']['Deals']['Children'] += json.loads(dump([
            {'Instrument': {'.Deal': usdzar_strip(
                'FXAccumulatorOptionDeal', reference, 'Accumulator_ExpiryDates',
                Barrier_Type='Up_And_Out', Barrier_Price=20.0)}} for reference in ('A1', 'A2')] + [
            {'Instrument': {'.Deal': usdzar_strip(
                'FXTARFOptionDeal', 'T1', 'TARF_ExpiryDates', Settlement_Style='Physical',
                Option_Style='European', InvertedTarget=False, TargetLevel=1.0,
                Expiry_Date=BASE + pd.DateOffset(months=3))}}]))
        market = document['Calc']['MergeMarketData']['ExplicitMarketData']
        market['Bootstrapper Configuration']['LogVar2FJModelParameters'] = SHORT_LADDER
        market['Valuation Configuration'] = {'FXTARFOptionDeal': {'SpotModel': 'LogVar2FJ'}}
        path.write_text(json.dumps(document, indent=2), newline='\n')
        service.BOOK = seed_book(path, indent=2)
        submitted = CLIENT.post('/book/model', json={'pair': 'USDZAR'}).json()
        service.EXECUTOR.queue.join()
        result = CLIENT.get('/results/{}'.format(submitted['result_id'])).json()
        outcome = result['stats']['SpotModel']

        assert outcome['written'] is True, (result.get('error'), outcome.get('refused'))
        assert outcome['reach'] == (
            'On USD.ZAR this book holds FXAccumulatorOptionDeal, 2 trades not pinned and staying '
            'on the lognormal reading; FXTARFOptionDeal, 1 trade pinned to LogVar2FJ and priced '
            'under this fit. A quote made now prices under LogVar2FJ, and accepting it pins its '
            'deal type to LogVar2FJ for the whole book')
    finally:
        service.BOOK = None


def test_the_book_parses_the_file_it_names_once_per_content(file_book):
    """A request's context is its own and the parse of the file is the BOOK's: three rounds of the
    status, the curve verb and the dependency walk, each read on contexts of its own, leave ONE
    parse in `Book.parses`, the same cached object after every round.

    KILLING MUTATION: a parse cache per request, which leaves the book's empty.
    """
    def five_year():
        rows = CLIENT.get('/book/curve').json()['curves']['InterestRatePrices.ZAR']['rows']
        return next(row['quote'] for row in rows if row['tenor'] == '5Y')

    kept = []
    for _ in range(3):
        assert CLIENT.get('/book/status').status_code == 200
        assert five_year() == 8.55
        assert CLIENT.get('/book/dependencies').status_code == 200
        kept.append(list(service.BOOK.parses.entries.values()))
    assert len(kept[0]) == 1 and all(entry[0] is kept[0][0] for entry in kept)


def zar_fx_front(market):
    """The 3M rate of the ZAR curve the outrights imply, in a market's `Price Factors`."""
    return market['Price Factors']['InterestRate.ZAR-FX']['Curve']['.Curve']['data'][0][1]


def test_the_market_a_book_naming_a_file_answers_is_the_files_with_its_blocks_entries_over_it(
        file_book):
    """`GET /book/market` on a book naming a market data file is the file's market with the book's
    explicit block over it, and the block's own entries are the keys the document states, which a
    client reads off `GET /book` at the same etag. After the four writes the market screens make
    over the file's entries - the ZAR spot patched to 19.0, the file's USDZAR smile ticked as the
    market answers it with its 3M ATM quote moved from 14% to 14.5%, the surface family's
    `Delta_Type` configured, the ZAR curve set up again with its 5Y quote moved from 8.55% to
    8.60% - the block states the spot, the smile, the surface it re-solves, the ZAR-FX curve the
    configure's whole-market bootstrap re-solves off the new spot, the family's entry, the ZAR
    curve's block and the curve solved from it, and the base date the curve verb stamps; every
    section the market answers holds the file's keys and the block's, each entry the block's where
    the block states it and the file's as first served everywhere else; and the file on disk is
    byte-identical.

    KILLING MUTATIONS: the market answered off the explicit block, which first answers the bare
    block's nothing and no smile to tick, `KeyError: 'Market Prices'`; the market answered off the
    file alone, the spot 18.5 under the block's 19.0; the write-back of every factor the bootstrap
    holds, the block stating all six factors.
    """
    book, market = file_book
    filed, first = market.read_bytes(), CLIENT.get('/book/market').json()['market']
    smile = json.loads(json.dumps(first['Market Prices']['FXVolPrices.USD.ZAR']))
    smile['instrument']['Points'][0]['Quoted_Market_Value'] = 0.145
    assert CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.0}}}).json()[
        'written'] is True
    assert CLIENT.post('/book/market', json={'quotes': {'FXVolPrices.USD.ZAR': smile}}).json()[
        'updated'] == ['FXVolPrices.USD.ZAR']
    assert configure('Bootstrapper Configuration', 'FXVol', Delta_Type='Forward')['written'] is True
    assert set_up_curve([dict(row, quote=8.6) if row['tenor'] == '5Y' else row
                         for row in CURVE_ROWS]).status_code == 200

    answer, live = CLIENT.get('/book/market').json(), CLIENT.get('/book').json()
    assert answer['etag'] == live['etag']
    block = live['document']['Calc']['MergeMarketData']['ExplicitMarketData']
    assert {section: sorted(stated) for section, stated in block.items()} == {
        'Price Factors': ['FXVol.USD.ZAR', 'FxRate.ZAR', 'InterestRate.ZAR', 'InterestRate.ZAR-FX'],
        'Market Prices': ['FXVolPrices.USD.ZAR', 'InterestRatePrices.ZAR'],
        'Bootstrapper Configuration': ['FXVol'], 'System Parameters': ['Base_Date']}
    for section, entries in answer['market'].items():
        stated = block.get(section, {})
        assert set(entries) == set(first[section]) | set(stated), section
        for key, entry in entries.items():
            assert entry == (stated if key in stated else first[section])[key], (section, key)
    assert answer['market']['Price Factors']['FxRate.ZAR']['Spot'] == 19.0
    assert market.read_bytes() == filed


def test_a_retired_override_restores_the_files_entry_and_the_market_re_bootstraps(file_book):
    """An entry of the book's own block retired through `POST /book/market` restores the file's in
    what `GET /book/market` answers, and the market re-bootstraps over it. The ZAR spot patched to
    19.25 and bootstrapped puts the spot and the ZAR-FX curve re-solved off it in the block, its 3M
    rate 22.70%; the spot retired, the market reads the file's spot and the curve re-solved off
    it, the file's own to the bit at 6.93%, which stands in the block as what the bootstrap moved;
    that curve retired too, the block states nothing, the section going with its last entry, the
    market is the file's as first served and the file on disk is byte-identical.

    KILLING MUTATIONS: the retire's bootstrap left off, which leaves the curve at 22.70% under the
    file's spot; the section its last entry left kept, the block `{'Price Factors': {}}`.
    """
    book, market = file_book
    filed, first = market.read_bytes(), CLIENT.get('/book/market').json()['market']
    assert CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.25}},
                                             'bootstrap': 'Yes'}).json()['written'] is True
    assert sorted(block_of(book)['Price Factors']) == ['FxRate.ZAR', 'InterestRate.ZAR-FX']
    assert round(zar_fx_front(CLIENT.get('/book/market').json()['market']), 4) == 0.2270

    retired = CLIENT.post('/book/market', json={'retire': [['Price Factors', 'FxRate.ZAR']]})
    assert retired.json()['written'] is True
    now = CLIENT.get('/book/market').json()['market']
    assert now['Price Factors']['FxRate.ZAR'] == first['Price Factors']['FxRate.ZAR']
    assert round(zar_fx_front(now), 4) == 0.0693
    assert now['Price Factors'] == first['Price Factors']
    assert block_of(book) == {'Price Factors': {
        'InterestRate.ZAR-FX': first['Price Factors']['InterestRate.ZAR-FX']}}

    assert CLIENT.post('/book/market', json={'retire': [[
        'Price Factors', 'InterestRate.ZAR-FX']]}).json()['written'] is True
    assert block_of(book) == {}
    assert CLIENT.get('/book/market').json()['market'] == first
    assert market.read_bytes() == filed


def test_a_retire_reaches_into_a_section_and_re_solves_the_whole_market(file_book):
    """A retire's path runs through a section to the entry it names, and a retire re-solves the
    whole market whatever rides it. The curve type's default and its rules configured over the
    file's - Linear for every curve, and a Linear ZAR-FX rule beside the file's HermiteRT ZAR - and
    the rules retired by their path through the section's `.ModelParams`, the market reads the
    block's default and the file's one rule. The ZAR spot patched to 19.25 and bootstrapped, then
    retired riding a tick of the file's own smile as it stands, the ZAR-FX curve is re-solved off
    the file's spot to the file's own `Price Factors`, though the tick moved the smile alone.

    KILLING MUTATIONS: a retire reaching one key into its section, which deletes the whole
    `.ModelParams` and the block's default with it; the bootstrap narrowed to what the tick moved,
    which leaves the curve at 22.70%.
    """
    book, _ = file_book
    first = CLIENT.get('/book/market').json()['market']
    assert configure('Price Factor Interpolation', 'InterestRate', method='Linear')['written']
    assert configure('Price Factor Interpolation', 'InterestRate', id='ZAR-FX',
                     method='Linear')['written']
    rules = ['Price Factor Interpolation', '.ModelParams', 'modelfilters', 'InterestRate']
    assert CLIENT.post('/book/market', json={'retire': [rules]}).json()['written'] is True
    filters = first['Price Factor Interpolation']['.ModelParams']['modelfilters']
    assert filters == {'InterestRate': [[['id', 'ZAR'], 'HermiteRT']]}
    assert CLIENT.get('/book/market').json()['market']['Price Factor Interpolation'] == {
        '.ModelParams': {'modeldefaults': {'InterestRate': 'Linear'}, 'modelfilters': filters}}

    assert CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.25}},
                                             'bootstrap': 'Yes'}).json()['written'] is True
    ridden = CLIENT.post('/book/market', json={
        'retire': [['Price Factors', 'FxRate.ZAR']],
        'quotes': {'FXVolPrices.USD.ZAR': first['Market Prices']['FXVolPrices.USD.ZAR']}}).json()
    now = CLIENT.get('/book/market').json()['market']
    assert round(zar_fx_front(now), 4) == 0.0693
    assert now['Price Factors'] == first['Price Factors']
    assert (ridden['written'], ridden['updated'], 'bootstrapped' in ridden) == (
        True, ['FXVolPrices.USD.ZAR'], False)


@pytest.mark.parametrize('date', [['System Parameters', 'Base_Date'], ['System Parameters']])
def test_a_retired_system_date_is_the_date_verb_back_to_the_files_day(file_book, date):
    """THE BOOK'S TWO DATES ARE ONE. The ZAR spot patched to 19.25 and bootstrapped, its ZAR-FX
    curve re-solved to a 3M rate of 22.70%, then the book rolled from the file's 2024-06-28 to
    2024-07-01 through `POST /book/date`: the block states the day, the calculation runs on it and
    the ZAR block is re-authored there. The system date retired beside the spot, by its own path
    or with its section, is the date verb back to the file's day, then the retire's whole-market
    solve: both dates read 2024-06-28, the ZAR block re-authored on it is the file's own and so is
    its curve, the ZAR-FX block stands as the roll left it and its curve is re-solved off the
    file's spot to the file's 6.93%, the market answers as first served and the file on disk is
    byte-identical.

    KILLING MUTATIONS: the retire deleting the key alone - the calculation left on 2024-07-01
    under the file's system date, the ZAR block and curve the rolled day's; the date verb
    answering for the whole edit - the ZAR-FX curve left at 22.70% under the file's spot; the date
    known by its own path alone - the section's retire leaving the calculation on 2024-07-01.
    """
    book, market = file_book
    filed, first = market.read_bytes(), CLIENT.get('/book/market').json()['market']
    assert CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.25}},
                                             'bootstrap': 'Yes'}).json()['written'] is True
    assert CLIENT.post('/book/date', json={'base_date': '2024-07-01'}).json()['written'] is True
    retired = CLIENT.post('/book/market', json={'retire': [
        date, ['Price Factors', 'FxRate.ZAR']]}).json()
    calc, now = CLIENT.get('/book').json()['document']['Calc'], CLIENT.get('/book/market').json()
    assert [calc['Calculation']['Base_Date'], now['market']['System Parameters']['Base_Date']] == [
        first['System Parameters']['Base_Date']] * 2
    assert round(zar_fx_front(now['market']), 4) == 0.0693
    assert now['market'] == first
    assert (retired['written'], retired['reauthored'], retired['held_out']) == (True, [
        'InterestRatePrices.ZAR'], ["InterestRatePrices.ZAR-FX left as it stands - 'Spot_Days'"])
    assert market.read_bytes() == filed


def test_a_retire_the_market_cannot_stand_on_writes_nothing(file_book):
    """A retire is judged as every market write is and refused whole, the book's bytes standing.
    On the book's explicit twin, which names no file, the ZAR spot retired leaves the outrights
    the ZAR-FX curve is solved from no spot to read, and the write is refused naming `FxRate.ZAR`,
    which the bootstrap asked for (`refusal`); on the book naming the file, a path its block does
    not state refuses naming the section it lacks.

    KILLING MUTATION: the retire's bootstrap left off, which writes the twin a market with no ZAR
    spot.
    """
    book, market = file_book
    before = book.read_bytes()
    refused = CLIENT.post('/book/market', json={'retire': [['Price Factors', 'FxRate.ZAR']]})
    assert refused.status_code == 422 and refused.json()['detail'] == (
        "'Price Factors' is not stated, and nothing is done without it")
    assert book.read_bytes() == before

    path = twin(book, market)
    service.BOOK = service.Book(str(path))
    before = path.read_bytes()
    refused = CLIENT.post('/book/market', json={'retire': [['Price Factors', 'FxRate.ZAR']]})
    assert refused.status_code == 200 and refused.json()['refused'] == [
        'the bootstrap asked for FxRate.ZAR and this market does not carry it']
    assert path.read_bytes() == before


# --------------------------------------------------------------------------------------------
# where a named file lives, and a document from another system served as the book
# --------------------------------------------------------------------------------------------
#: Where another system's job names the market data file: a folder no box here has, split into the
#: same folder and file name on Windows and on posix.
FOREIGN = '//elsewhere/drop/MarketData/market.json'


def test_a_named_file_is_read_where_the_workstation_maps_it(file_book):
    """A job naming its market data file in a folder this box does not have is read where the
    workstation's own map in the home puts it, and the job is never rewritten. The book naming
    `//elsewhere/drop/MarketData/market.json`, its row in `GET /paths` carries the OS's refusal and
    no digest, and the market read raises `FileNotFoundError`. The row's folder mapped through
    `POST /paths` to the folder holding the file, the row reads the file there and carries the
    sha256 of its bytes, the digest an in-process `Context()` reports; the market is the one first
    served off the file named directly; an in-process `Context()` loads the job while one handed
    empty maps raises `FileNotFoundError`; and the book on disk still names the foreign path. The
    file name then mapped to a second file beside the first, its ZAR spot moved from 18.5 to 18.6,
    the market reads 18.6.

    KILLING MUTATIONS: `Context` defaulting to empty maps, which reads the mapped row off the job's
    own path; `parse_path` mapping the folder alone, which reads 18.5 after the name is mapped;
    `POST /paths` rewriting the book's `MarketDataFile` to where the map reads it, which leaves the
    book naming the local path; the row's digest read off the job's own path, unread once mapped.
    """
    book, market = file_book
    first = CLIENT.get('/book/market').json()['market']
    document = json.loads(book.read_text())
    document['Calc']['MergeMarketData']['MarketDataFile'] = FOREIGN
    book.write_text(json.dumps(document, indent=2), newline='\n')

    [row] = CLIENT.get('/paths').json()['named']
    assert (row['key'], row['name'], row['digest']) == ('MarketDataFile', FOREIGN, None)
    assert isinstance(row['unread'], str)
    with pytest.raises(FileNotFoundError):
        CLIENT.get('/book/market')

    mapped = CLIENT.post('/paths', json={'path_transform': {row['folder']: str(market.parent)},
                                         'file_transform': {}}).json()
    [row] = mapped['named']
    assert (row['path'], row['unread']) == (str(market), None)
    digest = derivus.Context().files(document)['MarketDataFile']
    assert row['digest'] == digest == hashlib.sha256(market.read_bytes()).hexdigest()
    assert CLIENT.get('/book/market').json()['market'] == first
    loaded = derivus.Context().load_json((dump(document), 'posted'))
    assert loaded.current_cfg.files['MarketDataFile'] == digest
    with pytest.raises(FileNotFoundError):
        derivus.Context(path_transform={}, file_transform={}).load_json((dump(document), 'posted'))
    assert json.loads(book.read_text())['Calc']['MergeMarketData']['MarketDataFile'] == FOREIGN

    moved = market.with_name('moved.json')
    moved.write_text(market.read_text().replace('"Spot": 18.5', '"Spot": 18.6'))
    assert CLIENT.post('/paths', json={'path_transform': mapped['path_transform'],
                                       'file_transform': {row['file']: moved.name}}).status_code == 200
    assert CLIENT.get('/book/market').json()['market']['Price Factors']['FxRate.ZAR']['Spot'] == 18.6


def test_book_document_serves_the_book_file_byte_for_byte(book):
    """`GET /book/document` answers the served book file byte for byte as an attachment under its
    own filename, matching `GET /book`'s etag, and `POST /book/open` is gone (404).

    KILLING MUTATIONS: the download written from the parsed document rather than the file on disk,
    which alters whitespace and breaks byte equality; or `/book/open` left mounted.
    """
    live = CLIENT.get('/book').json()
    saved = CLIENT.get('/book/document')
    assert saved.status_code == 200
    assert saved.content == book.read_bytes()
    assert derivus.content_hash(saved.content.decode('utf-8')) == live['etag']
    assert saved.headers['content-disposition'] == 'attachment; filename="{}"'.format(book.name)
    assert CLIENT.post('/book/open', json={'name': 'FOREIGN.json', 'document': {}}).status_code == 404


def test_a_book_whose_market_states_no_date_shows_none_and_a_curve_verb_names_it(book, tmp_path):
    """A MARKET STATING NO DATE HAS NONE. A book whose market data file states no `Base_Date`
    shows its date null in status and curves; a curve set up on it is refused naming the field to
    state and where; the date verb states it, and the status then shows it.

    Killing mutations: the status reading the date through the refusing reader - the read fails on
    the date the market lacks; the refusal dropped - the curve verb dies on `fromisoformat(None)`,
    naming nothing; the date verb reading the day it replaces - refused as the curve verb is.
    """
    market = tmp_path / 'legacy_market.json'
    market.write_text(dump({'MarketData': {'System Parameters': {'Base_Currency': 'USD'},
                                           'Price Factors': FACTORS}}))
    document = json.loads(dump(job()))
    document['Calc']['MergeMarketData'] = {'MarketDataFile': str(market), 'ExplicitMarketData': {}}
    book.write_text(json.dumps(document, indent=2), newline='\n')
    assert CLIENT.get('/book/status').json()['base_date'] is None
    assert CLIENT.get('/book/curve').json()['base_date'] is None
    refused = CLIENT.post('/book/curve', json={'curve': 'USD', 'rows': [
        {'tenor': '1Y', 'quote': 4.0}]})
    assert (refused.status_code, refused.json()['detail']) == (422, (
        "the book's market states no Base_Date, the day its curves are authored and rolled on: "
        'state System Parameters.Base_Date in its market data file or in '
        "MergeMarketData.ExplicitMarketData, or set the book's date"))
    assert CLIENT.post('/book/date', json={'base_date': '2024-06-28'}).json()['written'] is True
    assert CLIENT.get('/book/status').json()['base_date'] == '2024-06-28'


def test_the_market_read_is_kept_by_what_it_is_read_from(file_book):
    """The market a book prices on is built once per what it is read from - the market data the
    document merges, the file it names and the block over it - and kept on the book: three rounds
    of the status and the market leave ONE market in `Book.markets`, and a client naming the stamp
    it holds is answered no market under the same stamp and etag. The book's calculation restated
    as a credit run in rand on another day reads that market off the same entry, a client's stamp
    moving with the calculation it covers. A deal amended moves the book's etag and not the stamp;
    the spot patched to 19.0 in the book's block moves it and the market reads 19.0.

    KILLING MUTATIONS: the market built on every read, which keeps none in `Book.markets`; `stamp`
    not read, which answers the market whole; the market kept by the calculation too, which keeps
    the credit run's read of it beside the valuation's; the stamp over the deals too, which the
    amendment moves; the stamp without the block, which answers the market before the patch.
    """
    for _ in range(3):
        assert CLIENT.get('/book/status').status_code == 200
        answer = CLIENT.get('/book/market').json()
    assert len(service.BOOK.markets.entries) == 1
    stamp = answer['stamp']
    held = CLIENT.get('/book/market', params={'stamp': stamp}).json()
    assert held == {'etag': answer['etag'], 'stamp': stamp, 'market': None, 'credit': None}

    book = file_book[0]
    restated = json.loads(book.read_text())
    calculation = restated['Calc']['Calculation']
    restated['Calc']['Calculation'] = dict(calculation, Object='CreditMonteCarlo', Currency='ZAR',
                                           Base_Date={'.Timestamp': '2024-07-01'})
    book.write_text(json.dumps(restated, indent=2), newline='\n')
    credit = CLIENT.get('/book/market').json()
    assert credit['stamp'] != stamp and credit['market'] == answer['market']
    assert len(service.BOOK.markets.entries) == 1, 'a credit run read the market anew'
    restated['Calc']['Calculation'] = calculation
    book.write_text(json.dumps(restated, indent=2), newline='\n')
    assert CLIENT.get('/book/market', params={'stamp': stamp}).json()['market'] is None

    amended = CLIENT.post('/book/deals', json={'action': 'amend', 'deal_path': '0/0',
                                               'fields': {'Amount': 2e6}}).json()
    assert amended['written'] is True and amended['etag'] != answer['etag']
    assert CLIENT.get('/book/market', params={'stamp': stamp}).json()['market'] is None

    assert CLIENT.post('/book/market', json={'patch': {'FxRate.ZAR': {'Spot': 19.0}}}).json()[
        'written'] is True
    patched = CLIENT.get('/book/market', params={'stamp': stamp}).json()
    assert patched['stamp'] != stamp
    assert patched['market']['Price Factors']['FxRate.ZAR']['Spot'] == 19.0


def test_who_supplies_a_failed_run_s_factor_is_kept_by_the_market_it_is_read_from(
        tmp_path, monkeypatch):
    """Who supplies the factor a failed run wanted reads the book's market and the desk's
    vocabulary and nothing of the calculation, so the book's calculation restated as a credit run
    in rand on another day reads it off the one entry of `Book.supplies` the valuation's read kept,
    and says the same.

    Killing mutation: the supply kept by the calculation too (`market_stamp`), which keeps the
    credit run's read of it beside the valuation's.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    book = xva_book(tmp_path, [netting_set('NS_G', 'CPTY_A', [dict(
        VANILLA, Reference='OPT_G', Discount_Rate='GATE')])])
    # the projection stamped past a tick, on no whole second, so the read is kept
    stamp = time.time_ns() - 10 ** 10 + 1
    try:
        recalc()
        os.utime(tmp_path / 'xva.json', ns=(stamp, stamp))
        wanted = xva_rows()['NS_G']['missing']
        assert wanted['factor'] == 'InterestRate.GATE', wanted
        assert len(service.BOOK.supplies.entries) == 1

        restated = json.loads(book.read_text())
        restated['Calc']['Calculation'] = dict(
            restated['Calc']['Calculation'], Object='CreditMonteCarlo', Currency='ZAR',
            Base_Date={'.Timestamp': '2024-07-01'})
        book.write_text(json.dumps(restated, indent=2), newline='\n')
        assert xva_rows()['NS_G']['missing'] == wanted
        assert len(service.BOOK.supplies.entries) == 1, 'a credit run read the supply anew'
    finally:
        service.BOOK = None


# --------------------------------------------------------------------------------------------
# a quote is FOR someone, and it is firm for a WINDOW
# --------------------------------------------------------------------------------------------
#: The client the quoting book has opened, as a Reference. A desk's client is a
#: `NettingCollateralSet` - the node the counterparty and the CSA are declared on.
CLIENT_SET = 'CLIENT_A'


@pytest.fixture
def quoting_client(tmp_path, monkeypatch):
    """The quoting desk with a CLIENT on its book: the one-cashflow book with a real USDZAR surface
    plus an EMPTY `NettingCollateralSet` naming a counterparty with a survival curve. Empty because
    what lands under it is the point.

    Built here rather than off `quoting` because a netting set is a NODE and the `job` helper wraps
    plain deal blocks; kept separate because the existing gates read that book's paths by position.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    factors = dict(FACTORS, **{'SurvivalProb.CPTY_A': {
        'Recovery_Rate': 0.4, 'Curve': utils.Curve([], [[0.0, 0.0], [10.0, 0.2]])}})
    document = job(factors=factors, sections={
        'Bootstrapper Configuration': {'FXVol': {}}})
    document['Calc']['Deals']['Deals']['Children'].append(netting_set(CLIENT_SET, 'CPTY_A', []))
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, document, monkeypatch, indent=2)
    ticked = CLIENT.post('/book/market', content=dump({'quotes': fx_vol_quotes()}),
                         headers=JSON).json()
    assert ticked['written'] is True, ticked
    yield path
    service.BOOK = None


def set_paths(path):
    """`{Reference: deal_path}` for the book's netting sets, through the service's own walk rather
    than by counting positions here."""
    return {node['Instrument']['.Deal']['Reference']: deal_path
            for deal_path, node in service.netting_sets(json.loads(path.read_text()))}


def test_a_quote_for_a_client_books_under_the_clients_netting_set(quoting_client, tmp_path):
    """A quote given FOR a client books under that client's netting set; a quote for nobody books at
    the root as it always did.

    The decisive assertion is the deal PATH: a trade at the root is outside every netting set's
    subtree, so the CVA projection - which prices one subtree per run - cannot see it. The path is
    read through `service.netting_sets`, the walk the XVA verb takes. The mirror still mirrors:
    nesting must not touch the side the approval lands on.

    The root half is in the same gate on purpose - `netting_set` absent has to be TODAY's booking.

    Killing mutation: the approval booking the quote as client paper rather than its mirror, which
    books the bank's side the wrong way round.
    """
    quote = quote_of('ZeroCostCollar', COLLAR, netting_set=CLIENT_SET)
    assert quote['netting_set'] == CLIENT_SET

    pending = tmp_path / 'tmp' / (quote['quote_id'] + '.json')
    filed = json.loads(pending.read_text())
    assert filed['quote']['netting_set'] == CLIENT_SET, 'the pending trade forgot who it is for'
    assert filed['quoted_at'], 'the pending trade is not stamped with when it was given'

    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()
    assert booked['written'] is True, booked
    on_disk = json.loads(quoting_client.read_text())
    node = deal_at(on_disk, booked['deal_path'])

    parent = set_paths(quoting_client)[CLIENT_SET]
    assert booked['deal_path'].startswith(parent + '/'), booked['deal_path']
    assert node['Instrument']['.Deal']['Object'] == 'StructuredDeal'
    assert [child['Instrument']['.Deal']['Reference'] for child in node['Children']] == [
        leg['reference'] for leg in quote['legs']]
    assert [child['Instrument']['.Deal']['Buy_Sell'] for child in node['Children']] == [
        {'Buy': 'Sell', 'Sell': 'Buy'}[leg['buy_sell']] for leg in quote['legs']]

    # and the control: a quote naming no netting set cannot book on a recorded desk
    house = quote_of('ZeroCostCollar', COLLAR)
    assert house['netting_set'] is None
    before = quoting_client.read_bytes()
    at_root = CLIENT.post('/book/quote', json={'quote_id': house['quote_id']})
    assert at_root.status_code == 422 and quoting_client.read_bytes() == before


def test_the_desks_quotes_are_listed_newest_first_with_where_each_stands(quoting_client):
    """`/book/quotes` is every pending file under the desk's tmp, one row each, newest first: a
    collar quoted for the client by one seat and accepted, then a collar quoted for nobody by
    another. The later reads first and quoted only; the earlier reads booked where its acceptance
    landed it, `lsn` null on a desk that records nothing, and under the collar's own reference,
    `ZeroCostCollar-` and its quote id's first eight. Every cell is the pending file's own, so a row
    says what `/book/quote/{id}` says; a sheet beside a file is not a quote. The collar booked
    between a trade ahead of it and one behind, the trade ahead deleted moves it to that trade's
    path while the one behind takes its own: the row's reference still names the collar.

    Killing mutations: the rows sorted oldest first, which lists the accepted collar first; and the
    reference read off the book at the path the acceptance wrote, which names the trade behind.
    """
    def booking(reference):
        assert CLIENT.post('/book/deals', content=dump({
            'action': 'add', 'deal': dict(CASHFLOW, Reference=reference),
            'parent_reference': CLIENT_SET, 'quantity': 1.0,
            'execution_reference': 'EXEC-' + reference}), headers=JSON).json()['written'] is True

    booking('AHEAD')
    first = quote_of('ZeroCostCollar', COLLAR, netting_set=CLIENT_SET, actor='desk-a')
    booked = CLIENT.post('/book/quote', json={'quote_id': first['quote_id']}).json()
    second = quote_of('ZeroCostCollar', COLLAR, actor='desk-b')
    assert booked['written'] is True, booked
    booking('BEHIND')

    def row(quote, seat, landed, accepted=None):
        filed = CLIENT.get('/book/quote/{}'.format(quote['quote_id'])).json()
        return {'quote_id': quote['quote_id'], 'structure': 'ZeroCostCollar', 'variation': 'floor',
                'reference': 'ZeroCostCollar-' + quote['quote_id'][:8],
                'netting_set': quote['netting_set'], 'net': quote['net'], 'currency': 'USD',
                'charged_on': quote['charged_on'], 'premium': quote['premium'],
                'quoted_at': filed['quoted_at'], 'quoted_by': seat, 'portfolio': 'service',
                'accepted': accepted, 'booked': landed, 'stands': 'booked' if landed else 'quoted',
                'firm_until': None}

    def listed():
        read = CLIENT.get('/book/quotes').json()
        assert (read['firm_seconds'], read['policy_refused']) == (None, None) and read['as_of']
        return read['quotes']

    collar = 'ZeroCostCollar-' + first['quote_id'][:8]
    newer, older = row(second, 'desk-b', None), row(first, 'desk-a', {
        'lsn': booked['recorded']['lsn'], 'deal_path': booked['deal_path']}, booked['accepted'])
    assert older['reference'] == collar
    assert newer['quoted_at'] > older['quoted_at'] and older['netting_set'] == CLIENT_SET
    assert listed() == [newer, older]

    ahead = set_paths(quoting_client)[CLIENT_SET] + '/0'
    assert CLIENT.post('/book/deals', content=dump({
        'action': 'add', 'deal': dict(CASHFLOW, Reference='AHEAD'),
        'parent_reference': CLIENT_SET, 'quantity': -1.0,
        'execution_reference': 'EXEC-AHEAD-CLOSE'}), headers=JSON).json()['written'] is True
    references = {node['Instrument']['.Deal']['Reference']: deal_path for deal_path, node in
                  service.walk_job_deals(json.loads(quoting_client.read_text()))}
    assert (references[collar], references['BEHIND']) == (ahead, booked['deal_path'])
    assert listed() == [newer, older]


def test_the_desks_quotes_are_listed_by_the_instant_each_was_given(quoting, tmp_path):
    """A quote is stamped on the service's own clock with the offset it runs at (`as_of`), so the
    list orders by the instant a stamp names and never by its text: two quotes given either side of
    a clock going back an hour - 00:30 UTC written `01:30+01:00`, then 01:10 UTC written
    `01:10+00:00` - list the later first, behind the quote just given and ahead of one stating no
    time.

    Killing mutation: the rows sorted by their stamps' text, which lists 01:30 ahead of 01:10.
    """
    given = quote_of('ZeroCostCollar', COLLAR)
    filed = json.loads((tmp_path / 'tmp' / (given['quote_id'] + '.json')).read_text())
    # authored here: no verb gives a quote at an instant of the caller's choosing
    for name, stamp in (('summer', '2026-10-25T01:30:00.000+01:00'),
                        ('winter', '2026-10-25T01:10:00.000+00:00'), ('unstamped', None)):
        (tmp_path / 'tmp' / (name + '.json')).write_text(json.dumps(dict(filed, quoted_at=stamp)),
                                                         newline='\n')
    assert [row['quote_id'] for row in CLIENT.get('/book/quotes').json()['quotes']] == [
        given['quote_id'], 'winter', 'summer', 'unstamped']


def test_a_quote_file_that_will_not_read_is_named_on_its_row_and_a_moved_one_is_read_again(
        quoting, tmp_path):
    """The desk's quotes are read off the files under its tmp, each row kept until its file's stamp
    moves. A truncated file is named on its own row - the other quotes still listed, and the read of
    it refused by name in the same words - never a 500 to every seat; and a quote accepted after it
    was listed reads booked on the next list.

    Killing mutations: a file that will not read let through to the list, which refuses every
    seat's whole list for one file; and a kept row answered whatever its file's stamp now says,
    which lists the accepted quote as only quoted still.
    """
    given = quote_of('ZeroCostCollar', COLLAR, netting_set=DEFAULT_SET)
    (tmp_path / 'tmp' / 'broken.json').write_text('{"quote": {"structure"', newline='\n')
    listed = CLIENT.get('/book/quotes')
    assert listed.status_code == 200, listed.text
    rows = {row['quote_id']: row for row in listed.json()['quotes']}
    broken = CLIENT.get('/book/quote/broken')
    assert broken.status_code == 422 and 'quote again' in broken.json()['detail']
    assert rows['broken'] == {'quote_id': 'broken', 'unreadable': broken.json()['detail']}
    assert rows[given['quote_id']]['stands'] == 'quoted'

    assert CLIENT.post('/book/quote', json={'quote_id': given['quote_id']}).json()['written']
    assert {row['quote_id']: row.get('stands') for row in CLIENT.get('/book/quotes').json()[
        'quotes']} == {given['quote_id']: 'booked', 'broken': None}


def test_a_quote_for_a_client_the_book_never_opened_refuses_at_the_ask(quoting_client, tmp_path):
    """A netting set nobody opened refuses while the quote is being ASKED for, naming what was asked
    for and what the book holds, in the XVA verb's own wording.

    At the ask rather than the approval: finding out at the approval is finding out after the
    client has the sheet. Nothing is priced, nothing is filed, the book is untouched, and the
    refusal is a 422 on the salesperson's own call rather than an `error` status to poll for.
    """
    before = quoting_client.read_bytes()
    refused = CLIENT.post('/book/structure', content=dump(
        {'structure': 'ZeroCostCollar', 'params': COLLAR, 'netting_set': 'NOT_A_CLIENT'}),
        headers=JSON)

    assert refused.status_code == 422
    assert 'NOT_A_CLIENT' in refused.json()['detail']
    assert CLIENT_SET in refused.json()['detail'], 'the refusal names the sets the book holds'
    assert not list((tmp_path / 'tmp').glob('*.json')), 'a refused quote filed a pending trade'
    assert quoting_client.read_bytes() == before


def declare_policy(path, **stated):
    """The desk's mandate written onto the live book, or taken off where nothing is stated, plus
    the book's bytes as they now stand.

    The live book is REOPENED because `Book` re-parses on mtime and Windows' file timestamps do not
    resolve two writes inside the same 15ms tick - a gate changing a mandate twice in a row would
    otherwise read the first one back and pass for the wrong reason.
    """
    document = json.loads(path.read_text())
    if stated:
        document['Calc'][structures.Structure.POLICY.name] = dict(stated)
    else:
        document['Calc'].pop(structures.Structure.POLICY.name, None)
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    return path.read_bytes()


def test_a_quote_is_firm_only_for_the_window_the_book_declares(quoting, tmp_path):
    """One quote, one book, three mandates - so this is about the WINDOW and nothing else. The quote
    is given once; only the book's `Quote Policy` moves.

    With `firm_seconds: 0` an approval arriving immediately is outside the window and is refused
    422 naming the age, the window and the remedy, writing NOTHING. With the block taken off, THE
    SAME pending quote books - absence of the policy is the off switch.

    A pending file lacking what the runner files on every quote - here its `quoted_at`, so no age
    can be shown inside any window - is refused by name whatever the window, read or accepted; one
    whose stamp does not read as a time is of no age, which is none inside the window: it reads
    lapsed, with no time its window closes at.

    Killing mutations: the desk's firm window unread, which books a quote past the window it was
    firm for; the unreadable stamp's own refusal dropped, a 500 formatting an age nobody has; the
    file's stamp no longer required, which shows a quote with no stamp; the window's close read
    off a stamp that is no time, which shows its words as when it closes.
    """
    quote = quote_of('ZeroCostCollar', COLLAR, netting_set=DEFAULT_SET)
    pending = tmp_path / 'tmp' / (quote['quote_id'] + '.json')
    assert json.loads(pending.read_text())['quoted_at'], 'the quote was filed unstamped'

    # authored here because no verb files a pending trade with no `quoted_at`
    stale = dict(json.loads(pending.read_text()))
    stale.pop('quoted_at')
    stale['quote'] = dict(stale['quote'], quote_id='unstamped')
    (tmp_path / 'tmp' / 'unstamped.json').write_text(json.dumps(stale, indent=2), newline='\n')

    before = declare_policy(quoting, firm_seconds=0)
    refused = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']})

    assert refused.status_code == 422
    detail = refused.json()['detail']
    assert quote['quote_id'] in detail and 'firm for 0s' in detail, detail
    assert 's ago' in detail, 'the refusal never named the age'
    assert 're-quote' in detail and 'seconds to move' in detail, 'no remedy in the refusal'
    assert quoting.read_bytes() == before, 'a refused approval wrote to the book'
    assert pending.is_file(), 'a refused approval consumed the pending trade'

    # a real window, and a file no runner of this version filed: refused by name, read or accepted
    declare_policy(quoting, firm_seconds=600)
    assert {(answer.status_code, answer.json()['detail']) for answer in (
        CLIENT.post('/book/quote', json={'quote_id': 'unstamped'}),
        CLIENT.get('/book/quote/unstamped'))} == {(422, service.FOREIGN_QUOTE.format('unstamped'))}
    garbled = dict(stale, quoted_at='this morning', quote=dict(stale['quote'], quote_id='garbled'))
    (tmp_path / 'tmp' / 'garbled.json').write_text(json.dumps(garbled, indent=2), newline='\n')
    windowed = quoting.read_bytes()
    shown = CLIENT.get('/book/quote/garbled').json()
    assert (shown['stands'], shown['firm_until']) == ('lapsed', None), shown
    refused = CLIENT.post('/book/quote', json={'quote_id': 'garbled'})
    assert (refused.status_code, refused.json()['detail'].split(',')[0]) == (
        422, 'quote garbled carries a quoted_at that does not read as a time'), refused.text
    assert quoting.read_bytes() == windowed, 'a refused approval wrote to the book'

    # the same quote, the same book, no mandate: it books
    declare_policy(quoting)
    booked = CLIENT.post('/book/quote', json={'quote_id': quote['quote_id']}).json()

    assert booked['written'] is True, booked
    node = deal_at(json.loads(quoting.read_text()), booked['deal_path'])
    assert [child['Instrument']['.Deal']['Buy_Sell'] for child in node['Children']] == [
        {'Buy': 'Sell', 'Sell': 'Buy'}[leg['buy_sell']] for leg in quote['legs']]


def test_the_quotes_list_says_what_each_client_pays_and_what_carries_the_charge(quoting):
    """THE LIST SAYS WHAT THE CLIENT PAYS, beside the net, which is a premium on one quote and a
    figure no cash equals on a solved one: each row carries the quote's own `premium`, amount and
    currency, and `charged_on`, which term carried the desk's charge - a solved collar its strike,
    a strangle solving nothing its premium, the net there being what the client pays.

    Killing mutation: the row reading `net` alone, which lists neither.
    """
    collar = quote_of('ZeroCostCollar', COLLAR)
    strangle = quote_of('Strangle', {'pair': 'USDZAR', 'expiry': '6M', 'notional': AMOUNT,
                                     'notional_currency': 'USD', 'floor': USDZAR * 0.9,
                                     'cap': USDZAR * 1.1})
    rows = {row['quote_id']: row for row in CLIENT.get('/book/quotes').json()['quotes']}

    for quote in (collar, strangle):
        row = rows[quote['quote_id']]
        assert (row['premium'], row['charged_on']) == (quote['premium'], quote['charged_on'])
    assert (rows[collar['quote_id']]['charged_on'], rows[strangle['quote_id']]['charged_on']) == (
        'Strike_Price', 'premium')
    assert rows[strangle['quote_id']]['premium']['amount'] == pytest.approx(
        rows[strangle['quote_id']]['net'], rel=1e-12)


def test_a_quote_read_says_where_each_quote_stands_by_the_window_the_acceptance_refuses_by(
        quoting, tmp_path):
    """Both quote reads answer where each quote stands at the read, measured to the read's own
    `as_of` by the helper the acceptance refuses by. One quote given now and a copy given 700s
    before it: under a 600s window the first is firm until its stamp plus 600s, the copy lapsed 100s
    before the first was given - and its acceptance refused as the read said. A window that will
    not read answers the acceptance's own refusal on every read and every open quote stands
    `refused`; no window, every quote `quoted` with nothing to close.

    Killing mutations: the window's close measured from the read's stamp rather than the quote's,
    which moves every `firm_until`; and the policy's refusal left out of where a quote stands,
    which reads a quote firm that every acceptance refuses.
    """
    given = quote_of('ZeroCostCollar', COLLAR)
    filed = json.loads((tmp_path / 'tmp' / (given['quote_id'] + '.json')).read_text())
    at = datetime.datetime.fromisoformat(filed['quoted_at'])
    stamp = lambda seconds: (at + datetime.timedelta(seconds=seconds)).isoformat(  # noqa: E731
        timespec='milliseconds')
    # authored here: no verb gives a quote at an instant of the caller's choosing
    (tmp_path / 'tmp' / 'aged.json').write_text(json.dumps(dict(filed, quoted_at=stamp(-700))),
                                                newline='\n')

    def stands():
        read = CLIENT.get('/book/quotes').json()
        assert read['as_of'] and read['firm_seconds'] == CLIENT.get('/book/quote/aged').json()[
            'firm_seconds']
        return read['policy_refused'], {row['quote_id']: (row['stands'], row['firm_until'])
                                        for row in read['quotes']}

    declare_policy(quoting, firm_seconds=600)
    assert stands() == (None, {given['quote_id']: ('firm', stamp(600)),
                               'aged': ('lapsed', stamp(-100))})
    one = CLIENT.get('/book/quote/aged').json()
    assert (one['stands'], one['firm_until'], one['firm_seconds']) == ('lapsed', stamp(-100), 600)
    refused = CLIENT.post('/book/quote', json={'quote_id': 'aged'})
    assert refused.status_code == 422 and 'was given 70' in refused.json()['detail']

    declare_policy(quoting, firm_seconds='ten minutes')
    said = CLIENT.post('/book/quote', json={'quote_id': given['quote_id']}).json()['detail']
    assert stands() == (said, dict.fromkeys((given['quote_id'], 'aged'), ('refused', None)))

    declare_policy(quoting)
    assert stands() == (None, dict.fromkeys((given['quote_id'], 'aged'), ('quoted', None)))


def test_a_curve_authored_before_it_carried_its_definition_reads_back_with_a_note(tmp_path):
    """An older book's curve block has quotes and no definition: no tenor on its rows, no
    conventions on the block. The read verb answers it as far as it goes, blank tenors and the
    quotes, with a note naming what is missing and the seat that re-authors it, rather than dying
    on the first missing key.

    Killing mutation: the note naming `configure_curve`, a tool its reader cannot call.
    """
    old = {'instrument': {'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Discount_Rate': '', 'Points': [
        {'Use': 'Yes', 'Descriptor': 'ZAR 3M', 'DealType': 'DepositDeal', 'Quote_Type': 'Par_Rate',
         'Quoted_Market_Value': 7.1, 'Deal': {}}]}}
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(job(
        sections={'Market Prices': {'InterestRatePrices.ZAR': old}}))), indent=2), newline='\n')
    service.BOOK = seed_book(path, indent=2)
    try:
        answer = CLIENT.get('/book/curve')
        assert answer.status_code == 200
        curve = answer.json()['curves']['InterestRatePrices.ZAR']
        assert curve['note'] == (
            "authored without 'Tenor', so it cannot re-roll - a seat holding mark authors the "
            'curve again from its rows')
        assert curve['rows'] == [{'tenor': '', 'security': '', 'quote': 7.1, 'use': 'Yes'}]
        assert 'conventions' not in curve
    finally:
        service.BOOK = None


# --------------------------------------------------------------------------------------------
# The record's three reads for a replica. The rest of this file runs with no spine home, so each
# of these mints its own under tmp and `derivus_spine` is imported HERE, for the reason the
# service imports it inside the function.

RECORDED_SEAT = 'subject-desk-one'
RECORDED_BOOK = 'FX-VANILLA'
#: The two instruments these fills book, as the BYTES they address. A fill CITES its terms and the
#: record holds what it cites, so the home that takes one stores it first.
RECORDED_TERMS = (b'the instrument this home books', b'the instrument its doorbell rings on')
RECORDED_INSTRUMENTS = tuple(hashlib.sha256(terms).hexdigest() for terms in RECORDED_TERMS)
STRANGER = 'subject-nobody'


def recorded_home(home, clips=('EXEC-1',)):
    """The `recorded` home, configured for the service and its actor, with one fill per clip."""
    from derivus_spine import SpineLog

    log = SpineLog(home)
    try:
        for terms in RECORDED_TERMS:
            log.store.put(terms)
        for reference in clips:
            log.append('fill', {
                'instrument': RECORDED_INSTRUMENTS[0], 'quantity': 1000000.0,
                'netting_set': 'CSA-0007',
                'counterparty': 'LEI-5493001KJTIIGC8Y1R12', 'execution_reference': reference},
                actor=RECORDED_SEAT, book=RECORDED_BOOK)
    finally:
        log.close()
    return home


async def rung_by(home, booking):
    """Step the doorbell the way starlette steps it - an ASYNC generator on a loop - with the
    append on a worker thread, which is where the writer's announce really comes from.

    Answers `(every chunk the stream emitted, the beat it parsed, the envelope that rang it)`.
    """
    beats = service.doorbell_beats(heartbeat=0.05)
    sent = [await beats.asend(None)]
    landed = await asyncio.to_thread(booking, home)
    rang = None
    # bounded, because a doorbell that says nothing is a stream of heartbeats and never an end
    for _ in range(20):
        sent.append(await beats.asend(None))
        if sent[-1].startswith('data:'):
            rang = json.loads(sent[-1][len('data:'):])
            break
    # an idle stream says something a proxy will not close over, which is a different yield -
    # bounded, so a stream that says nothing at all is a red gate rather than a suite that hangs
    try:
        idle = await asyncio.wait_for(beats.asend(None), 5.0)
    except asyncio.TimeoutError:
        idle = None
    await beats.aclose()
    return sent, rang, landed, idle


def test_the_doorbell_carries_a_position_and_never_a_fact(recorded):
    """The stream, driven as a stream - the generator the endpoint hands starlette, stepped by this
    gate rather than read off a socket, because a `TestClient` collects a response before it
    answers and a doorbell never completes.

    Three assertions and they are the whole contract. A beat parses to `{lsn, head}` AND NO THIRD
    KEY, so a position is all that reaches the wire; nothing of the booking's body - the instrument
    it names, the counterparty, the reference that makes it one fact - appears in any byte the
    stream emitted, over an append carrying all three; and a stream with nothing to say says the
    comment that keeps a proxy from closing it.
    """
    from derivus_spine import SpineLog

    def booking(home):
        log = SpineLog(home)
        try:
            return log.append('fill', {
                'instrument': RECORDED_INSTRUMENTS[1], 'quantity': 250000.0,
                'netting_set': 'CSA-0007',
                'counterparty': 'LEI-5493001KJTIIGC8Y1R12', 'execution_reference': 'EXEC-RUNG'},
                actor=RECORDED_SEAT, book=RECORDED_BOOK)
        finally:
            log.close()

    home = recorded_home(recorded, clips=())
    sent, rang, landed, idle = asyncio.run(rung_by(home, booking))

    assert sent[0].startswith(':'), 'the opening comment is what registers the listener'
    assert rang == {'head': landed['event_hash'], 'lsn': landed['lsn']}, rang
    assert sorted(rang) == ['head', 'lsn'], 'a third key on the doorbell is a fact on the wire'
    assert idle == ': beat\n\n', 'an idle stream said nothing a proxy would hold the socket for'
    wire = ''.join(sent)
    for secret in ('b' * 64, 'CSA-0007', 'LEI-5493001KJTIIGC8Y1R12', 'EXEC-RUNG', '250000'):
        assert secret not in wire, secret
    assert not service.spine.package().log.WATCHERS, 'a closed stream left its listener behind'


def test_the_frames_read_is_the_twelve_fields_and_the_strip_is_six(recorded):
    """Why a replica needs a read of its own. `/spine/frames` answers what `SpineLog.frames`
    yields, in canonical bytes; `/book/activity` answers six of those fields plus what it tells of
    each - its sentence, who did it and what it opens - and every one of the six it drops is
    something `accept` asks for - the sealed body,
    the two hashes the chain is made of, the tag uniqueness is enforced on and the class the body
    is sealed against. A strip is a reading for a person; a frame is the line itself.
    """
    from derivus_spine import SpineLog, canonical_bytes
    from derivus_spine.log import FRAME_FIELDS

    home = recorded_home(recorded)
    log = SpineLog(home)
    try:
        held = list(log.frames())
    finally:
        log.close()

    served = CLIENT.get('/spine/frames').json()
    assert served['head'] == len(held) == 5
    assert canonical_bytes(served['frames']) == canonical_bytes(held)
    assert sorted(served['frames'][0]) == sorted(FRAME_FIELDS)

    paged = CLIENT.get('/spine/frames', params={'since': 3, 'limit': 1}).json()
    assert [frame['lsn'] for frame in paged['frames']] == [4] and paged['head'] == 5
    assert CLIENT.get('/spine/frames', params={'since': 5}).json()['frames'] == []
    assert CLIENT.get('/spine/frames', params={'since': 'soon'}).status_code == 422

    strip = CLIENT.get('/book/activity').json()['rows']
    assert canonical_bytes(strip) != canonical_bytes(held)
    kept = set(strip[0]) & set(FRAME_FIELDS)
    assert len(kept) == 6 and set(strip[0]) - kept == {
        'summary', 'by', 'deal_path', 'agreement', 'entity', 'changed'}
    assert set(FRAME_FIELDS) - kept == {
        'body', 'entitlement_class', 'event_hash', 'event_version', 'idempotency_tag', 'prev_hash'}

    # and the read OPENS NO BODY, so a crypto-shredded home answers what the hub answers
    shredded = home / 'keys' / 'class_firm.key'
    shredded.rename(shredded.with_name('class_firm.key.aside'))
    assert canonical_bytes(CLIENT.get('/spine/frames').json()['frames']) == canonical_bytes(held)


def test_a_position_below_nought_is_refused_by_both_reads_that_walk_the_record(recorded):
    """The record's positions start at nought, so `?since=-1` names none: the strip and the frames
    read each refuse it by name, as they refuse one that is no whole number.

    Killing mutation: `read_lsn` taking any whole number as a position, where the strip seeds its
    fold at -1 and both answer a page.
    """
    for route in ('/book/activity', '/spine/frames'):
        answer = CLIENT.get(route, params={'since': -1})
        assert (answer.status_code, answer.json()['detail']) == (
            422, service.NOT_AN_LSN.format('-1')), route


def test_a_blob_is_served_by_address_to_a_seat_the_record_admits_to_read_it(recorded, monkeypatch):
    """The second read a replica needs, and the one that is gated. A blob is self-verifying by
    hash, so the serving side needs no trust; what it does need is the asking seat's READ row,
    since the bytes behind a citation are the fact itself. A home declaring no document serves
    everyone, as every other enforcement here does; under one, a seat outside the rows and a read
    nobody signed are refused in the record's own words as a 422.

    Killing mutation: the blob read under no seat, which refuses the seat the record admits.
    """
    from derivus_spine import SpineLog
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    home = recorded_home(recorded, clips=())
    log = SpineLog(home)
    try:
        digest = log.store.put(b'{"USDZAR":18.5}')
        assert CLIENT.get('/spine/blobs/{}'.format(digest)).content == b'{"USDZAR":18.5}'
        blob = log.store.put(canonical_document({
            'grants': [{'subject': RECORDED_SEAT, 'verb': 'admin', 'book': '*'}],
            'read': [{'subject': RECORDED_SEAT, 'class': 'firm'}]}))
        log.append('policy_declared', {'policy': CAPABILITIES_POLICY, 'blob': blob},
                   actor=RECORDED_SEAT, blob_refs=(blob,))
    finally:
        log.close()

    assert CLIENT.get('/spine/blobs/{}'.format(digest),
                      params={'actor': RECORDED_SEAT}).content == b'{"USDZAR":18.5}'
    refused = CLIENT.get('/spine/blobs/{}'.format(digest), params={'actor': STRANGER})
    assert refused.status_code == 422
    assert STRANGER in refused.json()['detail'] and 'read row' in refused.json()['detail']
    assert 'chain-only' in refused.json()['detail'], 'no remedy for a follower that wants none'

    monkeypatch.delenv('DV_SPINE_ACTOR')
    unsigned = CLIENT.get('/spine/blobs/{}'.format(digest))
    assert unsigned.status_code == 422 and 'no actor' in unsigned.json()['detail']
    assert CLIENT.get('/spine/blobs/{}'.format('f' * 64),
                      params={'actor': RECORDED_SEAT}).status_code == 422

    # self-verifying BY HASH on the way out, which is what lets a replica take bytes from anywhere:
    # a file altered under its own address is refused rather than served
    (home / 'blobs' / digest[:2] / digest[2:4] / digest).write_bytes(b'not what it says it is')
    altered = CLIENT.get('/spine/blobs/{}'.format(digest), params={'actor': RECORDED_SEAT})
    assert altered.status_code == 422 and 'hashes to' in altered.json()['detail']
