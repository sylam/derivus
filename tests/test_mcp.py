"""The MCP binding owns no logic, and these gates are what says so.

Every tool is a plain function the decorator registers, so the gates drive the FUNCTIONS against
the service in process (`configure(session=TestClient(...))`) - no stdio, no subprocess, and a tool
that waits is awaited the way a host awaits it. Gated: the import discipline (a thin client stays
thin), the registry carrying real docstrings, the schema tools being the declarations, a booking
that prices, a refusal that writes nothing and carries the engine's own messages, the formatting
round trip that keeps the book diffable, and the notifications a waiting tool keeps its host on.
"""
import ast
import asyncio
import hashlib
import inspect
import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ResourceError, ToolError

import derivus
from derivus_mcp import server as mcp_server
from derivus import service
from test_service import (AMOUNT, BINARY, BOOKED, CASHFLOW, CLIENT, DEFAULT_SET, EQUITY, FACTORS,
                          JSON, OPERATOR_WORDS, RATE, SPOT, UNREAD, VANILLA, Held, block_of, dump,
                          file_world, job, seed_book)

SERVER_FILE = mcp_server.__file__


@pytest.fixture(autouse=True)
def wired():
    """Every gate talks to the in-process service; the transport is torn back down after."""
    saved_home = os.environ.get('DV_SPINE_HOME')
    saved_actor = os.environ.get('DV_SPINE_ACTOR')
    mcp_server.configure(base_url='http://testserver', session=TestClient(service.app))
    yield
    mcp_server.SERVICE = None
    if saved_home is None:
        os.environ.pop('DV_SPINE_HOME', None)
    else:
        os.environ['DV_SPINE_HOME'] = saved_home
    if saved_actor is None:
        os.environ.pop('DV_SPINE_ACTOR', None)
    else:
        os.environ['DV_SPINE_ACTOR'] = saved_actor


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A live book over a temp copy of the one-cashflow job, indent 2 (the formatting gate's
    baseline), backed by a local scratch home and taken down after the gate."""
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(), monkeypatch, indent=2)
    yield path
    service.BOOK = None


def test_the_mcp_server_imports_neither_the_engine_nor_the_add_in():
    """An MCP host launches this package without paying for torch and the engine. An import that
    never executes is still a dependency, so read the SOURCE, not the loaded module - and the
    package `__init__` too, since importing the server runs it.

    Killing mutation: `import pandas` in the server, which a host then pays for at launch.
    """
    imported = set()
    for source in (SERVER_FILE, os.path.join(os.path.dirname(SERVER_FILE), '__init__.py')):
        for node in ast.walk(ast.parse(open(source).read())):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or '').split('.')[0])
    assert imported <= {'asyncio', 'os', 'time', 'requests', 'mcp', 'mcp_types'}, imported
    assert imported.isdisjoint({'derivus', 'torch', 'pandas', 'numpy', 'excel_integration'})


def test_every_tool_is_registered_and_carries_its_contract():
    """The docstring IS the contract a model reads, so an empty one is an undocumented verb; and
    the read-only hints are what let a host run discovery without asking permission to write. A
    par amount is taught one way, `solve_deal`'s, and no contract teaches it by trial pricings.

    Killing mutations: `read_book` registered without its read-only hint, which makes a host ask
    before a model may read the book; `patch_market_values`' example spot written in market terms,
    `19.25`, which a model copies into a field held as the reporting currency per unit; `book_deal`
    teaching a par amount solved by two `price_candidate` calls again; a tool registered that the
    desk's word list does not name, which a refusal may then tell a desk, or a name kept on the
    list after its tool is gone.
    """
    tools = {t.name: t for t in asyncio.run(mcp_server.MCP.list_tools())}
    assert not [name for name, tool in tools.items() if 'trial amount' in tool.description]
    expected = {'list_instrument_types', 'describe_instrument_type', 'describe_calculation_type',
                'describe_factor_type', 'describe_answer', 'describe_configuration',
                'job_skeleton', 'desk_status',
                'read_book', 'read_deal', 'book_deal', 'amend_deal',
                'price_candidate', 'xva_increment', 'solve_deal', 'validate_book',
                'describe_book', 'poll_result', 'fetch_table', 'deal_values', 'configure_book',
                'describe_curve', 'configure_curve', 'set_base_date', 'update_market_quotes',
                'patch_market_values', 'retire_market_overrides', 'describe_securities',
                'configure_securities',
                'verify_securities', 'book_dependencies', 'setup_market',
                'tick_market_from_bloomberg', 'describe_structure', 'solve_structure',
                'book_quote', 'list_quotes', 'approve_ticket',
                'reject_ticket', 'worklist', 'declare_portfolio', 'describe_portfolios',
                'describe_seat',
                'calibrate_spot_model',
                'book_risk_summary', 'xva_view', 'recalc_xva', 'book_diary',
                'close_check', 'book_activity', 'book_markets', 'declare_market', 'declare_close',
                'book_files', 'declare_file',
                'export_settlements', 'file_status', 'file_lifecycle', 'describe_calculations',
                'configure_calculation', 'run_calculation', 'describe_agreements',
                'declare_legal_entity', 'declare_agreement', 'book_positions', 'book_cash',
                'collateral_calls', 'mark_book', 'book_pnl', 'declare_survival_curve',
                'describe_official_calculation', 'declare_official_calculation',
                'book_policy', 'declare_book_policy',
                'describe_credit_limits', 'declare_credit_limits', 'web_view'}
    assert set(tools) == expected
    # the desk's wording gates know every tool by name and no other, but the one a desk word names
    listed = re.search(r'\(\?:(.*)\)', OPERATOR_WORDS['never']['an MCP tool'])[1].split('|')
    assert set(listed) == set(tools) - {'worklist'}
    for name, tool in tools.items():
        assert tool.description and len(tool.description) > 60, f'{name} has no real contract'
    assert '{{"FxRate.ZAR": {{"Spot": {:.5f}}}}}'.format(1 / 19.25) in tools[
        'patch_market_values'].description, "the example spot is off the field's own axis"
    writers ={name for name, tool in tools.items()
               if not (tool.annotations and tool.annotations.read_only_hint)}
    assert writers == {'book_deal', 'amend_deal', 'price_candidate', 'xva_increment',
                       'solve_deal', 'update_market_quotes', 'patch_market_values',
                       'retire_market_overrides', 'tick_market_from_bloomberg', 'solve_structure',
                       'book_quote', 'approve_ticket',
                       'reject_ticket',
                       'declare_portfolio', 'declare_market', 'declare_close', 'declare_file',
                       'export_settlements', 'file_status', 'file_lifecycle',
                       'recalc_xva', 'calibrate_spot_model', 'configure_book', 'configure_curve',
                       'set_base_date', 'configure_securities', 'verify_securities',
                       'setup_market', 'configure_calculation', 'run_calculation',
                       'declare_legal_entity', 'declare_agreement', 'mark_book',
                       'declare_survival_curve', 'declare_official_calculation',
                       'declare_book_policy', 'declare_credit_limits'}


def test_web_view_builds_encoded_deep_links_with_environment(wired):
    """`web_view` constructs a hash-routed deep link against the bound `RF_SERVICE_URL`, encodes
    targets and query params, reports the desk's `environment` read from `/schema`, and refuses
    unknown surfaces by name.

    Killing mutations: `web_link` skipping URL encoding on `target`; or `web_view` omitting
    `environment` from `/schema`.
    """
    link = mcp_server.web_view('trade', target='ZCC 2026/041', params={'view': 'terms'})
    assert link['url'].endswith('/ui/#/trade/ZCC%202026%2F041?view=terms'), link
    assert link['surface'] == 'trade' and link['target'] == 'ZCC 2026/041'
    assert isinstance(link['environment'], dict) and 'name' in link['environment']
    with pytest.raises(mcp_server.ToolError, match='not a web surface'):
        mcp_server.web_view('nonexistent_tab')


def read_resource(uri):
    """One of the server's documents the way a HOST opens it - by URI through the registry, never
    by calling the function behind it. Text comes back as text and the sheet as bytes."""
    return [chunk.content for chunk in asyncio.run(mcp_server.MCP.read_resource(uri))][0]


def test_the_instructions_a_host_shows_are_the_desks_orientation():
    """A desktop host reads the server's instructions once and shows them to the MODEL before it
    calls anything, so they have to be the desk's orientation - where to start, what a deal is
    written in, and the one axis a model gets wrong - rather than this module's maintenance notes.

    Killing mutation: the module docstring installed again, which opens by telling the reader
    which packages this file is allowed to import and never names the strike axis.
    """
    instructions = mcp_server.MCP.instructions

    assert instructions == mcp_server.orientation(True) != mcp_server.__doc__
    assert 'RF_SERVICE_URL' not in instructions, "the maintainer's docstring, not the desk's"
    for said in ('START WITH desk_status', 'solve_structure', '{".Timestamp": "YYYY-MM-DD"}',
                 '{".Percent": 2.5}', 'Strike_Price is on the ENGINE axis', '1/17.50',
                 '{written: false, refused: [...]}', 'book_diary', 'close_check',
                 'QUOTING IS NOT BOOKING', 'book_quote is the ACCEPTANCE', 'approve_ticket',
                 'declare_close', 'export_settlements', 'file_status'):
        assert said in instructions, said


def test_the_host_is_offered_three_walks_and_four_documents():
    """A host renders prompts as commands and resources as documents to open, so both are contract
    the same way a tool schema is: exactly the three walks a desk runs, each taking the arguments
    it needs filled, and the four documents - the book, one schema store, a pending quote, and the
    sheet that goes to the client.

    Killing mutations: a prompt argument dropped or made optional, which offers a host a command
    it cannot fill; the sheet declared `application/json`, which hands a host a zip to render as
    text; the stores kept in a list of the server's own, which refuses a store `/schema` serves.
    """
    prompts = {prompt.name: [(argument.name, argument.required)
                             for argument in (prompt.arguments or [])]
               for prompt in asyncio.run(mcp_server.MCP.list_prompts())}

    assert prompts == {
        'quote_a_structure': [('structure', True), ('pair', True), ('notional', True),
                              ('notional_currency', True), ('expiry', True), ('client', False)],
        'morning_desk_check': []}
    assert [(str(found.uri), found.mime_type)
            for found in asyncio.run(mcp_server.MCP.list_resources())] == [
        ('derivus://book', 'application/json')]
    assert [(found.uri_template, found.mime_type)
            for found in asyncio.run(mcp_server.MCP.list_resource_templates())] == [
        ('derivus://schema/{store}', 'application/json'),
        ('derivus://quote/{quote_id}', 'application/json'),
        ('derivus://quote/{quote_id}/sheet', mcp_server.SHEET_MIME)]
    # a store is any `/schema` publishes, read off it: the calibrations no list here ever named
    assert json.loads(read_resource('derivus://schema/Calibration')) == CLIENT.get(
        '/schema').json()['Calibration']


def test_desk_status_orients_a_model_in_one_call(book, tmp_path, monkeypatch):
    """The call the instructions say to start with, against the in-process service: one answer
    carrying everything the next verb needs - the day the book is valued as of, what it holds,
    every curve with the knots it solved on and the latest print its rows carry, and whether this
    desk can fetch a market at all. The tool is one `service().call`; the composition is the
    verb's.

    `DV_HOME` is the gate's own tmp and `blpapi` does not import (`None` in `sys.modules`), so a
    workstation that happens to carry a terminal and a provisioned map reads the same as a
    sandboxed one. No session is opened either way.

    Killing mutation: the path count read off the declaration rather than the book, which heals
    a thin book behind the desk.
    """
    from test_service import CURVE_ROWS

    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    monkeypatch.setitem(sys.modules, 'blpapi', None)
    bare = mcp_server.desk_status()

    assert set(bare) == {'etag', 'base_date', 'base_currency', 'calculation', 'deals',
                         'netting_sets', 'curves', 'surfaces', 'models', 'xva', 'spine',
                         'terminal'}
    assert isinstance(bare['spine'], dict) and bare['spine']['head_lsn'] >= 1
    assert bare['base_date'] == '2024-06-28' and bare['base_currency'] == 'USD'
    assert {key: bare['calculation'][key] for key in ('Object', 'Currency', 'paths')} == {
        'Object': 'BaseValuation', 'Currency': 'USD', 'paths': 1}
    assert 'MCMC_Simulations is 1' in bare['calculation']['paths_note']
    unquoted = [{'curve': name, 'currency': name, 'snapped': '', 'interpolation': 'Linear',
                 'knots': [], 'held_out': []} for name in ('USD', 'ZAR')]
    assert (bare['deals'], bare['netting_sets'], bare['curves']) == (1, [DEFAULT_SET], unquoted)
    assert bare['terminal'] == {'present': False, 'ticking': None, 'provisioned': False}

    mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS)
    curves = mcp_server.desk_status()['curves']

    assert curves == [unquoted[0], {'curve': 'ZAR', 'currency': 'ZAR', 'snapped': '2024-06-28',
                                    'interpolation': 'Linear',
                                    'knots': [row['tenor'] for row in CURVE_ROWS], 'held_out': []}]


def test_the_diary_reaches_a_model_as_rows_it_can_act_on(book, tmp_path, monkeypatch):
    """The tool is one `service().call` over the book the service already serves, so what a model
    reads is the verb's own rows - the leg, the day, the amount where the compile determines one,
    and `null` where it does not. A cashflow of 250,000.125 rides beside the book's own, whose
    whole amount a rounding leaves standing.

    A `due_before` that is no day is refused in the record's words though the desk keeps no record.

    Killing mutations: the tool composing or rounding the rows, which puts a second reading of the
    schedule between the model and the engine's own; the day read unchecked, a time on it taken.
    """
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    assert mcp_server.book_deal(
        json.loads(dump(dict(BOOKED, Amount=250_000.125))),
        agreement=DEFAULT_SET, quantity=1.0, execution_reference='EXEC-DIARY')['written']
    answer = mcp_server.book_diary()
    assert answer == CLIENT.get('/book/diary').json(), 'the tool composed a reading of its own'

    assert set(answer) >= {'as_of', 'etag', 'result_id', 'rows'}
    assert answer['rows'], 'the one-cashflow book announces nothing'
    assert {row['kind'] for row in answer['rows']} <= {'payment', 'fixing', 'expiry', 'barrier'}
    for row in answer['rows']:
        assert set(row) == {'key', 'instrument', 'reference', 'deal_path', 'leg', 'schedule_index',
                            'kind', 'due_date', 'currency', 'amount', 'determined', 'notional',
                            'index', 'source', 'observed', 'needs', 'reason', 'state',
                            'netting_set', 'agreement', 'counterparty', 'client', 'direction'}
        assert row['amount'] is None or row['determined'] is True

    day = min(row['due_date'] for row in answer['rows'])
    assert mcp_server.book_diary(due_before=day)['rows'] == [
        row for row in answer['rows'] if row['due_date'] <= day]
    refused = CLIENT.get('/book/diary', params={'due_before': day + 'T00:00'})
    assert refused.status_code == 422 and refused.json()['detail'].startswith(
        "'{}T00:00' is not a day".format(day)), refused.text


def test_a_booking_s_value_date_reaches_the_record_and_the_diary_announces_its_premium(
        recorded, tmp_path, monkeypatch):
    """`book_deal` carries the day a booking's consideration settles, and `book_diary` announces
    the premium due that day: one row of the shape every diary row has, the consideration from the
    bank's side in the currency it was agreed in, and on a desk keeping a record the client it is
    with and which way the money moves.

    Killing mutation: `book_deal` not sending the `value_date` it takes, which leaves the premium
    due on no day.
    """
    from test_spine_engine import netting_set

    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    document = json.loads(dump(job()))
    document['Calc']['Deals']['Deals']['Children'].append(
        json.loads(dump(netting_set('CLIENT_A', 'CPTY_A'))))
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    try:
        mcp_server.declare_legal_entity('CPTY_A', 'Client A', actor='subject-desk-one')
        mcp_server.declare_agreement('CLIENT_A', 'CPTY_A', 'ISDA 2002',
                                     json.loads(dump(netting_set('CLIENT_A', 'CPTY_A')))['Instrument']['.Deal'],
                                     actor='subject-desk-one')
        booked = mcp_server.book_deal(
            json.loads(dump(dict(CASHFLOW, Reference='CF-MCP'))), parent_reference='CLIENT_A',
            quantity=1.0, execution_reference='EXEC-MCP', actor='subject-desk-one',
            price=1_000.0, price_currency='ZAR', value_date='2024-07-02')
        assert booked['written'] is True, booked
        (row,) = [row for row in mcp_server.book_diary()['rows'] if row['kind'] == 'premium']
    finally:
        service.BOOK = None
    assert (row['reference'], row['leg'], row['amount'], row['currency'], row['due_date']) == (
        'CF-MCP', 'EXEC-MCP', -1_000.0, 'ZAR', '2024-07-02')
    assert set(row) == {'key', 'instrument', 'reference', 'deal_path', 'leg', 'schedule_index',
                        'kind', 'due_date', 'currency', 'amount', 'determined', 'notional',
                        'index', 'source', 'observed', 'needs', 'reason', 'state',
                        'netting_set', 'agreement', 'counterparty', 'client', 'direction'}


#: The record's tools, which a desk that keeps none lacks.
RECORD_TOOLS = ('close_check', 'book_activity', 'book_markets', 'book_positions',
                'describe_seat', 'book_files', 'declare_file', 'declare_market', 'declare_close',
                'export_settlements', 'file_status', 'file_lifecycle', 'book_cash',
                'collateral_calls', 'mark_book', 'book_pnl', 'declare_legal_entity',
                'declare_agreement', 'describe_agreements', 'declare_portfolio',
                'describe_portfolios', 'worklist', 'approve_ticket', 'reject_ticket',
                'describe_official_calculation', 'declare_official_calculation',
                'book_policy', 'declare_book_policy',
                'describe_credit_limits', 'declare_credit_limits')


def test_a_desk_that_keeps_no_record_is_told_so_and_oriented_without_its_tools(
        tmp_path, monkeypatch):
    """On a `--no-book` box with no home, record tools surface the 404 rather than an empty answer,
    and `orientation(False)` omits record tools while `orientation(True)` adds them."""
    monkeypatch.delenv('DV_SPINE_HOME', raising=False)
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    for name in ('book_activity', 'book_markets', 'describe_agreements',
                 'describe_portfolios', 'describe_official_calculation', 'describe_credit_limits'):
        tool = getattr(mcp_server, name)
        with pytest.raises(ToolError) as refusal:
            tool()
        assert str(refusal.value) == 'refused: ' + service.spine.NO_RECORD, name
    plain, recording = ({tool.name for tool in asyncio.run(mcp_server.MCP.list_tools())
                         if tool.name in mcp_server.orientation(mode)} for mode in (False, True))
    assert recording - plain == set(RECORD_TOOLS) and plain < recording


class Down:
    """A transport whose service is not there, or that meets `error` once the request is sent."""

    def __init__(self, error=None):
        self.error = error

    def request(self, *args, **kwargs):
        raise self.error or __import__('requests').exceptions.ConnectionError('refused')


class Dropped:
    """A transport to the in-process service whose first send meets a connection the service
    closed under it, as a kept-alive one dropped while a request went out does; it counts sends."""

    def __init__(self):
        self.session, self.sent = TestClient(service.app), []

    def request(self, method, url, **kwargs):
        self.sent.append(method)
        if len(self.sent) == 1:
            raise __import__('requests').exceptions.ConnectionError(
                'Remote end closed connection without response')
        return self.session.request(method, url, **kwargs)


def test_a_host_is_shown_the_orientation_of_the_mode_its_service_is_in(
        book, tmp_path, monkeypatch):
    """`orient` reads the mode off the service's status and installs the recording orientation for
    a served book; a service that does not answer leaves what stands."""
    mcp_server.orient()
    assert mcp_server.MCP.instructions == mcp_server.orientation(True) == (
        mcp_server.INSTRUCTIONS + '\n\n' + mcp_server.RECORD)

    mcp_server.configure(base_url='http://nowhere', session=Down())
    mcp_server.orient()
    assert mcp_server.MCP.instructions == (
        mcp_server.INSTRUCTIONS + '\n\n' + mcp_server.RECORD), 'a silent service moved it'


def test_the_record_reads_are_read_only_and_say_what_they_read(book):
    """A host runs discovery without asking permission to write, so every record read carries the
    read-only hint; and each docstring is the model's whole contract for a verb it cannot try out
    on a box with no record.

    Killing mutation: any of them annotated as a writer, which makes a host prompt before a model
    may ask what the book owes.
    """
    tools = {tool.name: tool for tool in asyncio.run(mcp_server.MCP.list_tools())}
    for name, said in (('book_diary', 'determined'), ('close_check', 'legal'),
                       ('book_activity', 'strip'),
                       ('book_markets', 'close'), ('book_positions', 'portfolio'),
                       ('book_files', 'content'), ('describe_seat', 'nodes')):
        assert tools[name].annotations.read_only_hint is True, name
        assert said in tools[name].description, name
        assert name in mcp_server.orientation(True), name


def test_the_strip_and_the_markets_reach_a_model_as_the_record_answers_them(book, recorded,
                                                                            tmp_path, monkeypatch):
    """Each tool is one `service().call`, so what a model reads is the fold's own rows: the strip
    newest last with the head to page from, and the close standing per market with the LSN of the
    one it restated.

    Killing mutation: either tool composing an answer of its own - a `since` it keeps, or the rows
    reversed - which puts a second reading of the record between the model and the log.
    """
    from derivus_spine import SpineLog

    actor, home = 'subject-desk-one', recorded
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    log = SpineLog(home)
    try:
        genesis = log.head()[0]
        vector = log.store.put(b'{"EURUSD":1.0851}')
        log.append('market_declared', {'name': 'official', 'values_hash': vector}, actor=actor)
        first = log.append('official_close_declared',
                           {'market': 'official', 'values_hash': vector}, actor=actor)['lsn']
        log.append('official_close_declared',
                   {'market': 'official', 'values_hash': log.store.put(b'{"EURUSD":1.0857}')},
                   actor=actor)
    finally:
        log.close()

    strip = mcp_server.book_activity()
    assert [row['lsn'] for row in strip['rows']] == list(range(1, first + 2))
    assert strip['lsn'] == first + 1
    assert strip['rows'][-1]['summary'] == 'the official close was declared'
    assert mcp_server.book_activity(since=genesis)['rows'] == strip['rows'][genesis:]
    assert mcp_server.book_activity(limit=1)['rows'] == strip['rows'][-1:]

    markets = mcp_server.book_markets()
    assert markets['lsn'] == strip['lsn']
    assert [close['supersedes_lsn'] for close in markets['closes']] == [first]
    assert [name['name'] for name in markets['names']] == ['official']
    assert markets['snapshots'] == []


def test_the_mark_the_close_the_file_and_the_settlement_reach_a_model_as_four_verbs(
        book, recorded, tmp_path, monkeypatch):
    """The record's four WRITES a model can reach: the mark, the close behind `close_check`'s own
    verdict, the settlement file struck on the market the desk DESIGNATED for the export, and the
    back office saying a row was PAID. Each tool is one `service().call`, so what a model gets is
    the verb's own answer and a refusal is the record's own sentence.

    The last of the four closes the loop the first three leave open: a close over that day names
    the payment UNSETTLED while it stands, a file instructs it, `file_status` says it moved against
    the row's own derived key, and then the next file no longer carries it and nothing is
    unsettled - which is the whole of what a settlement is for.

    The money it moved names the agreement it was paid under, which the record holds the paper of
    or refuses by name.

    Killing mutations: `declare_close` sending a market or a date the caller did not name, which
    closes a board nobody asked about or on a day nobody chose; `export_settlements` posting no
    `due_before`, which the verb refuses - a market passed through is one the verb never reads;
    `file_status` filing under a reference rather than the row's key, which settles nothing the
    export can see; and `file_status` dropping the agreement, which files the payment under none.
    """
    from derivus_spine import SpineLog, policy

    actor, home = 'subject-desk-one', recorded
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    log = SpineLog(home)
    try:
        policy.declare(log, actor, policy.TIERS_POLICY,
                       {'tiers': [{'name': 'desk', 'four_eyes': True}],
                        'designations': {'settlement_export': 'official'}})
    finally:
        log.close()

    with pytest.raises(ToolError) as unmarked:
        mcp_server.export_settlements(due_before='2099-01-01')
    assert 'official' in str(unmarked.value), 'the export resolved a board nothing stands under'

    mcp_server.declare_legal_entity('CPTY_BOOK', 'Book Client', actor=actor)
    mcp_server.declare_agreement('BOOK_SET', 'CPTY_BOOK', 'ISDA 2002', {
        'Object': 'NettingCollateralSet', 'Netted': 'True', 'Collateralized': 'False',
        'Credit_Support_Amounts': {'Counterparty': 'CPTY_BOOK'}}, actor=actor)
    mcp_server.book_deal(json.loads(dump(dict(BOOKED, Amount=AMOUNT))), parent_reference='BOOK_SET',
                         quantity=1.0, execution_reference='EXEC-BOOK', actor=actor)
    marked = mcp_server.declare_market('official')
    closed = mcp_server.declare_close()
    assert closed['market'] == 'official' and closed['date'] == '2024-06-28'
    assert closed['values_hash'] == marked['values_hash'] and closed['supersedes_lsn'] is None
    assert [row['market'] for row in mcp_server.book_markets()['closes']] == ['official']

    exported = mcp_server.export_settlements(due_before='2099-01-01')
    assert exported['market'] == {'name': 'official', 'values_hash': closed['values_hash'],
                                  'lsn': closed['recorded']['lsn']}, 'the close did not move it'
    assert exported['count'] == len(exported['rows']) == 1
    assert exported['totals'] == {'ZAR': AMOUNT}

    unpaid = mcp_server.close_check('2099-01-01')
    assert unpaid['legal'] is True and [row['key'] for row in unpaid['unsettled']] == [
        exported['rows'][0]['key']], 'a close forgot a payment nobody had made'

    settled = mcp_server.file_status(exported['rows'][0]['key'], 'settled', actor=actor)
    assert settled['recorded']['lsn'] > closed['recorded']['lsn']
    assert mcp_server.file_status(exported['rows'][0]['key'], 'settled', actor=actor)[
        'recorded']['lsn'] == settled['recorded']['lsn'], 'saying it twice is two facts'
    assert mcp_server.export_settlements(due_before='2099-01-01')['count'] == 0, \
        'the next file instructs the payment the desk has already made'
    assert mcp_server.close_check('2099-01-01')['unsettled'] == [], \
        'the close still names a payment the back office said had moved'

    money = dict(actor=actor, amount=AMOUNT, asset='ZAR', kind='payment',
                 reference='SETTLEMENT-1', value_date='2024-06-28')
    with pytest.raises(ToolError, match='declare the agreement first'):
        mcp_server.file_status(exported['rows'][0]['key'], 'settled', agreement='CSA-1', **money)
    mcp_server.declare_legal_entity('LEI-1', 'Client One', actor=actor)
    mcp_server.declare_agreement('CSA-1', 'LEI-1', 'ISDA 2002', {
        'Object': 'NettingCollateralSet', 'Netted': 'True', 'Collateralized': 'False',
        'Credit_Support_Amounts': {'Counterparty': 'LEI-1'}}, actor=actor)
    paid = mcp_server.file_status(exported['rows'][0]['key'], 'settled', agreement='CSA-1',
                                  **money)
    assert paid['amount'] == AMOUNT and paid['recorded']['lsn'] > settled['recorded']['lsn']
    assert paid['agreement'] == 'CSA-1'
    assert [row['agreement'] for row in mcp_server.book_cash()['movements']] == ['CSA-1']
    assert mcp_server.book_cash(date='2024-06-28')['balances'] == [
        {'kind': 'payment', 'subject': exported['rows'][0]['key'], 'asset': 'ZAR',
         'amount': AMOUNT, 'movements': 1}]
    assert mcp_server.book_cash(date='2024-06-27')['movements'] == [], 'settled a day later'


def test_a_print_reaches_the_record_through_the_binding(book, recorded, tmp_path, monkeypatch):
    """`file_lifecycle` is one `service().call`: the expiry fixing `close_check` names is printed
    under the seat the tool names, which answers the row, and a consequence comes back as the
    record's own refusal.

    Killing mutations: the tool posting the print's fields beside `event_type` rather than under
    `body`, which the verb reads as no body and refuses; and the tool dropping the seat it names,
    which files the print under the deployment's own.
    """
    from derivus import spine
    from derivus_spine import SpineLog, policy

    actor, home = 'subject-desk-one', recorded
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    log = SpineLog(home)
    try:
        policy.declare(log, actor, policy.FIXINGS_POLICY,
                       {'sources': {'EquityPrice.EQ': ['EXCHANGE']}})
    finally:
        log.close()
    book.write_text(json.dumps(json.loads(dump(job(deals=(),
                                                   factors=dict(FACTORS, **EQUITY)))), indent=2),
                    newline='\n')
    mcp_server.declare_legal_entity('CPTY_EQ', 'Equity Client', actor=actor)
    mcp_server.declare_agreement('EQ_SET', 'CPTY_EQ', 'ISDA 2002', {
        'Object': 'NettingCollateralSet', 'Netted': 'True', 'Collateralized': 'False',
        'Credit_Support_Amounts': {'Counterparty': 'CPTY_EQ'}}, actor=actor)
    mcp_server.book_deal(json.loads(dump(dict(VANILLA, Reference='EQ-OPT'))),
                         parent_reference='EQ_SET', quantity=1.0, execution_reference='EXEC-EQ',
                         actor=actor)
    day = VANILLA['Expiry_Date'].strftime('%Y-%m-%d')

    def waiting():
        return [row['index'] for row in mcp_server.close_check(day)['outstanding']
                if row['kind'] == 'fixing']

    assert waiting() == ['EquityPrice.EQ']
    printed = mcp_server.file_lifecycle('fixing_observed', {
        'index': 'EquityPrice.EQ', 'date': day, 'source': 'EXCHANGE', 'value': 104.0},
        actor='subject-marks')
    assert printed['event_type'] == 'fixing_observed' and waiting() == []
    assert spine.folded(lambda log: log.frame_at(printed['recorded']['lsn'])['actor']) == \
        'subject-marks'
    with pytest.raises(ToolError) as knocked:
        mcp_server.file_lifecycle('knock', {'instrument': 'f' * 64}, actor=actor)
    assert 'apply_lifecycle does not file' in str(knocked.value)


def test_a_survival_curve_reaches_the_book_through_the_binding(book):
    """`declare_survival_curve` is one `service().call`: 150bp flat, struck in dollars and
    discounting on the dollar curve, the recovery stated nowhere, lands as the one 1Y quote of the
    curve's block at the family's declared 40%, the curve the engine solves from it written
    beside, and a spread that is not positive comes back as the service's own refusal with the book
    untouched.

    Killing mutations: the tool sending the spread or the discount curve under another key, which
    the verb reads as none and refuses; the tool stating a recovery of its own beside the family's.
    """
    mcp_server.declare_legal_entity('CPTY_Z', 'Counterparty Z')
    written = mcp_server.declare_survival_curve('CPTY_Z', 150.0, 'USD', 'USD')
    assert (written['block'], written['factor']) == (
        'SurvivalProbPrices.CPTY_Z', 'SurvivalProb.CPTY_Z')
    market = json.loads(book.read_text())['Calc']['MergeMarketData']['ExplicitMarketData']
    block = market['Market Prices']['SurvivalProbPrices.CPTY_Z']['instrument']
    assert (block['Recovery_Rate'], [(row['Tenor'], row['Quoted_Market_Value'])
                                     for row in block['Points']]) == (0.4, [('1Y', 150.0)])
    assert 'SurvivalProb.CPTY_Z' in market['Price Factors']
    before = book.read_bytes()
    with pytest.raises(ToolError) as refused:
        mcp_server.declare_survival_curve('CPTY_Z', 0.0, 'USD', 'USD')
    assert 'positive spread' in str(refused.value) and book.read_bytes() == before


def test_the_fx_strike_axis_is_published_on_the_field_a_model_fills_in():
    """A model books off `describe_instrument_type`, so the axis belongs ON the declaration: the
    field a desk gets wrong is the one that has to say which way round it is and where market
    terms are taken instead. The engine reads no description, so this moves no number.

    Killing mutation: the axis sentence taken off the strike's declaration, which leaves a model
    reading 'the strike' and filling in 17.50 - and the equity barrier beside it, which is NOT on
    this axis, is what says the sweep did not describe every strike in the file.
    """
    strike = mcp_server.describe_instrument_type('FXOptionDeal')['fields']['Strike_Price']
    barrier = mcp_server.describe_instrument_type('FXBarrierOption')['fields']['Barrier_Price']
    equity = mcp_server.describe_instrument_type('EquityBarrierOption')['fields']['Barrier_Price']

    assert 'in `Currency` per unit of `Underlying_Currency`' in strike['description']
    assert '1/17.50' in strike['description'] and 'structure ticket' in strike['description']
    assert barrier['description'].startswith('Barrier price in `Currency` per unit')
    assert 'Underlying_Currency' not in equity['description'], \
        'an equity barrier is not on the FX axis'


#: The tools that sit on a run and therefore have to speak while they sit.
WAITING = ('price_candidate', 'xva_increment', 'solve_deal', 'solve_structure',
           'calibrate_spot_model', 'recalc_xva', 'tick_market_from_bloomberg',
           'verify_securities', 'setup_market', 'mark_book')


def test_no_tool_advertises_the_context_the_sdk_injects():
    """`ctx` is the SDK's injection, not an argument: a host that saw it in the schema would try
    to fill it in, and the model would spend a field guessing at a transport object. Every waiting
    tool takes one now, so the whole registry is read rather than the one that had it first.

    Killing mutation: annotate any tool's `ctx` as something other than `Context` - a `dict`, say -
    and the SDK stops injecting it and advertises it instead.
    """
    tools = {t.name: t for t in asyncio.run(mcp_server.MCP.list_tools())}
    for name, tool in tools.items():
        assert 'ctx' not in tool.input_schema['properties'], name
    assert set(tools['tick_market_from_bloomberg'].input_schema['properties']) == {
        'pairs', 'expiries', 'pillars', 'actor', 'wait_seconds'}


def test_every_waiting_tool_is_async_and_takes_the_context():
    """A desktop host cuts a tool call that stays quiet for about a minute, so a tool that sits on
    a run has to be able to speak while it sits: `async`, with the injected context last.

    Killing mutation: make any one of them `def` again, or drop its `ctx`, and it fails by name.
    """
    for name in WAITING:
        tool = getattr(mcp_server, name)
        assert asyncio.iscoroutinefunction(tool), name
        assert list(inspect.signature(tool).parameters)[-1] == 'ctx', name


def test_the_schema_tools_are_the_declarations():
    """Non-vacuous both ways: the merge carries a known required field, and the containers answer
    is the store's - the thing C2 emitted precisely so this tool needs no engine. A type is found by
    the plain names a desk says for it as well as by its class name: `NDF` is in no class name. A
    type a phrase names WHOLE comes first: `payer swap` is the swap before the swaption, and a
    `deliverable forward` the forward before the non-deliverable one.

    Killing mutations: a type looked up by its class name alone, which answers `NDF` with nothing;
    and the matches left in declaration order, which offers a desk the NDF for a deliverable one.
    """
    listed = mcp_server.list_instrument_types()
    assert listed['groups'] == derivus.schema.mapping['Instrument']['groups']
    assert listed['containers'] == derivus.schema.mapping['Instrument']['containers']
    assert listed['vernacular'] == derivus.schema.mapping['Instrument']['vernacular']
    assert 'FXForwardDeal' in listed['types']

    binary = mcp_server.describe_instrument_type('EquityBinaryOption')
    assert 'Payoff' in binary['required'] and 'digital' in binary['vernacular']
    assert binary['fields']['Buy_Sell']['values'] == ['Buy', 'Sell']
    assert binary['accepts_children'] is False
    assert mcp_server.describe_instrument_type('StructuredDeal')['accepts_children'] is True

    with pytest.raises(ToolError, match='FXForwardDeal'):
        mcp_server.describe_instrument_type('fxforward')
    with pytest.raises(ToolError, match='Close matches: FXNonDeliverableForward$'):
        mcp_server.describe_instrument_type('NDF')
    with pytest.raises(ToolError, match='Close matches: SwapInterestDeal, SwaptionDeal$'):
        mcp_server.describe_instrument_type('payer swap')
    with pytest.raises(ToolError, match='Close matches: FXForwardDeal, FXNonDeliverableForward$'):
        mcp_server.describe_instrument_type('Deliverable Forward')

    calc = mcp_server.describe_calculation_type('BaseValuation')
    assert 'Currency' in calc['fields']
    factor = mcp_server.describe_factor_type('InterestRate')
    assert factor['processes'], 'a curve with no process menu'
    row = mcp_server.describe_answer('XvaRow')
    assert row['fields'] == derivus.schema.mapping['Answer']['types']['XvaRow']
    assert 'cva' in row['always']
    assert 'usage_without' not in mcp_server.describe_answer('CreditLimit')['always']
    with pytest.raises(ToolError, match='is not an answer - one of: .*XvaRow'):
        mcp_server.describe_answer('cva')
    assert mcp_server.job_skeleton()['Calc']['Calculation']['Object'] == 'BaseValuation'


def test_the_structure_store_is_the_quoting_menu():
    """The whole menu comes off `/schema` with nothing composed here: every structure with its
    sales names, then one opened up - parameters, the VARIATIONS it is dealt as with their own
    legs, recipe. A name that is not a structure refuses with the close match, matching on the
    vernacular too.

    The LIST is a projection of the store and carries enough of it to ask with: the parameter that
    SELECTS a variation is that variation's own, so a menu publishing the shared fields alone hides
    `floor` and `cap` until the entry is opened. And it says whether a direction has to be stated -
    computed from the declarations, so a strip, whose two forms name one level, reads 'required'
    where a forward extra reads 'optional'.

    Killing mutations: each variation's own parameters left off the list, which hides `floor` and
    `cap` until the entry is opened; the structure's close match searched by a spelling of its own
    rather than the deal type's, which finds nothing for ` Collar `.
    """
    listed = mcp_server.describe_structure()
    vernaculars = {entry['name']: entry['vernacular'] for entry in listed['structures']}
    menu = {entry['name']: entry for entry in listed['structures']}

    assert [entry['name'] for entry in listed['structures']] == [
        'Accumulator', 'ForwardExtra', 'RangeAccrual', 'Seagull', 'Straddle', 'Strangle',
        'TargetRedemptionForward', 'ZeroCostCollar']
    assert listed['count'] == 8 and all(vernaculars.values())
    assert 'collar' in vernaculars['ZeroCostCollar']

    assert menu['ForwardExtra']['variations'] == {'floor': ['floor'], 'cap': ['cap']}
    assert menu['Seagull']['variations'] == {'floor': ['floor', 'lower_floor'],
                                             'cap': ['cap', 'upper_cap']}
    assert menu['Accumulator']['variations'] == {'buy': [], 'sell': []}
    assert menu['Straddle']['variations'] == {} and menu['Straddle']['direction'] is None
    assert menu['ForwardExtra']['direction'] == 'optional', 'the level selects a forward extra'
    assert menu['Accumulator']['direction'] == 'required', 'nothing else can select a strip'
    assert 'floor' not in menu['ForwardExtra']['parameters'], (
        'a level is the variation\'s own, not a parameter every form of it shares')

    collar = mcp_server.describe_structure('ZeroCostCollar')
    assert collar['structure'] == 'ZeroCostCollar' and collar['vernacular']
    assert collar['fields'] and collar['recipe'] and set(collar['variations']) == {'floor', 'cap'}
    assert 'protection' in str(collar['variations']), 'the leg the cap is solved against is unnamed'
    assert 'FXOptionDeal' in str(collar['variations'])
    assert collar['variations']['floor']['buys'] == 'quote', 'a client given a floor sells the base'

    for asked in ('collar', ' Collar '):
        with pytest.raises(ToolError, match='Close matches: Seagull, ZeroCostCollar$'):
            mcp_server.describe_structure(asked)
    with pytest.raises(ToolError, match='Close matches: RangeAccrual$'):
        mcp_server.describe_structure('wedding cake')
    cake = mcp_server.describe_structure('RangeAccrual')
    assert cake['fields']['tiers']['col_names'] == ['floor', 'cap', 'coupon']
    assert cake['fields']['tiers']['required'] and 'premium' in cake['fields']


def test_every_describe_tool_takes_the_name_of_what_it_describes_as_name():
    """A model that has called one describe tool spells the next one's argument the same way, so
    each tool describing one named type or structure takes it as `name` and nothing else.

    Killing mutation: any one of them back on a spelling of its own (`deal_type`, `calc_type`,
    `factor_type`), which a host calling it with `name` hears as a missing field.
    """
    tools = {tool.name: tool for tool in asyncio.run(mcp_server.MCP.list_tools())}
    for name in ('describe_instrument_type', 'describe_calculation_type', 'describe_factor_type',
                 'describe_structure', 'describe_answer'):
        assert set(tools[name].input_schema['properties']) == {'name'}, name


@pytest.fixture
def file_book(tmp_path, monkeypatch):
    """The service gates' book naming a market data file (`file_world`), taken down after."""
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    try:
        yield file_world(tmp_path, monkeypatch)
    finally:
        service.BOOK = None


def test_the_book_read_lists_the_factors_of_the_file_it_names(file_book):
    """`read_book` lists the price factors the book PRICES on: a book naming a market data file
    and stating nothing over it lists the file's six. Before, it listed the empty block's none.

    KILLING MUTATION: the factor list read off the document's explicit block, which lists none.
    """
    _, market = file_book
    listed = mcp_server.read_book()['market_data']
    assert listed['file'] == str(market)
    assert listed['factors'] == sorted(json.loads(market.read_text())['MarketData'][
        'Price Factors']) and listed['factor_count'] == 6


def test_a_model_retires_an_override_and_the_files_entry_stands_again(file_book):
    """`retire_market_overrides` is one `service().call`: on a book naming a market data file, the
    ZAR spot patched from the file's 18.5 to 19.25 through `patch_market_values` stands in the
    book's block; retired through the tool, the block states nothing, the market the book prices
    on - the one `read_book` lists the factors of - carries the file's 18.5 among the file's six
    factors, and the file is byte-identical. Retired again, the path the block no longer states
    comes back as the service's 422 naming `'Price Factors'`, the book's bytes standing.

    Killing mutation: the tool posting the paths under `patch` for `retire`, which the service
    reads as a values patch and fails on (`TypeError: unhashable type: 'list'`), the spot standing
    at 19.25.
    """
    book, market = file_book
    filed = market.read_bytes()
    factors = json.loads(filed)['MarketData']['Price Factors']
    assert mcp_server.patch_market_values({'FxRate.ZAR': {'Spot': 19.25}})['written'] is True
    assert block_of(book) == {'Price Factors': {'FxRate.ZAR': dict(factors['FxRate.ZAR'],
                                                                   Spot=19.25)}}

    assert mcp_server.retire_market_overrides([['Price Factors', 'FxRate.ZAR']])['written'] is True
    assert block_of(book) == {}
    assert CLIENT.get('/book/market').json()['market']['Price Factors'] == factors
    assert factors['FxRate.ZAR']['Spot'] == SPOT
    assert mcp_server.read_book()['market_data']['factors'] == sorted(factors)
    assert market.read_bytes() == filed

    before = book.read_bytes()
    with pytest.raises(ToolError, match="^refused: .*'Price Factors'"):
        mcp_server.retire_market_overrides([['Price Factors', 'FxRate.ZAR']])
    assert book.read_bytes() == before


def test_the_file_the_book_names_is_declared_and_listed_through_the_binding(file_book, recorded):
    """`declare_file` and `book_files` are each one `service().call`: the book's market data file,
    named by its path on the service's box, lands under the desk's name as the sha256 of its bytes,
    and the listing is the route's own row beside the book's `MarketDataFile`; a kind that is
    neither a market data file nor a calendar comes back as the record's own refusal.

    Killing mutations: `declare_file` posting the path under another key, which the route reads as
    none and fails; `book_files` composing an answer of its own rather than the route's rows.
    """
    actor = 'subject-desk-one'
    _, market = file_book
    declared = mcp_server.declare_file('risk-neutral', 'market', str(market))
    assert declared['blob'] == hashlib.sha256(market.read_bytes()).hexdigest()
    assert mcp_server.book_files() == {'files': [{
        'name': 'risk-neutral', 'kind': 'market', 'blob': declared['blob'], 'supersedes': None,
        'lsn': declared['recorded']['lsn'], 'actor': actor, 'matches': 'MarketDataFile'}]}
    with pytest.raises(ToolError, match='market, calendar'):
        mcp_server.declare_file('risk-neutral', 'curve', str(market))


def valued(result_id):
    """`deal_values`' deals by reference, for a book whose references are its own."""
    return {deal['reference']: deal['value'] for deal in mcp_server.deal_values(result_id)['deals']}


def test_booking_a_deal_prices_it(book):
    """The whole flow a plain-language booking rides: read the book, price a candidate with the
    file standing still, book the deal, run the book, read the deal's value off the result - held
    to the closed form, so a booking that writes but does not price cannot pass.

    Killing mutation: `price_candidate` posting the candidate under another key, which prices the
    book alone and answers no value for it.
    """
    assert [row['reference'] for row in mcp_server.read_book()['deals']] == [DEFAULT_SET, 'CF1']
    before = book.read_bytes()
    trial = asyncio.run(mcp_server.price_candidate(
        deal=json.loads(dump(dict(BOOKED, Reference='TRIAL')))))
    assert trial['status'] == 'done' and book.read_bytes() == before
    assert valued(trial['result_id'])['TRIAL'] == pytest.approx(
        BOOKED['Amount'] * SPOT * np.exp(-RATE * 2.0), rel=1e-3)

    outcome = mcp_server.book_deal(json.loads(dump(BOOKED)), agreement=DEFAULT_SET,
                                   quantity=1.0, execution_reference='EXEC-CF2')
    assert outcome['written'] is True and outcome['deal_path'] == '0/1'
    assert mcp_server.read_deal('0/1')['deal']['Reference'] == 'CF2'

    run = asyncio.run(mcp_server.price_candidate())
    assert run['status'] == 'done'
    values = valued(run['result_id'])
    assert values['CF2'] == pytest.approx(BOOKED['Amount'] * SPOT * np.exp(-RATE * 2.0), rel=1e-3)


def test_deal_values_answer_the_total_and_every_deal_in_book_order(book):
    """Two deals sharing a reference are two deals: `deal_values` answers the book's total, its
    root row, and each deal under it in book order - the book's own cash flow and one booked under
    its reference, each its amount x spot x e^(-2r), two years out, and the total their sum.

    Killing mutation: the deals answered keyed by reference, which keeps the second and loses the
    first.
    """
    assert mcp_server.book_deal(
        json.loads(dump(dict(BOOKED, Reference='CF1'))),
        agreement=DEFAULT_SET, quantity=1.0, execution_reference='EXEC-DUP')['written'] is True
    answer = mcp_server.deal_values(asyncio.run(mcp_server.price_candidate())['result_id'])
    worth = [amount * SPOT * np.exp(-RATE * 2.0) for amount in (AMOUNT, BOOKED['Amount'])]
    leaf = [deal for deal in answer['deals'] if deal['reference'] != DEFAULT_SET]
    assert [deal['reference'] for deal in leaf] == ['CF1', 'CF1']
    assert [deal['value'] for deal in leaf] == pytest.approx(worth, rel=1e-3)
    assert answer['total'] == pytest.approx(sum(worth), rel=1e-3)


def test_the_increment_tool_answers_the_services_own_increment(tmp_path, monkeypatch):
    """`xva_increment` is the what-if verb asked for an increment: its answer is the service's own
    `stats.Increment` for the same question, a real CVA increment among it, and the book file does
    not move.

    Killing mutation: the tool posting the candidate without `xva_increment`, which prices the book
    plus the call and answers no increment.
    """
    from test_service import SHORT_CALL, netting_set, xva_book
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    path = xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')])])
    try:
        before = path.read_bytes()
        answer = asyncio.run(mcp_server.xva_increment(
            deal=json.loads(dump(SHORT_CALL)), parent_reference='NS_A'))
        submitted = CLIENT.post('/book/price', content=dump(
            {'deal': SHORT_CALL, 'parent_reference': 'NS_A', 'xva_increment': True}),
            headers=JSON).json()
        service.EXECUTOR.queue.join()
        assert answer == dict(CLIENT.get('/results/{}'.format(submitted['result_id'])).json()[
            'stats']['Increment'], result_id=submitted['result_id'], status='done')
        assert answer['cva']['increment'] > 0.0 and path.read_bytes() == before
    finally:
        service.BOOK = None


def test_a_recalc_naming_no_set_relays_what_the_service_queued(tmp_path, monkeypatch):
    """`recalc_xva(netting_sets=[])` names no set and the service queues none: the tool relays that
    answer whole and says nothing of the book, which carries a set.

    Killing mutation: the tool's own hint on an empty queue, which tells a model the book carries
    no netting sets.
    """
    from test_service import netting_set, xva_book
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')])])
    try:
        assert asyncio.run(mcp_server.recalc_xva([])) == {'queued': []}
    finally:
        service.BOOK = None


def test_the_xva_view_answers_one_set_s_row_with_its_profile_and_no_place_on_the_server(
        tmp_path, monkeypatch):
    """`xva_view` lists every set's row and, asked for one by `reference`, answers that row with the
    exposure profile its last run filed - the service's own row, its own profile - and a set never
    run is the service's sentence. The list is its rows and when it was read, never where the
    projection sits on the server, and the tool's contract names no route.

    Killing mutations: the tool dropping the `reference` it takes, which answers the whole list;
    `GET /book/xva` answering the projection's `path`, which the tool relays to a model; the
    contract sending a model to `/book/xva/{reference}/profile`, a route it cannot call.
    """
    from test_service import netting_set, xva_book
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')]),
                        netting_set('NS_B', 'CPTY_B', [dict(VANILLA, Reference='OPT_B')])])
    try:
        assert asyncio.run(mcp_server.recalc_xva(['NS_A']))['last']['status'] == 'done'
        mcp_server.xva_view()
        service.EXECUTOR.queue.join()
        view = mcp_server.xva_view()
        row = {row['reference']: row for row in view['sets']}['NS_A']
        assert set(view) == {'as_of', 'sets', 'funding', 'limits', 'lacks_refused'}
        assert row['status'] == 'done'
        assert view['limits'] == [], 'a desk that keeps no record claimed a credit limit'
        assert mcp_server.xva_view('NS_A') == dict(
            row, profile=CLIENT.get('/book/xva/NS_A/profile').json()['profile'])
        with pytest.raises(ToolError, match="no exposure profile is filed for 'NS_B'"):
            mcp_server.xva_view('NS_B')
    finally:
        service.BOOK = None
    assert '/book/' not in inspect.getdoc(mcp_server.xva_view)


def test_the_increment_tool_asks_of_a_trade_the_book_holds_by_its_path(tmp_path, monkeypatch):
    """`xva_increment` given a `deal_path` asks the increment of the trade the book holds there:
    the call under NS_A answers what it adds to its set, the same answer the service gives the same
    path, and a `reference` the path does not hold refuses in the service's words.

    Killing mutation: the tool dropping `deal_path`, which asks of nothing and is refused; or
    dropping `reference`, which answers for whatever the path holds now.
    """
    from test_service import netting_set, xva_book
    monkeypatch.setenv('DV_HOME', str(tmp_path))
    xva_book(tmp_path, [netting_set('NS_A', 'CPTY_A', [dict(VANILLA, Reference='OPT_A')])])
    try:
        answer = asyncio.run(mcp_server.xva_increment(deal_path='0/0', reference='OPT_A'))
        submitted = CLIENT.post('/book/price', content=dump(
            {'deal_path': '0/0', 'xva_increment': True}), headers=JSON).json()
        service.EXECUTOR.queue.join()
        assert answer == dict(CLIENT.get('/results/{}'.format(submitted['result_id'])).json()[
            'stats']['Increment'], result_id=submitted['result_id'], status='done')
        assert answer['cva']['with'] == answer['cva']['increment'] > 0.0 == answer['cva']['without']
        with pytest.raises(Exception, match="holds 'OPT_A', not 'OPT_Z'"):
            asyncio.run(mcp_server.xva_increment(deal_path='0/0', reference='OPT_Z'))
    finally:
        service.BOOK = None


def test_what_a_trade_made_today_is_pointed_at_the_p_and_l_to_now():
    """The book's mark and a set's value leave a premium the record holds as due out of them, so a
    salesperson reading either for what a trade made today is pointed at the P&L to now: the
    declared sentence of a mark's value says so, and so do the two tools she meets first.

    Killing mutation: `book_risk_summary`'s pointer at `book_pnl` dropped.
    """
    tools = {tool.name: tool.description for tool in asyncio.run(mcp_server.MCP.list_tools())}
    for name in ('book_risk_summary', 'book_positions'):
        assert "`book_pnl`'s read to now" in ' '.join(tools[name].split()), name
    said = derivus.schema.mapping['Answer']['types']['DealMark']['value']['description']
    assert 'a premium the record holds as due' in said and 'P&L to now' in said


def test_the_risk_summary_ranks_by_the_move_each_row_is_read_per(book):
    """`book_risk_summary` leads with what the book moves most per the move a desk reads each
    factor by. On the one-cash-flow book the rand spot's 1% outranks the ZAR curve's basis point,
    though per unit the curve's derivative is twenty times the spot's. The spot read on its pair
    comes whole, the service's own row.

    Killing mutations: the rows ranked by the per-unit `value`, which leads with the curve; or the
    pairs left off the summary.
    """
    summary = mcp_server.book_risk_summary()
    greeks = summary['greeks']
    assert [(row['factor'], row['per']) for row in greeks[:2]] == [
        ('FxRate.ZAR', 'per 1%'), ('InterestRate.ZAR', 'per bp')], greeks
    assert abs(greeks[1]['value']) > abs(greeks[0]['value']), 'the ranking test is vacuous'
    risk = CLIENT.get('/book/risk').json()
    assert summary['pairs'] == risk['pairs'] != [] and summary['vegas'] == risk['vegas']


def test_the_values_of_a_failed_run_are_its_own_error():
    """`deal_values` on a run that skipped the unreadable cash flow answers the run's own error.
    Killing mutation: the status unread - it answers that the result is not a base valuation."""
    result_id = CLIENT.post('/execute', content=dump(job(deals=(CASHFLOW, UNREAD))),
                            headers=JSON).json()['result_id']
    service.EXECUTOR.queue.join()
    with pytest.raises(ToolError, match=r"^run {} failed: the run skipped what it could not price "
                                        r"\(1 Deals Skipped\): FixedCashflowDeal CF_GAP".format(
                                            result_id)):
        mcp_server.deal_values(result_id)


def test_a_margin_target_is_money_and_the_deal_records_what_was_charged(book):
    """A sales margin is an amount in a currency, not a number in whatever the book reports in.
    This book reports DOLLARS and carries a rand rate, so `{'amount': 50000, 'currency': 'ZAR'}`
    crosses at the book's own spot and the deal is solved to mark there - the desk's own side of
    the ticket, at PLUS the margin. What comes back records the charge as agreed, and books with
    it: the field is on every deal, a margin being a property of the ticket. The run read back by
    its id and the outcome the tool answers with is the same answer.

    Killing mutations: the solved value left off the solved deal, which books the trial amount;
    `poll_result` dropping the `stat` it takes, which reads the run back without its deal.
    """
    solved = asyncio.run(mcp_server.solve_deal(
        json.loads(dump(dict(BOOKED, Reference='SLV2'))), 'Amount',
        target={'amount': 50_000.0, 'currency': 'ZAR'}))

    assert solved['status'] == 'done' and abs(solved['residual']) <= 0.01
    assert mcp_server.poll_result(solved['result_id'], 'Solved') == solved
    assert solved['deal']['Amount'] == solved['value']
    assert solved['margin'] == {'amount': 50_000.0, 'currency': 'ZAR',
                                'pricing_currency': 'USD', 'value': 50_000.0 * SPOT}
    assert solved['deal']['Sales_Margin'] == 50_000.0
    assert solved['deal']['Sales_Margin_Currency'] == 'ZAR'

    assert mcp_server.book_deal(
        solved['deal'], agreement=DEFAULT_SET, quantity=1.0,
        execution_reference='EXEC-SLV2')['written'] is True
    run = asyncio.run(mcp_server.price_candidate())
    assert valued(run['result_id'])['SLV2'] == pytest.approx(
        50_000.0 * SPOT, abs=0.01)


def test_the_practical_loop_quotes_to_a_booked_structure(tmp_path):
    """Four tool calls: a Bloomberg-normalized quote block ticks the market, the bootstrap writes
    the surface, `solve_deal` finds the strike marking the option at the target premium, and the
    solved deal books.

    Killing mutation: `patch_market_values` posting the patch under another key, which the verb
    refuses.
    """
    from test_service import FX_OPTION, fx_vol_quotes
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(sections={'Bootstrapper Configuration': {'FXVol': {}}}),
                             indent=2)
    try:
        ticked = mcp_server.update_market_quotes(json.loads(dump(fx_vol_quotes())))
        assert ticked['written'] is True and 'FXVol.USD.ZAR' in ticked['new_factors']

        option = json.loads(dump(FX_OPTION))
        outcome = asyncio.run(mcp_server.solve_deal(option, 'Strike_Price', target=500_000.0,
                                                    bounds=[12.0, 30.0]))
        assert outcome['status'] == 'done' and abs(outcome['residual']) <= 0.01

        booked = mcp_server.book_deal(outcome['deal'], agreement=DEFAULT_SET,
                                      quantity=1.0, execution_reference='EXEC-OPT1')
        run = asyncio.run(mcp_server.price_candidate())
        assert booked['written'] is True
        assert valued(run['result_id'])['OPT1'] == pytest.approx(
            500_000.0, abs=0.01)

        # and a values tick moves the mark - the market is live, not a snapshot baked at load
        patched = mcp_server.patch_market_values({'FxRate.ZAR': {'Spot': SPOT * 1.02}})
        moved = asyncio.run(mcp_server.price_candidate())
        assert patched['written'] is True
        assert valued(moved['result_id'])['OPT1'] > 550_000.0
    finally:
        service.BOOK = None


def test_the_quoting_day_runs_from_a_structure_name_to_a_booked_collar(tmp_path, monkeypatch):
    """The structures layer end to end: the market ticks off a quote block; `solve_structure`
    quotes a zero-cost collar against the live book, both legs priced and the cap solved to a zero
    net, off the structure's own declaration; the quote and its sheet land in `DV_HOME/tmp` as one
    pending trade; `book_quote` approves it; `list_quotes` reads the charged collar first, quoted
    only, and the approved one where it landed; the book marks the collar, legs and all.

    `DV_HOME` is set for real - where a pending trade waits is the contract under test.

    Killing mutations: `solve_structure` dropping the margin it takes, which quotes the charged
    collar at zero cost; `list_quotes` unregistered, which the registry gate names;
    `price_candidate` dropping the `quote_id` it takes, which prices the book alone.
    """
    from test_service import fx_vol_quotes
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(sections={'Bootstrapper Configuration': {'FXVol': {}}}),
                             monkeypatch, indent=2)
    try:
        ticked = mcp_server.update_market_quotes(json.loads(dump(fx_vol_quotes())))
        assert ticked['written'] is True and 'FXVol.USD.ZAR' in ticked['new_factors']

        # the level a client names is the VARIATION's own parameter, and stating it is what
        # selects the form - a floor is the exporter's collar
        menu = mcp_server.describe_structure('ZeroCostCollar')
        declared = dict(menu['fields'], **menu['variations']['floor']['fields'])
        assert set(declared) >= {'pair', 'expiry', 'notional', 'notional_currency', 'floor'}
        # a structure may take its expiry as a tenor or as a date - the declaration says which
        expiry = ({'.Timestamp': '2025-06-28'}
                  if declared['expiry']['widget'] == 'DatePicker' else '1Y')
        # this book's FxRate.ZAR carries 18.5 USD per ZAR, so the pair's MARKET quote is its
        # reciprocal: the desk asks in market terms and the runner does the inversion, which is
        # the convention under test. A floor 5% out of the money.
        asked = {'pair': 'USDZAR', 'expiry': expiry, 'notional': 1_000_000.0,
                 'notional_currency': 'USD', 'floor': 0.95 / SPOT}
        quote = asyncio.run(mcp_server.solve_structure(
            'ZeroCostCollar', asked, netting_set=DEFAULT_SET))

        assert quote['structure'] == 'ZeroCostCollar' and quote['quote_id']
        assert len(quote['legs']) == 2 and 'protection' in {leg['role'] for leg in quote['legs']}
        assert [leg for leg in quote['legs'] if leg['solved']], 'nothing was solved'
        # zero cost is the CONTRACT - and two worthless legs would satisfy it vacuously
        assert quote['net'] == pytest.approx(0.0, abs=1.0)
        assert min(abs(leg['premium']) for leg in quote['legs']) > 1.0

        # the same collar with the desk's charge in it: a margin is an amount in the currency it
        # was agreed in, and the client's paper is worth MINUS it
        charged = asyncio.run(mcp_server.solve_structure(
            'ZeroCostCollar', asked, netting_set=DEFAULT_SET,
            margin={'amount': 500.0, 'currency': 'ZAR'}))
        assert charged['margin']['value'] == pytest.approx(500.0 * SPOT, rel=1e-12)
        assert charged['net'] == pytest.approx(-500.0 * SPOT, abs=1.0)
        assert charged['deal']['Sales_Margin'] == 500.0

        pending = quote['files']['quote']
        assert os.path.dirname(pending) == str(tmp_path / 'home' / 'tmp')
        assert quote['files']['sheet'] or quote['files']['sheet_note']
        with open(pending, encoding='utf-8') as handle:
            assert json.load(handle)['deal'], 'the pending file is not the trade it stands for'

        # what a host is handed is a URI it can open, not a path on the service's disk
        assert quote['resources'] == {
            'quote': 'derivus://quote/{}'.format(quote['quote_id']),
            'sheet': 'derivus://quote/{}/sheet'.format(quote['quote_id'])}
        assert json.loads(read_resource(quote['resources']['quote']))['deal'] == quote['deal']
        if quote['files']['sheet']:
            assert read_resource(quote['resources']['sheet'])[:2] == b'PK'
        else:
            with pytest.raises(ResourceError, match='derivus'):
                read_resource(quote['resources']['sheet'])

        # the what-if of a quote is asked by its id, and is the run the service gives that id
        trial = asyncio.run(mcp_server.price_candidate(quote_id=quote['quote_id']))
        assert trial['status'] == 'done' and trial['result_id'] == CLIENT.post(
            '/book/price', json={'quote_id': quote['quote_id']}).json()['result_id']

        booked = mcp_server.book_quote(quote['quote_id'])
        assert booked['written'] is True and 'validate' not in booked
        listed = mcp_server.list_quotes()['quotes']
        assert [(row['quote_id'], row['booked'], row['reference']) for row in listed] == [
            (charged['quote_id'], None, charged['deal']['Reference']),
            (quote['quote_id'], {'lsn': booked['recorded']['lsn'], 'deal_path': booked['deal_path']},
             quote['deal']['Reference'])]
        node = mcp_server.read_deal(booked['deal_path'])
        assert len(node['children']) == 2, 'the structure booked without its legs'

        run = asyncio.run(mcp_server.price_candidate())
        assert valued(run['result_id'])[
            node['deal']['Reference']] == pytest.approx(quote['net'], abs=1.0)
        assert os.path.isfile(pending), 'the pending trade is an audit trail, not a scratch file'

        with pytest.raises(ToolError, match='holds no quote under that id'):
            mcp_server.book_quote('nothing-was-ever-quoted-under-this')
    finally:
        service.BOOK = None


def test_a_quote_answers_the_pillars_a_vega_reaches_and_its_resource_every_one(
        tmp_path, monkeypatch):
    """A leg's `spread` is one row per quoted pillar, and on a book quoting a two-way a one-year
    collar's vega reaches some of them: `solve_structure` answers those rows alone, their costs
    still the leg's `spread_charge`, and the quote resource keeps every quoted pillar a leg.

    Killing mutation: the tool answering the legs as the quote filed them, which hands a model
    every pillar the surface quotes at a vega of zero.
    """
    from test_service import COLLAR, QUOTE_SPREAD, fx_vol_quotes
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    quotes = json.loads(dump(fx_vol_quotes()))
    points = quotes['FXVolPrices.USD.ZAR']['instrument']['Points']
    for point in points:
        point['Quoted_Bid'] = point['Quoted_Market_Value'] - 0.5 * QUOTE_SPREAD
        point['Quoted_Ask'] = point['Quoted_Market_Value'] + 0.5 * QUOTE_SPREAD
    path = tmp_path / 'book.json'
    service.BOOK = seed_book(path, job(sections={'Bootstrapper Configuration': {'FXVol': {}}}),
                             monkeypatch, indent=2)
    try:
        assert mcp_server.update_market_quotes(quotes)['written'] is True
        quote = asyncio.run(mcp_server.solve_structure('ZeroCostCollar', COLLAR))
        filed = json.loads(read_resource(quote['resources']['quote']))['quote']
    finally:
        service.BOOK = None

    for answered, whole in zip(quote['legs'], filed['legs'], strict=True):
        assert len(whole['spread']) == len(points) > len(answered['spread']) > 0
        assert answered['spread'] == [row for row in whole['spread'] if row['vega']]
        assert sum(row['cost'] for row in answered['spread']) == pytest.approx(
            answered['spread_charge'], rel=1e-12)
        assert {key: value for key, value in answered.items() if key != 'spread'} == {
            key: value for key, value in whole.items() if key != 'spread'}


def test_a_recorded_desk_books_and_accepts_through_the_binding(recorded, tmp_path, monkeypatch):
    """THE WARNING CLOSES: a desk that keeps a record books through these tools. `book_deal` carries
    the signed quantity, the execution reference and the seat the service demands under a home, and
    without them it refuses in the SERVICE's own words rather than in a paraphrase here. Booked
    back to nothing, `read_book` says each node of the deal holds nothing on the record, its set
    carrying no position of its own.

    And the desk tier under four eyes runs through the binding exactly as it does through the
    service: the acceptance books the trade PENDING into the node the quote named, `approve_ticket`
    under another seat clears it, and a second acceptance is told it is already booked; the tree
    and the worklist read back what waits. Nothing is monkeypatched - a real home under tmp, a real
    policy declared through the record's own verb, the fault injected as DATA. Under a capabilities
    document `list_quotes` lists the quote for the seat granted at its node and not for one granted
    beside it.

    Killing mutations: `solve_structure` not sending the `portfolio` it takes, which books the trade
    at the book and leaves the node the desk named empty; `list_quotes` not forwarding its `actor`,
    an unsigned read listing the quote for the seat beside its node; `read_book` saying no node's
    `closed`, which lists a deal the record holds nothing of as one it holds.
    """
    from derivus_spine import SpineLog, policy
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    from test_service import fx_vol_quotes
    home = recorded
    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))

    client = {'Object': 'NettingCollateralSet', 'Reference': 'CLIENT_A', 'Netted': 'True',
              'Collateralized': 'False', 'Agreement_Currency': 'USD', 'Balance_Currency': 'USD',
              'Funding_Rate': 'USD', 'Liquidation_Period': 0.0, 'Settlement_Period': 0.0,
              'Credit_Support_Amounts': {'Counterparty': 'CPTY_A'}}
    document = json.loads(dump(job(
        sections={'Bootstrapper Configuration': {'FXVol': {}}})))
    document['Calc']['Deals']['Deals']['Children'].append(
        {'Instrument': {'.Deal': client}, 'Children': []})
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(document, indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    try:
        mcp_server.declare_legal_entity('CPTY_A', 'Client A', actor='subject-desk-one')
        mcp_server.declare_agreement('CLIENT_A', 'CPTY_A', 'ISDA 2002', client,
                                     actor='subject-desk-one')
        assert mcp_server.update_market_quotes(json.loads(dump(fx_vol_quotes())))['written']
        deal = {'Object': 'FixedCashflowDeal', 'Reference': 'CF-RECORDED', 'Currency': 'ZAR',
                'Discount_Rate': 'ZAR', 'Amount': 250_000.0,
                'Payment_Date': {'.Timestamp': '2026-06-28'}}

        with pytest.raises(ToolError, match='quantity'):
            mcp_server.book_deal(deal, parent_reference='CLIENT_A')
        with pytest.raises(ToolError, match='execution_reference'):
            mcp_server.book_deal(deal, parent_reference='CLIENT_A', quantity=-250_000.0)

        booked = mcp_server.book_deal(deal, parent_reference='CLIENT_A', quantity=-250_000.0,
                                      execution_reference='EXEC-11', actor='subject-desk-one')
        assert booked['written'] is True and booked['recorded']['lsn']
        assert [row['closed'] for row in mcp_server.read_book()['deals']
                if row['reference'] in ('CLIENT_A', 'CF-RECORDED')] == [None, False]
        assert mcp_server.book_deal(deal, parent_reference='CLIENT_A', quantity=250_000.0,
                                    execution_reference='EXEC-12', actor='subject-desk-one')[
            'written'] is True
        assert [row['closed'] for row in mcp_server.read_book()['deals']
                if row['reference'] in ('CLIENT_A', 'CF-RECORDED')] == []

        log = SpineLog(home)
        try:
            policy.declare(log, 'subject-desk-one', policy.TIERS_POLICY,
                           {'tiers': [{'name': 'desk', 'four_eyes': True}]})
        finally:
            log.close()

        quote = asyncio.run(mcp_server.solve_structure('ZeroCostCollar', {
            'pair': 'USDZAR', 'expiry': '1Y', 'notional': 1_000_000.0,
            'notional_currency': 'USD', 'floor': 0.95 / SPOT},
            netting_set='CLIENT_A', actor='subject-desk-one', portfolio='service/FX'))
        assert mcp_server.declare_portfolio('service/FX', actor='subject-desk-one')['path']
        assert [row['path'] for row in mcp_server.describe_portfolios()['portfolios']] == [
            'service/FX']
        pending = mcp_server.book_quote(quote['quote_id'], actor='subject-desk-one')
        assert pending['written'] is True and pending['tier']['name'] == 'desk'
        assert 'no verdict is filed' in pending['waits_on']
        waits = mcp_server.worklist(actor='subject-desk-two')['pending']
        assert [row['key'] for row in waits] == [pending['ticket']]
        held = [row for row in mcp_server.book_positions()['positions']
                if row['portfolio'] == 'service/FX']
        assert [(row['status'], row['pending']) for row in held] == [('pending', 1.0)]

        signed = mcp_server.approve_ticket('subject-desk-two', quote_id=quote['quote_id'])
        assert signed['ticket'] == pending['accepted']['ticket'] == pending['ticket']
        assert (signed['portfolio'], signed['status']) == ('service/FX', 'approved')
        again = mcp_server.book_quote(quote['quote_id'], actor='subject-desk-one')
        assert again['written'] is False and again['booked'], 'a second acceptance booked again'
        assert mcp_server.worklist()['pending'] == []

        log = SpineLog(home)
        try:
            policy.declare_bytes(log, 'subject-desk-one', CAPABILITIES_POLICY, canonical_document(
                {'grants': [{'subject': seat, 'verb': 'validate', 'book': 'service/' + node}
                            for seat, node in (('subject-desk-two', 'FX'),
                                               ('subject-desk-three', 'Rates'))], 'read': []}))
        finally:
            log.close()
        assert [[row['quote_id'] for row in mcp_server.list_quotes(actor=seat)['quotes']]
                for seat in ('subject-desk-two', 'subject-desk-three')] == [[quote['quote_id']], []]
    finally:
        service.BOOK = None


def test_the_official_calculation_reaches_a_model_as_the_record_declares_it(book, recorded):
    """Each tool is one `service().call`: `declare_official_calculation` posts the blocks under
    `calculations` beside the seat and answers the record's position and the document's address,
    `describe_official_calculation` reads them back with that address and position - nulls on a
    record declaring none - and a block the engine refuses is the engine's own sentence, a tool
    error with nothing declared.

    Killing mutation: the tool posting its blocks under another key than `calculations`, which the
    record refuses as a document stating no such section.
    """
    credit = {'Simulation_Batches': 20, 'Funding_Valuation_Adjustment': {
        'Risk_Free_Curve': 'USD', 'Funding_Cost_Interest_Curve': 'USD',
        'Funding_Benefit_Interest_Curve': 'ZAR'}}
    assert mcp_server.describe_official_calculation() == {
        'calculations': None, 'blob': None, 'lsn': None}
    with pytest.raises(ToolError, match='CreditMonteCarlo declares no Simulation_Batchs'):
        mcp_server.declare_official_calculation(
            {'CreditMonteCarlo': {'Simulation_Batchs': 20}}, actor='subject-desk-one')
    assert mcp_server.describe_official_calculation()['lsn'] is None

    declared = mcp_server.declare_official_calculation({'CreditMonteCarlo': credit},
                                                       actor='subject-desk-one')
    assert declared['recorded']['lsn'] == 5 and len(declared['blob']) == 64
    assert mcp_server.describe_official_calculation() == {
        'calculations': {'CreditMonteCarlo': credit}, 'blob': declared['blob'], 'lsn': 5}


def test_the_credit_limits_reach_a_model_as_the_record_declares_them(book, recorded):
    """Each tool is one `service().call`: `declare_credit_limits` posts the limits under `limits`
    beside the seat and answers the record's position and the document's address,
    `describe_credit_limits` reads them back with that address and position - nulls on a record
    declaring none - and a limit on an entity the record does not hold is the service's own
    sentence, a tool error with nothing declared.

    Killing mutation: the tool posting its limits under another key than `limits`, which the
    record refuses as a document stating no such section.
    """
    limit = {'amount': 5_000_000.0, 'currency': 'USD'}
    assert mcp_server.describe_credit_limits() == {'limits': None, 'blob': None, 'lsn': None}
    with pytest.raises(ToolError, match="a limit's entity 'LEI-A' is no legal entity the record"):
        mcp_server.declare_credit_limits({'LEI-A': limit}, actor='subject-desk-one')
    assert mcp_server.describe_credit_limits()['lsn'] is None

    mcp_server.declare_legal_entity('LEI-A', 'Client A', actor='subject-desk-one')
    declared = mcp_server.declare_credit_limits({'LEI-A': limit}, actor='subject-desk-one')
    assert declared['recorded']['lsn'] == 6 and len(declared['blob']) == 64
    assert mcp_server.describe_credit_limits() == {
        'limits': {'LEI-A': limit}, 'blob': declared['blob'], 'lsn': 6}


#: The tools that put work on the hub's compute, value the book where the queue would, or read it as
#: the queue admits a what-if, each with the arguments that carry it to the queue's question.
QUEUED = (('price_candidate', {}), ('validate_book', {}), ('describe_book', {}),
          ('solve_deal', {'deal': json.loads(dump(BOOKED)), 'field': 'Amount'}),
          ('book_risk_summary', {}), ('recalc_xva', {'netting_sets': ['CLIENT_A']}),
          ('xva_increment', {'deal': json.loads(dump(BOOKED)), 'parent_reference': 'CLIENT_A'}),
          ('calibrate_spot_model', {'pair': 'USDZAR'}))

#: The tools whose admitted run is a trip to the terminal, which no test makes: each is asked only
#: as the seats the queue refuses.
TERMINAL = (('setup_market', {'deal_path': '0'}), ('tick_market_from_bloomberg', {}),
            ('verify_securities', {'block': 'fx_spot'}))

#: The queued tool whose run writes the market, so the seat it answers holds `mark` as well.
MARKING = ('calibrate_spot_model',)


@pytest.mark.parametrize('name, arguments, admitted', [
    (*tool, admitted) for tools, admitted in ((QUEUED, True), (TERMINAL, False)) for tool in tools],
    ids=[name for name, _ in QUEUED + TERMINAL])
def test_a_tool_that_asks_the_queue_answers_the_seat_it_names_and_refuses_none(
        name, arguments, admitted, recorded, tmp_path):
    """Under a capabilities document the queue admits a named seat or nothing, so each tool that
    puts work on the hub's compute, or values the book on the request thread, is refused naming no
    seat in the service's own words, refused by name as a seat holding no grant, and answers a seat
    holding `validate` - and `mark`, for the fit that writes the market. A terminal's tools are
    asked only the two refusals, and a box whose
    `blpapi` does not import, which refuses them for the terminal first, skips them. The book
    carries a netting set, the FX vol bootstrapper, a short spot-model ladder and a ticked surface,
    so every tool reaches the queue's question.

    Killing mutation: any one of them not forwarding its `actor`, which the service refuses as
    unnamed.
    """
    from derivus_spine import SpineLog, policy
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    from test_service import SHORT_LADDER, fx_vol_quotes, netting_set
    document = job(sections={'Bootstrapper Configuration': {
        'FXVol': {}, 'LogVar2FJModelParameters': SHORT_LADDER}})
    document['Calc']['Deals']['Deals']['Children'].append(netting_set('CLIENT_A', 'CPTY_A', ()))
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(json.loads(dump(document)), indent=2), newline='\n')
    service.BOOK = service.Book(str(path))
    try:
        mcp_server.declare_legal_entity('CPTY_A', 'Client A', actor='subject-desk-one')
        mcp_server.declare_agreement(
            'CLIENT_A', 'CPTY_A', 'ISDA 2002',
            json.loads(dump(netting_set('CLIENT_A', 'CPTY_A', ())))['Instrument']['.Deal'],
            actor='subject-desk-one')
        assert mcp_server.update_market_quotes(json.loads(dump(fx_vol_quotes())))['written']
        if not admitted and not mcp_server.desk_status()['terminal']['present']:
            pytest.skip('the service refuses a box with no terminal before it asks the seat')
        log = SpineLog(recorded)
        try:
            verbs = ('validate', 'mark') if name in MARKING else ('validate',)
            policy.declare_bytes(log, 'subject-desk-one', CAPABILITIES_POLICY, canonical_document(
                {'grants': [{'subject': 'subject-desk-two', 'verb': verb, 'book': '*'}
                            for verb in verbs], 'read': []}))
        finally:
            log.close()

        def asked(**seat):
            answer = getattr(mcp_server, name)(**arguments, **seat)
            return asyncio.run(answer) if inspect.iscoroutine(answer) else answer

        with pytest.raises(ToolError, match='no actor for this act'):
            asked()
        with pytest.raises(ToolError, match='subject-desk-three'):
            asked(actor='subject-desk-three')
        assert not admitted or asked(actor='subject-desk-two'), name
    finally:
        service.BOOK = None


def test_a_seat_holding_an_act_s_verb_nowhere_is_told_so_before_what_it_named(recorded, book):
    """A SEAT THAT MAY DO AN ACT NOWHERE IS TOLD SO FIRST, in the act's own words, and learns
    nothing of what it named. Under a capabilities document a sales seat holding no `approve`
    signing a ticket nothing carries, and a trader holding no `book` booking a deal that states no
    quantity or execution reference, are each refused as their seat view says it at the book -
    through the route and through the tool - with the denial landed and the oracle holding; a seat
    holding `approve` at the book is told the ticket is not carried, and so is the sales seat
    while no document is in force.

    Killing mutation: the early question removed, which tells the sales seat the ticket is not
    carried and the trader the fields it left out.
    """
    from derivus_spine import SpineLog, oracle, policy
    from derivus_spine.capability import CAPABILITIES_POLICY, canonical_document

    sales, trader, signer, ticket = 'subject-sales', 'subject-fx-trader', 'subject-signer', 'e' * 64
    deal = json.loads(dump(dict(BOOKED, Reference='CF-X')))

    def approved(actor):
        return CLIENT.post('/book/approve', json={'ticket': ticket, 'actor': actor})

    def booked(actor):
        return CLIENT.post('/book/deals', content=dump({'action': 'add', 'deal': deal,
                                                       'actor': actor}), headers=JSON)

    def says(actor, act):
        # what the seat view tells the seat at the book, the one node an empty record has
        [said] = CLIENT.get('/book/seat', params={'actor': actor}).json()['may'][act].values()
        return said

    assert 'nothing on the record carries' in approved(sales).json()['detail']
    log = SpineLog(recorded)
    try:
        policy.declare_bytes(log, 'subject-desk-one', CAPABILITIES_POLICY, canonical_document({
            'grants': [{'subject': sales, 'verb': 'book', 'book': '*'},
                       {'subject': trader, 'verb': 'validate', 'book': '*'},
                       {'subject': signer, 'verb': 'approve', 'book': 'service'}], 'read': []}))
    finally:
        log.close()
    for answer, tool, seat, act in (
            (approved(sales), lambda: mcp_server.approve_ticket(sales, ticket=ticket), sales,
             'approval'),
            (booked(trader), lambda: mcp_server.book_deal(deal, actor=trader), trader, 'fill')):
        said = says(seat, act)
        assert said.startswith('this seat does not '), said
        assert (answer.status_code, answer.json()['code']) == (422, 'not_granted'), answer.text
        assert answer.json()['detail'].startswith(said + '. The refusal is recorded at LSN')
        with pytest.raises(ToolError) as refused:
            tool()
        assert str(refused.value).startswith('not_granted: ' + said), str(refused.value)
    assert 'nothing on the record carries' in approved(signer).json()['detail']
    assert oracle.failed(oracle.report(recorded)) == []


def test_the_configuration_is_declared_and_one_dial_is_set(tmp_path):
    """The two configuration tools end to end, through the in-process service: the store read as
    the declarations with the menu it NAMES resolved beside it, one dial set on the live book, and
    a dial that will not build refused by name with the file untouched. A family's entry is
    published under its name and carries its dials alone, the curve family's under `InterestRate`.

    Killing mutations: `configure_book` posting no dials, which re-bootstraps the entry as it stood;
    the store publishing `aliases` beside an entry's dials.
    """
    from test_service import configured_book, surface_nodes

    path = tmp_path / 'book.json'
    configured_book(path, {'FXVol': {}})
    try:
        declared = mcp_server.describe_configuration()
        families = declared['sections']['Bootstrapper Configuration']['types']
        assert set(families['InterestRate']) == {'fields'}, 'an entry publishes more than its dials'
        assert families['InterestRate']['fields']['Prices']['value'] == 'InterestRate'
        assert 'Tol' in families['InterestRate']['fields']
        assert families['FXVol']['fields']['Grid_Tolerance']['value'] == 1e-4, (
            'not the declared default')
        assert 'HermiteRT' in declared['interpolations']['InterestRate']

        outcome = mcp_server.configure_book(
            'Bootstrapper Configuration', 'FXVol', {'Grid_Tolerance': 0.5})
        assert outcome['written'] is True and outcome['rewrote'] == ['FXVol.USD.ZAR']
        assert json.loads(path.read_text())['Calc']['MergeMarketData']['ExplicitMarketData'][
            'Bootstrapper Configuration'] == {'FXVol': {'Prices': 'FXVol', 'Grid_Tolerance': 0.5}}
        assert surface_nodes(path)

        before = path.read_bytes()
        with pytest.raises(ToolError, match='Sigma_L_Bounds'):
            mcp_server.configure_book('Bootstrapper Configuration', 'LogVar2FJModelParameters',
                                      {'Sigma_L_Bounds': '2.0,0.3'})
        assert path.read_bytes() == before
    finally:
        service.BOOK = None


def test_a_curve_is_described_set_up_and_read_back(book):
    """The two curve tools end to end through the in-process service, which is the whole move the
    ruling asks for: a desk reads what it could set up, states the benchmark rows, and the book
    solves the curve off them.

    `describe_curve` with nothing named carries the SEEDED menu - the curves this workstation's
    seed declares, each with its conventions and its tenor/security rows - and after the set-up it
    carries the book's own block read back as the definition it is, in the same row shape
    `configure_curve` takes. Neither tool owns any of that: both are one call each.

    `interpolation` ROUND TRIPS as the curve's own rule, which is the one thing the two tools carry
    that lives in the section rather than on the block. Killing mutation: the tool dropping it, so
    a model naming a scheme gets the default back and nothing says so.
    """
    from test_service import CURVE_ROWS

    tools = {tool.name: tool for tool in asyncio.run(mcp_server.MCP.list_tools())}
    assert set(tools['describe_curve'].input_schema['properties']) == {'curve'}
    assert set(tools['configure_curve'].input_schema['properties']) == {
        'curve', 'currency', 'rows', 'discount_rate', 'conventions', 'interpolation', 'actor'}

    menu = mcp_server.describe_curve()
    assert menu['curves'] == {} and 'ZAR' in menu['seeded']
    assert menu['seeded']['ZAR']['conventions']['front'] == 'fixings/3M'
    assert {'tenor': '3M', 'security': 'JIBA3M Index'} in menu['seeded']['ZAR']['rows']

    outcome = mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS)
    described = mcp_server.describe_curve('ZAR')
    definition = described['curves']['InterestRatePrices.ZAR']

    assert outcome['written'] is True and outcome['rewrote'] == ['InterestRate.ZAR']
    assert outcome['knots'] == [row['tenor'] for row in CURVE_ROWS]
    assert 'seeded' not in described, 'a named curve is not the menu'
    # the book states no `Price Factor Interpolation`, so the readout says what the curve gets
    assert definition['currency'] == 'ZAR' and definition['interpolation'] == 'Linear'
    assert definition['interpolation_source'] == 'default'
    assert definition['conventions']['fixed_frequency'] == '3M'
    assert definition['rows'] == [dict(row, use='Yes') for row in CURVE_ROWS]

    mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS, interpolation='HermiteRT')
    ruled = mcp_server.describe_curve('ZAR')['curves']['InterestRatePrices.ZAR']
    assert (ruled['interpolation'], ruled['interpolation_source']) == ('HermiteRT', 'curve')

    with pytest.raises(ToolError, match='Cubic'):
        mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS, interpolation='Cubic')
    with pytest.raises(ToolError, match='3Q'):
        mcp_server.configure_curve('ZAR', 'ZAR', [dict(row, tenor='3Q') if row['tenor'] == '5Y'
                                                  else row for row in CURVE_ROWS])


def test_the_date_is_set_by_name_and_the_curve_follows_it(book):
    """A model that can book and quote can also say WHEN. One string, both of the book's dates, and
    every curve block re-rolled onto the day it names - the whole "value this as of" move, with no
    document editing and no second verb to remember.

    Killing mutations: the tool posting the date under any other key (the verb answers 422 naming
    `base_date`); the answer not carrying the date it wrote, which is the only thing a model can
    read the move back off.
    """
    from test_service import CURVE_ROWS

    tools = {tool.name: tool for tool in asyncio.run(mcp_server.MCP.list_tools())}
    assert set(tools['set_base_date'].input_schema['properties']) == {'base_date', 'actor'}
    mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS)
    before = mcp_server.describe_curve('ZAR')

    outcome = mcp_server.set_base_date('2024-09-30')
    described = mcp_server.describe_curve('ZAR')
    rows = described['curves']['InterestRatePrices.ZAR']['rows']

    assert outcome['written'] is True and outcome['base_date'] == '2024-09-30'
    assert outcome['reauthored'] == ['InterestRatePrices.ZAR'] and outcome['held_out'] == []
    assert described['base_date'] == '2024-09-30' and before['base_date'] == '2024-06-28'
    assert rows == before['curves']['InterestRatePrices.ZAR']['rows'], 'a re-roll moved a quote'
    assert json.loads(book.read_text())['Calc']['Calculation']['Base_Date'] == {
        '.Timestamp': '2024-09-30'}

    with pytest.raises(ToolError, match='no date'):
        mcp_server.set_base_date('the thirtieth')


def test_the_ticker_vocabulary_and_its_evidence_are_one_read(book, tmp_path, monkeypatch):
    """The three vocabulary tools against the in-process service, which is the whole move an IPV
    reader needs: read what this desk could quote, say what it quotes, and read every knot back with
    the print behind it. `DV_HOME` is the gate's own tmp, so the seed is the packaged questionnaire
    and the map is this gate's, never the workstation's; no terminal is reached either way.

    Killing mutations: `describe_securities` answering the seed alone, so a knot's evidence needs
    the map file opened beside it; `configure_securities` posting the entry anywhere but under its
    block and key, which the read then answers unchanged.
    """
    from test_service import CURVE_ROWS

    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    tools = {tool.name: tool for tool in asyncio.run(mcp_server.MCP.list_tools())}
    bare = mcp_server.describe_securities('rates')

    assert set(tools['describe_securities'].input_schema['properties']) == {'block'}
    assert set(tools['configure_securities'].input_schema['properties']) == {
        'block', 'key', 'entry', 'actor'}
    assert set(tools['verify_securities'].input_schema['properties']) == {
        'block', 'key', 'securities', 'actor', 'wait_seconds'}
    assert bare['provisioned'] is False and set(bare['seed']) == {'rates'}
    assert bare['used'] == [] and bare['seed']['rates']['ZAR']['prefix'] == 'SASW'

    mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS)
    written = mcp_server.configure_securities('fx_vol', 'pairs', ['USDZAR'])
    answer = mcp_server.describe_securities()
    used = {row['security']: row for row in answer['used']}

    assert written['written'] is True and written['key'] == 'pairs'
    assert 'USDZARV3M BGN Curncy' in written['candidates']
    assert not [name for name in written['candidates'] if name.startswith('EURZAR')]
    assert answer['seed']['fx_vol']['pairs'] == ['USDZAR']
    assert [row['tenor'] for row in answer['used']] == [row['tenor'] for row in CURVE_ROWS]
    assert used['SASW1 BGN Curncy']['quote'] == 7.62 and used['SASW1 BGN Curncy']['use'] == 'Yes'
    assert used['JIBA3M Index']['evidence'] == {'verdict': 'unmapped'}, 'an unverified knot'

    with pytest.raises(ToolError, match='vocabulary block'):
        mcp_server.configure_securities('curves', 'ZAR', {})


def test_a_market_is_set_up_from_what_a_trade_needs(book, tmp_path, monkeypatch):
    """THE TWO MARKET-BUILDING TOOLS ARE THIN. `book_dependencies` is the walk verbatim - the
    CANDIDATE's own factors, each missing one carrying the seed entry that would supply it - and
    `setup_market` is one POST that waits, carrying only the argument it was given.

    A workstation with no terminal refuses at the service, and the model reads that refusal rather
    than a crash: no session is opened here or anywhere.

    WHAT A MODEL RECEIVES IS THE JOB'S OWN OUTCOME - `stats.Setup` with the id and the status
    beside it - held here against a REAL `/results` envelope rather than a flat dict the service
    never emits, which is the only way the shape can be gated at all.

    Killing mutations: the walk composed here out of `validate_book` plus `describe_securities`,
    which answers the BOOK's want-list rather than the candidate's; `setup_market` sending every
    argument it declares, which names a `deal_path` beside a `pair` and the service refuses; the
    raw envelope handed back, which carries `tables` and no `result_id`.
    """
    from test_service import CURVE_ROWS, XCCY

    monkeypatch.setenv('DV_HOME', str(tmp_path / 'home'))
    monkeypatch.setitem(sys.modules, 'blpapi', None)
    tools = {tool.name: tool for tool in asyncio.run(mcp_server.MCP.list_tools())}
    walked = mcp_server.book_dependencies(deal=json.loads(dump(XCCY)))
    rows = {row['factor']: row for row in walked['factors']}

    assert set(tools['book_dependencies'].input_schema['properties']) == {
        'deal_path', 'deal', 'parent_reference'}
    assert set(tools['setup_market'].input_schema['properties']) == {
        'pair', 'deal', 'parent_reference', 'deal_path', 'actor', 'wait_seconds'}
    assert rows['InterestRate.EUR']['supply']['key'] == 'EUR'
    assert rows['FxRate.JPY']['supply'] == {'block': 'fx_spot', 'key': 'USDJPY',
                                            'securities': 1, 'verified': 0}
    assert 'InterestRate.ZAR' not in rows, 'the walk answered for the book, not the candidate'
    assert mcp_server.book_dependencies()['factors'], 'the whole book is a walk too'

    with pytest.raises(ToolError, match='Bootstrapper Configuration'):
        asyncio.run(mcp_server.setup_market(pair='EURZAR'))

    mcp_server.configure_curve('ZAR', 'ZAR', CURVE_ROWS)
    with pytest.raises(ToolError, match='blpapi'):
        asyncio.run(mcp_server.setup_market(pair='EURZAR'))

    # the envelope a finished queued job really answers with: the outcome under its own Stats key,
    # beside the tables and the status `/results` always carries
    landed = {'written': True, 'installed': ['FXVol.EUR.ZAR'], 'refused': [],
              'not_supplied': [], 'check': [], 'seconds': 1.2}
    terminal = Terminal({'status': 'done', 'tables': {}, 'stats': {'Setup': landed}})
    mcp_server.configure(base_url='http://testserver', session=terminal)
    answer = asyncio.run(mcp_server.setup_market(pair='EURZAR'))

    assert answer == dict(landed, result_id='bbg-1', status='done')
    assert 'tables' not in answer, 'the result envelope reached the model instead of the outcome'
    assert terminal.requests[0] == ('POST', 'http://testserver/book/setup', {'pair': 'EURZAR'})

    # past the wait the answer is the pointer it always was, the set-up carrying on service-side
    mcp_server.configure(base_url='http://testserver',
                         session=Terminal({'status': 'running'}))
    waiting = asyncio.run(mcp_server.setup_market(pair='EURZAR', wait_seconds=0.0))

    assert waiting['status'] == 'running' and 'poll_result' in waiting['hint']


def test_a_rejected_booking_is_an_answer_that_wrote_nothing(book):
    """A refusal must reach the model as DATA - the engine's own messages, verbatim - because the
    model's next move is to fix exactly what they name. And it must not have touched the file.

    Killing mutation: a refused booking raised as a tool error, which hides the engine's messages
    behind a failure.
    """
    before = book.read_bytes()
    outcome = mcp_server.book_deal(json.loads(dump(BINARY)), agreement=DEFAULT_SET,
                                   quantity=1.0, execution_reference='EXEC-BIN')

    assert outcome['written'] is False
    assert 'Payoff is required' in outcome['refused']
    assert book.read_bytes() == before


def test_the_store_names_what_must_be_stated(book):
    """WHAT A HOST ASKS is what must be STATED, so `required` is the terms - the fields declaring no
    default, their `value` a blank panel's - and every other field's `value` IS what leaving it out
    means. A model booking the `required` list alone books a live swap.

    KILLING MUTATION: `required` published only where a field declares no value a blank panel shows.
    `SwapInterestDeal` then lists NOTHING - not its currency, not its dates, not its rate - and a
    model reading the store books an empty block that prices at whatever the panel would show.
    """
    swap = mcp_server.describe_instrument_type('SwapInterestDeal')
    assert sorted(swap['required']) == ['Currency', 'Discount_Rate', 'Effective_Date', 'Interest_Rate',
                                        'Maturity_Date', 'Object', 'Pay_Rate_Type', 'Principal', 'Swap_Rate']
    assert 'required' not in swap['fields']['Pay_Timing']

    terms = {'Object': 'SwapInterestDeal', 'Reference': 'SW1', 'Currency': 'ZAR',
             'Discount_Rate': 'ZAR', 'Interest_Rate': 'ZAR',
             'Effective_Date': {'.Timestamp': '2024-06-28'},
             'Maturity_Date': {'.Timestamp': '2026-06-28'}, 'Pay_Rate_Type': 'Fixed',
             'Swap_Rate': 8.0, 'Principal': 1_000_000.0}
    assert mcp_server.book_deal(terms, agreement=DEFAULT_SET, quantity=1.0,
                                execution_reference='EXEC-SW1')['written'] is True


def test_an_amendment_changes_the_value_it_names(book):
    """The 'change a value' flow in plain language: amend the amount, see the deal carry it, see
    the book mark it - and an amendment that breaks the deal is an answer, not a write.

    Killing mutation: `amend_deal` posting no fields, which answers written over a deal that did not
    move.
    """
    outcome = mcp_server.amend_deal('0/0', {'Amount': 500_000.0})
    assert outcome['written'] is True
    assert mcp_server.read_deal('0/0')['deal']['Amount'] == 500_000.0

    run = asyncio.run(mcp_server.price_candidate())
    assert valued(run['result_id'])['CF1'] == pytest.approx(
        500_000.0 * SPOT * np.exp(-RATE * 2.0), rel=1e-3)

    before = book.read_bytes()
    refused = mcp_server.amend_deal('0/0', {'Discount_Rate': 'GBP'})
    assert refused['written'] is False and refused['refused']
    assert 'validate' not in refused
    assert book.read_bytes() == before


def test_booking_then_closing_offset_is_byte_identical(book):
    """The book is a diffable file: booking a deal and closing it out with an offsetting fill
    leaves the book file byte-identical, with no reformat."""
    before = book.read_bytes()
    deal = json.loads(dump(BOOKED))
    assert mcp_server.book_deal(deal, agreement=DEFAULT_SET, quantity=1.0,
                                execution_reference='EXEC-OPEN')['written'] is True
    assert mcp_server.book_deal(deal, agreement=DEFAULT_SET, quantity=-1.0,
                                execution_reference='EXEC-CLOSE')['written'] is True
    assert book.read_bytes() == before


def test_a_parent_that_takes_no_children_is_refused(book):
    """Booking under an undeclared agreement or non-agreement reference refuses, leaving the file
    untouched."""
    before = book.read_bytes()
    with pytest.raises(ToolError, match='CF1'):
        mcp_server.book_deal(json.loads(dump(BOOKED)), parent_reference='CF1',
                             quantity=1.0, execution_reference='EXEC-P1')
    with pytest.raises(ToolError, match='GHOST'):
        mcp_server.book_deal(json.loads(dump(BOOKED)), parent_reference='GHOST',
                             quantity=1.0, execution_reference='EXEC-P2')
    assert book.read_bytes() == before


def test_the_service_being_down_names_dv_service(book):
    """'Connection refused' tells a model nothing actionable; the refusal names the service and
    how to start it. A request the service took and never answered is told that what it asked may
    still land, never to start the service, which invites a write sent twice.

    Killing mutations: a transport error left to propagate rather than named as the service; a
    read timeout told to start the service.
    """
    mcp_server.configure(base_url='http://nowhere', session=Down())
    with pytest.raises(ToolError, match='DV_Service'):
        mcp_server.read_book()
    mcp_server.configure(base_url='http://nowhere', session=Down(
        __import__('requests').exceptions.ReadTimeout('read timed out')))
    with pytest.raises(ToolError, match='may still land') as unanswered:
        mcp_server.book_deal(json.loads(dump(BOOKED)))
    assert 'Start it' not in str(unanswered.value)


def test_a_read_whose_connection_drops_is_sent_again_and_a_write_never(book):
    """A read meeting a dropped connection is sent once more and answers, in the MCP binding and
    in the add-in's client alike. A write meeting it is refused at once and never sent again,
    since the first may have landed; the book holds nothing it did not.

    Killing mutations: the second send removed, which tells a model the service is down while it
    answers; the second send let through for a POST, which can book a deal twice.
    """
    from excel_integration.service_client import ServiceClient

    def clients(transports):
        return (mcp_server.configure('http://testserver', transports[0]),
                ServiceClient('http://testserver', session=transports[1]))

    reads = [Dropped(), Dropped()]
    for client in clients(reads):
        assert 'Calc' in client.call('GET', '/book')['document']
    assert [read.sent for read in reads] == [['GET', 'GET']] * 2

    writes = [Dropped(), Dropped()]
    binding, add_in = clients(writes)
    asked = {'action': 'add', 'deal': json.loads(dump(BOOKED))}
    with pytest.raises(ToolError, match='not reachable'):
        binding.call('POST', '/book/deals', json=asked)
    with pytest.raises(__import__('requests').exceptions.ConnectionError):
        add_in.call('POST', '/book/deals', json=asked)
    assert [write.sent for write in writes] == [['POST']] * 2
    held = TestClient(service.app).get('/book').json()['document']['Calc']['Deals']['Deals']
    assert [node['Instrument']['.Deal']['Reference']
            for node in held['Children'][0]['Children']] == ['CF1']


def test_execute_hands_back_the_id_when_it_will_not_wait(book):
    """A zero wait is the escape hatch for a long simulation: the id and the way forward travel
    in `hint`, and `poll_result` finishes the story once the queue drains, the whole replay tuple
    in it.

    Killing mutation: the engine version trimmed from the summary.
    """
    run = asyncio.run(mcp_server.price_candidate(wait_seconds=0.0))
    if run['status'] != 'done':  # the worker may still win the race on a tiny book
        assert 'poll_result' in run['hint']
    service.EXECUTOR.queue.join()
    settled = mcp_server.poll_result(run['result_id'])
    assert settled['status'] == 'done'
    assert 'mtm' in settled['tables']
    assert settled['engine_version'] == service.results(run['result_id'])['engine_version']


class Counting:
    """A transport that records every path it carries - how a gate proves a tool REFUSED without
    fetching, rather than fetched and then refused."""

    def __init__(self, inner):
        self.inner, self.paths = inner, []

    def request(self, method, url, **kwargs):
        self.paths.append(url)
        return self.inner.request(method, url, **kwargs)


def held_result(result_id, results):
    service.EXECUTOR.submit(service.Job(result_id, Held(result_id, [], results=results), {}),
                            service.HEAVY)
    service.EXECUTOR.queue.join()


def test_a_run_comes_back_as_shapes_never_cells(book):
    """The minimal-context rule: the model learns the run happened - identity, stats, one line per
    table - and never holds a table's columns or cells unless it asks for a page.

    Killing mutation: the summary handing back each table's column list.
    """
    run = asyncio.run(mcp_server.price_candidate())
    assert set(run) <= {'result_id', 'status', 'plan_hash', 'values_hash', 'engine_version',
                        'seed', 'quasi_seed', 'stats', 'tables', 'waited', 'error'}
    for name, shape in run['tables'].items():
        assert isinstance(shape, str) and 'rows x' in shape, (name, shape)


def test_fetch_table_is_capped_and_a_cube_is_refused():
    """A page is at most 200 rows however much is asked for, and a table wider than 60 columns -
    a simulation cube - is refused BY NAME, with nothing fetched, pointed at the file the service
    serves it whole as.

    Killing mutations: the page cap dropped, which pages all 500 rows; the refusal pointing at a
    screen instead of the file.
    """
    long = pd.DataFrame({'a': np.arange(500.0), 'b': np.arange(500.0)})
    wide = pd.DataFrame(np.zeros((3, 100)), columns=[str(c) for c in range(100)])
    held_result('mcp-caps', {'long': long, 'wide': wide})

    page = mcp_server.fetch_table('mcp-caps', 'long', limit=10_000)
    assert len(page['data']) == 200 and page['rows'] == 500

    counting = Counting(TestClient(service.app))
    mcp_server.configure(base_url='http://testserver', session=counting)
    with pytest.raises(ToolError, match=r'100 columns wide.*downloads it whole as a CSV file'):
        mcp_server.fetch_table('mcp-caps', 'wide')
    assert not any(path.endswith('/wide') for path in counting.paths)
    whole = CLIENT.get('/results/mcp-caps/wide', params={'format': 'csv'})
    assert whole.status_code == 200 and len(whole.text.splitlines()[0].split(',')) == 101


def test_deal_values_refuses_a_cube_without_fetching():
    """A Monte Carlo's mtm is dates x scenarios; `deal_values` reads its SHAPE and refuses before
    a single cell travels - the recorded transport is the proof.

    Killing mutation: the frame's columns unread before the fetch, which fetches the cube.
    """
    cube = pd.DataFrame(np.zeros((5, 80)), columns=[str(c) for c in range(80)])
    held_result('mcp-cube', {'mtm': cube})

    counting = Counting(TestClient(service.app))
    mcp_server.configure(base_url='http://testserver', session=counting)
    with pytest.raises(ToolError, match='base valuation'):
        mcp_server.deal_values('mcp-cube')
    assert not any('/mtm' in path for path in counting.paths)


def test_a_booking_answer_is_the_booking_not_the_book(book):
    """The booking outcome carries what happened to THIS deal; the rest of the book's troubles
    arrive as counts with a pointer, never as the whole verdict - and say they stood before it:
    beside a binary the file holds without its payoff, a clean booking counts the 1 message and
    the 3 equity factors `validate_book` read before it.

    Killing mutations: the book's whole verdict left on the answer; the pointer saying nothing of
    when the issues arose, which reads as if this booking caused them.
    """
    mcp_server.declare_survival_curve('CPTY_DESK', 100.0, 'USD', 'USD')
    clean = mcp_server.book_deal(json.loads(dump(BOOKED)), agreement=DEFAULT_SET,
                                 quantity=1.0, execution_reference='EXEC-CLEAN')
    assert 'validate' not in clean and 'book_issues' not in clean
    assert clean['written'] is True

    rejected = mcp_server.book_deal(json.loads(dump(BINARY)), agreement=DEFAULT_SET,
                                    quantity=1.0, execution_reference='EXEC-BAD')
    assert 'validate' not in rejected
    assert rejected['written'] is False and rejected['refused']
    assert rejected['book_issues']['deal_messages'] == 1
    assert 'validate_book' in rejected['book_issues']['hint']

    service.spine.book(json.loads(dump(BINARY)), 1.0, 'CPTY_DESK', DEFAULT_SET,
                       'EXEC-EXISTING-BAD', actor_name='desk', book_name='service')
    service.BOOK.read()
    before = mcp_server.validate_book()
    beside = mcp_server.book_deal(json.loads(dump(dict(BOOKED, Reference='CF3'))),
                                  agreement=DEFAULT_SET, quantity=1.0,
                                  execution_reference='EXEC-CF3')
    assert beside['written'] is True and (len(before['deals']), len(before['factors'])) == (1, 3)
    assert beside['book_issues'] == {
        'deal_messages': 1, 'missing_factors': 3,
        'hint': 'outstanding on the book before this booking, apart from what `refused` names: '
                'validate_book lists them'}


class Terminal:
    """A transport that answers a queued submit - the tick's or the set-up's - and then reads a
    scripted `/results` sequence: the tool's own contract with no terminal, no service and no
    socket (the `Down` precedent). The last poll stands once the script runs out."""

    class Reply:
        def __init__(self, payload):
            self.status_code, self.payload, self.text = 200, payload, ''

        def json(self):
            return self.payload

    def __init__(self, *polls):
        self.polls, self.requests = list(polls), []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs.get('json')))
        if url.endswith('/book/bloomberg') or url.endswith('/book/setup'):
            return self.Reply({'result_id': 'bbg-1', 'status': 'queued'})
        return self.Reply(self.polls.pop(0) if len(self.polls) > 1 else self.polls[0])


class Watching:
    """The host's progress channel minus the host: what the gate reads is what the tool told it."""

    def __init__(self):
        self.reported = []

    async def report_progress(self, done, total, note=None):
        self.reported.append((done, total, note))


def test_a_bloomberg_tick_returns_the_finished_payload():
    """A run that is already done comes back as the job's own outcome - a provisioning answer is
    what installed and what was refused, not a shape summary - with the id and the status beside
    it, held against a REAL `/results` envelope; and the None arguments never reach the wire.

    Killing mutations: the arguments nobody stated sent as nulls; the envelope handed back, which
    carries `tables` and buries the outcome under `stats`.
    """
    landed = {'installed': ['FXVol.USD.ZAR'], 'updated': [], 'verified': 42}
    terminal = Terminal({'status': 'done', 'tables': {}, 'stats': {'Bloomberg': landed}})
    mcp_server.configure(base_url='http://testserver', session=terminal)

    answer = asyncio.run(mcp_server.tick_market_from_bloomberg(pairs=['USDZAR']))

    assert answer == dict(landed, result_id='bbg-1', status='done')
    assert terminal.requests[0] == ('POST', 'http://testserver/book/bloomberg',
                                    {'pairs': ['USDZAR']})


def test_a_bloomberg_tick_that_will_not_wait_hands_back_the_id():
    """The same escape hatch `price_candidate` has: past the wait, the id and the way forward travel
    in `hint` - the provisioning is on the service, not in this call.

    Killing mutation: the hint not naming `poll_result`, which leaves a model an id and no verb to
    finish with.
    """
    mcp_server.configure(base_url='http://testserver',
                         session=Terminal({'result_id': 'bbg-1', 'status': 'running'}))

    answer = asyncio.run(mcp_server.tick_market_from_bloomberg(wait_seconds=0.0))

    assert answer['result_id'] == 'bbg-1' and answer['status'] == 'running'
    assert 'poll_result' in answer['hint']


def test_provisioning_reports_its_progress_while_it_runs():
    """A client resets its timeout on each notification, which is what carries the five-minute
    first use - so every poll reaches the context: how long the wait has run, the wait it was
    given, and the run's status carrying the job's own note where it publishes one.

    Killing mutation: report the status alone and both notes collapse to `queued` and `running`,
    leaving a user watching a provisioning with nothing to watch.
    """
    terminal = Terminal(
        {'status': 'queued', 'progress': {'done': 0, 'total': 3, 'note': 'copying the seed'}},
        {'status': 'running', 'progress': {'done': 2, 'total': 3, 'note': 'verifying USDZAR'}},
        {'status': 'done', 'stats': {'Bloomberg': {'installed': ['FXVol.USD.ZAR']}}})
    mcp_server.configure(base_url='http://testserver', session=terminal)
    watching = Watching()

    started = time.monotonic()
    answer = asyncio.run(mcp_server.tick_market_from_bloomberg(ctx=watching))

    assert answer == {'result_id': 'bbg-1', 'status': 'done', 'installed': ['FXVol.USD.ZAR']}
    assert [(total, note) for _, total, note in watching.reported] == [
        (360.0, 'queued - copying the seed'), (360.0, 'running - verifying USDZAR')]
    assert time.monotonic() - started >= 0.5, 'a poll between notifications, not a spin'


def test_a_waiting_tool_notifies_the_host_the_whole_time_it_waits(book):
    """The cadence, against the real queue: the one worker is held for three seconds by a job of
    the store's own, so the candidate really is queued while the tool waits - and a host that cuts
    a call quiet for a minute hears from it about once a second. Nothing is patched.

    Killing mutation: drop the `report_progress` call from `_await_result` and the context records
    nothing; leave it inside an `if progress` and a run publishing no note goes silent too.
    """
    holding = threading.Event()
    service.EXECUTOR.submit(service.Job('mcp-busy', Held('mcp-busy', [], hold=holding), {}),
                            service.HEAVY)
    threading.Timer(3.0, holding.set).start()
    watching = Watching()

    started = time.monotonic()
    # a candidate nothing else prices, so this really queues rather than reading a stored run
    run = asyncio.run(mcp_server.price_candidate(
        deal=json.loads(dump(dict(BOOKED, Reference='BUSY', Amount=3_141_592.0))), ctx=watching))
    waited = time.monotonic() - started

    assert run['status'] == 'done' and waited > 3.0
    assert watching.reported, 'a wait a host hears nothing from is a wait it cuts'
    seconds = [done for done, _, _ in watching.reported]
    assert max(b - a for a, b in zip([0.0] + seconds, seconds + [waited])) <= 5.0
    said = {(total, note) for _, total, note in watching.reported}
    assert (120.0, 'queued') in said and said <= {(120.0, 'queued'), (120.0, 'running')}


def test_an_amendment_naming_a_field_its_type_does_not_declare_is_an_answer_naming_it(book):
    """A misspelt field reaches a model as the refusal naming the key and the deal's type, the
    file untouched, and the field spelt right amends.

    Killing mutation: the amendment's judge removed, which writes `Amout` beside `Amount`.
    """
    before = book.read_bytes()
    refused = mcp_server.amend_deal('0/0', {'Amout': 500_000.0}, reference='CF1')
    assert refused['written'] is False, refused
    assert [message.split(' - ')[0] for message in refused['refused']] == [
        'FixedCashflowDeal declares no Amout']
    assert book.read_bytes() == before
    assert mcp_server.amend_deal('0/0', {'Amount': 500_000.0}, reference='CF1')['written'] is True


def test_a_call_whose_arguments_do_not_read_is_refused_naming_each_and_what_it_takes(book):
    """A tool called as a host calls it, with an argument left out, one stated as what it does not
    take, or one it does not take, answers a refusal naming each and every argument the tool takes
    with what it is, and nothing runs: the calculations stand as they were.

    Killing mutation: `MCP` a plain `MCPServer` again, which answers `2 validation errors for
    configure_calculationArguments ... Input should be a valid dictionary [type=dict_type ...`.
    """
    before = mcp_server.describe_calculations()
    with pytest.raises(ToolError) as misnamed:
        asyncio.run(mcp_server.MCP.call_tool('configure_calculation', {'calculation': 'Desk CVA'}))
    assert str(misnamed.value) == (
        'configure_calculation was not called as it reads, so nothing was done: name is not '
        'stated; calculation is text where it takes an object or null. It takes name (text), '
        'calculation (an object or null, optional)')
    with pytest.raises(ToolError) as bare:
        asyncio.run(mcp_server.MCP.call_tool('describe_calculation_type', {'calc': 'XVA'}))
    assert str(bare.value) == (
        'describe_calculation_type was not called as it reads, so nothing was done: name is not '
        'stated; calc is not one it takes. It takes name (text)')
    assert mcp_server.describe_calculations() == before


def test_a_failure_the_service_has_no_refusal_for_reaches_a_model_as_its_type_and_message(book):
    """The service's 500 for a request no verb refuses carries the exception's type and message,
    and the tool error a model reads relays them, where it once relayed `Internal Server Error`.

    Killing mutation: the service's handler for the unrefused removed.
    """
    mcp_server.configure(base_url='http://testserver',
                         session=TestClient(service.app, raise_server_exceptions=False))
    with pytest.raises(ToolError) as refused:
        asyncio.run(mcp_server.price_candidate(deal={'.Deal': json.loads(dump(BOOKED))}))
    assert str(refused.value) == "error: AttributeError: 'DeferredDeal' object has no attribute 'get'"


def test_a_refusal_reaches_a_model_whole_after_its_kind(recorded, book):
    """The relay raises the service's refusal whole, its kind and then its sentence, and never the
    method or the route: a survival curve for a counterparty the record does not declare, refused
    naming the forty entities it does - over a thousand characters - reaches a model as
    `counterparty: `, the field it refuses, and that sentence to its last word.

    Killing mutation: the relayed body cut at 500 characters, which loses the tail of the list.
    """
    entities = ['LEI-{:020d}'.format(index) for index in range(40)]
    for entity in entities:
        mcp_server.declare_legal_entity(entity, 'Entity ' + entity[-2:])
    with pytest.raises(ToolError) as refused:
        mcp_server.declare_survival_curve('GHOST', 150.0, 'USD', 'USD')
    said = ("counterparty 'GHOST' is no legal entity the record declares - it declares {}: declare "
            'the entity first'.format(', '.join(entities)))
    assert len(said) > 1000 and str(refused.value) == 'counterparty: ' + said
