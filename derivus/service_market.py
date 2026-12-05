########################################################################
# Copyright (C)  Shuaib Osman (vretiel@gmail.com)
# This file is part of Derivus.
#
# Derivus is free for noncommercial use under the terms of the PolyForm
# Noncommercial License 1.0.0. You should have received a copy of the license
# along with Derivus. If not, see
# <https://polyformproject.org/licenses/noncommercial/1.0.0>.
#
# Derivus is distributed WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
########################################################################

"""Market ticking, curves, securities vocabulary, Bloomberg sessions, setup, spot models, and Metronome."""

from .config import Config, ModelParams, as_json
from collections import Counter, OrderedDict, namedtuple
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from .schema import (EXPOSURES, PRICES_KEY, mapping, ancestors, completed, deal_at, declared_block,
                     declared_defaults, declared_factors, declared_fields, declared_settlements,
                     engine_default, explicit, ignored, instrument_of, is_set, job_children,
                     live_deals, netting_sets, partition_market_price, quote_stamps, quote_table,
                     remove_deal,
                     settlement_days, sniff_indent, splice_deal, stated_messages, tables_of,
                     tenor_fields, update_market_quote, validate_instrument, value_message, walk,
                     walk_job_deals, Answer, F, UNSET, emit_answers, holds, read_row, deal_class,
                     stated)
from .spine import (AGREEMENT_STATE, HOLDING_AMOUNTS, SETTLED, SETTLES, Collateral, PnL, book_name,
                    decoded, diary, export_settlements, judge_calculation, paper, replay)
from . import (PATHS_FILE, Context, bootstrappers, content_hash, desk_file, dv_home, instruments,
               riskfactors, solve_deal_field, spine, structures, utils)
import contextvars
from itertools import count, islice
import datetime
from copy import deepcopy
from operator import getitem
import json
import os
import pandas as pd
from functools import reduce
import shutil
import threading
import time
from . import service as _s
from .service import (
    EXECUTOR, HEAVY, Job, LOG, Refusal, TERMINAL_TIMEOUT_MS, TICK_FAILURES, TICK_STRETCH,
    announced, app, as_of, book, book_context, booked_node, carrying, close_verdict,
    deal_references, held_deals, hub_diary, live_book, load, market_of, market_stamp, newly_said,
    polled, priced, queued, refusals, rolled, settled, spine_block, stamp, told, write_file)


#: What a tick cannot do without, in the one wording every market verb refuses in (`bootstraps`).
NO_BOOTSTRAPPER = ('the book declares no Bootstrapper Configuration - nothing can turn quotes '
                   'into price factors')

#: Why a quote is not a values patch HERE, though the engine takes one: `patch_market` composes a
#: moved quote with an EXECUTE that re-derives its curve, which the live book has no consumer for.
#: `quotes` is the path that CAN bootstrap, and does unless `bootstrap: 'No'` defers the solve.
QUOTE_NOT_A_PATCH = ('{} is a Market Prices block - post it under `quotes`, which value-updates it '
                     'and bootstraps in the same atomic write. A values patch has no consumer on a '
                     'live book - the engine takes one because an EXECUTE that rides re-derives its '
                     'curve from it - so it would leave the written price factors stale against '
                     'their own quotes with nothing to re-solve them')

#: What a routine tick and a quote's live spot say where this workstation has never been
#: verified. Neither provisions - that is a person's act, minutes of terminal time - so each says
#: which seat's act it is, and the cadence keeps beating.
UNPROVISIONED = ('this desk has no security map, and {} never verifies its securities - a seat '
                 'holding mark does, by ticking the market from a Bloomberg terminal once')


def bootstraps(market):
    """Refuse by name a `market` declaring no `Bootstrapper Configuration`, which turns no quote
    into a price factor (`NO_BOOTSTRAPPER`)."""
    if not market['Bootstrapper Configuration']:
        raise ValueError(NO_BOOTSTRAPPER)


def bootstrap_selection(market, outcome, patch, families=()):
    """The `Market Prices` blocks this edit's bootstrap covers, or None - every block.

    A WRITE RE-SOLVES WHAT IT MOVED: the blocks it installed or value-updated, every block of the
    `families` it covers whole, and, off the families' own declarations, every block that reads one
    of them. The whole market re-solves where the READ side moved instead - a patched factor a
    family prices on is a new input to every block of that family, and a bootstrap asked for with
    nothing moved at all is a dial change.
    """
    read = {kind for family in bootstrappers.FAMILIES for kind in family.reads}
    whole = {bootstrappers.family_class(family).market_factor_type for family in families}
    moved = outcome['installed'] + outcome['updated'] + [
        name for name in market['Market Prices'] if utils.check_rate_name(name)[0] in whole]
    if not moved or any(utils.check_rate_name(name)[0] in read for name in patch):
        return None
    return bootstrappers.bootstrap_dependents(market, moved)


def market_edit(document, quotes, patch, bootstrap=None, authored=(), retire=(), families=()):
    """The market write as ONE edit closure over a wire document, for `Book.mutate`, the one every
    market verb rides: each path of `retire` deleted from the explicit block (its system date
    first stated back to the file's day, `curve_edit`), the quote blocks installed or value-updated
    - those named `authored` dropped and installed anew - the `Price Factors` patch applied
    (`QUOTE_NOT_A_PATCH`), and the bootstrap run, `(write, outcome)` back.

    `bootstrap` is `'Yes'`/`'No'`, or None to run it iff quotes arrived or an entry was retired
    from a market declaring a bootstrapper. It covers what moved (`bootstrap_selection`), named
    under `bootstrapped` where narrowed, and every block of `families`, whose entries the write
    added (`configure`); a bootstrap that reports an error, or raises one, writes nothing and
    answers its messages under `refused`. The explicit block gains the factors the patch states
    and the bootstrap changed, and no factor of the file's that stood still.
    """
    market = explicit(document)
    dated = 'Base_Date' in market.get('System Parameters', {})
    for path in retire:
        del reduce(getitem, path[:-1], market)[path[-1]]
        if market.get(path[0]) == {}:
            del market[path[0]]
    outcome = {'installed': [], 'updated': []}
    if dated and 'Base_Date' not in market.get('System Parameters', {}):
        # the book carries its date twice and the date verb moves both: here to the file's day
        write, outcome = curve_edit(document, {}, book_base_date(document), stated=True)
        if not write:
            return write, outcome
    standing = market_of(document)['Market Prices'] if quotes else {}
    # a block authored here is dropped and installed anew, ahead of the blocks a tick moves
    for name in sorted(quotes, key=lambda name: (name not in authored, name)):
        if name in authored:
            market.get('Market Prices', {}).pop(name, None)
        elif name in standing:
            # the market's own block is what a tick moves the values of, the tick replacing it
            market.setdefault('Market Prices', {}).setdefault(name, standing[name])
        outcome[update_market_quote(document, name, quotes[name])].append(name)
    context = load(document)
    params = context.current_cfg.params
    wants_bootstrap = (bootstrap if bootstrap is not None else (
        'Yes' if quotes or retire and params['Bootstrapper Configuration'] else 'No')) == 'Yes'
    quoted = sorted(set(patch) & set(params['Market Prices']))
    if quoted:
        raise ValueError(QUOTE_NOT_A_PATCH.format(', '.join(quoted)))
    if wants_bootstrap:
        bootstraps(params)
    if not (wants_bootstrap or patch):
        return bool(outcome['installed'] or outcome['updated'] or retire), outcome

    standing = as_json(params['Price Factors'])
    context.patch_market(patch)
    only = bootstrap_selection(params, outcome, patch, families) \
        if wants_bootstrap and not retire else None
    if wants_bootstrap:
        # `Config.bootstrap` reports a family that could not run at ERROR and carries on
        with utils.CapturedErrors() as captured:
            try:
                context.bootstrap(only)
            except (KeyError, ValueError) as error:
                return False, {'refused': [refusal(error)]}
        if captured.messages:
            return False, {'refused': captured.messages}
    written = as_json(params['Price Factors'])
    moved = set(patch).union(rewrote(standing, written))
    if moved:
        market.setdefault('Price Factors', {}).update(
            (name, block) for name, block in written.items() if name in moved)
    return True, dict(outcome, patched=sorted(patch),
                      new_factors=sorted(set(written) - set(standing)),
                      **({} if only is None else {'bootstrapped': sorted(only)}))


@app.post('/book/market', summary="Tick the book's market - quotes in, values patched, bootstrapped")
def book_market(request: dict):
    """`{quotes?: {name: block}, patch?: {factor: {field: value}}, retire?: [[section, key, ...]],
    bootstrap?: 'Yes'|'No'}`.

    Quote blocks are installed, or ticked where an update moves only each point's
    `Quoted_Market_Value`, two-way sides and `Timestamp` - a moved structure refuses by name -
    `patch` is the values delta `patch_market` takes, less the `Market Prices` half
    (`QUOTE_NOT_A_PATCH`), and `retire` deletes each entry the explicit block states by its path
    from the section down, so the file's stands again. The bootstrap (by default, iff quotes
    arrived) runs in the same atomic write (`market_edit`); one that complains writes nothing and
    answers `{written: false, refused}` in its own words. `written` is the write. `actor` is the
    seat writing it (`marking`).
    """
    marking(request, 'market_tick')
    live = live_book()
    with refusals():
        return live.mutate(lambda document, etag: market_edit(
            document, request.get('quotes', {}), request.get('patch', {}),
            request.get('bootstrap'), retire=request.get('retire', ())))


#: Every write of the market or its set-up, by the name its denial files, and what a seat holding
#: no `mark` is told is not written - a route's, the metronome's beat filing as the tick's.
MARKET_WRITES = {name: 'no {} is written'.format(name.replace('_', ' ')) for name in (
    'base_date', 'curve', 'market_configuration', 'market_setup', 'market_tick', 'paths',
    'security_map', 'spot_model', 'survival_curve', 'terminal_tick', 'ticker_vocabulary')}
#: What each write of `MARKET_WRITES` is called, in a few words, and does to the market, in one
#: sentence.
MARKET_MEANING = {
    'base_date': ("move the book's date", "Moves the book's calculation date, its curves rolled "
                  'and solved again'),
    'curve': ('set up a curve', 'Sets a curve up from its benchmark rows, solved and written to '
              'the book'),
    'market_configuration': ('set a bootstrap dial', "Sets one bootstrapping dial of the book's "
                             'market, which is then bootstrapped again'),
    'market_setup': ("build a trade's market", 'Builds the market a trade needs, its price factors '
                     'found, installed and solved'),
    'market_tick': ('tick the market', "Ticks the book's market: quotes in, values patched and "
                    'bootstrapped'),
    'paths': ('set the file paths', 'Replaces where this workstation reads the files a job names'),
    'security_map': ('verify the security map', 'Rewrites the security map, each ticker verified '
                     'against the terminal'),
    'spot_model': ('calibrate a spot model', "Calibrates a currency pair's spot model off its "
                   'built surface'),
    'survival_curve': ('state a credit curve', "Writes a counterparty's credit curve, solved from "
                       'its spreads'),
    'terminal_tick': ('tick from the terminal', "Fetches the desk's surfaces and curve rows from "
                      'the terminal and ticks the book with them'),
    'ticker_vocabulary': ('set a ticker entry', "Sets one entry of the desk's ticker vocabulary")}


def book_served():
    """The name of the book served, None where none is."""
    return None if _s.BOOK is None else _s.BOOK.named()[1]


def written(name):
    """`(verb, refused, anywhere, at)` - what a write of the market under `name` asks of a seat,
    as `spine.may` reads it: `mark` over the book served, over the firm where none is."""
    return spine.MARK, MARKET_WRITES[name], False, [book_served()]


#: `(seat, act)` of the market write a request or the job it queued was admitted to (`marking`),
#: which the write files the trail of where it lands (`trailed`); None on a desk keeping no record.
MARKING = contextvars.ContextVar('marking', default=None)


def marking(request, attempted):
    """Let the seat `request` names write the market - market data and its set-up are the marking
    seat's (`written`) - or refuse in the record's own words, the denial of `attempted` landed.
    Every seat where no home is configured. Under a home the seat and `attempted` stand for the
    rest of the request (`MARKING`), so the write it makes leaves its trail."""
    verb, refused, anywhere, (book,) = written(attempted)
    spine.entitled(verb, request.get('actor'), book, attempted, refused, anywhere)
    if spine.configured():
        MARKING.set((spine.actor(request.get('actor')), attempted))


def market_entries(document):
    """`{(section, name): value}` of what `document`'s market is read from: each entry of each
    section of its explicit market, and each other field of its merge - the file it names - and of
    every other part of its `Calc` but its deals."""
    calc = document['Calc']
    merge = dict(calc.get('MergeMarketData') or {})
    explicit = merge.pop('ExplicitMarketData', None) or {}
    sections = dict({key: part for key, part in calc.items()
                     if key not in ('Deals', 'MergeMarketData')}, MergeMarketData=merge, **explicit)
    return {(section, name): value for section, part in sections.items()
            for name, value in (part.items() if isinstance(part, dict) else [(section, part)])}


def trailed(marked, text, document):
    """Carry unpaid diary rows onto the record when a market write rolls the book's base date
    (`base_day` moved). Intraday market edits stay in local working state and file nothing."""
    if marked is None:
        return None
    before, after = json.loads(text), json.loads(json.dumps(document))
    if spine.base_day(before) == spine.base_day(after):
        return None
    was, now = market_stamp(before), market_stamp(after)
    old, new = market_entries(before), market_entries(after)
    moved = {key[1] for key in set(old) | set(new) if old.get(key) != new.get(key)}
    day = (pd.Timestamp(spine.base_day(after)) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    unsettled = carrying(close_verdict(announced(
        before, hub_diary(before, here=True)['rows']), day)['unsettled'])
    return spine.market_written(marked[1], sorted(moved), was, now, actor_name=marked[0],
                                book_name=book_name(after), date=day, unsettled=unsettled)


#: The family a credit curve is solved by, and the quotes block it is solved from.
SURVIVAL = bootstrappers.SurvivalProb

#: The recovery a credit curve's quotes are priced at where none is stated, its declared default.
RECOVERY = declared_fields(SURVIVAL)['Recovery_Rate'].default

#: What the CVA desk states a credit curve's default swaps are struck in and discount on.
STRUCK = {'currency': 'struck in the currency', 'discount_rate': 'discounted on the curve'}


@app.post('/book/survival', summary="Write a counterparty's credit curve from its spreads, solved")
def book_survival(request: dict):
    """`{counterparty, spread, currency, discount_rate, recovery?, actor}` - the CVA desk's
    spreads for a counterparty written as its quotes block, `SurvivalProbPrices.<counterparty>`: a
    `Par_Spread` row per tenor in basis points - `spread` flat, one 1Y row, or rows `[{tenor,
    spread}]` - its default swaps struck in `currency` and discounting on `discount_rate`, at
    `recovery`, the family's declared default where unstated. The engine solves
    `SurvivalProb.<counterparty>`, the curve a netting set's CVA reads, from the block in the same
    atomic write (`market_edit`), the family's `Bootstrapper Configuration` entry added where the
    book has none (`bootstrapper_entry`); a block standing under the name is replaced whole, and a
    solve that fails writes nothing and answers `{written: false, refused}` in the engine's words.

    Under a home the seat holds `mark` over the book (`marking`) and the counterparty is an entity
    the record declares. A counterparty that names nobody or no declared entity, a spread that is
    not a positive number, a recovery outside [0, 1), and a currency or a discount curve not stated
    each refuse in a sentence of their own, opening with the field it is about and what it stated,
    which is its `code`.
    """
    live, counterparty, recovery = live_book(), request.get('counterparty'), request.get(
        'recovery', RECOVERY)
    spread = request.get('spread')
    rows = spread if isinstance(spread, list) else [{'tenor': '1Y', 'spread': spread}]
    marking(request, 'survival_curve')
    if spine.configured():
        try:
            spine.declared_entities('counterparty', [counterparty])
        except spine.SpineRefused as refused:
            raise Refusal(422, str(refused), 'counterparty')
    if not (isinstance(counterparty, str) and counterparty):
        raise Refusal(422, 'counterparty {!r} names nobody: a survival curve is written for the '
                           'counterparty a netting set names'.format(counterparty), 'counterparty')
    # a JSON true is a Python int, so a number is asked of its type
    if not (rows and all(isinstance(row, dict) and isinstance(row.get('tenor'), str)
                         and type(row.get('spread')) in (int, float) and row['spread'] > 0.0
                         for row in rows)):
        raise Refusal(422, 'spread {!r} is no positive spread: a credit spread is basis points '
                           'over nothing, one flat or rows [{{tenor, spread}}] of them'.format(
                               spread), 'spread')
    if not (type(recovery) in (int, float) and 0.0 <= recovery < 1.0):
        raise Refusal(422, 'recovery {!r} is outside [0, 1): it is the share of a claim recovered '
                           'on default, {} by convention'.format(recovery, RECOVERY), 'recovery')
    for field, what in STRUCK.items():
        if not (isinstance(request.get(field), str) and request[field]):
            raise Refusal(422, '{} {!r} names nothing: the default swaps a credit curve is solved '
                               'from are {} the desk states'.format(field, request.get(field), what),
                          field)
    name = '{}.{}'.format(SURVIVAL.market_factor_type, counterparty)
    block = {'instrument': {
        'Currency': request['currency'], 'Discount_Rate': request['discount_rate'],
        'Recovery_Rate': recovery, 'Points': [
            {'Use': 'Yes', 'Descriptor': '{} {}'.format(counterparty, row['tenor']),
             'Tenor': row['tenor'], 'DealType': SURVIVAL.quote_instruments[0],
             'Quote_Type': 'Par_Spread', 'Quoted_Market_Value': row['spread'], 'Deal': {}}
            for row in rows]}}

    def edit(document, etag):
        added = configure(document, [SURVIVAL.__name__])
        return market_edit(document, {name: block}, {}, 'Yes', authored=(name,), families=added)

    with refusals():
        return dict(live.mutate(edit), block=name,
                    factor='{}.{}'.format(SURVIVAL.__name__, counterparty))


def bootstrapper_entry(document, entry, fields):
    """One `Bootstrapper Configuration` entry, the family named `entry`, with `fields` merged over
    the entry the document's market states, and written into its explicit block where that moves
    it. An entry stating no `Prices` is completed with the stem its family routes on - the one key
    `derivus_bootstrap` cannot route without - while one stating another family's keeps it and is
    refused for it. A dial is read against the family's own declaration first, so a number posted
    as text names the dial rather than the cast; constructing the family off the result is the rest
    of the validation, before a quote is read."""
    family = bootstrappers.family_class(entry)
    declared = {f.name: f for f in family.fields}
    for field, value in sorted(fields.items()):
        message = value_message(declared[field], value) if field in declared else None
        if message:
            raise ValueError('{}: {}'.format(entry, message))
    current = market_of(document)['Bootstrapper Configuration'].get(entry)
    merged = {PRICES_KEY: family.market_factor_type[:-len('Prices')],
              **(current if isinstance(current, dict) else {}), **fields}
    bootstrappers.construct_bootstrapper(entry, merged)
    if merged != current:
        explicit(document).setdefault('Bootstrapper Configuration', {})[entry] = merged
    return entry, merged


def configure(document, entries):
    """Each family of `entries` configured on `document` with no dial of its own
    (`bootstrapper_entry`), and those its market configured none of before: the families whose
    every block the write's bootstrap covers, nothing having solved them (`bootstrap_selection`)."""
    standing = market_of(document)['Bootstrapper Configuration']
    for entry in entries:
        bootstrapper_entry(document, entry, {})
    return [entry for entry in entries if entry not in standing]


def interpolation_method(factor_type, method):
    """One method held to the routed type's own menu. A type the engine routes nowhere and a method
    nothing implements are both refused by name, because neither raises anywhere downstream - the
    factor is silently built the default way instead."""
    menu = mapping[mapping['Configuration']['Price Factor Interpolation']['menu']]
    if factor_type not in menu:
        raise ValueError('Price Factor Interpolation: the engine routes no {} through it; it '
                         'routes {}'.format(factor_type, ', '.join(sorted(menu))))
    if method and method not in menu[factor_type]:
        raise ValueError('Price Factor Interpolation: {} is no interpolation for a {} - that type '
                         'offers {}'.format(method, factor_type, ', '.join(menu[factor_type])))


def interpolation_rules(document):
    """`{factor type: [[condition, method], ...]}`, the rules the document's market states."""
    return market_of(document)['Price Factor Interpolation']['.ModelParams'][
        mapping['Configuration']['Price Factor Interpolation']['rules']]


def interpolation_params(document):
    """The `Price Factor Interpolation` the document's own market states, both its halves stated
    where it states none, since the decoder reads each by direct subscript - edited in place."""
    return explicit(document).setdefault('Price Factor Interpolation', {}).setdefault(
        '.ModelParams', {'modeldefaults': {}, 'modelfilters': {}})


def interpolation_rule(document, factor_type, name, method):
    """Set or CLEAR one factor's own interpolation - a `modelfilters` rule on the dotted factor
    name, which `ModelParams.search` resolves ahead of the type's default. One rule per name; a
    blank method removes it, so the default applies again. The rules kept are the ones the
    document's market states for the type, and its explicit block states the type's whole list,
    which replaces a file's."""
    declared = mapping['Configuration']['Price Factor Interpolation']
    interpolation_method(factor_type, method)
    market = explicit(document)
    stated = (market.get('Price Factor Interpolation') or {}).get('.ModelParams') or {}
    standing = interpolation_rules(document).get(factor_type, [])
    rules = [rule for rule in standing if list(rule[0]) != [declared['key'], name]]
    if method:
        rules.append([[declared['key'], name], method])
    if not (rules or stated or standing):
        return                    # a book stating no section is left stating none
    params = interpolation_params(document)
    if rules:
        params.setdefault(declared['rules'], {})[factor_type] = rules
    else:
        params.setdefault(declared['rules'], {}).pop(factor_type, None)
        # a file's rules stand under a block stating none, so a list emptied over them is stated
        if interpolation_rules(document).get(factor_type):
            params[declared['rules']][factor_type] = []


def interpolation_entry(document, entry, fields):
    """One routed factor TYPE's interpolation, `entry` naming the type: `method` is what every
    factor of it is built with, and with an `id` it is that one factor's own rule instead, cleared
    by a blank method. The answer is what the section now states for the type."""
    declared = mapping['Configuration']['Price Factor Interpolation']
    method, named = fields.get('method') or '', fields.get(declared['key']) or ''
    if named:
        interpolation_rule(document, entry, named, method)
    elif method:
        interpolation_method(entry, method)
        params = interpolation_params(document)
        params[declared['entry']] = dict(params.get(declared['entry']) or {}, **{entry: method})
    else:
        raise ValueError('Price Factor Interpolation: {} states no method to build its factors '
                         'with, and no {} naming the one factor a rule would be for'.format(
                             entry, declared['key']))
    params = market_of(document)['Price Factor Interpolation']['.ModelParams']
    return entry, {'method': (params.get(declared['entry']) or {}).get(entry, ''),
                   'rules': {rule[0][1]: rule[1] for rule
                             in (params.get(declared['rules']) or {}).get(entry, [])
                             if rule[0][0] == declared['key']}}


#: What `/book/configure` writes, per market-data section: the amendment that merges `fields` into
#: one entry and validates it by building what READS it. `/schema`'s `Configuration` store declares
#: the same two sections, so a client renders what this takes.
CONFIGURED_SECTIONS = {'Bootstrapper Configuration': bootstrapper_entry,
                       'Price Factor Interpolation': interpolation_entry}


def rewrote(before, after):
    """The price factors `after` states otherwise than `before`, both `{name: wire block}` - what
    a write moved, and what a verb that re-solves the market answers with, where `market_edit`'s
    `new_factors` names only the ones that were not there at all."""
    return sorted(name for name, block in after.items() if before.get(name) != block)


def configure_edit(document, section, entry, fields):
    """One configuration entry amended as an edit closure for `Book.mutate`, then the whole market
    re-bootstrapped through `market_edit` - so a bootstrap error writes NOTHING and comes back as
    the refusal, exactly as a tick's does, and the answer names what the run rewrote. A family
    entry that wrote no price factor - one the book carries no quotes for, which a roll passes
    over - refuses in the bootstrap's own words."""
    amend = CONFIGURED_SECTIONS.get(section)
    if amend is None:
        raise ValueError('{} is no configuration section - this book configures {}'.format(
            section, ' and '.join(sorted(CONFIGURED_SECTIONS))))
    market = explicit(document)
    key, dials = amend(document, entry, fields)
    before = dict(market.get('Price Factors', {}))
    write, refusal = market_edit(document, {}, {}, bootstrap='Yes')
    if not write:
        return write, refusal
    written = amend is bootstrapper_entry and key
    if written and not any(name.startswith(written + '.')
                           for name in market_of(document)['Price Factors']):
        return False, {'refused': [
            'Bootstrapper {0} wrote no {1}.* price factor - check the Market Prices section'.format(
                key, written)]}
    return True, {'section': section, 'entry': key, 'dials': dials,
                  'rewrote': rewrote(before, market.get('Price Factors', {}))}


@app.post('/book/configure', summary='Set one bootstrapping dial - validated, then re-bootstrapped')
def book_configure(request: dict):
    """`{section, entry, fields}` - `fields` MERGED into one entry of `Bootstrapper Configuration`
    (keyed by the family, the price factor it writes) or of `Price Factor Interpolation`, whose
    entry is a routed factor TYPE and whose fields are `{method}` for what every factor of it is
    built with and `{id, method}` for one factor's own rule, a blank method clearing it. A curve's
    rule is ordinarily set by `POST /book/curve`.

    A book states every bootstrapping hyperparameter ONCE, in that entry, and every quote block of
    the family is read over it. The change is validated by building what reads it - a malformed
    dial refuses by name before a quote is read - and the whole market is then re-bootstrapped in
    the same atomic write, so a bootstrap that complains writes NOTHING and hands its messages back
    as `refused`. `/schema`'s `Configuration` store declares what each entry may carry. `actor` is
    the seat writing it (`marking`).
    """
    marking(request, 'market_configuration')
    live = live_book()

    def edit(document, etag):
        return configure_edit(document, request['section'], request['entry'],
                              request.get('fields', {}))

    with refusals():
        return live.mutate(edit)


#: What a curve request states about the CURVE, and the seat writing it. Everything else it carries
#: is a convention, which the seed's entry completes and `curve_conventions` refuses by name where
#: nothing reads it.
CURVE_FIELDS = ('curve', 'currency', 'discount_rate', 'rows', 'interpolation', 'actor')

#: The quote blocks a curve verb and the tick both read, and the `Bootstrapper Configuration` entry
#: that solves one - the family's own declarations, so neither can drift from what it writes.
CURVE_FAMILY = bootstrappers.InterestRate.market_factor_type
CURVE_BOOTSTRAPPER = bootstrappers.InterestRate.__name__

#: The entry that turns a quoted smile into a surface, read off the same declaration, so a set-up
#: installing one configures what solves it without spelling a family name.
VOL_BOOTSTRAPPER = bootstrappers.FXVol.__name__


def curve_interpolation(market, curve):
    """`(method, source)` for one curve - the scheme it IS built under, resolved the way
    `construct_factor` resolves it: the section's rule where one names the curve, else the routed
    type's default, as the engine resolves either (`riskfactors.interpolation_scheme`). `source` is
    `curve` or `default`."""
    declared = mapping['Configuration']['Price Factor Interpolation']
    half = market.get('Price Factor Interpolation', {}).get('.ModelParams', {})
    params = ModelParams((half.get(declared['entry']) or {}, half.get(declared['rules']) or {}))
    factor = utils.Factor(CURVE_BOOTSTRAPPER, tuple(curve.split('.')))
    method = params.search(
        factor, market.get('Price Factors', {}).get(utils.check_tuple_name(factor), {}), True)
    ruled = any(condition == (declared['key'], curve)
                for condition, _ in params.modelfilters.get(CURVE_BOOTSTRAPPER, ()))
    return riskfactors.interpolation_scheme(method), 'curve' if ruled else 'default'


def wire_stamp(stated):
    """The string inside a wire `{'.Timestamp': ...}`, or the value as it stands - the ISO stamp a
    client reads, never the wire dict."""
    return str((stated.get('.Timestamp') if isinstance(stated, dict) else stated) or '')


def read_stamp(stated):
    """A date as a `datetime.date` - an ISO day, or the wire `{'.Timestamp': ...}` the book itself
    carries, so what a client read off the book is what it can hand back."""
    try:
        return datetime.date.fromisoformat(wire_stamp(stated)[:10])
    except (TypeError, ValueError):
        raise ValueError('{!r} is no date - a date is YYYY-MM-DD'.format(stated))


def market_day(market):
    """The ISO day `market` states as its `System Parameters.Base_Date`, None where it states
    none: a market stating no date has none, and a view shows it so."""
    stated = market['System Parameters'].get('Base_Date')
    return read_stamp(stated).isoformat() if stated else None


def book_base_date(document):
    """The book's own base date as a `datetime.date` - what a curve's benchmarks are rolled off. A
    block authored on it moves its values alone; one authored before it re-rolls. Refused by name
    where the book's market states none."""
    day = market_day(market_of(document))
    if day is None:
        raise ValueError("the book's market states no Base_Date, the day its curves are authored "
                         'and rolled on: state System Parameters.Base_Date in its market data file '
                         "or in MergeMarketData.ExplicitMarketData, or set the book's date")
    return datetime.date.fromisoformat(day)


def stamp_base_date(document, base_date):
    """The book's two base dates, set together: `System Parameters.Base_Date`, what a curve's
    benchmarks roll off, and `Calculation.Base_Date`, what the pricers run on."""
    stamp = {'.Timestamp': base_date.isoformat()}
    explicit(document).setdefault('System Parameters', {})['Base_Date'] = stamp
    document['Calc']['Calculation']['Base_Date'] = stamp


def snap_date(rows, as_of):
    """The day a probed set of rows is authored on: the LATEST print among the rows the terminal
    priced (`ir_curve.asked`, the screen having held out the rest) where that is later than the
    book's own date, and the book's otherwise.

    A curve is dated the day its quotes were snapped. A snap never rolls a book BACKWARDS - an old
    print is evidence about a quote, not a valuation date - and a row held out or stated by hand
    keeps the stamp it had and dates nothing, so a block of them is authored on the book's date.
    """
    from derivus_bloomberg import ir_curve

    return max([as_of] + [day for day in (ir_curve.read_date(row.last_update) for row in rows
                                          if ir_curve.asked(row)) if day is not None])


def curve_holidays(document, calendar):
    """The dates a block's `Calendar` names, off the book's own calendar file, taken from the live
    book's parses - the holiday set the emitter rolls against. No file, or a location it does not
    carry, is the weekday rule."""
    path = document['Calc'].get('CalendDataFile')
    if not (calendar and path and os.path.isfile(path)):
        return ()
    holidays, _ = book_context().cached(path, Config().parse_calendar_file)
    return {datetime.date.fromisoformat(day)
            for day in holidays.get(calendar, {}).get('holidays', ())}


def live_rows(rows, as_of, conventions):
    """Every unquoted row priced off THIS workstation's terminal. A row the request quoted is left
    alone - a number a desk states is an authoring act and no print overrules it - and a terminal
    that is not there refuses BY NAME rather than authoring a block with holes in it."""
    from derivus_bloomberg.errors import BloombergFXError, InvalidQuote
    from derivus_bloomberg.ir_curve import price_rows
    from derivus_bloomberg.session import BloombergSession

    blank = [row for row in rows if row.use == 'Yes' and row.value is None and row.security]
    if not blank:
        return rows
    try:
        with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
            priced = {row.label: row for row in price_rows(session, blank, as_of, conventions)}
    except BloombergFXError as error:
        raise InvalidQuote(
            'no quote was stated for {} and no terminal priced them here - state a `quote` on '
            'every row, or set the curve up on the workstation whose terminal prices the '
            'securities they name'.format(', '.join(row.label for row in blank))) from error
    return tuple(priced.get(row.label, row) for row in rows)


def authored_curve(document, request):
    """`(Market Prices name, block, date)` for the curve a request DECLARES - the seed completing
    the conventions it leaves out, the book's own calendar rolling the dates, and the terminal
    asked for any row it did not quote.

    THE SNAP SETS THE DATE: a row the terminal priced carries the print's own clock, so the block
    is authored on the latest of them where that is later than the book's date, and the caller
    rolls the book onto it. A block of rows a desk stated by hand is authored on the book's date.

    `derivus_bloomberg` is imported HERE for the reason `BloombergJob` imports it inside `run`,
    and its refusals are re-raised as the `ValueError` every /book verb answers 422 on.
    """
    from derivus_bloomberg import ir_curve
    from derivus_bloomberg.errors import BloombergFXError

    curve, as_of = request['curve'], book_base_date(document)
    try:
        conventions = ir_curve.curve_conventions(
            desk_seed(), curve,
            {name: value for name, value in request.items() if name not in CURVE_FIELDS})
        rows = live_rows(tuple(ir_curve.RatePrint(
            label=row['tenor'], kind='', security=row.get('security', ''),
            value=row.get('quote'), use=row.get('use', 'Yes')) for row in request['rows']),
            as_of, conventions)
        as_of = snap_date(rows, as_of)
        name, block = ir_curve.author_block(
            {'curve': curve, 'currency': request['currency'], 'conventions': conventions,
             'rows': rows, 'discount_rate': request.get('discount_rate')},
            as_of, curve_holidays(document, conventions.calendar))
        return name, block, as_of
    except BloombergFXError as error:
        raise ValueError(str(error))


def curve_edit(document, curves, base_date, quotes=None, patch=None, held=(), stated=False,
               families=()):
    """Curve blocks installed as ONE edit closure for `Book.mutate`, with `quotes` and the values
    `patch` riding the same write, then bootstrapped through `market_edit` where the book declares
    a `Bootstrapper Configuration`: what moved, every block of the `families` the caller added, and
    every other configured family where the book's date moves.

    A block whose plan moved is authored again (`authored`); one whose plan stands moves its values
    alone. `base_date`, the day the blocks were authored on, is stamped onto both of the book's
    dates, and where it moves the book, or is `stated`, every other curve block is re-authored on
    it (`curve_quotes`), one it cannot read named under `held_out` beside `held`. A date behind the
    book's refuses by name unless `stated`.
    """
    if not stated:
        standing = book_base_date(document)
        if base_date < standing:
            raise ValueError(
                'the book rolled to {} while the terminal priced these rows, which are authored as '
                'of {} - a curve is never dated behind its own book and a snap never rolls one '
                'back, so post it again'.format(standing.isoformat(), base_date.isoformat()))
    dated = stated or base_date != standing
    rolled, rolled_held = curve_quotes(None, document, base_date)[:2] if dated else (
        {}, [])
    curves, held = dict(rolled, **curves), list(dict.fromkeys([*held, *rolled_held]))
    stamp_base_date(document, base_date)
    market, loaded = explicit(document), market_of(document)
    market.setdefault('Market Prices', {})  # stated, a block in it or none
    reauthored = [name for name in sorted(curves) if name in loaded['Market Prices']
                  and partition_market_price(loaded['Market Prices'][name])[0]['instrument']
                  != partition_market_price(curves[name])[0]['instrument']]
    before = dict(market.get('Price Factors', {}))
    # a credit or an inflation solve, or an option fit, reads the date, which no family declares;
    # the curves are re-authored here, a block that cannot be left standing as it is
    configured = loaded['Bootstrapper Configuration']
    outcome = market_edit(document, dict(quotes or {}, **curves), patch or {},
                          'Yes' if configured else 'No',
                          authored=reauthored, families=[
                              family for family in configured if family != CURVE_BOOTSTRAPPER]
                          if dated else families)[1]
    # the dates stamped above are a write of their own, whatever the market edit moved
    write = 'refused' not in outcome
    return write, (dict(outcome, base_date=base_date.isoformat(), reauthored=reauthored,
                        rewrote=rewrote(before, market.get('Price Factors', {})), held_out=held)
                   if write else outcome)


def curve_names(prices):
    """`(block, curve)` for each `InterestRatePrices` block of a `Market Prices` section."""
    return [(name, name.split('.', 1)[1]) for name in sorted(prices)
            if name.startswith(CURVE_FAMILY + '.')]


def held_rows(name, rows):
    """The rows of `name` the screen did not believe, each named with its security and verdict."""
    return ['{} {} ({}): {}'.format(name, row.label, row.security, row.verdict) for row in rows
            if row.verdict]


def curve_quotes(source, document, base_date=None):
    """Every `InterestRatePrices` block the book carries, re-authored under its own conventions with
    its used rows re-priced off `source` - `(blocks, held out, date)`: a row the screen refuses
    held out by name, a block this emitter cannot read named and left as it stands, and the blocks
    authored on the latest print where that is later than `base_date`, the book's day unless the
    trip snapped a later one. No `source` re-rolls the rows as they stand onto `base_date`, a day a
    desk stated.
    """
    from derivus_bloomberg import ir_curve
    from derivus_bloomberg.errors import BloombergFXError

    read, quotes, held, seed = {}, {}, [], desk_seed()
    # a day a desk states re-rolls the rows as they stand, the book's own day unread
    dated = base_date if source is None and base_date else book_base_date(document)
    as_of = base_date or dated
    prices = market_of(document)['Market Prices']
    for name, curve in curve_names(prices):
        try:
            instrument = prices[name]['instrument']
            conventions = ir_curve.block_conventions(instrument, seed, curve)
            rows = ir_curve.block_rows(quote_table(bootstrappers.InterestRate, instrument, name))
            if source is not None:
                rows = ir_curve.price_rows(source, rows, dated, conventions)
                held += held_rows(name, rows)
            read[name] = (curve, instrument, conventions, ir_curve.hold_out(rows))
        except (BloombergFXError, KeyError) as error:
            # a block authored before the conventions rode beside the quotes declares no
            # `Spot_Days` to re-roll under, and neither does one this emitter did not write
            held.append('{} left as it stands - {}'.format(name, error))
    if source is not None:
        as_of = snap_date([row for _, _, _, rows in read.values() for row in rows], as_of)
    for name, (curve, instrument, conventions, rows) in read.items():
        try:
            quotes[name] = ir_curve.author_block(
                {'curve': curve, 'currency': instrument['Currency'], 'conventions': conventions,
                 'rows': rows, 'discount_rate': instrument['Discount_Rate']},
                as_of, curve_holidays(document, conventions.calendar))[1]
        except BloombergFXError as error:
            held.append('{} left as it stands - {}'.format(name, error))
    return quotes, held, as_of


@app.post('/book/curve', summary='Set a curve up from its benchmark rows - solved, then written')
def book_curve(request: dict):
    """`{curve, currency, rows: [{tenor, security?, quote?, use?}], discount_rate?,
    interpolation?}`, plus any convention the seed's entry for that curve does not already state -
    `calendar`, `spot_days`, `compounding`, both leg frequencies, the three day counts,
    `near_interpolation`, `near_tenor`.

    `interpolation` is this curve's own scheme, stated as a `Price Factor Interpolation` rule in
    the same write and before the solve, blank removing it; left out, the rule stands as it is.

    A tenor says what a row is: `ON` and the curve's declared front are deposits, `1Mx4M` a FRA,
    `6M1M` a forward-starting swap, anything else a spot swap, rolled against the book's own
    calendar file. A row carries its own `quote`, or a `security` this workstation's terminal
    prices it off; an unquoted row refuses by name.

    The block is authored, never ticked, the `InterestRate` entry added where the book configures
    none, and it and what reads it re-solved in one atomic write; a bootstrap that complains writes
    nothing and answers `{written: false, refused}` in its own words. Prints later than the book's
    day roll the book onto them (the snap sets the date), and a book that rolled past them
    meanwhile refuses by name. Answers the day authored on, the block, its knots and the factors
    rewritten. `actor` is the seat writing it (`marking`).
    """
    marking(request, 'curve')
    live = live_book()
    document, _ = live.read()
    with refusals():
        name, block, as_of = authored_curve(document, request)

        def edit(document, etag):
            # a book that has never carried a curve configures the family that solves one
            added = configure(document, [CURVE_BOOTSTRAPPER])
            # a request that says nothing about the scheme leaves the curve's rule as it stands
            if 'interpolation' in request:
                interpolation_rule(document, CURVE_BOOTSTRAPPER, request['curve'],
                                   request['interpolation'] or '')
            return curve_edit(document, {name: block}, as_of, families=added)

        return dict(live.mutate(edit), block=name, knots=[
            row['Tenor'] for row in block['instrument']['Points'] if row['Use'] == 'Yes'])


@app.get('/book/curve', summary="The book's curves as definitions, and the ones a desk can set up")
def book_curves(curve: str = None):
    """Every `InterestRatePrices` block the book carries, read back as the definition it is: the
    rows as `POST /book/curve` takes them, the conventions they were authored under, and the
    interpolation the solved factor carries - the `Price Factor Interpolation` rule naming this
    curve, else the routed type's default, else the engine's own fallback - with
    `interpolation_source` saying whether a rule named it (`curve`) or it took what every curve
    takes (`default`). `curve` narrows the answer to one.

    `base_date` is the day every block on the book is authored on, and each one's `snapped` is the
    latest print its own rows carry - equal to it where the curve was set up off a terminal, and
    earlier where the book has been dated past its quotes.

    With no curve named the answer also carries `seeded` - the curve entries this workstation's
    seed declares, the desk's own file completed by the packaged one, each with its conventions and
    the tenor/security rows it could be set up with. NONE of those is verified against a terminal;
    the map is what verifies, and a quote is what a row needs to reach a curve.
    """
    from derivus_bloomberg import ir_curve
    from derivus_bloomberg.errors import BloombergFXError

    document, etag = live_book().read()
    market = market_of(document)
    seed = desk_seed()
    answer = {'etag': etag, 'base_date': market_day(market), 'curves': curve_blocks(market, curve)}
    for name, entry in answer['curves'].items():
        try:
            entry['conventions'] = dict(ir_curve.block_conventions(
                market['Market Prices'][name]['instrument'], seed, entry['curve']).__dict__,
                interpolation=entry['interpolation'])
        except KeyError as missing:
            # a block authored before it carried its definition: its quotes read, it cannot re-roll
            entry['note'] = ('authored without {}, so it cannot re-roll - a seat holding mark '
                             'authors the curve again from its rows'.format(missing))
    if curve is not None:
        return answer
    answer['seeded'] = {}
    for name, spec in sorted(seed['rates'].items()):
        try:
            answer['seeded'][name] = {'currency': spec.get('currency', name),
                                      'conventions': spec.get('conventions', {}),
                                      'rows': ir_curve.seeded_rows(seed, name)}
        except BloombergFXError as error:
            answer['seeded'][name] = {'refused': str(error)}
    return answer


def curve_blocks(market, curve=None):
    """`{block: entry}` for each `InterestRatePrices` block of `market`, or the one called `curve`:
    what the block itself states - its curve, currencies, rows and latest print - and the
    interpolation its solved factor carries (`curve_interpolation`)."""
    blocks = {}
    for name, named in curve_names(market.get('Market Prices', {})):
        if curve not in (None, named):
            continue
        instrument = market['Market Prices'][name]['instrument']
        rows = quote_table(bootstrappers.InterestRate, instrument, name)
        method, source = curve_interpolation(market, named)
        blocks[name] = {
            'curve': named, 'currency': instrument['Currency'],
            'discount_rate': instrument['Discount_Rate'],
            'interpolation': method, 'interpolation_source': source,
            'snapped': max([wire_stamp(row['Timestamp']) for row in rows], default=''),
            'rows': [{'tenor': row['Tenor'], 'security': row['Security'],
                      'quote': row.get('Quoted_Market_Value'), 'use': row['Use']} for row in rows]}
    return blocks


#: The price factor types that ARE a vol surface, read off the engine's own declarations - so a new
#: asset class's surface reaches the desk read by being declared a `VolatilityGrid`.
VOL_SURFACES = tuple(name for name, declared in vars(riskfactors).items()
                     if isinstance(declared, type)
                     and issubclass(declared, riskfactors.VolatilityGrid))

#: The suffix a calibrated spot model's price factor wears (`LogVar2FJModelParameters.ZAR`) - the
#: one thing that says a factor is a FITTED model rather than quoted market data.
MODEL_SUFFIX = 'ModelParameters'

#: The metronome `DV_Service --tick` is beating on, or None where nothing ticks this book.
#: The Metronome started by `DV_Service --tick` lives on `service.TICKER`, read by `terminal_status`.


def terminal_status():
    """Whether this workstation can reach a terminal at all, what cadence it is ticked on, and
    whether its vocabulary has been verified - all three WITHOUT opening a session: `present` is
    an import, `provisioned` a file on disk."""
    from derivus_bloomberg import discover, session
    from derivus_bloomberg.errors import BloombergUnavailable
    try:
        session.blpapi_module()
        present = True
    except BloombergUnavailable:
        present = False
    return {'present': present, 'ticking': _s.TICKER.interval if _s.TICKER else None,
            'provisioned': discover.provisioned() is not None}


@app.get('/book/status', summary='The desk in one read - book, market, models, terminal')
def book_status():
    """What this desk is set up with - the first call a client makes: the market's `base_date`
    (what its curves roll off) and `base_currency`; the calculation, its `Base_Date` the day the
    book is valued as of and the inner path count a simulated deal is priced on, named with the
    remedy where the book states fewer than the declaration; how many deals it holds, as
    `file_positions` reads the file's trades, and its netting sets; each curve with its knots,
    scheme, latest print and held-out benchmarks; each vol surface's quote stamp; the spot models
    fitted; the last XVA per set, its `XvaRow` trimmed to its staleness columns and `moved`, what
    the XVA view's row says of its run (`moved_since`); and `terminal`.

    Under a home `spine` (`SpineBlock`) says the LSN the file was hydrated at and how far the
    record has moved since, `paper` the LSN of the last entity or agreement declaration, and
    `close` the market the P&L is closed on, whether a close stands and whether the book is marked
    on it; what the two disagree about is `/book/reconcile`. Kept on the book under its `poll_key`
    over the XVA file (`polled`), `terminal` read beside it on every poll.
    """
    return dict(polled(live_book(), 'status', status_of, _s.xva_path()), terminal=terminal_status())


def status_of(document, etag):
    """`GET /book/status`'s answer for `document` at `etag`, less its `terminal`: one parse and
    one market, every part read off them, the XVA file and the record."""
    market, rows = market_of(document), _s.read_projection()['sets']
    moved = _s.moved_since(document, rows)
    factors = market.get('Price Factors', {})
    calculation = document['Calc']['Calculation']
    curves = {entry['curve']: entry for entry in curve_blocks(market).values()}
    for name in factors:
        family, _, curve = name.partition('.')
        if family == CURVE_BOOTSTRAPPER:
            # a curve no quote block solved is the market's all the same: by name, with no knots
            curves.setdefault(curve, {
                'curve': curve, 'currency': factors[name].get('Currency'), 'snapped': '',
                'interpolation': curve_interpolation(market, curve)[0], 'rows': []})
    return {
        'etag': etag,
        'base_date': market_day(market),
        'base_currency': structures.base_currency(market),
        # the inner path count is the one number a quote and a mark share, so a book stating too
        # few for a simulated deal is NAMED here with the remedy rather than healed behind the desk
        'calculation': {'Object': calculation.get('Object'),
                        'Currency': structures.reporting_currency(document),
                        'Base_Date': spine.base_day(document),
                        'paths': calculation.get('MCMC_Simulations') or structures.declared_paths(),
                        'paths_note': structures.thin_paths(calculation)},
        'deals': sum(not is_set(node) for _, node in walk_job_deals(document, is_set)),
        'netting_sets': (
            sorted({*(node['Instrument']['.Deal'].get('Reference')
                      for _, node in netting_sets(document)),
                    *(row['agreement'] for row in spine.agreements())})
            if spine.configured() else
            [node['Instrument']['.Deal'].get('Reference')
             for _, node in netting_sets(document)]),
        'curves': [{'curve': entry['curve'], 'currency': entry['currency'],
                    'snapped': entry['snapped'], 'interpolation': entry['interpolation'],
                    'knots': [row['tenor'] for row in entry['rows'] if row['use'] == 'Yes'],
                    'held_out': [row['tenor'] for row in entry['rows'] if row['use'] != 'Yes']}
                   for _, entry in sorted(curves.items())],
        'surfaces': [{'name': name, 'snapped': wire_stamp(factors[name].get('Quote_Timestamp'))}
                     for name in sorted(factors) if name.split('.')[0] in VOL_SURFACES],
        'models': [{'name': name, 'family': name.split('.')[0][:-len(MODEL_SUFFIX)]}
                   for name in sorted(factors) if name.split('.')[0].endswith(MODEL_SUFFIX)],
        'xva': [dict({key: row[key] for key in ('reference', 'status', 'as_of', 'cva', 'fva')},
                     moved=moved.get(row['reference'])) for row in _s.xva_entries(document, rows)],
        'spine': spine_block(document)}


def held_credit(market):
    """`{SurvivalProb.<id>: {recovery, currency, discount_rate, rows}}` - each credit curve as its
    quotes block in `market` states it, read as its family reads it over its entry
    (`Family.blocks`): the recovery, the default swaps' currency and discount curve, and
    `{tenor, quote, type}` for each row the solve uses (`used_quotes`), a quote nobody stated read
    as none."""
    entry = market.get('Bootstrapper Configuration', {}).get(SURVIVAL.__name__)
    return {
        utils.check_tuple_name(utils.Factor(SURVIVAL.__name__, utils.check_rate_name(name)[1:])): {
            'recovery': instrument['Recovery_Rate'], 'currency': instrument.get('Currency', ''),
            'discount_rate': instrument.get('Discount_Rate', ''),
            'rows': [{'tenor': row['Tenor'], 'quote': row.get('Quoted_Market_Value'),
                      'type': row['Quote_Type']} for row in SURVIVAL.used_quotes(instrument, name)]}
        for name, block in SURVIVAL.blocks(entry, market.get('Market Prices', {})).items()
        for instrument in [block['instrument']]}


@app.get('/book/market', summary='The market the book prices on - its file, its block over it')
def book_market_view(stamp: str = None):
    """The market data the live book PRICES on, in wire form: the sections of the market data file
    it names with its explicit block merged over them (`market_of`), `Correlations` aside - what
    every reader here answers a market question off, where `GET /book` serves the document - and
    under `credit` each credit curve as its quotes block states it (`held_credit`). `stamp` is the
    document's `market_stamp`; a client naming the current one is answered no market and no
    credit, and none is built."""
    document, etag = live_book().read()
    current = market_stamp(document)
    market = None if stamp == current else market_of(document)
    return JSONResponse({'etag': etag, 'stamp': current, 'market': market,
                         'credit': None if market is None else held_credit(market)})


@app.post('/book/date', summary="Set the book's calculation date - curves re-rolled, re-solved")
def book_date(request: dict):
    """`{base_date}` - an ISO day, or the wire `{'.Timestamp': ...}` the book answers with - set as
    both the book's dates, `System Parameters.Base_Date` and `Calculation.Base_Date`, back as
    readily as forward (`curve_edit`, `stated`). Every curve block is re-authored on the new day
    from its own rows, one it cannot read named in `held_out`, and every configured family
    re-solved in the same atomic write; a bootstrap that complains writes nothing and answers
    `{written: false, refused}` in its own words. `actor` is the seat writing it (`marking`).
    """
    marking(request, 'base_date')
    live = live_book()
    with refusals():
        base_date = read_stamp(request['base_date'])
        return live.mutate(lambda document, etag: curve_edit(
            document, {}, base_date, stated=True))


def spot_routes(mapped, base, currencies):
    """`({PAIR: security}, the currencies with no route)` - the verified pair that prices each of
    `currencies` against `base`. A currency the map verified no pair for keeps the spot it had and
    is named; a cross is never triangulated through a third."""
    from derivus_bloomberg import security_map
    from derivus_bloomberg.errors import BloombergConfigurationError

    routes, unrouted = {}, []
    for currency in sorted(set(currencies) - {base}):
        try:
            pair, security = security_map.fx_spot_route(mapped, currency, base)
        except BloombergConfigurationError as error:
            unrouted.append(str(error))
        else:
            routes[pair] = security
    return routes, unrouted


def fetch_quotes(source, definitions, routes, base, note):
    """`(quote blocks, the spots as a values patch, refusals)` off ONE session: the surface each
    of `definitions` names, and the spot of every pair `routes` names in one request, crossed onto
    the engine's axis against `base`.

    EVERY QUOTE IS CHECKED FOR FRESHNESS BEFORE ANY IS FETCHED, so the refusals name every dead
    security rather than the first one found and nothing is fetched at all when one is there - a
    dead series keeps answering with a plausible number.
    """
    from derivus_bloomberg import fetch_fx_vol, security_map, to_market_prices_block

    late = {}
    for index, definition in enumerate(definitions, 1):
        note('checking {} {}/{}'.format(definition.pair, index, len(definitions)), index - 1,
             len(definitions))
        late.update(security_map.stale(source, sorted(
            {quote.security for quote in definition.securities.values()})))
    if routes:
        late.update(security_map.stale(source, sorted(routes.values())))
    if late:
        return {}, {}, ['{} is stale - {}'.format(name, why) for name, why in sorted(late.items())]
    quotes = {}
    for index, definition in enumerate(definitions, 1):
        note('fetching {} {}/{}'.format(definition.pair, index, len(definitions)), index - 1,
             len(definitions))
        snapshot = fetch_fx_vol(source, definition)
        quotes['FXVolPrices.' + snapshot.surface_name] = as_json(to_market_prices_block(snapshot))
    values = security_map.fetch_fx_spot(source, routes.values()) if routes else {}
    return quotes, {'FxRate.{}'.format(currency): {'Spot': spot} for currency, spot in
                    structures.crossed_spots(base, {pair: values[security] for pair, security
                                                    in routes.items()}).items()}, []


def refusal(error):
    """A refusal a model can act on: a bootstrap that raised a `KeyError` - a block it looked up,
    or a price factor it could not find (`utils.MissingFactor`) - NAMES what the market being
    written does not carry, where its repr names nothing."""
    return ('the bootstrap asked for {} and this market does not carry it'.format(
        error.factor if isinstance(error, utils.MissingFactor) else error.args[0])
            if isinstance(error, KeyError) else str(error))


def job_edit(edit, *args, **kwargs):
    """`edit(*args, **kwargs)`, a market edit's `(write, outcome)`, with a refusal it raises
    answered as one it returns, `{refused}` and nothing written: a queued job's outcome is its one
    answer, where a route refuses the request with a 422."""
    try:
        return edit(*args, **kwargs)
    except (ValueError, KeyError) as error:
        return False, {'refused': [refusal(error)]}


#: What one trip to the terminal came back with: the quote blocks, the re-authored curve blocks,
#: the spots as a values patch, the rows and blocks it could not read, the currencies it could not
#: route, the day the prints were snapped, and the refusals of the late securities that stopped it.
Snapped = namedtuple('Snapped', 'quotes curves spots held unrouted as_of late')


def market_fetch(source, mapped, document, pairs, note, surface=None, as_of=None):
    """The market the book carries off ONE session: every named surface, every routed spot
    re-crossed (`fetch_quotes`) and every `InterestRatePrices` block re-valued off its own rows
    (`curve_quotes`) - as `Snapped`.

    A tick IS this; a set-up whose prints would roll the book's date takes it for the market the
    book already carries, so a book never holds two days of quotes under one date. `as_of` is the
    day the rest of that set-up's trip snapped, which the curve blocks are authored on at the
    earliest.
    """
    from derivus_bloomberg import security_map

    market = market_of(document)
    base = structures.base_currency(market)
    routes, unrouted = spot_routes(mapped, base, [name.split('.', 1)[1] for name in market.get(
        'Price Factors', {}) if name.startswith('FxRate.')])
    quotes, spots, late = fetch_quotes(source, [security_map.fx_vol_definition(
        mapped, pair, **(surface or {})) for pair in pairs], routes, base, note)
    if late:
        return Snapped({}, {}, {}, [], unrouted, None, late)
    note('valuing the curve rows', len(pairs), len(pairs))
    curves, held, as_of = curve_quotes(source, document, as_of)
    return Snapped(quotes, curves, spots, held, unrouted, as_of, [])


class Progressing:
    """A queued job minutes long, which says where it has got to on the result it runs under and
    answers what it did under `stats.<STATS>`: every key `BLANK` names, what the job adds over
    them, and the trip's wall time since it `started`."""

    STATS, BLANK = None, {}

    def run_job(self):
        """The job run, its clock started for `outcome`."""
        self.started = time.perf_counter()
        return self.run()

    def note(self, note, done=0, total=0):
        EXECUTOR.progressed(self.result_id, note, done, total)

    def outcome(self, **fields):
        """The job's account of itself, as `run_job` answers it."""
        return None, {'Results': {}, 'Stats': {self.STATS: dict(
            self.BLANK, **fields, seconds=round(time.perf_counter() - self.started, 2))}}

    def submit(self, lane, act, actor, book):
        """This job queued in `lane` under the seat `actor` over `book`, filed under the hash of
        `act` and the submission clock - an ACT, a trip to the terminal or a quote given, rather
        than a function of the files, so two asks are two acts and never one coalesced result
        (`queued`)."""
        self.result_id = content_hash(dict(act, at=time.perf_counter()))
        return queued(Job(self.result_id, self, {}, lane, actor=actor, book=book))


class BloombergJob(Progressing):
    """A terminal round trip as ONE unit of queued work: the security map provisioned, every
    requested surface fetched and checked, every curve block the book carries re-valued off its own
    rows, the book's own spots re-crossed, and the lot installed and bootstrapped in one write, the
    outcome under `stats.Bloomberg`. `derivus_bloomberg` is imported INSIDE `run`, blpapi living
    only on a terminal workstation. `routine` is the metronome's mode, which checks for the map
    before opening a session and never provisions one.
    """

    #: What a poller reads off `stats.Bloomberg`, and the metronome logs a landed tick by: every
    #: answer carries these five keys, and a write adds the edit's own.
    STATS = 'Bloomberg'
    BLANK = {'written': False, 'refused': [], 'held_out': [], 'unrouted': [], 'spots': {}}

    def __init__(self, book, scope, routine=False):
        self.book, self.scope, self.routine = book, scope, routine

    def run(self):
        from derivus_bloomberg import discover
        from derivus_bloomberg.errors import BloombergFXError
        from derivus_bloomberg.session import BloombergSession

        surface = {key: self.scope[key] for key in ('expiries', 'pillars') if key in self.scope}
        document, _ = self.book.read()
        try:
            if self.routine and discover.provisioned() is None:
                return self.outcome(refused=[UNPROVISIONED.format('a routine tick')])
            self.note('provisioning the security map')
            with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
                def on_batch(done, total):
                    self.note('verifying securities', done, total)

                map_document, created = discover.provision(
                    session, datetime.date.today(), on_batch=on_batch)
                pairs = self.scope.get('pairs') or sorted(map_document['blocks']['fx_vol'])
                snapped = market_fetch(session, map_document, document, pairs, self.note, surface)
            if snapped.late:
                return self.outcome(unrouted=snapped.unrouted, refused=snapped.late)

            self.note('installing and bootstrapping', len(pairs), len(pairs))
            # the metronome reads `refused` off these Stats, where a raise is a job error
            written = self.book.mutate(lambda document, etag: job_edit(
                curve_edit, document, snapped.curves, snapped.as_of, snapped.quotes, snapped.spots,
                snapped.held))
            return self.outcome(
                provisioned=created, unrouted=snapped.unrouted,
                spots={name: fields['Spot'] for name, fields in snapped.spots.items()}, **written)
        except BloombergFXError as error:
            # a name the terminal would not answer for is a named REFUSAL, never a job error: the
            # metronome reads `refused` off these Stats and a model reads it as the thing to fix
            return self.outcome(refused=[str(error)])


def submit_bloomberg(scope, routine=False, actor=None):
    """The terminal round trip as a queued job - the ONE seam `/book/bloomberg` and the metronome
    both ride.

    Same job class, same single-worker queue, same result store, so a posted tick and a beat of the
    cadence are indistinguishable downstream. `routine` says "do not provision", and `actor` is the
    seat the queue admits the trip under: the one that asked, else the deployment's own
    (`spine.hub()`), which is the metronome's.
    """
    live = live_book()
    document, etag = live.read()
    with refusals():
        bootstraps(market_of(document))
    # the tick is TELEMETRY - a repaint superseded by the next one before anything could cite it -
    # and light, or the book stops ticking for a whole-book recalc and then drains a burst of stale beats
    return BloombergJob(live, scope, routine).submit(
        spine.TELEMETRY, {'book': etag, 'bloomberg': scope}, actor or spine.hub(),
        book_name(document))


@app.post('/book/bloomberg', summary="Fetch the desk's surfaces and curve rows and tick the book")
def book_bloomberg(request: dict):
    """`{pairs?: [PAIR], expiries?: [LABEL], pillars?: [DELTA], actor?}` - the whole tick,
    terminal to book, as one queued job (`BloombergJob`): the job `DV_Service --tick SECONDS`
    submits on a cadence, which this forces between beats, provisioning the security map where the
    workstation has none, which a beat never does.

    The scope defaults to every `fx_vol` pair the map carries, at the expiries it verified and the
    pillars `security_map.fx_vol_definition` defaults to. The surfaces, every curve block's rows and
    every routed `FxRate.<ccy>.Spot` are fetched on one trip and land in one atomic write through
    the seam `/book/market` uses; a late print refuses the whole tick by name.

    Answers `{result_id, status}` like `/execute`, the outcome under `stats.Bloomberg`: the write's
    own keys beside `held_out`, the curve rows the screen refused, `spots` re-crossed and
    `unrouted` the currencies no verified pair routes. `actor` is the seat writing the market
    (`marking`) and the one the queue admits the job under.
    """
    marking(request, 'terminal_tick')
    return submit_bloomberg(
        {key: request[key] for key in ('pairs', 'expiries', 'pillars') if key in request},
        actor=spine.actor(request.get('actor')) if spine.configured() else None)


#: What a verification refuses on where this workstation cannot reach a terminal at all: the map is
#: EVIDENCE and only a terminal writes one, so a sandboxed desk reads its map and never verifies.
NO_TERMINAL = ('this workstation has no terminal (blpapi does not import) and only a terminal '
               'writes the security map, so nothing is verified - a seat holding mark verifies '
               'the securities on the workstation whose terminal answers for them')

#: A curve row quoted off a security no entry and no rejection carries - the join's third answer,
#: beside an entry's own evidence and a rejection's verdict.
UNMAPPED = {'verdict': 'unmapped'}


def desk_seed():
    """The ticker vocabulary this workstation reads: the packaged questionnaire with the desk's own
    file over it, block by block and curve by curve - a curve entry that declares only a spelling
    keeps the packaged conventions under it, the rule a curve's conventions are read by."""
    from derivus_bloomberg import security_map

    packaged = security_map.read_seed(security_map.packaged_seed())
    desk = security_map.read_seed()
    rates = dict(packaged.get('rates', {}))
    for curve, spec in desk.get('rates', {}).items():
        rates[curve] = dict(rates.get(curve, {}), **spec)
    seed = dict(packaged, **desk)
    seed['rates'] = rates
    return seed


def desk_map():
    """`(the verified map, its path)` - the path None where this home has never been verified,
    which reads as an EMPTY map rather than a refusal: the vocabulary is still readable, and the
    verify verb is what fills it."""
    from derivus_bloomberg import discover, security_map

    path = discover.provisioned()
    return ({'schema': security_map.SCHEMA, 'generated': None, 'blocks': {}, 'rejected': {}}
            if path is None else security_map.load(path)), path


#: The desk's own vocabulary under `DV_HOME`: its seed, the candidates it could quote, and its
#: security map, what a terminal verified.
SEED_FILE, MAP_FILE = 'seed.json', 'security_map.json'


def vocabulary_files():
    """The paths of the desk's own vocabulary, its seed and its security map (`desk_seed`,
    `desk_map`), as a read keyed on them stamps them (`settled`)."""
    return [os.path.join(dv_home(), name) for name in (SEED_FILE, MAP_FILE)]


def curve_securities(document, mapped):
    """Every `InterestRatePrices` row the book carries with the map's evidence for the security it
    is quoted off - the IPV join, so which print a knot was solved from and whether a terminal ever
    answered for it read off one list."""
    from derivus_bloomberg.security_map import entries

    evidence = {entry['security']: {key: entry.get(key)
                                    for key in ('name', 'last_update', 'verified')}
                for _, entry in entries(mapped)}
    evidence.update(mapped.get('rejected', {}))
    prices = market_of(document)['Market Prices']
    return [{'curve': curve, 'tenor': row['Tenor'], 'security': row['Security'],
             'quote': row.get('Quoted_Market_Value'), 'timestamp': wire_stamp(row['Timestamp']),
             'use': row['Use'], 'evidence': evidence.get(row['Security'], UNMAPPED)}
            for name, curve in curve_names(prices)
            for row in quote_table(bootstrappers.InterestRate, prices[name]['instrument'], name)]


@app.get('/book/securities', summary="The ticker vocabulary, its evidence, and every knot's print")
def book_securities(block: str = None):
    """The desk's vocabulary and what a terminal answered about it, in ONE read.

    `seed` is the CANDIDATES this desk could quote - the packaged questionnaire with the desk's own
    file over it, block by block - and `map` is what a terminal VERIFIED: `blocks` of entries each
    carrying the NAME it answered, its last print and when it was verified, and a `rejected` ledger
    keyed by ticker carrying why a candidate did not make it. `provisioned` says whether this home
    carries a map at all, and `home` is where both files live.

    `used` IS THE IPV JOIN: every `InterestRatePrices` row the book carries - the curve, the tenor,
    the security, the quote and the print's own timestamp - with that security's evidence beside
    it, the verdict that rejected it, or `unmapped` where the map has never heard of it. That is
    where the print a knot was solved from is read, without opening either file.

    `?block=` narrows the seed and the map's blocks to one of `fx_vol`, `fx_spot`, `rates` and
    `swaption`; the ledger is keyed by ticker rather than by block and is answered whole.
    """
    from derivus_bloomberg import security_map
    from derivus_bloomberg.errors import BloombergFXError

    document, etag = live_book().read()
    with refusals(BloombergFXError):
        seed, (mapped, path) = desk_seed(), desk_map()
    blocks = mapped['blocks']
    if block is not None:
        seed, blocks = {block: seed.get(block, {})}, {block: blocks.get(block, {})}
    return {'etag': etag, 'home': security_map.home(), 'provisioned': path is not None,
            'seed': seed, 'used': curve_securities(document, mapped),
            'map': {'generated': mapped.get('generated'), 'blocks': blocks,
                    'rejected': mapped.get('rejected', {})}}


def seed_entry(block, key, entry):
    """One vocabulary entry merged into the desk's own seed, validated by SPELLING what the merged
    file now names - `(the seed, the candidates that block spells)`. A malformed curve spec or pair
    list refuses HERE, before anything is written."""
    from derivus_bloomberg import discover, security_map

    packaged = security_map.read_seed(security_map.packaged_seed())
    if block not in packaged:
        raise ValueError('{!r} is no vocabulary block - a seed carries {}'.format(
            block, ', '.join(sorted(packaged))))
    seed = security_map.read_seed()
    section = dict(seed.get(block) or {})
    if entry is None:
        section.pop(key, None)
    else:
        section[key] = entry
    seed[block] = section
    try:
        return seed, sorted({candidate.security for candidate
                             in discover.candidates_from_seed(seed)
                             if candidate.path[0] == block})
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError('{}/{} spells no vocabulary a terminal can be asked about ({}: {}), so '
                         'nothing is written - state it in the shape the Securities screen reads '
                         'the block back in'.format(block, key, type(error).__name__, error))


def keep_seed():
    """The seed a write is about to replace, kept beside it as `seed.json.bak_<stamp>` - a desk
    that cut its vocabulary too far has the file it cut back. None where there was none."""
    path = os.path.join(dv_home(), SEED_FILE)
    if not os.path.isfile(path):
        return None
    backup = '{}.bak_{}'.format(path, datetime.datetime.now().strftime('%Y%m%d%H%M%S%f'))
    shutil.copyfile(path, backup)
    return backup


#: Held over a read, edit and write of one of the desk's own files, so edits landing together each
#: keep the others'. The process's and not a book's (`Book.lock`): the files outlive a book served.
DESK_LOCK = threading.Lock()


def write_desk_file(name, document):
    """One of the desk's own JSON documents at `name` under `DV_HOME` (`write_file`), its folder
    created on first use. Answers where it landed."""
    path = os.path.join(dv_home(), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return write_file(path, json.dumps(document, indent=1))


@app.post('/book/securities', summary="Set one entry of the desk's ticker vocabulary")
def book_securities_entry(request: dict):
    """`{block, key, entry}` - one entry of the desk's own seed, written atomically.

    `block` is one of `fx_vol`, `fx_spot`, `rates` and `swaption`; `key` is what that block is
    keyed by - the curve or the currency for `rates` and `swaption`, the field a desk edits
    (`pairs`, `expiries`, `pillars`, `leverage_prior`) for the two FX blocks - and `entry` is what
    stands under it, null removing it. The merged seed is validated by SPELLING every candidate it
    now names, so a malformed curve spec refuses by name with the file untouched, and the answer
    carries the tickers that block now spells.

    The desk's file is `DV_HOME/seed.json`, and a desk that has none starts from the packaged
    questionnaire, which is never written; the file this replaces is kept beside it as
    `seed.json.bak_<stamp>`. A SEED NAMES CANDIDATES AND NOTHING MORE - the map is what a terminal
    verified, and `POST /book/securities/verify` is the only thing that writes one. `actor` is the
    seat writing it (`marking`).
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'ticker_vocabulary')
    block, key = request.get('block'), request.get('key')
    if not block or not key:
        raise HTTPException(422, 'a vocabulary entry is named by its `block` and its `key`, so '
                                 'nothing is written - the Securities screen reads back the '
                                 'entries this desk carries')
    with DESK_LOCK:
        try:
            seed, candidates = seed_entry(block, key, request.get('entry'))
        except (BloombergFXError, ValueError) as error:
            raise HTTPException(422, str(error))
        backup = keep_seed()
        return {'written': True, 'block': block, 'key': key, 'candidates': candidates,
                'backup': backup, 'seed': write_desk_file(SEED_FILE, seed)}


def scoped_map(mapped, block, key, securities):
    """The map entries one verification covers, as the document `recheck` walks: an entry's path is
    `(block, key, ...)` in every family, so a block, one curve or pair inside it, and a list of
    tickers are one predicate. Each is keyed by its own path, which is what a drift is named by."""
    from derivus_bloomberg.security_map import entries

    return {'blocks': {'/'.join(path): entry for path, entry in entries(mapped)
                       if (block is None or path[0] == block)
                       and (key is None or path[1:2] == (key,))
                       and (not securities or entry['security'] in securities)}}


def scoped_seed(seed, block, key):
    """The seed narrowed the same way - one block, and inside it the curve or currency it is keyed
    by, or the single pair where that block's vocabulary is a pair list."""
    if block is None:
        return seed
    section = seed.get(block) or {}
    if key is None:
        return {block: section}
    return {block: dict(section, pairs=[key]) if 'pairs' in section else {key: section[key]}}


def verify_scope(request):
    """What one verification covers, refused by name where this desk's vocabulary does not carry
    it - `{block?, key?, securities?}` trimmed to what was stated."""
    block, key = request.get('block'), request.get('key')
    seed = desk_seed()
    if block is not None and block not in seed:
        raise ValueError('{!r} is no vocabulary block - this desk seeds {}'.format(
            block, ', '.join(sorted(seed))))
    if key is not None and block is None:
        raise ValueError('{!r} names one entry of a block - name the block it is in too'.format(
            key))
    named = seed.get(block) or {}
    if key is not None and key not in (named.get('pairs') or named):
        raise ValueError('{!r} is nothing the seed names under {} - it carries {}'.format(
            key, block, ', '.join(sorted(map(str, named.get('pairs') or named)))))
    return {name: request[name] for name in ('block', 'key', 'securities')
            if request.get(name) is not None}


class VerifyJob(Progressing):
    """The vocabulary re-verified against the terminal as ONE unit of queued work: every map entry
    in scope re-probed for the drift its own evidence cannot show, every seed name the map has
    never heard of probed once and ledgered, and the map rewritten atomically.

    `derivus_bloomberg` is imported INSIDE `run`, the `BloombergJob` precedent. The outcome is
    a FILE write rather than tables, so it rides the run's Stats under `Securities`, and progress
    rides the running result the way a tick's does.

    THE LEDGER IS RE-ASKED and nothing already verified is: a rejection is one day's answer from
    one terminal, so every rejected name in scope is probed again and one that prices now lands in
    the map, while a seed that gains a curve costs the terminal that curve's new names and no more.
    """

    STATS = 'Securities'

    def __init__(self, scope):
        self.scope = scope

    def run(self):
        from derivus_bloomberg import discover
        from derivus_bloomberg.session import BloombergSession

        as_of = datetime.date.today()
        block, key = self.scope.get('block'), self.scope.get('key')
        named = set(self.scope.get('securities') or ())
        mapped, _ = desk_map()
        scoped = scoped_map(mapped, block, key, named)
        seeded = scoped_seed(desk_seed(), block, key)
        covered = sorted(entry['security'] for entry in scoped['blocks'].values())
        self.note('re-verifying {} entries'.format(len(covered)))
        with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
            drifted = discover.recheck(
                scoped, session, as_of,
                on_batch=lambda done, total: self.note('re-verifying the map', done, total))
            revived = discover.reprobe_rejected(
                mapped, seeded, session, as_of, securities=named,
                on_batch=lambda done, total: self.note('re-asking the ledger', done, total))
            verdicts = []
            if not named:
                mapped, verdicts = discover.extend(
                    mapped, seeded, session, as_of,
                    on_batch=lambda done, total: self.note('probing new names', done, total))
        mapped['generated'] = mapped.get('generated') or as_of.isoformat()
        return self.outcome(
            written=True, map=write_desk_file(MAP_FILE, mapped), verified=covered,
            drifted=drifted, revived=revived, unknown=sorted(named - set(covered)),
            added={item.candidate.security: item.verdict for item in verdicts})


def submit_verify(scope, actor=None):
    """The verification of `scope` as a queued job, admitted under the seat `actor` that asked."""
    return VerifyJob(scope).submit(spine.TELEMETRY, {'securities': scope}, actor, book_served())


@app.post('/book/securities/verify', summary='Re-verify the ticker vocabulary against the terminal')
def book_securities_verify(request: dict):
    """`{block?, key?, securities?, actor?}` - the named scope re-verified against THIS
    workstation's terminal, as one queued job admitted under the seat `actor`.

    The scope is a `block`, a `key` inside it - a curve, a currency or a pair - or the `securities`
    to re-ask about by name, which grows nothing; nothing stated is the whole vocabulary. Answers
    `{result_id, status}` like `/execute`, the outcome under `stats.Securities`: `verified` the
    entries re-probed, `drifted` those renamed, unpriced, stale or gone, by their paths, `added`
    each candidate the map had never heard of with its verdict, `revived` each rejected name that
    prices now, and `unknown` a ticker the map does not carry; the map is rewritten atomically.
    A workstation with no terminal refuses by name, after the seat writing it (`marking`).
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'security_map')
    if not terminal_status()['present']:
        raise HTTPException(422, NO_TERMINAL)
    with refusals(BloombergFXError):
        scope = verify_scope(request)
    return submit_verify(
        scope, actor=spine.actor(request.get('actor')) if spine.configured() else None)


#: Which vocabulary block spells the securities a missing price factor is supplied from, by the
#: factor TYPE that names it. A type absent here is one this desk seeds nothing for - written by a
#: verb of its own where `WRITTEN_BY` names one, and by hand otherwise.
SUPPLY_BLOCKS = {'InterestRate': 'rates', 'FxRate': 'fx_spot', 'FXVol': 'fx_vol'}
WRITTEN_BY = {'SurvivalProb': 'the CVA desk writes it from its spread, or its SurvivalProbPrices '
                               'block of CDS quotes bootstraps it',
              'InflationRate': 'its InflationRatePrices block of zero-coupon swap breakevens '
                               'bootstraps it'}


def supply_of(factor, base_currency, seed, mapped):
    """`(the seed entry that would supply this factor, the note saying who supplies it)` - the
    entry None where the seed would not, the note then saying why.

    A curve is supplied by its own `rates` entry, a spot by the `fx_spot` pair that routes its
    currency against the book's base, a surface by the `fx_vol` pair its two currencies spell.
    `securities` is how many names the seed spells for it and `verified` how many the map holds,
    both read through the SCOPING a verification is asked in, so neither count can drift from what
    `POST /book/securities/verify` would probe.
    """
    from derivus_bloomberg import discover, security_map

    kind, _, named = factor.partition('.')
    block = SUPPLY_BLOCKS.get(kind)
    if block is None:
        return None, 'this desk seeds no {} - {}'.format(
            kind, WRITTEN_BY.get(kind, 'a market for it is authored by hand'))
    if block == 'rates':
        missing = 'the seed declares no rates entry for {}'.format(named)
        key = named if named in (seed.get('rates') or {}) else None
    elif named == base_currency:
        return None, '{} is the base currency and prices itself - the book declares its own ' \
                     'FxRate block'.format(named)
    else:
        spellings = ([security_map.pair_name(named)] if block == 'fx_vol' else
                     security_map.spot_pairs(named, base_currency))
        key = next((pair for pair in spellings if pair in
                    ((seed.get(block) or {}).get('pairs') or [])), None)
        missing = 'the seed spells no {} pair for {}'.format(block, ' or '.join(spellings))
    if key is None:
        return None, ('{} - a seat holding mark names one among the desk\'s securities and '
                      'verifies it'.format(missing))
    entry = {'block': block, 'key': key,
             'securities': sum(1 for _ in discover.candidates_from_seed(
                 scoped_seed(seed, block, key))),
             'verified': len(scoped_map(mapped, block, key, ())['blocks'])}
    if block == 'rates':
        entry['conventions'] = bool((seed['rates'][key] or {}).get('conventions'))
    return entry, "a seat holding mark sets it up off the desk's {} entry {}".format(block, key)


def around(document, *nodes):
    """`document` re-wrapped around the deal `nodes` alone, its market and every other block shared
    rather than copied, so the caller's document is left exactly where it was found."""
    return dict(document, Calc=dict(document['Calc'], Deals=dict(
        document['Calc']['Deals'], Deals={'Children': list(nodes)})))


def walked_factors(document, deal_path=None):
    """`(resolved, missing)` for the deals under one node of a document - `factor_universe` over
    that subtree against the document's own market data, with no model resolution and no pricing.

    No path is the book as it stands; a path walks the document `around` that ONE node. A
    `Calculation` block its declarations refuse is refused here in their words, the walk having
    nothing to answer with.
    """
    if deal_path is not None:
        document = around(document, deal_at(document, deal_path))
    universe = load(document).current_cfg.factor_universe()
    if 'calculation' in universe:
        raise ValueError('; '.join(universe['calculation']))
    return universe['resolved'], universe['missing']


def candidate_walk(document, deal, parent_reference, baseline):
    """`(deal_path, resolved, missing)` for a CANDIDATE spliced into a document - the walk of that
    subtree alone, so the answer is what this trade needs rather than what the book lacks.

    The booking's own AUTHORING verdict runs first and raises: a deal whose `Object` names no type
    would otherwise reach nothing and walk clean, and a model that misspelt a type would be told
    the market is fine. `deal_verdict`'s market-data half is deliberately not run - it is the
    question being asked.
    """
    deal_path = splice_deal(document, instrument_of(booked_node(deal)), parent_reference)
    refused = newly_said(load(document).validate(),
                         deal_references(deal_at(document, deal_path)), baseline)
    if refused:
        raise ValueError('; '.join(refused))
    return (deal_path,) + walked_factors(document, deal_path)


#: The candidate a pair's want-list is walked as: a vanilla option on it, which is what the desk
#: would quote and therefore exactly what such a market has to price.
PAIR_PROBE = {'Object': 'FXOptionDeal', 'Reference': 'setup', 'Underlying_Amount': 1.0,
              'Strike_Price': 1.0, 'Buy_Sell': 'Buy', 'Option_Type': 'Call',
              'Option_Style': 'European'}


def pair_factors(document, pair):
    """`(resolved, missing)` for everything a surface on `pair` is priced off.

    THE WANT-LIST IS THE WALK: a vanilla option on the pair is spliced in and the engine's own
    discovery answers, so each leg's spot is read at the curve its OWN `FxRate` block discounts on
    and a book carrying a ZARONIA-discounting rand gains no second rand curve. A leg the book has
    no spot for reaches nothing through it, so the curve the seed names for that currency is added
    by name - it is the one thing no walk can find until the block exists - unless the book already
    carries THAT curve, which the leg's new spot discounts on rather than re-authoring it.
    """
    factors = market_of(document)['Price Factors']
    left, right = structures.split_pair(pair)
    expiry = {'.Timestamp': (book_base_date(document) + datetime.timedelta(365)).isoformat()}
    probe = dict(PAIR_PROBE, Currency=right, Underlying_Currency=left,
                 FX_Volatility='{}.{}'.format(left, right), Discount_Rate=utils.own_curve_name(right, factors),
                 Expiry_Date=expiry, Delivery_Date=expiry)
    resolved, missing = walked_factors(around(document, {'Instrument': {'.Deal': probe}}))
    unspotted = ['InterestRate.{}'.format(currency) for currency in (left, right)
                 if 'FxRate.{}'.format(currency) not in factors
                 and 'InterestRate.{}'.format(currency) not in factors]
    return resolved, sorted(set(missing).union(unspotted).difference(resolved))


def dependency_answer(document, resolved, missing, seed=None, mapped=None, **named):
    """The walk as the JSON both dependency verbs answer: every factor with its status, and for a
    missing one the seed entry that would supply it - `supply` null where none would, never a
    guess - and the `note` saying who supplies it. A job that has already read the vocabulary
    threads it in."""
    seed = desk_seed() if seed is None else seed
    mapped = desk_map()[0] if mapped is None else mapped
    base = structures.base_currency(market_of(document))
    rows = []
    for factor in missing:
        supply, note = supply_of(factor, base, seed, mapped)
        rows.append({'factor': factor, 'status': 'missing', 'supply': supply, 'note': note})
    rows += [{'factor': factor, 'status': 'resolved', 'supply': None} for factor in resolved]
    return dict(named, base_currency=base, factors=rows)


@app.get('/book/dependencies', summary='What the book needs from the market, and what supplies it')
def book_dependencies(deal_path: str = None):
    """What a portfolio needs from the market, as data: `?deal_path=0/2` walks the deals under one
    node of the live book, no path the whole book.

    It is the engine's own discovery re-emitted - the factor walk over that subtree against the
    book's market data, no model resolution, no pricing and no write - so `missing` here is exactly
    what a booking is refused for. Each missing factor carries the `supply` that would fill it: the
    vocabulary block and key this desk seeds it under, how many `securities` the seed spells for it
    and how many the map has `verified`, and for a curve whether its entry declares `conventions`.
    A factor nothing in the seed could supply carries `supply` null and a `note` saying so, an
    equity or a commodity exactly as honestly as a currency nobody named.

    `POST /book/setup` is what acts on this.
    """
    document, etag = live_book().read()
    with refusals():
        resolved, missing = walked_factors(document, deal_path)
    return dependency_answer(document, resolved, missing, etag=etag, deal_path=deal_path)


@app.post('/book/dependencies', summary='What a candidate deal would need - writes nothing')
def book_dependencies_candidate(request: dict):
    """`{deal, parent_reference?}` - the same walk over a CANDIDATE, spliced the way the what-if
    splices one and answered for that subtree alone, so what comes back is what THIS trade needs
    rather than what the book happens to lack. The file never moves.

    THE BOOKING'S OWN AUTHORING VERDICT RUNS FIRST and refuses 422 in its words: a deal whose
    `Object` names no type reaches nothing, and answering "nothing is missing" to a model that
    misspelt a type is the failure this verb exists to cure. The market-data half of that verdict
    is not run - it is the question.
    """
    live = live_book()
    document, etag = live.read()
    if request.get('deal') is None:
        raise HTTPException(422, 'this walk is over a CANDIDATE deal - state it under `deal`; '
                                 'what the book itself needs is read without one')
    if request.get('deal_path') is not None:
        raise HTTPException(422, 'a walk names ONE thing - a candidate `deal`, or the `deal_path` '
                                 'of one the book holds. This request names both')
    with refusals():
        deal_path, resolved, missing = candidate_walk(
            document, request['deal'], request.get('parent_reference'),
            live.baseline(document, etag))
    return dependency_answer(document, resolved, missing, etag=etag, deal_path=deal_path)


#: What a set-up refuses on where a request names more than one want: it builds ONE want-list, and
#: a pair's is not a deal's.
ONE_SETUP = ('a set-up names ONE thing to build a market for - a `pair`, a `deal` or a `deal_path` '
             'of the live book, or none of the three for everything the book lacks. This one names '
             '{}')


def setup_scope(request, document, baseline):
    """What one set-up covers, refused by name where this desk's vocabulary could not supply it or
    the booking itself would refuse the candidate - the request trimmed to the single want it
    names, with the pair normalised to the spelling the seed is keyed by."""
    named = [key for key in ('pair', 'deal', 'deal_path') if request.get(key) is not None]
    if len(named) > 1:
        raise ValueError(ONE_SETUP.format(' and '.join(named)))
    scope = {key: request[key] for key in ('pair', 'deal', 'parent_reference', 'deal_path')
             if request.get(key) is not None}
    if 'deal' in scope:
        candidate_walk(deepcopy(document), scope['deal'], scope.get('parent_reference'), baseline)
    if 'pair' in scope:
        scope['pair'] = ''.join(structures.split_pair(scope['pair']))
        spelled = (desk_seed().get('fx_vol') or {}).get('pairs') or []
        reverse = scope['pair'][3:] + scope['pair'][:3]
        if scope['pair'] not in spelled:
            raise ValueError(
                'this desk seeds {} rather than {} - ask for that'.format(reverse, scope['pair'])
                if reverse in spelled else
                'this desk seeds no fx_vol surface for {}, so none is set up - a seat holding '
                'mark names it among the desk\'s securities (block `fx_vol`, key `pairs`), '
                'then sets it up'.format(scope['pair']))
    return scope


def standing_pairs(document):
    """The pairs the book already carries a quoted surface for - what a roll re-prices, since what
    a set-up must not leave behind is the market the book was already valuing on."""
    from derivus_bloomberg import security_map

    prices = market_of(document)['Market Prices']
    return sorted(security_map.pair_name(name.split('.', 1)[1]) for name in prices
                  if name.startswith('FXVolPrices.'))


def unsupplied_curve(curve, rows, dated, error):
    """Why a seeded strip yielded no curve, as a row a trader can act on.

    The emitter's own words where it refused the PLAN, and the SCREEN's where it emptied the strip:
    the emitter counts what it rejected and a held-out row is not rejected, so a book standing
    ahead of its market reads "nothing refused" there while every row is held out. The two dates
    and `POST /book/date` go in that case, a book valued forward being a legal state only that verb
    cures.
    """
    from derivus_bloomberg.ir_curve import CurveScreen, read_date

    screened = [row for row in rows if row.verdict]
    if not screened:
        return str(error)
    printed = max([read_date(row.last_update) for row in rows
                   if read_date(row.last_update)], default=None)
    return ('{} kept {} of {} seeded benchmarks - {}, so it is not set up. The book is dated {} '
            'and {}; a seat holding mark rolls the book onto its market where it stands ahead '
            'of one, or states the rows by hand').format(
                curve, len(rows) - len(screened), len(rows),
                ', '.join('{} {}'.format(count, verdict) for verdict, count
                          in sorted(Counter(row.verdict for row in screened).items())),
                dated.isoformat(),
                'the latest print it believed is {}'.format(printed.isoformat()) if printed else
                'the screen believes no print more than {} days older than that'.format(
                    CurveScreen().stale_days))


def held_with(not_supplied, spots, quotes, curves, discounts, named, standing):
    """The rows for everything a set-up must NOT land because what it depends on is not landing.

    A NEW CURRENCY IS INSTALLED AS A PAIR OR NOT AT ALL. Its curve values its own benchmark deals
    in the book's base, so the fit reads the currency's `FxRate` block exactly as that block reads
    the curve, and a surface reads both of its legs - each at the curve its OWN block names, which
    is not always the one this write would build. Each row names the factor it waits on, and
    `spots`, `curves` and `quotes` are trimmed IN PLACE, so what reaches the write is what the
    write can complete; a block the book already carries is nobody's dependant.

    `discounts` is one curve per currency, as an `FxRate` block names one, and `named` one currency
    per quote block, as its seed entry declares one: two rand curves are one currency, so neither
    map is the other inverted. Every lookup here is a membership test or a `get` and nothing is
    indexed, because what a queued job owes its caller is an outcome rather than a traceback.
    """
    unsupplied = {row['factor'] for row in not_supplied}
    rows = []
    for name in sorted(spots):
        currency = name.split('.', 1)[1]
        curve = 'InterestRate.{}'.format(discounts.get(currency, currency))
        if curve in unsupplied:
            unsupplied.add(name)
            rows.append({'factor': name, 'reason': 'held with {}'.format(curve)})
            del spots[name]
    for name, currency in sorted(named.items()):
        curve, spot = 'InterestRate.' + name.split('.', 1)[1], 'FxRate.' + currency
        if name in curves and spot not in standing and spot not in spots:
            rows.append({'factor': curve, 'reason': 'held with {}'.format(spot)})
            del curves[name]
    for name in sorted(quotes):
        surface = 'FXVol.' + name.split('.', 1)[1]
        # a leg discounts on the curve its OWN block names, and only then on the one being built
        holding = [factor for leg in surface.split('.')[1:] for factor in
                   ('FxRate.' + leg, 'InterestRate.' + (
                       standing.get('FxRate.' + leg, {}).get('Interest_Rate')
                       or discounts.get(leg, leg)))
                   if factor in unsupplied]
        if holding:
            rows.append({'factor': surface, 'reason': 'held with {}'.format(holding[0])})
            del quotes[name]
    return rows


def seeded_strip(source, seed, curve, conventions, as_of):
    """The seeded benchmark rows of a curve the book does not carry, priced off the terminal, every
    row the screen refused HELD OUT by name exactly as the curve verb holds one - so one dead
    ticker is one knot fewer rather than a refused strip.

    `seed` is the ONE reading the whole job takes, so the strip that is priced is the strip that
    was counted, discovered and verified.
    """
    from derivus_bloomberg import ir_curve

    return ir_curve.hold_out(ir_curve.price_rows(source, tuple(
        ir_curve.RatePrint(label=row['tenor'], kind='', security=row['security'], value=None)
        for row in ir_curve.seeded_rows(seed, curve)), as_of, conventions))


class SetupJob(Progressing):
    """The market a trade needs, built as ONE unit of queued work: the want-list walked, only the
    names the map has never heard of discovered, the surface, each new currency's spot and each new
    curve fetched, and the lot installed and bootstrapped in one atomic write through the curve
    verb's edit (`install`), what could not be filled named under `not_supplied`.
    `derivus_bloomberg` is imported inside `run`, as `BloombergJob` imports it, and the outcome
    rides the run's Stats under `Setup`.
    """

    #: Every answer carries these seven keys; a write adds the edit's own.
    STATS = 'Setup'
    BLANK = {'written': False, 'installed': [], 'refused': [], 'not_supplied': [], 'held_out': [],
             'check': [], 'discovered': {'added': {}, 'revived': {}}}

    def __init__(self, book, scope):
        self.book, self.scope = book, scope

    def want(self, document, etag, seed, mapped):
        """`({(block, key): the walk's row}, the wanted factors, the rows nothing seeds)` - the
        dependency walk of whatever this set-up names, read as the supplies that would fill it."""
        if 'pair' in self.scope:
            resolved, missing = pair_factors(document, self.scope['pair'])
        elif 'deal' in self.scope:
            _, resolved, missing = candidate_walk(
                document, self.scope['deal'], self.scope.get('parent_reference'),
                self.book.baseline(document, etag))
        else:
            resolved, missing = walked_factors(document, self.scope.get('deal_path'))
        rows = dependency_answer(document, resolved, missing, seed, mapped)['factors']
        supplied = [row for row in rows if row['status'] == 'missing' and row['supply']]
        return ({(row['supply']['block'], row['supply']['key']): row for row in supplied},
                [row['factor'] for row in supplied],
                [{'factor': row['factor'], 'reason': row['note']} for row in rows
                 if row['status'] == 'missing' and not row['supply']])

    def run(self):
        from derivus_bloomberg import discover, ir_curve, security_map
        from derivus_bloomberg.errors import BloombergFXError
        from derivus_bloomberg.session import BloombergSession

        today = datetime.date.today()
        document, etag = self.book.read()
        dated, base = book_base_date(document), structures.base_currency(market_of(document))
        discovered, not_supplied = {'added': {}, 'revived': {}}, []
        seed, (mapped, _) = desk_seed(), desk_map()
        try:
            self.note('reading the want-list')
            wanted, factors, not_supplied = self.want(document, etag, seed, mapped)
            if not wanted:
                return self.outcome(not_supplied=not_supplied)
            strips, routes, definitions = {}, {}, []
            with BloombergSession(timeout_ms=TERMINAL_TIMEOUT_MS) as session:
                for step, ((block, key), _) in enumerate(sorted(wanted.items())):
                    self.note('discovering {} {}'.format(block, key), step, len(wanted))
                    scoped = scoped_seed(seed, block, key)
                    # `extend` probes only what the map has never heard of and `reprobe_rejected`
                    # only what its ledger carries, so a verified scope costs the terminal nothing
                    discovered['added'].update(
                        {item.candidate.security: item.verdict for item
                         in discover.extend(mapped, scoped, session, today)[1]})
                    discovered['revived'].update(
                        discover.reprobe_rejected(mapped, scoped, session, today))
                if discovered['added'] or discovered['revived']:
                    mapped['generated'] = mapped.get('generated') or today.isoformat()
                    write_desk_file(MAP_FILE, mapped)
                for step, ((block, key), row) in enumerate(sorted(wanted.items())):
                    self.note('reading {} {}'.format(block, key), step, len(wanted))
                    try:
                        if block == 'fx_vol':
                            definitions.append(security_map.fx_vol_definition(mapped, key))
                        elif block == 'fx_spot':
                            pair, security = security_map.fx_spot_route(
                                mapped, row['factor'].split('.', 1)[1], base)
                            routes[pair] = security
                        else:
                            strips[key] = ir_curve.curve_conventions(seed, key)
                    except BloombergFXError as error:
                        not_supplied.append({'factor': row['factor'], 'reason': str(error)})
                # the same trip the tick takes, so one late print refuses the whole of it by name
                quotes, spots, late = fetch_quotes(session, definitions, routes, base, self.note)
                if late:
                    return self.outcome(not_supplied=not_supplied, discovered=discovered,
                                        refused=late)
                curves = {}
                for curve, conventions in sorted(strips.items()):
                    self.note('valuing the {} strip'.format(curve))
                    # the same `as_of` the tick screens its own rows against, so a book standing
                    # ahead of its market behaves here exactly as it does under a tick
                    curves[curve] = (conventions, seeded_strip(
                        session, seed, curve, conventions, dated))
                as_of = snap_date([row for _, rows in curves.values() for row in rows], dated)
                # WHEN THE PRINTS MOVE THE DATE the market the book already carries is re-priced in
                # this same session and lands in the same write, so it never holds two days at once
                rolled = market_fetch(session, mapped, document, standing_pairs(document),
                                      self.note, as_of=as_of) if as_of > dated else None
            if rolled is not None and rolled.late:
                return self.outcome(not_supplied=not_supplied, discovered=discovered,
                                    refused=rolled.late)
            held = [line for curve, (_, rows) in sorted(curves.items())
                    for line in held_rows(curve, rows)]
            return self.install(document, seed, dated, as_of if rolled is None else
                                rolled.as_of, factors, quotes, curves, spots, discovered,
                                not_supplied, held, rolled)
        except BloombergFXError as error:
            # a print the terminal would not answer for is a named REFUSAL, never a job error -
            # `Metronome.cause` and a polling model both read `refused` off these Stats
            return self.outcome(refused=[str(error)], not_supplied=not_supplied,
                                discovered=discovered)

    def install(self, document, seed, dated, as_of, factors, quotes, strips, spots, discovered,
                not_supplied, held, rolled=None):
        """Everything fetched, landed in ONE atomic write: each new currency's `FxRate` block on
        the engine's axis, each new `InterestRatePrices` block authored on `as_of`, the day the
        write is dated - the latest print the whole trip came back with, a roll's own among them -
        the surface's quote block, the entries that solve them, and - where the prints rolled the
        date - the market the book already carried, re-priced in the same session.

        NOTHING LANDS THAT WOULD DEPEND ON A BLOCK THE WRITE WILL NOT CARRY: a curve that cannot be
        authored is `not_supplied` with the screen's own account of it, a new currency's spot and
        curve are HELD with each other because each fit reads the other's block, and a surface is
        held with whichever leg is not coming. What is left lands, and a bootstrap that complains
        still writes nothing and comes back verbatim.
        """
        from derivus_bloomberg import ir_curve
        from derivus_bloomberg.errors import BloombergFXError

        carried = market_of(document)
        base = structures.base_currency(carried)
        rates = seed['rates']
        discounts ={rates[curve].get('currency', curve): curve for curve in sorted(strips)}
        named = {ir_curve.market_price_name(curve): rates[curve].get('currency', curve)
                 for curve in sorted(strips)}
        curves = {}
        for curve, (conventions, rows) in sorted(strips.items()):
            try:
                name, block = ir_curve.author_block(
                    {'curve': curve, 'currency': rates[curve].get('currency', curve),
                     'conventions': conventions, 'rows': rows},
                    as_of, curve_holidays(document, conventions.calendar))
                curves[name] = block
            except BloombergFXError as error:
                not_supplied.append({'factor': 'InterestRate.' + curve,
                                     'reason': unsupplied_curve(curve, rows, dated, error)})
        not_supplied += held_with(not_supplied, spots, quotes, curves, discounts, named,
                                  carried.get('Price Factors', {}))
        own, repriced = dict(curves), []
        if rolled is not None:
            held, repriced = held + rolled.held, sorted(rolled.curves) + sorted(rolled.quotes)
            curves, quotes, spots = (dict(rolled.curves, **curves), dict(rolled.quotes, **quotes),
                                     dict(rolled.spots, **spots))
        if not (curves or quotes or spots):
            return self.outcome(not_supplied=not_supplied, discovered=discovered, held_out=held)
        self.note('installing and bootstrapping', len(factors), len(factors))

        def edit(document, etag):
            market = explicit(document)
            for name, value in sorted(spots.items()):
                currency = name.split('.', 1)[1]
                if name in factors:
                    market.setdefault('Price Factors', {})[name] = {
                        'Spot': value['Spot'], 'Interest_Rate': discounts.get(currency, currency)}
            added = configure(document, ([CURVE_BOOTSTRAPPER] if curves else []) + (
                [VOL_BOOTSTRAPPER] if quotes else []))
            write, outcome = curve_edit(
                document, curves, as_of, quotes,
                {name: value for name, value in spots.items() if name not in factors}, held,
                families=added)
            if not write:
                return write, outcome
            return True, dict(outcome, installed=sorted(
                set(factors) & set(market.get('Price Factors', {}))))

        answer = {'installed': [], 'refused': [], 'held_out': held}
        answer.update(self.book.mutate(lambda document, etag: job_edit(edit, document, etag)))
        return self.outcome(discovered=discovered, not_supplied=not_supplied,
                            check=self.check(base, seed, answer, own, repriced), **answer)

    def check(self, base_currency, seed, answer, curves, repriced=()):
        """What a trader should look at after a set-up: a curve on the conventions the packaged
        questionnaire ships rather than ones this desk declared, the benchmarks the screen held
        out, every standing block the roll re-priced, and a surface the book's base currency is
        neither leg of. Empty where a set-up wrote nothing."""
        from derivus_bloomberg import security_map

        if not answer.get('written'):
            return []
        shipped = security_map.read_seed(security_map.packaged_seed())['rates']
        named = sorted(name.split('.', 1)[1] for name in curves)
        rows = ['{} was set up on the conventions this build ships - read them back on the Curves '
                'screen'.format(curve) for curve in named if seed['rates'][curve].get('conventions')
                == (shipped.get(curve) or {}).get('conventions')]
        rows += ['{} benchmark rows were held out - the Securities screen names the print behind '
                 'each'.format(len(answer['held_out']))] if answer['held_out'] else []
        # the roll re-prices the market the book already carried, and a block whose quotes moved
        # under a desk's feet is the first thing that desk should read back
        rows += ['{} was re-priced onto {} with this set-up'.format(name, answer['base_date'])
                 for name in repriced]
        return rows + ['{} is a cross - {} is neither leg, so its spot model is fitted for the '
                       'pair: a seat holding mark calibrates it for {}'.format(
                           name, base_currency, name.split('.', 1)[1])
                       for name in answer.get('installed', [])
                       if name.startswith('FXVol.') and base_currency not in name.split('.')]


@app.post('/book/setup', summary='Build the market a trade needs - discovered, installed, solved')
def book_setup(request: dict):
    """`{pair?, deal?, parent_reference?, deal_path?}` - one of the three, or none of them for
    everything the book lacks, built end to end as one queued job (`SetupJob`).

    The want-list is `GET /book/dependencies`'s: for a `pair` its surface, both legs' spots and the
    curve each discounts on, for a `deal` or a `deal_path` the walk of that subtree; nothing
    missing writes nothing and asks no terminal. In one trip every supplying seed entry is
    discovered scoped and the map rewritten, every wanted print checked for freshness before any is
    fetched, and the lot installed and bootstrapped in one atomic write of the book.

    Answers `{result_id, status}` like `/execute`, the outcome under `stats.Setup`: `written`,
    `installed` the factors written, `refused` what refused the write (only with `written: false`),
    `not_supplied` `{factor, reason}` for each want not filled, and `check` what a trader should
    look at. Refused 422 at submission, after the seat writing it (`marking`), where this
    workstation has no terminal, the book declares no `Bootstrapper Configuration`, the pair is one
    this desk's vocabulary does not spell, or the `deal` one the booking verb would refuse.
    """
    from derivus_bloomberg.errors import BloombergFXError

    marking(request, 'market_setup')
    live = live_book()
    document, etag = live.read()
    with refusals():
        bootstraps(market_of(document))
    if not terminal_status()['present']:
        raise HTTPException(422, NO_TERMINAL)
    try:
        scope = setup_scope(request, document, live.baseline(document, etag))
    except (BloombergFXError, ValueError) as error:
        raise HTTPException(422, str(error))
    return SetupJob(live, scope).submit(spine.TELEMETRY, {'book': etag, 'setup': scope},
                                        request.get('actor'), book_name(document))


def spot_model_family(family):
    """The bootstrapper class that fits `family`, by the naming convention the pin resolves its
    parameters on (`utils.spot_model_factor`). A family that authors no quote block off the
    book's own built surface has nothing for this verb to run, and refuses by name."""
    calibrator = getattr(bootstrappers, '{}ModelParameters'.format(family), None)
    if not hasattr(calibrator, 'fx_surface_block'):
        raise ValueError(
            '{0!r} names no spot model this verb calibrates - {0}ModelParameters authors no quote '
            'block off a built surface. The model this book pins is {1!r}'.format(
                family, structures.Structure.spot_model))
    return calibrator


def spot_model_factor(family, block_name):
    """The price factor a `<family>ModelPrices.<name>` block writes - `utils.spot_model_factor`,
    the key the pin checks and the engine's own lookup takes."""
    return utils.spot_model_factor(family, block_name.split('.', 1)[1])


def spot_model_block(document, pair, family):
    """`(the family's calibrator, name, block)` - the quote block `family` fits `pair` off, read
    off the book's own built surface on the ladder its `Bootstrapper Configuration` entry states,
    under the leverage prior `desk_seed` states turned onto the axis the fit will describe."""
    from derivus_bloomberg import security_map

    calibrator, config = spot_model_family(family), load(document).current_cfg
    params = config.params
    fitted = utils.spot_model_pair(
        *structures.split_pair(pair), structures.base_currency(params))[0]
    return (calibrator,) + calibrator.fx_surface_block(
        pair, params['Price Factors'], params['System Parameters'],
        params['Price Factor Interpolation'], config.holidays,
        security_map.leverage_prior(desk_seed(), pair, underlying=fitted),
        params['Bootstrapper Configuration'].get(calibrator.__name__))


def spot_model_reach(document, pair, family):
    """What a fit of `family` on `pair` prices on the book `document` is, in words: each deal type
    honouring the family the book holds trades of on the pair, pinned to it or left lognormal
    (`structures.priced_under`), and what a quote made now prices under and its acceptance pins."""
    market, legs = market_of(document), structures.split_pair(pair)
    held = Counter(
        block['Object'] for block in held_deals(priced(document))
        if family in getattr(deal_class(block.get('Object')), 'spot_models', ())
        and {block.get('Underlying_Currency'), block.get('Currency')} == set(legs))
    told = ['{}, {} trade{} {}'.format(
        kind, held[kind], 's' * (held[kind] != 1),
        'pinned to {} and priced under this fit'.format(family)
        if structures.priced_under(market, kind, *legs)[0] == family
        else 'not pinned and staying on the lognormal reading') for kind in sorted(held)]
    return ('On {} this book holds {}. A quote made now prices under {f}, and accepting it pins '
            'its deal type to {f} for the whole book'.format(
                pair, '; '.join(told) or 'no trade a {} fit prices'.format(family), f=family))


def spot_model_edit(document, pair, family):
    """The calibration as ONE edit closure over a wire document, for `Book.mutate`: the quote block
    authored off the book's own built surface and installed through `market_edit`, `authored`
    since its strikes move with the surface, and the fitted factor landing with it in one atomic
    write. The family's entry is borrowed for the run where the book declares none and handed
    back after, since a book left declaring it would refit on every tick.
    """
    market = explicit(document)
    bootstraps(market_of(document))
    calibrator, name, block = spot_model_block(document, pair, family)
    # the section is keyed by what a family writes, and its entry names the stem it routes on
    entry = calibrator.__name__
    borrowed = configure(document, [entry])
    written, outcome = job_edit(market_edit, document, {name: as_json(block)}, {}, 'Yes',
                                authored={name}, families=borrowed)
    if borrowed:
        market['Bootstrapper Configuration'].pop(entry, None)
    factor = spot_model_factor(family, name)
    # the parameters are read back off the WRITE - a refused bootstrap leaves the section as it was,
    # and reporting the standing block would report the previous fit as this one's answer
    fitted = (market_of(document)['Price Factors'].get(factor) or {}) if written else {}
    return written, dict(outcome, pair=pair, family=family, block=name, factor=factor,
                         quotes=len(block['instrument']['European_Options']),
                         source=block['instrument']['Quote_Source'],
                         parameters={key: value for key, value in fitted.items()
                                     if key != 'Property_Aliases'},
                         **({'reach': spot_model_reach(document, pair, family)} if written else {}))


class SpotModelJob(Progressing):
    """One pair's spot-model calibration as ONE unit of queued work.

    The XVA mosaic's pattern, for its reason: the fit is a least squares over a simulated walk and
    takes minutes on a ladder reaching a year, so it is queued at `HEAVY` and must not sit in front
    of a salesperson's quote.

    No second file and no projection: the fitted `<family>ModelParameters.<pair key>` block - the
    pair's non-base token, or `<later>.<earlier>` alphabetically for a cross - lands in the book's
    own `Price Factors`, which every read of the book already serves and an accrual leg resolves by
    naming convention. The outcome rides the run's `Stats` under `SpotModel`.
    """

    STATS = 'SpotModel'

    def __init__(self, book, pair, family, result_id):
        self.book, self.pair, self.family, self.result_id = book, pair, family, result_id

    def run(self):
        # minutes behind one result id, so the worker says what it is doing
        self.note('fitting {} to {} against its own vega-weighted ladder'.format(
            self.pair, self.family), 0, 1)
        return self.outcome(**self.book.mutate(
            lambda document, etag: spot_model_edit(document, self.pair, self.family)))


@app.post('/book/model', summary="Calibrate one pair's spot model off its built surface")
def book_model(request: dict):
    """`{pair, family?}` - fit one FX pair's spot-model parameters against the vega-weighted vols
    the family's own ladder, its `Bootstrapper Configuration` entry, reads off the surface the book
    carries, and land them in it (`spot_model_edit`). `family` defaults to
    `structures.Structure.spot_model`, the model an accrual leg is pinned to.

    On request, never on the tick: queued at the heavy cost class, the family borrowed into the
    configuration for the run and handed back. Answers `{result_id, status}` like `/execute`, the
    outcome under `stats.SpotModel`, the id keyed on the book and the desk's vocabulary. Refused
    on the request thread, after the seat writing it (`marking`), on a pair the book carries no
    built surface for and a family that calibrates nothing off one.
    """
    marking(request, 'spot_model')
    live = live_book()
    document, etag = live.read()
    pair, family = request.get('pair'), request.get('family') or structures.Structure.spot_model
    if not pair:
        raise HTTPException(422, 'a calibration names the pair it fits, e.g. {"pair": "USDZAR"}')
    with refusals():
        # one pair grammar across the verbs: the quote verbs' USDZAR / USD/ZAR and the factor's
        # own USD.ZAR all name the surface FXVol.USD.ZAR
        pair = '{}.{}'.format(*structures.split_pair(pair))
        # the pre-flight IS the emitter, run on the read copy and thrown away: every refusal it
        # names is a fact about the book a desk must hear now rather than poll for
        block_name = spot_model_block(document, pair, family)[1]
    # content addressed on the book it fits and the vocabulary its prior is read from: the same
    # calibration over both unmoved is one execution, and asking again after a tick refits
    result_id = content_hash({'book': etag, 'model': [family, pair],
                              'vocabulary': [settled(path) for path in vocabulary_files()]})
    return dict(queued(Job(result_id, SpotModelJob(live, pair, family, result_id), {},
                           spine.CURIOSITY, actor=request.get('actor'), book=book_name(document)),
                       HEAVY), factor=spot_model_factor(family, block_name))


class Metronome:
    """`DV_Service --tick SECONDS` - the background market ticker, a thread that submits every beat
    through `submit_bloomberg`, the seam `/book/bloomberg` rides, and adds a clock: a beat whose
    predecessor is still queued or running is skipped, as the executor's own store says; a routine
    beat never provisions; and a failed one is a warning line naming the cause, `TICK_FAILURES` in
    a row stretching the interval `TICK_STRETCH`-fold until one succeeds.
    """

    def __init__(self, interval, scope=None):
        self.interval = interval
        self.scope = scope or {}
        self.pending = None
        self.failures = 0
        self.stretched = False

    def pending_status(self):
        """Where the tick this thread last submitted got to - `queued`, `running`, `done`,
        `error`, or None when there is nothing to wait on. The whole skip decision is this."""
        outcome = EXECUTOR.result(self.pending) if self.pending is not None else None
        return None if outcome is None else outcome['status']

    def cause(self, outcome):
        """Why the last tick failed, or None if it did not. A job that raised carries its message;
        a job that refused carries `refused` under its own Stats - and anything that did not write
        is a failure whatever else it says, because the write is the point of a tick."""
        if outcome.get('status') == 'error':
            return outcome.get('error')
        bloomberg = outcome.get('stats', {}).get('Bloomberg', {})
        if bloomberg.get('written'):
            return None
        return '; '.join(bloomberg.get('refused', [])) or 'the tick wrote nothing'

    def failed(self, cause):
        self.failures += 1
        LOG.warning('bloomberg tick failed (%d in a row): %s - the book is untouched',
                    self.failures, cause)
        # `==`, not `>=`: the stretch is announced once, not once per failure after it
        if self.failures == TICK_FAILURES:
            self.stretched = True
            LOG.warning('bloomberg ticks stretched to every %gs until one succeeds',
                        self.interval * TICK_STRETCH)

    def succeeded(self, outcome):
        if self.stretched:
            LOG.warning('bloomberg tick recovered - back to every %gs', self.interval)
        self.failures, self.stretched = 0, False
        LOG.debug('bloomberg tick landed in %ss',
                  outcome.get('stats', {}).get('Bloomberg', {}).get('seconds'))

    def beat(self):
        """One beat: skip if the last tick is still in flight, else judge it and submit the next.

        Judging at the TOP rather than after submitting is what keeps a beat a submission - the
        metronome never waits on a terminal, it only reads what the worker has already filed.
        """
        if self.pending_status() in ('queued', 'running'):
            LOG.debug('bloomberg tick skipped - the last one is still in flight')
            return
        settled = EXECUTOR.result(self.pending) if self.pending is not None else None
        # cleared BEFORE the submit, so a submit that refuses cannot leave a settled result to be
        # judged - and counted - a second time on the next beat
        self.pending = None
        if settled is not None:
            cause = self.cause(settled)
            if cause is None:
                self.succeeded(settled)
            else:
                self.failed(cause)
        marking({'actor': spine.hub()}, 'terminal_tick')
        self.pending = submit_bloomberg(self.scope, routine=True)['result_id']

    def run(self):
        while True:
            time.sleep(self.interval * (TICK_STRETCH if self.stretched else 1))
            try:
                self.beat()
            except Exception as error:
                # the thread outlives every beat: a book that went away, a terminal that did, a
                # bug in a fetch. `detail` is an HTTPException's message - the refusals the shared
                # seam already spells, in the wording a POST would have got back
                self.failed(getattr(error, 'detail', None) or error)

    def start(self):
        _s.TICKER = self
        threading.Thread(target=self.run, daemon=True).start()
        return self
