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

"""XVA projection, exposure profiles, funding curves, and credit limit usage routes."""

from . import (PATHS_FILE, Context, bootstrappers, content_hash, desk_file, dv_home, instruments,
               riskfactors, solve_deal_field, spine, structures, utils)
from fastapi import Depends, FastAPI, HTTPException, Request
from .service_answers import (
    ResultJob, DealMark, FactorRisk, QuoteRisk, PairRisk, SurfaceVega, PositionMark, RiskView,
    SpineBlock, TICKET_STATES, Ticket, Position, PositionsView, Moved, ActivityRow, ActivityPage,
    MOVEMENT_KIND, MOVEMENT_SUBJECT, MOVEMENT_ASSET, Movement, Balance, CashView, MarkedDay,
    MarkedDays, LIVE_END, PnlMarks, PnlView, CollateralView, MOVES, DECLARED_BY, RECORDED,
    Entity, EntitiesView, Agreement, AgreementsView, AgreementDeclared, TermsMoved,
    LimitsDeclared, DeclaredLimits, DiaryRow, DiaryView, WorkRow, ListDeclared, WorklistView,
    SeatView, CloseVerdict, SettlementFile, RECALC_SAID, Recalc, RecalcQueued, CreditLimit,
    XvaRow, Funding, XvaView, STEPPED, Increment, XvaProfile, QUOTE_READ, STANDS, ACCEPTED,
    QUOTED, PINNED, Booked, Booking, PendingQuote, QuoteGiven, QuotesView)
from ._version import __version__
from .config import Config, ModelParams, as_json
from .spine import (AGREEMENT_STATE, HOLDING_AMOUNTS, SETTLED, SETTLES, Collateral, PnL, book_name,
                    decoded, diary, export_settlements, judge_calculation, paper, replay)
from .schema import (EXPOSURES, PRICES_KEY, mapping, ancestors, completed, deal_at, declared_block,
                     declared_defaults, declared_factors, declared_fields, declared_settlements,
                     engine_default, explicit, ignored, instrument_of, is_set, job_children,
                     live_deals, netting_sets, partition_market_price, quote_stamps, quote_table,
                     remove_deal,
                     settlement_days, sniff_indent, splice_deal, stated_messages, tables_of,
                     tenor_fields, update_market_quote, validate_instrument, value_message, walk,
                     walk_job_deals, Answer, F, UNSET, emit_answers, holds, read_row, deal_class,
                     stated)
from copy import deepcopy
import json
import math
import os
import threading
from . import service as _s
from .service import (
    EXECUTOR, HEAVY, Job, UNREACHED, announced, app, around, as_of, book, clients_under,
    close_verdict, dependency_answer, folds, hub_diary, live_book, load, market_key,
    market_stamp, missing_factor, plain, polled, positions_standing, priced, queued, refusal,
    refusals, results, settled, stamp, vocabulary_files, with_agreement, write_file)


#: The desk PROJECTION's own file, beside the book in `DV_HOME`. A file rather than memory because
#: it is a desk file like the book: the blotter's XVA view is a READ of it, and it has to survive
#: the service restarting without the desk paying for a whole recalc to see its own numbers again.
XVA_FILE = 'xva.json'
XVA_LOCK = threading.Lock()

#: The floor a recalc lays under each adjustment block it writes (`xva_document`), what a desk
#: PROJECTION wants: deterministic deflation, hazard rates and funding, and no gradient. `Calculate`
#: and `Counterparty` are decided per set, and the curves are the book calculation's to state.
XVA_FLOOR = {'Bank': '', 'Deflate_Stochastically': 'No', 'Gradient': 'No'}
XVA_CVA_BLOCK = dict(XVA_FLOOR, Stochastic_Hazard_Rates='No')
XVA_FVA_BLOCK = dict(XVA_FLOOR, Stochastic_Funding='No')

#: What a set's runs file on its row beside its status, each a null where they said nothing.
XVA_COLUMNS = ('cva', 'fva', 'peaks', 'after_collateral', 'currency', 'as_of', 'result_id',
               'plan_hash', 'values_hash', 'seed', 'quasi_seed')

#: What a set's row and a credit charge say where a run reported a number that is not one.
NOT_A_NUMBER = ("the run reported its {} as no number, so it is a failed run and files none: a "
                "value the set's trades or the market they read state is not a number")

#: What a row says where it lacks a column every run files (`XvaJob.row`), its numbers unread.
FOREIGN_ROW = ('this row is not one this version of the service filed, so its numbers are not '
               'read: recalc the set')


def xva_path():
    return os.path.join(dv_home(), XVA_FILE)


def read_projection():
    """The projection as it stands on disk - `{'sets': {Reference: row}}`, empty where no recalc
    has ever run, and a damaged file refused by name (`desk_file`). A fresh parse every time, the
    worker thread writing this file and the request thread reading it."""
    with refusals():
        return desk_file(XVA_FILE, {'sets': {}}, 'XVA projection')


def write_row(reference, row):
    """One set's row into the projection under one lock: read, replace that row, write it back
    (`write_file`).

    A MOSAIC on purpose. Only the named row moves, every other row keeps the `as_of` of the run
    that produced it, and a partial recalc is therefore a partial WRITE rather than a whole file
    rebuilt from whatever happened to be current. The lock is what lets the queue drain set after
    set without one row's write losing another's.
    """
    with XVA_LOCK:
        projection = read_projection()
        projection.setdefault('sets', {})[reference] = row
        os.makedirs(dv_home(), exist_ok=True)
        write_file(xva_path(), json.dumps(projection, indent=2))
    return row


def set_terms(deal):
    """`(counterparty, collateralized)` off a netting set's own CSA fields: the
    `Credit_Support_Amounts.Counterparty` whose `SurvivalProb` the engine prices the set's CVA on,
    and the record's reading of whether the set is collateralised (`CSA.collateralised`), where only
    `'True'` collateralises it."""
    support = deal.get('Credit_Support_Amounts') or {}
    return support.get('Counterparty') or '', spine.package().projections.CSA.collateralised(deal)


def collateral_moves(deal):
    """Which way the collateral of the netting set `deal` states moves (`MOVES`), off the first row
    of each threshold a calculation reads, one `UNREACHED` never crossed; None where the set is not
    collateralised (`set_terms`)."""
    if not set_terms(deal)[1]:
        return None
    support = deal.get('Credit_Support_Amounts') or {}
    zero = instruments.NettingCollateralSet.ZERO_SUPPORT
    received, posted = ((support.get(key) or zero)['.CreditSupportList'][0][1]
                        for key in ('Received_Threshold', 'Posted_Threshold'))
    return MOVES[received < UNREACHED, posted > -UNREACHED]


def xva_document(document, node, counterparty, adjustment='Credit_Valuation_Adjustment'):
    """A `CreditMonteCarlo` job over the book carrying ONE netting set's subtree (`around`), with
    the one `adjustment` block switched on and the other off against the counterparty the SET names;
    a set's XVA reads two of these (`xva_runs`). A job with the CVA alone on reports the exposure
    unweighted by survival, which a job with the FVA on would multiply by the counterparty's
    survival (`CMC_State.scale_survival`).

    The market, calendars, bootstrappers and report currency travel whole, shared and not copied.
    Each block is the recalc's floor (`XVA_FLOOR`) under the block the calculation states, every
    authored field kept but `Calculate` and the counterparty; no path count, batching or curve is
    written, so nothing here reads the market. The FVA funds at the curves the calculation it is
    handed states (`priced`), never at a set's own `Funding_Rate`, its collateral adjustment's term.
    """
    run = around(document, node)
    calculation = dict(run['Calc']['Calculation'], Object='CreditMonteCarlo')
    for name, floor in (('Credit_Valuation_Adjustment', XVA_CVA_BLOCK),
                        ('Funding_Valuation_Adjustment', XVA_FVA_BLOCK)):
        calculation[name] = {**floor, **(calculation.get(name) or {}), 'Counterparty': counterparty,
                             'Calculate': 'Yes' if name == adjustment else 'No'}
    run['Calc']['Calculation'] = calculation
    return run


def xva_runs(document, node, terms):
    """`[credit, funding]`, the two jobs one netting set's XVA reads (`xva_document`) against the
    counterparty its `terms` name (`set_terms`): the set as written with the CVA alone on, and with
    the FVA alone on, at both periods 0 where it has a margin period of risk
    (`NettingCollateralSet.margined`), so its FVA funds what its collateral leaves rather than its
    closeout (`xva_results`). The credit job alone where `document`'s calculation states no funding
    curve (`funding_curves`): it funds at the risk-free curve, and its FVA is nought unrun."""
    credit = xva_document(document, node, terms[0])
    if not any(funding_curves(document['Calc']['Calculation']).values()):
        return [credit]
    deal, funded = node['Instrument']['.Deal'], node
    # a set not stating `Collateralized` reads uncollateralised here and is refused in its run
    if terms[1] and instruments.NettingCollateralSet.margined(completed(deal)):
        funded = dict(node, Instrument=dict(node['Instrument'], **{
            '.Deal': dict(deal, Liquidation_Period=0, Settlement_Period=0)}))
    return [credit, xva_document(document, funded, terms[0], 'Funding_Valuation_Adjustment')]


def xva_results(results):
    """What one set's XVA reads off the `Results` of its runs (`xva_runs`): the credit run's, its
    exposure and a CVA gradient its calculation asks for among them, with the funding run's FVA,
    nought where it has none."""
    return dict(results[0], fva=results[1]['fva'] if results[1:] else 0.0)


def funding_plan(plans):
    """`{funding_plan_hash}`, the second of the plans of a set's runs (`xva_runs`), the one its FVA
    is read from, for a stamp naming the first as `plan_hash`; empty where it has no second."""
    return {'funding_plan_hash': plans[1]} if plans[1:] else {}


def exposure(profile):
    """`{peaks, after_collateral, profile}` off a run's `exposure_profile` table in wire form: the
    largest number of `EE` and of each `PFE_` column, `{value, day}` with the day it first falls
    on; the `EE` of its first row, the base date's, where a set's value is net of the collateral
    it holds, nought where the client is owed; and the table itself as `{columns, index, data}`,
    every day `YYYY-MM-DD`. A cell that is not a number fails the run (`NOT_A_NUMBER`)."""
    frame, peaks, after = profile['.DataFrame'], {}, None
    days = [plain(label) for label in frame['index']]
    for at, column in enumerate(frame['columns']):
        values = [row[at] for row in frame['data']]
        for day, value in zip(days, values):
            # a cell the run computed as NaN travels as a null
            if value is None or not math.isfinite(value):
                raise ValueError(NOT_A_NUMBER.format('{} exposure on {}'.format(
                    column.replace('_', ' '), day)))
        if column == 'EE' or column.startswith('PFE_'):
            peak = max(values)
            peaks[column] = {'value': peak, 'day': days[values.index(peak)]}
            after = values[0] if column == 'EE' else after
    return {'peaks': peaks, 'after_collateral': after, 'profile': dict(frame, index=days)}


class XvaJob:
    """One netting set's CVA and FVA as ONE unit of queued work - the runs `xva_runs` composes - and
    the projection row it lands as.

    TWO COLUMNS, ONE UNIT: the row carries both under one `as_of` and one replay tuple, its FVA off
    the set's funding run and every other column off its credit run (`xva_results`). No KVA column
    is filed, not even a null: nothing computes a capital charge, and a null would read as "not run
    yet". A whole-book recalc queues one of these per set, so a quote or a base valuation asked
    mid-recalc jumps every set still waiting and the projection fills in row by row.

    The row is written on completion EITHER WAY: a run that failed, skipped a deal
    (`utils.run_whole`) or reported a number that is not one (`NOT_A_NUMBER`) lands `failed` in its
    own words with the factor it wanted under `missing` (`failed`), and the error still travels to
    the result store.

    It holds the set's documents, and the worker loads each onto a context sharing the live book's
    parse cache (`load`), so nothing parses on the request thread."""

    def __init__(self, documents, reference, terms, result_id, stamp):
        self.documents, self.reference = documents, reference
        self.counterparty, self.collateralized = terms
        self.result_id, self.stamp = result_id, stamp

    def row(self, **fields):
        """The set's row: who it is against, what was run, and what came back - the replay tuple
        included, so a number on the blotter can be reproduced from the row alone: `plan_hash` the
        content hash of the set's credit run, `values_hash` that of the digests of the market data
        and calendar files it names, and `currency` the one the run reported in. The plan its FVA
        is read from is on the stamp its `result_id` names (`funding_plan`).

        Both adjustment columns, `peaks`, `profile` (`exposure`) and `missing` (`failed`) are in
        the BASE dict as nulls, so a row is never filed missing one: a failure path states its error
        and nothing else, and every row the file carries has the same keys whatever happened to it."""
        row = dict.fromkeys(XVA_COLUMNS + ('profile', 'missing'))
        row.update({key: self.stamp[key] for key in XVA_COLUMNS if key in self.stamp},
                   counterparty=self.counterparty, collateralized=self.collateralized,
                   currency=structures.reporting_currency(self.documents[0]),
                   result_id=self.result_id, as_of=as_of())
        return dict(row, **fields)

    def failed(self, error, factor=None):
        """The row of a run that failed saying `error`, and where it failed for want of the price
        factor `factor` (`utils.MissingFactor`), its name under `missing` - the run's fact, which
        the XVA read joins with what supplies it (`xva_view`)."""
        return self.row(status='failed', error=error, missing=factor)

    @staticmethod
    def adjustments(results):
        """The columns one run's results carry - `{'cva': ..., 'fva': ...}` - off the run's
        `Results` or a stored result's `tables`, the same mapping either side of the JSON. A missing
        `fva` is a defect of the run, never a null a desk would read as no funding cost: it raises,
        as does an adjustment that is not a number (`NOT_A_NUMBER`), and `run_job` files the row as
        failed.
        """
        fva = results['fva']
        numbers = {'cva': float(results['cva']), 'fva': None if fva is None else float(fva)}
        unread = [name.upper() for name, number in numbers.items()
                  if number is not None and not math.isfinite(number)]
        if unread:
            raise ValueError(NOT_A_NUMBER.format(' and '.join(unread)))
        return numbers

    def landed(self, result):
        """The row a run the store ALREADY holds lands as: a set whose numbers are filed is
        written up from them rather than run again."""
        if result['status'] != 'done':
            return self.failed(result.get('error'), result.get('missing'))
        return self.row(status='done', **self.adjustments(result['tables']),
                        **exposure(result['tables']['exposure_profile']))

    def run_job(self):
        try:
            outs = [utils.run_whole(lambda: load(document).run_job())[1]
                    for document in self.documents]
            out = dict(outs[0], Results=xva_results([answer['Results'] for answer in outs]))
            landed = dict(exposure(as_json(out['Results']['exposure_profile'])),
                          **self.adjustments(out['Results']))
        except Exception as error:
            write_row(self.reference, self.failed(str(error), missing_factor(error)))
            raise
        write_row(self.reference, self.row(status='done', **landed))
        return None, out


RECALC_SAID['running'] = RECALC_SAID['queued']


@app.post('/book/xva', summary='Recalculate the XVA projection - every netting set, or the named ones')
def book_xva(request: dict):
    """`RecalcQueued` - `{netting_sets: [Reference] | null}`, null being every
    `NettingCollateralSet` in the book.

    THE PROJECTION IS NOT REFRESHED ON THE TICK. A credit Monte Carlo is minutes of device time, so
    `xva.json` moves only when a desk asks, and this is the asking. One job per SET, at the CMC's
    own cost class, each writing its own row on completion - so a partial recalc moves the rows it
    names and the desk's quotes keep jumping the queue while the sets drain.

    Each job runs the `CreditMonteCarlo`s `xva_runs` composes over the book carrying THAT set's
    subtree against the counterparty its own `Credit_Support_Amounts` names - a credit run, the
    CVA alone on, which the exposure, its peaks, the profile and the CVA are read off, and a
    funding run, the FVA alone on and at both periods 0 for a margined set, or the credit run
    alone with an `fva` of 0.0 where the calculation states no funding curve (`xva_results`) -
    landing as one row under one `as_of`. A
    reference that names no netting set refuses BY NAME and queues nothing at all. WHAT IT RUNS AT
    is the book file's own calculation, and on a desk that records the `calculation` policy's
    credit block over it: the official run.

    NOTHING IS PARSED HERE. A set's stamp is the content hash of each document it runs
    (`funding_plan`), the resolved paths of the market data and calendar files they name, the
    engine version and the two seeds; no file is read on the request thread.

    Answers `{queued: [{reference, result_id, run}]}`, `run` saying in words whether the set runs
    now or stands on an earlier run (`RECALC_SAID`). Content addressing applies: the same set over
    an unmoved book and unmoved file paths is one run, and asking twice hands back the id of the
    first.
    """
    document = priced(live_book().read()[0], 'CreditMonteCarlo')
    named = request.get('netting_sets')
    if named is not None and spine.configured():
        for reference in named:
            with_agreement(document, reference)
    found = {node['Instrument']['.Deal'].get('Reference'): node
             for _, node in netting_sets(document)}
    references = sorted(found) if named is None else list(named)
    unknown = [reference for reference in references if reference not in found]
    if unknown:
        raise HTTPException(422, 'the book carries no NettingCollateralSet called {} - its sets '
                                 'are {}'.format(', '.join(map(repr, sorted(set(unknown)))),
                                                 ', '.join(sorted(found)) or 'none'))

    reader = Context()
    files = content_hash({key: name and os.path.normpath(reader.parse_path(name))
                          for key, name in Context.named(document).items()})
    queued, filed = [], read_projection()['sets']
    for reference in references:
        node = found[reference]
        terms = set_terms(node['Instrument']['.Deal'])
        jobs = xva_runs(document, node, terms)
        plans = [content_hash(job) for job in jobs]
        stamp = dict(plan_hash=plans[0], values_hash=files, engine_version=__version__,
                     **spine.replay_seeds(jobs[0]['Calc']['Calculation']), **funding_plan(plans))
        result_id = content_hash(stamp)
        run = XvaJob(jobs, reference, terms, result_id, stamp)
        status = EXECUTOR.submit(
            Job(result_id, run, stamp, spine.CURIOSITY, actor=request.get('actor'),
                book=book_name(document), ran=jobs), HEAVY)
        EXECUTOR.xva_pending[reference] = result_id
        # a run still to land writes its own row; one already run is written here only where its
        # row is missing or names another run. The file is read once for the request, and again
        # only for a row that read did not find, which the worker may have landed since
        if status not in ('queued', 'running') and (
                filed.get(reference) or {}).get('result_id') != result_id:
            standing = read_projection()['sets'].get(reference)
            if standing is None or standing.get('result_id') != result_id:
                write_row(reference, run.landed(EXECUTOR.result(result_id)))
        queued.append({'reference': reference, 'result_id': result_id,
                       'run': RECALC_SAID[status]})
    return {'queued': queued}


def xva_pair(document, deal_path):
    """`(jobs, terms)`: the credit Monte Carlo jobs an XVA increment is the difference of, in
    `[with, without]` pairs, and the set, counterparty and report currency it is answered for.

    A pair for each run of the netting set `deal_path` sits in, composed as its recalc composes
    them (`xva_runs`): once with the candidate as written, and once with its MIRROR beside it, the
    candidate held short by the rule the record holds a short position by (`spine.scaled` at -1).
    The pair is worth nothing on every path, so the second run carries every date and factor of
    the first and none of the trade's value, and no pricer is asked an amount of zero.
    """
    if deal_path is None:
        raise ValueError('an XVA increment is asked of a candidate - state the `deal`, or the '
                         '`quote_id` whose pending trade it prices - or of a trade the book '
                         'holds, by its `deal_path`')
    found = [(path, node) for path, node in netting_sets(document)
             if deal_path.startswith(path + '/')]
    if not found:
        raise ValueError(
            'a trade is priced into the netting set it goes under, and this one goes under none '
            '- a candidate names its client\'s set as the `parent_reference`: the book carries '
            '{}'.format(
                ', '.join(structures.netting_set_references(document)) or 'none'))
    path, node = found[-1]
    # only the deal tree differs: the market is shared, `xva_document` copying before it writes
    without = dict(document, Calc=dict(document['Calc'], Deals=deepcopy(document['Calc']['Deals'])))
    deal_at(without, deal_path.rsplit('/', 1)[0])['Children'].append(
        spine.scaled(deal_at(without, deal_path), -1))
    terms = set_terms(node['Instrument']['.Deal'])
    sides = [xva_runs(job, deal_at(job, path), terms) for job in (document, without)]
    return [job for pair in zip(*sides) for job in pair], {
        'netting_set': node['Instrument']['.Deal'].get('Reference'), 'counterparty': terms[0],
        'currency': structures.reporting_currency(document)}


class IncrementJob:
    """What a candidate does to its netting set's XVA, as ONE unit of queued work: the pairs of runs
    `xva_pair` composes, one after the other, and their difference.

    SAME PATHS OR NO ANSWER. A run draws its normals in one block shaped by the factors it
    simulates and the dates it simulates on, so a date or a factor one run has and the other lacks
    hands every path a different draw and the difference is Monte Carlo noise, not the trade. The
    two runs of each pair are compared on what they compiled to and a pair that differs fails
    naming both.

    THE ANSWER IS WITH LESS WITHOUT, in the run's report currency, under `stats.Increment`
    (`Increment`): CVA, FVA and, under `peaks`, the peak of the expected exposure and of each PFE
    column, `{value, day}`, beside the paths the first pair drew, each side read off its runs as a
    set's row is (`xva_results`) and kept under `with` and `without`.

    AND WHAT IT DOES TO A CREDIT LIMIT, where the set draws on one (`limits_against`): `limits`
    carries each limit's entry (`limit_usage`) with the set's peak the run's own in place of its
    row's - `usage`, `headroom` and `breached` with the trade, `usage_without` and
    `breached_without` the usage without it and whether that is above the limit. A trade that
    would breach is answered like any other: nothing here blocks.
    """

    def __init__(self, contexts, terms, limits):
        self.contexts, self.terms, self.limits = contexts, terms, limits

    def run_job(self):
        runs = [utils.run_whole(context.run_job) for context in self.contexts]
        drawn = [(sorted(calc.time_grid.scenario_dates), sorted(calc.time_grid.mtm_dates),
                  [utils.check_tuple_name(factor) for factor in calc.stoch_factors])
                 for calc, _ in runs]
        for held, mirrored in zip(drawn[0::2], drawn[1::2]):
            if held != mirrored:
                raise ValueError(
                    'the run with the candidate beside its mirror simulates {} dates and values on '
                    '{} over {} and the run with the candidate {} and {} over {}: the two runs '
                    'draw different paths, so their difference is Monte Carlo noise and not the '
                    'trade'.format(len(mirrored[0]), len(mirrored[1]), mirrored[2], len(held[0]),
                                   len(held[1]), held[2]))
        results = [xva_results([out['Results'] for _, out in runs[side::2]]) for side in (0, 1)]
        peaks = [exposure(as_json(result['exposure_profile']))['peaks'] for result in results]
        numbers = [XvaJob.adjustments(result) for result in results]
        stats = runs[0][1]['Stats']
        answer = dict(self.terms, paths={
            'seed': stats['Random_Seed'], 'dates': len(drawn[0][0]), 'factors': drawn[0][2],
            'count': stats['Batch_Size'] * stats['Simulation_Batches']})
        for name in ('cva', 'fva'):
            answer[name] = {'with': numbers[0][name], 'without': numbers[1][name],
                            'increment': numbers[0][name] - numbers[1][name]}
        answer['peaks'] = {column: {'with': peak, 'without': peaks[1][column],
                                    'increment': peak['value'] - peaks[1][column]['value']}
                           for column, peak in peaks[0].items()}
        if self.limits:
            column = pfe_column(peaks[0])
            mine = [(self.terms['netting_set'], column and side[column]['value'],
                     self.terms['currency'], column, False) for side in peaks]
            answer['limits'] = [
                dict(limit_usage(limit, others + [mine[0]]), usage_without=without['usage'],
                     breached_without=without['breached'])
                for limit, others in self.limits
                for without in [limit_usage(limit, others + [mine[1]])]]
        return None, {'Results': {'with': results[0], 'without': results[1]},
                      'Stats': {'Increment': answer}}


def projection_entry(row, **book):
    """One row of the XVA view: what the BOOK says the set is now, over what the last RUN said about
    it, every key present on every row - a never-run set reads `status: 'never run'` with nulls
    beside it - so a blotter renders one table. A row lacking a column every run files stands
    failed, its numbers unread (`FOREIGN_ROW`)."""
    row = row or {}
    if row and not set(XVA_COLUMNS + ('profile', 'missing')) <= set(row):
        row = {'status': 'failed', 'error': FOREIGN_ROW}
    entry = dict({'reference': None, 'deal_path': None, 'counterparty': row.get('counterparty'),
                  'collateralized': row.get('collateralized'), 'moves': None, 'note': None,
                  'held': None, 'lacks': None}, **book)
    entry.update({key: row.get(key) for key in XVA_COLUMNS + ('error', 'missing')},
                 status=row.get('status', 'never run'))
    return entry


def recalc_of(reference):
    """`{result_id, status}` of the recalc of the set `reference` still queued or running, else
    None: a row names the run that PRODUCED it, never one still running, whose id is the book's."""
    pending = EXECUTOR.xva_pending.get(reference)
    outcome = EXECUTOR.result(pending) if pending is not None else None
    return ({'result_id': pending, 'status': outcome['status']}
            if outcome is not None and outcome['status'] in ('queued', 'running') else None)


@app.get('/book/xva', summary='The XVA projection - the last run per netting set, as it stands')
def book_xva_view():
    """The projection joined with the book's own set list (`xva_view`), `XvaView`: a READ, so
    nothing runs, nothing blocks and every number is as old as its row says.

    Each set's row carries what the book says it is now over what its last run said
    (`projection_entry`): a set never run reads `never run`, a row whose set has left the book a
    null `deal_path` and a `note`, `moved` why a row's run is not the book as it stands
    (`moved_since`), `held` and `lacks` what its terms read in the book's market (`terms_read`),
    `recalc` a recalc still queued or running (`recalc_of`) and `overdue` what its client owes past
    its due date, null until the book's diary has compiled, which this read queues and never waits
    on (`overdue`), and `trades`, `waiting` and `rejected` what stands under it on the record for
    every seat alike (`tickets_under`). Beside the rows, `funding` is what the next run funds at
    (`funded`), `limits` each credit limit held against these rows (`limit_usage`) and
    `lacks_refused` why the book's calculation would not walk the sets' gaps.

    A poll with nothing moved is a lookup (`xva_polled`), the overdue money kept under the book's
    own poll key once read and each set's `recalc` and tickets read on every poll."""
    view, owed = xva_polled(), polled(live_book(), 'overdue', overdue)
    standing = positions_standing() if spine.configured() else None
    sets = [dict(entry, recalc=recalc_of(entry['reference']), overdue=None if owed is None else
                 owed.get(entry['reference'], {'amounts': {}, 'days': None}),
                 **tickets_under(entry['reference'], standing))
            for entry in view['sets']]
    return {'as_of': as_of(), 'sets': sets, 'funding': view['funding'],
            'limits': [limit_usage(limit, draws_on(limit, sets)) for limit in view['limits']],
            'lacks_refused': view['lacks_refused']}


def tickets_under(reference, standing):
    """`{trades, waiting, rejected}` under the set `reference` off the record's `standing`
    positions, never the ones a seat is shown: those at a quantity, those with a clip waiting on a
    second seat and those at a quantity their tickets read rejected (`Position.status`); nulls
    where the desk keeps no record (`standing` None)."""
    if standing is None:
        return {'trades': None, 'waiting': None, 'rejected': None}
    held = [row for row in standing if row['agreement'] == reference]
    return {'trades': sum(1 for row in held if row['quantity']),
            'waiting': sum(1 for row in held if row['pending']),
            'rejected': sum(1 for row in held if row['quantity'] and row['status'] == 'rejected')}


def overdue(document, etag):
    """`{netting set: {amounts, days}}` - what each client owes the bank past its due date on the
    book's own day: every row `close_verdict` names unsettled at an age of a day or more whose
    outstanding money the bank receives, summed by currency, `days` the oldest age. Read off the
    diary the book's reads compile without waiting on it (`hub_diary`), so None until that compile
    has landed; empty where no home is configured."""
    if not spine.configured():
        return {}
    diary = hub_diary(document, wait=False, book_etag=etag)
    if diary is None:
        return None
    found = {}
    for row in close_verdict(announced(document, diary['rows']),
                             spine.base_day(document))['unsettled']:
        if row['age'] > 0 and (row['outstanding'] or 0.0) > 0.0:
            owed = found.setdefault(row['netting_set'], {'amounts': {}, 'days': 0})
            owed['amounts'][row['currency']] = owed['amounts'].get(row['currency'], 0.0) + \
                row['outstanding']
            owed['days'] = max(owed['days'], row['age'])
    return found


def xva_view(document, _):
    """`{sets, funding, limits, lacks_refused}` - what `GET /book/xva` reads of `document`, the XVA
    file and the record: the rows joined with the book's sets (`xva_entries`), each with what its
    terms read in the book's market (`terms_read`), a failed row's `missing` factor with what
    supplies it (`suppliers`) and `moved`, what a row run on a book other than the one standing
    says (`moved_since`), the curves a recalc asked now funds at
    (`funded`), the credit limits declared (`credit_limits`), and what refused the walk of the
    sets' gaps, null where it was asked."""
    rows = read_projection()['sets']
    entries, moved = xva_entries(document, rows), moved_since(document, rows)
    reads, refused = terms_read(document, [node['Instrument']['.Deal']
                                           for _, node in netting_sets(document)])
    for entry, read in zip(entries, reads):
        entry.update(read)
    for entry in entries:
        entry['moved'] = moved.get(entry['reference'])
    # a failed row names the factor its run wanted; who supplies it is the desk's vocabulary now
    wanted = sorted({entry['missing'] for entry in entries if entry['missing']})
    supplied = suppliers(document, wanted) if wanted else {}
    for entry in entries:
        entry['missing'] = supplied.get(entry['missing'])
    return {'sets': entries, 'funding': funded(document), 'limits': credit_limits(),
            'lacks_refused': refused}


def xva_polled():
    """`xva_view` of the served book, kept on it under its poll key over the XVA file and the
    desk's vocabulary (`polled`)."""
    return polled(live_book(), 'xva', xva_view, xva_path(), *vocabulary_files())


#: What a row says where its run priced the book on another day than the one it stands on, then
#: where it priced the book of the same day before it moved, then where that cannot be told.
MOVED_DAY = ('run on the book of {}, which now stands on {}: these numbers are not the book\'s as '
             'it stands, and a recalc prices the set on it')
MOVED_SINCE = ('the book has been written since this run - its market, its calculation, the trades '
               'under the set or its collateral, even by a write that left every value as it was, '
               'such as a quote ticked back under a new time - so these numbers may not be the '
               'book\'s as it stands, and a recalc prices the set on it')
MOVED_UNTOLD = ('whether the book has moved since this run is not known, the book as it stands '
                'refusing a credit run: {}')


def moved_since(document, rows):
    """`{reference: sentence}` for each netting set `document` carries whose row among `rows`, the
    projection's, names a plan other than the one a recalc asked now would run (`book_xva`): the
    run's day where its profile's first day is not the book's (`MOVED_DAY`), and else that the book
    has been written since (`MOVED_SINCE`): the job's hash is compared, not its values, and no file
    it names is read. A set with no row has nothing to say. Composed as the recalc
    composes it, over the book's official compile, and nothing runs; where that compile refuses,
    each row with a run says so in its words (`MOVED_UNTOLD`)."""
    if not rows:
        return {}
    try:
        compiled = priced(document, 'CreditMonteCarlo')
    except ValueError as refusal:
        return {node['Instrument']['.Deal'].get('Reference'): MOVED_UNTOLD.format(refusal)
                for _, node in netting_sets(document)
                if node['Instrument']['.Deal'].get('Reference') in rows}
    day = structures.timestamp(compiled['Calc']['Calculation']['Base_Date']).strftime('%Y-%m-%d')
    said = {}
    for _, node in netting_sets(compiled):
        deal = node['Instrument']['.Deal']
        row = rows.get(deal.get('Reference'))
        if row is None or row.get('plan_hash') == content_hash(
                xva_document(compiled, node, set_terms(deal)[0])):
            continue
        ran = ((row.get('profile') or {}).get('index') or [None])[0]
        said[deal.get('Reference')] = MOVED_DAY.format(ran, day) if ran and ran != day \
            else MOVED_SINCE
    return said


def suppliers(document, factors):
    """`{factor: row}` - who supplies each of `factors` (`dependency_answer`), kept on the book
    (`Book.supplies`) under the document's `market_key`, the `settled` stamps of the desk's
    vocabulary (`vocabulary_files`) and `factors`, so a read whose market and vocabulary stand
    still builds no market and reads neither file. Worked out afresh, and not kept, while either
    file is inside a tick of its last write."""
    files = [settled(path) for path in vocabulary_files()]
    key = None if None in files else content_hash(
        {'market': market_key(document), 'files': files, 'factors': factors})
    kept = _s.BOOK.supplies.get(key) if key else None
    if kept is None:
        kept = {row['factor']: row for row in dependency_answer(document, [], factors)['factors']}
        if key:
            _s.BOOK.supplies.put(key, kept)
    return kept


def funded(document):
    """`{cost, benefit}` - the curves a credit run of `document` asked now funds its FVA at, off
    the calculation that run reads (`spine.official_calculation`), None for one it does not
    state. Where the record refuses that calculation both are None beside `refused`, its sentence
    in the list a write's refusal answers."""
    try:
        return funding_curves(spine.official_calculation(document, 'CreditMonteCarlo'))
    except spine.SpineRefused as refusal:
        return dict(funding_curves({}), refused=[str(refusal)])


def funding_curves(calculation):
    """`{cost, benefit}` - the curves a credit run of `calculation` funds its FVA at, None for one
    it does not state."""
    stated = calculation.get('Funding_Valuation_Adjustment') or {}
    return {leg: stated.get('Funding_{}_Interest_Curve'.format(leg.title())) or None
            for leg in ('cost', 'benefit')}


#: What a credit limit's entry says where the exposure against it is in another currency: the
#: limit's own, then the currencies the netting sets' runs reported in.
NOT_COMPARABLE = ('this limit is stated in {} and the exposure against it is reported in {}: an '
                  'amount of one currency is not converted into another here, so the two are not '
                  'comparable and no usage is stated - a seat holding admin states the limit in '
                  'the currency the exposure is reported in')

#: What a credit limit's entry says where the peaks drawing on it are at different percentiles.
NOT_ALIKE = ('the peaks drawing on this limit are reported at percentiles {}: a peak at one '
             'percentile is not added to a peak at another, so no usage is stated - the sets '
             'drawing on it are run at one percentile for their peaks to add')


def credit_limits():
    """`[{entity, name, limit, clients}]` - each credit limit the record declares (`spine.limits`)
    by entity: the entity's name, the limit `{amount, currency}` and `clients`, the entity and
    every entity under it by the parent chain, whose netting sets all draw on it. Empty where none
    is declared and where no record is kept."""
    if not spine.configured():
        return []
    with spine.one_read(folds()):
        limits = spine.limits()
        declared = spine.declared_entities() if limits else {}
    return [{'entity': entity, 'name': (declared.get(entity) or {}).get('name'), 'limit': limit,
             'clients': sorted(clients_under(entity, declared))}
            for entity, limit in sorted(limits.items())]


def limits_against(terms):
    """`[(limit, draws)]` - each credit limit the netting set `terms` names (`xva_pair`) draws on,
    its counterparty's and that of every entity above it, with what every OTHER set draws on it
    as the XVA rows stand (`xva_view`): what a credit charge of that set is held against. Empty
    where none is declared for them."""
    view = xva_polled()
    return [(limit, [draw for draw in draws_on(limit, view['sets'])
                     if draw[0] != terms['netting_set']])
            for limit in view['limits'] if terms['counterparty'] in limit['clients']]


def pfe_column(columns):
    """The `PFE_` column of the highest percentile among `columns`, None where there is none: the
    exposure a credit limit is held against."""
    found = [column for column in columns if column.startswith('PFE_')]
    return max(found, key=lambda column: float(column[4:])) if found else None


def draws_on(limit, entries):
    """`[(reference, peak, currency, column, stale)]` - what each netting set of `entries`, the XVA
    view's rows (`xva_view`), the book carries against one of `limit`'s clients draws on it: the
    peak of its row's `pfe_column` in the currency its run reported in, the peak None where the row
    states none - a set never run, a run that failed - and whether the book has moved since that
    run (`moved_since`)."""
    draws = []
    for entry in entries:
        if entry['deal_path'] is not None and entry['counterparty'] in limit['clients']:
            peaks = entry['peaks'] or {}
            column = pfe_column(peaks)
            draws.append((entry['reference'], None if column is None else peaks[column]['value'],
                          entry['currency'], column, entry['moved'] is not None))
    return draws


def limit_usage(limit, draws):
    """One credit limit's entry, `{entity, name, limit, clients, usage, headroom, sets, unrun,
    stale, breached, not_comparable}`, over `draws`, what each netting set draws on it (`draws_on`).

    `clients` is the entities the usage covers, the limit's own among them (`credit_limits`).
    `usage` is the sum of the peaks, each floored at nothing: exposure nets inside a netting set
    and adds across sets, so a set that owes the desk nothing takes none of another's away. `sets`
    counts the sets summed, `stale` those among them the book has moved under since their run,
    each counted at its last peak, and `unrun` those with no peak or one that is not a number,
    which are not guessed at: `headroom`, the limit less the usage, is stated where no set is
    unrun, a stale one standing in both at its last peak as `stale` says. Where every set is unrun
    nothing is measured and no usage or breach is stated; an
    entity with no set uses nothing. `breached` is usage above the limit. A peak in another
    currency than the limit's is not converted, and peaks at different percentiles are not added:
    the entry states no usage, and `not_comparable` says so naming both."""
    stated = limit['limit']
    counted = [draw[1:] for draw in draws if draw[1] is not None and not math.isnan(draw[1])]
    peaks = [max(peak, 0.0) for peak, *_ in counted]
    entry = dict(limit, sets=len(peaks), unrun=len(draws) - len(peaks),
                 stale=sum(stale for *_, stale in counted), usage=None, headroom=None,
                 breached=None, not_comparable=None)
    other = sorted({currency for _, currency, *_ in counted} - {stated['currency']})
    columns = sorted({column for _, _, column, _ in counted})
    if other:
        return dict(entry, not_comparable=NOT_COMPARABLE.format(
            stated['currency'], ', '.join(other)))
    if columns[1:]:
        return dict(entry, not_comparable=NOT_ALIKE.format(
            ', '.join(column[4:] for column in columns)))
    if draws and not peaks:
        return entry
    usage = math.fsum(peaks)
    return dict(entry, usage=usage, breached=usage > stated['amount'],
                headroom=None if entry['unrun'] else stated['amount'] - usage)


def xva_entries(document, rows=None):
    """The projection's rows joined with `document`'s own set list (`projection_entry`): every set
    the book carries, in its order, then each row whose set has left it. Nothing is loaded. `rows`
    is the projection's `sets` where the caller has read it, the file read here where not."""
    rows = read_projection()['sets'] if rows is None else rows
    entries, seen = [], set()
    for deal_path, node in netting_sets(document):
        deal = node['Instrument']['.Deal']
        reference = deal.get('Reference')
        counterparty, collateralized = set_terms(deal)
        seen.add(reference)
        entries.append(projection_entry(
            rows.get(reference), reference=reference, deal_path=deal_path,
            counterparty=counterparty, collateralized=collateralized,
            moves=collateral_moves(deal)))
    for reference in sorted(set(rows) - seen):
        entries.append(projection_entry(rows[reference], reference=reference, note=(
            'no NettingCollateralSet called {!r} is in the book any more - this row is the last '
            'run of a set that has since left it'.format(reference))))
    return entries


def terms_read(document, sets):
    """`([{held, lacks}], refused)` - what each netting set's terms among `sets` read in
    `document`'s market:
    what they say the bank holds (`stated_holding`), and the price factors they name that the
    market holds no block for, the counterparty's credit curve among them - the engine's walk of
    each set alone, nothing under it, over ONE load of the document holding them all
    (`Config.factor_universe`). Kept on the book (`Book.sets`) under the document's
    `market_stamp` and the terms, so a read whose market has not moved unpickles no market and
    loads nothing, and a file the book names is read only where its market moves. A `Calculation`
    its declarations refuse cannot be walked: each `lacks` is None and `refused` its refusals,
    None where the walk was asked."""
    key = content_hash({'market': market_stamp(document), 'sets': sets})
    kept = _s.BOOK.sets.get(key)
    if kept is None:
        config = load(around(document, *(
            {'Instrument': {'.Deal': terms}} for terms in sets))).current_cfg
        refused = config.calculation_refusals() or None
        kept = _s.BOOK.sets.put(key, ([
            {'held': stated_holding(terms),
             'lacks': None if refused else config.factor_universe(children=[node])['missing']}
            for terms, node in zip(sets, config.deals['Deals']['Children'])], refused))
    return kept


def stated_holding(terms):
    """`{currency, balance}` - what a netting set's own `terms` say the bank holds, as they state
    it: where they collateralise it, its `Opening_Balance`, at its declared convention where it
    states none, in its `Balance_Currency` (`CSA.balance_currency`); None where they do not."""
    if not set_terms(terms)[1]:
        return None
    stated = declared_defaults(instruments.NettingCollateralSet, terms)
    return {'currency': spine.package().projections.CSA.balance_currency(stated),
            'balance': stated['Opening_Balance']}


@app.get('/book/xva/{reference}/profile', summary="One netting set's exposure profile, off its row")
def book_xva_profile(reference: str):
    """`{reference, result_id, as_of, moved, profile}` - the exposure profile the netting set's last
    run filed on its row, `{columns, index, data}`, every day `YYYY-MM-DD`, under the run it came
    from, with what the XVA view's row says of that run (`moved_since`). 404 where the XVA view
    reads no completed run of the set (`projection_entry`)."""
    row = read_projection()['sets'].get(reference)
    if projection_entry(row)['status'] != 'done':
        raise HTTPException(404, 'no exposure profile is filed for {!r}: it has no run that '
                                 'completed - recalc the set'.format(reference))
    return {'reference': reference, 'result_id': row['result_id'], 'as_of': row['as_of'],
            'moved': next(entry['moved'] for entry in xva_polled()['sets']
                          if entry['reference'] == reference), 'profile': row['profile']}

