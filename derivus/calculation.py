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


import contextlib
import copy
import math
import time
import pickle
import logging
import itertools
import traceback
import pandas as pd
import numpy as np
import scipy.special
import scipy.stats
import torch
import torch.multiprocessing as mp
from queue import Empty
from functools import partial, reduce

from collections import Counter, namedtuple, defaultdict
from .riskfactors import construct_factor
from .stochasticprocess import REVEAL_CONTINUOUS, SuppliedValuesModel, construct_process
from .instruments import (Deal, get_fxrate_factor, get_survival_component, get_interest_factor,
                          get_survival_factor)
from .pricing import SensitivitiesEstimator, fixed_payments
from . import utils, instruments, pricing, riskfactors
from . import schema
from .schema import (F, declared_block, declared_defaults, declared_settlements,
                     index_named, settlement_days)
from .utils import (CASHFLOW_INDEX_FixedAmt, CASHFLOW_INDEX_FixedRate, CASHFLOW_INDEX_Nominal,
                    CASHFLOW_INDEX_Pay_Day, CASHFLOW_INDEX_Year_Frac, RESET_INDEX_Reset_Day,
                    RESET_INDEX_Value, TensorCashFlows, TensorResets, walk_schedules)
from .hedge_bundle import (MONEY, Bundle, HedgeRuntimeExecutionResult, construct_hedge_runtime,
                           primary_spot, run_hedge_execution)
from .hedge_solver import StreamingSolve

class Aggregation(object):
    '''Container class that represents the base Instrument for aggregation'''
    settles_children = False

    def __init__(self, name):
        self.reval_dates = None
        self.field = {'Reference': name}
        self.accum_dependencies = True

    def calc_dependencies(self, base_date, static_offsets, stochastic_offsets,
        all_factors, all_tenors, time_grid, calendars):
        pass

    def get_report_dates(self):
        return self.reval_dates

    def set_report_dates(self, reval_dates):
        self.reval_dates = reval_dates

    def post_process(self, accum, shared, time_grid, deal_data, child_dependencies):
        # every netting set hands back the global grid and the root reports its own dates off it; a
        # book that valued nothing sums to the unit, which has no rows to report
        if time_grid.report_index is not None and accum.shape[:1] == time_grid.mtm_time_grid.shape:
            accum = accum[time_grid.report_index]
        # Honour store_results=False (Calc_res is None) exactly as pricing.interpolate does.
        if deal_data.Calc_res is not None:
            shared.save_results(deal_data.Calc_res, {'Value': accum})
        return accum

class DealStructure(object):
    def __init__(self, obj, store_results=False):
        self.obj = utils.DealDataType(
            Instrument=obj, Factor_dep={}, Time_dep=None, Calc_res={} if store_results else None)
        self.dependencies = []
        self.sub_structures = []
        self.store_results = store_results

    @staticmethod
    def calc_time_dependency(base_date, deal, time_grid):
        """The deal's time dependency on `time_grid`, or None where its last date is behind the
        base date - expired under a scenario grid exactly as under a single date."""
        reval_dates = deal.get_reval_dates(clip_expiry=True)
        if reval_dates and max(reval_dates) < base_date:
            logging.warning('skipping expired deal {0}'.format(
                deal.field.get('Reference', 'Unknown Instrument Reference')))
            return None
        return time_grid.calc_deal_grid(
            {base_date} if len(time_grid.scenario_dates) == 1 else reval_dates)

    def add_deal_to_structure(self, base_date, deal, static_offsets, stochastic_offsets,
                              all_factors, all_tenors, time_grid, calendars, shared, unit,
                              valuation_options=None, exclude=True):
        """Compile `deal` into this structure, the history fold first; `shared` is the
        calculation, which counts it. A deal the compile cannot read - one leaving a field its
        declarations require unstated among them, on the sentences `Deal.unstated` names - is
        skipped and counted, and is among what the run could not value (`utils.unpriced`), or kept
        and marked at zero on every date where `exclude` is False, the exception stamped on it
        either way (`unpriced_because`, which the diary reads); a framework fault or a schedule
        refused by name (`utils.is_fatal_pricing_error`) is counted and stamped too, and raised,
        never swallowed. A deal its own history ended (`utils.InstrumentExpired`) has expired:
        stamped, left out under either switch and never counted, as one whose last date is behind
        the base date is left out."""
        try:
            if unstated := deal.unstated():
                raise ValueError('; '.join(unstated))
            deal = deal.with_fixings(all_factors, base_date)
            deal = deal.resolve_history(all_factors, base_date, calendars, valuation_options or {})
            deal_time_dep = self.calc_time_dependency(base_date, deal, time_grid)
            if deal_time_dep is None:
                return
            factor_dep = utils.bind_schedules(deal.calc_dependencies(
                base_date, static_offsets, stochastic_offsets, all_factors, all_tenors, time_grid,
                calendars), unit)
            shared.calc_stats['Deals loaded'] = shared.calc_stats.get('Deals loaded', 0) + 1
        except utils.InstrumentExpired as e:
            logging.warning('skipping expired deal {0}'.format(e))
            deal.unpriced_because = e
            return
        except Exception as e:
            fatal = utils.is_fatal_pricing_error(e)
            logging.error('{0} {1} {2} - {3}'.format(
                deal.field['Object'], deal.field.get('Reference'), e,
                'Skipped' if exclude or fatal else 'kept at zero'))
            shared.calc_stats['Deals Skipped'] = shared.calc_stats.get('Deals Skipped', 0) + 1
            deal.unpriced_because = e
            if fatal:
                raise
            if exclude:
                # counted above on every compile, as a recompiled book recounts it
                utils.unpriced(shared, deal, e)
                return
            deal_time_dep, factor_dep = utils.DealTimeDependencies(
                time_grid.mtm_time_grid, np.arange(time_grid.mtm_time_grid.size)), None
        self.dependencies.append(utils.DealDataType(
            Instrument=deal, Factor_dep=factor_dep, Time_dep=deal_time_dep,
            Calc_res={} if self.store_results else None))

    def structures(self):
        """Every structure beneath this one, depth first."""
        for structure in self.sub_structures:
            yield structure
            yield from structure.structures()

    def finalize_struct(self, base_date, time_grid):
        all_report_dates = [set(instrument.get_report_dates(time_grid, base_date)) for instrument in
                            [x.obj.Instrument for x in self.sub_structures] +
                            [x.Instrument for x in self.dependencies]]
        self.obj.Instrument.set_report_dates(
            reduce(set.union, all_report_dates) if all_report_dates else time_grid.mtm_dates)
        time_grid.set_report_dates(base_date, self.obj.Instrument.get_report_dates())

    def add_structure_to_structure(self, struct, base_date, static_offsets, stochastic_offsets,
                                   all_factors, all_tenors, time_grid, calendars, shared, unit):
        """Compile `struct` into this structure; `shared` is the calculation, which counts it and
        names one its compile refuses among those it could not value (`unpriced`)."""
        struct_time_dep = self.calc_time_dependency(base_date, struct.obj.Instrument, time_grid)
        if struct_time_dep is not None:
            try:
                struct.obj = utils.DealDataType(
                    Instrument=struct.obj.Instrument,
                    Factor_dep=utils.bind_schedules(struct.obj.Instrument.calc_dependencies(
                        base_date, static_offsets, stochastic_offsets,
                        all_factors, all_tenors, time_grid, calendars), unit),
                    Time_dep=struct_time_dep,
                    Calc_res={} if self.store_results or struct.obj.Instrument.accum_dependencies else None)
                self.sub_structures.append(struct)
                shared.calc_stats['Structs loaded'] = shared.calc_stats.setdefault('Structs loaded', 0) + 1
            except Exception as e:
                logging.error('{0} {1} - Skipped'.format(struct.obj.Instrument.field['Object'], e))
                # same rule as `add_deal_to_structure`: a skipped STRUCTURE takes its whole netting
                # set's deals out of the report with it
                if utils.is_fatal_pricing_error(e):
                    raise
                utils.unpriced(shared, struct.obj.Instrument, e, 'Structs Skipped')

    def deals(self):
        """Every deal beneath this structure, sub-structures first - the order `report` lists
        them in."""
        for structure in self.sub_structures:
            for deal in structure.deals():
                yield deal
        for deal in self.dependencies:
            yield deal

    def resolve_structure(self, shared, time_grid):
        """Price every deal and sub-structure and return the accumulated MTM."""

        accum = 0.0 * shared.one
        # a boundary set registered past this mark is a decision taken BENEATH this structure
        # - post_process runs only once the children are priced, so the mark cannot wait
        mark = len(shared.boundary_sets) if getattr(shared, 'boundary_aad', False) else None

        # beneath a deal settling in its children's place their cash is held apart, its post_process
        # reading it once the run's own stands again, and its own deals are priced here
        settles = self.obj.Instrument.settles_children
        with pricing.captured_cash(shared) if settles else contextlib.nullcontext():
            if self.sub_structures:
                for structure in self.sub_structures:
                    logging.root.name = structure.obj.Instrument.field.get('Reference', 'root')
                    if structure.obj.Instrument.accum_dependencies and hasattr(shared, 'reset_cashflows'):
                        shared.reset_cashflows(time_grid)
                    struct = structure.resolve_structure(shared, time_grid)
                    if (struct != struct).any():
                        logging.critical('Netting set contains NANS! Please Investigate! - skipping for now')
                        utils.unpriced(shared, structure.obj.Instrument, 'its value holds NaN',
                                       'Structs Skipped')
                        continue
                    if structure.obj.Instrument.accum_dependencies and hasattr(shared, 'save_cashflows'):
                        shared.save_cashflows(structure.obj.Calc_res, time_grid)
                    if (structure.obj.Instrument.field.get('Reference') or 'root').startswith('FLIP'):
                        logging.warning('Netting set starts with FLIP - inverting MTM')
                        struct = -struct
                    accum = accum + struct

            if self.dependencies and (self.obj.Instrument.accum_dependencies or settles):
                deal_tensors = 0.0

                for deal_data in self.dependencies:
                    logging.root.name = deal_data.Instrument.field.get('Reference', 'root')
                    deal_mark = len(shared.boundary_sets) if mark is not None else None
                    mtm = deal_data.Instrument.calculate(shared, time_grid, deal_data)
                    if deal_mark is not None:
                        utils.BoundarySet.stamp(shared, deal_mark, logging.root.name)
                    deal_tensors = deal_tensors + mtm

                accum = accum + deal_tensors

        if hasattr(self.obj.Instrument, 'post_process'):
            logging.root.name = self.obj.Instrument.field.get('Reference', 'root')
            try:
                accum = self.obj.Instrument.post_process(accum, shared, time_grid, self.obj, self.dependencies)
            except RuntimeError as e:
                logging.error('Runtime error Deal skipped - {}'.format(e))
                raise
            except Exception as e:
                logging.critical('Deal skipped - {}'.format(e))
                # the same rule as `Deal.calculate`: a post_process that prices a leg can meet a
                # named refusal, and swallowing one leaves the structure marking at its accumulation
                if utils.is_fatal_pricing_error(e):
                    raise
                utils.unpriced(shared, self.obj.Instrument, e, 'Structs Skipped')
            finally:
                if mark is not None:
                    utils.BoundarySet.claim(shared, mark)
                    # whatever post_process itself registered (a margin call) has no deal to
                    # name it, so the structure does
                    utils.BoundarySet.stamp(shared, mark, logging.root.name)

        return accum

    def resolve_hedge_structure(self, shared, time_grid):
        """Accumulate the liability MTM across the structure and return `{'mtm': tensor}`.

        Skips `post_process`/`save_results` - and so the per-batch GPU->CPU copy of the mark -
        which is why the hedge sim loop and the inner MC use it for the liability."""
        def merge_features(cumulative, new_features):
            new_mtm = new_features.get('mtm')
            if new_mtm is not None:
                cumulative['mtm'] = new_mtm if cumulative.get('mtm') is None else cumulative['mtm'] + new_mtm

        accum = {}

        if self.sub_structures:
            for structure in self.sub_structures:
                logging.root.name = structure.obj.Instrument.field.get('Reference', 'root')
                features = structure.resolve_hedge_structure(shared, time_grid)
                merge_features(accum, features)


        if self.dependencies and self.obj.Instrument.accum_dependencies:
            deal_features = {}

            for deal_data in self.dependencies:
                logging.root.name = deal_data.Instrument.field.get('Reference', 'root')
                features = deal_data.Instrument.build_features(shared, time_grid, deal_data)
                merge_features(deal_features, features)

            merge_features(accum, deal_features)

        return accum

    def aggregate_leg_descriptors(self):
        """Reduce the per-deal cashflow descriptors over this structure and its
        sub-structures: summed |notional| across all legs and every leg's fixings. A leg with no
        schedule contributes (0.0, ())."""
        total_volume, fixings = 0.0, ()
        for vol, fix in ([dd.Instrument.leg_descriptors(dd) for dd in self.dependencies] +
                         [sub.aggregate_leg_descriptors() for sub in self.sub_structures]):
            total_volume += vol
            fixings += fix
        return total_volume, fixings

    def tensor_marks(self):
        """Stored per-deal price series keyed by deal Reference, recursing sub-structures, each per
        unit of its deal's `Units`: the mark of one contract, which a hedge position scales by its
        `Contract_Size`. Only deals whose `Calc_res` holds a kept 'tensor' (set by
        `pricing.interpolate` under `shared.keep_tensor`) appear."""
        marks = {}
        for sub in self.sub_structures:
            marks.update(sub.tensor_marks())
        for deal_data in self.dependencies:
            tensor = (deal_data.Calc_res or {}).get('tensor')
            if tensor is not None:
                field = deal_data.Instrument.field
                logging.debug('the mark of %s per its %s units', field['Reference'], field['Units'])
                marks[field['Reference']] = tensor / field['Units']
        return marks

    @staticmethod
    def max_settlement_date(deals, calendars):
        """Latest clipped reval/settlement date across a set of (un-built) deal nodes - the
        liability-terminal horizon that caps the sim time grid. Each instrument is reset from its
        `field` first (idempotent), since the structure is not built when the horizon is needed."""
        dates = set()
        for node in deals:
            node['Instrument'].reset(calendars)
            dates |= node['Instrument'].get_reval_dates(clip_expiry=True)
        return max(dates)


class ScenarioTimeGrid(object):
    def __init__(self, cutoff_date, global_time_grid, base_date):
        scen_grid = global_time_grid.scen_time_grid
        offset = scen_grid.searchsorted((cutoff_date - base_date).days) + 1
        self.scen_time_grid = scen_grid[:offset]
        self.time_grid_years = self.scen_time_grid / utils.DayCount.DAYS_IN_YEAR
        self.scenario_grid = global_time_grid.scenario_grid[:offset]
        self.origin = global_time_grid.origin


class Calculation(object):

    #: Whether this calculation VALUES its book: a compile that only reads it drops an unreadable
    #: deal whatever `Exclude_Deals_With_Missing_Market_Data` says.
    valuation = True

    #: `Deterministic_Kernels`, declared once for the calculations that take a seed.
    DETERMINISTIC_KERNELS = F(
        'Deterministic_Kernels', 'Text', default='No', values=['Yes', 'No'],
        description="Pin the GPU backward to torch's deterministic kernels (warn_only) so a "
                    "gradient's last bits repeat between runs on one machine and one build, at "
                    'about 1.03x the wall clock')

    #: `Random_Seed`, declared once for the calculations that simulate scenarios.
    RANDOM_SEED = F('Random_Seed', 'Integer', default=5120,
                    description='Seed of the scenario stream the simulated processes draw from')

    #: `Quasi_Seed`, declared once for the calculations whose pricers draw a quasi-random stream.
    QUASI_SEED = F(
        'Quasi_Seed', 'Integer', default=schema.QUASI_SEED,
        description='Scramble seed of every quasi-random draw: the inner Monte Carlo paths, the '
                    'Sobol-driven processes and the walks keyed off it')

    def __init__(self, config, prec=torch.float32, device=torch.device('cpu')):
        """Construct a new calculation - all calculations set up their own tensors."""

        self.config = config
        self.dtype = prec
        self.time_grid = None
        self.device = device

        self.static_factors = {}
        self.static_var = {}
        self.stoch_factors = {}
        self.stoch_var = {}
        self.all_factors = {}
        self.all_tenors = {}

        self.base_date = None

        self.netting_sets = None

        # what the run reports, from the digests of the files its job named, and the deals its
        # pricers skipped, counted there once each
        self.calc_stats, self.unpriced = {'Files': config.files}, set()
        self.params = {}
        self.gradient_index = None
        self.output = {}

    def execute(self, params):
        pass

    @classmethod
    def runner_keys(cls, block):
        """The keys a run derives off its job's `block` and sets beneath it: none."""
        return {}

    @classmethod
    def parameters(cls, context, overrides=None):
        """The block a run of `context` reads, each step over the last: its `runner_keys`, the
        job's `Calculation` block and `overrides` merged deeply - judged with every field a node
        holding children leaves unstated that its declarations require (`judged`, `Config.unstated`),
        which every run passes before anything compiles; a leaf's, its compile skips and counts. The
        terms the book's deals state that the engine does not take are said once (`refused_terms`)."""
        block = context.deals['Calculation']
        params = dict(cls.runner_keys(block), **block)
        if overrides is not None:
            utils.update_dict(params, overrides)
        cls.refused_terms(context)
        return cls.judged(params, context.unstated(holding=True))

    @staticmethod
    def refused_terms(context):
        """Say in one line what the deals of `context` state that the engine does not take, which
        validation refuses and a run prices as the engine reads it (`schema.refused_terms`): how
        many deals, how many terms per type and field, and the deals by name where three or fewer."""
        refused = schema.refused_terms(deal for deal in context.walk_deals() if isinstance(deal, Deal))
        if refused:
            # a term's field opens its sentence, a row's position dropped
            counts = Counter('{}.{}'.format(deal.field['Object'], term.split(' ', 1)[0].rstrip(
                ':').split('[')[0]) for deal, said in refused for term in said)
            named = ' ({})'.format(', '.join(str(deal.field.get('Reference')) for deal, _ in refused))
            logging.warning('{} deals state terms the engine does not take, run as it reads them: '
                            '{}{}'.format(len(refused), ', '.join('{} {}'.format(*item) for item in
                                                                  sorted(counts.items())),
                                          named if len(refused) <= 3 else ''))

    @classmethod
    def run(cls, context, overrides=None):
        """Runs this calculation on `context`, its block completed and judged by `parameters`:
        `(calculation, output)`."""
        calc = cls(context)
        return calc, calc.execute(cls.parameters(context, overrides))

    @classmethod
    def refusals(cls, params):
        """What this calculation's declarations say against `params` completed as a run completes
        them (`declared_defaults`): a field it must state left unstated, or a value that is not what
        its field declares."""
        return schema.validate_block(schema.declared_fields(cls).values(),
                                     declared_defaults(cls, params))

    @classmethod
    def judged(cls, params, unstated=()):
        """`params`, or a `ValueError` naming every one of its `refusals` and the book's `unstated`
        at once."""
        refused = cls.refusals(params) + list(unstated)
        if refused:
            raise ValueError('{}: {}'.format(cls.__name__, '; '.join(refused)))
        return params

    def factor_leaf(self, factor, current_val, requires_grad, offset=0.0):
        """The AAD leaf for `factor`, connected to a calibration where one exists.

        Every leaf is minted from a numpy array, which severs whatever produced those numbers: it
        does not raise, it reports a zero gradient. A curve - or one named parameter of a calibrated
        model - the library bootstrapped and kept the graph of is offered as
        `leaf + (theta - theta.detach())` instead: worth zero forward, derivative one, so the factor
        greek is the number it always was and dV/dq arrives in the same reverse sweep. A non-zero
        `offset` (Tenor_Offset) declines the attachment - a shifted curve is a different curve.
        The attachment is divided by `Simulation_Batches`, so the quote leaves hold the mean of
        the batches' passes, as the reported factor gradients do.

        Under `Quote_Propagation` the same seam changes the VALUE: the leaf is minted from the last
        artifact ridden to the quotes standing now, `theta* + dtheta/dq (q_now - q0)`, so a tick
        reaches a valuation without a re-solve. The ride is derived per call, never stored, and
        leaves the artifact id in `calc_stats['Calibrations']` - nothing else in the replay tuple
        distinguishes a ride from a refit. A `Tenor_Offset` REFUSES that ride rather than declining
        it: the shifted curve interpolates off coefficients fitted before the ride.
        """
        ridden = self.config.propagated_factor(factor)
        if ridden is not None:
            if offset:
                raise Exception(
                    'Quote_Propagation: {} carries a Tenor_Offset, so the curve the calculation '
                    'consumes is interpolated off coefficients fitted before the ride - riding it '
                    'would price a curve nobody solved for. Run the offset off a re-bootstrap, or '
                    'set Quote_Propagation to No.'.format(utils.check_tuple_name(factor)))
            current_val, artifact_id = ridden
            self.calc_stats.setdefault('Calibrations', {})[
                utils.check_tuple_name(factor)] = artifact_id
        leaf = torch.tensor(current_val, device=self.device, dtype=self.dtype,
                            requires_grad=requires_grad)
        theta = self.config.calibrated_factors.get(factor)
        if theta is None or not requires_grad or offset:
            return leaf
        theta = theta.to(device=self.device, dtype=self.dtype)
        connected = leaf + (theta - theta.detach()) / self.params.get('Simulation_Batches', 1)
        connected.retain_grad()
        return connected

    def leaves(self, moved, factors=None):
        """`[(key, value)]` - each leaf of `factors`, the compiled price factors where None, that
        the price factors `moved` write, keyed as the compile keys it, and the value written on the
        nodes the compiled factor stands on (`laid`)."""
        return [leaf for factor in (self.all_factors if factors is None else factors)
                if utils.check_tuple_name(factor) in moved
                for leaf in self.split(factor, self.laid(factor, moved))]

    def laid(self, factor, moved):
        """Price factor `factor`'s value as the price factors `moved` state it, on the nodes its
        compiled factor stands on: a delta surface solved on the grid the compiled one was solved on
        (`bootstrappers.FXVol.pinned_grid`), a curve read at its tenors, and any other factor stated
        on other nodes refused by name, as a correlation moved is, which mints no leaf. A factor
        nothing compiled is valued as stated."""
        from .bootstrappers import FXVol

        stated = construct_factor(factor, moved, self.config.params['Price Factor Interpolation'],
                                  base_date=self.base_date)
        standing = getattr(self.all_factors.get(factor), 'factor', self.all_factors.get(factor))
        if standing is None:
            return stated.current_value()
        if factor.type in utils.DimensionLessFactors and not np.array_equal(
                stated.current_value(), standing.current_value()):
            raise ValueError(
                'ScenarioValuation: a scenario moves {}, and a correlation mints no leaf a scenario '
                'writes: value that market as a base valuation'.format(
                    utils.check_tuple_name(factor)))
        # the grid the compiled surface stands on, whatever tolerance refined it
        grid = FXVol.pinned_grid(standing.param, stated.expiry, standing.param.get(
            'Grid_Tolerance')) if isinstance(stated, riskfactors.Factor2D) and (
            stated.solves_delta_surface()) else None
        if grid is not None:
            skews = stated.malz_skews(stated.param['Delta_Surface'].array, stated.expiry,
                                      stated.premium_adjusted(stated.param))
            stated.param.update(Delta_Surface=None, Surface=utils.Curve([], stated.malz_surface(
                skews, grid)))
            stated.update()
        nodes, stands = (dict(self.split(factor, found.get_tenor_indices()))
                         for found in (stated, standing))
        if nodes.keys() == stands.keys() and all(np.array_equal(nodes[key], stands[key])
                                                 for key in nodes):
            return stated.current_value()
        if factor.type in utils.OneDimensionalFactors:
            return stated.current_value(standing.tenors)
        raise ValueError(
            'ScenarioValuation: a scenario states {} on {} nodes other than the {} its market '
            'stands on, and only a curve is read at its market\'s nodes'.format(
                utils.check_tuple_name(factor), sum(map(len, nodes.values())),
                sum(map(len, stands.values()))))

    @staticmethod
    def split(factor, value):
        """`[(key, value)]` - the leaves price factor `factor` standing at `value` compiles to: a
        surface stating parameters a leaf a parameter, any other factor its own."""
        return [(utils.Factor(factor.type, factor.name + (k,)), v) for k, v in value.items()] if (
            isinstance(value, dict)) else [(factor, value)]

    def carry_fx_quotes(self, shared, base_date):
        """Onto `shared` the `spot_conventions` of every share and of every `FxRate` but the base
        currency's, the pair of it against the base, and `fx_carry`, what carries each FX quote back
        from its spot date (`utils.calc_time_grid_today_price`): for a rate counting days, the base
        currency's curve, its own and its `spot_lag`, each curve the one an FX forward reads, where
        the job holds both."""
        def curve(currency):
            """`currency`'s curve code as `instruments.get_fx_zero_rate_factor` reads it, None where
            the job holds no rate of that name or not every part of its curve."""
            rate = instruments.get_fxrate_component(currency, self.all_factors)
            name = rate and rate.get_repo_curve_name(currency)
            held = name and all(utils.Factor('InterestRate', name[:x]) in self.all_factors
                                for x in range(1, len(name) + 1))
            return instruments.get_interest_factor(
                name, self.static_factors, self.stoch_factors, self.all_tenors) if held else None

        base = utils.check_rate_name(self.config.params['System Parameters']['Base_Currency'])
        shared.spot_conventions, shared.fx_carry = {}, {}
        for key in [key for key in self.all_factors if key.type in ('EquityPrice', 'FxRate')]:
            domestic = base if key.type == 'FxRate' else None
            if domestic != key.name:
                shared.spot_conventions[key] = instruments.spot_convention(
                    [key] + [utils.Factor('FxRate', domestic)] * bool(domestic), self.all_factors,
                    self.config.holidays)
            lag = shared.spot_lag(key, base_date)
            codes = (curve(domestic), curve(key.name)) if lag and domestic else (None,)
            if all(codes):
                shared.fx_carry[key] = codes + (lag,)

    def make_factor_index(self, tensors):
        tenors = utils.get_tenors(self.all_factors)
        self.gradient_index = {}
        for name, var in tensors:
            factor_name = utils.check_scope_name(name)
            name_size, pad_size = tenors[factor_name].shape
            padding = 3 - pad_size
            indices = np.pad(tenors[factor_name], [[0, 0], [0, padding]], 'constant')
            self.gradient_index[factor_name] = (indices, pad_size)

    def nan_gradient(self, header, rates):
        """A gradient holding NaN on `rates` is something broken: named under `header` and counted
        beside what the run could not value, its reported entries left NaN."""
        if len(rates):
            logging.error('{} - its gradient holds NaN on {}'.format(
                header, ', '.join(dict.fromkeys(rates))))
            self.calc_stats['Gradients Skipped'] = self.calc_stats.get('Gradients Skipped', 0) + 1

    def gradients_as_df(self, grad, header='Gradient', display_val=False):
        if isinstance(grad, dict):
            self.nan_gradient(header, [name for name, v in grad.items() if np.isnan(v).any()])
            factor_values = {utils.check_scope_name(k): getattr(v, 'factor', v)
                             for k, v in self.all_factors.items()} if display_val else {}
            hessian_index = ([], [])
            factor, rate, tenor, values = [], [], [], []
            for name, v in grad.items():
                # first derivative
                non_zero = np.where(v)[0]
                grad_index, index_len = self.gradient_index[name]
                hessian_index[0].append([name] * v.shape[0])
                hessian_index[1].append(grad_index)
                values.append(v[non_zero])
                rate.append([name] * non_zero.size)
                tenor.append(grad_index[non_zero])
                if display_val:
                    if name in factor_values:
                        rate_non_zero = grad_index[non_zero][:, :index_len].astype(np.float64)
                        factor_val = factor_values[name].current_value(rate_non_zero).flatten()
                    else:
                        sub_rate, param = name.rsplit('.', 1)
                        sub_rate_non_zero = grad_index[non_zero].shape[0]
                        factor_val = factor_values[sub_rate].current_value()[param].flatten()[:sub_rate_non_zero]

                    if factor_val.size == non_zero.size:
                        factor.append(factor_val)

            tenors = np.vstack(tenor)
            self.hessian_index = (np.hstack(hessian_index[0]), np.vstack(hessian_index[1]))

            data = {'Rate': np.hstack(rate), 'Tenor': tenors[:, 0], 'Tenor2': tenors[:, 1],
                    'Tenor3': tenors[:, 2], header: np.hstack(values)}
            index = ['Rate', 'Tenor', 'Tenor2', 'Tenor3']

            if display_val:
                data['Value'] = np.hstack(factor)

            df = pd.DataFrame(data).set_index(index).sort_index(level=[0, 1, 2, 3])
        else:
            # second derivative
            multi_index = []
            non_zero = np.where(grad)
            headers = [None, header]
            for extra_index, full_index in zip(headers, non_zero):
                index = np.unique(full_index)
                rate = self.hessian_index[0][index]
                tenor = self.hessian_index[1][index]
                m_index = [rate, tenor[:, 0], tenor[:, 1], tenor[:, 2]]
                if extra_index is not None:
                    m_index = [[extra_index] * rate.size] + m_index
                multi_index.append(pd.MultiIndex.from_arrays(m_index))

            self.nan_gradient(header, self.hessian_index[0][np.isnan(grad).any(axis=1)])
            values = grad[grad.any(axis=1)][:, grad.any(axis=0)]
            df = pd.DataFrame(values, index=multi_index[0], columns=multi_index[1]).sort_index(
                level=[0, 1, 2, 3], axis=0).sort_index(level=[0, 1, 2, 3], axis=1)

        return df

    def set_deal_structures(self, deals, output, unit, deal_level_mtm=False, exclude=None):
        """Compile the deal tree, binding each deal's schedules to `unit`, the calculation's dtype
        and device. The base currency is stamped here, a deal being constructed before the book it
        prices against is known, and so is whether it has children, which its node carries and its
        block does not; `Exclude_Deals_With_Missing_Market_Data` is read once, at the top: `Yes`,
        the default, drops a deal that cannot be read, `No` keeps it marked at zero,
        and a compile that only reads the book drops one whatever the document says. The job's
        `Valuation Configuration` is handed down for the history fold's substitute type. A node
        that never became a `Deal` refuses here, naming every such node at once."""
        system = self.config.params['System Parameters']
        base_currency = utils.check_rate_name(system['Base_Currency'])
        if exclude is None:
            exclude = not self.valuation or system.get(
                'Exclude_Deals_With_Missing_Market_Data', 'Yes') != 'No'
        valuation_options = self.config.params.get('Valuation Configuration', {})
        for node in deals:
            instrument = node['Instrument']
            if node.get('Ignore') == 'True':
                self.calc_stats['Ignored'] = self.calc_stats.setdefault('Ignored', 0) + 1
                continue
            if not isinstance(instrument, Deal):
                raise ValueError('; '.join(self.config.nameless_deals().values()))

            instrument.base_currency = base_currency
            instrument.has_children = bool(node.get('Children'))
            logging.root.name = instrument.field.get('Reference', '<undefined>')
            if node.get('Children'):
                struct = DealStructure(instrument, store_results=deal_level_mtm)
                self.set_deal_structures(node['Children'], struct, unit, deal_level_mtm, exclude)
                output.add_structure_to_structure(
                    struct, self.base_date, self.static_factors, self.stoch_factors, self.all_factors,
                    self.all_tenors, self.time_grid, self.config.holidays, self, unit)
                continue

            output.add_deal_to_structure(
                self.base_date, instrument, self.static_factors, self.stoch_factors, self.all_factors,
                self.all_tenors, self.time_grid, self.config.holidays, self, unit,
                valuation_options, exclude)


def batch_seed(random_seed, batch_index):
    """The seed a batch runs under: a SplitMix64 mix of (seed, global batch), not `seed + batch`.

    Deterministic sharding reseeds ONCE PER BATCH, so a 1024-batch job asks for 1024 seeds and
    consecutive integers are the weakest input to a generator's initialization. CUDA's Philox is
    counter-based and does not care; CPU MT19937 expands its 624-word state from the seed by a
    linear recurrence, where near seeds giving near initial states is not ruled out. One SplitMix64
    round costs three multiplies and closes it for both backends.

    ONE spelling, here, or a sharded run and an unsharded-but-batch-seeded run would derive the same
    batch's seed two ways. Masked to 63 bits: `torch.manual_seed` takes a signed 64-bit value.
    """
    z = (random_seed + (batch_index + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF


class CMC_State(utils.Calculation_State):
    def __init__(self, cholesky, static_buffer, batch_size, one, mcmc_sims, report_currency,
                 seed, quasi_seed, job_id, num_jobs, scale_survival=False, nomodel='Constant',
                 keep_tensor=False):
        """Per-calculation Monte Carlo state: correlated random numbers, scenario buffers and the
        caches a batched exposure run needs on top of `Calculation_State`.

        `t_Bridge_Variance_Rate` holds each factor's annualized log-variance RATE: a continuously
        monitored barrier crossing between two deal-grid dates needs the SIMULATION variance of that
        interval, not an implied vol.
        """
        super(CMC_State, self).__init__(
            static_buffer, one, mcmc_sims, report_currency, nomodel, batch_size, keep_tensor, quasi_seed)
        # decisions taken on simulated state, recorded forward so their derivative can be restored
        # before the reverse sweep. Per BATCH like t_Buffer - backward() runs once per batch
        self.boundary_aad = False
        self.boundary_sets = []
        self.t_Bridge_Variance_Rate = {}
        self.t_cholesky = cholesky
        self.t_random_numbers = None
        self.t_Scenario_Buffer = {}
        self.t_quasi_rng_batch = {}
        # Where each REQUESTED width's stream stands, and separately the engine cached per ENGINE
        # width with its own standing position - a chunked draw's two keys are not the same number.
        # Tracking position is what lets one `quasi_rng` serve both arms - see there.
        self.sobol_position = {}
        self.sobol_engine = {}
        # The GLOBAL index of the batch being run, set by `set_quasi_batch` under deterministic
        # sharding only. None leaves `quasi_rng` indexing by this process's own draw count.
        self.quasi_batch = None
        # seed each job by its offset
        torch.manual_seed(seed + job_id)
        self.job_id = job_id
        self.num_jobs = num_jobs
        self.scale_survival = scale_survival

    def quasi_rng(self, dimension, sample_size):
        """One quasi-random draw of `sample_size` points in `dimension` dimensions.

        SHARDING CHANGES ONLY WHERE THE DRAW IS TAKEN FROM. The stream is a scrambled Sobol sequence
        seeded by `Quasi_Seed` at a fixed offset, so it is reproducible; what is not is POSITION.
        The historical arm indexes by THIS PROCESS's own draw count and reads wherever its engine
        has reached, so a worker holding part of a job reads the points an earlier batch should
        have had. The anchored arm (`set_quasi_batch`, deterministic sharding only) indexes by the
        GLOBAL batch and reads `QUASI_ANCHOR + index * sample_size`.

        The two agree on an unsharded run of one draw per batch per shape - the engine advances by
        `sample_size` a batch, landing exactly on the anchored position - so anchoring is a
        repositioning rather than a second model. The historical arm still reads its engine's
        STANDING position rather than recomputing it: one dimension drawn at two sample sizes shares
        one engine and interleaves, and that interleaving must survive byte for byte.

        ABOVE the engine's `MAXDIM` the draw is taken in `span` dimension chunks at successive
        positions and concatenated, each chunk advancing the stream by `sample_size` exactly as one
        draw of that width does. A wide draw therefore CONSUMES `span * sample_size` of the stream,
        which is the stride both arms step by, or consecutive batches would read the same points.
        One chunk - every dimension at or below the cap - is the single draw unchanged, engine,
        position and bytes.

        The clamp and the icdf happen once, below, for both arms. THE DRAW IS TAKEN IN
        DOUBLE and returned three ways - `(icdf, u, u in double)` - the first two in the job's own
        dtype and bit-identical to a float32 draw, a Sobol point being a dyadic rational both
        conversions round the same way. A float32 uniform holds 24 bits, so `1 - u` at the clamp's
        own margin carries 3% error: the third is for a consumer that reads the TAIL, the
        inverse-Gaussian mixer being the one that does.
        """
        batch_key = (dimension, sample_size)
        call = self.t_quasi_rng_batch.setdefault(batch_key, 0)
        cap = torch.quasirandom.SobolEngine.MAXDIM
        span = -(-dimension // cap)

        if self.quasi_batch is None:
            position = self.sobol_position.get(dimension, self.QUASI_ANCHOR)
        else:
            if call:
                # a genuine second draw of one shape inside one batch, which has no distinct batch
                # position
                raise RuntimeError(
                    'deterministic sharding cannot cover a second draw of one quasi-random stream '
                    'inside a batch: (dimension={}, sample_size={}) was asked for a {} time while '
                    'running global batch {}, and anchoring gives a draw the position of its '
                    'BATCH, so two of them in one batch have no distinct position to take. Two '
                    'factors sharing a shape is the usual source - run such a job unsharded, or '
                    'give the second consumer its own dimension.'.format(
                        dimension, sample_size, call + 1, self.quasi_batch))
            position = self.QUASI_ANCHOR + self.quasi_batch * span * sample_size

        chunks, at = [], position
        for start in range(0, dimension, cap):
            engine = self._sobol_at(min(cap, dimension - start), at)
            chunks.append(engine.draw(sample_size, dtype=torch.float64))
            at += sample_size
            self.sobol_engine[engine.dimension] = (engine, at)
        self.sobol_position[dimension] = at
        sample_sobol = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
        margin = 1.0e-6
        u = sample_sobol.clamp(min=margin, max=1.0 - margin).to(self.one.device)
        self.t_quasi_rng_batch[batch_key] += 1
        return utils.norm_icdf(u.to(self.one.dtype)), u.to(self.one.dtype), u

    def _sobol_at(self, dimension, position):
        """This dimension's engine, standing at `position`.

        Seeks FORWARD and rebuilds to go backwards. The historical arm only ever asks for the
        position it already stands at, so it never seeks; a sharded worker pays the jump to the
        start of its own slice once and then advances the same way.
        """
        engine, standing = self.sobol_engine.get(dimension, (None, self.QUASI_ANCHOR))
        if engine is None or position < standing:
            engine = torch.quasirandom.SobolEngine(
                dimension=dimension, scramble=True, seed=self.quasi_seed)
            engine.fast_forward(position)
        elif position > standing:
            engine.fast_forward(position - standing)
        return engine

    def set_quasi_batch(self, batch_num):
        """Anchor the quasi stream to a GLOBAL batch index (deterministic sharding only).

        Resets the per-`(dimension, sample_size)` counter along with it, because under anchoring
        that counter means "draws so far WITHIN this batch" - which is what makes a repeated draw
        detectable instead of silently aliasing onto the next batch's position.
        """
        self.quasi_batch = batch_num
        self.t_quasi_rng_batch = {}

    @contextlib.contextmanager
    def own_stream(self, seed):
        """Draw on streams of their own seeded by `seed`, the generator's and the quasi stream's,
        the quasi one by its low 32 bits, leaving this state's where they stood."""
        held = self.quasi_seed, self.sobol_position, self.sobol_engine, self.t_quasi_rng_batch
        with torch.random.fork_rng(devices=[self.one.device] if self.one.is_cuda else []):
            torch.manual_seed(seed)
            # a quasi seed is shifted 20 bits clear of a walk's segment (`LogVar2FJKit.blocks`) and
            # the shifted key must fit a generator's 64
            self.quasi_seed, self.sobol_position, self.sobol_engine, self.t_quasi_rng_batch = (
                seed & 0xFFFFFFFF, {}, {}, {})
            try:
                yield
            finally:
                (self.quasi_seed, self.sobol_position, self.sobol_engine,
                 self.t_quasi_rng_batch) = held

    def reset_cashflows(self, time_grid):
        self.t_Cashflows = {k: {t_i: self.one.new_zeros(self.simulation_batch)
                                for t_i in np.where(v >= 0)[0]} for k, v in time_grid.CurrencyMap.items()}

    def save_cashflows(self, output, time_grid):
        dates = np.array(sorted(time_grid.mtm_dates))
        for currency, values in self.t_Cashflows.items():
            rows = [v for _, v in sorted(values.items())]
            # one stacked copy off the device and one block for pandas, not a column at a time
            output.setdefault('cashflows', {}).setdefault(currency, []).append(pd.DataFrame(
                torch.stack(rows).detach().cpu().numpy() if rows else None,
                index=dates[sorted(values.keys())]))

    @staticmethod
    def save_results(output, tensors):
        for k, v in tensors.items():
            output.setdefault(k, []).append(v.detach().cpu().numpy().astype(np.float64))

    def reset(self, num_factors, time_grid: utils.TimeGrid, use_antithetic=False):
        sample_size = self.simulation_batch // 2 if use_antithetic else self.simulation_batch
        correlated_sample = torch.matmul(
            self.t_cholesky, torch.randn(
                num_factors, sample_size * time_grid.scen_time_grid.size,
                dtype=self.one.dtype, device=self.one.device)
        ).reshape(num_factors, time_grid.scen_time_grid.size, -1)

        if use_antithetic:
            self.t_random_numbers = torch.concat([correlated_sample, -correlated_sample], dim=-1)
        else:
            self.t_random_numbers = correlated_sample

        self.reset_cashflows(time_grid)

        # a batch starts clean: no process reads a path, a seed or a start drawn for the last one
        self.t_Scenario_Buffer.clear()
        self.t_Buffer.clear()
        self.boundary_sets.clear()


class CMC_State_Inner(CMC_State):
    """Inner-MC variant of `CMC_State` for nested simulation: each of `simulation_batch` outer-path
    states fans out into `simulation_sub_batch` (B2) independent forward paths.

    `reset()` is inherited unchanged, so outer-mode use is transparent; `reset_inner()` swaps in
    random numbers shaped `(num_factors, T, simulation_batch, simulation_sub_batch)`. Stochastic
    processes dispatch on `Z.ndim` to pick the outer or the inner path."""

    def __init__(self, cholesky, static_buffer, batch_size, one, mcmc_sims, report_currency,
                 seed, quasi_seed, job_id, num_jobs, simulation_sub_batch=0,
                 scale_survival=False, nomodel='Constant', keep_tensor=False):
        super().__init__(cholesky, static_buffer, batch_size, one, mcmc_sims, report_currency,
                         seed, quasi_seed, job_id, num_jobs, scale_survival=scale_survival,
                         nomodel=nomodel, keep_tensor=keep_tensor)
        # 0 (default) = inner mode unused; base `reset()` works, `reset_inner()` raises.
        self.simulation_sub_batch = simulation_sub_batch

    def reset_inner(self, num_factors, time_grid: utils.TimeGrid, use_antithetic=False,
                    use_random=False):
        """Draw the inner-mode correlated Gaussians, shaped
        `(num_factors, T, simulation_batch, simulation_sub_batch)`, and clear the per-batch caches.

        `use_random` (`Inner_Draws='random'`) draws iid Gaussians where the default draws a Sobol
        point an inner path, one dimension to each factor and row, so a path's rows are independent
        coordinates.

        `use_antithetic` (`Inner_Antithetic='Yes'`) draws B2/2 normals per (t, outer path) and
        mirrors them (z, -z), halving the label/argmax variance of the E[C] estimate. Unbiased
        because the folded emissions are symmetric in z; auxiliary streams stay iid.
        """
        if self.simulation_sub_batch <= 1:
            raise ValueError(
                f'reset_inner requires simulation_sub_batch > 1; got {self.simulation_sub_batch}. '
                f'Pass a positive Inner_Sub_Batch in params to enable nested simulation.')
        T = time_grid.scen_time_grid.size
        B = self.simulation_batch
        B2 = self.simulation_sub_batch
        if use_antithetic and B2 % 2:
            raise ValueError(f'Inner_Antithetic requires an even Inner_Sub_Batch; got {B2}.')
        half = B2 // 2 if use_antithetic else B2
        if use_random:
            z = torch.randn(num_factors, T, B, half, dtype=self.one.dtype, device=self.one.device)
        else:
            z = self.quasi_rng(num_factors * T, B * half)[0].reshape(B, half, T, num_factors).permute(3, 2, 0, 1)
        z = torch.einsum('fg,gtbi->ftbi', self.t_cholesky, z)
        self.t_random_numbers = torch.cat([z, -z], dim=-1) if use_antithetic else z
        self.reset_cashflows(time_grid)
        self.t_Buffer.clear()


class CreditMonteCarlo(Calculation):
    documentation = ('Calculations', [
        'A credit Monte Carlo simulates every price factor that has a model along `Batch_Size` x',
        '`Simulation_Batches` paths, values the book on each path at each date of its grid, and reduces the',
        'paths to an exposure profile and, where asked, the xVA. Each reduction\'s estimator, inputs, defaults',
        'and known limitations are specified on the [xVA](../theory/valuation_adjustments.md) page; the grids and the random',
        'numbers on [Calc Lifecycle](../developer/calc_lifecycle.md#grids).',
        '',
        'A profile is a curve $V(t)$ with values at a discrete set of future dates $0=t_0<t_1<...<t_m$. A',
        'deal is valued on its own dates and interpolated linearly onto the run\'s MTM grid, and is zero past',
        'its last date. The profile dates are the union of:',
        '',
        '- the dates of the **Time Grid** up to the book\'s last date,',
        '- each deal\'s own revaluation dates (payment, reset and exercise dates).',
        '',
        'Deal specific dates improve the accuracy of the profile by showing the effect of cashflows,',
        'exercises etc.',
        '',
        '### Aggregation',
        '',
        'If $U$ and $V$ are profiles, then $U+V$ is defined on the union of their dates. If $E$ is the',
        'credit exposure profile in the reporting currency (**Currency**), then:',
        '',
        '$$E = \\sum_{d} V_d$$',
        '',
        'where $V_d$ is the profile of the $d^{th}$ top-level deal or netting set, summed path by path.',
        'Everything in one run is netted together, so one run is one counterparty.',
        '',
        '#### Peak Exposure',
        '',
        'The simulated value $E(t)$ at each **Percentile** $q$ (in percent, comma-separated, default `95`),',
        'reported per date as `PFE_q`. It is a percentile of the signed value.',
        '',
        '#### Expected Exposure',
        '',
        'This is the profile defined by taking the average of the positive simulated exposures i.e. for each',
        'profile date $t$,',
        '',
        '$$\\bar E(t)=\\frac{1}{N}\\sum_{k=1}^N \\max(E_k(t),0),$$',
        '',
        'reported as `EE` beside the expected negative exposure `ENE`.',
        '',
        '#### Exposure Deflation',
        '',
        'Exposure at time $t$ is simulated in units of the time $t$ reporting currency. The CVA and the',
        'FVA convert it to the base currency at time $t$, the numeraire, deflate it on the base',
        'currency\'s own curve (the one its `FxRate` names) and convert it back at today\'s rate, i.e.',
        '',
        '$$V^*(t)=\\frac{V(t)X(t)}{\\beta(t)X(0)},\\qquad \\beta(t)=\\exp\\Big(\\int_0^t r(s)ds\\Big),$$',
        '',
        '$X(t)$ one unit of the reporting currency in the base currency and $r$ the short rate of the',
        'base currency\'s own curve, which is no setting of the run. With **Deflate Stochastically**',
        '`Yes` the run approximates it on the report rows by',
        '',
        '$$\\frac{1}{\\beta(t_i)}\\approx\\prod_{j=1}^{i}D(t_j,t_j+\\Delta_j),\\qquad \\Delta_j=t_j-t_{j-1},$$',
        '',
        'each discount factor read off the curve as simulated at $t_j$; with `No` it uses $D(0,t_i)$ from',
        'today\'s curve.',
        '',
        '### Credit Valuation Adjustment',
        '',
        'This represents the adjustment to the market value of the portfolio accounting for the risk of',
        'default. Only unilateral CVA (i.e accounting for the counterparty risk of default but ignoring the',
        'potential default of the investor) is calculated. It is given by:',
        '',
        '$$C=\\Bbb E(L(\\tau)),$$',
        '',
        'where the expectation is taken with respect to the risk-neutral measure, and',
        '',
        '$$L(t)=(1-R)\\max(E^*(t),0),$$',
        '',
        'with:',
        '',
        '- $R$ the counterparty recovery rate',
        '- $\\tau$ the counterparty time to default',
        '- $E^*(t)$ the exposure at time $t$ deflated by the money market account, zero past the end $T$ of',
        '  the portfolio\'s exposure.',
        '',
        'Now,',
        '',
        '$$\\Bbb E(L(\\tau))=\\Bbb E\\Big(\\int_0^T L(t)(-dH(t))\\Big),\\qquad H(t)=\\exp\\Big(-\\int_0^t h(u)du\\Big)$$',
        '',
        'where $h(t)$ is the hazard rate, and on the report rows $0=t_0<...<t_m=T$',
        '',
        '$$C\\approx\\sum_{i=1}^m \\Bbb E\\Big[\\Big(\\frac{L(t_{i-1})+L(t_i)}{2}\\Big)(H_{i-1}-H_i)\\Big].$$',
        '',
        'If **Stochastic Hazard Rates** is `No`, $H_i=S(0,t_i)$, the risk neutral survival probability to',
        '$t_i$, the same on every path. If it is `Yes`,',
        '',
        '$$H_i=\\prod_{j=1}^{i}S(t_j,t_j+\\Delta_j),$$',
        '',
        'each factor the survival probability as simulated at $t_j$. Note that the factor models used should',
        'be risk-neutral to give risk neutral simulations of $E^*(t)$.',
        '',
        '### Funding Valuation Adjustment',
        '',
        'Not posting (or receiving) collateral can imply a funding cost (or benefit) when there is a spread',
        'between a party\'s internal cost of funding and the rate that would be received should the',
        'counterparty place collateral. The discounted expectation of this cost (or benefit) summed across',
        'all time horizons and scenarios constitutes a funding value adjustment and can be expressed as:',
        '',
        '$$FCA=\\int_{0}^{T} \\Bbb{E}\\Big(\\max(V(t),0)[f_{fc,C}(t)-f_{rf,C}(t)]SP_C(t)\\Big)dt$$',
        '',
        '$$FBA=\\int_{0}^{T} \\Bbb{E}\\Big(\\min(V(t),0)[f_{fb,C}(t)-f_{rf,C}(t)]SP_C(t)\\Big)dt$$',
        '',
        'where',
        '',
        '- $T$ is the exposure horizon',
        '- $V(t)$ is the deflated funding profile at time $t$',
        '- $f_{fc,C}(t)$ and $f_{fb,C}(t)$ are the forward rates of **Funding Cost Interest Curve** and',
        '  **Funding Benefit Interest Curve**',
        '- $f_{rf,C}(t)$ is the forward rate of **Risk Free Curve**, the curve the funding is a spread',
        '  over in the currency the book is funded in, the base currency\'s own where blank; it has no',
        '  part in the deflation, and a blank funding curve reads it',
        '- $SP_C(t)=S(0,t)$ is the survival probability of the counterparty each netting set names under',
        '  **Credit Support Amounts**.',
        '',
        'FVA against the counterparty is then calculated as $FVA = FCA + FBA$, positive for a net cost. The',
        'run integrates on the report rows by the trapezoid rule on the exposure, each interval\'s spread',
        'accrued from the interval\'s start.',
        '',
        'Over several netting sets the survival weights apply set by set before the sum:',
        '',
        '$$FCA_{bank}=\\int_{0}^{T} \\Bbb{E}\\Bigg(\\max\\Big(\\sum_i V_i(t)SP_{C_i}(t),0\\Big)[f_{fc,C}(t)-f_{rf,C}(t)]\\Bigg)dt$$',
        '',
        '$$FBA_{bank}=\\int_{0}^{T} \\Bbb{E}\\Bigg(\\min\\Big(\\sum_i V_i(t)SP_{C_i}(t),0\\Big)[f_{fb,C}(t)-f_{rf,C}(t)]\\Bigg)dt$$',
        '',
        '$i$ the netting set: while FVA is on, every set\'s reported value, the exposure profile included,',
        'carries its survival weight.',
        '',
        'The collateral valuation adjustment (**Collateral Valuation Adjustment**) and the initial margin',
        '(**Initial Margin**) are experimental and are not specified.',
        '',
        'Calculation parameters are extended from the Base Valuation with these fields:',
        '',
        ' - **Batch Size** - the number of simulations per batch (default 1024). Smaller batch sizes are more',
        '   likely to fit in memory; larger ones run quicker. Usually a power of 2.',
        ' - **Simulation Batches** - the number of batches to run (default 1). The total number of',
        '   simulations is **Simulation Batches** * **Batch Size**.',
        ' - **Antithetic** - each batch draws **Batch Size**/2 normals and uses them and their negatives,',
        '   so the number of simulations is unchanged: path $j$ and path $j$ + **Batch Size**/2 are a pair',
        '   (an even **Batch Size** is needed)',
        ' - **MCMC Simulations** - inner paths of a Monte Carlo pricer (default 2048, where the Base',
        '   Valuation declares 16,384)',
        ' - **Calc Scenarios** - return the simulated price factors: every path, or under **At_Percentile**',
        '   each factor and the netting set\'s mtm along the path nearest each **Percentile** of the profile',
        '   at every report date, for backtesting',
        ' - **Dynamic Scenario Dates** - generate scenarios not just on the **Time Grid**, but also on all',
        '   potential cashflow settlement dates (default `Yes`). Needed to accurately calculate liquidity and',
        '   settlement dynamics on collateralized portfolios; **At_Percentile** turns it on, every report',
        '   date being a scenario date',
        ' - **Generate Cashflows** - returns the simulated cashflows during the simulation period (default',
        '   `Yes`)',
        ' - **Credit Valuation Adjustment**, **Funding Valuation Adjustment** - one block per adjustment,',
        '   the FVA\'s naming its funding curves and the **Risk Free Curve** they are spreads over, which',
        '   it requires beside a funding curve; their fields and defaults are tabulated on the',
        '   [xVA](../theory/valuation_adjustments.md#inputs-and-defaults) page'
    ])

    fields = [
        F('Base_Date', 'Date', shown='',
          description='The day the run values the book at, every date in it measured from this '
                      'one'),
        F('Currency', 'Text',
          description='The currency every value the run reports is converted into'),
        F('Time_Grid', 'Text', default='0d 2d 1w(1w) 3m(1m) 2y(3m)',
          description='The dates the run simulates and reports on, written as offsets from the '
                      'base date, each bracketed step repeating until the next offset'),
        F('Percentile', 'Text', default='95',
          description='The percentiles of the exposure profile the potential future exposure is '
                      'reported at, comma-separated, 95 for the 95th'),
        F('MCMC_Simulations', 'Integer', default=2048,
          description='The inner paths a Monte Carlo pricer spends per outer scenario row'),
        F('Simulation_Batches', 'Integer', default=1,
          description='The batches of `Batch_Size` scenarios the run simulates, its total paths '
                      'being their product'),
        F('Batch_Size', 'Integer', default=1024,
          description='The scenarios simulated in one batch, even under `Antithetic`; smaller fits '
                      'in memory, larger runs quicker'),
        Calculation.RANDOM_SEED,
        Calculation.QUASI_SEED,
        Calculation.DETERMINISTIC_KERNELS,
        F('Tenor_Offset', 'Float', default=0.0,
          description='Years to shift every factor tenor by before the run'),
        F('Antithetic', 'Text', default='No', values=['Yes', 'No'],
          description="Yes pairs each batch's draws with their negatives, half as many normals "
                      'drawn and the number of paths unchanged'),
        F('Calc_Scenarios', 'Text', default='No', values=['At_Percentile', 'All', 'No'],
          description='Report the simulated factors on every path, or each factor and the netting '
                      "set's mtm along the path nearest each Percentile of the profile at every "
                      'report date'),
        F('Dynamic_Scenario_Dates', 'Text', default='Yes', values=['Yes', 'No'],
          description='Simulate on every reset and settlement date beside the Time_Grid; Yes under '
                      'Calc_Scenarios At_Percentile'),
        F('Generate_Cashflows', 'Text', default='Yes', values=['Yes', 'No'],
          description='Yes reports the cashflows the deals pay along the simulated paths'),
        F('Keep_Tensor', 'Text', default='No', values=['Yes', 'No'],
          description='Keep the simulated mtm tensor on the device after the run'),
        F('NoModel', 'Text', default='Constant', values=['Constant', 'RiskNeutral'],
          description='How a factor with no model is read: Constant holds it at its value today, '
                      'RiskNeutral reads a static curve at each row as its forward from that row; '
                      'a spot or a price index with no model is constant under either'),
        F('Gradient_Variables', 'Text', default='All', values=['All', 'Factors', 'Implied'],
          description='Which leaves the sensitivity engine differentiates'),
        F('Gradient_Total', 'Text', default='No', values=['Yes', 'No'],
          description='The adjustments asking for a gradient are differentiated as one sum, '
                      'reported as grad_xva'),
        F('Boundary_AAD_Bandwidth', 'Float', default=0.01,
          description='Kernel bandwidth of the boundary correction assembled into backward()'),
        F('Boundary_AAD_Margin_Calls', 'Text', default='No', values=['Yes', 'No'],
          description='Register the margin-call transfer decisions of a collateralised netting '
                      'set for the boundary correction; `No` is the unregistered estimator'),
        F('Recompute_Inner_MC', 'Text', default='No', values=['Yes', 'No'],
          description='Re-simulate a Monte Carlo pricer\'s inner paths in backward() rather than '
                      'taping them; trades a second forward pass for the graph of every pricing'),
        F('Checkpoint_Outer_Walk', 'Text', default='Yes', values=['Yes', 'No'],
          description='Checkpoint the SCENARIO generator\'s own internal walk, recomputing each '
                      'segment\'s intermediates and redrawing its shocks in backward() instead of '
                      'taping them'),
        F('Credit_Valuation_Adjustment', 'Container', default={},
          parts=[
              F('Calculate', 'Text', default='No', values=['Yes', 'No'],
                description='Yes computes the credit valuation adjustment'),
              F('Counterparty', 'Text', default='',
                description="The counterparty's survival curve, named as its price factor, whose "
                            'default probabilities and recovery rate the adjustment reads'),
              F('Bank', 'Text', default='',
                description="The bank's own credit curve, accepted and not read: the adjustment "
                            "is unilateral, with no weighting by the bank's survival and no "
                            'benefit from its own default'),
              F('Deflate_Stochastically', 'Text', default='No', values=['Yes', 'No'],
                description="Yes deflates each path's exposure along its own simulated discount "
                            "curve, which then needs a model; No deflates on today's curve"),
              F('Stochastic_Hazard_Rates', 'Text', default='No', values=['Yes', 'No'],
                description="Yes reads the counterparty's survival along each path's simulated "
                            "hazard rates, which then need a model; No reads today's curve"),
              F('Gradient', 'Text', default='No', values=['Yes', 'No'],
                description="Yes reports the adjustment's first derivatives to every market input "
                            'the run differentiates'),
              F('Hessian', 'Text', default='No', values=['Yes', 'No'],
                description='Second derivatives of the CVA as well as the first, read only beside '
                            'Gradient: Yes and without Gradient_Total'),
              F('CDS_Tenors', 'Container', default=[],
                description='Tenors in years to add to the survival curve so CDS rates can be '
                            'interpolated off it')],
          description='The unilateral credit valuation adjustment: whether it runs, the '
                      'counterparty, how it deflates and reads default, and its sensitivities'),
        F('Funding_Valuation_Adjustment', 'Container', default={},
          parts=[
              F('Calculate', 'Text', default='No', values=['Yes', 'No'],
                description='Yes computes the funding valuation adjustment, weighting each netting '
                            "set's exposure by its own counterparty's survival"),
              F('Counterparty', 'Text', default='',
                description="A survival curve the block adds to the run's market; each netting "
                            "set's own counterparty is what weights its exposure"),
              F('Bank', 'Text', default='',
                description="The bank's own credit curve, accepted and not read: the adjustment "
                            "is unilateral, the funding cost and benefit weighted by no survival "
                            "of the bank's"),
              F('Risk_Free_Curve', 'Text', default='',
                description='The curve the funding cost and benefit are spreads over, blank the '
                            'base currency\'s own; it has no part in the deflation'),
              F('Funding_Cost_Interest_Curve', 'Text', default='',
                description='The curve a positive exposure is funded at, its spread over '
                            '`Risk_Free_Curve` the cost; blank funds at no spread'),
              F('Funding_Benefit_Interest_Curve', 'Text', default='',
                description='The curve a negative exposure earns at, its spread over '
                            '`Risk_Free_Curve` the benefit; blank earns no spread'),
              F('Deflate_Stochastically', 'Text', default='No', values=['Yes', 'No'],
                description="Yes deflates each path's exposure along its own simulated discount "
                            "curve, which then needs a model; No deflates on today's curve"),
              F('Stochastic_Funding', 'Text', default='No', values=['No'],
                description='Whether the funding spreads are read along each path, which the '
                            'engine takes as No alone: they follow `Deflate_Stochastically`, along '
                            "each path under Yes and off today's curves under No"),
              F('Gradient', 'Text', default='No', values=['Yes', 'No'],
                description="Yes reports the adjustment's first derivatives to every market input "
                            'the run differentiates')],
          description='The funding valuation adjustment: whether it runs, its cost and benefit '
                      'curves over the risk-free curve, how it deflates, and its sensitivities'),
        F('Collateral_Valuation_Adjustment', 'Container', default={},
          parts=[
              F('Calculate', 'Text', default='No', values=['Yes', 'No'],
                description='Yes computes the collateral valuation adjustment, an experimental '
                            'number'),
              F('Gradient', 'Text', default='No', values=['Yes', 'No'],
                description="Yes reports the adjustment's first derivatives to every market input "
                            'the run differentiates')],
          description='The collateral valuation adjustment, experimental and not specified: '
                      'whether it runs, and its sensitivities'),
        F('Initial_Margin', 'Container', default={},
          description='The LCH-style initial margin add-on',
          parts=[
              F('Calculate', 'Text', default='No', values=['Yes', 'No'],
                description='Yes computes the initial margin add-on, an experimental number'),
              F('Liquidity_Weights', 'Text', default='',
                description='Path to the liquidity-weight csv, indexed by tenor bucket'),
              F('IRS_Weights', 'Text', default='',
                description='Path to the delta-weight csv, indexed by tenor bucket'),
              F('Local_Currency', 'Text', default='',
                description='The currency whose curves are charged the local weights'),
              F('IM_Currency', 'Text', default='',
                description='Currency the margin is reported in'),
              F('Delta_Factor', 'Float', default=1.0,
                description='Multiplier on the delta charge before the liquidity add-on')])
    ]

    #: The key a run reads its grid off: `Time_grid`, which `runner_keys` copies from `Time_Grid`
    #: where the block states none of its own.
    grid_key = 'Time_grid'

    def __init__(self, config, **kwargs):
        super(CreditMonteCarlo, self).__init__(config, **kwargs)
        self.reset_dates = None
        self.settlement_currencies = None
        self.implied_factors = {}
        self.implied_var = {}

        self.all_var = None

    @classmethod
    def runner_keys(cls, block):
        """`Time_grid`, the block's `Time_Grid` or its declared default as text, and `Run_Date`,
        its `Base_Date` as `YYYY-MM-DD`."""
        return {'Time_grid': str(declared_defaults(cls, block)['Time_Grid']),
                'Run_Date': block['Base_Date'].strftime('%Y-%m-%d')}

    @classmethod
    def run(cls, context, overrides=None, runparallel=False, prec=torch.float32, device=None,
            job_id=0, num_jobs=1, res_queue=None, deterministic_batches=False):
        """Runs a credit Monte Carlo on `context`: `(calculation, output)`, the exposure profile
        under `output['Results']['exposure_profile']`, or shard `job_id` of `num_jobs`, its answer
        put on `res_queue`.

        `runparallel` runs `worker_count(runparallel)` such shards in processes of their own, each
        a contiguous range of the batches seeding every batch from its global index
        (`deterministic_batches`), so the answer does not depend on the worker count, and returns
        a dict of lists, one entry per worker in worker order under each of `Results`, `Stats`,
        `Params`, `Reference` and `Job`: pool the `mtm` and re-summarize, a `PFE_<p>` percentile
        not pooling by averaging. `device` overrides `utils.calculation_device`'s choice, a
        property of the box and not of the trade, as `prec` is.
        """
        if runparallel:
            count, queue = worker_count(runparallel), mp.Queue()
            # the queue hands them back in completion order, which is a race; the merge is keyed
            # by worker so a pooled reduction reads its operands in the same order every run
            answers = gathered([mp.Process(
                target=partial(shielded, cls.run, job, queue), args=(context, overrides), kwargs={
                    'prec': prec, 'device': device, 'job_id': job, 'num_jobs': count,
                    'res_queue': queue, 'deterministic_batches': True})
                for job in range(count)], queue)
            queue.close()
            merged = {}
            for answer in answers:
                for key, value in answer.items():
                    merged.setdefault(key, []).append(value)
            return merged

        device = utils.calculation_device(device, job_id)
        params = cls.parameters(context, overrides)
        if params.get('Credit_Valuation_Adjustment', {}).get('Calculate', 'No') == 'Yes':
            cva_sect = params['Credit_Valuation_Adjustment']
            if cva_sect.get('CDS_Tenors'):
                # the CDS dates join the survival curve's knots, its last hazard carried on past
                # them, so the CDS rates read a curve that runs to their dates - on the run's own
                # copy of the factor, the context it runs on being written to by nothing
                name = 'SurvivalProb.{}'.format(cva_sect['Counterparty'])
                survivalprob = context.params['Price Factors'][name]
                daycount = lambda time_in_days: utils.DayCount.accrual(
                    params['Base_Date'], time_in_days, utils.DayCount.ACT365)
                to_add = [daycount((x - params['Base_Date']).days) for x in utils.cds_dates(
                    params['Base_Date'], max(cva_sect.get('CDS_Tenors')) * 12)]
                new_terms = np.union1d(to_add, survivalprob['Curve'].array[:, 0])
                curve = utils.Curve(survivalprob['Curve'].meta, np.array(list(zip(
                    new_terms, riskfactors.SurvivalProb(survivalprob).current_value(new_terms)))))
                context = copy.copy(context)
                context.params = dict(context.params, **{'Price Factors': dict(
                    context.params['Price Factors'], **{name: dict(survivalprob, Curve=curve)})})

        calc = cls(context, device=device, prec=prec)
        out = calc.execute(params, job_id, num_jobs, deterministic_batches)
        calc.report_device_memory(out['Stats'])
        out['Results']['exposure_profile'] = summarize_data(
            out['Results']['mtm'], params.get('Percentile', '95').replace(' ', ''))

        # what this worker RAN, not what the document asked for: execute() rebinds params through
        # declared_defaults before `//= num_jobs`, so the division never reached this dict; the
        # identity where num_jobs is 1, which is every unsharded run
        params['Simulation_Batches'] = out['Stats']['Simulation_Batches']

        if res_queue is not None:
            res_queue.put({'Results': out['Results'], 'Stats': out['Stats'], 'Params': params,
                           'Reference': context.deals['Attributes']['Reference'], 'Job': job_id})

        return calc, out

    @classmethod
    def refusals(cls, params):
        """`Calculation.refusals`; a grid with no item on the base date, the row the run starts
        from; and an FVA block under `Calculate: Yes` stating a funding curve and no
        `Risk_Free_Curve`, a spread over nothing."""
        funding = params.get('Funding_Valuation_Adjustment') or {}
        stated = [key for key in ('Funding_Cost_Interest_Curve', 'Funding_Benefit_Interest_Curve')
                  if funding.get(key)]
        refused = super().refusals(params)
        block = declared_defaults(cls, params)
        grid = str(block.get(cls.grid_key, block['Time_Grid']))
        try:
            # the parsed items, so `0D` and a `.Grid` read as `0d` does: an item dates the base
            # date where its period is zero in every unit
            later = all(any(item[0].kwds.values()) for item in utils.grid_items(grid))
        except ValueError:
            # a blank grid is its declaration's to name, and text that does not parse its run's
            later = False
        if later:
            # named as the document spells it, `Time_Grid` where the key read is its copy
            key = 'Time_Grid' if grid == str(params.get('Time_Grid')) else cls.grid_key
            refused.append("{} '{}' does not carry the base date, the row the run starts from, so "
                           'write 0d first'.format(key, grid))
        if funding.get('Calculate') == 'Yes' and stated and not funding.get('Risk_Free_Curve'):
            refused.append('Funding_Valuation_Adjustment states {}, so Risk_Free_Curve is '
                           'required'.format(' and '.join(stated)))
        return refused

    def update_factors(self, params, base_date, job_id, num_jobs):
        """Build the run's grids and factor state; its first worker says, once for the run, which
        collateralised sets the FVA funds at their closeout."""
        if job_id == 0 and params['Funding_Valuation_Adjustment']['Calculate'] == 'Yes':
            # the FVA integrates each set's exposure as the set reports it
            closing = ['{} (Liquidation_Period {}, Settlement_Period {})'.format(
                deal.field.get('Reference'), deal.field['Liquidation_Period'],
                deal.field['Settlement_Period']) for deal in self.config.walk_deals(holding=True)
                if isinstance(deal, instruments.NettingCollateralSet)
                and deal.margined(deal.field)]
            if closing:
                logging.warning(
                    'The FVA funds each netting set as the set reports it, so for the '
                    'collateralised sets {} it funds their closeout exposure, not what their '
                    'collateral leaves on each date: the funding FVA is read from a run stating '
                    'their Liquidation_Period and Settlement_Period at 0'.format(
                        ', '.join(closing)))
        dependent_factors, stochastic_factors, implied_factors, reset_dates, settlement_currencies = \
            self.config.calculate_dependencies(params, base_date, self.input_time_grid)

        # a percentile's path is picked off the profile at every report date, so its state is wanted
        # on every one of them: the scenario grid is the mtm grid
        percentile = params['Calc_Scenarios'] == 'At_Percentile'
        if percentile and params['Dynamic_Scenario_Dates'] != 'Yes':
            logging.info('Calc_Scenarios At_Percentile simulates every report date: Dynamic_Scenario_Dates is Yes')
        self.update_time_grid(base_date, reset_dates, settlement_currencies,
                              dynamic_scenario_dates=percentile or params['Dynamic_Scenario_Dates'] == 'Yes')

        shared_mem = self._build_factor_state(
            dependent_factors, stochastic_factors, implied_factors, params, base_date, job_id, num_jobs)
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        return shared_mem

    def device_memory(self):
        """What this run held on its device at its peak, reserved, beside what the device has - or
        None on the host, which has nothing to page."""
        if self.device.type != 'cuda':
            return None
        _, total = torch.cuda.mem_get_info(self.device)
        return {'Peak_GB': torch.cuda.max_memory_reserved(self.device) / 2 ** 30,
                'Device_GB': total / 2 ** 30}

    def report_device_memory(self, stats):
        """`Device_Memory` into `stats`, with a warning where the peak passed the device: the driver
        pages such a batch over the bus rather than refuse it, at many times the wall."""
        memory = self.device_memory()
        if memory is None:
            return
        stats['Device_Memory'] = memory
        if memory['Peak_GB'] > memory['Device_GB']:
            logging.warning(
                'Batch_Size {} held {:.2f} GB at its peak on a {:.2f} GB device, so the driver paged '
                'it over the bus: a smaller Batch_Size with more Simulation_Batches runs the same '
                'paths in a fraction of the time'.format(
                    stats.get('Batch_Size'), memory['Peak_GB'], memory['Device_GB']))

    def _build_factor_state(self, dependent_factors, stochastic_factors, implied_factors,
                            params, base_date, job_id, num_jobs):
        """Construct the factor objects, tensors and shared memory, and precalculate the stochastic
        processes. Called by `update_factors` once the time grid and dependency sets are known;
        subclasses that build their own dependency sets can call it directly.

        IMPLIED-LEAF INVARIANT: a factor can be BOTH a static dependent factor and a spot process's
        implied factor. Minting a second leaf under the scope name the implied leaf already owns
        would split the gradient - the pricer and the scenario path would read different tensors -
        so the single implied leaf is reused and `backward()` sums both consumers into it.

        `_factor_precalc_args` caches each factor's `(ScenarioTimeGrid, implied_tensor)` so a
        consumer needing a per-path initial state can precalculate again.
        """
        self.stoch_factors.clear()

        for price_model, price_factor in stochastic_factors.items():
            factor_obj = construct_factor(
                price_factor, self.config.params['Price Factors'],
                self.config.params['Price Factor Interpolation'],
                base_date=base_date)
            implied_factor = implied_factors.get(price_model)
            implied_obj = None
            if implied_factor:
                implied_obj = self.implied_factors[implied_factor] = construct_factor(
                    implied_factor, self.config.params['Price Factors'],
                    self.config.params['Price Factor Interpolation'], base_date=base_date)

            self.stoch_factors[price_factor] = construct_process(
                price_model.type, factor_obj,
                self.config.params['Price Models'].get(utils.check_tuple_name(price_model)),
                implied_obj)

        self.static_factors = {}
        for price_factor in set(dependent_factors).difference(stochastic_factors.values()):
            try:
                self.static_factors.setdefault(
                    price_factor, construct_factor(
                        price_factor, self.config.params['Price Factors'],
                        self.config.params['Price Factor Interpolation'],
                        base_date=base_date)
                )
            except KeyError as e:
                logging.warning('Price Factor {0} missing in market data file - skipping'.format(e))

        self.all_factors = self.stoch_factors.copy()
        self.all_factors.update(self.static_factors)
        self.all_factors.update(self.implied_factors)
        self.num_factors = sum([v.num_factors() for v in self.stoch_factors.values()])

        tenor_offset = params['Tenor_Offset']
        greeks = bool(np.any([params[k].get('Gradient', 'No') == 'Yes' for k, v in params.items() if type(v) == dict]))
        sensitivities = params.get('Gradient_Variables', 'All')

        for key, value in self.stoch_factors.items():
            if key.type not in utils.DimensionLessFactors:
                if getattr(value, 'implied', None) is not None:
                    vars = {}
                    calc_grad = greeks and sensitivities in ['All', 'Implied']
                    for param_name, param_value in value.implied.current_value().items():
                        factor_name = utils.Factor(value.implied.__class__.__name__, key.name + (param_name,))
                        vars[factor_name] = self.factor_leaf(factor_name, param_value, calc_grad)
                    self.implied_var[key] = vars

                if tenor_offset:
                    factor_tenor_offset = utils.DayCount.accrual(
                        base_date, tenor_offset, value.factor.get_day_count() if hasattr(
                            value.factor, 'get_day_count') else utils.DayCount.ACT365)
                else:
                    factor_tenor_offset = 0.0

                current_val = value.factor.current_value(offset=factor_tenor_offset)
                calc_grad = greeks and sensitivities in ['All', 'Factors']
                self.stoch_var[key] = self.factor_leaf(
                    key, current_val, calc_grad, factor_tenor_offset)

        calc_grad = greeks and sensitivities in ['All', 'Factors']
        # reuse the single implied leaf (implied-leaf invariant) - never mint a second one here
        implied_leaves = {fk: t for vars in self.implied_var.values() for fk, t in vars.items()}
        for key, value in self.static_factors.items():
            if key.type not in utils.DimensionLessFactors:
                if tenor_offset:
                    factor_tenor_offset = utils.DayCount.accrual(
                        base_date, tenor_offset, value.get_day_count() if hasattr(
                            value, 'get_day_count') else utils.DayCount.ACT365)
                else:
                    factor_tenor_offset = 0.0
                for leaf, current_val in self.split(
                        key, value.current_value(offset=factor_tenor_offset)):
                    self.static_var[leaf] = implied_leaves[leaf] if leaf in implied_leaves else \
                        self.factor_leaf(leaf, current_val, calc_grad, factor_tenor_offset)

        # beside the seed, and set BOTH ways every run: the switch is process-global, so a job
        # that declared Yes must not leave the next job in the process pinned
        torch.use_deterministic_algorithms(params['Deterministic_Kernels'] == 'Yes', warn_only=True)
        quasi_seed = self.calc_stats['Quasi_Seed'] = int(params['Quasi_Seed'])
        shared_mem = self._init_shared_mem(
            int(params['Random_Seed']), quasi_seed, params['NoModel'],
            params['Currency'], params['MCMC_Simulations'],
            job_id, num_jobs, calc_greeks=sensitivities if greeks else None)
        shared_mem.calc_stats, shared_mem.unpriced = self.calc_stats, self.unpriced

        self.all_tenors = utils.update_tenors(self.base_date, self.all_factors)
        self.carry_fx_quotes(shared_mem, base_date)

        self._factor_precalc_args = {}
        base = utils.check_rate_name(self.config.params['System Parameters']['Base_Currency'])
        for key, value in self.stoch_factors.items():
            if key.type not in utils.DimensionLessFactors:
                if key in self.implied_var:
                    implied_tensor = {k.name[-1]: v for k, v in self.implied_var[key].items()}
                    value.link_references(implied_tensor, self.implied_var, self.implied_factors)
                else:
                    implied_tensor = None
                # its own factor key, so it can publish auxiliaries to t_Scenario_Buffer under the
                # documented (factor_key, kind) convention, and the base currency an FxRate is
                # priced in
                value.factor_key, value.base_currency = key, base
                scenario_grid = ScenarioTimeGrid(dependent_factors[key], self.time_grid, base_date)
                self._factor_precalc_args[key] = (scenario_grid, implied_tensor)
                value.precalculate(
                    base_date, scenario_grid,
                    self.stoch_var[key], shared_mem, self.process_ofs[key], implied_tensor=implied_tensor)
                if not value.params_ok:
                    logging.warning('Stochastic factor {} has been modified'.format(utils.check_scope_name(key)))
                # a process with no lognormal interval law returns None and does not appear, which
                # a pricer treats as "observe the endpoints"
                variance_rate = value.bridge_variance_rate
                if variance_rate is not None:
                    shared_mem.t_Bridge_Variance_Rate[key] = variance_rate

        for key, value in self.stoch_factors.items():
            if key.type not in utils.DimensionLessFactors:
                value.calc_references(key, self.static_factors, self.stoch_factors, self.all_tenors, self.all_factors)

        return shared_mem

    def precalculate_factors(self, shared_mem):
        """Precalculate every stochastic process again from its calibrated state."""
        for key, (scenario_grid, implied_tensor) in self._factor_precalc_args.items():
            self.stoch_factors[key].precalculate(
                self.base_date, scenario_grid, self.stoch_var[key], shared_mem,
                self.process_ofs[key], implied_tensor=implied_tensor)

    def update_time_grid(self, base_date, reset_dates, settlement_currencies, dynamic_scenario_dates=False):
        dynamic_dates = set([x for x in reset_dates if x > base_date])
        if not dynamic_dates:
            raise ValueError(
                'no deal of this book has a date after the base date {} - a simulation grid is '
                'grown from the dates the deals reach, and there are none to grow it from'.format(
                    base_date.strftime('%Y-%m-%d')))

        last = utils.grid_items(self.input_time_grid)[-1]
        # we are repeating a period till the last reset date
        if len(last) > 1:
            base_mtm_dates = self.config.parse_grid(base_date, max(dynamic_dates), self.input_time_grid)
            mtm_dates = base_mtm_dates.union(dynamic_dates)
        else:
            # we are only running the calc till the last period specified (and clipping everything else)
            max_date = min(max(dynamic_dates), base_date + last[0])
            base_mtm_dates = self.config.parse_grid(base_date, max_date, self.input_time_grid)
            reset_dates = [x for x in dynamic_dates if x <= max_date]
            mtm_dates = base_mtm_dates.union(reset_dates)

        if dynamic_scenario_dates:
            scenario_dates = mtm_dates
        else:
            scenario_dates = self.config.parse_grid(
                base_date, max(dynamic_dates), self.input_time_grid, past_max_date=True)

        self.time_grid = utils.TimeGrid(scenario_dates, mtm_dates, base_mtm_dates)
        self.base_date = base_date
        self.reset_dates = reset_dates
        self.time_grid.set_base_date(base_date)

        self.time_grid.set_currency_settlement(settlement_currencies)
        self.settlement_currencies = settlement_currencies

    def get_cholesky_decomp(self):
        correlation_matrix = np.eye(self.num_factors, dtype=np.float64)
        logging.root.name = self.config.deals['Attributes'].get('Reference', self.config.file_ref)
        correlation_factors = []
        self.process_ofs = {}
        for key, value in self.stoch_factors.items():
            proc_corr_type, proc_corr_factors = value.correlation_name
            # record the offset of this factor model (derived 0-factor processes get one
            # too — generate() ignores it, but the precalc plumbing indexes process_ofs)
            self.process_ofs.setdefault(key, len(correlation_factors))
            for sub_factors in proc_corr_factors:
                correlation_factors.append(utils.Factor(proc_corr_type, key.name + sub_factors))

        # a pair filed under a process name nothing simulates reads 0.0 like an undeclared one
        simulated = {utils.check_tuple_name(factor) for factor in correlation_factors}
        unread = sorted({name for pair in self.config.params['Correlations'] for name in pair}
                        - simulated)
        if unread:
            logging.info('Correlations declares {}, which no simulated factor answers to - every '
                         'pair filed under those names reads zero'.format(', '.join(unread)))

        for index1 in range(self.num_factors):
            for index2 in range(index1 + 1, self.num_factors):
                factor1, factor2 = utils.check_tuple_name(correlation_factors[index1]), utils.check_tuple_name(
                    correlation_factors[index2])
                key = (factor1, factor2) if (factor1, factor2) in self.config.params['Correlations'] else (
                    factor2, factor1)
                rho = self.config.params['Correlations'].get(key, 0.0) if factor1 != factor2 else 1.0
                correlation_matrix[index1, index2] = rho
                correlation_matrix[index2, index1] = rho

        eigval, eigvec = np.linalg.eigh(correlation_matrix)
        while (eigval < 1e-8).any():
            # matrix not positive definite - find a close positive definite matrix
            if self.config.params['System Parameters']['Correlations_Healing_Method'] == 'Eigenvalue_Raising':
                logging.warning('Correlation matrix (size {0}) not positive definite - raising eigenvalues'.format(
                    correlation_matrix.shape))
                P_plus_B = eigvec.dot(np.diag(np.maximum(eigval, 1e-4))).dot(eigvec.T)
                diagonal_norm = np.diag(1.0 / np.sqrt(P_plus_B.diagonal()))
                new_correlation_matrix = diagonal_norm.dot(P_plus_B).dot(diagonal_norm)
            else:
                logging.warning('Correlation matrix (size {0}) not positive definite - alternating Projections'.format(
                    correlation_matrix.shape))

                C = correlation_matrix.astype(np.float64).copy()
                B = correlation_matrix.astype(np.float64).copy()

                # don't do more than 100 iterations - if we need to do this much, behaviour is undefined
                for k in range(100):
                    eigval, eigvec = np.linalg.eigh(B)
                    P_plus_B = eigvec.dot(np.diag(np.maximum(eigval, 1e-4))).dot(eigvec.T)
                    nC = P_plus_B + np.diag(1.0 - P_plus_B.diagonal())
                    D = nC - P_plus_B
                    B += D

                    if np.abs(C - nC).max() < 1e-08 * np.abs(nC).max():
                        break

                    C = nC

                new_correlation_matrix = nC

            correlation_matrix = new_correlation_matrix
            eigval, eigvec = np.linalg.eigh(correlation_matrix)

        correlation_matrix = torch.tensor(
            correlation_matrix, device=self.device, dtype=self.dtype, requires_grad=False)
        return torch.linalg.cholesky(correlation_matrix)

    def _init_shared_mem(self, seed, quasi_seed, nomodel, reporting_currency, mcmc_sim, job_id,
                         num_jobs, calc_greeks=None):
        """Allocate the `CMC_State` for this run (correlation cholesky, static buffer, reporting FX)
        and, when greeks are requested, build the flat AAD variable index over `calc_greeks`.

        `boundary_aad` has no JSON switch: wanting sensitivities IS the switch. The correction is
        worth exactly zero in the forward pass, so it can only ever change a derivative.
        """
        # single-underscore: HedgeMonteCarlo overrides this to build a CMC_State_Inner
        if calc_greeks is not None:
            implied_vars = list(itertools.chain(*[x.items() for x in self.implied_var.values()]))
            if calc_greeks == 'Implied':
                self.all_var = implied_vars
            elif calc_greeks == 'Factors':
                self.all_var = list(self.stoch_var.items()) + list(self.static_var.items())
            else:
                # a factor that is both a static dependent and an implied factor is ONE leaf
                # (the implied-leaf invariant), so the union must not report it twice
                self.all_var = list(dict(
                    implied_vars + list(self.stoch_var.items()) + list(self.static_var.items())).items())
            self.make_factor_index(self.all_var)

        scale_by_survival = self.params['Funding_Valuation_Adjustment']['Calculate'] == 'Yes'

        shared_mem = CMC_State(
            self.get_cholesky_decomp(), self.static_var, self.batch_size,
            torch.ones([1, 1], dtype=self.dtype, device=self.device), mcmc_sim, get_fxrate_factor(
                utils.check_rate_name(reporting_currency), self.static_factors, self.stoch_factors),
            seed, quasi_seed, job_id, num_jobs, scale_by_survival,
            nomodel=nomodel,
            keep_tensor=self.params['Keep_Tensor'] == 'Yes')
        shared_mem.boundary_aad = calc_greeks is not None
        # the kink kernel's Silverman width is sized from this job's WHOLE path count, not a batch's
        shared_mem.simulation_batches = self.params['Simulation_Batches']
        shared_mem.recompute_inner_mc = self.params['Recompute_Inner_MC'] == 'Yes'
        shared_mem.checkpoint_outer_walk = self.params['Checkpoint_Outer_Walk'] == 'Yes'
        # `execute` completed the block. A Hessian registers the margin calls unasked: that is
        # what refuses it a collateralised set
        shared_mem.boundary_margin_calls = 'Yes' in (
            self.params['Boundary_AAD_Margin_Calls'],
            self.params['Credit_Valuation_Adjustment']['Hessian'])
        return shared_mem

    def refuse_unvalued(self):
        """Refuse a run that values nothing of its book, every deal and structure in it skipped:
        the counts and each one's reason named, raised from the price factor the first wanted
        (`utils.missing_among`)."""
        def valued(structure):
            # a structure the run skipped values nothing, nor does one whose deals and structures were
            return structure.obj.Instrument not in self.unpriced and (
                any(deal.Instrument not in self.unpriced for deal in structure.dependencies) or
                any(valued(x) for x in structure.sub_structures))

        skipped = ', '.join('{} {}'.format(count, name) for name, count in sorted(self.calc_stats.items())
                            if name.endswith('Skipped'))
        if skipped and not valued(self.netting_sets):
            raise utils.UnpriceableSchedule(
                'Nothing in the book was valued ({}), so the run has nothing to report: {}'.format(
                    skipped, '; '.join(sorted('{} - {}'.format(x.field.get('Reference'), x.unpriced_because)
                                              for x in self.unpriced)))) from utils.missing_among(
                self.unpriced)

    def report(self, output):
        self.refuse_unvalued()
        for result, data in output.items():
            if result == 'scenarios':
                def frame(values, index, scenarios, key=None):
                    # rows by (tenor, scenario) over dates; a spot or an mtm has the one tenor
                    tenors = self.all_tenors[key][0].tenor if values.ndim == 3 else [0.0]
                    columns = pd.MultiIndex.from_product([tenors, scenarios], names=['tenor', 'scenario'])
                    return pd.DataFrame(values.reshape(len(index), -1), index=index, columns=columns).T

                scen = {}
                scenario_dates = pd.DatetimeIndex(sorted(self.time_grid.scenario_dates))
                if self.params['Calc_Scenarios'] == 'At_Percentile':
                    # the scenario grid is the mtm grid under this switch, so a report row is its
                    # scenario row; per report date, the path whose mtm sits nearest each percentile
                    rows = self.time_grid.report_index
                    mtms = np.concatenate(output['mtm'], axis=-1).astype(np.float64)
                    percentiles = self.params['Percentile'].replace(' ', '').split(',')
                    paths = [np.argmin(np.abs(mtms - np.percentile(mtms, float(x), axis=1)[:, np.newaxis]), axis=1)
                             for x in percentiles]
                    along = lambda values, at: np.stack([values[at, ..., path] for path in paths], axis=-1)
                    scen['mtm'] = frame(along(mtms, np.arange(len(rows))), scenario_dates[rows], percentiles)
                    for key, batches in data.items():
                        scen[utils.check_tuple_name(key)] = frame(
                            along(np.concatenate(batches, axis=-1), rows), scenario_dates[rows], percentiles, key)
                else:
                    for key, batches in data.items():
                        values = np.concatenate(batches, axis=-1)
                        scen[utils.check_tuple_name(key)] = frame(
                            values, scenario_dates[:values.shape[0]], np.arange(values.shape[-1]), key)
                self.output.setdefault('scenarios', scen)
            elif result == 'cashflows':
                self.output.setdefault('cashflows', {k: pd.concat(v, axis=1) for k, v in data.items()})
            elif result in ['cva', 'collva', 'fva']:
                self.output.setdefault(result, np.array(data, dtype=np.float64).mean())
            elif result == 'collva_t':
                self.output.setdefault(result, np.array(data, dtype=np.float64).mean(axis=0))
            elif result in ['grad_cva', 'grad_collva', 'grad_fva', 'grad_xva']:
                grad = {}
                for k, v in data.items():
                    grad[k] = v.astype(np.float64) / self.params['Simulation_Batches']
                self.output.setdefault(result, self.gradients_as_df(grad, display_val=True))
            elif result == 'CS01':
                columns = pd.MultiIndex.from_arrays(
                    [data['Par_CDS'].keys(), data['Par_CDS'].values()], names=['Tenor', 'Par CDS'])
                self.output.setdefault(result, pd.DataFrame(columns=columns, index=data['Tenor'], data=np.transpose(
                    [x - data['Shifted_Log_Prob'][0] for x in data['Shifted_Log_Prob'][1:]])))
            elif result in ['grad_cva_hessian']:
                self.output.setdefault(result, self.gradients_as_df(
                    data.astype(np.float64) / self.params['Simulation_Batches']))
            elif result in ['mtm', 'collateral']:
                dates = np.array(sorted(self.time_grid.mtm_dates))[self.time_grid.report_index]
                self.output.setdefault(result, pd.DataFrame(
                    np.concatenate(data, axis=-1).astype(np.float64), index=dates))
            else:
                self.output.setdefault(result, np.concatenate(data, axis=-1).astype(np.float64))

        return self.output

    def refuse_unframed(self):
        """Refuse a book this calculation would simulate nothing of, naming the shape it met.

        Read once the models and the deal structures are both known. Unframed, the batch loop
        reshapes a draw of no factors or reduces a structure holding no deal, and the run dies on
        the tensor rather than on the book. The third shape - no date after the base date - is
        refused where the grid is grown, `update_time_grid` having nothing to take a maximum over.
        A book whose compile skipped all it holds is refused for the skip first (`refuse_unvalued`).
        """
        self.refuse_unvalued()
        if not (self.calc_stats.get('Deals loaded', 0) + self.calc_stats.get('Structs loaded', 0)):
            raise ValueError(
                'every deal of this book was skipped or ignored - a credit Monte Carlo projects '
                'nothing over an empty book; /validate names what each deal is missing')
        if not self.num_factors:
            raise ValueError(
                'no factor of this book has a model - a credit Monte Carlo simulates nothing; '
                'declare a Price Models entry for a factor the deals reach, or run this book as '
                'a BaseValuation')

    def curve(self, name=''):
        """The code of the curve `name` names, the base currency's own where it is blank
        (`instruments.get_fx_zero_rate_factor`): the numeraire's, which deflates the exposure."""
        if name:
            return get_interest_factor(
                utils.check_rate_name(name), self.static_factors, self.stoch_factors, self.all_tenors)
        return instruments.get_fx_zero_rate_factor(
            utils.check_rate_name(self.config.params['System Parameters']['Base_Currency']),
            self.static_factors, self.stoch_factors, self.all_tenors, self.all_factors)

    def funding_curves(self, block):
        """The codes of FVA block `block`'s cost, benefit and risk-free curves (`curve`), a blank
        cost or benefit curve the risk-free one, so it funds at no spread."""
        return [self.curve(block[key] or block['Risk_Free_Curve']) for key in (
            'Funding_Cost_Interest_Curve', 'Funding_Benefit_Interest_Curve', 'Risk_Free_Curve')]

    def execute(self, params, job_id=0, num_jobs=1, deterministic_batches=False):
        """Run the batched exposure simulation plus whichever sub-calculations `params` enables
        (collateral, initial margin, CVA, FVA, scenarios, cashflows) and return the netting sets,
        stats and reports.

        DETERMINISTIC BATCHES (`deterministic_batches`, set only by the `runparallel` dispatch).
        Off - the default - the stream is seeded ONCE per worker in `CMC_State.__init__` and the
        batch loop consumes it sequentially, so batch b's draws depend on how many batches ran
        before it in this process: fine for one worker, fatal for n. On, each batch seeds its OWN
        stream from its GLOBAL index b (`batch_seed(Random_Seed, b)`) and workers take contiguous
        ranges `[j*k, (j+1)*k)`, so batch b draws the same numbers whichever worker runs it and the
        pooled result is bit-identical in n rather than merely close.

        BOTH STREAMS ARE ANCHORED, not just the generator. A world whose outer path draws quasi-
        random numbers reads a Sobol sequence that is reproducible but POSITION-dependent.
        `set_quasi_batch` gives it the same global index, and the anchored arm of
        `CMC_State.quasi_rng` takes batch b's draw from `QUASI_ANCHOR + b * sample_size` however
        many draws the asking worker has made - on an unsharded run, where the historical engine
        already stands. Two draws of one `(dimension, sample_size)` inside a batch is the one shape
        anchoring cannot carry, and refuses by name there.

        The CVA reduction keeps its grouping deliberately: a per-path vector cannot be reduced back
        to `mean over paths of a sum over time` in the same float order, and the reported number
        must not move by an ULP. `pricing.cva_per_scenario` is the same quantity for the
        counterfactuals.

        BOUNDARY AAD (CVA gradient): a hard transfer decision contributes a derivative the
        frozen-decision graph does not carry. The correction is worth exactly zero forward, so `cva`
        is untouched and only the differentiated scalar gains a term. `Boundary_AAD_Bandwidth`
        defaults to 0.01, which the declared 16,384 paths populate inside its measured plateau.

        THE CVA HESSIAN (`Hessian: 'Yes'`) rides the reported trapezoid through
        `pricing.exposure_kink_term`, so cva, the profile and grad_cva are untouched by
        construction. It restores the `delta(V) V_theta V_theta^T` term the double backward drops at
        the exposure relu, without which a LINEAR book reports a spot gamma of exactly zero. Two
        things refuse rather than report a plausible wrong matrix: a book that registered a boundary
        correction, and a reporting row whose bandwidth LADDER diverges.
        """
        # the declaration is the single source of an omitted field's default
        params = declared_block(type(self).fields, declared_defaults(type(self), params))
        credit = params['Credit_Valuation_Adjustment']
        if credit['Hessian'] == 'Yes' and credit['Gradient'] != 'Yes':
            raise ValueError(
                "Credit_Valuation_Adjustment Hessian: 'Yes' needs Gradient: 'Yes' beside it - the "
                'second derivatives are taken through the tape the first ones are reported off, '
                'which is built only where the gradient is asked for, so this run would report '
                'neither. Write Gradient: Yes for both blocks, or Hessian: No for the value alone')
        base_date = pd.Timestamp(params['Run_Date'])

        self.input_time_grid = params['Time_grid']
        # divide the batches across the jobs (multi-gpu)
        params['Simulation_Batches'] = params['Simulation_Batches'] // num_jobs
        # this worker's contiguous slice of the WHOLE job's batches: worker j owns [j*k, (j+1)*k).
        # Only `deterministic_batches` reads it, and at num_jobs == 1 it is zero.
        batch_offset = job_id * params['Simulation_Batches']
        self.batch_size = params['Batch_Size']
        self.numscenarios = self.batch_size * params['Simulation_Batches']

        self.params = params
        logging.root.name = self.config.deals['Attributes'].get('Reference', self.config.file_ref)

        self.calc_stats['Batch_Size'] = self.batch_size
        self.calc_stats['Simulation_Batches'] = self.params['Simulation_Batches']
        self.calc_stats['Random_Seed'] = params['Random_Seed']

        shared_mem = self.update_factors(params, base_date, job_id, num_jobs)

        self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
        self.set_deal_structures(
            self.config.deals['Deals']['Children'], self.netting_sets, shared_mem.one,
            deal_level_mtm=params.get('DealLevel', False))
        self.netting_sets.finalize_struct(base_date, self.time_grid)
        self.refuse_unframed()

        output = defaultdict(list)
        tensors = {}
        execution_label = 'Tensor_Execution_Time ({})'.format(self.device.type)
        self.calc_stats[execution_label] = time.monotonic()
        base_ccy = get_fxrate_factor(
            utils.check_rate_name(self.config.params['System Parameters']['Base_Currency']),
            self.static_factors, self.stoch_factors)
        time_index = self.time_grid.report_index
        # each gradient asked is a backward pass a batch into its own sum, `Gradient_Total` making
        # them one pass over the objectives summed. The batch's last pass releases its graph,
        # unless a variable is still connected to its calibration, whose graph would go with it
        grad_sum = {
            k: {} for k, v in params.items() if isinstance(v, dict)
            and v.get('Calculate', 'No') == 'Yes' and v.get('Gradient', 'No') == 'Yes'}
        together = params['Gradient_Total'] == 'Yes'
        hessian = not together and credit['Hessian'] == 'Yes'
        release = bool(grad_sum) and not hessian and all(v.is_leaf for _, v in self.all_var)

        for run in range(self.params['Simulation_Batches']):

            if release and run:
                # a released graph took the precalculation with it: the memos carrying it go and
                # every process precalculates again
                for key in [k for k, v in shared_mem.t_PreCalc.items() if pricing.taped((v,))]:
                    del shared_mem.t_PreCalc[key]
                self.precalculate_factors(shared_mem)

            if deterministic_batches:
                # batch b owns its streams, keyed by its GLOBAL index. BOTH streams: the torch
                # generator is reseeded and the quasi stream is repositioned onto the same batch
                torch.manual_seed(batch_seed(self.params['Random_Seed'], batch_offset + run))
                shared_mem.set_quasi_batch(batch_offset + run)

            shared_mem.reset(
                self.num_factors, self.time_grid, use_antithetic=params['Antithetic'] == 'Yes')

            for key, value in self.stoch_factors.items():
                shared_mem.t_Scenario_Buffer[key] = value.generate(shared_mem)

            tensors['mtm'] = self.netting_sets.resolve_structure(shared_mem, self.time_grid)

            final_run = run == self.params['Simulation_Batches'] - 1
            # the mtm is in reporting currency - need to convert back to base currency
            fx_report = utils.calc_fx_cross(
                shared_mem.Report_Currency, base_ccy, self.time_grid.time_grid[time_index], shared_mem)

            if params['Collateral_Valuation_Adjustment'][
                    'Calculate'] == 'Yes' and shared_mem.simulation_batch > 1:

                if params['Collateral_Valuation_Adjustment']['Gradient'] == 'Yes':
                    tensors['collva_t'] = torch.mean(shared_mem.t_Credit['Funding'], dim=1)
                    tensors['collva'] = torch.sum(tensors['collva_t'])

                    sensitivity = SensitivitiesEstimator(
                        tensors['collva'], self.all_var, retain_graph=not release or len(grad_sum) > 1,
                        total=grad_sum['Collateral_Valuation_Adjustment'])

                    if final_run:
                        output['grad_collva'] = sensitivity.report_grad()
                        self.calc_stats['Gradient_Vector_Size'] = sensitivity.P

            if params['Initial_Margin']['Calculate'] == 'Yes':
                def calc_buckets(liq_w, tenor):
                    liquidity = {}
                    for col in liq_w.T.iterrows():
                        left_limit = 0.0
                        right_limit = 0.0
                        series = col[1].dropna()
                        if '<=' in series.index[0]:
                            left_limit = 1.0
                            y = series.index.map(lambda x: float(x.replace('<=', '').replace('y', '')))
                        elif '>=' in series.index[-1]:
                            right_limit = 1.0
                            y = series.index.map(lambda x: float(x.replace('>=', '').replace('y', '')))
                        else:
                            y = series.index.map(lambda x: float(x.replace('y', '')))
                        liquidity[col[0]] = np.interp(tenor, y, series.values, left=left_limit, right=right_limit)
                    return liquidity

                def calc_max(liquidity_charge, tenor1, tenor2):
                    return torch.where(
                        liquidity_charge[tenor1]*liquidity_charge[tenor2] < 0,
                        torch.max(torch.abs(liquidity_charge[tenor1]), torch.abs(liquidity_charge[tenor2])),
                        torch.abs(liquidity_charge[tenor1])+torch.abs(liquidity_charge[tenor2]))

                liq_w = pd.read_csv(params['Initial_Margin']['Liquidity_Weights'], index_col=0)
                irs = pd.read_csv(params['Initial_Margin']['IRS_Weights'], index_col=0)
                local_curves = [k for k, v in self.all_factors.items() if len(
                    k.name) == 1 and k.type == 'InterestRate' and (
                                    v.factor.param if hasattr(v, 'factor') else v.param).get(
                    'Currency') == params['Initial_Margin']['Local_Currency']]
                IM_currency = get_fxrate_factor(
                    utils.check_rate_name(params['Initial_Margin']['IM_Currency']),
                    self.static_factors, self.stoch_factors)
                fx_IM_report = utils.calc_fx_cross(
                    base_ccy, IM_currency, self.time_grid.time_grid[time_index], shared_mem)
                if local_curves[0] in shared_mem.t_Scenario_Buffer:
                    scen_buf = shared_mem.t_Scenario_Buffer
                else:
                    scen_buf = shared_mem.t_Static_Buffer

                local_tenor = {k: self.all_tenors[k][0].tenor for k in local_curves}
                # round the tenor to 1 dp to ensure accurate bucket lookup
                local_shifts = {k: calc_buckets(liq_w, t.round(1)) for k, t in local_tenor.items()}

                all_shifts = {}
                liquidity_deltas = {}

                for d in local_shifts.values():
                    for key, value in d.items():
                        all_shifts.setdefault(key, []).append(value)

                shared_mem.t_Cashflows = None

                for tenor, shifts in all_shifts.items():
                    deltas = {}
                    for curvename, shift in zip(local_shifts.keys(), shifts):
                        deltas[curvename] = shared_mem.one.new_tensor(shift.reshape(1, -1, 1) * 0.01 * 0.01)
                        scen_buf[curvename] += deltas[curvename]

                    shared_mem.t_Buffer.clear()
                    # calc the liquidity change in base_currency - simple delta
                    liquidity_deltas[tenor] = (self.netting_sets.resolve_structure(
                        shared_mem, self.time_grid) - tensors['mtm']) * fx_report

                    for curvename, shift in zip(local_shifts.keys(), shifts):
                        scen_buf[curvename] -= deltas[curvename]

                liquidity_charge = {}
                for tenor, values in liquidity_deltas.items():
                    curve_tenor = utils.CurveTenor(irs[tenor].dropna().index.astype(np.float64).values)
                    curve_weights = shared_mem.one.new_tensor(irs[tenor].dropna().values)
                    index, index_next, alpha = curve_tenor.get_index(values)
                    liquidity_charge[tenor] = values * (
                            curve_weights[index] * (1 - alpha) + curve_weights[index_next] * alpha)

                IM_liquidity_charge = (calc_max(
                    liquidity_charge, '2y', '5y') + calc_max(liquidity_charge, '10y', '30y')) * fx_IM_report

                shared_mem.t_Buffer.clear()
                for int_rate in [k for k in shared_mem.t_Scenario_Buffer.keys() if
                                 k.type == 'InterestRate' and len(k.name) == 1]:
                    # calc pv01
                    shared_mem.t_Scenario_Buffer[int_rate] += 0.01 * 0.01
                for int_rate in [k for k in shared_mem.t_Static_Buffer if
                                 k.type == 'InterestRate' and len(k.name) == 1]:
                    # calc pv01
                    shared_mem.t_Static_Buffer[int_rate] += 0.01 * 0.01

                IM_delta_charge = (self.netting_sets.resolve_structure(
                    shared_mem, self.time_grid) - tensors['mtm']) * fx_report * fx_IM_report

                tensors['LCH_Margin'] = params['Initial_Margin']['Delta_Factor']*IM_delta_charge+IM_liquidity_charge

            if params['Funding_Valuation_Adjustment']['Calculate'] == 'Yes':
                mtm_grid = self.time_grid.mtm_time_grid[time_index]

                discount = self.curve()

                # note that for FVA, we already scale the exposure matrix by the survival probability
                if params['Funding_Valuation_Adjustment']['Deflate_Stochastically'] == 'Yes':
                    needs_model(discount, 'Funding_Valuation_Adjustment.Deflate_Stochastically')

                    deflation = utils.calc_time_grid_curve_rate(
                        discount, self.time_grid.time_grid[time_index], shared_mem)
                    DF_base = torch.exp(-torch.squeeze(deflation.gather_weighted_curve(
                        shared_mem, np.diff(np.append(0, mtm_grid)).reshape(-1, 1))).cumsum(dim=0))
                    rows, ends, starts = (
                        self.time_grid.time_grid[time_index[:-1]], np.diff(mtm_grid)[:, None], None)
                else:
                    deflation = utils.calc_time_grid_curve_rate(discount, np.zeros((1, 3)), shared_mem)
                    DF_base = torch.squeeze(torch.exp(-deflation.gather_weighted_curve(
                        shared_mem, mtm_grid.reshape(1, -1))), dim=0)
                    rows, ends, starts = np.zeros((1, 3)), mtm_grid[None, 1:], mtm_grid[None, :-1]

                # an interval charges the spread accrued over it and nothing else: each curve's
                # exponent over the interval less the risk-free curve's
                cost, benefit, riskfree = (
                    utils.calc_time_grid_curve_rate(curve, rows, shared_mem).gather_weighted_curve(
                        shared_mem, ends, starts).flatten(0, 1)
                    for curve in self.funding_curves(params['Funding_Valuation_Adjustment']))
                delta_fund_cost_rf, delta_fund_benefit_rf = cost - riskfree, benefit - riskfree

                # tensors['mtm'] is in reporting currency - we need to convert back to base
                pv_exposure = (tensors['mtm'] * fx_report * DF_base) / fx_report[0]
                Vk_plus_ti = torch.relu(pv_exposure)
                Vk_minus_ti = torch.relu(-pv_exposure)
                Vk_star_ti_p = (Vk_plus_ti[1:] + Vk_plus_ti[:-1]) / 2
                Vk_star_ti_m = (Vk_minus_ti[1:] + Vk_minus_ti[:-1]) / 2

                FCA_t = torch.sum(delta_fund_cost_rf * Vk_star_ti_p, dim=0)
                FCA = torch.mean(FCA_t)
                FBA_t = torch.sum(delta_fund_benefit_rf * Vk_star_ti_m, dim=0)
                FBA = torch.mean(FBA_t)

                tensors['fva'] = FCA - FBA

                if params['Funding_Valuation_Adjustment']['Gradient'] == 'Yes':
                    # FVA carries its own objective - the CVA section is deleted by the shipped
                    # batch job, so the correction assembled there cannot fire here
                    fva_for_aad = tensors['fva']
                    if shared_mem.boundary_sets:
                        fva_objective = lambda mtm: pricing.fva_per_scenario(
                            (mtm * fx_report * DF_base) / fx_report[0],
                            delta_fund_cost_rf, delta_fund_benefit_rf)
                        correction = pricing.boundary_correction(
                            shared_mem, fva_objective, tensors['mtm'],
                            float(params['Boundary_AAD_Bandwidth']))
                        if correction is not None:
                            fva_for_aad = fva_for_aad + correction
                    # the CVA's pass, where asked, walks this batch's graph after this one, and
                    # under `Gradient_Total` takes this objective with its own
                    later = 'Credit_Valuation_Adjustment' in grad_sum
                    if not (together and later):
                        sensitivity = SensitivitiesEstimator(
                            fva_for_aad, self.all_var, retain_graph=not release or later,
                            total=grad_sum['Funding_Valuation_Adjustment'])

                        if final_run:
                            output['grad_xva' if together else 'grad_fva'] = sensitivity.report_grad()
                            self.calc_stats['Gradient_Vector_Size'] = sensitivity.P

            if params['Credit_Valuation_Adjustment']['Calculate'] == 'Yes':
                discount = self.curve()
                survival = get_survival_factor(
                    utils.check_rate_name(params['Credit_Valuation_Adjustment']['Counterparty']),
                    self.static_factors, self.stoch_factors, self.all_tenors)
                recovery = get_survival_component(
                    utils.check_rate_name(params['Credit_Valuation_Adjustment']['Counterparty']),
                    self.all_factors).recovery_rate()

                # Calculates unilateral CVA with or without stochastic deflation.
                mtm_grid = self.time_grid.mtm_time_grid[time_index]
                delta_scen_t = np.hstack((0.0, np.diff(mtm_grid)))

                if params['Credit_Valuation_Adjustment']['Deflate_Stochastically'] == 'Yes':
                    needs_model(discount, 'Credit_Valuation_Adjustment.Deflate_Stochastically')
                    zero = utils.calc_time_grid_curve_rate(
                        discount, self.time_grid.time_grid[time_index], shared_mem)
                    Dt_T = torch.exp(-torch.squeeze(zero.gather_weighted_curve(
                        shared_mem, delta_scen_t.reshape(-1, 1))).cumsum(dim=0))
                else:
                    zero = utils.calc_time_grid_curve_rate(discount, np.zeros((1, 3)), shared_mem)
                    Dt_T = torch.squeeze(torch.exp(
                        -zero.gather_weighted_curve(shared_mem, mtm_grid.reshape(1, -1))), dim=0)

                # FVA scales every set's reported MTM by survival (`CMC_State.scale_survival`), and
                # that factor is positive and deterministic per bucket, so `relu` commutes with it:
                # the CVA integrand takes it back out and reads the same either way
                unscale = torch.squeeze(torch.exp(utils.calc_time_grid_curve_rate(
                    survival, np.zeros((1, 3)), shared_mem).gather_weighted_curve(
                    shared_mem, mtm_grid.reshape(1, -1), multiply_by_time=False)), dim=0) \
                    if shared_mem.scale_survival else 1.0

                # tensors['mtm'] is in reporting currency - we need to convert back to base
                pv_exposure = torch.relu(tensors['mtm'] * unscale * fx_report * Dt_T) / fx_report[0]

                if params['Credit_Valuation_Adjustment']['Stochastic_Hazard_Rates'] == 'Yes':
                    needs_model(survival, 'Credit_Valuation_Adjustment.Stochastic_Hazard_Rates')
                    surv = utils.calc_time_grid_curve_rate(
                        survival, self.time_grid.time_grid[time_index], shared_mem)
                    St_T = torch.exp(-torch.cumsum(torch.squeeze(surv.gather_weighted_curve(
                        shared_mem, delta_scen_t.reshape(-1, 1), multiply_by_time=False), dim=1),
                        dim=0))
                else:
                    surv = utils.calc_time_grid_curve_rate(survival, np.zeros((1, 3)), shared_mem)
                    St_T = torch.squeeze(torch.exp(-surv.gather_weighted_curve(
                        shared_mem, mtm_grid.reshape(1, -1), multiply_by_time=False)), dim=0)

                prob = St_T[:-1] - St_T[1:]
                # this grouping is float-order load-bearing - do not reduce it differently
                tensors['cva'] = (1.0 - recovery) * (
                        0.5 * (pv_exposure[1:] + pv_exposure[:-1]) * prob).mean(axis=1).sum()

                if params['Credit_Valuation_Adjustment']['Gradient'] == 'Yes':
                    if hessian and shared_mem.boundary_sets:
                        raise utils.SecondOrderRefused(
                            "Credit_Valuation_Adjustment Hessian: 'Yes' is refused - this book "
                            'takes decisions on simulated state and registered a boundary '
                            'correction: {}. That correction is what makes their FIRST derivative '
                            'right and it is a FIRST-ORDER estimator - (gap - gap.detach()) times '
                            'a DETACHED coefficient - so a second derivative through it comes back '
                            'with the density-DERIVATIVE flux block silently missing: a '
                            'plausible-looking cross-gamma rather than a failure, which is the '
                            'failure mode this refusal exists to prevent. Two remedies: drop '
                            'Hessian and keep grad_cva, which is unaffected, or ask for the '
                            'second-order block on a book without decision products.'.format(
                                ', '.join(sorted({str(b.deal) for b in shared_mem.boundary_sets}))))
                    cva_for_aad = tensors['cva']
                    if shared_mem.boundary_sets:
                        objective = lambda mtm: pricing.cva_per_scenario(
                            torch.relu(mtm * unscale * fx_report * Dt_T) / fx_report[0],
                            prob, recovery)
                        correction = pricing.boundary_correction(
                            shared_mem, objective, tensors['mtm'],
                            float(params['Boundary_AAD_Bandwidth']))
                        if correction is not None:
                            cva_for_aad = cva_for_aad + correction
                    if hessian:
                        # the relu's argument above, SIGNED; built only when second order is asked
                        kink = pricing.exposure_kink_term(
                            shared_mem, tensors['mtm'] * unscale * fx_report * Dt_T / fx_report[0])
                        # mirrors the reported reduction exactly: same trapezoid, prob and recovery,
                        # so the (exact-zero) term rides the objective's own weights
                        cva_for_aad = cva_for_aad + (1.0 - recovery) * (
                                0.5 * (kink[1:] + kink[:-1]) * prob).mean(axis=1).sum()
                    if together and 'Funding_Valuation_Adjustment' in grad_sum:
                        cva_for_aad = cva_for_aad + fva_for_aad
                    sensitivity = SensitivitiesEstimator(
                        cva_for_aad, self.all_var, create_graph=hessian, retain_graph=not release,
                        total=grad_sum['Credit_Valuation_Adjustment'])

                    if final_run:
                        output['grad_xva' if together else 'grad_cva'] = sensitivity.report_grad()
                        self.calc_stats['Gradient_Vector_Size'] = sensitivity.P

                        CDS_tenors = params['Credit_Valuation_Adjustment']['CDS_Tenors']
                        if CDS_tenors and recovery < 1.0:
                            CDS_rates, shifted_tenor, shifted_curves = utils.calc_cds_rates(
                                recovery, survival[0], discount[0], self.params['Base_Date'],
                                CDS_tenors, self.all_factors)

                            output['CS01'] = {
                                'Par_CDS': CDS_rates,
                                'Tenor': shifted_tenor,
                                'Shifted_Log_Prob': shifted_curves
                            }

                        if hessian:
                            # calculate the hessian matrix - warning - make sure you have enough memory
                            output['grad_cva_hessian'] = sensitivity.report_hessian()

            for k, v in tensors.items():
                output[k].append(v.cpu().detach().numpy())

            if self.params['Generate_Cashflows'] == 'Yes':
                shared_mem.save_cashflows(output, self.time_grid)

            if self.params['Calc_Scenarios'] != 'No':
                for key, value in self.stoch_factors.items():
                    output.setdefault('scenarios', {}).setdefault(key, []).append(
                        shared_mem.t_Scenario_Buffer[key].cpu().detach().numpy())

        self.calc_stats[execution_label] = time.monotonic() - self.calc_stats[execution_label]

        results = {'Netting': self.netting_sets, 'Stats': self.calc_stats}
        results['Results'] = self.report(output)

        return results


def summed_greeks(frames, level):
    """The columns of `frames` sharing a label at `level`, summed, a NaN among them reported as NaN
    and never summed away into a zero. Grouped on the transpose and masked, which every pandas
    from 1.x runs alike: `groupby(axis=1)` left in pandas 3 and a grouped `skipna` arrived in it."""
    rows = pd.concat(frames, axis=1).T
    return rows.groupby(level=level).sum().mask(rows.isna().groupby(level=level).any()).T


class Base_Reval_State(utils.Calculation_State):
    def __init__(self, static_buffer, one, mcmc_sims, report_currency, calc_greeks, gamma, quasi_seed,
                 nomodel='Constant'):
        """Single-date, single-scenario valuation state (base MtM and its greeks).

        `boundary_aad` follows the same contract as `CMC_State`: a decision taken on simulated state
        is recorded forward so its derivative can be restored before the reverse sweep. Base
        valuation has one date and one scenario, but a Monte Carlo pricer still runs a full inner
        simulation underneath it - where a TARF's knock-in is decided - so the defect and the
        estimator are the same ones and only the objective is simpler.
        """
        super(Base_Reval_State, self).__init__(
            static_buffer, one, mcmc_sims, report_currency, nomodel, 1, False, quasi_seed)
        self.calc_greeks = calc_greeks
        self.gamma = gamma
        self.boundary_aad = calc_greeks is not None
        self.boundary_sets = []

    @staticmethod
    def save_results(output, tensors):
        for k, v in tensors.items():
            output[k] = np.float64(v) if isinstance(v, float) else v.detach().cpu().numpy().astype(np.float64)


class BaseValuation(Calculation):
    """Simple deal revaluation - use this to reconcile with the source system.

    SECOND DERIVATIVES LIVE HERE AND NOWHERE ELSE. `Greeks: 'All'` asks the reverse sweep for
    `create_graph` and reports the result as `Greeks_Second` beside the first-order `Greeks_First`,
    which always accompanies it because the row labels are built off it.

    The shape is the FULL Hessian rather than a Hessian-vector product, because the number is a
    cross-gamma REPORT (spot-vol, spot-curve) that no caller arrives at with a direction to contract
    along. One date, one scenario and P = the factor knots the portfolio depends on keep that
    affordable - `report_hessian` runs P double-backward passes, 0.9x to 10x the first-order pass.
    An exposure-sized P would flip that argument, and exposure has its own CVA-Hessian route.

    The frame is the Hessian's SUPPORT: identically-zero rows and columns are dropped, so the matrix
    is square and symmetric but smaller than P, indexed on both axes by (Rate, Tenor, Tenor2,
    Tenor3) with the reporting reference as the columns' outer level.

    Two things refuse rather than report a plausible wrong number: a deal that registered a
    `BoundarySet` (`execute` below) and `Recompute_Inner_MC` (`pricing.InnerMCRecompute.backward`).
    `Branch_And_Weight` answers the first, declared here and on `ScenarioValuation`, which values
    as this does - the smooth estimator removes the decision instead of correcting it, so a deal
    priced under the switch registers nothing and the full Hessian flows.
    """
    documentation = ('Calculations', [
        'This applies the valuation models mentioned earlier to the portfolio per deal, at one date and on',
        'today\'s market (no factor is simulated).',
        '',
        'The inputs are:',
        '',
        '- **Currency** of the output.',
        '- **Base Date** at which the marketdata should be applied (i.e. $t_0$); the runner passes it on as',
        '  `Run_Date`, which an override may set.',
        '- **MCMC Simulations** the number of inner Monte Carlo paths a deal that requires Monte Carlo',
        '  pricing (e.g. Autocalls, TARF\'s etc.) spends per reporting row, mirrored $(z,-z)$ (default 16,384)',
        '- **Quasi Seed** the scramble seed of the inner paths, which every trade draws as its own',
        '  whatever is booked beside it; **Deterministic Kernels** pins the GPU backward pass to',
        '  deterministic kernels',
        '- **Greeks** `First` calculates all first order sensitivities (partial derivatives) of the portfolio',
        '  with respect to the relevant Price Factors; `All` adds the second order block (the full factor',
        '  Hessian, reported as `Greeks_Second`). Default `No`.',
        '- **Branch And Weight** (default `Yes`) prices the fixing-observed knockouts (TARF, accumulator,',
        '  autocall) with the smooth estimator; `No` is the crisp estimator',
        '- **Boundary AAD Bandwidth** (default 0.01) the kernel width of the boundary correction a decision',
        '  on simulated state adds to the gradient',
        '  ([Calc Lifecycle](../developer/calc_lifecycle.md#boundary-corrections-the-sensitivity-subsystem))',
        '- **Recompute Inner MC** (default `No`) re-simulates a Monte Carlo pricer\'s inner paths in the',
        '  backward pass rather than taping them',
        '- **Correlation Bump** (default 0.025) the half-width of the common-random-number bump that reports',
        '  a quanto, compo or mid-curve correlation delta; 0 turns it off',
        '',
        'The output is a dictionary containing the DealStructure and the calculation computation statistics.'
    ])

    #: The smooth estimator's switch, on the calculations that value as this one does.
    BRANCH_AND_WEIGHT = F(
        'Branch_And_Weight', 'Text', default='Yes', values=['Yes', 'No'],
        description='Price fixing-observed knockouts (TARF, accumulator, autocall) with the '
                    'SMOOTH estimator, each fixing\'s fired branch integrated '
                    'analytically; `No` is the crisp estimator')
    #: The state a pricing runs on.
    state = Base_Reval_State

    fields = [
        F('Base_Date', 'Date', shown='',
          description='The day the run values the book at, every date in it measured from this '
                      'one'),
        F('Currency', 'Text',
          description='The currency every value the run reports is converted into'),
        F('MCMC_Simulations', 'Integer', default=1 << 14,
          description='Inner Monte Carlo paths a simulated pricer spends per reporting row, '
                      'mirrored (z, -z); an analytic deal never reads it'),
        Calculation.QUASI_SEED,
        Calculation.DETERMINISTIC_KERNELS,
        F('Greeks', 'Text', default='No', values=['All', 'First', 'No'],
          description='First order factor sensitivities, or `All` for the second order block '
                      '(`Greeks_Second`) as well'),
        F('Boundary_AAD_Bandwidth', 'Float', default=0.01,
          description='Kernel bandwidth of the boundary correction assembled into backward()'),
        F('Recompute_Inner_MC', 'Text', default='No', values=['Yes', 'No'],
          description='Re-simulate a Monte Carlo pricer\'s inner paths in backward() rather than '
                      'taping them; trades a second forward pass for the graph of every pricing'),
        BRANCH_AND_WEIGHT,
        F('Correlation_Bump', 'Float', default=0.025,
          description='Half-width of the CRN bump reporting a quanto, compo or mid-curve correlation '
                      'delta; 0 turns it off')
    ]

    def __init__(self, config, **kwargs):
        super(BaseValuation, self).__init__(config, **kwargs)
        self.base_date = None
        self.correlation_deltas = {}

        self.static_var = {}

    @classmethod
    def runner_keys(cls, block):
        """`Run_Date`, the block's `Base_Date` as `YYYY-MM-DD`."""
        return {'Run_Date': block['Base_Date'].strftime('%Y-%m-%d')}

    @classmethod
    def run(cls, context, overrides=None, prec=torch.float64):
        """Values `context`'s book on the device `utils.calculation_device` picks, at `prec`, its
        block completed and judged by `parameters`: `(calculation, output)`."""
        calc = cls(context, device=utils.calculation_device(), prec=prec)
        return calc, calc.execute(cls.parameters(context, overrides))

    def update_factors(self, params, base_date):
        dependent_factors, stochastic_factors, implied_factors, reset_dates, settlement_currencies = \
            self.config.calculate_dependencies(params, base_date, '0d', False)

        self.update_time_grid(base_date)

        self.static_factors = {}
        for price_factor in dependent_factors:
            try:
                self.static_factors.setdefault(
                    price_factor, construct_factor(
                        price_factor, self.config.params['Price Factors'],
                        self.config.params['Price Factor Interpolation'],
                        base_date=base_date))
            except KeyError as e:
                logging.warning('Price Factor {0} missing in market data file - skipping'.format(e))

        self.all_factors = self.static_factors

        calc_grad = params.get('Greeks', 'No') != 'No'
        for key, value in self.static_factors.items():
            if key.type not in utils.DimensionLessFactors:
                for leaf, current_val in self.split(key, value.current_value()):
                    self.static_var[leaf] = self.factor_leaf(leaf, current_val, calc_grad)

        quasi_seed = self.calc_stats['Quasi_Seed'] = int(params['Quasi_Seed'])
        shared_mem = self.__init_shared_mem(
            params['Currency'], params['MCMC_Simulations'], calc_grad, quasi_seed)
        shared_mem.calc_stats, shared_mem.unpriced = self.calc_stats, self.unpriced

        self.all_tenors = utils.update_tenors(self.base_date, self.all_factors)
        self.carry_fx_quotes(shared_mem, base_date)

        return shared_mem

    def book_value(self):
        """The book's value: each structure and deal at the root summed, one the run could not
        value skipped and counted, never summed."""
        root = self.netting_sets
        return sum(x.Calc_res['Value'].item() for x in [s.obj for s in root.sub_structures] +
                   root.dependencies if 'Value' in x.Calc_res and x.Instrument not in self.unpriced)

    def correlation_bump(self, params, width):
        """Every quanto, compo or mid-curve correlation a priced deal read, as a CENTRAL CRN bump of
        the marked value: the book is re-compiled and re-valued once each side on the job's own
        draws, so the difference is the bump and nothing else.

        `Correlation` is a `DimensionLessFactor` - it mints no leaf, so this delta has no tape to
        come off and the alternative to a bump is reporting zero for a number the engine has. The
        marked market is put back and re-read before the report, which is what leaves the row's
        displayed value the desk's own.
        """
        named = {id(value): key for key, value in self.all_factors.items()}
        wanted, rows, market = set(), {}, self.config.params['Price Factors']
        stack = [self.netting_sets]
        while stack:
            node = stack.pop()
            stack.extend(node.sub_structures)
            # a container's own block too: a swaption prices its legs and reads its correlation itself
            for deal in [node.obj] + node.dependencies:
                wanted.update(named[id(deal.Factor_dep[key])] for key in
                              ('QuantoImpliedCorrelation', 'CompoImpliedCorrelation', 'Mid_Curve_Correlation')
                              if id((deal.Factor_dep or {}).get(key)) in named)
        for factor in sorted(wanted, key=utils.check_tuple_name):
            marked = market[utils.check_tuple_name(factor)]
            base, sides, keep = marked['Value'], [], self.netting_sets
            # BOTH sides have to fit inside [-1, 1] or the central difference is a half-width lie
            h = min(width, 1.0 - abs(base))
            if h <= 0.0:
                continue
            try:
                for side in (h, -h):
                    marked['Value'] = base + side
                    shared = self.update_factors(dict(params, Greeks='No'), self.base_date)
                    self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
                    self.set_deal_structures(self.config.deals['Deals']['Children'],
                                             self.netting_sets, shared.one, deal_level_mtm=True)
                    self.netting_sets.resolve_structure(shared, self.time_grid)
                    sides.append(self.book_value())
            finally:
                marked['Value'], self.netting_sets = base, keep
            rows[utils.check_scope_name(factor)] = (h, (sides[0] - sides[1]) / (2.0 * h))
        if rows:
            self.update_factors(params, self.base_date)
        return rows

    def update_time_grid(self, base_date, day=None):
        """The grid of the one date valued, `day`, the base date where None."""
        day = base_date if day is None else day
        self.time_grid = utils.TimeGrid({day}, {day}, {day})
        self.base_date = base_date
        self.time_grid.set_base_date(base_date)
        # the one date IS the reporting date - a boundary registration reads report_index to
        # know the grid its counterfactual lands on, and reads its absence as "not reportable"
        self.time_grid.set_report_dates(base_date, {day})

    def __init_shared_mem(self, reporting_currency, mcmc_sim, calc_greeks, quasi_seed):
        # set BOTH ways every run - the switch is process-global
        torch.use_deterministic_algorithms(
            self.params['Deterministic_Kernels'] == 'Yes', warn_only=True)

        base_currency = utils.Factor(
            'FxRate', (self.config.params['System Parameters']['Base_Currency'],))

        all_vars_concat = None
        if calc_greeks:
            all_vars_concat = [x for x in self.static_var.items() if x[0] != base_currency]
            self.make_factor_index(list(self.static_var.items()))

        shared_mem = self.state(
            self.static_var, torch.ones([1, 1], dtype=self.dtype, device=self.device),
            mcmc_sim, get_fxrate_factor(utils.check_rate_name(reporting_currency), self.static_factors, {}),
            all_vars_concat, self.params['Greeks'] == 'All', quasi_seed)
        shared_mem.recompute_inner_mc = self.params.get('Recompute_Inner_MC', 'No') == 'Yes'
        # the SMOOTH estimator, declared on the calculations valuing as this one does; `execute`
        # has completed the block, so the key is present and the read direct
        shared_mem.branch_and_weight = self.params['Branch_And_Weight'] == 'Yes'
        # the reserve line a calibration WROTE on its factor, which nothing on the tensor side
        # carries: `pricing.skew_reserve` composes it with the portfolio's own two derivatives
        shared_mem.reserve_line = {
            key: {name: factor.declared[name] for name in utils.LogVar2FJ.RESERVE_LINE}
            for key, factor in self.static_factors.items()
            if getattr(factor, 'declared', {}).get('Skew_Gradient')}
        # a PER-DEAL reserve needs each deal's own value still on the tape, and nothing else here
        # does - so a document carrying no reserve line pays nothing for it
        shared_mem.keep_tensor = bool(shared_mem.reserve_line) and calc_greeks is not None
        return shared_mem

    def report(self):

        def check_prices(n, parent):

            def format_row(deal, data, val, greeks):
                data['Deal Currency'] = (deal.Factor_dep or {}).get(
                    'Local_Currency', deal.Instrument.field.get('Currency', self.params['Currency']))
                try:
                    data['Ref_MTM'] = float(deal.Instrument.field.get('MtM') or 0.0)
                except ValueError:
                    data['Ref_MTM'] = 0.0
                for k, v in val.items():
                    if k.startswith('Greeks'):
                        greeks.setdefault(k, []).append(
                            self.gradients_as_df(v, header=deal.Instrument.field.get('Reference'), display_val=True))
                    elif k == 'Value':
                        data[k] = v.item()
                    elif k == 'Skew_Reserve':
                        data[k] = v

            block = []
            greeks = {}

            if 'Greeks_First' in n.obj.Calc_res:
                format_row(n.obj, dict(parent), n.obj.Calc_res, greeks)

            for sub_struct in n.sub_structures:
                data = dict(parent + [(field, sub_struct.obj.Instrument.field.get(field) or 'Root')
                                      for field in ['Reference', 'Object']])
                format_row(sub_struct.obj, data, sub_struct.obj.Calc_res, greeks)
                block.append(data)
                sub_block, sub_greeks = check_prices(
                    sub_struct, [('Parent', data['Reference'])])
                block.extend(sub_block)
                # aggregate the sub structure greeks
                for k, v in sub_greeks.items():
                    greeks.setdefault(k, []).extend(v)

            valuations = [deal.Calc_res for deal in n.dependencies]
            for deal, val in zip(n.dependencies, valuations):
                data = dict(parent + [(field, deal.Instrument.field.get(field) or '?')
                                      for field in ['Reference', 'Object']])
                format_row(deal, data, val, greeks)
                block.append(data)

            return block, greeks

        self.output = {}
        mtm, greeks = check_prices(
            self.netting_sets, [('Parent', self.netting_sets.obj.Instrument.field.get('Reference'))])

        data = dict(
            [(field, self.netting_sets.obj.Instrument.field.get(field, 'Root')) for field in ['Reference', 'Object']])
        data['Value'] = self.book_value()
        # the forward-skew reserve is the PORTFOLIO's, as the gradient it is composed from is, so it
        # sits on the row that carries the portfolio's value
        if 'Skew_Reserve' in self.netting_sets.obj.Calc_res:
            data['Skew_Reserve'] = self.netting_sets.obj.Calc_res['Skew_Reserve']
        mtm.insert(0, data)

        self.output['mtm'] = pd.DataFrame(mtm)
        for greek_name, greek_val in greeks.items():
            if greek_name == 'Greeks_Second':
                summary = summed_greeks(greek_val, [0, 1, 2, 3, 4])
            elif greek_name == 'Greeks_First':
                summary = summed_greeks(greek_val, 0)
            else:
                raise Exception('Unknown Greek requested', greek_name)
            self.output.setdefault(greek_name, summary)

        if self.correlation_deltas:
            self.output['Correlation_Bump'] = pd.DataFrame(
                [{'Rate': name, 'Bump': width, 'Gradient': value,
                  'Source': 'CRN bump of the marked correlation - NOT ON THE TAPE'}
                 for name, (width, value) in self.correlation_deltas.items()]).set_index('Rate')

        return self.output

    def prepare_revalue(self, params):
        """Compile factors, time grid and deal structures once for repeated `revalue` passes after
        mutating `bind='value'` deal fields (`schema.value_bound`)."""
        params = declared_defaults(type(self), params)
        base_date = pd.Timestamp(params['Run_Date'])
        self.params = params
        shared_mem = self.update_factors(params, base_date)
        logging.root.name = self.config.deals['Attributes'].get('Reference', self.config.file_ref)
        guarded = {utils.check_scope_name(key): factor.declared['On_Guard']
                   for key, factor in self.static_factors.items()
                   if getattr(factor, 'declared', {}).get('On_Guard')}
        if guarded:
            self.calc_stats['On_Guard'] = guarded
        self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
        self.set_deal_structures(
            self.config.deals['Deals']['Children'], self.netting_sets, shared_mem.one, deal_level_mtm=True)
        ns_obj = self.netting_sets.obj
        if ns_obj.Instrument.field.get('Reference') is None:
            ns_obj.Instrument.field['Reference'] = self.config.deals['Attributes'].get(
                'Reference', self.config.file_ref)
        return shared_mem

    def revalue(self, shared_mem):
        """Re-price the compiled netting sets against `shared_mem` without recompiling factors or
        deal dependencies: MTM only, returning the same `{Netting, Stats, Results}` dict as
        `execute`."""
        for node in ([self.netting_sets.obj] +
                     [s.obj for s in self.netting_sets.structures()] +
                     list(self.netting_sets.deals())):
            if node.Calc_res is not None:
                node.Calc_res.clear()
        shared_mem.boundary_sets.clear()
        self.netting_sets.resolve_structure(shared_mem, self.time_grid)
        return {'Netting': self.netting_sets, 'Stats': self.calc_stats, 'Results': self.report()}

    def execute(self, params):
        # the declaration is the single source of an omitted field's default
        params = declared_defaults(type(self), params)
        base_date = pd.Timestamp(params['Run_Date'])
        self.params = params
        shared_mem = self.update_factors(params, base_date)
        logging.root.name = self.config.deals['Attributes'].get('Reference', self.config.file_ref)
        # a mark carries the flag its own factors were written with: a parameter the box holds
        # is not a fitted one, and the reading it feeds inherits that
        guarded = {utils.check_scope_name(key): factor.declared['On_Guard']
                   for key, factor in self.static_factors.items()
                   if getattr(factor, 'declared', {}).get('On_Guard')}
        if guarded:
            self.calc_stats['On_Guard'] = guarded
        self.calc_stats['Deal_Setup_Time'] = time.monotonic()
        self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
        self.set_deal_structures(
            self.config.deals['Deals']['Children'], self.netting_sets, shared_mem.one, deal_level_mtm=True)

        self.calc_stats['Deal_Setup_Time'] = time.monotonic() - self.calc_stats['Deal_Setup_Time']
        self.calc_stats['Graph_Setup_Time'] = time.monotonic()

        # now ask the netting set to construct each deal - no looping required (just 1 timepoint)
        mtm = self.netting_sets.resolve_structure(shared_mem, self.time_grid)
        self.calc_stats['Graph_Setup_Time'] = time.monotonic() - self.calc_stats['Graph_Setup_Time']
        ns_obj = self.netting_sets.obj
        if ns_obj.Instrument.field.get('Reference') is None:
            ns_obj.Instrument.field['Reference'] = self.config.deals['Attributes'].get(
                'Reference', self.config.file_ref)

        if shared_mem.calc_greeks is not None:
            self.calc_stats['Greek_Execution_Time'] = time.monotonic()
            # each deal's own boundary terms, for the per-deal reserve alone
            by_deal = {} if shared_mem.keep_tensor else None
            if shared_mem.boundary_sets:
                if shared_mem.gamma:
                    raise utils.SecondOrderRefused(
                        "Greeks: 'All' is refused - these deals take a decision on simulated "
                        'state and registered a boundary correction: {}. That correction is what '
                        'makes their FIRST derivative right, and it is (gap - gap.detach()) times '
                        'a DETACHED coefficient - differentiate it a second time and the '
                        'coefficient cannot move, so what comes back is the smooth part of the '
                        'second derivative with the density-derivative term silently missing: a '
                        'plausible wrong gamma rather than a failure. The honest route for these '
                        'is to bump the ADJOINT under common random numbers - re-run '
                        "Greeks: 'First' on ONE seed at S+h and S-h and difference the reported "
                        "delta. Ask for 'All' on a portfolio without them.".format(
                            ', '.join(sorted({str(b.deal) for b in shared_mem.boundary_sets}))))
                # the portfolio value IS the objective - one scenario, whose mean is the reported
                # number. Worth zero forward, so only the tape gains a term
                correction = pricing.boundary_correction(
                    shared_mem, lambda value: value.sum(axis=0), mtm,
                    float(params.get('Boundary_AAD_Bandwidth', 0.01)), by_deal)
                if correction is not None:
                    mtm = mtm + correction
            pricing.greeks(shared_mem, ns_obj, mtm)
            self.calc_stats['Greek_Execution_Time'] = time.monotonic() - self.calc_stats['Greek_Execution_Time']
            if shared_mem.keep_tensor:
                started = time.monotonic()
                pricing.deal_reserves(shared_mem, self.netting_sets.deals(), by_deal)
                self.calc_stats['Deal_Reserve_Time'] = time.monotonic() - started

        # the quanto correlation delta, which no leaf carries. `Greeks: 'All'` is excluded because
        # the second-order report labels its axes off the first-order index
        if params['Greeks'] == 'First' and float(params['Correlation_Bump']) > 0.0:
            self.correlation_deltas = self.correlation_bump(
                params, float(params['Correlation_Bump']))
            for name, (width, delta) in self.correlation_deltas.items():
                ns_obj.Calc_res['Greeks_First'][name] = np.array([delta])
                self.gradient_index[name] = (np.zeros((1, 3), dtype=np.int64), 1)

        return {'Netting': self.netting_sets, 'Stats': self.calc_stats, 'Results': self.report()}


class Diary(BaseValuation):
    """The diary - every payment, fixing and expiry the book's own compile announces, as JSON rows.

    THE COMPILE'S SCHEDULE RE-EMITTED. The deals are constructed and their schedules bound exactly
    as a valuation binds them and then READ rather than priced, reached by `utils.walk_schedules` -
    the one walk the binding itself takes - so the diary and the pricer cannot disagree about a
    payment: they are the same schedule. Nothing here learns about users, workflow or storage: a
    row names its deal's `Reference`, its `deal_path` and the `netting_set` it sits in, and
    `spine.diary` stamps the instrument booked at that path and its derived key.

    A NULL AMOUNT IS NEVER WRITTEN AS 0.0. A floating leg's amount is not determined until its
    resets fix, and a settlement file carrying 0.0 for one is an instruction to pay nothing - so the
    row says `determined: false`, and `export_settlements` refuses it by name rather than exporting
    a zero.
    """

    #: What a row announces. A `barrier` row is a monitoring date rather than a due thing: what the
    #: level did is read off the fixing that satisfies it, and a close never waits on one.
    PAYMENT, FIXING, EXPIRY, BARRIER = 'payment', 'fixing', 'expiry', 'barrier'

    #: What a deal the compile could not read announces. Not a due thing - a reading of the book
    #: that says the book could not be read - and a close is never legal while one stands.
    UNREADABLE = 'unreadable'

    #: What the diary reads of a job's `Calculation`: the day its schedules are read on and the
    #: currency its compile reports in. No other field of the block moves a row.
    READS = ('Base_Date', 'Currency')

    #: The book READ rather than valued: that row is how a reading refuses, so the compile skips an
    #: unreadable deal whatever `Exclude_Deals_With_Missing_Market_Data` says.
    valuation = False

    #: Where a row stands. The compile answers these three; `settled` is the record's own answer
    #: and is stamped by whoever holds the log.
    DUE, OBSERVED, EXPIRED = 'due', 'observed', 'expired'

    #: The legs that are not a schedule: a day the deal's declarations settle one payment on, and
    #: its last day.
    SETTLEMENT, EXPIRY_LEG = 'Settlement', 'Expiry'

    #: A physically settled option DELIVERS, and delivering is an act somebody takes - so its expiry
    #: vests a choice and the diary says so.
    PHYSICAL = 'Physical'
    ELECTION = 'election'

    def execute(self, params):
        """Every payment, fixing and expiry this job's deals carry, as rows naming each deal by its
        `Reference`, its positional `deal_path` and the netting set it sits in, unsorted:
        `BaseValuation.execute`'s compile half, READ rather than priced.

        The loaded tree is walked once and each leaf read off what the compile made of it, the
        compiled deal being the leaf itself or the deal its history resolved it to. A deal the
        compile LEFT OUT is judged as the compile judged it, as what its history made it, and is
        expired, announcing what a live one of that type announces - a knocked-out barrier its
        rebate - or unreadable, and announces why.
        """
        params = declared_defaults(type(self), self.judged(params))
        base_date = pd.Timestamp(params['Run_Date'])
        self.params = params
        shared = self.update_factors(params, base_date)
        self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
        self.set_deal_structures(self.config.deals['Deals']['Children'], self.netting_sets,
                                 shared.one, deal_level_mtm=True)
        rows, compiled = [], {held.Instrument.resolved_from or held.Instrument: held for held in itertools.chain(
            self.netting_sets.deals(), (structure.obj for structure in self.netting_sets.structures()))}
        options = self.config.params.get('Valuation Configuration', {})
        for path, netting_set, deal, until in self._leaves(self.config.deals['Deals']['Children']):
            if until is not None and until < base_date:
                continue
            held = compiled.get(deal)
            # a deal carrying the compile's verdict is read by it, which resolving again could raise
            became = deal if held is not None or hasattr(deal, 'unpriced_because') else (
                deal.with_fixings(self.all_factors, base_date).resolve_history(
                    self.all_factors, base_date, self.config.holidays, options))
            rows.extend(dict(row, deal_path=path, netting_set=netting_set) for row in (
                self._deal_rows(held.Instrument, held.Factor_dep, base_date,
                                held.Instrument.prints(self.all_factors, base_date)) if held is not None
                else self._dropped_rows(became) if self._expired(base_date, became)
                else [self._unreadable_row(base_date, deal)])
                # beneath a deal settling in its place, a child pays nothing and observes to its last day
                if until is None or row['kind'] in (self.FIXING, self.BARRIER, self.UNREADABLE)
                and (row['due_date'] or '') <= until.date().isoformat())
        return rows

    @staticmethod
    def _within(deal, netting_set):
        """The netting set a deal's children sit in: its own `Reference` where it is one."""
        return deal.field.get('Reference') if deal.field.get('Object') == 'NettingCollateralSet' \
            else netting_set

    @classmethod
    def _leaves(cls, children, netting_set=None, path=(), until=None):
        """Every LEAF deal of a compiled config's tree, as `(deal path, netting set, deal, until)`,
        the set the `Reference` of the one it sits in and None outside one. A container is its
        structure and carries no schedule of its own, unless it settles in its children's place
        (`Deal.settles_children`): then it is read too, and `until`, its last day, rides beneath it."""
        for position, node in enumerate(children):
            deal, at = node.get('Instrument'), path + (position,)
            if schema.ignored(node) or not isinstance(deal, Deal):
                continue
            if not node.get('Children') or deal.settles_children:
                yield '/'.join(map(str, at)), netting_set, deal, until
            if node.get('Children'):
                yield from cls._leaves(node['Children'], cls._within(deal, netting_set), at, max(
                    deal.get_reval_dates()) if deal.settles_children else until)

    def _expired(self, base_date, deal):
        """Whether the compile left this deal out because it has EXPIRED - its last date behind the
        base date, or the compile's own verdict, `utils.InstrumentExpired` - the engine's own
        expiry answer, and the only one used."""
        return isinstance(getattr(deal, 'unpriced_because', None), utils.InstrumentExpired) or (
            DealStructure.calc_time_dependency(base_date, deal, self.time_grid) is None)

    @classmethod
    def _dropped_rows(cls, deal):
        """What a deal the compile dropped as EXPIRED still announces: its expiry, and the fixing
        and the last settlement its type declares.

        An option whose expiry is already behind the base date is exactly the deal a catch-up rule
        exists for - one that fell due and nobody cleared - and the declared rows are field reads
        that need no schedule, so the expired branch says what the live one last said.
        """
        fields = deal.field
        terms = schema.OBSERVES.get(fields.get('Object'))
        reference = fields.get('Reference')
        rows = [cls._expiry_row(deal, cls.EXPIRED)]
        rows.extend(cls._expiry_fixing(fields, terms, index_named(fields, terms, deal.base_currency),
                                       reference, rows))
        settled = cls._settled_rows(fields, type(deal), reference)
        last = max((row['due_date'] for row in settled), default=None)
        rows.extend(row for row in settled if row['due_date'] == last)
        return rows

    def _unreadable_row(self, base_date, deal):
        """The one row a deal the compile COULD NOT READ leaves: what the engine said.

        A deal skipped for a price factor the market data has no block for has no schedule, no
        expiry and, without this, no trace at all - and a close check answering `legal` on a book
        it could not read is a clean bill nobody earned. The dependency build is asked once more,
        for this deal alone, so the row carries the engine's own sentence rather than a paraphrase
        of it.
        """
        try:
            deal.calc_dependencies(base_date, self.static_factors, self.stoch_factors,
                                   self.all_factors, self.all_tenors, self.time_grid,
                                   self.config.holidays)
            said = 'the compile left this deal out and reading it again raised nothing'
        except Exception as error:
            said = '{}'.format(error)
        return self._row(self.UNREADABLE, deal.field.get('Reference'), None, 0, None,
                         state=self.UNREADABLE, reason='{} ({}): {}'.format(
                             deal.field.get('Reference'), deal.field.get('Object'), said))

    @classmethod
    def _deal_rows(cls, deal, compiled, base_date, level):
        """One deal's whole diary: its schedules, its monitoring table at `level(day)`, the deal's
        print that day (`Deal.prints`), the payments its declarations settle, and its expiry. A
        holding of a list is read to its `Investment_Horizon`, where it is closed out at a value the
        market decides, the `Settlement` leg."""
        fields = deal.field
        terms = schema.OBSERVES.get(fields.get('Object'))
        reference = fields.get('Reference')
        indices = index_named(fields, terms, deal.base_currency)
        settlement = deal.get_settlement_currencies()
        # a type declaring its observation table fixes on that table's days, which a print fills: a
        # reset schedule it compiles off the table on any other day is a coupon's or a settlement's
        table = fields.get(terms.table) if terms is not None and terms.table else None
        days = {pd.Timestamp(row[0] if isinstance(row, (list, tuple)) else row).date().isoformat()
                for row in table} if table else None
        rows, resets = [], []
        for leg, schedule in walk_schedules(compiled):
            currency = cls._currency(fields, settlement)
            if isinstance(schedule, TensorCashFlows):
                rows.extend(cls._payment_rows(schedule, cls._compiled_at(compiled, leg), leg,
                                              base_date, currency, reference))
                if schedule.Resets is not None:
                    rows.extend(cls._fixing_rows(schedule.Resets, leg + '.Resets', base_date,
                                                 indices, reference))
            elif isinstance(schedule, TensorResets):
                resets.append(cls._fixing_rows(schedule, leg, base_date, indices, reference))
        # one rate on one day is one fixing: where two reset schedules observe it - a pricer's grid
        # over its fixing and settlement days beside its fixings alone - the fewer days lists it
        listed = set()
        for observed in sorted(resets, key=len):
            rows.extend(row for row in observed if (days is None or row['due_date'] in days)
                        and (row['index'], row['due_date']) not in listed)
            listed.update((row['index'], row['due_date']) for row in observed if row['index'])
        rows.extend(cls._barrier_rows(fields, terms, indices, reference, level))
        rows.extend(cls._expiry_fixing(fields, terms, indices, reference, rows))
        rows.extend(cls._settled_rows(fields, type(deal), reference, since=base_date))
        horizon = compiled.get('Investment_Horizon') if isinstance(compiled, dict) else None
        if horizon is not None:
            end = (base_date + pd.Timedelta(days=int(horizon))).date().isoformat()
            rows = [row for row in rows if row['due_date'] <= end] + [cls._row(
                cls.PAYMENT, reference, cls.SETTLEMENT, 0, end, currency=cls._currency(fields, settlement))]
        rows.append(cls._expiry_row(deal, cls.DUE))
        return rows

    @classmethod
    def _payment_rows(cls, schedule, compiled, leg, base_date, currency, reference):
        """A leg's PAYMENTS - one per pay day, not one per schedule row.

        The amount is `pricing.fixed_payments`', the line the pricer discounts: the rate coupon and
        the fixed amount of every row sharing that day, summed, compounded where the leg's terms
        compound. A plain floating interest coupon whose resets are all known (`Scenario == -1`) is
        determined from those resets; any other schedule carrying resets stays undetermined.
        """
        rows = schedule.schedule
        days, index, counts = np.unique(rows[:, CASHFLOW_INDEX_Pay_Day], return_index=True,
                                        return_counts=True)
        if schedule.Resets is None:
            amounts = fixed_payments(
                rows[:, CASHFLOW_INDEX_FixedRate] * rows[:, CASHFLOW_INDEX_Year_Frac],
                rows[:, CASHFLOW_INDEX_Nominal], rows[:, CASHFLOW_INDEX_FixedAmt], index, counts,
                bool(compiled.get('Compounding', False)))
            return [cls._row(cls.PAYMENT, reference, leg, position,
                             base_date + pd.Timedelta(days=int(day)), currency=currency,
                             notional=float(rows[index[position], CASHFLOW_INDEX_Nominal]),
                             amount=float(amounts[position]), determined=True)
                    for position, day in enumerate(days)]

        plain_float = (
            'Forward' in compiled and compiled.get('Model') is None
            and not compiled.get('Compounding', False)
            and not compiled.get('Discounted', False)
            and compiled.get('CompoundingMethod', 'None') == 'None'
            and not (isinstance(compiled.get('Properties'), np.ndarray)
                     and compiled['Properties'].any()))
        resets_arr = schedule.Resets.schedule
        unstated = getattr(schedule.Resets, 'unstated', ())
        out = []
        for position, day in enumerate(days):
            start, count = int(index[position]), int(counts[position])
            det, total = plain_float, 0.0
            if det:
                for k in range(start, start + count):
                    if rows[k, utils.CASHFLOW_INDEX_FXResetDate] != 0.0:
                        det = False
                        break
                    r_cnt, r_ofs = int(schedule.offsets[k, 0]), int(schedule.offsets[k, 1])
                    if r_cnt <= 0 or any(idx in unstated for idx in range(r_ofs, r_ofs + r_cnt)):
                        det = False
                        break
                    r_slice = resets_arr[r_ofs:r_ofs + r_cnt]
                    if not (r_slice[:, utils.RESET_INDEX_Scenario] == -1).all():
                        det = False
                        break
                    rate = float(np.sum(r_slice[:, utils.RESET_INDEX_Weight] *
                                        r_slice[:, utils.RESET_INDEX_Value]))
                    total += (float(rows[k, CASHFLOW_INDEX_Nominal]) *
                              (rate + float(rows[k, CASHFLOW_INDEX_FixedRate])) *
                              float(rows[k, CASHFLOW_INDEX_Year_Frac]) +
                              float(rows[k, CASHFLOW_INDEX_FixedAmt]))
            out.append(cls._row(
                cls.PAYMENT, reference, leg, position,
                base_date + pd.Timedelta(days=int(day)), currency=currency,
                notional=float(rows[start, CASHFLOW_INDEX_Nominal]),
                amount=float(total) if det else None, determined=det))
        return out

    @staticmethod
    def _compiled_at(compiled, leg):
        """The compiled block a leg's schedule sits in, which is where its `Compounding` flag is."""
        for step in leg.split('.')[:-1]:
            compiled = compiled[step] if isinstance(compiled, dict) else compiled[int(step)]
        return compiled if isinstance(compiled, dict) else {}

    @classmethod
    def _asked(cls, row, indices):
        """`row` once per index the deal names, `{index: power}`: under its own leg where it names
        one, under the leg spelt with each where a cross names two, so every row keeps a key of its
        own. The level a row carries is its index's only where that index is the level itself."""
        if len(indices) < 2 and all(power > 0 for power in indices.values()):
            return [dict(row, index=next(iter(indices), None))]
        return [dict(row, index=index, observed=None, state=cls.DUE,
                     leg=row['leg'] if len(indices) == 1 else '{}.{}'.format(row['leg'], index))
                for index in indices]

    @classmethod
    def _fixing_rows(cls, resets, leg, base_date, indices, reference):
        """A reset schedule's observations, each one already fixed where its value is on the row."""
        rows = []
        for position, row in enumerate(resets.schedule):
            observed = float(row[RESET_INDEX_Value])
            due = base_date + pd.Timedelta(days=int(row[RESET_INDEX_Reset_Day]))
            rows.extend(cls._asked(cls._row(cls.FIXING, reference, leg, position, due,
                                            observed=observed or None,
                                            state=cls.OBSERVED if observed else cls.DUE), indices))
        return rows

    @classmethod
    def _barrier_rows(cls, fields, terms, indices, reference, level):
        """The deal's own monitoring table: each date and the level it fixed at, `level(date)` for
        a row that is a date alone and the close a row states beside its date otherwise (an
        autocall's `Price_Fixing`), a 0.0 placeholder read unfixed as the fixing rows read it. Only
        a table its type declares `monitors` has barrier days - one it averages or settles off has
        none."""
        if terms is None or not terms.monitors:
            return []
        rows = []
        for position, row in enumerate(fields.get(terms.table) or []):
            date, observed = (row[0], float(row[1]) if row[1] else None) if isinstance(
                row, (list, tuple)) else (row, level(row))
            rows.extend(cls._asked(cls._row(
                cls.BARRIER, reference, terms.table, position, date, observed=observed or None,
                state=cls.OBSERVED if observed else cls.DUE), indices))
        return rows

    @classmethod
    def _settled_rows(cls, fields, deal_type, reference, since=None):
        """The payments a deal's own declarations settle (`schema.declared_settlements`): one per
        `Cash` on every date a field or a table's column marks from `since` on - one behind the base
        date paid, as a schedule's paid row is dropped - in the currency it names, a blank one the
        deal's own `Currency`, and at the amount its terms state.

        `get_settlement_currencies()` is the reval-date accumulator - a barrier registers its
        monitoring days in it - so it is not a payment ladder and is never read as one. AN OPTION'S
        PAYOFF IS NOT IN A FIELD (`Units` times an intrinsic nobody has fixed), so its row is due
        with `amount: null`: the money still moves, and a close waits for the transition that moved
        it. A day settling one payment is the `Settlement` leg; one settling several names each by
        its amount.
        """
        declared, rows = declared_settlements(deal_type), []
        for key, column, cash, position, day in settlement_days(fields, declared):
            legs = sum(other[:2] == (key, column) for other in declared)
            if day is None or since is not None and pd.Timestamp(day) < since:
                continue
            stated = fields.get(cash.amount) if cash.amount else None
            amount = None if stated is None else cash.sign * float(stated)
            rows.append(cls._row(cls.PAYMENT, reference, cls.SETTLEMENT if legs == 1
                                 else cash.amount or cash.currency, position, day,
                                 currency=fields.get(cash.currency) or fields.get('Currency'),
                                 amount=amount, determined=amount is not None))
        return rows

    @classmethod
    def _expiry_fixing(cls, fields, terms, indices, reference, rows):
        """The observation a deal's EXPIRY needs, where the compile builds no reset schedule for it.

        A European option's payoff is its underlying's print on the expiry day, and nothing in the
        compiled tree announces it - so a close after expiry would wait for nothing at all. A deal
        whose own schedules already announce a fixing on that day announces it once.
        """
        day = fields.get(terms.expires) if terms is not None and terms.expires else None
        if day is None or not indices:
            return []
        date = pd.Timestamp(day).date().isoformat()
        if any(row['kind'] == cls.FIXING and row['due_date'] == date for row in rows):
            return []
        return cls._asked(cls._row(cls.FIXING, reference, cls.EXPIRY_LEG, 0, day), indices)

    @classmethod
    def _expiry_row(cls, deal, state):
        """One row per deal at the last day it can pay, carrying what its expiry leaves to an actor:
        `election` where the terms vest a choice, and null where a fixing determines the payoff."""
        fields = deal.field
        terms = schema.OBSERVES.get(fields.get('Object'))
        dates = deal.get_reval_dates()
        elects = terms is not None and terms.elects and fields.get(terms.elects) == cls.PHYSICAL
        return cls._row(cls.EXPIRY, fields.get('Reference'), cls.EXPIRY_LEG, 0,
                        max(dates) if dates else None, needs=cls.ELECTION if elects else None,
                        state=state)

    @classmethod
    def _row(cls, kind, reference, leg, position, due, **named):
        """One diary row: every declared field present, its deal named by its `reference`."""
        date = None if due is None else pd.Timestamp(due).date().isoformat()
        row = {'reference': reference, 'leg': leg, 'schedule_index': position, 'kind': kind,
               'currency': None, 'amount': None, 'determined': False, 'notional': None,
               'index': None, 'source': None, 'observed': None, 'needs': None, 'reason': None,
               'state': cls.DUE, 'due_date': date}
        row.update(named)
        return row

    @staticmethod
    def _currency(fields, settlement):
        """The currency a deal settles in: its OWN field, else the one currency its reval dates
        hold.

        Never a guess at which currency's date set carries the day: a two-currency deal's legs share
        a maturity, so that guess labels one leg with the other's currency and a settlement file
        nets the two. A deal whose legs really do settle apart is a container whose children are
        the legs, and each child names its own.
        """
        currency = fields.get('Currency')
        if isinstance(currency, str) and currency:
            return currency
        return next(iter(settlement)) if len(settlement) == 1 else None


class Scenario_State(Base_Reval_State):
    """A base valuation's state over a batch of given markets: each pass the values its
    calculation supplies per leaf of a simulated factor (`t_Supplied`), which the factors'
    processes publish (`t_Scenario_Buffer`), one path a scenario."""

    def __init__(self, *args, **kwargs):
        super(Scenario_State, self).__init__(*args, **kwargs)
        self.t_Supplied = {}
        self.t_Scenario_Buffer = {}

    def reset(self, supplied, scenarios):
        """A pass of `scenarios` markets, `supplied` the value of each simulated leaf on each,
        the last pass's memo, published paths and decisions cleared."""
        self.resize(scenarios)
        self.t_Supplied = supplied
        self.t_Scenario_Buffer.clear()
        self.t_Buffer.clear()
        self.boundary_sets.clear()

    @property
    def drawing_batch(self):
        """One: a pass is one path on many markets, each drawing what its base valuation draws."""
        return 1


class ScenarioValuation(BaseValuation):
    """The book valued on one date against each of a batch of given markets: a base valuation
    whose scenarios are data, which `SIMM` fills from its moves.

    A scenario is the price factors it states over the job's own, `{name: block}`. Where there are
    scenarios, every factor whose type carries a scenario axis (`SuppliedValuesModel.factor_types`)
    but the base currency's price is simulated, a process publishing its value on each scenario of
    a pass, one path a scenario; the rest are static, and a scenario stating one of those - a
    model's parameters - is priced in a pass of its own, the factor written into its leaf and put
    back. With none it compiles and prices as a base valuation does. One pass of reset, generate and
    `resolve_structure` values every deal on every scenario of the pass as a base valuation of that
    market does, a Monte Carlo deal's inner paths the canonical block broadcast over them; the
    deals are aged to `Valuation_Date` as a credit Monte Carlo ages them to a later grid point.
    """
    documentation = ('Calculations', [
        'This values the portfolio on one date against each of a batch of given markets, every',
        'scenario a market as a base valuation reads one, priced together in one pass of the engine.',
        '',
        'The inputs are:',
        '',
        '- **Currency** of the output.',
        '- **Base Date** of the market data, and **Valuation Date** the date the deals are valued on:',
        '  the base date where blank, a later one aging every deal to it',
        '- **Scenarios** the markets, each the price factors it states over the job\'s own, keyed',
        '  by the names the market holds them under, a key it holds none under refused; a curve, a',
        '  spot, a survival, inflation or forward curve, a basis and a vol surface or space carry',
        '  one value a scenario, and a scenario stating a model\'s parameters is priced alone.',
        '  Each is read on the nodes the market\'s own stands on: a curve at its tenors, a',
        '  delta-quoted surface solved on the market surface\'s log-moneyness grid, and any other',
        '  factor stated on other nodes refused, as a scenario moving a correlation is',
        '- **Batch Size** the scenarios priced in one pass, as many as half the device\'s free memory',
        '  holds where 0',
        '- **MCMC Simulations**, **Quasi Seed**, **Deterministic Kernels** and **Branch And Weight**',
        '  as a base valuation reads them, every scenario drawing the same inner paths',
        '',
        'The output `mtm` holds each deal\'s and each structure\'s value on the job\'s own market and',
        'on each scenario, one column a scenario.'
    ])

    #: `MCMC_Simulations`, declared once for the calculations valuing on given markets.
    MCMC_SIMULATIONS = F('MCMC_Simulations', 'Integer', default=1 << 14,
                         description='Inner Monte Carlo paths of each pricing, as a BaseValuation '
                                     'reads them')
    #: `Batch_Size`, declared once for the calculations valuing on given markets.
    BATCH_SIZE = F('Batch_Size', 'Integer', default=0,
                   description='Scenarios priced in one pass, as many as half the device\'s free '
                               'memory holds where 0')
    state = Scenario_State

    fields = [
        F('Base_Date', 'Date', shown='',
          description='The day the run values the book at, every date in it measured from this '
                      'one'),
        F('Currency', 'Text',
          description='The currency every value the run reports is converted into'),
        F('Valuation_Date', 'Date', default='',
          description='The date the deals are valued on, each scenario a market there; the base '
                      'date where blank'),
        F('Scenarios', 'Container', default=[],
          description='The markets valued, each the price factors it states over the job\'s own, '
                      'by name'),
        BATCH_SIZE,
        MCMC_SIMULATIONS,
        Calculation.QUASI_SEED,
        Calculation.DETERMINISTIC_KERNELS,
        F('Greeks', 'Text', default='No', values=['All', 'First', 'No'],
          description='First values on the tape, each deal\'s result block keeping its value on '
                      'every scenario as the tensor a reader differentiates, All to second order'),
        BaseValuation.BRANCH_AND_WEIGHT
    ]

    def __init__(self, config, **kwargs):
        super(ScenarioValuation, self).__init__(config, **kwargs)
        #: the device memory a scenario took in the first pass priced, in bytes
        self.scenario_bytes = None

    @classmethod
    def run(cls, context, overrides=None, prec=torch.float64):
        """Values `context`'s book on its market and on each scenario on the device
        `utils.calculation_device` picks, at `prec`, its block completed and judged by
        `parameters`: `(calculation, output)`."""
        calc = cls(context, device=utils.calculation_device(), prec=prec)
        return calc, calc.execute(cls.parameters(context, overrides))

    def update_time_grid(self, base_date, day=None):
        """The grid of `Valuation_Date`, the base date where blank."""
        super(ScenarioValuation, self).update_time_grid(
            base_date, self.params['Valuation_Date'] or None)

    def update_factors(self, params, base_date):
        """The book's price factors compiled as a base valuation compiles them, then, where there
        are scenarios, each whose type carries a scenario axis handed to a process publishing them,
        its compiled leaves the values it stands at, and the report currency and the FX quotes'
        carry read as the factors then stand. Where the leaves are differentiated each result block
        keeps its taped value (`tensor`)."""
        shared = super(ScenarioValuation, self).update_factors(params, base_date)
        # the base currency's price is identically one, as no model simulates it either
        one = utils.Factor('FxRate', (self.config.params['System Parameters']['Base_Currency'],))
        for key in [key for key in self.static_factors if key.type in
                    SuppliedValuesModel.factor_types and key != one] if params['Scenarios'] else []:
            process = self.stoch_factors[key] = SuppliedValuesModel(self.static_factors.pop(key), None)
            process.leaves = [leaf for leaf, _ in self.split(key, process.factor.current_value())]
            self.stoch_var.update((leaf, self.static_var.pop(leaf)) for leaf in process.leaves)
        self.all_factors = {**self.stoch_factors, **self.static_factors}
        shared.Report_Currency = get_fxrate_factor(
            utils.check_rate_name(params['Currency']), self.static_factors, self.stoch_factors)
        self.carry_fx_quotes(shared, base_date)
        shared.keep_tensor = shared.calc_greeks is not None
        return shared

    def nodes(self, structure=None):
        """`(parent reference, node)` for the root and every structure and deal beneath it,
        depth first, a structure before what it holds."""
        if structure is None:
            yield None, self.netting_sets.obj
            structure = self.netting_sets
        reference = structure.obj.Instrument.field.get('Reference')
        for sub in structure.sub_structures:
            yield reference, sub.obj
            yield from self.nodes(sub)
        for deal in structure.dependencies:
            yield reference, deal

    def passes(self, shared, scenarios):
        """`([[position]], [position])` - the passes `scenarios` are priced in: those stating no
        static factor `Batch_Size` at a time, or as many as half the device's free memory holds at
        what a scenario took in the first pass, and those stating one, each alone, a static factor
        taking one value a pass."""
        static = {utils.check_tuple_name(key) for key in self.static_factors}
        alone = [at for at, scenario in enumerate(scenarios) if static.intersection(scenario)]
        batched = sorted(set(range(len(scenarios))).difference(alone))
        budget = pricing.device_budget(shared) if shared.one.is_cuda else None
        size = max(1, self.params['Batch_Size'] or (
            int(budget // max(self.scenario_bytes or 0.0, 1.0)) if budget else len(batched)))
        self.calc_stats['Batch_Size'] = max(self.calc_stats.get('Batch_Size', 0), size)
        logging.debug('SCENARIO_BATCH %d scenarios %d a pass, %s bytes a scenario, budget %s',
                      len(batched), size, self.scenario_bytes, budget)
        return [batched[at:at + size] for at in range(0, len(batched), size)], alone

    def priced(self, shared, scenarios):
        """Every deal and structure valued on each of `scenarios` in one pass, its result block's
        `Value` one column a scenario: each simulated factor's process publishes its value on each,
        as the scenario states it or where it does not as its leaf stands, and a static factor the
        pass states is written into its leaf and put back after."""
        columns = [dict(self.leaves(scenario)) for scenario in scenarios]
        static = {key: value for column in columns for key, value in column.items()
                  if key in self.static_var}
        written = {key: self.static_var[key].detach().clone() for key in static}
        with torch.no_grad():
            for key, value in static.items():
                self.static_var[key].copy_(written[key].new_tensor(value))
        shared.reset({key: torch.stack([leaf.new_tensor(column[key]) if key in column else leaf
                                        for column in columns], dim=-1)
                      for key, leaf in self.stoch_var.items()}, len(scenarios))
        for _, node in self.nodes():
            node.Calc_res.clear()
        for process in self.stoch_factors.values():
            shared.t_Scenario_Buffer.update(process.generate(shared))
        # the first pass measures what a scenario takes, the peak from it on the run's own
        probe = shared.one.is_cuda and self.scenario_bytes is None
        if probe:
            held = torch.cuda.memory_allocated(shared.one.device)
            torch.cuda.reset_peak_memory_stats(shared.one.device)
        self.netting_sets.resolve_structure(shared, self.time_grid)
        if probe:
            self.scenario_bytes = (torch.cuda.max_memory_allocated(shared.one.device) - held) / len(
                scenarios)
        with torch.no_grad():
            for key, leaf in written.items():
                self.static_var[key].copy_(leaf)

    def execute(self, params):
        """Every deal's and structure's value on the job's market and on each of its `Scenarios`,
        the first priced alone to measure what a scenario takes."""
        params = self.params = declared_defaults(type(self), params)
        scenarios, market = params['Scenarios'], self.config.params['Price Factors']
        unknown = ['{} (scenario {})'.format(key, at) for at in range(len(scenarios))
                   for key in scenarios[at] if key not in market]
        if unknown:
            raise ValueError('ScenarioValuation: no price factor of the market is named {}'.format(
                ', '.join(unknown)))
        shared = self.update_factors(params, pd.Timestamp(params['Run_Date']))
        self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
        self.set_deal_structures(self.config.deals['Deals']['Children'], self.netting_sets,
                                 shared.one, deal_level_mtm=True)
        nodes = list(self.nodes())
        table = np.full((len(nodes), len(scenarios) + 1), np.nan)

        def recorded(columns, markets):
            self.priced(shared, markets)
            for row, (_, node) in enumerate(nodes):
                if 'Value' in node.Calc_res:
                    table[row, columns] = node.Calc_res['Value'].reshape(-1)

        recorded([0], [{}])
        batched, alone = self.passes(shared, scenarios)
        for chunk in batched + [[at] for at in alone]:
            recorded([at + 1 for at in chunk], [scenarios[at] for at in chunk])
        frame = pd.DataFrame([{'Parent': parent, 'Reference': node.Instrument.field.get('Reference'),
                               'Object': node.Instrument.field.get('Object', 'Root')}
                              for parent, node in nodes])
        frame = pd.concat([frame, pd.DataFrame(table, columns=['Value'] + list(range(len(scenarios))))],
                          axis=1)
        return {'Netting': self.netting_sets, 'Stats': self.calc_stats, 'Results': {'mtm': frame}}


class HedgeMonteCarlo(CreditMonteCarlo):
    documentation = ('Calculations', [
        'A specialisation of `CreditMonteCarlo` that runs the same scenario engine and harvests its',
        'marks into a hedging problem rather than exposure profiles: it hedges a book of liabilities,',
        'anything a credit exposure run can price, with commodity futures legs beside cash accounts',
        '([Model Limitations](../limitations.md)). Per simulation batch it builds a bundle of the trajectories the solver reads, with an',
        'on-demand inner Monte Carlo fork, off a runtime normalised from the `Hedging_Problem` block',
        '([JSON reference](../json/index.md#calculation)); the [Hedging](../hedging/overview.md) pages',
        'document the runtime, the bundle, the solvers and the benchmark tracks, and',
        '[Calc Lifecycle](../developer/calc_lifecycle.md) the fork.',
        '',
        '- `Execution_Mode: solve_hedge` streams the batches to the `Solver.Object` and returns its',
        "  value-function artifact, the greedy policy's verdict and the benchmark comparison and",
        '  ladder.',
        '- `Execution_Mode: simulate_only` pools the batches into one bundle and runs the no-trade',
        "  baseline; the result's `create_stepper()` drives the simulator a row at a time under any",
        '  explicit policy.',
        '',
        'A run returns the calculation and a `HedgeRuntimeExecutionResult`',
        '([API Overview](../api_overview.md)).',
    ])

    fields = [
        F('Base_Date', 'Date', shown='',
          description='The day the run values the book at, every date in it measured from this '
                      'one'),
        F('Currency', 'Text',
          description='The currency every value the run reports is converted into'),
        F('Time_Grid', 'Text', default='0d 1d(1d) 4m',
          description='The dates the run simulates and reports on, written as offsets from the '
                      'base date, each bracketed step repeating until the next offset'),
        F('Calendar', 'Text', default='',
          description='Holiday calendar naming the business day the roll and every law step on'),
        F('Simulation_Batches', 'Integer', default=1,
          description='Batches of Batch_Size paths simulated: simulate_only pools them into one '
                      'bundle, solve_hedge fits on every batch but the last and holds the last '
                      'out, so it simulates at least 2, and exactly 1 under DiffV2_Load_Value_Fn'),
        F('Batch_Size', 'Integer', default=1024,
          description='The scenarios simulated in one batch, even under `Antithetic`; smaller fits '
                      'in memory, larger runs quicker'),
        Calculation.RANDOM_SEED,
        Calculation.QUASI_SEED,
        Calculation.DETERMINISTIC_KERNELS,
        F('Tenor_Offset', 'Float', default=0.0,
          description='Years to shift every factor tenor by before the run'),
        F('MCMC_Simulations', 'Integer', default=2048,
          description='The inner paths a Monte Carlo pricer spends per outer scenario row'),
        F('NoModel', 'Text', default='Constant', values=['Constant', 'RiskNeutral'],
          description='How a factor with no model is read: Constant holds it at its value today, '
                      'RiskNeutral reads a static curve at each row as its forward from that row; '
                      'a spot or a price index with no model is constant under either'),
        F('Antithetic', 'Text', default='No', values=['Yes', 'No'],
          description="Yes pairs each batch's draws with their negatives, half as many normals "
                      'drawn and the number of paths unchanged'),
        F('Execution_Mode', 'Text', default='simulate_only',
          values=['simulate_only', 'solve_hedge'],
          description='`simulate_only` simulates the liability and its hedges into one bundle; '
                      '`solve_hedge` also fits the hedge on every batch but the last, held out'),
        F('Inner_Sub_Batch', 'Integer', default=0,
          description='Inner draws per outer path, a fork running Batch_Size x this samples at once'),
        F('Inner_Antithetic', 'Text', default='No', values=['Yes', 'No'],
          description='Mirror the inner Sobol draws as (z, -z) pairs - needs an even '
                      'Inner_Sub_Batch'),
        F('Inner_Draws', 'Text', default='sobol', values=['sobol', 'random'],
          description="How a fork's inner paths are drawn: scrambled Sobol points, or "
                      'pseudo-random normals'),
        F('Scenario_Factors', 'Container', default=[],
          description='Price factors no deal reaches but the scenario set must simulate, named '
                      'as `type.name` strings'),
        F('Observed_Scenario', 'Text', default='',
          description='Path to an npz of realized factor paths that replace the simulated draw, '
                      'each `<factor>,Filled_Rows` array marking the rows that column was '
                      'forward-filled on'),
        F('Hedging_Problem', 'Container', default={},
          description='The hedging problem itself - tradables, liabilities, objective, solver',
          parts=[
              F('History_Lookback_Business_Days', 'Integer', default=30,
                description='The last rows of Portfolio_State.Spot_Price_History prepended before '
                            'the first simulated row, the realized vol\'s lookback; none where no '
                            'history is declared'),
              F('Randomize_Initial_State', 'Text', default='No', values=['Yes', 'No'],
                description='Yes opens each batch on a burn-in from the calibrated start, the '
                            'spread of starting states the value label needs; No opens every batch '
                            'at the calibrated start'),
              F('Inner_Belief_Filter', 'Text', default='Yes', values=['Yes', 'No'],
                description='Publish a one-step filtered belief into the inner fork instead of '
                            'the privileged true-regime one-hot'),
              F('Tradable_Instruments', 'Container', default={},
                description='Deal blocks keyed by Object then by Reference'),
              F('Liabilities', 'Container', default={},
                description='Deal blocks keyed by Object then by Reference'),
              F('Portfolio_State', 'Container', default={},
                description='Opening positions, cash balances and posted margin; none when omitted',
                parts=[
                    F('Positions', 'Container', default={},
                      description='The opening book, whole contracts by hedge leg; flat when omitted'),
                    F('Cash_Balances', 'Container', default={},
                      description='Each cash account\'s opening balance in the calculation '
                                  'Currency; zero when omitted'),
                    F('Margin_Balances', 'Container', default={},
                      description='The margin each cash account has posted at the start, in the '
                                  'calculation Currency, read under futures accounting alone; zero '
                                  'when omitted'),
                    F('Spot_Price_History', 'Container', default={},
                      description='Realized `{Dates, Prices}` by CommodityPrice factor before the base date, '
                                  'the rolling features\' lookback, unread at a '
                                  'History_Lookback_Business_Days of 0; none when omitted'),
                ]),
              F('Objective', 'Container', shown={},
                description='The utility SHAPE and its parameters, dispatched on Object, which a '
                            'hedging problem may omit where it runs no solve',
                parts=[
                    F('Object', 'Text',
                      values=['AsymmetricUtility_Symlog', 'AsymmetricUtility_Huber',
                              'AsymmetricUtility_CARA', 'LogWealth'],
                      description='The utility shape the DP recursion works in; LogWealth is '
                                  'the per-step growth objective, reward log(W1/W0), reading the '
                                  'scale c only in its launch floor'),
                    F('Utility_Scale_Mode', 'Text', default='vol_scaled_notional',
                      values=['vol_scaled_notional', 'conditional_sim'],
                      description='How the utility scale c is derived from the book; '
                                  'conditional_sim measures a per-decision-step schedule off the '
                                  'warmup batch instead of one number'),
                    F('Utility_Scale_Explicit', 'Float', default=None,
                      description='Literal c in money, overriding the vol_scaled_notional formula, '
                                  'unread under conditional_sim'),
                    F('Utility_Scale_Floor_Frac', 'Float', default=0.05,
                      description='Floor of the conditional_sim schedule, as a fraction of its '
                                  'terminal entry; inert under every other scale mode'),
                    F('Reference_Mode', 'Text', default=None,
                      values=['Fixed', 'Running_Wealth'],
                      description='What a utility shape is applied to, TERMINAL wealth (when '
                                  "omitted) or the day's wealth increment, a per-step reward the "
                                  'DP sums; unread under LogWealth, whose reward is the increment'),
                    F('Reference_Wealth', 'Float', default=0.0,
                      description='The wealth in money a utility shape is measured against, '
                                  'x = (W - this) / c: the terminal wealth under Reference_Mode '
                                  'Fixed, each day\'s increment under Running_Wealth; unread under '
                                  'LogWealth'),
                    F('Huber_Aversion', 'Float', default=2.5,
                      description='Curvature of the quadratic loss arm, in units of c, read under '
                                  'AsymmetricUtility_Huber alone'),
                    F('Huber_Delta', 'Float', default=1.0,
                      description='Knee beyond which the loss arm goes linear, in units of c, read '
                                  'under AsymmetricUtility_Huber alone'),
                    F('Up_Aversion', 'Float', default=0.0,
                      description='Curvature of the quadratic GAIN arm, in units of c, 0 leaving '
                                  'gains exactly linear, read under AsymmetricUtility_Huber alone'),
                    F('Up_Knee', 'Float', default=0.15,
                      description='Knee beyond which the gain arm goes linear, in units of c, read '
                                  'under AsymmetricUtility_Huber alone'),
                    F('CARA_Gamma', 'Float', default=1.0,
                      description='Absolute risk aversion of u = (1-exp(-gamma x))/gamma, read '
                                  'under AsymmetricUtility_CARA alone')]),
              F('Evaluator', 'Container', shown={},
                description='The accounting, the hedge legs\' boxes and frictions, and the action universe',
                parts=[
                    F('Accounting_Mode', 'Text', default='futures',
                      values=['futures', 'cash_account'],
                      description='Whether a rebalance settles variation margin or moves cash'),
                    F('Cash_Instruments', 'Container', default=[],
                      description='The tradables that are cash accounts, every other being a hedge leg; '
                                  'when omitted every leg books to one unmarked money ledger'),
                    F('Position_Limits', 'Container',
                      description='Each hedge leg\'s `{Min_Position, Max_Position}` box, whole contracts'),
                    F('Transaction_Cost_Per_Unit', 'Float', default=0.0,
                      description='A flat fee in the calculation Currency per contract traded, '
                                  'beside the spread charge'),
                    F('Bid_Offer_Spread_Bps', 'Float', default=0.0,
                      description='Full quoted spread in bps on notional, half of it charged on each trade, '
                                  'of every leg `Bid_Offer_Spread_Per_Instrument` does not name'),
                    F('Bid_Offer_Spread_Per_Instrument', 'Container', default={},
                      description='A leg\'s own full quoted spread in bps, by hedge leg; none when omitted'),
                    F('Bid_Offer_Spread_Vol_Scale', 'Container', shown={},
                      description='Scales every spread by (vol / Ref_Vol) ** Beta at the step\'s vol, '
                                  'which a hedging problem may omit for spreads the vol leaves alone',
                      parts=[F('Ref_Vol', 'Float',
                                    description='The annualized vol a quoted spread holds at'),
                                  F('Beta', 'Float', default=0.0,
                                    description='The power of the vol ratio; 0 when omitted')]),
                    F('Calendar_Spread_Bps', 'Float', default=None,
                      description='Full spread bps of a calendar roll leg, half of it charged on a matched leg; setting it arms the '
                                  'matched-leg pricing everywhere'),
                    F('IM_Funding_Spread_Bps', 'Float', default=0.0,
                      description='Spread paid to fund initial margin; 0 switches the term off'),
                    F('IM_Vol_Multiplier', 'Float', default=0.0,
                      description='Initial margin as a multiple of notional at the reference vol'),
                    F('IM_Ref_Vol', 'Float', default=1.0,
                      description='Vol the margin multiplier is quoted at'),
                    F('Force_Flat_At_End', 'Text', default='Yes', values=['Yes', 'No'],
                      description='Close any residual book at the liability terminal'),
                    F('Total_Position_Abs_Limit', 'Float', default=0.0,
                      description='Cap on the absolute signed book total, the unit the position state '
                                  'measures the book in; 0 = uncapped'),
                    F('Max_Trade_Per_Step', 'Float', default=0.0,
                      description='Cap on the move per decision at the execution argmax, on the '
                                  'net cover under a weight ladder and on each leg without one; '
                                  '0 = uncapped'),
                    F('Decision_Deadband_Sigma', 'Float', default=0.0,
                      description='Standard errors of the paired inner-draw difference by which '
                                  'the argmax must beat HOLDING the book before it trades; 0 = '
                                  'trade on any improvement'),
                    F('Total_Position_Schedule', 'Table', default=None,
                      parts=[
                          F('Step', 'Integer', default=0,
                            description="The simulation row this knot's corridor holds from, until "
                                        "the next knot's; rows before the first knot take the "
                                        'first'),
                          F('Min_Total', 'Float', default=0.0,
                            description="The lowest the signed total of the hedge legs' positions "
                                        'may stand from `Step`, in contracts, at most `Max_Total`'),
                          F('Max_Total', 'Float', default=0.0,
                            description="The highest the signed total of the hedge legs' positions "
                                        'may stand from `Step`, in contracts, at least '
                                        '`Min_Total`')],
                      description='Piecewise-constant corridor on the signed book total, each knot '
                                  'in force from its Step, a simulation row'),
                    F('Allocation_Mode', 'Text', default='Cartesian',
                      values=['Cartesian', 'Exposure', 'Carry_Variance'],
                      description='The action universe: Cartesian searches the product of per-leg '
                                  'levels, Exposure one ladder over the net cover split by '
                                  'Allocation_Weights, Carry_Variance that ladder split by weights '
                                  'the solver derives from the warmup sims'),
                    F('Allocation_Weights', 'Table', default=None,
                      parts=[
                          F('Step', 'Integer', default=0,
                            description="The simulation row this row's split holds from, until the "
                                        'next Step, the rows sharing a Step forming one split; '
                                        'rows before the first take the first'),
                          F('Instrument', 'Text', default='',
                            description='The hedge leg this row weighs, named once per Step; a leg '
                                        'no row names at a Step takes none of the cover there'),
                          F('Weight', 'Float', default=0.0,
                            description='The share of the net cover `Instrument` takes from '
                                        "`Step`, zero or more, one Step's shares summing to one "
                                        'and spread again over the legs live and active then')],
                      description='Piecewise-constant split of the net cover across the hedge '
                                  'legs, each knot in force from its Step, a simulation row, read '
                                  'under Allocation_Mode Exposure alone, which splits it evenly '
                                  'over the live active legs when omitted')]),
              F('Solver', 'Container', shown={},
                description='The value-function solver and its schedule, dispatched on Object, '
                            'which a hedging problem may omit where it runs no solve',
                parts=[
                    F('Object', 'Text',
                      values=['DiffSolver', 'DiffSolverV2'],
                      description='The value-function solver: DiffSolver, or DiffSolverV2, which '
                                  'trains on its constructed policy\'s bank'),
                    F('Multi_Seed_Count', 'Integer', default=1,
                      description='Independent solvers fitted on the same batches, their V_0 '
                                  'reported as mean and std, the verdict and the artifact the '
                                  'first seed\'s'),
                    F('T_Min', 'Integer', default=0,
                      description='The first simulation row the backward sweep fits and the '
                                  'verdict decides on, the opening book held to it; 0 = every '
                                  'decision row'),
                    F('Training_Action_Grid_Levels_Per_Axis', 'Integer', default=11,
                      description='Levels per hedge axis in the greedy action grid, or rungs on '
                                  'the net cover under a ladder Evaluator.Allocation_Mode'),
                    F('Training_Action_Chunk_Size', 'Integer', default=64,
                      description='Actions scored per batched argmax pass'),
                    F('DiffV2_Fit_Iters', 'Integer', default=150,
                      description='Adam iterations per residual net'),
                    F('DiffV2_LR', 'Float', default=2.0e-3, description='Adam learning rate'),
                    F('DiffV2_Bank_Noise_Frac', 'Float', default=0.15,
                      description='The training bank\'s exploration noise, a fraction of each '
                                  'leg\'s [Min, Max] range, or under DiffV2_Bank_Along_Ladder of '
                                  'the ladder band\'s width on the net'),
                    F('Active_Hedge_Indices', 'Container', default=None,
                      description='The hedge legs the solver varies, by index in maturity order, the rest '
                                  'held at zero; every leg when omitted'),
                    F('DiffV2_Book_Floor_Per_Unit', 'Float', default=1.0,
                      description='The constructed bank policy\'s wealth floor per unit of the liability\'s '
                                  'leg volume'),
                    F('DiffV2_Risk_Aversion', 'Float', default=1.0,
                      description='The backward DP aversion, dividing the capital line in the '
                                  'LogWealth reward and the frame scale Carry_Variance trades '
                                  'variance against carry at (1.0 neutral; higher = more averse)'),
                    F('DiffV2_Drift_Threshold_Sigmas', 'Float', default=3.0,
                      description='The drift tripwire tail: how many validation-measured null '
                                  'sigmas the inference CUSUM must exceed to trip'),
                    F('DiffV2_Drift_Beta', 'Float', default=0.0,
                      description='On-trip correction strength: the forecast used by the '
                                  'ranking is biased toward the REALIZED drift by beta times '
                                  'the observed average residual; 0 = report-only'),
                    F('DiffV2_Passive_From', 'Text', default='',
                      description='A date (YYYY-MM-DD) from whose first decision day on the '
                                  'greedy policy of the stepper roll holds the passive book, the '
                                  'trip of a rule read outside the engine; blank = never'),
                    F('DiffV2_First_Decision_From', 'Text', default='Opening_Book',
                      values=['Opening_Book', 'Passive'],
                      description='The standing book the first greedy decision, of the verdict '
                                  'and of the stepper roll alike, is measured from by the trade '
                                  'band and the position state: the declared opening book, or the '
                                  'passive book at that step (the swap hedged at inception, the '
                                  'sleeve entering through the band)'),
                    F('DiffV2_Load_Horizon_Pad', 'Text', default='No', values=['Yes', 'No'],
                      description='Yes loads a value-function checkpoint fitted on another '
                                  'decision horizon, clamped to its saved range with the last '
                                  'fitted step repeated; No refuses the mismatch'),
                    F('DiffV2_Returns_State', 'Text', default='No', values=['Yes', 'No'],
                      description='Yes makes the value state dimensionless: price columns as '
                                  'log-returns vs the calibrated t0 spot, basis columns as '
                                  'fractions of it, wealth as a fraction of the t0 book '
                                  'notional'),
                    F('DiffV2_Weight_Decay', 'Float', default=0.0,
                      description='Residual-net weight decay'),
                    F('DiffV2_Hidden', 'Integer', default=32,
                      description='Hidden width of each residual net'),
                    F('DiffV2_Lambda_Grad', 'Float', default=1.0,
                      description='Twin-loss weight on the pathwise-gradient term'),
                    F('DiffV2_Risk_Kappa', 'Float', default=0.0,
                      description='Downside semideviation penalty at the argmax; 0 = plain E[C]'),
                    F('DiffV2_Risk_Horizon', 'Integer', default=1,
                      description='Decisions the candidate book is held for the continuation '
                                  'whose downside semideviation DiffV2_Risk_Kappa penalises, '
                                  'capped at the terminal; 1 = the next decision'),
                    F('DiffV2_Fit_Tol', 'Float', default=0.001,
                      description='Relative loss-plateau tolerance at which an INHERITED '
                                  'net\'s fit stops early; 0 = never stop early'),
                    F('DiffV2_Temporal_Proximity', 'Float', default=0.0,
                      description='Weight pulling each net\'s parameters toward its fitted '
                                  'successor\'s during the fit; 0 = off'),
                    F('DiffV2_Churn_Lambda', 'Float', default=0.0,
                      description="The repositioning charge's quadratic term in money per "
                                  'contract^2, taken wherever DiffV2_Repositioning_Charge takes '
                                  'the turnover charge, so nowhere under No; 0 = off'),
                    F('DiffV2_Minvar_Charge', 'Float', default=0.0,
                      description='The charge per decision step on the net beyond the minimum-'
                                  'variance book, in money per unit of the underlying, the book '
                                  'the diagonal min-var hedge of the outer moves or, on a one-path '
                                  "batch, of the decision's fork; 0 = none"),
                    F('DiffV2_Repositioning_Charge', 'Text', default='No',
                      values=['No', 'Argmax', 'State'],
                      description='What the move from the standing book is charged: No nothing, '
                                  'Argmax the turnover charge at the execution argmax alone, '
                                  'State the frictional Bellman, the signed net book fraction a '
                                  'state coordinate of the fitted value and the charge in its '
                                  'regressed target'),
                    F('DiffV2_Book_Gradient_Label', 'Text', default='No', values=['Yes', 'No'],
                      description='Yes fits the value\'s slope in the standing book to its '
                                  'pathwise label, the repositioning charge\'s, under '
                                  'DiffV2_Repositioning_Charge State; No leaves that column to '
                                  'the value term alone'),
                    F('DiffV2_Bank_Along_Ladder', 'Text', default='No', values=['Yes', 'No'],
                      description='Yes holds every DiffSolverV2 training-bank book as a rung of '
                                  'the ladder on its live legs, the ladder being the Allocation_Weights split or, absent one, '
                                  'the even split over the live active legs, which the Cartesian '
                                  'policy need not hold; No water-fills the bank\'s net onto the '
                                  'replication hedge\'s shape over the live active legs'),
                    F('DiffV2_Label_Horizon', 'Integer', default=1,
                      description='Steps the value label realises along the fitted greedy '
                                  'policy on the outer path before it bootstraps, clipped at the '
                                  'decision horizon; 1 = the one-step bootstrap'),
                    F('DiffV2_Wealth_Free_Value', 'Text', default='No', values=['Yes', 'No'],
                      description='Drop the wealth column from the value net\'s inputs, so the '
                                  'fitted residual reads market state (and the position, under '
                                  'DiffV2_Repositioning_Charge State) alone'),
                    F('DiffV2_Stepper_Rollout', 'Text', default='No', values=['Yes', 'No'],
                      description='Roll a frozen policy day-by-day through the real accounting'),
                    F('DiffV2_Decision_Curve_Dump', 'Text', default='',
                      description='Path a per-decision CSV of the stepper rollout\'s FULL '
                                  'ranking curve is written to; empty = off'),
                    F('DiffV2_Per_Column_Grad_Norm', 'Text', default='Yes', values=['Yes', 'No'],
                      description='Normalize twin-loss greeks per input column; No = pooled'),
                    F('DiffV2_Save_Value_Fn', 'Text', default='',
                      description='Path the fitted nets and their frame are written to'),
                    F('DiffV2_Load_Value_Fn', 'Text', default='',
                      description='Checkpoint to evaluate frozen; a LIST loads an ensemble'),
                    F('DiffV2_Max_Value_Optimism', 'Float', default=1.0,
                      description='The largest V_0 less the held-out greedy utility, net of the '
                                  'repositioning charge under DiffV2_Repositioning_Charge State, '
                                  'a fit saves and a roll loads'),
                    F('DiffV2_Max_Member_Disagreement', 'Float', default=8.0,
                      description='The largest mean absolute difference, in contracts, between '
                                  'two ensemble members\' swept net books a roll loads'),
                    F('Run_Hindsight_Diagnostic', 'Text', default='No', values=['Yes', 'No'],
                      description='Assemble the clairvoyant upper-bound benchmark track'),
                    F('Run_Textbook_Benchmark', 'Text', default='No', values=['Yes', 'No'],
                      description='Assemble the comparison track\'s textbook, the best constant '
                                  'book held to the terminal, a lower bound')])])
    ]

    grid_key = 'Time_Grid'

    @classmethod
    def run(cls, context, overrides=None, prec=torch.float32):
        """Runs the hedge on `context` on the device `utils.calculation_device` picks, at `prec`,
        its block completed and judged by `parameters`:
        `(calculation, HedgeRuntimeExecutionResult)`."""
        calc = cls(context, device=utils.calculation_device(), prec=prec)
        return calc, calc.execute(cls.parameters(context, overrides))

    @classmethod
    def refusals(cls, params):
        """`CreditMonteCarlo.refusals`, and what `Hedging_Problem` states judged at every depth by
        `schema.stated_messages`: a key no declaration names, a blank or a value outside a menu."""
        return super().refusals(params) + schema.stated_messages(
            'Hedging_Problem', schema.declared_fields(cls)['Hedging_Problem'].parts,
            params.get('Hedging_Problem', {}))

    def _init_shared_mem(self, seed, quasi_seed, nomodel, reporting_currency, mcmc_sim, job_id,
                         num_jobs, calc_greeks=None):
        """Build the `CMC_State_Inner` this calculation runs on, so one shared_mem hosts both
        the outer mode (inherited `reset()`) and the inner one (`reset_inner()`).
        HedgeMonteCarlo computes neither greeks nor FVA, so the parent's factor-index and
        survival-scaling setup is skipped."""
        state = CMC_State_Inner(
            self.get_cholesky_decomp(), self.static_var, self.batch_size,
            torch.ones([1, 1], dtype=self.dtype, device=self.device), mcmc_sim, get_fxrate_factor(
                utils.check_rate_name(reporting_currency), self.static_factors, self.stoch_factors),
            seed, quasi_seed, job_id, num_jobs,
            simulation_sub_batch=int(self.params['Inner_Sub_Batch']), nomodel=nomodel,
            keep_tensor=True)  # hedge stepper replays need the kept tensor, unconditionally
        # the roll's business day, and the market days every law steps
        state.business_day = utils.business_day(self.config.holidays, self.params['Calendar'], state.business_day)
        return state

    @staticmethod
    def _require_all_compiled(declared, structure, role):
        """Raise unless every declared deal compiled into `structure`.

        The pricing walk's skip-and-continue is the right contract for a reporting book, but here a
        skipped tradable shrinks the solver's menu and a skipped liability shrinks the target it is
        hedging, so the solve reports a confident answer to a different problem."""
        loaded = ({d.Instrument.field.get('Reference') for d in structure.dependencies
                   if d.Factor_dep is not None} |
                  {s.obj.Instrument.field.get('Reference') for s in structure.sub_structures})
        missing = [n['Instrument'].field.get('Reference') for n in declared
                   if n['Instrument'].field.get('Reference') not in loaded]
        if missing:
            raise Exception(f'HedgeMonteCarlo: {role} legs failed to compile and were skipped: '
                            f'{missing} — a hedge book prices whole or not at all')

    def update_factors(self, params, base_date, job_id, num_jobs, end_date):
        """Build the factor state from the deal-driven dependencies plus the calculation's explicit
        `Scenario_Factors` - factors no deal reaches through a schema edge (a basis consumed only by
        a composed spot).

        The horizon is the latest tradable reset date capped at `end_date` (the liability terminal):
        hedge maturities past liability end leave the simulation horizon, while the hedges price
        through liability end and any residual position closes out at fair value there."""
        dependent_factors, stochastic_factors, _, reset_dates, settlement_currencies = self.config.calculate_dependencies(
            params, base_date, self.input_time_grid)
        for name in params['Scenario_Factors']:
            factor_type, factor_name = name.split('.', 1)
            dependent_factors.setdefault(utils.Factor(factor_type, utils.check_rate_name(factor_name)), [])

        # horizon = max tradable reset date, capped at the liability terminal
        max_expiry = min(max(reset_dates), end_date)
        reset_dates = self.config.parse_grid(base_date, max_expiry, self.input_time_grid, past_max_date=True)
        reset_dates.update({base_date, max_expiry})
        self.update_time_grid(base_date, reset_dates, settlement_currencies, dynamic_scenario_dates=True)

        # Use the last scenario grid date so ScenarioTimeGrid covers the extra step from past_max_date=True
        last_scen_date = base_date + pd.DateOffset(days=int(self.time_grid.scen_time_grid[-1]))
        dependent_factors = {k: last_scen_date for k in dependent_factors}
        stochastic_factors, additional_factors = self.config.find_models(dependent_factors)

        shared_mem = self._build_factor_state(
            dependent_factors, stochastic_factors, additional_factors, params, base_date, job_id, num_jobs)
        return shared_mem

    def _reveal_transform(self, key, block, kind):
        """Returns-state coordinate map (identity when the switch is off): a CommodityPrice's
        CONTINUOUS segment becomes log(x / calibrated t0 spot); an ObservedBasis CONTINUOUS segment
        becomes x / that spot. Sufficient statistics (log h, log sigma^2, beliefs) and rate curves
        pass through."""
        if not self._returns_state or kind != REVEAL_CONTINUOUS:
            return block
        if key.type == 'CommodityPrice':
            return (block / self._state_spot0).log()
        if key.type == 'ObservedBasis':
            return block / self._state_spot0
        return block

    def execute(self, params, job_id=0, num_jobs=1):
        """Simulate the scenario engine over batches, building the tensor bundle (tradable prices,
        liability MtM, factor paths), and return a `HedgeRuntimeExecutionResult`.

        `solve_hedge` hands each batch's Bundle to `StreamingSolve` as it is built; `simulate_only`
        accumulates every batch into one bundle.

        LIABILITY-DRIVEN TIME-GRID CAP: the global grid stops at the liability's last cashflow /
        reval date. Past it there is nothing to hedge, and any residual position closes out at fair
        value.

        INNER-MC SETUP: the process copies are forked only after outer setup precalc has populated
        `factor_key` / `spot0`, so inner-mode precalc cannot clobber outer attrs.

        `Randomize_Initial_State='Yes'` gives the diff-ML boundary label the variance in z_0 it
        needs, via a per-batch burn-in: run each process once from the calibrated t=0, snapshot the
        terminal state per path, re-precalculate from that snapshot. Batch k+1 REWINDS to the
        calibrated t=0 first, or the batch sequence random-walks away from it instead of drawing N
        independent worlds. Single-batch runs never rewind, so every `Simulation_Batches=1` job is
        bit-identical.

        `Observed_Scenario` (walk-forward backtest) replaces the simulated draw with grid-aligned
        realized paths from an .npz keyed by factor name; all preparation lives in the driver.
        """
        # the declaration is the single source of an omitted field's default, at every depth the
        # hedging problem states
        params = declared_defaults(type(self), params)
        params['Hedging_Problem'] = declared_block(
            schema.declared_fields(type(self))['Hedging_Problem'].parts, params['Hedging_Problem'])
        base_date = pd.Timestamp(params['Run_Date'])
        self.input_time_grid = params['Time_Grid']
        params['Simulation_Batches'] = params['Simulation_Batches'] // num_jobs
        self.batch_size = params['Batch_Size']
        self.numscenarios = self.batch_size * params['Simulation_Batches']
        self.params = params

        logging.root.name = self.config.deals['Attributes'].get('Reference', self.config.file_ref)
        self.calc_stats['Batch_Size'] = self.batch_size
        self.calc_stats['Simulation_Batches'] = params['Simulation_Batches']
        self.calc_stats['Random_Seed'] = params['Random_Seed']

        execution_mode = params['Execution_Mode']
        hedging_problem = params['Hedging_Problem']

        instruments = self.config.deals_from_object_map(hedging_problem['Tradable_Instruments'])
        liabilities = self.config.deals_from_object_map(hedging_problem['Liabilities'])
        self.config.set_calculation_children(instruments + liabilities)
        # cap the grid at the liability terminal - past it there is nothing to hedge
        end_date = DealStructure.max_settlement_date(liabilities, self.config.holidays)
        shared_mem = self.update_factors(params, base_date, job_id, num_jobs, end_date=end_date)
        # the valuation structure first; the hedging runtime consumes the live factor and
        # instrument tensors this same loop produces
        self.netting_sets = DealStructure(Aggregation('root'), store_results=True)
        self.set_deal_structures(instruments, self.netting_sets, shared_mem.one, deal_level_mtm=True)
        self._require_all_compiled(instruments, self.netting_sets, 'tradable')
        self.netting_sets.finalize_struct(base_date, self.time_grid)

        self.liabilities = DealStructure(Aggregation('contracts'), store_results=False)
        # the inner-MC fork windows `Time_dep` and shares `Factor_dep` by reference on the same
        # `shared_mem`, so its copies price off the schedules bound here
        self.set_deal_structures(liabilities, self.liabilities, shared_mem.one, deal_level_mtm=False)
        self._require_all_compiled(liabilities, self.liabilities, 'liability')
        self.liabilities.finalize_struct(base_date, self.time_grid)

        t_days_arr = self.time_grid.scenario_grid[:, utils.TIME_GRID_MTM]  # [T]
        execution_label = 'Tensor_Execution_Time ({})'.format(self.device.type)
        self.calc_stats[execution_label] = time.monotonic()

        normalized_runtime = construct_hedge_runtime(
            params, stoch_factors=self.stoch_factors,
        )
        # the fork's accounting and legs, and each process's `reseed_inner_state` switches by name
        self._runtime = normalized_runtime
        # the one underlying: the returns-state anchor and the fork's outer width read it
        self._primary = primary_spot(self.stoch_factors)

        # solve_hedge: inner MC runs in the backward DP/MPC sweep, not the outer loop, so the
        # per-batch outer scenario buffer is cached for it to fork on demand; the copies below are
        # forked only after outer setup precalc has run
        solve_hedge_mode = execution_mode == 'solve_hedge'
        tradable_refs = normalized_runtime['names']['hedges'] if solve_hedge_mode else ()
        if solve_hedge_mode:
            self.stoch_factors_inner = {k: proc.copy() for k, proc in self.stoch_factors.items()}
        streaming_solve = StreamingSolve(normalized_runtime) if solve_hedge_mode else None
        held_out = None

        # Per-batch tensor accumulators. `simulate_only` appends every batch and concatenates once
        # at the end; a solve re-inits them each batch (one block per key).
        def _new_blocks():
            return ({utils.check_tuple_name(key): [] for key in self.stoch_factors},
                    defaultdict(list),
                    {'mtm': [], 'cash': [], 'fx': []},
                    defaultdict(list), defaultdict(list))

        # `privileged_factor_blocks` is keyed by (factor_name, factor_attr) — whatever the process
        # exposes via `privileged_factors()`.
        (factor_tensor_blocks, tradable_blocks, hedge_profile_blocks,
         privileged_factor_blocks, settled_blocks) = _new_blocks()
        futures = normalized_runtime['accounting_mode'] == 'futures'
        total_leg_volume, fixings = self.liabilities.aggregate_leg_descriptors()
        bus_day = shared_mem.business_day
        # per-batch burn-in: variance in z_0 for the diff-ML boundary label
        randomize_t0 = normalized_runtime['randomize_initial_state']
        # returns-state coordinates: dimensionless market columns off one constant divisor
        # per run, so outer rows and fork reveals share a coordinate system across epochs; a solve's
        self._returns_state = solve_hedge_mode and normalized_runtime['solver']['diffv2_returns_state']
        logging.debug('returns state: %s', self._returns_state)
        self._state_spot0 = (float(self.stoch_var[self._primary].detach().reshape(-1)[0])
                             if self._returns_state else None)
        spot_currency = self.stoch_factors[self._primary].factor.get_currency()
        # walk-forward replay: substitute observed paths; the driver owns all the prep
        observed = None
        if params['Observed_Scenario']:
            npz = np.load(params['Observed_Scenario'])
            by_name = {utils.check_tuple_name(k): k for k in self.stoch_factors}
            observed = {by_name[n]: shared_mem.one.new_tensor(npz[n]).unsqueeze(-1)
                        for n in npz.files if n in by_name}
            # `<factor>,<series>` is a series the factor's replay reads beside its path, on the host,
            # `<factor>,Filled_Rows` the rows its own column was forward-filled on
            series = {(by_name[n.split(',')[0]], n.split(',')[1]): npz[n]
                      for n in npz.files if ',' in n and n.split(',')[0] in by_name}
            unmatched = [n for n in npz.files if n.split(',')[0] not in by_name]
            if unmatched:
                raise ValueError(
                    f'Observed_Scenario keys matched no simulated factor: {unmatched}; '
                    f'available={sorted(by_name)}')
            logging.info('Observed_Scenario substituted %d factor(s): %s', len(observed),
                         [utils.check_tuple_name(k) for k in observed])

        for run in range(params['Simulation_Batches']):
            shared_mem.reset(
                self.num_factors, self.time_grid, use_antithetic=params['Antithetic'] == 'Yes')

            # session-print conditioning from STATE: the calibrated t0 values ARE this batch's first
            # step, so a process informing another off a print there publishes its shift here
            t0_state = {k: v.reshape(1, 1, -1) for k, v in self.stoch_var.items()}
            print_keys = self._publish_print_seeds(
                self.stoch_factors.items(), t0_state, 0, shared_mem)

            if randomize_t0:
                # REWIND to the calibrated t=0 first, or the batch sequence random-walks away from it
                if run:
                    self.precalculate_factors(shared_mem)
                # burn-in for every factor; `simulated[-1]` is the per-path shape precalculate
                # accepts - the same contract `_run_inner_mc_at_t` forks on
                initial_t0 = {}
                outer_reseeds = {}
                for key, proc in self.stoch_factors.items():
                    simulated = proc.generate(shared_mem)
                    # publish as we go: linked factors read their underlying's path here (topo order)
                    shared_mem.t_Scenario_Buffer[key] = simulated
                    initial_t0[key] = simulated[-1].detach()
                    # each process owns its t=0 seed for the next run; detached now so it survives
                    # the buffer-clearing reset below
                    outer_reseeds.update(proc.outer_reseed())
                # the burn-in starts at the calibrated t0, whose FX the returns-state notional reads
                t0_fx = self._fx(spot_currency, [0], shared_mem)
                # independent innovation stream for the main run
                shared_mem.reset(
                    self.num_factors, self.time_grid, use_antithetic=params['Antithetic'] == 'Yes')
                for key, init_state in initial_t0.items():
                    scenario_grid, implied_tensor = self._factor_precalc_args[key]
                    self.stoch_factors[key].precalculate(
                        self.base_date, scenario_grid, init_state,
                        shared_mem, self.process_ofs[key],
                        implied_tensor=implied_tensor)
                for seed_key, seed_val in outer_reseeds.items():
                    shared_mem.t_Scenario_Buffer[seed_key] = seed_val
                # the restart's state carries each path's OWN prints - condition on them per path,
                # exactly as a fork conditions on its day's prints
                restart_state = {k: v.reshape(1, 1, -1) for k, v in initial_t0.items()}
                print_keys |= self._publish_print_seeds(
                    self.stoch_factors.items(), restart_state, 0, shared_mem)

            for key, proc in self.stoch_factors.items():
                simulated = proc.generate(shared_mem)
                if observed is not None and key in observed:
                    # the driver supplies a dense daily path from the base date; take the
                    # sim-grid-length prefix (Time_Grid is daily) and broadcast to the batch
                    simulated = observed[key][:simulated.shape[0]].expand(
                        *simulated.shape).contiguous()
                    # the process republishes its own path-dependent revealed state along the
                    # replayed path (belief, log-variance); base processes no-op
                    stated = {k: v for k, v in series.items() if k[0] == key}
                    shared_mem.t_Scenario_Buffer.update(stated)
                    proc.reseed_from_path(simulated, shared_mem)
                    for k in stated:
                        shared_mem.t_Scenario_Buffer.pop(k)
                shared_mem.t_Scenario_Buffer[key] = simulated
                # each process owns its privileged-factor surface; the default returns {}, so a
                # process opts in by overriding `privileged_factors`
                priv = proc.privileged_factors(simulated)
                if priv:
                    factor_name = key.name[0] if key.name else str(key)
                    for attr_name, tensor in priv.items():
                        privileged_factor_blocks[(factor_name, attr_name)].append(tensor.detach().clone())

            # print seeds are CONSUMED state, not path series: leaving them in the buffer would make
            # the fork's republication filter mistake a per-path scalar for a path
            for k in print_keys:
                shared_mem.t_Scenario_Buffer.pop(k, None)

            # solve_hedge: snapshot this batch's outer scenario buffer (factor paths + every
            # per-process aux key each generate() published) — the forks run against THIS batch.
            batch_buffer = ({key: tensor.detach().clone()
                             for key, tensor in shared_mem.t_Scenario_Buffer.items()}
                            if solve_hedge_mode else None)

            _ = self.netting_sets.resolve_structure(shared_mem, self.time_grid)
            # clear hedge cashflows so t_Cashflows after the next call holds only liability cashflows
            shared_mem.reset_cashflows(self.time_grid)
            # the liability mark, post-process-free (no per-batch GPU->CPU save_results copy)
            hedge_profile_blocks['mtm'].append(
                self.liabilities.resolve_hedge_structure(shared_mem, self.time_grid)['mtm'].detach().clone())

            hedge_profile_blocks['cash'].append(self._cash(
                shared_mem, range(self.time_grid.mtm_time_grid.size), shared_mem.simulation_batch).detach())
            # the primary spot's FX cross into the calculation Currency on the first row, where the
            # utility scale (and without a burn-in the returns-state notional) reads it
            fx = self._fx(spot_currency, [0], shared_mem).expand(1, shared_mem.simulation_batch).detach()
            hedge_profile_blocks['fx'].append(fx)
            if self._returns_state and not run:
                fx0 = float((t0_fx if randomize_t0 else fx).median())
                normalized_runtime['objective']['state_notional'] = self._state_spot0 * fx0 * total_leg_volume
                logging.debug('returns-state notional %.17g at FX %.17g',
                              normalized_runtime['objective']['state_notional'], fx0)

            for key in self.stoch_factors:
                factor_tensor_blocks[utils.check_tuple_name(key)].append(
                    shared_mem.t_Scenario_Buffer[key].detach().clone())
            for name, mark in self.netting_sets.tensor_marks().items():
                tradable_blocks[name].append(mark.detach().clone())
                if futures and name in normalized_runtime['names']['hedges']:
                    settled_blocks[name].append(self._settled(name, mark.detach(), 0, shared_mem))

            shared_mem.t_Buffer.clear()

            if solve_hedge_mode:
                # this batch IS a bundle: build it, attach its forks, hand it to the solver. The
                # last batch is never fitted - it is the held-out world `finish` measures
                bundle = Bundle.from_batch(
                    base_date, bus_day, shared_mem.one.new_tensor(t_days_arr),
                    tradable_blocks, factor_tensor_blocks, hedge_profile_blocks, 1,
                    self.stoch_factors, normalized_runtime,
                    privileged_factor_blocks=privileged_factor_blocks,
                    total_leg_volume=total_leg_volume, fixings=fixings, settled_blocks=settled_blocks)
                self._attach_inner_mc(bundle, batch_buffer, shared_mem, base_date, tradable_refs, run)
                if run == 0:
                    streaming_solve.warmup(bundle)
                elif run < params['Simulation_Batches'] - 1:
                    streaming_solve.step(bundle)
                # the LAST batch is the held-out world. At Simulation_Batches == 1 - a frozen policy,
                # which fits nothing - warmup's batch is also that world
                if run == params['Simulation_Batches'] - 1:
                    held_out = bundle
                # fresh accumulators - this batch is consumed. The solver's forks borrowed
                # `shared_mem` and handed it back as found, so outer generation resumes unaffected
                (factor_tensor_blocks, tradable_blocks, hedge_profile_blocks,
                 privileged_factor_blocks, settled_blocks) = _new_blocks()

        self.calc_stats[execution_label] = time.monotonic() - self.calc_stats[execution_label]

        bundle = held_out if solve_hedge_mode else Bundle.from_batch(
            base_date,
            bus_day,
            shared_mem.one.new_tensor(t_days_arr),
            tradable_blocks,
            factor_tensor_blocks,
            hedge_profile_blocks,
            params['Simulation_Batches'],
            self.stoch_factors,
            normalized_runtime,
            privileged_factor_blocks=privileged_factor_blocks,
            total_leg_volume=total_leg_volume,
            fixings=fixings,
            settled_blocks=settled_blocks,
        )

        # A solve already ran batch by batch; all that is left is the held-out verdict + the
        # tracks. `simulate_only` rolls its accumulated bundle with zero trades.
        optimization_result = (streaming_solve.finish(held_out) if solve_hedge_mode
                               else run_hedge_execution(bundle, normalized_runtime))
        evaluation_summary = optimization_result['evaluation_output']
        policy_artifact = optimization_result['policy_artifact']
        # world-before-solver tripwire: each hedge leg's expected drift over the live window,
        # in the sim the policy trains on, so a conditional-mean seam prints HERE
        hedges = normalized_runtime['names']['hedges']
        moves = bundle.move(0, bundle.last_live_mtm_index, hedges, dim=0)
        drift = {h: round(float(m.mean()), 4) for h, m in zip(hedges, moves)}
        evaluation_summary['diagnostics']['hedge_drift'] = drift
        logging.info('hedge window drift E[dF] per leg: %s', drift)

        return HedgeRuntimeExecutionResult(
            bundle=bundle,
            runtime=normalized_runtime,
            evaluation_summary=evaluation_summary,
            policy_artifact=policy_artifact,
        )

    # Inner-MC subsystem: forks the simulator from each outer-path state at an outer timestep.
    # Outer process instances are never touched - inner runs on shallow copies, so per-instance
    # precalc state cannot bleed across the outer/inner boundary.

    def _restricted_struct(self, outer_struct, cutoff_mtm_idx, window_end_idx=None):
        """Mirror `outer_struct` with each deal's `Time_dep` restricted to events at mtm positions
        >= `cutoff_mtm_idx`, or windowed to [`cutoff_mtm_idx`, `window_end_idx`] when that is given
        (a fork prices the rows from t to its landing). `Factor_dep` is shared by reference and `Calc_res` is fresh, so
        inner pricing cannot clobber outer storage; deals entirely in the past are dropped. Does not
        recurse into sub_structures.

        Aggregation storage is off while the per-deal `Calc_res` stays: the fork harvests on the
        DEVICE via `tensor_marks()` and `resolve_hedge_structure()`, and the aggregate's stored
        'Value' copy to the host would dominate the fork's host egress."""
        inner = DealStructure(outer_struct.obj.Instrument, store_results=False)
        for dd in outer_struct.dependencies:
            keep = dd.Time_dep.deal_time_grid >= cutoff_mtm_idx
            if window_end_idx is not None:
                keep &= dd.Time_dep.deal_time_grid <= window_end_idx
            new_td = dd.Time_dep.restricted(keep)
            if new_td is None:
                continue
            inner.dependencies.append(utils.DealDataType(
                Instrument=dd.Instrument,
                Factor_dep=dd.Factor_dep,
                Time_dep=new_td,
                Calc_res={} if outer_struct.store_results else None,
            ))
        return inner

    def _attach_inner_mc(self, bundle, outer_buffer, shared_mem, base_date, tradable_refs, batch):
        """Attach the on-demand inner-MC forks to `bundle` as closures, so the solver can fork
        without a calc handle. Every fork is windowed to t and the rows to the row it lands on,
        `inner_mc`'s `landing` and the GRAD fork's the decision's successor (`Bundle.successors`) -
        generation and a real pricing pass on those rows - giving the exact per-tradable F_t1 and
        L_t / L_t1 the diff-ML bootstrap reads.

        A fork landing past the decision's successor, the risk horizon's, draws on streams of its
        own, seeded by `batch_seed` of the batch's seed (`batch` its index in the run) and the
        decision.

        The outer buffer is passed in rather than read off the calc: under streaming there is one
        bundle per batch, and each forks from ITS OWN batch."""
        seed = batch_seed(self.params['Random_Seed'], batch)
        bundle.inner_mc = lambda t, landing: self._run_inner_mc_at_t(
            t, landing, outer_buffer, shared_mem, base_date, tradable_refs,
            stream=None if np.max(landing) == bundle.successors[t] else batch_seed(seed, t))
        bundle.inner_mc_grad = lambda t: self._run_inner_mc_at_t(
            t, bundle.successors[t], outer_buffer, shared_mem, base_date, tradable_refs,
            with_grad=True)

    def _fx(self, currency, rows, shared_mem):
        """The FX cross converting `currency` into the calculation `Currency` on the mtm rows `rows`,
        by the FX factor the calculation carries, as a pricer converts its mark."""
        return utils.calc_fx_cross(
            get_fxrate_factor(utils.check_rate_name(currency), self.static_factors, self.stoch_factors),
            shared_mem.Report_Currency, self.time_grid.time_grid[rows], shared_mem)

    def _settled(self, ref, marks, first, shared_mem):
        """Hedge leg `ref`'s marks `(rows, B)` from mtm row `first` as its variation margin settles
        them under futures accounting: the marks less the FX carry of the contract-currency mark,
        `F[k] (X[k+1] - X[k])` summed to each row, `X` its cross (`_fx`), so a row's move is the
        contract-currency move times the cross there; in `MONEY`, cast to the marks' dtype."""
        fx = self._fx(self._runtime['tradables'][ref]['currency'], range(first, first + marks.shape[0]),
                      shared_mem).to(MONEY).expand_as(marks)
        money = marks.to(MONEY)
        carry = (money[:-1] / fx[:-1] * fx.diff(dim=0)).cumsum(0)
        logging.debug('%s settles from row %d, FX carry to its last row %s', ref, first, carry[-1:].mean())
        return (money - torch.cat([carry.new_zeros(1, *carry.shape[1:]), carry])).to(marks.dtype)

    def _cash(self, shared_mem, rows, width):
        """The cash the liability's `t_Cashflows` book on the mtm rows `rows`, `(len(rows), width)` in
        the calculation `Currency`, each currency's converted at its row (`_fx`)."""
        rows = list(rows)
        cash = shared_mem.one.new_zeros(len(rows), width)
        for currency, by_row in shared_mem.t_Cashflows.items():
            at = [i for i, r in enumerate(rows) if r in by_row]
            if not at:
                continue
            fx = self._fx(currency, [rows[i] for i in at], shared_mem)
            cash[at] += torch.stack([by_row[rows[i]].expand(width) for i in at]) * fx
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug('liability cash in %s paid on rows %s, FX %s', currency,
                              [rows[i] for i in at if bool(by_row[rows[i]].any())], fx.flatten()[:1].tolist())
        return cash

    def _publish_print_seeds(self, procs, state, t, shared_mem):
        """Publish every process's `print_seed` off `state` (factor key -> row-indexable snapshot)
        into the buffer, and return the published keys. Those keys are CONSUMED state, not path
        series - the caller drops them once the run has generated - and every seed is published
        before any generate."""
        keys = set()
        for key, proc in procs:
            for seed_key, seed_val in proc.print_seed(key, state, t).items():
                shared_mem.t_Scenario_Buffer[seed_key] = seed_val
                keys.add(seed_key)
        return keys

    def _run_inner_mc_at_t(self, t, landing, outer_scenario_buffer, shared_mem, base_date,
                           tradable_refs, with_grad=False, stream=None):
        """Run inner MC at a single outer timestep `t` to the row `landing`, forking from `outer_scenario_buffer` - a
        snapshot of the outer `t_Scenario_Buffer` (factor keys plus every per-process aux key, batch
        dim B_outer). The DP/MPC backward sweep calls this on
        demand outside the outer loop, via `Bundle.inner_mc`.

        Returns the inner samples the solver bootstraps from, `t+1` the row `landing`: the
        decision's successor, the next row of market time or the terminal, the one the decision at
        t holds its book to (Monday from a Friday); or a list, the decision rows
        `DiffV2_Risk_Horizon` holds it across, `F_t1` and `L_t1` then stacked over them on a
        leading axis and `market_t1` the last's:
            F_t, F_t1     {ref: (B_outer, B_inner)}       futures price at outer t and t+1
            L_t, L_t1     (B_outer, B_inner)              liability mark at outer t, value at t+1
                                                          (the mark plus the cash paid from t)
            market_t1     (B_outer, B_inner, market_dim)  inner market state at outer t+1
            market_t      (B_outer, market_dim)           outer-realised market state at t
            t, cutoff_idx
        `market_t` / `market_t1` are every simulated factor's revealed segments concatenated in
        reveal order; each process owns its packing via `reveal_state_at`, so the solvers consume
        the column block without knowing what the factors are.

        Processes generate against the shifted-base `inner_time_grid` while pricers run against the
        outer `self.time_grid`, each deal's `Time_dep` windowed to t and the landing. Per process,
        `inner_fork_seed` supplies each outer path's privileged state at t, `reseed_inner_state`
        republishes the revealed state and returns the twin loss's leaves, and `reveal_state_at`
        yields its revealed segments; under `with_grad`, `state_t_leaf_widths` pairs each leaf with
        its market_t width, and under `stream`, a seed, the fork draws on streams of its own. Calc
        Lifecycle's inner-MC fork section and its invariants state the window, the single pass, the
        fail-loud halves and the borrowed `shared_mem`.
        """
        B_outer = outer_scenario_buffer[self._primary].shape[-1]
        B_inner = shared_mem.simulation_sub_batch
        t_days = int(self.time_grid.scen_time_grid[t])
        # THE WINDOW: inner grid truncated to t and the rows to the landing, the last row the fork
        # reads its marks on, so the AAD tape stays bounded
        at = np.asarray(landing) - t
        ahead = int(at.max())
        inner_time_grid = self.time_grid.truncate_to(base_date, t_days, ahead + 1)

        # terminal / past-end: no inner horizon, so nothing to price. The DP sweep uses the
        # closed-form V_T there
        if inner_time_grid.scen_time_grid.size < 2:
            return dict(t=t, cutoff_idx=t, L_T=None, market_t=None, market_t1=None, F_t1={})

        # In HedgeMonteCarlo scen_time_grid == mtm_time_grid (dynamic_scenario_dates),
        # so the same `t` indexes both the scenario buffer and the mtm grid.
        cutoff_idx = t
        inner_base_date = base_date + pd.Timedelta(days=t_days)
        window_end_idx = min(cutoff_idx + ahead, self.time_grid.mtm_time_grid.size - 1)

        # generation, stuffing, pricing and extraction all at `B_outer x B_inner` flat, ONE pass
        B_flat = B_outer * B_inner

        grad_ctx = (torch.enable_grad() if with_grad else torch.no_grad())
        # per-process initial-state leaves, exposed via the result dict so the caller can
        # `.backward()` from any function of the inner outputs and read `.grad` per path
        state_t_leaves = {} if with_grad else None
        # what the fork BORROWS, to give back exactly as found (see the finally below): a fork over
        # an outer-path SLICE would otherwise leave the state slice-sized
        borrowed_batch, borrowed_fill = shared_mem.simulation_batch, shared_mem.fillvalue
        # iid on streams of its own, so a window's fork moves no other draw
        own = contextlib.nullcontext() if stream is None else shared_mem.own_stream(stream)
        with grad_ctx, own:
            try:
                shared_mem.simulation_batch = B_outer
                shared_mem.reset_inner(self.num_factors, inner_time_grid,
                                       use_antithetic=self.params['Inner_Antithetic'] == 'Yes',
                                       use_random=stream is not None
                                       or self.params['Inner_Draws'] == 'random')

                market_t1_parts = []
                # the fork BORROWS this buffer, so an entry it does not rewrite is still the outer
                # run's - references only, read once by the publication below
                outer_entries = dict(shared_mem.t_Scenario_Buffer)
                live_procs = []
                fork_state = {}
                for key, proc_inner in self.stoch_factors_inner.items():
                    if key.type in utils.DimensionLessFactors:
                        continue
                    # raw per-path init state for this factor's inner-MC precalculate fork
                    init_state = outer_scenario_buffer[key][t]
                    if with_grad:
                        # leaf with grad: differentiates inner-sim + pricing back to state_t
                        init_state = init_state.detach().clone().requires_grad_(True)
                        state_t_leaves[key] = init_state
                    proc_inner.precalculate(
                        inner_base_date, inner_time_grid,
                        init_state,
                        shared_mem, self.process_ofs[key],
                        implied_tensor=self._factor_precalc_args[key][1],
                    )
                    # the day-t state snapshot the print seeds read; under `with_grad` this IS
                    # the leaf, so conditioning derived from a print stays on the tape
                    fork_state[key] = init_state.unsqueeze(0)
                    live_procs.append((key, proc_inner))
                # EVERY fork seed before ANY generate: a seed reads only the OUTER state, and a
                # process may seed a factor that generates before it in topological order
                seeds = {}
                for key, proc_inner in live_procs:
                    seeds.update(proc_inner.inner_fork_seed(
                        key, outer_scenario_buffer, t, state_t_leaves))
                shared_mem.t_Scenario_Buffer.update(seeds)
                self._publish_print_seeds(live_procs, fork_state, 0, shared_mem)
                for key, proc_inner in live_procs:
                    simulated = proc_inner.generate(shared_mem)
                    shared_mem.t_Scenario_Buffer[key] = simulated
                    # post-generate coherence: publish revealed state at t+1, return twin-loss leaves
                    inner_leaves = proc_inner.reseed_inner_state(
                        key, simulated, outer_scenario_buffer, t, shared_mem, self._runtime, with_grad)
                    if with_grad:
                        state_t_leaves.update(inner_leaves)
                    # market state at the landing (inner-time index `ahead`), in reveal order
                    for block, _kind in proc_inner.reveal_state_at(ahead, shared_mem.t_Scenario_Buffer):
                        market_t1_parts.append(
                            self._reveal_transform(key, block, _kind).reshape(-1, B_outer, B_inner))

                # publish past-then-forked rows; the past keeps ONE outer column per B_inner flat
                # columns, handed over as data rather than re-derived downstream
                past_columns = torch.arange(
                    B_flat, device=shared_mem.one.device) // B_inner
                # every path series this fork WROTE that the outer path also carries: not an entry
                # it never rewrote, nor a seed, which carries an outer series a fork reads as it is
                for key in [k for k, v in shared_mem.t_Scenario_Buffer.items()
                            if v is not outer_entries.get(k) and v is not seeds.get(k)
                            and k in outer_scenario_buffer]:
                    inner_path = shared_mem.t_Scenario_Buffer[key]                  # (T_inner, ..., B, SB)
                    past = [utils.ScenarioBlock(outer_scenario_buffer[key][:cutoff_idx],
                                                batch_index=past_columns)] if cutoff_idx else []
                    shared_mem.t_Scenario_Buffer[key] = utils.ScenarioSource(
                        *past, utils.ScenarioBlock(
                            inner_path.reshape(*inner_path.shape[:-2], B_flat),
                            first_row=cutoff_idx))

                shared_mem.t_Buffer.clear()
                shared_mem.resize(B_flat)
                # restricted DealStructures: same instruments and Factor_dep, fresh Time_dep
                # windowed to t and the landing, fresh Calc_res
                inner_netting_sets = self._restricted_struct(self.netting_sets, cutoff_idx, window_end_idx)
                inner_liabilities = self._restricted_struct(self.liabilities, cutoff_idx, window_end_idx)
                inner_netting_sets.resolve_structure(shared_mem, self.time_grid)
                # TRADABLE half of the fail-loudly guard: live in this fork but no mark => skipped
                marks = inner_netting_sets.tensor_marks()
                skipped = sorted(
                    dd.Instrument.field['Reference'] for dd in inner_netting_sets.dependencies
                    if dd.Instrument.field['Reference'] in tradable_refs
                    and dd.Instrument.field['Reference'] not in marks)
                if skipped:
                    raise RuntimeError(
                        f'inner-fork tradable pricing failed for {skipped} at t={t} — the deal is '
                        f'live in this fork but produced no mark; see the CRITICAL log above for '
                        f'the cause.')
                shared_mem.reset_cashflows(self.time_grid)
                mtm_flat = inner_liabilities.resolve_hedge_structure(
                    shared_mem, self.time_grid)['mtm']
                if mtm_flat.dim() < 2 or mtm_flat.shape[-1] != B_outer * B_inner:
                    # the canonical deal guard swallows exceptions into a scalar-0 mark, which
                    # inside a fork silently corrupts the solver's LABELS - fail loudly here
                    raise RuntimeError(
                        f'inner-fork liability pricing degenerated (shape '
                        f'{tuple(mtm_flat.shape)}, expected (*, {B_outer * B_inner})) — a deal '
                        f'was skipped inside the fork; see the CRITICAL log above for the cause.')
                inner_mtm = mtm_flat.reshape(*mtm_flat.shape[:-1], B_outer, B_inner)

                def _fan(t):
                    # a STATIC leg (off an unsimulated spot) marks with a 1-wide batch, which is a
                    # legitimate mark - broadcast it. Any other width is a shape error and expand
                    # fails loud.
                    if t.shape[-1] == B_outer * B_inner:
                        return t.reshape(*t.shape[:-1], B_outer, B_inner)
                    core = t.squeeze(-1) if t.shape[-1] == 1 else t
                    return core.reshape(*core.shape, 1, 1).expand(*core.shape, B_outer, B_inner)

                # each leg from t as its variation margin settles (`_settled`)
                futures = self._runtime['accounting_mode'] == 'futures'
                inner_trade_tensors = {
                    ref: _fan(self._settled(ref, t[cutoff_idx:], cutoff_idx, shared_mem) if futures
                              else t[cutoff_idx:])
                    for ref, t in marks.items() if ref in tradable_refs}
                # the window stops at the landing, so no terminal row exists to read: `L_T` is None and
                # the horizon stats are not produced
                result = {}
                F_t, F_t1 = {}, {}
                zero_bs = inner_mtm[-2].new_zeros(inner_mtm[-2].shape)   # (B_outer, B_inner)
                for ref in tradable_refs:
                    td = inner_trade_tensors.get(ref)
                    if td is None:
                        # Tradable expired before this fork — zero moves, no position.
                        F_t[ref], F_t1[ref] = zero_bs, zero_bs.expand(at.shape + zero_bs.shape)
                        continue
                    # td (T_inner, B_outer, B_inner) stops short of the landing when the tradable's
                    # last deal event is before it (it expires this step); freeze it at its last (dF == 0).
                    F_t1[ref] = td[np.minimum(at, td.shape[0] - 1).tolist()].clone()
                    F_t[ref] = td[0]
                # market state - every simulated factor's informative state concatenated;
                # factor order is the `stoch_factors_inner` order, identical for t and t+1
                market_t1 = torch.cat(market_t1_parts, dim=0).permute(1, 2, 0).contiguous()
                market_t_parts = []
                market_t_widths = []
                label_scale = []
                for key in self.stoch_factors_inner:
                    if key.type in utils.DimensionLessFactors:
                        continue
                    proc_inner = self.stoch_factors_inner[key]
                    width = 0
                    for block, _kind in proc_inner.reveal_state_at(t, outer_scenario_buffer):
                        b = self._reveal_transform(key, block, _kind).reshape(-1, B_outer)
                        market_t_parts.append(b)
                        width += b.shape[0]
                        if with_grad:
                            # d(revealed)/d(column): a leaf's slope times it is the slope in the
                            # column the net reads, under the returns state too
                            x = block.detach().reshape(-1, B_outer).clone().requires_grad_(True)
                            label_scale.append(1.0 / torch.autograd.grad(
                                self._reveal_transform(key, x, _kind).sum(), x)[0])
                    # the process's differentiable-state-leaf suffixes, so the solver's label
                    # projection maps leaf grads to market columns with no model concept
                    market_t_widths.append(
                        (key, width, tuple(proc_inner.diff_state_leaves())))
                market_t = torch.cat(market_t_parts, dim=0).permute(1, 0).contiguous()
                # exact liability MTM at outer-t and outer-t+1 on the inner draws (same time
                # indexing as F_t1) - not a Jacobian linearization
                mtm_fwd = inner_mtm[cutoff_idx:]                            # (T_inner, B_outer, B_inner)
                # a row's value is its mark plus the cash paid from t to the row before it, as
                # `Bundle._resolve_liability` values the outer liability: a payment is no move
                n = min(ahead, mtm_fwd.shape[0] - 1)
                paid = self._cash(shared_mem, range(cutoff_idx, cutoff_idx + n), B_flat)
                value = mtm_fwd[:n + 1] + torch.cat([paid.new_zeros(1, B_flat), paid]).cumsum(0).reshape(
                    -1, B_outer, B_inner)
                L_t_inner = mtm_fwd[0].clone()                             # outer-t (shared across draws)
                L_t1_inner = value[np.minimum(at, n).tolist()]
                result.update(
                    t=t, cutoff_idx=cutoff_idx, L_T=None,
                    L_t=L_t_inner, L_t1=L_t1_inner, F_t=F_t, F_t1=F_t1,
                    market_t=market_t, market_t1=market_t1)
                if with_grad:
                    result['state_t_leaves'] = state_t_leaves
                    result['state_t_leaf_widths'] = market_t_widths
                    result['market_t_label_scale'] = torch.cat(label_scale).permute(1, 0)
            finally:
                # restore on ANY exit - a mid-fork raise must not leave the state flat-sized
                shared_mem.simulation_batch = borrowed_batch
                shared_mem.fillvalue = borrowed_fill
                shared_mem.t_Buffer.clear()
                shared_mem.t_Scenario_Buffer.clear()

        return result


class NettingSetCalculation(Calculation):
    """A calculation over the trades a book holds under its netting sets: the block judged, its
    `Mapping` read and the trades listed under their sets, and each trade valued off its own
    structure by one scenario valuation of the book compiled once, a trade its compile refuses set
    aside (`base`), which `value` prices over given markets. `SIMM` and `SACCR` are its two."""

    #: `Quasi_Seed`, declared once for the calculations over netting sets.
    QUASI_SEED = F('Quasi_Seed', 'Integer', default=schema.QUASI_SEED,
                   description="The scramble seed every pricing's quasi-random draws run on, each "
                               "trade's inner paths its own whatever is booked beside it")

    def setup(self, params):
        """The block `parameters` judged, completed, its `Mapping` read, the base valuation it
        prices by stated and the book listed - what the run and each of its workers share - and
        the `Parameters` file as it reads, returned. Both files are the parses the context read of
        those the document names, so an override naming another fails on that name."""
        params = self.params = declared_defaults(type(self), params)
        self.mapping, parameters = (self.config.documents[params[key]]
                                    for key in ('Mapping', 'Parameters'))
        self.calc_stats['Parameters'] = parameters.get('version', '')
        self.calc_stats['Quasi_Seed'] = params['Quasi_Seed']
        self.valuation = {
            'Object': 'ScenarioValuation', 'Base_Date': params['Base_Date'],
            'Currency': params['Currency'], 'MCMC_Simulations': params['MCMC_Simulations'],
            'Quasi_Seed': params['Quasi_Seed'], 'Greeks': 'No', 'Deterministic_Kernels': 'Yes',
            'Scenarios': []}
        book = self.config.deals['Deals']['Children']
        loose = [node['Instrument'].field.get('Reference') for node in book
                 if node['Instrument'].field['Object'] != 'NettingCollateralSet']
        if loose:
            raise ValueError('{}: {} sit under no netting set, and the calculation is a netting '
                             'set\'s'.format(type(self).__name__, ', '.join(map(str, loose))))
        self.trades = [(agreement, node) for agreement in book
                       for node in agreement.get('Children', [])]
        return parameters

    @contextlib.contextmanager
    def prepared(self):
        """The config as the run's compile reads it - the valuation calculation and its date - put
        back as it stood on the way out."""
        config = self.config
        calculation, stamped = config.deals['Calculation'], config.params['System Parameters']['Base_Date']
        try:
            config.deals['Calculation'] = self.valuation
            config.params['System Parameters']['Base_Date'] = self.valuation['Base_Date']
            yield
        finally:
            config.deals['Calculation'] = calculation
            config.params['System Parameters']['Base_Date'] = stamped

    def base(self, over=None):
        """`[(value, skipped)]` per trade: the book compiled once as a scenario valuation compiles
        it over the valuation's `Scenarios`, each trade alone under its set, on the price factors
        `over` states in place of the standing ones, and priced as it stands, with the engine's
        sentences for what it skipped inside each trade, the distinct ones spoken at its deals, or
        the verdict the compile stamped on a trade it left out unspoken, an expired one, each deal
        compiled kept under the instrument booked (`built`). A trade whose own compile refuses its
        document by name (`utils.UnpriceableSchedule`) is set aside unvalued, its sentence among them."""
        factors = self.config.params['Price Factors']
        calc = self.compiled = ScenarioValuation(self.config, prec=torch.float64,
                                                 device=utils.calculation_device())
        calc.calc_stats = self.calc_stats
        calc.params = declared_defaults(ScenarioValuation, self.valuation)
        try:
            with utils.CapturedErrors() as heard:
                self.config.params['Price Factors'] = dict(factors, **(over or {}))
                self.shared = calc.update_factors(calc.params, self.valuation['Base_Date'])
                calc.netting_sets = DealStructure(Aggregation('root'), store_results=True)
                for agreement, node in self.trades:
                    try:
                        calc.set_deal_structures([dict(agreement, Children=[node])], calc.netting_sets,
                                                 self.shared.one, deal_level_mtm=True)
                    except utils.UnpriceableSchedule:
                        # a census names the trade and values the rest: its compile attached nothing
                        # and stamped and counted the deal it refused
                        continue
                self.built = {deal.Instrument.resolved_from or deal.Instrument: deal for deal in itertools.chain(
                    calc.netting_sets.deals(), (structure.obj for structure in calc.netting_sets.structures()))}
                self.results = [getattr(self.built.get(node['Instrument']), 'Calc_res', {}) for _, node in self.trades]
                values = self.value([{}])[0]
        finally:
            self.config.params['Price Factors'] = factors
        # the engine says so in so many words, wherever it skips a deal or a structure
        skipped = [(deal, said) for deal, said in heard.said if 'skipp' in said.lower()]
        found = []
        for (_, node), value in zip(self.trades, values):
            references = {deal['Instrument'].field.get('Reference') for _, deal in schema.walk([node])}
            mine = list(dict.fromkeys(said for deal, said in skipped if deal in references))
            stamped = getattr(node['Instrument'], 'unpriced_because', None)
            if value is None and not mine and stamped is not None:
                # left out as expired, which logs no error: the compile's own verdict says why
                mine = [str(stamped)]
            found.append((value, mine if value is not None else
                          mine + ['the trade itself was not valued']))
        return found

    def value(self, scenarios):
        """Per scenario of `scenarios`, the markets of one pass (`ScenarioValuation.priced`), each
        trade's value in the calculation currency off its own structure, None where it was not
        valued."""
        self.compiled.priced(self.shared, scenarios)
        return [[result['Value'][..., column].item() if 'Value' in result else None
                 for result in self.results] for column in range(len(scenarios))]


class SIMM(NettingSetCalculation):
    """ISDA SIMM sensitivities by bump and revaluation: the CRIF of a book of netting sets, one
    compile and its market moves the scenarios of one valuation (`ScenarioValuation`).

    MARKET PRICES -> PRICE FACTORS -> MTM. A trade is a booked structure under a netting set, never
    its legs. The set is compiled once, each market input a trade's own dependency walk names moved
    by ISDA's definition of the sensitivity to it, and the moves are scenarios priced in passes,
    each beside the standing market, each trade read off its own structure: a trade's change over
    the shift is a CRIF row. A Monte Carlo pricer draws a trade's inner paths off `Quasi_Seed`
    alone, whatever is booked or priced beside it, so each trade draws the same paths on the
    standing market and on every move and each change is one of common random numbers. A moved
    benchmark quote rides its curve family's calibration Jacobian, `theta* + J (q - q0)`, off one
    solve per coupled set at the run's bootstrap, exact to first order in the move.

    How a factor moves is the methodology and lives here: a basis point on each benchmark quote of
    a curve, split linearly between the vertices either side of its maturity, the survival curves
    solved on the curve re-solved on it; a basis point of spread on each quote of a survival curve,
    its block re-solved, split between the credit vertices either side of its tenor; a basis point
    on every node of a cross-currency basis; a basis point on the breakevens an inflation curve is
    defined by, the quotes of the block that solves it re-solved, else its nodes' own, one row; a
    percent of a spot, of a currency's price in the calculation currency, or of every price factor
    of a commodity at once, its spot and each delivery of its forward curve, the factors a mapping
    states under one qualifier being one commodity; and a point of vol in a TENT on each vertex -
    the surface given a pillar at every vertex expiry it lacks, read off its own interpolation, the
    set compiled on it so the base and every move share one grid, then each vertex alone moved, so
    an option's vega lands on its own expiry and the rows sum to the parallel move. A Skew or an
    SVI surface gains a pillar only past its ends (`Factor2D.augmented`), so a vertex moves the
    pillars its tent reaches and an option expiring between two pillars has its vega land on the
    vertices whose tents reach them. A vol space gains a slice at each vertex expiry it lacks, every
    node of its other two columns (`Factor3D.augmented`), so a swaption's or a caplet's vega lands
    on its own expiry, the underlying tenor summed over, and a rate vertex moves each vol of its
    slice a percent of itself, its row ISDA's vol-weighted vega. A model's parameters a configured
    block fits to option quotes (`bootstrappers.OptionQuoteFamily`) move by the same point in the
    tent on each vertex reaching a quote's expiry: every quote's implied vol up the point times its
    expiry's weight there, the block fitted again by its family off the standing parameters
    (`refitted`), and the trade priced on the refit in a pass of its own against the standing
    market in one of its own, a delta move holding the parameters. Where the rows land - risk type,
    qualifier, bucket, labels - is the bank's `Mapping`, held to `utils.FactorRiskClass`; a trade's
    product class is the `Product_Class` it states, else read off its walk, the one class among
    Credit, Equity and Commodity its factors are of, RatesFX where they are of none, a walk of
    more than one refused by name (`product_class`); the rate and vol vertices are the regime's `Parameters`, the credit
    vertices the methodology's; the regimes margin is posted and collected under are the
    agreement's own terms, declared on the netting set. A shift other than ISDA's is scaled to it.

    `Method: Graph` moves nothing: the set is priced once on a tape and each trade differentiated
    by one backward pass, each of its moves a row as the derivative of the move at a zero shift
    (`tangent`), the limit of the difference `Bump` reads; a fitted model's vega, which no
    backward pass differentiates, is refused by name.

    MARKET PRICES ARE A CONDITION: an interest rate or a survival curve a trade reads that no
    configured family bootstraps, and that is no child of a curve one does, refuses by name. A leg
    the engine skips is reported per trade in its own sentence and the trade's rows written
    regardless; a trade whose own compile refuses its document by name is set aside, reported
    unvalued in that sentence and writing no row (`base`).
    """
    #: The CRIF risk types the run moves: the risk class each belongs to and how its factor moves -
    #: a basis point on each benchmark quote of the curve's block, on every node of a basis or on
    #: the breakevens an inflation curve is defined by, a basis point of spread on each quote of a
    #: survival curve's block, a percent of a currency's price in the calculation currency, of a
    #: spot or of a commodity's price factors together, a point of vol per vertex, or on a rate
    #: space each vol of the vertex's slice a percent of itself, in whichever convention the space
    #: declares (ISDA's vol-weighted vega, `weighted`); the curve benchmarks quoted as a price,
    #: which no basis point moves; and per `Surface_Type` the block a point of vega moves and the
    #: column its expiry is in, the level being the last, a vol space stating none and read as
    #: Explicit, its expiry the second of its four columns - a Skew smile is added to its ATM level,
    #: so moving the level holds its skew, and the surface owns what a point adds to a level
    #: (`Factor2D.vol_point`). ISDA's Risk_InflationVol and Risk_CreditVol are not here, the engine
    #: having no inflation or credit vol factor type, so a mapping naming either is refused as one
    #: naming any type not here is.
    MOVES = {'Risk_IRCurve': ('InterestRate', 'quote'),
             'Risk_XCcyBasis': ('InterestRate', 'parallel'),
             'Risk_Inflation': ('InterestRate', 'inflation'),
             'Risk_FX': ('FX', 'fx'), 'Risk_Equity': ('Equity', 'spot'),
             'Risk_Commodity': ('Commodity', 'commodity'),
             'Risk_IRVol': ('InterestRate', 'weighted'), 'Risk_FXVol': ('FX', 'vega'),
             'Risk_EquityVol': ('Equity', 'vega'), 'Risk_CommodityVol': ('Commodity', 'vega'),
             'Risk_CreditQ': ('Credit', 'cds'), 'Risk_CreditNonQ': ('Credit', 'cds')}
    #: The vertices a credit spread's rows land on, the methodology's: the parameters file weighs
    #: credit by bucket and names none.
    CREDIT_VERTICES = ('1y', '2y', '3y', '5y', '10y')
    #: ISDA's product class of each risk class of the engine's; a cross-class factor rides the
    #: factor it is read beside and names none.
    PRODUCT_CLASSES = {'InterestRate': 'RatesFX', 'FX': 'RatesFX', 'Credit': 'Credit',
                       'Equity': 'Equity', 'Commodity': 'Commodity'}
    OUTRIGHTS = ('FXForwardDeal',)
    VOL_PILLARS = {'Skew': ('ATM_Vol', 0), 'Malz': ('Surface', 1), 'Explicit': ('Surface', 1),
                   'SVI': ('a', 0)}
    #: The moves of a vol surface: a point of vol on a vertex, or a percent of each vol there.
    VEGAS = ('vega', 'weighted')
    #: What the margin calculation reads off a CRIF, in the order it is written, `Amount` in the
    #: calculation currency.
    CRIF_COLUMNS = ('TradeID', 'Counterparty', 'PostRegulations', 'CollectRegulations',
                    'ProductClass', 'RiskType', 'Qualifier', 'Bucket', 'Label1', 'Label2',
                    'Amount', 'AmountUSD')
    #: One move of one market input: the factor its rows are reported under, that factor's
    #: coordinates, `[(Label1, weight)]` its amount is split by and the move itself - a key `move`
    #: turns into price factors.
    Bump = namedtuple('Bump', 'factor coordinates split move')
    #: The methodology's risk classes the margin aggregates: per class its section of the
    #: parameters file and the keys read there, the name the class correlations know it by, and the
    #: risk types of its delta and of its vega, whose rows margin its curvature too.
    RiskClass = namedtuple('RiskClass', 'section keys name deltas vega')
    RISK_CLASSES = {
        'InterestRate': RiskClass(
            'ir', ('rw', 'ccy', 'con', 'rho', 'rho_inter', 'hvr', 'bucket_vol_map'), 'IR',
            ('Risk_IRCurve', 'Risk_Inflation', 'Risk_XCcyBasis'), 'Risk_IRVol'),
        'CreditQ': RiskClass('crq', ('rw', 'con', 'rho_intra', 'rho_inter'), 'CSR (Q)',
                             ('Risk_CreditQ',), None),
        'CreditNonQ': RiskClass('crnq', ('rw', 'con', 'rho_intra', 'rho_inter'), 'CSR (NQ)',
                                ('Risk_CreditNonQ',), None),
        'Equity': RiskClass('eq', ('rw', 'con', 'rho_intra', 'rho_inter', 'hvr'), 'Equity',
                            ('Risk_Equity',), 'Risk_EquityVol'),
        'Commodity': RiskClass('cm', ('rw', 'con', 'rho_intra', 'rho_inter', 'hvr'), 'Commodity',
                               ('Risk_Commodity',), 'Risk_CommodityVol'),
        'FX': RiskClass('fx', ('rw', 'ccy', 'con', 'rho', 'hvr', 'high'), 'FX', ('Risk_FX',),
                        'Risk_FXVol')}
    #: The margins of a risk class, and the directions a set's margin is read in, each under the
    #: regime its agreement declares: posted on the rows' negation, collected on them as written.
    MARGINS = ('Delta', 'Vega', 'Curvature')
    DIRECTIONS = (('Posted', 'PostRegulations', -1.0), ('Collected', 'CollectRegulations', 1.0))
    #: The methodology's constants: a vega's vol is its delta weight over a fortnight at the 99th
    #: percentile, a curvature scales an expiry by half a fortnight's share of it and its lambda
    #: reads the 99.5th, a residual bucket aggregates apart, and an equity volatility index takes
    #: no curvature.
    FORTNIGHT, RESIDUAL, VOLATILITY_INDICES = 14.0, 'Residual', '12'
    Q99, Q995 = scipy.stats.norm.ppf([0.99, 0.995])
    fields = [
        F('Base_Date', 'Date', shown='',
          description='The day the run values the book at, every date in it measured from this '
                      'one'),
        F('Currency', 'Text',
          description='The calculation currency the CRIF amounts are in'),
        F('Mapping', 'Text',
          description='Path to the regime mapping: per price factor its SIMM coordinates, or null '
                      'where ISDA names no risk factor for it'),
        F('Parameters', 'Text',
          description='Path to the ISDA SIMM parameters file, whose interest-rate weights name the '
                      'vertices the rate and vol rows land on'),
        F('Horizon', 'Text', default='Horizon_10d',
          description='The horizon of the parameters file the vertices and the margin are read '
                      'under'),
        F('Method', 'Text', default='Bump', values=['Bump', 'Graph'],
          description='Bump reads each row off the set revalued once per move, Graph as the '
                      'move\'s derivative off one backward pass per trade'),
        F('Workers', 'Integer', default=1,
          description='Processes the moves, or under Graph the trades, are dealt over, each on a '
                      'context of its own; 1 values them in this one'),
        F('Rate_Shift', 'Float', default=1.0,
          description='Basis points a benchmark quote, a curve node, a basis, a credit spread or a '
                      'breakeven moves by, ISDA\'s one; another is scaled to it'),
        F('Spot_Shift', 'Float', default=1.0,
          description='Percent a spot, a currency\'s price or a commodity\'s prices move by, '
                      'relative, ISDA\'s one; another is scaled to it'),
        F('Vol_Shift', 'Float', default=1.0,
          description='Points of implied vol a vertex moves by, or on a rate space percent of each '
                      'vol, ISDA\'s one; another is scaled to it'),
        ScenarioValuation.BATCH_SIZE,
        ScenarioValuation.MCMC_SIMULATIONS,
        NettingSetCalculation.QUASI_SEED
    ]

    def setup(self, params):
        """The run's inputs read and its book listed - what the run and each of its workers share."""
        from .bootstrappers import (FAMILIES, OptionQuoteFamily, SurvivalProb, bootstrap_writers,
                                    market_prices_for)

        parameters = super(SIMM, self).setup(params)
        params = self.params
        self.graph = params['Method'] == 'Graph'
        self.valuation['Batch_Size'] = params['Batch_Size']
        if self.graph:
            # the compile's leaves on the tape, each trade's taped value kept (`base`)
            self.valuation['Greeks'] = 'First'
        missing = ['a non-zero ' + name for name in ('Rate_Shift', 'Spot_Shift', 'Vol_Shift')
                   if not params[name]]
        if missing:
            raise ValueError('SIMM: the calculation states no {}'.format(', '.join(missing)))
        try:
            horizon = self.parameters = parameters['horizons'][params['Horizon']]
            weights = next(iter(horizon['ir']['rw']['Delta']['Volatility'].values()))['Weight']
        except (AttributeError, KeyError, StopIteration, TypeError):
            raise ValueError('SIMM: {} carries no interest-rate delta weights by tenor under {}, '
                             'which name the vertices'.format(params['Parameters'],
                                                              params['Horizon']))
        missing = [] if 'class_rho' in horizon else ['class_rho']
        missing += ['{}.{}'.format(stated.section, key) for stated in self.RISK_CLASSES.values()
                    for key in stated.keys if key not in horizon.get(stated.section, {})]
        if missing:
            raise ValueError('SIMM: {} carries no {} under {}, which the margin reads'.format(
                params['Parameters'], ', '.join(missing), params['Horizon']))
        self.vertices = sorted(((label, self.years(label)) for label in weights),
                               key=lambda vertex: vertex[1])
        self.credit_vertices = [(label, self.years(label)) for label in self.CREDIT_VERTICES]
        self.shifts = {'quote': params['Rate_Shift'], 'parallel': params['Rate_Shift'],
                       'inflation': params['Rate_Shift'], 'cds': params['Rate_Shift'],
                       'spot': params['Spot_Shift'], 'fx': params['Spot_Shift'],
                       'commodity': params['Spot_Shift'], 'vega': params['Vol_Shift'],
                       'refit': params['Vol_Shift'], 'weighted': params['Vol_Shift'] * 0.01}
        # the families fitting a model's parameters to option quotes, the vols a point of vega moves
        self.fitting = {family.__name__: family for family in FAMILIES
                        if issubclass(family, OptionQuoteFamily)}
        self.universe = set(self.config.factor_universe()['resolved'])
        prices = self.config.params['Market Prices']
        # what a configured family solves, and nothing a family the configuration omits carries
        self.claimed = {name for family, entry in self.config.params[
            'Bootstrapper Configuration'].items() for name in market_prices_for(
            family, prices, declared=entry.get(schema.PRICES_KEY) if isinstance(entry, dict) else None)}
        # the survival curves the book reads, which a move of a curve they solve on re-solves
        self.credit = {name for name in bootstrap_writers(prices, self.universe)
                       if utils.check_rate_name(name)[0] == SurvivalProb.market_factor_type}

    @staticmethod
    def years(label):
        """A tenor `label` - a vertex, a credit quote's `Tenor` - in years of 365 days, a month
        365/12 of them, as the methodology counts."""
        return int(label[:-1]) * {'w': 7.0, 'm': 365 / 12.0, 'y': 365.0}[label[-1].lower()] / 365.0

    @classmethod
    def run(cls, context, overrides=None):
        """Runs SIMM on `context`, the book compiled once and its market moves the scenarios of one
        valuation of it: `(calculation, output)`, the CRIF under `output['Results']['CRIF']`.
        `Workers` above one values the book here and deals what it reaches in turn over that many
        processes, each compiling it on a context of its own off the price factors the run started
        from (`shard`); the CRIF is the same to the bit either way."""
        params = cls.parameters(context, overrides)
        calc = cls(context)
        calc.setup(params)
        count = worker_count(calc.params['Workers'])
        if count == 1:
            return calc, calc.execute(params)
        # the base alone is valued here, and a calibration's tape crosses no process
        calc.valuation['Greeks'] = 'No'
        # a worker calibrates where this process did: a fit warm started off its own answer moves
        market = copy.deepcopy(context.params['Price Factors'])
        with calc.prepared():
            base = calc.base()
            work, queue = calc.reach(base), mp.Queue()
            values = dict(pair for answer in gathered([mp.Process(
                target=partial(shielded, cls.shard, job, queue), args=(
                    context, calc.params, work[job::count], job, queue, market))
                for job in range(min(count, len(work)))], queue)
                for pair in answer['Values'].items())
            return calc, calc.report(base, values)

    @classmethod
    def shard(cls, context, params, work, job, queue, market):
        """A worker's share of what a run reaches, valued on a context of its own holding `market`,
        the price factors the run started from, calibrated and compiled once over its moves, an
        artifact crossing no process: `{(trade, move): change}` (`values`), or under Graph
        `{(trade, move): derivative}` (`derivatives`)."""
        context.params['Price Factors'] = market
        calc = cls(context)
        calc.setup(params)
        with calc.prepared():
            calc.base(() if calc.graph else [move for move, _ in work])
            queue.put({'Job': job, 'Values': calc.values(work)})

    def execute(self, params):
        """The run in this process alone; `run` deals what it reaches over workers."""
        self.setup(params)
        with self.prepared():
            base = self.base(() if self.graph else dict.fromkeys(
                bump.move for bumps in self.bumped for bump in bumps))
            return self.report(base, self.values(self.reach(base)))

    @contextlib.contextmanager
    def prepared(self):
        """The config as the run's compile reads it - the valuation calculation and its date, and
        the market prices as `calibrate` declares them - put back on the way out, with each trade's
        moves, classes and agreements. The curves the calibration solves stay, as a bootstrap leaves them."""
        authored = dict(self.config.params['Market Prices'])
        with super(SIMM, self).prepared():
            try:
                self.calibrate()
                self.bumped, self.classes = [], []
                for index, (agreement, node) in enumerate(self.trades):
                    walk = self.walk(index)
                    self.bumped.append(self.bumps(index, walk))
                    self.classes.append(self.product_class(walk, node))
                    self.agreement(agreement['Instrument'].field.get('Reference'))
                yield
            finally:
                self.config.params['Market Prices'].update(authored)

    def calibrate(self):
        """The curves the book reads solved from their quotes, each coupled set publishing its
        calibration for a quote move to ride (`requoted`) whatever its blocks declare, which then
        declare no ride, so the compile mints the curves the bootstrap solved. Where the valuation
        is differentiated (Graph) every curve, survival and inflation block keeps its solve on the
        tape (`Quote_Sensitivity`), the re-solve a move differences being its family's Jacobian
        there."""
        from . import bootstrappers

        prices = self.config.params['Market Prices']
        if self.valuation['Greeks'] != 'No':
            taped = {family.market_factor_type for family in (
                bootstrappers.InterestRate, bootstrappers.SurvivalProb,
                bootstrappers.InflationRate)}
            prices.update({name: dict(block, instrument=dict(
                block['instrument'], Quote_Sensitivity='Yes')) for name, block in prices.items()
                if utils.check_rate_name(name)[0] in taped})
        curves = {name: block for name, block in prices.items()
                  if utils.check_rate_name(name)[0] == bootstrappers.InterestRate.market_factor_type}

        def declaring(propagation):
            prices.update({name: dict(block, instrument=dict(
                block['instrument'], Quote_Propagation=propagation))
                for name, block in curves.items()})

        # every set's operator must stand at once for the moves to ride, whatever the store held
        self.config.artifacts.size = max(self.config.artifacts.size, len(curves))
        declaring('Linear')
        self.config.bootstrap(wanted=self.universe)
        # a ride to the quotes standing is the solved curve at the cost of a mispricing per set
        declaring('No')

    def report(self, base, values):
        """The run's results off the book's `base` and the changes its moves made (`values`), or
        under Graph their derivatives: the CRIF, a row per trade and the margin off the CRIF
        (`margins`)."""
        trades = [self.trade(index, base, values) for index in range(len(self.trades))]
        crif = self.frame(trades)
        self.output = dict({'CRIF': crif, 'Trades': pd.DataFrame(
            [dict({key: value for key, value in trade.items() if key != 'Rows'},
                  Skipped='; '.join(trade['Skipped']), Written=len(trade['Rows']))
             for trade in trades],
            columns=['TradeID', 'NettingSet', 'ProductClass', 'Value', 'Moves', 'Written',
                     'Skipped'])}, **self.margins(crif))
        return {'Stats': self.calc_stats, 'Results': self.output}

    def coordinates(self, factor, trade):
        """`factor`'s SIMM coordinates off the mapping, None where it carries no risk factor, held
        to the engine's risk class of its type, a cross-class type taking its risk type's, and a
        vega risk type to a vol surface or to a model's parameters a configured block fits to
        option quotes (`fitted`), which take no other."""
        if factor not in self.mapping['Factors']:
            raise ValueError('SIMM: trade {} reads {}, and the mapping states nothing for it - '
                             'state its SIMM coordinates, or null where ISDA names no risk factor '
                             'for it'.format(trade, factor))
        stated = self.mapping['Factors'][factor]['SIMM']
        if stated is None:
            return None
        kind = self.MOVES.get(stated.get('RiskType'))
        if kind is None:
            raise ValueError('SIMM: {} maps to {}, and the risk types moved here are {}'.format(
                factor, stated.get('RiskType'), ', '.join(sorted(self.MOVES))))
        factor_type = utils.check_rate_name(factor)[0]
        risk_class = utils.FactorRiskClass[factor_type]
        # a cross-class factor's class is inherited: a basis's is the commodity's it rides
        if risk_class not in (kind[0], 'CrossClass'):
            raise ValueError('SIMM: {} is a factor of the {} class and maps to {}, a risk type of '
                             'the {} class'.format(factor, risk_class, stated['RiskType'], kind[0]))
        fitted = self.fitted(factor)
        if fitted is not None and kind[1] != 'vega':
            raise ValueError('SIMM: {} maps to {}, and a model\'s parameters move by a point of '
                             'vega on the option quotes they are fitted to - map it to an FX, '
                             'equity or commodity vega, or null'.format(factor, stated['RiskType']))
        if fitted is not None and fitted[1] is None:
            raise ValueError('SIMM: {} maps to {}, and no block a configured family fits it to '
                             'quotes the vols a point of vega moves - quote them and configure '
                             'its family, or map it null'.format(factor, stated['RiskType']))
        if kind[1] in self.VEGAS and fitted is None and factor_type not in (
                utils.TwoDimensionalFactors + utils.ThreeDimensionalFactors):
            raise ValueError('SIMM: {} maps to {}, and a point of vega moves a vol surface or '
                             'the option quotes a configured family fits a model\'s parameters '
                             'to'.format(factor, stated['RiskType']))
        return dict({'Qualifier': '', 'Bucket': '', 'Label1': '', 'Label2': ''}, **stated)

    def fitted(self, factor):
        """`(family, block)` where `factor` is a model's parameters a family fits to option quotes:
        that family, and the `Market Prices` block a configured one fits them to, None where none
        does; None where `factor` is no such model's."""
        from .bootstrappers import bootstrap_writers

        family = self.fitting.get(utils.check_rate_name(factor)[0])
        return None if family is None else (family, next(iter(bootstrap_writers(
            self.config.params['Market Prices'], {factor}) & self.claimed), None))

    def product_class(self, walk, node):
        """A trade's product class: the `Product_Class` it states, one of the methodology's four
        or refused by name, else off the factors its `walk` reads (`PRODUCT_CLASSES`), the one
        class among Credit, Equity and Commodity they are of, RatesFX where they are of none, its
        curves and currencies being every trade's, and refused by name where they are of more than
        one."""
        field, named = node['Instrument'].field, sorted(set(self.PRODUCT_CLASSES.values()))
        stated = field['Product_Class']
        if stated:
            if stated not in named:
                raise ValueError('SIMM: trade {} states the product class {}, and the methodology '
                                 'names {}'.format(field.get('Reference'), stated, ', '.join(named)))
            return stated
        classes = sorted({self.PRODUCT_CLASSES[utils.FactorRiskClass[kind]] for kind in {
            utils.check_rate_name(factor)[0] for factor in walk}
            if utils.FactorRiskClass[kind] in self.PRODUCT_CLASSES} - {'RatesFX'})
        if len(classes) > 1:
            raise ValueError('SIMM: trade {} reads factors of the {} classes - state its '
                             'Product_Class, one of {}'.format(
                                 field.get('Reference'), ' and '.join(classes), ', '.join(named)))
        return classes[0] if classes else 'RatesFX'

    def agreement(self, reference):
        """What the CRIF carries of the agreement a trade sits under: the netting set's reference
        as its counterparty - the id a margin is reconciled by - and the regimes it declares margin
        posted and collected under, each a term of the agreement a blank one refuses by name."""
        terms = next(agreement['Instrument'].field for agreement, _ in self.trades
                     if agreement['Instrument'].field.get('Reference') == reference)
        regimes = {key: terms.get(field) or '' for key, field in (
            ('PostRegulations', 'Post_Regulations'), ('CollectRegulations', 'Collect_Regulations'))}
        blank = [field for field, regime in regimes.items() if not regime]
        if blank:
            raise ValueError('SIMM: the netting set {} declares no {} - the regimes margin is '
                             'posted and collected under are terms of the agreement'.format(
                                 reference, ' or '.join(blank)))
        return dict(regimes, Counterparty=reference)

    def walk(self, index):
        """The price factors trade `index` reads, booked alone under its netting set, refused by
        name where one is missing or an interest rate or a survival curve no configured family
        bootstraps - a curve pasted in as nodes is no margin."""
        from . import bootstrappers

        agreement, node = self.trades[index]
        reference, deals = node['Instrument'].field.get('Reference'), self.config.deals['Deals']
        self.config.deals['Deals'] = {'Children': [dict(agreement, Children=[node])]}
        try:
            universe = self.config.factor_universe()
        finally:
            self.config.deals['Deals'] = deals
        if universe['missing']:
            raise ValueError('SIMM: trade {} reads {}, which the market data does not '
                             'carry'.format(reference, ', '.join(universe['missing'])))
        families = {family.__name__: family.market_factor_type + '.' for family in (
            bootstrappers.InterestRate, bootstrappers.SurvivalProb)}

        def quoted(rate):
            return families[rate[0]] + '.'.join(rate[1:]) in self.claimed or (
                rate[0] == 'InterestRate' and len(rate) > 2 and quoted(rate[:-1]))

        unquoted = [name for name in universe['resolved'] if utils.check_rate_name(name)[0] in
                    families and not quoted(utils.check_rate_name(name))]
        if unquoted:
            raise ValueError(
                'SIMM: trade {} reads {}, which no InterestRatePrices or SurvivalProbPrices '
                'block a configured family claims bootstraps and which is no spread over a curve '
                'one does. Market prices are a condition of the calculation - quote the curve '
                '(bootstrappers.knot_prices authors an interest rate block on its own knots) and '
                'configure its family'.format(reference, ', '.join(unquoted)))
        return universe['resolved']

    def bumps(self, index, walk):
        """Every move ISDA defines a sensitivity of trade `index` by, in a fixed order: each
        benchmark quote of every curve and survival block its `walk` stands on, then each other
        mapped factor, the price factors of a commodity in one and a model's parameters a vertex
        at a time."""
        from . import bootstrappers
        from .bootstrappers import bootstrap_precedents, bootstrap_writers, quote_nodes

        reference = self.trades[index][1]['Instrument'].field.get('Reference')
        prices, factors = self.config.params['Market Prices'], self.config.params['Price Factors']
        curves = bootstrappers.InterestRate
        families = {family.market_factor_type: family for family in (
            curves, bootstrappers.SurvivalProb)}
        fitting = {family.market_factor_type for family in self.fitting.values()}
        # an inflation curve moves on all its breakevens at once, one row, so its block lists none;
        # a fitted model moves by its vols alone, so what its fit stands on is no move of its own
        admitted = set(families) | {bootstrappers.InflationRate.market_factor_type} | fitting
        writers = bootstrap_writers(prices, walk)
        others = sorted(name for name in writers if utils.check_rate_name(name)[0] not in admitted)
        if others:
            raise ValueError('SIMM: trade {} reads what {} writes, and a move here re-solves the '
                             'curve, credit and inflation families and refits a model to option '
                             'quotes alone'.format(reference, ', '.join(others)))
        moves, base_date = [], self.config.params['System Parameters']['Base_Date']
        entries = self.config.params['Bootstrapper Configuration']
        blocks = {name: block['instrument'] for family in families.values()
                  for name, block in family.blocks(entries.get(family.__name__), prices).items()}
        for block in sorted(name for name in bootstrap_precedents(self.config.params, {
                name for name in writers if utils.check_rate_name(name)[0] not in fitting})
                            if utils.check_rate_name(name)[0] in families):
            rate = utils.check_rate_name(block)
            family = families[rate[0]]
            factor = utils.check_tuple_name(utils.Factor(family.__name__, rate[1:]))
            stated = self.coordinates(factor, reference)
            instrument = blocks[block]
            used = family.used_quotes(instrument, block)
            # what moves a price factor in place re-solves no block, so no block may read one
            read = sorted(curve for curve in {instrument['Discount_Rate']} |
                          curves.benchmark_curves(instrument, block)
                          if curve and curves.market_factor_type + '.' + curve not in prices
                          ) if family is curves else []
            if read or any(point['DealType'] in self.OUTRIGHTS for point in used) or (
                    stated is not None and self.MOVES[stated['RiskType']][1] not in (
                        'quote', 'cds')):
                raise ValueError(
                    'SIMM: {} quotes {} in {}{}{} - a basis point moves a curve quoted in rates, '
                    'priced off curves quoted so and mapped Risk_IRCurve'.format(
                        block, factor, ', '.join(sorted({point['DealType'] for point in used})),
                        ' priced off {}'.format(', '.join(read)) if read else '',
                        ' and mapped {}'.format(stated['RiskType']) if stated else ''))
            if stated is None:
                continue
            if family is curves:
                discount = instrument['Discount_Rate'] or '.'.join(rate[1:])
                vertices, tenors = self.vertices, curves.quote_knots(
                    quote_nodes(used, discount), base_date, 'ACT_365', self.config.holidays)
            else:
                # a credit quote's sensitivity is at its tenor's vertex, as ISDA quotes them
                vertices = self.credit_vertices
                tenors = [self.years(point['Tenor']) for point in used]
            positions = [position for position, point in enumerate(
                schema.quote_table(family, instrument, block)) if point in used]
            moves.extend(self.Bump(factor, stated, utils.vertex_weights(tenor, vertices),
                                   (self.MOVES[stated['RiskType']][1], block, position))
                         for position, tenor in zip(positions, tenors))

        currency = self.valuation['Currency']
        for factor in walk:
            stated = self.coordinates(factor, reference)
            kind = None if stated is None else self.MOVES[stated['RiskType']][1]
            rate = utils.check_rate_name(factor)
            if kind == 'quote' and not any(move.factor == factor for move in moves):
                raise ValueError('SIMM: {} maps to Risk_IRCurve, which moves a curve by its '
                                 'quotes, and no InterestRatePrices block quotes it - map it null '
                                 'where it rides on its parent'.format(factor))
            elif kind == 'inflation':
                # the breakevens a curve is defined by are its block's quotes where one solves it
                moves.append(self.Bump(factor, stated, [('', 1.0)], (kind, factor) + tuple(
                    sorted(bootstrap_writers(prices, {factor}) & self.claimed))))
            elif kind in ('parallel', 'spot') or (kind == 'fx' and rate[1] != currency):
                moves.append(self.Bump(factor, stated, [('', 1.0)], (kind, factor)))
            elif kind == 'commodity' and not any(move.coordinates == stated for move in moves):
                # the price factors a mapping states under one qualifier are one commodity
                moves.append(self.Bump(factor, stated, [('', 1.0)], (kind,) + tuple(sorted(
                    name for name in walk if self.coordinates(name, reference) == stated))))
            elif kind == 'vega' and rate[0] in self.fitting:
                family, block = self.fitted(factor)
                if self.graph:
                    raise ValueError('SIMM: {} maps to {}, a point of vega on the quotes of {} '
                                     'refitted, which Method Graph does not differentiate - run '
                                     'Method Bump'.format(factor, stated['RiskType'], block))
                _, instrument = self.configured(family, block)
                # a vertex whose tent reaches no quote moves nothing a refit could read
                moves.extend(self.Bump(factor, stated, [(label, 1.0)], ('refit', factor, label))
                             for label, _ in self.vertices
                             if any(self.tent(family, block, instrument, label)))
            elif kind in self.VEGAS:
                surface = factors[factor].get('Surface_Type', 'Explicit')
                if surface not in self.VOL_PILLARS:
                    raise ValueError('SIMM: {} is a {} surface, and a point of vega moves the vols '
                                     'of a {} one'.format(factor, surface,
                                                          ', '.join(self.VOL_PILLARS)))
                moves.extend(self.Bump(factor, stated, [(label, 1.0)], (kind, factor, label))
                             for label, _ in self.vertices)
        return moves

    def move(self, move, tangent=False):
        """The price factors `move` writes over the standing ones, a vol surface's over the one the
        set is compiled on (`surfaces`), a model's parameters refitted (`refitted`); with
        `tangent`, what it writes to first order in its shift, a curve quote's ride alone, the
        survival curves solved on it chained on their tape (`calibrate`)."""
        factors, kind, name = self.config.params['Price Factors'], move[0], move[1]
        base = self.config.params['System Parameters']['Base_Currency']
        spot = 1.0 + self.params['Spot_Shift'] / 100.0
        if kind == 'quote':
            return self.requoted(name, move[2], tangent)
        if kind == 'cds':
            return self.resolved({name}, {}, move[2])
        if kind == 'refit':
            return self.refitted(name, move[2])
        if kind == 'parallel':
            curve = factors[name]['Curve']
            return {name: dict(factors[name], Curve=utils.Curve(
                curve.meta, curve.array + np.array([0.0, self.params['Rate_Shift'] * 1e-4])))}
        if kind == 'inflation' and move[2:]:
            return self.reinflated(name, move[2])
        if kind == 'inflation':
            # each node is a growth rate r whose breakeven, exp(r) - 1, the basis point moves
            curve = factors[name]['Curve']
            tenors, rates = curve.array.T
            step = self.params['Rate_Shift'] * 1e-4 * np.exp(-rates)
            return {name: dict(factors[name], Curve=utils.Curve(curve.meta, np.column_stack((
                tenors, rates + (step if tangent else np.log1p(step))))))}
        if kind == 'commodity':
            moved = {}
            for other in move[1:]:
                type_name = utils.check_rate_name(other)[0]
                structural, values = schema.partition_factor(type_name, factors[other])
                # a commodity's price is every value its factors hold, a spot's and each delivery's
                moved[other] = schema.apply_values(type_name, structural, {
                    key: np.multiply(value, spot) for key, value in values.items()})
            return moved
        if kind == 'fx' and utils.check_rate_name(name)[1] == base:
            # a currency's price in the calculation currency is its spot over that currency's,
            # so the base currency's - whose own spot is one - rises by every other falling
            return {other: dict(block, Spot=block['Spot'] * (2.0 - spot) if tangent else
                                block['Spot'] / spot)
                    for other, block in factors.items()
                    if utils.check_rate_name(other)[0] == 'FxRate'
                    and utils.check_rate_name(other)[1] != base}
        if kind in ('fx', 'spot'):
            return {name: dict(factors[name], Spot=factors[name]['Spot'] * spot)}
        block = self.surfaces[name]
        held, column = self.VOL_PILLARS[block.get('Surface_Type', 'Explicit')]
        rows = block[held].array.copy()
        point = self.params['Vol_Shift'] * 0.01 * np.array([dict(
            utils.vertex_weights(t, self.vertices)).get(move[2], 0.0) for t in rows[:, column]])
        # a rate vertex moves each vol a percent of itself, the one rule in either convention
        rows[:, -1] += rows[:, -1] * point if kind == 'weighted' else riskfactors.Factor2D.vol_point(
            block, point, tangent)
        return {name: dict(block, **{held: utils.Curve(block[held].meta, rows)})}

    def requoted(self, block, position, tangent=False):
        """Every curve of `block`'s coupled set with a basis point on its quote `position`, ridden
        off the calibration `calibrate` published, `theta* + J (q - q0)`, and written as the
        family writes a solved curve, with the survival curves solved on one re-solved on them
        (`resolved`), or with `tangent` the ride alone - nothing on the config written."""
        from . import bootstrappers

        config, family = self.config, bootstrappers.InterestRate
        factors = config.params['Price Factors']
        blocks = family.blocks(config.params['Bootstrapper Configuration'].get(family.__name__),
                               config.params['Market Prices'])
        standing = blocks[block]
        points = [dict(point, Quoted_Market_Value=point['Quoted_Market_Value'] +
                       self.params['Rate_Shift'] * 0.01) if at == position else point
                  for at, point in enumerate(standing['instrument']['Points'])]
        artifact = family.artifact(
            config.artifacts, utils.Factor(family.__name__, utils.check_rate_name(block)[1:]),
            blocks, config.params['Price Factor Interpolation'],
            config.params['System Parameters']['Base_Date'])
        theta = artifact.ride(family.quotes(artifact, dict(blocks, **{block: dict(
            standing, instrument=dict(standing['instrument'], Points=points))})))
        ridden = {(name := utils.check_tuple_name(curve)): dict(
            factors[name], Curve=family.solved_curve(artifact.benchmarks, theta, curve))
            for curve in artifact.factors}
        return ridden if tangent else dict(ridden, **self.resolved(
            bootstrappers.bootstrap_dependents(config.params, artifact.members), ridden))

    def configured(self, family, block):
        """`(solver, instrument)` - `family` as configured, and its block `block`'s instrument as
        that family reads it (`Family.blocks`)."""
        from . import bootstrappers

        config = self.config.params
        solver = bootstrappers.construct_bootstrapper(
            family.__name__, config['Bootstrapper Configuration'][family.__name__])
        return solver, solver.blocks(solver.param, config['Market Prices'])[block]['instrument']

    def spread(self, block, instrument, position, found, shift):
        """Quote `position` of the survival block `block`, its `instrument` completed, a basis point
        of spread `shift` over on the price factors `found`: a `Par_Spread` by the point, an
        `Upfront` to what its contract quotes at a coupon the point under its own, the value being
        affine in the coupon."""
        from . import bootstrappers

        config, point = self.config, instrument['Points'][position]
        if point['Quote_Type'] == 'Par_Spread':
            return point['Quoted_Market_Value'] + shift
        base_date = config.params['System Parameters']['Base_Date']
        contract = bootstrappers.SurvivalProb.contracts(dict(instrument, Points=[point]), block,
                                                        base_date)[0]
        return float(bootstrappers.par_quotes([dict(contract, Deal=dict(
            contract['Deal'], Pay_Rate=utils.Basis(
                1e4 * float(contract['Deal']['Pay_Rate']) - shift)))],
            instrument['Discount_Rate'], instrument['Currency'], found,
            config.params['Price Factor Interpolation'], base_date, config.holidays)[0])

    def resolved(self, blocks, curves, position=None):
        """The survival curves the book reads that `blocks` write, solved by their family on the
        standing curves with `curves` over them and with each block's quote `position` moved by a
        basis point of spread (`spread`) on the solved curve - nothing on the config written."""
        from . import bootstrappers

        config, family = self.config, bootstrappers.SurvivalProb
        interp = config.params['Price Factor Interpolation']
        base_date = config.params['System Parameters']['Base_Date']
        found, solved = dict(config.params['Price Factors'], **curves), []
        for block in sorted(self.credit.intersection(blocks)):
            solver, instrument = self.configured(family, block)
            if position is not None:
                points = instrument['Points'] = list(instrument['Points'])
                points[position] = dict(points[position], Quoted_Market_Value=self.spread(
                    block, instrument, position, found, self.params['Rate_Shift']))
            solver.solve(block, instrument, found, interp, base_date, config.holidays)
            solved.append(utils.check_tuple_name(utils.Factor(
                family.__name__, utils.check_rate_name(block)[1:])))
        return {name: found[name] for name in solved}

    def reinflated(self, name, block):
        """The inflation curve `name` that `block` solves, solved by its family on the standing
        curves with every breakeven a basis point up - nothing on the config written."""
        from . import bootstrappers

        config = self.config
        solver, instrument = self.configured(bootstrappers.InflationRate, block)
        instrument['Points'] = [dict(point, Quoted_Market_Value=point['Quoted_Market_Value'] +
                                     self.params['Rate_Shift'] * 0.01)
                                for point in instrument['Points']]
        found = dict(config.params['Price Factors'])
        solver.solve(block, instrument, found, config.params['Price Factor Interpolation'],
                     config.params['System Parameters']['Base_Date'], config.holidays)
        return {name: found[name]}

    def tent(self, family, block, instrument, label):
        """Per quote of the block `block` a model is fitted to, its `instrument` as `family` reads
        it, the vol a point at vertex `label` moves it by: the point times the weight of its expiry,
        in years of 365 days, in the vertex's tent."""
        base_date = self.config.params['System Parameters']['Base_Date']
        return [self.params['Vol_Shift'] * 0.01 * dict(utils.vertex_weights(
            (quote['Expiry_Date'] - base_date).days / 365.0, self.vertices)).get(label, 0.0)
            for quote in family.used_quotes(instrument, block)]

    def refitted(self, factor, label):
        """The model's parameters `factor` names fitted again by their family on the standing price
        factors, warm started off the standing parameters, to the configured block's quotes each
        moved by its vol at vertex `label` (`tent`) - nothing on the config written."""
        config = self.config
        family, block = self.fitted(factor)
        solver, instrument = self.configured(family, block)
        system, interp = (config.params[key] for key in ('System Parameters',
                                                         'Price Factor Interpolation'))
        found = dict(config.params['Price Factors'])
        moved = solver.requoted(block, instrument, found, interp, system, config.holidays,
                                self.tent(family, block, instrument, label))
        solver.bootstrap(system, config.params['Price Models'], found, interp,
                         {block: {'instrument': moved}}, config.holidays)
        return {factor: found[factor]}

    def base(self, moves=()):
        """`[(value, skipped)]` per trade off the book compiled with each surface a vega move
        reaches given its vertex pillars (`surfaces`), over the markets `moves` write as its
        scenarios (`scenarios`)."""
        factors = self.config.params['Price Factors']
        self.surfaces = {name: getattr(riskfactors, utils.check_rate_name(name)[0]).augmented(
            factors[name], [t for _, t in self.vertices]) for name in {
            bump.move[1] for bumps in self.bumped for bump in bumps if bump.move[0] in self.VEGAS}}
        self.scenarios = {move: self.move(move) for move in moves}
        self.valuation['Scenarios'] = list(self.scenarios.values())
        return super(SIMM, self).base(self.surfaces)

    def reach(self, base):
        """`[(move, [index])]` - every move the trades valued in `base` take, in a fixed order,
        and the trades whose rows it writes; under Graph `[index]`, each trade valued."""
        if self.graph:
            return [index for index, (value, _) in enumerate(base) if value is not None]
        reach = {}
        for index, bumps in enumerate(self.bumped):
            for bump in bumps if base[index][0] is not None else []:
                reach.setdefault(bump.move, []).append(index)
        return list(reach.items())

    def values(self, work):
        """`{(index, move): change}` - each `(move, indices)` of `work` a scenario, its market the
        move's, priced in passes (`ScenarioValuation.passes`) beside the standing market, and each
        trade of `indices` read off its value there less on the standing market in the same pass,
        so the two share its arithmetic; a move stating a model's parameters, a static factor
        taking one value a pass, is priced in a pass of its own against the standing market in a
        pass of its own. A trade valued to nothing finite is refused by name; under Graph
        `{(index, move): derivative}` off each trade of `work` (`derivatives`)."""
        if self.graph:
            return self.derivatives(work)
        scenarios, found = [self.scenarios[move] for move, _ in work], {}
        batched, alone = self.compiled.passes(self.shared, scenarios)
        standing = self.value([{}])[0] if alone else None

        def priced(chunk):
            """Per position of `chunk`, each trade's value on its market and on the standing one."""
            if chunk[0] in alone:
                return [(self.value([scenarios[chunk[0]]])[0], standing)]
            valued = self.value([{}] + [scenarios[at] for at in chunk])
            return [(column, valued[0]) for column in valued[1:]]

        def finite(value):
            return value is not None and math.isfinite(value)

        for chunk in batched + [[at] for at in alone]:
            columns = priced(chunk)
            if len(chunk) > 1 and not all(finite(column[index]) and finite(base[index]) for (
                    column, base), at in zip(columns, chunk) for index in work[at][1]):
                # a pricer refusing one market leaves its trade unvalued on all, so each is priced
                # alone and the refusal names its own move
                columns = [priced([at])[0] for at in chunk]
            for (column, base), at in zip(columns, chunk):
                move, indices = work[at]
                for index in indices:
                    if not finite(column[index]):
                        raise ValueError(
                            '{}: moving {} values the trade to {}, off which no sensitivity can be '
                            'read'.format(self.trades[index][1]['Instrument'].field.get('Reference'),
                                          '/'.join(map(str, move)), column[index]))
                    found[index, move] = column[index] - base[index]
        return found

    def derivatives(self, indices):
        """`{(index, move): derivative}` - each trade of `indices` differentiated by one backward
        pass of its taped value, each move it takes read off that gradient along the move's
        `tangent`. A boundary correction is worth nothing here: a base valuation's one scenario
        gives a latched decision no kernel width, and the smooth estimator it declares registers
        no inner path's."""
        config = self.config
        tape = {**self.compiled.static_var, **{
            ('Calibrated', factor): theta for factor, theta in config.calibrated_factors.items()},
            **{name: quotes for name, (_, quotes) in config.quote_leaves.items()}}
        tangents, found = {}, {}
        for index in indices:
            moves = [bump.move for bump in self.bumped[index]]
            for move in moves:
                if move not in tangents:
                    tangents[move] = self.tangent(move)
            keys = list(dict.fromkeys(key for move in moves for key in tangents[move]))
            value = self.results[index]['tensor'].sum()
            gradient = dict(zip(keys, torch.autograd.grad(
                [value], [tape[key] for key in keys], allow_unused=True,
                retain_graph=True) if value.requires_grad and keys else ()))
            for move in moves:
                found[index, move] = sum(
                    float(np.dot(direction, gradient[key].detach().cpu().numpy().ravel()))
                    for key, direction in tangents[move].items() if gradient.get(key) is not None)
        return found

    def tangent(self, move):
        """`move`'s derivative at a zero shift, per unit of ISDA's shift: `{key: direction}` along
        the tensors `derivatives` differentiates against - the compiled leaves the move writes, to
        first order in it (`move`); the calibrated curves a quote rides, whose tape carries the
        survival curves solved on them; and the quotes of a block the move re-solves, the
        re-solve's derivative being its family's Jacobian on the tape (`calibrate`)."""
        from .bootstrappers import SurvivalProb

        kind, name, shift = move[0], move[1], self.shifts[move[0]]
        if kind == 'cds':
            _, instrument = self.configured(SurvivalProb, name)
            used = SurvivalProb.used_quotes(instrument, name)
            standing, direction = self.config.params['Price Factors'], np.zeros(len(used))
            # a par spread moves by the point, an upfront by what a point of coupon is worth
            direction[used.index(schema.quote_table(SurvivalProb, instrument, name)[move[2]])] = (
                self.spread(name, instrument, move[2], standing, shift) -
                self.spread(name, instrument, move[2], standing, 0.0)) / shift
            return {name: direction}
        if kind == 'inflation' and move[2:]:
            # every breakeven a basis point up, a hundredth of the percent it is quoted in
            return {move[2]: np.full(self.config.quote_leaves[move[2]][1].numel(), 0.01)}
        moved = self.move(move, tangent=True)
        if kind == 'quote':
            curves = [utils.Factor(rate[0], rate[1:]) for rate in map(utils.check_rate_name, moved)]
            standing = dict(self.compiled.leaves(self.config.params['Price Factors'], curves))
            return {('Calibrated', key): (value - standing[key]) / shift
                    for key, value in self.compiled.leaves(moved, curves)}
        return {key: (value - self.compiled.static_var[key].detach().cpu().numpy()) / shift
                for key, value in self.compiled.leaves(moved)}

    def trade(self, index, base, values):
        """Trade `index`'s CRIF rows off the book's `base` and the changes its moves made
        (`values`), or under Graph their derivatives, its base value, the moves it took and what the
        engine skipped inside it - its rows written regardless."""
        agreement, node = self.trades[index]
        value, skipped = base[index]
        rows = {}
        for bump in self.bumped[index] if value is not None else []:
            delta = values[index, bump.move] if self.graph else (
                values[index, bump.move] / self.shifts[bump.move[0]])
            stated = bump.coordinates
            for label, weight in bump.split:
                key = (stated['RiskType'], stated['Qualifier'], stated['Bucket'],
                       label or stated['Label1'], stated['Label2'])
                rows[key] = rows.get(key, 0.0) + float(weight) * delta
        return {'TradeID': node['Instrument'].field.get('Reference'),
                'NettingSet': agreement['Instrument'].field.get('Reference'),
                'ProductClass': self.classes[index],
                'Value': value, 'Moves': len(self.bumped[index]), 'Skipped': skipped,
                'Rows': [key + (amount,) for key, amount in rows.items() if amount != 0.0]}

    def frame(self, trades):
        """The CRIF of `trades`, in trade order and then by coordinates, a vertex by its place on
        the grid; a move that left a trade's value exactly where it stood writes no row."""
        usd = self.usd()
        order = {label: position for position, (label, _) in enumerate(self.vertices)}
        rows = []
        for trade in trades:
            agreement = self.agreement(trade['NettingSet'])
            for risk_type, qualifier, bucket, label1, label2, amount in sorted(
                    trade['Rows'], key=lambda row: row[:3] + (order.get(row[3], -1),) + row[3:5]):
                rows.append(dict(agreement, TradeID=trade['TradeID'],
                                 ProductClass=trade['ProductClass'], RiskType=risk_type,
                                 Qualifier=qualifier, Bucket=bucket, Label1=label1, Label2=label2,
                                 Amount=amount, AmountUSD=amount * usd))
        return pd.DataFrame(rows, columns=list(self.CRIF_COLUMNS))

    def usd(self):
        """A unit of the calculation currency in USD at the quoted spots (`utils.quoted_crosses`)."""
        return utils.quoted_crosses(self.config.params['Price Factors'], 'USD')[
            self.valuation['Currency']]

    def margins(self, crif):
        """`{'Margin': ..., 'Margin_Rows': ...}` off the CRIF `crif`: each netting set's margin in
        each direction under the regime its agreement declares, by product class, risk class and
        margin type with each level's `Total`, in the calculation currency and USD (`margin`); and
        per row and direction the derivative of its set's margin in the row's amount and its share,
        the derivative times the amount."""
        usd, margins, shares = self.usd(), [], []
        for counterparty in dict.fromkeys(
                agreement['Instrument'].field.get('Reference') for agreement, _ in self.trades):
            rows = crif[crif['Counterparty'] == counterparty]
            agreement = self.agreement(counterparty)
            for direction, regime, sign in self.DIRECTIONS:
                amounts = torch.tensor(rows['AmountUSD'].to_numpy(np.float64), requires_grad=True)
                found = self.margin(rows, sign * amounts)
                total = found['Total', 'Total', 'Total']
                derivative = torch.autograd.grad(total, amounts)[0].numpy() if (
                    total.requires_grad) else np.zeros(len(rows))
                margins.extend(dict(
                    Counterparty=counterparty, Direction=direction, Regime=agreement[regime],
                    ProductClass=product, RiskClass=risk_class, MarginType=margin,
                    Amount=value.item() / usd, AmountUSD=value.item())
                    for (product, risk_class, margin), value in found.items())
                shares.extend(dict(
                    row, Direction=direction, Regime=agreement[regime], Derivative=slope,
                    Share=slope * row['Amount'], ShareUSD=slope * row['AmountUSD'])
                    for row, slope in zip(rows.to_dict('records'), derivative))
        return {'Margin': pd.DataFrame(margins, columns=[
                    'Counterparty', 'Direction', 'Regime', 'ProductClass', 'RiskClass',
                    'MarginType', 'Amount', 'AmountUSD']),
                'Margin_Rows': pd.DataFrame(shares, columns=[
                    'TradeID', 'Counterparty', 'Direction', 'Regime', 'ProductClass', 'RiskType',
                    'Qualifier', 'Bucket', 'Label1', 'Label2', 'Derivative', 'Share', 'ShareUSD'])}

    def margin(self, rows, amounts):
        """The methodology's margin of one netting set's CRIF `rows` as one torch function of
        `amounts`, their USD amounts as one direction reads them: `{(product class, risk class,
        margin type): margin}` in USD, each risk class's three margins summed as its `Total`, a
        product class's risk classes correlated by the class correlations as its `Total` and the
        product classes summed as the set's."""
        correlations, found = self.parameters['class_rho']['Correlation'], {}
        for product in rows['ProductClass'].unique():
            within, classes = (rows['ProductClass'] == product).to_numpy(), {}
            for risk_class, stated in self.RISK_CLASSES.items():
                held = {margin: within & rows['RiskType'].isin(
                    stated.deltas if margin == 'Delta' else (stated.vega,)).to_numpy()
                    for margin in self.MARGINS}
                if not any(mask.any() for mask in held.values()):
                    continue
                for margin, mask in held.items():
                    found[product, risk_class, margin] = amounts.new_zeros(()) if not mask.any() \
                        else self.aggregated(risk_class, margin, rows[mask],
                                             amounts[torch.as_tensor(mask)])
                classes[risk_class] = found[product, risk_class, 'Total'] = sum(
                    found[product, risk_class, margin] for margin in self.MARGINS)
            names = [self.RISK_CLASSES[risk_class].name for risk_class in classes]
            psi = amounts.new_tensor([[self.correlation(correlations, a, b) for b in names]
                                      for a in names])
            margin = torch.stack(list(classes.values()))
            found[product, 'Total', 'Total'] = utils.sqrt_or_zero(margin @ psi @ margin)
        found['Total', 'Total', 'Total'] = sum(
            (value for (_, risk_class, _), value in found.items() if risk_class == 'Total'),
            amounts.new_zeros(()))
        return found

    def aggregated(self, risk_class, margin, rows, amounts):
        """`risk_class`'s `margin` - Delta, Vega or Curvature - of the CRIF `rows`, `amounts` their
        USD amounts as one direction reads them: each factor's exposure `x` its rows' amounts
        scaled, weighted and concentrated, `CR = sqrt(max(|sum| / T, 1))` over its group; a
        bucket's `K = sqrt(sum_kl rho_kl f_kl x_k x_l)` and `S` its exposures' sum within `[-K,
        K]`; the margin `sqrt(sum K^2 + sum_{b != c} gamma_bc g_bc S_b S_c)` over the non-residual
        buckets, plus the residual's `K` - or for curvature, on `rho^2` and `gamma^2`, each part's
        `max(sum x + lambda K, 0)`, `lambda` off `theta = min(sum x / sum |x|, 0)`, a rate's over
        its `HVR^2`. A norm at zero is zero, and a tie takes the branch a strict comparison
        selects."""
        found, correlation, across, inner, outer = self.exposures(risk_class, margin, rows)
        curvature = margin == 'Curvature'
        power, tensor = 2 if curvature else 1, partial(torch.as_tensor, dtype=amounts.dtype)
        described = {factor: rest for factor, *rest in found}
        factors = list(described)
        buckets = list(dict.fromkeys(described[factor][0] for factor in factors))
        groups = list(dict.fromkeys(described[factor][1] for factor in factors
                                    if described[factor][1] is not None))
        thresholds = tensor([next(described[factor][2] for factor in factors
                                  if described[factor][1] == group) for group in groups])
        residual = np.array([bucket == self.RESIDUAL for bucket in buckets])
        rho = tensor([[1.0 if k == l else correlation(k, l, described[k][0]) ** power
                       if described[k][0] == described[l][0] else 0.0 for l in factors]
                      for k in factors])
        gamma = tensor([[0.0 if b == c or residual[i] or residual[j] else across(b, c) ** power
                         for j, c in enumerate(buckets)] for i, b in enumerate(buckets)])
        member = tensor(np.eye(len(buckets))[[buckets.index(described[k][0]) for k in factors]])
        grouped = tensor([[float(described[k][1] == group) for group in groups] for k in factors])
        own = tensor([[float(bucket == group) for group in groups] for bucket in buckets])

        exposure = amounts.new_zeros(len(factors)).index_add(
            0, torch.as_tensor([factors.index(row[0]) for row in found]),
            amounts * tensor([row[5] for row in found]))
        level = (exposure @ grouped).abs() / thresholds
        group = torch.sqrt(torch.where(level > 1.0, level, torch.ones_like(level)))
        # a factor or a bucket in no group, a basis or a curvature, is unconcentrated
        concentration = grouped @ group + 1.0 - grouped.sum(1)
        x = tensor([described[k][3] for k in factors]) * exposure * concentration
        if inner:
            rho = rho * self.ratios(concentration)
        if outer:
            gamma = gamma * self.ratios(own @ group + 1.0 - own.sum(1))
        square = member.T @ (x * (rho @ x))
        K, summed = utils.sqrt_or_zero(square), member.T @ x
        S = torch.where(summed > K, K, torch.where(summed < -K, -K, summed))
        apart, inside = tensor(residual.astype(float)), tensor((~residual).astype(float))
        aggregate = utils.sqrt_or_zero((square * inside).sum() + S @ gamma @ S)
        if not curvature:
            return aggregate + (K * apart).sum()

        def floored(part, root):
            total, absolute = (summed * part).sum(), (x.abs() * (member @ part)).sum()
            theta = torch.where(total < 0.0, total / torch.where(
                absolute > 0.0, absolute, torch.ones_like(absolute)), torch.zeros_like(total))
            value = total + ((self.Q995 ** 2 - 1.0) * (1.0 + theta) - theta) * root
            return torch.where(value > 0.0, value, torch.zeros_like(value))

        floor = floored(inside, aggregate) + floored(apart, (K * apart).sum())
        return floor / self.parameters['ir']['hvr'] ** 2 if risk_class == 'InterestRate' else floor

    def exposures(self, risk_class, margin, rows):
        """`(found, correlation, across, inner, outer)` of the CRIF `rows` of `risk_class` to its
        `margin`, as the methodology and the parameters file state them: per row `(factor, bucket,
        group, threshold, weight, scale)` - the factor it nets into, the factor's bucket, its
        concentration group, None where nothing concentrates it, the group's threshold, the
        factor's weight and what the row's amount is scaled by there; the correlation of two
        factors of a bucket and of two buckets; and whether the concentration ratio scales each."""
        stated = self.parameters[self.RISK_CLASSES[risk_class].section]
        rw, delta, curvature = stated['rw'], margin == 'Delta', margin == 'Curvature'
        con = None if curvature else stated['con'][margin]['Threshold']
        rows = list(zip(*(rows[column] for column in (
            'RiskType', 'Qualifier', 'Bucket', 'Label1', 'Label2'))))

        def scale(expiry):
            # an expiry in days of the methodology's year, its scale half a fortnight's share of it
            return 0.5 * min(1.0, self.FORTNIGHT / (365.0 * self.years(expiry)))

        def vol(weight):
            # the vol a vega is weighed by, its delta weight over a fortnight at the 99th percentile
            return weight * np.sqrt(365.0 / self.FORTNIGHT) / self.Q99

        if risk_class == 'InterestRate':
            rho, groups = stated['rho'], stated['ccy']

            def group(currency, kind):
                return groups[kind]['Currency'].get(currency, groups[kind]['default'])

            def weight(risk_type, currency, bucket, tenor):
                weights = rw['Delta']['Volatility']
                return weights[stated['bucket_vol_map'][bucket]]['Weight'][tenor] if (
                    risk_type == 'Risk_IRCurve') else weights[group(currency, 'Weights')][{
                        'Risk_Inflation': 'InflationWeight',
                        'Risk_XCcyBasis': 'CrossCurrencyBasisWeight'}[risk_type]]

            def correlation(k, l, bucket):
                kinds = {k[1], l[1]}
                return rho['CrossCurrencyBasisCorrelation'] if 'Risk_XCcyBasis' in kinds else \
                    rho['InflationCorrelation'] if 'Risk_Inflation' in kinds else self.correlation(
                        rho['Correlation'], k[2], l[2]) * (
                        rho['BasisRiskCorrelation'] if k[3] != l[3] else 1.0)

            # a currency concentrates its rates and inflation alone, never its basis
            found = [((currency, risk_type, tenor, curve), currency,
                      None if curvature or risk_type == 'Risk_XCcyBasis' else currency,
                      None if curvature else con[group(currency, 'ConcentrationThresholds')],
                      weight(risk_type, currency, bucket, tenor) if delta else 1.0 if curvature
                      else rw['Vega'], scale(tenor) if curvature else 1.0)
                     for risk_type, currency, bucket, tenor, curve in rows]
            return found, correlation, lambda b, c: stated['rho_inter'], False, not curvature
        if risk_class == 'FX':
            calculation = self.params['Currency']

            def volatility(*currencies):
                return ''.join('High' if currency in stated['high'] else 'Regular'
                               for currency in currencies)

            def category(currency):
                return stated['ccy']['Currency'].get(currency, stated['ccy']['default'])

            # a pair's vol is the delta weight its two currencies' groups state, in order
            vols = {pair: vol(rw['Delta'][volatility(pair[:3], pair[3:])])
                    for _, pair, _, _, _ in rows if not delta}
            found = [(qualifier, '', qualifier, con[category(qualifier)],
                      rw['Delta'][volatility(qualifier, calculation)], 1.0) if delta else
                     (qualifier, '', None if curvature else qualifier,
                      None if curvature else con[category(qualifier[:3])][category(qualifier[3:])],
                      1.0 if curvature else rw['Vega'],
                      vols[qualifier] * (scale(expiry) if curvature else stated['hvr']))
                     for _, qualifier, _, expiry, _ in rows]
            correlations = stated['rho']['Correlation'][
                'CalculationCurrency{}Volatility'.format(volatility(calculation))]
            return found, (lambda k, l, bucket: correlations[volatility(k, l)]) if delta else (
                lambda k, l, bucket: stated['rho']['CorrelationVol']), None, not curvature, False
        if risk_class in ('CreditQ', 'CreditNonQ'):
            # an issuer's vertices are its factors, concentrated together, alike or not by name
            found = [((issuer, tenor, label), bucket, issuer, con[bucket],
                      rw['Delta']['Weight'][bucket], 1.0)
                     for _, issuer, bucket, tenor, label in rows]
            return found, lambda k, l, bucket: stated['rho_intra'][
                'Residual' if bucket == self.RESIDUAL else 'NonResidual'][
                'SameName' if k[0] == l[0] else 'DiffName'], lambda b, c: self.correlation(
                stated['rho_inter']['Correlation'], b, c), True, False
        vegas = rw['Vega'].get('Weight', {})
        found = [(qualifier, bucket, None if curvature else qualifier,
                  None if curvature else con[bucket],
                  rw['Delta']['Weight'][bucket] if delta else 1.0 if curvature else vegas.get(
                      bucket, rw['Vega']['default']),
                  1.0 if delta else vol(rw['Delta']['Weight'][bucket]) * (
                      scale(expiry) * (risk_class != 'Equity' or bucket != self.VOLATILITY_INDICES)
                      if curvature else stated['hvr']))
                 for _, qualifier, bucket, expiry, _ in rows]
        return found, lambda k, l, bucket: stated['rho_intra']['Correlation'][bucket], \
            lambda b, c: self.correlation(stated['rho_inter']['Correlation'], b, c), \
            not curvature, False

    @staticmethod
    def ratios(concentrations):
        """`min / max` of each pair of `concentrations`, the methodology's ratios f and g."""
        return torch.minimum(concentrations[:, None], concentrations) / torch.maximum(
            concentrations[:, None], concentrations)

    @staticmethod
    def correlation(table, a, b):
        """The correlation between `a` and `b` the upper triangle `table` of the parameters file
        states, either way round, one where they are one."""
        return 1.0 if a == b else table[a]['Correlation'][b] if b in table.get(a, {}).get(
            'Correlation', {}) else table[b]['Correlation'][a]

    @classmethod
    def write(cls, frame, path):
        """A CRIF as the interchange carries it and the margin calculation reads it, tab
        separated."""
        frame.to_csv(path, sep='\t', index=False, columns=list(cls.CRIF_COLUMNS))


class SACCR(NettingSetCalculation):
    """The standardised approach to counterparty credit risk (CRE52): each netting set's exposure
    at default, `alpha (RC + PFE)` (52.1), off one base valuation of the book and each trade's
    declared terms, read as `documentation` states."""
    documentation = ('Calculations', [
        'The exposure at default of each netting set under the standardised approach to counterparty',
        'credit risk [@bcbscre52], $\\mathrm{EAD}=\\alpha(\\mathrm{RC}+\\mathrm{PFE})$ (CRE52.1), off one base',
        'valuation of the book and each trade\'s terms as its type declares them, its value entering $V$',
        'once whatever rows it reads. A type of several components reads a row each, named by the field',
        'stating its last day, one settled before the base date none: an FX swap is its near and far',
        'forwards, each with its own $M$ (CRE52.35 states no split: a convention). A package, a type',
        'holding children and declaring nothing that',
        'neither settles in their place nor is a netting set, is read through its children, each child\'s',
        'rows its own (CRE52.42(4)); amounts fixed today (a fixed leg, a fixed cash flow or list, a fixed',
        'energy leg) carry no risk factor CRE52 charges and read no row, their value in $V$ alone',
        '(CRE52.10, CRE52.26), so a package of a fixed and a floating leg of one currency is one swap the',
        'floating leg carries (CRE52.1 FAQ3). Basis trades, two risk factors of one currency, form a',
        'hedging set per basis at half Table 2\'s supervisory factor (CRE52.46, CRE52.72-52.73): two',
        'floating legs of a currency in a package, one received and one paid on another index, are one',
        'row, the received leg\'s, in the set of the pair, named in one order so the two ways round net,',
        'long the index it receives. Legs paying two currencies, a cross-currency swap, are one FX',
        'trade on the pair (CRE52.35; footnote 11 to CRE52.46, two floating legs no basis), held in that',
        'class alone (CRE52.28 lets a supervisor ask for more: a convention): $d$ the foreign leg\'s',
        'notional, the larger where both are, each leg\'s largest still to pay (a convention), long the',
        'currency it receives, $M$ the trade\'s last day or, where its compile resets a leg\'s notional',
        'on the pair, as a mark-to-market swap\'s, its next reset (CRE52.37(5)), that leg\'s notional the',
        'other currency\'s as its compile states it; legs of three currencies refuse the run by name. A',
        'leg on a factor beside its currency\'s rates, an inflation leg or a swaplet list, is none of',
        'these but its own row beside them (CRE52.42(4)). Inflation trades are rate trades in a',
        'hedging set of their own, here per currency and index (CRE52.57 FAQ1), at the rate factor. A',
        'cap or a floor is its caplets or floorlets (CRE52.43): a leg its compile prices as optionlets,',
        'and a cap or floor booked by its terms, reads a row per period whose rate is still to be known,',
        'its `Component` its deal and its period\'s end, its $d$ the period\'s notional times $SD(S,E)$,',
        '$S$ and $E$ the period\'s start and end, its bucket by $E$, $T$ the day its rate is known, its',
        'last fixing, $\\delta$ CRE52.40\'s for a call on a caplet and a put on a floorlet at $P$, the rate',
        'its resets fold to off the forecast curve, averaged or compounded as its pricer folds them, and',
        '$K$ its strike, long where its value is: a cap or floor over legs is valued as its legs, each',
        'on its own side, its own side and dates unread, and is read so; $M$ the trade\'s last day, a',
        'cap\'s over legs their latest. A period whose',
        'rate is fixed reads none, its value in $V$ alone. A strip, a type dealing its amount at every',
        'row of a table, is its fixings',
        '(CRE52.43): a row per leg it declares at each row still to fix, $T$ the day it fixes, its',
        '`Component` its deal, that day and the field the leg differs in, its strike or else its',
        'amount, a row fixed reading none, its value in $V$ alone, $M$ the trade\'s last day. A TARF or',
        'an accumulator buys an option of its kind on its amount and sells one of the other kind on its',
        'geared amount at each fixing, at its strike; its target, knock-in and knock-out are not read',
        '(CRE52 states none: a convention, the strip read to its end, which never understates it). A',
        'range accrual buys a digital call at its lower bound and sells one at its upper at each',
        'observation. An extendable forward refuses the run by name: its extension is an option on a',
        'strip of forwards, which CRE52 states no delta for; so does a TARF stating',
        '**InvertedTarget**, whose fixings pay on the reciprocal of its pair, not at its strike as',
        'stated. The inputs are:',
        '',
        '- **Currency** the exposures are in, and **Base Date** they are read at.',
        '- **Mapping**: per instrument type its asset class (`SACCR.Asset_Class`), per credit factor its',
        '  rating (`Factors.<name>.SACCR.Rating`, AAA to CCC a single name, IG or SG an index), and the',
        '  SIMM bucket of an equity, which is an index in buckets 11 and 12, and of a commodity, which is',
        '  its type: a reference price\'s that of its forward curve, a composed price\'s (a primary and',
        '  its bases) its primary\'s, a unit of it priced as the primary plus its bases.',
        '- **Parameters**: Table 2 of CRE52.72, alpha, the multiplier\'s floor, the maturity buckets and',
        '  correlations of CRE52.57, the maturity and MPOR floors of CRE52.48-52.52, each commodity',
        '  bucket\'s hedging set and subclass and a currency\'s option shift, each beside its paragraph.',
        '- **MCMC Simulations** and **Quasi Seed**, as a base valuation reads them.',
        '',
        'Per trade, its dates in years of 30/360 from the base date: the adjusted notional $d$',
        '(CRE52.34-52.37), an IR or credit trade\'s notional, averaged over time where it amortises -',
        'a floating or inflation leg\'s over the periods its compile binds still to pay (CRE52.37(2)),',
        '$S$ and $E$ their first start and last end, $\\delta$ $+1$ received - times',
        '$SD=(e^{-0.05S}-e^{-0.05E})/0.05$ floored at ten business days, an FX trade\'s foreign leg,',
        'the larger where both are (CRE52.35) - a forward\'s legs its two amounts, an option\'s its amount',
        'and that at its strike, a non-deliverable forward on the pair it buys and sells, its settlement',
        'currency outside it - and an equity or commodity trade\'s units at a unit\'s price, an',
        'average-price swap\'s all the units it references, fixed or to fix, a floating energy leg\'s',
        'every period\'s its compile binds still to pay, its volume at its price multiplier, long where',
        'it receives the average, an equity swaplet list\'s those of the period',
        'still to end first, which the next resets and does not add to, its shares or the principal it',
        'states with no unit priced, long where it receives the return, and none',
        'once every period has ended, its value in $V$ alone (CRE52.36); the',
        'supervisory delta $\\delta$ (CRE52.38-52.40), $\\pm1$ by its long side or an option\'s Black',
        'delta on Table 2\'s vol at its underlying\'s forward $P$ (CRE52.40 FAQ1, the forward for the',
        'rate and the dividends), a rate option\'s $P$ and $K$ each shifted by its currency\'s option',
        'shift (CRE52.40 FAQ2), a reference price\'s for the delivery its fixing curve maps $T$ to,',
        'an option on an average\'s $P$ that average\'s current value (CRE52.42(1)), each sample fixed at',
        'its level and each to come at its forward, by its weight - a discrete Asian\'s the rows of its',
        '**Sampling_Data**, those fixed at their `Fixings` prints, an energy option\'s its samples as its compile',
        'draws them over its period, those fixed at its **Realized_Average** - an FX option\'s on its',
        'pair in the order its FX vol surface names it, the order a book quotes the pair\'s options in, a',
        'call on one currency a put on the other (CRE52.59 FAQ1), and at or past its exercise date, $T$',
        'nothing,',
        'the formula\'s limit, $\\pm1$ in the money and nothing out of it, an option past its expiry',
        'on the print it fixed at (CRE52 states no $T$ for an option it has reached: a convention). An',
        'option paid in another currency than its underlying\'s is read on its underlying alone, its',
        'unit at the underlying\'s own price (CRE52.36), $P$ a quanto\'s the underlying\'s forward and a',
        'compo\'s the forward of $S\\cdot X$ in the currency its strike is in (CRE52 states neither: a',
        'convention, the payoff\'s own underlying, its currency risk in no class, CRE52.28). A barrier',
        'option is read as the vanilla on its strike, expiry and underlying, its barrier unread, one the',
        'history it states has knocked in the vanilla it became: CRE52 states no barrier\'s delta, so',
        'this is a convention, the one regulators take, who hold a path-dependent option to the',
        'supervisory delta rather than a model of its own (the US SA-CCR rule\'s preamble, 85 FR',
        '4385-4386; the UAE central bank\'s SA-CCR guidance, Q&A D.5). A digital paying $Q$ at $K$ is',
        'the collar of CRE52.42(3), one row: an option of its kind bought at $0.95K$ and one sold at',
        '$1.05K$, each on $Q/(0.1K)$ units, $d$ those units\' (CRE52.35-52.36), $\\delta$ the bought',
        'one\'s less the sold one\'s, its effective notional, margined and not, at most $Q$ crossed over',
        'its supervisory factor. One paying its units is the vanilla on them, sold for a put, and the',
        'cash digital of them at $K$, two rows, each `Component` the deal and "vanilla" or "digital"',
        '(CRE52.42(4)). Past its expiry what a digital pays in cash is known: it reads no row, its',
        'value in $V$ alone, and one paying units reads its vanilla alone. An FX digital is read on',
        'the currency of its pair it is not paid in.',
        'A barrier digital is its digital, the barrier unread; an equity or commodity touch is the',
        'digital at its barrier, Up a call and Down a put, a no-touch its negative (CRE52 states no',
        'touch\'s delta: a convention); the',
        'maturity factor (CRE52.48, CRE52.52), $\\sqrt{\\min(M,1)}$ with $M$ the last day the trade is',
        'active (CRE52.31), one $M$ for every row of a trade: the latest day its compile revalues it on',
        'or, a deal\'s holding children it does not settle in their place, the latest day they reach, its',
        'own terms unread, a forward of an',
        'FX swap its own, and its start $S$ where it settles its cash there, as a swaption settled in',
        'cash and an FRA',
        'paid at its start do (CRE52.31-52.32 Table 1 and its FAQ2), floored at ten business days, or',
        '$1.5\\sqrt{\\mathrm{MPOR}/250}$ under a',
        'margined set; and',
        '$D=d\\,\\delta\\,\\mathrm{MF}$. The add-ons (CRE52.55-52.70): IR by currency over three maturity',
        'buckets, $\\mathrm{EN}=(D_1^2+D_2^2+D_3^2+1.4D_1D_2+1.4D_2D_3+0.6D_1D_3)^{1/2}$; FX by pair,',
        '$|\\sum D|$; credit and equity by entity and commodity by type within its hedging set, each',
        '$A_k$ its supervisory factor times $\\sum D$, as $\\big((\\sum\\rho_kA_k)^2+\\sum(1-\\rho_k^2)',
        'A_k^2\\big)^{1/2}$; summed over the classes (CRE52.25). Then',
        '',
        '$$\\mathrm{multiplier}=\\min\\Big(1,\\,F+(1-F)\\exp\\frac{V-C}{2(1-F)\\,\\mathrm{AddOn}}\\Big),',
        '\\qquad\\mathrm{PFE}=\\mathrm{multiplier}\\cdot\\mathrm{AddOn}$$',
        '',
        'with $F$ 5% (CRE52.23); RC is $\\max(V-C,0)$ unmargined and $\\max(V-C,\\,TH+MTA-NICA,\\,0)$',
        'margined (CRE52.10, CRE52.18), a margined set\'s EAD capped at its unmargined one (CRE52.2). A',
        'set is margined where it states `Collateralized` True, its MPOR its `Liquidation_Period` in',
        'business days floored as the parameters file floors it (CRE52.50-52.51), $C$ its',
        '`Opening_Balance` as the engine\'s balance counts it (CRE52.11), and $TH$, $MTA$ and $NICA$ its',
        '`Received_Threshold`, `Minimum_Received` and `Independent_Amount` at their first values,',
        'crossed from its `Agreement_Currency`, the independent amount received positive (CRE52.17-52.18).',
        '',
        'Not built: CDO tranches (CRE52.41); a leg paying digital optionlets, refusing the run by',
        'name; an FX touch, which may pay in the currency its barrier prices, declaring no exposure;',
        'volatility hedging sets (CRE52.47); a trade\'s allocation to several classes (CRE52.28); the',
        'non-daily, cleared, illiquid and disputed MPOR',
        'floors (CRE52.50-52.51); several margin agreements to a set, or sets to one (CRE52.74-52.76). A',
        'type declaring no exposure refuses the run by name.'])
    #: Table 2's rows (52.72) by asset class, each subclass a factor, correlation and option vol:
    #: a credit index rated IG or SG, a single name AAA to CCC.
    SUBCLASSES = {'IR': ('',), 'FX': ('',),
                  'Credit': ('AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'IG', 'SG'),
                  'Equity': ('Single', 'Index'),
                  'Commodity': ('Electricity', 'Oil/Gas', 'Metals', 'Agricultural', 'Other')}
    #: Risk_Equity's index buckets, which make an equity an index.
    EQUITY_INDICES = ('11', '12')
    #: A basis hedging set's supervisory factor as a share of its class's (52.73).
    BASIS = 0.5
    #: The columns of the netting sets frame and of the trades frame.
    SETS = ('Counterparty', 'Margined', 'MPOR', 'V', 'C', 'RC') + tuple(
        'AddOn_' + asset for asset in SUBCLASSES) + (
        'AddOn_Aggregate', 'Multiplier', 'PFE', 'EAD', 'Skipped')
    TRADES = ('TradeID', 'Component', 'NettingSet', 'AssetClass', 'HedgingSet', 'Subclass', 'Bucket',
              'SupervisoryFactor', 'AdjustedNotional', 'Delta', 'MaturityFactor',
              'EffectiveNotional', 'Value')
    fields = [
        F('Base_Date', 'Date', shown='',
          description='The day the run values the book at, every date in it measured from this '
                      'one'),
        F('Currency', 'Text',
          description='The calculation currency the exposures are in'),
        F('Mapping', 'Text',
          description='Path to the regime mapping: per instrument type its SA-CCR asset class, per '
                      'credit factor its rating and per price factor its SIMM bucket'),
        F('Parameters', 'Text',
          description='Path to the SA-CCR parameters file, the supervisory numbers of CRE52 each '
                      'beside the paragraph it is read from'),
        ScenarioValuation.MCMC_SIMULATIONS,
        NettingSetCalculation.QUASI_SEED
    ]

    def setup(self, params):
        """The block and the book read as every calculation over netting sets reads them, and the
        `Parameters` file's numbers, refused by name where one CRE52 reads is missing or
        malformed."""
        parameters, self.year_of = super(SACCR, self).setup(params), {}
        try:
            self.alpha, self.floor = float(parameters['alpha']), float(parameters['multiplier_floor'])
            self.supervisory = {(asset, subclass): {key: float(row[key] or 0.0) for key in (
                'factor', 'correlation', 'option_volatility')}
                for asset, subclasses in self.SUBCLASSES.items() for subclass, row in (
                    (subclass, parameters['supervisory'][asset][subclass]) for subclass in subclasses)}
            rates, maturity = parameters['interest_rate'], parameters['maturity']
            self.duration_rate = float(rates['supervisory_duration'])
            self.buckets = tuple(float(edge) for edge in rates['buckets'])
            self.correlation = np.array(rates['correlations'], dtype=np.float64).reshape(3, 3)
            self.year, self.margined_scale = float(maturity['business_days']), float(
                maturity['margined'])
            self.horizon = float(maturity['floor']) / self.year
            floors = maturity['mpor']
            self.floors = (float(floors['bilateral']), float(floors['large_set']),
                           int(floors['large_set_trades']))
            self.sets = {str(bucket): (hedging, subclass)
                         for bucket, (hedging, subclass) in parameters['commodity_sets'].items()}
            unknown = {subclass for _, subclass in self.sets.values()}.difference(
                self.SUBCLASSES['Commodity'])
            if unknown:
                raise KeyError('a commodity_sets subclass of Table 2: {}'.format(
                    ', '.join(sorted(unknown))))
            self.shifts = {currency: float(shift)
                           for currency, shift in parameters['option_shift'].items()}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('SACCR: {} does not state {} as CRE52 reads it'.format(
                self.params['Parameters'], error))

    def execute(self, params):
        """The run: the book valued once and each netting set's exposure read off it."""
        self.setup(params)
        with self.prepared():
            return self.report(self.base())

    @staticmethod
    def year_fraction(base, days):
        """`days` after `base` in the years a trade's dates are counted in, 30/360."""
        return utils.DayCount.accrual(base, days, utils.DayCount.ACT30_360)

    def years(self, day):
        """`day`, a date or the float days from the base date a compile counts, in years from the
        base date (`year_fraction`), nothing once it has passed, kept per day on the run
        (`year_of`)."""
        if day not in self.year_of:
            base = self.valuation['Base_Date']
            days = int(day) if isinstance(day, float) else (day - base).days
            self.year_of[day] = max(self.year_fraction(base, days), 0.0)
        return self.year_of[day]

    def fx(self, currency):
        """What one unit of `currency` is worth in the calculation currency at the base date, off
        the compiled spots."""
        spots = self.compiled.all_factors
        return spots[utils.Factor('FxRate', utils.check_rate_name(currency))].current_value()[
            0] / spots[utils.Factor('FxRate', utils.check_rate_name(self.params['Currency']))
                       ].current_value()[0]

    def stated(self, reference, name, regime, key):
        """What the mapping states under `regime`'s `key` for the price factor `name` trade
        `reference` reads, refused by name where it states nothing."""
        found = ((self.mapping['Factors'].get(name) or {}).get(regime) or {}).get(key)
        if not found:
            raise ValueError('SACCR: trade {} reads {}, and the mapping states no {}.{} for '
                             'it'.format(reference, name, regime, key))
        return str(found)

    def unit(self, deal, field):
        """The factor a unit of what `field` names is priced and mapped under: a reference price's
        forward curve, a composed spot's primary (`instruments.get_factor_component`)."""
        factor = utils.Factor(type(deal).factor_fields[field][0], utils.check_rate_name(deal.field[field]))
        if factor.type == 'ReferencePrice':
            return utils.Factor('ForwardPrice', self.compiled.all_factors[factor].get_forwardprice())
        return factor._replace(name=factor.name[:1]) if factor.type in utils.BASIS_COMPOSABLE_TYPES else factor

    def price(self, deal, field):
        """`(price, currency)` of one unit of what `field` names at the base date (52.36): a spot
        as compiled, a composed one with its bases' periods summed on, or a reference price's
        forward curve at the base date's delivery, its first where the curve starts later."""
        factor, name = self.unit(deal, field), utils.check_rate_name(deal.field[field])
        found = self.compiled.all_factors[factor]
        if factor.type == 'ForwardPrice':
            return found.current_value(
                [(self.valuation['Base_Date'] - utils.excel_offset).days])[0], found.get_currency()
        return found.current_value()[0] + sum(self.compiled.all_factors[utils.Factor(
            'ObservedBasis', name[:period])].current_value()[0] for period in range(2, len(name) + 1)
        ), found.get_currency()

    def averaged(self, principal, steps, end):
        """52.37(2): `principal` less the `(year, step)` `steps` it has reached, averaged over time
        from the base date to `end`, what it holds there where that is now."""
        held, area, last = principal, 0.0, 0.0
        for year, step in sorted(steps):
            reached = min(year, end)
            area, held, last = area + held * (reached - last), held - step, reached
        return (area + held * (end - last)) / end if end else held

    def duration(self, start, end):
        """SD (52.34), `(exp(-r S) - exp(-r E)) / r` at the supervisory rate, floored at ten
        business days."""
        rate = self.duration_rate
        return max(math.exp(-rate * start) * -math.expm1(-rate * (end - start)) / rate,
                   self.horizon)

    def swap_rate(self, deal):
        """A swaption's forward swap rate in percent, its strike's unit: the par rate of the legs it
        is written on, on the curve it forecasts on, as the compiled legs read it."""
        curve = self.compiled.all_factors[self.held[deal]['Forward'][0][utils.FACTOR_INDEX_Offset]]
        legs = [leg.Factor_dep['Cashflows'] for leg in self.beneath[deal]]
        floating = next(leg for leg in legs if leg.Resets is not None)
        fixed = next(leg for leg in legs if leg.Resets is None)
        rate, annuity = floating.get_par_swap_rate(self.valuation['Base_Date'], curve)
        return 100.0 * rate * annuity / fixed.get_par_swap_rate(self.valuation['Base_Date'], curve)

    def exchange(self, deal, local, other, day):
        """A unit of currency `local` in `other` for `day`, the pair carried between its spot dates
        as the engine carries it (`utils.calc_fx_forward`)."""
        calc, base = self.compiled, self.valuation['Base_Date']
        key = ('FxRate',) + tuple(utils.check_rate_name(currency) for currency in (local, other))
        if key not in self.carried:
            # once a run: a lag's calendars are built afresh each call, and the engine's forward
            # cache is keyed on them
            self.carried[key] = [instruments.get_fx_and_zero_rate_factor(
                name, calc.static_factors, calc.stoch_factors, calc.all_tenors, calc.all_factors) for name in key[1:]], (
                deal.spot_lag('FxRate', key[1], calc.all_factors, base, calc.config.holidays, key[2]))
        codes, lag = self.carried[key]
        return utils.calc_fx_forward(*codes, (day - base).days, calc.time_grid.time_grid[:1], self.shared,
                                     lag=lag).item()

    def fx_forward(self, deal, terms, day):
        """An FX option's outright for `day`, a unit of its amount's currency in the other one."""
        return self.exchange(deal, deal.field[terms.currency], deal.field[terms.underlying], day)

    def equity_forward(self, deal, terms, day):
        """A share's forward for `day` on its repo and dividend curves, carried between spot dates as
        an equity option carries it (`utils.calc_eq_forward`)."""
        calc, base, name = self.compiled, self.valuation['Base_Date'], utils.check_rate_name(
            deal.field[terms.underlying])
        key = 'EquityPrice', name, deal.check_factor_name('Dividends', name[:1])
        if key not in self.carried:
            offsets, tenors = (calc.static_factors, calc.stoch_factors), calc.all_tenors
            self.carried[key] = (instruments.get_equity_rate_factor(name, *offsets),
                                 instruments.get_equity_zero_rate_factor(name, *offsets, tenors, calc.all_factors),
                                 instruments.get_dividend_rate_factor(key[2], *offsets, tenors)), deal.spot_lag(
                'EquityPrice', name, calc.all_factors, base, calc.config.holidays)
        codes, lag = self.carried[key]
        return utils.calc_eq_forward(*codes, (day - base).days, calc.time_grid.time_grid[:1], self.shared,
                                     lag=lag).item()

    def reference_forward(self, deal, terms, day):
        """A reference price's forward for the delivery its fixing curve maps `day` to."""
        reference = self.compiled.all_factors[utils.Factor(
            'ReferencePrice', utils.check_rate_name(deal.field[terms.underlying]))]
        return self.compiled.all_factors[self.unit(deal, terms.underlying)].current_value(
            [reference.get_fixings((day - utils.excel_offset).days)])[0]

    #: How an option's P for a day is read off the compiled factors, by its asset class.
    FORWARDS = {'FX': fx_forward, 'Equity': equity_forward, 'Commodity': reference_forward}

    def underlying(self, asset, deal, terms, day, forward=None):
        """P for `day` (52.40): a rate option's swap rate; for a day behind the base date its
        `Fixings` print (`Deal.prints`), which its pricer holds it at (`instruments.expiry_fixing`);
        else its underlying's `forward` for the day, read here where None, a compo's the product
        S X's in the currency it pays and is struck in."""
        if asset == 'IR':
            return self.swap_rate(deal)
        if day < self.valuation['Base_Date']:
            return deal.prints(self.compiled.all_factors, self.valuation['Base_Date'])(day)
        forward = self.FORWARDS[asset](self, deal, terms, day) if forward is None else forward
        return forward * self.exchange(deal, self.price(deal, terms.price or terms.underlying)[1],
                                       deal.payoff_ccy, day) if deal.payoff_type == 'Compo' else forward

    def schedule(self, deal):
        """The cash flow schedule `deal`'s compile bound, found by the walk the diary reads it by
        (`walk_schedules`)."""
        return next(found for _, found in walk_schedules(self.held[deal]) if isinstance(found, TensorCashFlows))

    def optionlets(self, deal):
        """Whether `deal`'s compile prices it as caplets or floorlets (52.43)."""
        return (self.held[deal] or {}).get('Model') in (pricing.pricer_cap, pricing.pricer_floor)

    def mean(self, asset, deal, terms):
        """P of an option on an average (52.42(1)), its current value: each sample fixed at its level
        and each to come at its forward, by its weight. `average` names a table of `[day, weight]`
        samples, each fixed at its `Fixings` print (`Deal.prints`), or the realised average of an
        energy option's samples as its compile draws them, each to come at its delivery's forward."""
        base, stated = self.valuation['Base_Date'], deal.field[terms.average]
        if isinstance(stated, list):
            printed = deal.prints(self.compiled.all_factors, base)
            rows = [(day, printed(day), weight, None) for day, weight in stated]
        else:
            curve = self.compiled.all_factors[self.unit(deal, terms.underlying)]
            samples = self.schedule(deal).Resets.schedule
            rows = [(base + pd.Timedelta(days=row[utils.RESET_INDEX_Reset_Day]), stated, row[utils.RESET_INDEX_Weight],
                     curve.current_value([row[utils.RESET_INDEX_End_Day]])[0]) for row in samples]
        return sum(weight * (level if day < base else self.underlying(asset, deal, terms, day, forward))
                   for day, level, weight, forward in rows) / sum(weight for _, _, weight, _ in rows)

    def exposures(self, index, mpor):
        """Trade `index`'s rows of the trades frame (`read`), each `Component` blank where it reads
        the trade whole."""
        agreement, node = self.trades[index]
        return [dict({'Component': ''}, **row, TradeID=node['Instrument'].field.get('Reference'),
                     NettingSet=agreement['Instrument'].field.get('Reference'))
                for row in self.read(node, mpor)]

    def read(self, node, mpor):
        """The rows `node` reads: its type's declaration's (`row`), its optionlets' (`caplets`), its
        fixings' (`strip`) or, a package, its children's (`package`)."""
        deal = node['Instrument']
        kind = deal.field['Object']
        parts, optionlets = schema.EXPOSURES.get(kind), self.optionlets(deal)
        if (parts is None or optionlets) and node.get('Children') and not deal.settles_children and (
                kind != 'NettingCollateralSet'):
            return self.package(node, mpor)
        if parts is None:
            raise ValueError('SACCR: trade {} is a {}, which declares no exposure CRE52 reads'.format(
                deal.field.get('Reference'), kind))
        if parts[0].per:
            return self.strip(deal, parts, mpor)
        if len(parts) == 1:
            return [] if parts[0].amount is None else self.caplets(deal, parts[0], mpor) if optionlets else self.row(
                deal, parts[0], mpor)
        # a type of several components: a row each, named by its last day, one settled before today none
        return [dict(row, Component=part.end) for part in parts
                if deal.field[part.end] >= self.valuation['Base_Date'] for row in self.row(deal, part, mpor)]

    def package(self, node, mpor):
        """A package's rows: each child's its own, legs paying two currencies one FX row (`crossed`)
        and two floating legs of a currency on two indices one basis row (52.46)."""
        children = [child for child in node['Children'] if child['Instrument'] in self.held]
        rows = [[dict(row, Component=row.get('Component') or child['Instrument'].field.get('Reference'))
                 for row in self.read(child, mpor)] for child in children]
        legs = self.legs(children)
        currencies = sorted({utils.check_rate_name(deal.field[terms.currency])[0] for _, deal, terms in legs})
        if len(currencies) > 2:
            raise ValueError('SACCR: trade {} is a package whose legs pay in {}, no one pair CRE52.35 '
                             'reads'.format(node['Instrument'].field.get('Reference'), ', '.join(currencies)))
        if len(currencies) == 2:
            return [row for position, found in enumerate(rows) if all(
                position != leg for leg, *_ in legs) for row in found] + [self.crossed(legs, mpor)]
        # a floating leg's index the curve its compile forecasts on
        floating = sorted((rows[position][0]['Delta'], position, '.'.join(self.held[deal]['Forward'][-1][
            utils.FACTOR_INDEX_Offset].name)) for position, deal, terms in legs if terms.amount)
        if len(floating) == 2 and floating[0][0] < 0 < floating[1][0] and floating[0][2] != floating[1][2]:
            (_, paid, _), (_, received, index) = floating
            row, pair = rows[received][0], sorted(name for *_, name in floating)
            flip = 1.0 if index == pair[0] else -1.0
            rows[paid], rows[received] = [], [dict(
                row, HedgingSet='{} {}/{}'.format(row['HedgingSet'], *pair), Component='',
                SupervisoryFactor=self.BASIS * row['SupervisoryFactor'],
                **{key: flip * row[key] for key in ('Delta', 'EffectiveNotional', 'Unmargined')})]
        return [row for found in rows for row in found]

    def legs(self, children):
        """`[(position, deal, terms)]` of the linear rate legs among `children`: each declaring the
        currency it pays and no other risk factor, and its size a table's its compile binds, or none,
        its amounts fixed today, and priced as no optionlets."""
        return [(position, child['Instrument'], terms) for position, child in enumerate(children) if len(
            parts := schema.EXPOSURES.get(child['Instrument'].field['Object'], ())) == 1 and (terms := parts[0]).currency
            and not terms.underlying and (terms.amount is None or isinstance(
                child['Instrument'].field[terms.amount], dict)) and not self.optionlets(child['Instrument'])]

    def crossed(self, legs, mpor):
        """The one FX row of `legs` paying two currencies, a cross-currency swap (52.35)."""
        found = []
        for _, deal, terms in legs:
            schedule = self.schedule(deal)
            cash = schedule.schedule
            found.append((utils.check_rate_name(deal.field[terms.currency])[0], cash[np.abs(
                cash[:, CASHFLOW_INDEX_Nominal]).argmax(), CASHFLOW_INDEX_Nominal], cash, hasattr(schedule, 'FXResets')))
        pair, domestic = sorted({leg[0] for leg in found}), utils.check_rate_name(self.params['Currency'])[0]
        notional = max(abs(size) * self.fx(pair[1 - pair.index(currency)] if resets else currency)
                       for currency, size, _, resets in found if currency != domestic)
        own = next((currency for currency, size, *_ in found if size > 0), None)
        maturity = min((day for *_, cash, resets in found if resets
                        for day in cash[:, utils.CASHFLOW_INDEX_FXResetDate] if day > 0), default=self.ends[legs[0][1]])
        return self.entry('FX', '/'.join(pair), '', '', notional, 1.0 if own == pair[0] else -1.0,
                          self.years(maturity), mpor)

    def last_day(self, node):
        """The last day the trade `node` may be active (52.31): a deal holding children it does not
        settle in their place the latest they reach, its own terms unread, else the latest its compile
        revalues it on."""
        if node.get('Children') and not node['Instrument'].settles_children:
            return max(filter(None, map(self.last_day, node['Children'])), default=None)
        built = self.built.get(node['Instrument'])
        return max(built.Instrument.get_reval_dates() if built else (), default=None)

    def entry(self, asset, hedging, subclass, bucket, notional, delta, maturity, mpor):
        """A row of the trades frame: its MF sqrt(min(M, 1)), `maturity` M floored at ten business
        days, or its set's (`mpor` None where unmargined), 1.5 sqrt(MPOR / 250) (52.48, 52.52), and
        its effective notional were the set unmargined, `Unmargined`."""
        supervisory = self.supervisory[asset, subclass]
        unmargined = math.sqrt(min(max(maturity, self.horizon), 1.0))
        factor = unmargined if mpor is None else self.margined_scale * math.sqrt(mpor / self.year)
        return {'AssetClass': asset, 'HedgingSet': hedging, 'Subclass': subclass, 'Bucket': bucket,
                'SupervisoryFactor': supervisory['factor'], 'Correlation': supervisory['correlation'],
                'AdjustedNotional': notional, 'Delta': delta, 'MaturityFactor': factor,
                'EffectiveNotional': notional * delta * factor, 'Unmargined': notional * delta * unmargined}

    def asset(self, deal):
        """The asset class the mapping's `SACCR.Asset_Class` states for `deal`'s type, refused by
        name where it states none."""
        found = self.mapping['SACCR']['Asset_Class'].get(deal.field['Object'])
        if found is None:
            raise ValueError('SACCR: trade {} is a {}, and the mapping classes it under no '
                             'SACCR.Asset_Class'.format(deal.field.get('Reference'), deal.field['Object']))
        return found

    def bucket(self, end):
        """The maturity bucket of an IR row ending `end` years out (52.57(3))."""
        return str(1 + (end >= self.buckets[0]) + (end > self.buckets[1]))

    @staticmethod
    def black(level, forward, side, call, spread, shift=0.0, flip=1.0):
        """52.40's delta of an option long where `side` is one, at strike `level` shifted by `shift`
        on the shifted `forward`, over the vol to expiry `spread`, sigma sqrt(T), on the pair the other
        way up where `flip` is -1; at T nothing the formula's limit, one in the money, none out."""
        moneyness = flip * math.log(forward / (level + shift))
        d1 = (moneyness + 0.5 * spread * spread) / spread if spread else math.copysign(
            math.inf, moneyness) if moneyness else 0.0
        return flip * side * (scipy.special.ndtr(d1) if call == (flip > 0) else -scipy.special.ndtr(-d1))

    def caplets(self, deal, terms, mpor):
        """A row per optionlet of `deal`'s schedule whose rate is still to be known (52.43), its
        `Component` the deal and its period's end."""
        compiled, cash, reference = self.held[deal], self.schedule(deal), deal.field.get('Reference')
        if compiled.get('Digital_Payoff_Rate') is not None:
            raise ValueError('SACCR: trade {} is a {} paying a digital on its rate, whose collar of CRE52.42(3) is '
                             'not built'.format(reference, deal.field['Object']))
        base, resets = self.valuation['Base_Date'], cash.Resets.schedule
        curves = [self.compiled.all_factors[code[utils.FACTOR_INDEX_Offset]] for code in compiled['Forward']]
        # each reset's log growth over its window, the curve's components summed as the pricer sums them
        growth = sum(sign * curve.current_value(t := curve.get_day_count_accrual(base, resets[:, column])) * t
                     for curve in curves for column, sign in (
                         (utils.RESET_INDEX_End_Day, 1.0), (utils.RESET_INDEX_Start_Day, -1.0)))
        accruals, known = resets[:, utils.RESET_INDEX_Accrual], resets[:, utils.RESET_INDEX_Scenario] < 0
        rates = np.where(known, resets[:, RESET_INDEX_Value], np.expm1(growth) / accruals)
        currency, asset = deal.field[terms.currency], self.asset(deal)
        hedging = utils.check_rate_name(currency)[0]
        vol, shift = self.supervisory[asset, '']['option_volatility'], self.shifts.get(hedging, 0.0)
        counts, last = cash.offsets[:, 0].astype(np.int64), self.years(self.ends[deal])
        rows = []
        for flow, end, count in zip(cash.schedule, counts.cumsum(), counts):
            fixing, nominal = slice(end - count, end), flow[CASHFLOW_INDEX_Nominal]
            if not count or known[end - 1]:
                continue
            rate = (resets[fixing, utils.RESET_INDEX_Weight] * rates[fixing]).sum() if compiled[
                'CompoundingMethod'] == 'None' else np.expm1(np.log1p(rates[fixing] * accruals[fixing]).sum()) / (
                    accruals[fixing].sum())
            start, stop = (self.years(flow[column]) for column in (
                utils.CASHFLOW_INDEX_Start_Day, utils.CASHFLOW_INDEX_End_Day))
            delta = self.black(100.0 * flow[utils.CASHFLOW_INDEX_Strike], 100.0 * rate + shift, math.copysign(
                1.0, nominal), compiled['Model'] is pricing.pricer_cap, vol * math.sqrt(self.years(
                    resets[end - 1, RESET_INDEX_Reset_Day])), shift)
            rows.append(dict(self.entry(asset, hedging, '', self.bucket(stop), abs(nominal) * self.fx(
                currency) * self.duration(start, stop), delta, last, mpor), Component='{} {:%Y-%m-%d}'.format(
                    reference, base + pd.Timedelta(days=int(flow[utils.CASHFLOW_INDEX_End_Day])))))
        return rows

    def strip(self, deal, parts, mpor):
        """A strip's rows (52.43): its `parts`' at each of its fixings still to come, `Component` the
        deal, that day and the field its part differs in."""
        fields, reference = deal.field, deal.field.get('Reference')
        if not parts[0].strike:
            raise ValueError('SACCR: trade {} is a {}, whose extension is an option on a strip of forwards CRE52 '
                             'states no delta for'.format(reference, fields['Object']))
        if fields.get('InvertedTarget'):
            raise ValueError("SACCR: trade {} is a {} whose accrual is on the reciprocal of its pair, where CRE52's "
                             'reading at its strike as stated does not hold'.format(reference, fields['Object']))
        named = 'strike' if len({part.strike for part in parts}) > 1 else 'amount'
        days = [day for day, *_ in fields[parts[0].per] if day >= self.valuation['Base_Date']]
        read = [self.row(deal, part, mpor, days) for part in parts] if days else []
        return [dict(row, Component='{} {:%Y-%m-%d} {}'.format(reference, day, getattr(part, named)))
                for position, day in enumerate(days) for part, rows in zip(parts, read) for row in rows[position]]

    def row(self, deal, terms, mpor, expiries=None):
        """`deal`'s rows off its declaration `terms` (`entry`), an option's at its declared expiry,
        or a list of them per day of `expiries`, a strip's fixings; a digital's its collar (52.42(3))."""
        fields, reference = deal.field, deal.field.get('Reference')
        asset, paid = self.asset(deal), terms.pays(fields)
        if isinstance(fields[terms.amount], dict):
            # a leg: S and E its periods' first start and last end; a commodity's
            # units each period's volume at its price multiplier, an equity's the period's still to end
            # first, the next resetting it (52.36); else its notional averaged as an amortising swap's (52.37(2))
            cash = self.schedule(deal).schedule
            starts, nominal = cash[:, utils.CASHFLOW_INDEX_Start_Day], cash[:, CASHFLOW_INDEX_Nominal]
            start, end = self.years(starts.min()), self.years(cash[:, utils.CASHFLOW_INDEX_End_Day].max())
            if asset == 'Equity':
                live = cash[cash[:, utils.CASHFLOW_INDEX_End_Day] > 0, utils.CASHFLOW_INDEX_FixedAmt]
                if not live.size:
                    # every return fixed: known cash, its value V's alone
                    return []
                amount = live[0]
            else:
                amount = (nominal * cash[:, utils.CASHFLOW_INDEX_Start_Mult]).sum() if asset == 'Commodity' else (
                    self.averaged(nominal[0], zip(map(self.years, starts[1:]), -np.diff(nominal)), end))
        else:
            end = self.years(fields[terms.end] if terms.end else max(day for *_, day in schema.settlement_days(
                fields, schema.tenor_fields(type(deal))) if day is not None))
            start = self.years(fields[terms.start]) if terms.start else 0.0
            amount = fields[terms.amount]
        side = math.copysign(1.0, amount) * (
            1.0 if terms.long is None or fields[terms.long[0]] == terms.long[1] else -1.0)
        name = terms.underlying and utils.check_tuple_name(self.unit(deal, terms.underlying))
        bucket = ''
        if asset == 'IR':
            hedging, subclass, bucket = utils.check_rate_name(fields[terms.currency])[0], '', self.bucket(end)
            if name:
                # an inflation leg: a set of its own per currency and index (52.57 FAQ1)
                hedging += ' ' + name
        elif asset == 'FX':
            own = utils.check_rate_name(fields[terms.currency])[0]
            pair = sorted((own, utils.check_rate_name(fields[terms.underlying])[0]))
            # long the pair as it is ordered, the other way up short
            hedging, subclass, side = '/'.join(pair), '', side * (1.0 if own == pair[0] else -1.0)
        elif asset == 'Credit':
            hedging, subclass = name, self.stated(reference, name, 'SACCR', 'Rating')
        elif asset == 'Equity':
            hedging, subclass = name, 'Index' if self.stated(
                reference, name, 'SIMM', 'Bucket') in self.EQUITY_INDICES else 'Single'
        else:
            bucket = self.stated(reference, name, 'SIMM', 'Bucket')
            hedging, subclass = self.sets[bucket]
        supervisory = self.supervisory[asset, subclass]

        size = abs(amount)
        if asset in ('IR', 'Credit'):
            steps = terms.amortisation and fields[terms.amortisation]
            notional = (self.averaged(size, [(self.years(day), step) for day, step in steps.data.items()],
                                      end) if steps else size) * self.fx(
                fields[terms.currency]) * self.duration(start, end)
        elif asset == 'FX':
            other = terms.against(fields, size)
            notional = max(leg * self.fx(currency) for leg, currency in (
                (size, fields[terms.currency]), (other, fields[terms.underlying]))
                if utils.check_rate_name(currency) != utils.check_rate_name(self.params['Currency']))
        else:
            price, currency = self.price(deal, terms.price or terms.underlying) if terms.priced(fields) else (
                1.0, fields[terms.currency])
            notional = size * price * self.fx(currency)

        # M the trade's last day, a component's its own, or the start a trade settles its cash at (Table
        # 1, 52.32 FAQ2)
        maturity = start if terms.runs and fields[terms.runs[0]] != terms.runs[1] else end if terms.end else (
            self.years(self.ends[deal]))
        if not terms.strike:
            return [self.entry(asset, hedging, subclass, bucket, notional, side, maturity, mpor)]
        strike, call = fields[terms.strike], terms.call is True or fields[terms.call[0]] == terms.call[1]
        shift = self.shifts.get(hedging, 0.0) if asset == 'IR' else 0.0
        surface = asset == 'FX' and fields[next(
            key for key, kinds in type(deal).factor_fields.items() if 'FXVol' in kinds)]
        # priced in what its vol surface quotes first: on the pair as quoted (52.59 FAQ1)
        flip = -1.0 if surface and utils.check_rate_name(surface)[0] == utils.check_rate_name(
            fields[terms.underlying])[0] else 1.0

        def at(expiry):
            black = partial(self.black, forward=(self.mean(asset, deal, terms) if terms.average else self.underlying(
                asset, deal, terms, expiry)) + shift, side=side, call=call, spread=supervisory[
                'option_volatility'] * math.sqrt(self.years(expiry)), shift=shift, flip=flip)
            if not paid:
                return [self.entry(asset, hedging, subclass, bucket, notional, black(strike), maturity, mpor)]
            rows = [] if paid == 'cash' else [dict(self.entry(
                asset, hedging, subclass, bucket, notional, black(strike) * (1.0 if call else -1.0), maturity, mpor),
                Component='{} vanilla'.format(reference))]
            if expiry < self.valuation['Base_Date']:
                # its expiry has fixed what it pays: cash its value V's alone, units its vanilla's row
                return rows
            # Q per unit of its amount: one of cash, a unit's strike
            cash = strike if paid == 'units' else 1.0
            digital = self.entry(asset, hedging, subclass, bucket, notional * cash / (0.1 * strike), black(
                (0.95 if call else 1.05) * strike) - black((1.05 if call else 0.95) * strike), maturity, mpor)
            limit = size * cash * self.fx(deal.payoff_ccy) / supervisory['factor']
            digital.update({key: math.copysign(min(abs(digital[key]), limit), digital[key])
                            for key in ('EffectiveNotional', 'Unmargined')})
            return rows + [digital if paid == 'cash' else dict(digital, Component='{} digital'.format(reference))]
        found = [at(expiry) for expiry in ([fields[terms.expiry]] if expiries is None else expiries)]
        return found[0] if expiries is None else found

    def add_ons(self, rows, column):
        """`[add-on]` per asset class over a set's trade `rows`, each effective notional its
        `column`: IR by currency over its three maturity buckets (52.57), FX by pair (52.59),
        credit and equity by entity (52.61, 52.66), commodity by type within its hedging set
        (52.70)."""
        found = []
        for asset in self.SUBCLASSES:
            summed = defaultdict(float)
            for row in rows:
                if row['AssetClass'] == asset:
                    summed[row['HedgingSet'], row['Bucket'], row['SupervisoryFactor'],
                           row['Correlation']] += row[column]
            if asset == 'IR':
                buckets = defaultdict(lambda: np.zeros(3))
                for (currency, bucket, factor, _), notional in summed.items():
                    buckets[currency, factor][int(bucket) - 1] += notional
                found.append(sum(factor * math.sqrt(notional @ self.correlation @ notional)
                                 for (_, factor), notional in buckets.items()))
            elif asset == 'FX':
                found.append(sum(factor * abs(notional) for (_, _, factor, _), notional in
                                 summed.items()))
            else:
                # one single-factor sum per set: credit's and equity's one, commodity's four
                sets = defaultdict(list)
                for (hedging, _, factor, rho), notional in summed.items():
                    sets[hedging if asset == 'Commodity' else ''].append((factor * notional, rho))
                found.append(sum(math.sqrt(sum(rho * add_on for add_on, rho in entities) ** 2 + sum(
                    (1.0 - rho * rho) * add_on * add_on for add_on, rho in entities))
                    for entities in sets.values()))
        return found

    def potential(self, v, c, add_on):
        """`(multiplier, PFE)` (52.20-52.23) of a set at `v` less `c` over its aggregate `add_on`:
        the multiplier one where `v - c` is not negative, falling to its floor as it falls."""
        excess = min(v - c, 0.0)
        decay = math.exp(excess / (2.0 * (1.0 - self.floor) * add_on)) if add_on else float(
            excess == 0.0)
        multiplier = self.floor + (1.0 - self.floor) * decay
        return multiplier, multiplier * add_on

    def netting_set(self, agreement, indices, base):
        """The set's row of the netting sets frame and its valued trades' rows, a trade's value on
        its first: RC (52.10, 52.18), PFE (52.20) and EAD (52.1), a margined set's capped at its
        unmargined one (52.2)."""
        terms = agreement['Instrument'].field
        margined = instruments.NettingCollateralSet.collateralised(terms)
        mpor = max(terms['Liquidation_Period'], self.floors[1] if len(indices) > self.floors[2]
                   else self.floors[0]) if margined else None
        valued = [index for index in indices if base[index][0] is not None]
        rows = [dict(row, Value=None if position else base[index][0]) for index in valued
                for position, row in enumerate(self.exposures(index, mpor))]
        v = sum(base[index][0] for index in valued)
        c, margin = self.collateral(terms) if margined else (0.0, 0.0)
        add_ons = self.add_ons(rows, 'EffectiveNotional')
        multiplier, pfe = self.potential(v, c, sum(add_ons))
        unmargined = max(v - c, 0.0)
        rc = max(unmargined, margin) if margined else unmargined
        ead = self.alpha * (rc + pfe)
        if margined:
            ead = min(ead, self.alpha * (unmargined + self.potential(v, c, sum(self.add_ons(
                rows, 'Unmargined')))[1]))
        skipped = ['{}: {}'.format(self.trades[index][1]['Instrument'].field.get('Reference'), said)
                   for index in indices for said in base[index][1]]
        return dict(zip(self.SETS, (
            terms.get('Reference'), margined, mpor, v, c, rc, *add_ons, sum(add_ons), multiplier,
            pfe, ead, '; '.join(skipped)))), rows

    def collateral(self, terms):
        """`(C, TH + MTA - NICA)` of a margined set at the base date in the calculation currency:
        its opening balance as the engine's balance counts it, in the cash its compile reads
        (`NettingCollateralSet.cash`), held at one less its received haircut and posted at face
        over one less its posted one (`instruments.collateral_credit`), and its credit support
        amounts at their first values, crossed from its agreement's currency."""
        support, agreement = terms['Credit_Support_Amounts'], self.fx(terms['Agreement_Currency'])
        margin = agreement * (support['Received_Threshold'].value() + support[
            'Minimum_Received'].value() - support['Independent_Amount'].value())
        assets = terms['Collateral_Assets']
        if assets.get('Bond_Collateral') or assets.get('Equity_Collateral'):
            raise ValueError('SACCR: netting set {} holds bond or equity collateral, whose value at '
                             'the base date the calculation does not price'.format(
                                 terms.get('Reference')))
        cash = instruments.NettingCollateralSet.cash(terms)
        worth = [row.Amount * self.fx(row.Currency) for row in cash]
        face = sum(worth)
        posted, held = (sum(unit * getattr(row, key) for unit, row in zip(worth, cash))
                        for key in ('Haircut_Posted', 'Haircut_Received'))
        opening = terms['Opening_Balance'] * self.fx(terms['Balance_Currency'])
        balance = opening / (face - posted * (opening < 0))
        return instruments.collateral_credit(balance, face, held), margin

    def report(self, base):
        """The run's results off the book's `base`: a row per netting set and per component of a
        trade it values, in book order, each deal read off its compile (`held`), a structure's parts
        too (`beneath`), and known by its trade's last day (`ends`, `last_day`), a pair's or a share's
        forward read off codes and a spot lag worked out once (`carried`)."""
        self.carried, under = {}, defaultdict(list)
        self.held = {key: deal.Factor_dep for key, deal in self.built.items()}
        self.beneath = {structure.obj.Instrument.resolved_from or structure.obj.Instrument: structure.dependencies
                        for structure in self.compiled.netting_sets.structures()}
        self.ends = {part['Instrument']: day for _, node in self.trades for day in [self.last_day(node)]
                     for _, part in schema.walk([node])}
        for index, (agreement, _) in enumerate(self.trades):
            under[id(agreement)].append(index)
        sets, trades = [], []
        for agreement in self.config.deals['Deals']['Children']:
            row, rows = self.netting_set(agreement, under[id(agreement)], base)
            sets.append(row)
            trades.extend(rows)
        self.output = {'SACCR': {'netting_sets': pd.DataFrame(sets, columns=list(self.SETS)),
                                 'trades': pd.DataFrame(trades, columns=list(self.TRADES))}}
        return {'Stats': self.calc_stats, 'Results': self.output}


def summarize_data(data, percentiles):
    pos_exposure = data.clip(0.0, np.inf)
    neg_exposure = data.clip(-np.inf, 0.0)

    exposure = {
        'EE': np.mean(pos_exposure, axis=1),
        'ENE': np.mean(neg_exposure, axis=1)}

    if percentiles:
        extra = {'PFE_{}'.format(x): np.percentile(data, float(x), axis=1) for x in percentiles.split(',')}
        exposure.update(extra)

    return pd.DataFrame(exposure)


def needs_model(code, switch):
    """A stochastic reading of a curve needs a model on that curve, named off its `code`."""
    if not any(rate[utils.FACTOR_INDEX_Stoch] for rate in code):
        raise ValueError('{} is Yes but {} has no model: give it a model or state No'.format(
            switch, '.'.join(code[-1][utils.FACTOR_INDEX_Offset].name)))


def worker_count(runparallel):
    """How many workers `runparallel` asks for - the knob is that argument, and there is no second.

    `True` keeps the historical meaning, one worker per visible CUDA device, but falls back to a
    SINGLE worker where there is no CUDA rather than to zero: `utils.visible_device_count` returns 0
    on a CPU box or with the devices hidden, and zero workers would leave the parent waiting on a
    queue nothing ever writes to.
    An int asks for exactly that many and is deliberately NOT capped by the device count - workers
    share devices through `job_id % device_count`, so a four-way shard runs on a two-device box and
    an n-way shard runs on a box with no device at all.

    `isinstance(True, int)` is True in Python, so the bool is matched by identity first.
    """
    if runparallel is True:
        return utils.visible_device_count() or 1
    count = int(runparallel)
    if count < 1:
        raise ValueError(
            'runparallel is a worker count: True for one per device, or an int >= 1, got '
            '{!r}'.format(runparallel))
    return count


def shielded(target, job, queue, *args, **kwargs):
    """A worker's body: `target`, which answers on `queue` itself, and on a raise the error put
    there as worker `job`'s answer instead - so the parent re-raises it rather than waiting."""
    try:
        target(*args, **kwargs)
    except Exception as error:
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:
            # an error that cannot cross the process boundary crosses as its own traceback
            error = RuntimeError(traceback.format_exc())
        queue.put({'Job': job, 'Error': error})


def gathered(workers, queue):
    """Start `workers` and take one answer each off `queue`, returned in worker order though the
    queue hands them back in completion order: a worker's error is raised here with the others
    stopped, and a worker dead without answering is named rather than waited on."""
    answers = {}
    for worker in workers:
        worker.start()
    try:
        while len(answers) < len(workers):
            try:
                answer = queue.get(timeout=1.0)
            except Empty:
                silent = ['{} (exit {})'.format(job, worker.exitcode)
                          for job, worker in enumerate(workers)
                          if worker.exitcode not in (None, 0) and job not in answers]
                if silent:
                    raise RuntimeError('worker {} died without answering'.format(
                        ', '.join(silent)))
                continue
            if 'Error' in answer:
                raise answer['Error']
            answers[answer['Job']] = answer
    finally:
        for worker in workers:
            if len(answers) < len(workers) and worker.is_alive():
                worker.terminate()
            worker.join()
    return [answers[job] for job in range(len(workers))]


def calculation_class(name):
    """The calculation a job's `Object` names - the class of that name the Calculation store
    publishes - refused by name where it publishes none."""
    types = schema.mapping['Calculation']['types']
    if name not in types:
        raise ValueError('{!r} is no calculation - this engine runs {}'.format(
            name, ', '.join(sorted(types))))
    return globals()[name]


if __name__ == '__main__':
    pass
