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

import os
import copy
import json
import logging
import operator

from collections import Counter, deque
from functools import reduce

from xml.etree.ElementTree import ElementTree, fromstring

import numpy as np
import pandas as pd

from ._version import __version__
from . import utils
from . import schema
from . import bootstrappers
from .bootstrappers import (bootstrap_dependents, bootstrap_order, bootstrap_precedents,
                            bootstrap_writers, construct_bootstrapper, family_class,
                            market_prices_for, FAMILIES)
from .calculation import calculation_class
from .instruments import construct_instrument, deal_node, Deal, NettingCollateralSet
from .stochasticprocess import construct_calibration_config, construct_process, process_class

Timestamp = pd.Timestamp
DateOffset = pd.DateOffset


class ModelParams(object):
    def __init__(self, state=None):
        # valid risk factor subtypes (only Interest rates at the moment)
        self.valid_subtype = {'BasisSpread': 'BasisSpread'}
        # these models need these additional price factors; process + pricer share ONE params
        # factor (the duplicate AAD leaf is deduped in Calculation._build_factor_state)
        self.implied_models = {
            'CSImpliedForwardPriceModel': 'CSForwardPriceModelParameters',
            'GBMAssetPriceTSModelImplied': 'GBMAssetPriceTSModelParameters',
            'HullWhite2FactorImpliedInterestRateModel': 'HullWhite2FactorModelParameters',
            'LogVar2FJImpliedSpotModel': 'LogVar2FJModelParameters'
        }

        self.modeldefaults = {}
        self.modelfilters = {}
        if state:
            defaults, filters = state
            self.set_state(defaults, filters)

    def set_state(self, defaults, filters):
        for factor, model in defaults.items():
            self.append(factor, (), model)
        for factor, mappings in filters.items():
            # a type stated with no rules has none, and replaces the rules a file states for it
            self.modelfilters.setdefault(factor, [])
            for condition, model in mappings:
                self.append(factor, tuple(condition), model)

    def append(self, price_factor, price_filter, stoch_proc):
        if price_filter == ():
            self.modeldefaults.setdefault(price_factor, stoch_proc)
        else:
            self.modelfilters.setdefault(price_factor, []).append((price_filter, stoch_proc))

    def update(self, modelparams):
        # ExplicitMarketData merges are last-wins (overrides remap existing entries); file parsing stays first-wins
        self.modeldefaults.update(modelparams.modeldefaults)
        for factor, mappings in modelparams.modelfilters.items():
            self.modelfilters[factor] = list(mappings)

    def additional_factors(self, model, factor):
        add_factor = self.implied_models.get(model)
        return utils.Factor(add_factor, factor.name) if add_factor else None

    def search(self, factor, actual_factor, ignore_subtype=False):
        """The model for `factor` (a `utils.Factor`), filter rules first, then the default.

        `actual_factor` is that factor's loaded `Price Factors` block; filter rules key off its
        fields, plus a synthetic `id` holding the dotted factor name.
        """
        price_factor_type = factor.type + ('' if ignore_subtype else self.valid_subtype.get(
            actual_factor.get('Sub_Type'), ''))

        # look for a filter rule
        rule = self.modelfilters.get(price_factor_type)
        if rule:
            factor_attribs = dict({k.lower(): v for k, v in actual_factor.items()}, **{'id': '.'.join(factor.name)})
            for (attrib, value), model in rule:
                if factor_attribs.get(attrib.strip().lower()) == value.strip():
                    return model
        return self.modeldefaults.get(price_factor_type)


def correlation_pairs(section):
    """A `Correlations` section keyed by the `(name, name)` pair the cholesky looks it up under.

    JSON has no tuple key, so the section travels nested by name (`{rate1: {rate2: rho}}`) whether
    it arrives as a market-data file or inside a job's own explicit block. One read for both, or a
    correlation lands under a key nothing looks up and reads as a silent zero.
    """
    pairs = {}
    for rate1, rate_list in section.items():
        for rate2, correlation in rate_list.items():
            pairs.setdefault((rate1, rate2), correlation)
    return pairs


def correlation_names(pairs):
    """`correlation_pairs` inverted - the section nested by name, which is the shape JSON holds."""
    nested = {}
    for (rate1, rate2), value in pairs.items():
        nested.setdefault(rate1, {}).setdefault(rate2, value)
    return nested


class CustomJsonEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, utils.Curve):
            return_value = {'.Curve': {'meta': obj.meta, 'data': obj.array.tolist()}}
        elif isinstance(obj, Deal):
            return_value = {'.Deal': obj.field}
        elif isinstance(obj, ModelParams):
            return_value = {'.ModelParams': {'modeldefaults': obj.modeldefaults, 'modelfilters': obj.modelfilters}}
        elif isinstance(obj, utils.Descriptor):
            return_value = {'.Descriptor': obj.data}
        elif isinstance(obj, utils.Percent):
            return_value = {'.Percent': 100.0 * obj.amount}
        elif isinstance(obj, utils.Basis):
            return_value = {'.Basis': 10000.0 * obj.amount}
        elif isinstance(obj, utils.Offsets):
            grid = []
            for x in obj.data:
                w = [utils.offset_string(obj) for obj in x]
                grid.append({'.DateOffset': w[0]} if len(w) == 1 else {'.DateOffset': w[0], '.Offset': w[1]})
            return {'.Grid': grid}
        elif isinstance(obj, utils.CreditSupportList):
            return_value = {'.CreditSupportList': [[rating, value] for rating, value in obj.data.items()]}
        elif isinstance(obj, utils.DateEqualList):
            return_value = {
                '.DateEqualList': [[date.strftime('%Y-%m-%d')] + list(value) for date, value in obj.data.items()]}
        elif isinstance(obj, utils.DateList):
            return_value = {'.DateList': [[date.strftime('%Y-%m-%d'), value] for date, value in obj.data.items()]}
        elif isinstance(obj, DateOffset):
            return_value = {'.DateOffset': utils.offset_string(obj)}
        elif isinstance(obj, Timestamp):
            # a date stays a date (old files re-encode byte-stable); a non-midnight stamp keeps its
            # time, or values_hash cannot tell the 09:15 snapshot from the 16:30 one
            return_value = {'.Timestamp': obj.strftime('%Y-%m-%d')
                            if obj == obj.normalize() else obj.isoformat()}
        elif isinstance(obj, pd.DataFrame):
            # `split` reconstructs through `pd.DataFrame(**data)`; the object cast is what makes a
            # missing cell `null`, since a NaN in a float column is not JSON
            return_value = {'.DataFrame': obj.astype(object).where(
                obj.notna(), None).to_dict(orient='split')}
        elif isinstance(obj, np.ndarray):
            return_value = obj.tolist()
        else:
            raise TypeError('{!r} is a {} and no wire tag writes one, so the document cannot be '
                            'saved - store the field as a type the wire form carries'.format(
                                obj, type(obj).__name__))
        return return_value


#: What each wire tag but `.Deal` holds, as the refusal of one holding anything else states it.
WIRE_FORMS = {
    '.Curve': '{"meta": [...], "data": [[point, value], ...]}', '.Percent': 'a number of percent',
    '.Basis': 'a number of basis points', '.Descriptor': 'a value',
    '.DateList': '[[date, value], ...]', '.DateEqualList': '[[date, value, ...], ...]',
    '.CreditSupportList': '[[rating, amount], ...]', '.DateOffset': 'a period such as "3M"',
    '.Grid': 'a list of periods, each one period or a pair of them',
    '.Timestamp': 'a date such as "2024-06-28"',
    '.ModelParams': '{"modeldefaults": {...}, "modelfilters": {...}}'}


def decode_wire(dct, deal):
    """One wire tag as the object it names - the `object_hook` of both loaders - and a tag holding
    what it does not read refused by name, saying what it holds (`WIRE_FORMS`).

    `deal` is the `.Deal` adapter the caller supplies: a constructed instrument where the
    `Valuation Configuration` is known, a `utils.DeferredDeal` where a job's merged market data is
    not loaded yet. Every other tag reads the same on both paths.
    """
    if '.Deal' in dct:
        return deal(dct['.Deal'])
    try:
        if '.Curve' in dct:
            return utils.Curve(dct['.Curve']['meta'], dct['.Curve']['data'])
        elif '.Percent' in dct:
            return utils.Percent(dct['.Percent'])
        elif '.Basis' in dct:
            return utils.Basis(dct['.Basis'])
        elif '.Descriptor' in dct:
            return utils.Descriptor(dct['.Descriptor'])
        elif '.DateList' in dct:
            return utils.DateList({Timestamp(date): val for date, val in dct['.DateList']})
        elif '.DateEqualList' in dct:
            return utils.DateEqualList([[Timestamp(values[0])] + values[1:]
                                        for values in dct['.DateEqualList']])
        elif '.CreditSupportList' in dct:
            return utils.CreditSupportList(dct['.CreditSupportList'])
        elif '.DateOffset' in dct and '.Offset' in dct:
            return [utils.parse_period(dct['.DateOffset']), utils.parse_period(dct['.Offset'])]
        elif '.DateOffset' in dct:
            # ONE wire spelling read two ways: every producer writes the STRING ('3M'), the kwargs
            # dict is what old bytes on disk carry - both read, only one written
            period = dct['.DateOffset']
            return utils.parse_period(period) if isinstance(period, str) else DateOffset(**period)
        elif '.Grid' in dct:
            return utils.Offsets([(x if isinstance(x, list) else [x]) for x in dct['.Grid']])
        elif '.Timestamp' in dct:
            return Timestamp(dct['.Timestamp'])
        elif '.ModelParams' in dct:
            return ModelParams((dct['.ModelParams']['modeldefaults'],
                                dct['.ModelParams']['modelfilters']))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        tag = next(key for key in WIRE_FORMS if key in dct)
        stated = json.dumps(dct[tag], cls=CustomJsonEncoder)
        raise ValueError('a {} tag holds {}, not {}'.format(
            tag, WIRE_FORMS[tag], stated if len(stated) <= 60 else stated[:57] + '...'))
    return dct


def as_internal(dct):
    """`decode_wire` with each `.Deal` kept a `utils.DeferredDeal`, the hook both file loaders read
    with: a deal cannot be constructed until the merged Valuation Configuration is known."""
    return decode_wire(dct, utils.DeferredDeal)


def wire_sections(params, names):
    """The named sections in the form JSON holds them - `Correlations` nested by name, JSON having
    no tuple key. Both writers of a market-data block read it."""
    return {name: correlation_names(params[name]) if name == 'Correlations' else params[name]
            for name in names}


def as_json(obj):
    """Plain JSON, through the one encoder for what JSON has no form for - a Curve, a Timestamp, a
    results table. The HTTP surface and `derivus.spine`'s run RESULT both go through it, so a replay
    claim and the answer it is compared against are the same bytes.
    """
    return json.loads(json.dumps(obj, cls=CustomJsonEncoder))


def compress_deal_data(deals):
    def filter_deals(deals, values):
        filtered = []
        unfiltered = []
        for deal in deals:
            (filtered if deal['Instrument'].field['Reference'] in values else unfiltered).append(deal)
        return filtered, unfiltered

    def compress_CFFloatingInterestListDeal(unders, ref):
        compressed = []
        all_margin = {}
        all_notional = {}
        terms = {}
        for deal in unders:
            buy_sell = 1.0 if deal['Instrument'].field['Buy_Sell'] == 'Buy' else -1.0
            # the block's terms hold tables (`Properties`): grouped on their JSON spelling
            stated = {k: v for k, v in deal['Instrument'].field['Cashflows'].items() if k != 'Items'}
            prop_key = json.dumps(stated, sort_keys=True, cls=CustomJsonEncoder)
            terms[prop_key] = stated
            margin_list = all_margin.setdefault(prop_key, {})
            notional_list = all_notional.setdefault(prop_key, {})
            for cf in deal['Instrument'].field['Cashflows']['Items']:
                cf_key = tuple(sorted(
                    [(k, v) for k, v in cf.items() if k not in ['Notional', 'Resets', 'Margin']]))
                reset_key = tuple(sorted([tuple(x) for x in cf['Resets']]))
                key = (cf_key, reset_key)
                notional = buy_sell * cf['Notional']
                margin_list[key] = margin_list.setdefault(key, 0.0) + cf['Margin'] * notional
                notional_list[key] = notional_list.setdefault(key, 0.0) + notional

        # finish this off
        prop_index = 0
        for cf_prop, margin_list in all_margin.items():
            leg = []
            existing_deals = unders[prop_index:]
            notional_list = all_notional[cf_prop]
            for key, val in margin_list.items():
                notional = notional_list[key]
                cashflow = dict(key[0])
                cashflow['Resets'] = [list(x) for x in list(key[1])]
                if notional:
                    cashflow['Notional'] = notional
                    cashflow['Margin'] = utils.Basis(10000.0 * val / notional)
                    leg.append(cashflow)
                elif val:
                    cashflow['Notional'] = val
                    cashflow['Margin'] = utils.Basis(10000.0)
                    leg.append(cashflow)
                    logging.warning('Float Cashflow Nominal compressed to 0.0 and margin is not 0 - TEST')
                else:
                    logging.info('Float Cashflow Nominal compressed to 0.0 and margin is 0 - will be skipped')

            # check that there are no overlapping resets (if so - create a new leg)
            final = sorted(leg, key=lambda x: (x['Payment_Date'], x['Accrual_Start_Date'], x['Accrual_End_Date']))
            # can just check the first reset because we sorted them earlier
            splits = [i + 1 for i, (x, y) in enumerate(
                zip(final[:-1], final[1:])) if x['Resets'][0][0] > y['Resets'][0][0]]

            if len(splits) >= len(existing_deals):
                # can happen with e.g. prime linked swaps (many resets per day): add them uncompressed
                compressed.extend(existing_deals)
            else:
                for i, (deal, m, n) in enumerate(zip(existing_deals, [0] + splits, splits + [None])):
                    legnum = '_Leg{}'.format(i) if splits else ''
                    deal['Instrument'].field['Buy_Sell'] = 'Buy'
                    deal['Instrument'].field['Cashflows'] = dict(terms[cf_prop])
                    deal['Instrument'].field['Cashflows']['Items'] = final[m:n]
                    deal['Instrument'].field['Reference'] = 'Compressed_CFFloat_{}_{}{}'.format('Buy', ref, legnum)
                    compressed.append(deal)

                # move the existing deal index forward
                prop_index += i + 1

        return compressed

    # return this as our compressed portfolio
    reduced_deals = deals
    # first try and compress equity_swaps - a node that never became a Deal is not compressible,
    # and is named by `nameless_deals` rather than died on here
    equity_swaps = [x for x in reduced_deals if isinstance(x['Instrument'], Deal)
                    and x['Instrument'].field['Object'] == 'EquitySwapletListDeal']
    # don't bother if there are less than 400 swaps
    if equity_swaps and len(equity_swaps) > 400:
        logging.info('Compressing {} EquitySwaplets'.format(len(equity_swaps)))
        eq_unders = {}
        ir_unders = {}
        eq_swap_ref = {x['Instrument'].field['Reference']: x['Instrument'].field['Equity'] for x in equity_swaps}
        all_eq_swap, all_other = filter_deals(reduced_deals, eq_swap_ref.keys())

        # first load all compressible deals
        for k in all_eq_swap:
            key = tuple(
                sorted([(field, tuple(value) if isinstance(value, list) else value)
                        for field, value in k['Instrument'].field.items()
                        if field not in ['Reference', 'Buy_Sell', 'Cashflows']]))

            if k['Instrument'].field['Object'] == 'EquitySwapletListDeal':
                # need to split buys and sells because there could be at different prices for the same day
                buy_sell = (('Buy_Sell', k['Instrument'].field['Buy_Sell']),)
                eq_unders.setdefault(key + buy_sell, []).append(k)
            else:
                # pair up with the equity leg so that it's easy to track funding per stock
                under_eq = eq_swap_ref[k['Instrument'].field['Reference']]
                ir_unders.setdefault(key + (under_eq,), []).append(k)

        # now compress
        eq_compressed = {}
        for k, unders in eq_unders.items():
            cf_list = {}
            for deal in unders:
                for cf in deal['Instrument'].field['Cashflows']['Items']:
                    key = tuple([(k, v) for k, v in cf.items() if k != 'Amount'])
                    cf_list[key] = cf_list.setdefault(key, 0.0) + cf['Amount']

            # edit the last deal
            deal['Instrument'].field['Cashflows']['Items'] = [dict(k + (('Amount', v),)) for k, v in cf_list.items()]
            deal['Instrument'].field['Reference'] = 'Compressed_EQSwaplet_{}_{}'.format(
                deal['Instrument'].field['Buy_Sell'], deal['Instrument'].field['Equity'])
            eq_compressed.setdefault(deal['Instrument'].field['Equity'], []).append(deal)

        ir_compressed = {}
        for k, unders in ir_unders.items():
            ir_compressed.setdefault(k[-1], []).extend(compress_CFFloatingInterestListDeal(unders, k[-1]))

        for k, v in eq_compressed.items():
            all_other.extend(v)
            # a swaplet list booked without a funding leg has none to add
            all_other.extend(ir_compressed.get(k, ()))

        reduced_deals = all_other

    return reduced_deals


def traverse_prerequisites(x, adj):
    seen = set(adj[x])
    queue = deque(adj[x])
    while queue:
        i = queue.popleft()
        yield i
        for t in adj[i]:
            if t not in seen:
                seen.add(t)
                queue.append(t)


#: derived fields are fields that embed other risk factors
dependant_fields = {'FxRate': [('Interest_Rate', 'InterestRate')],
                    'ForwardPrice': [('Currency', 'FxRate')],
                    'ReferencePrice': [('ForwardPrice', 'ForwardPrice')],
                    'InflationRate': [('Price_Index', 'PriceIndex')],
                    'CommodityPrice': [('Interest_Rate', 'InterestRate'),
                                       ('Forward_Rate', 'ForwardRate'), ('Currency', 'FxRate')],
                    'EquityPrice': [('Interest_Rate', 'InterestRate'), ('Currency', 'FxRate')]}

#: conditional fields need to potentially include correlation and fx vol surfaces (e.g. reference
#: prices). Each reads the instrument, its own loaded block and the whole `params` the walk is over
conditional_fields = {
    # a compo or quanto paid off a reference's forward in another currency, as `check_option_data`
    # reads it: the pair's vol and its correlation with the reference, named local to payoff. Only
    # a stated `Reference_Type` reaches a ForwardPrice, through `dependant_fields['ReferencePrice']`
    'ForwardPrice': lambda instrument, factor_fields, params: [
        utils.Factor('FXVol', tuple(sorted([instrument.field['Currency'], factor_fields['Currency']]))),
        utils.Factor('Correlation', tuple('FxRate.{0}.{1}/ReferencePrice.{2}.{0}'.format(
            factor_fields['Currency'], instrument.field['Currency'],
            instrument.field['Reference_Type']).split('.')))
        ] if instrument.payoff_type != 'Standard'
        and instrument.field['Currency'] != factor_fields['Currency'] else [],
    # SpotModel params, plus a quanto or compo payoff's pair vol and correlation. Keyed on the
    # UNDERLYING like ForwardPrice above; the surface these two name is the CURRENCY PAIR's, so
    # it is an FXVol whatever asset class the underlying belongs to.
    'EquityPrice': lambda instrument, factor_fields, params:
    ([utils.spot_model_factor(instrument.options['SpotModel'],
                              utils.check_rate_name(instrument.field['Equity']))]
     if instrument.options.get('SpotModel', 'None') != 'None'
     and instrument.field.get('Equity') is not None else []) +
    ([utils.Factor('Correlation', tuple('EquityPrice.{0}/FxRate.{1}'.format(
        instrument.field['Equity_Volatility'],
        '.'.join(sorted([factor_fields['Currency'], instrument.payoff_ccy]))
    ).split('.'))),
      utils.Factor('FXVol', tuple(sorted([factor_fields['Currency'], instrument.payoff_ccy])))]
     if instrument.field.get('Equity_Volatility')
     and instrument.payoff_type != 'Standard'
     and factor_fields['Currency'] != instrument.payoff_ccy else []),
    # FX analogue, keyed on the pair by the same `utils.spot_model_currency` rule the deal's own
    # lookup takes, or discovery loads a block the compile will not ask for
    'FxRate': lambda instrument, factor_fields, params: spot_model_factors(instrument, params),
    # a swaption starting after its expiry: the correlation of the two co-starting swap rates its
    # mid-curve vol reads, named on the surface (`SwaptionDeal.gap`)
    'InterestYieldVol': lambda instrument, factor_fields, params: [
        utils.Factor('Correlation', tuple('InterestYieldVol.{0}/InterestYieldVol.{0}'.format(
            instrument.field['Forecast_Rate_Volatility']).split('.')))
        ] if getattr(instrument, 'gap', None) else [],
}


def spot_model_factors(instrument, params):
    """The `<SpotModel>ModelParameters` factor this deal's pair keys, or `[]`.

    NEVER REFUSES. `discover_factors` runs OUTSIDE `DealStructure`'s per-deal guard, so a refusal
    here takes the whole job down where the contract is one skipped deal; a key that will not
    resolve is left to `instruments.get_spot_model_params_factor`, whose `KeyError` the dependency
    loop logs and skips BY NAME. getattr-guarded: `FxRate` is also visited with a bare `{}`.
    """
    field = getattr(instrument, 'field', {})
    if getattr(instrument, 'options', {}).get('SpotModel', 'None') == 'None' or None in (
            field.get('Underlying_Currency'), field.get('Currency')):
        return []
    try:
        return [utils.spot_model_factor(instrument.options['SpotModel'],
                                        utils.spot_model_currency(
                                            utils.check_rate_name(field['Underlying_Currency']),
                                            utils.check_rate_name(field['Currency']),
                                            utils.check_rate_name(
                                                params['System Parameters']['Base_Currency'])))]
    except (ValueError, KeyError):
        return []


def filter_data_frame(df, from_date, to_date):
    index1 = (pd.Timestamp(from_date) - utils.excel_offset).days
    index2 = (pd.Timestamp(to_date) - utils.excel_offset).days
    return df.loc[index1:index2]


class Config(object):
    """Reads and writes the JSON market data and deals file, and parses the date grids a portfolio's
    dynamic dates come from.
    """

    def __init__(self, base_currency='USD'):
        """The default state of the system.

        `calibrated_factors` (`{Factor: theta*}`, still connected to its quotes) and `quote_leaves`
        (the quote leaf per market-price block) are what a bootstrap that kept its graph leaves
        behind. Both hold TENSORS, so they cannot live in `Price Factors`, which is written back
        out as JSON.
        """
        self.file_ref = 'root'
        self.deals = {'Deals': {'Children': []}, 'Calculation':{}, 'Attributes':{}}
        # the factor walk's last answer and the deal list it walked - see factor_universe
        self._universe, self._universe_of = None, None
        self.calibrations = {'CalibrationConfig': {'MarketDataArchiveFile': {}, 'Calibrations': []}}
        self.holidays = {}
        # the sha256 of each file the loaded job names, by the key it names it under
        self.files = {}
        self.calendar_file = ''
        self.stressed_config_file = None
        # the JSON each mapping or parameters file the job names holds, by the name it writes
        self.documents = {}
        self.archive = None
        self.archive_columns = {}

        # tensor outputs of a graph-keeping bootstrap - see docstring - and the calibration
        # artifacts a propagating one published, kept by the config whose market they were fitted
        # on for the session that bootstrapped
        self.calibrated_factors = {}
        self.quote_leaves = {}
        self.artifacts = utils.ArtifactStore()

        # the default state of the system; the version stamps the ENGINE that loaded the
        # document - no document is read for one and none is kept
        self.version = ['Derivus', __version__]
        self.params = {
            'System Parameters':
                {'Base_Currency': base_currency,
                 'Base_Date': '',
                 'Correlations_Healing_Method': 'Eigenvalue_Raising'
                 },
            'Model Configuration': ModelParams(),
            'Price Factors': {},
            'Price Factor Interpolation': ModelParams(),
            'Price Models': {},
            'Correlations': {},
            'Market Prices': {},
            'Valuation Configuration': {},
            'Bootstrapper Configuration': {}
        }

        # make sure that there are no default calibration mappings
        self.calibration_process_map = {}

    def job(self):
        """A config for ONE job over this parse of a market data file: each section its own, holding
        the file's blocks by reference, so what the job states, calibrates or patches replaces a
        block on its own section and never writes the parse the next job starts from."""
        job = copy.copy(self)
        job.params = {name: ModelParams((section.modeldefaults, section.modelfilters))
                      if isinstance(section, ModelParams) else dict(section)
                      for name, section in self.params.items()}
        job.deals = dict(self.deals)
        job.calibrated_factors, job.quote_leaves = {}, {}
        job.artifacts = utils.ArtifactStore()
        job._universe = job._universe_of = None
        return job

    def deals_from_object_map(self, object_map):
        """A `{Object: {Reference: field}}` map (a Hedging_Problem's Tradable_Instruments or
        Liabilities block) as `[{'Instrument': Deal}, ...]`, through the one block adapter."""
        return [deal_node({'Object': obj_type, 'Reference': ref, **obj_field},
                          self.params['Valuation Configuration'])
                for obj_type, obj_data in object_map.items()
                for ref, obj_field in obj_data.items()]

    def set_calculation_children(self, nodes):
        """Install constructed instrument nodes as the canonical deal-tree children."""
        self.deals['Deals']['Children'] = nodes

    def parse_period(self, period):
        """`'3M'` -> a `DateOffset`, through the one grammar the wire form is written by."""
        return utils.parse_period(period)

    def parse_grid(self, run_date, max_date, grid, past_max_date=False):
        """The dates a grid spells, NOT adjusted to the next business day, capped at max_date (plus
        the first date past it when `past_max_date`).
        """

        fixed_dates = [(run_date + code[0], code[1] if len(code) > 1 else None)
                       for code in utils.grid_items(grid)] + [(Timestamp.max, None)]
        dates = set()
        finish = False

        for date_rule, next_date_rule in zip(fixed_dates[:-1], fixed_dates[1:]):
            next_date = date_rule[0]
            if next_date > max_date:
                break
            else:
                dates.add(next_date)
            if date_rule[1]:
                while True:
                    next_date = next_date + date_rule[1]
                    if next_date > max_date:
                        finish = True
                        break
                    if next_date > next_date_rule[0]:
                        break
                    dates.add(next_date)

            if finish:
                break

        if past_max_date:
            dates.add(next_date)

        return dates

    def parse_calendar_file(self, filename, data=None):
        """The xml calendar in `filename`, or in `data` where the caller holds its bytes, as
        `holidays`, which it answers: per location the business-day offset and the plain data it is
        built from, the holidays by date and the weekend rule, which `Context.plan_hash` reads."""
        self.holidays = {}
        root = ElementTree(file=filename).getroot() if data is None else fromstring(data)
        for elem in root.iter():
            if elem.attrib.get('Location'):
                holidays = dict(tuple(x.split("|")) for x in
                                elem.attrib['Holidays'].split(', ')) if elem.attrib['Holidays'] else {}
                self.holidays[elem.attrib['Location']] = {
                    'businessday': pd.tseries.offsets.CustomBusinessDay(
                        holidays=holidays.keys(), weekmask=utils.WeekendMap[elem.attrib['Weekends']]),
                    'holidays': holidays, 'weekends': elem.attrib['Weekends']}
        return self.holidays

    def fetch_all_calibration_factors(self, override={}):
        """`{'present': ..., 'absent': ...}` for `calibrate_factors` - the Price Factors entries
        `Model Configuration` routes to a model, and the archive columns not already covered that
        it also routes. Assumes `parse_json` loaded valid market data and calibration config.
        """
        def _rate_info(factor, block, override):
            """The `RateInfo` `Model Configuration` routes `factor` to, or None where it routes it
            nowhere. `block` is its loaded Price Factors entry - `{}` for an archive column the book
            carries no block for, whose archive stem therefore takes no Sub_Type suffix."""
            price_factor = utils.check_rate_name(factor)
            model_config = self.params['Model Configuration'].search(
                utils.Factor(price_factor[0], price_factor[1:]), block)
            model = override.get(model_config, model_config)
            if not model:
                return None
            subtype = block.get('Sub_Type')
            archive_name = utils.Factor(price_factor[0] + (subtype if subtype and subtype != "None" else ''),
                                        price_factor[1:])
            return utils.RateInfo(utils.check_tuple_name(utils.Factor(model, price_factor[1:])),
                                  utils.check_tuple_name(archive_name),
                                  self.calibration_process_map.get(model))

        price_factors = self.params.get('Price Factors', {})
        model_factor = {factor: info for factor in price_factors
                        if (info := _rate_info(factor, price_factors[factor], override)) is not None}

        # compare by archive_name — the JSON key lacks the subtype suffix
        covered_archives = {v.archive_name for v in model_factor.values()}
        remaining_rates = set([col.split(',')[0] for col in self.archive.columns]).difference(covered_archives)
        remaining_factor = {factor: info for factor in remaining_rates
                            if (info := _rate_info(factor, {}, {})) is not None}

        return {'present': model_factor, 'absent': remaining_factor}

    def bootstrap(self, only=None, wanted=None):
        """Runs all the bootstrappers in one process. For multiprocessing
        bootstrapping, call `construct_bootstrapper` directly.

        `only` NARROWS THE RUN to the `Market Prices` blocks whose numbers moved: those and every
        block that reads one of them (`bootstrappers.bootstrap_dependents`) are covered and the
        rest are left exactly as they stand, so a tick of one curve re-solves that curve and what
        discounts on it rather than the whole market. None is every block. `wanted` narrows it
        again, to what the price factors it names stand on (`bootstrappers.bootstrap_writers`,
        `bootstrap_precedents`), so a run for one book leaves what the book never reads standing.

        THE CONFIGURATION DRIVES THE LOOP: each `Bootstrapper Configuration` entry names a family,
        `bootstrappers.market_prices_for` selects the blocks that family reads, and the family is
        handed those alone - so the selection is stated once here rather than as a type test inside
        each family's own `bootstrap`. Both empty cases are named: a configured family the book
        carries no block for, and a block type no configured family claims.

        THE ORDER IS A TOPOLOGICAL SORT (`bootstrappers.bootstrap_order`) over what each family
        writes against what it reads, so a curve is solved before the fit that prices on it
        whatever order the file gives - and `derivus_bootstrap` takes the same order off the same
        function.

        A bootstrapper handed blocks that leaves no `<type>.*` price factor behind silently did
        nothing (misnamed Market Prices block), so every family handed blocks is checked against
        the type it writes, its own name; one handed none is logged and passed over. A family is
        handed its blocks on the market's own `Base_Date`, and one stating none refuses by name.
        """
        prices = self.params.get('Market Prices')
        if prices is None:
            raise ValueError('{}: there is no Market Prices section, and a bootstrap reads its '
                             'quotes from that section - load market data that carries '
                             'one'.format(self.file_ref))
        # a block no family reads, or a family no class answers to, is a refusal, never a skip
        families = sorted(cls.market_factor_type for cls in FAMILIES)
        orphans = sorted({utils.check_rate_name(x)[0] for x in prices} - set(families))
        if orphans:
            raise ValueError('Market Prices carries {}, which no price family reads; the families read '
                             '{}'.format(', '.join(orphans), ', '.join(families)))
        entries = self.params['Bootstrapper Configuration']
        # every entry names a class before any of them runs, and the order is what it reads
        section = [(name, entries[name]) for name in bootstrap_order(entries)]
        selected = None if only is None else bootstrap_dependents(self.params, only)
        if wanted is not None:
            standing = bootstrap_precedents(self.params, bootstrap_writers(prices, wanted))
            selected = standing if selected is None else selected & standing
        claimed = {family_class(name).market_factor_type for name, _ in section}
        unclaimed = sorted({utils.check_rate_name(x)[0] for x in prices} - claimed)
        if unclaimed:
            logging.warning('Market Prices carries {} that no configured family claims - the '
                            'Bootstrapper Configuration section names {}. Those blocks are not '
                            'read'.format(', '.join(unclaimed),
                                          ', '.join(name for name, _ in section) or 'nothing'))
        for bootstrapper_name, params in section:
            stem = params.get(schema.PRICES_KEY) if isinstance(params, dict) else None
            if isinstance(params, dict) and stem is None:
                logging.warning(
                    'Bootstrapper Configuration.{0} declares no {1} - in process the family is '
                    'looked up and {2} used, but the multiprocessing path routes without the '
                    'engine and needs it. Write {1} {3!r}'.format(
                        bootstrapper_name, schema.PRICES_KEY,
                        family_class(bootstrapper_name).market_factor_type,
                        family_class(bootstrapper_name).market_factor_type[:-len('Prices')]))
            blocks = market_prices_for(
                bootstrapper_name, self.params['Market Prices'], declared=stem)
            if selected is not None:
                blocks = {name: block for name, block in blocks.items() if name in selected}
                if not blocks:
                    continue
            if not blocks:
                family = family_class(bootstrapper_name).market_factor_type
                logging.warning('Bootstrapper {} is configured and the book carries no {} block '
                                'for it - nothing to fit'.format(bootstrapper_name, family))
            elif not self.params['System Parameters']['Base_Date']:
                raise ValueError('{}: System Parameters states no Base_Date, the day {} solves its '
                                 'quotes on'.format(self.file_ref, bootstrapper_name))
            try:
                bootstrapper = construct_bootstrapper(bootstrapper_name, params)
            except Exception as refusal:
                raise ValueError(
                    'Bootstrapper Configuration {0} refuses the declarations it was given, so no '
                    '{0} price factor is written and the first deal that wants one fails on a '
                    'missing factor instead. Fix the entry or remove it - {1}'.format(
                        bootstrapper_name, refusal)) from refusal

            # the connected factors standing when it runs, for a solve pricing on one of them
            bootstrapper.connected = self.calibrated_factors
            bootstrapper.bootstrap(self.params['System Parameters'],
                                   self.params['Price Models'],
                                   self.params['Price Factors'],
                                   self.params['Price Factor Interpolation'],
                                   blocks,
                                   self.holidays)

            # a family that kept its calibration on the tape hands the leaves over here, for
            # `_build_factor_state`. A WHOLE run drops its OWN keys first, so one that stops
            # publishing leaves no stale connected tensor standing; a narrowed run replaces what it
            # covered and leaves every block it did not look at standing.
            written, block = bootstrapper_name, bootstrapper.market_factor_type
            if selected is None:
                self.calibrated_factors = {
                    factor: theta for factor, theta in self.calibrated_factors.items()
                    if factor.type != written}
                self.quote_leaves = {name: leaf for name, leaf in self.quote_leaves.items()
                                     if utils.check_rate_name(name)[0] != block}
            self.calibrated_factors.update(getattr(bootstrapper, 'calibrated', {}))
            self.quote_leaves.update(getattr(bootstrapper, 'quote_leaves', {}))
            for artifact in getattr(bootstrapper, 'published', ()):
                self.artifacts.put(artifact)

            # empty result = the bootstrapper silently did nothing - see docstring
            if blocks and not [x for x in self.params['Price Factors'] if x.startswith(written + '.')]:
                logging.error('Bootstrapper {0} wrote no {1}.* price factor - check the Market '
                              'Prices section'.format(bootstrapper_name, written))

    def propagated_factor(self, factor):
        """`(nodes, artifact_id)` for the factor `Calculation.factor_leaf` should mint instead of
        the one in `Price Factors`, or `None` where nothing asks - a calibration RIDDEN to the
        quotes standing right now, and the identity of the calibration it rode.

        The id travels with the numbers because a ride is the one thing the replay tuple cannot
        name: `plan_hash`, `values_hash`, the engine version and the seed are all blind to WHICH
        artifact was in the store. Pure: reads `Market Prices` under the family's `Bootstrapper
        Configuration` entry, the base date, the interpolation scheme and a content-addressed
        artifact of this config's own store, and writes none of them, so two EXECUTEs over one
        `(artifact, quotes)` mint the same leaf. One family answers today: the one whose operator
        has a unique fixed point.
        """
        return bootstrappers.InterestRate.propagate(self.artifacts, factor, self.params)

    def calibrate_factors(self, from_date, to_date, factors, smooth=0.0, correlation_cuttoff=0.2,
                          overwrite_correlations=True, vol_shift=0.0):
        """Calibrates `factors` (`utils.RateInfo` values from `fetch_all_calibration_factors`) on
        the archive between from_date and to_date. Overwrites the in-memory Price Models section;
        an explicit `write_marketdata_json` is what persists it.
        """
        factor_correlation_names = []
        consolidated_df = None
        ak = []
        num_indexes = 0
        num_factors = 0
        # related columns come from the archive header: a comma sub-key (`X,SUB` pairs with `Tenor.SUB`)
        # or a chained-name prefix (an ObservedBasis pulls its parent spot)
        def _related_archive_cols(archive_name):
            extras = []
            for col in self.archive_columns.get(archive_name, []):
                parts = col.split(',', 1)
                if len(parts) < 2:
                    continue
                try:
                    float(parts[1])
                except ValueError:
                    sub = parts[1]
                    for other_arch in self.archive_columns:
                        if other_arch == archive_name:
                            continue
                        other_parts = other_arch.split('.', 1)
                        if len(other_parts) >= 2 and other_parts[1] == sub:
                            extras.extend(self.archive_columns[other_arch])
            # an ObservedBasis is named by its parent chain; pull the parent's columns by that
            # prefix. A declared Chained_Basis column is ALWAYS pulled and REPLACES the positional
            # pull where that parent is itself a basis; a primary-parent pull always stays.
            parts = archive_name.split('.')
            if parts[0] == 'ObservedBasis' and len(parts) > 2:
                declared = self.params['Price Factors'].get(archive_name, {}).get('Chained_Basis')
                parent = '.'.join(parts[1:-1])
                for other_arch in self.archive_columns:
                    op = other_arch.split('.', 1)
                    if other_arch != archive_name and len(op) >= 2 and op[1] == parent \
                            and not (declared and op[0] == 'ObservedBasis'):
                        extras.extend(self.archive_columns[other_arch])
                if declared:
                    link = f'ObservedBasis.{declared}'
                    if link in self.archive_columns:
                        extras.extend(self.archive_columns[link])
            return extras

        total_rates = reduce(operator.concat,
                             [self.archive_columns[rate.archive_name] + _related_archive_cols(rate.archive_name)
                              for rate in factors.values()], [])
        total_rates = list(dict.fromkeys(total_rates))
        factor_data = filter_data_frame(self.archive, from_date, to_date)[total_rates]

        for rate_name, rate_value in sorted(factors.items()):
            primary_cols = [col for col in factor_data.columns if col.split(',')[0] == rate_value.archive_name]
            related_cols = [c for c in _related_archive_cols(rate_value.archive_name) if c in factor_data.columns]
            df = factor_data[primary_cols + related_cols]
            # now remove spikes
            data_frame = df[np.abs(df - df.median()) <= (smooth * df.std())].interpolate(method='index') \
                if smooth else df
            logging.info(
                'Calibrating {0} (archive name {1}) with raw shape {2} and cleaned non-null shape {3}'.format(
                    rate_name, rate_value.archive_name, str(df.shape), str(data_frame.dropna().shape)))

            try:
                result = rate_value.calibration.calibrate(data_frame, vol_shift, num_business_days=252.0)
            except Exception as refusal:
                # the calibration class's own words, or the one case where there is no class
                logging.error('{0} is not calibrated and is skipped - {1}'.format(
                    rate_value.archive_name,
                    'CalibrationConfig names no Method for {}'.format(rate_value.model_name)
                    if rate_value.calibration is None else '{} refused it: {}'.format(
                        type(rate_value.calibration).__name__, refusal)))
                continue

            if (np.array(result.correlation).max() > 1) or (np.array(result.correlation).min() < -1) or (
                    result.delta.std() == 0).any():
                logging.error('Data errors in factor {0} resulting in incorrect correlations - skipping'.format(
                    rate_value.archive_name))
                continue

            model_tuple = utils.check_rate_name(rate_value.model_name)
            model_factor = utils.Factor(model_tuple[0], model_tuple[1:])

            process_name, addons = construct_process(model_factor.type, None, result.param).correlation_name

            for sub_factors in addons:
                factor_correlation_names.append(
                    utils.check_tuple_name(utils.Factor(process_name, model_factor.name + sub_factors)))

            consolidated_df = result.delta if consolidated_df is None else pd.concat(
                [consolidated_df, result.delta], axis=1)
            ak.append((result.correlation, result.delta.shape[1]))

            self.params['Price Models'][rate_value.model_name] = result.param

            num_indexes += result.delta.shape[1]
            num_factors += rate_value.calibration.num_factors

        if consolidated_df is None:
            raise ValueError(
                'Every one of the {0} factors asked for was skipped, so there is no innovation to '
                'correlate and nothing to write: {1}. The reason each was skipped is logged above '
                'it'.format(len(factors), ', '.join(sorted(
                    rate.archive_name for rate in factors.values()))))

        a = np.zeros((num_factors, num_indexes))
        rho = consolidated_df.corr()
        offset = 0
        row_num = 0
        # each block advances the offset by its OWN delta width, carried with it: reading the
        # inner loop's last variable mis-slices `a` where a block is empty
        for coeff, width in ak:
            for factor_index, factor in enumerate(coeff):
                a[row_num + factor_index, offset:offset + len(factor)] = factor
            row_num += len(coeff)
            offset += width

        # the projection is not guaranteed to land inside [-1, 1] - clipped rather than healed
        factor_correlations = a.dot(rho).dot(a.T).clip(-1.0, 1.0)

        if overwrite_correlations:
            self.params['Correlations'] = {}

        for index1 in range(len(factor_correlation_names) - 1):
            for index2 in range(index1 + 1, len(factor_correlation_names)):
                if np.fabs(factor_correlations[index1, index2]) > correlation_cuttoff:
                    self.params['Correlations'][
                        (factor_correlation_names[index1], factor_correlation_names[index2])] = \
                        factor_correlations[index1, index2]

    def walk_deals(self, holding=False):
        """Every instrument in the book, depth first, or only those holding children where `holding`.
        `walk_groups` semantics: an `Ignore` node is skipped whole, and recursion is on `Children`
        being PRESENT, never on the type."""
        def live(node):
            return not schema.ignored(node)

        return (node['Instrument'] for _, node in schema.walk(self.deals['Deals']['Children'], live)
                if live(node) and (node.get('Children') or not holding))

    def factor_universe(self, children=None):
        """Every price factor the deal walk reaches, split by whether the market data has a block
        for it: `resolved` is what a run would build, `missing` is the want-list. `children`, deal
        nodes this config loaded, walks those alone in place of the book's whole tree, so one load
        answers each of several subtrees.

        Calls `discover_factors` rather than `calculate_dependencies` because the want-list needs no
        model resolution; dates are taken as `BaseValuation` takes them (`calc_dates=False`).

        A factor goes missing in two ways and the want-list is their union: a type carrying
        dependants raises `KeyError` on the absent block and is SKIPPED before `dependent_factors`,
        while every other type is discovered happily and fails later in `construct_factor` - so it
        is the set difference against `Price Factors`.

        A deal whose values are not what it declares they are is left out of the walk
        (`readable`): discovery reads the block's own dates and amounts, so a bare-string date or a
        string amount dies inside it, and a want-list is a question only a readable block can be
        asked. A deal merely MISSING a field it must state is walked and still reports what it
        lacks, unless its dates read that field by name, which raises: then it is left out too.

        A `Calculation` block its declarations refuse is not walked either - the walk cannot name a
        report currency the block does not state - so both halves are empty and its messages come
        back under `calculation`.
        """
        refused = self.calculation_refusals()
        if refused:
            return {'resolved': [], 'missing': [], 'calculation': refused}
        # cached against the deal list it walked, because `validate` and `describe` both read it
        # and the booking verbs load a fresh document rather than editing a loaded book in place
        children = self.deals['Deals']['Children'] if children is None else children
        if self._universe_of is children:
            return self._universe
        options = self.deals['Calculation']
        factors, skipped, _, _ = self.discover_factors(
            options, options['Base_Date'], '0d', False, readable=True, children=children)
        names = set(map(utils.check_tuple_name, factors))

        self._universe_of = children
        self._universe = {'resolved': sorted(names.intersection(self.params['Price Factors'])),
                          'missing': sorted(skipped.union(names.difference(self.params['Price Factors'])))}
        return self._universe

    def nameless_deals(self):
        """`{walk position: refusal}` for every node whose `Object` named no deal type.

        One reading, two readers: `validate` files each as that node's authoring message, and the
        compile refuses on the lot - a `{}` carries no `base_currency` to stamp, and one deal
        nobody can name must not make the whole book unpriceable without saying which.
        """
        return {position: 'deal at position {} names no deal type - Object is {!r}; name a '
                          'declared type or delete the deal'.format(
                              position, instrument.get('Object'))
                for position, instrument in enumerate(self.walk_deals())
                if not isinstance(instrument, Deal)}

    def calculation_refusals(self):
        """What the `Calculation` block's own declarations say against it, as the class its `Object`
        names judges it before a run (`Calculation.refusals`) - or that it names no calculation."""
        block = self.deals['Calculation']
        try:
            return calculation_class(block.get('Object')).refusals(block)
        except ValueError as refusal:
            return [str(refusal)]

    def validate(self):
        """What stops this job running, as data: the authoring messages of every deal in the book,
        the price factors the book names that the market data has no block for, and what the
        `Calculation` block's declarations say against it.

        Keyed by the deal's `Reference`, with the walk position appended where that is blank or
        repeated. A deal whose VALUES are not what it declares them to be does not reach the factor
        walk (`factor_universe`) - discovery reads the block's own dates and amounts, and one that
        never parsed is what it died on - nor does one whose dates read a field it omits, which its
        messages name, nor any deal under a refused calculation. Nothing here raises, and a message
        never stops a deal pricing.
        """
        deals, nameless = {}, self.nameless_deals()
        for position, instrument in enumerate(self.walk_deals()):
            key = None if position in nameless else instrument.field.get('Reference')
            messages = [nameless[position]] if position in nameless \
                else schema.validate_instrument(instrument)
            if messages:
                key = key or '#{}'.format(position)
                deals[key if key not in deals else '{}#{}'.format(key, position)] = messages

        return {'deals': deals, 'factors': self.factor_universe()['missing'],
                'calculation': self.calculation_refusals()}

    def unstated(self, holding=False):
        """Every deal's `Deal.unstated` in book order, or only those holding children where
        `holding`: what no read of the job survives, which `validate` reports among the rest, and,
        of a node holding children, what no run prices around."""
        return [said for instrument in self.walk_deals(holding) if isinstance(instrument, Deal)
                for said in instrument.unstated()]

    def describe(self):
        """What the engine made of this job without running it: the book counted by the `Object` a
        deal was constructed from, the price factors it reaches on both sides of the want-list, and
        the `Calculation` block as loaded, and the netting sets a run collateralises, by reference.

        A node whose `Object` names no deal type is absent from the counts - `construct_instrument`
        logged it and returned the bare `{'Object': name}`, no `Deal`; `validate` is where it is
        reported.
        """
        return {'deals': dict(Counter(
                    instrument.field['Object'] for instrument in self.walk_deals()
                    if isinstance(instrument, Deal))),
                'collateralized_sets': [
                    instrument.field['Reference'] for instrument in self.walk_deals()
                    if isinstance(instrument, NettingCollateralSet)
                    and instrument.collateralised(instrument.field)],
                'factors': self.factor_universe(),
                'calculation': self.deals['Calculation']}

    def calculate_dependencies(self, options, base_date, base_MTM_dates, calc_dates=True):
        """The dependent factors, the stochastic and additional models, the full list of reset
        dates and optionally the potential currency settlements, for the given set of deals.

        Idempotent: both halves read the loaded config and write nothing, so `params` stays
        pristine. Iterating the `dependent_factors` dict is iterating the topological order
        `discover_factors` sorted it into, which is the RNG-substream order every process reads.
        """
        dependent_factors, _, reset_dates, currency_settlement_dates = self.discover_factors(
            options, base_date, base_MTM_dates, calc_dates)
        stochastic_factors, additional_factors = self.find_models(dependent_factors)

        return dependent_factors, stochastic_factors, additional_factors, reset_dates, currency_settlement_dates

    def discover_factors(self, options, base_date, base_MTM_dates, calc_dates=True,
                         readable=False, children=None):
        """Every price factor the deal walk reaches, ordered so a factor follows the factors it
        depends on, with the reset and settlement dates the walk collected.

        Also returns the price factors it asked the market data for and did NOT find: a type
        carrying dependants raises `KeyError` on its own block and is logged and skipped rather than
        discovered, so this is the only place that knowledge exists. A type without dependants is
        discovered happily and fails later, in `construct_factor`. Reads the market data, writes
        nothing.

        `readable` walks only the deals whose values are what their declarations say and whose
        dates read no field they omit - what `factor_universe` asks, a run asking over the book as
        it is. `children` walks those deal nodes in place of the book's.
        """
        def update_nested_rates(factor, rates_to_add):
            # tail periods take the mapped nested type, linked to their parent prefix; a type switch
            # leaves the full-name head key virtual (drop it)
            nested = utils.NESTED[factor.type]
            for i in range(1, len(factor.name) + 1):
                rates_to_add.update({utils.Factor(factor.type if i == 1 else nested, factor.name[:i]): [
                    utils.Factor(factor.type if i == 2 else nested, factor.name[:i - 1])] if i > 1 else []})
            if nested != factor.type and len(factor.name) > 1:
                rates_to_add.pop(factor, None)

        def add_chained_bases(head_type, rates_to_add):
            """A basis block may declare `Chained_Basis`: the next link of a chain that must CLOSE.
            Whenever any member enters the universe every member follows, under EVERY calculation.
            An open link riding another factor's finished path is the linked-parent family
            (BasisLinkedSpotModel) and declares no such field.

            `Chained_Lag` says where each link binds: lag 0 is a real graph edge - the link
            simulates first, which insertion order cannot guarantee - and a lagged link is the
            chain's day boundary and orders nothing. A closed chain must lag somewhere, or it is a
            same-instant loop. Links stay on one primary; a self-reference, foreign root, open chain
            or non-returning walk is a config error, loud."""
            for start in [f for f in rates_to_add if f.type == 'ObservedBasis']:
                if not self.params['Price Factors'].get(
                        utils.check_tuple_name(start), {}).get('Chained_Basis'):
                    continue
                members, cur = [start], start
                while True:
                    name = self.params['Price Factors'].get(
                        utils.check_tuple_name(cur), {}).get('Chained_Basis')
                    if not name:
                        raise Exception(
                            'Chained_Basis chain through {0} does not close - {1} declares no '
                            'link back. An open link is the linked-parent family '
                            '(BasisLinkedSpotModel), not a chain'.format(
                                utils.check_tuple_name(start), utils.check_tuple_name(cur)))
                    nxt = utils.Factor('ObservedBasis', utils.check_rate_name(name))
                    if nxt.name[:1] != cur.name[:1] or nxt == cur:
                        raise Exception(
                            'Chained_Basis on {0} names {1} - a chained link must be a '
                            'different factor on the same primary'.format(
                                utils.check_tuple_name(cur), utils.check_tuple_name(nxt)))
                    if nxt == start:
                        break
                    if nxt in members:
                        raise Exception(
                            'Chained_Basis chain through {0} revisits {1} without closing on '
                            'its start'.format(
                                utils.check_tuple_name(start), utils.check_tuple_name(nxt)))
                    members.append(nxt)
                    cur = nxt
                if not any(int(self.params['Price Factors'][utils.check_tuple_name(m)].get(
                        'Chained_Lag', 0)) for m in members):
                    raise Exception(
                        'Chained_Basis chain through {0} lags nowhere - a closed chain must '
                        'declare Chained_Lag on the link that crosses the day boundary, or it '
                        'is a same-instant loop'.format(utils.check_tuple_name(start)))
                for member in members:
                    if member not in rates_to_add:
                        update_nested_rates(utils.Factor(head_type, member.name), rates_to_add)
                    # a same-row link is read off the link's finished path - a real edge
                    block = self.params['Price Factors'][utils.check_tuple_name(member)]
                    if not int(block.get('Chained_Lag', 0)):
                        rates_to_add[member].append(utils.Factor(
                            'ObservedBasis', utils.check_rate_name(block['Chained_Basis'])))

        def get_rates(factor, instrument):
            rates_to_add = {factor: []}
            # pull the name-prefix chain first; the head period carries the dependant/conditional fields
            if factor.type in utils.NESTED and len(factor.name) > 1:
                update_nested_rates(factor, rates_to_add)
                if utils.NESTED[factor.type] == 'ObservedBasis':
                    add_chained_bases(factor.type, rates_to_add)
                factor = utils.Factor(factor.type, factor.name[:1])
            factor_name = utils.check_tuple_name(factor)

            if factor.type in dependant_fields:
                block = self.params['Price Factors'][factor_name]
                linked_factors = [utils.Factor(kind, utils.check_rate_name(block[field]))
                                  for field, kind in dependant_fields[factor.type] if block.get(field)]
                # an `FxRate` stating no curve reads the one named as its currency
                # (`FxRate.get_repo_curve_name`), where the market data holds it
                own = utils.Factor('InterestRate', factor.name)
                held = utils.check_tuple_name(own) in self.params['Price Factors']
                if factor.type == 'FxRate' and held and not linked_factors:
                    linked_factors.append(own)
                for linked_factor in linked_factors:
                    if linked_factor.type in dependant_fields and linked_factor.type in \
                            utils.NESTED and len(linked_factor.name) > 1:
                        # a composed link: the recursion registers its chain, the head with its own
                        # dependants and no virtual full name, so the factor reads the last link
                        rates_to_add.update(get_rates(linked_factor, instrument))
                        rates_to_add[factor].append(
                            utils.Factor(utils.NESTED[linked_factor.type], linked_factor.name))
                        continue
                    # add it assuming no dependencies
                    rates_to_add.setdefault(linked_factor, [])
                    if linked_factor.type in dependant_fields:
                        rates_to_add.update(get_rates(linked_factor, instrument))
                    # link it to the original factor
                    rates_to_add[factor].append(linked_factor)

                    # check that we include any nested factors
                    if linked_factor.type in utils.NESTED and len(linked_factor.name) > 1:
                        update_nested_rates(linked_factor, rates_to_add)

            if factor.type in conditional_fields:
                for conditional_factor in conditional_fields[factor.type](
                        instrument, self.params['Price Factors'][factor_name], self.params):
                    rates_to_add[factor].append(conditional_factor)
                    rates_to_add.update({conditional_factor: []})

            return rates_to_add

        def walk_groups(deals, price_factors, factor_tenors):

            def get_price_factors(rates_to_add, rate_tenors, instrument):

                def iter_factors(field_name, factor_type, companion):
                    for raw in utils.get_fieldname(field_name, instrument.field):
                        values = raw if isinstance(raw, list) else [raw]
                        for v in values:
                            name = utils.check_rate_name(v)
                            yield utils.Factor(factor_type, name[:1] if companion else name)

                def add_rates_for_factor(factor):
                    try:
                        # a conditional factor is re-read at every occurrence, and its dependencies
                        # are the union of all of them rather than the last deal's
                        for found, edges in get_rates(factor, instrument).items():
                            known = rates_to_add.setdefault(found, [])
                            known.extend(edge for edge in edges if edge not in known)
                        return
                    except KeyError as e:
                        # the key names the block the lookup wanted - this factor's own, or that
                        # of a dependant it embeds. Skipped here, it reaches nothing downstream
                        skipped_factors.add(e.args[0])
                        logging.warning("Price Factor %s not found in market data", e)
                        logging.error("Skipping Price Factor")

                reval_dates = instrument.get_reval_dates()
                max_reval = max(reval_dates) if reval_dates else None
                for field_name, factor_types in instrument.factor_fields.items():
                    # a type declared beside a composable spot is the spot's own, on its primary
                    spot = any(kind in utils.BASIS_COMPOSABLE_TYPES for kind in factor_types)
                    for factor_type in factor_types:
                        companion = spot and factor_type not in utils.BASIS_COMPOSABLE_TYPES
                        for factor in iter_factors(field_name, factor_type, companion):
                            if max_reval is not None:
                                rate_tenors.setdefault(factor, set()).add(max_reval)
                            if factor not in rates_to_add or factor.type in conditional_fields:
                                add_rates_for_factor(factor)
                if getattr(type(instrument), 'observes', None) is not None:
                    base_ccy = self.params['System Parameters'].get('Base_Currency')
                    for idx in schema.index_named(instrument.field, type(instrument).observes, base_ccy):
                        if 'Fixings.' + idx in self.params['Price Factors']:
                            rates_to_add.setdefault(utils.Factor('Fixings', utils.check_rate_name(idx)), [])
                            if factor not in rates_to_add:      # virtual type-switched full name
                                rate_tenors.pop(factor, None)

            resets = {base_date}
            children = []
            settlement_currencies = {}

            for node in deals:
                instrument = node['Instrument']

                # an Object naming no class loaded as the bare name it was authored with
                # (construct_instrument logs and returns it), and a node that never became a Deal
                # has no factors to contribute
                if schema.ignored(node) or not isinstance(instrument, Deal) or (
                        readable and schema.unreadable(instrument)):
                    continue

                if node.get('Children'):
                    node_children, node_resets, node_settlements = walk_groups(
                        node['Children'], price_factors, factor_tenors)
                else:
                    node_children, node_resets, node_settlements = None, resets, settlement_currencies

                try:
                    instrument.reset(self.holidays)
                except KeyError:
                    # its dates read a field it omits, which its declarations name to `validate`
                    # and, on a leaf, its compile skips by name (`Deal.unstated`)
                    if readable or not node.get('Children') and instrument.unstated():
                        continue
                    raise

                children.append(instrument)
                if calc_dates:
                    instrument.finalize_dates(
                        self.parse_grid, base_date, base_MTM_dates, node_children, node_resets, node_settlements)
                get_price_factors(price_factors, factor_tenors, instrument)

                if node_children is not None:
                    resets.update(node_resets)
                    for key, value in node_settlements.items():
                        settlement_currencies.setdefault(key, set()).update(value)

            return children, resets, settlement_currencies

        def add_interest_rate(curve_name):
            # a blank risk-free curve is the base currency's own, which the base `FxRate` brings
            # with these dates, and a blank funding curve the risk-free one
            if not curve_name:
                return
            interest_rate_factor = utils.Factor(
                'InterestRate', utils.check_rate_name(curve_name))

            # make sure to add the reset dates to this interest rate (and what it depends on)
            dependent_factor_tenors[interest_rate_factor] = reset_dates
            dependent_factors.update(get_rates(interest_rate_factor, {}))
            for sub_factor in traverse_prerequisites(interest_rate_factor, dependent_factors):
                dependent_factor_tenors[sub_factor] = reset_dates

        # the list of returned factors
        dependent_factors = {}
        # the factors the walk asked the market data for and did not find
        skipped_factors = set()
        # complete list of reset dates referenced
        reset_dates = set()
        # complete list of currency settlement dates
        currency_settlement_dates = {}

        # only if we have a portfolio of trades can we calculate its dependencies
        if self.deals:
            report_currency = options['Currency']
            base_factor = utils.Factor(
                'FxRate', utils.check_rate_name(self.params['System Parameters']['Base_Currency']))

            dependent_factors = get_rates(base_factor, {})

            # store the max date the factor is needed
            dependent_factor_tenors = {}

            dependant_deals, reset_dates, currency_settlement_dates = walk_groups(
                self.deals['Deals']['Children'] if children is None else children,
                dependent_factors, dependent_factor_tenors)

            report_factor = utils.Factor('FxRate', utils.check_rate_name(report_currency))
            report_currency_dependencies = get_rates(report_factor, {})

            if report_factor != base_factor:
                report_currency_dependencies[report_factor].append(base_factor)

            dependent_factors.update(report_currency_dependencies)
            # make sure the reporting currency is around till the end
            dependent_factor_tenors[report_factor] = reset_dates
            for reporting_factor in traverse_prerequisites(report_factor, dependent_factors):
                dependent_factor_tenors[reporting_factor] = reset_dates

            if options.get('Credit_Valuation_Adjustment', {}).get('Calculate', 'No') == 'Yes':
                dependent_factors.update(get_rates(
                    utils.Factor('SurvivalProb', utils.check_rate_name(
                        options['Credit_Valuation_Adjustment']['Counterparty'])),
                    {})
                )
            if options.get('Funding_Valuation_Adjustment', {}).get('Calculate', 'No') == 'Yes':
                add_interest_rate(options['Funding_Valuation_Adjustment'].get('Funding_Cost_Interest_Curve'))
                add_interest_rate(options['Funding_Valuation_Adjustment'].get('Funding_Benefit_Interest_Curve'))
                add_interest_rate(options['Funding_Valuation_Adjustment'].get('Risk_Free_Curve'))

                # need to weight the FVA by the survival prob of the counterparty (if defined)
                if options['Funding_Valuation_Adjustment'].get('Counterparty'):
                    dependent_factors.update(get_rates(
                        utils.Factor('SurvivalProb', utils.check_rate_name(
                            options['Funding_Valuation_Adjustment']['Counterparty'])), {})
                    )

            # update the linked factor max tenors
            missing_tenors = {}
            for k, v in dependent_factor_tenors.items():
                for linked_factor in traverse_prerequisites(k, dependent_factors):
                    missing_tenors.setdefault(linked_factor, set()).update(v)

            # make sure the base currency is always first
            for k, v in dependent_factors.items():
                if k.type == 'FxRate' and k != base_factor and base_factor not in v:
                    v.append(base_factor)

            # canonical: the order processes draw their random rows in is a function of the factor
            # graph, never of the order deals, fields or registries happen to list them
            sorted_factors = utils.topological_sort(dependent_factors, canonical=True)
            v_max = max(reset_dates)
            for k, v in missing_tenors.items():
                dependent_factor_tenors.setdefault(k, set()).update(min(x, v_max) for x in v)
            dependent_factors = {k: max(dependent_factor_tenors.get(k, reset_dates)) for k in sorted_factors}

        return dependent_factors, skipped_factors, reset_dates, currency_settlement_dates

    def find_models(self, sorted_factors):
        """Splits the ordered factor universe into stochastic and (by set difference) static. A
        factor is stochastic iff `Model Configuration` resolves it to a process, it is not the base
        currency's own FX rate (identically one), and its parameters are available - a `Price Models`
        block, or for an implied model the `Price Factors` block of the factor it implies off. Reads
        the config, writes nothing."""
        stochastic_factors = {}
        additional_factors = {}
        for factor in sorted_factors:
            stoch_proc = self.params['Model Configuration'].search(factor, self.params['Price Factors'].get(
                utils.check_tuple_name(factor), {}))
            # might need implied parameters
            additional_factor = self.params['Model Configuration'].additional_factors(stoch_proc, factor)
            base_fx = factor.type == 'FxRate' and factor.name[0] == self.params['System Parameters']['Base_Currency']
            if stoch_proc and not base_fx:
                process_class(stoch_proc)
                factor_model = utils.Factor(stoch_proc, factor.name)
                implied = additional_factor is not None and self.params['Price Factors'].get(
                    utils.check_tuple_name(additional_factor)) is not None
                if implied or utils.check_tuple_name(factor_model) in self.params['Price Models']:
                    stochastic_factors.setdefault(factor_model, factor)
                    if additional_factor:
                        additional_factors.setdefault(factor_model, additional_factor)
                else:
                    log_fn = logging.warning if len(factor.name)>1 else logging.error
                    log_fn(
                        'Risk Factor {0} using stochastic process {1} missing in Price Models section'.format(
                            utils.check_tuple_name(factor), stoch_proc))

        return stochastic_factors, additional_factors

    def merge_section(self, name, data):
        """One loaded section merged onto the section of that name: `Correlations` re-keyed by the
        `(name, name)` pair the cholesky looks it up under, a `ModelParams` by its own last-wins
        verb. Both load sites read it, the market-data file and a job's explicit block."""
        self.params[name].update(correlation_pairs(data) if name == 'Correlations' else data)

    @staticmethod
    def resolve_deferred(obj, val_config):
        """Materialise every `utils.DeferredDeal` inside `obj` against `val_config`."""
        if isinstance(obj, utils.DeferredDeal):
            return construct_instrument(obj.payload, val_config)
        if isinstance(obj, dict):
            return {k: Config.resolve_deferred(v, val_config) for k, v in obj.items()}
        if isinstance(obj, list):
            return [Config.resolve_deferred(v, val_config) for v in obj]
        return obj

    def resolve_deals(self):
        """Materialise any deferred `.Deal` blocks in `Market Prices` or `self.deals` against the
        merged `Valuation Configuration`."""
        val_config = self.params['Valuation Configuration']
        if self.params['Market Prices']:
            self.params['Market Prices'] = self.resolve_deferred(
                self.params['Market Prices'], val_config)
        if self.deals:
            self.deals = self.resolve_deferred(self.deals, val_config)

    def parse_json(self, filename, data=None, defer_deals=False):
        """One market-data file MERGED onto the declared sections, read from `filename` unless the
        caller holds its bytes as `data`. Several files may be loaded onto one config, each carrying
        the sections it has, so a section no file carries is empty rather than missing; a section
        name this engine does not declare refuses by name. `.Deal` rows stay deferred until the
        merged `Valuation Configuration` is known (caller calls `resolve_deals` when `defer_deals`)."""
        if data is None:
            with open(filename, 'rb') as f:
                data = f.read()
        self.file_ref = os.path.splitext(os.path.split(filename)[-1])[0]
        data = json.loads(data, object_hook=as_internal)

        if 'MarketData' in data:
            for name, section in data['MarketData'].items():
                if name not in self.params:
                    raise ValueError(
                        '{}: {!r} is not a section this engine reads, so nothing would load it - '
                        'the sections are {}'.format(self.file_ref, name, ', '.join(self.params)))
                self.merge_section(name, section)

        if 'Deals' in data:
            self.deals = data['Deals']
        if not defer_deals:
            self.resolve_deals()

        if 'CalibrationConfig' in data:
            self.calibrations = data['CalibrationConfig']

            # load the archive file - separator defaults to tab for back-compat with legacy
            # archives; override via "sep" in MarketDataArchiveFile
            mkt_data_details = self.calibrations['MarketDataArchiveFile']
            frame = pd.read_csv(mkt_data_details['name'], skiprows=mkt_data_details['skiprows'],
                                sep=mkt_data_details.get('sep', '\t'),
                                index_col=mkt_data_details['index_column'])
            self.load_archive_frame(frame)
            self.calibration_process_map = {k: construct_calibration_config(
                k, v) for k,v in self.calibrations['Calibrations'].items()}

    def load_archive_frame(self, frame):
        """Install an archive `DataFrame` (indexed by dates or Excel-offset ints) for calibration,
        normalising its index to Excel day ints and indexing columns by archive stem."""
        archive = frame.copy()
        if not pd.api.types.is_numeric_dtype(archive.index):
            archive.index = (pd.to_datetime(archive.index) - utils.excel_offset).days
        self.archive = archive
        self.archive_columns = {}
        for col in self.archive.columns:
            self.archive_columns.setdefault(col.split(',')[0], []).append(col)

    def read_json(self, filedata):
        if isinstance(filedata, tuple):
            self.file_ref = filedata[1]
            data = json.loads(filedata[0], object_hook=as_internal)
        else:
            with open(filedata, 'rt', encoding='utf-8') as f:
                self.file_ref = os.path.splitext(os.path.split(filedata)[-1])[0]
                data = json.load(f, object_hook=as_internal)

        return data

    def write_marketdata_json(self, json_filename):
        with open(json_filename, 'wt', encoding='utf-8') as f:
            f.write(json.dumps({'MarketData': wire_sections(self.params, self.params),
                                'Version': self.version}, separators=(',', ':'), cls=CustomJsonEncoder))


if __name__ == '__main__':
    pass
