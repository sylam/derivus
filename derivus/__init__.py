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

__author__ = "Shuaib Osman"
__license__ = "Free for non-commercial use"
__all__ = ['version_info', '__version__', '__author__', '__license__', 'Context', 'getpath',
           'set_collateral', 'load_market_data', 'run_baseval', 'run_cmc', 'summarize_data',
           'update_dict']

import os
import json
import torch
import hashlib
import numbers
import pathlib
import logging
import pandas as pd

from ._version import version_info, __version__
# schema FIRST: it assembles `mapping` from the declaring modules, and importing one of those
# first would have it read a half-initialised module
from . import schema
from . import utils
from .schema import deal_at
from .config import (CustomJsonEncoder, Config, compress_deal_data, correlation_names,
                     wire_sections)
from .calculation import (BaseValuation, CreditMonteCarlo, HedgeMonteCarlo, SACCR, SIMM,
                          calculation_class, summarize_data)
from .utils import update_dict


def getpath(pathlist):
    """
    returns the first valid path in pathlist
    """
    for path in pathlist:
        if os.path.isdir(path):
            return path


def canonical(obj):
    """The bytes the engine hashes `obj` as: sorted keys, tight separators, and `CustomJsonEncoder`
    for everything a config tree holds that JSON has no form for. A blob is named by the sha256 of
    its bytes, so an engine hash of an object is the address of these bytes in the record's store."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'),
                      cls=CustomJsonEncoder).encode('utf-8')


def content_hash(obj):
    """sha256 over `canonical(obj)`."""
    return hashlib.sha256(canonical(obj)).hexdigest()


def set_collateral(cfg, Agreement_Currency, Balance_Currency, Opening_Balance, Received_Threshold=0.0,
                   Posted_Threshold=0.0, Minimum_Received=100000.0, Minimum_Posted=100000.0, Liquidation_Period=10.0):
    """
    Loads CSA details on the root netting set in the given context
    """
    cfg.deals['Deals']['Children'][0]['Instrument'].field.update(
        {'Agreement_Currency': Agreement_Currency, 'Opening_Balance': Opening_Balance,
         'Apply_Closeout_When_Uncollateralized': 'No', 'Collateralized': 'True', 'Settlement_Period': 0.0,
         'Balance_Currency': Balance_Currency, 'Liquidation_Period': Liquidation_Period,
         'Credit_Support_Amounts':
             {'Received_Threshold': utils.CreditSupportList({1: Received_Threshold}),
              'Minimum_Received': utils.CreditSupportList({1: Minimum_Received}),
              'Posted_Threshold': utils.CreditSupportList({1: Posted_Threshold}),
              'Minimum_Posted': utils.CreditSupportList({1: Minimum_Posted})
              }
         }
    )


def load_market_data(rundate, path, json_name='MarketData.json', calendar_name='calendars.cal'):
    """
    Loads a json marketdata file and corresponding calendar (assumed to be named 'calendars.cal')
    :param rundate: folder inside path where the marketdata file resides
    :param path: root folder for the marketdata, calendar and trades
    :param json_name: name of the marketdata json file (default MarketData.json)
    :return: a context object with the data and calendars loaded
    """

    config = Config()
    config.parse_json(os.path.join(path, rundate, json_name))
    if os.path.isfile(os.path.join(path, 'calendars.cal')):
        config.parse_calendar_file(os.path.join(path, calendar_name))
    else:
        logging.warning('Calendar file {} not loaded'.format(calendar_name))

    config.params['System Parameters']['Base_Date'] = pd.Timestamp(rundate)

    return config


def solve_deal_field(document, deal_path, field, target=0.0, bounds=None, tolerance=0.01,
                     max_iterations=30, reading=None):
    """Solve ONE field of a deal so the deal's own value lands on `target` - par forwards
    (target 0), sales margins, a collar's second strike, a strike to a premium.

    For a `BaseValuation` job and a field declared `bind='value'` (`schema.value_bound`), the job
    compiles ONCE (`BaseValuation.prepare_revalue`) and each iterate mutates the field in place and
    re-evaluates (`BaseValuation.revalue`); structural fields and other calculations recompile per
    iterate. An iterate that skipped what it could not price refuses by name (`utils.run_whole`),
    never reading a zero. The document's seed is fixed, so a Monte-Carlo-priced objective is
    DETERMINISTIC and the solved field is conditional on that draw.

    With `bounds`, bracketed brentq; without, a secant from the field's current value - exact in
    two evaluations for anything affine in the field. Raises when the residual cannot reach
    `tolerance`, naming it.

    THREE THINGS REFUSE BEFORE ANY PRICING, because a root find is not where a desk finds out: a
    field the deal's type does not declare, a `bounds` that is not a pair of numbers with
    `low < high`, and - after the loop - a search that never converged, which scipy states in its
    own terms and this restates in the field, the target and the last residual.

    Returns `(solved_value, evaluations, residual, out)`, `out` being the full output of the run
    AT the solved value. `reading` makes the context each iterate loads on, a new one by default.
    """
    from scipy import optimize

    block = deal_at(document, deal_path)['Instrument']['.Deal']
    declared = schema.instrument_fields(block.get('Object'))
    if field not in declared:
        raise ValueError('{} is not a field of {} - it declares {}'.format(
            field, block.get('Object'), ', '.join(declared)))
    if bounds is not None and not (
            len(bounds) == 2 and all(isinstance(end, numbers.Real) for end in bounds)
            and bounds[0] < bounds[1]):
        raise ValueError('bounds is a pair [low, high] of numbers with low below high, '
                         'not {!r}'.format(bounds))
    reference = block.get('Reference')
    make = reading or Context().fork
    calc_block = document.get('Calc', {}).get('Calculation', {})
    deal_cls = schema.deal_class(block.get('Object'))
    use_revalue = (calc_block.get('Object', 'BaseValuation') == 'BaseValuation'
                   and deal_cls is not None and schema.value_bound(deal_cls, field))
    needs_full = calc_block.get('Greeks', 'No') != 'No'
    state, priced = {}, {}

    def run_fresh(x):
        iterate = json.loads(json.dumps(document))
        deal_at(iterate, deal_path)['Instrument']['.Deal'][field] = x
        _, out = utils.run_whole(make().load_json((json.dumps(iterate), 'solve')).run_job)
        return out

    def value(x):
        x = float(x)
        if x not in priced:
            if use_revalue:
                if 'calc' not in state:
                    iterate = json.loads(json.dumps(document))
                    deal_at(iterate, deal_path)['Instrument']['.Deal'][field] = x
                    ctx = make().load_json((json.dumps(iterate), 'solve'), compress=False)
                    deal = deal_at({'Calc': {'Deals': ctx.current_cfg.deals}}, deal_path)['Instrument']
                    calc = BaseValuation(
                        ctx.current_cfg, device=utils.calculation_device(), prec=torch.float64)
                    params = BaseValuation.parameters(
                        ctx.current_cfg, {'Greeks': 'No', 'Correlation_Bump': 0.0})

                    def setup_and_price():
                        state['shared'] = calc.prepare_revalue(params)
                        return calc, calc.revalue(state['shared'])

                    _, out = utils.run_whole(setup_and_price)
                    # resolve_history may replace the deal with another type; fall back to recompile
                    live = next((d.Instrument for d in calc.netting_sets.deals()
                                 if (d.Instrument is deal or d.Instrument.resolved_from is deal)
                                 and type(d.Instrument) is type(deal)), None)
                    if live is not None:
                        state.update(calc=calc, deal=live, last=x)
                    else:
                        state['calc'] = None
                elif state['calc'] is not None:
                    state['deal'].field[field] = x
                    state['last'] = x
                    _, out = utils.run_whole(
                        lambda: (state['calc'], state['calc'].revalue(state['shared'])))
                else:
                    out = run_fresh(x)
            else:
                out = run_fresh(x)
            frame = out['Results']['mtm']
            priced[x] = (float(frame[frame['Reference'] == reference]['Value'].iloc[0]), out)
        return priced[x][0]

    try:
        if bounds is not None:
            solved = float(
                optimize.brentq(lambda x: value(x) - target, bounds[0], bounds[1], maxiter=max_iterations))
        else:
            seed = block.get(field)
            x0 = float(seed) if isinstance(seed, numbers.Real) and seed else 1.0
            solved = float(optimize.newton(
                lambda x: value(x) - target, x0, x1=x0 * 1.0001 + 1.0, maxiter=max_iterations))
    except RuntimeError:
        # the search stopped moving; scipy states iterations, a desk needs the coordinate it was
        # moving and how far it got
        last = priced[next(reversed(priced))][0]
        raise ValueError(
            'solve for {} never reached {:.6g} in {} pricings - the last was {:.6g} away, so this '
            'target may be out of reach on this deal'.format(
                field, target, len(priced), last - target)) from None

    residual = value(solved) - target
    if abs(residual) > tolerance:
        raise ValueError('solve for {} stopped {:.6g} from the target after {} pricings'.format(
            field, residual, len(priced)))
    out = priced[solved][1]
    if use_revalue and state.get('calc') is not None:
        if needs_full:
            out = run_fresh(solved)
        elif state.get('last') != solved:
            state['deal'].field[field] = solved
            out = state['calc'].revalue(state['shared'])
    return solved, len(priced), residual, out


def run_baseval(context, prec=torch.float64, overrides=None):
    """`BaseValuation.run` with its precision second."""
    return BaseValuation.run(context, overrides, prec=prec)


def run_hedgemontecarlo(context, prec=torch.float32, overrides=None):
    """`HedgeMonteCarlo.run` with its precision second."""
    return HedgeMonteCarlo.run(context, overrides, prec=prec)


def run_cmc(context, prec=torch.float32, overrides=None, job_id=0, num_jobs=1, res_queue=None,
            deterministic_batches=False, device=None):
    """`CreditMonteCarlo.run` as one shard, its precision second."""
    return CreditMonteCarlo.run(
        context, overrides, prec=prec, device=device, job_id=job_id, num_jobs=num_jobs,
        res_queue=res_queue, deterministic_batches=deterministic_batches)


run_simm, run_saccr = SIMM.run, SACCR.run


def quote_delta(name, container, points, values):
    """One `Market Prices` block's patched value rows: the delta merged onto what each row carries.

    `container` is the block's OWN quote table - `schema.quote_rows` names it off the declarations,
    `Points` for a curve strip or an FX smile and `European_Options` for an option ladder - and
    it is the one key a quote patch may name. Everything else on a block is plan, and a family whose
    rows declare no value keys has no such table, so every key a patch names on one refuses.

    The row list is exactly as long as the block's, because dropping or adding a quote re-authors
    the instrument set rather than moving a number. Per row: a named field replaces, an omitted one
    keeps, and `null` clears every value key outside `schema.MARKET_QUOTE_REQUIRED`; a null
    `Quoted_Market_Value` refuses, because a mid is moved. WHICH keys may be cleared is a
    declaration, not a name spelled here.
    """
    for field in values:
        if field != container:
            raise ValueError('{}: {} is structural, not a value'.format(name, field))
    patched = values.get(container, [])
    if len(patched) != len(points):
        raise ValueError(
            '{}: the patch carries {} {} row(s) against the block\'s {} - a changed row count '
            'is a new plan; re-author the block deliberately'.format(
                name, len(patched), container or 'quote', len(points)))
    rows = []
    for point, row in zip(points, patched):
        # key-presence, not content: a null the patch does not name is the row's own current
        # content and keeps, which is what "an omitted field keeps" says about it
        current = {key: point[key] for key in schema.MARKET_QUOTE_VALUES if key in point}
        for field, content in row.items():
            if field not in schema.MARKET_QUOTE_VALUES:
                raise ValueError('{}: {} is structural, not a value'.format(name, field))
            if content is None:
                if field in schema.MARKET_QUOTE_REQUIRED:
                    raise ValueError(
                        '{}: {} cannot be cleared - a mid is moved, never removed; a two-way '
                        'side or a Timestamp is what null clears'.format(name, field))
                current.pop(field, None)
            else:
                current[field] = content
        rows.append(current)
    return rows


def dv_home():
    """The desk's own user-data directory: `DV_HOME`, or `~/.derivus` when it is unset.

    Read on every call rather than captured at import, so a client that moves the setting moves
    both the book `main` opens and the quotes a running service files.
    """
    return os.path.expanduser(os.environ.get('DV_HOME', os.path.join('~', '.derivus')))


#: The workstation's own file in the home saying where a file a job names lives on this box: a
#: folder by the folder the job writes, a file name by the name it writes.
PATHS_FILE = 'paths.json'


#: What a desk file that will not read is refused in: the part it plays for the desk, and why.
DAMAGED = ("the desk's {} will not read ({}), so nothing is taken from it: the operator restores "
           'the file, or removes it to start again without it')


def desk_file(name, absent, role):
    """The JSON the home keeps under `name`, or `absent` where there is no such file. One there
    that does not parse, or does not hold each key of `absent` as what `absent` holds there, is
    refused naming its `role` and never read as none kept (`DAMAGED`)."""
    try:
        with open(os.path.join(dv_home(), name), encoding='utf-8') as handle:
            stated = json.load(handle)
    except FileNotFoundError:
        return absent
    except ValueError as error:
        raise ValueError(DAMAGED.format(role, error))
    for key, value in absent.items():
        if not isinstance(stated, dict) or not isinstance(stated.get(key), type(value)):
            raise ValueError(DAMAGED.format(role, 'it holds no {}'.format(key)))
    return stated


def home_paths():
    """`{path_transform, file_transform}` as `dv_home()/paths.json` states them, both empty where
    the file does not exist."""
    return desk_file(PATHS_FILE, {'path_transform': {}, 'file_transform': {}},
                     'map of where it keeps the files a job names')


class Context:
    def __init__(self, path_transform=None, file_transform=None, parsed=None):
        # a map not handed is the workstation's own, so every bare Context reads a named file
        # where this box keeps it, and the job's path is never rewritten
        home = home_paths() if path_transform is None or file_transform is None else {}
        self.path_map = home['path_transform'] if path_transform is None else path_transform
        self.file_map = home['file_transform'] if file_transform is None else file_transform
        # resolved path -> `(parse, sha256)`, shared by reference when `parsed` is handed in
        self.parsed = {} if parsed is None else parsed
        self.current_cfg = Config()

    @property
    def stressed_config_file(self):
        return self.current_cfg.stressed_config_file

    @stressed_config_file.setter
    def stressed_config_file(self, value):
        self.current_cfg.stressed_config_file = value

    def market_files(self, path_name, data=None, seen=()):
        """`[(resolved_path, bytes), ...]` in load order for a market data file: any
        `MarketDataFiles` list it references is resolved recursively (relative paths against the
        referencing file's folder, mapped through `parse_path`) ahead of the file's own sections,
        last statement winning. Refuses cycles and non-list entries by name."""
        resolved = os.path.normpath(self.parse_path(path_name))
        if resolved in seen:
            cycle = ' -> '.join(list(seen[seen.index(resolved):]) + [resolved])
            raise ValueError('MarketDataFiles cycle: {}'.format(cycle))
        raw = pathlib.Path(resolved).read_bytes() if data is None else data
        # avoid double-parsing legacy single-file markets that name no section list
        if b'"MarketDataFiles"' not in raw:
            return [(resolved, raw)]
        body = json.loads(raw)
        refs = body.get('MarketDataFiles') if isinstance(body, dict) else None
        if refs is None:
            return [(resolved, raw)]
        if not isinstance(refs, list) or not all(isinstance(r, str) and r for r in refs):
            raise ValueError('{}: MarketDataFiles must be a list of file paths'.format(path_name))
        folder, branch = os.path.dirname(resolved), seen + (resolved,)
        ordered = []
        for ref in refs:
            if os.path.isabs(ref) or pathlib.PureWindowsPath(ref).is_absolute():
                member = ref
            else:
                member = os.path.join(folder, ref)
                if not os.path.isfile(self.parse_path(member)) and len(ref) == 64 \
                        and all(c in '0123456789abcdef' for c in ref):
                    # resolve content-addressed sibling in the same blobs/ tree or its shared_blobs
                    found = self._blob_member(resolved, ref)
                    if found is not None:
                        member = found
            ordered.extend(self.market_files(member, seen=branch))
        ordered.append((resolved, raw))
        return ordered

    @staticmethod
    def _blob_member(resolved, digest):
        """Locate a 64-hex `digest` inside the `blobs/<2>/<2>/<64>` tree containing `resolved`,
        falling back to any read-only home listed in its sibling `shared_blobs` file."""
        cur = pathlib.Path(resolved).resolve()
        blobs = cur.parent.parent.parent
        if blobs.name != 'blobs':
            return None
        roots = [blobs]
        shared = blobs.parent / 'shared_blobs'
        if shared.is_file():
            for line in shared.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    roots.append(pathlib.Path(line.strip()) / 'blobs')
        for root in roots:
            candidate = root / digest[:2] / digest[2:4] / digest
            if candidate.is_file():
                return str(candidate)
        return None

    def load_config(self, path_name, data):
        """A new `Config` holding the market data file `path_name` as its bytes `data` state it,
        merging any `MarketDataFiles` it references in order underneath its own sections."""
        new_cfg = Config()
        for member_path, member_bytes in self.market_files(path_name, data):
            new_cfg.parse_json(member_path, member_bytes, defer_deals=True)
        new_cfg.resolve_deals()
        return new_cfg

    @staticmethod
    def split_path(file_path):
        """`(folder, file name)` of a path a job names, the keys `path_map` and `file_map` are
        looked up by: a Windows path is read in its posix form on a posix box."""
        if os.name == 'posix':
            file_path = pathlib.PureWindowsPath(file_path).as_posix()
        return os.path.split(file_path)

    def parse_path(self, file_path):
        """Where this box reads the file `file_path` names: its folder and its name, each mapped."""
        folder, name = self.split_path(file_path)
        return os.path.join(self.path_map.get(folder, folder), self.file_map.get(name, name))

    def digest(self, name):
        """The bytes of the file `name` names at its mapped path and their sha256."""
        data = pathlib.Path(self.parse_path(name)).read_bytes()
        return data, hashlib.sha256(data).hexdigest()

    def cached(self, name, parse):
        """`(parse(path, bytes), digest)` of the file `name` names, read and hashed once per
        resolved path on this box (`parse_path`)."""
        resolved = os.path.normpath(self.parse_path(name))
        entry = self.parsed.get(resolved)
        if entry is None:
            data = pathlib.Path(resolved).read_bytes()
            entry = (parse(resolved, data), hashlib.sha256(data).hexdigest())
            self.parsed[resolved] = entry
        return entry

    @staticmethod
    def named(document):
        """`{MarketDataFile, CalendDataFile}`: the file a job document names under each key, None
        where it names none, and beside them the `Mapping` and `Parameters` its calculation names
        where it names them."""
        calc = document['Calc']
        calculation = calc.get('Calculation', {})
        return dict({'MarketDataFile': calc.get('MergeMarketData', {}).get('MarketDataFile') or None,
                     'CalendDataFile': calc.get('CalendDataFile') or None},
                    **{key: calculation[key] for key in ('Mapping', 'Parameters')
                       if calculation.get(key)})

    def files(self, document):
        """The sha256 of each file `document` names as it stands, by its key in `named`, None
        where it names none, read and not parsed."""
        return {key: name and self.digest(name)[1] for key, name in self.named(document).items()}

    def fork(self):
        """A new Context on this one's maps sharing its parse cache by reference."""
        return Context(self.path_map, self.file_map, parsed=self.parsed)

    def load_json(self, jobfilename, compress=True):
        # read the raw json data (skips deals) - needs to load later
        data = Config().read_json(jobfilename)
        named = self.named(data)

        market_data = data['Calc'].get('MergeMarketData', {})
        files = {}

        if named['MarketDataFile']:
            # the job's own config over the file's parse, which no load writes
            parsed_cfg, files['MarketDataFile'] = self.cached(
                named['MarketDataFile'], self.load_config)
            cfg = parsed_cfg.job()
        else:
            # a job naming no file starts from the declared sections, each empty
            files['MarketDataFile'] = None
            cfg = Config()
        cfg.stressed_config_file = market_data.get('StressedMarketDataFile')
        explicit_md = market_data.get('ExplicitMarketData', {})
        for section, section_data in explicit_md.items():
            cfg.merge_section(section, section_data)
        if 'Market Prices' in explicit_md:
            cfg.resolve_deals()

        # the calendars are the file the job names, none where it names none
        cfg.holidays = {}
        cfg.calendar_file = named['CalendDataFile'] or ''
        if named['CalendDataFile']:
            cfg.holidays, files['CalendDataFile'] = self.cached(
                named['CalendDataFile'], cfg.parse_calendar_file)
        else:
            files['CalendDataFile'] = None

        if 'Deals' in data['Calc']:
            cfg.deals = {'Attributes': {'Reference': data['Calc']['Deals'].get('Reference')}}
            valuation_config = cfg.params.get('Valuation Configuration', {})
            deals = Config.resolve_deferred(data['Calc']['Deals']['Deals'], valuation_config)
            # TODO: the compression only reaches one level of nesting
            if compress:
                for i in deals['Children']:
                    if 'Children' in i:
                        i['Children'] = compress_deal_data(i['Children'])
        else :
            # a job that carries no deal tree (a hedging problem builds its own at execute time)
            # still loads an empty BOOK, which is the shape every walk of it reads
            deals = {'Children': []}

        cfg.deals.update({'Deals': deals})
        cfg.deals.update({'Calculation': data['Calc']['Calculation']})
        # the JSON a calculation's mapping and parameters files hold, by the name the job writes
        cfg.documents = {}
        for key, name in named.items():
            if key in ('Mapping', 'Parameters'):
                cfg.documents[name], files[key] = self.cached(
                    name, lambda path, raw: json.loads(raw))
        cfg.files = files

        self.current_cfg = cfg
        return self

    def save_json(self, json_filename):
        '''
        Writes the loaded job back out as a SELF-CONTAINED job JSON: every section of the loaded
        market data goes into ExplicitMarketData in the order that config keys them and no
        MarketDataFile is named, so the saved document loads on its own. The calendar file, which
        is not market data, is still named.
        :param json_filename: destination path, or None to return the JSON string instead
        :return: None when a filename is given, otherwise the JSON string
        '''
        cfg = self.current_cfg
        cal = cfg.calendar_file

        final_json = {
            "Calc":
                {
                    "Calculation": cfg.deals['Calculation'],
                    "Deals": {
                        "Reference": cfg.deals['Attributes'].get('Reference', ''),
                        "Deals": cfg.deals['Deals']
                        },
                    "MergeMarketData": {
                        "MarketDataFile": "",
                        "ExplicitMarketData": {
                        }
                    },
                    "CalendDataFile": cal
                }
            }

        final_json['Calc']['MergeMarketData']['ExplicitMarketData'].update(
            wire_sections(cfg.params, cfg.params))

        data = json.dumps(final_json, separators=(',', ':'), cls=CustomJsonEncoder)
        if json_filename is not None:
            with open(json_filename, 'wt') as f:
                f.write(data)
        else:
            return data

    def validate(self):
        return self.current_cfg.validate()

    def describe(self):
        return self.current_cfg.describe()

    def bootstrap(self, only=None):
        """Run every configured bootstrapper - quotes in `Market Prices` become the price factors
        and model parameters the pricers read. Delegates to the loaded config, so the harvested
        calibration tensors (`Quote_Sensitivity`) land where `_build_factor_state` reads them.
        `only` narrows the run to the blocks whose numbers moved and what reads them."""
        return self.current_cfg.bootstrap(only)

    def market_patch(self):
        """The VALUES half of the market data: `{name: {field: content}}` over both market sections.

        Everything a job may change without recompiling - spots, the rate column of every curve,
        the vol column of every surface, the calibrated model parameters, and every quote a
        `Market Prices` block carries on a quote row. What sizes a tenor grid, wires a process or
        picks a code path is plan and does not appear, nor does a quote key holding `null`, which is
        a source with no print rather than a number.

        The two sections cannot collide in one dict: every family type string ends in `Prices` and
        no factor type does. A market-price entry is keyed by the block's OWN quote table -
        `{'Points': [row, ...]}` for a curve strip or an FX smile, `{'European_Options': [...]}` for
        an option ladder - which is the shape `patch_market` takes it back in.
        """
        patch = {}
        for name, block in self.current_cfg.params['Price Factors'].items():
            values = schema.partition_factor(utils.check_rate_name(name)[0], block)[1]
            if values:
                patch[name] = values
        for name, block in self.current_cfg.params.get('Market Prices', {}).items():
            values = schema.partition_market_price(block)[1]
            if values:
                patch[name] = {schema.quote_rows(block['instrument'])[0]: values}
        return patch

    def patch_market(self, patch):
        """Apply a values patch in place, and fail loud on anything else.

        A patch is a DELTA: a field it names is replaced, a value field it omits keeps its current
        content, so `{"FxRate.EUR": {"Spot": 1.24}}` is a complete patch. A key naming no
        value-bound field of that factor raises - including a field the block does not carry, since
        a key set that grows or shrinks is a different plan, not a different value.

        A name resolves against `Price Factors` first and `Market Prices` second, and one in neither
        section says so naming both. A market-price name takes exactly one key, the block's own
        quote table (`schema.quote_rows`), carrying a list as long as the block's and only
        `schema.MARKET_QUOTE_VALUES` per row; `null` clears a two-way side or a `Timestamp`, and a
        null mid refuses.

        A price factor's value is checked against its own declaration, so a spot patched to a
        string or null refuses by name rather than becoming what the pricers then read, and a
        curve's or a surface's against the rows its coordinates hold.

        A quote patch does NOT re-bootstrap: the price factors the last bootstrap wrote stand as
        they are, and `values_hash` records the board that is actually standing.
        """
        factors = self.current_cfg.params['Price Factors']
        prices = self.current_cfg.params['Market Prices']
        for name, values in patch.items():
            if name in factors:
                type_name = utils.check_rate_name(name)[0]
                structural, value_fields = schema.partition_factor(type_name, factors[name])
                for field, content in values.items():
                    if field not in value_fields:
                        raise ValueError(
                            '{}: {} is structural, not a value'.format(name, field))
                    declared = schema.FACTOR_FIELDS[type_name][field]
                    message = schema.value_message(declared, content, len(
                        value_fields[field]) if declared.type in schema.SHAPED else None)
                    if content is None and declared.type == 'Float':
                        # a patch replaces a value, and a number patched null leaves none
                        message = '{} must be {}, not null'.format(
                            field, schema.TYPES[declared.type].authored[1])
                    if message:
                        raise ValueError('{}: {}'.format(name, message))
                factors[name] = schema.apply_values(
                    type_name, structural, {**value_fields, **values})
            elif name in prices:
                container, points = schema.quote_rows(prices[name]['instrument'])
                prices[name] = schema.apply_market_values(
                    schema.partition_market_price(prices[name])[0],
                    quote_delta(name, container, points or [], values))
            else:
                raise ValueError(
                    '{} is neither a price factor nor a market price in this market, and a patch '
                    'moves only the values of a block it holds'.format(name))

    def plan_hash(self):
        """The content hash of the PROGRAM: everything a run compiles, market values excluded.

        A plan is `params` and `deals` less what are replay coordinates of their own - every
        `bind='value'` field of a price factor, `schema.MARKET_QUOTE_VALUES` on a `Market Prices`
        row that DECLARES them (`schema.MARKET_QUOTE_CONTAINERS`, derived from the families rather
        than `Points` by name), both of which `values_hash` carries, and the two seeds,
        `Random_Seed` and `Quasi_Seed`, which the replay tuple carries.
        Everything else is in, `Batch_Size` and `Simulation_Batches` included: they change the
        realized numbers, so a replay has to pin them. A vol tick therefore moves `values_hash` and
        leaves this bit-identical; a moved pillar, a flipped `Use` or a re-authored benchmark lands
        here, because that is a different program rather than a different number.

        `params['Correlations']` is the SIMULATION matrix feeding the cholesky - a compile input, and
        a different thing entirely from the `Correlation` price factor a quanto reads. It is hashed
        in the nested form the file carries, JSON having no tuple key, and `sort_keys` makes that
        form as deterministic as a flat one.

        The calendar the config reads is in as the plain data `Config.parse_calendar_file` keeps,
        per location its weekend rule and its holiday dates sorted, so one calendar at two paths is
        one plan and a holiday moved is another.
        """
        cfg = self.current_cfg
        params = dict(cfg.params)
        params['Price Factors'] = {
            name: schema.partition_factor(utils.check_rate_name(name)[0], block)[0]
            for name, block in cfg.params['Price Factors'].items()}
        params['Market Prices'] = {
            name: schema.partition_market_price(block)[0]
            for name, block in cfg.params.get('Market Prices', {}).items()}
        params['Correlations'] = correlation_names(cfg.params['Correlations'])
        calculation = {k: v for k, v in cfg.deals['Calculation'].items()
                       if k not in ('Random_Seed', 'Quasi_Seed')}
        calendars = {location: [calendar['weekends'], sorted(calendar['holidays'])]
                     for location, calendar in cfg.holidays.items()}
        plan = {'params': params, 'deals': dict(cfg.deals, Calculation=calculation),
                'calendars': calendars}
        # the files a calculation names hashed only where named, so every other plan keeps its hash
        return content_hash(dict(plan, documents=cfg.documents) if cfg.documents else plan)

    def values_hash(self):
        """The content hash of `market_patch()` less its clocks - the market VALUES, and nothing
        else.

        With `plan_hash`, `__version__` and the two seeds this is the replay identity: two runs
        agreeing on all five report the same numbers. A MARKET'S IDENTITY IS ITS NUMBERS, so the
        stamps go out (`schema.without_clocks`): when a board was read is data on the row, nothing in pricing
        reads it, and a hash that moved on a stamp alone would call one market two.
        """
        return content_hash(schema.without_clocks(self.market_patch()))

    # The book-of-record verbs. Each hands PLAIN DATA to `derivus_spine`, reached lazily inside
    # `derivus.spine` so nothing under `derivus/` depends on the extra; a missing extra or an unset
    # `DV_SPINE_HOME` refuses by name.

    def book(self, deal, quantity, counterparty, netting_set, execution_reference,
             actor=None, book=None, effective_time=None):
        """Book a fill: the canonical instrument registered, the SIGNED quantity recorded.

        The instrument id is the content hash of the deal's canonical JSON, so booking the same
        strike twice files two events against one instrument. `execution_reference` has no default
        anywhere on this path: it is what makes a retry the same fact and two identical clips two.
        """
        from .spine import book as record

        return record(deal, quantity, counterparty, netting_set, execution_reference,
                      actor_name=actor, book_name=book, effective_time=effective_time)['recorded']

    def amend(self, deal, amended_to, actor=None, book=None, effective_time=None):
        """Record that these terms became those terms - a NEW instrument hash linked to the old one.
        Economics are never edited; an amendment is a second row, never a changed one."""
        from .spine import amend as record

        return record(deal, amended_to, actor_name=actor, book_name=book,
                      effective_time=effective_time)['recorded']

    def apply_lifecycle(self, event_type, body, actor=None, book=None, effective_time=None):
        """File an election, a fixing observation or a determination - and nothing else.

        A knock, an expiry or an accrual is a CONSEQUENCE of terms plus one of those three, so it is
        a projection and this verb refuses it rather than storing a second source of truth. A price
        printed at zero or below is no print and is refused by name.
        """
        from .spine import apply_lifecycle as record

        return record(event_type, body, actor_name=actor, book_name=book,
                      effective_time=effective_time)

    def file_prints(self, source, rows, actor=None, book=None, effective_time=None):
        """File a batch of dated prints (close plus optional `low`/`high` bar bounds) from `source`
        as one `fixing_observed` fact citing a content-addressed blob."""
        from .spine import file_prints as record

        return record(source, rows, actor_name=actor, book_name=book,
                      effective_time=effective_time)

    def transition(self, subject, status, actor=None, book=None, effective_time=None, amount=None,
                   asset=None, kind=None, reference=None, agreement=None, reason=None):
        """Move the operational state a party put a subject in - a settlement paid, a confirmation
        matched, the bank's payments under an agreement held or released with their `reason`.

        `subject` is the derived cashflow key a diary row carries, or the instrument a trade books
        under. Whether the book still announces a row under that key is a FOLD's question: the
        record holds what it was told, and a state filed against a row that has been paid away is a
        fact rather than a refusal. A settlement that moved money also states the signed `amount`,
        the `asset`, its `kind`, the settlement system's `reference` and the `agreement` it was
        paid under where it names one.
        """
        from .spine import transition as record

        return record(subject, status, actor_name=actor, book_name=book,
                      effective_time=effective_time, amount=amount, asset=asset, kind=kind,
                      reference=reference, agreement=agreement, reason=reason)

    def declare_market(self, name, actor=None, effective_time=None):
        """Point a market NAME at the values vector THIS context is carrying.

        Officialness is a property of the name rather than of the data: every values vector lives
        identically in the store, and `official` moves onto one only by declaration from a
        `mark`-scoped actor, which the writer enforces.
        """
        from .spine import declare_market as record, values_of

        return record(name, values_of(self), actor_name=actor, effective_time=effective_time)

    def declare_close(self, market, actor=None, effective_time=None, date=None, unsettled=()):
        """Declare the official close on `market` for the day `date` over the values vector THIS
        context is carrying, with the diary rows it leaves `unsettled`.

        A second close on one market SUPERSEDES the first rather than correcting it, so a day
        restated is two facts and an as-at read taken before the restatement still reads what it
        read.
        """
        from .spine import declare_close as record, values_of

        return record(market, values_of(self), actor_name=actor, effective_time=effective_time,
                      date=date, unsettled=unsettled)

    def approve(self, plan_hash, actor=None, book=None, effective_time=None):
        """Sign a plan hash - the second pair of eyes, recorded as a fact.

        One seat signing one plan twice is one fact, coalescing onto the LSN it already has;
        economics that moved are a new plan hash, so an amended plan asks for a new signature.
        """
        from .spine import approve as record

        return record(plan_hash, actor_name=actor, book_name=book, effective_time=effective_time)

    def reject(self, plan_hash, reason, actor=None, book=None, effective_time=None):
        """Refuse a plan hash, with the grounds on the row.

        A verdict is never withdrawn: a rejection sits beside an earlier approval rather than
        erasing it, and what a deployment does with two verdicts is the deployment's rule.
        """
        from .spine import reject as record

        return record(plan_hash, reason, actor_name=actor, book_name=book,
                      effective_time=effective_time)

    def pin_result(self, job, values, result, claim, actor=None, book=None, effective_time=None,
                   files=None):
        """Promote a replay claim this box did not witness: re-execute it, or find it already
        attested, and only then record it.

        The executor is built from THIS context's own class, so a subclass that prices differently
        pins through the pricing it actually does. A version mismatch refuses by name, and bytes
        that will not reproduce within the declared tolerance policy are refused, not attested.
        `files` is the claim's `Stats['Files']`, whose content the re-execution reads where the
        record holds it.
        """
        from .spine import executor, pin_result as record

        return record(claim, job, values, result, actor_name=actor, book_name=book,
                      effective_time=effective_time, execute=executor(type(self)),
                      files=files)

    def run_job(self, overrides=None, **options):
        """Runs the calculation the job's `Calculation.Object` names through its class's `run`,
        `options` that run's own (`runparallel` a credit Monte Carlo's)."""
        return calculation_class(self.current_cfg.deals['Calculation']['Object']).run(
            self.current_cfg, overrides, **options)

    def Credit_Monte_Carlo(self, overrides=None, runparallel=False, device=None):
        """`CreditMonteCarlo.run` on the loaded job, sharded under `runparallel`."""
        return CreditMonteCarlo.run(self.current_cfg, overrides, runparallel, device=device)

    def Base_Valuation(self, overrides=None):
        return BaseValuation.run(self.current_cfg, overrides)

    def Hedge_Monte_Carlo(self, overrides=None):
        return HedgeMonteCarlo.run(self.current_cfg, overrides)


class StressedContext(Context):

    def __init__(self, path_transform=None, file_transform=None):
        super(StressedContext, self).__init__(path_transform, file_transform)
        self.stressed_cfg = None
        self.current_models = None
        self.current_factors = None

    def restore_config(self):
        if self.current_models is not None:
            self.current_cfg.params['Price Models'].update(self.current_models)
        if self.current_factors is not None:
            self.current_cfg.params['Price Factors'].update(self.current_factors)

    def stress_config(self, rate_group):
        factors_to_override, models_to_override = self.calc_stress_config(rate_group)
        self.current_factors = {k: self.current_cfg.params['Price Factors'][k] for k in factors_to_override.keys()}
        # .get: an implied model may be overridden without carrying an entry of its own
        self.current_models = {k: self.current_cfg.params['Price Models'].get(k) for k in models_to_override.keys()}
        self.current_cfg.params['Price Factors'].update(factors_to_override)
        self.current_cfg.params['Price Models'].update(models_to_override)

    def calc_stress_config(self, rate_group):
        '''
        Loads the stressed market data file and returns what it has to say about the rate group
        :param rate_group: Rate group (InterestRate, FxRate etc.)
        :return: a tuple of the price factors and the price models to override
        '''
        self.stressed_cfg, _ = self.cached(self.stressed_config_file, self.load_config)

        factors_to_override = {}
        models_to_override = {}

        for factor_type in rate_group:
            factors = [utils.Factor(factor_type, utils.check_rate_name(i)[1:])
                       for i in self.current_cfg.params['Price Factors'].keys() if i.startswith(factor_type)]
            factor_models, additional_factors = self.current_cfg.find_models(factors)
            for factor in [utils.check_tuple_name(x) for x in additional_factors.values()]:
                try:
                    factors_to_override[factor] = self.stressed_cfg.params['Price Factors'][factor]
                except KeyError as k:
                    logging.warning(
                        "Skipping Stressed Price Factor {} - not present in stressed file".format(k))
            for factor_model in [utils.check_tuple_name(x) for x in factor_models.keys()]:
                try:
                    models_to_override[factor_model] = self.stressed_cfg.params['Price Models'][factor_model]
                except KeyError as k:
                    logging.warning(
                        "Skipping Stressed Price Model {} - not present in stressed file".format(k))

        return factors_to_override, models_to_override
