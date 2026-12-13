"""Seven documents that used to fail without saying what happened.

Each test authors the smallest document that reaches one site, runs it the way a caller does -
`Config.calibrate_factors`, `Config.bootstrap` or a job through `derivus.Context` - and reads what
comes back. What is asserted is the REFUSAL BY NAME, or the number the document now prices: an
engine that goes quiet at one of these sites again fails here.

Nothing is stubbed. The correlated pair runs the commodity world at 128 paths, which is enough to
tell a correlated draw from an uncorrelated one and cheap enough to gate on.
"""
import io
import json
import logging
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

import derivus
import test_declared_defaults as book
from derivus import utils
from derivus.config import Config, CustomJsonEncoder, ModelParams

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')


def fixture(name):
    with io.open(os.path.join(FIXTURES, name), 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def authored(tmp_path, name, document):
    path = str(tmp_path / name)
    with io.open(path, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(document, indent=1, cls=CustomJsonEncoder))
    return path


def marks(out):
    """The root row of a `CreditMonteCarlo` report - one number per document."""
    return float(out['Results']['mtm'].values.sum())


def calibration_world(tmp_path, constant):
    """An archive whose basis column has no parent price (its calibration refuses by name) beside a
    commodity that is a live ramp, or one that never moves - which skips too."""
    archive = str(tmp_path / 'archive.csv')
    dates = pd.bdate_range('2026-01-01', periods=60)
    frame = pd.DataFrame(
        {'CommodityPrice.PLATINUM_CME': np.full(len(dates), 100.0) if constant
         else np.linspace(100.0, 130.0, len(dates)),
         'ObservedBasis.GOLD_LDN.LBMA': np.linspace(-2.0, 2.0, len(dates))}, index=dates)
    frame.index.name = 'Date'
    frame.to_csv(archive, sep='\t')
    retrieval = {'ID': '', 'Use_Pre_Computed_Statistics': 'Yes',
                 'Data_Retrieval_Parameters': {'Frequency': '1d', 'Calendar': '',
                                               'Business_Days_In_Year': 252}}
    path = authored(tmp_path, 'calibration.json', {
        'MarketData': {
            'System Parameters': {'Base_Currency': 'USD', 'Base_Date': pd.Timestamp('2026-03-25')},
            'Model Configuration': ModelParams(({'CommodityPrice': 'GBMAssetPriceModel',
                                                 'ObservedBasis': 'FixingBridgeModel'}, {})),
            'Price Factors': {}, 'Price Models': {}, 'Correlations': {},
            'Price Factor Interpolation': ModelParams(({}, {})),
            'Bootstrapper Configuration': {}, 'Market Prices': {}},
        'Version': ['JSONVersion', '22.05.30'],
        'CalibrationConfig': {
            'MarketDataArchiveFile': {'name': archive, 'skiprows': 0, 'index_column': 'Date'},
            'Calibrations': {
                'GBMAssetPriceModel': dict(retrieval, Method='GBMAssetPriceCalibration'),
                'FixingBridgeModel': dict(retrieval, Method='FixingBridgeCalibration')}}})
    config = Config()
    config.parse_json(path)
    factors = config.fetch_all_calibration_factors()
    return config, dict(factors['present'], **factors['absent'])


def test_a_calibration_that_refuses_is_reported_in_its_own_words(tmp_path, caplog):
    """Row: the skip said 'Data errors in factor' whatever the class had said.

    Killing mutation: the skip naming the archive column and not the class's words."""
    config, factors = calibration_world(tmp_path, constant=False)
    with caplog.at_level(logging.ERROR):
        config.calibrate_factors(pd.Timestamp('2026-01-01'), pd.Timestamp('2026-03-25'), factors)
    assert 'no parent price column' in caplog.text and 'FixingBridgeCalibration' in caplog.text
    assert config.params['Price Models'] == {'GBMAssetPriceModel.PLATINUM_CME': pytest.approx(
        config.params['Price Models']['GBMAssetPriceModel.PLATINUM_CME'])}


def test_a_calibration_set_where_every_factor_is_skipped_is_refused(tmp_path):
    """Row: `AttributeError: 'NoneType' object has no attribute 'corr'`.

    Killing mutation: the every-factor-skipped refusal dropped."""
    config, factors = calibration_world(tmp_path, constant=True)
    with pytest.raises(ValueError, match='Every one of the 2 factors asked for was skipped'):
        config.calibrate_factors(pd.Timestamp('2026-01-01'), pd.Timestamp('2026-03-25'), factors)


def test_a_family_refusing_at_construction_is_refused_by_name(tmp_path):
    """Row: the refusal was logged and the factor left unwritten for the first pricer to trip on.

    Killing mutation: the family's construction error left unwrapped, naming no entry."""
    document = fixture('hw2f_four_quote_job.json')
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Bootstrapper Configuration'] = {'LogVar2FJModelParameters': {
        'Leverage_Prior_Defaults': 'FxRate=-0.5', 'Leverage_Product_Defaults': 'FxRate=0.4'}}
    market['Market Prices'] = {'LogVar2FJModelPrices.ZAR': {'instrument': {
        'Currency': 'ZAR', 'Asset_Class': 'FX', 'European_Options': []}}}
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'construction.json', document))
    with pytest.raises(ValueError, match='Bootstrapper Configuration LogVar2FJModelParameters'):
        context.current_cfg.bootstrap()


def test_a_block_with_no_quote_table_is_refused_by_name(tmp_path):
    """Row: the completed blank was iterated as a string.

    Killing mutation: the quote-table check dropped."""
    document = fixture('hw2f_four_quote_job.json')
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Bootstrapper Configuration'] = {'InterestRate': {}}
    market['Market Prices'] = {'InterestRatePrices.ZAR-JIBAR-3M': {'instrument': {
        'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Discount_Rate': ''}}}
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'no_quote_table.json', document))
    with pytest.raises(ValueError, match='InterestRatePrices.ZAR-JIBAR-3M carries no Points table'):
        context.current_cfg.bootstrap()


def test_a_quote_carrying_no_timestamp_still_builds_its_surface(tmp_path):
    """Row: `KeyError: 'Timestamp'` on a field declared optional.

    Killing mutation: every quote's `Timestamp` read by name."""
    document = fixture('hw2f_four_quote_job.json')
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Bootstrapper Configuration'] = {'FXVol': {}}
    market['Price Factors']['FxRate.USD'] = {
        'Domestic_Currency': None, 'Interest_Rate': 'ZAR-JIBAR-3M', 'Priority': 1, 'Spot': 17.5}
    market['Market Prices'] = {'FXVolPrices.USD.ZAR': {'instrument': {
        'Currency': 'ZAR', 'Quote_Sensitivity': 'No', 'Grid_Tolerance': 1e-4,
        'Points': [{'Use': 'Yes', 'Quote_Type': 'ATM', 'Expiry': expiry, 'Pillar': 0.0,
                    'Quoted_Market_Value': vol}
                   for expiry, vol in ((0.25, 0.14), (1.0, 0.16), (2.0, 0.17))]}}}
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'no_timestamp.json', document))
    context.current_cfg.bootstrap()
    surface = context.current_cfg.params['Price Factors']['FXVol.USD.ZAR']
    assert surface['Quote_Timestamp'] == '' and len(surface['Surface'].array) > 3


@pytest.mark.parametrize('energies', [['WTI'], ['BRENT', 'WTI']], ids=['only', 'later'])
def test_an_energy_block_naming_an_absent_surface_is_refused_by_name(tmp_path, energies):
    """Row: the energy fit bound each factor only where `Price Factors` carried it and logged a
    construction that failed as a skip, so a block naming an absent surface wrote nothing as the
    only block and, after another block, fitted its quotes off that block's surface.

    Killing mutations: each factor bound only where the price factors carry it (the later block
    writes `CSForwardPriceModelParameters.WTI`, the only block raises `UnboundLocalError`); the
    construction wrapped in `except Exception: continue` (either block skipped, nothing raised)."""
    document = fixture('cs_energy_job.json')
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    brent = market['Market Prices'].pop('CSForwardPriceModelPrices.BRENT')['instrument']
    market['Price Factors']['ForwardPrice.WTI'] = market['Price Factors']['ForwardPrice.BRENT']
    for energy in energies:
        market['Market Prices']['CSForwardPriceModelPrices.' + energy] = {'instrument': dict(
            brent, Energy=energy, Forward_Volatility=energy)}
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'energy.json', document))
    with pytest.raises(KeyError, match='ForwardPriceVol.WTI'):
        context.current_cfg.bootstrap()


def test_a_term_structure_block_whose_surface_will_not_construct_fails_the_bootstrap(tmp_path):
    """Row: a surface that would not construct was logged as a skip, and no vol curve was written
    for the first pricer reading one to trip on.

    Killing mutation: the construction wrapped in `except Exception: continue`."""
    base = pd.Timestamp('2026-01-15')
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'term_structure.json', {'Calc': {
        'Calculation': {'Object': 'BaseValuation', 'Base_Date': base, 'Currency': 'USD'},
        'Deals': {'Reference': 'gbm', 'Deals': {'Children': []}},
        'MergeMarketData': {'MarketDataFile': '', 'ExplicitMarketData': {
            'System Parameters': {'Base_Currency': 'USD', 'Base_Date': base},
            'Price Factors': {'EquityPriceVol.EQ': {
                'Surface_Type': 'Explicit', 'Surface': utils.Curve([], [[1.0, 0.5]])}},
            'Market Prices': {'GBMAssetPriceTSModelPrices.EQ': {
                'instrument': {'Asset_Price_Volatility': 'EQ'}}},
            'Bootstrapper Configuration': {
                'GBMAssetPriceTSModelParameters': {'Prices': 'GBMAssetPriceTSModel'}}}}}}))
    with pytest.raises(IndexError):
        context.current_cfg.bootstrap()


def correlated_job(tmp_path, name, stale=False):
    document = fixture('commodity_aps_world.json')
    document['Calc']['Calculation'].update({'Batch_Size': 128, 'Simulation_Batches': 1})
    correlations = document['Calc']['MergeMarketData']['ExplicitMarketData']['Correlations']
    if stale:
        correlations['GARCHSpotProcess.PLATINUM_LME'] = correlations.pop(
            'GARCHSpotProcess.PLATINUM_CME')
    return authored(tmp_path, name, document)


def test_correlations_authored_in_a_job_reach_the_cholesky(tmp_path, caplog):
    """Row: an explicit section landed under a string key and read as a silent zero, so a
    correlated document needed a market-data file. The stale-key document is the control: it
    declares the same numbers under a process nothing simulates, and prices differently.

    Killing mutation: the explicit section merged without its name-pair keys."""
    context = derivus.Context()
    context.load_json(correlated_job(tmp_path, 'correlated.json'))
    assert ('GARCHSpotProcess.PLATINUM_CME',
            'BasisLinkedSpotProcess.PLATINUM_CME.LBMA') in context.current_cfg.params[
                'Correlations'], 'the section is not keyed by name pair'
    live = marks(context.run_job()[1])

    stale = derivus.Context()
    stale.load_json(correlated_job(tmp_path, 'stale.json', stale=True))
    with caplog.at_level(logging.INFO):
        unread = marks(stale.run_job()[1])
    assert 'GARCHSpotProcess.PLATINUM_LME' in caplog.text, (
        'a correlation filed under a process no factor answers to went unnamed')
    assert live != unread, 'the declared correlations reach no draw'


@pytest.mark.parametrize('method', ['Eigenvalue_Raising', 'Alternating_Projections'])
def test_a_correlation_matrix_with_a_repeated_eigenvalue_heals_symmetrically(tmp_path, method):
    """Three spots authored 0.9, 0.9 and -0.9 heal to 0.5, 0.5 and -0.5, the draws within 0.04.

    Killing mutation: the general eigensolver - 0.39, 0.63 and -0.47, the projections raising."""
    document = fixture('autocall_job.json')
    names, calc = ('A', 'B', 'C'), document['Calc']
    market = calc['MergeMarketData']['ExplicitMarketData']
    for name in names:
        for kind in ('EquityPrice', 'DividendRate', 'EquityPriceVol'):
            market['Price Factors'][kind + '.' + name] = market['Price Factors'][kind + '.EQ']
    market['Model Configuration'] = ModelParams(({'EquityPrice': 'GBMAssetPriceModel'}, {}))
    market['Price Models'] = {'GBMAssetPriceModel.' + name: {'Vol': 0.2, 'Drift': 0.0}
                              for name in names}
    a, b, c = ('LognormalDiffusionProcess.' + name for name in names)
    market['Correlations'] = {a: {b: 0.9, c: 0.9}, b: {c: -0.9}}
    market['System Parameters']['Correlations_Healing_Method'] = method
    calc['Calculation'] = {
        'Object': 'CreditMonteCarlo', 'Base_Date': calc['Calculation']['Base_Date'],
        'Currency': 'USD', 'Time_Grid': '0d 3m', 'Batch_Size': 4096, 'Simulation_Batches': 1,
        'Random_Seed': 1, 'Deflation_Interest_Rate': 'USD', 'Calc_Scenarios': 'All',
        'Dynamic_Scenario_Dates': 'No', 'Generate_Cashflows': 'No'}
    calc['Deals']['Deals']['Children'] = [{'Instrument': {'.Deal': {
        'Object': 'NettingCollateralSet', 'Reference': 'NS', 'Netted': 'True',
        'Collateralized': 'False'}}, 'Children': [{'Instrument': {'.Deal': {
            'Object': 'EquityForwardDeal', 'Reference': name, 'Currency': 'USD',
            'Discount_Rate': 'USD', 'Equity': name, 'Equity_Volatility': name, 'Buy_Sell': 'Buy',
            'Forward_Price': 100.0, 'Maturity_Date': pd.Timestamp('2025-06-27'), 'Units': 1.0}}}
            for name in names]}]
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'healed.json', document))
    paths = context.run_job()[1]['Results']['scenarios']
    drawn = np.corrcoef([np.log(paths['EquityPrice.' + name].values[:, -1] /
                                paths['EquityPrice.' + name].values[:, 0]) for name in names])
    assert np.abs(drawn[np.triu_indices(3, 1)] - [0.5, 0.5, -0.5]).max() < 0.04, drawn


def test_an_implied_model_with_no_price_models_block_is_refused_by_name(tmp_path):
    """Row: `TypeError: 'NoneType' object is not subscriptable` naming neither field nor factor.

    Killing mutation: the missing-block refusal dropped."""
    document = fixture('commodity_aps_world.json')
    document['Calc']['Calculation'].update({'Batch_Size': 128, 'Simulation_Batches': 1})
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors']['HullWhite2FactorModelParameters.USD-SOFR'] = {
        'Quanto_FX_Correlation_1': 0.0, 'Quanto_FX_Correlation_2': 0.0,
        'Quanto_FX_Volatility': utils.Curve([], [[0.0, 0.0]]),
        'Alpha_1': 0.1, 'Sigma_1': utils.Curve([], [[0.0, 0.005]]),
        'Alpha_2': 0.2, 'Sigma_2': utils.Curve([], [[0.0, 0.004]]), 'Correlation': -0.5}
    market['Model Configuration']['.ModelParams']['modeldefaults'][
        'InterestRate'] = 'HullWhite2FactorImpliedInterestRateModel'
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'implied_no_block.json', document))
    with pytest.raises(ValueError, match='Price Models.HullWhite2FactorImpliedInterestRateModel'
                                         '.USD-SOFR is not declared'):
        context.run_job()


def test_an_implied_model_whose_parameters_the_market_lacks_fails_naming_them(tmp_path):
    """A `Price Models` block for the implied model with no parameter block fails the job by name.

    Killing mutation: the KeyError logged and swallowed, the process built on an earlier one's."""
    document = fixture('commodity_aps_world.json')
    document['Calc']['Calculation'].update({'Batch_Size': 128, 'Simulation_Batches': 1})
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Models']['HullWhite2FactorImpliedInterestRateModel.USD-SOFR'] = {
        'Lambda_1': 0.0, 'Lambda_2': 0.0}
    market['Model Configuration']['.ModelParams']['modeldefaults'][
        'InterestRate'] = 'HullWhite2FactorImpliedInterestRateModel'
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'implied_no_parameters.json', document))
    with pytest.raises(KeyError, match='HullWhite2FactorModelParameters.USD-SOFR'):
        context.run_job()


def test_a_hessian_without_a_gradient_is_refused_by_name(tmp_path):
    """Row: the block was a silent no-op - the run reported neither.

    Killing mutation: the Hessian-needs-Gradient refusal dropped."""
    document = fixture('commodity_aps_world.json')
    document['Calc']['Calculation'].update({
        'Batch_Size': 128, 'Simulation_Batches': 1,
        'Credit_Valuation_Adjustment': {
            'Calculate': 'Yes', 'Counterparty': 'CPTY', 'Bank': '', 'Gradient': 'No',
            'Hessian': 'Yes', 'Deflate_Stochastically': 'No', 'Stochastic_Hazard_Rates': 'No'}})
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'hessian.json', document))
    with pytest.raises(ValueError, match="Hessian: 'Yes' needs Gradient: 'Yes'"):
        context.run_job()


@pytest.mark.parametrize('period', [pd.DateOffset(months=6, days=2),
                                    pd.DateOffset(days=2, months=6)])
def test_a_two_unit_period_is_written_in_one_order(tmp_path, period):
    """Row: the units came off a set iteration, so the file's bytes were the process's.

    Killing mutation: the units written smallest first."""
    config = Config()
    config.params['Price Factors'] = {'InterestRate.ZAR-JIBAR-3M': {
        'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Sub_Type': None, 'Reset_Frequency': period}}
    path = str(tmp_path / 'market.json')
    config.write_marketdata_json(path)
    written = json.loads(io.open(path, encoding='utf-8').read())
    spelling = written['MarketData']['Price Factors'][
        'InterestRate.ZAR-JIBAR-3M']['Reset_Frequency']['.DateOffset']
    assert spelling == '6M2D', 'the units are not in the declared order'
    assert dict(config.parse_period(spelling).kwds) == {'months': 6, 'days': 2}


def test_a_grid_or_a_period_not_read_to_its_end_is_refused(tmp_path):
    """Row: `0d 2d 1w(1w)6m`, a space short, ran as `0d 2d 1w(1w)` cut at one week, and `3MX`
    was three months.

    Killing mutation: `StringEnd()` dropped from either parser `utils.get_grid_grammar` returns."""
    document = fixture('commodity_aps_world.json')
    document['Calc']['Calculation']['Time_Grid'] = '0d 2d 1w(1w)6m'
    context = derivus.Context()
    context.load_json(authored(tmp_path, 'grid.json', document))
    with pytest.raises(ValueError, match='is not a time grid, read to character 12'):
        context.run_job()

    document = fixture('commodity_aps_world.json')
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors']['InterestRate.USD-SOFR']['Reset_Frequency'] = {'.DateOffset': '3MX'}
    with pytest.raises(ValueError, match="'3MX' is not a period"):
        derivus.Context().load_json(authored(tmp_path, 'period.json', document))


def test_a_one_item_grid_keeps_its_step(tmp_path):
    """Row: `2w(2w)` was read as `2w`, its step dropped, where a longer grid kept every step. The
    one item `0d(2w)` reports the rows `0d 2w(2w)` reports.

    Killing mutation: `utils.grid_items` unwrapping a one-item grid to its period."""
    def rows(grid):
        document = fixture('commodity_aps_world.json')
        document['Calc']['Calculation'].update({'Time_Grid': grid, 'Batch_Size': 64})
        context = derivus.Context()
        context.load_json(authored(tmp_path, 'grid.json', document))
        return list(context.run_job()[1]['Results']['mtm'].index)

    assert rows('0d(2w)') == rows('0d 2w(2w)')


def test_a_grid_that_does_not_carry_the_base_date_is_refused_by_name(tmp_path):
    """Row: a credit grid opening after the base date ran, the run starting its xVA integrals and
    reading today's curves on its first row, which is not today.

    The rule reads the parsed grid, so `0D` and a `.Grid` opening on `0d` carry the base date as
    `0d` does, and the key each run reads: a credit run's `Time_grid` over its `Time_Grid`, a hedge
    run's `Time_Grid` alone. A refusal names the key the document spells, in `validate` and before
    the run compiles anything; a blank grid is named by its declaration, beside the block's others.

    Killing mutations: the refusal dropped; the rule read off the text, `0d` alone, which refuses
    `0D` and the `.Grid`; the hedge run reading `Time_grid`, which refuses a grid it does not read;
    the rule read on a grid that does not parse, its error the block's only message.
    """
    def refused(name, **grid):
        document = fixture(name)
        document['Calc']['Calculation'].update(grid)
        context = derivus.Context()
        context.load_json(authored(tmp_path, 'grid.json', document))
        return context, context.validate()['calculation']

    weekly = {'.Grid': [{'.DateOffset': '0d'}, {'.DateOffset': '2w', '.Offset': '2w'}]}
    for grid in ('0d 2w(2w)', '0D 2W(2W)', weekly):
        assert refused('commodity_aps_world.json', Time_Grid=grid)[1] == [], grid
    assert refused('policy_test_simulate_only.json', Time_grid='2w(2w)')[1] == []
    assert refused('commodity_aps_world.json', Time_Grid='', Currency='')[1] == [
        'Currency is required', 'Time_Grid is not stated']
    for name, key in (('commodity_aps_world.json', 'Time_Grid'),
                      ('commodity_aps_world.json', 'Time_grid'),
                      ('policy_test_simulate_only.json', 'Time_Grid')):
        context, messages = refused(name, **{key: '2w(2w)'})
        said = ("{} '2w(2w)' does not carry the base date, the row the run starts from, so write "
                '0d first'.format(key))
        assert messages == [said], (name, key, messages)
        with pytest.raises(ValueError, match=re.escape(said)):
            context.run_job()


BASE = pd.Timestamp('2026-01-15')
XCCY_DATES = [pd.Timestamp(x) for x in ('2025-10-15', '2026-01-15', '2026-04-15', '2026-07-15')]

ENERGY_FACTORS = {
    'ReferencePrice.PLATINUM': {'Fixing_Curve': utils.Curve([], [[45900, 45900], [46600, 46600]]),
                                'ForwardPrice': 'PLATINUM', 'Property_Aliases': ''},
    'ForwardPrice.PLATINUM': {'Curve': utils.Curve([], [[45900, 1600.0], [46600, 1700.0]]),
                              'Currency': 'USD', 'Fixings': '', 'Property_Aliases': ''},
    'ForwardPriceSample.USD': {'Offset': 0, 'Holiday_Calendar': '',
                               'Sampling_Convention': 'ForwardPriceSampleDaily'},
    # the energy leg's samples fixed by the base date, each at 1,595
    **book.printed('ReferencePrice.PLATINUM', *((day, 1595.0) for day in pd.bdate_range(
        pd.Timestamp('2025-12-15'), BASE - pd.DateOffset(days=1))))}

XCCY_FACTORS = {
    'FxRate.ZAR': {'Domestic_Currency': 'USD', 'Interest_Rate': 'ZAR-SWAP', 'Spot': 0.0543},
    'InterestRate.ZAR-SWAP': {'Currency': 'ZAR', 'Day_Count': 'ACT_365', 'Sub_Type': None,
                              'Curve': utils.Curve([], [[0.0, 0.078], [1.0, 0.085]])},
    # the rate the October reset fixed at
    **book.printed('InterestRate.ZAR-SWAP', (XCCY_DATES[0], 7.5))}

ENERGY_LEG = {'Instrument': {'.Deal': {
    'Object': 'FloatingEnergyDeal', 'Reference': 'PLAT_FEB26', 'Currency': 'USD',
    'Payoff_Currency': 'USD', 'Sampling_Type': 'USD', 'FX_Sampling_Type': '', 'Commodity': '',
    'Discount_Rate': 'USD-SOFR', 'Reference_Type': 'PLATINUM',
    'Payer_Receiver': 'Receiver', 'Average_FX': 'No', 'Payments': {'Items': [{
        'Payment_Date': pd.Timestamp('2026-03-05'), 'Period_Start': pd.Timestamp('2025-12-15'),
        'Period_End': pd.Timestamp('2026-02-27'), 'Volume': 2500.0, 'Fixed_Basis': -1600.0,
        'Price_Multiplier': 1.0, 'FX_Realized_Average': 0.0}]}}}}


def mtm_cross_currency_swap():
    """A ZAR/USD MtM swap whose ZAR leg resets its nominal off the pair. The October reset is
    already fixed, so the leg joins one known FX rate to the two still to forecast."""
    floats, fixed = [], []
    for start, end in zip(XCCY_DATES[:-1], XCCY_DATES[1:]):
        floats.append({
            'Payment_Date': end, 'Notional': 18e6, 'Accrual_Start_Date': start,
            'Accrual_End_Date': end, 'Accrual_Day_Count': 'ACT_365', 'Fixed_Amount': 0.0,
            'Accrual_Year_Fraction': 0.25, 'Margin': utils.Basis(0.0),
            'Resets': [[start, start, end, 0.25]],
            'FX_Reset_Date': start, 'Known_FX_Rate': 18.40 if start < BASE else 0.0})
        fixed.append({
            'Payment_Date': end, 'Notional': 1e6, 'Rate': utils.Percent(4.0), 'Discounted': 'No',
            'Accrual_Start_Date': start, 'Accrual_End_Date': end, 'Accrual_Day_Count': 'ACT_365',
            'Accrual_Year_Fraction': 0.25, 'Fixed_Amount': 0.0,
            'FX_Reset_Date': None, 'Known_FX_Rate': 0.0})

    def leg(object_type, reference, currency, curve, buy_sell, cashflows, **own):
        return {'Instrument': {'.Deal': dict({
            'Object': object_type, 'Reference': reference, 'Currency': currency,
            'Discount_Rate': curve, 'Buy_Sell': buy_sell, 'Description': '',
            'Settlement_Date': None, 'Settlement_Amount': 0.0, 'Settlement_Style': 'Physical',
            'Settlement_Amount_Is_Clean': 'Yes', 'Is_Defaultable': 'No', 'Repo_Rate': '',
            'Recovery_Rate': '', 'Survival_Probability': '', 'Investment_Horizon': None,
            'Issuer': '', 'Settlement_Rate': '', 'Cashflows': cashflows}, **own)}}

    return {'Instrument': {'.Deal': {
        'Object': 'MtMCrossCurrencySwapDeal', 'Reference': 'XCCY_MTM', 'MtM_Side': 'Pay',
        'Effective_Date': XCCY_DATES[0], 'Maturity_Date': XCCY_DATES[-1],
        'Principal_Exchange': 'Maturity',
        'Pay_Currency': 'ZAR', 'Pay_Discount_Rate': 'ZAR-SWAP', 'Pay_Interest_Rate': 'ZAR-SWAP',
        'Pay_Rate_Type': 'Floating', 'Pay_Interest_Rate_Volatility': '',
        'Pay_Discount_Rate_Volatility': '', 'Receive_Currency': 'USD',
        'Receive_Discount_Rate': 'USD-SOFR', 'Receive_Interest_Rate': 'USD-SOFR',
        'Receive_Rate_Type': 'Fixed', 'Receive_Interest_Rate_Volatility': '',
        'Receive_Discount_Rate_Volatility': ''}},
        'Children': [
            leg('CFFloatingInterestListDeal', 'XCCY_ZAR', 'ZAR', 'ZAR-SWAP', 'Buy',
                {'Compounding_Method': 'None', 'Averaging_Method': 'Average_Rate',
                 'Properties': [], 'Items': floats},
                Forecast_Rate='ZAR-SWAP', Rate_Adjustment_Method='None', Rate_Offset=0,
                Rate_Sticky_Month_End='Yes', Rate_Calendars=None, Accrual_Calendars=None,
                Forecast_Rate_Cap_Volatility='', Forecast_Rate_Swaption_Volatility='',
                Discount_Rate_Cap_Volatility='', Discount_Rate_Swaption_Volatility=''),
            leg('CFFixedInterestListDeal', 'XCCY_USD', 'USD', 'USD-SOFR', 'Sell',
                {'Compounding': 'No', 'Items': fixed}, Calendars=None, Rate_Currency='')]}


def frozen_world(deal, factors, models=None, base_valuation=False):
    """The commodity world - a GARCH spot the netting set keeps simulating - plus `deal`, whose own
    `factors` are frozen: nothing in `Price Models` answers to them unless `models` does."""
    document = fixture('commodity_aps_world.json')
    document['Calc']['Calculation'].update({'Batch_Size': 128, 'Simulation_Batches': 1})
    if base_valuation:
        document['Calc']['Calculation'] = {'Object': 'BaseValuation', 'Base_Date': BASE,
                                           'Currency': 'USD', 'MCMC_Simulations': 1}
    market = document['Calc']['MergeMarketData']['ExplicitMarketData']
    market['Price Factors'].update(factors)
    for factor_type, model, params in models or ():
        market['Model Configuration']['.ModelParams']['modeldefaults'][factor_type] = model
        market['Price Models'].update(params)
    document['Calc']['Deals']['Deals']['Children'][0]['Children'].append(deal)
    return document


def priced(tmp_path, name, document):
    """The report a document prices to, run the way a caller does."""
    context = derivus.Context()
    context.load_json(authored(tmp_path, name, document))
    return context.run_job()[1]


def row_value(out, reference):
    """One deal's own row out of a `BaseValuation` report."""
    table = out['Results']['mtm']
    return float(table.loc[table['Reference'] == reference, 'Value'].iloc[0])


def test_an_energy_leg_forecasting_off_a_frozen_curve_is_refused_by_name(tmp_path):
    """Row: the join refused the shape with `Sizes of tensors must match except in dimension 0`,
    `Deal.calculate` swallowed it, and the job SUCCEEDED at 52,499,613.11 with the leg absent.

    Killing mutation: `join_resets` broadcasting the frozen forecast rather than refusing it."""
    with pytest.raises(utils.UnpriceableSchedule,
                       match='PLAT_FEB26 forecasts its remaining resets off ForwardPrice.PLATINUM'):
        priced(tmp_path, 'frozen_curve.json', frozen_world(ENERGY_LEG, ENERGY_FACTORS))

    simulated = priced(tmp_path, 'simulated_curve.json', frozen_world(
        ENERGY_LEG, ENERGY_FACTORS, models=[('ForwardPrice', 'CSForwardPriceModel', {
            'CSForwardPriceModel.PLATINUM': {'Alpha': 0.35, 'Drift': 0.0, 'Sigma': 0.2}})]))
    assert marks(simulated) != 0.0, 'the declared model does not price'

    base = priced(tmp_path, 'frozen_curve_base.json', frozen_world(
        ENERGY_LEG, ENERGY_FACTORS, base_valuation=True))
    assert row_value(base, 'PLAT_FEB26') == pytest.approx(27675.088004, rel=1e-8), (
        'one column on both sides is untouched - a base valuation prices the frozen curve')


def test_an_fx_resetting_nominal_off_a_frozen_pair_is_refused_by_name(tmp_path):
    """Row: the same shape one join earlier, on the MtM leg's FX resets, where the RuntimeError
    `resolve_structure` re-raises killed the run naming neither the leg nor the pair.

    Killing mutation: `join_resets` broadcasting the frozen forecast rather than refusing it."""
    with pytest.raises(utils.UnpriceableSchedule,
                       match='XCCY_ZAR forecasts its remaining resets off FxRate.USD . FxRate.ZAR'):
        priced(tmp_path, 'frozen_pair.json',
               frozen_world(mtm_cross_currency_swap(), XCCY_FACTORS))

    simulated = priced(tmp_path, 'simulated_pair.json', frozen_world(
        mtm_cross_currency_swap(), XCCY_FACTORS, models=[('FxRate', 'GBMAssetPriceModel', {
            'GBMAssetPriceModel.ZAR': {'Vol': 0.16, 'Drift': 0.0}})]))
    assert marks(simulated) != 0.0, 'the declared model does not price'

    base = priced(tmp_path, 'frozen_pair_base.json', frozen_world(
        mtm_cross_currency_swap(), XCCY_FACTORS, base_valuation=True))
    assert row_value(base, 'XCCY_MTM') == pytest.approx(17317712.5860, rel=1e-8), (
        'one column on both sides is untouched - a base valuation prices the frozen pair')


def test_a_calculation_stating_no_currency_is_refused_by_name(tmp_path):
    """Row: every calculation declared `Currency` with a default, so a job stating none was valued in
    rand or dollars without a word, and `validate` died in the factor walk on `KeyError:
    'Currency'`. The same document stating one is the control: nothing is said against its block,
    and it prices.

    Killing mutations: `BaseValuation`'s `Currency` declared `default='ZAR'` again, which judges
    the block clean and walks it into `KeyError: 'Currency'`; the factor walk run on a refused block,
    the same `KeyError`."""
    document = frozen_world(ENERGY_LEG, ENERGY_FACTORS, base_valuation=True)
    stated = derivus.Context()
    stated.load_json(authored(tmp_path, 'stated.json', document))
    del document['Calc']['Calculation']['Currency']
    unstated = derivus.Context()
    unstated.load_json(authored(tmp_path, 'unstated.json', document))

    verdict = unstated.validate()
    assert (verdict['calculation'], verdict['factors']) == (['Currency is required'], [])
    assert unstated.describe()['factors'] == {
        'resolved': [], 'missing': [], 'calculation': ['Currency is required']}
    with pytest.raises(ValueError, match='BaseValuation: Currency is required'):
        unstated.run_job()

    assert stated.validate()['calculation'] == []
    assert row_value(stated.run_job()[1], 'PLAT_FEB26') == pytest.approx(27675.088004, rel=1e-8)
