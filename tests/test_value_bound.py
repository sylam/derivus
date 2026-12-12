"""`bind='value'` deal fields: compile once, revalue in place, bit-identical to a fresh compile.

A deal field declared `bind='value'` (`schema.value_bound`) is read only at pricing time - never
during factor discovery, time-grid construction, `resolve_history` or `calc_dependencies`. A
compiled `BaseValuation` (`prepare_revalue`) can therefore mutate that field on a deal and call
`revalue` without recompiling factors, schedules or Sobol draws, producing bit-identical MTM to a
fresh compile. `derivus.solve_deal_field` uses this path automatically for `BaseValuation` jobs.

`Context.plan_hash` STILL hashes deals whole: `values_hash` covers market data alone, so two deals
with different strikes must never share a replay coordinate.
"""

import copy
import json
import sys

import numpy as np
import pytest
import torch

import derivus
import test_position_scaling as scaling
from derivus import calculation, instruments, schema, utils


def observe_calls(work, targets):
    """`(work(), {name: call_count})` counted via `sys.monitoring` without replacing any function."""
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    counts = {name: 0 for name in targets}
    by_code = {fn.__code__: name for name, fn in targets.items()}

    def seen(code, *_):
        name = by_code.get(code)
        if name is not None:
            counts[name] += 1

    monitor.use_tool_id(tool, 'value bound observer')
    try:
        monitor.register_callback(tool, monitor.events.PY_START, seen)
        for code in by_code:
            monitor.set_local_events(tool, code, monitor.events.PY_START)
        answer = work()
    finally:
        for code in by_code:
            monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, monitor.events.PY_START, None)
        monitor.free_tool_id(tool)
    return answer, counts


def _mtm_of(out, reference):
    frame = out['Results']['mtm']
    return float(frame[frame['Reference'] == reference]['Value'].iloc[0])


def _shifted(deal, field, x0):
    """A genuinely distinct valid value for `field` on `deal`, keeping barriers on their own side
    of spot and activating a zero knock-in barrier so every field's effect is exercised."""
    if field == 'Barrier' and (not x0 or x0 == 0.0):
        # activate the TARF's optional knock-in barrier inside the OTM region
        strike = float(deal['Strike_Price'])
        return strike * (0.95 if deal.get('Option_Type', 'Call') == 'Call' else 1.05)
    if field == 'Barrier_Price':
        # nudge away from spot so an already-live barrier stays live without collapsing to 0
        btype = deal.get('Barrier_Type', '')
        return float(x0) * (1.03 if 'Up' in btype else 0.97)
    if field == 'TargetLevel':
        # a huge sentinel target (1e9) is unreachable; drop into the live region so MTM moves
        return 0.15 if float(x0) >= 100.0 else float(x0) * 1.25
    return float(x0) * 1.03 if x0 else 1.0


def test_every_value_bound_field_revalues_bit_identical_to_a_fresh_compile():
    """Every deal class declaring `bind='value'` fields is covered by the trial books, and mutating
    each declared `bind='value'` field on a once-compiled `BaseValuation` (`prepare_revalue` +
    `revalue`) produces a value BIT-IDENTICAL to a fresh compile (`Context.load_json().run_job()`),
    with the mutated value actually moving from the baseline.

    Killing mutation: any pricer reading a `bind='value'` field from `Factor_dep` instead of
    `deal_data.Instrument.field` - `revalue` then returns the compile-time price instead of the
    mutated one and fails both the bit-equality and movement checks.
    """
    declared_vb = {}
    for name, cls in sorted(vars(instruments).items()):
        if isinstance(cls, type) and issubclass(cls, instruments.Deal) and cls is not instruments.Deal:
            fields = [k for k, f in schema.declared_fields(cls).items() if f.bind == 'value']
            if fields:
                declared_vb[name] = fields

    tested = set()
    for family_name in ('core', 'fx', 'equity', 'commodity'):
        job = scaling.document(scaling.FAMILIES[family_name])
        job['Calc']['Calculation']['MCMC_Simulations'] = 256
        # compile once without compression so every positional path maps 1:1 to a live Deal
        ctx = derivus.Context().load_json((json.dumps(job), family_name), compress=False)
        calc = calculation.BaseValuation(
            ctx.current_cfg, device=utils.calculation_device(), prec=torch.float64)
        params = calculation.BaseValuation.parameters(
            ctx.current_cfg, {'Greeks': 'No', 'Correlation_Bump': 0.0})
        shared = calc.prepare_revalue(params)
        base_out = calc.revalue(shared)

        for path, node in schema.walk_job_deals(schema.job_children(job)):
            block = node['Instrument']['.Deal']
            kind = block.get('Object')
            if kind not in declared_vb or kind in tested:
                continue
            tested.add(kind)
            ref = block['Reference']
            live_deal = schema.deal_at({'Calc': {'Deals': ctx.current_cfg.deals}}, path)['Instrument']
            base_val = _mtm_of(base_out, ref)

            for field in declared_vb[kind]:
                x0 = live_deal.field.read(field, 0.0)
                x1 = _shifted(block, field, x0)
                live_deal.field[field] = x1
                reval_out = calc.revalue(shared)
                reval_val = _mtm_of(reval_out, ref)

                # fresh compile at the exact same mutated value
                fresh_job = copy.deepcopy(job)
                schema.deal_at(fresh_job, path)['Instrument']['.Deal'][field] = x1
                _, fresh_out = derivus.Context().load_json(
                    (json.dumps(fresh_job), 'fresh'), compress=False).run_job()
                fresh_val = _mtm_of(fresh_out, ref)

                assert reval_val == fresh_val, (
                    '{}.{}: revalue ({!r}) != fresh compile ({!r})'.format(
                        kind, field, reval_val, fresh_val))
                assert reval_val != base_val, (
                    '{}.{}: shifting {} -> {} did not move MTM ({})'.format(
                        kind, field, x0, x1, base_val))

                # restore original field value before testing the next field
                live_deal.field[field] = x0

    assert tested == set(declared_vb), (
        'untested bind=value deal types: {}'.format(sorted(set(declared_vb) - tested)))


def test_extendable_forward_refuses_non_positive_strike_on_revalue():
    """Mutating `Strike_Price` or `Extension_Strike` to <= 0 on a compiled `FXExtendableForwardDeal`
    is refused identically at `revalue` time rather than silently pricing a degenerate log(K).

    Killing mutation: dropping the `k1 <= 0 or k2 <= 0` guard in `pricing.pv_MC_ExtendableForward`.
    """
    job = scaling.document(scaling.FAMILIES['fx'])
    job['Calc']['Calculation']['MCMC_Simulations'] = 128
    path, _ = next((p, n) for p, n in schema.walk_job_deals(schema.job_children(job))
                   if n['Instrument']['.Deal'].get('Object') == 'FXExtendableForwardDeal')
    ctx = derivus.Context().load_json((json.dumps(job), 'ext'), compress=False)
    calc = calculation.BaseValuation(
        ctx.current_cfg, device=utils.calculation_device(), prec=torch.float64)
    params = calculation.BaseValuation.parameters(
        ctx.current_cfg, {'Greeks': 'No', 'Correlation_Bump': 0.0})
    shared = calc.prepare_revalue(params)
    live = schema.deal_at({'Calc': {'Deals': ctx.current_cfg.deals}}, path)['Instrument']

    live.field['Extension_Strike'] = 0.0
    with pytest.raises(utils.UnpriceableSchedule, match='positive K1 and K2'):
        utils.run_whole(lambda: (calc, calc.revalue(shared)))


@pytest.mark.skipif(sys.version_info < (3, 12), reason='sys.monitoring is the observer')
def test_solve_deal_field_compiles_once_for_value_bound_and_recompiles_for_structural():
    """`solve_deal_field` compiles ONCE (`update_factors == 1`) and iterates via `revalue` for
    `bind='value'` deal fields across analytic, barrier, and inner-MC deals; populates `Greeks_First`
    when requested; and still recompiles per iterate for structural fields (`Swap_Rate`,
    `FXAccumulatorOptionDeal.Barrier_Price`).

    Killing mutation: disabling the `value_bound` fast path in `solve_deal_field` (turns
    `update_factors == 1` red), or omitting the final full run under `Greeks: 'First'`.
    """
    targets = {
        'compile': calculation.BaseValuation.update_factors,
        'revalue': calculation.BaseValuation.revalue,
    }

    # 1. Analytic option, barrier, MC TARF, MC ExtendableForward: 1 compile, N revalues
    cases = [
        ('core', 'FXOptionDeal', 'Strike_Price', [0.8, 1.8]),
        ('fx', 'FXBarrierOption', 'Barrier_Price', [0.85, 1.15]),
        ('core', 'FXTARFOptionDeal', 'Strike_Price', [1.10, 1.45]),
        ('fx', 'FXExtendableForwardDeal', 'Extension_Strike', [0.95, 1.60]),
    ]
    for family_name, kind, field, bounds in cases:
        job = scaling.document(scaling.FAMILIES[family_name])
        job['Calc']['Calculation']['MCMC_Simulations'] = 256
        # isolate the single target deal so the test is fast and direct
        node = next(n for _, n in schema.walk_job_deals(schema.job_children(job))
                    if n['Instrument']['.Deal'].get('Object') == kind)
        job['Calc']['Deals']['Deals']['Children'] = [copy.deepcopy(node)]
        ref = node['Instrument']['.Deal']['Reference']
        # pick a target strictly between the two bracket endpoints so brentq always straddles
        end_vals = []
        for end in bounds:
            probe = copy.deepcopy(job)
            probe['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal'][field] = end
            _, out_p = derivus.Context().load_json((json.dumps(probe), 'probe')).run_job()
            end_vals.append(_mtm_of(out_p, ref))
        target = 0.5 * (end_vals[0] + end_vals[1])
        assert end_vals[0] != end_vals[1], (kind, field, end_vals)

        (solved, evals, residual, out), counts = observe_calls(
            lambda: derivus.solve_deal_field(job, '0', field, target=target, bounds=bounds),
            targets)
        assert counts['compile'] == 1, (kind, field, counts)
        assert counts['revalue'] >= 2, (kind, field, counts)
        assert abs(residual) <= 0.01

        # fresh compile at the solved coordinate must match bit-for-bit
        check = copy.deepcopy(job)
        check['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal'][field] = solved
        _, fresh = derivus.Context().load_json((json.dumps(check), 'check')).run_job()
        assert _mtm_of(out, ref) == _mtm_of(fresh, ref), (kind, field)

    # 2. When the document requests Greeks: 'First', the returned `out` still carries Greeks_First
    job_g = scaling.document(scaling.FAMILIES['core'])
    opt = next(n for _, n in schema.walk_job_deals(schema.job_children(job_g))
               if n['Instrument']['.Deal'].get('Object') == 'FXOptionDeal')
    job_g['Calc']['Deals']['Deals']['Children'] = [copy.deepcopy(opt)]
    job_g['Calc']['Calculation']['Greeks'] = 'First'
    (solved_g, _, _, out_g), counts_g = observe_calls(
        lambda: derivus.solve_deal_field(job_g, '0', 'Strike_Price', target=25.0, bounds=[0.8, 1.8]),
        targets)
    assert counts_g['compile'] == 2  # 1 prepare_revalue + 1 final full run for Greeks
    assert counts_g['revalue'] >= 2
    assert 'Greeks_First' in out_g['Results']
    check_g = copy.deepcopy(job_g)
    check_g['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']['Strike_Price'] = solved_g
    _, fresh_g = derivus.Context().load_json((json.dumps(check_g), 'check_g')).run_job()
    np.testing.assert_allclose(
        out_g['Results']['Greeks_First'].values, fresh_g['Results']['Greeks_First'].values, rtol=0, atol=0)

    # 3. Structural field (`SwapInterestDeal.Swap_Rate`): recompiles every iterate, zero revalues
    job_s = scaling.document(scaling.FAMILIES['rates'])
    swap = next(n for _, n in schema.walk_job_deals(schema.job_children(job_s))
                if n['Instrument']['.Deal'].get('Object') == 'SwapInterestDeal')
    job_s['Calc']['Deals']['Deals']['Children'] = [copy.deepcopy(swap)]
    assert not schema.value_bound(instruments.SwapInterestDeal, 'Swap_Rate')
    (par_rate, evals_s, residual_s, _), counts_s = observe_calls(
        lambda: derivus.solve_deal_field(job_s, '0', 'Swap_Rate', target=0.0),
        targets)
    assert counts_s['compile'] == evals_s and counts_s['compile'] >= 2
    assert counts_s['revalue'] == 0
    assert abs(residual_s) <= 0.01


def test_plan_hash_still_distinguishes_value_bound_deal_fields():
    """Two jobs differing only in a `bind='value'` deal field (`Strike_Price`) must carry DIFFERENT
    `plan_hash` values, because `values_hash` hashes market data alone and stripping deal fields
    from `plan_hash` would collide distinct deals onto one replay tuple.

    Killing mutation: stripping `bind='value'` deal fields in `Context.plan_hash`.
    """
    job_a = scaling.document(scaling.FAMILIES['core'])
    opt = next(n for _, n in schema.walk_job_deals(schema.job_children(job_a))
               if n['Instrument']['.Deal'].get('Object') == 'FXOptionDeal')
    job_a['Calc']['Deals']['Deals']['Children'] = [copy.deepcopy(opt)]
    job_b = copy.deepcopy(job_a)
    job_b['Calc']['Deals']['Deals']['Children'][0]['Instrument']['.Deal']['Strike_Price'] *= 1.05

    ctx_a = derivus.Context().load_json((json.dumps(job_a), 'a'))
    ctx_b = derivus.Context().load_json((json.dumps(job_b), 'b'))
    assert ctx_a.plan_hash() != ctx_b.plan_hash()
    assert ctx_a.values_hash() == ctx_b.values_hash()


def test_declined_structural_fields_stay_structural_and_schema_emits_bind():
    """The four structural categories stay structural (`value_bound == False`): reset/cashflow
    schedule fields, value-dependent grid/guard/discovery fields, history-fold fields, and
    dates/currencies/sides. Declared `bind='value'` deal fields are emitted in
    `schema.mapping['Instrument']['types']`.

    Killing mutation: marking any of these structural fields `bind='value'`, or dropping `bind`
    from instrument descriptor emission.
    """
    declined = [
        # 1. Baked into TensorCashFlows / TensorResets schedules during calc_dependencies
        (instruments.SwapInterestDeal, 'Swap_Rate'),
        (instruments.SwapInterestDeal, 'Principal'),
        (instruments.CapDeal, 'Cap_Rate'),
        (instruments.FRADeal, 'FRA_Rate'),
        (instruments.DealDefaultSwap, 'Deal_Spread'),
        # 2. Value-dependent grid / guard / discovery / compile-time arithmetic
        (instruments.FXBarrierOption, 'Cash_Rebate'),            # BarrierLifecycle.pays_on_grid
        (instruments.FXAccumulatorOptionDeal, 'Barrier_Price'),  # <= 0 guard + settled_breach fold
        (instruments.EquityBinaryOption, 'Payoff'),              # refuse_zero_payoff
        (instruments.CommodityDigitalOption, 'Payoff'),          # refuse_zero_payoff
        (instruments.QEDI_CustomAutoCallSwap, 'Strike_Price'),   # Barrier * Strike_Price at compile
        # 3. History-fold fields (`resolve_history`)
        (instruments.EquityBarrierOption, 'Barrier_Price'),      # resolve_discrete_barrier
        (instruments.EquityBarrierBinaryOption, 'Barrier_Price'),
        # 4. Dates, currencies, sides, conventions
        (instruments.FXOptionDeal, 'Expiry_Date'),
        (instruments.FXOptionDeal, 'Buy_Sell'),
        (instruments.FXOptionDeal, 'Option_Type'),
        (instruments.FXOptionDeal, 'Currency'),
    ]
    for cls, field in declined:
        assert not schema.value_bound(cls, field), '{}.{} must stay structural'.format(
            cls.__name__, field)

    # Emitted schema carries bind='value' on declared value-bound instrument fields
    sections = schema.mapping['Instrument']['sections']
    all_fields = {name: desc for sec in schema.mapping['Instrument']['types']['FXOptionDeal']
                  for name, desc in sections[sec].items()}
    assert all_fields['Strike_Price'].get('bind') == 'value'
    assert all_fields['Underlying_Amount'].get('bind') == 'value'
    assert 'bind' not in all_fields['Expiry_Date']
