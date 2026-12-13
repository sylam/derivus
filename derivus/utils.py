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

import calendar
import os
from functools import lru_cache, partial, reduce, wraps
import threading
from collections import namedtuple, OrderedDict
from collections.abc import Mapping
from typing import Tuple, List
from dataclasses import dataclass

import logging
import scipy.optimize
import scipy.stats
import pandas as pd
import numpy as np
from pyparsing import (Literal, Word, nums, OneOrMore, delimitedList, oneOf, Optional, Group,
                       ParseBaseException, StringEnd)

import torch

# For dealing with excel dates and dataframes
excel_offset = pd.Timestamp('1899-12-30 00:00:00')

FACTOR_INDEX_Stoch = 0  # either True for stochastic or False for static
FACTOR_INDEX_Offset = 1  # index to get the factor name
FACTOR_INDEX_SubType = 2  # index to get the factor subtype (if any)
# these are indices to get the tenors relevant to interpolate the risk factor in question
FACTOR_INDEX_Tenor_Index = 3
FACTOR_INDEX_Daycount = 4  # daycount code
FACTOR_INDEX_Moneyness_Index = 3
FACTOR_INDEX_Expiry_Index = 4
FACTOR_INDEX_VolTenor_Index = 5
FACTOR_INDEX_Flat_Index = 5

# cashflow codes 
CASHFLOW_INDEX_Start_Day = 0
CASHFLOW_INDEX_End_Day = 1
CASHFLOW_INDEX_Pay_Day = 2

CASHFLOW_INDEX_Year_Frac = 3
# can also use this index for equity swaplet multipliers
CASHFLOW_INDEX_Start_Mult = 3

CASHFLOW_INDEX_Nominal = 4
# can also use this index for equity swaplet multipliers
CASHFLOW_INDEX_End_Mult = 4

CASHFLOW_INDEX_FixedAmt = 5

# Cashflow code for Float payments
CASHFLOW_INDEX_FloatMargin = 6
# Cashflow code for Fixed payments
CASHFLOW_INDEX_FixedRate = 6
# Cashflow code for caps/floor payments
CASHFLOW_INDEX_Strike = 6
# Cashflow code for equity swaplet multipliers
CASHFLOW_INDEX_Dividend_Mult = 6
# Cashflow code for possible FX resets
CASHFLOW_INDEX_FXResetDate = 7
CASHFLOW_INDEX_FXResetValue = 8

# used by inflation cashflows: each reference's stated level, and 1 where one is stated
CASHFLOW_INDEX_BaseReference = 9
CASHFLOW_INDEX_FinalReference = 10
CASHFLOW_INDEX_BaseStated = 12
CASHFLOW_INDEX_FinalStated = 13
CASHFLOW_OFFSET_Settle = 2

# Number of resets/fixings for this cashflow (0 for fixed cashflows)
CASHFLOW_INDEX_NumResets = 9
# offset in the reset/fixings array for this cashflow
CASHFLOW_INDEX_ResetOffset = 10

# reset codes - note that the first 3 fields correspond with the TIME_GRID
# (so that a reset can be treated as a timepoint)
RESET_INDEX_Time_Grid = 0
RESET_INDEX_Reset_Day = 1
RESET_INDEX_Scenario = 2
RESET_INDEX_Start_Day = 3
RESET_INDEX_End_Day = 4
RESET_INDEX_Weight = 5
RESET_INDEX_Value = 6
# used to store the reset accrual period
RESET_INDEX_Accrual = 7
# used to store any fx averaging (can't be used with accrual periods)
RESET_INDEX_FXValue = 7

# Constants for the time grid
TIME_GRID_PriorScenarioDelta = 0
TIME_GRID_MTM = 1
TIME_GRID_ScenarioPriorIndex = 2

# Collateral Cash Valuation mode
CASH_SETTLEMENT_Received_Only = 0
CASH_SETTLEMENT_Paid_Only = 1
CASH_SETTLEMENT_All = 2

# Named tuples to make life easier
Factor = namedtuple('Factor', 'type name')
RateInfo = namedtuple('RateInfo', 'model_name archive_name calibration')
CalibrationInfo = namedtuple('CalibrationInfo', 'param correlation delta')
# One equation's fit from `stochasticprocess.arx1_t_mle`. `sigma` is the innovation standard
# DEVIATION - scalar under constant variance, the path sigma_t under `garch=True`, where
# `sigma[-1]**2` is the NEXT observation's variance. `resid` is standardised by `sigma`.
ARX1Fit = namedtuple('ARX1Fit', 'phi mu sigma gamma resid garch')
DealDataType = namedtuple('DealDataType', 'Instrument Factor_dep Time_dep Calc_res')
Collateral = namedtuple('Collateral', 'Haircut_Posted Haircut_Received Amount Currency Funding_Rate '
                                      'Collateral_Rate Collateral')
#: How a floating index fixes: its `Reset_Type`, how many business days of `business_day` (weekdays
#: where None) before its window it fixes, the calendar its rate is published on (every day where
#: None) and the leg's frequency, by which an `Advance` reset reaches back before the first period.
FloatIndex = namedtuple('FloatIndex', 'reset_type offset business_day publication frequency')
#: The reset periods each `Reset_Type` moves a reset by.
RESET_SHIFTS = {'Advance': -1, 'Standard': 0, 'Arrears': 1}

# define 1, 2 and 3d risk factors - add more as development proceeds
DimensionLessFactors = ['Correlation', 'Fixings']
OneDimensionalFactors = ['InterestRate', 'InflationRate', 'DividendRate', 'SurvivalProb', 'ForwardPrice', 'ForwardRate']
#: Every (moneyness, expiry) vol surface: ONE implementation, `riskfactors.VolatilityGrid`, with an
#: asset-class TAG per member, so the risk-class partition below is a pure function of the type.
TwoDimensionalFactors = ['FXVol', 'EquityPriceVol', 'CommodityPriceVol']
ThreeDimensionalFactors = ['InterestRateVol', 'InterestYieldVol', 'ForwardPriceVol']

#: The CRIF-style risk class of every declared factor type, as data. A sensitivity is reported under
#: the class of the factor it is differentiated against, so the partition is TOTAL over the Factor
#: store and a pure function of `factor.type`; `CrossClass` is a factor whose class is inherited.
FactorRiskClass = {
    'InterestRate': 'InterestRate', 'InflationRate': 'InterestRate', 'PriceIndex': 'InterestRate',
    'InterestRateVol': 'InterestRate', 'InterestYieldVol': 'InterestRate',
    'HullWhite2FactorModelParameters': 'InterestRate',
    'FxRate': 'FX', 'FXVol': 'FX',
    'EquityPrice': 'Equity', 'EquityPriceVol': 'Equity', 'DividendRate': 'Equity',
    'CommodityPrice': 'Commodity', 'CommodityPriceVol': 'Commodity', 'FuturesPrice': 'Commodity',
    'ForwardPrice': 'Commodity', 'ForwardRate': 'Commodity', 'ForwardPriceVol': 'Commodity',
    'ForwardPriceSample': 'Commodity', 'ReferencePrice': 'Commodity',
    'CSForwardPriceModelParameters': 'Commodity',
    'SurvivalProb': 'Credit',
    'Correlation': 'CrossClass', 'ObservedBasis': 'CrossClass',
    'GBMAssetPriceTSModelParameters': 'CrossClass', 'LogVar2FJModelParameters': 'CrossClass',
    # a print is a level of whichever index it prints, which its type alone does not name
    'Fixings': 'CrossClass'
}

# weekends and weekdays
WeekendMap = {'Friday and Saturday': 'Sun Mon Tue Wed Thu',
              'Saturday and Sunday': 'Mon Tue Wed Thu Fri',
              'Sunday': 'Mon Tue Wed Thu Fri Sat',
              'Saturday': 'Sun Mon Tue Wed Thu Fri',
              'Friday': 'Sat Sun Mon Tue Wed Thu'}


@dataclass
class DeferredDeal:
    payload: dict


@dataclass
class MTABoundarySet:
    """One netting set's transfer decisions, plus what is needed to price their counterfactuals.

    `replay` maps an alternative balance path to the netting-set MTM exactly as reported; `rescan`
    restarts the forward walk's own recursion at margin dates from forced opening balances. Both
    are built inside post_process, so they capture only what does not depend on the balance.
    """
    events: list
    replay: object  # callable: balance path -> netting-set MTM
    balance: object  # the realised path, detached; the prefix a replay keeps
    rescan: object  # callable: (openings, starts, standing) -> a balance path a row, from the first start on

    #: Elements of balance one rescan may hold, which sets the margin calls it restarts: the walk's
    #: launches are a small batch's whole cost, and there it restarts a set's every call at once
    RESTART_ELEMENTS = 1 << 24

    # Each yield is a stack of decisions, a margin call's side a row, met from the side that held
    one_sided = True

    # Who registered it - `BoundarySet.deal`'s slot, carried here too because this is not one of
    # those (it shares only `objective_jumps`) and `boundary_sets` holds both. A netting SET stamps
    # itself here: the decision is the set's, not any one deal's.
    deal = None

    def objective_jumps(self, score):
        """Per margin call and side, the gap and the change in the OBJECTIVE its transfer decision
        produces.

        The counterfactual is the SAME collateral recursion restarted at a call from the balance a
        transfer there leaves, so nothing is re-simulated, re-priced or bumped: only the cheap
        balance scan is replayed. A replay yields this SET's net while `score` consumes a change to
        the PORTFOLIO, so the realised balance's own replay is the baseline - one extra scan per
        set, not per event.

        One rescan restarts as many calls as `RESTART_ELEMENTS` holds of balance, their replays and
        objectives one stack. The receive and post sides of a call share its forced transfer, so
        only the gap and the call it is read against differ: each yield is the gaps and jumps of a
        rescan's calls, the receive rows then the post rows.
        """
        if not self.events:
            return
        sides = [[event for event in self.events if event.side == side] for side in ('receive', 'post')]
        index = [event.call_index for event in sides[0]]
        restarts = max(1, self.RESTART_ELEMENTS // self.balance.numel())
        with torch.no_grad():
            reported = self.replay(self.balance)
            realised = score(torch.zeros_like(reported))
            held = self.balance[index] == torch.stack([event.previous_balance for event in sides[0]])
            gaps = [torch.stack([event.gap.detach() for event in side]) for side in sides]
            required = torch.stack([event.required_balance for event in sides[0]])
            # a forced transfer stands in for the scenario as far past the nearer band as this one
            # is short of it, and tests its later calls from where that one landed
            mirror = required + 2 * torch.where(gaps[0] > gaps[1], -gaps[0], gaps[1])
            forced = []
            for at in range(0, len(index), restarts):
                starts = index[at:at + restarts]
                paths = self.rescan(required[at:at + restarts], starts, mirror[at:at + restarts])
                # a restart keeps the realised balance until its own call
                late = held.new_tensor(starts, dtype=torch.int64).unsqueeze(1)
                own = torch.arange(starts[0], len(self.balance), device=held.device).reshape(-1, 1, 1) >= late
                paths = torch.cat([
                    self.balance[:starts[0], None].expand(-1, len(starts), -1),
                    torch.where(own, paths, self.balance[starts[0]:, None])]).transpose(0, 1)
                forced.append(torch.vmap(score)(self.replay(paths) - reported))
            # a call that transferred is its own forced transfer; the last row is a run's end
            forced = torch.cat([torch.where(held, torch.cat(forced), realised), realised.unsqueeze(0)])
            jumps = [self.held_jumps(side, held, forced) for side in gaps]
        # outside the block: `no_grad` is thread-local, and a generator suspended inside one
        # leaves it set in whoever resumes it - handing the caller a gap that carries no graph
        for at in range(0, len(index), restarts):
            yield (
                torch.stack([event.gap for side in sides for event in side[at:at + restarts]]),
                torch.cat([jump[at:at + restarts] for jump in jumps]))

    @staticmethod
    def held_jumps(gaps, held, forced):
        """One side's jump a call and scenario, carried where the scenario held.

        A held call is a decision of its own only where no earlier call of its run of held balance
        asked for as much, and holding there is transferring at the next call of the run to ask
        for more: its jump is the transfer forced at it less the transfer forced at that call, a
        scenario that transferred carrying none. `forced` is the objective of a transfer forced
        at each call, the realised one where the call transferred, then a row of the realised
        for a run with no such call.
        """
        calls = len(gaps)
        run = (~held).cumsum(dim=0) + held  # a call that transfers ends its run
        # a scenario near the boundary stands in for one on it, every gap of its run moved alike:
        # so the order of a run's gaps decides, read as a running maximum of (run, rank of gap)
        ordered = gaps.T.contiguous()
        key = run * calls + torch.searchsorted(ordered.sort(dim=1).values, ordered).T
        record = torch.ones_like(held)
        record[1:] = key[1:] > key.cummax(dim=0).values[:-1]
        at = torch.arange(calls, device=held.device).unsqueeze(1)
        later = torch.where(record | ~held, at, calls).flip(0).cummin(dim=0).values.flip(0)
        after = torch.cat([later[1:], torch.full_like(later[:1], calls)])
        return (record & held) * (forced[:-1] - forced.gather(0, after))


@dataclass
class BoundarySet:
    """One deal's decisions taken on SIMULATED state, and what a counterfactual needs of them.

    The value jump at such a decision is real - a knocked-out deal IS worth nothing - so the
    estimate is not what is wrong. What ordinary AAD drops is the FLUX: as a factor moves, scenarios
    cross the trigger, and the indicator recording it has zero derivative almost everywhere.

    A decision must register as ONE counterfactual carrying its whole reach, because an objective
    with a kink (a collateralised net sits at the relu by construction) scores the sum of two
    partial counterfactuals differently from the counterfactual of the sum.

    A LATCHING decision reaches every later row: a discretely monitored barrier latches "has
    crossed" at each observation date, a physically settled swaption "was exercised" once, at
    expiry; a decision on a print that latches nothing forks the rows observing it and its payment
    (`observed`). The counterfactual is cheap because flipping a decision does not change the
    SIMULATION, only the state read off it: `untriggered` and `triggered` are the two sides of the
    selection the pricer already evaluates, so nothing is re-simulated, re-priced or re-drawn.

    `objective_jumps(score)` yields, per decision, the gap and the objective's response, the
    gross-to-net chain and `portfolio_delta` carrying a branch's change to the portfolio. `gaps`
    retain their graph - log(spot/barrier) at each barrier observation, the underlying swap value
    at a swaption's expiry - and are signed so gap > 0 means the trigger FIRED, matching a jump of
    J(fired) - J(did not). Everything else is DETACHED: it seeds a counterfactual whose result is a
    coefficient, not a differentiated quantity.

    Branch values are registered on the PRICER's own grid and currency, and `to_mtm` is the deal's
    own map onto the MTM grid - `fx_rep` then INTERPOLATION, never a tail pad, since another deal's
    mtm date inside this deal's life inserts a row in the middle.
    """
    gaps: list  # per decision, tensors, graph retained
    report_index: object  # MTM grid -> report grid, for the additive route only
    to_mtm: object  # pricer-grid profile -> MTM-grid rows, detached
    fired: list  # per decision, detached bool (B,)
    obs_before: object  # (T,) int: decisions strictly before each row, PRICER grid
    untriggered: object  # (T, B) detached, PRICER grid: value while it has not fired
    triggered: object  # (T, B) detached, PRICER grid: value once it has
    # The rows a decision forks that `obs_before` does not reach: None, or per decision a LIST of
    # `(pricer_row, value_if_fired, value_if_not)`, detached, read only where no earlier decision
    # fired. A LAGGED settlement forks every row of its block; one decision is ONE counterfactual.
    own_row: list = None
    # Settled-cash-in-transit a DEAD row still carries: None, or one entry per PRICER row - None or
    # `(first_decision, (m, B) tensor)` whose slice t is the row-present value of decision
    # `first_decision + t`'s fixed-but-unsettled payoff. Detached.
    pending: list = None
    # Per PAYMENT, `(mtm_row, decision, if_fired, if_not, booked)`: what the deal pays at that row
    # in the two states of the decision that GATES it, and the ledger as booked - detached
    # reporting-currency (B,) amounts, `decision` an index into `gaps` (-1 for cash no decision can
    # touch). A trigger's own payment declares `(amount, 0)` at its own decision; a STREAM's fixing
    # declares `(0, amount)` at the last decision that can kill it. Many payments may share a row,
    # and a decision may gate many. The collateral chain reads them through C_ts_te AGAINST THE
    # LEDGER `cash_settle` BUILT, so only settled cash may be declared - a payment the pricer priced
    # but never booked replays a ledger the reported world has not got. The additive route ignores
    # them.
    cash_events: list = None
    # Per WHOLE-VALUE SETTLEMENT, `(mtm_row, booked)`: a row that pays out everything the deal is
    # still worth, and the amount booked there - detached reporting-currency (B,). THE ROW'S MTM IS
    # THE SETTLEMENT, which is what lets a branch declare `booked + branch[row]`; a row that settles
    # one cashflow of a STREAM cannot use this - there `branch[row]` is the change in what remains,
    # not in what was paid, and the two differ by the whole of the deal's future.
    settles: list = None

    # The netting set this registration sits beneath stamps its own gross-to-net chain here; None
    # (the class default, and what an ADDITIVE set leaves alone) means the counterfactual is the
    # reported MTM plus the delta. It rides on the SET because `boundary_sets` accumulates globally.
    net_from_gross = None
    # What the chain returns at a zero delta - this set's own level, the baseline a change is
    # measured from. Cached on first use: it costs one balance scan per registration.
    net_at_zero = None
    # Who registered it, stamped by `stamp` off the structure walk: a pricer knows nothing of the
    # tree, so no constructor field. Read by the second-derivative refusal, which names the deals
    # it refuses over.
    deal = None
    # A yield is one decision, solved over every element of its gap; `MTABoundarySet` stacks its own
    one_sided = False

    @staticmethod
    def claim(shared, mark):
        """Hand a netting set's gross-to-net chain to the registrations made beneath it.

        `post_process` runs only after its children are priced, so everything the set is answerable for
        is the TAIL of `boundary_sets` added since its structure was entered - hence the mark is taken
        there rather than here.

        Only a set that PUBLISHES a chain claims: an uncollateralised netting set passes a deal's value
        through additively, and a swaption's post_process is not a netting set at all, so both leave the
        registration for whatever sits above. An inner collateralised set that already stamped one is
        the closer of the two and keeps it.
        """
        chain = shared.__dict__.pop('gross_to_net', None)
        if chain is not None:
            for bset in shared.boundary_sets[mark:]:
                if isinstance(bset, BoundarySet) and bset.net_from_gross is None:
                    bset.net_from_gross = chain

    @staticmethod
    def stamp(shared, mark, name):
        """Name the registrations made since `mark`, the same tail-since-a-mark idiom as the claim.

        A pricer knows nothing about the tree it is in, so the WALK names it: the deal loop stamps each
        deal as it prices, and the structure stamps whatever its own `post_process` added. Innermost
        wins - already-named sets are left alone.
        """
        for bset in shared.boundary_sets[mark:]:
            if bset.deal is None:
                bset.deal = name

    def portfolio_delta(self, delta, cash=None):
        """This registration's deal-mtm delta as a change to the reported PORTFOLIO.

        The chain returns this SET's net LEVEL while the objective consumes the root sum over every
        netting set, so what the portfolio gains is the chain at this delta LESS the chain at zero -
        true whatever the set's own arithmetic is. An additive set publishes no chain and only has
        to reach the report grid, and reads no ledger, so `cash` (a list of
        `(time_index, branch, booked)` rows for the branch being scored) reaches only the collateral
        chain.
        """
        if self.net_from_gross is None:
            return delta[self.report_index]
        if self.net_at_zero is None:
            self.net_at_zero = self.net_from_gross(torch.zeros_like(delta))
        return self.net_from_gross(delta, cash) - self.net_at_zero

    def booked(self):
        """The latch state as booked, the `select` argument: after each decision, the OR of every
        `fired` flag through it."""
        prefix = [torch.zeros_like(self.fired[0])]
        for flag in self.fired:
            prefix.append(prefix[-1] | flag)
        return prefix

    def branch_deltas(self):
        """Per decision, the deal-mtm delta with that decision forced ON and forced OFF.

        BOTH branches for EVERY scenario, not "what happened" against one alternative: the estimator
        wants E[jump | gap = 0], and near the boundary the scenarios that did not fire are as
        numerous as those that did, so scoring the former as a zero jump HALVES the conditional
        expectation. Re-deriving the value from the two branches the pricer already evaluated
        re-simulates and re-prices nothing.

        The selection happens on the PRICER grid and `to_mtm` is applied to the whole branch profile
        afterwards, not to the two branches separately. The two orders differ on an INTERPOLATED
        row, and selecting first reproduces that row's blend exactly because the map is linear.
        """
        with torch.no_grad():
            reported = self.to_mtm(self.select(self.booked()))
        for k, gap in enumerate(self.gaps):
            with torch.no_grad():
                on, off = [], []
                run_on = run_off = torch.zeros_like(self.fired[0])
                on.append(run_on)
                off.append(run_off)
                for j, flag in enumerate(self.fired):
                    run_on = run_on | (torch.ones_like(flag) if j == k else flag)
                    run_off = run_off | (torch.zeros_like(flag) if j == k else flag)
                    on.append(run_on)
                    off.append(run_off)
                own = (self.own_row[k] if self.own_row else None) or ()
                deltas = []
                for state, side in ((on, 1), (off, 2)):
                    profile = self.select(state)
                    for fork in own:
                        # a row an earlier decision killed keeps the latch's dead value
                        profile[fork[0]] = torch.where(
                            state[self.obs_before[fork[0]]], profile[fork[0]], fork[side])
                    deltas.append(self.to_mtm(profile) - reported)
            yield (gap,) + tuple(deltas)

    def select(self, state):
        """The value profile a latch state reports: triggered where dead, untriggered where
        alive - plus, at a dead row with `pending` entries, the payoffs of the fixings that path
        SURVIVED whose settlements have not landed. `state[i]` is the dead prefix through the
        first `i` decisions, which makes the survived weight for decision j `~state[j + 1]`."""
        profile = torch.where(torch.stack(state)[self.obs_before],
                              self.triggered, self.untriggered)
        if self.pending is not None:
            for r, entry in enumerate(self.pending):
                if entry is None:
                    continue
                j0, c = entry
                survived = torch.stack(
                    [(~state[j + 1]).to(c.dtype) for j in range(j0, j0 + c.shape[0])])
                profile[r] = torch.where(state[self.obs_before[r]],
                                         self.triggered[r] + (c * survived).sum(dim=0),
                                         profile[r])
        return profile

    def objective_jumps(self, score):
        """Per decision, the gap and the change in the OBJECTIVE that decision produces.

        `score` maps a change to the reported portfolio to the per-scenario objective of the
        counterfactual. A latched decision moves one scenario's reported value by a FINITE amount,
        so the objective's response is a difference across that amount.

        Each counterfactual's ledger reach is derived from `cash_events` as it is scored, on ONE law
        whichever family declared them: a payment gated by decision d survives iff no decision up to
        d fired, and pays `if_fired` or `if_not` according to d's own state. So forcing d ON kills
        every payment gated at or after it and makes d's own; forcing it OFF pays them, each on the
        prefix that excludes d. A payment gated BEFORE the decision is identical in both worlds and
        is carried only to keep its row's total whole.

        WHOLE ROWS, because `cash_to_C` relu-splits received from paid: the split of a sum is not
        the sum of the splits, so payments sharing a row are added before the row is declared.

        A declared `settles` row adds the other half of the reach: the deal's whole remaining value
        at that row is what it pays there, so the branch settles `booked + branch[row]`. Without it
        the chain folds the REALISED cash into both branches while the balance scan follows the
        counterfactual, and the two disagree from the settlement onward.

        The yield is OUTSIDE the no_grad block on purpose: `no_grad` is thread-local, and a
        generator suspended inside one leaves it set in whoever resumes it - which would hand the
        caller a gap whose `gap - gap.detach()` carries no graph.
        """
        for k, (gap, on, off) in enumerate(self.branch_deltas()):
            with torch.no_grad():
                rows, changed = {}, []
                for t, branch_on, branch_off, booked in self.ledger(k):
                    if t not in rows:
                        rows[t] = [0.0, 0.0, 0.0]
                    entry = rows[t]
                    entry[0] = entry[0] + (booked if branch_on is None else branch_on)
                    entry[1] = entry[1] + (booked if branch_off is None else branch_off)
                    entry[2] = entry[2] + booked
                    if branch_on is not None and t not in changed:
                        changed.append(t)
                for t, booked in (self.settles or ()):
                    if t not in rows:
                        rows[t] = [0.0, 0.0, 0.0]
                    entry = rows[t]
                    entry[0], entry[1] = entry[0] + booked + on[t], entry[1] + booked + off[t]
                    entry[2] = entry[2] + booked
                    if t not in changed:
                        changed.append(t)
                on_cash = [(t, rows[t][0], rows[t][2]) for t in changed]
                off_cash = [(t, rows[t][1], rows[t][2]) for t in changed]
                jump = (score(self.portfolio_delta(on, on_cash)) -
                        score(self.portfolio_delta(off, off_cash)))
            yield gap, jump

    def ledger(self, k):
        """Per declared payment decision `k` can move, `(mtm_row, forced_on, forced_off, booked)`.

        A branch of None means "whatever was booked" - a payment this decision cannot reach, yielded
        so its row's total stays whole for the relu split, and never on its own account.
        """
        excl, before = torch.zeros_like(self.fired[0]), []
        for j, flag in enumerate(self.fired):
            before.append(excl)
            if j != k:
                excl = excl | flag
        for t, d, if_fired, if_not, booked in (self.cash_events or ()):
            if d < k:
                # gated earlier, or by nothing at all (-1) - the same cash in both worlds
                yield t, None, None, booked
            elif d == k:
                # the decision's own payment: forced ON it is made if nothing earlier killed the
                # deal, forced OFF it is what the other side of that decision pays there
                yield t, if_fired * ~before[d], if_not * ~before[d], booked
            else:
                # forced ON, decision k killed the deal before this payment's gate could pass it
                yield (t, torch.zeros_like(booked),
                       torch.where(self.fired[d], if_fired, if_not) * ~before[d], booked)

    @classmethod
    def observed(cls, gap, jumps, cash, mark, to_mtm, report_index):
        """A scenario's decision on a print several rows observe, which latches nothing and fires
        on the gap's sign: `jumps` holds `(pricer_row, jump)` per row observing the print and `cash`
        is its payment `(mtm_row, booked, jump)`, each jump what firing adds to the row of `mark`,
        the profile as reported on the pricer's grid, or to the payment as booked."""
        fired = (gap >= 0).detach()

        def forced(value, jump):
            held = value - fired * jump
            return held + jump, held

        t, booked, paid = cash
        return cls(gaps=[gap], fired=[fired], obs_before=np.zeros(len(mark), dtype=int),
                   untriggered=mark, triggered=mark,
                   own_row=[[(row,) + forced(mark[row], jump) for row, jump in jumps]],
                   cash_events=[(t, 0) + forced(booked, paid) + (booked,)],
                   to_mtm=to_mtm, report_index=report_index)


@dataclass
class MTABoundaryEvent:
    """One margin call's transfer decision, recorded so its derivative can be recovered.

    A minimum transfer amount makes the collateral balance jump discontinuously, so ordinary AAD
    differentiates the netting set with the decision FROZEN. `gap` is the margin the decision was
    made by and RETAINS its graph - built from the whole netting-set MTM, so its derivative already
    carries every shared-factor and cross-deal effect. The balances are DETACHED: they seed a replay
    whose result is a coefficient, not a differentiated quantity.
    """
    call_index: int
    side: str  # 'receive' | 'post'
    gap: object  # tensor, graph retained
    previous_balance: object  # tensor, detached
    required_balance: object  # tensor, detached


class DayCount:
    """The day-count conventions a schedule is authored in: the code each name maps to, and the
    year fraction each code accrues."""

    # Days in year - could set this to 365.0 or 365.25 if you want that bit extra time
    DAYS_IN_YEAR = 365.25

    NONE = -1
    ACT365 = 0
    ACT360 = 1
    ACT365IDSA = 2
    ACT30_360 = 3
    ACT30_E360 = 4
    ACTACTICMA = 5

    #: The code each convention's name maps to - the menu every day-count field declares.
    CODES = {'ACT_365': ACT365, 'ACT_360': ACT360, 'ACT_365_ISDA': ACT365IDSA,
             '_30_360': ACT30_360, '_30E_360': ACT30_E360, 'ACT_ACT_ICMA': ACTACTICMA}

    @staticmethod
    def code(name):
        try:
            return DayCount.CODES[name]
        except KeyError:
            raise Exception('Daycount {} Not implemented'.format(name))

    @staticmethod
    def accrual(reference_date, time_in_days, code):
        """The year fraction `code` accrues over `time_in_days` days from `reference_date`; for an
        array, one per consecutive period of those lengths, the first starting on `reference_date`
        and each accruing from its own start."""

        if code == DayCount.ACT360:
            return time_in_days / 360.0
        elif code == DayCount.ACT365:
            return time_in_days / 365.0
        elif code in (DayCount.ACT365IDSA, DayCount.ACTACTICMA):
            # TODO
            return time_in_days / 365.0
        elif code in (DayCount.ACT30_360, DayCount.ACT30_E360):
            def fraction(start, end):
                e2 = min(end.day, 30) if code == DayCount.ACT30_E360 or start.day >= 30 else end.day
                return ((e2 - min(start.day, 30)) + 30 * (end.month - start.month) +
                        360 * (end.year - start.year)) / 360.0

            if isinstance(time_in_days, np.ndarray):
                ret, start = [], reference_date
                for days in time_in_days.tolist():
                    end = start + pd.DateOffset(days=days)
                    ret.append(fraction(start, end))
                    start = end
                return ret
            return fraction(reference_date, reference_date + pd.DateOffset(days=time_in_days))
        elif code == DayCount.NONE:
            return time_in_days


# factor codes


# Custom Exceptions
class InstrumentExpired(Exception):
    def __init__(self, message):
        self.message = message


class MissingFactor(KeyError):
    """A price factor the engine looked up that the market holds no block for, `factor` its flat
    name, said `Cannot find <factor>`."""

    def __init__(self, factor):
        super().__init__('Cannot find {}'.format(factor))
        self.factor = factor

    def __str__(self):
        return self.args[0]


class ScheduleLifecycleError(Exception):
    """A schedule was touched out of order: priced before `bind` copied it to the device, or edited
    after. Either says the calculation did not reach it, which is a framework fault rather than a
    property of the deal."""


class UnpriceableSchedule(Exception):
    """An authored schedule the engine has no number for, refused BY NAME where it is read.

    The deal loads and its fields are the fields the schema declares; what is missing is a quantity
    the AUTHOR did not state and no rule recovers, so the answer is the name of the thing and the
    remedy, never a guess. `TensorCashFlows.float`' zero-length rate window is the first: a reset
    whose rate start equals its rate end has no forward rate to read, and no `Row` declares the
    tenor that would define one. A schedule saying too MUCH is refused here too: a consequence
    field beside the observations that already fold to it (`refuse_consequence_field`).

    FATAL by `is_fatal_pricing_error`, which is the whole point: a compile guard's canonical
    response is to log and increment `Deals Skipped`, and a skipped deal marks at nothing while the
    job SUCCEEDS. A refusal that turns into a zero mark is not a refusal, so this re-raises out of
    both guards."""


class SecondOrderRefused(Exception):
    """A second-order block will not be answered on this portfolio, because the answer would be a
    plausible wrong number rather than a failure.

    Three sites raise it: `BaseValuation.execute` refuses `Greeks: 'All'` on a registered
    `BoundarySet`; `CreditMonteCarlo.execute` refuses `Hessian: 'Yes'` on the same thing, and
    `pricing.exposure_kink_term` on a reporting row whose bandwidth ladder DIVERGES.

    Named so a caller can FALL BACK rather than lose the run: the value and the first-order block
    are unaffected, so re-running at `Greeks: 'First'` / `Hessian: 'No'` keeps everything except the
    thing refused. A blanket `except` cannot tell that from any other valuation exception."""


class CalibrationStale(Exception):
    """`Quote_Propagation: 'Linear'` will not carry this tick, for one of the two reasons a ride
    can fail to be a number (`bootstrappers.InterestRate.propagate`): the ridden theta no longer
    reprices the set's own benchmarks inside its `Drift_Tolerance`, or NO ARTIFACT answers to the
    plan at all - a cold process, an evicted slot, a re-authored strip.

    Both refuse rather than falling back: the fallback is a plausible wrong curve and the replay
    tuple cannot tell it from the right one: two runs agreeing on `plan_hash`, `values_hash`, the
    version and the seed would disagree on a mark.

    Named so a caller can REFIT rather than lose the run: no number has been reported and the
    artifact is simply missing or older than the move it was asked to carry, so
    `Config.bootstrap()` publishes a fresh one under the same slot and the same EXECUTE runs."""


def unpriced(shared, instrument, error, counted=None):
    """`instrument` - a structure's, or a deal's - among what the run `shared` could not value
    (`shared.unpriced`), the `error` it could not be valued for stamped on it (`unpriced_because`)
    and counted once under `counted` where that names a count, however many batches meet it."""
    held = getattr(shared, 'unpriced', None)
    if held is not None and instrument not in held:
        held.add(instrument)
        instrument.unpriced_because = error
        if counted:
            shared.calc_stats[counted] = shared.calc_stats.get(counted, 0) + 1


def missing_among(unpriced):
    """The `MissingFactor` the first of `unpriced` by reference could not be valued for, None where
    none was: the cause a refusal of the run is raised from, so its reader reads the factor."""
    return next((instrument.unpriced_because for instrument in sorted(
        unpriced, key=lambda instrument: str(instrument.field.get('Reference')))
        if isinstance(getattr(instrument, 'unpriced_because', None), MissingFactor)), None)


def is_fatal_pricing_error(e):
    """Exceptions a deal-level guard must NOT swallow into a scalar-0 mark: the machine running out
    of memory, a schedule the calculation never bound, and a schedule the engine refused BY NAME.

    The first two say the FRAMEWORK is wrong rather than the deal, and each produces a silently
    missing mark if caught — inside an inner-MC fork a missing tradable mark reads as an expired
    contract and retires the instrument from the hedge set. `UnpriceableSchedule` says the DOCUMENT
    is wrong, and a named refusal swallowed into a zero mark on a job that then succeeds has said
    nothing at all. Everything else keeps the canonical skip.

    Read by all five guards over a deal — `Deal.calculate`, `Deal.build_features`, both compile
    guards in `DealStructure` and its `post_process` one — so one predicate decides everywhere the
    answer would otherwise be a quiet zero."""
    return isinstance(e, (MemoryError, torch.cuda.OutOfMemoryError, ScheduleLifecycleError,
                          UnpriceableSchedule)) or (
                   isinstance(e, RuntimeError) and 'out of memory' in str(e).lower())


def log_exception(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KeyError:
            # we are okay to pass keyerrors back to the calling code
            raise
        except Exception:
            # Log the exception with traceback and context
            logging.exception("An error occurred in function '%s'", func.__name__)
            # Re-raise the exception
            raise

    return wrapper


# Defined types - things like percentages, basis points etc.

class Descriptor:
    """Useful for arbitrary storage values"""

    def __init__(self, value):
        self.data = value
        self.descriptor_type = 'X'

    def __str__(self):
        return self.descriptor_type.join([str(x) for x in self.data])


class Scaled(object):
    """A number authored in one unit and stored in another; `divisor` is the whole difference.

    Percent and Basis stay distinct NAMES because the JSON encoder picks its tag by isinstance, and
    are siblings rather than parent/child so neither is an instance of the other.
    """
    divisor = 1.0
    suffix = ''

    def __init__(self, amount):
        self.amount = amount / self.divisor

    def __str__(self):
        return '%g%s' % (self.amount * self.divisor, self.suffix)

    def __float__(self):
        return self.amount

    def __lt__(self, other):
        return self.amount < other.amount

    def __eq__(self, other):
        return self.amount == other.amount if isinstance(other, type(self)) else NotImplemented

    def __hash__(self):
        return hash(self.amount)

    def __mul__(self, other):
        return self.amount * other

    def __add__(self, other):
        return self.amount + other

    def __repr__(self):
        return str(self)

    __rmul__ = __mul__


class Percent(Scaled):
    divisor, suffix = 100.0, '%'


class Basis(Scaled):
    divisor, suffix = 10000.0, ' bp'


class Curve:
    def __init__(self, meta, data):
        self.meta = meta
        self.array = np.array(sorted(data)) if isinstance(data, list) else data

    def __str__(self):
        def format1darray(data):
            return '(%s)' % ','.join(['%.12g' % y for y in data])

        array_rep = format1darray(self.array) if len(self.array.shape) == 1 else ','.join(
            [format1darray(x) for x in self.array])
        meta_rep = ','.join([str(x) for x in self.meta])
        return '[%s,%s]' % (meta_rep, array_rep) if meta_rep else '[%s]' % array_rep


class Offsets:
    def __init__(self, data):
        self.grid = isinstance(data[0], list)
        self.data = data

    def __str__(self):
        if self.grid:
            periods = [offset_string(value[0]) if len(value) == 1 else
                       '{0}({1})'.format(*map(offset_string, value)) for value in self.data]
            return '{0}'.format(' '.join(periods))
        else:
            periods = [offset_string(value) for value in self.data]
            return '[{0}]'.format(','.join(periods))


class DateList:
    def __init__(self, data):
        self.data = dict(data)
        self.dates = set()

    def __len__(self):
        return len(self.data)

    def __str__(self):
        return '\\'.join(
            ['%s=%.12g' % ('%02d%s%04d' % (x[0].day, calendar.month_abbr[x[0].month], x[0].year), x[1]) for x in
             self.data.items()]) + '\\'

    def sum_range(self, run_date, cuttoff_date, read=lambda val: val):
        """The values dated strictly between the two dates, each read by `read`."""
        return sum([read(val) for date, val in self.data.items()
                    if run_date > date > cuttoff_date], 0.0)

    def prepare_dates(self):
        self.dates = set(self.data.keys())

    def consume(self, cuttoff, date):
        datelist = set([x for x in self.dates if x >= cuttoff]) if cuttoff else self.dates
        if datelist:
            closest_date = min(datelist, key=lambda x: np.abs((x - date).days))
            if closest_date <= date:
                self.dates.remove(closest_date)
            return closest_date, self.data[closest_date]
        else:
            return None, 0.0


class CreditSupportList:
    def __init__(self, data):
        self.data = dict(data)

    def __len__(self):
        return len(self.data)

    def value(self):
        return next(iter(self.data.values()))

    def __str__(self):
        return '\\'.join(['%d=%.12g' % (rating, amount) for rating, amount in self.data.items()]) + '\\'


class DateEqualList:
    def __init__(self, data):
        self.data = {x[0]: x[1:] for x in data}

    def __len__(self):
        return len(self.data)

    def value(self):
        return self.data.values()

    def get(self, field):
        return self.data.get(field)

    def sum_range(self, run_date, cuttoff_date, index):
        return DateList.sum_range(self, run_date, cuttoff_date, lambda val: val[index])

    def __str__(self):
        return '[' + ','.join(['%s=%s' % (
            '%02d%s%04d' % (date.day, calendar.month_abbr[date.month], date.year), '='.join([str(y) for y in value]))
                               for date, value in self.data.items()]) + ']'


#: the wire code per `DateOffset` unit, and its inverse largest first: a period is WRITTEN in this
#: order rather than `kwds`', which is a set's, or one process spells it `6M2D` and the next `2D6M`
offset_lookup = {'M': 'months', 'D': 'days', 'Y': 'years', 'W': 'weeks'}
reverse_offset = {'years': 'Y', 'months': 'M', 'weeks': 'W', 'days': 'D'}


def get_grid_grammar():
    """`(grid, period)` parsers for the date-grid grammar, each failing a string it does not read
    to its end; a grid parses to its items, `[period]` or `[period, step]`."""

    def push_int(strg, loc, toks):
        return int(toks[0])

    def push_single_period(strg, loc, toks):
        return offset_lookup[toks[1]], toks[0]

    def push_period(strg, loc, toks):
        ofs = dict(toks.asList())
        return pd.DateOffset(**ofs)

    lpar = Literal("(").suppress()
    rpar = Literal(")").suppress()
    decimal = Literal(".")

    integer = (Word("+-" + nums, nums) + ~decimal).setName('int').setParseAction(push_int)
    single_period = (integer + oneOf(['D', 'M', 'Y', 'W'], caseless=True)).setName('single_period').setParseAction(
        push_single_period)
    period = OneOrMore(single_period).setName('period').setParseAction(push_period)
    grid = delimitedList(Group(period + Optional(lpar + period + rpar)), delim=' ').leaveWhitespace()

    return grid + StringEnd(), period + StringEnd()


#: the two parsers, built once - a pyparsing grammar carries nothing across a parse
_grid_parser, _period_parser = get_grid_grammar()


def parse_period(period):
    """`'3M'` -> a `DateOffset`, and the ONE spelling of that parse: the encoder writes a
    `.DateOffset` as this string, so every reader of one comes here."""
    try:
        return _period_parser.parseString(period)[0]
    except ParseBaseException:
        raise ValueError('{!r} is not a period - a count and one of D, W, M or Y, largest unit '
                         'first (3M, 1Y6M)'.format(period))


def grid_items(grid):
    """A text grid's items in order, each `[period]` or `[period, step]`."""
    try:
        return _grid_parser.parseString(grid).asList()
    except ParseBaseException as error:
        raise ValueError('{!r} is not a time grid, read to character {} - items `period` or '
                         '`period(step)`, one space apart (0d 1w(1w) 6m)'.format(grid, error.loc))


def offset_string(offset):
    """A `DateOffset` as the `.DateOffset` string every decoder reads, units largest first.

    The order is `reverse_offset`'s rather than `DateOffset.kwds`', which is a set's: a two-unit
    period would otherwise be written `6M2D` by one process and `2D6M` by the next, and a written
    file's bytes are what a hash is taken over.
    """
    return ''.join('{}{}'.format(offset.kwds[unit], code)
                   for unit, code in reverse_offset.items() if unit in offset.kwds)


class ScenarioBlock(object):
    """One physical scenario tensor and where it sits in the LOGICAL grid.

    `first_row` is the block's first logical scenario row. `batch_index` maps each logical batch
    column to the column of THIS block that supplies it — `None` when the block is already at the
    logical width. An inner-MC fork's realized past holds one outer column per `Inner_Sub_Batch`
    flat columns, so its map is the flattening the fork performed: passing it as data is what stops
    the two ends having to agree by arithmetic.
    """

    def __init__(self, tensor, first_row=0, batch_index=None):
        self.tensor = tensor
        self.first_row = first_row
        self.batch_index = batch_index
        self.n_rows = tensor.shape[0]

    def project(self, val):
        """A read at this block's width, taken up to the logical grid's.

        Applied to the RESULT of a read, never to the stored tensor: projecting the tensor would
        materialize the block at the logical width and hand back the memory the block split exists
        to save. A batch-axis gather, so it commutes with the time blend and with `combine`."""
        return val if self.batch_index is None else val.index_select(-1, self.batch_index)

    def __mul__(self, other):
        return ScenarioBlock(self.tensor * other, self.first_row, self.batch_index)


class ScenarioSource(object):
    """A factor's scenario grid as the pricer sees it: a SEQUENCE of `ScenarioBlock`s under one
    logical shape, each at its own batch width.

    Ordinary generation publishes a bare tensor and never builds one of these. An inner-MC fork
    publishes TWO blocks: the outer-realized past at `Batch_Size`, then the forked rows at
    `Batch_Size x Inner_Sub_Batch`. Every past row is identical across the inner draws, so joining
    them into one tensor writes the realized past out `Inner_Sub_Batch` times — 98% of the stuffed
    buffer at the production operating point.

    Write-once and read-only: built after every process's `generate` has published, and carrying
    only the operations `make_curve_tensor` performs on a raw buffer value, so anything else fails
    loud rather than silently materializing.
    """

    def __init__(self, *blocks):
        self.blocks = blocks
        self.cuts = np.cumsum([b.n_rows for b in blocks[:-1]], dtype=np.int64)
        self.shape = (sum(b.n_rows for b in blocks),) + tuple(blocks[-1].tensor.shape[1:])

    def new(self, *args, **kwargs):
        return self.blocks[-1].tensor.new(*args, **kwargs)

    def __mul__(self, other):
        # the LinearRT/HermiteRT tenor rescale — elementwise over the tenor axis, so per block
        return ScenarioSource(*[b * other for b in self.blocks])


class UnroutedInterpolation(object):
    """What a curve over ONE physical scenario grid does the same way however its tenor axis is
    built: there is no block to route to, a read is blended in time and scaled once, and the 0D
    spot path gathers whole rows. `Interpolation` and `SegmentedInterpolation` specialise the rest.
    """

    def route(self, index, has_alpha):
        """One physical grid answers every row — there is nothing to route."""
        return None

    def eval(self, tenor_data, index, index_next, alpha, i1, i2, w2, tnr, time_factor, route=None):
        raw = self.read_at(tenor_data, index, i1, i2, w2)
        if alpha is not None:
            # the t+1 read is taken BEFORE either weighting, so no full-width term is held across it
            raw = self.blend(raw, self.read_at(tenor_data, index_next, i1, i2, w2), alpha)
        return self.combine(raw, tenor_data, i2, tnr, time_factor)

    def gather_rows(self, index, index_next, alpha, route=None):
        """Whole rows at `index` — the 0D spot path."""
        if alpha is None:
            return self.tensor[index]
        return torch.lerp(self.tensor[index], self.tensor[index_next], alpha)


class Interpolation(UnroutedInterpolation):
    """Tenor and time interpolation over ONE physical scenario tensor.

    A leaf, and with `SegmentedInterpolation` all that base valuation / credit Monte Carlo / the
    outer hedge loop build; only a fork builds a `RoutedInterpolation`. What a kind derives from the values - the tenor an RT kind folds in, Hermite's
    coefficient pair - a curve carrying a graph holds, so a derivative sums its reads into them
    before the derivation; a graph-free curve derives them at the read from the values it gathers.
    Dividend curves are plain here; what makes them different lives in `CurveTenor`.

    It knows nothing about inner MC, block boundaries, logical rows or batch fan-out: the rows
    reaching it are already in its own frame, and it flattens them against its OWN tenor stride,
    which is what lets a tenor segment be the same kind of object.
    """

    def __init__(self, tensor, interp_params, scale=None, knots=None):
        self.tensor = tensor
        self.shape = tuple(tensor.shape)
        self.indexed_tensor = tensor.reshape(-1, tensor.shape[-1])
        self.interp_params = [p.reshape(-1, p.shape[-1]) for p in interp_params]
        # a graph-free curve's tenor to fold in and Hermite time terms, both read per tenor
        self.scale, self.knots = scale, knots

    @classmethod
    def build(cls, tensor, kind, tenor):
        """What an interpolation of `kind` stores: the values, and on a curve carrying a graph what
        it derives from them - rate*time folded in, Hermite's coefficient pair - else the tenors and
        `hermite_knots` the read derives them from."""
        if kind not in ('LinearRT', 'Hermite', 'HermiteRT'):
            return cls(tensor, [])
        t = tensor.new(tenor[:tensor.shape[1]]).reshape(1, -1, 1)
        rt, hermite = kind.endswith('RT'), kind.startswith('Hermite')
        if tensor.requires_grad:
            values = tensor * t if rt else tensor
            return cls(values, hermite_interpolation_tensor(t, values) if hermite else [])
        return cls(tensor, [], t.reshape(-1) if rt else None, hermite_knots(t) if hermite else None)

    @staticmethod
    def calc_hermite_curve(t_a, g, c, curve_t0, curve_t1):
        """`(1-t) y0 + t (y1 + (1-t)(g + t c))`, exact at both knots."""
        return torch.lerp(curve_t0, torch.addcmul(curve_t1, 1.0 - t_a, torch.addcmul(g, t_a, c)), t_a)

    @staticmethod
    def take(tensor, index):
        """`tensor[index,]`, the rows a read gathers: `index_select` on the host, where it copies
        rows the advanced index walks element by element - 2.3x at a production batch - and the
        advanced index on the card, which runs it faster."""
        if tensor.device.type != 'cpu':
            return tensor[index,]
        return tensor.index_select(0, index.reshape(-1)).reshape(index.shape + tensor.shape[1:])

    def read_at(self, tenor_data, rows, i1, i2, w2):
        """The RAW value at one time point — before the rate*time scaling, which `combine` applies
        after any time blend.

        Scenario rows are flattened into this tensor's (row, tenor) frame HERE, against its OWN
        stride, which is why `CurveTensor` hands out rows rather than a flat offset. `rows is None`
        means every row is row 0 — a static curve, or a stochastic one gathered only at the base
        date — and skips the add entirely."""
        base = None if rows is None else rows.reshape(-1, 1) * self.shape[1]
        if tenor_data[0].startswith('Hermite'):
            return self.calc_hermite_curve(w2, *self.hermite_at(base, i1, i2))
        # default to linear, blended into the first gather - a fresh tensor, the weight graphless
        return self.at(base, i1).lerp_(self.at(base, i2), w2)

    def at(self, base, tenor):
        """The values at `tenor` of the flattened rows `base`, a fresh gather, the tenor folded in
        where a graph-free RT curve folds it at the read."""
        value = self.take(self.indexed_tensor, tenor if base is None else base + tenor)
        return value if self.scale is None else value.mul_(self.scale[tenor].unsqueeze(-1))

    def hermite_at(self, base, i1, i2):
        """`(g, c, y0, y1)` at tenor `i1`: the pair gathered where it is held, else derived from the
        values at `i1 - 1` to `i1 + 2` by `hermite_interpolation_tensor`'s own operations in its own
        order, the end expressions selected at the ends, so to the bit. `i2` is `i1 + 1` clamped."""
        if self.interp_params:
            i0 = i1 if base is None else base + i1
            g, c = (self.take(p, i0) for p in self.interp_params)
            return g, c, self.at(base, i1), self.at(base, i2)
        n = self.shape[1]
        td_m, td_0, td_p, span_j, span_j1, lever_1, span_1, scale_n, lever_n = \
            self.knots[i1].unsqueeze(-1).unbind(-2)
        y0, y1 = self.at(base, i1), self.at(base, i2)
        rd_0 = y1 - y0
        # each outer difference carried into the one ratio of r_i that reads it, in place
        a = (y0 - self.at(base, (i1 - 1).clamp(min=0))).mul_(td_0).div_(td_m)
        b = self.at(base, (i1 + 2).clamp(max=n - 1)).sub_(y1).mul_(td_0).div_(td_p)
        ri_j = torch.where((i1 == 0).unsqueeze(-1),
                           (rd_0 * lever_1).div_(td_0).sub_(b).div_(span_1),
                           (rd_0 * td_m).div_(td_0).add_(a).div_(span_j))
        ri_j1 = torch.where((i1 == n - 2).unsqueeze(-1),
                            a.sub_((rd_0 * lever_n).div_(td_0)).mul_(scale_n),
                            (rd_0 * td_p).div_(td_0).add_(b).div_(span_j1))
        last = (i1 == n - 1).unsqueeze(-1)
        g = (ri_j * td_0).sub_(rd_0).masked_fill_(last, 0.0)
        c = (rd_0 * 2.0).sub_(ri_j.add_(ri_j1).mul_(td_0)).masked_fill_(last, 0.0)
        return g, c, y0, y1

    def blend(self, raw, nxt, alpha):
        """Linear time interpolation between two raw reads, into the first."""
        return raw.lerp_(nxt, alpha)

    def project(self, block, raw):
        """A raw read taken up to the logical batch width by the block that produced it."""
        return block.project(raw)

    def combine(self, raw, tenor_data, i2, tnr, time_factor):
        """Raw read -> curve value: the rate*time scaling this kind asks for. Elementwise in `raw`,
        so it commutes with the time blend and with a block projection — which is why it runs ONCE,
        after both, rather than inside either. A read nothing scales comes back as it was read."""
        kind, tnr_min, tnr_max = tenor_data
        if not (time_factor or kind.endswith('RT')):
            return raw
        tenors = tnr.unsqueeze(-1)
        mult = tenors if time_factor else 1.0
        if kind.endswith('RT'):
            mult = mult / tenors.clamp(tnr_min, tnr_max)
        return raw.mul_(mult)


class SegmentedInterpolation(UnroutedInterpolation):
    """A curve whose tenor axis is split at a near index, each side interpolated its own way
    (`Near_Interpolation`). A SIBLING of `Interpolation`, not a subclass: it composes leaves over
    TENOR as `RoutedInterpolation` composes strategies over SCENARIO ROWS, and the two compositions
    are orthogonal.

    Segments are middle-dim slices with their own tenor divisors, so each owns its own flat stride —
    the reason `CurveTensor` hands out scenario ROWS and lets the strategy flatten them.
    """

    def __init__(self, tensor, spec, tenor):
        self.tensor = tensor
        self.shape = tuple(tensor.shape)
        self.indexed_tensor = tensor.reshape(-1, tensor.shape[-1])
        self.spec = spec
        # this only works for 2 segments - checked when the factor is built
        self.cutoff = spec[0][1]
        self.segments = [Interpolation.build(tensor[:, s:e + 1, :], kind, tenor[s:e + 1])
                         for s, e, kind in spec]

    def seg_tenors(self, seg_i, i1, i2):
        """`i1, i2` in segment `seg_i`'s own tenor frame."""
        s, e, _kind = self.spec[seg_i]
        if seg_i == 0:
            return i1.clamp(max=e), i2.clamp(max=e)
        return (i1 - s).clamp(min=0), (i2 - s).clamp(min=0)

    def read_at(self, tenor_data, rows, i1, i2, w2):
        """One raw read PER SEGMENT — evaluated on the full tenor set and selected in `combine`.
        More work than needed, but it keeps every segment a plain leaf."""
        return [seg.read_at((seg_spec[2], tnr_min, tnr_max), rows,
                            *self.seg_tenors(k, i1, i2), w2)
                for k, (seg, (seg_spec, tnr_min, tnr_max))
                in enumerate(zip(self.segments, zip(*tenor_data)))]

    def blend(self, raw, nxt, alpha):
        return [seg.blend(a, b, alpha) for seg, a, b in zip(self.segments, raw, nxt)]

    def project(self, block, raw):
        return [seg.project(block, v) for seg, v in zip(self.segments, raw)]

    def combine(self, raw, tenor_data, i2, tnr, time_factor):
        """Each segment's own scaling, then the tenor select between them. `tenor_data` is the
        `(spec, (min, split), (split, max))` triple, so `zip(*tenor_data)` is one segment's
        `((start, end, kind), tnr_min, tnr_max)`."""
        vals = [seg.combine(v, (seg_spec[2], tnr_min, tnr_max),
                            self.seg_tenors(k, i2, i2)[1], tnr, time_factor)
                for k, (seg, v, (seg_spec, tnr_min, tnr_max))
                in enumerate(zip(self.segments, raw, zip(*tenor_data)))]
        return torch.where((i2 <= self.cutoff).unsqueeze(-1), vals[0], vals[1])


class RoutedInterpolation(object):
    """One logical scenario grid over several physical blocks — an inner-MC fork's realized past and
    its forked rows — each carrying its OWN interpolation, built recursively from the same curve
    tenor. A segmented curve inside a fork is a `RoutedInterpolation` of `SegmentedInterpolation`s
    and needs no special case here.

    It owns exactly the composite concerns: which block holds a row, rebasing a logical row into
    that block's frame, projecting a narrow block's read up to the logical batch width, and
    reassembling the groups in the caller's row order. The interpolations stay unaware of it.
    """

    @staticmethod
    def select_rows(operand, pos):
        """Row subset of a per-time-row operand (indices, interp weights, tenors, alpha) for a routed
        group. A leading dim of 1 is broadcasting against the time axis and must be left alone."""
        return operand if pos is None or not torch.is_tensor(operand) or operand.shape[0] == 1 \
            else operand[pos]

    def __init__(self, source, curve_tenor):
        self.blocks = source.blocks
        self.shape, self.cuts = source.shape, source.cuts
        self.strategies = tuple(build_interpolation(b.tensor, curve_tenor) for b in source.blocks)
        # the last block is the one already at the logical batch width, so it answers the
        # tensor-shaped questions a leaf answers for itself
        self.tensor = source.blocks[-1].tensor
        self.indexed_tensor = self.strategies[-1].indexed_tensor

    def route(self, index, has_alpha):
        """Group a gather's rows by the block that owns each of its two reads: `(row positions,
        block for the t read, block for the t+1 read)`, positions `None` when ONE group covers every
        row. A time-interpolated read reaches `index + 1`, so a row just below a cut reads ACROSS it
        and names two blocks — classify on where a read ENDS, not where it starts. Decided from the
        numpy indices a `CurveTensor` already holds, so it costs no device sync."""
        hi = np.minimum(index + 1, self.shape[0] - 1) if has_alpha else index
        at_t = np.searchsorted(self.cuts, index, side='right')
        at_t1 = np.searchsorted(self.cuts, hi, side='right')
        # an empty gather (a step with no resets in range) names no rows: one group, empty
        pairs = np.unique(np.stack([at_t, at_t1]), axis=1) if index.size else np.zeros((2, 1), int)
        if pairs.shape[1] == 1:
            return ((None, int(pairs[0, 0]), int(pairs[1, 0])),)
        return tuple((torch.tensor(np.flatnonzero((at_t == t0) & (at_t1 == t1)),
                                   dtype=torch.int64, device=self.tensor.device), int(t0), int(t1))
                     for t0, t1 in pairs.T)

    def routed(self, route, n_rows, read):
        """Run `read` per routed group and put the groups back in the caller's row order. A group
        covering every row answers directly."""
        out = None
        for pos, at_t, at_t1 in route:
            val = read(pos, at_t, at_t1)
            if pos is None:
                return val
            out = val.new_empty((n_rows,) + tuple(val.shape[1:])) if out is None else out
            out.index_copy_(0, pos, val)
        return out

    def local(self, rows, block):
        """Logical scenario rows in `block`'s own frame."""
        return rows if rows is None or not block.first_row else rows - block.first_row

    def eval(self, tenor_data, index, index_next, alpha, i1, i2, w2, tnr, time_factor, route):
        def group(pos, at_t, at_t1):
            b0, b1 = self.blocks[at_t], self.blocks[at_t1]
            s0, s1 = self.strategies[at_t], self.strategies[at_t1]
            rows = self.local(self.select_rows(index, pos), b0)
            weight, t1, t2 = (self.select_rows(x, pos) for x in (w2, i1, i2))
            nxt = None if index_next is None else self.local(self.select_rows(index_next, pos), b1)
            # the read is per block, but the SPEC is the curve's
            raw = s0.project(b0, s0.read_at(tenor_data, rows, t1, t2, weight))
            if alpha is not None:
                # projection and the time blend are both linear and `combine` runs after both, so
                # the routed path is the same arithmetic in the same order as an unrouted one
                raw = s0.blend(raw, s1.project(b1, s1.read_at(tenor_data, nxt, t1, t2, weight)),
                               self.select_rows(alpha, pos))
            return s0.combine(raw, tenor_data, t2, self.select_rows(tnr, pos), time_factor)

        return self.routed(route, (i1 if index is None else index).shape[0], group)

    def gather_rows(self, index, index_next, alpha, route):
        """Whole-row gather — the 0D spot path. The same block routing as `eval`, on the
        scenario-row axis rather than the flattened (row, tenor) one."""

        def group(pos, at_t, at_t1):
            b0, b1 = self.blocks[at_t], self.blocks[at_t1]
            if alpha is None:
                return b0.project(
                    self.strategies[at_t].tensor[self.local(self.select_rows(index, pos), b0)])
            return torch.lerp(
                b0.project(self.strategies[at_t].tensor[self.local(self.select_rows(index, pos), b0)]),
                b1.project(self.strategies[at_t1].tensor[
                               self.local(self.select_rows(index_next, pos), b1)]), self.select_rows(alpha, pos))

        return self.routed(route, index.shape[0], group)


def build_interpolation(value, curve_tenor):
    """The one constructor for a curve's interpolation, recursive in the scenario axis.

        bare tensor    + a kind string  -> Interpolation
        bare tensor    + a segment list -> SegmentedInterpolation
        ScenarioSource + either         -> RoutedInterpolation, whose per-block children are built
                                           by this function again

    So a segmented curve inside an inner-MC fork composes rather than special-cases."""
    if isinstance(value, ScenarioSource):
        return RoutedInterpolation(value, curve_tenor)
    if isinstance(curve_tenor.type, str):
        return Interpolation.build(value, curve_tenor.type, curve_tenor.tenor)
    return SegmentedInterpolation(value, curve_tenor.type, curve_tenor.tenor)


class CurveTenor(object):
    def __init__(self, tenor_points, interp='Linear', absolute=False):
        # `absolute`: the tenors are dates, so the curve is its own forward from any row
        self.absolute = absolute
        # linear interpolation by default
        points = np.array(tenor_points)
        min_tenor = points.min()
        max_tenor = points.max()
        # check that dividends are defined >0
        if interp == 'Dividend':
            tenor_delta = (1.0 / np.array(tenor_points[:-1]).clip(1e-5, np.inf)) - \
                          (1.0 / np.array(tenor_points[1:]).clip(1e-5, np.inf))
            min_tenor = max(1e-5, min_tenor)
            max_tenor = max(1e-5, max_tenor)
        else:
            tenor_delta = np.diff(points)

        self.tenor = points
        self.delta = np.append(tenor_delta, 1.0)
        self.type = interp
        self.min = min_tenor
        self.max = max_tenor
        self.max_index = max(points.shape[0] - 1, 0)
        self.tensor_cache = {}

    def get_index(self, tenor_points_in_years):
        if isinstance(tenor_points_in_years, torch.Tensor):
            clipped_points = tenor_points_in_years.clip(self.min, self.max)
            if 'tenor' not in self.tensor_cache:
                self.tensor_cache['tenor'] = tenor_points_in_years.new(self.tenor)
                self.tensor_cache['delta'] = tenor_points_in_years.new(self.delta)
            tenor = self.tensor_cache['tenor']
            delta = self.tensor_cache['delta']
            index = torch.searchsorted(tenor, clipped_points, right=True) - 1
        else:
            clipped_points = np.clip(tenor_points_in_years, self.min, self.max)
            tenor = self.tenor
            delta = self.delta
            index = tenor.searchsorted(clipped_points, side='right') - 1

        if self.type == 'Hazard':
            # a cumulative hazard: flat before its first knot, its last hazard going on past its last
            index = index.clip(0, max(self.max_index - 1, 0))
            above = tenor_points_in_years.clamp(min=self.min) if isinstance(
                tenor_points_in_years, torch.Tensor) else np.maximum(tenor_points_in_years, self.min)
            return index, (index + 1).clip(0, self.max_index), (above - tenor[index]) / delta[index]

        if 'Extrapolate' in self.type:
            # extend the end segments: clamp the index to a real segment and leave alpha
            # unclipped - a linear blend with alpha outside [0, 1] IS linear extrapolation
            index = index.clip(0, max(self.max_index - 1, 0))
            index_next = (index + 1).clip(0, self.max_index)
            alpha = (tenor_points_in_years - tenor[index]) / delta[index]
            return index, index_next, alpha

        index_next = (index + 1).clip(0, self.max_index)

        if self.type == 'Dividend':
            alpha = (1.0 / tenor[index].clip(min=1e-5) -
                     1.0 / clipped_points) / delta[index]
        else:
            alpha = (clipped_points - tenor[index]) / delta[index]

        return index, index_next, alpha

    def read_index(self, daycount, points, like):
        """`points` in years under `daycount` and their `get_index`, in `like`'s dtype and device:
        static across batches, so built once per key, and carrying no graph."""
        key = (daycount, points.dtype, points.shape, points.tobytes(), like.dtype, like.device)
        if key not in self.tensor_cache:
            years = like.new(daycount(points))
            self.tensor_cache[key] = (years,) + tuple(self.get_index(years))
        return self.tensor_cache[key]

    def device_index(self, points, like):
        """`get_index` of numpy `points` as `like`'s tensors, the weight a column in its dtype, built
        once per key as `read_index` is."""
        key = ('device', points.dtype, points.shape, points.tobytes(), like.dtype, like.device)
        if key not in self.tensor_cache:
            index, index_next, alpha = self.get_index(points)
            self.tensor_cache[key] = (like.new_tensor(index, dtype=torch.int64), like.new_tensor(
                index_next, dtype=torch.int64), like.new(alpha).reshape(-1, 1))
        return self.tensor_cache[key]


class Calculation_State(object):
    """
    Note that all pricing functions depend on this class being correctly setup. All calculations
    should inherit from this calculation state and extend accordingly
    """

    #: The position every engine of the quasi-random stream starts at.
    QUASI_ANCHOR = 1024

    #: The days a law's market time runs on, weekdays unless a calculation declares its calendar.
    business_day = pd.offsets.BDay(1)

    #: The canonical inner block's chunk: an inner path is one Sobol point over all its fixings,
    #: read this many dimensions at a time - chunk c from dimension 64c of an engine 64(c+1) wide.
    INNER_CHUNK = 64

    #: The inner block's distance from 0 and 1 in units of 2^-30, the stream's 1e-6 margin.
    INNER_MARGIN = 1074

    def sobol_points(self, dimension, position, n, first=0):
        """`n` points of the scrambled Sobol stream from `position`, dimensions `first` on, as
        30-bit integers on this state's device: `SobolEngine`'s own points bit for bit, at any
        position, without stepping and without a double."""
        device = self.one.device
        engine = torch.quasirandom.SobolEngine(dimension=dimension, scramble=True,
                                               seed=self.quasi_seed)
        directions = engine.sobolstate[first:].to(device)
        index = torch.arange(position, position + n, dtype=torch.int64, device=device)
        gray = (index ^ (index >> 1)).reshape(-1, 1)
        points = engine.shift[first:].to(device).reshape(1, -1).expand(n, -1)
        for bit in range(engine.MAXBIT):
            points = points ^ (((gray >> bit) & 1) * directions[:, bit])
        return points

    def inner_block(self, rows, sims):
        """The canonical inner block, `(u, 1 - u)`, each `[rows, sims]` in the job's dtype.

        Row k is fixing k and column j inner path j, each path ONE scrambled Sobol point over the
        fixings: chunk c of `INNER_CHUNK` rows is dimensions `64c` on of an engine `64(c + 1)` wide,
        at the same points from `QUASI_ANCHOR`. A longer strip is more dimensions of one point set,
        never more points of one engine - point `i + 2^k` is point `i` with a constant XORed in, so
        those rows would repeat the first chunk's. So it is a function of the row, the path count
        and the quasi seed alone - every product, outer path, batch and worker reads the same rows,
        the inner error common to the outer paths rather than averaged over them - and the
        complement is taken on the integer, `2^30 - m`, so each half keeps its own tail."""
        block = self.t_inner_block.get(sims)
        have = 0 if block is None else block[0].shape[0]
        if have < rows:
            halves = [[], []] if block is None else [[block[0]], [block[1]]]
            chunk, margin = self.INNER_CHUNK, self.INNER_MARGIN
            for c in range(have // chunk, -(-rows // chunk)):
                m = self.sobol_points(chunk * (c + 1), self.QUASI_ANCHOR, sims,
                                      chunk * c).T.clamp(margin, 2 ** 30 - margin)
                halves[0].append(m.to(self.one.dtype) * 2.0 ** -30)
                halves[1].append(((1 << 30) - m).to(self.one.dtype) * 2.0 ** -30)
            block = self.t_inner_block[sims] = (torch.cat(halves[0]), torch.cat(halves[1]))
        return block[0][:rows], block[1][:rows]

    def __init__(self, static_buffer, unit, mcmc_sims, report_currency: List[Tuple[bool, int]],
                 nomodel: str, simulation_batch: int, keep_tensor: bool, quasi_seed=None):
        # these are tensors
        self.t_Buffer = {}
        # the per-CALCULATION memo `t_Buffer`'s per-batch clear leaves alone: what a run reads
        # unchanged every batch; a run that releases each batch's graph drops an entry carrying one
        self.t_PreCalc = {}
        self.t_Static_Buffer = static_buffer
        # storing a unit tensor allows the dtype and device to be encoded in the calculation state
        self.one = unit
        self.resize(simulation_batch)
        # How many batches the RUN takes, so its sample is this times `simulation_batch`. Declared
        # here, at 1, so a calculation that does not batch is read without a fallback.
        self.simulation_batches = 1
        self.Report_Currency = report_currency
        # what each quote's spot date counts (`instruments.spot_convention`) and what carries each FX
        # quote back from it (`calc_time_grid_today_price`), filled by `Calculation.carry_fx_quotes`:
        # a state nobody filled steps and converts at the quotes
        self.spot_conventions, self.fx_carry = {}, {}
        self.t_Cashflows = None
        # these are shared parameter states
        self.riskneutral = nomodel == 'RiskNeutral'
        self.MCMC_sims = mcmc_sims
        # keep individual calculation results per dependency?
        self.keep_tensor = keep_tensor
        # Recompute a Monte Carlo pricer's inner simulation in backward() rather than taping it
        # (`Recompute_Inner_MC`); off is the taped path bit for bit. Declared here rather than by
        # the calculations that set it, so every pricer reads it without a fallback.
        self.recompute_inner_mc = False
        # Second derivatives are wanted (`Greeks: 'All'`, base valuation only), so the reverse
        # sweep runs with `create_graph`. Declared here for the same reason as the switch above.
        self.gamma = False
        # THE SMOOTH ESTIMATOR (`Branch_And_Weight`, the base valuation's default): each fixing's
        # fired branch integrated against its interval's own law, and a SWAP - a deal on it
        # registers no `BoundarySet`. False HERE keeps `CreditMonteCarlo` on the crisp path.
        self.branch_and_weight = False
        # The scramble seed of every quasi-random draw, the `Quasi_Seed` its builder read; a state
        # whose reader never draws is built without one, so a draw on it fails by name.
        if quasi_seed is not None:
            self.quasi_seed = quasi_seed
        # the canonical inner block per inner path count - see `inner_block`
        self.t_inner_block = {}

    def spot_lag(self, key, base_date):
        """The lag (`spot_lag`) from a day, counted from `base_date`, to the spot date of the factor
        `key`, None where `spot_conventions` holds none."""
        convention = self.spot_conventions.get(key)
        return convention and partial(spot_lag, base_date, convention)

    def resize(self, simulation_batch):
        """The paths a pricing runs on, `simulation_batch`, and the empty batch-sized block a
        pricer joins its resets onto (`fillvalue`), which follows it."""
        self.simulation_batch = simulation_batch
        self.fillvalue = self.one.new_zeros((0, 1, simulation_batch))

    @property
    def drawing_batch(self):
        """How many of the batch draw inner shocks of their own: each path of a simulation does."""
        return self.simulation_batch

    def upload(self, array, dtype=None):
        """Numpy `array` on this state's device in `dtype`, the job's by default: copied once a
        calculation and keyed by its bytes, so a deal-static array costs no copy after batch one."""
        key = ('upload', array.dtype, array.shape, array.tobytes(), dtype)
        if key not in self.t_PreCalc:
            self.t_PreCalc[key] = self.one.new_tensor(array, dtype=dtype or self.one.dtype)
        return self.t_PreCalc[key]


def visible_device_count():
    """How many CUDA devices this process may run on: none where `CUDA_VISIBLE_DEVICES` names none,
    empty or led by an entry that is neither an index nor a UUID (`-1`), else the device count.

    THE DEVICE COUNT, NOT `torch.cuda.is_available()`, which answers True on a box whose devices
    are hidden (CUDA_VISIBLE_DEVICES empty) where the count answers zero - and putting a tensor on
    the device it then names INITIALISES CUDA, after which the count answers with the box's devices
    rather than the visible ones. ONE spelling, here, or a document's device - and so the stream it
    draws from - would depend on what ran before it in the process.
    """
    # once anything initialises CUDA (an optimizer's step asks `is_available()`) the count is the
    # runtime's, which on Windows ignores an empty list
    first = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    return torch.cuda.device_count() if first[:1].isdigit() or first.startswith(('GPU-', 'MIG-')) else 0


def calculation_device(requested=None, job_id=0):
    """Which silicon a calculation runs on, and the cuBLAS pin its reductions need to reproduce:
    `requested`, else a device `visible_device_count` counts, else the CPU. `job_id` fixes WHICH
    device, so a worker's assignment is a function of its index and nothing else; workers are not
    capped by the count, and a surplus shares.
    """
    if requested is not None:
        device = torch.device(requested)
    elif count := visible_device_count():
        device = torch.device('cuda', job_id % count)
    else:
        device = torch.device('cpu')

    if device.type == 'cuda':
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.cuda.empty_cache()
    return device


def update_dict(d, u):
    for k, v in u.items():
        d[k] = update_dict(d.get(k, {}), v) if isinstance(v, Mapping) else v
    return d


# often we need a numpy array and its tensor equivalent at the same time
class DualArray:
    def __init__(self, tensor, ndarray):
        self.np = ndarray
        self.tn = tensor

    def __getitem__(self, x):
        return DualArray(self.tn[x], self.np[x])


def walk_schedules(compiled, path=()):
    """Every `TensorSchedule` in a deal's compiled `Factor_dep`, as `(dotted path, schedule)`.

    A deal files its schedules under whatever key it likes and nests them, so this reads the
    compiled output rather than a list of key names, and the dotted path it was reached at is the
    LEG's name. One walk: the binding and the diary both take this one, so a settlement reference
    and the schedule it names cannot drift apart.
    """
    if isinstance(compiled, TensorSchedule):
        yield '.'.join(path), compiled
    elif isinstance(compiled, dict):
        for key, value in compiled.items():
            yield from walk_schedules(value, path + (str(key),))
    elif isinstance(compiled, (list, tuple)):
        for position, value in enumerate(compiled):
            yield from walk_schedules(value, path + (str(position),))


def bind_schedules(compiled, unit):
    """Bind every `TensorSchedule` reachable in a deal's compiled `Factor_dep`, and return it.

    It WRAPS `calc_dependencies` on the walk that already builds the deal tree: binding is part of
    compiling, not a second pass over it.
    """
    for _, schedule in walk_schedules(compiled):
        schedule.bind(unit)
    return compiled


# Tensor specific classes that's used internally
class TensorSchedule(object):
    """A cashflow or reset schedule: numpy while it compiles, a device tensor once it is BOUND.

    The DUAL representation is the point: index columns are checked in fast numpy (`np.unique`,
    `searchsorted`, masks) and only the copy the arithmetic runs on goes to the device. `carry` is
    the one seam where the tensor half can differ from that copy.

    `bind` separates the two halves in TIME, and is the whole lifecycle. Before it the numpy half is
    authoritative and the compile-time edits are the only writes; after it the device copy is
    authoritative, every accessor serves that ONE copy, and an edit raises rather than silently
    failing to reach it. `derived` is the run-scoped home for anything a pricer builds off the copy.
    """

    def __init__(self, schedule, offsets):
        self.schedule = np.array(schedule)
        self.offsets = np.array(offsets)
        #: the bound tensor half, and the tensors pricers derive from it - both minted by `bind`
        self.bound = None
        self.derived = {}
        self.unit = None
        self.overlay = None

    def __repr__(self):
        return '{}({} rows)'.format(type(self).__name__, self.schedule.shape[0])

    def bind(self, unit):
        """Copy the numpy half to the device and make that copy authoritative - the lifecycle event.

        Whatever overlay `carry` attached is spliced in HERE, and re-binding is how a second run
        starts clean: a fresh copy for the new unit, every tensor derived from the old one dropped.
        """
        array = self._bound_array()
        self.unit = unit
        self.bound = DualArray(self._spliced(unit.new_tensor(array)), array)
        self.derived = {}
        return self

    def _bound_array(self):
        """The numpy half the device copy is made of - schedule and offsets side by side."""
        return np.concatenate((self.schedule, self.offsets), axis=1)

    def _compiling(self):
        """Refuse a compile-time edit once bound: the device copy is what the arithmetic reads, so
        an edit to the numpy half here would not reach it."""
        if self.bound is not None:
            raise ScheduleLifecycleError(
                '{} is bound - compile-time edits must run before bind'.format(self))

    def reopen(self):
        """Drop the binding so a compile can CONTINUE - re-bind when it has. The one caller is
        `MtMCrossCurrencySwapDeal.post_process`, which cannot know which child carries the MtM leg
        until the children exist."""
        self.bound = None
        return self

    def carry(self, overlay):
        """Attach differentiable VALUE columns, `{column: tensor}`, to the tensor half.

        A schedule's value columns - a fixed rate, a margin - are where a market QUOTE lands, and
        `new_tensor` copies them across as data, which is where a quote stops being differentiable.
        An overlay column is spliced into that copy instead, so a quote reaches a pricer with its
        graph intact. Index columns are never overlaid, being read off `.np`, so every existing
        consumer is untouched.
        """
        self._compiling()
        self.overlay = overlay
        return self

    def _spliced(self, tensor):
        """`tensor` with the overlay's columns replaced, out of place so the graph survives."""
        if not self.overlay:
            return tensor
        return tensor.index_copy(
            1, torch.tensor(list(self.overlay), dtype=torch.int64, device=tensor.device),
            torch.stack(list(self.overlay.values()), dim=1))

    def __getitem__(self, x):
        return self.schedule[x]

    def __len__(self):
        return len(self.schedule)

    def dual(self, index=0):
        """The bound dual from row `index` on."""
        if self.bound is None:
            raise ScheduleLifecycleError('{} was never bound to a calculation'.format(self))
        return self.bound[index:]

    def declared_values(self, index=RESET_INDEX_Value, filter_index=RESET_INDEX_Reset_Day):
        """The already-fixed rows' `index` column as plain scalars, in schedule order."""
        return [x[index] for x in self.schedule if x[filter_index] < 0.0]

    def known_resets(self, num_scenarios, index=RESET_INDEX_Value,
                     filter_index=RESET_INDEX_Reset_Day, include_today=False):
        """The already-fixed rows' VALUE column, one `(1, num_scenarios)` tensor each.
        `include_today` keeps a row resetting today, which only an equity reset wants."""
        key = ('known_resets', num_scenarios, index, filter_index, include_today)
        if self.derived.get(key) is None:
            values = ([x[index] for x in self.schedule
                       if x[filter_index] <= 0.0 and x[index] > 0] if include_today
                      else self.declared_values(index, filter_index))
            self.derived[key] = [self.unit.new_full((1, num_scenarios), x) for x in values]
        return self.derived[key]


class DealTimeDependencies(object):
    """A deal's view of the calculation's mtm grid: the positions it is valued at, the days its
    values run to, and the prior-event index and weight each of those days interpolates from."""

    def __init__(self, mtm_time_grid, deal_time_grid):
        self.mtm_time_grid = mtm_time_grid
        self.delta = np.hstack((np.diff(mtm_time_grid[deal_time_grid]), [1]))
        self.events(deal_time_grid, deal_time_grid[-1])

    def events(self, deal_time_grid, expiry):
        """The events interpolated from and the mtm position the days run to: the index, the next
        index and the weight of every day, with their cached tensors cleared."""
        self.deal_time_grid = deal_time_grid
        self.interp = self.mtm_time_grid[self.mtm_time_grid <= self.mtm_time_grid[expiry]]
        # a day before the first event reads the first, as one past the last reads nothing
        self.index = (np.searchsorted(deal_time_grid, np.arange(self.interp.size), side='right') - 1).clip(0)
        self.index_next = (self.index + 1).clip(0, deal_time_grid.size - 1)
        self.alpha = ((self.interp - self.interp[deal_time_grid[self.index]])
                      / self.delta[self.index]).clip(0).reshape(-1, 1)
        self.t_read = {}

    def assign(self, other):
        """Narrowed in place to `other`'s events up to this expiry, the days still running to it."""
        expiry = self.deal_time_grid[-1]
        keep = other.deal_time_grid <= expiry
        self.delta = other.delta[keep]
        self.events(other.deal_time_grid[keep], expiry)

    def restricted(self, keep):
        """A fresh view over the events `keep` marks - a fork's cutoff or window - or None where
        it marks none."""
        return type(self)(self.mtm_time_grid, self.deal_time_grid[keep]) if keep.any() else None

    def fetch_index_by_day(self, days):
        return self.interp.searchsorted(days)


# calculation time grid
class TimeGrid(object):
    #: The days from the base date the market is quoted on to this grid's own: a fork's grid
    #: (`truncate_to`) starts that far into the calendar a process reads its curves of time on.
    origin = 0

    def __init__(self, scenario_dates, MTM_dates, base_MTM_dates):
        self.scenario_dates = scenario_dates
        self.base_MTM_dates = base_MTM_dates
        self.CurrencyMap = {}
        self.report_index = None
        self.mtm_dates = MTM_dates
        self.date_lookup = dict([(x, i) for i, x in enumerate(sorted(MTM_dates))])

    def set_report_dates(self, base_date, report_dates):
        report_days = [(x - base_date).days for x in sorted(report_dates)]
        self.report_index = (self.mtm_time_grid.searchsorted(
            report_days, side='right') - 1).clip(0, self.mtm_time_grid.size - 1)

    @staticmethod
    def _index_alpha(grid, x):
        """Prior index, next index and the clipped fractional weight of `x` on a monotone grid."""
        next_index = grid.searchsorted(x, side='right')
        index = (next_index - 1).clip(0, grid.size - 1)
        dvt = np.concatenate(([1], np.diff(grid), [1]))
        return index, next_index.clip(0, grid.size - 1), (
                (x - grid[index]) / dvt[next_index]).clip(0, 1)

    def calc_time_grid(self, time_in_days):
        index, _, alpha = TimeGrid._index_alpha(self.scen_time_grid, time_in_days)
        return np.dstack([alpha, time_in_days, index])[0]

    def set_base_date(self, base_date, delta=None):
        # grids in days. The scenario_dates may equal the mtm_dates - a finer margin period of risk
        # on collateralized netting sets
        self.mtm_time_grid = np.array([(x - base_date).days for x in sorted(self.mtm_dates)])
        self.scen_time_grid = np.array([(x - base_date).days for x in sorted(self.scenario_dates)])

        self.base_time_grid = set([self.date_lookup[x] for x in self.base_MTM_dates])
        self.time_grid = self.calc_time_grid(self.mtm_time_grid)

        # store the scenario time_grid
        self.scenario_grid = np.zeros((self.scen_time_grid.size, 3))
        self.scenario_grid[:, TIME_GRID_MTM] = self.scen_time_grid
        self.scenario_grid[:, TIME_GRID_ScenarioPriorIndex] = np.arange(self.scen_time_grid.size)

        # a very fine time_grid, done AFTER the scenario_grid: a non-null delta generates scenarios
        # without calculating the whole risk factor
        if delta is not None:
            delta_days, delta_tenors = delta
            delta_grid = np.union1d(np.arange(0, self.scen_time_grid.max(), delta_days), delta_tenors.round())
            self.scen_time_grid = np.union1d(self.scen_time_grid, delta_grid)

        self.time_grid_years = self.scen_time_grid / DayCount.DAYS_IN_YEAR

    def get_scenario_offset(self, days_from_base):
        prev_scen_index = self.scen_time_grid.searchsorted(days_from_base, side='right') - 1
        scenario_grid_delta = np.float64(
            (self.scen_time_grid[prev_scen_index + 1] - self.scen_time_grid[prev_scen_index]) if (
                    self.scen_time_grid.size > 1 and self.scen_time_grid.size > prev_scen_index + 1) else 1.0)
        return (days_from_base - self.scen_time_grid[prev_scen_index]) / scenario_grid_delta, prev_scen_index

    def set_currency_settlement(self, currencies):
        self.CurrencyMap = {}
        for currency, dates in currencies.items():
            settlement_dates = sorted([self.date_lookup[x] for x in dates if x in self.date_lookup])
            if settlement_dates:
                currency_lookup = np.zeros(self.mtm_time_grid.size, dtype=np.int32) - 1
                currency_lookup[settlement_dates] = np.arange(len(settlement_dates))
                self.CurrencyMap.setdefault(currency, currency_lookup)

    def truncate_to(self, original_base_date, t_days, rows=None):
        """A new TimeGrid covering [t_days, T] of the original, or its first `rows` scenario dates,
        base shifted forward by t_days and its `origin` with it - the truncated horizon a nested
        simulation starts from at an outer timestep. `original_base_date` is the caller's
        responsibility: TimeGrid does not store its own."""
        new_base_date = original_base_date + pd.Timedelta(days=int(t_days))
        new_scenario_dates = [d for d in sorted(self.scenario_dates) if d >= new_base_date][:rows]
        new_mtm_dates = [d for d in sorted(self.mtm_dates) if d >= new_base_date
                         and (rows is None or d in new_scenario_dates)]
        new_base_mtm = [d for d in self.base_MTM_dates if d in new_mtm_dates]
        new_grid = TimeGrid(new_scenario_dates, new_mtm_dates, new_base_mtm)
        new_grid.origin = self.origin + int(t_days)
        if new_scenario_dates:
            new_grid.set_base_date(new_base_date)
        else:
            # Past-end caller's grid: keep `scen_time_grid` queryable (empty) so size
            # checks like `grid.scen_time_grid.size < 2` work without AttributeError.
            new_grid.scen_time_grid = np.array([], dtype=np.int64)
            new_grid.time_grid_years = np.array([], dtype=np.float64)
        return new_grid

    def calc_deal_grid(self, dates):
        """The deal's grid: the base points and its own dates, a date past the grid read as the
        grid's last, cut at the deal's last date."""
        last = max(self.date_lookup.values())
        dynamic_dates = self.base_time_grid.union(self.date_lookup.get(x, last) for x in dates)
        expiry = self.date_lookup.get(max(dates), last)
        deal_time_grid = np.array(sorted(dynamic_dates))
        return DealTimeDependencies(self.mtm_time_grid, deal_time_grid[deal_time_grid <= expiry])


def concat_resets(blocks, dim):
    """Join reset blocks whose trailing scenario axis a STATIC curve answers with one column.

    A frozen curve's forward is that one number in every scenario, so it broadcasts - which every
    later product and sum does for free and only `torch.cat` refuses.
    """
    batch = max(x.shape[-1] for x in blocks)
    return torch.cat([x if x.shape[-1] == batch else x.expand(*x.shape[:-1], batch)
                      for x in blocks], dim)


def static_factor_names(codes):
    """The names in `codes` no model simulates - what a one-column forecast is frozen on."""
    return ' + '.join(check_tuple_name(c[FACTOR_INDEX_Offset])
                      for c in codes if not c[FACTOR_INDEX_Stoch])


def join_resets(blocks, dim, deal_data, codes):
    """Join a leg's known resets to the ones still forecast, refusing a forecast that answers with
    one scenario column while the known block carries the batch.

    `concat_resets` broadcasts that shape; this refuses it, because the factor behind it is frozen
    and the exposure a Monte Carlo would report off one number is meaningless.
    """
    if min(x.shape[-1] for x in blocks) < max(x.shape[-1] for x in blocks):
        raise UnpriceableSchedule(
            '{} forecasts its remaining resets off {}, which no model simulates: a frozen factor '
            'answers every scenario with one number, so the exposure this Monte Carlo would report '
            'is meaningless. Declare a model for it in Price Models, or price the book under a '
            'base valuation.'.format(
                deal_data.Instrument.field.get('Reference'), static_factor_names(codes)))
    return torch.cat(blocks, dim)


class _SegmentSum(torch.autograd.Function):
    """`torch.segment_reduce`'s sum, whose backward hands each element its segment's gradient in
    differentiable ops so that a second derivative still goes through."""

    @staticmethod
    def forward(ctx, data, lengths, axis):
        ctx.save_for_backward(lengths)
        ctx.axis, ctx.size = axis, data.shape[axis]
        return torch.segment_reduce(data, 'sum', lengths=lengths, axis=axis)

    @staticmethod
    def backward(ctx, grad):
        lengths, = ctx.saved_tensors
        row = lengths.reshape(-1, lengths.shape[-1])[0]
        return torch.repeat_interleave(grad, row, dim=ctx.axis, output_size=ctx.size), None, None


def segment_sum(data, lengths, axis=0):
    """The sum of `data` over consecutive segments of `lengths` along `axis`, by
    `torch.segment_reduce`, differentiable to every order. `lengths` is shaped as `segment_reduce`
    takes it, every row along the leading axes holding the same segments."""
    return _SegmentSum.apply(data, lengths, axis)


def unstated_reset(reference, day):
    """Warn that a rate reset fixed by the base date states no rate and is fixed at 0%."""
    logging.warning(
        '%s: the reset fixing %s has fixed by the base date and its document states no rate for it, '
        'so it is fixed at 0%%. State the rate it fixed at where it prices: a Known_Rates row, a '
        'deposit\'s Interest_Rate_Schedule row, a cashflow list\'s reset row, or an FRA\'s Known_Rate '
        'under Use_Known_Rate Yes', reference, '{:%Y-%m-%d}'.format(day))


class TensorResets(TensorSchedule):
    def __init__(self, schedule, offsets):
        # no reset left is every column of one and no row
        if not len(schedule):
            schedule, offsets = np.zeros((0, RESET_INDEX_Accrual + 1)), np.zeros(0)
        super(TensorResets, self).__init__(schedule, offsets)
        # Row indices whose past fixing was left unstated and fell back to 0.0.
        self.unstated = set()

        # Assign the offsets directly to the resets
        self.schedule[:, RESET_INDEX_Scenario] = self.offsets

    @classmethod
    def from_observations(cls, reference_date, time_grid, observations, weighted=False):
        """The reset tensor a list of observations builds, each row `(date, ..., value)`.

        `weighted` reads a trailing weight column instead, normalised over the list, and takes
        the value one column back; unweighted, every weight is one.
        """
        total = float(sum([x[-1] for x in observations])) if weighted else 1.0

        all_resets = []
        reset_scenario_offsets = []
        for observation in sorted(observations):
            Reset_Day = (observation[0] - reference_date).days
            Weight = observation[-1] / total if weighted else 1.0
            Value = observation[-2] if weighted else observation[-1]
            Time_Grid, Scenario = time_grid.get_scenario_offset(Reset_Day)
            # only add a reset if it's in the past
            all_resets.append(
                [Time_Grid, Reset_Day, -1, Reset_Day, Reset_Day, Weight,
                 Value if observation[0] < reference_date else 0.0, 0.0])
            reset_scenario_offsets.append(Scenario)

        return cls(all_resets, reset_scenario_offsets)

    def _bound_array(self):
        """A reset's offset IS its scenario column, written there at construction, so the schedule
        already carries it and there is nothing to splice in."""
        return self.schedule

    def get_simulated_resets(self, max_time, forward, shared):
        within_horizon = (self.offsets > -1) & (self.schedule[:, RESET_INDEX_Reset_Day] <= max_time)
        sim_resets = self.dual()[within_horizon]
        known_resets = self.known_resets(shared.simulation_batch, filter_index=RESET_INDEX_Scenario)
        old_resets = calc_time_grid_curve_rate(
            forward, sim_resets.np[:, :RESET_INDEX_Scenario + 1], shared)
        delta_start = (sim_resets.np[:, RESET_INDEX_Start_Day] -
                       sim_resets.np[:, RESET_INDEX_Reset_Day]).reshape(-1, 1)
        delta_end = (sim_resets.np[:, RESET_INDEX_End_Day] -
                     sim_resets.np[:, RESET_INDEX_Reset_Day]).reshape(-1, 1)
        reset_weights = (sim_resets.tn[:, RESET_INDEX_Weight] /
                         sim_resets.tn[:, RESET_INDEX_Accrual]).reshape(-1, 1, 1)

        reset_values = torch.expm1(
            old_resets.gather_weighted_curve(shared, delta_end, delta_start)) * reset_weights \
            if sim_resets.np.any() else shared.fillvalue

        if shared.simulation_batch > 1 and not all(r[FACTOR_INDEX_Stoch] for r in forward):
            logging.info('floating leg forecasts off STATIC %s - its resets are one number in '
                         'every scenario', static_factor_names(forward))

        # fetch all fixed resets
        return torch.squeeze(
            concat_resets(
                [shared.fillvalue if not known_resets else torch.stack(known_resets), reset_values], dim=0)
            , dim=1)

    def split_block_resets(self, reset_offset, t):
        """How many of the resets from `reset_offset` on each day of `t` reads as fixed: those
        before it, and every known one."""
        return np.searchsorted(np.where(self.offsets[reset_offset:] < 0, -np.inf,
                                        self.schedule[reset_offset:, RESET_INDEX_Reset_Day]), t)

    def get_start_index(self, time_grid, offset=0):
        """Read the start index (relative to the time_grid) of each reset"""
        return np.searchsorted(self.schedule[:, RESET_INDEX_Reset_Day] - offset,
                               time_grid[:, TIME_GRID_MTM]).astype(np.int64)

    def split_groups(self, group_size):
        if self.derived.get(('groups', group_size)) is None:
            groups = []
            for i in range(group_size):
                group = TensorResets(self.schedule[i::group_size], self.offsets[i::group_size])
                groups.append(group.bind(self.unit))
            self.derived[('groups', group_size)] = groups
        return self.derived.get(('groups', group_size))


class TensorCashFlows(TensorSchedule):
    def __init__(self, schedule, offsets):
        # a leg with nothing left to pay is every column of a cashflow and no row
        if not len(schedule):
            schedule, offsets = np.zeros((0, CASHFLOW_INDEX_FXResetValue + 1)), np.zeros((0, 3))
        # check which cashflows are settlements (as opposed to accumulations)
        for cashflow, next_cashflow, cash_ofs in zip(schedule[:-1], schedule[1:], offsets[:-1]):
            if (next_cashflow[CASHFLOW_INDEX_Pay_Day] != cashflow[CASHFLOW_INDEX_Pay_Day]) or (
                    cashflow[CASHFLOW_INDEX_FixedAmt] != 0):
                cash_ofs[CASHFLOW_OFFSET_Settle] = 1

        # last cashflow always settles (if it's not marked as such) otherwise, it's a forward
        for last in offsets[-1:]:
            if last[CASHFLOW_OFFSET_Settle] == 0:
                last[CASHFLOW_OFFSET_Settle] = 1

        # Add Resets field
        self.Resets = None
        # call superclass
        super(TensorCashFlows, self).__init__(schedule, offsets)

    @staticmethod
    def make_cashflow(reference_date, start_date, end_date, pay_date, nominal, daycount_code,
                      fixed_amount, spread_or_rate):
        """One cashflow vector - for manually constructing a nominal or fixed payment."""
        cashflow_days = [(x - reference_date).days for x in [start_date, end_date, pay_date]]
        return np.array(
            cashflow_days + [DayCount.accrual(reference_date, cashflow_days[1] - cashflow_days[0],
                                              daycount_code),
                             nominal, fixed_amount, spread_or_rate, 0, 0])

    @staticmethod
    def periods(reference_date, reset_dates, nominal, amort, daycount_code, spread_or_rate,
                pay_dates=None):
        """Start_day, End_day, Pay_day, Year_Frac, Nominal, FixedAmount (=0) and rate/spread, as
        days and nominals relative to the reference date, for every period still to pay. The nominal
        array must be one shorter than `reset_dates` (there is no nominal on the effective date), or
        a single number for a constant profile; `spread_or_rate` is one number for every period or
        one per period, and `pay_dates`, one per period, are the days each pays, its end where None.
        """

        amort_offsets = np.array([((k - reference_date).days, v) for k, v in amort.data.items()] if amort else [])
        day_offsets = np.array([(x - reference_date).days for x in reset_dates])
        pay_offsets = day_offsets[1:] if pay_dates is None else np.array(
            [(x - reference_date).days for x in pay_dates])

        nominal_amount, nominal_sign = [np.abs(nominal)], 1 if nominal > 0 else -1
        amort_index = 0
        for offset in day_offsets[1:]:
            amort_to_add = 0.0
            while amort_index < amort_offsets.shape[0] and amort_offsets[amort_index][0] <= offset:
                amort_to_add += amort_offsets[amort_index][1]
                amort_index += 1
            nominal_amount.append(nominal_amount[-1] - amort_to_add)
        nominal_amount = nominal_sign * np.array(nominal_amount)

        # the earliest period still to pay
        owed = np.where(pay_offsets >= 0)[0]
        previous_index = owed[0] if owed.size else pay_offsets.size
        cashflows_left = day_offsets[previous_index:]
        rates = spread_or_rate if np.ndim(spread_or_rate) else [spread_or_rate] * (reset_dates.size - 1)
        ref_date = (reference_date + pd.offsets.Day(cashflows_left[0])) \
            if cashflows_left.any() else reference_date

        # order is start_day, end_day, pay_day, daycount_accrual, nominal, fixed amount, FxResetDate, FXResetValue

        return zip(cashflows_left[:-1], cashflows_left[1:], pay_offsets[previous_index:],
                   DayCount.accrual(ref_date, np.diff(cashflows_left), daycount_code),
                   nominal_amount[previous_index:], np.zeros(cashflows_left.size - 1), rates[previous_index:],
                   np.zeros(cashflows_left.size - 1), np.zeros(cashflows_left.size - 1))

    @classmethod
    def from_items(cls, items, key, row, resets=None, offsets=None, settled=0):
        """The cashflow tensor one family's reading of a schedule builds.

        `key` sorts the items (`None` keeps them in the order given) and `row` returns an item's
        nine columns, or `None` to drop it. A family with resets hands each cashflow's
        `(reset row, scenario offset)` pairs through `resets`; one without writes its own
        reset-offsets row through `offsets`.
        """
        cash = []
        cashflow_reset_offsets = []
        all_resets = []
        reset_scenario_offsets = []

        for item in (items if key is None else sorted(items, key=key)):
            values = row(item)
            if values is None:
                continue
            cash.append(values)
            if resets is None:
                cashflow_reset_offsets.append(offsets(item))
                continue
            r = resets(item)
            # attach the reset_offsets to the cashflow
            cashflow_reset_offsets.append([len(r), len(all_resets), settled])
            # store resets
            all_resets.extend([reset for reset, _ in r])
            reset_scenario_offsets.extend([scenario for _, scenario in r])

        cashflows = cls(cash, cashflow_reset_offsets)
        if resets is not None:
            cashflows.set_resets(all_resets, reset_scenario_offsets)
        return cashflows

    @classmethod
    def generate_float(cls, reference_date, time_grid, reset_dates, nominal, amort, known_rate_list,
                       reset_tenor, reset_frequency, daycount_code, spread, reference=None,
                       pay_dates=None, index=None):
        """`periods`' schedule plus the reset structure. The nominal array must be one shorter
        than `reset_dates`, or a single number for a constant profile; `reference` names the deal
        a reset behind the base date with no known rate is fixed at 0% for, with a warning. `index`,
        a `FloatIndex`, says how each reset fixes, on its window's start where None, its rate
        accruing in the leg's own `daycount_code`; a known rate is the row stated for the day it fixes.

        A reset moves by its `Reset_Type`'s `RESET_SHIFTS` reset periods, a period holding one reset
        fixing on the accrual date that many periods from its start. Under a publication calendar a
        reset reads the rate published on or before its day, the days reading one rate being one
        reset over their joined windows, weighted by their count.
        """
        index = index or FloatIndex('Standard', 0, None, None, None)
        shift = RESET_SHIFTS[index.reset_type]
        accruals = ([reset_dates[0] - index.frequency] if shift < 0 else []) + list(reset_dates)
        # prepare to consume reset dates
        known_rates = known_rate_list if known_rate_list is not None else DateList({})
        known_rates.prepare_dates()
        min_date = None
        unstated_rows = set()
        reset_cursor = 0

        def resets(cashflow):
            nonlocal min_date, reset_tenor, reset_cursor
            r = []
            start = reference_date + pd.DateOffset(days=int(cashflow[CASHFLOW_INDEX_Start_Day]))
            end = reference_date + pd.DateOffset(days=int(cashflow[CASHFLOW_INDEX_End_Day]))
            if next(iter(reset_frequency.kwds.values())) == 0.0:
                reset_days = [accruals[accruals.index(start) + shift]]
                reset_tenor = pd.offsets.Day(cashflow[CASHFLOW_INDEX_End_Day] - cashflow[CASHFLOW_INDEX_Start_Day])
            else:
                # one reset per whole tenor the period spans, a calendar roll adding none
                count = max(1, round((end - start).days / ((start + reset_frequency) - start).days))
                reset_days = pd.date_range(start, periods=count, freq=reset_frequency)
                if shift:
                    reset_days = pd.DatetimeIndex([day + shift * reset_frequency for day in reset_days])
                reset_tenor = reset_frequency if next(iter(reset_tenor.kwds.values())) == 0.0 else reset_tenor

            published = {}
            for day in reset_days:
                published.setdefault(index.publication.rollback(day) if index.publication else day, []).append(day)
            for reset_day, days in published.items():
                fixing = reset_day - index.offset * (index.business_day or pd.offsets.BDay()) \
                    if index.offset else reset_day
                Reset_Day = (fixing - reference_date).days
                Start_Day = (days[0] - reference_date).days
                End_Day = (days[-1] + reset_tenor - reference_date).days
                Accrual = DayCount.accrual(reference_date, End_Day - Start_Day, daycount_code)
                Weight = len(days) / len(reset_days)
                Time_Grid, Scenario = time_grid.get_scenario_offset(Reset_Day)

                # match the closest reset
                closest_date, Value = known_rates.consume(min_date, fixing)
                if closest_date is not None:
                    min_date = closest_date if min_date is None else max(min_date, closest_date)

                # a reset on or before the base date reads the row stated for it, a known reset
                stated = Reset_Day <= 0 and closest_date is not None and closest_date <= reference_date
                if Reset_Day < 0 and not stated:
                    unstated_reset(reference, fixing)
                    unstated_rows.add(reset_cursor)
                reset_cursor += 1
                r.append(([Time_Grid, Reset_Day, -1, Start_Day, End_Day, Weight,
                           Value / 100.0 if stated else 0.0, Accrual], -1 if stated else Scenario))

                if Start_Day == End_Day:
                    raise Exception("Reset Start and End Days coincide")
            return r

        # assume each cashflow is a settled one (not accumulated)
        built = cls.from_items(
            list(cls.periods(reference_date, reset_dates, nominal, amort, daycount_code, spread, pay_dates)),
            None, lambda cashflow: cashflow, resets=resets, settled=1)
        if built.Resets is not None:
            built.Resets.unstated = unstated_rows
        return built

    @classmethod
    def generate_fixed(cls, reference_date, reset_dates, nominal, amort, daycount_code, fixed_rate,
                       pay_dates=None, discounted=False):
        """`periods`' schedule with null resets. The nominal array must be one shorter than
        `reset_dates`, or a single number for a constant profile. A `discounted` coupon is discounted
        over its period at its own rate, its accrual `a` written as `a / (1 + r a)`.
        """
        cashflow_schedule = list(
            cls.periods(reference_date, reset_dates, nominal, amort, daycount_code, fixed_rate, pay_dates))
        # Add the null resets to the end
        cashflows = cls(cashflow_schedule, np.zeros((len(cashflow_schedule), 3)))
        if discounted:
            accrual = cashflows.schedule[:, CASHFLOW_INDEX_Year_Frac]
            accrual /= 1.0 + cashflows.schedule[:, CASHFLOW_INDEX_FixedRate] * accrual
        return cashflows

    @classmethod
    def fixed(cls, reference_date, position, cashflows, settlement_date):
        """Fixed cashflows from a data source, taking nominal amounts into account."""

        def row(cashflow):
            rate = cashflow['Rate'] if isinstance(cashflow['Rate'], float) else cashflow['Rate'].amount
            if cashflow['Payment_Date'] < reference_date or (
                    settlement_date and cashflow['Payment_Date'] < settlement_date):
                return None
            # check the accrual dates - if none set it to the payment date
            Accrual_Start_Date = cashflow['Accrual_Start_Date'] if cashflow[
                'Accrual_Start_Date'] else cashflow['Payment_Date']
            Accrual_End_Date = cashflow['Accrual_End_Date'] if cashflow[
                'Accrual_End_Date'] else cashflow['Payment_Date']
            return [(Accrual_Start_Date - reference_date).days, (Accrual_End_Date - reference_date).days,
                    (cashflow['Payment_Date'] - reference_date).days,
                    cashflow['Accrual_Year_Fraction'], position * cashflow['Notional'],
                    position * cashflow.get('Fixed_Amount', 0.0), rate, 0.0, 0.0]

        # needed to deal with forward settlement
        return cls.from_items(
            cashflows['Items'],
            lambda x: (x['Payment_Date'], x.get('Accrual_Start_Date', x['Payment_Date'])), row,
            offsets=lambda cashflow: [
                0, 0, 0 if settlement_date is None else -(settlement_date - reference_date).days])

    @classmethod
    def simple_fixed(cls, reference_date, position, cashflows, amount, aggregate=False):
        """Fixed cashflows from a data source, reading the fixed value `amount` alone against a
        payment day that is also its accrual window. `aggregate` sums a day's amounts into one
        row rather than writing one row per item."""
        cash, row_of_day = [], {}
        for cashflow in sorted(cashflows['Items'], key=lambda x: x['Payment_Date']):
            if cashflow['Payment_Date'] >= reference_date:
                tenor = (cashflow['Payment_Date'] - reference_date).days
                value = position * amount(cashflow)
                if aggregate and tenor in row_of_day:
                    cash[row_of_day[tenor]][5] += value
                else:
                    row_of_day[tenor] = len(cash)
                    cash.append([tenor, tenor, tenor, 1.0, 0.0, value, 0.0, 0.0, 0.0])

        # Add the null resets to the end
        return cls(cash, np.zeros((len(cash), 3)))

    @classmethod
    def equity_swaplet(cls, base_date, time_grid, position, cashflows):
        """Equity cashflows from a data source: a reset by the base date at the price and fx rate
        it states, and one stating none from the base date on read off the spot by the pricer."""

        def row(cashflow):
            if cashflow['Payment_Date'] < base_date:
                return None
            return [(cashflow['Start_Date'] - base_date).days, (cashflow['End_Date'] - base_date).days,
                    (cashflow['Payment_Date'] - base_date).days, cashflow.get('Start_Multiplier', 1.0),
                    cashflow.get('End_Multiplier', 1.0), position * cashflow['Amount'],
                    cashflow.get('Dividend_Multiplier', 1.0), 0.0, 0.0]

        def resets(cashflow):
            r = []
            for reset in ['Start', 'End']:
                Reset_Day = (cashflow[reset + '_Date'] - base_date).days
                Start_Day = Reset_Day
                # we map the weight of the reset with the prior dividends
                Weight = cashflow.get('Known_Dividend_Sum', 0.0)

                # Need to use this reset to estimate future dividends
                Time_Grid, Scenario = time_grid.get_scenario_offset(max(Reset_Day, 0))

                reset_price = cashflow.get('Known_' + reset + '_Price', 0.0) if Start_Day <= 0 else 0.0
                r.append(([Time_Grid, Reset_Day, -1, Start_Day, Start_Day, Weight, reset_price,
                           (cashflow.get('Known_' + reset + '_FX_Rate') or 0.0) if Start_Day <= 0 else 0.0],
                          Scenario))
            return r

        return cls.from_items(
            cashflows['Items'],
            lambda x: (x['Payment_Date'], x['End_Date'], x['Start_Date']), row, resets=resets)

    @staticmethod
    def index_reference_samples(pricing_date, months_lag, interpolated):
        """The (date, weight) index observations an inflation reference reads.

        A non-interpolated reference reads one month-start, `months_lag` months back; an
        interpolated one straddles two, weighted by how far into its own month the pricing date
        sits. Keeping the rule and the lag separate admits any lag, which is what the schema
        always declared.
        """
        if not interpolated:
            return [((pricing_date - pd.DateOffset(months=months_lag)).to_period('M').to_timestamp('D'), 1.0)]

        month_start = pricing_date.to_period('M').to_timestamp('D')
        w = (pricing_date - month_start).days / float(
            ((month_start + pd.DateOffset(months=1)) - month_start).days)
        return [((pricing_date - pd.DateOffset(months=lag)).to_period('M').to_timestamp('D'), weight)
                for lag, weight in ((months_lag, 1.0 - w), (months_lag - 1, w))]

    @classmethod
    def index(cls, base_date, time_grid, position, cashflows, price_index, index_rate,
              settlement_date, months_lag, interpolated):
        """Index-linked cashflows from a data source, against the price_index (the inflation curve)
        and index_rate (the printed index) factors."""
        last_print = index_rate.param['Last_Period_Start']
        # a simulated index holds at each scenario date the print in force there, on its own clock of
        # days since the last print: a month not printed is read where that clock reads it, on the
        # scenario dates this list's payments reach
        reach = time_grid.scen_time_grid[:time_grid.scen_time_grid.searchsorted(max(
            [(x['Payment_Date'] - base_date).days for x in cashflows['Items']], default=0)) + 1]
        clock = np.array((index_rate.get_last_publication_dates(base_date, reach.tolist()) -
                          last_print).days, dtype=np.float64)

        def index_reference(pricing_date, resets, offsets):
            for Day, Weight in cls.index_reference_samples(pricing_date, months_lag, interpolated):
                Rel_Day = (Day - base_date).days
                if Day > base_date:
                    Value = 0.0
                elif Day > last_print:
                    # the diary's level for a month the base date has not printed: the t0 forward
                    tau = price_index.get_day_count_accrual(last_print, (Day - last_print).days)
                    Value = index_rate.current_value()[0] * np.exp(price_index.current_value([tau])[0] * tau)
                else:
                    Value = index_rate.get_reference_value(Day)
                Scenario, Time_Grid = -1, 0
                if Day > last_print:
                    Scenario, _, Time_Grid = TimeGrid._index_alpha(clock, (Day - last_print).days)
                    # a print holds from the row it lands on, so a month is read on the first row
                    # of its reign, which a deal whose rows end inside the reign still reaches
                    if Time_Grid == 0:
                        Scenario = clock.searchsorted(clock[Scenario])
                resets.append([Time_Grid, Rel_Day, -1, Rel_Day, Rel_Day, Weight, Value, 0.0])
                offsets.append(Scenario)

        cash = []
        cashflow_reset_offsets = []
        # resets at different points in time
        time_resets = []
        time_scenario_offsets = []
        # resets per cashflow
        base_resets = []
        base_scenario_offsets = []
        final_resets = []
        final_scenario_offsets = []

        for cashflow in sorted(cashflows['Items'], key=lambda x: x['Payment_Date']):
            if cashflow['Payment_Date'] >= base_date and (
                    (cashflow['Payment_Date'] >= settlement_date) if settlement_date else True):
                Pay_Date = (cashflow['Payment_Date'] - base_date).days
                Accrual_Start_Date = (cashflow['Accrual_Start_Date'] - base_date).days \
                    if cashflow.get('Accrual_Start_Date') else Pay_Date
                Accrual_End_Date = (cashflow['Accrual_End_Date'] - base_date).days \
                    if cashflow.get('Accrual_End_Date') else Pay_Date
                base_reference_date = cashflow.get('Base_Reference_Date') \
                    if cashflow.get('Base_Reference_Date') else base_date
                final_reference_date = cashflow.get('Final_Reference_Date') \
                    if cashflow.get('Final_Reference_Date') else base_date

                cash.append([Accrual_Start_Date, Accrual_End_Date, Pay_Date, cashflow['Accrual_Year_Fraction'],
                             position * cashflow['Notional'], cashflow['Rate_Multiplier'], cashflow['Yield'].amount,
                             0.0,
                             0.0])

                # attach the stated base and final reference levels to the cashflow, and whether each
                # is stated: one that is not is read off its reference date's resets below
                base_value, final_value = cashflow['Base_Reference_Value'], cashflow['Final_Reference_Value']
                cashflow_reset_offsets.append(
                    [base_value or 0.0, final_value or 0.0,
                     Pay_Date if settlement_date is None else -(settlement_date - base_date).days,
                     float(bool(base_value)), float(bool(final_value))])

                index_reference(base_reference_date, base_resets, base_scenario_offsets)
                index_reference(final_reference_date, final_resets, final_scenario_offsets)

        # the pricer splits each row's references at its last print, so those not printed by the base
        # date come in date order, cashflow by cashflow - a level stated with no date reads the base
        # date's
        printed = (last_print - base_date).days
        if any(np.diff(np.maximum([reset[1] for reset in references[::2 if interpolated else 1]],
                                  printed)).min(initial=0) < 0 for references in (base_resets, final_resets)):
            raise UnpriceableSchedule('Index references fall before an earlier cashflow\'s: state each '
                                      'Base_ and Final_Reference_Date, the level beside it')

        # set the cashflows
        indexed = cls(sorted(cash), cashflow_reset_offsets)
        # check if the paydays are still sorted
        if (indexed.schedule[:, CASHFLOW_INDEX_Pay_Day] != sorted(indexed.schedule[:, CASHFLOW_INDEX_Pay_Day])).any():
            logging.error("Cashflow Pay Day not in sorted order - check accrual dates")

        mtm_grid = time_grid.time_grid[:, TIME_GRID_MTM]
        for last_published_date in index_rate.get_last_publication_dates(base_date, mtm_grid):
            # calc the number of days since last published date to the base date
            Rel_Day = (last_published_date - base_date).days
            Value = index_rate.get_reference_value(last_published_date) if last_published_date <= last_print else 0.0

            time_resets.append([0.0, Rel_Day, Rel_Day, Rel_Day, -1, 1.0, Value, 0.0])
            time_scenario_offsets.append(0)

        indexed.set_resets(time_resets, time_scenario_offsets)

        return indexed, TensorResets(base_resets, base_scenario_offsets), TensorResets(
            final_resets, final_scenario_offsets)

    @classmethod
    def float(cls, reference_date, time_grid, position, cashflows, reference=None):
        """Floating cashflows from a data source.

        `reference` is the deal's own, here for the refusal below: a reset with a zero-length rate
        window is refused BY NAME, and a refusal that cannot say which deal it is about is one a desk
        cannot act on.
        """

        def row(cashflow):
            if cashflow['Payment_Date'] < reference_date:
                return None
            # potential FX resets
            fx_reset_date = (cashflow.get('FX_Reset_Date') - reference_date).days \
                if cashflow.get('FX_Reset_Date') else 0.0
            fx_reset_val = cashflow.get('Known_FX_Rate', 0.0)
            return [(cashflow['Accrual_Start_Date'] - reference_date).days,
                    (cashflow['Accrual_End_Date'] - reference_date).days,
                    (cashflow['Payment_Date'] - reference_date).days,
                    cashflow['Accrual_Year_Fraction'], position * cashflow['Notional'],
                    position * cashflow.get('Fixed_Amount', 0.0), cashflow['Margin'].amount,
                    fx_reset_date, fx_reset_val]

        unstated_rows = set()
        reset_cursor = 0

        def resets(cashflow):
            nonlocal reset_cursor
            r = []
            for reset in cashflow['Resets']:
                # A DEGENERATE RATE WINDOW IS REFUSED, not derived: the rate tenor is a quantity the
                # author did not state and no rule recovers - the accrual window is the period's,
                # not the rate's - so widening one would be a number nobody quoted
                if reset[2] == reset[1]:
                    raise UnpriceableSchedule(
                        '{}: the reset fixing {:%Y-%m-%d} on the cashflow paying {:%Y-%m-%d} has a '
                        'rate window that starts and ends on {:%Y-%m-%d}. A zero-length window has '
                        'no forward rate to read and the schedule states no tenor to widen it to. '
                        'Author the reset\'s rate end date after its rate start (the accrual end '
                        'is the usual one), or drop the reset.'.format(
                            reference or 'this CashflowListDeal', reset[0],
                            cashflow['Payment_Date'], reset[1]))

                # create the reset vector
                Reset_Day = (reset[0] - reference_date).days
                Start_Day = (reset[1] - reference_date).days
                End_Day = (reset[2] - reference_date).days
                Accrual = reset[3]
                Weight = 1.0 / len(cashflow['Resets'])
                Time_Grid, Scenario = time_grid.get_scenario_offset(Reset_Day)
                # a reset reads its row's rate once behind the base date, or on it where the row's
                # Use_Known_Rate (its next-to-last column) says Yes
                known = Reset_Day < 0 or Reset_Day == 0 and reset[-2] == 'Yes'
                if known and reset[-1] is None:
                    unstated_reset(reference, reset[0])
                    unstated_rows.add(reset_cursor)
                reset_cursor += 1
                r.append(([Time_Grid, Reset_Day, -1, Start_Day, End_Day, Weight,
                           getattr(reset[-1], 'amount', 0.0) if known else 0.0, Accrual],
                          -1 if known else Scenario))
            return r

        built = cls.from_items(
            cashflows['Items'],
            lambda x: (x['Payment_Date'], x['Accrual_End_Date'], x['Accrual_Start_Date']),
            row, resets=resets)
        if built.Resets is not None:
            built.Resets.unstated = unstated_rows
        return built

    @classmethod
    def energy(cls, reference_date, time_grid, position, cashflows, reference, forwardsample,
               fxsample, calendars):
        """Floating/fixed cashflows from a data source under the energy model.
        TODO: allow an fxSample different from the forwardsample.
        """
        forward_calendar_bday = business_day(calendars, forwardsample.get_holiday_calendar(), 'B')

        def row(cashflow):
            if cashflow['Payment_Date'] < reference_date:
                return None
            return [(cashflow['Period_Start'] - reference_date).days,
                    (cashflow['Period_End'] - reference_date).days,
                    (cashflow['Payment_Date'] - reference_date).days, cashflow.get('Price_Multiplier', 1.0),
                    position * cashflow['Volume'], 0.0, cashflow.get('Fixed_Basis', 0.0), 0.0, 0.0]

        def resets(cashflow):
            r = []
            bunsiness_dates = pd.date_range(
                cashflow['Period_Start'], cashflow['Period_End'], freq=forward_calendar_bday)

            if forwardsample.get_sampling_convention() == 'ForwardPriceSampleDaily':
                # create daily samples
                reset_dates = bunsiness_dates

            elif forwardsample.get_sampling_convention() == 'ForwardPriceSampleBullet':
                # create one sample
                reset_dates = [bunsiness_dates[-1]]

            resets_in_excel_format = np.array([(x - reference.start_date).days for x in reset_dates])
            reference_date_excel = (reference_date - reference.start_date).days

            # retrieve the fixing dates from the reference curve and adding an offset
            fixing_dates = reference.get_fixings(resets_in_excel_format + forwardsample.param.get('Offset', 0))

            for reset_day, fixing_day in zip(resets_in_excel_format, fixing_dates):
                Reset_Day = reset_day - reference_date_excel
                Start_Day = reset_day
                End_Day = fixing_day
                Weight = 1.0 / len(reset_dates)
                Time_Grid, Scenario = time_grid.get_scenario_offset(Reset_Day)
                # only add a reset if its in the past
                r.append(([Time_Grid, Reset_Day, -1, Start_Day, End_Day, Weight,
                           cashflow['Realized_Average'] or 0.0,
                           cashflow['FX_Realized_Average'] or 0.0], Scenario))
            return r

        return cls.from_items(
            cashflows['Items'],
            lambda x: (x['Payment_Date'], x['Period_End'], x['Period_Start']), row, resets=resets)

    def bind(self, unit):
        """A cashflow's resets are part of it, so they bind with it."""
        if self.Resets is not None:
            self.Resets.bind(unit)
        return super(TensorCashFlows, self).bind(unit)

    def total_abs_nominal(self):
        """Summed |notional| across the schedule."""
        return float(np.abs(self.schedule[:, CASHFLOW_INDEX_Nominal]).sum())

    def get_par_swap_rate(self, base_date, ir_curve):
        """Used to calculate the par swap rate for these cashflows given an interest rate curve"""
        Dt = ir_curve.get_day_count_accrual(base_date, self.schedule[:, CASHFLOW_INDEX_Pay_Day])
        D = np.exp(-ir_curve.current_value(Dt) * Dt) * self.schedule[:, CASHFLOW_INDEX_Year_Frac]
        if self.Resets is not None:
            T = ir_curve.get_day_count_accrual(base_date, self.Resets.schedule[:, RESET_INDEX_End_Day])
            t = ir_curve.get_day_count_accrual(base_date, self.Resets.schedule[:, RESET_INDEX_Start_Day])
            a = self.Resets.schedule[:, RESET_INDEX_Accrual]
            r = np.expm1(ir_curve.current_value(T) * T - ir_curve.current_value(t) * t) / a
            return (D * r).sum() / D.sum(), D.sum()
        else:
            return D.sum()

    def insert_cashflow(self, cashflow):
        """Insert `cashflow`, holding no resets, before the first cashflow paying on or after its day."""
        self._compiling()
        at = np.searchsorted(self.schedule[:, CASHFLOW_INDEX_Pay_Day], cashflow[CASHFLOW_INDEX_Pay_Day])
        resets = self.offsets[at, 1] if at < len(self.offsets) else self.offsets[:, 0].sum()
        self.schedule = np.insert(self.schedule, at, cashflow, axis=0)
        self.offsets = np.insert(self.offsets, at, [0, resets, 1], axis=0)

    def pay(self, reference_date, flows, daycount_code):
        """Each `(day, amount)` of `flows` paid as a fixed amount: by the cashflow paying on its day,
        the first where several do, or by one of its own."""
        for day, amount in flows:
            paying = np.flatnonzero(self.schedule[:, CASHFLOW_INDEX_Pay_Day] == (day - reference_date).days)
            if paying.size:
                self._compiling()
                self.schedule[paying[0], CASHFLOW_INDEX_FixedAmt] += amount
            else:
                self.insert_cashflow(self.make_cashflow(reference_date, day, day, day, 0.0, daycount_code, amount, 0.0))

    def set_fixed_amount(self, rate):
        """sets the fixed amount to the rate provided"""
        self._compiling()
        self.schedule[:, CASHFLOW_INDEX_FixedAmt] = rate * self.schedule[:, CASHFLOW_INDEX_Nominal] * \
                                                    self.schedule[:, CASHFLOW_INDEX_Year_Frac]

    def add_maturity_accrual(self, reference_date, daycount_code):
        """Adjusts the last cashflow's daycount accrual fraction to include the maturity date"""
        self._compiling()
        last_cashflow = self.schedule[-1]
        last_cashflow[CASHFLOW_INDEX_Year_Frac] = DayCount.accrual(
            reference_date + pd.offsets.Day(last_cashflow[CASHFLOW_INDEX_End_Day]),
            last_cashflow[CASHFLOW_INDEX_End_Day] - last_cashflow[CASHFLOW_INDEX_Start_Day] + 1, daycount_code)

    def set_resets(self, schedule, offsets):
        self._compiling()
        self.Resets = TensorResets(schedule, offsets)

    def overwrite_rate(self, attribute_index, value):
        """
        Overwrites the strike/fixed_amount/float_rate defined in the cashflow schedule
        """
        self._compiling()
        for cashflow in self.schedule:
            cashflow[attribute_index] = value

    def set_future_fx_resets(self, max_time, time_grid):
        FXResets = []
        valid = (self.schedule[:, CASHFLOW_INDEX_FXResetDate] <= max_time) & (
                self.schedule[:, CASHFLOW_INDEX_FXResetDate] >= 0)
        for cashflow in self.schedule:
            Reset_Day = cashflow[CASHFLOW_INDEX_FXResetDate]
            Time_Grid, Scenario = time_grid.get_scenario_offset(Reset_Day)
            FXResets.append([Time_Grid, Reset_Day, Scenario])
        self.FXResets = np.array(FXResets)[valid]

    def add_mtm_payments(self, base_date, principal_exchange, effective_date, day_count):
        ''' MTM CCIRS's only need a zero marker for the nominal should the effective date be in the future '''
        if (principal_exchange in ['Start_Maturity', 'Start']) and base_date <= effective_date:
            dummy_cashflow = self.make_cashflow(
                base_date, base_date - pd.offsets.Day(1), effective_date,
                effective_date, 0.0, DayCount.code(day_count), 0.0, 0.0)
            self.insert_cashflow(dummy_cashflow)

    def add_fixed_payments(self, base_date, principal_exchange, effective_date, day_count, principal):
        ''' Regular CCIRS's might need to exchange principle at the start and end '''
        if (principal_exchange in ['Start_Maturity', 'Start']) and base_date <= effective_date:
            self.insert_cashflow(
                self.make_cashflow(base_date, effective_date, effective_date, effective_date,
                                   0.0, DayCount.code(day_count), -principal, 0.0))

        if principal_exchange in ['Start_Maturity', 'Maturity']:
            self._compiling()
            self.schedule[-1][CASHFLOW_INDEX_FixedAmt] = principal

    def get_cashflow_start_index(self, time_grid, field_index=CASHFLOW_INDEX_Pay_Day, last_payment=None):
        """Read the start index (relative to the time_grid) of each cashflow"""
        t_grid = time_grid[:, TIME_GRID_MTM]
        if last_payment:
            t_grid = time_grid[:, TIME_GRID_MTM].copy()
            t_grid[t_grid > last_payment] = self.schedule[:, CASHFLOW_INDEX_Pay_Day].max() + 1
        return np.searchsorted(self.schedule[:, field_index], t_grid).astype(np.int64)

    def compress_no_compounding(self, groupsize, check_resets=True):
        '''Approximate many resets by fewer groups, or return the cashflows unchanged.

        :param groupsize: -1 keeps every reset and only regroups them; otherwise sample this many
            groups per cashflow
        :param check_resets: require every reset to be in the future
        '''
        cash_pmts, cash_index, cash_counts = np.unique(
            self.schedule[:, CASHFLOW_INDEX_Pay_Day], return_index=True, return_counts=True)

        if (self.offsets[:, 0] == 1).all():
            if (cash_counts > abs(groupsize)).any():
                # can compress
                cash, cashflow_reset_offsets = [], []
                all_resets, reset_scenario_offsets = [], []
                for pay_day, index, num_cf in zip(*[cash_pmts, cash_index, cash_counts]):
                    cashflow_schedule = self.schedule[index:index + num_cf]
                    cashflow_offsets = self.offsets[index:index + num_cf]
                    reset_offset = self.offsets[index:index + num_cf, 1]
                    nominals = np.unique(cashflow_schedule[:, CASHFLOW_INDEX_Nominal])
                    margins = np.unique(cashflow_schedule[:, CASHFLOW_INDEX_FloatMargin])

                    if groupsize == -1 and nominals.size == 1 and margins.size == 1:
                        # we can compress this
                        cash.append(
                            [cashflow_schedule[0, CASHFLOW_INDEX_Start_Day],
                             cashflow_schedule[-1, CASHFLOW_INDEX_End_Day],
                             pay_day,
                             cashflow_schedule[:, CASHFLOW_INDEX_Year_Frac].sum(),
                             cashflow_schedule[:, CASHFLOW_INDEX_Nominal].mean(),
                             cashflow_schedule[:, CASHFLOW_INDEX_FixedAmt].sum(),
                             cashflow_schedule[:, CASHFLOW_INDEX_FloatMargin].mean(),
                             cashflow_schedule[0, CASHFLOW_INDEX_FXResetDate],
                             cashflow_schedule[0, CASHFLOW_INDEX_FXResetValue]])

                        cashflow_reset_offsets.append([num_cf, index, 1])
                        all_resets.extend(self.Resets[reset_offset].tolist())
                        reset_scenario_offsets.extend(self.Resets.offsets[reset_offset].tolist())

                    elif nominals.size <= groupsize and margins.size <= groupsize and (check_resets and not (
                            self.Resets[reset_offset, RESET_INDEX_Scenario] < 0).any() or not check_resets):
                        # we can compress this
                        for cash_group, ofs_group in zip(*map(
                                lambda x: np.array_split(x, groupsize), [cashflow_schedule, cashflow_offsets])):
                            cash.append(
                                [cash_group[0, CASHFLOW_INDEX_Start_Day],
                                 cash_group[-1, CASHFLOW_INDEX_End_Day],
                                 pay_day,
                                 cash_group[:, CASHFLOW_INDEX_Year_Frac].sum(),
                                 # not strictly correct - need to break this up - TODO
                                 cash_group[:, CASHFLOW_INDEX_Nominal].mean(),
                                 cash_group[:, CASHFLOW_INDEX_FixedAmt].sum(),
                                 # not strictly correct - need to break this up - TODO
                                 cash_group[:, CASHFLOW_INDEX_FloatMargin].mean(),
                                 cash_group[0, CASHFLOW_INDEX_FXResetDate],
                                 cash_group[0, CASHFLOW_INDEX_FXResetValue]])

                            reset_index = ofs_group[ofs_group[:, 1].size // 2, 1]
                            cashflow_reset_offsets.append([1, len(all_resets), 0])
                            reset_scenario_offsets.append(self.Resets.offsets[reset_index])
                            all_resets.append(self.Resets[reset_index].tolist())

                    else:
                        # copy as is
                        cash.extend(cashflow_schedule.tolist())
                        all_resets.extend(self.Resets[reset_offset].tolist())
                        reset_scenario_offsets.extend(self.Resets.offsets[reset_offset].tolist())
                        cashflow_reset_offsets.extend(self.offsets[index:index + num_cf].tolist())

                approx_cashflows = TensorCashFlows(cash, cashflow_reset_offsets)
                approx_cashflows.set_resets(all_resets, reset_scenario_offsets)
                if len(self.Resets) == len(approx_cashflows.Resets):
                    logging.warning('Cashflows rebased from {} resets'.format(len(self.Resets)))
                else:
                    logging.warning('Cashflows reduced from {} resets to {} resets'.format(
                        len(self.Resets), len(approx_cashflows.Resets)))
                return approx_cashflows

        return self


class CurveTensor(object):
    '''A view into the simulation grid: a curve carries tenor points per timepoint per scenario, and
    this indexes that grid while keeping track of the indices and any non-linear interpolation.
    Used directly by TensorBlock.
    '''

    @staticmethod
    def split_tensor(tensor, counts):
        return torch.split(tensor, tuple(counts)) if tensor.shape[0] == counts.sum() else [tensor] * counts.size

    @staticmethod
    def split_array(array, counts):
        """`split_tensor` on the numpy side — keeps a CurveTensor's CPU scenario indices in step with its
        device ones, so a per-deal slice re-derives its row routing without a device sync."""
        return np.split(array, counts.cumsum()[:-1]) if array.shape[0] == counts.sum() \
            else [array] * counts.size

    def __init__(self, interp_obj, index, alpha, np_index=None):
        self.interp_obj = interp_obj
        self.np_index = index if isinstance(index, np.ndarray) else np_index
        self.index = torch.tensor(
            index, dtype=torch.int64, device=interp_obj.tensor.device) if isinstance(index, np.ndarray) else index
        # SCENARIO ROWS, not a flattened (row, tenor) offset: the strategy owns that flattening,
        # a tenor SEGMENT having its own stride
        if alpha is not None:
            self.alpha = self.interp_obj.tensor.new(alpha) if isinstance(alpha, np.ndarray) else alpha
            self.index_next = (self.index + 1).clamp(0, self.interp_obj.shape[0] - 1)
        else:
            self.alpha = self.index_next = None
        # A curve every one of whose rows is row 0 (a static factor, or a stochastic one gathered
        # only at the base date) skips the flattening add. Decided off the NUMPY indices, so asking
        # costs no device sync.
        self.rows = None if not self.np_index.any() and self.alpha is None else self.index
        # Which of the source's row blocks owns each row this gather reads — also off the CPU-side
        # indices, once per CurveTensor rather than per gather. A leaf answers with its whole grid.
        self.route = self.interp_obj.route(self.np_index, self.alpha is not None)

    def interp_value(self):
        return self.interp_obj.gather_rows(self.index, self.index_next, self.alpha, self.route)

    def split(self, counts):
        sub_alpha = CurveTensor.split_tensor(self.alpha, counts) if self.alpha is not None else [None] * counts.size
        sub_index = CurveTensor.split_tensor(self.index, counts)
        return [CurveTensor(self.interp_obj, sub_index, sub_alpha, np_index=sub_np)
                for sub_index, sub_alpha, sub_np in
                zip(sub_index, sub_alpha, CurveTensor.split_array(self.np_index, counts))]

    def interpolate_risk_neutral(self, curve_component, points, time_grid, time_multiplier):
        t = time_grid[:, 1].reshape(-1, 1)
        T = points + t
        return self.interpolate_curve(
            curve_component, T, time_multiplier) - self.interpolate_curve(
            curve_component, t, time_multiplier)

    def interpolate_curve(self, curve_component, points, time_factor):
        # our tensor object
        tensor = self.interp_obj.indexed_tensor
        # check the points being queried
        time_size, point_size = points.shape

        if point_size > 0:
            curve_tenor = curve_component[FACTOR_INDEX_Tenor_Index]
            tenor_points_in_years, i1, i2, a = curve_tenor.read_index(
                curve_component[FACTOR_INDEX_Daycount], points, tensor)

            if isinstance(curve_tenor.type, str):
                tenor_data = (curve_tenor.type, curve_tenor.min, curve_tenor.max)
            else:
                split_tenor = curve_tenor.tenor[curve_tenor.type[0][1]]
                tenor_data = (curve_tenor.type, (curve_tenor.min, split_tenor),
                              (split_tenor, curve_tenor.max))

            return self.interp_obj.eval(
                tenor_data, self.rows, self.index_next, self.alpha, i1, i2, a.unsqueeze(dim=-1),
                tenor_points_in_years, time_factor, route=self.route)
        else:
            # return a null tensor
            return tensor.new_zeros([time_size, 0, tensor.shape[-1]])


class TensorBlock(object):
    def __init__(self, code, tensors: List[CurveTensor], time_grid: np.ndarray):
        self.code = code
        self.time_grid = time_grid
        self.curve_tensors = tensors
        self.local_cache = {}

    def split_counts(self, counts, shared):

        key_code = ('tensorblock', tuple([x[:2] for x in self.code]),
                    tuple(self.time_grid[:, TIME_GRID_MTM]),
                    tuple(counts))

        if key_code not in shared.t_Buffer:
            rate_tensor = zip(*[sub_tensor.split(counts) for sub_tensor in self.curve_tensors])
            time_block = np.split(self.time_grid, counts.cumsum())
            shared.t_Buffer[key_code] = [TensorBlock(self.code, tensor, time_t)
                                         for tensor, time_t in zip(rate_tensor, time_block)]

        return shared.t_Buffer[key_code]

    def gather_weighted_curve(self, shared, end_points,
                              start_points=None, multiply_by_time=True):

        # @torch.jit.script
        def calc_curve(time_multiplier, points):
            temp_curve = None
            for curve_tensor, curve_component in zip(self.curve_tensors, self.code):
                # a static curve rolls to its base-date forward; one keyed by date is that already
                if not curve_component[FACTOR_INDEX_Stoch] and shared.riskneutral and not \
                        curve_component[FACTOR_INDEX_Tenor_Index].absolute:
                    scaled_val = curve_tensor.interpolate_risk_neutral(
                        curve_component, points, self.time_grid, time_multiplier)
                else:
                    scaled_val = curve_tensor.interpolate_curve(curve_component, points, time_multiplier)

                if temp_curve is None:
                    temp_curve = scaled_val
                else:
                    temp_curve += scaled_val

            return temp_curve

        local_cache_key = (end_points.shape, end_points.tobytes(),
                           (start_points.shape, start_points.tobytes()) if start_points is not None else None,
                           multiply_by_time)

        if local_cache_key not in self.local_cache:

            curve_points = calc_curve(1 if multiply_by_time else 0, end_points)

            if start_points is not None:
                curve_points -= calc_curve(1 if multiply_by_time else 0, start_points)
            self.local_cache[local_cache_key] = curve_points

        return self.local_cache[local_cache_key]

    def reduce_deflate(self, delta_scen_t, time_points, shared):
        DtT = torch.exp(-torch.squeeze(self.gather_weighted_curve(shared, delta_scen_t)).cumsum(dim=0))
        # we need the index just prior - note this needs to be checked in the calling code
        indices = self.time_grid[:, TIME_GRID_MTM].searchsorted(time_points) - 1
        return {t: DtT[index] for t, index in zip(time_points, indices)}


class DerivedForwardCurve(object):
    '''A forward curve rebuilt from simulated components, F(t,T) = S(t) exp(c(T)(T-t) + r(t,T)(T-t)):
    S a spot tensor (time, batch), c a carry TensorBlock at absolute (excel date) tenors, r a
    repo/funding TensorBlock at relative year tenors. `t_excel` maps each time row to its excel date
    offset, so gathers take the same absolute-date end_points a ForwardPrice factor does. Duck-types
    the TensorBlock surface curve pricing uses. F(t,t) = S(t) exactly.
    '''

    def __init__(self, spot, carry, repo, t_excel, time_grid):
        self.spot = spot
        self.carry = carry
        self.repo = repo
        self.t_excel = t_excel
        self.time_grid = time_grid

    def split_counts(self, counts, shared):
        cum_counts = counts.cumsum()
        return [DerivedForwardCurve(*sub_block) for sub_block in zip(
            torch.split(self.spot, tuple(counts)),
            self.carry.split_counts(counts, shared), self.repo.split_counts(counts, shared),
            np.split(self.t_excel, cum_counts), np.split(self.time_grid, cum_counts))]

    def gather_weighted_curve(self, shared, end_points, start_points=None, multiply_by_time=False):
        tenor_in_days = end_points - self.t_excel.reshape(-1, 1)
        cost_of_carry = self.carry.gather_weighted_curve(
            shared, end_points, multiply_by_time=False) * self.spot.new_tensor(
            tenor_in_days / DayCount.DAYS_IN_YEAR).unsqueeze(-1) + \
                        self.repo.gather_weighted_curve(shared, tenor_in_days)
        return self.spot.unsqueeze(1) * torch.exp(cost_of_carry)


# date generation utils

def excel_days(index):
    """An archive index as integer Excel day numbers: the framework's own index (`Config` numbers the
    archive in Excel days) as it stands, a `DatetimeIndex` converted."""
    return np.asarray((index - excel_offset).days if isinstance(index, pd.DatetimeIndex) else index,
                      dtype=np.int64)


def adjust_date(bus_day, method, date):
    """`date` rolled onto a business day of `bus_day` by `method`, a business-day convention by name:
    a `Modified_` one rolls the other way where its roll leaves the month, and `None` or no calendar
    leaves the date."""
    if not bus_day or method == 'None':
        return date
    forward = method.endswith('Following')
    rolled = bus_day.rollforward(date) if forward else bus_day.rollback(date)
    if method.startswith('Modified') and rolled.month != date.month:
        return bus_day.rollback(date) if forward else bus_day.rollforward(date)
    return rolled


def generate_dates_backward(end_date, start_date, date_offset, bus_day=None, clip=True, method='Following'):
    i, new_date = 1, end_date
    dates = [adjust_date(bus_day, method, new_date)]
    date_kwds = date_offset.kwds.items()
    while new_date > start_date:
        period = pd.DateOffset(**{k: i * v for k, v in date_kwds})
        new_date = max(start_date, end_date - period) if clip else end_date - period
        dates.append(adjust_date(bus_day, method, new_date))
        i += 1
    dates.reverse()
    return pd.DatetimeIndex(dates)


def generate_dates_forward(end_date, start_date, date_offset, bus_day=None, clip=True, method='Following'):
    i, new_date = 1, start_date
    dates = [adjust_date(bus_day, method, new_date)]
    date_kwds = date_offset.kwds.items()
    while new_date < end_date:
        period = pd.DateOffset(**{k: i * v for k, v in date_kwds})
        new_date = min(end_date, start_date + period) if clip else start_date + period
        dates.append(adjust_date(bus_day, method, new_date))
        i += 1
    return pd.DatetimeIndex(dates)


def coupon_dates(end_date, start_date, date_offset, bus_day=None, first=None, penultimate=None,
                 method='Modified_Following', forward=False):
    """A leg's accrual dates, rolled on `bus_day` by `method`: backward from `penultimate` (the end
    where None) to `first` (the start where None), or forward from `first` (the start where None)
    where it alone is stated or `forward` is, a stated stub date being one of the dates."""
    if not penultimate and (first or forward):
        dates = generate_dates_forward(end_date, first or start_date, date_offset, bus_day, method=method)
    else:
        dates = generate_dates_backward(penultimate or end_date, first or start_date, date_offset,
                                        bus_day, method=method)
    return pd.DatetimeIndex([adjust_date(bus_day, method, start_date)] * bool(first) + list(dates) +
                            [adjust_date(bus_day, method, end_date)] * bool(penultimate))


def cds_dates(base, num_months):
    """The standard quarterly CDS dates strictly after `base`, the 20th of March, June, September
    and December, out to `num_months` beyond it."""
    months = pd.DateOffset(months=3)
    first = pd.Timestamp(year=base.year, month=base.month, day=20) + pd.DateOffset(
        months=(3 - base.month % 3) % 3)
    if first <= base:
        first += months
    res = [first]
    while res[-1] < base + pd.DateOffset(months=num_months):
        res.append(res[-1] + months)
    return res


def calc_cds_rates(R, survival, discount, base_date, CDS_tenors, all_factors, bump=0.01 * 0.01):
    """The par CDS rate per tenor off the survival and discount curves, under the ISDA standard
    model - piecewise-constant hazard and forward rates, standard quarterly coupons, accrual on
    default, the accrued since the last standard date subtracted - and with `bump` the log-survival
    curve each tenor's rate bumped ALONE implies: the hazard rate shifted over that tenor's
    segment and carried beyond it, every later segment re-solved so its own rate holds."""

    def calc_par_cds(S_vals, cds_tenor):
        h = (S_vals[1:] - S_vals[:-1]) / (S_ti[1:] - S_ti[:-1])
        S = np.exp(-S_vals)
        F = D * S
        V_prot = ((F[:-1] - F[1:]) * h) / (h + f)

        cds_pay_dates = cds_dates(base_date, int(cds_tenor * 12))
        # the accrual start of the first coupon is the standard date before it
        cds_pay_dates.insert(0, cds_pay_dates[0] - pd.DateOffset(months=3))
        tau = np.array([survival[FACTOR_INDEX_Daycount]((x - base_date).days) for x in cds_pay_dates])
        alpha = tau[1:] - tau[:-1]
        n = S_ti.searchsorted(tau[1:])
        v_fee = tau[0]
        prev_n = 0

        for alpha_j, prev_tau, n_j in zip(alpha, tau[:-1], n):
            sub_i = slice(prev_n, n_j)
            sub_i_p1 = slice(prev_n + 1, n_j + 1)
            h_plus_f = h[sub_i] + f[sub_i]
            A_j = ((1 + h_plus_f * (S_ti[sub_i] - prev_tau)) * F[sub_i] - (
                    1 + h_plus_f * (S_ti[sub_i_p1] - prev_tau)) * F[sub_i_p1]) * h[sub_i] / h_plus_f ** 2
            v_fee += alpha_j * D[n_j] * S[n_j] + A_j.sum()
            prev_n = n_j

        v_prot = (1.0 - R) * V_prot[:n_j].sum()
        return v_prot / v_fee, n[-1]

    def shifted(S_vals, delta, start, end):
        """`S_vals` with its hazard rate shifted by `delta` between knots `start` and `end`, the
        shift carried whole beyond `end`."""
        return S_vals + delta * np.clip(S_ti - S_ti[start], 0.0, S_ti[end] - S_ti[start])

    def bootstrapped(targets):
        """The curve whose par rates are `targets`, one root per tenor's segment on the curve the
        earlier segments made."""
        S_vals, start = S_vals_0, 0
        for tenor, (_, end) in CDS_rates.items():
            delta = scipy.optimize.brentq(
                lambda x: calc_par_cds(shifted(S_vals, x, start, end), tenor)[0] - targets[tenor],
                -0.1, 0.1)
            S_vals, start = shifted(S_vals, delta, start, end), end
        return S_vals

    max_cds_dates = cds_dates(base_date, int(max(CDS_tenors) * 12))
    time_to_add = [survival[FACTOR_INDEX_Daycount]((x - base_date).days) for x in max_cds_dates]

    S_proc = all_factors[survival[FACTOR_INDEX_Offset]]
    D_proc = all_factors[discount[FACTOR_INDEX_Offset]]
    S_factor, D_factor = getattr(S_proc, 'factor', S_proc), getattr(D_proc, 'factor', D_proc)

    # calculate the piecewise hazard rate, forward rate and survival and discount curves
    S_ti = np.union1d(S_factor.get_tenor(), time_to_add)
    D_vals = D_factor.current_value(S_ti) * S_ti
    f = (D_vals[1:] - D_vals[:-1]) / (S_ti[1:] - S_ti[:-1])
    D = np.exp(-D_vals)

    S_vals_0 = S_factor.current_value(S_ti)
    CDS_rates = {tenor: calc_par_cds(S_vals_0, tenor) for tenor in sorted(CDS_tenors)}
    par = {k: v[0] for k, v in CDS_rates.items()}
    if not bump:
        return par
    S_j = [S_vals_0] + [bootstrapped({k: v + bump * (k == tenor) for k, v in par.items()})
                        for tenor in CDS_rates]
    return par, S_ti, S_j


def bars_touched(bars, level, barrier_up):
    """Whether a continuously-monitored level was touched over a daily `(low, high)` bar series.

    A bar BRACKETS every intraday print of its day, so the verdict is exact without the prints:
    `Up` touches iff any high reaches the level, `Down` iff any low reaches it. Touching IS
    crossing - the inequalities are weak, and an exact-touch day is a hit.

    Pure and source-free. WHERE THE BARS COME FROM - hydrating `(index, date, source)` facts from
    the log or the market data - is spine increment 4's, not this function's.
    """
    for low, high in bars:
        if low > high:
            raise UnpriceableSchedule(
                'a daily bar has low {:g} above high {:g}, which brackets nothing - a bar is the '
                'range every print of its day fell inside'.format(low, high))
        if (high >= level) if barrier_up else (low <= level):
            return True
    return False


def closed_over(edges, start):
    """`start` and everything `edges` reaches from it."""
    covered, pending = set(start), list(start)
    while pending:
        for reached in edges.get(pending.pop(), ()):
            if reached not in covered:
                covered.add(reached)
                pending.append(reached)
    return covered


def vertex_weights(tenor, vertices):
    """`[(label, weight)]` - `tenor`, in years of 365 days, split linearly between the two of the
    `(label, years)` `vertices` either side of it, wholly onto the end one beyond either end: a
    vertex's weight over every tenor is its tent."""
    labels, points = zip(*vertices)
    upper = int(np.searchsorted(points, tenor))
    if upper in (0, len(points)):
        return [(labels[min(upper, len(points) - 1)], 1.0)]
    weight = (points[upper] - tenor) / (points[upper] - points[upper - 1])
    return [(label, share) for label, share in ((labels[upper - 1], weight),
                                                (labels[upper], 1.0 - weight)) if share]


class CapturedErrors(logging.Handler):
    """What the engine has to say for itself on this thread while it runs - a bootstrap reporting
    a family that could not run, a run skipping a deal - the ERROR channel on the root logger,
    captured and nothing else, each sentence with the logger's name, which a run sets to the deal
    it is at.

    IT CAPTURES ITS OWN THREAD AND NOTHING ELSE. The root logger is every thread's - a queued
    `/book/price` logging a CRITICAL inside a tick's window turned a good tick into
    `written: False` with a foreign run's message as the reason. `record.thread` against the
    constructing thread's ident is the whole filter, so single-threaded behaviour is byte-identical.
    A `with` block holds it on the root logger for the block's span; `withheld`, every record its
    thread logs on the root logger in that span reaches no other handler, so a read logs nothing.
    """

    def __init__(self, withheld=False):
        super().__init__(level=logging.ERROR)
        self.said, self.withheld = [], withheld
        self.thread = threading.get_ident()

    @property
    def messages(self):
        return [message for _, message in self.said]

    def emit(self, record):
        if record.thread == self.thread:
            self.said.append((record.name, record.getMessage()))

    def foreign(self, record):
        """Whether `record` is another thread's: the root logger's filter while `withheld`, which
        captures this thread's ERROR records on their way out."""
        if record.levelno >= self.level:
            self.emit(record)
        return record.thread != self.thread

    def __enter__(self):
        logging.getLogger().addHandler(self)
        if self.withheld:
            logging.getLogger().addFilter(self.foreign)
        return self

    def __exit__(self, *raised):
        logging.getLogger().removeHandler(self)
        logging.getLogger().removeFilter(self.foreign)


def run_whole(run_job):
    """`run_job()`'s answer, or a refusal naming what the run skipped: a run whose `Stats` count
    anything under a name ending `Skipped` priced part of its book, and a part is never answered
    as the book. The refusal carries the counts and what the run said at ERROR on this thread, and
    is raised from the price factor what it could not value wanted (`missing_among`)."""
    with CapturedErrors() as captured:
        answer = run_job()
    skipped = ', '.join('{} {}'.format(count, name) for name, count in sorted(
        answer[1].get('Stats', {}).items()) if name.endswith('Skipped'))
    if skipped:
        raise UnpriceableSchedule('the run skipped what it could not price ({}): {}'.format(
            skipped, '; '.join(dict.fromkeys(captured.messages)))) from missing_among(
            getattr(answer[0], 'unpriced', ()))
    return answer


# Math Type stuff

def hermite_interpolation(tenors, rates):
    def calc_ri(t, r):
        r_i = ((np.diff(r[:-1]) * np.diff(t[1:])) / np.diff(t[:-1]) +
               (np.diff(r[1:]) * np.diff(t[:-1])) / np.diff(t[1:])) / (t[2:] - t[:-2])
        r_1 = (((r[1] - r[0]) * (t[2] + t[1] - 2.0 * t[0])) / (t[1] - t[0]) -
               (r[2] - r[1]) * (t[1] - t[0]) / (t[2] - t[1])) / (t[2] - t[0])
        r_n = -1.0 / (t[-1] - t[-3]) * ((r[-2] - r[-3]) * (t[-1] - t[-2]) / (t[-2] - t[-3]) -
                                        (r[-1] - r[-2]) * (2.0 * t[-1] - t[-2] - t[-3]) / (t[-1] - t[-2]))
        return np.append(np.append(r_1, r_i), r_n)

    def calc_gi(t, r, ri):
        return np.append(np.diff(t), 0.0) * ri - np.append(np.diff(r), 0.0)

    def calc_ci(t, r, ri):
        return np.append(2.0 * np.diff(r) - np.diff(t) * (ri[:-1] + ri[1:]), 0.0)

    ri = calc_ri(tenors, rates)
    gi = calc_gi(tenors, rates, ri)
    ci = calc_ci(tenors, rates, ri)
    return gi, ci


# @torch.jit.script
def norm_cdf(x):
    return 0.5 * (torch.erfc(x * -0.7071067811865475))


def scaled_norm_cdf(log_scale, x):
    """``exp(log_scale) * norm_cdf(x)``, added in logs and exponentiated once: a scale that
    overflows against a tail that underflows is their finite product."""
    return torch.exp(log_scale + torch.special.log_ndtr(x))


def norm_pdf(x):
    return 0.3989422804014327 * torch.exp(-0.5 * x * x)


def norm_icdf(x):
    return 1.4142135623730951 * torch.erfinv(2.0 * x - 1.0)


#: the twenty-point Gauss-Legendre rule, ten positive nodes each read at +x and -x
BVN_GAUSS = (
    (0.993128599185095, 0.96397192727791381, 0.91223442825132595, 0.83911697182221878,
     0.7463319064601508, 0.63605368072651502, 0.51086700195082713, 0.37370608871541955,
     0.22778585114164507, 0.076526521133497338),
    (0.017614007139150893, 0.040601429800386446, 0.06267204833410879, 0.083276741576704713,
     0.10193011981724071, 0.11819453196151861, 0.13168863844917689, 0.1420961093183824,
     0.14917298647260424, 0.15275338713072628))


def _bivn_genz(P, Q, rho):
    """The value alone, by Genz's algorithm; called with no tape, so the nodes are never kept."""
    h, k, r = torch.broadcast_tensors(-P, -Q, rho)
    node = torch.tensor(BVN_GAUSS[0], dtype=h.dtype, device=h.device)
    node = torch.cat([1.0 - node, 1.0 + node])
    weight = torch.tensor(BVN_GAUSS[1], dtype=h.dtype, device=h.device).repeat(2)
    hk = h * k

    # |rho| < 0.925: integrate the density over the polar angle out to arcsin(rho)
    asr = torch.asin(r.clamp(-0.925, 0.925))
    sn = torch.sin(0.5 * asr.unsqueeze(-1) * node)
    polar = torch.exp((sn * hk.unsqueeze(-1) - (0.5 * (h * h + k * k)).unsqueeze(-1))
                      / (1.0 - sn * sn)) @ weight
    polar = polar * asr / 12.566370614359172 + norm_cdf(-h) * norm_cdf(-k)

    # |rho| >= 0.925: a negative correlation is reflected, then the singular part of the same
    # integral is taken analytically and its fifth-order remainder over the same nodes. Every
    # exponent is clamped where its term is dropped, so no inf reaches the backward.
    sign = 1.0 - 2.0 * (r < 0).to(h.dtype)
    kt, hkt = sign * k, sign * hk
    var = ((1.0 - r) * (1.0 + r)).clamp(min=torch.finfo(h.dtype).eps)
    a, b = torch.sqrt(var), (h - kt).abs()
    bs = b * b
    c, d = (4.0 - hkt) / 8.0, (12.0 - hkt) / 16.0
    asr = -0.5 * (bs / var + hkt)
    tail = torch.where(asr > -100.0, a * torch.exp(asr.clamp(min=-100.0)) * (
            1.0 - c * (bs - var) * (1.0 - 0.2 * d * bs) / 3.0 + 0.2 * c * d * var * var), 0.0)
    tail = tail - torch.where(-hkt < 100.0, 2.5066282746310002 * b * norm_cdf(-b / a) * (
            1.0 - c * bs * (1.0 - 0.2 * d * bs) / 3.0) * torch.exp(-0.5 * hkt.clamp(min=-100.0)), 0.0)
    xs = 0.25 * var.unsqueeze(-1) * (node * node)
    rs = torch.sqrt(1.0 - xs)
    asr = -0.5 * (bs.unsqueeze(-1) / xs + hkt.unsqueeze(-1))
    quad = torch.exp(asr.clamp(min=-100.0)) * (
            torch.exp((-0.5 * hkt.unsqueeze(-1) * (1.0 - rs) / (1.0 + rs)).clamp(max=100.0)) / rs
            - (1.0 + c.unsqueeze(-1) * xs * (1.0 + d.unsqueeze(-1) * xs)))
    tail = -(tail + 0.5 * a * (torch.where(asr > -100.0, quad, 0.0) @ weight)) / 6.283185307179586
    lim = norm_cdf(kt) - norm_cdf(h)
    tail = torch.where(r > 0.0, tail + norm_cdf(-torch.maximum(h, kt)),
                       0.5 * (lim + lim.abs()) - tail)
    return torch.where(r.abs() < 0.925, polar, tail)


class _BivN(torch.autograd.Function):
    """Genz's value with its derivatives in closed form, spelled in differentiable ops so that a
    second derivative still goes through."""

    @staticmethod
    def forward(ctx, P, Q, rho):
        ctx.save_for_backward(P, Q, rho)
        with torch.no_grad():
            return _bivn_genz(P, Q, rho)

    @staticmethod
    def backward(ctx, grad):
        # phi(P)Phi((Q - rho P)/s) and its mirror, and the density itself; 1 - rho^2 takes the
        # value's own floor, so |rho| = 1 is a large derivative rather than an infinite one.
        P, Q, rho = ctx.saved_tensors
        r = rho.clamp(-1.0, 1.0)
        var = ((1.0 - r) * (1.0 + r)).clamp(min=torch.finfo(P.dtype).eps)
        s = torch.sqrt(var)
        z = (P - r * Q) / s
        out = (norm_pdf(P) * norm_cdf((Q - r * P) / s), norm_pdf(Q) * norm_cdf(z),
               norm_pdf(Q) * norm_pdf(z) / s)
        return tuple((grad * g).sum_to_size(x.shape) if want else None
                     for want, g, x in zip(ctx.needs_input_grad, out, (P, Q, rho)))


def BivN(P, Q, rho):
    """The lower tail P(X <= P, Y <= Q) of a standard bivariate normal with correlation rho, by
    Genz's algorithm: twenty-point Gauss-Legendre in polar coordinates for |rho| < 0.925, and over
    his tail expansion beyond it. About 1e-15 in double and the last bits in single, vectorised over
    any broadcastable shapes, in the inputs' dtype and on their device. Differentiable in all three
    arguments off the closed forms rather than off the quadrature's tape, which the twenty nodes are
    no longer kept for; 1 - rho^2 is floored so the derivatives stay finite at |rho| = 1.
    """
    return _BivN.apply(P, Q, rho)


def declared_spot(code, name):
    """Pass a resolved spot code through, saying ONCE whether it is simulated.

    A static spot is held flat across the time grid at pricing - legitimate, but it makes the
    exposure profile a deterministic forward. Said in calc_dependencies because it is a compile-time
    fact; the alternative is a warning that repeats every batch.
    """
    if not code[0][FACTOR_INDEX_Stoch]:
        logging.warning('%s is not simulated - spot is held flat across the time grid',
                        check_tuple_name(code[0][FACTOR_INDEX_Offset]))
    return code


def spot_on_deal_grid(spot, deal_time, shared):
    """Give ``spot`` the shape every pricer assumes: (len(deal_time), n_scenarios).

    A SIMULATED spot already has it; a static one arrives as a single row and is tiled up. The test
    is on ROWS - the axis being corrected. Testing columns instead reads a legitimate broadcast pair
    as a defect and tiles the ROWS by len(deal_time), squaring the grid.
    """
    return spot if spot.shape[0] == len(deal_time) else spot.tile(
        len(deal_time), shared.simulation_batch)


def held_past_expiry(level, tenor_in_days, fixing):
    """`level` per deal-grid row with the rows past the expiry holding what the expiry fixed: the
    expiry row's own level where that row is on the grid, else the print `fixing` states."""
    live = int((tenor_in_days >= 0).sum())
    if live == tenor_in_days.size:
        return level
    fixed = level[live - 1:live] if live else fixing.known_resets(level.shape[1])[0]
    return torch.cat([level[:live], fixed.expand(tenor_in_days.size - live, -1)])


def bridge_interval_variance(shared, factor_dep, deal_time, compo_rho=None):
    """Per-row SIMULATION log-variance spanning each step of a deal's own time axis, for the bridge.

    Elapsed time comes off the DEAL's axis: its dates need not be adjacent, or even start, on the
    scenario grid the rate was published against. The leading zero leaves the first date observing
    endpoints, and a factor with no published rate leaves every date so.

    `compo_rho` monitors the PRODUCT S*X: the two factors' rates compose the way `compo_vol`
    composes vols, and either one missing leaves the bridge off, the conservative direction. It is
    the deal's IMPLIED correlation standing beside two simulation rates, the simulation publishing
    no pair correlation of its own.
    """
    rates = getattr(shared, 't_Bridge_Variance_Rate', {})
    rate = rates.get(factor_dep.get('Barrier_Underlying'))
    if compo_rho is not None:
        fx_rate = rates.get(factor_dep.get('Compo_Underlying'))
        rate = None if rate is None or fx_rate is None else \
            rate + 2.0 * float(compo_rho) * np.sqrt(rate * fx_rate) + fx_rate
    days = deal_time[:, TIME_GRID_MTM]
    return (rate or 0.0) / DayCount.DAYS_IN_YEAR * np.diff(days, prepend=days[0])


def barrier_touched(prev_touched, prev_spot, s_t, barrier, variance, up):
    """Running PROBABILITY that the path has touched ``barrier`` at or before now.

    An endpoint test only asks whether the spot sits beyond the barrier ON a grid date, so a path
    that crossed and came back is recorded as never having touched - while the closed forms applied
    to that state assume CONTINUOUS monitoring. An endpoint already beyond the barrier is a certain
    touch, and with both endpoints inside, the Brownian-bridge crossing probability is exact for a
    lognormal step.

    ``variance`` is the SIMULATION log-variance spanning the interval. Falsy observes endpoints
    only, covering the three cases that must: the first date on any grid, a process with no
    lognormal interval law, and two coincident dates - whose zero would otherwise put a 0/0 in the
    discarded branch of the `where`, whose gradient is nan even when its value is thrown away.
    """
    beyond = ((s_t > barrier) if up else (s_t < barrier)).to(s_t.dtype)
    if not variance:
        return (prev_touched + beyond).clip(max=1.0)

    if up:
        d0, d1 = torch.log(barrier / prev_spot), torch.log(barrier / s_t)
    else:
        d0, d1 = torch.log(prev_spot / barrier), torch.log(s_t / barrier)
    crossed = torch.where((d0 > 0) & (d1 > 0),
                          torch.exp((-2.0 * d0 * d1 / variance).clamp(max=0.0)),
                          torch.ones_like(s_t))
    return prev_touched + (1.0 - prev_touched) * torch.maximum(beyond, crossed)


#: Slack in years matching a walk time to a bucket knot. An interval length handed down in single
#: precision lands a boundary up to 6e-8 of itself low, 5e-7 at ten years, and would start its
#: bucket a step late; buckets are calendar dates and never sit within the half minute this allows.
BUCKET_TOL = 1.0e-6


class TermStructure:
    """A bucketed term structure: the knots as a `DualArray` - numpy for the host search, a float64
    tensor minted once for the device search - and the calibration's leaf as the values, PIECEWISE
    CONSTANT: the last knot at or before ``t`` (within ``BUCKET_TOL``) and the first value before
    the first knot. `at` is the value in force at ``t``; `index_at` the segment, whose raw value
    the walk reads once per piece. Built with no values, it is a grid: a fit keeps `index` of
    its own times and indexes each leaf with it.

    The search is in double whatever the leaf is, against knots held in double; a time built from
    single-precision interval lengths lands within ``BUCKET_TOL`` of the knot it should start on.
    """

    def __init__(self, knots, values=None, device=None):
        knots = np.ascontiguousarray(knots, dtype=float)
        self.knots = DualArray(torch.as_tensor(
            knots, dtype=torch.float64,
            device=device if values is None else values.device) - BUCKET_TOL, knots)
        self.values = values

    def index(self, t):
        """The segment each time in ``t`` falls in, on the device - taken ONCE by a fit whose
        knots are fixed and whose leaves change every evaluation."""
        return torch.clamp(torch.searchsorted(self.knots.tn, LogVar2FJ.wide(t), right=True) - 1, min=0)

    def at(self, t, values=None):
        return (self.values if values is None else values)[self.index(t)]

    def index_at(self, t):
        """Which bucket each time in ``t`` falls in - `index`'s choice, on the HOST. What cuts a
        fixing interval into the residual draws its clock owes."""
        return np.clip(np.searchsorted(self.knots.np - BUCKET_TOL,
                                       np.asarray(t, dtype=float), side='right') - 1,
                       0, len(self.knots.np) - 1)


def sqrt_or_zero(v):
    """``sqrt(max(v, 0))`` with a ZERO gradient where ``v <= 0``: ``clamp_min(0).sqrt()`` is the
    same value but its backward is ``inf * 0`` there, a NaN on every leaf behind it - measured on a
    fit with a residual variance of exactly 0."""
    positive = v > 0
    return torch.where(positive, torch.sqrt(torch.where(positive, v, torch.ones_like(v))),
                       torch.zeros_like(v))


class LogVar2FJ:
    """Two-factor log-variance with a normal-inverse-Gaussian residual on the variance clock,
    walked on an INTERNAL step and priced through the sample-then-Phi stride.

    One Markov chain on an internal step delta; a stride from any date to any date is a BLOCK of
    that chain, so two dates give the same law however the interval between them is cut. Given
    every step's two variance shocks and the block's own mixer the block return is EXACTLY Gaussian
    - which is what makes survival one Phi, the truncated draw one Phi^-1 and a partial moment
    Black, so the lognormal primitives in `pricing` serve this model verbatim and nothing is
    integrated inside a stride.

    The math takes one parameter dict keyed by the canonical names below - the set the price factor
    declares; `pricing.LogVar2FJKit` owns the unpack, the grid and the draws.
    """

    # the names

    #: The `LogVar2FJModelParameters` price factor's SCALAR leaves, in canonical order - the single
    #: source of that name set, shared with the riskfactors class and every consumption site.
    PARAM_NAMES = ('Kappa_L', 'Sigma_L', 'Rho_L', 'Kappa_S')

    #: The structural SCALARS the kit reads off the factor: the cap, a guard on log-variance rather
    #: than a modelling device. A leaf at either would report a derivative nothing carries.
    STRUCTURAL_NAMES = ('Cap_A',)

    #: The floor on the idiosyncratic share `c(t) = 1 - Rho_S^2 - Rho_L^2`: the factor
    #: asserts it at load, the surface's stages 3-4 box the fit by it, and the historical leverage
    #: regression is ridged onto it where the slow shock is too weak to carry a coefficient.
    C_MIN = 0.12

    #: The floor on the residual's CONDITIONING SHARE `gamma^2/alpha^2 = 1 - (Beta/Alpha)^2` - the
    #: share of its variance that stays in the Gaussian once the mixer is sampled (the bound
    #: `|Beta|/Alpha <= 0.77`). Past it the mixer carries the return and the OSS advantage goes too.
    COND_MIN = 0.4

    #: The four levers piecewise CONSTANT on calendar-time buckets whose START times are the curves'
    #: knots - one knot at 0 is the constant-parameter model. `Rho_S` and `Beta` are the
    #: forward-skew pair; `Sigma_S` and `Alpha` carry buckets because Bootstrap mode frees them per
    #: expiry. All four carry the same buckets, which the factor asserts.
    BUCKET_NAMES = ('Rho_S', 'Beta', 'Sigma_S', 'Alpha')

    #: The CURVE parameters, in the order the kit unpacks them. `Xi_Curve` is the EXPECTED FORWARD
    #: VARIANCE `E_0[h_t]` - what a variance swap pays - piecewise CONSTANT on the segments its knots
    #: START, off which the OU mean level is DERIVED with the Jensen term; all five carry
    #: structural knots and VALUES that are leaves.
    CURVE_NAMES = ('Xi_Curve',) + BUCKET_NAMES

    #: What `stochasticprocess.LogVar2FJCalibration` writes into `Price Models` for the calibrator to
    #: read, declared here because both lanes read it: the model name the block is keyed under with the
    #: underlying's own name, and every estimate a reader takes, EACH WITH ITS OWN `_SE` BESIDE IT -
    #: `Rho_L`/`Sigma_L` are stage 4's pin, `Alpha` the residual seed, `Rho_S`/`Sigma_S` the leverage
    #: prior's own PRODUCT and its delta-method error, and `Beta` the sanity table's P side, reported
    #: and never crossed.
    SLOW_HISTORY = ('LogVar2FJImpliedSpotModel',
                    ('Rho_L', 'Sigma_L', 'Alpha', 'Beta', 'Rho_S', 'Sigma_S'))

    #: What the calibration writes on the factor for a DEAL's own sensitivity report to compose its
    #: forward-skew reserve with - structural, carried by the same route the cap and the law
    #: are, and declared here because the bootstrapper writes it and the pricer reads it.
    RESERVE_LINE = ('Skew_Gradient', 'Stickiness_Band')

    #: The admissible map's epsilon, the calibrator's `alpha = 1/2 + eps + softplus(a)`. Here
    #: because the factor's refusals quote the map the fit lands inside.
    AB_EPS = 1.0e-6

    #: The widest argument `np.expm1` returns finite in double, `log` of the largest double.
    EXPM1_SPAN = float(np.log(np.finfo(np.float64).max))

    #: What a retired field is replaced by. An authored key the family no longer declares would be
    #: carried silently past `declared_defaults`, so the block or the section refuses by NAME instead.
    RETIRED = {
        'Cap_Beta': 'retired with the smooth cap - a declared Cap_A is the corner min(l+s, Cap_A); '
                    'delete the key',
        'Beta_Prior_Defaults': 'Residual_Skew_Share_Defaults - the prior is on the SHARE beta/alpha '
                               'the smile sees, a row on beta alone being obeyed for free by running '
                               'alpha to its ceiling',
        'Beta_Prior_Sd': 'Residual_Skew_Share_Sd, the spread on that share and the bar a history has '
                         'to beat',
        'Jump_Share': 'the residual has no intensity - Alpha and Beta are fitted from the wings',
        'Lambda': 'the residual has no intensity and the co-jump went with the Poisson law - '
                  'Alpha and Beta are fitted from the wings',
        'Nu': 'the co-jump went with the Poisson residual',
        'Mu_J': 'Beta, the NIG residual\'s skew, carries what the jump mean carried',
        'Sigma_J': 'Alpha, the NIG residual\'s tail thickness, carries what the jump dispersion '
                   'did',
        'L_Curve': 'Xi_Curve, the EXPECTED FORWARD VARIANCE E[h] - not a log level; the Jensen '
                   'term is derived inside the model',
        'Wing_Strike': 'the residual is not sized off one wing; Alpha and Beta are fitted on the 1-3m '
                       'rows',
        'Diffusive_Share': 'there is no split to override - the whole of xi is the model E[h]',
        'Vanilla_Guard': 'nothing - the forward block runs with a market or reference SOURCE or not '
                         'at all, so there is no view for a guard to price',
        'Vanilla_Band': 'nothing - a cap on what a forward view may cost the vanillas covered one '
                        'stage while the damage occurred in another, and was withdrawn with the view',
        'Stickiness_Prior': 'the RESERVE LINE - Forward_Smile_Source Prior is withdrawn, and a desk\'s '
                            'forward-smile view is priced as Stickiness_Band times the deal\'s own '
                            'dPV/dDelta_skew rather than fitted as a target'}

    #: The tenor grammar `Forward_Tenors` is written in.
    TENOR_UNITS = {'d': 1.0 / 365.0, 'w': 7.0 / 365.0, 'm': 1.0 / 12.0, 'y': 1.0}

    # the law

    #: The inverse-Gaussian root's FIXED budget of Newton steps, so a checkpoint's recompute walks
    #: exactly the steps its forward walked: five bring the farthest start, 2.8 e-folds out, within
    #: 4e-6, which `ig_quantile`'s two steps finish, at every shape ``lam/m`` from 1e-7 to 1e6.
    IG_STEPS = 5

    @staticmethod
    def wide(x):
        """``x`` in float64, tensor or number, carrying its graph - what every nonlinear piece of the
        model computes in before it is cast ONCE into the job's dtype (`HullWhite1FactorInterestRateModel
        .precalculate`'s pattern). A double caller gets its own tensor back, so the arithmetic there is
        the arithmetic it always was."""
        return x.to(torch.float64) if torch.is_tensor(x) else torch.tensor(float(x),
                                                                           dtype=torch.float64)

    @staticmethod
    def nig_budget(A, alpha, beta):
        """``(delta_A, mu_A, gamma)`` of the NIG increment that spends variance ``A``.

        ``gamma = sqrt(alpha^2 - beta^2)``; ``delta_A = A gamma^3/alpha^2`` makes the variance the clock
        exactly and ``mu_A = delta_A (sqrt(alpha^2 - (beta+1)^2) - gamma)`` forces ``E[exp(X_A)] = 1``.
        Both are LINEAR in the clock, which is what composes the residual: a month cut into days is one
        law once the clock is one number. All three are computed in DOUBLE and cast once, and ``mu_A``
        is spelled ``-delta_A (2 beta + 1) / (sqrt(alpha^2 - (beta+1)^2) + gamma)`` - the rationalised
        form of a difference of two roots a part in ten thousand apart at the box's own alpha.
        """
        narrow = torch.result_type(A, alpha)
        A, alpha, beta = LogVar2FJ.wide(A), LogVar2FJ.wide(alpha), LogVar2FJ.wide(beta)
        gamma = torch.sqrt(alpha * alpha - beta * beta)
        delta = A * gamma * gamma * gamma / (alpha * alpha)
        mu = -delta * (2.0 * beta + 1.0) / (torch.sqrt(alpha * alpha - (beta + 1.0) * (beta + 1.0)) + gamma)
        return delta.to(narrow), mu.to(narrow), gamma.to(narrow)

    @staticmethod
    def ig_cdf(x, m, lam):
        """Inverse-Gaussian CDF in mean/shape form.

        ``exp(2 lam/m)`` overflows at the clocks a daily grid produces - ``lam/m`` is ``delta*gamma``
        and reaches the hundreds - while its product with the tail probability does not, so the
        second term is a `scaled_norm_cdf`.
        """
        r = torch.sqrt(lam / x)
        return norm_cdf(r * (x / m - 1.0)) + scaled_norm_cdf(2.0 * lam / m, -r * (x / m + 1.0))

    @staticmethod
    def ig_pdf(x, m, lam):
        """Inverse-Gaussian density in mean/shape form."""
        return torch.sqrt(lam / (2.0 * np.pi * x * x * x)) * torch.exp(
            -lam * (x - m) * (x - m) / (2.0 * m * m * x))

    @classmethod
    def ig_root(cls, u, m, lam):
        """The IG quantile as a VALUE, OFF THE TAPE: `IG_STEPS` Newton steps on the log of the tail
        ``u`` lies in, ``F`` below a half and ``S = 1 - F`` above, in ``y = log(x/m)``. The model's one
        root.

        ``log(X/m)`` has a log-concave density, so the log of either tail is concave in ``y`` and
        Newton converges to its root monotonically from the far side, where the start lies: the lower
        tail inverts ``F <= 2 Phi(a)``, the upper the nearer of ``S <= Phi(-a)`` and the survival of
        the driftless passage time, which the IG is with a drift. With ``a, b = sqrt(lam/x)(x/m -+ 1)``
        each tail is ``exp(-a^2/2)/2`` times a sum or difference of two `erfcx`, so ``exp(2 lam/m)``
        never forms and the step's ``P/(x f)`` is that sum times ``sqrt(pi m/2 lam) e^(y/2)``.

        IN DOUBLE, and the answer is double: the upper tail's difference loses ``log10(x/m)`` digits,
        and torch's `erfcx` costs the same in either precision.
        """
        with torch.no_grad():
            u, m, lam = cls.wide(u), cls.wide(m), cls.wide(lam)
            root, upper = torch.sqrt(lam / m), u > 0.5
            p = torch.where(upper, 1.0 - u, u).clamp_min(torch.finfo(torch.float64).tiny)
            z = torch.special.ndtri(torch.where(upper, p, 0.5 * p))
            y = 2.0 * torch.asinh(torch.where(upper, -z, z) / (2.0 * root))
            y = torch.where(upper, torch.minimum(y, 2.0 * torch.log(
                root / (1.4142135623730951 * torch.erfinv(p)))), y)
            s, target = 1.0 - 2.0 * upper.to(u.dtype), torch.log(p)
            for _ in range(cls.IG_STEPS):
                w = torch.exp(0.5 * y)
                a, b = root * (w - 1.0 / w), root * (w + 1.0 / w)
                tails = (torch.special.erfcx(-0.7071067811865476 * s * a)
                         + s * torch.special.erfcx(0.7071067811865476 * b))
                y = y - s * (torch.log(0.5 * tails) - 0.5 * a * a - target) * tails * w * (
                    1.2533141373155003 / root)
        return m * torch.exp(y)

    @staticmethod
    def ig_quantile(u, m, lam):
        """``F_IG^-1(u; m, lam)`` carrying the implicit-function derivative in ``(m, lam)``.

        The root is `ig_root`'s and DETACHED; what comes back is TWO Newton steps taken at it with
        `ig_cdf` and `ig_pdf` on the tape. The first step's numerator is a residual at the root, so
        the VALUE is the root's while ``dG/dtheta = -(dF/dtheta)/f`` is the IFT exactly; the second
        step's input carries the first's graph, which is what makes the SECOND derivative the Newton
        map's own. Spot never enters, so delta and gamma bypass this node.

        BOTH STEPS IN DOUBLE, cast once: their backward carries ``1/x^4`` terms that leave float32's
        range at a residual clock under a 4% vol, and the forward's own cancellation in `ig_cdf` is
        wider than the precision the root was found to.
        """
        narrow = torch.result_type(m, lam)
        m, lam, u = LogVar2FJ.wide(m), LogVar2FJ.wide(lam), LogVar2FJ.wide(u)
        x = LogVar2FJ.ig_root(u, m, lam)
        x = x - (LogVar2FJ.ig_cdf(x, m, lam) - u) / LogVar2FJ.ig_pdf(x, m, lam)
        return (x - (LogVar2FJ.ig_cdf(x, m, lam) - u) / LogVar2FJ.ig_pdf(x, m, lam)).to(narrow)

    # the walk

    @staticmethod
    def cap(x, a):
        """The corner on log-variance, min(x, a) - exactly the identity below the level; a None `a` is
        unbounded."""
        return x if a is None else torch.clamp(x, max=a)

    @staticmethod
    def ou_step_weights(kappa, sigma, deltas):
        """Per-step decay phi and shock weight w of an OU factor on a non-uniform grid.

        Both are functions of the GRID and the parameters alone, so both are computed in double and
        cast ONCE into the caller's own dtype, the radicand ``-expm1(-2 kappa delta) / (2 kappa)`` where
        ``1 - phi^2`` loses half its digits on a daily step; the walk multiplies the answer.

        A ZERO-length step - an MTM row landing on a remaining fixing hands the walk one - makes the
        radicand an exact zero, whose `sqrt` backward is `inf * 0`; `sqrt_or_zero` gives the weight's
        own derivative there, which is zero because the weight is identically zero in delta.
        """
        narrow = torch.result_type(kappa, deltas)
        kappa, deltas = LogVar2FJ.wide(kappa), LogVar2FJ.wide(deltas)
        phi = torch.exp(-kappa * deltas)
        return phi.to(narrow), sigma * sqrt_or_zero(-torch.expm1(-2.0 * kappa * deltas) / (2.0 * kappa)).to(narrow)

    @staticmethod
    def ou_path(kappa, w, e, y0, deltas):
        """``y_{k+1} = phi_k y_k + w_k e_k`` at ALL n+1 grid times at once, in closed form.

        The transition ``exp(C_k - C_{j+1})`` on the cumulated ``-kappa delta`` FACTORISES out of the
        sum, so the whole path is ONE cumulative sum of the shocks discounted by ``exp(-C_{j+1})``,
        scaled back by ``exp(C_k)`` - a handful of dispatches on ``[..., n]`` tensors where the scan
        spends n of them on ``[...]`` ones. Every partial sum is scaled by the decay at ITS OWN k, so
        the rounding stays local to the step rather than riding the block's whole decay range.

        The cumulated decay is the GRID's, so it is accumulated and exponentiated in double and cast
        ONCE; the shocks and their running sum stay in the caller's dtype. The running sum is a
        product with a strictly upper-triangular ones matrix, a leading zero column included, which
        the device runs forty times faster than a scan over a twenty-step axis; it is full float32
        arithmetic only with TF32 off, PyTorch's default, which every matmul in the engine assumes.
        """
        narrow = torch.result_type(kappa, deltas)
        kappa, wide = LogVar2FJ.wide(kappa), LogVar2FJ.wide(deltas)
        cum = -kappa.reshape(-1) * torch.cat([wide.new_zeros(1), wide.cumsum(0)])
        shocks = w * e * torch.exp(-cum[1:]).to(narrow)
        steps = shocks.shape[-1]
        prefix = torch.triu(shocks.new_ones(steps, steps + 1), diagonal=1)
        return torch.exp(cum).to(narrow) * (y0.unsqueeze(-1) + shocks @ prefix)

    @staticmethod
    def state_variance(params, deltas, start=(0.0, 0.0)):
        """``(Var l, Var s)`` at the grid's n+1 times, ``[2, n+1]`` - the spread each factor has built
        since the state's randomness began, from the ``(Var l, Var s)`` the state already holds at the
        grid's start, zero at rest. Their sum is the Jensen term the curve derives ``L*`` with,
        ``L*(t) = log xi(t) - Var(t)/2``, so a walk from a drawn state reads ``xi`` as one from rest.

        ``v_{k+1} = phi_k^2 v_k + w_k^2`` per factor, which is `ou_path` at twice the reversion with
        each weight as its own shock; it carries a bucket of ``Sigma_S`` and a holiday gap with no
        second spelling.

        WHOLLY IN DOUBLE, cast once. It rides the grid's own cumulated decay ``exp(2 kappa T)``, which
        at the fast factor's 6 leaves float32's range on a grid past seven years, and it is a function
        of the grid and the parameters alone, so the walk is handed the answer and not the recurrence.
        """
        # the curve carries no path axis, so a scalar leaf arriving as [1, 1] to broadcast against the
        # walk's state is flattened here rather than spreading a spurious axis along the whole grid
        wide = LogVar2FJ.wide(deltas)
        rows = []
        for (kappa, sigma), v in zip((('Kappa_L', 'Sigma_L'), ('Kappa_S', 'Sigma_S')), start):
            w = LogVar2FJ.ou_step_weights(params[kappa], params[sigma], wide)[1].reshape(-1)
            rows.append(LogVar2FJ.ou_path(2.0 * LogVar2FJ.wide(params[kappa]), w, w, wide.new_zeros(()) + v, wide))
        return torch.stack(rows).to(deltas.dtype)

    @staticmethod
    def walk(params, curve_at_grid, deltas, eta_l, eta_s, state0, invert, quanto=None):
        """Walk both log-variance factors over ONE block and return its sums and the state it ends in.

        eta_l, eta_s are [batch, sims, n] over the BLOCK's own steps, curve_at_grid is ``L*`` at its
        n+1 grid times, params[name] for `Rho_S` and `Sigma_S` is that curve's value in force at each
        step start and state0 = (l, s) is [batch, sims]. Returns (M_lev, A, l, s): the block's LEVERAGE
        mean - no carry and no residual, the caller adds both - the residual's own CLOCK, and the end
        state, which seeds the next block.

        The two factors are LINEAR in their own shocks, so the whole block's state path is
        `ou_path`'s closed form - ``l`` detrended by the curve it reverts to - and the clock, the
        leverage mean and the quanto drift are then elementwise over the step axis and one reduction
        each. The block costs tens of dispatches rather than fifteen per step.

        `invert` is the S-NUMERAIRE measure, for a deal paying on 1/S (`Invert_Spot`): the step's density
        exp(R_k - b_k delta_k) is one in expectation and factorises over its own draws, so
        eta_l ~ N(rho_l sq, 1) and eta_s ~ N(rho_s sq, 1) here, the residual's mixer taking the tilt at
        the caller (`pricing.LogVar2FJKit`). That shift is the state's OWN sqrt(V), which makes the
        transition state-dependent, so the path there is the recursion itself; the sums below are the
        one spelling either way.

        `quanto` is the PAYOFF-CURRENCY measure's drift as a per-step loading
        ``q_k = rho_q sigma_FX,k sqrt(delta_k)``, [batch, 1, n] each path's or market's own fx
        surface, and the day's leverage mean gains ``-q_k sqrt(V_k)``:
        the drift is read off the state's OWN budget rather than an implied ATM vol, so it follows the
        variance path. `rho_q` is the book's marked equity/fx correlation read as a TOTAL-RETURN
        correlation and applied to the return's OWN sd ``sqrt(V_k)``: the framework's correlation sits
        on the Gaussian given the mixer, whose sd is ``E[Sigma] = D sqrt(V_k)``, so a loading on the
        total sd is that correlation already divided by the dilution ``D`` - one exactly under a
        Gaussian residual. A drift on either axis, so `invert` adds it the same way. None where the
        payoff is single-currency, which is bit-identical.
        """
        rl = params['Rho_L']
        a = params['Cap_A']
        # the trailing axis is the grid's, the bucketed levers arriving per STEP and a scalar spreading
        # to the constant-parameter model. The leading axis keeps a step's slice DIMENSIONED, so a
        # 0-dim leaf is not demoted against the draws' own dtype.
        ones = torch.ones_like(deltas).unsqueeze(0)
        rs, ss = params['Rho_S'] * ones, params['Sigma_S'] * ones
        l, s = state0
        phi_s, w_s = LogVar2FJ.ou_step_weights(params['Kappa_S'], ss, deltas)
        phi_l, w_l = LogVar2FJ.ou_step_weights(params['Kappa_L'], params['Sigma_L'], deltas)
        if invert:
            rows = []
            for k in range(deltas.shape[0]):
                rows.append(l + s)
                # each shock's own loading, so the shift feeds the variance path as it feeds the return
                sq = sqrt_or_zero(deltas[k] * torch.exp(LogVar2FJ.cap(l + s, a)))
                s = phi_s[..., k] * s + w_s[..., k] * (eta_s[..., k] + rs[..., k] * sq)
                l = (curve_at_grid[k + 1] + phi_l[..., k] * (l - curve_at_grid[k])
                     + w_l[..., k] * (eta_l[..., k] + rl * sq))
            x = torch.stack(rows, -1)
        else:
            path_s = LogVar2FJ.ou_path(params['Kappa_S'], w_s, eta_s, s, deltas)
            path_l = LogVar2FJ.ou_path(params['Kappa_L'], w_l, eta_l, l - curve_at_grid[0], deltas)
            x = path_s[..., :-1] + path_l[..., :-1] + curve_at_grid[:-1]
            # the end state is a checkpoint segment's saved boundary, held to the backward, and a
            # view would hold the segment's whole path with it
            l, s = path_l[..., -1] + curve_at_grid[-1], path_s[..., -1].clone()
        V = deltas * torch.exp(LogVar2FJ.cap(x, a))
        sq = sqrt_or_zero(V)
        e_l, e_s = (eta_l + rl * sq, eta_s + rs * sq) if invert else (eta_l, eta_s)
        # the step's two leverage coefficients are the GRID's and the parameters', so they are formed
        # in double and cast once; a narrow block then ACCUMULATES in double, a double one summing
        # exactly as it always did - an accumulate dtype picks another reduction kernel on the card
        wl, ws = LogVar2FJ.wide(rl), LogVar2FJ.wide(rs)
        lever, idio = (-0.5 * (ws * ws + wl * wl)).to(V.dtype), (1.0 - ws * ws - wl * wl).to(V.dtype)
        total = lambda t: (t.sum(-1) if t.dtype == torch.float64
                           else t.sum(-1, dtype=torch.float64).to(t.dtype))
        M = lever * V + rl * sq * e_l + rs * sq * e_s
        if quanto is not None:
            M = M - quanto * sq
        return total(M), total(idio * V), l, s

    # the quadrature

    #: The quadrature's two guards: the clock/leverage correlation, kept inside the unit disc its own
    #: conditional variance needs, and the LOG span the mixer's own node may sit at from its mean -
    #: seventeen decades either way, past every node that carries mass, and what keeps a clock the
    #: lognormal surrogate has underflowed from dividing by its own zero in the density's exponent.
    QUAD_RHO, QUAD_SPAN = 1.0 - 1.0e-9, 40.0

    #: The parameter-only half of the quadrature's moments: the per-step pieces the curve is added to,
    #: and the three STRICTLY UPPER matrices each double sum is a matrix-vector product against - the
    #: clock's `expm1` of the pairwise covariance, and the two shock decays carrying its square root.
    Kernel = namedtuple('kernel', 'base var c b clock swing slow fast a_l a_s')

    @classmethod
    def quad_kernel(cls, params, deltas, times):
        """Everything in `quad_moments` that the CURVE does not touch, minted once per sweep.

        ``y_k = l_k + s_k`` is Gaussian - the OU recursion's own variance and the pairwise covariance
        ``exp(-kappa (t_k - t_j)) Var_j`` per factor - and the curve enters only as the MEAN, so both
        double sums are a rank-one outer product on matrices that are the grid's and the parameters'
        alone. Those matrices are the n x n cost, and a sweep of the xi bootstrap prices ten prefixes
        at one parameter set: built here, each of those is three matrix-vector products, forward and
        backward alike. `swing` is the clock matrix's own diagonal, which is `expm1(Var)` and needs no
        matrix at all. WHOLLY IN DOUBLE.
        """
        wide = cls.wide(deltas)
        n = wide.shape[0]
        ks, kl, rl = (cls.wide(params[x]) for x in ('Kappa_S', 'Kappa_L', 'Rho_L'))
        rs = cls.wide(params['Rho_S']) * torch.ones_like(wide)
        w_s = cls.ou_step_weights(ks, cls.wide(params['Sigma_S']), wide)[1]
        w_l = cls.ou_step_weights(kl, cls.wide(params['Sigma_L']), wide)[1]
        zero = wide.new_zeros(())
        v_s = cls.ou_path(2.0 * ks, w_s, w_s, zero, wide)[:-1]
        v_l = cls.ou_path(2.0 * kl, w_l, w_l, zero, wide)[:-1]
        var, t = v_s + v_l, cls.wide(times)[:n]
        early = torch.arange(n, device=wide.device)
        early = torch.minimum(early[:, None], early[None, :])
        gap = (t[None, :] - t[:, None]).abs()
        fast, slow = torch.exp(-ks * gap), torch.exp(-kl * gap)
        grown = torch.expm1(fast * v_s[early] + slow * v_l[early])
        half = torch.sqrt(grown + 1.0)
        return cls.Kernel(torch.log(wide) + 0.5 * var, var,
                          1.0 - rs * rs - rl * rl, rs * rs + rl * rl,
                          torch.triu(grown, 1), torch.expm1(var),
                          torch.triu(slow * half, 1), torch.triu(fast * half, 1),
                          rl * w_l * torch.exp(kl * wide), rs * w_s * torch.exp(ks * wide))

    @staticmethod
    def quad_moments(kernel, curve, n):
        """``(E[A], Var A, Var Lev, Cov(A, Lev))`` CUMULATED to every one of the first ``n`` step ends,
        off `quad_kernel`'s matrices and the curve.

        ``V_k = delta_k exp(y_k)`` is lognormal, so every moment is closed form.
        ``E[A] = sum_k c_k delta_k xi(t_k)`` is the xi curve's own grid integral; ``Var A`` is a double
        sum over `expm1` of the pairwise covariance, which is where the near-equal difference would
        otherwise be; ``Var Lev = E[sum_k (rho_s^2 + rho_l^2) V_k]`` is exact, each shock being
        independent of the variance it multiplies; and ``Cov(A, Lev)`` is the same double sum weighted
        by the loading a shock carries into the later step, by Gaussian integration by parts. Each is
        the kernel's own matrix read from the LEFT by the curve's rank-one vector - a prefix being the
        matrix's own leading block.
        """
        log_v = kernel.base[:n] + LogVar2FJ.wide(curve)[:n]
        mass = kernel.c[:n] * torch.exp(log_v)
        lead = torch.exp(0.5 * log_v - 0.125 * kernel.var[:n])
        return (torch.cumsum(mass, 0),
                torch.cumsum(mass * (2.0 * (mass @ kernel.clock[:n, :n])
                                     + mass * kernel.swing[:n]), 0),
                torch.cumsum(kernel.b[:n] * torch.exp(log_v), 0),
                torch.cumsum(mass * ((lead * kernel.a_l[:n]) @ kernel.slow[:n, :n]
                                     + (lead * kernel.a_s[:n]) @ kernel.fast[:n, :n]), 0))

    @staticmethod
    @lru_cache(maxsize=8)
    def quad_nodes(clock_nodes, mixer_nodes, device):
        """The quadrature's fixed abscissae and weights, MINTED ONCE per node pair and device: the
        Hermite rule is an eigenproblem and the tensors are a host transfer, and a fit asks for them at
        every pillar pass. The clock's index is the slow one, so a reshape splits the two axes."""
        node, w_node = np.polynomial.hermite_e.hermegauss(clock_nodes)
        mixer, w_mixer = np.polynomial.hermite_e.hermegauss(mixer_nodes)
        host = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device).reshape(-1, 1)
        return (host(np.repeat(node, mixer_nodes)), host(np.tile(mixer, clock_nodes)),
                host(np.repeat(w_node, mixer_nodes) / np.sqrt(2.0 * np.pi)),
                host(np.log(np.tile(w_mixer, clock_nodes))))

    @classmethod
    def quadrature(cls, kernel, params, curve, ends, nodes, gaussian=False):
        """``(drift, variance, weight, mixer)`` at every quadrature node of every block end in ``ends``
        - the conditional Black the caller prices, and the weights it averages with.

        THE SURROGATE, as the approximation it is: the clock ``A`` is LOGNORMAL matched on its first
        two moments, and the leverage share ``B = sum_k (rho_s^2 + rho_l^2) V_k`` - both the
        compensator the walk carries per step and the leverage functional's own conditional variance -
        is tied to it by their ratio of means, which is exact where `Rho_S` holds one value. The
        leverage functional is then GAUSSIAN given the clock, its mean the matched covariance and its
        variance ``B`` less what that mean explains, so its unconditional variance is ``E[B]``
        exactly and ``E[exp(return)]`` is exactly the forward. The mixer given the clock is the walk's
        own inverse Gaussian, EXACTLY, so the tail the residual carries is not surrogated at all.

        Gauss-Hermite over the clock's own normal, and over the mixer AGAINST ITS OWN DENSITY: the
        abscissae are a lognormal matched to the inverse Gaussian's first two moments, which is the map
        that makes the ratio smooth at any shape, and each node carries the IG density's weight at it -
        a fixed rule with no root to find, where the walk inverts the CDF per draw because a draw has
        to be a draw. The weights are formed in LOGS and normalised per clock node, so the mode's own
        ``delta^2/G + gamma^2 G`` - thousands on a daily clock - never leaves the exponent.

        ``Alpha`` and ``Beta`` are read at the FIRST bucket: a mixer summed over two of them is not
        inverse Gaussian, which is the one thing this pricer refuses. Under ``gaussian`` there is no
        mixer and neither is read: the clock IS the residual's variance at every mixer node, the
        drift its own compensator, and each clock node's weight is spread evenly along that axis.
        """
        e_a, var_a, e_b, cross = cls.quad_moments(kernel, curve, int(ends[-1]))
        at = torch.as_tensor(np.asarray(ends) - 1, device=e_a.device)
        e_a, var_a, e_b, cross = (x[at] for x in (e_a, var_a, e_b, cross))
        width = (int(nodes[0]), int(nodes[1]))
        clock, score, weight, log_mixer = cls.quad_nodes(width[0], width[1], e_a.device)
        spread = sqrt_or_zero(torch.log1p(var_a / (e_a * e_a)))
        # the leverage's correlation to the clock's own normal: the surrogate writes the functional as
        # sqrt(B) times a standard normal correlated with it, and `roll`/`tilt` are that surrogate's
        # own Cov(A, Lev) and Var(Lev) per unit, which invert to rho in closed form and rescale the
        # clock's leverage share so the variance comes back to E[B] and the mean to zero
        roll = e_a * sqrt_or_zero(e_b) * spread * (
                1.5 * torch.exp(0.375 * spread * spread) - 0.5 * torch.exp(-0.125 * spread * spread))
        tilt = spread * spread * (1.0 - 0.25 * torch.exp(-0.25 * spread * spread))
        live = roll != 0.0
        q = torch.where(live, cross / torch.where(live, roll, torch.ones_like(roll)),
                        torch.zeros_like(roll))
        share = (q * q / (1.0 - q * q * tilt)).clamp(0.0, cls.QUAD_RHO)
        rho, scale = torch.sign(q) * sqrt_or_zero(share), 1.0 + share * tilt
        A = e_a * torch.exp(spread * clock - 0.5 * spread * spread)
        B = (e_b / e_a) * A
        nu = sqrt_or_zero(B / scale)
        lever = rho * (nu * clock - sqrt_or_zero(e_b / scale) * 0.5 * spread * torch.exp(
            -0.125 * spread * spread))
        if gaussian:
            weight = (weight / width[1]).expand_as(A)
            return (-0.5 * B + lever - 0.5 * A, (1.0 - share) * nu * nu + A,
                    weight, (weight * A).sum(0, keepdim=True))
        alpha, beta = (cls.wide(params[name][0]) for name in ('Alpha', 'Beta'))
        delta, mu, gamma = cls.nig_budget(A, alpha, beta)
        # the mixer's own lognormal map and the IG density's log weight at it, whose whole shape in
        # that coordinate is `-delta gamma cosh(step) - step/2`: everything else - the normaliser, the
        # `exp(delta gamma)` that reaches the thousands - is constant along the axis the softmax
        # normalises, so it never has to be carried against its own negative, and there is no division
        budget = delta * gamma
        tight = sqrt_or_zero(torch.log1p(1.0 / budget.clamp(min=np.exp(-cls.QUAD_SPAN))))
        step = (tight * score - 0.5 * tight * tight).clamp(-cls.QUAD_SPAN, cls.QUAD_SPAN)
        G = (delta / gamma) * torch.exp(step)
        log_w = log_mixer - 0.5 * step + 0.5 * score * score - budget * torch.cosh(step)
        weight = weight * torch.softmax(
            log_w.reshape(width[0], width[1], -1), 1).reshape(log_w.shape)
        return (-0.5 * B + lever + mu + beta * G, (1.0 - share) * nu * nu + G,
                weight, (weight * G).sum(0, keepdim=True))

    # the coordinates, parsers and the reserve

    @staticmethod
    def declared(x):
        """A declared scalar as a float, keeping a null - a field a document declares absent - None."""
        return None if x is None else float(x)

    @staticmethod
    def text(x, spec):
        """A declared scalar for a report line, `none` where the document declares it absent."""
        return 'none' if x is None else format(float(x), spec)

    @classmethod
    def retired(cls, where, block):
        """Refuse BY NAME where a factor, a block or a section declares a key this model no
        longer reads, naming what replaced each one."""
        retired = [x for x in cls.RETIRED if x in block]
        if retired:
            raise ValueError(
                '{}: it carries {}, which this model no longer declares, and what each is replaced '
                'by is {}'.format(where, ', '.join(retired),
                                  '; '.join('%s - %s' % (x, cls.RETIRED[x]) for x in retired)))

    @staticmethod
    def skew_reserve(pv_gradient, skew_gradient, band):
        """ONE DEAL'S forward-skew reserve `|dPV/dDelta_skew| x band`, from the two halves
        that live apart: `pv_gradient` is `(dPV/dBeta, dPV/dRho_S)` off the pricer's own tape and
        `skew_gradient` the calibrator's `(d(Delta_skew)/dBeta, d(Delta_skew)/dRho_S)` at theta*, both
        in the LAST bucket, with `band` the `Stickiness_Band` in vol points.

        Two parameters carry one target, so the parameter move behind a vol point of `Delta_skew` is
        the MINIMUM-NORM one - `J^T/(J J^T)` - which is the same convention the quote contraction
        takes over the null space, and the reserve is `dPV/dtheta` contracted with it. A model whose
        forward skew does not move with either lever has no reserve to state and returns `None`.
        """
        row = np.asarray(skew_gradient, dtype=float)
        scale = float(row @ row)
        return None if not scale > 0.0 else abs(
            float(np.asarray(pv_gradient, dtype=float) @ row) / scale) * float(band)

    @classmethod
    def ab(cls, raw_alpha, raw_skew):
        """`(alpha, beta)` from the unconstrained pair - tensors, on the tape."""
        alpha = 0.5 + cls.AB_EPS + torch.nn.functional.softplus(raw_alpha)
        return alpha, -0.5 + (alpha - 0.5 - cls.AB_EPS) * torch.tanh(raw_skew)

    @classmethod
    def ab_inv(cls, alpha, beta):
        """The unconstrained pair from `(alpha, beta)` - the seed and the warm start, in floats. The
        softplus inverse `log(expm1(span))` is read at the widest span `expm1` carries in double,
        plus the rest of the span: past it `exp(-span)` is far below an ulp of the span."""
        span = alpha - 0.5 - cls.AB_EPS
        carried = min(span, cls.EXPM1_SPAN)
        return float(np.log(np.expm1(carried)) + (span - carried)), float(np.arctanh(
            np.clip((beta + 0.5) / span, -1.0 + 1e-12, 1.0 - 1e-12)))

    @classmethod
    def tenor(cls, text):
        """`'6m'` as years. The one grammar `Forward_Tenors` is written in."""
        text = text.strip().lower()
        if text[-1:] not in cls.TENOR_UNITS:
            raise ValueError(
                'Forward_Tenors: {!r} is not a tenor - write a number and one of {} (6m, 1y, 2w), '
                'each pair as T1:Delta and the list comma separated'.format(
                    text, '/'.join(sorted(cls.TENOR_UNITS))))
        return float(text[:-1]) * cls.TENOR_UNITS[text[-1]]

    @staticmethod
    def parse_floats(text, name, count=None):
        """A comma-separated numeric field as a tuple, refusing BY NAME on a wrong count - the one
        parse the fit and the family's own construction-time check both call, so a malformed
        Bootstrapper Configuration block refuses before a single quote is read rather than deep inside
        the fit of whichever quote happens to touch it first."""
        values = tuple(float(x) for x in str(text).split(','))
        if count is not None and len(values) != count:
            raise ValueError('{}: expected {} comma-separated numbers, read {!r}'.format(
                name, count, text))
        return values

    @staticmethod
    def parse_bounds(text, name):
        """A `lower,upper` field, refusing BY NAME where it is not ordered."""
        lo, hi = LogVar2FJ.parse_floats(text, name, 2)
        if not lo < hi:
            raise ValueError('{}: bounds must be lower < upper, read {:g},{:g}'.format(name, lo, hi))
        return lo, hi

    @classmethod
    def parse_class_priors(cls, text, name, count, classes):
        """A `class:numbers; class:numbers` field as `{asset class: tuple}`, one entry per class in
        `classes`, refusing BY NAME on a foreign class, a wrong count or a missing class."""
        priors = {}
        for entry in str(text).split(';'):
            if not entry.strip():
                continue
            asset, _, numbers = entry.partition(':')
            asset = asset.strip()
            if asset not in classes:
                raise ValueError('{}: {!r} is no underlying this family fits - write {}'.format(
                    name, asset, '/'.join(classes)))
            priors[asset] = cls.parse_floats(numbers, '{} {}'.format(name, asset), count)
        missing = [asset for asset in classes if asset not in priors]
        if missing:
            raise ValueError('{}: no prior for {} - a fit resolving to it would have none to fall '
                             'back on, so every class carries one'.format(name, '/'.join(missing)))
        return priors

    @classmethod
    def sd_band(cls, text, name, classes, asset=None):
        """`lower,upper` for every asset class, or `class:lower,upper; ...` per class: the band for
        `asset`, or the whole table validated where no asset is asked for."""
        if ':' not in str(text):
            return cls.parse_bounds(text, name)
        table = cls.parse_class_priors(text, name, 2, classes)
        return table if asset is None else table[asset]

    @classmethod
    def share_priors(cls, read, classes):
        """`({asset class: (share,)}, spread)` for the residual's skew row, refusing BY NAME on a
        target outside the admissible `|beta|/alpha` or a spread that cannot weight a row."""
        priors = cls.parse_class_priors(
            read['Residual_Skew_Share_Defaults'], 'Residual_Skew_Share_Defaults', 1, classes)
        bound = np.sqrt(1.0 - cls.COND_MIN)
        outside = {name: share for name, (share,) in priors.items() if abs(share) >= bound}
        if outside:
            raise ValueError(
                'Residual_Skew_Share_Defaults: {} - the residual\'s skew share beta/alpha lives '
                'inside (-{:.4f}, {:.4f}), the conditioning bound sqrt(1 - {:g}) the factor asserts '
                'at load, so a fit could not reach the prior at all'.format(
                    ', '.join('{} {:+g}'.format(*row) for row in sorted(outside.items())),
                    bound, bound, cls.COND_MIN))
        spread = float(read['Residual_Skew_Share_Sd'])
        if not spread > 0.0:
            raise ValueError(
                'Residual_Skew_Share_Sd reads {:g}. It is the spread the skew-share row is weighted '
                'by - q1/Sd - and the bar a history\'s own error has to beat to be believed, so a '
                'non-positive one divides the row by nothing'.format(spread))
        return priors, spread

    @classmethod
    def typed(cls, where, block, classes, asset=None):
        """Every hyperparameter of a completed block that is not a plain number, each refusing BY
        NAME: the box, the stage horizons, the log-vol band (narrowed to `asset` where one is asked
        for), the node counts, the strike grid and the class prior tables over `classes`."""
        typed = dict(
            box={name: cls.parse_bounds(block[name + '_Bounds'], name + '_Bounds')
                 for name in ('Sigma_L', 'Rho_L', 'Sigma_S', 'Alpha', 'Beta')},
            horizons=cls.parse_bounds(block['Stage_Horizons'], 'Stage_Horizons'),
            band=cls.sd_band(block['Log_Vol_Sd_Band'], 'Log_Vol_Sd_Band', classes, asset),
            nodes=[int(x) for x in cls.parse_floats(
                block['Quadrature_Nodes'], 'Quadrature_Nodes', 2)],
            strikes=cls.parse_floats(block['Psi_Strikes'], 'Psi_Strikes', 3),
            reference=float(block['Sigma_S_Reference']),
            share=cls.share_priors(block, classes),
            **{key: cls.parse_class_priors(block[name], name, count, classes)
               for key, name, count in (
                   ('slow', 'Slow_Factor_Prior_Defaults', 2),
                   ('leverage', 'Leverage_Prior_Defaults', 1),
                   ('product', 'Leverage_Product_Defaults', 1),
                   ('alpha', 'Alpha_Prior_Defaults', 1))})
        if not typed['strikes'][0] < typed['strikes'][2]:
            raise ValueError('Psi_Strikes: the low and high strikes must be ordered, read {!r}'
                             .format(block['Psi_Strikes']))
        if not typed['reference'] > 0.0:
            raise ValueError(
                '{}: Sigma_S_Reference reads {:g}. It is the vol-of-vol a declared Leverage_Prior '
                'is multiplied by to reach the product rho_s sigma_s the row is on, and it scales '
                "the row's own weight - a non-positive one flips the prior's sign or divides the "
                'weight by nothing. Write the Q-sized vol-of-vol, or leave the field at its '
                'default'.format(where, typed['reference']))
        crossed = [c for c, (product,) in typed['product'].items()
                   if product * typed['leverage'][c][0] < 0.0]
        if crossed:
            raise ValueError(
                'Leverage_Product_Defaults and Leverage_Prior_Defaults disagree in SIGN on {}: '
                'the product is the row and the rho_s signs the seed, so a fit would seed against '
                'its own prior'.format('/'.join(crossed)))
        return typed


# Correlated sub-stepping -- exact within-interval dynamics between coarse scenario nodes. A coarse
# exposure grid still owes each factor the dynamics it would have had on the calibration clock:
# forwarding the variance deterministically and drawing one aggregate Gaussian is 29%-2000% wrong on
# tail probabilities at |z|=2-3, precisely the quantiles PFE reads. The interval walks its own
# sub-steps instead, and the framework's correlated draw enters as the sqrt(variance)-weighted
# combination of the sub-step normals. Freeze h and the aggregate return collapses back to
# sqrt(sum var)*z_fw, so this is a strict refinement of the mean bridge.

def trading_clock(ref_date, time_grid, business_day):
    """`(dt, f)` per scenario row from `ref_date`: its years since the row before, the first row's 0
    so a kept-base inner grid starts at its own base, and its market time, the `business_day` days in
    (row before, row], one calibration step each, as the business-day archive a law is fitted on
    counts them. A row of no market time holds every state a law carries."""
    years = time_grid.time_grid_years
    dates = pd.Timestamp(ref_date) + pd.to_timedelta(time_grid.scen_time_grid, unit='D')
    return np.diff(years, prepend=years[0]), market_days(dates, business_day)


def market_days(dates, business_day):
    """The `business_day` days in (date before, date] of each of the sorted `dates`, the first's 0."""
    passed = np.searchsorted(pd.date_range(dates[0], dates[-1], freq=business_day), dates, side='right')
    return np.diff(passed, prepend=passed[0]).astype(np.float64)


def market_rows(f):
    """`(next, last)` per row of the market time `f`: the first later row carrying some, len(f)
    where none does, and the last at or before the row carrying some, the anchor row 0 for none."""
    index = np.arange(len(f))
    market = (np.asarray(f) > 0) | (index == 0)
    last = np.maximum.accumulate(np.where(market, index, 0))
    ahead = np.minimum.accumulate(np.where(market, index, len(f))[::-1])[::-1]
    return np.append(ahead[1:], len(f)), last


def bracket_rows(ahead, path):
    """`(bracketed, value)` per row whose next market row is `ahead` (`market_rows`): whether `path`
    reaches that row, and `path` there, at its last row where it does not."""
    end = path.shape[0] - 1
    return (torch.as_tensor(ahead <= end, device=path.device),
            path[torch.as_tensor(np.minimum(ahead, end), device=path.device)])


def hold_last(path, rows):
    """`path` held at its last row out to `rows` rows where it has fewer: per-factor scenario grids are
    prefixes of one master grid, so a factor can outlive the path it reads by trailing rows."""
    pad = rows - path.shape[0]
    return path if pad <= 0 else torch.cat([path, path[-1:].expand(pad, *path.shape[1:])])


def substep_schedule(f):
    """Step lengths spanning each interval of `f` steps: whole steps, then the fractional remainder,
    an interval of none one null step. len == 1 is a step of at most one; longer a coarse walk."""
    schedule = []
    for x in f:
        whole = int(x)
        rem = float(x) - whole
        steps = (1.0,) * whole + ((rem,) if rem > 1e-9 else ())
        schedule.append(steps or (float(x),))  # dt == 0 (the t=0 anchor) stays one null step
    return schedule


def substep_normals(sqrt_var, z_fw):
    """n iid N(0,1) sub-step draws Z whose weighted combination REPRODUCES the framework draw:
    w'Z = z_fw exactly, w = ``sqrt_var`` normalized along the leading (sub-step) axis.

    Z = e + w*(z_fw - w'e) with e fresh iid normals: Cov(Z) = (I - ww') + ww' = I given
    z_fw ~ N(0,1) independent of e, and w is F_t-measurable so this holds conditionally, per
    interval.  ``sqrt_var`` is (n, ...batch), ``z_fw`` (...batch).

    The weights decide only WHICH linear functional of the walk carries the cross-factor correlation
    -- every marginal is invariant to them.  sqrt of the mean-forwarded variance contribution is the
    interval's own return loading, matching a correlated sibling that shares its variance profile; a
    sibling with flat per-day variance would want uniform weights.  A MODELLING CHOICE, not an
    exactness claim -- see test_weights_match_the_return_loading.
    """
    w = sqrt_var / (sqrt_var ** 2).sum(0, keepdim=True).sqrt()
    e = torch.randn_like(w)
    return e + w * (z_fw - (w * e).sum(0))


def garch_correlated_substeps(h, z_fw, n, omega, alpha, beta, nu):
    """Walk one scenario interval of `n` market days as n GARCH(1,1)-t steps.
    Returns (h_end, var_sum, r_sum) with r_j = sqrt(h_j)*eps_j: each eps_j is EXACTLY
    standardized Student-t, built by t-scaling the conditioned sub-step normals with fresh Gammas --
    the same scale mixture GARCHSpotModel.generate uses per step, so the correlated draw rides the
    interval's Gaussian kernel.
    """
    var_bar, mean = [], h
    for _ in range(n):  # E[h_{j+1}] adds alpha*E[r^2] = alpha*h
        var_bar.append(mean)
        mean = mean + (omega - (1.0 - beta) * mean) + alpha * mean
    z = substep_normals(torch.stack(var_bar).sqrt(), z_fw)
    W = torch.distributions.Gamma(nu / 2.0, 0.5).sample(z.shape).clamp_min(1.0e-6)
    eps = z * torch.sqrt(nu / W) * torch.sqrt((nu - 2.0).clamp_min(1.0e-3) / nu)
    var_sum, r_sum = torch.zeros_like(h), torch.zeros_like(h)
    for j in range(n):
        var_sum = var_sum + h
        r = h.sqrt() * eps[j]
        r_sum = r_sum + r
        h = h + (omega - (1.0 - beta) * h) + alpha * r * r
    return h, var_sum, r_sum


# Black-Scholes reference and its inversion (the option-quote fit's seed and diagnostics).

def bs_call_np(S, K, r, n, total_var):
    """BS call from TOTAL variance (r, n in per-step units) -- a thin adapter over
    ``black_european_option_price`` (F = S*e^{r*n}; vol=sqrt(tv), tenor=1 so stddev^2 = tv)."""
    return float(black_european_option_price(
        S * np.exp(r * n), K, r * n, np.sqrt(total_var), 1.0, 1.0, 1.0))


def bs_implied_total_var(price, S, K, r, n, lo=1e-12, hi=25.0, tol=1e-14, iters=200):
    """Bisection on TOTAL variance (no time units, so this is convention-free)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if bs_call_np(S, K, r, n, mid) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def Bjerksund_Stensland(A1, A2, B, x1, x2, K, sigma1, sigma2, rho, callOrPut):
    a = x2 + K
    b = x2 / a
    sigma1_2 = sigma1 * sigma1
    sigma2_2 = sigma2 * sigma2
    # make sure the variance is at least 1e-6
    v2 = torch.clamp(sigma1_2 - 2 * rho * sigma1 * b * sigma2 + b * b * sigma2_2, min=1e-6)
    v = torch.sqrt(v2)
    d = torch.log(x1 / a) / v
    d1 = d + v / 2
    d2 = d - (sigma1_2 - 2 * rho * sigma1 * sigma2 - b * b * sigma2_2 + 2 * b * sigma2_2) / (2 * v)
    d3 = d - (sigma1_2 - b * b * sigma2_2) / (2 * v)

    return A1 * x1 * norm_cdf(callOrPut * d1) + A2 * x2 * norm_cdf(callOrPut * d2) + B * norm_cdf(callOrPut * d3)


def black_european_option_price(F, X, r, vol, tenor, buyOrSell, callOrPut):
    stddev = vol * np.sqrt(tenor)
    sign = 1.0 if (F > 0.0 and X > 0.0) else -1.0
    d1 = (np.log(F / X) + 0.5 * stddev * stddev) / stddev
    d2 = d1 - stddev
    return buyOrSell * callOrPut * (F * scipy.stats.norm.cdf(callOrPut * sign * d1) -
                                    X * scipy.stats.norm.cdf(callOrPut * sign * d2)) * np.exp(-r * tenor)


def bachelier_european_option_price(F, X, r, vol, tenor, buyOrSell, callOrPut):
    """The numpy twin of `bachelier_european_option`, and the same signature as the numpy Black.

    A vol quoted NORMAL is an absolute rate move, so the premium is
    ``P = e^{-rT}[mu*Phi(mu/s) + s*phi(mu/s)]`` with ``mu = omega(F-X)`` and ``s = sigma_N sqrt(T)``.

    THE GENERAL FORM, not the at-the-money one: `create_market_swaps` strikes its benchmarks at par
    and so always calls this at ``F = X``, where it collapses to ``A sigma_N sqrt(T/2 pi)`` - but
    baking that collapse in would price an off-market strike as an ATM one in silence.

    ``mu = omega(F-X)`` carries both directions in one expression because ``phi`` is even, and it is
    the SAME expression `bachelier_european_option` evaluates in tensors - one formula in two
    precisions, as the Black pair is. Measured at the money, the two are BIT-IDENTICAL and both sit
    2.2e-16 relative from the closed form. Gate: `tests/test_hw2f_analytic.py`'s
    `test_the_two_conventions_are_two_prices_and_the_normal_one_is_the_bachelier_premium`.
    """
    stddev = vol * np.sqrt(tenor)
    mu = callOrPut * (F - X)
    return buyOrSell * (mu * scipy.stats.norm.cdf(mu / stddev) +
                        stddev * scipy.stats.norm.pdf(mu / stddev)) * np.exp(-r * tenor)


def bachelier_european_option(F, X, vol, tenor, buyorsell, callorput, shared, cash_payoff=0.0, shift=0.0):
    # calculates the bachelier function WITHOUT discounting
    # shift is not used but needed to have the same sig as black_european_option

    if isinstance(tenor, float):
        guard = (vol > 0.0) & (tenor > 0.0)
        stddev = vol.clamp(min=1e-5) * np.sqrt(max(tenor, 0.0))
    else:
        tenor_np = tenor.clip(min=0.0)
        tau_key = ('tenor', tenor_np.shape, tenor_np.tobytes())
        if tau_key not in shared.t_Buffer:
            shared.t_Buffer[tau_key] = vol.new(np.sqrt(tenor_np))

        tau = shared.t_Buffer[tau_key]
        guard = tau > 0.0

        if len(guard.shape) > 1:
            guard = torch.unsqueeze(guard, dim=2)
            sigma = vol * torch.unsqueeze(tau, dim=2)
        else:
            guard = torch.unsqueeze(guard, dim=1)
            sigma = vol * tau.reshape(-1, 1)

        stddev = sigma.clamp(min=1e-5)

    # Degenerate case: zero stddev (should be guarded by clamp, but keep intrinsic as fallback)
    intrinsic = torch.relu(callorput * (F - X))

    if cash_payoff:
        # Digital option under Bachelier:
        # price = cash * N(callorput * d), d = (F - K) / stddev
        d = (F - X) / stddev
        prem = cash_payoff * norm_cdf(callorput * d)
        value = cash_payoff * (callorput * (F - X) > 0) * shared.one
    else:
        mu = callorput * (F - X)  # positive when option is in-the-money
        mu_per_sig = mu / stddev
        prem = mu * norm_cdf(mu_per_sig) + stddev * norm_pdf(mu_per_sig)
        value = intrinsic

    return buyorsell * torch.where(guard, prem, value)


def black_european_option(F, X, vol, tenor, buyorsell, callorput, shared,
                          cash_payoff=0.0, asset_payoff=0.0, shift=0.0):
    # calculates the black function WITHOUT discounting

    if isinstance(tenor, float):
        guard = (vol > 0.0) & (X > 0.0)
        stddev = vol.clamp(min=1e-5) * np.sqrt(tenor)
        strike = max(X, 1e-5) if isinstance(X, float) else X.clamp(min=1e-5)
    else:
        tenor_np = tenor.clip(min=0.0)
        tau_key = ('tenor', tenor_np.shape, tenor_np.tobytes())
        if tau_key not in shared.t_Buffer:
            shared.t_Buffer[tau_key] = vol.new(np.sqrt(tenor_np))

        tau = shared.t_Buffer[tau_key]
        guard = tau > 0.0

        if len(guard.shape) > 1:
            guard = torch.unsqueeze(guard, dim=2)
            sigma = vol * torch.unsqueeze(tau, dim=2)
        else:
            guard = torch.unsqueeze(guard, dim=1)
            sigma = vol * tau.reshape(-1, 1)

        stddev = sigma.clamp(min=1e-5)
        strike = X

    # make sure the forward is always >1e-5
    forward = torch.clamp(F, min=1e-5)

    if isinstance(strike, float) and strike == 0 and not shift:
        # need to check if this is a put option (value is 0)
        # or a call option (value is just the forward)
        adjustment = 1.0 if callorput == 1.0 else 0.0
        prem = forward * adjustment
        value = forward * adjustment
    else:
        # handle shifted vol surfaces
        if shift:
            forward = torch.clamp(F, min=1e-5 - shift) + shift
            strike = strike + shift
        d1 = torch.log(forward / strike) / stddev + 0.5 * stddev
        d2 = d1 - stddev
        if cash_payoff or asset_payoff:
            payoff, d = (cash_payoff, d2) if cash_payoff else (asset_payoff * forward, d1)
            itm = callorput * (forward - strike) > 0
            prem = payoff * norm_cdf(callorput * d)
            value = payoff * itm * shared.one
        else:
            prem = callorput * (forward * norm_cdf(callorput * d1) - strike * norm_cdf(callorput * d2))
            # the intrinsic at the strike as stated: the clamp only keeps the log defined
            value = torch.relu(callorput * (forward - shift - X))
    return buyorsell * torch.where(guard, prem, value)


def implied_vol(premium, forward, strike, rate, T, units, parity):
    """One quoted premium as a Black vol over `T` years: the premium per unit, a put made its call
    by adding `parity`, inverted by `bs_implied_total_var` at the spot less its dividends `forward`
    and the rate's total over `T`, `rate`."""
    call = float(premium) / float(units) + parity
    return np.sqrt(bs_implied_total_var(call, float(forward), float(strike), float(rate), 1) / T)


class swaption_schedule_class(namedtuple('swaption_schedule', 'expiry pay_times accruals')):
    """One benchmark swaption's FIXED leg, in the curve's own year fractions.

    The clock is the interest rate factor's `get_day_count_accrual` and not `DayCount.DAYS_IN_YEAR`:
    that is what `read_cache` builds `time_grid_years` with, hence the grid every `J` integral is
    taken on. The two are 7e-4 years apart at a 1Y expiry, enough to miss a grid node.

    `expiry` is the same float the premium was struck on, so a normal vol round-trips exactly.

    `accruals` and `pay_times` are the fixed leg's, because the annuity is. Where both legs share a
    frequency `set_fixed_amount` writes the coupon into the float leg, which is then the leg read.
    """


class market_swap_class(namedtuple('market_swap', 'deal_data price weight schedule quote premium',
                                   defaults=(None, None))):
    """One benchmark swaption of a risk-neutral IR calibration: the compiled par swap, the market
    premium the model has to reproduce, the weight it carries in the objective, and the fixed leg
    the analytic objective reads.

    `quote` and `premium` are the quote side and absent by default - the float64 leaf the market
    number arrived on, and the map from that leaf to this swaption's premium (`create_market_swaps`).
    Both objectives splice the same pair onto their own residual, so `quote_leaves` is one shape.

    `premium` is a CALLABLE so the twin is rebuilt inside every evaluation: `make_basin_hopping_loss`
    calls `backward()` with no `retain_graph`, and a compile-time subgraph hanging off the residual
    would be freed with the first evaluation. It costs one scalar Black per benchmark per call.
    """

    def error(self, model, resid):
        """This swaption's weighted relative pricing error against its `model` price.

        The quote rides in as the splice `base + (carried - detach(carried))`: exactly zero in the
        forward pass, derivative one, so enabling the quote side cannot move a mark.

        `model` is detached in the carried half and only there. Left attached it would reach the
        model parameters as well as the quote and double the calibration Jacobian.

        The splice sits at the error and not at the price because `price` is a numpy scalar and
        torch divides a tensor by a scalar at the scalar's precision - a float64 tensor there rounds
        twice where the engine rounds once, moving the residual by an ulp.
        """
        base = self.weight * resid(100.0 * (self.price / model - 1.0))
        if self.premium is None:
            return base
        carried = self.weight * resid(100.0 * (self.premium(self.quote) / model.detach() - 1.0))
        return base + (carried - carried.detach()).to(base.dtype)

    def market_normal_vol(self, annuity):
        """This swaption's market premium as an ATM normal (Bachelier) vol, in closed form.

        At the money the Bachelier premium is $A\\sigma_N\\sqrt{T_0/2\\pi}$, so the inversion is a
        division and not a root find:

        $$\\sigma_N = \\frac{P}{A}\\sqrt{\\frac{2\\pi}{T_0}}$$

        Every quoting convention rides in through the premium `create_market_swaps` already built,
        struck on `schedule.expiry` itself - so under `'Normal'` the round trip is exact.

        `annuity` is the analytic price's own annuity off the t=0 curve, built in numpy, so it
        carries no derivative in theta and the residual is the premium residual over a constant.

        The quote side is the splice `base + (carried - detach(carried))`. Nothing is detached here,
        unlike `error`: the carried half divides by that severed annuity, so the market side is a
        function of the quote alone and $\\partial^2 r/\\partial\\theta\\partial q$ is structurally
        zero - the cross term Gauss-Newton drops is absent rather than small.
        """
        base = self.price * np.sqrt(2.0 * np.pi / self.schedule.expiry) / annuity
        if self.premium is None:
            return base
        carried = self.premium(self.quote) * np.sqrt(
            2.0 * np.pi / self.schedule.expiry) / annuity.double()
        return base + (carried - carried.detach()).to(base.dtype)

    def normal_vol_error(self, swaption):
        """This swaption's weighted normal-vol residual against the market, plain.

        Vols against vols and not squared. `error` returns a residual that is already a square, so
        `least_squares` minimises a quartic and $J = \\partial r/\\partial\\theta$ carries a factor
        of the pricing error in every row
        ([Quote Sensitivities](quote_sensitivities.md#the-stationarity-contract)). Here the residual
        is the difference itself, in absolute normal vol, and `least_squares` does the squaring.

        This chain reaches $\\|J^Tr\\|$ 8.63e-7 on the identified block against the squared
        residual's 3.16e2 - either side of `Stationarity_Tol`'s 1e-3 default.

        The residual is separable, a theta-function minus a q-function, so $\\partial r/\\partial q$
        is diagonal and the mixed second derivative is exactly zero. `market_normal_vol` carries the
        splice that puts the market half on the tape.
        """
        return self.weight * (swaption.normal_vol - self.market_normal_vol(swaption.annuity))


#: The two quoting conventions this family prices, each as the matched pair `create_market_swaps`
#: needs: the numpy pricer that builds the market premium, and the tensor twin of that same formula
#: which the quote side differentiates. Keyed by `InterestYieldVol`'s declared `Distribution_Type`,
#: whose declared default is `'Lognormal'`.
PREMIUM_CONVENTIONS = {
    'Lognormal': (black_european_option_price, black_european_option),
    'Normal': (bachelier_european_option_price, bachelier_european_option)}

#: The bracket the `Volatility_Delta` implied-vol re-solve runs in, as a function of the row's own
#: quoted vol. Co-keyed with `PREMIUM_CONVENTIONS` off the same declared `Distribution_Type`, so the
#: convention that picks the pricer picks the scale its bracket is in.
#:
#: A lognormal vol is a fraction of the rate and a 1% floor sits under every quoted surface. A normal
#: vol is an absolute rate move, where 0.01 is 100 basis points - above ordinary EUR and JPY levels,
#: and a quote below it left both bracket ends the same sign - so that bracket is multiplicative
#: around the quote instead. Two orders either side suffices because the ATM Bachelier premium is
#: exactly linear in the vol, so the bracket has only to contain a division; further out is a broken
#: premiums file and still refuses. The quote is floored at 1e-6 so the band cannot collapse.
IMPLIED_VOL_BRACKETS = {
    'Lognormal': lambda vol: (0.01, vol + .5),
    'Normal': lambda vol: (max(vol, 1e-6) * 0.01, max(vol, 1e-6) * 100.0)}


def market_premium(pvbp, strike, expiry, delta, option, quote):
    """One ATM swaption's premium as a differentiable function of its vol quote.

    `option` is the tensor half of this surface's `PREMIUM_CONVENTIONS` pair, so this is the twin of
    the numpy premium `create_market_swaps` builds beside it; the two share a signature, so the
    convention arrives bound rather than branched on. At the money, the only place this is called,
    the pairs agree to 1e-12 (Black) and to the hex digit (Bachelier).
    """
    return pvbp * option(
        quote.new_tensor(strike), quote.new_tensor(strike), quote + delta, expiry, 1.0, 1.0, None)


def create_market_swaps(base_date, time_grid, curve_index, vol_surface, curve_factor,
                        instrument_definitions, unit=None, declared=''):
    """The benchmark swaptions of one risk-neutral IR calibration: a compiled par swap, the market
    premium the model has to reproduce, and the objective weight.

    THE QUOTE SIDE. `unit` is the residual's unit tensor when the block asks for `Quote_Sensitivity`
    and `None` otherwise. The market premium is numpy, so each swaption carries a pair - the quote as
    a float64 leaf and the map back to its premium - which `market_swap_class.error` splices on. A
    vol-quoted row carries the vol and maps through `market_premium`; a premium-quoted one carries
    the premium and the map is the identity.

    The premium is priced in the surface's declared convention, read through `get_subtype` as the
    deal path reads it: see `PREMIUM_CONVENTIONS`. `declared` is the BLOCK's own
    `Distribution_Type`, the convention its own numbers say they are in - blank is unchecked, and a
    non-blank one differing from the surface's refuses here, before a benchmark is built. The
    `Volatility_Delta` re-solve brackets in that same declared scale, `IMPLIED_VOL_BRACKETS` being
    co-keyed with it. The displacement is `vol_surface.displacement`, where the declared `Shift`
    outranks the `Property_Aliases` legacy (see `riskfactors.InterestYieldVol.displacement`). An
    An absent `Market_Volatility` refuses. A zero placeholder is valid only when a premium file
    supplies the target and no volatility-delta re-strike is requested.

    THE SCHEDULE the analytic objective reads is extracted here for every benchmark whatever the
    block's `Objective` - see `swaption_schedule_class` for why the curve's own clock.

    ONE EXPIRY YEAR FRACTION, and it is `curve_factor.get_day_count_accrual`: it prices the numpy
    premium, strikes the float64 twin, brackets the brentq re-solve and is `schedule.expiry`. The
    DATES are untouched - `exp_days`, the `mtm_time_grid` search and both leg generators read days
    and the instrument's own day counts, and 365.25 still converts vol tenors to grid days.
    """
    # a brentq implied-vol solve carries no derivative, so the quote side declines that combination
    if unit is not None and vol_surface.premiums is not None and vol_surface.delta:
        raise Exception('Quote_Sensitivity: a premium re-struck at Volatility_Delta reaches the '
                        'residual through a brentq implied-vol solve, which carries no derivative')
    # store the benchmark instruments
    all_deals = {}
    # the surface's declared convention, read once - `get_subtype` is the deal path's own read
    distribution = vol_surface.get_subtype()[0]
    if distribution not in PREMIUM_CONVENTIONS:
        raise Exception(
            "InterestYieldVol declares Distribution_Type '{}', which is not a convention this "
            'calibration prices a benchmark premium in - they are {}. Correct the surface\'s '
            'Distribution_Type to one of those'.format(
                distribution, ' and '.join(sorted(PREMIUM_CONVENTIONS))))
    # the block's own account of what its numbers are, held against the surface's before any
    # benchmark is built - blank is unchecked, which is what every undeclared block has always done
    if declared and declared != distribution:
        raise Exception(
            "HullWhite2FactorModelPrices declares Distribution_Type '{0}' and the InterestYieldVol "
            "it names declares '{1}', so these quotes would price as {1} vols - one ladder read "
            "the two ways is an order of magnitude apart in premium. Re-declare the block at '{1}', "
            'or declare the surface in the convention its quotes are in'.format(
                declared, distribution))
    price_option, tensor_option = PREMIUM_CONVENTIONS[distribution]
    # the re-solve's bracket off that same read - the quote's scale is the convention's
    vol_bracket = IMPLIED_VOL_BRACKETS[distribution]
    # cater for shifted lognormal vols - declared `Shift` first, `Property_Aliases` behind it
    shift_parameter = vol_surface.displacement
    for instrument in instrument_definitions:
        # set up the instrument
        effective = base_date + instrument['Start']
        maturity = effective + instrument['Tenor']
        exp_days = (effective - base_date).days
        # one clock, the curve's: this prices the premium, strikes the twin, brackets the re-solve
        # and is `schedule.expiry` below, so the Bachelier inversion reads back what it struck on
        expiry = float(curve_factor.get_day_count_accrual(base_date, exp_days))
        time_index = np.searchsorted(time_grid.mtm_time_grid, [exp_days], side='right') - 1
        swaption_name = 'Swaption_{}_{}'.format(
            offset_string(instrument['Start']), offset_string(instrument['Tenor']))

        float_pay_dates = generate_dates_backward(
            maturity, effective, instrument['Floating_Frequency'])

        float_cash = TensorCashFlows.generate_float(
            base_date, time_grid, float_pay_dates, 1.0, None, None,
            instrument['Floating_Frequency'], pd.DateOffset(month=0),
            DayCount.code(instrument['Floating_Day_Count']), 0.0)

        K, pvbp = float_cash.get_par_swap_rate(base_date, curve_factor)

        if instrument['Fixed_Frequency'] != instrument['Floating_Frequency']:
            fixed_pay_dates = generate_dates_backward(
                maturity, effective, instrument['Fixed_Frequency'])
            fixed_cash = TensorCashFlows.generate_fixed(
                base_date, fixed_pay_dates, 1.0, None, DayCount.code(instrument['Fixed_Day_Count']), 0.0)
            pv_float = K * pvbp
            pvbp = fixed_cash.get_par_swap_rate(base_date, curve_factor)
            K = pv_float / pvbp
            fixed_cash.set_fixed_amount(K)
            fixed_indices = float_cash[:, CASHFLOW_INDEX_Pay_Day].searchsorted(
                fixed_cash[:, CASHFLOW_INDEX_Pay_Day])

            if not (float_cash[fixed_indices, CASHFLOW_INDEX_Pay_Day] ==
                    fixed_cash[:, CASHFLOW_INDEX_Pay_Day]).all():
                logging.error('Float leg and Fixed legs do not coincide')
                raise Exception('Float leg and Fixed legs do not coincide')

            # set the float leg fixed amount
            float_cash.schedule[fixed_indices, CASHFLOW_INDEX_FixedAmt] = \
                -fixed_cash[:, CASHFLOW_INDEX_FixedAmt]
            fixed_schedule = fixed_cash.schedule
        else:
            float_cash.set_fixed_amount(-K)
            fixed_schedule = float_cash.schedule

        # the annuity's own leg, in the CURVE's year fractions - see `swaption_schedule_class`
        schedule = swaption_schedule_class(
            expiry=expiry,
            pay_times=curve_factor.get_day_count_accrual(
                base_date, fixed_schedule[:, CASHFLOW_INDEX_Pay_Day]),
            accruals=fixed_schedule[:, CASHFLOW_INDEX_Year_Frac].copy())

        # A benchmark always names a volatility. A zero is a valid placeholder only when the
        # premium file supplies the target directly and no delta re-strike needs a vol bracket.
        if 'Market_Volatility' not in instrument:
            raise Exception(
                '{}: the benchmark carries no Market_Volatility, and a swaption with no quote is '
                'not a benchmark. Author the vol on the row, or drop the row'.format(swaption_name))
        vol = instrument['Market_Volatility'].amount
        if not vol and (vol_surface.premiums is None or vol_surface.delta):
            raise Exception(
                '{}: Market_Volatility is quoted ZERO, and a zero vol is not a price - it used to '
                "read the surface's own ATM instead, which calibrates against a quote nobody gave. "
                'Author the vol on the row, or provide a premium file without Volatility_Delta'.format(
                    swaption_name))

        deal_data = DealDataType(
            Instrument=None, Factor_dep={'Cashflows': float_cash, 'Forward': curve_index,
                                         'Discount': curve_index, 'CompoundingMethod': 'None'},
            Time_dep=DealTimeDependencies(time_grid.mtm_time_grid, time_index), Calc_res=None)

        shifted_strike = K + shift_parameter
        # first check if we have the actual premium (not implied)
        if vol_surface.premiums is not None:
            swaption_price = vol_surface.get_premium(offset_string(instrument['Start']),
                                                     offset_string(instrument['Tenor']))
            if vol_surface.delta:
                # one bracket for both solves, in the scale this surface quotes its vols in
                bracket = vol_bracket(vol)
                try:
                    implied_vol = scipy.optimize.brentq(lambda v: pvbp * price_option(
                        shifted_strike, shifted_strike, 0.0, v, expiry, 1.0, 1.0) - swaption_price,
                                                        *bracket)
                except:
                    modified_k = vol_surface.get_strike_from_premiums(
                        offset_string(instrument['Start']), offset_string(instrument['Tenor']))
                    logging.warning(
                        'Implied vol calc during delta bump failed - calculated strike is {} - using strike from premium file {}'.format(
                            K, modified_k))
                    shifted_strike = modified_k + shift_parameter
                    implied_vol = scipy.optimize.brentq(lambda v: pvbp * price_option(
                        shifted_strike, shifted_strike, 0.0, v, expiry, 1.0, 1.0) - swaption_price,
                                                        *bracket)

                swaption_price = pvbp * price_option(
                    shifted_strike, shifted_strike, 0.0, implied_vol + vol_surface.delta, expiry, 1.0, 1.0)
        else:
            swaption_price = pvbp * price_option(
                shifted_strike, shifted_strike, 0.0, vol + vol_surface.delta, expiry, 1.0, 1.0)

        # the quote side - a float64 leaf and the map back to this swaption's premium, see docstring
        quote, premium = None, None
        if unit is not None:
            premium_quoted = vol_surface.premiums is not None
            quote = unit.new_tensor(
                swaption_price if premium_quoted else vol, dtype=torch.float64).requires_grad_(True)
            premium = (lambda q: q) if premium_quoted else partial(
                market_premium, pvbp, shifted_strike, expiry, vol_surface.delta, tensor_option)

        all_deals[swaption_name] = market_swap_class(
            deal_data=deal_data, price=swaption_price, weight=instrument['Weight'],
            schedule=schedule, quote=quote, premium=premium)

    return all_deals


# tenor manipulation
def get_tenors(factor_dict):
    all_tenor = {}
    for factor_name, data in factor_dict.items():
        factor = getattr(data, 'factor', data)
        if hasattr(factor, 'get_tenor_indices'):
            indices = factor.get_tenor_indices()
            if isinstance(indices, dict):
                for k, v in indices.items():
                    new_factor_name = Factor(factor_name.type, factor_name.name + (k,))
                    all_tenor.setdefault(check_scope_name(new_factor_name), v)
            else:
                all_tenor.setdefault(check_scope_name(factor_name), indices)
    return all_tenor


def update_tenors(base_date, all_factors):
    def daycount_fn(base_date, daycount):
        def calc_daycount(time_in_days):
            return DayCount.accrual(base_date, time_in_days, daycount)

        return calc_daycount

    all_tenors = {}
    for factor, factor_obj in all_factors.items():
        risk_factor = getattr(factor_obj, 'factor', factor_obj)

        if factor.type in OneDimensionalFactors or (
                factor.type in TwoDimensionalFactors and risk_factor.get_subtype()[0] in ['SVI', 'Skew']):
            tenor_points = risk_factor.get_tenor()
            daycount = risk_factor.get_day_count()
            absolute = daycount == DayCount.NONE

            if factor.type == 'DividendRate':
                tenor_data = CurveTenor(tenor_points, 'Dividend')
            elif factor.type in ['InterestRate', 'InflationRate', 'ForwardRate']:
                if len(risk_factor.interpolation) > 1:
                    interpolation_type = tuple([(x[0], x[1], x[2][0]) for x in risk_factor.interpolation])
                else:
                    interpolation_type = risk_factor.interpolation[0][0]
                tenor_data = CurveTenor(tenor_points, interpolation_type, absolute)
            elif factor.type == 'SurvivalProb':
                tenor_data = CurveTenor(tenor_points, 'Hazard')
            else:
                tenor_data = CurveTenor(tenor_points, absolute=absolute)

            all_tenors[factor] = [tenor_data, daycount_fn(base_date, daycount)]

        # this is a surface of some kind
        elif factor.type in TwoDimensionalFactors:
            # we're going to dynamically interpolate when needed
            expiry_map = []
            for moneyness_points in risk_factor.index_map.values():
                expiry_map.append(CurveTenor(moneyness_points))
            # store the moneyness and expiry first
            all_tenors[factor] = [CurveTenor(risk_factor.get_moneyness()),
                                  CurveTenor(risk_factor.get_expiry()), expiry_map]

        elif factor.type in ThreeDimensionalFactors:
            if factor.type == 'ForwardPriceVol':
                # can interpolate dynamically when needed
                expiry_map = []
                for expiry_points in risk_factor.index_map[risk_factor.EXPIRY_INDEX]:
                    expiry_map.append(CurveTenor(expiry_points[0]))
                moneyness_map = []
                for moneyness_points in risk_factor.index_map[risk_factor.MONEYNESS_INDEX]:
                    moneyness_map.append(CurveTenor(moneyness_points[0]))
                # store the moneyness, expiry and tenor points
                all_tenors[factor] = [moneyness_map, expiry_map,
                                      CurveTenor(risk_factor.get_tenor()), risk_factor.index_map]
            else:
                # full surface defined - do not interpolate dynamically
                for dim_index, data in enumerate(
                        [risk_factor.get_moneyness(), risk_factor.get_expiry(), risk_factor.get_tenor()]):
                    all_tenors.setdefault(factor, [0, 0, 0])[dim_index] = CurveTenor(data)

    return all_tenors


# indexing ops manipulating large tensors
def interpolate_tensor(t, tenor, rate_tensor):
    index, index_next, alpha = TimeGrid._index_alpha(tenor, t)
    return torch.lerp(rate_tensor[index], rate_tensor[index_next], rate_tensor.new(alpha))


def gather_interp_matrix(mtm, deal_time_dep):
    key = (mtm.device, mtm.dtype)
    if key not in deal_time_dep.t_read:
        deal_time_dep.t_read[key] = (mtm.new_tensor(deal_time_dep.index, dtype=torch.int64),
                                     mtm.new_tensor(deal_time_dep.index_next, dtype=torch.int64),
                                     mtm.new(deal_time_dep.alpha) if deal_time_dep.alpha.any() else None)
    index, index_next, alpha = deal_time_dep.t_read[key]
    return mtm[index] if alpha is None else torch.lerp(mtm[index], mtm[index_next], alpha)


def gather_scenario_interp(interp_obj, time_grid, shared, as_curve_tensor=True):
    # calc the time interpolation weights
    index = time_grid[:, TIME_GRID_ScenarioPriorIndex].astype(np.int64)
    alpha_shape = tuple([-1] + [1] * (len(interp_obj.shape) - 1))
    alpha = time_grid[:, TIME_GRID_PriorScenarioDelta].reshape(alpha_shape)
    curve_tensor = CurveTensor(
        interp_obj, shared.upload(index, torch.int64),
        shared.upload(alpha, interp_obj.tensor.dtype) if alpha.any() else None, np_index=index)
    return curve_tensor if as_curve_tensor else curve_tensor.interp_value()


def split_counts(rates, counts, shared):
    splits = []
    for rate in rates:
        if isinstance(rate, torch.Tensor):
            splits.append(CurveTensor.split_tensor(rate, counts))
        else:
            splits.append(rate.split_counts(counts, shared))

    return zip(*splits)


def calc_fx_cross(rate1, rate2, time_grid, shared, quoted=False):
    """One unit of `rate1`'s currency in `rate2`'s on each row of `time_grid`: the ratio of their
    today prices (`calc_time_grid_today_price`), which converts a value, or of their quotes where
    `quoted`, which a fixing, a payoff, a barrier and a forward between spot dates read."""
    key_code = ('fxcross', tuple(tuple(x[:2] for x in code) for code in (rate1, rate2)), quoted,
                time_grid[:, TIME_GRID_MTM].tobytes())
    if rate1 != rate2:
        if key_code not in shared.t_Buffer:
            price = calc_time_grid_spot_rate if quoted else calc_time_grid_today_price
            shared.t_Buffer[key_code] = price(rate1, time_grid, shared) / price(rate2, time_grid, shared)
    else:
        shared.t_Buffer[key_code] = shared.one
    return shared.t_Buffer[key_code]


def quoted_crosses(factors, into):
    """`{currency: units of `into` per unit}` at the quoted spots of `factors`, a `Price Factors`
    section or a values vector: each `FxRate.<ccy>.Spot` is that currency in base units, so a cross
    is the ratio of two, `calc_fx_cross`'s with `quoted` read off the market instead of a tensor. A
    rate stating no spot, or a zero, has none, and `into` having none answers nothing."""
    spots = {name.split('.', 1)[1]: float(block['Spot']) for name, block in factors.items()
             if name.startswith('FxRate.') and name.count('.') == 1 and block.get('Spot')}
    return {ccy: spot / spots[into] for ccy, spot in spots.items()} if into in spots else {}


def fx_fixings(factor_dep, schedule, shared):
    """The deal's FX cross at each row of a fixing `schedule` - one row per fixing, a static spot's
    single row broadcast to them all."""
    samples = calc_fx_cross(factor_dep['Underlying_Currency'][0], factor_dep['Currency'][0],
                            schedule[:, :RESET_INDEX_Scenario + 1], shared, quoted=True)
    return samples.expand(len(schedule), *samples.shape[1:])


def calc_discount_rate(block, tenors_in_days, shared, multiply_by_time=True):
    key_code = ('discount', tuple([x[:2] for x in block.code]),
                tuple(block.time_grid[:, TIME_GRID_MTM]),
                tenors_in_days.shape, tuple(tenors_in_days.ravel()))

    if key_code not in shared.t_Buffer:
        discount_rates = torch.exp(-block.gather_weighted_curve(
            shared, tenors_in_days, multiply_by_time=multiply_by_time))
        shared.t_Buffer[key_code] = discount_rates

    return shared.t_Buffer[key_code]


def business_day(calendars, name, blank=None):
    """The business day of the calendar `name` states, a `Location` of the job's calendar file
    `calendars`, and `blank` where it states none."""
    if not name:
        return blank
    if name not in calendars:
        raise UnpriceableSchedule('calendar {!r} is not a Location of {}'.format(name, (
            "the job's calendar file: state one Location, or none" if calendars else
            'a calendar file the job names: name one holding it in CalendDataFile, or state none')))
    return calendars[name]['businessday']


def joint_calendar(calendars):
    """The `numpy.busdaycalendar` whose business days are business days of each of `calendars`."""
    return np.busdaycalendar(weekmask=np.logical_and.reduce([x.weekmask for x in calendars]),
                             holidays=np.concatenate([x.holidays for x in calendars]))


def spot_lag(base_date, convention, days):
    """The calendar days from each of `days`, counted from `base_date`, to its spot date under a
    `convention` `(business_days, count, settle)`: that many business days of the
    `numpy.busdaycalendar` `count` on, rolled forward onto a business day of `settle`."""
    business_days, count, settle = convention
    dates = np.datetime64(base_date, 'D') + np.asarray(days).astype('timedelta64[D]')
    spot = np.busday_offset(dates, business_days, 'backward', busdaycal=count)
    return (np.busday_offset(spot, 0, 'forward', busdaycal=settle) - dates).astype(np.int64)


def spot_carry(lag, days, rows):
    """`days` ahead of each of `rows` as a carry between spot dates reads them: the days to each
    date's spot date, and each row's to its own, where the carry starts. No `lag` leaves both."""
    return (days, None) if lag is None else (days + lag(rows + days), lag(rows))


def calc_spot_forward(curve, T, time_grid, shared, only_diag, lag=None):
    """
    Function for calculating the forward price of FX or EQ rates taking
    into account risk neutrality for static curves, the carry running between
    spot dates under a deal's `lag`
    """
    curve_grid = calc_time_grid_curve_rate(curve, time_grid, shared)
    rows = time_grid[:, TIME_GRID_MTM].reshape(-1, 1)
    T_t = T - rows
    return curve_grid.gather_weighted_curve(
        shared, *spot_carry(lag, np.diag(T_t).reshape(-1, 1) if only_diag else T_t, rows))


def calc_dividend_samples(start_day, samples, time_grid):
    """The model's dividend intervals from each start to each sample, both read from the base date
    on: a period already ended carries no model dividend, its known ones being stated."""
    reset_start_day = start_day.clip(min=0)
    time_grid_scenario = [time_grid.get_scenario_offset(x) for x in reset_start_day]
    scenario = [x[1] for x in time_grid_scenario]
    time_interp = [x[0] for x in time_grid_scenario]
    resets = [TensorResets([[Time_Grid, reset_start, -1, reset_start, max(reset_end, reset_start),
                             0.0, 0.0, 0.0] for reset_end in samples], [scenario_offset] * len(samples))
              for Time_Grid, reset_start, scenario_offset in zip(time_interp, reset_start_day, scenario)]
    return resets


def calc_realized_dividends(s_t0, repo, div_yield, div_reset_stack, shared):
    # Calculate exp(sr) * (1 - exp(-sq))
    sr_minus_sq = torch.stack([
        torch.exp(torch.squeeze(calc_spot_forward(
            repo, div_resets[:, RESET_INDEX_End_Day], div_resets, shared, True), dim=1)
        ) * -torch.expm1(
            -torch.squeeze(calc_spot_forward(
                div_yield, div_resets[:, RESET_INDEX_End_Day], div_resets, shared, True), dim=1))
        for div_resets in div_reset_stack], dim=1)

    return s_t0 * sr_minus_sq


def curve_spread(plus, minus, weights, time_grid, shared, multiply_by_time=True, lag=None):
    """The weighted difference of two curves over the time grid: an equity drift takes the repo
    curve less the dividend one, an FX carry the other leg's curve less the local one, between
    spot dates under a deal's `lag`."""
    plus_grid = calc_time_grid_curve_rate(plus, time_grid, shared)
    minus_grid = calc_time_grid_curve_rate(minus, time_grid, shared)
    weights, start = spot_carry(lag, weights, time_grid[:, TIME_GRID_MTM].reshape(-1, 1))
    return plus_grid.gather_weighted_curve(
        shared, weights, start, multiply_by_time) - minus_grid.gather_weighted_curve(
        shared, weights, start, multiply_by_time)


def carried_forward(spot, plus, minus, T, time_grid, shared, only_diag, lag):
    """`spot` on each row grown on `plus` less `minus` to `T`, a day or an array of them (each row's
    own where `only_diag`), between spot dates under a deal's `lag`."""
    T_t = T - time_grid[:, TIME_GRID_MTM].reshape(-1, 1)
    if T_t.any():
        drift = torch.exp(curve_spread(
            plus, minus, np.diag(T_t).reshape(-1, 1) if only_diag else T_t, time_grid, shared, lag=lag))
    else:
        drift = spot.new_ones([time_grid.shape[0], 1 if only_diag else T_t.size, 1])
    return spot * torch.squeeze(drift, dim=1) if isinstance(T, int) else torch.unsqueeze(spot, dim=1) * drift


def calc_eq_forward(equity, repo, div_yield, T, time_grid, shared, only_diag=False, lag=None):
    key_code = ('eqforward', tuple(tuple(x[:2] for x in code) for code in (equity, repo, div_yield)), only_diag,
                T if isinstance(T, int) else tuple(T), lag and lag.args, time_grid[:, TIME_GRID_MTM].tobytes())
    if key_code not in shared.t_Buffer:
        spot = calc_time_grid_spot_rate(equity, time_grid, shared)
        shared.t_Buffer[key_code] = carried_forward(spot, repo, div_yield, T, time_grid, shared, only_diag, lag)
    return shared.t_Buffer[key_code]


def calc_fx_forward(local, other, T, time_grid, shared, only_diag=False, lag=None, delivery=False):
    """One unit of `local`'s currency in `other`'s at `T`, each an `(fx code, curve code)`: the quote
    expected to fix on `T`, the quoted cross carried between spot dates under `lag`, or where
    `delivery` the price agreed on a row for delivery on `T`, the today cross carried from the row."""
    key_code = ('fxforward', tuple(tuple(x[:2] for x in code) for code in (*local, *other)), only_diag, delivery,
                T if isinstance(T, int) else tuple(T), lag and lag.args, time_grid[:, TIME_GRID_MTM].tobytes())
    if key_code not in shared.t_Buffer:
        shared.t_Buffer[key_code] = carried_forward(
            calc_fx_cross(local[0], other[0], time_grid, shared, quoted=not delivery), other[1], local[1], T,
            time_grid, shared, only_diag, lag) if local[0] != other[0] else shared.one
    return shared.t_Buffer[key_code]


def make_curve_tensor(tensor, curve_component, time_grid, shared, n_batch_dims=1):
    """Build (and cache) the interpolation for a curve, then gather it onto `time_grid`. A None
    `time_grid` skips the gather and hands back the bare CurveTensor.

    `n_batch_dims` > 1 means the curve carries multiple trailing batch axes - a nested inner-MC
    curve shaped (scen, n_tenors, B, B2). They are collapsed into ONE batch axis up front so the
    rest of the curve stack stays rank-agnostic; the caller reshapes the gathered result's trailing
    axis back. The default of 1 preserves the single-batch path exactly.

    Those (B, B2) gathers all happen inside a process's `generate`, BEFORE a fork publishes its
    block sequence, so a multi-block source never reaches here and would say so.

    Interpolation is built by ONE recursive factory: a bare tensor becomes a leaf (or a
    tenor-segmented composite of leaves), a fork's `ScenarioSource` a scenario-routed composite
    whose per-block children are built by the same call.
    """
    if n_batch_dims > 1:
        tensor = tensor.reshape(*tensor.shape[:-n_batch_dims], -1)
    curve_tenor = curve_component[FACTOR_INDEX_Tenor_Index]
    key_code = (curve_tenor.type, curve_component[:2], tuple(tensor.shape))

    if key_code not in shared.t_Buffer:
        shared.t_Buffer[key_code] = build_interpolation(tensor, curve_tenor)

    if time_grid is not None:
        return gather_scenario_interp(shared.t_Buffer[key_code], time_grid, shared)
    else:
        interp = shared.t_Buffer[key_code]
        return CurveTensor(interp, interp.tensor.new_zeros(1, dtype=torch.int64), None,
                           np_index=np.zeros(1, dtype=np.int64))


def calc_time_grid_curve_rate(code, time_grid, shared, n_batch_dims=1):
    """Gather every curve factor named by `code` onto `time_grid`, as one cached TensorBlock.

    `n_batch_dims` > 1 gathers a curve whose simulated state carries extra trailing batch axes
    (nested inner-MC). It is threaded to make_curve_tensor, which collapses them to one batch axis,
    so the gathered result's trailing axis is B*B2 and the caller reshapes it back.
    """
    time_hash = time_grid[:, TIME_GRID_MTM].tobytes()
    code_hash = tuple(x[:2] for x in code)

    key_code = ('curve', code_hash, time_hash, n_batch_dims)

    if key_code not in shared.t_Buffer:
        value = []

        for rate in code:
            rate_code = ('curve_factor', rate[:2], time_hash, n_batch_dims)

            # check if the curve factors are already available
            if rate_code not in shared.t_Buffer:
                if rate[FACTOR_INDEX_Stoch]:
                    tensor = shared.t_Scenario_Buffer[rate[FACTOR_INDEX_Offset]]
                    spread = make_curve_tensor(tensor, rate, time_grid, shared, n_batch_dims=n_batch_dims)
                else:
                    # static curve: no scenario batch axes, n_batch_dims is irrelevant.
                    tensor = shared.t_Static_Buffer[rate[FACTOR_INDEX_Offset]]
                    spread = make_curve_tensor(tensor.reshape(1, -1, 1), rate, None, shared)

                # store it
                shared.t_Buffer[rate_code] = spread

            # append the curve and its (possible) interpolation parameters
            value.append(shared.t_Buffer[rate_code])

        shared.t_Buffer[key_code] = TensorBlock(code=code, tensors=value, time_grid=time_grid)

    return shared.t_Buffer[key_code]


def calc_time_grid_spot_rate(rate, time_grid, shared):
    """Gather the composed spot rate onto `time_grid`.

    `rate` is a CODE (a list of resolved factor indices), mirroring calc_time_grid_curve_rate:
    element 0 is the primary spot and any tail elements are ObservedBasis components, so the spot is
    the SUM of the gathered components. A single-element code is the plain spot - the same ops in
    the same order, hence bit-identical.
    """
    # keyed on the whole read: two reads of one day may sit at different places on the path
    key_code = ('spot', tuple(tuple(r[:2]) for r in rate),
                time_grid[:, :TIME_GRID_ScenarioPriorIndex + 1].tobytes())

    if key_code not in shared.t_Buffer:
        value = None
        for r in rate:
            if r[FACTOR_INDEX_Stoch]:
                tensor = shared.t_Scenario_Buffer[r[FACTOR_INDEX_Offset]]
                component = gather_scenario_interp(
                    build_interpolation(tensor, CurveTenor(np.zeros(1))),
                    time_grid, shared, as_curve_tensor=False)
            else:
                tensor = shared.t_Static_Buffer[r[FACTOR_INDEX_Offset]]
                component = tensor.reshape(1, -1)
            value = component if value is None else value + component

        shared.t_Buffer[key_code] = value

    return shared.t_Buffer[key_code]


def calc_time_grid_today_price(rate, time_grid, shared):
    """An FX code's price today on each row of `time_grid`: its quote, the price for delivery on its
    spot date, carried back to the row on the domestic curve less its own under its lag, as
    `shared.fx_carry` holds them for its head factor; the quote where it holds none."""
    spot = calc_time_grid_spot_rate(rate, time_grid, shared)
    carry = shared.fx_carry.get(rate[0][FACTOR_INDEX_Offset])
    if carry is None:
        return spot
    key_code = ('today', tuple(tuple(r[:2]) for r in rate), time_grid[:, :TIME_GRID_ScenarioPriorIndex + 1].tobytes())
    if key_code not in shared.t_Buffer:
        domestic, own, lag = carry
        rows = time_grid[:, TIME_GRID_MTM].reshape(-1, 1)
        shared.t_Buffer[key_code] = spot * torch.exp(
            -torch.squeeze(curve_spread(domestic, own, lag(rows), time_grid, shared), dim=1))
    return shared.t_Buffer[key_code]


def calc_curve_forwards(factor, tensor, time_grid_years, shared, mul_time=True, floor=0.0, grids=None):
    """Forward rates off a curve, for one calibrated curve or a batch of per-path curves.

    `tensor` is the curve: (n_tenors,) calibrated, or (n_tenors, B) for a BATCH. Every op below is
    elementwise or a tenor-axis gather, so the batch axis rides along as a trailing broadcast dim -
    no reduction reassociates, and the batched result equals looping the columns to the bit on the
    card and within 4 ulps of a column's largest forward on the host, whose vector lanes fuse the
    blends where its scalar tails do not.
    `nb == 0` makes every `_bcast` the identity. A 0 knot's forward spans `floor` and reads the
    limit as its span vanishes - the stated rate at t = 0; every other knot spans its own tenor.
    `grids` keeps, per grid, what reads the time grid and the tenors and not the curve.
    """
    nb = tensor.dim() - 1

    def _bcast(x):
        """Right-pad tenor/time-shaped `x` with the curve's trailing batch axes."""
        return x.reshape(*x.shape, *([1] * nb)) if nb else x

    def once(key, build):
        """A quantity of the time grid and the tenors alone, built on the grid's first call."""
        if key not in grid:
            grid[key] = build()
        return grid[key]

    def prepare_tenors(factor_tenor, time_grid, extrapolate):
        """Prepare tenor grid with optional extrapolation."""
        tnr = factor_tenor.copy()
        amended_tensor = tensor
        if extrapolate:
            max_tenor = time_grid.max() + factor_tenor.max()
            tnr = np.append(tnr, max_tenor)
            # flat extrapolated gradient
            point_at_inf = tensor[-1:] + time_grid.max() * (tensor[-1:] - tensor[-2:-1]) / (
                    factor_tenor[-1] - factor_tenor[-2])
            amended_tensor = torch.cat([tensor, point_at_inf])

        tnr_d = np.diff(tnr, append=tnr.max() + 1)
        return (once('tnr', lambda: tensor.new(tnr)), once('tnr_d', lambda: tensor.new(tnr_d)),
                amended_tensor)

    def scale_for_rt(tnr, tensor, is_rt):
        """Scale tensor for rate*time interpolation."""
        if is_rt:
            return tensor * _bcast(tnr)
        return tensor

    def calculate_interp_params(tnr, tnr_d, time_grid, span):
        """Vectorized calculation of interpolation indices and weights."""
        # get the max index
        max_tnr_index = tnr.size()[0] - 1
        # Batch calculate all time + tenor combinations
        time_tenor = time_grid.view(-1, 1) + span.view(1, -1)

        # Find interpolation indices
        left_idx = (torch.searchsorted(tnr, time_tenor, right=True) - 1).clamp(min=0)
        right_idx = (left_idx + 1).clamp(max=max_tnr_index)

        left_time_idx = (torch.searchsorted(tnr, time_grid, right=True) - 1).clamp(min=0)
        right_time_idx = (left_time_idx + 1).clamp(max=max_tnr_index)

        alpha_1 = (time_tenor.clamp(max=tnr.max()) - tnr[left_idx]) / tnr_d[left_idx]
        alpha_2 = (time_grid - tnr[left_time_idx]).clamp(min=0.0) / tnr_d[left_time_idx]

        return (alpha_1, left_idx, right_idx), (alpha_2, left_time_idx, right_time_idx)

    def hermite_interpolation_new(tensor, tnr, is_rt, mul_time, full_tnr=None):

        def interp(values, indices_t):
            norm = _bcast(values) if mul_time else 1.0
            alpha, ten_t, ten_t_next = indices_t
            if is_rt:
                norm = norm / _bcast(values.clamp(full_tnr.min(), full_tnr.max()))
            return Interpolation.calc_hermite_curve(
                _bcast(alpha), g[ten_t], c[ten_t], tensor[ten_t], tensor[ten_t_next]) * norm

        """Handle Hermite interpolation variants."""
        t = tnr.view(1, -1, 1)
        if full_tnr is None:
            full_tnr = tnr
        # (1, n_tenors, 1) calibrated / (1, n_tenors, B) batched. Squeeze the leading axis only when
        # batched — a plain squeeze() would also eat the batch axis at B == 1
        gc = hermite_interpolation_tensor(t, tensor.reshape(1, tensor.shape[0], -1))
        g, c = [x.squeeze(0) for x in gc] if nb else [torch.squeeze(x) for x in gc]

        return interp

    def linear_interpolation_new(tensor, tnr, is_rt, mul_time, extrapolate, full_tnr=None):

        def interp(values, indices_t):
            norm = _bcast(values) if mul_time else 1.0
            alpha, ten_t, ten_t_next = indices_t

            if is_rt:
                norm = norm / _bcast(values.clamp(full_tnr.min(), full_tnr.max()))
            alpha = _bcast(alpha)
            val = torch.lerp(tensor[ten_t], tensor[ten_t_next], alpha)

            # `> 1 + nb` is the tenor axis test: it selects the (time x tenor) call and skips the
            # time-only one
            if extrapolate and val.dim() > 1 + nb:
                val = val[:, :-1]
            return val * norm

        if extrapolate:
            tnr = tnr[:-1]

        if full_tnr is None:
            full_tnr = tnr

        return interp

    def calc_fwd_interpolated_new(method, l_tnr, l_tensor, full_tnr=None):
        is_rt = method.endswith('RT')
        is_hermite = method.startswith('Hermite')

        # Handle RT scaling
        tensor = scale_for_rt(l_tnr, l_tensor, is_rt)

        # Perform interpolation
        # basic idea - (tenor_pts+t)*f(tenor_pts+t) - t*f(t) for t in the time_grid
        if is_hermite:
            return hermite_interpolation_new(tensor, l_tnr, is_rt, mul_time, full_tnr=full_tnr)
        else:
            return linear_interpolation_new(tensor, l_tnr, is_rt, mul_time, extrapolate, full_tnr=full_tnr)

    # Preprocess tensors
    if len(factor.interpolation) > 1:
        interp_method = [x[-1] for x in factor.interpolation]
        extrapolate = 'Extrapolate' in interp_method[-1][0]
    else:
        interp_method = factor.interpolation[0][0]
        extrapolate = 'Extrapolate' in interp_method

    factor_tenor = factor.get_tenor()
    cut = factor.interpolation[0][1] if len(factor.interpolation) == 2 else None
    grid = {} if grids is None else grids.setdefault((
        factor_tenor.tobytes(), np.asarray(time_grid_years, dtype=np.float64).tobytes(), extrapolate,
        cut, floor, tensor.dtype, tensor.device, nb), {})
    time_grid = once('time_grid', lambda: tensor.new(time_grid_years))
    tnr, tnr_d, tensor = prepare_tenors(factor_tenor, time_grid_years, extrapolate)

    def plan(span):
        """t + span and the indices and weights there and at t; on a split curve, per leg, with the
        masks choosing between the legs."""
        indices = calculate_interp_params(tnr, tnr_d, time_grid, span)
        M = time_grid.view(-1, 1) + span.view(1, -1)
        if cut is None:
            return M, indices
        near = [(a, i.clamp(max=cut), j.clamp(max=cut)) for a, i, j in indices]
        far = [(a, (i - cut).clamp(min=0), (j - cut).clamp(min=0)) for a, i, j in indices]
        return M, (near, far, _bcast(M <= tnr[cut]), _bcast(time_grid <= tnr[cut]))

    def across(span, key):
        """The curve's rate x tenor at t + span less at t, every row and knot."""
        M, indices = once(('plan', key), lambda: plan(span))
        if len(factor.interpolation) == 1:
            f = calc_fwd_interpolated_new(interp_method, tnr, tensor)
            # insert the tenor axis: (T,) -> (T, 1) calibrated, (T, B) -> (T, 1, B) batched
            t_leg = f(time_grid, indices[1])
            return f(M, indices[0]) - t_leg.reshape(t_leg.shape[0], 1, *t_leg.shape[1:])
        elif len(factor.interpolation) == 2:
            near, far, mask_near, mask_t = indices
            n = calc_fwd_interpolated_new(interp_method[0][0], tnr[:cut + 1], tensor[:cut + 1])
            f = calc_fwd_interpolated_new(interp_method[1][0], tnr[cut:], tensor[cut:])
            time_t = torch.where(mask_t, n(time_grid, near[1]), f(time_grid, far[1]))
            return (torch.where(mask_near, n(M, near[0]), f(M, far[0]))
                    - time_t.reshape(time_t.shape[0], 1, *time_t.shape[1:]))
        else:
            raise ValueError("More than 2 Interpolation Segments not supported")

    if not floor:
        return across(tnr, 'tnr')
    span = once('span', lambda: tnr.masked_fill(tnr == 0, floor))
    forwards = across(span, 'span')
    if (factor_tenor == 0).any():
        # the 0 knot reads the limit as its span vanishes, extrapolated off spans of the floor and
        # twice it: exact where the rate is linear across both, as within a linear segment
        zero, span2 = once('zero', lambda: (
            _bcast(torch.as_tensor(factor_tenor == 0, device=span.device)).unsqueeze(0), 2.0 * span))
        forwards = torch.where(zero, 2.0 * forwards - 0.5 * across(span2, 'span2'), forwards)
    return forwards


class VolSurface:
    """The volatility a pricer reads off a moneyness/expiry surface.

    `rate` reads a 2-D surface, `tenor_rate` and `cap_rate` a 3-D one at a vol tenor - a swaption's
    or a cap's. The private ones are what they share: the surface's values, the flat-surface build,
    the expiry blend, the vol-tenor blend and the moneyness read every one of them ends in.

    A surface is `[nodes, paths]`: a static one on one path, one a scenario valuation supplies on
    each of its scenarios. Every gather keeps the trailing path axis, so each path reads its own
    surface, and a read's result carries the path axis its moneyness or its surface does.
    """

    @staticmethod
    def _values(rate, key, shared):
        """`[nodes, paths]` - `key`, the surface the code `rate` names or one of its parameters: a
        static one's leaf on one path, a simulated one's values on the one row its process
        publishes, a surface on more rows refused by name, no read here taking a time grid."""
        if not rate[FACTOR_INDEX_Stoch]:
            return shared.t_Static_Buffer[key].reshape(-1, 1)
        published = shared.t_Scenario_Buffer[key]
        if published.shape[0] > 1:
            raise ValueError('{} is published on {} rows, and a vol surface is read on one'.format(
                check_tuple_name(key), published.shape[0]))
        return published[0]

    @staticmethod
    def _tenor_blend(code, tenor, shared):
        """The vol space blended along its vol-tenor axis at `tenor`, `[expiry x moneyness,
        paths]`."""
        vol_spread = VolSurface._values(code[0], code[0][FACTOR_INDEX_Offset], shared)
        tenor_index = code[0][FACTOR_INDEX_VolTenor_Index]
        space = vol_spread.reshape(tenor_index.tenor.size, -1, vol_spread.shape[-1])
        index, index_next, alpha = tenor_index.get_index(tenor)

        return torch.lerp(space[index], space[index_next], alpha)

    @staticmethod
    def _flat(flat_surface, code, expiry, shared, calc_std):
        # cache the time surface interpolation matrix
        time_code = ('surface_flat', code[:2], tuple(expiry), calc_std)

        if time_code not in shared.t_Buffer:
            time_modifier = np.sqrt(expiry).reshape(-1, 1, 1) if calc_std else 1.0

            if time_code not in shared.t_PreCalc:
                # the read's weights, gathers and moneyness axis are the surface's grid and the
                # expiry alone, so they go up to the device once a calculation
                expiry_tenor = code[FACTOR_INDEX_Expiry_Index]
                index, index_next, alpha = expiry_tenor.get_index(expiry)
                moneyness_max_index = np.array([x.tenor.shape[0] for x in code[FACTOR_INDEX_Flat_Index]])
                exp_index = np.cumsum(np.append(0, moneyness_max_index[:-1]))
                subset = np.union1d(index, index_next)

                block_indices, block_alphas = [], []
                new_moneyness_tenor = reduce(np.union1d, [code[FACTOR_INDEX_Flat_Index][x].tenor for x in subset])

                for tenor_index in subset:
                    moneyness_tenor = code[FACTOR_INDEX_Flat_Index][tenor_index]
                    moneyness_index, moneyness_index_next, moneyness_alpha = moneyness_tenor.get_index(
                        new_moneyness_tenor)

                    block_indices.append(exp_index[tenor_index] + np.stack([moneyness_index, moneyness_index_next]))
                    block_alphas.append(np.stack([1.0 - moneyness_alpha, moneyness_alpha]))

                # need to interpolate back to the tenor level
                money_indices, money_alpha = np.array(block_indices), np.array(block_alphas)
                subset_index = subset.searchsorted(index)
                subset_index_next = subset.searchsorted(index_next)
                # each weight on a trailing axis of one, which the surface's paths broadcast over
                shared.t_PreCalc[time_code] = (
                    flat_surface.new(alpha.reshape(-1, 1, 1, 1)),
                    flat_surface.new_tensor(money_indices[subset_index], dtype=torch.int64),
                    flat_surface.new(money_alpha[subset_index, ..., np.newaxis]),
                    flat_surface.new(money_alpha[subset_index_next, ..., np.newaxis]),
                    flat_surface.new_tensor(money_indices[subset_index_next], dtype=torch.int64),
                    CurveTenor(new_moneyness_tenor), [flat_surface.new(x) for x in (
                        expiry_tenor.tenor[index].reshape(-1, 1, 1, 1),
                        expiry_tenor.tenor[index_next].reshape(-1, 1, 1, 1),
                        expiry.clip(min=expiry_tenor.min).reshape(-1, 1, 1))]
                    if code[FACTOR_INDEX_SubType][0] == 'Malz' else None)

            (alpha, tenor_money_indices, tenor_money_alpha, tenor_money_alpha_next,
             tenor_money_indices_next, new_moneyness_tenor, terms) = shared.t_PreCalc[time_code]

            # index_select over take: the same nodes off the surface, and a backward (index_add_)
            # that Deterministic_Kernels pins where take's put_ has no kernel
            def read(idx):
                return flat_surface.index_select(0, idx.reshape(-1)).reshape(*idx.shape, -1)

            if terms is not None:
                # interpolate total variance across both expiry and moneyness; _moneyness takes
                # sqrt after the moneyness blend so extra knots from other expiries cannot shift it
                term_prior, term_post, t_expiry = terms
                var_prior = term_prior * read(tenor_money_indices) ** 2
                var_post = term_post * read(tenor_money_indices_next) ** 2
                surface = torch.sum(torch.lerp(
                    var_prior * tenor_money_alpha, var_post * tenor_money_alpha_next, alpha),
                    dim=1) / t_expiry
            else:
                # interpolate along volatility
                surface = time_modifier * torch.sum(torch.lerp(
                    read(tenor_money_indices) * tenor_money_alpha,
                    read(tenor_money_indices_next) * tenor_money_alpha_next, alpha), dim=1)

            shared.t_Buffer[time_code] = (surface.reshape(-1, surface.shape[-1]), code,
                                          new_moneyness_tenor)

        return shared.t_Buffer[time_code]

    @staticmethod
    def _interp(surface, code, expiry, calc_std):
        # uncached: `surface` is one vol tenor's blend, and the callers cache by that tenor
        index, index_next, alpha = code[FACTOR_INDEX_Expiry_Index].device_index(expiry, surface)
        time_modifier = np.sqrt(expiry) if calc_std else 1.0
        return torch.lerp(surface[index], surface[index_next], alpha.unsqueeze(-1)) * time_modifier

    @staticmethod
    def _moneyness(moneyness, expiry, key_code, shared):
        def calc_skew(x, t, atm_vol, s, L, R, C, D, lam, rho):
            skew_key = ('skew_params', t) + key_code[FACTOR_INDEX_Offset][0]

            if skew_key not in shared.t_Buffer:
                # a held wing's quadratic is read off a lam or rho of one, never divided by zero
                lam_w, rho_w = lam.where(lam != 0, 1.0), rho.where(rho != 0, 1.0)
                s2LC = s + 2.0 * L * C
                gamma = s2LC / (-2.0 * C * lam_w)
                beta = s2LC * (1.0 + 1.0 / lam_w)
                alpha = atm_vol + C * ((s - beta) + C * (L - gamma))

                # Right wing
                s2RD = s + 2.0 * R * D
                gamma_r = s2RD / (-2.0 * D * rho_w)
                beta_r = s2RD * (1.0 + 1.0 / rho_w)
                alpha_r = atm_vol + D * ((s - beta_r) + D * (R - gamma_r))

                shared.t_Buffer[skew_key] = (gamma, beta, alpha, gamma_r, beta_r, alpha_r)

            gamma, beta, alpha, gamma_r, beta_r, alpha_r = shared.t_Buffer[skew_key]
            # a wing is held flat where its lam or rho is zero on a pillar the read blends: a static
            # surface's wings are the run's, read once, a simulated one's each path's own
            if rate_code[FACTOR_INDEX_Stoch]:
                lam_ok, rho_ok = (lam != 0).all(dim=0), (rho != 0).all(dim=0)
            else:
                wings = skew_key + ('wings',)
                if wings not in shared.t_PreCalc:
                    shared.t_PreCalc[wings] = (bool(lam.all()), bool(rho.all()))
                lam_ok, rho_ok = shared.t_PreCalc[wings]

            def held(ok, wing, flat):
                return torch.where(ok, wing(), flat()) if torch.is_tensor(ok) else (
                    wing() if ok else flat())

            # the 6 regions of the skew
            r1 = torch.ones_like(x) * held(
                lam_ok, lambda: alpha + C * (beta * (1.0 + lam) + gamma * (1.0 + lam) ** 2 * C),
                lambda: atm_vol + C * (s + L * C))
            r2 = held(lam_ok, lambda: alpha + x * (beta + gamma * x),
                      lambda: atm_vol + C * (s + L * C))
            r3 = atm_vol + x * (s + L * x)
            r4 = atm_vol + x * (s + R * x)
            r5 = held(rho_ok, lambda: alpha_r + x * (beta_r + gamma_r * x),
                      lambda: atm_vol + D * (s + R * D))
            r6 = torch.ones_like(x) * held(
                rho_ok,
                lambda: alpha_r + D * (beta_r * (1.0 + rho) + gamma_r * (1.0 + rho) ** 2 * D),
                lambda: atm_vol + D * (s + R * D))

            return torch.where(
                x <= (1 + lam) * C, r1,
                torch.where(x <= C, r2,
                            torch.where(x <= 0, r3,
                                        torch.where(x <= D, r4,
                                                    torch.where(x < (1 + rho) * D, r5, r6)
                                                    )
                                        )
                            )
            )

        if key_code[0] == 'vol_time_grid' and key_code[FACTOR_INDEX_Offset][0][0] in ['SVI', 'Skew']:
            surface, rate_code, calc_std = shared.t_Buffer[key_code]
            expiry_tenor = rate_code[FACTOR_INDEX_Tenor_Index]
            time_modifier = np.sqrt(expiry).reshape(-1, 1) if calc_std else 1.0
            # the numpy indices name the skew memo, their device copies gather
            index, index_next, _ = expiry_tenor.get_index(expiry)
            at, at_next, alpha = expiry_tenor.device_index(expiry, shared.one)

            # need to calculate the correct way to query the vol surface
            if moneyness is None:
                moneyness = 0.0 * shared.one
            else:
                if rate_code[FACTOR_INDEX_SubType][1] == 'Sticky_Strike':
                    atm_ref = torch.lerp(surface['ATM_Ref'][at], surface['ATM_Ref'][at_next], alpha)
                    moneyness = torch.log(moneyness / atm_ref)

            if rate_code[FACTOR_INDEX_SubType][0] == 'Skew':
                params = ('ATM_Vol', 's', 'L', 'R', 'C', 'D', 'lam', 'rho')
                vol_prior, vol_post = (calc_skew(moneyness, tuple(i), *(surface[k][d] for k in params))
                                       for i, d in ((index, at), (index_next, at_next)))
                return torch.lerp(vol_prior, vol_post, alpha) * time_modifier

            elif rate_code[FACTOR_INDEX_SubType][0] == 'SVI':
                k_m_prior = moneyness - surface['m'][at]
                var_prior = surface['a'][at] + surface['b'][at] * (
                        surface['rho'][at] * k_m_prior + torch.sqrt(k_m_prior ** 2 + surface['sigma'][at] ** 2))
                k_m_post = moneyness - surface['m'][at_next]
                var_post = surface['a'][at_next] + surface['b'][at_next] * (
                        surface['rho'][at_next] * k_m_post + torch.sqrt(
                    k_m_post ** 2 + surface['sigma'][at_next] ** 2))
                return torch.sqrt(torch.lerp(var_prior, var_post, alpha)) * time_modifier
        else:
            surface, rate_code, moneyness_tenor = shared.t_Buffer[key_code]
            if moneyness is None:
                # the at-the-money coordinate: zero on a log or relative axis, one on a ratio
                ratio = rate_code[FACTOR_INDEX_SubType][0] not in ('Malz', 'Relative_Forward')
                moneyness = shared.one * (1.0 if ratio else 0.0)
            index, _, alpha = moneyness_tenor.get_index(moneyness)
            # each expiry's row offset into the flattened surface, made on the device
            size = moneyness_tenor.tenor.size
            vol_index = index + torch.arange(0, expiry.size * size, size, dtype=torch.int32,
                                             device=shared.one.device).reshape(-1, 1)

            vol_index_next = torch.clamp(vol_index + 1, 0, surface.shape[0] - 1)
            # each path's node off its own surface
            path = torch.arange(surface.shape[-1], device=shared.one.device)
            val = torch.lerp(surface[vol_index, path], surface[vol_index_next, path], alpha)
            if rate_code[FACTOR_INDEX_SubType][0] == 'Malz':
                val = torch.sqrt(val)
                if key_code[-1]:
                    val = val * shared.one.new(np.sqrt(expiry).reshape(-1, 1))
            return val

    @staticmethod
    def rate(code, moneyness, expiry, shared, calc_std=False):
        keys = []
        for rate in code:
            if rate[FACTOR_INDEX_SubType][0] in ['SVI', 'Skew']:
                keys.append((rate[FACTOR_INDEX_SubType][0], tuple(rate[:1] + tuple(rate[1]))))
            else:
                keys.append(('vol2d', rate[:2]))

        key_code = ('vol_time_grid', tuple(keys), tuple(expiry), calc_std)

        if key_code not in shared.t_Buffer:
            # one vol stack, the code's first: either a svi/skew surface's params or a flat surface
            rate = code[0]
            if rate[FACTOR_INDEX_SubType][0] in ['SVI', 'Skew']:
                shared.t_Buffer[key_code] = ({x.name[-1]: VolSurface._values(rate, x, shared)
                                              for x in rate[FACTOR_INDEX_Offset]}, rate, calc_std)
            else:
                shared.t_Buffer[key_code] = VolSurface._flat(VolSurface._values(
                    rate, rate[FACTOR_INDEX_Offset], shared), rate, expiry, shared, calc_std)

        return VolSurface._moneyness(moneyness, expiry, key_code, shared)

    @staticmethod
    def tenor_rate(code, moneyness, expiry, tenor, shared, calc_std=False):
        key_code = ('vol3d', tuple([x[:2] for x in code]),
                    tuple(expiry.flatten()), tenor, calc_std)

        if key_code not in shared.t_Buffer:
            spread = VolSurface._tenor_blend(code, tenor, shared)

            surface = spread.reshape(-1, code[0][FACTOR_INDEX_Moneyness_Index].tenor.size,
                                     spread.shape[-1])
            flat_vol_time = VolSurface._interp(surface, code[0], expiry, calc_std).reshape(
                -1, spread.shape[-1])

            shared.t_Buffer[key_code] = (flat_vol_time, code[0], code[0][FACTOR_INDEX_Moneyness_Index])

        return VolSurface._moneyness(moneyness, expiry, key_code, shared)

    @staticmethod
    def cap_rate(code, moneyness, expiry, tenor, shared, calc_std=False):
        key_code = ('vol3d_cap', tuple([x[:2] for x in code]), tenor, calc_std, tuple(expiry.flatten()))

        if key_code not in shared.t_Buffer:
            spread = VolSurface._tenor_blend(code, tenor, shared)
            shared.t_Buffer[key_code] = spread.reshape(
                -1, code[0][FACTOR_INDEX_Moneyness_Index].tenor.size, spread.shape[-1])

        surface = shared.t_Buffer[key_code]
        result = []
        for exp, mon in zip(expiry, moneyness):
            time_exp = key_code[:-1] + tuple(exp)
            if time_exp not in shared.t_Buffer:
                flat_vol_time = VolSurface._interp(
                    surface, code[0], exp, calc_std).reshape(-1, surface.shape[-1])
                shared.t_Buffer[time_exp] = (flat_vol_time, code[0], code[0][FACTOR_INDEX_Moneyness_Index])
            result.append(VolSurface._moneyness(mon, exp, time_exp, shared))

        return torch.stack(result)


def hermite_interpolation_tensor(t, rate_tensor):
    rate_diff = (rate_tensor[:, 1:, :] - rate_tensor[:, :-1, :])
    time_diff = t[:, 1:, :] - t[:, :-1, :]

    # calc r_i
    r_i = ((rate_diff[:, :-1, :] * time_diff[:, 1:, :]) / time_diff[:, :-1, :] +
           (rate_diff[:, 1:, :] * time_diff[:, :-1, :]) / time_diff[:, 1:, :]) / (
                  t[:, 2:, :] - t[:, :-2, :])
    r_1 = ((rate_diff[:, 0] * (t[:, 2, :] + t[:, 1, :] - 2.0 * t[:, 0, :])) / time_diff[:, 0, :] -
           (rate_diff[:, 1] * time_diff[:, 0, :]) / time_diff[:, 1, :]) / (t[:, 2, :] - t[:, 0, :])

    r_n = (-1.0 / (t[:, -1, :] - t[:, -3, :])) * (
            (rate_diff[:, -2] * time_diff[:, -1, :]) / time_diff[:, -2, :] -
            (rate_diff[:, -1] * (2.0 * t[:, -1, :] - t[:, -2, :] - t[:, -3, :])) / time_diff[:, -1, :])

    ri = torch.cat([torch.unsqueeze(r_1, dim=1), r_i, torch.unsqueeze(r_n, dim=1)], dim=1)

    # zero
    zero = torch.unsqueeze(torch.zeros_like(r_1), dim=1)
    # calc g_i
    gi = torch.cat([time_diff * ri[:, :-1, :] - rate_diff, zero], dim=1)
    # calc c_i
    ci = torch.cat([2.0 * rate_diff - time_diff * (ri[:, :-1, :] + ri[:, 1:, :]), zero], dim=1)

    return gi, ci


def hermite_knots(t):
    """`hermite_interpolation_tensor`'s time terms by knot `j`, a row per knot, its indices clamped
    to the grid: the steps from `j - 1`, `j` and `j + 1`, the spans about `j` and `j + 1`, and the
    first and last slopes' lever and span, each the same operation on the same knots."""
    n = t.shape[1]
    time_diff, span = t[0, 1:, 0] - t[0, :-1, 0], t[0, 2:, 0] - t[0, :-2, 0]
    ends = [t[:, 2, :] + t[:, 1, :] - 2.0 * t[:, 0, :], t[:, 2, :] - t[:, 0, :],
            -1.0 / (t[:, -1, :] - t[:, -3, :]), 2.0 * t[:, -1, :] - t[:, -2, :] - t[:, -3, :]]
    k = torch.arange(n, device=t.device)
    return torch.stack([time_diff[(k + d).clamp(0, n - 2)] for d in (-1, 0, 1)] +
                       [span[(k + d).clamp(0, n - 3)] for d in (-1, 0)] +
                       [end.reshape(1).expand(n) for end in ends], dim=-1)


# Graph operations - needed for dependency solving

def topological_sort(graph_unsorted, canonical=False):
    """Move each node whose edges are all resolved onto the sorted sequence, repeatedly. DESTROYS
    `graph_unsorted` and returns the sorted keys. Each pass visits the nodes in insertion order, or
    `canonical`, in their own sorted order, so the result is a function of the graph alone.
    """

    graph_sorted = []

    # Run until the unsorted graph is empty.
    while graph_unsorted:

        acyclic = False
        for node, edges in (sorted(graph_unsorted.items()) if canonical else list(graph_unsorted.items())):
            for edge in edges:
                if edge in graph_unsorted:
                    break
            else:
                acyclic = True
                del graph_unsorted[node]
                graph_sorted.append(node)

        if not acyclic:
            raise RuntimeError("A cyclic dependency occurred")

    return graph_sorted


# Data transformation utilities for constructing cashflows, calculating accruals etc.

def get_fieldname(field, obj):
    """Needed to evaluate nested fields - e.g. collateral fields"""
    if isinstance(obj, str):
        # a table completed from its declarations reads 'null': no rows, so it names nothing
        return []
    if isinstance(field, tuple):
        if len(field) == 1:
            # a table's row that is not an object names no factor; its deal's validation names it
            rows = [row for row in obj if isinstance(row, dict)] if isinstance(obj, list) else obj
            try:
                return [element.get(field[0]) for element in rows if element.get(field[0])]
            except:
                return [obj[field[0]]] if obj.get(field[0]) else []
        else:
            return get_fieldname(field[1:], obj[field[0]] if obj.get(field[0]) else ({} if len(field) > 2 else [{}]))
    else:
        return [obj[field]] if obj.get(field) else []


def check_rate_name(name):
    """Name as a tuple; rate names are upper case."""
    return tuple([x.upper() for x in name]) if type(name) == tuple else tuple(name.split('.'))


def check_tuple_name(factor):
    """Opposite of check_rate_name - used to make sure the name is a flat name"""
    return '.'.join((factor.type,) + factor.name) if type(factor.name) == tuple else factor


def own_curve_name(currency, price_factors):
    """`currency`'s own curve in a `Price Factors` section: the one its `FxRate` names, its own code
    where that names none or the section holds no `FxRate` for it."""
    return (price_factors.get('FxRate.{}'.format(currency)) or {}).get('Interest_Rate') or currency


#: The positional name-prefix chain, head type to tail type: a curve's tail is itself (a spread chain),
#: a 0D spot's is the basis riding it.
NESTED = {'InterestRate': 'InterestRate', 'InflationRate': 'InflationRate', 'FxRate': 'ObservedBasis',
          'EquityPrice': 'ObservedBasis', 'CommodityPrice': 'ObservedBasis'}
BASIS_COMPOSABLE_TYPES = tuple(head for head, tail in NESTED.items() if tail == 'ObservedBasis')


def check_scope_name(factor):
    """Uses check_tuple_name but makes sure TF can use the result as a scope name"""
    return check_tuple_name(factor).translate(
        str.maketrans({'#': '_', ':': '_', ' ': '_', '(': '_', '/': '_', '+': '_', '%': '_', '*': '_', ')': '_'}))


def check_fx_name(fx_correlation):
    """The sorted pair name and the sign to read a correlation with: FX rates are named
    alphabetically, so a pair the other way round reads -rho off the sorted factor."""
    ccy1, ccy2 = fx_correlation
    return (1.0, (ccy1, ccy2)) if ccy1 < ccy2 else (-1.0, (ccy2, ccy1))


def spot_model_pair(underlying, currency, base):
    """`(the token a spot model's law describes, the token it is priced in)` for an FX pair, the
    second `None` where that is the base and so names no block of its own.

    An `FxRate` is a currency priced in the base, so a pair with a BASE LEG is its non-base token
    priced in the base. A CROSS - neither leg the base - is the ALPHABETICALLY LATER token priced in
    the EARLIER: EUR/ZAR is the rand priced in the euro whichever way the deal is written and
    whichever way the book stores the surface. The axis is a property of the two CURRENCIES, so one
    pair has one law on every book that is not based on a leg of it, and a fit and a deal cannot
    pick different ones off a spelling.

    The comparison is on `check_rate_name` tuples, so a flat name and a checked one cannot disagree.

    An UNKNOWN base REFUSES, and so does a name that is not one currency: a composed rate has no
    pair to be the later token of, and a key built from three tokens is a factor nothing writes.
    """
    if base is None:
        raise ValueError(
            'a spot model is keyed off the pair\'s NON-BASE token, and this book\'s base currency '
            'is not known here, so {}/{} cannot be resolved. A book declares it at System '
            'Parameters.Base_Currency, in its market data file or its explicit block; a deal is '
            'stamped with it by Calculation.set_deal_structures'.format(
                '.'.join(check_rate_name(underlying)), '.'.join(check_rate_name(currency))))
    pair = check_rate_name(underlying) + check_rate_name(currency)
    if len(pair) != 2:
        raise ValueError(
            'a spot model describes ONE rate of a pair of currencies, and {} / {} is {} tokens. A '
            'composed rate - a spot plus an ObservedBasis tail - has no pair to be a leg of, and '
            'the key would name a factor nothing writes'.format(
                '.'.join(check_rate_name(underlying)), '.'.join(check_rate_name(currency)),
                len(pair)))
    if pair[0] == check_rate_name(base)[0]:
        return currency, None
    if pair[1] == check_rate_name(base)[0]:
        return underlying, None
    return max(pair), min(pair)


def spot_model_currency(underlying, currency, base):
    """The KEY an FX pair's spot-model parameters are filed under: the pair's NON-BASE token, or
    `<later>.<earlier>` for a cross - `...Parameters.ZAR` is ZAR priced in the base and
    `...Parameters.ZAR.EUR` is ZAR priced in EUR.

    A pair with a base leg keeps the one-token key, so no existing document or factor moves. The
    answer comes back in the caller's own spelling - a dotted name for a flat call, a tuple for a
    checked one - since the engine, discovery and the calibration speak tuples and the runner reads
    flat names off a document.
    """
    law, priced_in = spot_model_pair(underlying, currency, base)
    if priced_in is None:
        return law
    return '{}.{}'.format(law, priced_in) if isinstance(underlying, str) else (law, priced_in)


def spot_model_factor(model, key):
    """The factor `model`'s parameters for `key` are filed under, in the caller's spelling: a
    `Factor` for a checked tuple, its dotted name for a flat one."""
    factor = Factor(model + 'ModelParameters', key)
    return factor if isinstance(key, tuple) else '.'.join(factor)


def implied_correlation(factor, sign=1.0, absent=0.0):
    """The market implied correlation between a rate pair, read off the `Correlation` price factor
    `Factor_dep` carries. `None` is an unauthored pair, which reads `absent`.

    `sign` is the reverse-pair flip `check_fx_name` resolved at compile: a correlation is named on
    the sorted currency pair, so a deal running the other way reads -rho off the same factor."""
    return sign * factor.current_value()[0] if factor is not None else absent


# The least-squares calibration node: the box algebra, the damped Newton, the implicit-function backward and the artifact
def on_box(x, lower, upper, tol=1e-4):
    """`(on the lower edge, on the upper edge)` as two masks: within `tol` of a bound relative to
    the box's width, an infinite half-width taking the finite side's and `max(1, |x|)` where both
    are infinite. The KKT active set and the on-guard flag read the same edge."""
    x, lower, upper = (np.asarray(v, dtype=float) for v in (x, lower, upper))
    span = np.where(np.isfinite(upper), upper, 0.0) - np.where(np.isfinite(lower), lower, 0.0)
    edge = tol * np.where(np.isfinite(upper) | np.isfinite(lower),
                          np.abs(span), np.maximum(1.0, np.abs(x)))
    return x - lower <= edge, upper - x <= edge


def active_set(x, lower, upper, g, tol=1e-4):
    """The KKT active set at `x` as a boolean mask - the coordinates the BOX holds: on a bound
    (`on_box`) AND the objective's gradient `g = J^T r` pointing into it.

    Both conditions, because either alone is wrong: a solver stops a hair short of a floor it is
    jammed against, and a coordinate resting against a bound the data pulls away from is free.
    """
    low, high = on_box(x, lower, upper, tol)
    g = np.asarray(g, dtype=float)
    return (low & (g > 0.0)) | (high & (g < 0.0))


def active_bounds(labels, x, lower, upper, g):
    """One line per coordinate `active_set` holds - a CALIBRATION statement, reported whether or
    not quote sensitivities were asked for: the data is pushing that parameter through a bound, so
    the surface wants something outside the box and the number written there is not a fitted one.
    """
    held = active_set(x, lower, upper, g)
    return ['{} HELD at {:.6g} on its {} bound {:.6g}, gradient {:+.3e} pushing into it'.format(
        labels[i], x[i], 'lower' if g[i] > 0.0 else 'upper',
        lower[i] if g[i] > 0.0 else upper[i], g[i]) for i in np.flatnonzero(held)]


def damped_newton(residual, theta, n_iter, tol, halvings, standing=None):
    """Solve `residual(theta) = 0` for a `{Factor: tensor}` of curve nodes, in float64.

    The curves are flattened into ONE system, so a projection curve solved against a discount curve
    in the same call is a single Jacobian. That Jacobian comes from autograd on the residual - one
    backward pass per benchmark gives a row - which is the same derivative the implicit function
    theorem needs, so the residual is written once and differentiated twice.

    Damping is a backtracking line search on the residual's max-norm: full step first, halved until
    it decreases. Near the root Newton takes the full step.

    Returns the nodes and the Newton steps taken. `standing`, the curve standing on the solve's
    knots flat in `theta`'s order (`bootstrappers.InterestRate.seed_factor`), is returned as it
    stands in no step where the convergence test passes at it; otherwise the solve runs from
    `theta` as it does with none.

    `n_iter`, `tol` and `halvings` are declared fields of the block being solved.
    """
    keys = list(theta)
    sizes = [theta[key].numel() for key in keys]

    def unflatten(flat):
        return dict(zip(keys, flat.split(sizes)))

    def newton(x):
        """`(x, residual, step)` at `x`, the Newton step off a Jacobian of a backward per row."""
        x = x.detach().requires_grad_(True)
        f = residual(unflatten(x))
        jacobian = torch.stack([torch.autograd.grad(f[i], x, retain_graph=True)[0]
                                for i in range(f.numel())])
        return x, f, torch.linalg.solve(jacobian, f.detach())

    x = torch.cat([theta[key].detach() for key in keys])
    if standing is not None:
        written, _, step = newton(torch.tensor(standing, dtype=x.dtype, device=x.device))
        # taken only where it is already the root, never as a start: a solve that iterates is
        # the cold one, so it is a function of its quotes whatever stood before it
        if step.abs().max() <= tol:
            return unflatten(written.detach()), 0
    for iteration in range(n_iter):
        x, f, step = newton(x)

        # convergence is tested on the step BEFORE the line search: a step this small is inside the
        # linear solve's own rounding, and a residual at noise level cannot decrease again
        if step.abs().max() <= tol:
            return unflatten((x - step).detach()), iteration + 1

        norm = f.detach().abs().max()
        damping = 1.0
        for _ in range(halvings + 1):
            trial = x.detach() - damping * step
            if residual(unflatten(trial)).abs().max() < norm:
                break
            damping *= 0.5
        else:
            raise ValueError('Curve bootstrap: no damped Newton step reduces the residual '
                             '(iteration {}, residual {:.6g}): state quotes a curve can hold, or '
                             'more Damping_Halvings'.format(iteration, float(norm)))
        x = trial

    raise ValueError('Curve bootstrap: {} Newton iterations without converging: state quotes a '
                     'curve can hold, or more N_Iter'.format(n_iter))


def split_theta(benchmarks, theta):
    """The flat solved vector back as the `{Factor: nodes}` the residual takes, in `solve_for`
    order - which is the order `CalibrationSolve` concatenated it in."""
    sizes = [benchmarks.tenors[factor].size for factor in benchmarks.solve_for]
    return dict(zip(benchmarks.solve_for, theta.split(sizes)))


def residual_jacobians(benchmarks, theta):
    """The residual at `theta` and its Jacobians: `dF/dtheta` (n x n), `dF/dq` (n x m) and after
    them `dF/dc` for each connected factor `c` the residual reads (`benchmarks.connected`, none on a
    curve set).

    One backward pass per benchmark gives every one. Materialising the whole `dF/dq` costs nothing
    over contracting one cotangent through it, which is why `CalibrationSolve.backward`, the
    artifact's calibration Jacobian and its drift metric all read this one function.

    Every `grad` retains the graph: the residual's subgraph is shared with the forward pass
    (`pv_fixed_cashflows` memoizes its payment tensor in `Factor_dep`), so freeing it would take the
    forward pass's graph with it.
    """
    x = torch.cat([theta[factor] for factor in benchmarks.solve_for]).detach().requires_grad_(True)
    residual = benchmarks(split_theta(benchmarks, x))
    rows = [torch.autograd.grad(residual[i], [x, benchmarks.quotes, *benchmarks.connected.values()],
                                retain_graph=True) for i in range(residual.numel())]
    return (residual, *(torch.stack(column) for column in zip(*rows)))


def calibration_jacobian(benchmarks, theta):
    """`dtheta/dq` at the fixed point.

    The implicit function theorem in matrix form, `dtheta/dq = -(dF/dtheta)^-1 (dF/dq)` - which is
    `CalibrationSolve.backward`'s arithmetic with every cotangent solved at once. No second solve:
    the fixed point is where the forward pass left it, so this costs one Newton iteration.

    `dF/dtheta` has to be invertible, which is a ROOT FIND's property; a least-squares fixed point
    would contract a pseudo-inverse instead. `J` is n x m and nothing assumes the two are equal.

    Over a COUPLED SET this is the whole block matrix, so `dtheta_2/dq_1` falls out of the one
    inverse - see `coupled_sets`.
    """
    with torch.enable_grad():
        _, d_theta, d_quote = residual_jacobians(benchmarks, theta)
    return -torch.linalg.solve(d_theta, d_quote)


def vmapped_jacobian(terms, x, retain_graph=False):
    """dr/dx from an evaluated residual: one batched backward over the rows, which is the per-row
    loop's answer at a fifth of its cost on this graph. `x` a tensor, or a list laid side by side."""
    eye = torch.eye(terms.numel(), dtype=terms.dtype, device=terms.device)
    grads = torch.autograd.grad(terms, x, eye, is_grads_batched=True, retain_graph=retain_graph)
    return torch.cat(grads, 1) if isinstance(x, list) else grads[0]


class CalibrationSolve(torch.autograd.Function):
    """The bootstrap as one differentiable node: quotes in, calibrated nodes out.

    FORWARD IS THE ORDINARY SOLVE - `damped_newton` and nothing else - so enabling quote gradients
    cannot move a mark. Autograd runs `forward` with grad mode off, which the solve needs on for its
    own Jacobian, so it is re-enabled here and the iteration's graph discarded with it.

    BACKWARD IS THE IMPLICIT FUNCTION THEOREM, never an unrolled solver. At the fixed point
    `F(theta*, q) = 0`, so `dtheta/dq = -(dF/dtheta)^-1 (dF/dq)` and a cotangent `v = dL/dtheta*`
    contracts to

        w = (dF/dtheta)^-T v      then      dL/dq = -(dF/dq)^T w

    Both come from `residual_jacobians` at `(theta*, q)`. The residual is written once and
    differentiated twice, so the quote derivative cannot drift from the solve's own, nor from the
    `dtheta/dq` an artifact publishes. The Jacobian is recomputed at theta* rather than reused from
    the last Newton step, which was taken at the iterate before it.

    A factor another family solved on the tape and the residual reads (`benchmarks.connected`) is a
    further input `c`, its cotangent `-(dF/dc)^T w`, so autograd carries
    `dtheta/dq_c = -(dF/dtheta)^-1 (dF/dc)(dc/dq_c)` on through the solve that wrote `c`: the two
    solves in turn, not one system.

    The iterations the solve took are left on `benchmarks.iterations` for the family's report.
    """

    @staticmethod
    def forward(ctx, benchmarks, seed, standing, n_iter, tol, halvings, quotes, *connected):
        with torch.enable_grad():
            theta, benchmarks.iterations = damped_newton(
                benchmarks, seed, n_iter, tol, halvings, standing)
        ctx.benchmarks, ctx.theta = benchmarks, theta
        return torch.cat([theta[factor] for factor in benchmarks.solve_for])

    @staticmethod
    def backward(ctx, cotangent):
        with torch.enable_grad():
            _, d_theta, *d_inputs = residual_jacobians(ctx.benchmarks, ctx.theta)
            w = torch.linalg.solve(d_theta.t(), cotangent)
        return (None,) * 6 + tuple(-(d_input.t() @ w) for d_input in d_inputs)


class CalibrationArtifact(object):
    """One calibration of one coupled set, frozen as an operator - `(theta*, J, q0, timestamp)` and
    the compiled benchmark set the first two were read off.

    `theta*` is the solved node vector in `solve_for` order, `J` is `dtheta/dq` at that fixed point
    (exact by the implicit function theorem), `q0` the quote vector it was fitted at, in percent.
    Between two fits a small tick propagates linearly: `theta ~ theta* + J (q_now - q0)`, one matvec.

    IT COVERS THE SET, NOT THE BLOCK. `members` are the `Market Prices` blocks that solve as one
    system, in the order their quotes and nodes are concatenated in, and `J` is the whole block
    matrix. A partial ride is unrepresentable - one theta, one q0, one drift number for the set.

    `timestamp` is REPORTED rather than read: it reaches no number and no hash, so a wall clock
    cannot make two runs disagree.

    Plan-side and content-addressed. `key` is the SLOT (`plan_key`), so every tick of one strip
    lands on the same slot and a re-authored strip addresses a different one. `artifact_id` is the
    slot plus the quotes fitted at, so it MOVES with every refit and is a replay coordinate.

    Nothing here mutates. `ride` is a pure function of this artifact and the quotes it is handed,
    stored nowhere, so two EXECUTEs off one `(artifact, q_now)` are bit-identical; a refit publishes
    a NEW artifact into the same slot.

    It holds tensors and a compiled deal tree, so it cannot live in `Price Factors` and cannot be
    serialised: it lives in the config's `ArtifactStore`, in the session that bootstrapped. A
    fresh context has none and the first tick REFUSES rather than pricing something else.
    """

    def __init__(self, key, members, theta, jacobian, quotes, benchmarks, tolerance, drift=None):
        # `config` imports from this module, so the package edge runs one way only
        from . import content_hash

        self.key = key
        self.members = tuple(members)
        self.theta = theta
        self.jacobian = jacobian
        self.quotes = quotes
        self.benchmarks = benchmarks
        self.tolerance = tolerance
        self.drift = drift
        self.timestamp = pd.Timestamp.utcnow()
        self.artifact_id = content_hash({'key': key, 'quotes': quotes.tolist()})

    def replacing(self, previous):
        """Score what `previous`, the artifact this one takes the slot of, would have been worth
        by now: `theta_refit - theta_ridden` is how far the operator had drifted when it was
        replaced, and the ridden theta's benchmark residual says the same in the space the
        tolerance is declared in. Both are kept ON this artifact, so the record of how stale the
        last calibration got travels with its replacement."""
        name = ' + '.join(self.members)
        if previous is None:
            logging.info('{} refit: artifact {} published, nothing in the slot to score'.format(
                name, self.artifact_id[:12]))
            return self
        ridden = previous.ride(self.quotes)
        self.drift = {
            'tick': float((self.quotes - previous.quotes).abs().max()),
            'theta': float((self.theta - ridden).abs().max()),
            'quote': float(self.mispricing(ridden, self.quotes).abs().max()),
            'rode': previous.artifact_id, 'fitted': previous.timestamp}
        logging.info(
            '{} refit: artifact {} (fitted {}) rode a {:.4g}% tick to a drift of {:.3g} in theta '
            'and {:.3g}% in quote space (solver Tol {:.3g}), replaced by {}'.format(
                name, previous.artifact_id[:12], previous.timestamp, self.drift['tick'],
                self.drift['theta'], self.drift['quote'], self.tolerance, self.artifact_id[:12]))
        return self

    @property
    def factors(self):
        """The curves this operator carries, in the order `theta` concatenates them."""
        return self.benchmarks.solve_for

    @property
    def jacobian_norm(self):
        """`||J||inf`, the induced max-row-sum norm - the conversion between the quote-space units
        `Drift_Tolerance` is declared in and the curve units a desk reads staleness in, since
        `||theta_ridden - theta_refit||inf <= ||J||inf ||r||inf` to first order."""
        return float(self.jacobian.abs().sum(dim=1).max())

    def ride(self, quotes):
        """`theta* + J (q_now - q0)` - the operator. Pure, and a matvec."""
        return self.theta + self.jacobian @ (quotes - self.quotes)

    def nodes(self, theta, factor):
        """One member curve's slice of a set-wide theta, as the numpy column a price factor is."""
        return split_theta(self.benchmarks, theta)[factor].detach().cpu().numpy()

    def mispricing(self, theta, quotes):
        """Every benchmark's residual at `(theta, quotes)`, in QUOTE SPACE: the move in that
        benchmark's own quote, in percent, that would close it. Exact at any theta and any quote.

        The set was compiled at `q0`, and needs no re-compile to be scored elsewhere: a benchmark's
        PV is affine in its own quote at fixed theta (measured in `_carry_quotes`, second difference
        exactly zero), so

            F(theta, q) = F(theta, q0) + (dF/dq)(q - q0)

        holds with no remainder - provided `dF/dq` is taken at the theta being scored.
        `residual_jacobians` re-differentiates HERE, at the ridden theta, for about an eighth of a
        refit. Reusing the `dF/dq` stored at `theta*` is cheaper by one backward
        and misses by `(d2F/dtheta dq) dtheta dq` - the same order as the residual it estimates -
        reading low (0.886 of the truth at worst) on the tick shapes the tolerance exists to refuse.

        Dividing each row by its own quote sensitivity is what makes `Drift_Tolerance` a number a
        desk can set. It is a row max rather than a diagonal, so a family whose benchmarks are not
        one-quote-each stays expressible.
        """
        with torch.enable_grad():
            residual, _, d_quote = residual_jacobians(
                self.benchmarks, split_theta(self.benchmarks, theta))
        d_quote = d_quote.detach()
        return ((residual.detach() + d_quote @ (quotes - self.quotes)) /
                d_quote.abs().amax(dim=1))


class LRUCache(object):
    """The `size` most recently used values by key, locked across threads."""

    def __init__(self, size):
        self.size = size
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        """The value under `key`, now the most recently used, or None."""
        with self.lock:
            if key not in self.entries:
                return None
            self.entries.move_to_end(key)
            return self.entries[key]

    def put(self, key, value):
        """`value` filed under `key`, the least recently used dropped past `size`; returns it."""
        with self.lock:
            self.entries[key] = value
            self.entries.move_to_end(key)
            if len(self.entries) > self.size:
                self.entries.popitem(last=False)
            return value

    def __setitem__(self, key, value):
        self.put(key, value)


class ArtifactStore(object):
    """Calibration artifacts under their plan keys - the PlanCache's discipline for the other half
    of a prepared job.

    Bounded and least-recently-used, because an artifact is a refit and never the record of
    anything - the replay tuple is that. Locked because a slot is written by whatever thread ran the
    bootstrap and read by whatever runs the EXECUTE.

    Content-addressed, so an entry is immutable under its key: a refit REPLACES the artifact in a
    slot. A moved quote NUMBER keeps the slot, which is what makes a ride possible, while a
    re-authored quote SET addresses a different one and finds it empty.

    `covering` returns CANDIDATES - every artifact holding that curve, most-recently-used first -
    and never picks one: the caller recomputes each candidate's slot off the market data standing
    now. Two artifacts can cover one curve at once (a Hermite job and a linear one).

    Scanned rather than indexed by factor: an index can disagree with the store, and this holds 32.
    """

    def __init__(self, size=32):
        self.size = size
        self.artifacts = OrderedDict()
        self.lock = threading.Lock()

    def __getstate__(self):
        # an artifact cannot be serialised and a lock cannot cross a process: a copy is cold
        return {'size': self.size}

    def __setstate__(self, state):
        self.__init__(state['size'])

    def put(self, artifact):
        """File `artifact` in its slot, scored against whatever held the slot before it."""
        with self.lock:
            artifact.replacing(self.artifacts.get(artifact.key))
            self.artifacts[artifact.key] = artifact
            self.artifacts.move_to_end(artifact.key)
            if len(self.artifacts) > self.size:
                self.artifacts.popitem(last=False)
            return artifact.key

    def get(self, key):
        with self.lock:
            if key not in self.artifacts:
                return None
            self.artifacts.move_to_end(key)
            return self.artifacts[key]

    def covering(self, factor):
        with self.lock:
            return [self.artifacts[key] for key in reversed(self.artifacts)
                    if factor in self.artifacts[key].factors]


class Residual:
    """The operand frame a least-squares calibration answers to: named parameters as a flat vector
    over a fitted box, and the KKT free set the quote contraction is taken over. `LeastSquaresSolve`
    solves and differentiates whatever subclasses it - the families differ in the residual rows and
    in nothing here.

    `keys` and `sizes` are the parameter dict's own order; `labels` is one name per flat coordinate,
    so a coordinate the box holds is named; `edges` is the (lower, upper) box the fit moved in; and
    `split` is the one place the flat vector comes apart, so a factor leaf cannot be handed the
    wrong slice of the vector the Jacobian was read off. A stage-driven fit carries its own label
    format and overrides `labels`.
    """

    keys = ()
    sizes = ()
    edges = None

    @property
    def labels(self):
        return ['{}[{}]'.format(key, i) if size > 1 else key
                for key, size in zip(self.keys, self.sizes) for i in range(size)]

    def interior(self, x, g):
        """The free coordinates at `(x, g)` - what the KKT active set does not hold on a bound."""
        return np.flatnonzero(~active_set(x, self.edges[0], self.edges[1], g)).tolist()

    def split(self, theta):
        """`{name: tensor}` in the parameter dict's own order, sharing theta's graph."""
        return dict(zip(self.keys, theta.split(self.sizes)))

    def unflatten(self, theta):
        """`{name: numpy}` in the parameter dict's own order - the shape `save_params` takes."""
        return {name: value.detach().cpu().numpy() for name, value in self.split(theta).items()}


class LeastSquaresSolve(torch.autograd.Function):
    """A least-squares calibration as one differentiable node: quotes in, calibrated parameters out.

    The operand is the calibration - `solve()` for theta*, `__call__(x)` for the residual at it,
    `interior(x, g)` for the coordinates the box leaves free, `labels` to name them - so the two
    families differ in the operand and in nothing here.

    FORWARD IS THE ORDINARY SOLVE, re-enabling the grad mode autograd turns off around it, so
    asking for quote gradients cannot move theta*.

    BACKWARD IS THE IMPLICIT FUNCTION THEOREM at a stationarity point rather than a root: what is
    held fixed is `g = J^T r = 0`, and dropping the term in `d(J^T)/dtheta . r` - Gauss-Newton,
    second order on these residuals - leaves `(J^T J) dtheta/dq = -J^T dr/dq`, a cotangent `v`
    contracting as `dL/dq = -(dr/dq)^T J (J^T J)^+ v`. THE BOX IS PART OF THAT FIXED POINT: the
    condition at theta* is KKT, so the contraction is taken over `interior` alone and a coordinate
    the box holds has `dtheta/dq` zero. It runs on the COLUMN-SCALED Jacobian `J/||J_:,j||` - the
    `x_scale='jac'` matrix the solve steps on - at `Jacobian_Rcond` on ITS singular values, so one
    number cuts one matrix here and in the identification table, and `J (J^T J)^+` being `(J^+)^T`
    one `pinv` says both.

    Every quote delta is logged beside the share of it lying in the null space `Jacobian_Rcond`
    discards - minimum-norm being a CONVENTION there, and one in the scaled metric.

    Both Jacobians come from ONE fresh evaluation at `(theta*, q)` through `autograd.grad` and not
    off `.grad`, which accumulates across the optimizer's evaluations and would be a path sum; they
    are MEMOED, theta* not moving between cotangents. Every `grad` retains the graph, for the
    reason `CalibrationSolve` gives.

    REFUSED: `create_graph`, the backward carrying no second derivative; and `||J^T r||` over the
    free coordinates above `Stationarity_Tol`, `solve` being free to return the seed.
    """

    @staticmethod
    def column_scale(jacobian):
        """`(J/||J_:,j||, ||J_:,j||)` - the `x_scale='jac'` matrix `least_squares` itself steps on,
        which is what both the identification table and the quote contraction read. An all-zero column
        keeps unit scale rather than dividing by nothing."""
        norms = jacobian.norm(dim=0)
        norms = torch.where(norms > 0.0, norms, torch.ones_like(norms))
        return jacobian / norms, norms

    @staticmethod
    def null_basis(scaled, norms, rcond):
        """An orthonormal basis of the null space of the UNSCALED Jacobian at the declared cutoff - the
        right singular vectors the cutoff DISCARDS, mapped back by `D^-1` and re-orthonormalised.

        The pseudo-inverse is minimum-norm in the metric the solve steps in, so the part of a quote
        delta lying here is that CONVENTION and not anything the quotes identify.
        """
        _, values, right = torch.linalg.svd(scaled, full_matrices=True)
        dropped = torch.ones(right.shape[0], dtype=torch.bool, device=right.device)
        dropped[:values.numel()] = values <= rcond * values.max()
        basis = (right[dropped] / norms).t()
        return torch.linalg.qr(basis)[0] if basis.shape[1] else basis

    @staticmethod
    def forward(ctx, calibration, rcond, stationarity, *quotes):
        with torch.enable_grad():
            theta = calibration.solve()
        ctx.calibration, ctx.theta, ctx.quotes = calibration, theta, quotes
        ctx.rcond, ctx.stationarity, ctx.memo = rcond, stationarity, None
        return theta

    @staticmethod
    def backward(ctx, cotangent):
        # grad mode here means `create_graph` - a second differentiation Gauss-Newton cannot give
        if torch.is_grad_enabled():
            raise Exception('Calibration: create_graph is not supported - the backward is a '
                            'Gauss-Newton contraction and carries no second derivative')
        calibration = ctx.calibration
        with torch.enable_grad():
            if ctx.memo is None:
                x = ctx.theta.detach().requires_grad_(True)
                residual = calibration(x)
                eye = torch.eye(residual.numel(), dtype=x.dtype, device=x.device)
                jacobian = vmapped_jacobian(residual, x, retain_graph=True).double()
                slope = jacobian.t() @ residual.detach().double()
                free = calibration.interior(x.detach().cpu().numpy(), slope.cpu().numpy())
                inner = jacobian[:, free]
                gradient = float(slope[free].norm())
                held = [name for i, name in enumerate(calibration.labels) if i not in set(free)]
                logging.info(
                    '  quote sensitivity: ||J^T r|| {:.3e} against ||r|| {:.3e} over {} rows and '
                    '{} fitted coordinates{} - the Gauss-Newton contraction is exact where the '
                    'first is zero'.format(
                        gradient, float(residual.detach().norm()), residual.numel(), x.numel(),
                        '' if not held else ', {} of them HELD by the box ({}), whose quote '
                                            'derivative is zero'.format(len(held), ', '.join(held))))
                if gradient > ctx.stationarity:
                    raise Exception(
                        'Calibration: theta* is not stationary - ||J^T r|| is {:.6g} against a '
                        'Stationarity_Tol of {:.6g}, so the implicit function theorem does not '
                        'hold there'.format(gradient, ctx.stationarity))
                scaled, norms = LeastSquaresSolve.column_scale(inner)
                columns = torch.cat([column.reshape(residual.numel(), -1)
                                     for column in torch.autograd.grad(
                        residual, ctx.quotes, eye, is_grads_batched=True,
                        retain_graph=True)], 1).double()
                pseudo = torch.linalg.pinv(scaled, rtol=ctx.rcond)
                ctx.memo = (residual, free, norms, pseudo.t(),
                            -(pseudo @ columns) / norms[:, None],
                            LeastSquaresSolve.null_basis(scaled, norms, ctx.rcond))
            residual, free, norms, contraction, delta, null = ctx.memo
            v = cotangent.double()[free]
            projected = null @ (null.t() @ delta)
            logging.info(
                '  quote deltas, minimum-norm in the COLUMN-SCALED metric over a {}-dimensional '
                'null space - the share lying in it is that convention and not identified:'.format(
                    null.shape[1]))
            for j, descriptor in enumerate(calibration.descriptors):
                value = float(v @ delta[:, j])
                logging.info(
                    '    {}: dV/dq {:+.6g}, direction share {:.3f}, value share {}'.format(
                        descriptor, value,
                        float(projected[:, j].norm() / delta[:, j].norm()),
                        'n/a' if value == 0.0 else
                        '{:+.3f}'.format(float(v @ projected[:, j]) / value)))
            grads = torch.autograd.grad(
                residual, ctx.quotes, retain_graph=True,
                grad_outputs=-(contraction @ (v / norms)).to(residual.dtype))
        return (None, None, None) + grads


if __name__ == '__main__':
    pass
