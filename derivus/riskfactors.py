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

# import standard libraries
import logging
import itertools
import numpy as np
import pandas as pd

from . import utils
from .schema import F, declared_defaults, offered
from scipy.interpolate import RectBivariateSpline
from scipy.special import ndtr

#: The methods `Factor1D.check_interpolation` implements - what a curve factor routed through
#: `Price Factor Interpolation` may be set to. Listed by the classes that opt in.
INTERPOLATION_METHODS = ('HermiteRT', 'Hermite', 'LinearRT', 'Linear')

#: What a routed factor is built with where the section names none for it - `interpolation_scheme`'s
#: fallback below, and `Factor1D.check_interpolation`'s own last branch.
INTERPOLATION_DEFAULT = 'Linear'

#: The moves a desk reads a factor's risk per - `(size, relative to the factor's level, words)` -
#: one of which a class declares as `risk_move`; None reads per unit of the factor as stored.
PERCENT = (0.01, True, 'per 1%')
BASIS_POINT = (1e-4, False, 'per bp')
VOL_POINT = (0.01, False, 'per vol point')

# map the names of various factor interpolations to something simpler
factor_interp_map = {
    'CubicSplineCurveInterpolation': 'Hermite',
    'HermiteInterpolationCurveGetValue': 'Hermite',
    'LinearInterFlatExtrapCurveGetValue': 'Linear',
    'LogLinearCurveInterpolation': 'LinearRT',
    'CubicSplineOnXTimesYCurveInterpolation': 'HermiteRT',
    'HermiteRTInterpolationCurveGetValue': 'HermiteRT',
    'NaturalCubicSplineCurveInterLinearExtrap': 'Hermite',
    'LogNaturalCubicSplineCurveInterFlatExtrap': 'HermiteRT',
    'HermiteRT': 'HermiteRT',
    'Hermite': 'Hermite',
    'LinearRT': 'LinearRT',
    'Linear': 'Linear',
    'LinearExtrapolate': 'LinearExtrapolate'
}


def interpolation_scheme(name):
    """The scheme `Factor1D.check_interpolation` builds a curve under for the method `name` a
    section or a factor states (`factor_interp_map`), `INTERPOLATION_DEFAULT` for one it names none
    or none known."""
    return factor_interp_map.get(name, INTERPOLATION_DEFAULT)


class Factor0D(object):
    """Represents an instantaneous Rate (0D) risk factor"""
    risk_move = None

    def __init__(self, param):
        self.param = param
        self.delta = 0.0

    def get_subtype(self):
        return None

    def spot_days(self):
        """The business days from a day to its spot date: the `Settlement_Days` this factor states,
        else its class declares, zero on a class declaring none."""
        return declared_defaults(type(self), self.param).get('Settlement_Days', 0)

    def spot_calendar(self, calendars):
        """The business days of the calendar this factor names in `Holiday_Calendar`, else Monday to
        Friday, as a `numpy.busdaycalendar`."""
        bus_day = utils.business_day(calendars, self.param.get('Holiday_Calendar'))
        return np.busdaycalendar() if bus_day is None else bus_day.calendar

    def get_tenor_indices(self):
        '''
        Returns this factor's indices - always 0.0 for a spot rate. Whatever this returns is
        what the tenors parameter of current_value accepts.
        '''

        return np.array([[0.0]])

    def current_value(self, tenors=None, offset=0.0):
        return np.array([self.param['Spot'] + self.delta])


class Factor1D(object):
    """Represents a risk factor with a term structure (1D)"""
    risk_move = None

    def __init__(self, param):
        """Sets up the tenor grid and the interpolation scheme.

        One scheme over the whole curve, unless `Near_Interpolation`, `Near_Date` and a base_date
        are all present: then two are stacked, split on the near index (the day count accrual to
        `Near_Date` clipped to the tenor range, right-inserted less one). Each is fitted on its own
        slice - the near leg on `[:near_idx_end+1]`, whose +1 keeps the near tenor in the near leg,
        and the far leg on `[near_idx_end:]`.
        """
        self.param = dict(param)
        self.tenors = self.get_tenor()
        self.base_date = self.param.get('base_date')
        self.delta = np.zeros_like(self.tenors)

        # not used unless we interpolate different parts of the curve differently
        near_interp = self.param.get('Near_Interpolation')  # e.g. 'LinearRT'
        if near_interp and self.param.get('Near_Date') and self.base_date is not None:
            near_interp = interpolation_scheme(near_interp)
            near_date = self.param['Near_Date']  # implement parse
            near_tenor = np.clip(
                utils.DayCount.accrual(
                self.base_date, (near_date - self.base_date).days, utils.DayCount.code(self.param['Day_Count'])),
                self.tenors.min(), self.tenors.max()
            )
            near_idx_end = self.tenors.searchsorted(near_tenor, side='right') - 1
            # stack 2 interpolation types split on the near index (note we add 1 to the near tenor)
            self.interpolation = [(0, near_idx_end, self.check_interpolation(
                near_interp, self.tenors[:near_idx_end+1],
                self.param['Curve'].array[:near_idx_end+1, 1])),
                (near_idx_end, self.tenors.size-1, self.check_interpolation(
                    self.param.get('Interpolation'), self.tenors[near_idx_end:],
                    self.param['Curve'].array[near_idx_end:, 1]))
            ]
        else:
            # regular interpolation type
            self.interpolation = [self.check_interpolation(
                self.param.get('Interpolation'), self.tenors,
                self.param.get('Curve', utils.Curve([], [(0.0, 0.0)])).array[:, 1])]

    def get_tenor(self):
        """Gets the tenor points stored in the Curve attribute"""
        curve = self.param['Curve']
        if curve is None or not isinstance(curve, utils.Curve):
            self.param['Curve'] = utils.Curve([], [(0.0, 0.0)])
            return self.param['Curve'].array[:, 0]

        # deduplicate onto a fresh Curve so a shared parse's Curve is never mutated
        tenors = np.unique(curve.array[:, 0])
        if (tenors.size != curve.array.shape[0]
                or not np.array_equal(tenors, curve.array[:, 0])
                or curve.array.dtype != np.float64):
            rates = np.interp(tenors, *curve.array.T)
            self.param['Curve'] = utils.Curve(curve.meta, np.vstack((tenors, rates)).T)
        return self.param['Curve'].array[:, 0]

    def get_tenor_indices(self):
        '''
        Returns this factor's indices - for a curve, the tenor points themselves. Whatever this
        returns is what the tenors parameter of current_value accepts.
        '''
        return self.tenors.reshape(-1, 1)

    def get_subtype(self):
        return self.param.get('Sub_Type')

    def get_day_count_accrual(self, ref_date, time_in_days):
        """The years this factor's day count accrues over `time_in_days` days from `ref_date`."""
        return utils.DayCount.accrual(ref_date, time_in_days, self.get_day_count())

    def check_interpolation(self, interpolation, tenors, rates):
        """The scheme `interpolation` reads `rates` at `tenors` under, refused in a sentence where
        it cannot read them: a Hermite slope takes three knots, and a rate times tenor is nothing at
        a knot at tenor zero whatever its rate."""
        if interpolation in ('Hermite', 'HermiteRT') and tenors.size < 3:
            raise ValueError(
                '{} interpolation takes a slope through three knots, and a curve routed to it holds '
                '{}: route that curve Linear, or give it a third knot'.format(
                    interpolation, tenors.size))
        if interpolation in ('LinearRT', 'HermiteRT') and tenors[0] <= 0.0:
            raise ValueError(
                '{} interpolation reads a rate times its tenor, which is nothing at a knot at tenor '
                'zero whatever its rate, so a curve routed to it with a knot there reads no rate '
                'there: route that curve Linear or Hermite, or start it after tenor zero'.format(
                    interpolation))
        if interpolation == 'HermiteRT':
            g, c = utils.hermite_interpolation(tenors, rates * tenors)
            return 'HermiteRT', g, c
        elif interpolation == 'Hermite':
            g, c = utils.hermite_interpolation(tenors, rates)
            return 'Hermite', g, c
        elif interpolation == 'LinearRT':
            return ('LinearRT',)
        elif interpolation == 'LinearExtrapolate':
            return ('LinearExtrapolate',)
        else:
            return ('Linear',)

    @staticmethod
    def interpolate(tenors, tenor_segment, values, interp):
        if interp[0] in ['HermiteRT', 'Hermite']:
            index = np.searchsorted(tenor_segment, tenors, side='right') - 1
            index_next = np.clip(index + 1, 0, tenor_segment.size - 1)
            dt = np.clip(tenor_segment[index_next] - tenor_segment[index], 1 / 365.0, np.inf)
            m = np.clip((tenors - tenor_segment[index]) / dt, 0.0, 1.0)
            g, c = interp[1:]
            rate, denom = (values * tenor_segment, tenors) if interp[0] == 'HermiteRT' else (
                values, 1.0)
            val = rate[index] * (1.0 - m) + m * rate[index_next] + m * (
                    1.0 - m) * g[index] + m * m * (1.0 - m) * c[index]
            return val / denom
        elif interp[0] == 'LinearRT':
            return np.interp(tenors, tenor_segment, tenor_segment * values)/tenors
        elif interp[0] == 'LinearExtrapolate' and tenor_segment.size > 1:
            val = np.interp(tenors, tenor_segment, values)
            s0 = (values[1] - values[0]) / (tenor_segment[1] - tenor_segment[0])
            s1 = (values[-1] - values[-2]) / (tenor_segment[-1] - tenor_segment[-2])
            val = np.where(tenors < tenor_segment[0], values[0] + s0 * (tenors - tenor_segment[0]), val)
            return np.where(tenors > tenor_segment[-1], values[-1] + s1 * (tenors - tenor_segment[-1]), val)
        else:
            return np.interp(tenors, tenor_segment, values)

    def current_value(self, tenor_index=None, offset=0.0):
        """Returns the value of the rate at each tenor point (if set) else returns what's
        stored in the Curve parameter"""
        bumped_val = self.param['Curve'].array[:, 1] + self.delta
        # get the tenors - make sure it's in range
        tenors = ((np.array(tenor_index) if tenor_index is not None else self.tenors) + offset).clip(
            self.tenors.min(), self.tenors.max())
        values = []
        nseg = len(self.interpolation)
        if nseg>1:
            for k, interp in enumerate(self.interpolation):
                start_index, end_index, interp_params = interp
                end_mask = (tenors <= self.tenors[end_index]) if k==nseg-1 else (tenors < self.tenors[end_index])
                subsegment = tenors[(tenors >= self.tenors[start_index]) & end_mask]
                sub_tenor = self.tenors[start_index:end_index+1]
                sub_values = bumped_val[start_index:end_index+1]
                values.append(Factor1D.interpolate(subsegment, sub_tenor, sub_values, interp_params))

            return np.concatenate(values)
        else:
            return Factor1D.interpolate(tenors, self.tenors, bumped_val, self.interpolation[0])


class Factor2D(object):
    """Represents a risk factor that's a surface (2D) - Currently this is only vol surfaces"""
    risk_move = VOL_POINT
    svi_params = ['ATM_Ref', 'a', 'b', 'rho', 'm', 'sigma']
    skew_params = ['ATM_Vol', 'ATM_Ref', 's', 'L', 'R', 'C', 'D', 'lam', 'rho']
    #: The log-moneyness nodes every Malz x-grid refines FROM.
    malz_seed_grid = np.array([-0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5], dtype=float)
    #: The vol error the refinement drives each midpoint below. `bootstrappers.FXVol` lets a
    #: block override it and falls back to THIS, so the two cannot be different numbers.
    malz_tol = 1e-4

    def __init__(self, param):
        # default empty surfaces to 1%
        if 'Surface' not in param or not param['Surface'].array.any():
            param['Surface'] = utils.Curve([], [[0, 0, 0.01]])

        self.param = param
        self.flat = None
        self.index_map = {}
        self.update()

    @staticmethod
    def get_day_count():
        """hardcode the daycount for dividend rates to act/365"""
        return utils.DayCount.ACT365

    def get_subtype(self):
        return (self.param.get('Surface_Type', 'Explicit'),
                self.param.get('Moneyness_Rule', 'Sticky_Moneyness'))

    def get_tenor(self):
        """Gets the tenor points stored in the Curve attributes"""
        params = self.svi_params if self.get_subtype()[0] == 'SVI' else self.skew_params
        return np.unique([self.param[x].array[:, 0] for x in params])

    def update(self):
        self.expiry = self.get_expiry()
        if self.solves_delta_surface():
            # a block carrying deltas is UNSOLVED: solve here, on a grid refined against these
            # numbers. One bootstrapped by `bootstrappers.FXVol` arrives solved on its pinned
            # grid and falls straight through
            skews = self.malz_skews(self.param['Delta_Surface'].array, self.expiry,
                                    self.premium_adjusted(self.param))
            self.param['Surface'] = utils.Curve([], self.malz_surface(skews, self.malz_grid(skews)))

        self.moneyness = self.get_moneyness()
        self.vols = self.get_vols()
        self.tenor_ofs = np.array([len(x) for x in self.index_map.values()])

    def get_moneyness(self):
        """Gets the moneyness points stored in the Surface attribute"""
        return np.unique(self.param['Surface'].array[:, 0])

    def get_expiry(self):
        """Gets the expiry points stored in the Surface attribute"""
        # an UNSOLVED Malz block carries its expiries on the delta surface; a solved one on the
        # log-moneyness Surface, like every other subtype
        return np.unique(self.param['Delta_Surface' if self.solves_delta_surface()
                                    else 'Surface'].array[:, 1])

    def solves_delta_surface(self):
        """Whether this block still has to run the Malz solver - a Malz surface CARRYING deltas.

        `Surface_Type` says two things and only one is about the solver: it names the moneyness
        convention the engine reads at (log(F/K), term-interpolated in total variance), and it says
        a delta smile is the form the block was authored in. A block bootstrapped by
        `bootstrappers.FXVol` is the first without the second - it carries the solved
        log-moneyness `Surface` on a pinned x-grid, and re-solving would move it on every tick.
        """
        deltas = self.param.get('Delta_Surface')
        return self.get_subtype()[0] == 'Malz' and deltas is not None and deltas.array.any()

    @classmethod
    def premium_adjusted(cls, block):
        """Whether `block`'s delta pillars are premium-adjusted: its stated `Premium_Adjusted`, else
        the one this class declares, a blank reading as omitted."""
        return (block.get('Premium_Adjusted') or offered(cls.fields)['Premium_Adjusted']) == 'Yes'

    @classmethod
    def malz_skews(cls, delta_surface, expiries, premium_adjusted):
        """`{T: skew}` - one prepared wing pair per expiry of a (delta, expiry, vol) surface.

        Vols are clipped to 1e-4 so a zero or negative quote cannot divide by zero downstream.
        """
        return {T: cls.malz_skew(delta_surface[delta_surface[:, 1] == T][:, 0],
                                 delta_surface[delta_surface[:, 1] == T][:, 2].clip(min=1e-4), T,
                                 premium_adjusted)
                for T in expiries}

    @staticmethod
    def malz_skew(delta, vol, T, premium_adjusted):
        """One expiry's delta smile, split into the two wings `malz_sigma` interpolates over.

        The pillars are FORWARD deltas: premium-adjusted ((K/F)N(d2) for a call) where
        `premium_adjusted`, else plain (N(d1)). +-0.5 labels that convention's delta-neutral
        straddle, |delta| = 0.5 exp(-sigma^2 T/2) at K = F exp(-sigma^2 T/2) premium-adjusted and a
        true 0.5 at K = F exp(sigma^2 T/2) plain, so the label is replaced here by the delta it
        stands for and `x_atm` is that strike's log(F/K). A wing missing its ATM node gets it
        mirrored.

        A smile carrying both labels at different vols quotes two ATM numbers and the +0.5 one
        wins, setting `delta_atm` and hence where every other node sits; the -0.5 vol is still read
        as that wing's node.
        """
        d, v = np.asarray(delta, dtype=float), np.asarray(vol, dtype=float)
        order = np.argsort(d)
        d, v = d[order], v[order]

        atm = np.isclose(np.abs(d), 0.5)
        if not atm.any():
            raise ValueError('Malz skew missing ATM label (+-0.5).')
        sigma_atm = float(v[atm][-1])  # ascending d, so [-1] is the PREFERRED +0.5 label
        x_atm = 0.5 * sigma_atm * sigma_atm * T
        delta_atm = 0.5 * np.exp(-x_atm) if premium_adjusted else 0.5
        d = np.where(atm, np.sign(d) * delta_atm, d)

        # both wings need the ATM node - a smile quoted on one side only is mirrored onto the other
        for side in (-1.0, 1.0):
            if not np.any(np.isclose(d, side * delta_atm)):
                d, v = np.append(d, side * delta_atm), np.append(v, sigma_atm)
        order = np.argsort(d)
        d, v = d[order], v[order]

        return {'d_put': d[d <= 0.0], 'v_put': v[d <= 0.0],
                'd_call': d[d >= 0.0], 'v_call': v[d >= 0.0],
                'sigma_atm': sigma_atm, 'delta_atm': delta_atm, 'premium_adjusted': premium_adjusted,
                'x_atm': x_atm if premium_adjusted else -x_atm}

    @staticmethod
    def malz_delta(skew, T, x, iterations=64):
        """The delta each log-moneyness x = log(F/K) resolves to, as `(delta*, is_call, bracketed)`.

        The vol at x is the fixed point of sigma = skew(delta(sigma, x)): the wing is piecewise
        linear in delta and the delta of the strike x names depends on the vol looked up, in the
        skew's convention - (K/F)N(d2) for a call and -(K/F)N(-d2) for a put premium-adjusted,
        N(d1) and -N(-d1) plain. x <= `x_atm` is the call wing, and each side is bracketed by its
        own extreme deltas - where the fixed point falls outside, the wing is CLAMPED to the nearer
        endpoint, which flat-extrapolates the smile beyond its widest quoted delta. Vectorised
        bisection.

        NOT DIFFERENTIABLE: a bisection's iterates are dyadic combinations of the bracket
        ENDPOINTS, so a tape through this loop reports the bracket's derivative rather than the
        root's. `bootstrappers.FXVol.carried_sigma` is the derivative twin.
        """
        x = np.asarray(x, dtype=float)
        sqrt_t = np.sqrt(T)
        is_call = x <= skew['x_atm']
        # premium-adjusted (K/F)N(+-d2), d2 = (x - sigma^2 T/2)/(sigma sqrt T); plain N(+-d1)
        half, scale = (-0.5, np.exp(-x)) if skew['premium_adjusted'] else (0.5, 1.0)

        def residual(delta):
            sigma = np.where(is_call, np.interp(delta, skew['d_call'], skew['v_call']),
                             np.interp(delta, skew['d_put'], skew['v_put']))
            d = (x + half * sigma * sigma * T) / (sigma * sqrt_t)
            return scale * np.where(is_call, ndtr(d), -ndtr(-d)) - delta

        lo = np.where(is_call, max(0.0, skew['d_call'].min()), skew['d_put'].min())
        hi = np.where(is_call, skew['d_call'].max(), min(0.0, skew['d_put'].max()))
        f_lo, f_hi = residual(lo), residual(hi)
        clamped = np.where(np.abs(f_lo) < np.abs(f_hi), lo, hi)

        left, f_left, right = lo.copy(), f_lo.copy(), hi.copy()
        for _ in range(iterations):
            middle = 0.5 * (left + right)
            f_middle = residual(middle)
            below = f_left * f_middle <= 0.0
            right = np.where(below, middle, right)
            left = np.where(below, left, middle)
            f_left = np.where(below, f_left, f_middle)

        bracketed = f_lo * f_hi <= 0.0
        return np.where(bracketed, 0.5 * (left + right), clamped), is_call, bracketed

    @classmethod
    def malz_sigma(cls, skew, T, x, iterations=64):
        """The Malz vol at EVERY log-moneyness x = log(F/K) of a grid - the wing read at `delta*`.
        `malz_delta` is the solve; this is the piecewise linear lookup on the side it names."""
        delta_star, is_call, _ = cls.malz_delta(skew, T, x, iterations)
        return np.where(is_call, np.interp(delta_star, skew['d_call'], skew['v_call']),
                        np.interp(delta_star, skew['d_put'], skew['v_put']))

    @classmethod
    def malz_error(cls, skew, T, nodes):
        """The vol error interpolating between `nodes` makes at each interval's midpoint.

        Measured in TOTAL VARIANCE, which is what the pricing path interpolates a Malz surface in.
        It is the criterion `malz_grid` refines against, and the measure of how well a PINNED grid
        still resolves a smile that has ticked since the grid was built.
        """
        middles = 0.5 * (nodes[:-1] + nodes[1:])
        variance = cls.malz_sigma(skew, T, nodes) ** 2 * T
        return np.abs(np.sqrt(np.interp(middles, nodes, variance) / T) -
                      cls.malz_sigma(skew, T, middles))

    @classmethod
    def malz_grid(cls, skews, tol=None):
        """`{T: x nodes}` - the log-moneyness grid the smile is resolved to `tol` vol on.

        A midpoint the current nodes cannot interpolate to `tol` becomes a node. Refinement is
        COMPILE-TIME work and its grid is part of the plan. Each expiry refines its own grid - a
        one-week smile needs nodes a ten-year one does not - which the flat surface carries as
        ragged rows.
        """
        grid = {}
        for T, skew in skews.items():
            nodes = cls.malz_seed_grid.copy()
            while True:
                missed = cls.malz_error(skew, T, nodes) > (cls.malz_tol if tol is None else tol)
                if not missed.any():
                    break
                nodes = np.sort(np.append(nodes, 0.5 * (nodes[:-1] + nodes[1:])[missed]))
            grid[T] = nodes
        return grid

    @classmethod
    def malz_surface(cls, skews, grid):
        """`[[x, T, vol], ...]` - the smile evaluated on a GIVEN log-moneyness grid.

        Separate from `malz_grid` because the two run at different times: the grid is refined once
        when the plan is compiled, this runs again on every tick that moves the quotes.
        """
        return [[x, T, vol] for T, nodes in grid.items()
                for x, vol in zip(nodes, cls.malz_sigma(skews[T], T, nodes))]

    @staticmethod
    def svi_variance(x, a, b, rho, m, sigma):
        """An SVI slice's variance at log-moneyness `x` - its vol squared, not its total variance."""
        return a + b * (rho * (x - m) + np.sqrt((x - m) ** 2 + sigma ** 2))

    @classmethod
    def vol_point(cls, block, point, tangent=False):
        """What a point of vol adds to the level column a vol surface `block` holds: the point on a
        vol column, `(vol + point)^2 - vol^2` on an SVI slice's variance `a`, `vol` the slice's
        at-the-money vol, or with `tangent` its first order in the point, `2 vol point`."""
        if block.get('Surface_Type', 'Explicit') != 'SVI':
            return point
        vol = np.sqrt(cls.svi_variance(0.0, *(block[x].array[:, 1] for x in cls.svi_params[1:])))
        return point * (2.0 * vol + (0.0 if tangent else point))

    @classmethod
    def augmented(cls, block, years):
        """`block`, a vol surface, with a pillar at each expiry of `years` it lacks, read off its
        own interpolation in expiry so it prices as it stood: linear in vol on an Explicit surface,
        in variance on a Malz one - solved first, its bootstrapped form. Between two pillars a Skew
        surface blends their vols at the strike read and an SVI one their variances, which no
        pillar interpolated in its parameters is, so each gains a pillar only past either end,
        where it reads its edge pillar."""
        surface = block.get('Surface_Type', 'Explicit')
        parameters = {'Skew': cls.skew_params, 'SVI': cls.svi_params}.get(surface)
        if parameters:
            tenors = block[parameters[0]].array[:, 0]
            years = [t for t in years if t < tenors[0] or t > tenors[-1]]

            def augment(curve):
                rows = curve.array
                return utils.Curve(curve.meta, rows.tolist() + [
                    [t, np.interp(t, rows[:, 0], rows[:, 1])] for t in years])

            return dict(block, **{name: augment(block[name]) for name in parameters})
        variance = surface == 'Malz'
        if variance and 'Delta_Surface' in block:
            deltas = block['Delta_Surface'].array
            skews = cls.malz_skews(deltas, np.unique(deltas[:, 1]), cls.premium_adjusted(block))
            block = dict({key: value for key, value in block.items() if key != 'Delta_Surface'},
                         Surface=utils.Curve([], cls.malz_surface(skews, cls.malz_grid(skews))))
        rows = block['Surface'].array
        expiries = np.unique(rows[:, 1])
        slices = {t: rows[rows[:, 1] == t] for t in expiries}

        def level(t, nodes):
            # a pillar read at moneyness `nodes` as the engine reads it: its vol, or its variance
            return np.interp(nodes, slices[t][:, 0], slices[t][:, 2] ** (2 if variance else 1))

        added = []
        for t in years:
            upper = int(np.searchsorted(expiries, t))
            if t in expiries:
                continue
            if upper in (0, len(expiries)):
                # flat in vol before the first pillar; past the last, flat in vol or in variance
                edge = expiries[min(upper, len(expiries) - 1)]
                nodes, vols = slices[edge][:, 0], slices[edge][:, 2] * (
                    np.sqrt(edge / t) if variance and upper else 1.0)
            else:
                low, high = expiries[upper - 1], expiries[upper]
                nodes = np.union1d(slices[low][:, 0], slices[high][:, 0])
                weight = (t - low) / (high - low)
                vols = np.sqrt(((1.0 - weight) * low * level(low, nodes) + weight * high * level(
                    high, nodes)) / t) if variance else (1.0 - weight) * level(
                    low, nodes) + weight * level(high, nodes)
            added.extend([x, t, vol] for x, vol in zip(nodes, vols))
        return dict(block, Surface=utils.Curve(block['Surface'].meta, rows.tolist() + added))

    def get_vols(self):
        """Uses flat extrapolation along moneyness and then linear interpolation along expiry"""
        surface = self.param['Surface'].array
        # sorted by moneyness within expiry (lexsort takes its primary key last)
        self.sorted_vol = surface[np.lexsort((surface[:, 0], surface[:, 1]))]
        self.index_map.clear()
        for element in self.sorted_vol:
            self.index_map.setdefault(element[1], []).append(element[0])
        self.flat = self.sorted_vol[:, 2]
        return np.array(
            [np.interp(self.moneyness, surface[surface[:, 1] == x][:, 0], surface[surface[:, 1] == x][:, 2])
             for x in self.expiry])

    def get_tenor_indices(self):
        '''
        Returns the sorted (moneyness, expiry) surface indices for an Explicit vol surface, else
        the SVI or Skew parameter tenors. Symmetric with current_value.
        '''
        if self.get_subtype()[0] == 'SVI':
            tau = self.get_tenor().reshape(-1, 1)
            return {x: tau for x in self.svi_params}
        elif self.get_subtype()[0] == 'Skew':
            tau = self.get_tenor().reshape(-1, 1)
            return {x: tau for x in self.skew_params}
        else:
            return self.sorted_vol[:, :2]

    def current_value(self, tenors=None, offset=0.0):
        """Returns the value of the vol surface"""
        if self.get_subtype()[0] == 'SVI':
            # "tenors" here is actually sampled moneyness for SVI surfaces - we already have tenors
            if tenors is not None:
                surf = []
                # loop over params and calculate the vols
                for t, atm_ref, a, b, rho, m, sigma in np.array(
                        [self.get_tenor()] + [self.param[x].array[:, 1] for x in self.svi_params]).T:
                    variance = self.svi_variance(tenors, a, b, rho, m, sigma)
                    surf.extend([[m, t, v] for m, v in zip(tenors, np.sqrt(variance))])
                return utils.Curve([2, 'default'], surf)

            return {x: self.param[x].array[:, 1] for x in self.svi_params}

        elif self.get_subtype()[0] == 'Skew':
            if tenors is not None:
                surf = []
                # similar to SVI - this is a parameterized vol surface
                for t, atm_vol, atm_ref, s, L, R, C, D, lam, rho in np.array(
                        [self.get_tenor()] + [self.param[x].array[:, 1] for x in self.skew_params]).T:

                    # Left wing
                    s2LC = s + 2.0 * L * C
                    gamma = s2LC / (-2.0 * C * lam)
                    beta = s2LC * (1.0 + 1.0 / lam)
                    alpha = atm_vol + C * ((s - beta) + C * (L - gamma))

                    # Right wing
                    s2RD = s + 2.0 * R * D
                    gamma_r = s2RD / (-2.0 * D * rho)
                    beta_r = s2RD * (1.0 + 1.0 / rho)
                    alpha_r = atm_vol + D * ((s - beta_r) + D * (R - gamma_r))

                    regions = [
                        lambda x: np.ones_like(x) * (alpha + C * (beta * (1.0 + lam) + gamma * (1.0 + lam) ** 2 * C)) if lam else atm_vol + C * (s + L * C),
                        lambda x: alpha + x * (beta + gamma * x) if lam else atm_vol + C * (s + L * C),
                        lambda x: atm_vol + x * (s + L * x),
                        lambda x: atm_vol + x * (s + R * x),
                        lambda x: alpha_r + x * (beta_r + gamma_r * x) if rho else atm_vol + D * (s + R * D),
                        lambda x: np.ones_like(x) * (alpha_r + D * (
                                beta_r * (1.0 + rho) + gamma_r * (1.0 + rho) ** 2 * D)) if rho else atm_vol + D * (s + R * D)
                    ]

                    conditions = [
                        (tenors <= (1 + lam) * C),
                        ((1 + lam) * C < tenors) & (tenors <= C),
                        (C < tenors) & (tenors <= 0.0),
                        (0 < tenors) & (tenors <= D),
                        (D < tenors) & (tenors <= (1 + rho) * D),
                        ((1 + rho) * D < tenors)
                    ]

                    vol = np.piecewise(tenors, conditions, regions)
                    surf.extend([[m, t, v] for m, v in zip(tenors, vol)])

                return utils.Curve([2, 'default'], surf)
            return {x: self.param[x].array[:, 1] for x in self.skew_params}

        else:
            if tenors is not None and self.expiry.size > 1 and self.moneyness.size > 1:
                interpolator = RectBivariateSpline(self.expiry, self.moneyness, self.vols, kx=1, ky=1)
                return np.array([interpolator(y + offset, x)[0][0] for x, y in tenors])

            return self.flat


class Factor3D(object):
    """Represents a risk factor that's a space (3D) - Things like swaption volatility spaces"""
    risk_move = VOL_POINT
    MONEYNESS_INDEX = 0
    EXPIRY_INDEX = 1
    TENOR_INDEX = 2

    def __init__(self, param):
        self.param = param
        self.update()

    def update(self):
        self.moneyness = self.get_moneyness()
        self.expiry = self.get_expiry()
        self.tenor = self.get_tenor()
        self.vols = self.get_vols()
        self.tenor_ofs = np.array([0, self.moneyness.size, self.moneyness.size + self.expiry.size])

    def get_subtype(self):
        return (self.param.get('Distribution_Type', 'Lognormal'), self.param.get('Shift', utils.Percent(0)))

    def get_moneyness(self):
        """Gets the moneyness points stored in the Surface attribute"""
        return np.unique(self.param['Surface'].array[:, self.MONEYNESS_INDEX])

    def get_expiry(self):
        """Gets the expiry points stored in the Surface attribute"""
        return np.unique(self.param['Surface'].array[:, self.EXPIRY_INDEX])

    def get_tenor(self):
        """Gets the tenor points stored in the Surface attribute"""
        return np.unique(self.param['Surface'].array[:, self.TENOR_INDEX])

    @classmethod
    def augmented(cls, block, years):
        """`block`, a vol space, written as the grid the engine reads - every node of each of its
        three columns, the expiry the second - with a slice at each expiry of `years` it lacks,
        read off that grid node by node linearly in expiry and flat past either end, so it prices
        as it stood."""
        space = cls(block)
        # `get_vols` lays a space out by its columns last to first, whatever each column names
        last, first = (np.unique(block['Surface'].array[:, column]) for column in (2, 0))
        expiry = np.union1d(space.expiry, years)
        vols = np.apply_along_axis(lambda node: np.interp(expiry, space.expiry, node), 1,
                                   space.vols.reshape(last.size, space.expiry.size, -1))
        return dict(block, Surface=utils.Curve(block['Surface'].meta, [
            [x, t, y, vol] for (y, t, x), vol in zip(
                itertools.product(last, expiry, first), vols.ravel())]))

    def get_vols(self):
        """Uses flat extrapolation along moneyness and then linear interpolation along expiry"""
        vols = []
        for tenor in self.tenor:
            surface = self.param['Surface'].array[self.param['Surface'].array[:, self.TENOR_INDEX] == tenor]
            for x in self.expiry:
                exp_surface = surface[surface[:, self.EXPIRY_INDEX] == x]
                if not exp_surface.any():
                    expiries = np.unique(surface[:, self.EXPIRY_INDEX])
                    nearest_expiry = expiries[expiries.searchsorted(x).clip(0, expiries.size - 1)]
                    exp_surface = surface[surface[:, self.EXPIRY_INDEX] == nearest_expiry]
                sigma = exp_surface[:, 3]
                mns = exp_surface[:, self.MONEYNESS_INDEX]
                vol = np.interp(self.moneyness, mns, sigma)
                vols.append(vol)

        return np.array(vols)

    def get_tenor_indices(self):
        return np.array(list(itertools.product(self.tenor, self.expiry, self.moneyness)))

    def current_value(self, tenors=None, offset=0.0):
        """
        Returns the value of the vol space. Symmetric with get_tenor_indices:
        current_value(get_tenor_indices()) is the list of corresponding vols.
        """
        if tenors is not None and self.expiry.size > 1 and self.moneyness.size > 1:
            interpolator = [RectBivariateSpline(
                self.expiry, self.moneyness, vol.reshape(self.expiry.size, -1), kx=1, ky=1)
                for vol in self.vols.reshape(self.tenor.size, -1)]
            interp_vols = []
            for tenor in tenors:
                index = np.clip(self.tenor.searchsorted(
                    tenor[self.TENOR_INDEX], side='right') - 1, 0, self.tenor.size - 1)
                index_p1 = np.clip(index + 1, 0, self.tenor.size - 1)
                val = np.interp(
                    tenor[self.TENOR_INDEX], self.tenor[[index, index_p1]],
                    np.dstack([interpolator[index](tenor[self.EXPIRY_INDEX], tenor[self.MONEYNESS_INDEX]),
                               interpolator[index_p1](tenor[self.EXPIRY_INDEX],
                                                      tenor[self.MONEYNESS_INDEX])]).flatten())
                interp_vols.append(val)
            return np.array(interp_vols)

        return self.vols.ravel()


class FxRate(Factor0D):
    """
    Represents the price of a currency relative to the base currency (snapped at end of day).
    """
    #: a price: its level is positive, so a print of it that is not is no print
    positive = True
    risk_move = PERCENT
    fields = [
        F('Domestic_Currency', 'Text', default='',
          description='Not read: a rate is priced in the base currency, whatever this states'),
        F('Interest_Rate', 'Text', default='',
          description='The currency\'s own curve, which its forward and a blank discount curve read, '
                      'its own code where blank'),
        F('Spot', 'Float', default=0.0, bind='value', description='Spot rate in base currency'),
        F('Settlement_Days', 'Integer', default=2,
          description='Business days from a day to its spot date on a pair of this currency against USD'),
        F('Holiday_Calendar', 'Text', default='',
          description='Name of the calendar in the calendar file this currency settles on')
    ]

    def get_repo_curve_name(self, default):
        return utils.check_rate_name(self.param.get('Interest_Rate') or default)


class FuturesPrice(Factor0D):
    """
    Spot price of a single listed futures contract. Used when a deal references the price of one
    specific futures by name rather than a forward curve indexed by maturity.
    """
    risk_move = PERCENT
    fields = [
        F('Price', 'Float', default=0.0, bind='value',
          description='The current settlement price of the futures contract in its quote currency')
    ]

    def current_value(self, tenors=None, offset=0.0):
        return np.array([self.param['Price']])


class PriceIndex(Factor0D):
    """
    Used to represent things like CPI/Stock Indices etc.
    """
    positive = True
    risk_move = PERCENT
    fields = [
        F('Index', 'Curve', default=None,
          description='Series of (date, value) pairs, the date an excel integer'),
        F('Next_Publication_Date', 'Date', default='',
          description="The day the index's next value is published, later publications following "
                      'every `Publication_Period`'),
        F('Last_Period_Start', 'Date', default='',
          description='The start of the latest period the index has a published value for, which '
                      'is the value it reads today'),
        F('Publication_Period', 'Text', default='Monthly', values=['Monthly', 'Quarterly'],
          description='How often the index is published, monthly or quarterly'),
        F('Currency', 'Text', default='', description='The currency this factor is denominated in')
    ]

    def __init__(self, param):
        super(PriceIndex, self).__init__(param)
        # the start date for excel's date offset
        self.start_date = utils.excel_offset
        # the offset to the latest index value
        self.last_period = self.param['Last_Period_Start'] - self.start_date
        self.latest_index = np.where(self.param['Index'].array[:, 0] >= self.last_period.days)[0]

    def current_value(self, tenors=None, offset=0.0):
        return np.array([self.param['Index'].array[self.latest_index[0]][1]] if self.latest_index.any()
                        else [self.param['Index'].array[-1][1]])

    def get_reference_value(self, ref_date):
        query = float((ref_date - self.start_date).days)
        return np.interp(query, *self.param['Index'].array.T)

    def get_last_publication_dates(self, base_date, time_grid):
        roll_period = pd.DateOffset(months=3) \
            if self.param['Publication_Period'] == 'Quarterly' else pd.DateOffset(months=1)
        last_date = base_date + pd.DateOffset(days=time_grid[-1])
        publication = pd.date_range(self.param['Last_Period_Start'], last_date, freq=roll_period)
        next_publication = pd.date_range(self.param['Next_Publication_Date'], last_date + roll_period, freq=roll_period)
        eval_dates = [(base_date + pd.DateOffset(days=t)).to_datetime64() for t in time_grid]
        return publication[np.searchsorted(next_publication.tolist(), eval_dates, side='right')]


class EquityPrice(Factor0D):
    """
    This is just the equity price on a particular end of day
    """
    positive = True
    risk_move = PERCENT
    fields = [
        F('Issuer', 'Text', default='',
          description="The issuer the share belongs to, read by nothing, no share moving on "
                      "its issuer's default"),
        F('Respect_Default', 'Text', default='Yes', values=['Yes', 'No'],
          description="Whether the share jumps on its issuer's default, accepted and not read"),
        F('Jump_Level', 'Percent', default=0.0,
          description="The share's jump on its issuer's default as a percent of its price, read "
                      'by nothing: no share jumps on a default, so the exposure carries no '
                      "wrong-way risk on the share"),
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Interest_Rate', 'Text', default='', description='The equity repo curve, its currency\'s own where blank'),
        F('Spot', 'Float', default=0.0, bind='value',
          description='Spot price in the specified Currency'),
        F('Settlement_Days', 'Integer', default=3,
          description='Business days from a day to its spot date on a deal on this share'),
        F('Holiday_Calendar', 'Text', default='',
          description='Name of the calendar in the calendar file its spot date counts business days on')
    ]

    #: a share names its curve as a rate does, `default` where it names none
    get_repo_curve_name = FxRate.get_repo_curve_name

    def get_currency(self):
        return utils.check_rate_name(self.param['Currency'])


class CommodityPrice(EquityPrice):
    """
    This is just the commodity description. We don't use the price defined here
    we instead use the forwardPrice linked to the reference price. We just need this object
    to read the carry curve and the currency
    """
    #: power and crude have printed below zero
    positive = False
    fields = [
        F('Spot', 'Float', default=0.0, bind='value',
          description='Spot price in the specified Currency'),
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Interest_Rate', 'Text', default='',
          description='The repo/lease (carry funding) curve, its currency\'s own where blank'),
        F('Forward_Rate', 'Text', default='',
          description='The carry curve; falls back to Currency when blank')
    ]

    def get_carry_curve_name(self):
        return utils.check_rate_name(
            self.param['Forward_Rate'] if self.param.get('Forward_Rate') else self.param['Currency'])


class ObservedBasis(Factor0D):
    """
    Represents the implied basis between two related observables (e.g. LME spot
    fix vs CME-derived synthetic spot for platinum), expressed as the price-level
    offset b(t) such that one observable = the other + b(t). The observed parent is
    the factor's own name minus its last period (e.g. ObservedBasis.PLATINUM_CME.LME_CME
    is observed against CommodityPrice.PLATINUM_CME). The state is exposed as the spot value.
    """
    fields = [F('Spot', 'Float', default=0.0, bind='value',
                description='Initial basis level $b_0$'),
              F('Chained_Basis', 'Text', default='',
                description='Name of the factor this one is chained to, another basis or the '
                            'primary itself; blank for none'),
              F('Chained_Lag', 'Integer', default=0,
                description='Rows back at which this factor\'s law references its declared '
                            'link: 0 (same row) simulates the link first, 1 steps off the link\'s '
                            'PREVIOUS row and orders nothing')]


class ForwardPriceSample(Factor0D):
    """
    This is just the sampling method for Forward Prices
    """
    fields = [
        F('Offset', 'Integer', default=0, description='Calendar day offset'),
        F('Holiday_Calendar', 'Text', default='',
          description='Name of the calendar to use in the calendar xml file'),
        F('Sampling_Convention', 'Text', default='ForwardPriceSampleDaily',
          values=['ForwardPriceSampleDaily', 'ForwardPriceSampleBullet'],
          description='`ForwardPriceSampleDaily` samples every business day of a period, '
                      '`ForwardPriceSampleBullet` once on its last business day')
    ]

    def current_value(self, tenors=None, offset=0.0):
        return np.array([self.param['Offset']])

    def get_holiday_calendar(self):
        return self.param.get('Holiday_Calendar')

    def get_sampling_convention(self):
        return self.param.get('Sampling_Convention')


class Correlation(Factor0D):
    """The market implied correlation between the two rates its name pairs, e.g.
    `Correlation.FxRate.USD.ZAR/ReferencePrice.BRENT_OIL-IPE.USD`."""
    fields = [F('Value', 'Float', default=0.0, bind='value',
                description='Market implied correlation between the two rates the name pairs')]

    def current_value(self, tenors=None, offset=0.0):
        return np.array([self.param.get('Value', 0.0) + self.delta])


class Fixings(Factor0D):
    """Observed historical prints for one index (`Fixings.<index>`, e.g. `Fixings.FxRate.EUR`,
    `Fixings.EquityPrice.EQ`, `Fixings.InterestRate.USD`). `Values` is `bind='value'`, so daily
    prints move `values_hash` alone and leave `plan_hash` untouched."""
    fields = [
        F('Values', 'DateList', default='null', bind='value',
          parts=[
              F('Date', 'Date', description='The day the print was observed'),
              F('Value', 'Float', description='The printed level observed on that day')],
          description='Observed prints keyed by date (`[[date, value], ...]`), fed by the prints '
                      'fold or authored in market data'),
    ]

    def current_value(self, tenors=None, offset=0.0):
        values = self.param.get('Values')
        if not values or not values.data:
            return np.array([0.0])
        return np.array([(int((pd.Timestamp(d) - utils.excel_offset).days), float(v))
                         for d, v in sorted(values.data.items())], dtype=np.float64).ravel()

    def get_fixing(self, date):
        """The print recorded on `date`, or None when absent."""
        values = self.param.get('Values')
        if not values or not values.data:
            return None
        val = values.data.get(pd.Timestamp(date).normalize())
        return float(val) if val is not None else None

    def dates_until(self, base_date):
        """`{pd.Timestamp: float}` for every print on or before `base_date`."""
        values = self.param.get('Values')
        if not values or not values.data:
            return {}
        cutoff = pd.Timestamp(base_date).normalize()
        return {pd.Timestamp(d).normalize(): float(v)
                for d, v in values.data.items() if pd.Timestamp(d).normalize() <= cutoff}


class DividendRate(Factor1D):
    """
    Represents the Dividend Yield risk factor
    """
    risk_move = BASIS_POINT
    fields = [
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Curve', 'Curve', default=None, bind='value', description='Continuous dividend yield')
    ]

    def __init__(self, param):
        super(DividendRate, self).__init__(param)
        tenor_delta = (1.0 / np.array(self.tenors[:-1]).clip(1e-5, np.inf)) - \
                      (1.0 / np.array(self.tenors[1:]).clip(1e-5, np.inf))
        self.tenor_delta = np.hstack((tenor_delta, [1.0]))
        self.min_tenor = max(1e-5, self.tenors.min())
        self.max_tenor = max(1e-5, self.tenors.max())

    def get_currency(self):
        return utils.check_rate_name(self.param['Currency'])

    @staticmethod
    def get_day_count():
        """hardcode the daycount for dividend rates to act/365"""
        return utils.DayCount.ACT365

    def current_value(self, tenor_index=None, offset=0):
        """Returns the value of the rate at each tenor point (if set) else returns what's
        stored in the Curve parameter"""
        bumped_val = self.param['Curve'].array[:, 1] + self.delta
        # get the tenors
        ten = (np.array(tenor_index) if tenor_index is not None else self.tenors) + offset
        max_tenor = max(self.tenors.size - 1, 0)
        index = np.clip(
            np.searchsorted(self.tenors, ten, side='right') - 1,
            0, max_tenor)
        index_next = np.clip(index + 1, 0, max_tenor)

        alpha = (1.0 / self.tenors[index].clip(1e-5, np.inf) -
                 1.0 / ten.clip(self.min_tenor, self.max_tenor)) / self.tenor_delta[index]

        return bumped_val[index] * (1.0 - alpha) + alpha * bumped_val[index_next]


class SurvivalProb(Factor1D):
    """
    Represents the Probability of Survival risk factor
    """
    #: the curve holds -ln S(t), linear in the spread through s = h(1-R): a move of 1% of every
    #: knot is a 1% widening of the spread at every tenor, where a basis point of -ln S is none
    risk_move = (0.01, True, 'per 1% of hazard')
    fields = [
        F('Recovery_Rate', 'Float', default=0.4, bind='value',
          description='The assumed recovery amount, entered as 0.4 for 40%'),
        F('Issuer', 'Text', default='',
          description='The issuer the curve belongs to, accepted and not read'),
        F('Curve', 'Curve', default=None, bind='value',
          description='Negative log survival probability')
    ]

    def get_day_count(self):
        """hardcode the daycount for Survival Probability rates to act/365"""
        return utils.DayCount.ACT365

    def check_interpolation(self, interpolation, tenors, rates):
        if interpolation == 'Linear':
            return ('Linear',)
        else:
            return ('LinearExtrapolate',)

    def recovery_rate(self):
        return self.param.get('Recovery_Rate')

    def survival(self, tenors, scale = 1.0):
        H = self.current_value(tenors, offset=0.0, scale=scale)
        return np.exp(-H)

    def current_value(self, tenor_index=None, offset=0.0, scale = 1.0):
        """The cumulative hazard at each tenor, the curve's own if none: flat before its first knot
        and its last hazard going on past its last, as the simulation's curve reads it."""
        tenors = (np.array(tenor_index) if tenor_index is not None else self.tenors) + offset
        return scale * Factor1D.interpolate(
            tenors.clip(min=self.tenors.min()), self.tenors, self.param['Curve'].array[:, 1] + self.delta,
            ('LinearExtrapolate',))


class InterestRate(Factor1D):
    """
    Represents an Interest Rate risk factor - basically a time indexed array of rates
    Remember that the tenors are normally expressed as year fractions - not days.
    """
    interpolation_methods = INTERPOLATION_METHODS
    risk_move = BASIS_POINT
    fields = [
        F('Sub_Type', 'Text', default='',
          description='Set to BasisSpread if this curve is a spread over its parent'),
        F('Day_Count', 'Text', default='ACT_365', description='Daycount convention for this curve',
          values=['ACT_365', 'ACT_360', 'ACT_365_ISDA', '_30_360', '_30E_360', 'ACT_ACT_ICMA']),
        F('Accrual_Calendar', 'Text', default='',
          description="A calendar for the curve's accruals, accepted and not read"),
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Curve', 'Curve', default=None, bind='value',
          description='Continuously compounded interest rate'),
        F('Near_Interpolation', 'Text', default='',
          description='Interpolation to use up to Near Date, when the near end is quoted differently'),
        F('Near_Date', 'Date', default='',
          description='The date whose last curve point on or before it ends the '
                      "`Near_Interpolation` stretch; the curve's own scheme runs beyond that point")
    ]

    def get_currency(self):
        return utils.check_rate_name(self.param['Currency'])

    def get_day_count(self):
        return utils.DayCount.code(self.param['Day_Count'])

    def get_subtype(self):
        return 'InterestRate' + (self.param['Sub_Type'] if self.param['Sub_Type'] else '')


class InflationRate(Factor1D):
    """
    Represents an Interest Rate (1D) risk factor - basically a time indexed array of rates
    Remember that the tenors are normally expressed as year fractions - not days.
    """
    interpolation_methods = INTERPOLATION_METHODS
    risk_move = BASIS_POINT
    fields = [
        F('Price_Index', 'Text', default='',
          description='Name of the associated PriceIndex factor'),
        F('Day_Count', 'Text', default='ACT_365', description='Daycount convention for this curve',
          values=['ACT_365', 'ACT_360', 'ACT_365_ISDA', '_30_360', '_30E_360', 'ACT_ACT_ICMA']),
        F('Accrual_Calendar', 'Text', default='',
          description="A calendar for the curve's accruals, accepted and not read"),
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Curve', 'Curve', default=None, bind='value',
          description='Continuously compounded inflation growth rate')
    ]

    def get_day_count(self):
        return utils.DayCount.code(self.param['Day_Count'])


class ForwardPrice(Factor1D):
    """
    Used to represent things like Futures prices on OIL/GOLD/Platinum etc.
    """
    #: its curve holds prices, each a percent of itself as a spot is
    risk_move = PERCENT
    fields = [
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Curve', 'Curve', default=None, bind='value',
          description='(excel date, price) pairs giving the forward price at each contract expiry'),
        F('Fixings', 'Text', default='',
          description='A fixings name for the forward curve, accepted and not read')
    ]

    def get_currency(self):
        return utils.check_rate_name(self.param['Currency'])

    def get_day_count(self):
        return utils.DayCount.NONE


class ForwardRate(ForwardPrice):
    """A rate (e.g. cost-of-carry, convenience yield) sampled at absolute contract
    expiry dates — same tenor convention as `ForwardPrice` (Excel date offsets), but
    semantically a rate rather than a price. Distinct from `InterestRate` (which is
    quoted at relative year-tenors); used for forward-curve dynamics where each curve
    knot is tied to a specific dated contract.

    Routed through `Price Factor Interpolation`: a carry curve whose rate is linear in
    tenor (z = c + a*tau) is identified exactly by two knots, and `LinearExtrapolate`
    extends that line outside them — the flat-clipping `Linear` default loses the
    curvature term wherever a contract trades in front of the first knot."""
    interpolation_methods = ('Linear', 'LinearExtrapolate')
    risk_move = BASIS_POINT
    fields = [
        F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
        F('Curve', 'Curve', default=None, bind='value',
          description='(excel date, rate) pairs giving the rate at each contract expiry')
    ]


class ReferencePrice(Factor1D):
    """
    Used to represent how lookups on the Forward/Futures curve are performed.
    """
    fields = [
        F('Fixing_Curve', 'Curve', default=None,
          description='(date, reference date) pairs giving the delivery date for a particular '
                      'date, both in excel format'),
        F('ForwardPrice', 'Text', default='',
          description='Name of the associated ForwardPrice factor')
    ]

    def __init__(self, param):
        super(ReferencePrice, self).__init__(param)
        # the start date for excel's date offset
        self.start_date = utils.excel_offset

    def get_forwardprice(self):
        return utils.check_rate_name(self.param['ForwardPrice'])

    def get_fixings(self, resets_in_excel):
        return np.interp(
            resets_in_excel, self.param['Fixing_Curve'].array[:, 0], self.param['Fixing_Curve'].array[:, 1])

    def get_tenor(self):
        """Gets the tenor points stored in the Curve attribute"""
        return self.param['Fixing_Curve'].array[:, 0]

    def current_value(self, tenors=None, offset=0.0):
        """Returns the value of the rate at each tenor point (if set) else returns what's
        stored in the Curve parameter"""
        return np.interp(tenors, *self.param['Fixing_Curve'].array.T) if tenors is not None else \
            self.param['Fixing_Curve'].array[:, 1]


class CSForwardPriceModelParameters(Factor0D):
    """
    Represents the Bootstrapped CS implied parameters for a risk neutral process
    """
    fields = [
        F('Sigma', 'Float', default=0.0, bind='value',
          description='Bootstrapped forward-price volatility'),
        F('Alpha', 'Float', default=0.0, bind='value',
          description='Bootstrapped mean reversion speed')
    ]

    def get_tenor_indices(self):
        zero = np.array([[0.0]])
        return {'Alpha': zero,
                'Sigma': zero}

    def current_value(self, tenors=None, offset=0.0):
        """Returns the parameters of the CS factor model as a dictionary"""
        return {'Alpha': np.array([self.param['Alpha']]), 'Sigma': np.array([self.param['Sigma']])}


class CurveModelParameters(Factor0D):
    """A spot model's parameters where some of them are term structures: the LEAVES are the
    scalars `parameters` names plus every curve's values, and each curve's knots are structural.

    A subclass declares those two name tuples and its own `curve_tenors`; the first curve's knots
    are the factor's tenors.
    """

    def get_tenor(self):
        return self.param[self.curve_names[0]].array[:, 0]

    def get_tenor_indices(self):
        zero = np.array([[0.0]])
        return dict({x: zero for x in self.parameters},
                    **{c: self.param[c].array[:, :1] for c in self.curve_names})

    def current_value(self, tenors=None, offset=0.0):
        """The LEAVES: the scalars and each curve's values, which is what `bind='value'`
        publishes and what a greek flows to."""
        return dict({x: np.array([self.param[x]]) for x in self.parameters},
                    **{c: self.param[c].array[:, 1] for c in self.curve_names})


class LogVar2FJModelParameters(CurveModelParameters):
    """The LogVar2FJ parameters - two mean-reverting log-variance factors and an NIG residual.

    $h_t=\\exp(\\text{cap}(\\ell_t+s_t))$ is the annualised variance; the slow factor $\\ell$
    reverts to a derived level $L^*(t)$ at $\\kappa_\\ell$ and the fast $s$ to zero at $\\kappa_s$,
    and the part of a return that leverage does not explain is a normal-inverse-Gaussian increment
    on the clock $c\\,V$. Given the shocks and the block's mixer a block return is exactly
    Gaussian, which is the whole of the pricing.

    **Xi_Curve** is $\\xi(t)=E_0[h_t]$, the expected forward variance a variance swap pays,
    piecewise CONSTANT and strictly positive on the segments its knots start. The OU mean level is
    DERIVED from it, $L^*(t)=\\log\\xi(t)-\\frac12\\mathrm{Var}(\\ell_t+s_t)$, so $E[h_t]=\\xi(t)$
    exactly whatever the vol-of-vol; the ATM vol still moves with it, which the fit's inner solve
    of $\\xi$ absorbs.

    **Rho_S**, **Beta**, **Sigma_S** and **Alpha** are piecewise CONSTANT on calendar-time buckets:
    their knots ARE the buckets' start times in years, the four curves carry the same ones, and one
    knot at 0 is the constant-parameter model. A spot smile never sees a later bucket and a forward
    smile prices on nothing else, which is why the lever is calendar time and not the vol state;
    `Bootstrap` mode frees $\\alpha$ and $\\sigma_s$ per expiry on the same buckets. The constructor
    asserts, per bucket and by name: $c(t)=1-\\rho_s^2-\\rho_\\ell^2\\ge$ **C_Min**;
    $|\\beta|<\\alpha$ and $|\\beta+1|<\\alpha$, without which the residual has no forced drift; and
    the conditioning share $1-(\\beta/\\alpha)^2\\ge0.4$, past which the mixer carries the return.

    **Residual_Law** `Gaussian` is the limit/test mode - no mixer, the clock IS the variance and
    **Alpha** and **Beta** are unread. **Cap_A**, **C_Min**, **Residual_Law** and
    **Steps_Per_Year** are STRUCTURAL, not leaves: the cap and the floor are guards a calibrated
    model never reaches, the law is a code path and the clock is the grid the parameters were
    fitted on, so a derivative reported at any of them would be wrong. The five FITTED
    curves' knots are structural and their VALUES are `bind='value'` leaves.
    """
    fields = [
        F('Kappa_L', 'Float', default=0.0, bind='value',
          description='Slow reversion speed $\\kappa_\\ell$, per year'),
        F('Sigma_L', 'Float', default=0.0, bind='value',
          description='Slow vol-of-log-variance $\\sigma_\\ell$'),
        F('Rho_L', 'Float', default=0.0, bind='value', description='Slow leverage $\\rho_\\ell$'),
        F('Kappa_S', 'Float', default=0.0, bind='value',
          description='Fast reversion speed $\\kappa_s$, per year'),
        F('Cap_A', 'Float', default=None,
          description='Log-variance corner $a$, the walk taking $\\min(\\ell+s, a)$; null is '
                      'unbounded - STRUCTURAL'),
        F('Steps_Per_Year', 'Float', default=252.0,
          description='Trading days a year the fitted block stepped, the clock the parameters '
                      'MEAN - STRUCTURAL'),
        F('C_Min', 'Float', default=utils.LogVar2FJ.C_MIN,
          description='Floor on the idiosyncratic share $c(t)=1-\\rho_s(t)^2-\\rho_\\ell^2$, '
                      'asserted in every bucket at load - STRUCTURAL'),
        F('Residual_Law', 'Text', default='NIG', values=['NIG', 'Gaussian'],
          description='NIG is the model; Gaussian drops the mixer and reads the clock as the '
                      'variance - a limit/test mode, logged as one - STRUCTURAL'),
        F('Skew_Gradient', 'Text', default='',
          description='The calibration\'s reserve line '
                      '$\\partial\\Delta_{skew}/\\partial\\beta$, '
                      '$\\partial\\Delta_{skew}/\\partial\\rho_s$ in the LAST bucket at the '
                      'DECLARED forward tenor, vol points per unit, comma separated; blank where '
                      'the fit stated none - STRUCTURAL'),
        F('On_Guard', 'Text', default='',
          description='Every guard the calibration landed ON, one sentence each and blank where '
                      'the fit is clean; written by the fit, never authored - STRUCTURAL'),
        F('Stickiness_Band', 'Float', default=0.0,
          description='The band, in VOL POINTS, Skew_Gradient\'s reserve is taken over; 0 '
                      'reports no reserve - STRUCTURAL'),
        F('Xi_Curve', 'Curve', default=None, bind='value',
          description='Expected forward variance $\\xi(t)=E[h_t]$, piecewise constant and '
                      'strictly positive on the segment each knot (years of 365 days) starts, '
                      'flat beyond the last'),
        F('Rho_S', 'Curve', default=None, bind='value',
          description='Fast leverage $\\rho_s(t)$, piecewise constant on buckets starting at its '
                      'knots (years of 365 days)'),
        F('Beta', 'Curve', default=None, bind='value',
          description='NIG residual skew $\\beta(t)$, piecewise constant on the same buckets'),
        F('Sigma_S', 'Curve', default=None, bind='value',
          description='Fast vol-of-log-variance $\\sigma_s(t)$, on the same buckets'),
        F('Alpha', 'Curve', default=None, bind='value',
          description='NIG residual tail thickness $\\alpha(t)$, on the same buckets')
    ]
    #: one source of truth for each name set - utils owns the canonical tuples, which the free
    #: functions and the kit consume by the same names
    parameters = utils.LogVar2FJ.PARAM_NAMES
    structural = utils.LogVar2FJ.STRUCTURAL_NAMES
    curve_names = utils.LogVar2FJ.CURVE_NAMES

    def __init__(self, param):
        super(LogVar2FJModelParameters, self).__init__(param)
        self.declared = declared_defaults(type(self), param)
        utils.LogVar2FJ.retired(type(self).__name__, param)
        if self.declared['On_Guard']:
            logging.info('%s: %s', type(self).__name__, self.declared['On_Guard'])
        self.gaussian = str(self.declared['Residual_Law']) == 'Gaussian'
        if self.gaussian:
            logging.info('%s: Gaussian residual: limit/test mode - no mixer, Alpha and Beta unread',
                         type(self).__name__)
            for name, value in (('Alpha', 1.0), ('Beta', 0.0)):
                self.param.setdefault(name, utils.Curve([], [
                    [float(t), value] for t in self.param['Rho_S'].array[:, 0]]))
        flat = [c for c in self.curve_names if not isinstance(self.param[c], utils.Curve)]
        if flat:
            raise ValueError(
                'LogVar2FJModelParameters: %s must be authored as CURVES - knots in years, which '
                'START the segment or bucket each is constant on. A bare number is not a curve; '
                '[[0.0, x]] is the one-bucket model that reproduces it'
                % ', '.join(flat))
        knots = self.curve_tenors()
        odd = [c for c in utils.LogVar2FJ.BUCKET_NAMES if not np.array_equal(knots[c], knots['Rho_S'])]
        if odd:
            raise ValueError(
                'LogVar2FJModelParameters: %s are piecewise constant on the SAME calendar '
                'buckets, so their knots must be equal - %s against Rho_S %s'
                % (', '.join(utils.LogVar2FJ.BUCKET_NAMES),
                   ', '.join('%s %s' % (c, knots[c].tolist()) for c in odd),
                   knots['Rho_S'].tolist()))
        xi = self.param['Xi_Curve'].array
        for i in np.flatnonzero(xi[:, 1] <= 0.0):
            raise ValueError(
                'LogVar2FJModelParameters: the Xi_Curve segment at %gy declares %g. Xi_Curve is '
                'the EXPECTED FORWARD VARIANCE E[h], which the model takes a log of to derive the '
                "OU level - a variance a market can quote is strictly positive"
                % (xi[i, 0], xi[i, 1]))
        rho_s, rho_l = self.param['Rho_S'].array[:, 1], float(self.param['Rho_L'])
        c_min = float(self.declared['C_Min'])
        c = 1.0 - rho_s * rho_s - rho_l * rho_l
        for i in np.flatnonzero(c < c_min):
            raise ValueError(
                'LogVar2FJModelParameters: the bucket at %gy declares Rho_S %g against Rho_L %g, '
                'so c = 1 - Rho_S^2 - Rho_L^2 = %g, below C_Min %g. The truncation conditions '
                "on c of the interval's variance, and a surface wanting less wants a one-shock "
                'model - fit against the bound, do not declare past it'
                % (knots['Rho_S'][i], rho_s[i], rho_l, c[i], c_min))
        if not self.gaussian:
            self.assert_residual(knots['Alpha'], self.param['Alpha'].array[:, 1],
                                 self.param['Beta'].array[:, 1])
        # a checkpoint segment walks 21 steps of up to 1.5 days each, exponentiating kappa across it
        span = max(abs(float(self.param['Kappa_S'])), abs(float(self.param['Kappa_L']))) * 31.5 / float(
            self.declared['Steps_Per_Year'])
        if span >= np.log(np.finfo(np.float32).max):
            raise ValueError(
                'LogVar2FJModelParameters: Kappa_S %g and Kappa_L %g at Steps_Per_Year %g decay by '
                'exp(%g) across one walk segment, past single precision - declare a slower '
                'reversion or a finer clock' % (float(self.param['Kappa_S']), float(
                    self.param['Kappa_L']), float(self.declared['Steps_Per_Year']), span))

    @staticmethod
    def get_day_count():
        """The day count of every curve's knots: years of 365 days."""
        return utils.DayCount.ACT365

    @staticmethod
    def assert_residual(buckets, alpha, beta):
        """The NIG residual's admissibility, per bucket and by name.

        $|\\beta|<\\alpha$ is the law, $|\\beta+1|<\\alpha$ the forced drift $\\mu_A$, and the
        conditioning share $\\gamma^2/\\alpha^2\\ge$ `utils.LogVar2FJ.COND_MIN` the share of the residual's
        variance the mixer leaves in the Gaussian - the quantity OSS efficiency depends on.
        """
        for i, (t, a, b) in enumerate(zip(buckets, alpha, beta)):
            if not abs(b) < a:
                raise ValueError(
                    'LogVar2FJModelParameters: the bucket at %gy declares Alpha %g against Beta '
                    '%g, and the NIG law needs |Beta| < Alpha' % (t, a, b))
            if not abs(b + 1.0) < a:
                raise ValueError(
                    'LogVar2FJModelParameters: the bucket at %gy declares Alpha %g against Beta '
                    "%g, and the residual's forced drift mu_A = delta(sqrt(Alpha^2 - (Beta+1)^2) "
                    '- gamma) needs |Beta + 1| < Alpha - without it E[exp(X)] = 1 has no answer'
                    % (t, a, b))
            share = 1.0 - (b / a) ** 2
            if share < utils.LogVar2FJ.COND_MIN:
                raise ValueError(
                    'LogVar2FJModelParameters: the bucket at %gy declares Alpha %g against Beta '
                    '%g, so the conditioning share gamma^2/Alpha^2 = 1 - (Beta/Alpha)^2 = %g, '
                    'below the %g it is floored at (|Beta|/Alpha <= %.4f). Past it the mixer '
                    'carries the return and the OSS advantage goes with it'
                    % (t, a, b, share, utils.LogVar2FJ.COND_MIN,
                       np.sqrt(1.0 - utils.LogVar2FJ.COND_MIN)))

    def curve_tenors(self):
        """Every structural fact the kit reads off this factor: each fitted curve's knots - the xi
        segments, and for the four levers the buckets - the structural scalars, the residual law
        and the step clock at their declared defaults where unauthored, and the reserve line the
        calibration wrote, which a deal's own sensitivity report composes. Resolved once at
        dependency time, so nothing rides the tensor side that carries no derivative."""
        return dict({c: self.param[c].array[:, 0] for c in self.curve_names},
                    Residual_Law=self.declared['Residual_Law'],
                    Steps_Per_Year=self.declared['Steps_Per_Year'],
                    **{x: self.declared[x] for x in self.structural + utils.LogVar2FJ.RESERVE_LINE})


class GBMAssetPriceTSModelParameters(Factor1D):
    """
    Represents the Bootstrapped TS implied parameters for a risk neutral process
    """
    fields = [
        # NOT bind='value': get_quanto_fx() returns None when this array is all zeros, so the
        # NUMBERS decide whether the implied tensor is published at all
        F('Quanto_FX_Volatility', 'Curve', default=None,
          description='Vol of the payoff-currency FX rate, read only when quanto'),
        F('Vol', 'Curve', default=None, bind='value',
          description='Term structure of the bootstrapped asset volatility'),
        # NOT bind='value' either: get_tenor_indices branches on its TRUTHINESS, so the leaf set
        # follows the number
        F('Quanto_FX_Correlation', 'Float', default=0.0,
          description='Correlation between the asset and the payoff-currency FX rate')
    ]

    def get_tenor(self):
        """Gets the tenor points stored in the Curve attribute"""
        return self.param['Vol'].array[:, 0]

    def get_tenor_indices(self):
        if self.param.get('Quanto_FX_Correlation', 0.0):
            return {'Vol': self.param['Vol'].array[:, 0].reshape(-1, 1),
                    'Quanto_FX_Correlation': np.array([[0.0]])}
        else:
            return {'Vol': self.param['Vol'].array[:, 0].reshape(-1, 1)}

    def current_value(self, tenors=None, offset=0.0):
        """Returns the parameters of the GBM factor model as a dictionary"""
        if self.param.get('Quanto_FX_Correlation', 0.0):
            return {'Vol': self.param['Vol'].array[:, 1],
                    'Quanto_FX_Correlation': np.array([self.param['Quanto_FX_Correlation']])}
        else:
            return {'Vol': self.param['Vol'].array[:, 1]}


class HullWhite2FactorModelParameters(Factor1D):
    """
    Represents the Bootstrapped implied parameters for a hull-white 2-factor model
    """
    fields = [
        # NOT bind='value': get_quanto_fx()'s all-zero test makes this a code path, not a value
        F('Quanto_FX_Volatility', 'Curve', default=None,
          description='Vol of the payoff-currency FX rate, read only when quanto'),
        F('Alpha_1', 'Float', default=0.0, bind='value',
          description='Mean reversion speed of the first factor'),
        F('Sigma_1', 'Curve', default=None, bind='value',
          description='Volatility term structure of the first factor'),
        F('Quanto_FX_Correlation_1', 'Float', default=0.0, bind='value',
          description='Correlation between the first factor and the payoff-currency FX rate'),
        F('Alpha_2', 'Float', default=0.0, bind='value',
          description='Mean reversion speed of the second factor'),
        F('Sigma_2', 'Curve', default=None, bind='value',
          description='Volatility term structure of the second factor'),
        F('Quanto_FX_Correlation_2', 'Float', default=0.0, bind='value',
          description='Correlation between the second factor and the payoff-currency FX rate'),
        F('Correlation', 'Float', default=0.0, bind='value',
          description='Correlation between the two factors')
    ]

    def get_instantaneous_correlation(self):
        return self.param.get('short_rate_fx_correlation')

    def get_quanto_correlation(self, corr, vols):
        C = self.get_instantaneous_correlation()
        if C is not None:
            # we calculate the average value of the vol curves
            s1 = sum([x * y for x, y in zip(
                np.diff(self.param['Sigma_1'].array[:, 0]),
                (vols[0][:-1] + vols[0][1:]) / 2)]) / self.param['Sigma_1'].array[-1, 0] if len(
                self.param['Sigma_1'].array) > 1 else vols[0][0]
            s2 = sum([x * y for x, y in zip(
                np.diff(self.param['Sigma_2'].array[:, 0]),
                (vols[1][:-1] + vols[1][1:]) / 2)]) / self.param['Sigma_2'].array[-1, 0] if len(
                self.param['Sigma_2'].array) > 1 else vols[1][0]
            p = corr[0]
            scale = C / (s1 ** 2 + s2 ** 2 + 2.0 * p * s1 * s2) ** .5
            return [scale * (s1 + p * s2), scale * (p * s1 + s2)]
        else:
            return self.param.get('Quanto_FX_Correlation_1'), self.param.get('Quanto_FX_Correlation_2')

    def get_tenor(self):
        """Gets the tenor points stored in the Curve attribute"""
        if self.param['Quanto_FX_Volatility'] is None:
            self.param['Quanto_FX_Volatility'] = utils.Curve([], [(0.0, 0.0)])
        return self.param['Quanto_FX_Volatility'].array[:, 0]

    def get_vol_tenors(self):
        return [self.param['Sigma_1'].array[:, 0], self.param['Sigma_2'].array[:, 0]]

    def get_tenor_indices(self):
        zero = np.array([[0.0]])
        sig1, sig2 = self.get_vol_tenors()
        return {'Alpha_1': zero,
                'Alpha_2': zero,
                'Correlation': zero,
                'Sigma_1': sig1.reshape(-1, 1),
                'Sigma_2': sig2.reshape(-1, 1),
                'Quanto_FX_Correlation_1': zero,
                'Quanto_FX_Correlation_2': zero}

    def get_quanto_fx(self):
        if self.param.get('Quanto_FX_Volatility') is not None and self.param[
            'Quanto_FX_Volatility'].array.any():
            return self.param['Quanto_FX_Volatility'].array[:, 1]
        else:
            return None

    def current_value(self, tenors=None, offset=0.0, include_quanto=False):
        """Returns the parameters of the HW2 factor model as a dictionary"""

        params = dict([('Alpha_1', np.array([self.param['Alpha_1']])),
                       ('Alpha_2', np.array([self.param['Alpha_2']])),
                       ('Correlation', np.array([self.param['Correlation']])),
                       ('Sigma_1', self.param['Sigma_1'].array[:, 1]),
                       ('Sigma_2', self.param['Sigma_2'].array[:, 1])])

        if self.get_instantaneous_correlation() is None and (
                'Quanto_FX_Correlation_1' in self.param and 'Quanto_FX_Correlation_2' in self.param):
            # needs to be looked up if there's no instantaneous correlation - otherwise it's calculated
            params['Quanto_FX_Correlation_1'] = np.array([self.param['Quanto_FX_Correlation_1']])
            params['Quanto_FX_Correlation_2'] = np.array([self.param['Quanto_FX_Correlation_2']])

            if include_quanto:
                params['Quanto_FX_Volatility'] = self.param['Quanto_FX_Volatility'].array[:, 1]

        return params


#: What every vol surface declares, whatever its asset class; the three tags below declare it with
#: their asset class's `delta_convention`, the base none, so the store offers the tags and never
#: the base.
VOL_SURFACE = [
    F('Surface_Type', 'Text', default='Explicit',
      values=['Explicit', 'SVI', 'Skew', 'Malz', 'Relative_Forward'],
      description='How the surface is stated: `Explicit` points, SVI or Skew parameter curves, '
                  'Malz delta pillars, or `Relative_Forward` strikes over the forward'),
    F('Surface', 'Surface', default=None, bind='value',
      description='(moneyness, expiry, volatility) triples, flat extrapolated and linearly '
                  'interpolated, read when Surface Type is Explicit, and on a Malz surface stating '
                  'no `Delta_Surface` as its solved smile'),
    F('Moneyness_Rule', 'Text', default='Sticky_Moneyness',
      values=['Sticky_Strike', 'Sticky_Moneyness', 'Sticky_Delta'],
      description='On an SVI or Skew surface, `Sticky_Strike` reads the smile at the strike over '
                  '`ATM_Ref`, `Sticky_Moneyness` at the strike over the forward'),
    # NOT bind='value': update() runs the Malz solver on these and rebuilds Surface on an
    # x-grid refined against the numbers, so the moneyness grid follows them
    F('Delta_Surface', 'Surface', default=None,
      description='(delta, expiry, volatility) triples, read when Surface Type is Malz'),
    F('ATM_Ref', 'Curve', default=None, description='Skew and SVI parameter'),
    F('ATM_Vol', 'Curve', default=None, description='Skew and SVI parameter'),
    F('a', 'Curve', default=None, description='SVI parameter'),
    F('b', 'Curve', default=None, description='SVI parameter'),
    F('s', 'Curve', default=None, description='Skew parameter'),
    F('L', 'Curve', default=None, description='Skew parameter'),
    F('R', 'Curve', default=None, description='Skew parameter'),
    F('C', 'Curve', default=None, description='Skew parameter'),
    F('D', 'Curve', default=None, description='Skew parameter'),
    F('lam', 'Curve', default=None, description='Skew parameter'),
    F('rho', 'Curve', default=None, description='Skew and SVI parameter'),
    F('m', 'Curve', default=None, description='SVI parameter'),
    F('sigma', 'Curve', default=None, description='SVI parameter'),
    F('Currency', 'Text', default='', description='The currency this factor is denominated in'),
    # bind='value' because it TRAVELS WITH THE VOLS: a tick delivers new numbers and the time
    # it saw them, and a stamp that invalidated the plan would recompile on every tick
    F('Quote_Timestamp', 'Date', default='', bind='value',
      description='When the latest quote this surface was bootstrapped from was observed, '
                  'reported for staleness and never read by pricing'),
    # STRUCTURAL, unlike the stamp beside it: it says what the moneyness grid IS, so a
    # re-bootstrap asking for another one is asking for another grid
    F('Grid_Tolerance', 'Float', default=0.0,
      description='The vol error the moneyness grid of a bootstrapped surface was refined to; '
                  '0 on a surface no bootstrapper built')
]


def delta_convention(default):
    """The `Premium_Adjusted` field a vol surface declares, `default` its asset class's own."""
    return F('Premium_Adjusted', 'Text', default=default, values=['Yes', 'No'],
             description='The delta a Delta_Surface pillar names, read when Surface Type is Malz: '
                         'Yes the premium-adjusted forward delta (K/F)N(d2) with its ATM at '
                         'K = F exp(-sigma^2 T/2), No the plain forward delta N(d1) with its ATM '
                         'at delta 0.5')


class VolatilityGrid(Factor2D):
    """A (moneyness, expiry) vol surface - the ONE implementation, shared by every asset class.

    All the behaviour that varies is the SUBTYPE, `(Surface_Type, Moneyness_Rule)`, so FX, equity
    and commodity surfaces share this body and every one of them can author SVI, Skew and Malz.

    The asset-class TAG is carried by the three aliases below rather than by this class. A
    sensitivity is reported under the risk class of the factor it is taken with respect to, CRIF
    names those surfaces `Risk_FXVol`/`Risk_EquityVol`/`Risk_CommodityVol`, and a factor-keyed
    gradient carries nothing but `Factor(type, name)` - so `utils.FactorRiskClass` must be a pure
    function of the type, which one untagged name would make undecidable."""


# The asset-class tags: the type a deal's vol surface is authored and keyed under, and what
# `utils.FactorRiskClass` partitions on; each declares the one surface and its own delta
# convention, own-attr, as the store reads.

class FXVol(VolatilityGrid):
    """The vol surface of an FX pair - CRIF `Risk_FXVol`."""
    fields = VOL_SURFACE + [delta_convention('Yes')]


class EquityPriceVol(VolatilityGrid):
    """The vol surface of an equity or equity index - CRIF `Risk_EquityVol`."""
    fields = VOL_SURFACE + [delta_convention('No')]


class CommodityPriceVol(VolatilityGrid):
    """The vol surface of a commodity or energy reference price - CRIF `Risk_CommodityVol`."""
    fields = VOL_SURFACE + [delta_convention('No')]


class InterestYieldVol(Factor3D):
    """A swaption volatility space, read at (moneyness, expiry, underlying tenor).

    `Property_Aliases` - a list of key/value pairs carrying `BlackScholesDisplacedShiftValue` - is
    read with `.get` but has no descriptor, so no schema-authored block can carry it. It is the
    LEGACY spelling of the displacement, and `displacement` below states what outranks it.
    """
    #: per unit: `Distribution_Type` is per surface, and a vol point of a Normal one is 100bp of
    #: normal vol, a hundred times what the class would claim
    risk_move = None
    fields = [
        F('Surface', 'Space', default=None, bind='value',
          description='(moneyness, expiry, tenor, volatility) quads, flat extrapolated and '
                      'linearly interpolated'),
        F('Shift', 'Percent', default=0.0,
          description='Displacement of the shifted lognormal quote'),
        F('Distribution_Type', 'Text', default='Lognormal', values=['Lognormal', 'Normal'],
          description='The convention these vols are quoted in: Lognormal (Black) or Normal '
                      '(Bachelier, an absolute normal vol)')
    ]

    def __init__(self, param):
        super(InterestYieldVol, self).__init__(param)
        self.delta = 0.0
        self.premiums = None

    def set_premiums(self, df, currency):
        if df is not None:
            self.premiums = df[df['Currency'] == currency[0]]

    def get_premium(self, expiry, tenor):
        prem = self.premiums[(self.premiums['UnderlyingTenor'] == tenor) &
                             (self.premiums['Expiry'] == expiry)]['Payer']
        return prem.values[0] / 10000.0

    def get_strike_from_premiums(self, expiry, tenor):
        strike = self.premiums[(self.premiums['UnderlyingTenor'] == tenor) &
                               (self.premiums['Expiry'] == expiry)]['StrikeValue']
        return strike.values[0] / 100.0

    @property
    def BlackScholesDisplacedShiftValue(self):
        """The LEGACY displacement, in percentage points - `Property_Aliases`, then a premiums file.

        Undeclared: no schema-authored block can carry it. `displacement` below is what reads it,
        behind the declared `Shift`.
        """
        shift_value = 0.0
        Property_Aliases = self.param.get('Property_Aliases')
        if Property_Aliases is not None:
            for property_alias in Property_Aliases:
                if 'BlackScholesDisplacedShiftValue' in property_alias:
                    return property_alias['BlackScholesDisplacedShiftValue']
        elif self.premiums is not None:
            return self.premiums['Shift'].apply(lambda x: float(x.replace('%', ''))).unique()[0]
        return shift_value

    @property
    def displacement(self):
        """This surface's shifted-lognormal displacement, in the STRIKE's own units.

        THE PRECEDENCE: the declared `Shift` wins; `Property_Aliases` - which has no descriptor, so
        no schema-authored block can carry it - is the legacy behind it; a premiums file's `Shift`
        column is the fallback under that.

        A `Shift` of ZERO is not an instruction: it is the field's own declared default, so an
        authored zero and an unauthored one are the same document.

        The units are the STRIKE's and not the legacy alias's percentage points - a `Percent(2.0)`
        already holds `2.0/100.0` in `amount`, so both routes divide once and agree to the bit.

        A displacement under `Distribution_Type: 'Normal'` REFUSES: a shift displaces a lognormal
        quote's strike, and a normal vol has nothing to displace.
        """
        distribution, shift = self.get_subtype()
        declared, legacy = float(shift), self.BlackScholesDisplacedShiftValue / 100.0
        if distribution == 'Normal' and (declared or legacy):
            raise Exception(
                "InterestYieldVol: a displacement of {:g}% is authored by {} beside "
                "Distribution_Type 'Normal', and a normal vol has no strike to displace - a "
                'shifted-lognormal displacement is a lognormal concept. Either drop that '
                "displacement or declare Distribution_Type 'Lognormal'".format(
                    100.0 * (declared or legacy),
                    'Shift' if declared else "Property_Aliases' BlackScholesDisplacedShiftValue"))
        return declared or legacy


class InterestRateVol(Factor3D):
    """A caplet volatility space, read at (moneyness, expiry, underlying tenor)."""
    fields = [
        F('Surface', 'Space', default=None, bind='value',
          description='(moneyness, expiry, tenor, volatility) quads, flat extrapolated and '
                      'linearly interpolated')
    ]


class ForwardPriceVol(Factor3D):
    """A forward-price volatility space. Its column order is the REVERSE of `Factor3D`'s -
    delivery first, moneyness last - which the three index constants below are what state."""
    TENOR_INDEX = 0
    EXPIRY_INDEX = 1
    MONEYNESS_INDEX = 2

    fields = [
        F('Surface', 'Space', default=None, bind='value',
          description='(delivery, expiry, moneyness, volatility) quads, flat extrapolated and '
                      'linearly interpolated')
    ]

    def __init__(self, param):
        self.flat = None
        self.index_map = {}
        super(ForwardPriceVol, self).__init__(param)

    def get_vols(self):
        """Uses flat extrapolation along moneyness and then linear interpolation along expiry"""
        vols = []
        surface = self.param['Surface'].array
        # sorted by moneyness within expiry within delivery (lexsort takes its primary key last)
        self.sorted_vol = surface[np.lexsort(
            (surface[:, self.MONEYNESS_INDEX], surface[:, self.EXPIRY_INDEX], surface[:, self.TENOR_INDEX]))]
        self.index_map.clear()

        # store the offsets of all the tenor indices
        self.index_map[self.TENOR_INDEX] = np.append(
            self.sorted_vol[:, self.TENOR_INDEX].searchsorted(self.get_tenor()), len(surface))

        for start, end in zip(
                self.index_map[self.TENOR_INDEX][:-1], self.index_map[self.TENOR_INDEX][1:]):
            expiry_valid = np.unique(self.sorted_vol[start:end, self.EXPIRY_INDEX]) if end > start else np.array([
                self.sorted_vol[start, self.EXPIRY_INDEX]])
            self.index_map.setdefault(self.EXPIRY_INDEX, []).append((expiry_valid, start, end))

        for expiry in self.index_map[self.EXPIRY_INDEX]:
            idx_start, idx_end = expiry[1:]
            starts = np.append(
                idx_start + self.sorted_vol[idx_start: idx_end, self.EXPIRY_INDEX].searchsorted(expiry[0]), idx_end)
            for start, end in zip(starts[:-1], starts[1:]):
                moneyness_valid = self.sorted_vol[start: end, self.MONEYNESS_INDEX] if end > start else np.array([
                    self.sorted_vol[start, self.MONEYNESS_INDEX]])
                self.index_map.setdefault(self.MONEYNESS_INDEX, []).append((moneyness_valid, start, end))

        self.flat = self.sorted_vol[:, 3]

        for moneyness in self.moneyness:
            surface = self.param['Surface'].array[self.param['Surface'].array[:, self.MONEYNESS_INDEX] == moneyness]
            for x in self.expiry:
                sigma = surface[surface[:, self.EXPIRY_INDEX] == x, 3]
                tenor = surface[surface[:, self.EXPIRY_INDEX] == x, self.TENOR_INDEX]
                vols.append(np.interp(self.tenor, tenor, sigma) if sigma.any() else np.zeros_like(self.tenor))

        return np.array(vols)

    def current_value(self, tenors=None, offset=0.0):
        """
        Returns the value of the vol space. Symmetric with get_tenor_indices:
        current_value(get_tenor_indices()) is the list of corresponding vols.
        """
        if tenors is not None:
            interp_vols = []
            if self.expiry.size > 1 and self.moneyness.size > 1:
                interpolator = [
                    RectBivariateSpline(self.expiry, self.tenor, vol.reshape(self.expiry.size, -1), kx=1, ky=1)
                    for vol in self.vols.reshape(self.moneyness.size, -1)]

                for tenor in tenors:
                    index = np.clip(self.moneyness.searchsorted(
                        tenor[self.MONEYNESS_INDEX], side='right') - 1, 0, self.moneyness.size - 1)
                    index_p1 = np.clip(index + 1, 0, self.moneyness.size - 1)
                    val = np.interp(
                        tenor[self.MONEYNESS_INDEX], self.moneyness[[index, index_p1]],
                        np.dstack([interpolator[index](tenor[self.EXPIRY_INDEX], tenor[self.TENOR_INDEX]),
                                   interpolator[index_p1](tenor[self.EXPIRY_INDEX],
                                                          tenor[self.TENOR_INDEX])]).flatten())
                    interp_vols.append(val)
                return np.array(interp_vols)
            elif self.expiry.size > 1:
                for tenor in tenors:
                    val = np.interp(
                        tenor[self.EXPIRY_INDEX], self.sorted_vol[:, self.EXPIRY_INDEX], self.sorted_vol[:, -1])
                    interp_vols.append(val)
                return np.array(interp_vols)

        return self.flat

    def get_tenor_indices(self):
        return self.sorted_vol[:, :3]


@utils.log_exception
def construct_factor(factor, price_factors, factor_interp, base_date=None):
    # now lookup the params of the factor
    pf = price_factors[utils.check_tuple_name(factor)]
    # change the logging name in case there are any errors
    logging.root.name = '.'.join(factor.name)
    # check the interpolation on interest Rates - can add more methods/price factors as desired
    pf_local = dict(pf)  # shallow copy
    if factor.type in ['InterestRate', 'InflationRate', 'ForwardRate']:
        method = factor_interp.search(factor, pf, True)
        pf_local.update({'Interpolation': interpolation_scheme(method), 'base_date': base_date})
    return globals().get(factor.type)(pf_local)


if __name__ == '__main__':
    pass
