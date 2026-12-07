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

import collections
import copy
import itertools
import logging
import math
import warnings

import numpy as np
import pandas as pd
import scipy.interpolate
from scipy.linalg import expm as matrix_expm, logm as matrix_logm
import torch
import torch.utils.checkpoint
import torch.nn.functional as nnf

from . import utils, pricing
from .schema import F, declared_defaults
from .instruments import get_fx_zero_rate_factor, get_equity_zero_rate_factor, get_dividend_rate_factor


def piecewise_linear(t, tenor, values, shared, origin=0.0):
    """The curve (`tenor`, `values`) over the pieces between the points `t`, which start `origin`
    into the time it is quoted on: each piece's length, its value at its start and its slope."""
    at = t + origin
    if isinstance(values, np.ndarray):
        # no tensors needed - don't even bother caching
        dt = np.diff(t)
        interp = np.interp(at, tenor, values)
        return dt, interp[:-1], np.diff(interp) / dt
    else:
        key_code = ('piecewise_linear', values.data_ptr(), id(tenor), at.tobytes())

    if key_code not in shared.t_PreCalc:
        dt = values.new(np.diff(t))
        interp = utils.interpolate_tensor(at, tenor, values)
        grad = (interp[1:] - interp[:-1]) / dt
        shared.t_PreCalc[key_code] = (dt, interp[:-1], grad)

    return shared.t_PreCalc[key_code]


def PCA(matrix, num_redim=0):
    # Compute eigenvalues and sort into descending order
    evals, evecs = np.linalg.eig(matrix)
    indices = np.argsort(evals)[::-1]
    evecs = evecs[:, indices]
    evals = evals[indices]

    if num_redim > 0:
        evecs = evecs[:, :num_redim]
        evals = evals[:num_redim]

    var = np.diag(matrix)
    aki = evecs * np.sqrt(var.reshape(-1, 1).dot(1.0 / evals.reshape(1, -1)))
    # correlation = (np.identity(var.size)/np.sqrt(var)).dot(evecs).dot(np.identity(evals.size)*np.sqrt(evals))

    return aki, evecs, evals


def calc_statistics(data_frame, method='Log', num_business_days=252.0, frequency=1, max_alpha=4.0):
    """Currently only frequency==1 is supported"""

    def calc_alpha(x, y):
        return (-num_business_days * np.log1p(
            ((x - x.mean(axis=0)) * (y - y.mean(axis=0))).mean(axis=0) / ((y - y.mean(axis=0)) ** 2.0).mean(
                axis=0))).clip(0.001, max_alpha)

    def calc_sigma2(x, y, alpha):
        return (x.var(axis=0) - (np.expm1(-alpha / num_business_days) ** 2) * y.var(axis=0)) * (
                (2.0 * alpha) / -np.expm1(-2.0 * alpha / num_business_days))

    def calc_theta(x, y, alpha):
        return y.mean(axis=0) + x.mean(axis=0) / -np.expm1(-alpha / num_business_days)

    def calc_log_theta(theta, sigma2, alpha):
        return np.exp(theta + sigma2 / (4.0 * alpha))

    # TODO - implement weighting
    # delta = frequency / num_business_days

    transform = {'Diff': lambda x: x, 'Log': lambda x: np.log(x.clip(0.0001, np.inf))}[method]
    transformed_df = transform(data_frame)

    # can implement decay weights here if needed

    data = transformed_df.diff(frequency).shift(-frequency)
    y = transformed_df  #
    alpha = calc_alpha(data, y)
    theta = calc_theta(data, y, alpha)
    sigma2 = calc_sigma2(data, y, alpha)

    if method == 'Log':
        theta = calc_log_theta(theta, sigma2, alpha)
        # get rid of any infs
        theta.replace([np.inf, -np.inf], np.nan, inplace=True)

        # ignore any outlier greater than 2 std deviations from the median
        median = theta.median()
        theta[np.abs(theta - median) > (2 * theta.std())] = np.nan

    stats = pd.DataFrame({
        'Volatility': data.std(axis=0) * np.sqrt(num_business_days),
        'Drift': data.mean(axis=0) * num_business_days,
        'Mean Reversion Speed': alpha,
        'Long Run Mean': theta,
        'Reversion Volatility': np.sqrt(sigma2)
    })

    correlation = data.corr()
    return stats, correlation, data


def start_of_return(index, source):
    """An innovation is dated at the START of the return it belongs to - `calc_statistics`'
    `shift(-frequency)`, and the one clock the factor calibration joins every estimator's `delta`
    on. `index` are the dates the returns END on, `source` the observations they were differenced
    from."""
    at = source.get_indexer(index)
    assert at.min() > 0, 'an innovation dated off the observations it was differenced from'
    return source[at - 1]


def integrate_piecewise_linear(fn, shared, time_grid, tenor1, val1, tenor2=None, val2=None,
                               origin=0.0):
    """`fn` integrated over [0, t] for each `t` of `time_grid`, the curves (`tenor`, `val`)
    piecewise linear in the time they are quoted on, which the grid starts `origin` into: a fork's
    does (`utils.TimeGrid.origin`), and reads each curve from there."""
    def final_integration_points(only_np, int_points, interp_value):
        # return all but last point and make a tensor if necessary
        return int_points[:-1] if only_np else shared.t_PreCalc.setdefault(
            ('integration', tuple(int_points[:-1])), interp_value.new(int_points[:-1]))

    def knots(tenor):
        # a curve's own knots inside the grid, counted from the grid's start
        inside = tenor - origin
        return inside[(inside > 0.0) & (inside < max_time)]

    t = np.union1d(0.0, time_grid)
    np_only = isinstance(val1, np.ndarray)
    max_time = time_grid.max()
    integration_points = np.union1d(t, knots(tenor1))

    if val2 is not None:
        integration_points = np.union1d(integration_points, knots(tenor2))
        _, interp_val1, m1 = piecewise_linear(integration_points, tenor1, val1, shared, origin)
        dt, interp_val2, m2 = piecewise_linear(integration_points, tenor2, val2, shared, origin)
        np_only = np_only and isinstance(val2, np.ndarray)
        t_integration_points = final_integration_points(np_only, integration_points, interp_val1)
        int_fn = fn(t_integration_points, interp_val1, interp_val2, dt, m1, m2)
    else:
        dt, interp_val, m = piecewise_linear(integration_points, tenor1, val1, shared, origin)
        t_integration_points = final_integration_points(np_only, integration_points, interp_val)
        int_fn = fn(t_integration_points, interp_val, dt, m)

    if np_only:
        integral = np.pad(np.cumsum(int_fn), [1, 0], 'constant')
        return integral[integration_points.searchsorted(time_grid)]
    else:
        integral = nnf.pad(torch.cumsum(int_fn, dim=0), (1, 0))
        if integration_points.size == time_grid.size:
            return integral
        else:
            return integral[integration_points.searchsorted(time_grid)]


def accrued_origin(factor, ref_date, time_grid):
    """The years `factor`'s day count accrues from the base date to `ref_date`, where `time_grid`
    starts its `origin` days on: the time a fork's process reads its calendar-time curves from."""
    days = time_grid.origin
    return utils.DayCount.accrual(ref_date - pd.Timedelta(days=days), days, factor.get_day_count())


# Hull white analytic integrals for 1 and 2 factor models (assuming piecewise linear vols)

#: Every closed form here divides by a power of the reversion speed and cancels in x = a dt, the
#: speed times the step it integrates over (a T for B), so a step with |x| under this takes the
#: integrand's power series in x and one above it the closed form. Either side of it both hold
#: value, first and second derivative to 4e-15 of mpmath; the closed form lost 1e-11 at a = 0.05
#: over a calibration's ten days, and its second derivative 3e-5 at x = 1e-6.
HW_SERIES_REACH = 2.0
#: The series' truncation is 1.5e-28 at the reach.
HW_SERIES_TERMS = 32
#: $g_n(x)=\int_0^1e^{xs}s^n ds=\sum_k x^k/(k!(k+n+1))$ for n = 0, 1, 2, a column each.
HW_SERIES = 1.0 / (np.cumprod(np.maximum(np.arange(HW_SERIES_TERMS), 1.0))[:, None]
                   * (np.arange(HW_SERIES_TERMS)[:, None] + np.arange(1, 4)))
#: The AtT cross term divides by the OTHER reversion speed a difference that vanishes with it, so
#: that quotient carries no removable power of alpha - see `hw_alpha_floor`.
HW_ALPHA_FLOOR = 1e-8
#: The span a curve model dividing by its tenor reads a 0 knot across, the division 0/0 there: its
#: forward is the limit off spans of one day and two, its model terms read across one. A day keeps
#: a single-precision forward's difference significant.
TENOR_FLOOR = 1.0 / 365.0


def hw_alpha_floor(a):
    """A reversion speed held off exact zero, sign kept, for the ONE division no series repairs.

    Alpha defaults to 0 on both price factors and `scipy.least_squares` runs under bounds that
    straddle zero, so exactly 0.0 is reachable by authoring and by solving. Everywhere else that
    is a removable singularity with a series (`hw_calc_H`, `hw_calc_IJK`, `hw_calc_B`), but both
    `AtT` assemblies divide by a reversion speed a difference of integrals that vanishes with it,
    and that quotient's limit is a $(t-s)$-weighted moment integral this module does not carry.
    The 1 factor bracket is identically zero at $\\alpha=0$, so $0\\cdot\\inf$ puts a NaN where a
    repaired $B$ looks handled; both are floored in their own `precalculate`.

    The quotient's error is the integrals' own at the OTHER reversion speed amplified by
    $1/\\alpha$: 3.8e-8 at the floor, 4.1e-4 at 1e-12, and none of the number at 1e-16. Below it
    the model is evaluated at $\\pm$`HW_ALPHA_FLOOR`, a perturbation of 1.4e-7 relative on $B$ at
    thirty years; clamping the DIVISOR alone instead zeroes a third of AtT and moves the benchmark
    price 0.5%.

    Bit-identical above the floor - `where` selects, it does not round. The array library comes
    off `a` because the 2 factor model hands a tensor and the 1 factor one a python float.
    """
    if isinstance(a, torch.Tensor):
        return torch.where(
            a.abs() < HW_ALPHA_FLOOR, torch.copysign(a.new_tensor(HW_ALPHA_FLOOR), a), a)
    return np.where(np.abs(a) < HW_ALPHA_FLOOR, np.copysign(HW_ALPHA_FLOOR, a), a)


def hw_series(x):
    """`[g_0, g_1, g_2]` at `x` on a last axis by their power series (`HW_SERIES`), entire and so
    exact through x = 0. The powers by repeated squaring: a cumulative product's double backward
    divides by x and lost 2e-10 of a second derivative at x = 1e-6."""
    lib = torch if isinstance(x, torch.Tensor) else np
    powers, square = lib.concatenate([lib.ones_like(x)[..., None], x[..., None]], -1), x * x
    while powers.shape[-1] < HW_SERIES_TERMS:
        powers, square = lib.concatenate([powers, powers * square[..., None]], -1), square * square
    return powers @ (x.new_tensor(HW_SERIES) if lib is torch else HW_SERIES)


def hw_series_branch(x, a, series, closed):
    """A step integral at `x` = a dt: `series()` where |x| is under `HW_SERIES_REACH`, `closed(a)`
    above it, `a` held at one where the series is taken so the closed leg stays finite there.

    On the host, and in numpy, a call whose steps all take one leg runs that leg alone; a mixed
    call, and every call on a device - where the test would be a sync - runs both and selects.
    """
    lib = torch if isinstance(x, torch.Tensor) else np
    small = abs(x) < HW_SERIES_REACH
    if lib is np or x.device.type == 'cpu':
        if small.all():
            return series()
        if not small.any():
            return closed(a)
    return lib.where(small, series(), closed(lib.where(small, 1.0, a)))


def hw_calc_H(a, exp):
    """$\\int_t^{t+dt}e^{as}(v+m(s-t))ds$ per step, by `hw_series_branch`."""
    def H(t, v, dt, m):
        x = a * dt

        def closed(a):
            # sympy.simplify(sympy.integrate(sympy.exp(a * s) * (v + m * (s - t)), (s, t, t + dt)))
            return ((-a * v + m) * exp(a * t) + (a * m * dt + a * v - m) * exp(a * (dt + t))) / (a * a)

        def series():
            g = hw_series(x)
            return (v * g[..., 0] + m * dt * g[..., 1]) * dt * exp(a * t)

        return hw_series_branch(x, a, series, closed)

    return H


def hw_calc_IJK(a, exp):
    """$\\int_t^{t+dt}e^{as}(v_i+m_i(s-t))(v_j+m_j(s-t))ds$ per step, by `hw_series_branch`."""
    def IJK(t, vi, vj, dt, mi, mj):
        x, dt2, mi_mj, mj_vi_p_mi_vj, vi_vj = a * dt, dt * dt, mi * mj, mj * vi + mi * vj, vi * vj

        def closed(a):
            # sympy.simplify(sympy.integrate(sympy.exp(a*s)*(vi+mi*(s-t))*(vj+mj*(s-t)), (s,t,t+dt)))
            a2 = a * a
            return ((a2 * (dt2 * mi_mj + dt * mj_vi_p_mi_vj + vi_vj) + 2 * mi_mj * (1 - a * dt)
                     - a * mj_vi_p_mi_vj) * exp(a * dt) - a2 * vi_vj + a * mj_vi_p_mi_vj
                    - 2 * mi_mj) * exp(a * t) / (a * a2)

        def series():
            g = hw_series(x)
            return (vi_vj * g[..., 0] + dt * (mj_vi_p_mi_vj * g[..., 1] + dt * mi_mj * g[..., 2])
                    ) * dt * exp(a * t)

        return hw_series_branch(x, a, series, closed)

    return IJK


def hw_calc_B(a, tenor):
    """$B(T)=\\frac{1-e^{-aT}}{a}=Tg_0(-aT)$, the Hull-White tenor loading and, at $2a$, the OU
    variance, spelled once, by `hw_series_branch`: the closed form's value is exact, its derivatives
    in `a` are a quotient's and cancel as `hw_calc_IJK` does.

    A finite $B$ is not a finite $A$: both rate models divide this by the reversion speed again when
    they assemble `AtT`, which is `hw_alpha_floor`'s business rather than this series'.
    """
    x = -a * tenor
    expm1 = torch.expm1 if isinstance(x, torch.Tensor) else np.expm1
    return hw_series_branch(
        x, a, lambda: tenor * hw_series(x)[..., 0], lambda a: -expm1(-a * tenor) / a)


def hmm_forward_backward(log_pi, log_P, log_emit):
    """Log-space forward-backward for a discrete-state HMM. `log_emit` is (T, S) of
    per-step per-state emission log-densities; returns smoothed posteriors `gamma`
    (T, S), pairwise posteriors `xi` (T-1, S, S), and log-likelihood. Used by every
    Markov-style calibration class."""
    from scipy.special import logsumexp
    T, S = log_emit.shape
    log_alpha = np.full((T, S), -np.inf)
    log_alpha[0] = log_pi + log_emit[0]
    for t in range(1, T):
        log_alpha[t] = logsumexp(log_alpha[t - 1, :, None] + log_P, axis=0) + log_emit[t]
    log_lik = logsumexp(log_alpha[-1])
    log_beta = np.zeros((T, S))
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_P + (log_emit[t + 1] + log_beta[t + 1])[None, :], axis=1)
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)
    log_xi = (log_alpha[:-1, :, None] + log_P[None, :, :]
              + log_emit[1:, None, :] + log_beta[1:, None, :])
    log_xi -= logsumexp(log_xi.reshape(T - 1, -1), axis=1)[:, None, None]
    xi = np.exp(log_xi)
    return gamma, xi, log_lik


def stress_belief(p, e, stay, enter, var):
    """P(stress) after the innovation `e` from `p` before it, in a two-state chain that stays in stress
    with probability `stay` and enters it with `enter`, `e` Gaussian of variance `var` = (quiet, stress)
    by state: the chain's step, then Bayes on the likelihood ratio. Arrays or tensors alike."""
    exp = torch.exp if isinstance(e, torch.Tensor) else np.exp
    prior = p * stay + (1.0 - p) * enter
    # quiet over stress as one ratio: far in the tail the two likelihoods both underflow
    ratio = (var[1] / var[0]) ** 0.5 * exp(-0.5 * e * e * (1.0 / var[0] - 1.0 / var[1]))
    return prior / (prior + (1.0 - prior) * ratio)


def garch11_t_mle(x):
    """Zero-mean GARCH(1,1) with standardised Student-t innovations, MLE on the series `x`.

    Returns `(omega, alpha, beta, nu, h, se)` in the units of `x` - the caller owns any rescaling.
    `h` is the filtered conditional-variance path seeded at the sample variance, so `h[-1]` is the
    variance OF the last observation: one step stale as a "today's state" stamp, which is `H0`.

    Uses `arch` if importable, else scipy L-BFGS-B on the identical log-likelihood, with
    asymptotic standard errors from a central-difference numerical Hessian (per-coordinate step,
    omega ~1e-2 and nu ~7.5 differing by orders of magnitude)."""
    from scipy.special import gammaln
    var0 = float(np.var(x))

    def filtered(omega, alpha, beta):
        h = np.empty_like(x)
        h[0] = var0
        for i in range(1, len(x)):
            h[i] = omega + alpha * x[i - 1] ** 2 + beta * h[i - 1]
        return h

    def negll(th):
        omega, alpha, beta, nu = th
        if omega <= 0.0 or nu <= 2.0 or alpha < 0.0 or beta < 0.0:
            return 1.0e10
        h = filtered(omega, alpha, beta)
        ne = nu - 2.0
        ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(ne * np.pi)
              - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(x ** 2 / (h * ne)))
        return -ll.sum()

    try:
        from arch import arch_model
        res = arch_model(x, mean='Zero', vol='GARCH', p=1, q=1, dist='t').fit(disp='off')
        omega, alpha, beta, nu = (float(res.params[k]) for k in ('omega', 'alpha[1]', 'beta[1]', 'nu'))
        se = {k: float(v) for k, v in zip(('omega', 'alpha', 'beta', 'nu'), res.std_err[
            ['omega', 'alpha[1]', 'beta[1]', 'nu']].values)}
        h = np.asarray(res.conditional_volatility, dtype=np.float64) ** 2
    except ImportError:
        from scipy.optimize import minimize
        opt = minimize(negll, np.array([0.01, 0.05, 0.90, 8.0]), method='L-BFGS-B',
                       bounds=[(1e-8, None), (0.0, 0.999), (0.0, 0.999), (2.05, 200.0)],
                       options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-8})
        omega, alpha, beta, nu = opt.x
        step = 1e-4 * (np.abs(opt.x) + 1e-3)
        H = np.zeros((4, 4))
        for i in range(4):
            for j in range(i, 4):
                ei, ej = np.zeros(4), np.zeros(4)
                ei[i], ej[j] = step[i], step[j]
                H[i, j] = H[j, i] = (negll(opt.x + ei + ej) - negll(opt.x + ei - ej)
                                     - negll(opt.x - ei + ej) + negll(opt.x - ei - ej)
                                     ) / (4 * step[i] * step[j])
        se = dict(zip(('omega', 'alpha', 'beta', 'nu'), np.sqrt(np.abs(np.diag(np.linalg.inv(H))))))
        h = filtered(omega, alpha, beta)
    return float(omega), float(alpha), float(beta), float(nu), h, se


def arx1_t_mle(equations, nu_bounds=(3.0, 50.0), mean=None, garch=False):
    """Joint MLE of a SYSTEM of AR(1)/ARX(1) equations sharing one Student-t degrees of freedom:

        y_t = mu_t + phi(y_{t-1} - mu_t) + gamma*x_t + sigma_t*e_t,  e_t ~ standardised t_nu

    `equations` is `[(y, x), ...]`, `x` None for a plain AR(1) and otherwise aligned to the
    TARGET rows (`len(x) == len(y) - 1`), so a same-step regressor is `np.diff(other)`. Returns
    `([ARX1Fit, ...], nu, se)`.

    ONE nu, fitted jointly, because the process it calibrates draws one chi2 per step and shares
    it across its factors: the innovation vector is an elliptical multivariate t rather than t
    marginals under a Gaussian copula. Both optional switches exist for the same reason.

    `mean` is the level the AR reverts to. None fits a scalar intercept per equation. An ARRAY
    makes mu_t an observable the caller supplies, aligned to the target rows and applied to both
    sides with no intercept fitted (a zero array is then "no intercept"). It must be the mean the
    SIMULATOR reverts to at the same row - strictly lagged - or the fit runs against a filtration
    the model does not have.

    `garch` replaces the per-equation constant sigma with its own GARCH(1,1) on
    `garch11_t_mle`'s recursion and seeding, fitted HERE inside the same likelihood as the
    conditional mean rather than afterwards on its residual.

    scipy L-BFGS-B on the exact log-likelihood from an OLS start, with asymptotic standard errors
    from a central-difference numerical Hessian."""
    from scipy.optimize import minimize
    from scipy.special import gammaln

    prepared, th0, bounds, var0 = [], [], [], []
    n_scale = 3 if garch else 1
    for y, x in equations:
        y = np.asarray(y, dtype=np.float64)
        if mean is None:
            design = np.column_stack([np.ones(y.size - 1), y[:-1]] + ([] if x is None else [x]))
            target = y[1:]
        else:
            design = np.column_stack([y[:-1] - mean] + ([] if x is None else [x]))
            target = y[1:] - mean
        ols = np.linalg.lstsq(design, target, rcond=None)[0]
        resid0 = target - design @ ols
        prepared.append((y[1:], y[:-1], x))
        var0.append(resid0.var())
        th0.append(ols[1] if mean is None else ols[0])
        bounds.append((-0.9999, 0.9999))
        if mean is None:
            th0.append(ols[0] / (1.0 - ols[1]))
            bounds.append((None, None))
        if garch:
            th0 += [np.log(0.05 * var0[-1]), 0.05, 0.90]
            bounds += [(None, None), (0.0, 0.999), (0.0, 0.999)]
        else:
            th0.append(np.log(resid0.std()))
            bounds.append((None, None))
        if x is not None:
            th0.append(ols[-1])
            bounds.append((None, None))
    n_mean = int(mean is None)
    starts = np.cumsum([0] + [1 + n_mean + n_scale + (x is not None) for _, _, x in prepared])
    th0.append(min(max(6.0, nu_bounds[0]), nu_bounds[1]))
    bounds.append(nu_bounds)

    def residual(th, i):
        y1, y0, x = prepared[i]
        s = starts[i] + 1 + n_mean
        phi, mu = th[starts[i]], th[starts[i] + 1] if mean is None else mean
        e = y1 - (mu + phi * (y0 - mu))
        e = e if x is None else e - th[s + n_scale] * x
        if not garch:
            return e, np.exp(th[s])
        omega, alpha, beta = np.exp(th[s]), th[s + 1], th[s + 2]
        h = np.empty_like(e)
        h[0] = var0[i]
        for k in range(1, e.size):
            h[k] = omega + alpha * e[k - 1] ** 2 + beta * h[k - 1]
        return e, np.sqrt(h)

    def negll(th):
        nu, ne = th[-1], th[-1] - 2.0
        const = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(ne * np.pi)
        out = 0.0
        for i in range(len(prepared)):
            e, sigma = residual(th, i)
            out -= (const - np.log(sigma)
                    - (nu + 1) / 2 * np.log1p(e * e / (sigma * sigma * ne))).sum()
        return out

    th = minimize(negll, np.array(th0), method='L-BFGS-B', bounds=bounds,
                  options={'maxiter': 4000, 'ftol': 1e-14, 'gtol': 1e-10}).x
    n = th.size
    step = 1.0e-5 * (np.abs(th) + 1.0e-3)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = step[i], step[j]
            H[i, j] = H[j, i] = (negll(th + ei + ej) - negll(th + ei - ej)
                                 - negll(th - ei + ej) + negll(th - ei - ej)) / (4 * step[i] * step[j])
    se = np.sqrt(np.abs(np.diag(np.linalg.inv(H))))
    fits = []
    for i, (_, _, x) in enumerate(prepared):
        e, sigma = residual(th, i)
        s = starts[i] + 1 + n_mean
        fits.append(utils.ARX1Fit(
            float(th[starts[i]]), float(th[starts[i] + 1]) if mean is None else mean,
            sigma if garch else float(sigma),
            float(th[s + n_scale]) if x is not None else 0.0, e / sigma,
            (float(np.exp(th[s])), float(th[s + 1]), float(th[s + 2])) if garch else None))
    return fits, float(th[-1]), {
        'phi': [float(se[s]) for s in starts[:-1]], 'nu': float(se[-1]),
        'gamma': [float(se[s + 1 + n_mean + n_scale]) if x is not None else 0.0
                  for s, (_, _, x) in zip(starts[:-1], prepared)]}


# State-reveal tags for `reveal_state_at`, read by `HedgeMonteCarlo._reveal_transform`: under the
# returns state a CONTINUOUS segment, a price or a price difference, is mapped against the t0 spot,
# and a SUFFICIENT one (log h, log sigma^2, a belief) is revealed as it is.
REVEAL_CONTINUOUS = 'continuous'
REVEAL_SUFFICIENT = 'sufficient'

# The `Observed_Scenario` key of the tape's forward-filled rows, the London fixing calendar's fill:
# every replay holds its state across a flagged row, and a tape stating none has none.
FILLED_ROWS = 'Filled_Rows'


class StochasticProcess(object):
    """Base class for all stochastic processes"""

    def __init__(self, factor, param):
        self.factor = factor
        self.param = param
        self.params_ok = True
        #: `utils.calc_curve_forwards`' per-grid quantities, kept across calls and forks
        self.forward_grids = {}

    def copy(self):
        """Shallow copy, for forking a process for nested simulation (inner MC): the fork can
        be precalculated against a different shared state / time grid without clobbering the
        outer instance's precalc-derived attributes (`spot0`, `scenario_horizon`, `z_offset`,
        ...). Construction-time references (`factor`, `param`, `implied`) are shared, which is
        intentional - they are read-only after setup."""
        return copy.copy(self)

    def step_carry(self, ref_date, time_grid, shared):
        """The steps from today over the scenario dates (`delta_scen_t`), the grid each step's curves
        are read on, today then every step's start (`scen_grid`), its day the base calendar's, and
        `carry_days`, each step carried between its two ends' spot dates: the quote is the price for
        delivery on its spot date."""
        self.delta_scen_t = np.diff(np.insert(time_grid.scen_time_grid, 0, 0)).reshape(-1, 1)
        today = time_grid.scenario_grid[:1].copy()
        today[:, utils.TIME_GRID_MTM] = 0.0
        self.scen_grid = np.vstack([today, time_grid.scenario_grid[:-1]])
        self.carry_days = utils.spot_carry(shared.spot_lag(self.factor_key, ref_date), self.delta_scen_t,
                                           self.scen_grid[:, utils.TIME_GRID_MTM].reshape(-1, 1))
        # a static curve under `NoModel: RiskNeutral` rolls forward from the base date, which a
        # fork's grid starts `origin` days after
        self.scen_grid[:, utils.TIME_GRID_MTM] += time_grid.origin

    def carry(self, shared_mem, batch):
        """`(r - q)` integrated over each scenario step between the spot dates of its two ends, off
        the underlying's own curves: per path of `batch` where one is simulated, one row over all of
        it where both are static."""
        rates = [utils.calc_time_grid_curve_rate(
            x, self.scen_grid, shared_mem, n_batch_dims=len(batch)).gather_weighted_curve(
            shared_mem, *self.carry_days) for x in (self.r_t, self.q_t)]
        carry = torch.squeeze(rates[0] - rates[1], dim=1)
        # a fork's gather comes back flat over its two batch axes
        return carry.reshape([-1] + (list(batch) if carry.shape[-1] > 1 else [1] * len(batch)))

    def link_references(self, implied_tensor, implied_var, implied_factors):
        """link market variables across different risk factors"""
        pass

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        pass

    def basis_decay(self):
        """`(phi, lam)` — how a composed spot's basis tail decays away from its current level,
        consumed at compile by `instruments.get_observed_basis_decay` for pricers that project a
        composed spot forward (`pv_average_price_swap`). `lam` is the slow-mean EWMA coefficient,
        0.0 when off. One model per payoff: the base REFUSES rather than lending another law's
        projection — a basis process either states its own pair or its legs do not price."""
        raise Exception(f'{type(self).__name__} declares no basis-decay projection - a deal '
                        f'pricing a composed spot through this basis needs the law to state its '
                        f'own (phi, lam), never another model\'s')

    @classmethod
    def privileged_layout(cls, param):
        """Static {name: dim} schema of privileged factors this process emits, derivable from
        param alone for the policy's privileged-encoder sizing at construction time."""
        return {}

    def privileged_factors(self, simulated):
        """Privileged factors the asymmetric critic sees but the actor does not — dict of
        (T, B, dim) tensors keyed by name. `simulated` is this process's (T, B) path."""
        return {}

    def calibrated_annual_vol(self):
        """Annualized FRACTIONAL vol implied by this process's calibrated params, or None if
        the process does not characterize a single scalar spot vol. Consumed by the utility-
        scale fallback (hedge_bundle.Bundle._resolve_utility_scale) when Spot_Price_History is absent —
        the calibrated substitute for the realized-vol read off the history window. Default None
        (no vol characterization); spot models that own a calibrated vol override it."""
        return None

    def revealed_annual_vol(self, log_h):
        """Map this process's revealed log-conditional-variance surface `log_h` (T, B) to
        annualized fractional vol (T, B), or None if the process exposes no log-variance
        sufficient statistic. Consumed by the state-dependent bid/offer half-spread
        (`hedge_bundle.per_contract_kappa` Vol_Scale) — the per-step, per-path vol driver.
        Default None."""
        return None

    @property
    def bridge_variance_rate(self):
        """Annualized log-variance rate of THIS factor as a scalar, or None.

        A barrier is monitored continuously while a deal's grid observes its own dates, so
        whether a path crossed in between is a conditional probability, and the Brownian bridge
        that answers it needs the variance of the interval spanned.

        A RATE against elapsed time rather than a per-interval array, elapsed time being the one
        coordinate a deal grid and the scenario grid share. Exact where the vol is constant; a
        process whose interval variance is not proportional to elapsed time returns None and
        falls back to observing endpoints. It must come from the SIMULATION model, never a
        pricing implied vol - a different quantity with the same units.
        """
        return None

    def reveal_state_at(self, t, buffer):
        """Ordered market-state segments `[(block, reveal_kind), ...]` this factor exposes to the
        value function at scenario-time index `t` - the deep state the DP/MPC solvers consume.
        `block` is factor-dims-leading with the batch axis TRAILING; the calc owns the batch
        reshape. Default: the whole factor state at `t` as one continuous segment, which covers a
        scalar spot, a compact carry curve and a full tenor curve alike. `self.factor_key` is set
        by the calc before reveal is ever called."""
        return [(buffer[self.factor_key][t], REVEAL_CONTINUOUS)]

    # Model-agnostic seed/publish protocol - the only verbs the calc speaks. SEEDS run before
    # ANY generate (`inner_fork_seed`, `print_seed`, `outer_reseed`) and read only the handed
    # state; PUBLICATIONS run after a generate/replay and re-derive revealed state along a path.
    def inner_fork_seed(self, factor_key, outer_buf, t, leaves=None):
        """Buffer entries seeding this process's inner-MC fork at outer time `t` from the
        outer path — the per-outer-path t=0 privileged sufficient statistic the fork reprices
        from (regime for the HMM, conditional variance for GARCH). Keyed by the buffer key the
        process's `generate` consumes, so the forker runs one uniform loop across process types
        instead of type-branching. Default: nothing to seed.

        `leaves`, the gradient fork's leaf dict holding the level at `factor_key`, asks for the
        seeds built from leaves at the coordinates `reveal_state_at` shows before the level, added
        to it under `diff_state_leaves()`, so each column's label is its slope at the others
        fixed."""
        return {}

    def print_seed(self, factor_key, state, t):
        """First-step conditioning from a STATE SNAPSHOT - the session-print protocol. The state
        at any start (calibrated t0, burn-in restart, inner fork at day t) already contains the
        observed session prints as the print factors' own values, and a bridge/chain law places a
        print on the path to the next own-session value with unit loading. A process implementing
        this publishes the per-path first-step conditional shift for the factor it informs;
        consumers fold it where their step drift is built, so forward and replay share it
        structurally. Present in state means condition; absent means nothing to condition on.

        TWO INVARIANTS THE CALLER OWNS: the returned keys are FOREIGN, so every seed must be
        published before ANY generate (the consumer may be topologically upstream); and they are
        consumed STATE rather than path series, so the caller drops them once the run has
        generated, or a fork's republication filter mistakes a per-path scalar for a path."""
        return {}


    def outer_reseed(self):
        """Buffer entries seeding the NEXT outer run's t=0 state from THIS run's just-generated
        terminal state — the diff-ML `Randomize_Initial_State` burn-in. Returned (not written)
        so the calc can stash them across the reset that clears the buffer. Default: none."""
        return {}

    def reseed_from_path(self, simulated, shared_mem):
        """Re-derive and publish this process's path-dependent revealed state ALONG a supplied
        path `simulated` (the `Observed_Scenario` / stepper replay, where a driver path replaces
        the generated one). Publishes to `shared_mem.t_Scenario_Buffer` under this process's own
        keys. Default: nothing to replay."""
        pass

    def filled_rows(self, shared_mem, n):
        """The first `n` rows of this factor's `<factor>,Filled_Rows` flag on the replayed tape, the
        rows its own column was forward-filled on and no market time passed; none where it states none."""
        flag = shared_mem.t_Scenario_Buffer.get((self.factor_key, FILLED_ROWS))
        return [False] * n if flag is None else np.asarray(flag[:n], bool).tolist()

    def reseed_inner_state(self, factor_key, simulated, outer_buf, t, shared_mem, opts, with_grad):
        """Post-generate inner-fork coherence: publish any path-dependent revealed state the
        bootstrap's `reveal_state_at` consumes at t+1 (e.g. a filtered belief), keyed by this
        process. `opts` is the hedge runtime (`hedge_bundle.construct_hedge_runtime`), whose
        switches a process reads by name. Returns grad-leaf entries `{key: leaf}` to fold into the twin-loss `state_t_leaves`
        when `with_grad`. Default: nothing to publish, no leaves."""
        return {}

    def diff_state_leaves(self):
        """Ordered buffer-key suffixes of this process's DIFFERENTIABLE state coordinates — the
        market columns (before the trailing price) the twin loss supervises via the state leaf
        `inner_fork_seed` makes of each rather than the raw factor leaf.
        The solver reads this to project leaf grads into market columns without knowing any model
        concept. Default: none (price-only / masked state)."""
        return ()

    def forward_curve(self, tensor, time_grid_years, shared, mul_time=True, floor=0.0):
        """`utils.calc_curve_forwards` lifted to a per-path BATCH of curves. `tensor` is the
        t=0 curve: `(n_tenors,)` calibrated, or `(n_tenors, B)` per-path (inner-MC fork or
        diff-ML t=0 burn-in). Calibrated gives one call returning `(T, n_tenors)`; per-path
        returns `(T, n_tenors, B)`. `utils.calc_curve_forwards` is shape-dispatched, so both
        cases are one call."""
        return utils.calc_curve_forwards(
            self.factor, tensor, time_grid_years, shared, mul_time=mul_time, floor=floor,
            grids=self.forward_grids)

    @staticmethod
    def align_rank(x, ndim):
        """Right-pad `x` with trailing singleton axes to rank `ndim` so a canonical
        lower-rank tensor (a calibrated `(T, n_tenors)` curve) broadcasts against a
        higher-rank one (the `(T, n_tenors, B)` per-path or `(T, n_tenors, B, B2)`
        inner stochastic component). Target rank is explicit; no-op when already there."""
        return x.reshape(*x.shape, *([1] * (ndim - x.ndim)))


class GBMAssetPriceModel(StochasticProcess):
    """The Geometric Brownian Motion Stochastic Process"""

    documentation = ('Asset Pricing', [
        'Geometric Brownian motion [@black1973] with constant parameters for an equity price or an FX',
        'rate, under the historical measure: the drift is an estimated real-world one, not the carry.',
        '',
        '$$ dS(t) = \\mu S(t)\\,dt + \\sigma S(t)\\,dW(t),\\qquad',
        'S(t) = S(0)\\exp\\Big(\\big(\\mu-\\tfrac12\\sigma^2\\big)t+\\sigma W(t)\\Big)$$',
        '',
        'Where:',
        '',
        '- $\\mu$ is **Drift** and $\\sigma$ is **Vol**, both annualised constants',
        "- $S(0)$ is the price factor's current value",
        '- $W$ is a standard Brownian motion; each simulation step draws its increment exactly',
        '',
        '[GBMAssetPriceCalibration](../calibration/asset_pricing.md#gbmassetpricecalibration) estimates',
        'both parameters.',
        ])

    factor_types = ('EquityPrice', 'FxRate')
    fields = [
        F('Vol', 'Float', default=0.0,
          description='The constant annualised lognormal volatility of the simulated factor, as a '
                      'decimal'),
        F('Drift', 'Float', default=0.0,
          description='The constant annualised real-world drift of the simulated factor, as a '
                      'decimal, estimated from history rather than the carry')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(GBMAssetPriceModel, self).__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size

        dt = np.diff(np.hstack(([0], time_grid.time_grid_years)))
        var = self.param['Vol'] * self.param['Vol'] * dt
        self.drift = tensor.new((self.param['Drift'] * dt - 0.5 * var).reshape(-1, 1))
        self.vol = tensor.new((np.sqrt(var)).reshape(-1, 1))

        self.spot = tensor

    @property
    def bridge_variance_rate(self):
        """Lognormal with a constant vol, so the bridge applies exactly between any two dates."""
        return float(self.param['Vol']) ** 2

    @property
    def correlation_name(self):
        return 'LognormalDiffusionProcess', [()]

    def generate(self, shared_mem):
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        if Z.ndim == 2:
            f1 = (self.drift + self.vol * Z).cumsum(axis=0)
            return self.spot * torch.exp(f1)
        # Inner MC (T, B, B2): per-step drift/vol arrays (T,1) -> (T,1,1); the per-outer-
        # path spot (B,)/(1,) -> (1,B,1)/(1,1,1) so each outer path's spot broadcasts
        # across its B2 inner fan-out.
        f1 = (self.drift.unsqueeze(-1) + self.vol.unsqueeze(-1) * Z).cumsum(axis=0)
        return self.align_rank(self.spot.unsqueeze(0), Z.ndim) * torch.exp(f1)


class GBMAssetPriceCalibration(object):
    """Lognormal drift and volatility from `calc_statistics`. Takes no tuning."""
    documentation_calibration = ('Asset Pricing', [
        'Estimates the drift and volatility of `GBMAssetPriceModel` [@black1973] under the historical',
        'measure. Takes no tuning.',
        '',
        "**Data.** The factor's spot column. $r_t=\\log S_{t+1}-\\log S_t$, each row one business day",
        '(levels below $10^{-4}$ are floored before the log).',
        '',
        '**Estimator.** The random-walk moments of [the shared OU regression](general.md#the-shared-ou-regression):',
        '',
        '$$\\hat\\sigma=\\mathrm{sd}(r)\\sqrt{252},\\qquad \\hat\\mu=252\\,\\bar r+\\tfrac12\\hat\\sigma^2$$',
        '',
        '$\\hat\\mu$ is the arithmetic drift, so $E[S_t]=S_0e^{\\hat\\mu t}$ under the fitted model.',
        '',
        '**Writes.**',
        '',
        '| Field | Value |',
        '|---|---|',
        '| `Vol` | $\\mathrm{clip}(\\hat\\sigma,\\,0.01,\\,0.5)$ |',
        '| `Drift` | $\\mathrm{clip}(\\hat\\mu,\\,-0.1,\\,0.1)$ |',
        '',
        '`correlation` is `[[1.0]]` and `delta` is $r_t$. The two clips are positional defaults of',
        '`calibrate` (`vol_cuttoff`, `drift_cuttoff`) that the framework never overrides, so they are fixed;',
        'a clip that binds is not logged.',
        '',
        '**Limitations.** The drift is weakly identified: its standard error is $\\hat\\sigma/\\sqrt{N/252}$ for',
        '$N$ daily returns (0.063 at $\\hat\\sigma=0.2$ over ten years), and is neither written nor logged.',
        'Both parameters are constant over the window.',
        ])
    model_type = 'GBMAssetPriceModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0, vol_cuttoff=0.5, drift_cuttoff=0.1):
        stats, correlation, delta = calc_statistics(
            data_frame, method='Log', num_business_days=num_business_days)
        mu = (stats['Drift'] + 0.5 * (stats['Volatility'] ** 2)).values[0]
        sigma = stats['Volatility'].values[0]

        return utils.CalibrationInfo(
            {'Vol': np.clip(sigma, 0.01, vol_cuttoff), 'Drift': np.clip(mu, -drift_cuttoff, drift_cuttoff)},
            [[1.0]], delta)


class GBMAssetPriceTSModelImplied(StochasticProcess):
    """The Geometric Brownian Motion Stochastic Process with implied drift and vol"""

    documentation = ('Asset Pricing', [
        'Risk-neutral geometric Brownian motion [@black1973] with a deterministic, time-dependent',
        'volatility [@merton1973], for an equity price or an FX rate. The drift is the carry read off the',
        'curves:',
        '',
        '$$ \\frac{dS(t)}{S(t)} = \\big(r(t)-q(t)-\\rho\\,v(t)\\sigma(t)\\big)\\,dt + \\sigma(t)\\,dW(t)$$',
        '',
        'Each step between scenario dates $t$ and $t+\\delta$ is exact:',
        '',
        '$$ S(t+\\delta) = S(t)\\exp\\Big(\\int_{s(t)}^{s(t+\\delta)}\\big(r(u)-q(u)\\big)du-\\rho\\big(C(t+\\delta)-C(t)\\big)',
        '-\\tfrac12\\big(V(t+\\delta)-V(t)\\big)+\\sqrt{V(t+\\delta)-V(t)}\\,Z\\Big)$$',
        '',
        'Where:',
        '',
        '- $\\sigma(t)$ is the **Vol** curve of the `GBMAssetPriceTSModelParameters` factor, piecewise LINEAR',
        '  in time between its knots and flat beyond the last; $V(t)=\\int_0^t\\sigma(u)^2du$ and',
        '  $C(t)=\\int_0^tv(u)\\sigma(u)du$ are integrated exactly on that shape',
        "- $r$ and $q$ are, for an **EquityPrice**, the zero curve of the equity's currency and its dividend",
        '  curve, and for an **FxRate**, the domestic and foreign zero curves [@garman1983]; each step reads',
        "  them as they stand at the step's start, so a simulated curve moves the drift",
        "- $s(t)$ is the spot date of $t$, the factor's **Settlement_Days** business days on: the price is",
        "  the one for delivery then, so its carry runs between spot dates, as a deal's forward does",
        "- $v$ and $\\rho$ are the quanto term, applied only to an **EquityPrice** whose currency's FX rate",
        "  is itself simulated with implied parameters: $v$ is that FX rate's **Vol** curve and $\\rho$ the",
        "  **Quanto_FX_Correlation** of the equity's parameter factor. Otherwise, and always for an",
        '  **FxRate**, $\\rho=0$:',
        '',
        '$$ S(t) = S(0)\\exp\\Big(\\int_{s(0)}^{s(t)}\\big(r(u)-q(u)\\big)du-\\tfrac12V(t)+\\int_0^t\\sigma(u)\\,dW(u)\\Big)$$',
        '',
        '- $Z$ is a standard normal',
        '',
        '**Risk_Premium** is declared and not read: no risk premium enters the simulation.',
        ])

    factor_types = ('EquityPrice', 'FxRate')
    fields = [
        F('Risk_Premium', 'Curve', default=None,
          description='A risk premium curve, read by nothing: the implied model simulates '
                      'risk-neutral drifts, so no real-world drift enters the exposure paths')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(GBMAssetPriceTSModelImplied, self).__init__(factor, param)
        self.implied = implied_factor
        self.factor_type = self.factor.__class__.__name__
        self.quanto_fx_tenor = None

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        def calc_vol(t, v, dt, m):
            ''' sympy.simplify(sympy.integrate((v + m * (s - t)) ** 2 , (s, t, t + dt))) '''
            return dt * (dt ** 2 * m ** 2 / 3 + dt * m * v + v ** 2)

        def cal_quanto_fx_vol(t, vi, vj, dt, mi, mj):
            ''' sympy.simplify(sympy.integrate((vi + mi * (s - t)) * (vj + mj * (s - t)), (s, t, t + dt))) '''
            return dt * (2 * dt ** 2 * mi * mj + 3 * dt * mi * vj + 3 * dt * mj * vi + 6 * vi * vj) / 6

        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        vol_tenor = self.implied.param['Vol'].array[:, 0]
        # both vol curves are of time from the base date, a fork's grid starting `origin` days on
        origin = time_grid.origin / utils.DayCount.DAYS_IN_YEAR
        self.V = torch.unsqueeze(integrate_piecewise_linear(
            calc_vol, shared, time_grid.time_grid_years, vol_tenor, implied_tensor['Vol'],
            origin=origin), dim=1)
        # per-step incremental vol, anchored at V(0)=0: the base date's own row is a step of no
        # length, where `sqrt`'s infinite derivative would make a second derivative NaN
        self.delta_vol = utils.sqrt_or_zero(self.V - nnf.pad(self.V[:-1], (0, 0, 1, 0)))
        self.spot = tensor
        self.step_carry(ref_date, time_grid, shared)
        # a zero correlation publishes no leaf (`GBMAssetPriceTSModelParameters.current_value`)
        # and carries no quanto term
        if self.factor_type == 'EquityPrice' and self.quanto_fx_tenor is not None \
                and 'Quanto_FX_Correlation' in implied_tensor:
            self.C = torch.unsqueeze(integrate_piecewise_linear(
                cal_quanto_fx_vol, shared, time_grid.time_grid_years, vol_tenor,
                implied_tensor['Vol'], self.quanto_fx_tenor, implied_tensor['Quanto_FX_Volatility'],
                origin=origin), dim=1)
            self.rho = implied_tensor['Quanto_FX_Correlation']
        else:
            self.C = 0.0
            self.rho = 0.0

    def link_references(self, implied_tensor, implied_var, implied_factors):
        """link market variables across different risk factors"""
        if self.factor_type == 'EquityPrice':
            fx_implied_index = utils.Factor('FxRate', self.factor.get_currency())
            if fx_implied_index in implied_var:
                FXImplied_vol_factor = utils.Factor(
                    'GBMAssetPriceTSModelParameters', self.factor.get_currency() + ('Vol',))
                # now set the Quanto_FX_Volatility to the same vol as the fx rate
                implied_tensor['Quanto_FX_Volatility'] = implied_var[fx_implied_index][FXImplied_vol_factor]
                if self.implied.param['Quanto_FX_Volatility'] is not None:
                    self.quanto_fx_tenor = self.implied.param['Quanto_FX_Volatility'].array[:, 0]
                else:
                    self.quanto_fx_tenor = implied_factors[
                        utils.Factor('GBMAssetPriceTSModelParameters', self.factor.get_currency())].get_tenor()

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        # this is valid for FX and Equity factors only
        if self.factor_type == 'EquityPrice':
            self.r_t = get_equity_zero_rate_factor(
                factor.name, static_ofs, stoch_ofs, all_tenors, all_factors)
            self.q_t = get_dividend_rate_factor(
                factor.name, static_ofs, stoch_ofs, all_tenors)
        elif self.factor_type == 'FxRate':
            self.r_t = get_fx_zero_rate_factor(
                self.base_currency, static_ofs, stoch_ofs, all_tenors, all_factors)
            self.q_t = get_fx_zero_rate_factor(factor.name, static_ofs, stoch_ofs, all_tenors, all_factors)
        else:
            raise Exception('Unknown factor type {}'.format(self.factor_type))

    @property
    def correlation_name(self):
        return 'LognormalDiffusionProcess', [()]

    def generate(self, shared_mem):
        """Simulate the asset price path; drift comes from the foreign/domestic (or
        dividend/repo) zero curves.

        Dual-mode on Z.ndim - outer (T, B) or inner MC (T, B, B2), where the per-step arrays and
        the spot broadcast across the fan-out.
        """
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        drift = torch.cumsum(self.carry(shared_mem, Z.shape[1:]), dim=0)
        if Z.ndim == 2:
            f1 = torch.cumsum(self.delta_vol * Z, dim=0)
            return self.spot * torch.exp(drift - self.rho * self.C - 0.5 * self.V + f1)
        f1 = torch.cumsum(self.delta_vol.unsqueeze(-1) * Z, dim=0)
        C = self.C.unsqueeze(-1) if torch.is_tensor(self.C) else self.C
        return self.align_rank(self.spot.unsqueeze(0), Z.ndim) * torch.exp(
            drift - self.rho * C - 0.5 * self.V.unsqueeze(-1) + f1)


class GBMPriceIndexModel(StochasticProcess):
    """The Geometric Brownian Motion Stochastic Process for Price Indices - can contain adjustments for seasonality"""

    documentation = ('Inflation', [
        'Geometric Brownian motion with constant parameters for a price index, under the historical measure:',
        '',
        '$$ I(t) = I(0)\\exp\\Big(\\big(\\mu-\\tfrac{1}{2}\\sigma^2\\big)\\tau(t) + \\sigma W\\big(\\tau(t)\\big)\\Big)$$',
        '',
        'Where:',
        '',
        '- $\\mu$ is **Drift** and $\\sigma$ is **Vol**, both annualised',
        "- $\\tau(t)$ is the time from the factor's **Last_Period_Start** to the latest publication date at",
        '  scenario date $t$, in years of 365.25 days, so the index moves only when a new value is',
        '  published',
        '- $W$ is a standard Brownian motion',
        '',
        '[GBMPriceIndexCalibration](../calibration/inflation.md#gbmpriceindexcalibration) estimates both',
        'parameters.',
        ])

    factor_types = ('PriceIndex',)
    fields = [
        F('Vol', 'Float', default=0.0,
          description='The constant annualised lognormal volatility of the simulated factor, as a '
                      'decimal'),
        F('Drift', 'Float', default=0.0,
          description='The constant annualised real-world drift of the simulated factor, as a '
                      'decimal, estimated from history rather than the carry'),
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(GBMPriceIndexModel, self).__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        self.z_offset = process_ofs
        # calculate the correct scenario grid
        scenario_time_grid = np.array(
            [(x - self.factor.param['Last_Period_Start']).days
             for x in self.factor.get_last_publication_dates(ref_date, time_grid.scen_time_grid.tolist())],
            dtype=np.float64)
        self.scenario_horizon = scenario_time_grid.size

        dt = np.diff(np.hstack(([0], scenario_time_grid / utils.DayCount.DAYS_IN_YEAR)))
        var = self.param['Vol'] * self.param['Vol'] * dt
        self.drift = tensor.new(self.param['Drift'] * dt - 0.5 * var).reshape(-1, 1)
        self.vol = tensor.new(np.sqrt(var)).reshape(-1, 1)

        self.spot = tensor

    @property
    def correlation_name(self):
        return 'LognormalDiffusionProcess', [()]

    def generate(self, shared_mem):
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        if Z.ndim == 2:
            f1 = torch.cumsum(self.drift + self.vol * Z, dim=0)
            return self.spot * torch.exp(f1)
        # Inner MC (T, B, B2): per-step drift/vol (T,1) -> (T,1,1); per-outer-path spot
        # (B,)/(1,) -> (1,B,1)/(1,1,1) so each outer path's spot broadcasts across B2.
        f1 = torch.cumsum(self.drift.unsqueeze(-1) + self.vol.unsqueeze(-1) * Z, dim=0)
        return self.align_rank(self.spot.unsqueeze(0), Z.ndim) * torch.exp(f1)


class GBMPriceIndexCalibration(object):
    """Lognormal drift and volatility of a price index. Takes no tuning."""
    documentation_calibration = ('Inflation', [
        'Estimates the drift and volatility of `GBMPriceIndexModel` under the historical measure. Takes no',
        'tuning.',
        '',
        '**Data.** The index column. $r_t=\\log I_{t+1}-\\log I_t$, each row one business day (levels below',
        '$10^{-4}$ are floored before the log).',
        '',
        '**Estimator.** The random-walk moments of [the shared OU regression](general.md#the-shared-ou-regression):',
        '',
        '$$\\hat\\sigma=\\mathrm{sd}(r)\\sqrt{252},\\qquad \\hat\\mu=252\\,\\bar r+\\tfrac12\\hat\\sigma^2$$',
        '',
        '**Writes.** `Vol` $=\\hat\\sigma$ and `Drift` $=\\hat\\mu$, unclipped (unlike `GBMAssetPriceCalibration`).',
        '`correlation` is `[[1.0]]` and `delta` is $r_t$.',
        '',
        "**Limitations.** The archive's row clock is daily while the process moves the index only on",
        'publication dates; an index carried forward between prints contributes zero returns and the whole',
        "move on the print row. The drift's standard error is $\\hat\\sigma/\\sqrt{N/252}$ and is not written.",
        ])
    model_type = 'GBMPriceIndexModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        stats, correlation, delta = calc_statistics(data_frame, method='Log', num_business_days=num_business_days)
        mu = (stats['Drift'] + 0.5 * (stats['Volatility'] ** 2)).values[0]
        sigma = stats['Volatility'].values[0]

        return utils.CalibrationInfo({'Vol': sigma, 'Drift': mu}, [[1.0]], delta)


#: One analytic ATM swaption. `premium` and `normal_vol` are the two readings a desk compares -
#: a premium against a premium, vols against vols - and the rest is the working, kept because
#: what a checker has to separate is WHICH of the annuity, the swap rate or the frozen loadings
#: a disagreement with the Monte Carlo lives in.
HW2FSwaption = collections.namedtuple(
    'HW2FSwaption', 'premium normal_vol annuity swap_rate variance loadings')
#: What a set of swaptions reads that theta does not reach, a row a swaption padded to one block -
#: the last time repeated, the weights past it zero - the J read's neighbours and blend, and the
#: distinct `times` with each block entry's `place` among them.
SwaptionLegs = collections.namedtuple(
    'SwaptionLegs', 'times P annuity swap_rate weight expiry index index_next blend place')


def hw2f_rows(batch):
    """A batch of `HW2FSwaption`s as one per row, each field a view of the batch's."""
    loadings = zip(*(q.unbind() for q in batch.loadings))
    return [HW2FSwaption(*fields, loadings=list(q))
            for *fields, q in zip(*(field.unbind() for field in batch[:5]), loadings)]


class HullWhite2FactorImpliedInterestRateModel(StochasticProcess):
    """Hull white 2 factor implied interest rate model for risk neutral simulation of yield curves"""

    documentation = ('Interest Rates', [
        'The two-factor Hull-White model [@hull1994]: a Gaussian short rate driven by two correlated',
        'mean-reverting factors, the G2++ form of Brigo & Mercurio [@brigo2006] with time-dependent',
        'volatilities. The $i^{th}$ factor has a volatility curve $\\sigma_i(t)$, a constant reversion speed',
        '$\\alpha_i$ and a market price of risk $\\lambda_i$.',
        '',
        'Final form of the model is:',
        '',
        '$$ D(t,T) = \\frac{D(0,T)}{D(0,t)}\\exp\\Big(-\\frac{1}{2}\\sum_{i,j=1}^2\\rho_{ij}A_{ij}(t,T)',
        '-\\sum_{i=1}^2B_i(T-t)e^{-\\alpha_it}\\big(Y_i(t)-\\tilde\\rho_iK_i(t)+\\lambda_iH_i(t)\\big)\\Big) $$',
        '',
        'Where:',
        '',
        '- $B_i(t)=\\frac{1-e^{-\\alpha_it}}{\\alpha_i}$, $Y_i(t)=\\int_0^te^{\\alpha_is}\\sigma_i(s)\\,dW_i(s)$, and $W_1$,',
        '  $W_2$ are Brownian motions with correlation $\\rho$ ($\\rho_{ij}=\\rho$ if $i\\neq j$, else 1)',
        '- $A_{ij}(t,T)=B_i(T-t)B_j(T-t)e^{-(\\alpha_i+\\alpha_j)t}J_{ij}(t)+\\frac{B_i(T-t)}{\\alpha_j}\\big(e^{-\\alpha_it}I_{ij}(t)-e^{-(\\alpha_i+\\alpha_j)t}J_{ij}(t)\\big)+\\frac{B_j(T-t)}{\\alpha_i}\\big(e^{-\\alpha_jt}I_{ji}(t)-e^{-(\\alpha_i+\\alpha_j)t}J_{ji}(t)\\big)$',
        '- $H_i(t)=\\int_0^te^{\\alpha_is}\\sigma_i(s)\\,ds$',
        '- $I_{ij}(t)=\\int_0^te^{\\alpha_is}\\sigma_i(s)\\sigma_j(s)\\,ds$',
        '- $J_{ij}(t)=\\int_0^te^{(\\alpha_i+\\alpha_j)s}\\sigma_i(s)\\sigma_j(s)\\,ds$',
        '- $K_i(t)=\\int_0^te^{\\alpha_is}\\sigma_i(s)v(s)\\,ds$',
        '',
        'The parameters are those of the `HullWhite2FactorModelParameters` factor:',
        '',
        '- $\\sigma_1$, $\\sigma_2$ are its **Sigma_1** and **Sigma_2** curves, piecewise LINEAR in time',
        '  between their knots and flat beyond the last; $H$, $I$, $J$ and $K$ are integrated exactly on',
        "  that shape, as are the bootstrap's analytic swaptions [@schrager2006]",
        '- $\\alpha_i$ is **Alpha_1**, **Alpha_2**, held at $\\pm10^{-8}$ (sign kept) where smaller, because',
        '  the assembly of $A$ divides by it',
        '- $\\rho$ is **Correlation**',
        "- $\\lambda_1$, $\\lambda_2$ are **Lambda_1**, **Lambda_2** of this process's own `Price Models`",
        '  block, which must be declared (0 for none)',
        '',
        'The quanto term applies when the parameter factor carries a nonzero **Quanto_FX_Volatility** curve,',
        "which the bootstrap sets to the FX rate's implied **Vol** curve when the rate currency has one;",
        "otherwise $v=0$. $v(t)$ is read on that curve's knots, piecewise linear. The term $-\\tilde\\rho_iK_i$",
        "is the change from the rate currency's risk-neutral measure to the base currency's.",
        "$\\tilde\\rho_i$, the FX rate's correlation with $W_i$, is **Quanto_FX_Correlation_1**, **Quanto_FX_Correlation_2**,",
        '[derived](../bootstrapping/interest_rates.md#hullwhite2factormodelparameters) from the `Correlation.FxRate.<pair>/InterestRate.<currency>`',
        'mark, and read by the drift alone. The paths correlate the FX with the curve through the `Correlations`',
        'rows on `HWImpliedInterestRate.<curve>.F1` and `.F2`, the normals $Z$ below, with $W_1=Z_1$ and',
        '$W_2=\\rho Z_1+\\sqrt{1-\\rho^2}\\,Z_2$ as the step shrinks, so rows of $\\tilde\\rho_1$ and',
        '$(\\tilde\\rho_2-\\rho\\tilde\\rho_1)/\\sqrt{1-\\rho^2}$, and 0 between `F1` and `F2`, carry the covariance the drift assumes.',
        '',
        'The increment $Y(t_{k+1})-Y(t_k)$ (where $0=t_0,t_1,t_2,\\dots$ is the simulation grid) is Gaussian with',
        'zero mean and covariance $C_{ij}=\\rho_{ij}\\big(J_{ij}(t_{k+1})-J_{ij}(t_k)\\big)$, simulated as $LZ$ with',
        '$Z$ two independent normals and',
        '',
        '$$L=\\begin{pmatrix} \\sqrt{C_{11}} & 0 \\\\ \\frac{C_{12}}{\\sqrt{C_{11}}} & \\sqrt{C_{22}-\\frac{C_{12}^2}{C_{11}}} \\end{pmatrix}$$',
        '',
        'Where an increment covariance is not positive definite, that step takes $L$ with',
        '$C_{22}-C_{12}^2/C_{11}$ floored at zero and $C_{12}/\\sqrt{C_{11}}$ zero where $C_{11}$',
        'is, each with a zero derivative where it is floored, reported at WARNING with the curve',
        'and the count of such steps.',
        ])

    factor_types = ('InterestRate',)
    fields = [
        F('Lambda_1', 'Float', default=0.0,
          description="The first factor's constant market price of risk, which moves the simulated "
                      'drift off the risk-neutral one; 0 for none'),
        F('Lambda_2', 'Float', default=0.0,
          description="The second factor's constant market price of risk, which moves the "
                      'simulated drift off the risk-neutral one; 0 for none')
    ]

    def __init__(self, factor, param, implied_factor):
        super(HullWhite2FactorImpliedInterestRateModel, self).__init__(factor, param)
        self.implied = implied_factor
        self.cache = {}
        self.factor_tenor = None
        self.grid_index = None
        self.BtT = None
        # what `schrager_pelsser_swaption` reads, and None until `covariance` has run
        self.J = self.alpha = self.rho = None

    @staticmethod
    def num_factors():
        return 2

    def link_references(self, implied_tensor, implied_var, implied_factors):
        """link market variables across different risk factors"""
        fx_implied_index = utils.Factor('FxRate', self.factor.get_currency())
        if fx_implied_index in implied_var:
            FXImplied_vol_factor = utils.Factor(
                'GBMAssetPriceTSModelParameters', self.factor.get_currency() + ('Vol',))
            # now set the Quanto_FX_Volatility to the same vol as the fx rate
            implied_tensor['Quanto_FX_Volatility'] = implied_var[fx_implied_index][FXImplied_vol_factor]
        else:
            # handle the unlikely case were we need to simulate a curve but not the fx rate.
            quantofx = self.implied.get_quanto_fx()
            if quantofx is not None:
                implied_tensor['Quanto_FX_Volatility'] = implied_tensor['Sigma_1'].new_tensor(quantofx)

    def read_cache(self, ref_date, time_grid, tensor, process_ofs):
        """The grid half of `cache`, built once per grid: a fork precalculated on another grid
        rebinds a cache of its own rather than reading, or writing, its outer's."""
        if self.cache.get('grid') is not time_grid:
            self.z_offset = process_ofs
            self.scenario_horizon = time_grid.scen_time_grid.size
            time_grid_years = np.array([self.factor.get_day_count_accrual(
                ref_date, t) for t in time_grid.scen_time_grid])
            tenor = self.factor.get_tenor()
            tenor = np.where(tenor == 0, TENOR_FLOOR, tenor)
            self.factor_tenor = tensor.new(tenor.reshape(-1, 1))
            self.factor_tenor_full = tensor.new_tensor(tenor, dtype=torch.float64)
            self.quantofx = tensor.new_tensor(
                self.implied.param['Quanto_FX_Volatility'].array[:, 1], dtype=torch.float64)

            self.cache = {'grid': time_grid, 'time_grid_years': time_grid_years,
                          't': tensor.new(time_grid_years.reshape(-1, 1)),
                          'origin': accrued_origin(self.factor, ref_date, time_grid)}
        return self.cache['time_grid_years'], self.cache['t']

    def forward_cache(self, tensor, shared):
        """The forward curve, which reads `tensor` (the t=0 curve) alone: kept while the same curve,
        unmodified and carrying no graph, comes back, rebuilt for any other."""
        if tensor.requires_grad or self.cache.get('curve') is not tensor or (
                self.cache['version'] != tensor._version):
            self.cache.update(curve=tensor, version=tensor._version, fwd_curve=self.forward_curve(
                tensor, self.cache['time_grid_years'], shared, floor=TENOR_FLOOR))
        return self.cache['fwd_curve']

    def covariance(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor,
                   simulate=False):
        """What the analytic swaption reads - `J`, the reversion speeds FLOORED and the correlation
        ASSEMBLED - and `params_ok`: the whole of what an analytic residual integrates. `simulate`
        integrates H and I as well, ahead of J, and leaves `rho J` to `precalculate`, which builds
        it beside A(t,T): the order the simulation's gradient sums in."""
        time_grid_years, _ = self.read_cache(ref_date, time_grid, tensor, process_ofs)
        origin = self.cache['origin']
        alpha = [hw_alpha_floor(implied_tensor['Alpha_1'][0].type(torch.float64)),
                 hw_alpha_floor(implied_tensor['Alpha_2'][0].type(torch.float64))]
        corr = implied_tensor['Correlation'].type(torch.float64)
        vols = [implied_tensor['Sigma_1'].type(torch.float64),
                implied_tensor['Sigma_2'].type(torch.float64)]
        vols_tenor = [self.implied.param['Sigma_1'].array[:, 0],
                      self.implied.param['Sigma_2'].array[:, 0]]
        H = [integrate_piecewise_linear(
            hw_calc_H(alpha[i], torch.exp), shared, time_grid_years, vols_tenor[i], vols[i],
            origin=origin) for i in range(2)] if simulate else None
        I = [[integrate_piecewise_linear(
            hw_calc_IJK(alpha[i], torch.exp), shared, time_grid_years, vols_tenor[i], vols[i],
            vols_tenor[j], vols[j], origin=origin)
            for j in range(2)] for i in range(2)] if simulate else None
        J = [[integrate_piecewise_linear(
            hw_calc_IJK(alpha[i] + alpha[j], torch.exp), shared,
            time_grid_years, vols_tenor[i], vols[i], vols_tenor[j], vols[j], origin=origin)
            for j in range(2)] for i in range(2)]
        self.J, self.alpha, self.rho = J, alpha, [[1.0, corr], [corr, 1.0]]
        if not simulate:
            self.increments([self.rho[i][j] * J[i][j] for i, j in itertools.product(range(2), range(2))])
        return alpha, corr, vols, vols_tenor, H, I

    def increments(self, CtT):
        """The covariance's increments, the four `rho J` in `CtT` differenced along the grid, and
        `params_ok`: every one of them positive definite."""
        t_CtT = torch.stack(CtT).T
        delta_CtT = t_CtT[1:] - t_CtT[:-1]
        self.params_ok = bool((delta_CtT[:, 0] * delta_CtT[:, 3] > delta_CtT[:, 1] * delta_CtT[:, 2]).all())
        return delta_CtT

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        if self.param is None:
            # the calibrated parameters come off the implied factor; these two do not
            raise ValueError(
                'Price Models.{0} is not declared, and Lambda_1 and Lambda_2 - the market price of '
                'risk this process carries per factor - are read off it. Write the block with both '
                'at 0.0 to simulate {1} without one'.format(
                    utils.check_tuple_name(utils.Factor(type(self).__name__, self.factor_key.name)),
                    utils.check_tuple_name(self.factor_key)))
        time_grid_years, t = self.read_cache(ref_date, time_grid, tensor, process_ofs)
        fwd_curve = self.forward_cache(tensor, shared)
        alpha, corr, vols, vols_tenor, H, I = self.covariance(
            ref_date, time_grid, tensor, shared, process_ofs, implied_tensor, simulate=True)
        J, rho = self.J, self.rho
        lam = [self.param['Lambda_1'], self.param['Lambda_2']]

        # Check if the curve is not the same as the base currency
        if self.implied.param['Quanto_FX_Volatility'] and self.implied.param['Quanto_FX_Volatility'].array.any():
            quantofx = self.implied.param['Quanto_FX_Volatility'].array
            if 'Quanto_FX_Correlation_1' in implied_tensor and 'Quanto_FX_Correlation_2' in implied_tensor:
                quantofxcorr = [implied_tensor['Quanto_FX_Correlation_1'][0].type(torch.float64),
                                implied_tensor['Quanto_FX_Correlation_2'][0].type(torch.float64)]
                t_quanto_vol = implied_tensor['Quanto_FX_Volatility'].type(torch.float64)
            else:
                quantofxcorr = self.implied.get_quanto_correlation(corr, vols)
                t_quanto_vol = self.quantofx

            K = [integrate_piecewise_linear(
                hw_calc_IJK(alpha[i], torch.exp), shared, time_grid_years,
                vols_tenor[i], vols[i], quantofx[:, 0], t_quanto_vol, origin=self.cache['origin'])
                for i in range(2)]
        else:
            quantofxcorr = [0.0, 0.0]
            K = [corr.new_zeros(time_grid_years.size) for i in range(2)]

        AtT = 0.0
        BtT = [hw_calc_B(alpha[i], self.factor_tenor_full) for i in range(2)]
        CtT = []

        for i, j in itertools.product(range(2), range(2)):
            first_part = torch.exp(-(alpha[i] + alpha[j]) * t) * J[i][j].reshape(-1, 1)
            second_part = torch.exp(-alpha[i] * t) * I[i][j].reshape(-1, 1) - first_part
            third_part = torch.exp(-alpha[j] * t) * I[j][i].reshape(-1, 1) - first_part

            CtT.append(rho[i][j] * J[i][j])

            # `second_part` and `third_part` vanish LINEARLY as the reversion speed they are
            # divided by does, so these are removable singularities of the PRODUCT: at alpha
            # == 0 the numerator is exactly 0.0 and 0 * inf is NaN. See `hw_alpha_floor`.
            AtT += rho[i][j] * torch.matmul(
                torch.cat([first_part, second_part, third_part], dim=1),
                torch.stack([BtT[j] * BtT[i], BtT[i] / alpha[j], BtT[j] / alpha[i]]))

        delta_CtT = self.increments(CtT)
        if self.params_ok:
            C = nnf.pad(torch.linalg.cholesky(delta_CtT.reshape(-1, 2, 2)), (0, 0, 0, 0, 1, 0))
        else:
            # a step that is not positive definite takes its factor by the closed form with the second
            # factor's residual variance floored at zero: singular, which `cholesky` refuses
            definite = (delta_CtT[:, 0] > 0.0) & (delta_CtT[:, 3] > 0.0) & (
                delta_CtT[:, 1] * delta_CtT[:, 2] < delta_CtT[:, 0] * delta_CtT[:, 3])
            logging.warning('%s: %d of %d steps not positive definite are floored to positive semi-definite',
                            utils.check_tuple_name(self.factor_key), int((~definite).sum()), definite.numel())
            cov = delta_CtT.reshape(-1, 2, 2)
            c = cov[~definite]
            # a zero variance's root and the quotient over it carry a zero derivative, not inf * 0
            l11 = utils.sqrt_or_zero(c[:, 0, 0])
            l21 = torch.where(l11 > 0.0, c[:, 1, 0] / torch.where(l11 > 0.0, l11, 1.0), 0.0)
            l22 = utils.sqrt_or_zero(c[:, 1, 1] - l21 * l21)
            C = torch.empty_like(cov)
            C[definite] = torch.linalg.cholesky(cov[definite])
            C[~definite] = torch.stack([l11, torch.zeros_like(l11), l21, l22], 1).view(-1, 2, 2)
            C = nnf.pad(C, (0, 0, 0, 0, 1, 0))

        self.BtT = [Bi.type(shared.one.dtype).reshape(-1, 1) for Bi in BtT]
        self.YtT = [torch.exp(-alpha[i] * t).type(shared.one.dtype) for i in range(2)]
        self.KtT = [(quantofxcorr[i] * K[i].reshape(-1, 1)).type(shared.one.dtype) for i in range(2)]
        self.HtT = [(lam[i] * H[i].reshape(-1, 1)).type(shared.one.dtype) for i in range(2)]

        self.F1 = C[:, 0, 0].reshape(-1, 1).type(shared.one.dtype)
        self.F2 = C[:, 1].t().unsqueeze(axis=2).type(shared.one.dtype)

        if len(time_grid.scenario_grid) != time_grid_years.size:
            self.grid_index = time_grid.scen_time_grid.searchsorted(time_grid.scenario_grid[:, utils.TIME_GRID_MTM])

        # canonical (mode-agnostic): (T, n_tenors) calibrated / (T, n_tenors, B) per-path. AtT
        # is (T, n_tenors); align it to the curve rank so the sum broadcasts
        AtT = AtT.type(shared.one.dtype)
        self.drift = fwd_curve + 0.5 * self.align_rank(AtT, fwd_curve.ndim)

    def schrager_pelsser_swaption(self, expiry, pay_times, accruals):
        """One swaption, the one-row case of `schrager_pelsser_swaptions`."""
        return hw2f_rows(self.schrager_pelsser_swaptions(
            [utils.swaption_schedule_class(expiry, pay_times, accruals)]))[0]

    def schrager_pelsser_swaptions(self, schedules):
        """The Schrager-Pelsser ATM payer swaptions on `schedules`, analytic, off the arrays
        `covariance` built, a row a schedule in one call - what theta does not reach built once
        per list of schedules (`swaption_legs`).

        THE APPROXIMATION. The forward swap rate is an exact function of the two state variables
        $x_k(t)=e^{-\\alpha_k t}Y_k(t)$ and a driftless martingale under the annuity measure; what
        Schrager-Pelsser freezes is its diffusion, the loadings $\\partial S/\\partial x_k$ at
        their $t=0$ values

        $$q_k = -\\Big(\\frac{P(0,T_0)B_k(T_0)-P(0,T_n)B_k(T_n)}{A(0)}
                       - S(0)\\sum_j w_j B_k(T_j)\\Big)$$

        with $A(0)=\\sum_i\\tau_iP(0,T_i)$ the annuity and $w_i=\\tau_iP(0,T_i)/A(0)$ its weights.
        $S(T_0)-S(0)$ is then gaussian with
        $\\mathrm{Var}=\\sum_{k,l}\\rho_{kl}q_kq_lJ_{kl}(T_0)$ and the ATM premium the Bachelier
        one, $A(0)\\sqrt{\\mathrm{Var}/2\\pi}$. `normal_vol` is $\\sqrt{\\mathrm{Var}/T_0}$. The
        freezing costs the annuity's WEIGHTS and not the annuity, so the bias is second order.

        $J$ enters BARE, with no $e^{-(\\alpha_k+\\alpha_l)T_0}$: $q$ is already a loading on the
        scaled martingale $Y_k=e^{\\alpha_kt}x_k$ whose covariance $J$ is, so a prefactor here
        would scale the state twice (which is why `CtT` carries none either).

        THE CLOCK IS THE CURVE'S OWN DAY COUNT: `expiry`, `pay_times` and `accruals` are year
        fractions under `factor.get_day_count_accrual`, the clock `time_grid_years` and hence $J$
        are built on. `utils.DayCount.DAYS_IN_YEAR` is 365.25, so pairing the two is 7e-4 years out at a
        1Y expiry; converting is the caller's job.

        $J$ is read AT THE EXPIRY, linearly between grid nodes and bit-exact at one. A `TimeGrid`
        built from the benchmark expiries lands on a node; off one the chord costs whatever the
        LOCAL step does, from 0.0013 basis points of normal vol across ten days to 2.1 across a
        two-year step - the size of the thing this price exists to measure - so it WARNS.

        This is the default objective behind `HullWhite2FactorModelParameters`' `Objective`. It is
        QUANTO-FREE, everything being read off $J$, the covariance under the rate currency's own
        risk-neutral measure - so this is the DOMESTIC swaption whatever the job's base currency,
        and the calibration seam suppresses the quanto drift in the Monte Carlo objective so both
        price under the same measure.

        The t=0 curve is read in NUMPY, so this price carries no derivative in the curve: the
        curve is the bootstrap's quote, not the swaption's.
        """
        if self.J is None:
            raise Exception(
                'HullWhite2FactorImpliedInterestRateModel: schrager_pelsser_swaption reads J, the '
                'reversion speeds and the correlation off covariance, and none has run - call '
                'covariance against this swaption\'s TimeGrid first')
        if self.cache.get('swaptions', (None,))[0] is not schedules:
            self.cache['swaptions'] = (schedules, self.swaption_legs(schedules))
        legs = self.cache['swaptions'][1]
        # B takes the series where the speed times the time is small, so the loadings hold through
        # alpha -> 0 - read once a distinct time and placed in the block
        B = [hw_calc_B(a, legs.times)[legs.place] for a in self.alpha]
        q = [legs.swap_rate * (legs.weight * Bk[:, 1:]).sum(-1)
             - (legs.P[:, 0] * Bk[:, 0] - legs.P[:, -1] * Bk[:, -1]) / legs.annuity for Bk in B]
        # the one read of J, all four at each expiry - see the docstring for the blend and its cost
        J = torch.stack(sum(self.J, []), 1)
        J_T0 = torch.lerp(J[legs.index], J[legs.index_next], legs.blend)
        # no e^{-(alpha_k+alpha_l)T_0} in front of J - `q` loads the SCALED martingale Y
        variance = 0.0
        for kl, (k, l) in enumerate(itertools.product(range(2), range(2))):
            variance = variance + self.rho[k][l] * q[k] * q[l] * J_T0[:, kl]
        return HW2FSwaption(
            premium=legs.annuity * torch.sqrt(variance / (2.0 * np.pi)),
            normal_vol=torch.sqrt(variance / legs.expiry),
            annuity=legs.annuity, swap_rate=legs.swap_rate, variance=variance, loadings=q)

    def swaption_legs(self, schedules):
        """The `SwaptionLegs` of `schedules`: each row's P(0,T) off the t=0 curve in numpy - see
        `schrager_pelsser_swaptions` for why it is severed there - its annuity, swap rate and
        weights, and its expiry checked against the grid J was integrated on."""
        grid = self.cache['time_grid_years']
        width = 1 + max(len(s.pay_times) for s in schedules)
        rows = []
        for expiry, pay_times, accruals in schedules:
            if not 0.0 < expiry <= grid[-1]:
                raise Exception(
                    'HullWhite2FactorImpliedInterestRateModel: a swaption expiry of {:g} years is '
                    'outside the (0, {:g}] that J was integrated over - add the expiry to the '
                    'TimeGrid this process was precalculated against'.format(expiry, grid[-1]))
            node = int(grid.searchsorted(expiry))
            if grid[node] != expiry:
                # the chord's cost is the LOCAL step's, so the step is named rather than the fact
                warnings.warn(
                    'HullWhite2FactorImpliedInterestRateModel: a swaption expiry of {:g} years is '
                    'not a node of the grid J was integrated on - it is read as the chord across the '
                    '[{:g}, {:g}] step, {:g} years wide, which costs 0.0013 basis points of normal '
                    'vol across ten days and up to 2.1 across two years - add the expiry to the '
                    'TimeGrid this process was precalculated against'.format(
                        expiry, grid[node - 1], grid[node], grid[node] - grid[node - 1]))
            times = np.pad(np.concatenate(([expiry], np.asarray(pay_times, dtype=np.float64))),
                           (0, width - 1 - len(pay_times)), mode='edge')
            P = self.J[0][0].new_tensor(np.exp(-self.factor.current_value(times) * times))
            tau = P.new_tensor(np.asarray(accruals, dtype=np.float64))
            annuity = (tau * P[1:1 + tau.numel()]).sum()
            rows.append((torch.from_numpy(times), P, annuity, (P[0] - P[-1]) / annuity,
                         nnf.pad(tau * P[1:1 + tau.numel()] / annuity, (0, width - 1 - tau.numel()))))
        expiry = np.array([s.expiry for s in schedules])
        index, index_next, blend = utils.TimeGrid._index_alpha(grid, expiry)
        times, P, annuity, swap_rate, weight = (torch.stack(field) for field in zip(*rows))
        times, place = np.unique(times.numpy(), return_inverse=True)
        return SwaptionLegs(
            P.new_tensor(times), P, annuity, swap_rate, weight, P.new_tensor(expiry), index, index_next,
            P.new_tensor(blend).reshape(-1, 1), place.reshape(P.shape))

    def calc_factors(self, factor1, factor1and2):
        if factor1.ndim == 2:
            F1, F2, KtT, HtT, YtT = self.F1, self.F2, self.KtT, self.HtT, self.YtT
        else:
            # Inner MC (T,B,B2): per-step (T,1) constants -> (T,1,1) and F2 (2,T,1) ->
            # (2,T,1,1) so they broadcast against the (2,)(T,B,B2) random tensors.
            F1 = self.F1.unsqueeze(-1)
            F2 = self.F2.unsqueeze(-1)
            KtT = [k.unsqueeze(-1) for k in self.KtT]
            HtT = [h.unsqueeze(-1) for h in self.HtT]
            YtT = [y.unsqueeze(-1) for y in self.YtT]
        f1 = torch.unsqueeze(
            (torch.cumsum(factor1 * F1, dim=0) - KtT[0] + HtT[0]) * YtT[0], dim=1)
        f2 = torch.unsqueeze(
            (torch.cumsum(torch.sum(factor1and2 * F2, dim=0), dim=0) - KtT[1] + HtT[1]) * YtT[1],
            dim=1)
        return f1, f2

    @property
    def correlation_name(self):
        return 'HWImpliedInterestRate', [('F1',), ('F2',)]

    def generate(self, shared_mem):
        """Simulate the implied 2-factor Hull-White curve.

        Dual-mode on the random-number rank: outer (T,B) or inner MC (T,B,B2), where the
        per-tenor coefficients broadcast against the (T,1,B,B2) factor tensors and drift is
        rank-aligned inside `sim_curve`. Stochastic-deflation (grid_index) mode returns a dict of
        curves, which nested simulation cannot store, so it raises there.
        """

        def sim_curve(drift, Bt0, Bt1, f1, f2, factor_tenor):
            stoch_component = Bt0 * f1 + Bt1 * f2
            return (self.align_rank(drift, stoch_component.ndim) + stoch_component) / factor_tenor

        rng1 = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        factor1, factor2 = self.calc_factors(
            rng1, shared_mem.t_random_numbers[self.z_offset:self.z_offset + 2, :self.scenario_horizon])

        if rng1.ndim == 3:
            if self.grid_index is not None:
                raise NotImplementedError(
                    "HullWhite2FactorImpliedInterestRateModel stochastic-deflation (grid_index) "
                    "mode returns a dict of curves and is not supported under nested (inner-MC) "
                    "simulation. Run with Execution_Mode 'simulate_only' or disable deflation.")
            return sim_curve(self.drift, self.BtT[0].unsqueeze(-1), self.BtT[1].unsqueeze(-1),
                             factor1, factor2, self.factor_tenor.unsqueeze(-1))

        if self.grid_index is not None:
            # a grid index means a reduced curve (just the first 6 months) over a finer time
            # grid, for stochastic deflation - at least 4 tenor points to interpolate correctly
            reduced_tenor_index = max(4, self.factor.tenors.searchsorted(0.5) + 1)

            full_grid_curve = sim_curve(
                self.drift[self.grid_index], self.BtT[0], self.BtT[1],
                factor1[self.grid_index], factor2[self.grid_index], self.factor_tenor)

            partial_grid_curve = sim_curve(
                self.drift[:, :reduced_tenor_index], self.BtT[0][:reduced_tenor_index],
                self.BtT[1][:reduced_tenor_index], factor1, factor2, self.factor_tenor[:reduced_tenor_index])

            return {shared_mem.scenario_keys['full']: full_grid_curve,
                    shared_mem.scenario_keys['reduced']: partial_grid_curve}
        else:
            return sim_curve(self.drift, self.BtT[0], self.BtT[1], factor1, factor2, self.factor_tenor)


class HullWhite1FactorInterestRateModel(StochasticProcess):
    """Hull White 1 factor model"""

    documentation = ('Interest Rates', [
        'The one-factor Hull-White model [@hull1990; @vasicek1977] for an interest, inflation or dividend',
        'rate curve. The instantaneous short rate is',
        '',
        '$$ dr(t) = \\big(\\theta(t)-\\alpha r(t)-v(t)\\sigma(t)\\rho\\big)dt + \\sigma(t)\\,dW^*(t)$$',
        '',
        'Where:',
        '',
        '- $\\sigma(t)$ is the **Sigma** curve, piecewise LINEAR in time between its knots and flat beyond',
        '  the last',
        '- $\\alpha$ is **Alpha**, a constant reversion speed, held at $\\pm10^{-8}$ (sign kept) where smaller,',
        '  because the assembly of $A$ divides by it',
        '- $\\theta(t)$ is the deterministic curve that fits the initial discount factors given $\\sigma$ and',
        '  $\\alpha$',
        '- $v(t)$ is the **Quanto_FX_Volatility** curve (piecewise linear, zero when absent) and $\\rho$ the',
        "  **Quanto_FX_Correlation**: the change from the rate currency's risk-neutral measure to the base",
        "  currency's",
        '- $W^*$ is the risk-neutral Brownian motion, related to the real-world one by',
        '  $dW^*(t)=dW(t)+\\lambda\\,dt$ with $\\lambda$ the constant market price of risk **Lambda**',
        '',
        'Final form of the model is:',
        '',
        '$$ D(t,T) = \\frac{D(0,T)}{D(0,t)}\\exp\\Big(-\\frac{1}{2}A(t,T)-B(T-t)e^{-\\alpha t}\\big(Y(t)-\\rho K(t)+\\lambda H(t)\\big)\\Big)$$',
        '',
        'Where:',
        '',
        '- $B(t)=\\frac{1-e^{-\\alpha t}}{\\alpha}$, $Y(t)=\\int_0^te^{\\alpha s}\\sigma(s)\\,dW(s)$',
        '- $A(t,T)=\\frac{B(T-t)e^{-\\alpha t}}{\\alpha}\\big(2I(t)-(e^{-\\alpha t}+e^{-\\alpha T})J(t)\\big)$',
        '- $H(t)=\\int_0^te^{\\alpha s}\\sigma(s)\\,ds$',
        '- $I(t)=\\int_0^te^{\\alpha s}\\sigma(s)^2\\,ds$',
        '- $J(t)=\\int_0^te^{2\\alpha s}\\sigma(s)^2\\,ds$',
        '- $K(t)=\\int_0^te^{\\alpha s}v(s)\\sigma(s)\\,ds$',
        '',
        '$H$, $I$, $J$ and $K$ are integrated exactly on the piecewise-linear curves. The increment',
        '$Y(t_{k+1})-Y(t_k)$ (where $0=t_0,t_1,t_2,\\dots$ is the simulation grid) is normal with zero mean and',
        'variance $J(t_{k+1})-J(t_k)$.',
        '',
        '[HWInterestRateCalibration](../calibration/interest_rates.md#hwinterestratecalibration) estimates',
        '$\\alpha$ and a flat $\\sigma$ from history, with $\\lambda=0$.',
        ])

    factor_types = ('InterestRate', 'InflationRate', 'DividendRate')
    fields = [
        F('Alpha', 'Float', default=0.0,
          description='The constant mean-reversion speed of the short rate, per year'),
        F('Lambda', 'Float', default=0.0,
          description='The constant market price of risk, which moves the simulated drift off the '
                      'risk-neutral one; 0 for none'),
        F('Sigma', 'Curve', default=None,
          description="The short rate's absolute volatility over time, linear between its knots "
                      'and flat beyond the last'),
        F('Quanto_FX_Correlation', 'Float', default=0.0,
          description='Correlation between the factor and the payoff-currency FX rate'),
        F('Quanto_FX_Volatility', 'Curve', default=None,
          description='Vol of the payoff-currency FX rate, read only when quanto')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(HullWhite1FactorInterestRateModel, self).__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        # the price factor's own tenors, a 0 knot read across `TENOR_FLOOR`
        factor_tenor = self.factor.get_tenor()
        factor_tenor = np.where(factor_tenor == 0, TENOR_FLOOR, factor_tenor)
        # the AtT assembly below divides by this and its bracket vanishes with it - the same
        # removable singularity `hw_alpha_floor` holds off zero, and `Alpha` declares
        # default=0, so a price factor that omits it reaches that division at exactly zero
        alpha = hw_alpha_floor(self.param['Alpha'])

        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size

        time_grid_years = np.array([self.factor.get_day_count_accrual(
            ref_date, t) for t in time_grid.scen_time_grid])
        self.fwd_curve = self.forward_curve(tensor, time_grid_years, shared, floor=TENOR_FLOOR)

        # (N,2) knot pairs, the same layout Sigma is read in below and the zeros fallback carries
        quantofx = self.param['Quanto_FX_Volatility'].array if self.param['Quanto_FX_Volatility'] else np.zeros(
            (1, 2))
        quantofxcorr = self.param.get('Quanto_FX_Correlation', 0.0)

        vols = self.param['Sigma'].array
        # both curves are of time from the base date, a fork's grid starting `origin` days on
        origin = accrued_origin(self.factor, ref_date, time_grid)

        H = integrate_piecewise_linear(
            hw_calc_H(alpha, np.exp), shared, time_grid_years, vols[:, 0], vols[:, 1],
            origin=origin)
        I = integrate_piecewise_linear(
            hw_calc_IJK(alpha, np.exp), shared, time_grid_years,
            vols[:, 0], vols[:, 1], vols[:, 0], vols[:, 1], origin=origin)
        J = integrate_piecewise_linear(
            hw_calc_IJK(2.0 * alpha, np.exp), shared, time_grid_years,
            vols[:, 0], vols[:, 1], vols[:, 0], vols[:, 1], origin=origin)
        K = integrate_piecewise_linear(
            hw_calc_IJK(alpha, np.exp), shared, time_grid_years,
            vols[:, 0], vols[:, 1], quantofx[:, 0], quantofx[:, 1], origin=origin)

        BtT = hw_calc_B(alpha, factor_tenor)
        AtT = np.array([(BtT / alpha) * np.exp(-alpha * t) * (
                2.0 * It - (np.exp(-alpha * t) + np.exp(-alpha * (t + factor_tenor))) * Jt) for (It, Jt, t) in
                        zip(I, J, time_grid_years)])

        # the increments fed to the cumsum must be of the RAW levels K, H: hw_calc_H and
        # hw_calc_IJK already carry e^{+alpha*s} in their integrands, and the single
        # e^{-alpha*t} decay is applied once at assembly in generate, as HW2F spells it
        self.delta_KtT = shared.one.new_tensor(
            np.hstack((0.0, quantofxcorr * np.diff(K)))).reshape(-1, 1)

        self.delta_HtT = shared.one.new_tensor(np.hstack(
            (0.0, self.param['Lambda'] * np.diff(H)))).reshape(-1, 1)

        delta_var = np.diff(J)
        self.exp_minus_alpha_t = shared.one.new(np.exp(-alpha * time_grid_years)).reshape(-1, 1)

        if delta_var.size:
            # needed for numerical stability
            delta_var[delta_var < 0.0] = delta_var[delta_var >= 0.0].min()
        self.delta_vol = shared.one.new_tensor(np.sqrt(np.hstack((0.0, delta_var))).reshape(-1, 1))

        self.AtT = shared.one.new_tensor(AtT)
        self.BtT = shared.one.new_tensor(BtT.reshape(-1, 1))
        # Canonical (mode-agnostic): (T, n_tenors) calibrated / (T, n_tenors, B) per-path.
        # AtT is (T, n_tenors); align it to the curve rank so the sum broadcasts.
        self.fwd_component = self.fwd_curve + 0.5 * self.align_rank(self.AtT, self.fwd_curve.ndim)
        self.factor_tenor = shared.one.new_tensor(factor_tenor.reshape(-1, 1))

    @property
    def correlation_name(self):
        return 'HWInterestRate', [('F1',)]

    def generate(self, shared_mem):
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        if Z.ndim == 2:
            f1 = (Z * self.delta_vol - self.delta_KtT + self.delta_HtT).cumsum(axis=0) * self.exp_minus_alpha_t
            stoch_component = self.BtT * torch.unsqueeze(f1, dim=1)
            fwd_component = self.align_rank(self.fwd_component, stoch_component.ndim)
            return (fwd_component + stoch_component) / self.factor_tenor
        # Inner MC (T,B,B2): per-step (T,1) arrays -> (T,1,1); per-tenor coefficients
        # BtT/factor_tenor (n_tenors,1) -> (n_tenors,1,1); fwd_component rank-aligned so a
        # per-outer-path curve (T,n_tenors,B) broadcasts across the B2 fan-out.
        f1 = (Z * self.delta_vol.unsqueeze(-1) - self.delta_KtT.unsqueeze(-1)
              + self.delta_HtT.unsqueeze(-1)).cumsum(axis=0) * self.exp_minus_alpha_t.unsqueeze(-1)
        stoch_component = self.BtT.unsqueeze(-1) * torch.unsqueeze(f1, dim=1)
        fwd_component = self.align_rank(self.fwd_component, stoch_component.ndim)
        return (fwd_component + stoch_component) / self.factor_tenor.unsqueeze(-1)


class HWInterestRateCalibration(object):
    """Mean reversion and reversion volatility averaged across the curve's tenors. Takes no
    tuning - the name is also why a calibration has to declare the process it calibrates."""
    documentation_calibration = ('Interest Rates', [
        'Estimates the reversion speed and volatility of `HullWhite1FactorInterestRateModel`',
        "[@hull1990; @vasicek1977] from the history of the curve's zero rates. Takes no tuning.",
        '',
        '**Data.** Every `<factor>,<tenor>` column as a level (`Diff`): $\\Delta R_\\tau$, the daily change of',
        'the zero rate at tenor $\\tau$. Every column needs a numeric tenor sub-key; any other column makes',
        'the class refuse.',
        '',
        '**Estimator.** [The shared OU regression](general.md#the-shared-ou-regression) on each tenor, then',
        'the plain averages over the $n$ tenors:',
        '',
        '$$\\hat\\alpha=\\frac1n\\sum_\\tau\\hat\\alpha_\\tau,\\qquad \\hat\\sigma=\\frac1n\\sum_\\tau\\hat\\sigma_\\tau,\\qquad',
        '\\hat\\alpha_\\tau\\in[0.001,\\,4]$$',
        '',
        '**Writes.**',
        '',
        '| Field | Value |',
        '|---|---|',
        '| `Alpha` | $\\hat\\alpha$ |',
        '| `Sigma` | the flat curve $[(0,\\hat\\sigma)]$ |',
        '| `Lambda` | 0 |',
        '| `Quanto_FX_Correlation`, `Quanto_FX_Volatility` | 0 |',
        '',
        '`correlation` is one row giving every tenor the loading $1/\\sqrt{\\sum_{ij}\\rho_{ij}}$, with $\\rho$ the',
        "tenors' correlation, so $a\\rho a^\\top=1$: the model's single factor is read as the normalised",
        'equal-weight sum of the tenor moves. `delta` is $\\Delta R_\\tau$ per tenor.',
        '',
        '**Limitations.**',
        '',
        '- Under the model the $\\tau$ zero rate reverts at $\\alpha$ with volatility $\\sigma B(\\tau)/\\tau$,',
        '  $B(\\tau)=(1-e^{-\\alpha\\tau})/\\alpha$. The tenor average of $\\hat\\sigma_\\tau$ therefore estimates',
        '  $\\sigma$ times the average of $B(\\tau)/\\tau$, which is below one: 0.95 at $\\tau=1$ and 0.63 at',
        '  $\\tau=10$ for $\\alpha=0.1$. Against the short-rate $\\sigma$ the written `Sigma` is biased low by',
        '  that factor.',
        "- `Lambda` is 0: no risk premium is estimated, so the simulated drift is the model's forward-curve",
        '  drift.',
        "- A one-factor model moves every tenor together; the tenors' own correlation enters only through",
        "  the equal-weight average move's correlation with other factors.",
        ])
    model_type = 'HullWhite1FactorInterestRateModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        tenor = np.array([(x.split(',')[1]) for x in data_frame.columns], dtype=np.float64)
        stats, correlation, delta = calc_statistics(data_frame, method='Diff',
                                                          num_business_days=num_business_days, max_alpha=4.0)
        alpha = stats['Mean Reversion Speed'].mean()
        sigma = stats['Reversion Volatility'].mean()
        correlation_coef = np.array([np.array([1.0 / np.sqrt(correlation.values.sum())] * tenor.size)])

        return utils.CalibrationInfo(
            {'Lambda': 0.0, 'Alpha': alpha, 'Sigma': utils.Curve([], [(0.0, sigma)]), 'Quanto_FX_Correlation': 0.0,
             'Quanto_FX_Volatility': 0.0}, correlation_coef, delta)


class HWHazardRateModel(StochasticProcess):
    """Hull White 1 factor hazard Rate model"""

    documentation = ('Survival Rates', [
        'The Hull-White instantaneous hazard rate process [@hull1990] is modelled as:',
        '',
        '$$ dh(t) = \\big(\\theta(t)-\\alpha h(t)\\big)dt + \\sigma\\,dW^*(t)$$',
        '',
        'with the symbols of the one-factor Hull-White interest rate model, except that $\\sigma$ (**Sigma**),',
        '$\\alpha$ (**Alpha**) and $\\lambda$ (**Lambda**) are constants.',
        '',
        'The final form of the model is',
        '',
        '$$ S(t,T) = \\frac{S(0,T)}{S(0,t)}\\exp\\Big(-\\frac{1}{2}A(t,T)-\\sigma B(T-t)\\big(Y(t)+B(t)\\lambda\\big)\\Big)$$',
        '',
        'Where:',
        '',
        '- $B(t)=\\frac{1-e^{-\\alpha t}}{\\alpha}$, $Y(t)\\sim N\\big(0,\\frac{1-e^{-2\\alpha t}}{2\\alpha}\\big)$',
        '- $A(t,T)=\\sigma^2B(T-t)\\Big(B(T-t)\\frac{B(2t)}{2}+B(t)^2\\Big)$',
        '',
        'The simulated quantity is the `SurvivalProb` curve, $-\\log S(t,T)$. Two limitations:',
        '',
        '- $Y$ is simulated with independent increments of variance',
        "  $\\frac{1-e^{-2\\alpha t_{k+1}}}{2\\alpha}-\\frac{1-e^{-2\\alpha t_k}}{2\\alpha}$: each date's law is the one",
        "  above, but the dependence between dates is a time-changed Brownian motion's rather than the",
        "  Ornstein-Uhlenbeck process's; the effect on path-dependent quantities is unmeasured.",
        '- The hazard is Gaussian and not floored, so negative hazards, and survival probabilities that rise',
        '  with the horizon, occur on some paths; how often is unmeasured.',
        '',
        '[HWHazardRateCalibration](../calibration/survival_rates.md#hwhazardratecalibration) estimates',
        '$\\alpha$ and $\\sigma$ from history, with $\\lambda=0$.',
        ])

    factor_types = ('SurvivalProb',)
    fields = [
        F('Alpha', 'Float', default=0.0,
          description='The constant mean-reversion speed of the hazard rate, per year'),
        F('Lambda', 'Float', default=0.0,
          description='The constant market price of risk, which moves the simulated drift off the '
                      'risk-neutral one; 0 for none'),
        F('Sigma', 'Float', default=0.0,
          description='The constant absolute volatility of the hazard rate')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(HWHazardRateModel, self).__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        alpha = self.param['Alpha']
        factor_tenor = self.factor.get_tenor()

        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size

        time_grid_years = np.array([self.factor.get_day_count_accrual(
            ref_date, t) for t in time_grid.scen_time_grid])

        self.fwd_curve = self.forward_curve(tensor, time_grid_years, shared, mul_time=False)
        Bt = hw_calc_B(alpha, time_grid_years).reshape(-1, 1)
        B2t = 2.0 * hw_calc_B(2.0 * alpha, time_grid_years).reshape(-1, 1)
        sigma2 = self.param['Sigma'] ** 2
        BtT = hw_calc_B(alpha, factor_tenor).reshape(1, -1)
        AtT = sigma2 * BtT * (0.5 * BtT * B2t + Bt ** 2)

        # OU variance: (1 - exp(-2αt)) / (2α) == 0.5 · B2t (reuse, don't recompute the exp)
        var = 0.5 * B2t
        delta_var = np.diff(np.insert(var, 0, 0, axis=0), axis=0)
        self.delta_vol = shared.one.new_tensor(np.sqrt(delta_var).reshape(-1, 1))

        self.AtT = shared.one.new_tensor(AtT)
        self.BtT = shared.one.new_tensor(BtT)
        # Canonical (mode-agnostic): (T, n_tenors) calibrated / (T, n_tenors, B) per-path.
        # AtT is (T, n_tenors); align it to the curve rank so the sum broadcasts.
        self.fwd_component = self.fwd_curve + 0.5 * self.align_rank(self.AtT, self.fwd_curve.ndim)
        self.Bt = shared.one.new_tensor(Bt) if self.param['Lambda'] else 0.0

    @property
    def correlation_name(self):
        return 'HullWhiteProcess', [()]

    def generate(self, shared_mem):
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        if Z.ndim == 2:
            f1 = (Z * self.delta_vol).cumsum(dim=0)
            # add market price of risk (if non-zero):
            f1 = f1 + self.param['Lambda'] * self.Bt
            stoch_component = self.param['Sigma'] * torch.unsqueeze(self.BtT, dim=2) * torch.unsqueeze(f1, dim=1)
            return self.align_rank(self.fwd_component, stoch_component.ndim) + stoch_component
        # Inner MC (T,B,B2): per-step delta_vol/Bt (T,1) -> (T,1,1); per-tenor BtT
        # (1,n_tenors) -> (1,n_tenors,1,1); fwd_component rank-aligned across the B2 fan-out.
        f1 = (Z * self.delta_vol.unsqueeze(-1)).cumsum(dim=0)
        bt = self.Bt.unsqueeze(-1) if torch.is_tensor(self.Bt) else self.Bt
        f1 = f1 + self.param['Lambda'] * bt
        stoch_component = self.param['Sigma'] * torch.unsqueeze(self.BtT, dim=2).unsqueeze(-1) \
            * torch.unsqueeze(f1, dim=1)
        return self.align_rank(self.fwd_component, stoch_component.ndim) + stoch_component


class HWHazardRateCalibration(object):
    """Mean reversion and reversion volatility of a hazard rate curve. Takes no tuning."""
    documentation_calibration = ('Survival Rates', [
        'Estimates the reversion speed and volatility of `HWHazardRateModel` [@hull1990]. Takes no tuning.',
        '',
        '**Data.** Every `SurvivalProb.<Name>,<tenor>` column as a level (`Diff`): the daily change of',
        '$\\Lambda(\\tau)=-\\log S(0,\\tau)$ at each tenor. Every column needs a numeric tenor sub-key.',
        '',
        '**Estimator.** [The shared OU regression](general.md#the-shared-ou-regression) on each tenor:',
        '',
        '$$\\hat\\alpha=\\frac1n\\sum_\\tau\\hat\\alpha_\\tau,\\qquad \\hat\\sigma=\\frac{\\hat\\sigma_{\\tau_1}}{\\tau_1},\\qquad',
        '\\hat\\alpha_\\tau\\in[0.001,\\,4]$$',
        '',
        "$\\tau_1$ is the FIRST column in archive order (normally the shortest tenor); the other tenors'",
        '$\\hat\\sigma_\\tau$ are not used.',
        '',
        '**Writes.** `Alpha` $=\\hat\\alpha$, `Sigma` $=\\hat\\sigma$, `Lambda` 0. `correlation` is the',
        'equal-weight row of `HWInterestRateCalibration` and `delta` the change of $\\Lambda(\\tau)$ per tenor.',
        '',
        '**Limitations.** Under the model $\\Lambda(\\tau)$ moves with volatility $\\sigma B(\\tau)$,',
        '$B(\\tau)=(1-e^{-\\alpha\\tau})/\\alpha$, so $\\hat\\sigma_{\\tau_1}/\\tau_1$ estimates $\\sigma B(\\tau_1)/\\tau_1$:',
        'low by the factor $B(\\tau_1)/\\tau_1$, 0.885 at $\\alpha=0.5$, $\\tau_1=0.5$. `Lambda` is 0, so no',
        'risk premium is estimated.',
        ])
    model_type = 'HWHazardRateModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        tenor = np.array([(x.split(',')[1]) for x in data_frame.columns], dtype=np.float64)
        stats, correlation, delta = calc_statistics(data_frame, method='Diff',
                                                          num_business_days=num_business_days, max_alpha=4.0)
        alpha = stats['Mean Reversion Speed'].mean()
        sigma = stats['Reversion Volatility'].values[0] / tenor[0]
        correlation_coef = np.array([np.array([1.0 / np.sqrt(correlation.values.sum())] * tenor.size)])

        return utils.CalibrationInfo({'Alpha': alpha, 'Sigma': sigma, 'Lambda': 0}, correlation_coef, delta)


class CSForwardPriceModel(StochasticProcess):
    """Clewlow-Strickland Model"""

    documentation = ('Energy Pricing', [
        'The one-factor Clewlow-Strickland model [@clewlow1999] of a commodity forward curve, under the',
        'historical measure. For each settlement date $T$ the forward price follows',
        '',
        '$$ dF(t,T) = \\mu F(t,T)\\,dt + \\sigma e^{-\\alpha(T-t)}F(t,T)\\,dW(t)$$',
        '',
        'Where:',
        '',
        '- $\\mu$ is **Drift**, the real-world drift',
        '- $\\sigma$ is **Sigma**, the volatility',
        '- $\\alpha$ is **Alpha**, the mean reversion speed',
        '- $W(t)$ is one standard Brownian motion driving every contract',
        '',
        'Final form of the model, for $t\\le T$:',
        '',
        '$$ F(t,T) = F(0,T)\\exp\\Big(\\mu t-\\frac{1}{2}\\sigma^2e^{-2\\alpha(T-t)}v(t)+\\sigma e^{-\\alpha(T-t)}Y(t)\\Big)$$',
        '',
        'Where $Y$ is a standard Ornstein-Uhlenbeck process with variance',
        '',
        '$$v(t) = \\frac{1-e^{-2\\alpha t}}{2\\alpha}$$',
        '',
        'After its settlement date a contract is frozen at $F(T,T)$. The spot rate [@schwartz1997] is',
        '',
        '$$S(t)=F(t,t)=F(0,t)\\exp\\Big(\\mu t-\\frac{1}{2}\\sigma^2v(t)+\\sigma Y(t)\\Big)$$',
        '',
        '[CSForwardPriceCalibration](../calibration/energy_pricing.md#csforwardpricecalibration) estimates',
        'the three parameters from history.',
        ])

    factor_types = ('ForwardPrice',)
    fields = [
        F('Alpha', 'Float', default=0.0,
          description="The mean-reversion speed, per year, by which a contract's volatility decays "
                      'with its time to settlement'),
        F('Drift', 'Float', default=0.0,
          description='The constant annualised real-world drift of every forward price, as a '
                      'decimal'),
        F('Sigma', 'Float', default=0.0,
          description='The constant lognormal volatility of the spot end of the forward curve, '
                      'decaying with time to settlement')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(CSForwardPriceModel, self).__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Build the per-step vol/drift and the initial curve for the CS forward-price process.

        `tensor` is `(n_tenors,)` calibrated or `(n_tenors, B)` per-path. `initial_curve` is
        stored mode-agnostically - a leading time-broadcast axis plus n_tenors[, B] - and the
        mode-specific trailing axes appended in `generate`, which knows outer from inner via
        Z.ndim; precalc cannot, a per-path burn-in init and an inner-MC init both being
        `(n_tenors, B)`. vol/drift depend only on the time grid and params, shaped (T, n_tenors, 1).
        """
        if tensor.ndim == 1:
            self.initial_curve = tensor.reshape(1, -1)                      # (1, n_tenors)
        else:
            self.initial_curve = tensor.unsqueeze(0)                        # (1, n_tenors, B)
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        #  rebase the dates
        excel_offset = (ref_date - utils.excel_offset).days
        excel_date_time_grid = time_grid.scen_time_grid + excel_offset
        tenors = (self.factor.get_tenor().reshape(1, -1) -
                  excel_date_time_grid.reshape(-1, 1)).clip(0.0, np.inf) / utils.DayCount.DAYS_IN_YEAR
        tenor_rel = self.factor.get_tenor() - excel_offset
        delta = tenor_rel.reshape(1, -1).clip(
            time_grid.scen_time_grid[:-1].reshape(-1, 1),
            time_grid.scen_time_grid[1:].reshape(-1, 1)
        ) - time_grid.scen_time_grid[:-1].reshape(-1, 1)
        dt = np.insert(delta, 0, 0, axis=0) / utils.DayCount.DAYS_IN_YEAR

        if implied_tensor is None:
            # need to scale the vol (as the variance is modelled using an OU Process)
            var_adj = hw_calc_B(2.0 * self.param['Alpha'], dt.cumsum(axis=0))
            var = np.square(self.param['Sigma']) * np.exp(-2.0 * self.param['Alpha'] * tenors) * var_adj
            vol = np.sqrt(np.diff(np.insert(var, 0, 0, axis=0), axis=0))
            self.vol = tensor.new(np.expand_dims(vol, axis=2))
            self.drift = tensor.new(np.expand_dims(self.param['Drift'] * dt.cumsum(axis=0) - 0.5 * var, axis=2))
        else:
            # need to scale the vol (as the variance is modelled using an OU Process)
            var_adj = hw_calc_B(2.0 * implied_tensor['Alpha'], tensor.new(dt.cumsum(axis=0)))
            var = torch.square(implied_tensor['Sigma']) * torch.exp(
                -2.0 * implied_tensor['Alpha'] * tensor.new(tenors)) * var_adj
            vol = utils.sqrt_or_zero(torch.diff(nnf.pad(var, [0, 0, 1, 0]), dim=0))
            self.vol = torch.unsqueeze(vol, dim=2)
            self.drift = torch.unsqueeze(-0.5 * var, dim=2)

    @property
    def bridge_variance_rate(self):
        """Spot-end annualized log-variance rate, for continuously monitored spot/T+N barriers."""
        sigma = self.implied.param['Sigma'] if getattr(self, 'implied', None) is not None else self.param['Sigma']
        return float(sigma) ** 2

    @property
    def correlation_name(self):
        return 'ClewlowStricklandProcess', [()]

    def generate(self, shared_mem):
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        if Z.ndim == 2:
            z_portion = Z.unsqueeze(1) * self.vol                       # (T, n_tenors, B)
            path = torch.exp(self.drift + torch.cumsum(z_portion, dim=0))
        else:
            # Inner mode: Z is (T, B, B2). One path per outer × inner.
            vol4 = self.vol.unsqueeze(-1)                              # (T, n_tenors, 1, 1)
            drift4 = self.drift.unsqueeze(-1)                          # (T, n_tenors, 1, 1)
            z_portion = Z.unsqueeze(1) * vol4                          # (T, n_tenors, B, B2)
            path = torch.exp(drift4 + torch.cumsum(z_portion, dim=0))
        # align the canonical initial_curve to the path rank - broadcasts a calibrated curve
        # across the batch, an inner/burn-in curve element-wise
        return self.align_rank(self.initial_curve, path.ndim) * path


class CSImpliedForwardPriceModel(CSForwardPriceModel):
    """The Clewlow Strickland Stochastic Process with implied vol and mean reversion"""

    documentation = ('Energy Pricing', [
        'The risk-neutral (implied) variant of the Clewlow-Strickland forward price model [@clewlow1999].',
        'The drift is zero, so each forward price is a martingale under the pricing measure. For each',
        'settlement date $T$:',
        '',
        '$$ dF(t,T) = \\sigma e^{-\\alpha(T-t)}F(t,T)\\,dW(t)$$',
        '',
        'Where:',
        '',
        '- $\\sigma$ and $\\alpha$ are the **Sigma** and **Alpha** of the `CSForwardPriceModelParameters`',
        '  factor, which the bootstrap fits to the implied volatility surface',
        '- $W(t)$ is one standard Brownian motion driving every contract',
        '',
        'Final form of the model, for $t\\le T$:',
        '',
        '$$ F(t,T) = F(0,T)\\exp\\Big(-\\frac{1}{2}\\sigma^2e^{-2\\alpha(T-t)}v(t)+\\sigma e^{-\\alpha(T-t)}Y(t)\\Big)$$',
        '',
        'Where $Y$ is a standard Ornstein-Uhlenbeck process with variance',
        '',
        '$$v(t) = \\frac{1-e^{-2\\alpha t}}{2\\alpha}$$',
        '',
        'After its settlement date a contract is frozen at $F(T,T)$. The spot rate is',
        '',
        '$$S(t)=F(t,t)=F(0,t)\\exp\\Big(-\\frac{1}{2}\\sigma^2v(t)+\\sigma Y(t)\\Big)$$',
        ])

    factor_types = ('ForwardPrice',)
    # the parameters are the implied factor's, not this block's - it carries none of its own
    fields = []

    def __init__(self, factor, param, implied_factor=None):
        super(CSImpliedForwardPriceModel, self).__init__(factor, param)
        # every parameter is read off the implied tensor in precalculate; a param-dict copy
        # here would be a second source no path reads (and one that could silently go stale)
        self.implied = implied_factor


class CSForwardPriceCalibration(object):
    """Clewlow-Strickland sigma, alpha and drift from log statistics. Takes no tuning."""
    documentation_calibration = ('Energy Pricing', [
        'Estimates the reversion speed, volatility and drift of the historical Clewlow-Strickland model',
        '`CSForwardPriceModel` [@clewlow1999; @schwartz1997]. Takes no tuning.',
        '',
        '**Data.** Every `ForwardPrice.<Name>,<tenor>` column, in logs (levels below $10^{-4}$ are floored',
        'before the log). Every column needs a numeric tenor sub-key.',
        '',
        '**Estimator.** [The shared OU regression](general.md#the-shared-ou-regression) with',
        '$\\alpha_{max}=5$ on every column, of which only the FIRST column (archive order) sets the',
        'parameters:',
        '',
        '$$\\hat\\alpha=\\hat\\alpha_1\\in[0.001,\\,5],\\qquad \\hat\\sigma=\\hat\\sigma_1,\\qquad',
        '\\hat\\mu=252\\,\\overline{\\Delta\\log F_1}+\\tfrac12\\,\\mathrm{sd}(\\Delta\\log F_1)^2\\,252$$',
        '',
        '**Writes.** `Alpha` $=\\hat\\alpha$, `Sigma` $=\\hat\\sigma$, `Drift` $=\\hat\\mu$. `correlation` is the',
        'equal-weight row over all columns (as `HWInterestRateCalibration`) and `delta` the daily log change',
        'per column.',
        '',
        '**Limitations.**',
        '',
        '- Under the model a forward at a constant time to delivery $\\tau$ reverts at $\\alpha$ with',
        "  log-volatility $\\sigma e^{-\\alpha\\tau}$. $\\hat\\sigma$ is the model's $\\sigma$ only when the first",
        '  column is the spot ($\\tau_1=0$); otherwise it is low by $e^{-\\alpha\\tau_1}$.',
        '- The other columns enter the correlation only.',
        "- The drift's standard error ($\\hat\\sigma/\\sqrt{\\text{years}}$) is not written.",
        ])
    model_type = 'CSForwardPriceModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        tenor = np.array([(x.split(',')[1]) for x in data_frame.columns], dtype=np.float64)
        stats, correlation, delta = calc_statistics(
            data_frame, method='Log', num_business_days=num_business_days, max_alpha=5.0)
        alpha = stats['Mean Reversion Speed'].values[0]
        sigma = stats['Reversion Volatility'].values[0]
        mu = stats['Drift'].values[0] + 0.5 * (stats['Volatility'].values[0]) ** 2
        correlation_coef = np.array([np.array([1.0 / np.sqrt(correlation.values.sum())] * tenor.size)])

        return utils.CalibrationInfo({'Sigma': sigma, 'Alpha': alpha, 'Drift': mu}, correlation_coef, delta)


class PCAInterestRateModel(StochasticProcess):
    """The Principal Component Analysis model for interest rate curves Stochastic Process - defines the python
    interface and the low level cuda code"""

    documentation = ('Interest Rates', [
        "A principal-component model of the zero curve [@litterman1991], lognormal in each tenor's rate.",
        'Its parameters are:',
        '',
        '- a volatility curve $\\sigma_\\tau$ (**Yield_Volatility**) for each tenor $\\tau$ of the zero curve $r_\\tau$',
        '- a mean reversion speed $\\alpha$ (**Reversion_Speed**)',
        '- eigenvalues $\\lambda_1,\\dots,\\lambda_m$ and eigenvectors $Q_1(\\tau),\\dots,Q_m(\\tau)$ (**Eigenvectors**),',
        '  $m$ being the number of entries',
        '- optionally a historical yield curve $\\Theta_\\tau$ (**Historical_Yield**) for the long-run level of',
        '  $r_\\tau$',
        '',
        'Each component $k$ drives a standard Ornstein-Uhlenbeck process with the common speed $\\alpha$,',
        '',
        '$$ dY_k = -\\alpha Y_k\\,dt + dZ_k,\\qquad Y_k(t)\\sim N\\Big(0,\\frac{1-e^{-2\\alpha t}}{2\\alpha}\\Big)$$',
        '',
        'stepped exactly, and each tenor loads on the components through the normalised weights',
        '',
        '$$B_k(\\tau)=\\frac{Q_k(\\tau)\\sqrt{\\lambda_k}}{\\sqrt{\\sum_{l=1}^mQ_l(\\tau)^2\\lambda_l}}$$',
        '',
        'The final form is',
        '',
        '$$ r_\\tau(t) = R_\\tau(t)\\exp\\Big(-\\frac{1}{2}\\sigma_\\tau^2\\frac{1-e^{-2\\alpha t}}{2\\alpha}',
        '+\\sigma_\\tau\\sum_{k=1}^{m}B_k(\\tau)Y_k(t)\\Big)$$',
        '',
        'Where:',
        '',
        "- $r_\\tau(t)$ is the zero rate of tenor $\\tau$ at time $t$ ($t=0$ is today's rate)",
        '- $Y_k$ is the OU process of principal component $k$; the Ito term makes $E[r_\\tau(t)]=R_\\tau(t)$',
        '  when the components are uncorrelated, as the calibration writes them',
        '',
        'The mean rate $R_\\tau(t)$, with $R_\\tau(0)=r_\\tau(0)$, follows **Rate_Drift_Model**:',
        '',
        '**Drift_To_Forward**: the initial forward rate from $t$ to $t+\\tau$,',
        '',
        '$$\\frac{D(0,t+\\tau)}{D(0,t)}=e^{-R_\\tau(t)\\tau}$$',
        '',
        "**Drift_To_Blend**: a blend of today's rate and the long-run level, with $\\Theta_\\tau$ read off",
        '**Historical_Yield** linearly in tenor and flat beyond both ends,',
        '',
        '$$R_\\tau(t)=e^{-\\alpha t}r_\\tau(0)+(1-e^{-\\alpha t})\\Theta_\\tau$$',
        '',
        'The model is lognormal whatever **Distribution_Type** says, and **Princ_Comp_Source** is not read:',
        "both are carried for the calibration's record.",
        '',
        '[PCAInterestRateCalibration](../calibration/interest_rates.md#pcainterestratecalibration)',
        'estimates every parameter from history.',
        ])

    factor_types = ('InterestRate', 'InflationRate', 'DividendRate')
    fields = [
        F('Reversion_Speed', 'Float', default=0.0,
          description='The common mean-reversion speed of the principal components, per year'),
        F('Historical_Yield', 'Curve', default=None,
          description='The long-run zero curve the rates revert towards under `Drift_To_Blend`, '
                      'read linearly in tenor'),
        F('Yield_Volatility', 'Curve', default=None,
          description="The lognormal volatility of each tenor's zero rate"),
        F('Eigenvectors', 'Curve', default='[{"label":"1", "data":[[0.0,0.0]]},'
                                           '{"label":"2", "data":[[0.0,0.0]]},'
                                           '{"label":"3", "data":[[0.0,0.0]]}]',
          description='The principal components, each a curve of loadings by tenor with its '
                      'eigenvalue, weighting how every tenor moves'),
        F('Rate_Drift_Model', 'Text', default='Drift_To_Forward',
          values=['Drift_To_Forward', 'Drift_To_Blend'],
          description="`Drift_To_Forward` centres each rate on today's forward, `Drift_To_Blend` "
                      "on a blend of today's rate and `Historical_Yield`"),
        F('Princ_Comp_Source', 'Text', default='Correlation',
          values=['Correlation', 'Covariance'],
          description='Whether the components came from the correlation or the covariance matrix, '
                      "kept for the calibration's record and not read"),
        F('Distribution_Type', 'Text', default='Lognormal', values=['Lognormal'],
          description='Whether the rates are simulated lognormal or normal, which the engine takes '
                      'as Lognormal alone: the model simulates lognormal rates')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(PCAInterestRateModel, self).__init__(factor, param)
        self.evecs = None
        self.vols = None

    def num_factors(self):
        return len(self.param['Eigenvectors'])

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Precompute the exact-OU step coefficients, Ito drift and forward curve.

        Steps are anchored at `time_grid_years[0]`, so dt and `elapsed` are right under both outer
        mode (anchor = 0) and inner-MC kept-base mode (anchor > 0). The exact OU discretisation is
            Y_{k+1} = exp(-a dt_k) Y_k + sqrt((1-exp(-2a dt_k))/(2a)) Z_{k+1}

        `fwd_component` is stored canonically - (T, n_tenors) or (T, n_tenors, B) - and `generate`
        appends the mode-specific trailing axis; precalc cannot, a burn-in init and an inner-MC
        init both being (n_tenors, B).
        """
        # ensures that tenors used are the same as the price factor
        factor_tenor = self.factor.get_tenor()

        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        time_grid_years = np.array([self.factor.get_day_count_accrual(
            ref_date, t) for t in time_grid.scen_time_grid])

        evecs, evals = np.zeros((factor_tenor.size, self.num_factors())), []
        for index, eigen_data in enumerate(self.param['Eigenvectors']):
            evecs[:, index] = np.interp(factor_tenor, *eigen_data['Eigenvector'].array.T)
            evals.append(eigen_data['Eigenvalue'])

        # no need to divide by the volatility - the normalization across tenors below does it
        B = evecs.dot(np.diag(np.sqrt(evals)))
        B /= np.linalg.norm(B, axis=1).reshape(-1, 1)

        self.vols = np.interp(factor_tenor, *self.param['Yield_Volatility'].array.T)
        alpha = self.param['Reversion_Speed']

        dt_steps   = np.diff(np.append([time_grid_years[0]], time_grid_years))  # [T]
        elapsed    = dt_steps.cumsum()                                        # [T] — time since sim start
        ou_decay   = np.exp(-alpha * dt_steps)                               # [T]
        ou_std     = np.sqrt(hw_calc_B(2.0 * alpha, dt_steps))                  # [T]
        self.ou_decay    = shared.one.new_tensor(ou_decay.reshape(-1, 1))    # [T, 1]
        self.ou_noise    = shared.one.new_tensor(ou_std.reshape(-1, 1))      # [T, 1]
        self.vols_tensor = shared.one.new_tensor(self.vols.reshape(-1, 1))   # [n_tenors, 1]

        # Ito drift: -½ σ_τ² Var(Y(t_k)) = -½ σ_τ² (1-exp(-2α t_k))/(2α)  (full value at each t_k)
        ou_var_cumul = hw_calc_B(2.0 * alpha, elapsed)  # [T]
        self.drift = shared.one.new_tensor(np.expand_dims(
            -0.5 * (self.vols * self.vols).reshape(1, -1) * ou_var_cumul.reshape(-1, 1), axis=2))

        self.evecs = shared.one.new_tensor(B.T)                         # [n_factors, n_tenors]

        # Forward curve at each time-grid point. `tensor` is the current zero curve:
        # (n_tenors,) in outer mode, (n_tenors, B) in inner mode (per-outer-path init).
        if self.param['Rate_Drift_Model'] == 'Drift_To_Blend':
            hist_mean = scipy.interpolate.interp1d(*np.hstack(
                ([[0.0], [self.param['Historical_Yield'].array.T[-1][0]]],
                 self.param['Historical_Yield'].array.T)), kind='linear', bounds_error=False,
                    fill_value=self.param['Historical_Yield'].array.T[-1][-1])
            omega = shared.one.new_tensor(hist_mean(self.factor.tenors).reshape(1, -1))        # [1, n_tenors]
            decay = shared.one.new_tensor(np.exp(-alpha * elapsed).reshape(-1, 1))             # [T, 1]
            growth = shared.one.new_tensor(-np.expm1(-alpha * elapsed).reshape(-1, 1))         # [T, 1]
            # R_τ(t) = exp(-α t) r_τ(0) + (1 - exp(-α t)) Θ_τ  (t is time since sim start)
            if tensor.ndim == 1:
                curve_t0 = tensor.reshape(1, -1)                                                # [1, n_tenors]
                fwd_curve = decay * curve_t0 + growth * omega                                   # [T, n_tenors]
            else:
                curve_t0 = tensor.unsqueeze(0)                                                  # [1, n_tenors, B]
                omega_b = omega.unsqueeze(-1)                                                   # [1, n_tenors, 1]
                fwd_curve = decay.unsqueeze(-1) * curve_t0 + growth.unsqueeze(-1) * omega_b     # [T, n_tenors, B]
        else:
            # batch-aware forward curve via the base-class seam, then divide by the tenor with
            # the divisor rank-aligned to the curve
            fwd = self.forward_curve(tensor, elapsed, shared, floor=TENOR_FLOOR)
            factor_tenor_t = shared.one.new_tensor(
                np.where(factor_tenor == 0, TENOR_FLOOR, factor_tenor).reshape(1, -1))         # [1, n_tenors]
            fwd_curve = fwd / self.align_rank(factor_tenor_t, fwd.ndim)

        self.fwd_component = fwd_curve

    def calc_factors(self, factors):
        """Project the OU factor innovations onto the (normalised) PCA eigenvectors.

        `factors` is [n_factors, T, B] outer or [n_factors, T, B, B2] inner; the ndim branch
        changes only broadcasting shapes. Closed-form vectorisation of
        Y_{k+1} = d_k * Y_k + n_k * Z_k (Y_0 = 0):
            Y_out[k] = D[k] * cumsum( n[i]/D[i] * Z[i] )[k],  D[k] = cumprod(d)[k]
        Stable for typical PCA alpha (0.01-0.3); avoid alpha >> 1 on long grids.
        """
        evecs_mat = self.evecs                                         # [n_factors, n_tenors]
        D = torch.cumprod(self.ou_decay, dim=0)                         # [T, 1]

        if factors.ndim == 3:
            Y = D.unsqueeze(0) * torch.cumsum(
                (self.ou_noise / D).unsqueeze(0) * factors, dim=1)      # [n_factors, T, B]
            projected = torch.einsum('jt,jks->kts', evecs_mat, Y)       # [T, n_tenors, B]
            return self.drift + self.vols_tensor.unsqueeze(0) * projected
        else:
            D4 = D.view(1, -1, 1, 1)                                    # [1, T, 1, 1]
            noise4 = (self.ou_noise / D).view(1, -1, 1, 1)              # [1, T, 1, 1]
            Y = D4 * torch.cumsum(noise4 * factors, dim=1)              # [n_factors, T, B, B2]
            projected = torch.einsum('jt,jkbs->ktbs', evecs_mat, Y)     # [T, n_tenors, B, B2]
            return self.drift.unsqueeze(-1) + self.vols_tensor.view(1, -1, 1, 1) * projected

    @property
    def correlation_name(self):
        return 'InterestRateOUProcess', [('PC{}'.format(x),) for x in range(1, self.num_factors() + 1)]

    def generate(self, shared_mem):
        stoch = self.calc_factors(
            shared_mem.t_random_numbers[
            self.z_offset:self.z_offset + self.num_factors(), :self.scenario_horizon])

        # align the canonical fwd_component to stoch's rank - broadcasts a calibrated curve
        # across the batch, a per-path curve element-wise
        return self.align_rank(self.fwd_component, stoch.ndim) * torch.exp(stoch)

    def reveal_state_at(self, t, buffer):
        # Excluded from the V̂ market state: the tradable futures already carry this curve's
        # hedging content; revealing every tenor bloats the basis.
        return []


class PCAInterestRateCalibration(object):
    """Principal components of the tenor covariance, with the three shape choices stamped through
    onto the emitted `Price Models` block - which is why all three are hard-keyed and required."""
    documentation_calibration = ('Interest Rates', [
        'Estimates `PCAInterestRateModel` [@litterman1991]: the reversion speed, the per-tenor volatility',
        "and long-run level, and three principal components of the curve's moves.",
        '',
        "**Data.** Every `<factor>,<tenor>` column, in logs. A rate at or below $10^{-4}$ (in the archive's",
        'units) is floored there before the log, so zero and negative rates are read as one constant value.',
        '',
        '**Estimator.** [The shared OU regression](general.md#the-shared-ou-regression) (`Log`,',
        '$\\alpha_{max}=4$) on each tenor [@vasicek1977], then:',
        '',
        '1. $\\hat\\sigma_\\tau$, the `Reversion Volatility`, with gaps filled by interpolation across tenors.',
        '2. The covariance $C=D\\rho D$, $D=\\mathrm{diag}(\\hat\\sigma_\\tau)$ and $\\rho$ the Pearson correlation',
        '   of the daily log-rate changes.',
        '3. Its eigen-decomposition $C=\\sum_k\\lambda_kQ_kQ_k^\\top$ (numpy `eig`, real parts, eigenvalues',
        '   descending); the first three components are kept.',
        '',
        '**Writes.**',
        '',
        '| Field | Value |',
        '|---|---|',
        '| `Reversion_Speed` | $\\frac1n\\sum_\\tau\\hat\\alpha_\\tau$ |',
        '| `Yield_Volatility` | the curve $\\tau\\mapsto\\hat\\sigma_\\tau$ |',
        '| `Historical_Yield` | the curve $\\tau\\mapsto e^{\\hat\\theta_\\tau+\\hat\\sigma_\\tau^2/(4\\hat\\alpha_\\tau)}$, after the outlier rule, gaps filled by interpolation then back and forward fill |',
        '| `Eigenvectors` | three `{Eigenvector: τ ↦ Q_k(τ), Eigenvalue: λ_k}` |',
        '| `Rate_Drift_Model`, `Distribution_Type` | the tuning values, stamped |',
        '| `Princ_Comp_Source` | the tuning `Matrix_Type`, stamped |',
        '',
        '`correlation` is the $3\\times n$ loadings $a_{k\\tau}=Q_k(\\tau)\\hat\\sigma_\\tau/\\sqrt{\\lambda_k}$, under which',
        '$a\\rho a^\\top=I_3$: the three components are uncorrelated unit innovations and their correlation with',
        'another factor is that of the component scores. `delta` is the daily log-rate change per tenor.',
        '',
        '**Tuning.** All three are required and have no default.',
        '',
        '| Field | Values | Effect |',
        '|---|---|---|',
        '| `Distribution_Type` | `Lognormal` | Stamped only |',
        '| `Matrix_Type` | `Correlation`, `Covariance` | Stamped as `Princ_Comp_Source` only |',
        '| `Rate_Drift_Model` | `Drift_To_Forward`, `Drift_To_Blend` | Stamped; the process reads it |',
        '',
        '**Limitations.**',
        '',
        '- `Matrix_Type` does not change the estimate: the components are always those of $C$. The process',
        '  reads neither `Princ_Comp_Source` nor `Distribution_Type` and is lognormal whatever they say.',
        '- The number of components is fixed at three (`num_factors`); `Number_Of_PCA_Factors` in a config',
        '  is not read.',
        '- $\\hat\\sigma_\\tau$ is the OU reversion volatility while $\\rho$ is the correlation of the raw',
        '  differences; $C$ combines the two as one covariance.',
        '- The floor at $10^{-4}$ distorts the log-rate volatility and correlation over any period of rates',
        '  at or below it; unmeasured.',
        ])
    model_type = 'PCAInterestRateModel'
    fields = [
        F('Distribution_Type', 'Text', values=['Lognormal'],
          description='The distribution stamped on the model, which the engine takes as Lognormal '
                      'alone: the model simulates lognormal rates'),
        F('Matrix_Type', 'Text', values=['Correlation', 'Covariance'],
          description='The matrix the principal components are taken of - written out as '
                      'Princ_Comp_Source'),
        F('Rate_Drift_Model', 'Text',
          values=['Drift_To_Forward', 'Drift_To_Blend'],
          description='How the mean rate is simulated - see the PCAInterestRateModel theory')
    ]

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 3

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        force_positive = 0.0
        tenor = np.array([(x.split(',')[1]) for x in data_frame.columns], dtype=np.float64)
        stats, correlation, delta = calc_statistics(data_frame + force_positive, method='Log',
                                                          num_business_days=num_business_days, max_alpha=4.0)

        standard_deviation = stats['Reversion Volatility'].interpolate()
        covariance = np.dot(standard_deviation.values.reshape(-1, 1),
                            standard_deviation.values.reshape(1, -1)) * correlation
        aki, evecs, evals = PCA(covariance, self.num_factors)
        meanReversionSpeed = stats['Mean Reversion Speed'].mean()
        volCurve = standard_deviation
        reversionLevel = stats['Long Run Mean'].interpolate().bfill().ffill()
        correlation_coef = aki.T

        return utils.CalibrationInfo(
            {
                'Reversion_Speed': meanReversionSpeed,
                'Historical_Yield': utils.Curve([], list(zip(tenor, reversionLevel))),
                'Yield_Volatility': utils.Curve([], list(zip(tenor, volCurve))),
                'Eigenvectors': [
                    {'Eigenvector': utils.Curve([], list(zip(tenor, evec))), 'Eigenvalue': eval}
                    for evec, eval in zip(evecs.real.T, evals.real)],
                'Rate_Drift_Model': self.param['Rate_Drift_Model'],
                'Princ_Comp_Source': self.param['Matrix_Type'],
                'Distribution_Type': self.param['Distribution_Type']
            },
            correlation_coef,
            delta
        )


class LogOUSpotModel(StochasticProcess):
    """Log-space Ornstein-Uhlenbeck spot-price model, `dX = Kappa (Theta - X) dt + Sigma dW` on
    X = log S, stepped exactly:

        X_{t+dt} = Theta + exp(-Kappa*dt) * (X_t - Theta) + eps
        eps ~ N(0, Sigma^2 * (1 - exp(-2*Kappa*dt)) / (2*Kappa))

    Paths come back as S = exp(X), always positive. One Gaussian driver per step.
    """

    documentation = ('Asset Pricing', [
        'A commodity spot whose log $X_t=\\log S_t$ follows a mean-reverting Ornstein-Uhlenbeck process',
        '[@uhlenbeck1930] under the historical measure, the one-factor model of Schwartz [@schwartz1997]:',
        '',
        '$$ dX_t = \\kappa(\\theta - X_t)\\,dt + \\sigma\\,dW_t $$',
        '',
        'The exact discretisation over a step $\\delta$ is:',
        '',
        '$$ X_{t+\\delta} = \\theta + e^{-\\kappa\\delta}(X_t - \\theta) + \\sigma\\sqrt{\\frac{1-e^{-2\\kappa\\delta}}{2\\kappa}}\\,Z,\\quad Z\\sim\\mathcal{N}(0,1) $$',
        '',
        'Simulated paths are returned as $S_t = \\exp(X_t) > 0$. The stationary law of $\\log S$ is',
        '$\\mathcal{N}\\big(\\theta,\\,\\frac{\\sigma^2}{2\\kappa}\\big)$, so $E[S_T]$ is not the forward.',
        '',
        'Parameters:',
        '',
        '- **Kappa**: mean-reversion speed $\\kappa>0$',
        '- **Sigma**: volatility $\\sigma\\ge0$',
        '- **Theta**: long-run mean of $\\log S$, used only when the block carries',
        '  `Anchor_Theta_At_Spot: false`; by default the process reverts to the log of its starting spot,',
        '  $\\theta=\\log S_0$',
        '',
        "$S_0$ is the `CommodityPrice` factor's spot. A block with $\\kappa\\le0$ or $\\sigma<0$ is marked not",
        'OK. [LogOUSpotCalibration](../calibration/commodity_spot.md#logouspotcalibration) estimates the',
        'three parameters.',
        ])

    factor_types = ('CommodityPrice',)
    fields = [
        F('Kappa', 'Float', default=0.0,
          description='The mean-reversion speed of the log spot, per year, above zero'),
        F('Theta', 'Float', default=0.0,
          description='The long-run mean of the log spot, read only where the block states '
                      "`Anchor_Theta_At_Spot` false; otherwise the log of today's spot"),
        F('Sigma', 'Float', default=0.0,
          description='The volatility of the log spot, per square root of a year, zero or above')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super(LogOUSpotModel, self).__init__(factor, param)
        self._validate_params()

    def _validate_params(self):
        p = self.param
        if p.get('Kappa', 0.0) <= 0.0:
            self.params_ok = False
            return
        if p.get('Sigma', 0.0) < 0.0:
            self.params_ok = False
            return

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Precompute the exact-OU step coefficients, the initial log-spot and the reversion
        target.

        Theta is anchored at the current spot rather than the calibrated long-run mean: the agent
        hedges variance around the current regime, not drift toward a stale theta. Set
        `Anchor_Theta_At_Spot: false` for the absolute calibrated theta.
        """
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size

        dt = np.diff(np.hstack(([0.0], time_grid.time_grid_years)))
        kappa = self.param['Kappa']
        sigma = self.param['Sigma']

        # exact OU step: mean-reversion factor and conditional std-dev
        e_kdt   = np.exp(-kappa * dt)
        var_step = sigma * sigma * -np.expm1(-2.0 * kappa * dt) / (2.0 * kappa)

        self.e_kdt   = tensor.new(e_kdt.reshape(-1, 1))
        self.ou_vol  = tensor.new(np.sqrt(var_step).reshape(-1, 1))
        # initial log-spot, kept on the AAD graph. `tensor` is the factor's `Spot`: (1,)
        # calibrated or (B,) per-path; reshape(-1) keeps the batch axis
        self.log_spot0 = torch.log(tensor).reshape(-1)
        # θ anchored at the current spot unless Anchor_Theta_At_Spot is disabled.
        if bool(self.param.get('Anchor_Theta_At_Spot', True)):
            self.theta = self.log_spot0                                                # 0-d tensor, on graph
        else:
            self.theta = tensor.new_tensor(float(self.param['Theta']))                 # constant, no grad

    @property
    def correlation_name(self):
        return 'OULogSpotProcess', [()]

    def generate(self, shared_mem):
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]  # [T, batch]
        if Z.ndim == 2:
            A = torch.cumprod(self.e_kdt, dim=0)                           # [T, 1]
            # theta is constant along a path, so its pull telescopes: the walk is centred on it
            return torch.exp(self.theta + A * (
                self.log_spot0 - self.theta + torch.cumsum(self.ou_vol * Z / A, dim=0)))
        # Inner MC (T, B, B2): per-step arrays (T,1) -> (T,1,1); per-outer-path theta /
        # log_spot0 (B,)/(1,) -> (1,B,1)/(1,1,1) so each outer path broadcasts across B2.
        A = torch.cumprod(self.e_kdt.unsqueeze(-1), dim=0)
        theta = self.align_rank(self.theta.unsqueeze(0), Z.ndim)
        log_spot0 = self.align_rank(self.log_spot0.unsqueeze(0), Z.ndim)
        return torch.exp(theta + A * (
            log_spot0 - theta + torch.cumsum(self.ou_vol.unsqueeze(-1) * Z / A, dim=0)))

    @classmethod
    def privileged_layout(cls, param):
        return {'log_deviation': 1, 'kappa': 1, 'sigma': 1}

    def privileged_factors(self, simulated):
        # use self.theta (post-anchor) so the critic sees the theta used during simulation; it
        # is (1,) calibrated / (B,) per-path and the trailing unsqueeze is the feature dim
        theta = self.theta.to(dtype=simulated.dtype).reshape(-1)
        log_dev = (simulated.clamp_min(1.0e-9).log() - theta).unsqueeze(-1)
        kappa_t = torch.full_like(log_dev, float(self.param['Kappa']))
        sigma_t = torch.full_like(log_dev, float(self.param['Sigma']))
        return {'log_deviation': log_dev, 'kappa': kappa_t, 'sigma': sigma_t}


class LogOUSpotCalibration(object):
    """LogOUSpotModel parameters from historical spot, via `calc_statistics` in log space.

    Kappa and Sigma are its `Mean Reversion Speed` and `Reversion Volatility`; Theta inverts the
    lognormal expectation, `Theta = log(Long Run Mean) - sigma^2 / (4*kappa)`. `Spot` is the
    current market value and is not calibrated here.
    """
    documentation_calibration = ('Commodity Spot', [
        'Estimates `LogOUSpotModel` [@schwartz1997], an Ornstein-Uhlenbeck process [@uhlenbeck1930] on the',
        'log spot. Takes no tuning.',
        '',
        '**Data.** The spot column, in logs (levels below $10^{-4}$ are floored before the log).',
        '',
        '**Estimator.** [The shared OU regression](general.md#the-shared-ou-regression) (`Log`,',
        '$\\alpha_{max}=4$) on $X_t=\\log S_t$.',
        '',
        '**Writes.**',
        '',
        '| Field | Value |',
        '|---|---|',
        '| `Kappa` | $\\mathrm{clip}(\\hat\\alpha,\\,10^{-4},\\,10)$; $\\hat\\alpha$ is already in $[0.001,\\,4]$ |',
        '| `Sigma` | $\\mathrm{clip}(\\hat\\sigma+\\texttt{vol\\_shift},\\,0,\\,2)$ |',
        "| `Theta` | $\\log\\texttt{LRM}-\\hat\\sigma^2/(4\\hat\\alpha)$, with `LRM` the `Long Run Mean` floored at $10^{-8}$: the regression's own $\\hat\\theta$, the mean of $\\log S$ |",
        '',
        '`correlation` is `[[1.0]]` and `delta` the daily log change. The caps 10 and 2 are positional',
        'defaults of `calibrate` that the framework never overrides; `Kappa_Max`, `Sigma_Max` and',
        '`Vol_Shift` in a config are not read. `vol_shift` comes from `calibrate_factors`, default 0.',
        '',
        '**Limitations.**',
        '',
        "- The regression caps $\\hat\\alpha$ at 4, so the class's own cap of 10 never binds.",
        '- By default the process does not revert to `Theta`: it anchors $\\theta$ at the log of its starting',
        '  spot unless the block carries `Anchor_Theta_At_Spot: false`, a key the process reads but does not',
        '  declare.',
        '- The upward finite-sample bias of $\\hat\\alpha$ ([shared OU regression](general.md#the-shared-ou-regression))',
        '  applies; unmeasured.',
        ])
    model_type = 'LogOUSpotModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0,
                  kappa_max=10.0, sigma_max=2.0):
        stats, correlation, delta = calc_statistics(
            data_frame, method='Log', num_business_days=num_business_days)

        kappa = stats['Mean Reversion Speed'].values[0]
        sigma = stats['Reversion Volatility'].values[0]

        # calc_statistics 'Log' returns Long Run Mean = exp(theta + sigma^2/(4*kappa))
        # Invert to recover theta = long-run mean of log(S)
        lrm   = np.clip(stats['Long Run Mean'].values[0], 1e-8, np.inf)
        theta = np.log(lrm) - sigma ** 2 / (4.0 * kappa)

        return utils.CalibrationInfo(
            {'Kappa': np.clip(kappa, 1e-4, kappa_max),
             'Theta': theta,
             'Sigma': np.clip(sigma + vol_shift, 0.0, sigma_max)},
            [[1.0]], delta)


def ctmc_per_step(P_calib, dt_calib, dt_arr):
    """Re-discretise a calibrated row-stochastic transition matrix to a scenario grid via the
    CTMC generator, P(dt) = expm(logm(P)/dt_calib * dt): one (n, n) matrix per grid step.
    Shared by every process carrying a Markov chain (MarkovHMMSpotModel's regimes,
    GARCHSpotModel's optional drift chain)."""
    Q = np.real(matrix_logm(P_calib)) / dt_calib
    n = P_calib.shape[0]
    out = np.zeros((len(dt_arr), n, n))
    for t, dt in enumerate(dt_arr):
        out[t] = np.real(matrix_expm(Q * dt)) if dt > 1.0e-12 else np.eye(n)
    return out


class MarkovHMMSpotModel(StochasticProcess):
    """N-state hidden-Markov spot-price model. Conditional on regime z_t the per-step innovation
    is Gaussian, or Student-t where the state carries `Nu`, with annualised `(Mu, Sigma)`.
    Long-memory autocorrelation comes from regime persistence, fat tails from the mixture. One
    framework Gaussian per step; transitions come from the independent quasi-RNG uniform stream.

    JSON config: `States` (N dicts {Mu, Sigma, [Nu]}, annualised), `Transition_Matrix` (NxN
    row-stochastic at `Calibration_DT_Years`, default 1/252), `Initial_State_Probs`, and
    `Log_Price` (emit log returns rather than raw price diffs)."""

    documentation = ('Asset Pricing', [
        'An N-state hidden-Markov spot-price model [@hamilton1989] under the historical measure. A latent',
        'regime $z_t$ follows a Markov chain with transition matrix $P$; conditional on it, the per-step',
        'move $x_t$ is',
        '',
        '$$ x_t \\sim \\mathcal{N}(\\mu_{z_t}\\delta,\\, \\sigma_{z_t}^2\\delta) $$',
        '',
        'where $x_t$ is the log return $\\Delta\\log S_t$ under **Log_Price**, else the price difference',
        '$\\Delta S_t$, and $\\delta$ the step in years. There is no mean reversion at the spot level;',
        'autocorrelation in volatility comes from regime persistence and fat tails from the regime mixture.',
        "Where a state carries $\\nu$, every state's innovation is a Student-t rescaled to unit variance, so",
        '$\\sigma$ keeps its meaning.',
        '',
        '$P$ is calibrated at the step **Calibration_DT_Years** ($\\delta_c$) and re-discretised to each',
        'simulation step through its generator, $P(\\delta)=\\exp\\big(\\delta\\,\\mathrm{Re}\\log(P)/\\delta_c\\big)$; a',
        'calibrated $P$ need not have a valid generator [@israel2001]. The regime path is',
        'sampled from an independent quasi-random uniform stream, and under **Log_Price** the log path is',
        'floored at $-10$ before exponentiation.',
        '',
        'Parameters:',
        '',
        '- **States**: list of $\\{\\mu, \\sigma\\}$ per regime (annualised), with an optional **Nu**, the',
        '  Student-t degrees of freedom',
        '- **Transition_Matrix**: $N\\times N$ row-stochastic at the calibration step',
        '- **Initial_State_Probs**: initial regime distribution',
        '- **Calibration_DT_Years**: step size of $P$ (default 1/252)',
        '- **Log_Price**: true moves the log price; false, the process default, the price itself',
        '',
        '[MarkovHMMSpotCalibration](../calibration/commodity_spot.md#markovhmmspotcalibration) estimates',
        'the block by EM.',
        ])

    factor_types = ('CommodityPrice',)
    fields = [
        F('States', 'Container', default=[],
          description='List of per-regime {Mu, Sigma} dicts - annualised drift and vol of the '
                      'additive spot increment (must have at least 2 regimes)'),
        F('Transition_Matrix', 'Table', default=[],
          description='NxN row-stochastic transition matrix at the calibration time step'),
        F('Initial_State_Probs', 'Table', default=[],
          description='Initial regime distribution (length-N vector summing to 1)'),
        F('Calibration_DT_Years', 'Float', default=1.0 / 252.0,
          description='Step size (in years) of the calibrated transition matrix; the model '
                      're-discretises P per simulation step via the CTMC generator')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super().__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Precompute the per-state emission moments, the CTMC transition ladder and the initial
        spot. `spot0` stays on the autograd graph and unreshaped, so inner-MC mode can pass a
        `(B,)` vector of per-outer-path spots while outer mode broadcasts its `(1,)` scalar.
        """
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size

        dt_arr = utils.trading_clock(ref_date, time_grid, shared.business_day)[0]
        states = self.param['States']
        self.n_states = len(states)

        def _t(arr):
            return shared.one.new_tensor(arr)

        # Annualised (μ, σ) per state; per-step values applied in generate via dt scaling.
        self.mu_per_state = _t(np.array([float(s.get('Mu', 0.0)) for s in states], dtype=np.float64))
        self.sigma_per_state = _t(np.array([float(s['Sigma']) for s in states], dtype=np.float64))
        self.dt_per_step = _t(dt_arr)
        # any state carrying Nu makes every emission a t rescaled to unit marginal variance, so
        # sigma keeps its usual meaning; all-None leaves them Gaussian
        nu_arr = [s.get('Nu') for s in states]
        if any(n is not None for n in nu_arr):
            self.nu_per_state = _t(np.array([float(n) if n is not None else 1.0e6 for n in nu_arr],
                                            dtype=np.float64))
        else:
            self.nu_per_state = None

        # Log-price mode: emissions are log returns; final price is exp(log_spot0 + cumsum).
        # When False, emissions are raw price diffs and price is spot0 + cumsum(dS).
        self.log_price = bool(self.param.get('Log_Price', False))

        # CTMC re-discretisation of the calibrated matrix onto the scenario grid.
        P_per_step = ctmc_per_step(np.array(self.param['Transition_Matrix'], dtype=np.float64),
                                   float(self.param['Calibration_DT_Years']), dt_arr)
        self.P_cum = _t(np.cumsum(P_per_step, axis=2))
        # Raw P kept for the forward belief filter (the cumulative form is sampling-only).
        self.P_per_step = _t(P_per_step)
        self.pi0_cum = _t(np.cumsum(self.param['Initial_State_Probs']))
        self.pi0_probs = _t(np.array(self.param['Initial_State_Probs'], dtype=np.float64))

        # Stored as-is (no reshape) so inner MC can pass per-outer-path spots.
        self.spot0 = tensor

    @property
    def correlation_name(self):
        return 'MarkovHMMSpotProcess', [()]

    def generate(self, shared_mem):
        """Sample the regime path and simulate the HMM emission path (log returns or price
        diffs).

        Outer mode honours a per-path t=0 regime override under `(factor_key, 'regime0_outer')`,
        mirroring the inner-mode `regime0_inner`; absent it, t=0 draws from the calibrated pi_0.

        Outer mode also runs the forward belief filter, `P(regime_t | prices_{0..t})` being the
        regime coordinate of `market_t` - the privileged true regime is not available to a
        decision rule at runtime. Belief is DETACHED, being consumed as a state coordinate rather
        than differentiated through, and published to both `privileged_factors()` and
        `t_Scenario_Buffer` (B-last, so the buffer's dim=-1 concat works).
        """
        # everything runs at the calculation's global precision: the precalc tensors were built
        # with shared.one.new_tensor, so they already carry the right dtype/device
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        device = Z.device

        pi0_cum = self.pi0_cum
        P_cum = self.P_cum
        mu = self.mu_per_state
        sigma = self.sigma_per_state
        dt = self.dt_per_step
        nu = self.nu_per_state

        if Z.ndim == 2:
            # outer mode: (T, B). Canonical Sobol orientation - dimension = the per-path
            # coordinates (T+1 uniforms), samples = paths. The TRANSPOSED form has
            # badly-distributed cross-PATH projections (the measured B=512 policy collapse).
            T, B = Z.shape
            u_regime = shared_mem.quasi_rng(T + 1, B)[1].transpose(0, 1).contiguous()
            # Per-path t=0 regime override from the diff-ML burn-in; else the π_0 draw.
            regime0_override = shared_mem.t_Scenario_Buffer.get(
                (self.factor_key, 'regime0_outer'))
            if regime0_override is not None:
                state = regime0_override.to(device=device, dtype=torch.long)
            else:
                state = torch.searchsorted(pi0_cum, u_regime[0]).clamp_max_(self.n_states - 1)
            regimes = torch.empty((T, B), dtype=torch.long, device=device)
            regimes[0] = state
            for t in range(1, T):
                cdf_rows = P_cum[t - 1].index_select(0, state)
                state = (cdf_rows < u_regime[t].unsqueeze(1)).sum(dim=1).clamp_max_(self.n_states - 1)
                regimes[t] = state

            if nu is not None:
                nu_t = nu[regimes]                                                   # (T, B)
                # Floor the chi-square draw — an underflow to 0 makes sqrt(nu/W) blow
                # up to inf (or 0*inf=NaN), corrupting ds before the log-path clamp.
                W = torch.distributions.Gamma(nu_t / 2.0, 0.5).sample().clamp_min(1.0e-6)
                t_innov = Z * torch.sqrt(nu_t / W)
                scale_to_unit_var = torch.sqrt((nu_t - 2.0).clamp_min(1.0e-3) / nu_t)
                innov = t_innov * scale_to_unit_var
            else:
                innov = Z

            mu_t = mu[regimes] * dt.view(T, 1)                                       # (T, B)
            std_t = sigma[regimes] * dt.view(T, 1).sqrt()
            ds = mu_t + std_t * innov

            s0 = self.spot0.expand(B)                                                # (1,) -> (B,)
            if self.log_price:
                log_path = s0.log().unsqueeze(0) + ds.cumsum(dim=0)                  # (T, B)
                # floor the log-path before exp(): a fat-tailed innovation can drive it below
                # the underflow threshold, where exp() returns 0.0 and the price invariant breaks
                spot_path = log_path.clamp_min(-10.0).exp()
            else:
                spot_path = s0.unsqueeze(0) + ds.cumsum(dim=0)                       # (T, B)
            # Forward HMM belief filter — outer-mode only; detached, published B-last.
            with torch.no_grad():
                belief_path = self._forward_belief(spot_path.detach(), device)
            self.last_regime_belief = belief_path
            shared_mem.t_Scenario_Buffer[(self.factor_key, 'regime_belief')] = \
                belief_path.permute(0, 2, 1).contiguous()                            # (T, n_states, B)
        else:
            # Inner mode: (T, B, B2). One regime path per outer × inner.
            T, B, B2 = Z.shape
            # Sobol dim = T+1 (inner timesteps, ≪ 21201 cap); samples = B*B2 paths (unbounded).
            # Each path is one (T+1)-dim Sobol point; transpose so timesteps lead.
            u_flat = shared_mem.quasi_rng(T + 1, B * B2)[1].transpose(0, 1).contiguous()  # (T+1, B*B2)
            u_regime = u_flat.reshape(T + 1, B, B2)

            regime0_override = shared_mem.t_Scenario_Buffer.get(
                (self.factor_key, 'regime0_inner'), None)
            regimes = torch.empty((T, B, B2), dtype=torch.long, device=device)
            if regime0_override is not None:
                # Per-outer-path initial regime: shape (B,), expanded across the B2 inner fan-out.
                state = regime0_override.to(device=device, dtype=torch.long)\
                    .view(B, 1).expand(B, B2).contiguous()
            else:
                state = torch.searchsorted(pi0_cum, u_regime[0]).clamp_max_(self.n_states - 1)
            regimes[0] = state
            n_states = self.n_states
            for t in range(1, T):
                cdf_rows = P_cum[t - 1].index_select(0, state.flatten())\
                    .reshape(B, B2, n_states)
                state = (cdf_rows < u_regime[t].unsqueeze(-1)).sum(dim=-1)\
                    .clamp_max_(n_states - 1)
                regimes[t] = state

            if nu is not None:
                nu_t = nu[regimes]                                                   # (T, B, B2)
                # Floor the chi-square draw — an underflow to 0 makes sqrt(nu/W) blow
                # up to inf (or 0*inf=NaN), corrupting ds before the log-path clamp.
                W = torch.distributions.Gamma(nu_t / 2.0, 0.5).sample().clamp_min(1.0e-6)
                t_innov = Z * torch.sqrt(nu_t / W)
                scale_to_unit_var = torch.sqrt((nu_t - 2.0).clamp_min(1.0e-3) / nu_t)
                innov = t_innov * scale_to_unit_var
            else:
                innov = Z

            mu_t = mu[regimes] * dt.view(T, 1, 1)                                    # (T, B, B2)
            std_t = sigma[regimes] * dt.view(T, 1, 1).sqrt()
            ds = mu_t + std_t * innov

            s0 = self.spot0                                                          # (B,)
            if self.log_price:
                log_path = s0.view(B, 1).log() + ds.cumsum(dim=0)                    # (T, B, B2)
                spot_path = log_path.clamp_min(-10.0).exp()                          # floor: see outer branch
            else:
                spot_path = s0.view(B, 1) + ds.cumsum(dim=0)                         # (T, B, B2)

        # Stashed for privileged_factors() called immediately after generate() in the sim loop;
        # also published for cross-process consumers under the (factor_key, kind) convention.
        self.last_regime_path = regimes
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'regimes')] = regimes
        return spot_path

    @classmethod
    def privileged_layout(cls, param):
        n = len(param.get('States') or [])
        return {'regime_onehot': n, 'regime_belief': n}

    def privileged_factors(self, simulated):
        regimes = self.last_regime_path
        belief = getattr(self, 'last_regime_belief', None)
        out = {
            'regime_onehot': torch.nn.functional.one_hot(
                regimes, num_classes=self.n_states).to(dtype=simulated.dtype),
        }
        if belief is not None:
            # Shape (T, B, n_states); accumulator concatenates along batch dim (last but one).
            out['regime_belief'] = belief.to(dtype=simulated.dtype)
        return out

    def reveal_state_at(self, t, buffer):
        """Regime-switching spot: belief-first / price-last (the calc concatenates the segments
        in this order). The regime stays LATENT - what is revealed is the participant-inferable
        posterior `P(regime_t | prices_{0..t})` as a SUFFICIENT statistic, whenever the buffer
        carries a filtered belief whose rank matches the current mode, else the degenerate
        true-regime one-hot fallback. The observable spot level - the deployable quote the
        liability marks to - is the last CONTINUOUS coordinate."""
        key = self.factor_key
        price = buffer[key][t].unsqueeze(0)                                   # (1, ...batch)
        regimes = buffer[(key, 'regimes')]
        belief = buffer.get((key, 'regime_belief'))
        if belief is not None and belief.dim() == regimes.dim() + 1:
            block = belief[t]                                                 # (n_states, ...batch)
        else:
            block = nnf.one_hot(regimes[t].long(), num_classes=self.n_states)\
                .to(dtype=buffer[key].dtype).movedim(-1, 0)                   # (n_states, ...batch)
        return [(block, REVEAL_SUFFICIENT), (price, REVEAL_CONTINUOUS)]

    def inner_fork_seed(self, factor_key, outer_buf, t, leaves=None):
        """Per-outer-path t=0 regime seed: the regime at the fork step, read by generate()'s
        `regime0_inner` hook so the inner fan-out continues the forked path's regime instead
        of redrawing from π_0."""
        return {(factor_key, 'regime0_inner'): outer_buf[(factor_key, 'regimes')][t]}

    def outer_reseed(self):
        """t=0 regime seed for the next outer run's burn-in: the terminal regime of this run."""
        return {(self.factor_key, 'regime0_outer'): self.last_regime_path[-1].detach()}

    def reseed_from_path(self, simulated, shared_mem):
        """Observed-path replay: refilter the HMM belief along the supplied price path and
        publish it (B-last, as generate does), so `reveal_state_at` returns the participant
        posterior on the replayed path instead of the true-regime one-hot fallback."""
        belief = self._forward_belief(simulated.detach(), simulated.device)
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'regime_belief')] = \
            belief.permute(0, 2, 1).contiguous()

    def reseed_inner_state(self, factor_key, simulated, outer_buf, t, shared_mem, opts, with_grad):
        """Inner-fork belief coherence: publish a one-step filtered belief (seeded from the outer
        entry posterior, updated on the inner price move) so the bootstrap's z_{t+1} regime block
        is the participant posterior, not the privileged true-regime one-hot. Off (→ one-hot)
        when `Inner_Belief_Filter` is not 'Yes' or no outer belief was published. With grad, the
        belief seed is a leaf so the twin loss supervises the belief column."""
        belief0 = outer_buf.get((factor_key, 'regime_belief'))
        if not (opts['inner_belief_filter'] and belief0 is not None):
            return {}
        seed = belief0[t]
        leaves = {}
        if with_grad:
            seed = seed.detach().clone().requires_grad_(True)
            leaves[(factor_key, 'regime_belief')] = seed
        inner_belief = self.inner_forward_belief(simulated, seed)
        shared_mem.t_Scenario_Buffer[(factor_key, 'regime_belief')] = inner_belief
        if not getattr(self, '_logged_inner_belief', False):
            self._logged_inner_belief = True
            sums = inner_belief.sum(dim=1)
            logging.info(
                'inner belief filter ACTIVE for %s: shape=%s n_states=%d normalized=%s (replaces '
                'the privileged true-regime one-hot in the bootstrap z_{t+1})',
                utils.check_tuple_name(factor_key), tuple(inner_belief.shape), inner_belief.shape[1],
                bool(torch.allclose(sums, torch.ones_like(sums), atol=1.0e-4)))
        return leaves

    def diff_state_leaves(self):
        return ('regime_belief',)

    def calibrated_annual_vol(self):
        """Stationary regime-weighted annualized vol: σ = √(Σ_i π_i σ_i²), with π the stationary
        distribution of the calibration-DT transition matrix P (left eigenvector for eigenvalue 1).
        Log_Price=True → the state σ_i are already fractional log-vols and σ is returned as-is;
        raw-diff (Log_Price=False) → σ_i are absolute ($/√yr), divided by the initial spot to a
        fraction so the utility-scale formula c = volume·spot·σ·√τ recovers volume·σ_abs·√τ."""
        sig = np.array([float(s['Sigma']) for s in self.param['States']], dtype=np.float64)
        P = np.array(self.param['Transition_Matrix'], dtype=np.float64)
        evals, evecs = np.linalg.eig(P.T)
        pi = np.real(evecs[:, int(np.argmin(np.abs(evals - 1.0)))])
        pi = pi / pi.sum()
        sigma = float(np.sqrt(float((pi * sig * sig).sum())))
        if not bool(self.param.get('Log_Price', False)):
            spot = float(self.spot0.reshape(-1).median().item())
            sigma = sigma / spot if spot > 0.0 else 0.0
        return sigma

    def _forward_belief(self, spot_path, device):
        """Forward HMM belief filter, outer mode only. Returns belief (T, B, n_states) where
        `belief[t, b, r] = P(regime_t = r | observed diffs through time t, path b)`, computed
        in log-space for numerical robustness under fat-tailed Student-t emissions. Per-step
        emission parameters and transition matrix match the simulator's exactly, so on
        held-out sim data the filter is calibrated against the model that generated it.
        """
        T, B = spot_path.shape
        n_states = self.n_states

        pi0_probs = self.pi0_probs
        P_step = self.P_per_step                                           # (T, n, n)
        dt = self.dt_per_step                                              # (T,)

        # Observed per-step diffs: log returns if Log_Price, raw price diffs otherwise.
        # diffs[t-1] is the observation arriving at time t.
        if self.log_price:
            log_path = spot_path.clamp_min(1.0e-30).log()
            diffs = log_path[1:] - log_path[:-1]                           # (T-1, B)
        else:
            diffs = spot_path[1:] - spot_path[:-1]                         # (T-1, B)

        log_belief = torch.empty((T, B, n_states), dtype=pi0_probs.dtype, device=device)
        log_belief[0] = pi0_probs.clamp_min(1.0e-30).log().expand(B, n_states)

        for t in range(1, T):
            # Predict: log_b_pred[r'] = logsumexp_r (log_b[t-1, r] + log_P[t-1, r, r'])
            log_P = P_step[t - 1].clamp_min(1.0e-30).log()                 # (n, n)
            log_b_pred = torch.logsumexp(
                log_belief[t - 1].unsqueeze(-1) + log_P.unsqueeze(0), dim=-2)  # (B, n)
            if float(dt[t]) < 1.0e-12:
                # Degenerate step (e.g. forked grid where t=0's neighbour is zero); skip
                # the update — predict-only is a valid filter step under no observation.
                log_belief[t] = log_b_pred - torch.logsumexp(log_b_pred, dim=-1, keepdim=True)
                continue
            # Update: multiply by the per-state emission density of the observed diff.
            log_b_unnorm = log_b_pred + self._emission_log_likelihood(diffs[t - 1], t)  # (B, n)
            log_belief[t] = log_b_unnorm - torch.logsumexp(log_b_unnorm, dim=-1, keepdim=True)

        return log_belief.exp()

    def _emission_log_likelihood(self, diff, t_idx):
        """Per-state log emission density of an observed price diff arriving at step
        `t_idx`. `diff` is any shape `(...)`; returns `(..., n_states)`. Gaussian, or the
        unit-variance-rescaled scaled-Student-t when `nu_per_state` is set — matches the
        simulator's emission exactly. Shared by the outer filter (`_forward_belief`) and
        the inner-MC one-step filter (`inner_forward_belief`)."""
        dt_t = self.dt_per_step[t_idx]
        mean_r = self.mu_per_state * dt_t                                  # (n,)
        std_r = self.sigma_per_state * dt_t.sqrt()                         # (n,)
        z = (diff.unsqueeze(-1) - mean_r) / std_r                          # (..., n)
        nu = self.nu_per_state
        if nu is not None:
            # log f = lgamma((ν+1)/2) − lgamma(ν/2) − ½·log((ν−2)π) − log σ_r
            #         − ½·(ν+1)·log(1 + z²/(ν−2))
            nu_eff = (nu - 2.0).clamp_min(1.0e-3)
            return (torch.lgamma((nu + 1.0) / 2.0) - torch.lgamma(nu / 2.0)
                    - 0.5 * (nu_eff.log() + float(np.log(np.pi))) - std_r.log()
                    ) - 0.5 * (nu + 1.0) * torch.log1p(z.pow(2) / nu_eff)
        # Gaussian: −½·log(2π σ²) − ½·z²
        return (-0.5 * (float(np.log(2.0 * np.pi)) + 2.0 * std_r.log())) - 0.5 * z.pow(2)

    def inner_forward_belief(self, inner_spot, belief0):
        """Few-step HMM filter over an INNER-MC price path, seeded with the outer entry posterior
        `belief0`, so the diff-ML bootstrap's `z_{t+1}` carries the participant's genuine belief
        rather than a privileged true-regime one-hot. Differentiable in `inner_spot`.

        `inner_spot` is the `(T, B, B2)` inner price path (T=2 for the one-step bootstrap);
        `belief0` is the `(n_states, B)` outer posterior at the fork step, B-last as published.
        Returns belief `(T, n_states, B, B2)`.

        Predict uses the FULL step `P_per_step[tau]` and not the dt=0 anchor: the participant
        filters under the true regime dynamics whatever the sampler's anchor."""
        T, B, B2 = inner_spot.shape
        n = self.n_states
        obs = inner_spot.clamp_min(1.0e-30).log() if self.log_price else inner_spot
        diffs = obs[1:] - obs[:-1]                                         # (T-1, B, B2)
        log_b = [belief0.movedim(0, -1).clamp_min(1.0e-30).log()           # (B, n)
                 .unsqueeze(1).expand(B, B2, n)]                           # seed → (B, B2, n)
        for tau in range(1, T):
            log_P = self.P_per_step[tau].clamp_min(1.0e-30).log()          # (n, n) over dt[τ]
            log_b_pred = torch.logsumexp(
                log_b[tau - 1].unsqueeze(-1) + log_P, dim=-2)              # (B, B2, n)
            log_unnorm = log_b_pred + self._emission_log_likelihood(diffs[tau - 1], tau)
            log_b.append(log_unnorm - torch.logsumexp(log_unnorm, dim=-1, keepdim=True))
        return torch.stack(log_b, dim=0).exp().movedim(-1, 1)              # (T, n, B, B2)


class MarkovHMMSpotCalibration(object):
    """MarkovHMMSpotModel via Baum-Welch on price diffs, or log returns under `Log_Price`.
    Gaussian per-state emission, weighted mean and variance in the M-step. An optional Student-t
    refit picks a shared nu by method-of-moments on the mixture kurtosis, keeping per-state
    (mu, sigma) so each regime's marginal variance stays sigma^2. States are reordered ascending
    by sigma; `delta` is the regime-standardised innovation series."""
    documentation_calibration = ('Commodity Spot', [
        'Estimates `MarkovHMMSpotModel` [@hamilton1989], a hidden Markov chain of regimes each with its own',
        'drift and volatility, by expectation-maximisation [@dempster1977].',
        '',
        '**Data.** The first column, missing rows dropped. $x_t=\\Delta\\log S_t$ under `Log_Price` (the',
        'default), else $x_t=\\Delta S_t$.',
        '',
        '**Estimator.** A Gaussian-emission HMM by Baum-Welch EM [@baum1970], the forward-backward pass in log space:',
        '',
        '| Step | What the code does |',
        '|---|---|',
        "| Start | Seeded by `Seed`: $\\mu_s=\\bar x+N(0,(0.05\\,\\mathrm{sd}(x))^2)$, $\\sigma_s=\\mathrm{sd}(x)\\cdot\\mathrm{linspace}(0.5,2,N)$, $\\pi$ uniform, $P$ with 0.85 added to a 0.05 matrix's diagonal and rows normalised |",
        "| E-step | Smoothed posteriors $\\gamma_t(s)$, pairwise posteriors $\\xi_t(s,s')$, log-likelihood $\\ell$ |",
        "| M-step | $\\pi=\\gamma_0$; $P_{ss'}=\\sum_t\\xi_t(s,s')/\\sum_t\\gamma_t(s)$; $\\mu_s$, $\\sigma_s$ the $\\gamma$-weighted mean and sd |",
        '| Stop | $\\lvert\\Delta\\ell\\rvert<$ `Tol` $\\cdot\\lvert\\ell\\rvert$, or `N_Iter` iterations, which is not reported |',
        '| Order | States sorted by ascending $\\sigma_s$; the regime path is the argmax of $\\gamma_t$ |',
        '',
        "With `Use_Student_T`, one $\\nu$ for all regimes matches the mixture's kurtosis by moments, with",
        '$\\hat K$ the sample excess kurtosis of $x$, $\\pi_s$ the regime occupancies and',
        '$V=\\sum_s\\pi_s\\sigma_s^2+\\sum_s\\pi_s(\\mu_s-\\bar\\mu)^2$:',
        '',
        '$$\\nu=4+\\frac{6}{(\\hat K+3)\\,V^2/\\sum_s\\pi_s\\sigma_s^4-3}$$',
        '',
        'clipped to [`Nu_Min`, `Nu_Max`]; no $\\nu$ is written when the denominator is at or below $10^{-3}$',
        'or $\\nu$ reaches `Nu_Max`. The process rescales the t to unit variance, so $\\sigma_s$ keeps its',
        'meaning.',
        '',
        '**Writes.**',
        '',
        '| Field | Value |',
        '|---|---|',
        '| `States` | per regime `{Mu: 252 μ_s, Sigma: √252 σ_s[, Nu: ν]}` |',
        '| `Transition_Matrix` | $P$, at the one-day step |',
        '| `Initial_State_Probs` | the occupancy of the decoded regime path |',
        '| `Calibration_DT_Years` | 1/252 |',
        '| `Log_Price` | true under the tuning `Log_Price` Yes |',
        '',
        '`delta` is $(x_t-\\mu_{s_t})/\\sigma_{s_t}$ under the decoded regime; `correlation` is `[[1.0]]`.',
        '',
        '**Tuning.**',
        '',
        '| Field | Default |',
        '|---|---|',
        '| `N_States` | 3 |',
        '| `N_Iter` | 200 |',
        '| `Seed` | 42 |',
        '| `Tol` | 1e-6 |',
        '| `Use_Student_T` | Yes |',
        '| `Nu_Min`, `Nu_Max` | 3, 50 |',
        '| `Log_Price` | Yes |',
        '',
        '**Limitations.**',
        '',
        '- EM converges to a local maximum that depends on `Seed`; no second start is compared.',
        '- $\\nu$ is fitted after EM ran on Gaussian emissions: the regimes, $\\mu_s$ and $\\sigma_s$ are not',
        '  re-estimated under the t, and the fourth-moment match ignores the regime means.',
        "- `Initial_State_Probs` is the sample's occupancy, not the filtered regime at the sample's end.",
        '- The process re-discretises $P$ to its grid through the matrix logarithm (real part); a one-day',
        '  $P$ need not have a valid generator [@israel2001]. The effect is unmeasured.',
        '- A block written without `Log_Price` simulates price differences (the process default is false).',
        ])
    model_type = 'MarkovHMMSpotModel'
    fields = [
        F('N_States', 'Integer', default=3, description='Number of regimes'),
        F('N_Iter', 'Integer', default=200, description='Baum-Welch iteration cap'),
        F('Seed', 'Integer', default=42, description='RNG seed for the EM initialisation'),
        F('Tol', 'Float', default=1e-6,
          description='Relative log-likelihood change that stops the EM loop'),
        F('Use_Student_T', 'Text', default='Yes', values=['Yes', 'No'],
          description='Refit a shared Student-t nu; No leaves the emissions Gaussian'),
        F('Nu_Min', 'Float', default=3.0, description='Floor on the fitted degrees of freedom'),
        F('Nu_Max', 'Float', default=50.0,
          description='Ceiling on the degrees of freedom, above which the t refit is dropped'),
        F('Log_Price', 'Text', default='Yes', values=['Yes', 'No'],
          description='Fit on log returns rather than raw price differences')
    ]

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    @staticmethod
    def _emission_logprob(diffs, means, sigmas):
        """Per-state log Normal(diffs | μ_s, σ_s²); returns (T, n_states)."""
        var = np.maximum(sigmas ** 2, 1.0e-12)
        return (-0.5 * np.log(2.0 * np.pi * var)
                - 0.5 * (diffs[:, None] - means) ** 2 / var)

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        """Fit the regime-switching HMM by EM, then derive the shared Student-t tail parameter.

        nu is method-of-moments off the mixture's unconditional kurtosis,
        K = (3 + 6/(nu-4)) * sum(pi_s sigma_s^4) / Var^2 - 3, inverted as
            nu = 4 + 6 / [(K_emp + 3)*Var^2 / sum(pi_s sigma_s^4) - 3]
        against the MODEL's stationary variance rather than the sample's, so the simulator
        round-trips on kurtosis where EM underfits the empirical Var.
        """
        from scipy import stats as scipy_stats

        n_states = int(self.param.get('N_States', 3))
        n_iter = int(self.param.get('N_Iter', 200))
        seed = int(self.param.get('Seed', 42))
        tol = float(self.param.get('Tol', 1.0e-6))
        use_t = self.param.get('Use_Student_T', 'Yes') == 'Yes'
        nu_min = float(self.param.get('Nu_Min', 3.0))
        nu_max = float(self.param.get('Nu_Max', 50.0))
        # Log_Price: fit on log returns. Scale-invariant, simulator exp()s to keep prices positive.
        log_price = self.param.get('Log_Price', 'Yes') == 'Yes'
        dt_calib = 1.0 / float(num_business_days)

        prices = data_frame.iloc[:, 0].astype(np.float64).dropna()
        if log_price:
            diffs = np.log(prices).diff().dropna()
        else:
            diffs = prices.diff().dropna()
        x = diffs.values

        # Init: spread σ across regimes for distinguishable EM start.
        rng = np.random.default_rng(seed)
        base_sigma = x.std()
        means = np.full(n_states, x.mean()) + rng.normal(0, base_sigma * 0.05, n_states)
        sigmas = base_sigma * np.linspace(0.5, 2.0, n_states)
        pi = np.full(n_states, 1.0 / n_states)
        P = np.full((n_states, n_states), 0.05) + 0.85 * np.eye(n_states)
        P /= P.sum(axis=1, keepdims=True)

        prev_lik = -np.inf
        for it in range(n_iter):
            log_emit = self._emission_logprob(x, means, sigmas)
            gamma, xi, log_lik = hmm_forward_backward(
                np.log(pi + 1e-12), np.log(P + 1e-12), log_emit)
            if it > 0 and abs(log_lik - prev_lik) < tol * abs(prev_lik):
                break
            prev_lik = log_lik
            pi = gamma[0]
            denom = gamma[:-1].sum(axis=0)
            P = xi.sum(axis=0) / np.maximum(denom[:, None], 1e-12)
            P /= P.sum(axis=1, keepdims=True)
            w_sum = gamma.sum(axis=0)
            means = (gamma * x[:, None]).sum(axis=0) / np.maximum(w_sum, 1e-12)
            sigmas = np.sqrt(np.maximum(
                (gamma * (x[:, None] - means) ** 2).sum(axis=0) / np.maximum(w_sum, 1e-12),
                1e-12))

        # Reorder states ascending by σ; remap P, π, posterior assignments accordingly.
        order = np.argsort(sigmas)
        means = means[order]
        sigmas = sigmas[order]
        P = P[np.ix_(order, order)]
        regimes = np.argmax(gamma, axis=1)
        remap = {old: new for new, old in enumerate(order)}
        regimes = np.array([remap[s] for s in regimes])
        occ = np.bincount(regimes, minlength=n_states) / len(regimes)
        nus = [None] * n_states

        # Method-of-moments shared ν off the mixture's stationary variance.
        if use_t:
            emp_kurt = float(scipy_stats.kurtosis(x, fisher=True))
            mu_total = float((occ * means).sum())
            mix_var = float((occ * sigmas**2).sum() + (occ * (means - mu_total)**2).sum())
            sum_pi_sigma4 = float(np.sum(occ * sigmas**4))
            denom = (emp_kurt + 3.0) * mix_var * mix_var / sum_pi_sigma4 - 3.0
            if denom > 1e-3:
                nu_global = 4.0 + 6.0 / denom
                nu_global = float(np.clip(nu_global, nu_min, nu_max))
                if nu_global < nu_max - 1e-6:
                    nus = [nu_global] * n_states

        # Annualised storage convention so model.precalculate's per-step
        # `μ·δ, σ²·δ` formula gives the calibration-step daily moments at δ=dt_calib.
        mu_year = means / dt_calib
        sigma_year = sigmas / np.sqrt(dt_calib)

        param = {
            'Log_Price': log_price,
            'States': [
                {'Mu': float(m), 'Sigma': float(s), **({'Nu': float(n)} if n is not None else {})}
                for m, s, n in zip(mu_year, sigma_year, nus)
            ],
            'Transition_Matrix': P.tolist(),
            'Initial_State_Probs': occ.tolist(),
            'Calibration_DT_Years': dt_calib,
        }

        # delta = regime-standardised innovation (diff - mu_state)/sigma_state under the
        # posterior regime path - approximately iid N(0,1), so the framework's correlation
        # consolidation is not contaminated by regime-induced heteroskedasticity
        innov = (diffs.values - means[regimes]) / np.where(sigmas[regimes] > 0, sigmas[regimes], 1.0)
        delta = pd.DataFrame({data_frame.columns[0]: innov},
                             index=start_of_return(diffs.index, prices.index))

        return utils.CalibrationInfo(param, [[1.0]], delta)


class GARCHSpotModel(StochasticProcess):
    """Zero-mean GARCH(1,1)-t spot-price model - a martingale primary by construction,
    E[Dlog S | filtration] = mu*dt with `Mu` defaulting to 0. The conditional variance `h_t` is a
    deterministic recursion on realized returns, exactly observable and revealed to the value
    function as `log h_t`. Drop-in for the HMM: same generate contract, buffer conventions and
    privileged-state plumbing.

        eps_k ~ standardized Student-t(nu) (unit variance);  r_k = sqrt(h_k)*eps_k
        Dlog S over step k = mu*dt_c + r_k;  h_{k+1} = omega + alpha*r_k^2 + beta*h_k;  h_0 = H0

    No-lookahead: `h_t` is the variance of the step t->t+1, a function of returns strictly before
    t, so `log h_t` is known at decision time t.

    `Convexity_Correction` (default No) decides which quantity is the martingale. No leaves the
    log-space zero mean and so a +1/2*Var Jensen drift in the PRICE (~3%/yr at LR vol 0.2475);
    Yes subtracts 1/2*Var(r_t) from the per-step log-drift so E[S_{t+1}/S_t] = exp(Mu*dt),
    Gaussian-exact. The h recursion and the revealed log_h are unchanged either way. The
    remaining JSON fields are declared with their contracts in `fields` below."""

    documentation = ('Asset Pricing', [
        'A zero-mean GARCH(1,1) spot-price model [@bollerslev1986] with standardised Student-t innovations',
        '[@bollerslev1987] on the log return $r_t = \\Delta\\log S_t - \\mu\\delta$, under the historical',
        'measure. The conditional variance follows',
        '',
        '$$ r_t = \\sqrt{h_t}\\,\\varepsilon_t,\\quad \\varepsilon_t\\sim t_\\nu\\ (\\text{unit var}),\\quad h_{t+1} = \\omega + \\alpha r_t^2 + \\beta h_t $$',
        '',
        'The variance $h_t$ is an exactly observable deterministic recursion on realised returns, with no',
        'latent state and no belief filter, revealed to the value function as $\\log h_t$. Long-memory',
        'volatility comes from persistence $\\alpha+\\beta\\to 1$, fat tails from the Student-t.',
        '',
        "The recursion steps once a market day, the job's business days (its `Calendar`, weekdays where it",
        'declares none) counted by `utils.trading_clock` as the archive the law is fitted on counts them: a',
        'weekend or holiday row holds the spot and $h$, its drift joining the next market row, and a row of',
        'several days walks one step a day. Held by',
        '`tests/test_chained_basis.py::test_a_garch_spot_holds_across_a_weekend_and_steps_its_market_days`.',
        '',
        'A replay runs the recursion on the realised returns of an observed path. A row the scenario flags',
        "forward-filled (`<factor>,Filled_Rows`, its own column's fill: weekends and holidays) is one on",
        'which no market time passed: $h$ and the published $\\log h$ hold and its move and drift join the next',
        'market row, and every other row is one step, as on a simulated path, so a calendar tape replays on',
        'its market rows as the same tape with the filled rows removed. A scenario stating no flag replays',
        'every row as a market row. Held by',
        '`tests/test_chained_basis.py::test_a_spot_replay_holds_its_variance_across_a_forward_filled_holiday`.',
        '',
        'Parameters:',
        '',
        '- **Omega, H0**: per-step variance of fractional log returns ($H_0$ is $h$ at $t=0$)',
        '- **Alpha, Beta**: GARCH weights ($\\alpha+\\beta\\le 0.999$, checked at construction)',
        '- **Nu**: Student-t degrees of freedom ($>2.05$, checked at construction)',
        '- **Mu**: annualised drift (default 0)',
        '- **Calibration_DT_Years**: the years in one step, which annualise $h$ (default 1/252)',
        '- **Convexity_Correction**: Yes/No (default No). Yes makes the PRICE a Mu-martingale by',
        '  subtracting $\\tfrac{1}{2}\\text{Var}(r_t)$ from the per-step log-drift; No leaves a',
        '  $+\\tfrac{1}{2}\\text{Var}$ Jensen drift.',
        '- **Carry_Drift**: Yes drifts the log-spot at the front of the declared carry curve.',
        '- **Drift_States / Drift_Transition_Matrix / Drift_Initial_Probs**: optional latent Markov chain',
        '  over per-regime drifts replacing the scalar Mu (vol stays GARCH); the matrix is re-discretised to',
        '  the simulation grid via the CTMC generator, and inner forks always draw their regime from the',
        '  initial distribution - the state is latent and never leaks into a forecast.',
        '',
        '[GARCHSpotCalibration](../calibration/commodity_spot.md#garchspotcalibration) estimates $\\omega$,',
        '$\\alpha$, $\\beta$, $\\nu$ and $H_0$, with $\\mu=0$.',
        ])

    factor_types = ('CommodityPrice',)
    fields = [
        F('Omega', 'Float', default=0.0, description='Variance intercept omega > 0'),
        F('Alpha', 'Float', default=0.0, description='Weight on the last squared return'),
        F('Beta', 'Float', default=0.0, description='Weight on the last conditional variance'),
        F('Nu', 'Float', default=0.0, description='Student-t degrees of freedom (> 2.05)'),
        F('Mu', 'Float', default=0.0, description='Annualised log drift'),
        F('H0', 'Float', default=0.0, description='Conditional variance at t=0'),
        F('Calibration_DT_Years', 'Float', default=1.0 / 252.0,
          description='Years in one step of the variance recursion, which annualise it'),
        F('Convexity_Correction', 'Text', default='No', values=['Yes', 'No'],
          description='Yes subtracts half the per-step variance from the log drift, making the '
                      'PRICE the Mu-martingale'),
        F('Carry_Drift', 'Text', default='No', values=['Yes', 'No'],
          description="Yes drifts the simulated log-spot each step at the FRONT of the "
                      "commodity's own carry curve (the factor's declared Forward_Rate, whose "
                      "process must publish (key, 'z0')) - cost-of-carry real-world dynamics. "
                      "NOTE a fixed-maturity leg is near-driftless under this switch only for a "
                      "FLAT carry curve: with curvature D the leg's local roll differs from the "
                      "front accrual and it drifts at -4*D*tau per year"),
        F('Drift_States', 'Container', default=[],
          description='Optional list of per-regime {Mu} dicts (annualised): the log drift then '
                      'follows a latent Markov chain over these states instead of the scalar Mu. '
                      'Mutually exclusive with a nonzero Mu and with Carry_Drift=Yes'),
        F('Drift_Transition_Matrix', 'Table', default=[],
          description='NxN row-stochastic transition matrix of the drift chain at '
                      'Drift_Calibration_DT_Years, re-discretised to the simulation grid via the '
                      'CTMC generator'),
        F('Drift_Initial_Probs', 'Table', default=[],
          description='Initial drift-state distribution (length N, sums to 1). Inner forks '
                      'always draw their state from THIS: the regime is latent and is never '
                      'leaked from the outer path into a fork'),
        F('Drift_Calibration_DT_Years', 'Float', default=1.0 / 52.0,
          description='Step size (in years) of the drift-chain transition matrix'),
    ]

    def __init__(self, factor, param, implied_factor=None):
        super().__init__(factor, param)
        assert (param['Omega'] > 0.0 and param['Alpha'] >= 0.0 and param['Beta'] >= 0.0
                and param['Alpha'] + param['Beta'] <= 0.999 and param['Nu'] > 2.05
                and param['H0'] > 0.0), f'GARCHSpotModel invalid params: {param}'
        self.carry_drift = str(param.get('Carry_Drift', 'No')) == 'Yes'
        # Yes makes the PRICE the martingale; No, the default, makes the LOG-price one
        cc = param.get('Convexity_Correction', 'No')
        assert cc in ('Yes', 'No'), f'GARCHSpotModel Convexity_Correction must be Yes/No: {cc}'
        self.convexity = cc == 'Yes'

    @staticmethod
    def num_factors():
        return 1

    @property
    def correlation_name(self):
        return 'GARCHSpotProcess', [()]

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Precompute the market days each row steps and the GARCH recursion parameters.

        The recursion is calibrated per business day while the sim grid runs in CALENDAR time, so a
        row steps it once for each of the job's business days in it (`utils.trading_clock`): a
        weekend or holiday row not at all, a coarse row once a day.

        `spot0` stays on the autograd graph and unreshaped: outer mode passes a (1,) scalar,
        inner-MC a (B,) per-outer-path vector.
        """
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size

        dt_arr, f = utils.trading_clock(ref_date, time_grid, shared.business_day)

        def _t(arr):
            return shared.one.new_tensor(arr)

        self.omega = _t(float(self.param['Omega']))
        self.alpha = _t(float(self.param['Alpha']))
        self.beta = _t(float(self.param['Beta']))
        self.nu = _t(float(self.param['Nu']))
        self.h0_default = _t(float(self.param['H0']))
        self.drift = _t(float(self.param.get('Mu', 0.0)) * dt_arr)               # (T,) μ·dt per step
        self.dt_t = _t(dt_arr)                                                   # (T,) dt per step, for Carry_Drift
        states = self.param.get('Drift_States') or []
        self.chain_on = bool(states)
        if self.chain_on:
            if float(self.param.get('Mu', 0.0)) != 0.0 or self.carry_drift:
                raise Exception(
                    f'GARCHSpotModel {utils.check_tuple_name(self.factor_key)}: Drift_States IS '
                    f'the drift - it cannot be combined with a nonzero Mu or Carry_Drift=Yes')
            self.chain_mu = _t(np.array([float(s.get('Mu', 0.0)) for s in states],
                                        dtype=np.float64))
            P_step = ctmc_per_step(
                np.array(self.param['Drift_Transition_Matrix'], dtype=np.float64),
                float(self.param.get('Drift_Calibration_DT_Years', 1.0 / 52.0)), dt_arr)
            self.chain_P_cum = _t(np.cumsum(P_step, axis=2))
            self.chain_pi0_cum = _t(np.cumsum(self.param['Drift_Initial_Probs']))
        self.n_sub = f.astype(int)                                               # (T,) market days a row
        if np.any(self.n_sub >= 2):
            # Diagnostic (INFO, not WARN — precalculate reruns on every inner fork).
            logging.info('GARCHSpotModel coarse grid: n_sub up to %d — exact daily sub-stepping, '
                         'the correlated draw rides the sqrt(E[h])-weighted combination.',
                         int(self.n_sub.max()))
        self._log_lr_var = float(np.log(self.param['Omega'] / (1.0 - self.param['Alpha'] - self.param['Beta'])))

        # AAD: spot0 stays on the graph, unreshaped so inner MC can pass (B,).
        self.spot0 = tensor

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        """Resolve the carry-curve factor `Carry_Drift` reads - the factor's own declared
        Forward_Rate. Fails loud rather than pricing without the drift: a missing carry under
        the switch is the model-data mismatch the switch exists to remove."""
        if not self.carry_drift:
            return
        name = self.factor.param.get('Forward_Rate')
        if not name:
            raise Exception(f'GARCHSpotModel {utils.check_tuple_name(factor)}: Carry_Drift=Yes '
                            f'but the factor declares no Forward_Rate to read the carry from')
        self.carry_key = utils.Factor('ForwardRate', utils.check_rate_name(name))
        if self.carry_key not in all_factors:
            raise Exception(f'GARCHSpotModel {utils.check_tuple_name(factor)}: Carry_Drift=Yes '
                            f'but {utils.check_tuple_name(self.carry_key)} is not in the factor '
                            f'universe')

    def _carry_drift(self, shared_mem, ndim):
        """The (T, ...) per-step log-drift with the carry term folded in, or the plain (T,) Mu
        drift when the switch is off. The carry process publishes `(key, 'z0')` in the fork-index
        convention (row t = what step t->t+1 consumes) and simulates BEFORE this spot in the
        outer loop, the inner fork and the replay alike.

        Session-print conditioning rides here too, read from STATE: a fixing-bridge child's
        `print_seed` publishes `(key, 'print_drift')`, and this is the ONE drift site the forward
        sim, the fork and the replay all consume, so forward == replay is structural."""
        shape = (-1,) + (1,) * (ndim - 1)
        if not self.carry_drift:
            drift = self.drift.view(shape)
        else:
            z0 = shared_mem.t_Scenario_Buffer.get((self.carry_key, 'z0'))
            if z0 is None:
                raise Exception(
                    f'GARCHSpotModel {utils.check_tuple_name(self.factor_key)}: Carry_Drift=Yes but '
                    f'{utils.check_tuple_name(self.carry_key)} published no (key, \'z0\') series - '
                    f'its process must simulate (and publish the front carry) before this spot')
            zt = utils.hold_last(z0.squeeze(1), self.dt_t.shape[0])
            # front[t] is what step t->t+1 drifts at while ds[t] LANDS at t, so the composite
            # shifts one row; row 0 rides dt_t[0] = 0, the anchor
            zt = torch.cat([zt[:1], zt[:-1]])
            drift = self.drift.view(shape) + zt * self.dt_t.view(shape)
        bump = shared_mem.t_Scenario_Buffer.get((self.factor_key, 'print_drift'))
        if bump is not None and self.scenario_horizon > 1:
            row = torch.zeros(self.scenario_horizon, dtype=bump.dtype, device=bump.device)
            row[1] = 1.0
            b = bump.reshape(-1).view((1, -1) + (1,) * max(ndim - 2, 0))
            drift = drift + row.view(shape) * b
        return drift

    def _chain_drift(self, shared_mem, Z):
        """Per-(step, path) regime drift mu_state*dt from the optional Drift_States Markov chain,
        sampled on the independent quasi-RNG uniform stream in the canonical Sobol orientation
        (the transposed form correlates transitions across paths). The regime is LATENT: every
        mode, inner forks included, draws t=0 from Drift_Initial_Probs and never from another
        path's realized state, so a decision rule learns it only from its own price evidence."""
        T = Z.shape[0]
        flat_paths = int(np.prod(Z.shape[1:]))
        u = shared_mem.quasi_rng(T + 1, flat_paths)[1].transpose(0, 1).contiguous()
        k = self.chain_mu.numel() - 1
        state = torch.searchsorted(self.chain_pi0_cum, u[0]).clamp_max_(k)
        mu_path = torch.empty((T, flat_paths), dtype=Z.dtype, device=Z.device)
        mu_path[0] = self.chain_mu[state]
        regimes = torch.empty((T, flat_paths), dtype=torch.long, device=Z.device)
        regimes[0] = state
        for t in range(1, T):
            cdf_rows = self.chain_P_cum[t - 1].index_select(0, state)
            state = (cdf_rows < u[t].unsqueeze(1)).sum(dim=1).clamp_max_(k)
            mu_path[t] = self.chain_mu[state]
            regimes[t] = state
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            # the sampled chain's occupancy and pooled one-step empirical transition matrix, for
            # the log-based law gate (test_garch_drift_chain)
            occ = torch.bincount(regimes.reshape(-1), minlength=k + 1).double()
            counts = torch.zeros((k + 1, k + 1), dtype=torch.double)
            src, dst = regimes[:-1].reshape(-1).cpu(), regimes[1:].reshape(-1).cpu()
            counts.index_put_((src, dst), torch.ones_like(src, dtype=torch.double),
                              accumulate=True)
            logging.debug('DRIFT_CHAIN %s T=%d paths=%d occ=%s trans=%s',
                          utils.check_tuple_name(self.factor_key), T, flat_paths,
                          [round(float(x), 6) for x in (occ / occ.sum())],
                          [[round(float(x), 6) for x in row]
                           for row in (counts / counts.sum(1, keepdim=True).clamp_min(1.0))])
        return (mu_path * self.dt_t.view(-1, 1)).view(Z.shape)

    def _simulate_returns(self, eps, z, h, drift=None):
        """Shared GARCH recursion (outer/inner) on market time. `eps` (T, ...)
        unit-variance standardised-t innovations, `z` (T, ...) the raw Gaussians they were scaled
        from, `h` (...) the entry variance per business day. Returns (ds, log_h), each (T, ...):
        ds[t] is Dlog S landing at grid point t (ds[0]=0, the anchor), log_h[t] the revealed
        variance of the move t->t+1 - a function of draws <= t only, so no lookahead.

        A row of one market day steps r_t = sqrt(h_t)*eps_t, h_{t+1} = omega + alpha*r_t^2 + beta*h_t;
        a row of none holds the spot and h, its drift joining the next market row's; a row of
        several walks `utils.garch_correlated_substeps`, log_h[t] then the variance entering the
        NEXT interval rather than that interval's own.

        Under `Convexity_Correction` the log-drift also carries -1/2*Var(r_t), touching ONLY ds -
        the innovation, the h recursion and hence the revealed log_h are untouched.

        `drift` overrides the flat Mu*dt schedule with the `_carry_drift` composite."""
        drift = self.drift if drift is None else drift
        log_h = torch.empty_like(eps)
        ds = torch.zeros_like(eps)
        log_h[0] = h.log()
        carried = 0.0
        for t in range(1, eps.shape[0]):
            if not self.n_sub[t]:
                log_h[t], carried = log_h[t - 1], carried + drift[t]
                continue
            if self.n_sub[t] == 1:
                h, var_step, r = self._advance_variance(h, lambda v: v.sqrt() * eps[t])
            else:
                h, var_step, r = utils.garch_correlated_substeps(
                    h, z[t], int(self.n_sub[t]), self.omega, self.alpha, self.beta, self.nu)
            ds[t] = carried + drift[t] + (r - 0.5 * var_step if self.convexity else r)
            log_h[t], carried = h.log(), 0.0
        return ds, log_h

    def _advance_variance(self, h, innovation):
        """One market day's GARCH variance step (a coarse interval routes to
        `utils.garch_correlated_substeps` instead), shared by the forward sim and the replay so
        forward == replay is STRUCTURAL. `innovation(var_step)` is the only thing that differs -
        sqrt(Var)*eps forward, the realized convexity-undone log-return in replay - and the
        return is (h_{t+1}, var_step, r) off h + (omega - (1-beta)*h) + alpha*r^2."""
        r = innovation(h)
        return h + (self.omega - (1.0 - self.beta) * h) + self.alpha * r * r, h, r

    def generate(self, shared_mem):
        """Simulate the GARCH spot path; Z is (T, B) outer, (T, B, B2) inner.

        One framework Gaussian per step, the standardised-t rescale drawing its own Gamma
        (quasi_rng uniforms only where the Drift_States chain is on). eps is unit-variance and
        independent of h, so it precomputes vectorised - but only fine steps read it, so an
        all-coarse PFE grid skips the draw rather than allocating a dead pair.
        """
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        nu = self.nu
        if (self.n_sub[1:] == 1).any():                                          # t=0 is the anchor
            W = torch.distributions.Gamma(nu / 2.0, 0.5).sample(Z.shape).clamp_min(1.0e-6)
            eps = Z * torch.sqrt(nu / W) * torch.sqrt((nu - 2.0).clamp_min(1.0e-3) / nu)
        else:
            eps = Z

        drift = self._carry_drift(shared_mem, Z.ndim)
        if self.chain_on:
            drift = drift + self._chain_drift(shared_mem, Z)
        if Z.ndim == 2:
            T, B = Z.shape
            # h0: the diff-ML t=0 randomization hook (mirrors regime0_outer); else H0 expanded.
            h0 = shared_mem.t_Scenario_Buffer.get((self.factor_key, 'h0_outer'))
            h = h0 if h0 is not None else torch.zeros_like(Z[0]) + self.h0_default
            ds, log_h = self._simulate_returns(eps, Z, h, drift)
            s0 = self.spot0.expand(B)                                            # (1,) -> (B,)
            log_path = s0.log().unsqueeze(0) + ds.cumsum(dim=0)                  # (T, B)
        else:
            T, B, B2 = Z.shape
            # h0: per-outer-path fork seed (mirrors regime0_inner), expanded across B2; else H0.
            h0 = shared_mem.t_Scenario_Buffer.get((self.factor_key, 'h0_inner'))
            h = h0.view(B, 1).expand(B, B2) if h0 is not None else torch.zeros_like(Z[0]) + self.h0_default
            ds, log_h = self._simulate_returns(eps, Z, h, drift)
            s0 = self.spot0                                                      # (B,)
            log_path = s0.view(B, 1).log() + ds.cumsum(dim=0)                    # (T, B, B2)
        # floored before exp(): a fat-tailed innovation can drive the log-path below the float
        # underflow threshold, where exp() returns 0.0 and breaks the price invariant
        spot_path = log_path.clamp_min(-10.0).exp()

        # revealed state, DETACHED (a state coordinate, not differentiated through) unless its seed
        # is a leaf of the gradient fork, and B-last so the buffer's dim=-1 concat works; the
        # (T, B) form is stashed for privileged_factors
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'garch_log_h')] = (
            log_h if h0 is not None and h0.requires_grad else log_h.detach()).unsqueeze(1)
        self.last_log_h = log_h.detach()
        return spot_path

    @classmethod
    def privileged_layout(cls, param):
        return {'log_h': 1}

    def privileged_factors(self, simulated):
        # (T, B, 1) — matches the HMM's (T, B, n) accumulator convention. Called outer-mode only.
        return {'log_h': self.last_log_h.to(simulated.dtype).unsqueeze(-1)}

    def reveal_state_at(self, t, buffer):
        """GARCH spot: log_h-first / price-last (the calc concatenates the segments in this
        order, mirroring the HMM's belief-first/price-last packing). `log h_t` is the exactly
        observable SUFFICIENT statistic and the spot level the last CONTINUOUS coordinate. The
        buffered log-h is rank-checked against the current mode, else the defensive
        long-run-variance fallback when the buffer key is absent."""
        key = self.factor_key
        price = buffer[key][t].unsqueeze(0)                                      # (1, ...batch)
        log_h = buffer.get((key, 'garch_log_h'))
        if log_h is not None and log_h.dim() == buffer[key].dim() + 1:
            block = log_h[t]                                                     # (1, ...batch)
        else:
            block = torch.full_like(price, self._log_lr_var)
        return [(block, REVEAL_SUFFICIENT), (price, REVEAL_CONTINUOUS)]

    def inner_fork_seed(self, factor_key, outer_buf, t, leaves=None):
        """Per-outer-path t=0 conditional-variance seed: h0_inner = exp(outer log h_t), so the
        inner fan-out reprices from the forked path's vol state, not the calibrated H0. Without
        it the one-step bootstrap labels are wrong (repriced from the base-date variance). With
        `leaves`, log h_t is the leaf `garch_log_h`."""
        log_h = outer_buf[(factor_key, 'garch_log_h')][t].reshape(-1)
        if leaves is not None:
            log_h = leaves[(factor_key, 'garch_log_h')] = log_h.detach().clone().requires_grad_(True)
        return {(factor_key, 'h0_inner'): log_h.exp()}

    def diff_state_leaves(self):
        return ('garch_log_h',)

    def outer_reseed(self):
        """t=0 conditional-variance seed for the next outer run's burn-in: terminal h of this run."""
        return {(self.factor_key, 'h0_outer'): self.last_log_h[-1].exp()}

    def reseed_from_path(self, simulated, shared_mem):
        """Observed-path replay: rerun the GARCH variance recursion on the
        REALIZED returns of the supplied price path, publishing `garch_log_h` (so reveal
        returns the right log h along the replayed path) and `h0_outer` (the terminal h, for a
        continuing replay). The innovation is recovered as r = realized_logret - drift +
        1/2*Var(r) with the SAME convexity correction the forward sim applied, which keeps the
        h recursion identical between forward sim and replay.

        A row the tape flags filled (`FILLED_ROWS`) is one on which no market time passed: h and
        the published log h hold and its move and drift join the next market row's, and every other
        row is one step, as on a simulated path, so a calendar tape replays on its market rows as the
        same tape with the filled rows removed."""
        # Replay is defined only on the daily grid: the intra-interval returns the variance
        # recursion replays are unobservable at coarser nodes.
        if np.any(self.n_sub >= 2):
            raise ValueError('reseed_from_path needs n_sub == 1 everywhere; grid is coarser than '
                             f'the trading day (n_sub up to {int(self.n_sub.max())})')
        obs = simulated.detach()
        logret = obs.clamp_min(1.0e-30).log()
        # The SAME composite drift as the forward sim, so the recovered innovation - hence the
        # replayed h - is identical between forward and replay with Carry_Drift on. The carry's
        # own reseed republishes the REALIZED z0 before this runs (topological order).
        drift = self._carry_drift(shared_mem, obs.dim())
        h = torch.zeros_like(obs[0]) + self.h0_default                       # (…B) = H0
        log_h = torch.empty_like(obs)
        log_h[0] = h.log()
        T = obs.shape[0]
        filled = self.filled_rows(shared_mem, T)

        def realized(var_step, t, due):                                      # realized innovation r_t
            r = (logret[t] - logret[last]) - due
            return r + 0.5 * var_step if self.convexity else r               # undo the −½Var(r) drift shift

        carried, last = None, 0
        for t in range(1, T):
            due = drift[t] if carried is None else carried + drift[t]
            if filled[t]:
                log_h[t], carried = log_h[t - 1], due
                continue
            h, _, _ = self._advance_variance(h, lambda v: realized(v, t, due))
            log_h[t], carried, last = h.log(), None, t
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'garch_log_h')] = log_h.unsqueeze(1)
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'h0_outer')] = h
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            # the replayed recursion on the first path, which the filled-row gate reads
            logging.debug('GARCH_REPLAY %s %r', utils.check_tuple_name(self.factor_key), {
                'log_h': log_h.reshape(T, -1)[:, 0].tolist(), 'h': float(h.reshape(-1)[0])})

    def calibrated_annual_vol(self):
        """Long-run annualised (fractional) vol √(ω/(1−α−β) / dt_c) — the stationary GARCH vol.
        Log_Price is always True here (a log-return model), so it is returned as a fraction,
        consumed directly by the utility-scale fallback."""
        p = self.param
        return float(np.sqrt(p['Omega'] / (1.0 - p['Alpha'] - p['Beta']) / p['Calibration_DT_Years']))

    def revealed_annual_vol(self, log_h):
        """σ_t = √(exp(log h_t)/dt_c): the exactly-observed conditional vol annualized off the
        calibration business-day clock (h_t is the per-business-day variance)."""
        return (log_h.exp() / float(self.param['Calibration_DT_Years'])).sqrt()


class GARCHSpotCalibration(object):
    """Zero-mean GARCH(1,1)-t MLE of GARCHSpotModel on a business-daily close series.
    The fit runs in percent-return units (100·r) for conditioning, then converts ω, H0 back
    to fraction (×1e-4). Uses `arch` if importable, else scipy L-BFGS-B on the identical
    standardised-t log-likelihood. H0 is the filtered conditional variance at the final
    observation, so a calibrated world starts in TODAY's vol state. `Mu` is fixed at 0 —
    16y of daily data cannot identify the drift (s.e. ≈ σ/√years ≈ 5.6% unconditional) —
    and `Log_Price` is always True (the model is defined on log returns).
    `delta` is the standardised residual ε_t = r_t/√h_t — approximately iid under the
    calibrated model, so the framework's correlation consolidation isn't contaminated by
    the GARCH heteroskedasticity (the analog of the HMM's regime-standardised innovation)."""
    documentation_calibration = ('Commodity Spot', [
        'Estimates `GARCHSpotModel`, a zero-mean GARCH(1,1) [@bollerslev1986] on daily log returns with',
        'standardised Student-t innovations [@bollerslev1987], by maximum likelihood.',
        '',
        '**Data.** The first column, missing rows dropped. $r_t=\\Delta\\log S_t$; returns with',
        '$\\lvert r_t\\rvert\\ge$ `Outlier_Threshold` are dropped, and the recursion then treats the returns either',
        'side of a dropped day as consecutive. The fit runs on $x_t=100\\,r_t$ (percent).',
        '',
        '**Estimator.**',
        '',
        '$$x_t=\\sqrt{h_t}\\,\\varepsilon_t,\\qquad h_t=\\omega+\\alpha x_{t-1}^2+\\beta h_{t-1},\\qquad',
        '\\varepsilon_t\\sim t_\\nu\\ \\text{(unit variance)}$$',
        '',
        '| Environment | Optimiser | $h$ start | Standard errors |',
        '|---|---|---|---|',
        "| `arch` installed | `arch_model(mean='Zero', vol='GARCH', dist='t').fit()` | `arch`'s own | `arch`'s |",
        '| otherwise | scipy L-BFGS-B from $(\\omega,\\alpha,\\beta,\\nu)=(0.01,0.05,0.90,8)$, bounds $\\omega\\ge10^{-8}$, $\\alpha,\\beta\\in[0,0.999]$, $\\nu\\in[2.05,200]$, `maxiter` 1000, `ftol` 1e-12, `gtol` 1e-8; no $\\alpha+\\beta<1$ constraint | sample variance of $x$ | inverse of a central-difference Hessian, step $10^{-4}(\\lvert\\theta\\rvert+10^{-3})$ |',
        '',
        'Then, where $\\alpha+\\beta$ exceeds `Max_Persistence`, $\\beta$ is lowered to `Max_Persistence`',
        'minus $\\alpha$ (logged as a warning), and a $\\nu$ below `Nu_Min` is raised to it.',
        '',
        '**Writes.**',
        '',
        '| Field | Value |',
        '|---|---|',
        '| `Omega` | $10^{-4}\\omega$ (fraction units) |',
        '| `Alpha`, `Beta`, `Nu` | as fitted and adjusted |',
        '| `H0` | $10^{-4}h_N$, the conditional variance OF the last observed return |',
        '| `Mu` | 0 |',
        '| `Calibration_DT_Years` | 1/252 |',
        '| `Convexity_Correction`, `Carry_Drift` | the tuning values, stamped |',
        '| `Log_Price` | true (the process does not read it) |',
        '',
        '`delta` is $x_t/\\sqrt{h_t}$; `correlation` is `[[1.0]]`. The standard error of $\\omega$ and the',
        't-statistics of $\\alpha$, $\\beta$, $\\nu$ are logged with the persistence, half-life and long-run',
        'annual volatility; none is written.',
        '',
        '**Tuning.**',
        '',
        '| Field | Default | Role |',
        '|---|---|---|',
        '| `Outlier_Threshold` | 0.25 | Absolute daily log return above which a day is dropped |',
        '| `Max_Persistence` | 0.999 | Cap on $\\alpha+\\beta$ |',
        '| `Nu_Min` | 2.05 | Floor on $\\nu$ |',
        "| `Convexity_Correction` | Yes | Stamped; the process's own default is No |",
        '| `Carry_Drift` | No | Stamped |',
        '',
        '**Limitations.**',
        '',
        '- The two environments differ in optimiser and in the variance start, so one archive can give',
        '  different parameters with and without `arch`; the difference is unmeasured.',
        "- `H0` is one step stale as today's state.",
        '- `Mu` is fixed at 0: the drift is not estimated.',
        "- A $\\nu$ floored at 2.05, or a `Max_Persistence` above 0.999, fails the process's own checks",
        '  ($\\nu>2.05$, $\\alpha+\\beta\\le0.999$), which aborts the whole run',
        '  ([Skips and refusals](general.md#skips-and-refusals)).',
        "- The process's optional drift chain (`Drift_States` and its matrix) is not calibrated, and a",
        '  recalibration drops it with the rest of the block.',
        ])
    model_type = 'GARCHSpotModel'
    fields = [
        F('Outlier_Threshold', 'Float', default=0.25,
          description='|d log S| guard - returns above it are dropped'),
        F('Max_Persistence', 'Float', default=0.999,
          description='Cap on alpha+beta; beta is scaled down to hit it - the model\'s own '
                      'stationarity assertion'),
        F('Nu_Min', 'Float', default=2.05,
          description='Floor on the t degrees of freedom - the model\'s own assertion'),
        F('Convexity_Correction', 'Text', default='Yes', values=['Yes', 'No'],
          description='Stamped straight onto the emitted param block - a calibrated world is a '
                      'PRICE martingale with no harvestable Jensen drift, so this defaults on '
                      'while the MODEL\'s own default stays No for bit-identity'),
        F('Carry_Drift', 'Text', default='No', values=['Yes', 'No'],
          description='Stamped straight onto the emitted param block, like '
                      'Convexity_Correction - without a passthrough a recalibration silently '
                      'DROPS the switch that keeps futures near-driftless in the simulated '
                      'world, which is the exact phantom the switch exists to remove')
    ]

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        outlier = float(self.param.get('Outlier_Threshold', 0.25))
        max_persistence = float(self.param.get('Max_Persistence', 0.999))
        nu_min = float(self.param.get('Nu_Min', 2.05))
        convexity = self.param.get('Convexity_Correction', 'Yes')
        carry_drift = self.param.get('Carry_Drift', 'No')

        dt_c = 1.0 / float(num_business_days)
        px = data_frame.iloc[:, 0].astype(np.float64).dropna()
        r = np.log(px).diff().dropna()
        r = r[r.abs() < outlier]                                                # outlier guard
        x = 100.0 * r.values                                                    # percent units

        omega, alpha, beta, nu, h, se = garch11_t_mle(x)
        h_last = float(h[-1])

        if alpha + beta > max_persistence:
            logging.warning('GARCH persistence %.5f > %.5f — scaling beta down.',
                            alpha + beta, max_persistence)
            beta = max_persistence - alpha
        nu = max(float(nu), nu_min)

        omega_f = float(omega) * 1.0e-4                                         # percent → fraction
        H0 = h_last * 1.0e-4
        persistence = alpha + beta
        lr_vol_ann = float(np.sqrt(omega_f / (1.0 - persistence) / dt_c))
        half_life = float(np.log(0.5) / np.log(persistence))
        logging.info(
            'GARCH(1,1)-t fit: omega=%.4e (se %.2e) alpha=%.4f (t=%.1f) beta=%.4f (t=%.1f) '
            'nu=%.3f (t=%.1f) | persistence=%.5f half-life=%.0fbd LR-ann-vol=%.4f H0=%.4e (ann %.4f)',
            omega_f, se['omega'] * 1e-4, alpha, alpha / se['alpha'], beta, beta / se['beta'],
            nu, nu / se['nu'], persistence, half_life, lr_vol_ann, H0, float(np.sqrt(H0 / dt_c)))

        param = {
            'Omega': omega_f, 'Alpha': float(alpha), 'Beta': float(beta), 'Nu': float(nu),
            'Mu': 0.0, 'H0': H0, 'Log_Price': True, 'Calibration_DT_Years': dt_c,
            'Convexity_Correction': convexity,
            'Carry_Drift': carry_drift,
        }

        # delta = standardised residual ε_t = r_t/√h_t off the filtered variance path (both in
        # percent units, so the 100· scaling cancels) — approximately iid under the fit.
        delta = pd.DataFrame({data_frame.columns[0]: x / np.sqrt(h)},
                             index=start_of_return(r.index, px.index))

        return utils.CalibrationInfo(param, [[1.0]], delta)


class QuadraticCarryCurveModel(StochasticProcess):
    """Two-factor continuous carry curve on a `ForwardRate` factor. The model is in the
    `documentation` attr below; this docstring covers the code-facing contracts.

    THE CARRIED QUANTITY is the AVERAGE CARRY TO MATURITY, z(t,tau) = c + a*tau, rather than the
    quadratic log-futures curve itself, because that is what `utils.DerivedForwardCurve` already
    prices off - it gathers the carry curve at the query DATE with `multiply_by_time=False` and
    multiplies by tau. z is affine in tau and the gather interpolates linearly in the query date,
    so two knots reproduce the curve exactly BETWEEN them and not beyond: `CurveTenor.get_index`
    clips a query to [first knot, last knot] and the log-carry then continues linearly rather
    than quadratically (+8.3e-4 relative at tau = 1.5 for knots at 0.5 and 1.0, 0 ULP inside).
    The clip is in DATE space, so the market data must place the first knot at or before the base
    date and the last at or after the longest fixing. They are the FACTOR's own knots.

    STATE. The polynomial coefficients are ill-conditioned (rho(dc, da) ~ -0.96), so the driven
    pair is the level/shape rotation at the declared `Reference_Tenors` tau_A < tau_B, invertibly
    with taubar = (tau_A+tau_B)/2 and dtau = tau_B-tau_A:

        L = (z(tau_A) + z(tau_B))/2      the carry LEVEL
        D =  z(tau_B) - z(tau_A)         the carry SHAPE
        z(tau) = L + D*(tau - taubar)/dtau,   a = D/dtau,   c = L - D*taubar/dtau

    NO HIDDEN STATE, which is why the fork verbs are inert here: the published curve IS the
    state. `precalculate` recovers (L,D) from the initial curve by the same affine map, so the
    fork, the burn-in and the replay carry the state without a private buffer key, and row 0 is
    published as `tensor` itself so the t=0 forwards are the market's own.

    One Chi2(nu) per (step, path) is SHARED by both factors, so the innovation pair is an
    elliptical bivariate t rather than two t marginals under a Gaussian copula. Gamma loads the
    shape on the SAME step's level change - contemporaneous, not a lookahead.

    GAMMA AND THE DECLARED L/D CORRELATION ARE THE SAME COUPLING twice: the one-step covariance
    is Gamma*sigma_L^2 + rho*sigma_L*sigma_D, one equation in two unknowns. The calibration fits
    Gamma on the conditional mean and hands the framework the RESIDUAL correlation, so the two
    always sum to the observed covariance - which makes Gamma a number not to read on its own.

    THE CLOCK. phi and sigma are calibrated per business day, so a row of f of the job's business
    days (`utils.trading_clock`) takes phi_f = phi^f and sigma_f = sigma*sqrt((1-phi_f^2)/(1-phi^2)),
    the exact stationary AR(1) aggregation, a weekend or holiday row holding. Gamma is not rescaled.

    A CAVEAT WITH A NUMBER: phi_L is a near-unit root (0.9962 fitted, 2.3 s.e. from 1), so
    nothing may lean on carry reversion for value - over three months the conditional mean gives
    up only ~19% of a level deviation. `tests/test_quadratic_carry_curve.py` gates it.

    JSON config: `Phi_L/Mu_L/Sigma_L` and `Phi_D/Mu_D/Sigma_D` (AR(1) coefficient, long-run mean
    and innovation std of level and shape), `Gamma`, `Nu` (shared, > 2), `Reference_Tenors`
    [tau_A, tau_B] in years."""

    documentation = ('Energy Pricing', [
        'A two-factor continuous carry curve for a commodity futures curve, under the historical measure.',
        'The quadratic log-futures curve $F(t,T) = S_t\\exp(c_t\\tau + a_t\\tau^2)$ is carried as the average',
        'carry to maturity',
        '',
        '$$ z(t,\\tau) = \\frac{c_t\\tau + a_t\\tau^2}{\\tau} = c_t + a_t\\tau, \\qquad \\log F(t,T) = \\log S_t + z(t,\\tau)\\,\\tau $$',
        '',
        'which is affine in $\\tau$, so two curve knots reproduce the whole quadratic exactly between them;',
        'the factor must carry exactly two knots, and they must bracket the tenors the book prices. The',
        'driven state is the well-conditioned level/shape rotation at two reference tenors',
        "$\\tau_A<\\tau_B$ (the raw polynomial coefficients' changes are strongly negatively correlated):",
        '',
        '$$ L = \\tfrac{1}{2}(z(\\tau_A)+z(\\tau_B)), \\quad D = z(\\tau_B)-z(\\tau_A), \\quad z(\\tau) = L + D\\frac{\\tau-\\bar\\tau}{\\Delta\\tau} $$',
        '',
        'with dynamics',
        '',
        '$$ L_t = \\mu_L + \\phi_L(L_{t-1}-\\mu_L) + \\sigma_L\\varepsilon^L_t $$',
        '$$ D_t = \\mu_D + \\phi_D(D_{t-1}-\\mu_D) + \\Gamma(L_t-L_{t-1}) + \\sigma_D\\varepsilon^D_t $$',
        '',
        'where $(\\varepsilon^L,\\varepsilon^D)$ is a standardised bivariate Student-t: the framework supplies',
        'the correlated Gaussians and ONE $\\chi^2(\\nu)$ per step is shared by both factors, so the tails are',
        'jointly heavy rather than independently so.',
        '',
        "The recursions are calibrated per business day and aggregated exactly to a row of $f$ of the job's",
        'business days (`utils.trading_clock`), $\\phi_f=\\phi^f$ and $\\sigma_f=\\sigma\\sqrt{(1-\\phi_f^2)/(1-\\phi^2)}$,',
        'a weekend or holiday row holding; $\\Gamma$ is not rescaled. Construction checks',
        '$0\\le\\phi<1$, $\\nu>2$ and $\\sigma>0$.',
        '',
        '- **Phi_L, Mu_L, Sigma_L**: level AR(1) coefficient, mean and innovation std.',
        '- **Phi_D, Mu_D, Sigma_D**: the same for the shape.',
        "- **Gamma**: shape loading on the same step's level change.",
        '- **Nu**: Student-t degrees of freedom, shared by both factors.',
        '- **Reference_Tenors**: the two tenors (years) L and D are defined at.',
        '',
        '[QuadraticCarryCurveCalibration](../calibration/energy_pricing.md#quadraticcarrycurvecalibration)',
        'estimates the block.',
        ])

    factor_types = ('ForwardRate',)
    fields = [
        F('Phi_L', 'Float', default=0.0, description='AR(1) coefficient of the carry level'),
        F('Mu_L', 'Float', default=0.0, description='Long-run mean of the carry level'),
        F('Sigma_L', 'Float', default=0.0,
          description='Innovation standard deviation of the carry level'),
        F('Phi_D', 'Float', default=0.0, description='AR(1) coefficient of the carry shape'),
        F('Mu_D', 'Float', default=0.0, description='Long-run mean of the carry shape'),
        F('Sigma_D', 'Float', default=0.0,
          description='Innovation standard deviation of the carry shape'),
        F('Gamma', 'Float', default=0.0,
          description='Loading of the carry shape on the same step\'s change in the level'),
        F('Nu', 'Float', default=5.0,
          description='Student-t degrees of freedom (> 2), shared by both factors'),
        F('Reference_Tenors', 'Container', default=[0.5, 1.0],
          description='The two tenors (in years) the level and shape are defined at - z(tau_A) '
                      'and z(tau_B) - stamped from the archive column sub-keys')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super().__init__(factor, param)
        # 0 <= phi < 1 rather than |phi| < 1: neither carry factor is anti-persistent
        assert (0.0 <= param['Phi_L'] < 1.0 and 0.0 <= param['Phi_D'] < 1.0 and param['Nu'] > 2.0
                and param['Sigma_L'] > 0.0 and param['Sigma_D'] > 0.0), \
            f'QuadraticCarryCurveModel invalid params: {param}'

    @staticmethod
    def num_factors():
        return 2

    @property
    def correlation_name(self):
        return 'QuadraticCarryCurveProcess', [('L',), ('D',)]

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Age the factor's dated knots onto the sim grid, rescale the recursions to it, and
        recover the initial (L, D) from the initial curve.

        `k[t]` is the knot's shape coordinate (tau - taubar)/dtau at row t, so a published row is
        `L + D*k[t]` - one expression covering interpolation between the knots and extrapolation
        past a knot the simulation has passed (tau < 0, a perfectly good value of an affine
        function, and what keeps the read exact for live query dates).

        The per-step AR coefficients are anchored at `time_grid_years[0]`, so the step lengths are
        right under both outer mode and a fork. The (L, D) recovery is a matmul by a constant 2x2,
        so d(published curve)/d(market curve) flows without a solve; `tensor` stays unreshaped so
        inner MC can pass `(2, B)`.
        """
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        knots = np.asarray(self.factor.get_tenor(), dtype=np.float64)
        if knots.size != 2:
            raise ValueError(
                f'QuadraticCarryCurveModel needs exactly 2 curve knots holding the average carry '
                f'z(tau) = c + a*tau (they identify the quadratic and must BRACKET the tenors the '
                f'book prices); the factor declares {knots.size}.')

        tau_a, tau_b = (float(x) for x in self.param['Reference_Tenors'])
        excel_offset = (ref_date - utils.excel_offset).days
        tau = (knots.reshape(1, -1) - (time_grid.scen_time_grid + excel_offset).reshape(-1, 1)
               ) / utils.DayCount.DAYS_IN_YEAR                                        # (T, 2) ageing knots
        k = (tau - 0.5 * (tau_a + tau_b)) / (tau_b - tau_a)                  # (T, 2) shape coords
        self.k = shared.one.new_tensor(k)
        # z(0) = L + D*(0 - taubar)/dtau: the FRONT carry. Published per (step, path) as
        # (key, 'z0') for a spot whose Carry_Drift consumes it as its own log-drift rate.
        self.z0_coeff = -0.5 * (tau_a + tau_b) / (tau_b - tau_a)

        # Exact stationary AR(1) aggregation to a row of f market days.
        f = utils.trading_clock(ref_date, time_grid, shared.business_day)[1]

        def _ar(phi, sigma):
            phi_f = phi ** f
            return (shared.one.new_tensor(phi_f),
                    shared.one.new_tensor(sigma * np.sqrt((1.0 - phi_f * phi_f) / (1.0 - phi * phi))))

        self.phi_L, self.sig_L = _ar(float(self.param['Phi_L']), float(self.param['Sigma_L']))
        self.phi_D, self.sig_D = _ar(float(self.param['Phi_D']), float(self.param['Sigma_D']))
        self.mu_L = float(self.param['Mu_L'])
        self.mu_D = float(self.param['Mu_D'])
        self.gamma = float(self.param['Gamma'])
        self.nu = float(self.param['Nu'])

        # (L, D) from the initial curve: z = M @ (L, D) with M = [[1, k], ...] at row 0.
        self.z0 = tensor
        self.state0 = shared.one.new_tensor(
            np.linalg.inv(np.column_stack([np.ones(2), k[0]]))) @ tensor

    def generate(self, shared_mem):
        """Simulate the two carry factors and publish the curve they imply; Z is (2, T, B) outer
        and (2, T, B, B2) inner.

        One loop covers both modes - every expression broadcasts, and only the initial state
        needs the mode: a `(2,)` calibrated pair against a `(2, B)` fork vector whose column
        lands on the MIDDLE axis and spreads across the B2 fan-out.
        """
        Z = shared_mem.t_random_numbers[self.z_offset:self.z_offset + 2, :self.scenario_horizon]
        inner = Z.ndim == 4
        T, batch = Z.shape[1], Z.shape[2:]
        # one chi2 per (step, path), SHARED by the two factors, so the innovation pair is an
        # elliptical bivariate t; the sqrt((nu-2)/W) rescale makes sigma its realised std
        W = torch.distributions.Chi2(
            shared_mem.one.new_tensor(self.nu)).sample(Z.shape[1:]).clamp_min(1.0e-6)
        eps = Z * torch.sqrt((self.nu - 2.0) / W)                            # (2, T, ...batch)
        k = self.k.reshape(T, 2, *([1] * len(batch)))
        out = torch.empty((T, 2, *batch), device=Z.device, dtype=Z.dtype)
        # `align_rank` rather than one `unsqueeze`: the initial curve is `(2,)` calibrated and
        # `(2, B)` per path, and the per-path one arrives in BOTH modes
        out[0] = self.align_rank(self.z0, 1 + len(batch)).expand(2, *batch)
        state = self.state0.unsqueeze(-1) if inner else self.state0
        L, D = state[0], state[1]
        front = torch.empty((T, *batch), device=Z.device, dtype=Z.dtype)
        front[0] = torch.broadcast_to(L + self.z0_coeff * D, batch)
        for t in range(1, T):
            L_next = self.mu_L + self.phi_L[t] * (L - self.mu_L) + self.sig_L[t] * eps[0, t]
            D = (self.mu_D + self.phi_D[t] * (D - self.mu_D) + self.gamma * (L_next - L)
                 + self.sig_D[t] * eps[1, t])
            L = L_next
            out[t] = L + D * k[t]
            front[t] = L + self.z0_coeff * D
        # ATTACHED, not detached: a Carry_Drift spot consumes this as dynamics, so its path's
        # gradient in the market carry curve flows through here. front[t] is what step t->t+1 uses
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'z0')] = front.unsqueeze(1)
        return out

    def reseed_from_path(self, simulated, shared_mem):
        """Observed-path replay: the curve IS the state, so the only republication owed is the
        derived front carry `(key, 'z0')` a Carry_Drift spot consumes - recomputed per row from
        the SUBSTITUTED curve by `precalculate`'s own affine inversion, in topological order
        before the spot's reseed."""
        z = simulated.detach()                                       # (T, 2, ...batch)
        k = self.k.reshape(self.k.shape[0], 2, *([1] * (z.dim() - 2)))
        D = (z[:, 1] - z[:, 0]) / (k[:, 1] - k[:, 0])
        L = z[:, 0] - D * k[:, 0]
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'z0')] = (
            L + self.z0_coeff * D).unsqueeze(1)


class QuadraticCarryCurveCalibration(object):
    """Calibration of QuadraticCarryCurveModel from two archive columns of the average carry to
    maturity, `ForwardRate.<name>,<tau>` at the two reference tenors - whose sub-keys ARE the
    `Reference_Tenors` the fit stamps, so the state definition cannot drift from the data it
    was identified on.

    `L` and `D` are the two columns' mean and difference; the level is fitted as an AR(1)-t and
    the shape as an ARX(1)-t on the same step's dL, jointly and with ONE nu (`arx1_t_mle`),
    because the model shares one chi2 draw between them. `delta` is the pair of standardised
    residuals; `correlation` is the 2x2 identity, each column mapping 1-1 to a primitive factor.

    `Nu_Min` is a MODELLING choice and not a guard rail: it decides how much weight the
    likelihood puts on the tail, and the tail is where the level/shape coupling lives. Gamma and
    the residual correlation rho are collinear - they enter Cov(dL, dD) as
    Gamma*sigma_L^2 + rho*sigma_L*sigma_D, one equation in two unknowns - so only their sum is
    identified. Both ends are stamped consistently, so the simulated coupling is the observed one
    wherever the fit lands. The default 3.0 is the lowest nu whose innovation variance exists."""
    documentation_calibration = ('Energy Pricing', [
        'Estimates `QuadraticCarryCurveModel`, the level/shape AR(1) pair of a commodity carry curve, by',
        'joint Student-t maximum likelihood [@bollerslev1987].',
        '',
        '**Data.** Exactly two `ForwardRate.<Name>,<tau>` columns of the average carry to maturity',
        '$z(\\tau)$ (anything else is refused), sorted by $\\tau$, rows missing either dropped:',
        '$L_t=\\tfrac12(z_t(\\tau_A)+z_t(\\tau_B))$ and $D_t=z_t(\\tau_B)-z_t(\\tau_A)$.',
        '',
        '**Estimator.**',
        '',
        '$$L_t=\\mu_L+\\phi_L(L_{t-1}-\\mu_L)+\\sigma_Le^L_t$$',
        '$$D_t=\\mu_D+\\phi_D(D_{t-1}-\\mu_D)+\\Gamma(L_t-L_{t-1})+\\sigma_De^D_t$$',
        '',
        'with $e^L$, $e^D$ standardised Student-t sharing one $\\nu\\in$ [`Nu_Min`, `Nu_Max`] and',
        '$\\phi\\in(-0.9999,\\,0.9999)$. All parameters are fitted together by L-BFGS-B from an ordinary',
        'least-squares start ($\\nu$ starts at 6 within its bounds; `maxiter` 4000, `ftol` 1e-14, `gtol`',
        '1e-10). Asymptotic standard errors come from a central-difference Hessian and are logged (the',
        'distance of $\\phi_L$ from a unit root, the t-statistic of $\\Gamma$), not written.',
        '',
        'The likelihood is the PRODUCT of the two univariate t densities, a composite likelihood that',
        'ignores the dependence between $e^L$ and $e^D$; the process draws the pair as an elliptical',
        'bivariate t (one shared $\\chi^2$). The effect on $\\nu$ is unmeasured.',
        '',
        'With `Location_Window` $>0$ (and shorter than the sample), $\\phi_L$ and $\\mu_L$ are refitted by the',
        'same likelihood on the trailing window alone; $\\sigma_L$, $\\nu$, the shape equation and the',
        'residuals keep the full window.',
        '',
        '**Writes.** `Phi_L`, `Mu_L`, `Sigma_L`, `Phi_D`, `Mu_D`, `Sigma_D`, `Gamma`, `Nu`,',
        '`Reference_Tenors` $=[\\tau_A,\\tau_B]$ from the column sub-keys.',
        '`correlation` is $I_2$ and `delta` the standardised residuals, columns `<name>,L` and `<name>,D`.',
        '',
        '**Tuning.**',
        '',
        '| Field | Default | Role |',
        '|---|---|---|',
        '| `Nu_Min` | 3.0 | Floor on $\\nu$, the lowest with a finite innovation variance |',
        '| `Nu_Max` | 50.0 | Ceiling on $\\nu$ |',
        '| `Location_Window` | 0 | Rows of the trailing refit of $(\\phi_L,\\mu_L)$; 0 is off |',
        '',
        '**Limitations.**',
        '',
        '- $\\Gamma$ and the residual correlation $\\rho(e^L,e^D)$ enter the one-step $\\mathrm{Cov}(\\Delta L,\\Delta D)$ as one sum,',
        '  $\\Gamma\\sigma_L^2+\\rho\\,\\sigma_L\\sigma_D$, so only the sum is identified. The residual correlation',
        '  reaches the simulation through `Correlations`, which drops it when it is at or below',
        "  `correlation_cuttoff` (default 0.2); the simulated coupling is then $\\Gamma$'s alone.",
        '- The fit admits $\\phi<0$ while the process requires $0\\le\\phi<1$; a negative fit aborts the run',
        '  ([Skips and refusals](general.md#skips-and-refusals)).',
        ])
    model_type = 'QuadraticCarryCurveModel'
    fields = [
        F('Nu_Min', 'Float', default=3.0,
          description='Floor on the shared degrees of freedom - 3.0 is the lowest value whose '
                      'innovation variance exists, and it sets how much weight the fit puts on '
                      'the tail where the level/shape coupling lives'),
        F('Nu_Max', 'Float', default=50.0, description='Ceiling on the same fit'),
        F('Location_Window', 'Integer', default=0,
          description='When > 0, the LEVEL location (Mu_L, Phi_L) is refitted on this many '
                      'trailing rows while scale, tails and the shape equation keep the full '
                      'window - the carry level is the fast-moving component (a stale mean '
                      'forecasts worse than a random walk) while its scale and nu want the '
                      'longer sample. 0 = single-window legacy fit')
    ]

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 2

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        nu_bounds = (float(self.param.get('Nu_Min', 3.0)), float(self.param.get('Nu_Max', 50.0)))
        if len(data_frame.columns) != 2:
            raise ValueError(
                f'QuadraticCarryCurveCalibration needs exactly two average-carry columns '
                f'`ForwardRate.<name>,<tau>`; got {list(data_frame.columns)}.')
        cols = sorted(data_frame.columns, key=lambda c: float(c.split(',', 1)[1]))
        tenors = [float(c.split(',', 1)[1]) for c in cols]
        joint = data_frame[cols].astype(np.float64).dropna()
        z_a, z_b = joint[cols[0]].values, joint[cols[1]].values
        L, D = 0.5 * (z_a + z_b), z_b - z_a

        (fit_L, fit_D), nu, se = arx1_t_mle([(L, None), (D, np.diff(L))], nu_bounds=nu_bounds)
        phi_L, mu_L, sigma_L, res_L = fit_L.phi, fit_L.mu, fit_L.sigma, fit_L.resid
        phi_D, mu_D, sigma_D, gamma, res_D = fit_D.phi, fit_D.mu, fit_D.sigma, fit_D.gamma, fit_D.resid
        loc_window = int(self.param.get('Location_Window', 0))
        if 0 < loc_window < len(L):
            (fit_Lt,), nu_t, se_t = arx1_t_mle([(L[-loc_window:], None)], nu_bounds=nu_bounds)
            logging.info('carry level location from trailing %d rows: mu_L %.5f -> %.5f, '
                         'phi_L %.4f -> %.4f (scale/tails keep the full window)',
                         loc_window, mu_L, fit_Lt.mu, phi_L, fit_Lt.phi)
            phi_L, mu_L = fit_Lt.phi, fit_Lt.mu
        logging.info(
            'carry curve (L, D)-t fit: phi_L=%.4f (%.2f se from a unit root) mu_L=%.5f '
            'sigma_L=%.6f | phi_D=%.4f mu_D=%.6f sigma_D=%.6f gamma=%+.4f (t=%.1f) | nu=%.2f',
            phi_L, (1.0 - phi_L) / se['phi'][0], mu_L, sigma_L, phi_D, mu_D, sigma_D,
            gamma, gamma / se['gamma'][1], nu)

        param = {
            'Phi_L': phi_L, 'Mu_L': mu_L, 'Sigma_L': sigma_L,
            'Phi_D': phi_D, 'Mu_D': mu_D, 'Sigma_D': sigma_D,
            'Gamma': gamma, 'Nu': nu, 'Reference_Tenors': tenors,
        }
        archive_name = cols[0].split(',', 1)[0]
        delta = pd.DataFrame({f'{archive_name},L': res_L, f'{archive_name},D': res_D},
                             index=start_of_return(joint.index[1:], joint.index))
        return utils.CalibrationInfo(param, np.eye(2).tolist(), delta)


class ChainedBasisModel(StochasticProcess):
    """A basis on a CLOSED chain: the `Chained_Basis` declarations walk back to their start (the
    AM/PM session pair is the 2-cycle). An open link riding another factor's finished path is
    `BasisLinkedSpotModel`, not this class. This factor draws as a BRIDGE between consecutive
    observations of its declared link's finished path:

        b(t) = P(t) + w*(P(t+1) - P(t)) + premium + sigma*Z(t)

    The source is the declared `Chained_Basis` and nothing else, and it must have generated first
    (the read fails loud, naming both, when it has not). The loop's other members generate
    earlier in the positional order, so the bridge is the acyclic spelling of the closed chain -
    reproducing both declared links and the lag-1 news channel, which same-row correlation cannot.

    MEMORYLESS given the source path, so there is no sequential loop, no extra fork seed and no
    replay recursion: row 0 is the declared `Spot`, a fork's row 0 the forked value
    `precalculate` is handed, and the burn-in's terminal carry rides the generic seam. Rows draw
    vectorised; the last bracketed row is decided by source-bracket availability.

    The block declares the two LINK residuals and the source's DAILY step std - the three
    measured objects of the chain - and the bridge derives

        w = 1/2 + (sig_ID^2 - sig_ON^2) / (2*sig_D^2),   sigma^2 = sig_ID^2 - w^2*sig_D^2

    which reproduce all three at the source's own scale. The independence recomposition is the
    rho(ID,ON) = 0 special case, and mis-sizes both links wherever the half-steps are correlated.
    An infeasible triple (sigma^2 <= 0, or w outside (0,1)) raises at precalculate.

    JSON config: `Link_ID_Sigma` / `Link_ON_Sigma` (chain-link residual stds), `Link_Daily_Sigma`
    (the source's daily step std on the same window), `Next_Print_Loading` /
    `Next_Self_Loading` / `Next_Const` (the source's next own-session value as
    a*print + c*source + k, what `print_seed` publishes), `Bridge_Premium`."""

    documentation = ('Asset Pricing', [
        'A basis on a CLOSED chain (the `Chained_Basis` declarations walk back to their start; the AM/PM',
        'session pair is the 2-cycle), drawn under the historical measure as a bridge between consecutive',
        "observations $P_t$, $P_{t+1}$ of its declared source's finished path:",
        '',
        '$$ b_t = P_t + w\\,(P_{t+1} - P_t) + \\text{premium} + \\sigma Z_t $$',
        '',
        "$w$ and $\\sigma$ are derived from the two chain-link residual stds and the source's daily step std,",
        'so that all three are reproduced:',
        '',
        '$$ w=\\frac12+\\frac{\\sigma_{ID}^2-\\sigma_{ON}^2}{2\\sigma_D^2},\\qquad \\sigma^2=\\sigma_{ID}^2-w^2\\sigma_D^2 $$',
        '',
        'The half-steps are anti-correlated in the data, so the $\\rho=0$ recomposition is not used. An',
        'infeasible triple ($w$ outside $(0,1)$ or $\\sigma^2\\le0$) is refused when the process',
        'precalculates. Past the last row its source brackets, the basis draws $P_t+\\text{premium}+\\sigma_{ID}Z_t$.',
        "$t+1$ is the next market row, the job's business days counted by `utils.trading_clock`, and a",
        "weekend or holiday row holds the last market row's value, **Not gated**.",
        'The bridge is the acyclic spelling of the closed chain, reproducing the declared links and the',
        "lag-1 news channel by construction. An open link riding another factor's path is the",
        'linked-parent family (`BasisLinkedSpotModel`), not this class.',
        '',
        '- **Link_ID_Sigma, Link_ON_Sigma**: the chain-link residual stds $\\sigma_{ID}$, $\\sigma_{ON}$',
        "- **Link_Daily_Sigma**: the source's daily step std $\\sigma_D$ on the same window",
        '- **Next_Print_Loading / Next_Self_Loading / Next_Const**: the calibrated cross-day',
        "  carry-through of this print into the source's next own-session value",
        '- **Bridge_Premium**: mean offset net of the bridge',
        '',
        '[ChainedBasisCalibration](../calibration/observed_basis.md#chainedbasiscalibration) estimates the',
        'block.',
        ])

    factor_types = ('ObservedBasis',)
    fields = [
        F('Link_ID_Sigma', 'Float', default=0.0,
          description='Residual std of the intraday link (source(t) to this(t)), $/oz - the '
                      'bridge weight and residual derive from the two links'),
        F('Link_ON_Sigma', 'Float', default=0.0,
          description='Residual std of the overnight link (this(t) to source(t+1)), $/oz'),
        F('Link_Daily_Sigma', 'Float', default=0.0,
          description='Daily step residual std of the chain source on the same window, $/oz '
                      '- closes the bridge identities at the source\'s own scale'),
        F('Bridge_Premium', 'Float', default=0.0,
          description='Mean offset net of the bridge, $/oz'),
        F('Next_Print_Loading', 'Float', default=1.0,
          description='Loading of THIS print in the source\'s next own-session value - the '
                      'cross-day carry-through `print_seed` publishes. Defaults reproduce the '
                      'unit-loading law (print less premium)'),
        F('Next_Self_Loading', 'Float', default=0.0,
          description='Loading of the source\'s own current value in its next own-session '
                      'value'),
        F('Next_Const', 'Float', default=None,
          description='Intercept of the source\'s next own-session value, $/oz, null being the '
                      'unit-loading law\'s minus the bridge premium')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super().__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    @property
    def correlation_name(self):
        return 'ChainedBasisProcess', [()]

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        """The bridge source is the declared `Chained_Basis` — the WHOLE contract, no naming
        convention: a chain can run basis to basis (to basis…) and may or may not close a
        loop; this factor reads only its own declared link. The name resolves to whichever
        factor type carries it in the universe — a basis, or a composable primary for the Log
        bridge — loud when absent, unresolvable or ambiguous."""
        name = (self.factor.param or {}).get('Chained_Basis') if self.factor else None
        if not name:
            raise Exception(f'ChainedBasisModel {utils.check_tuple_name(factor)}: the factor '
                            f'block declares no Chained_Basis - the source is the declared '
                            f'link, never a naming convention')
        if int((self.factor.param or {}).get('Chained_Lag', 0)):
            raise Exception(f'ChainedBasisModel {utils.check_tuple_name(factor)}: a bridge reads '
                            f'its link on the SAME row - a lagged link is the chain\'s day '
                            f'boundary and rides its own law, never a bridge')
        tup = utils.check_rate_name(name)
        types = [t for t in ('ObservedBasis',) + utils.BASIS_COMPOSABLE_TYPES
                 if utils.Factor(t, tup) in all_factors]
        if len(types) != 1:
            raise Exception(f'ChainedBasisModel {utils.check_tuple_name(factor)}: Chained_Basis '
                            f'{name!r} must resolve under exactly one factor type in the '
                            f'universe, found {types}')
        self.source_key = utils.Factor(types[0], tup)

    def print_seed(self, factor_key, state, t):
        """Condition the declared SOURCE's first step on this chain's own session print in
        `state`, per path — at the CALIBRATED carry-through, not by fiat: the source's next
        own-session value is `Next_Print_Loading·print + Next_Self_Loading·source + Next_Const`
        (the measured partial inheritance of a level-walk + leash gap). Published as the
        print-plus-const half and the self loading; the source composes its own value in
        (see `BasisLinkedSpotModel._chain_shift`). Defaults reproduce the unit-loading law
        (print less premium). Only a basis source consumes these keys — a composable primary
        source (the Log bridge) reads nothing under them."""
        p = declared_defaults(type(self), self.param)
        b = state[factor_key][t]
        a = float(p['Next_Print_Loading'])
        k = -float(p['Bridge_Premium']) if p['Next_Const'] is None else float(p['Next_Const'])
        c = float(p['Next_Self_Loading'])
        target = a * b + k + (c * state[self.source_key][t] if c else 0.0)
        return {(self.source_key, 'partner_print'): target.reshape(-1)}

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        p = self.param
        self.premium = float(p.get('Bridge_Premium', 0.0))
        sig_id, sig_on = float(p['Link_ID_Sigma']), float(p['Link_ON_Sigma'])
        sig_d = float(p['Link_Daily_Sigma'])
        assert sig_id > 0.0 and sig_on > 0.0 and sig_d > 0.0, \
            f'ChainedBasisModel needs all three link sigmas > 0: {p}'
        self.w = 0.5 + (sig_id * sig_id - sig_on * sig_on) / (2.0 * sig_d * sig_d)
        s2 = sig_id * sig_id - self.w * self.w * sig_d * sig_d
        assert 0.0 < self.w < 1.0 and s2 > 0.0, \
            f'ChainedBasisModel: infeasible link triple (w={self.w:.4f}, sigma^2={s2:.4f}): {p}'
        self.sigma = np.sqrt(s2)
        self.sigma_half = sig_id
        self.next, last = utils.market_rows(utils.trading_clock(ref_date, time_grid, shared.business_day)[1])
        self.last = torch.as_tensor(last, device=shared.one.device)
        self.b0 = tensor

    def generate(self, shared_mem):
        """Vectorised bridge off the source's finished path; Z is (T, B) outer, (T, B, B2)
        inner and every expression broadcasts. A market row brackets the source's move to the next
        market row, source rows beyond this factor's grid keeping the bridge alive to the shared
        cutoff; past the source's own end the forward half draws alone; a weekend or holiday row
        holds the last market row's."""
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        T, batch = Z.shape[0], Z.shape[1:]
        inner = Z.ndim == 3
        P = shared_mem.t_Scenario_Buffer.get(self.source_key)
        if P is None:
            raise Exception(
                f'ChainedBasisModel {utils.check_tuple_name(self.factor_key)}: chained source '
                f'{utils.check_tuple_name(self.source_key)} has not generated - the declared '
                f'link must be simulated before this factor')
        inside, ahead = utils.bracket_rows(self.next, P)
        out = torch.where(inside.view((-1,) + (1,) * len(batch)),
                          P[:T] + self.w * (ahead - P[:T]) + self.premium + self.sigma * Z,
                          P[:T] + self.premium + self.sigma_half * Z)
        out[0] = self.b0.unsqueeze(-1).expand(batch) if inner else self.b0.expand(batch)
        return out[self.last]


class FixingBridgeModel(StochasticProcess):
    """An intraday fixing bridged between consecutive observations of its parent price - the
    linked-parent family (an OPEN link, so no `Chained_Basis`: the parent's law never reads this
    factor back). The factor is the level basis (fixing - parent) whose composed name IS the
    fixing; the law, in the parent's log space:

        log B(t) = log P(t) + W*(log P(t+1) - log P(t)) + premium + sigma_t*Z(t)
        sigma_t^2 = W(1-W)*h_t       h_t from the parent's published garch_log_h

    The BRACKET PLACEMENT is the point: it is what makes
    Var(P(t+1) | P(t), fixing(t)) = (1-W)*h exist in the simulated world at all. An independent
    draw of the same marginal scores zero on that conditional, and a solver cannot infer
    structure the world does not contain.

    MEMORYLESS given the parent path: no loop, no extra fork seed, no replay recursion. A market
    row brackets the parent's move to the next market row and a weekend or holiday row holds the
    last one's, the parent's clock; past the parent's grid the forward intraday half draws alone.
    Exact only where no row spans two market days - a coarser grid is refused loud, the bound GARCH
    replay enforces.

    JSON config: `Bridge_Weight` (the fixing's intraday share of the day's variance, in (0, 1)),
    `Bridge_Premium` (mean log(fixing/parent) net of the bridge)."""

    documentation = ('Asset Pricing', [
        'An intraday fixing bridged [@glasserman2003] between consecutive observations of its parent price',
        '$P$, under the historical measure (the linked-parent family: an open link, unlike the closed-chain',
        '`ChainedBasisModel`):',
        '',
        '$$ \\log B_t = \\log P_t + W(\\log P_{t+1} - \\log P_t) + \\text{premium} + \\sigma_t Z_t, \\quad \\sigma_t^2 = W(1-W)h_t $$',
        '',
        "published as the level basis $B_t-P_t$ whose composed name is the fixing. $h_t$ is the parent's",
        'GARCH conditional variance per market day (the parent must publish it, as `GARCHSpotModel` does)',
        "and $t+1$ the next market row, the job's business days counted by `utils.trading_clock`; a weekend",
        "or holiday row holds the last market row's fixing. The bracket placement makes the",
        'conditional-variance reduction of the next parent observation given the fixing exist in the',
        'simulated world. A simulation grid coarser than one market day is refused; past the last row',
        'the parent brackets, the fixing draws the forward intraday half alone,',
        '$\\log B_t=\\log P_t+\\text{premium}+\\sqrt{Wh_t}\\,Z_t$, on a parent held at its last row where',
        'its path ends before the fixing\'s grid. Held by',
        '`tests/test_chained_basis.py::test_a_garch_spot_holds_across_a_weekend_and_steps_its_market_days`',
        'and `::test_a_fixing_outliving_its_spot_s_path_holds_the_spot_s_last_row`.',
        '',
        "- **Bridge_Weight**: $W$, the intraday share of the day's variance, in $(0,1)$",
        '- **Bridge_Premium**: mean log offset net of the bridge',
        '',
        '[FixingBridgeCalibration](../calibration/observed_basis.md#fixingbridgecalibration) estimates the',
        'weight and the premium.',
        ])

    factor_types = ('ObservedBasis',)
    fields = [
        F('Bridge_Weight', 'Float', default=0.0,
          description='Intraday share of the day\'s variance - the bridge weight'),
        F('Bridge_Premium', 'Float', default=0.0,
          description='Mean log(fixing/parent) net of the bridge')
    ]

    def __init__(self, factor, param, implied_factor=None):
        super().__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    @property
    def correlation_name(self):
        return 'FixingBridgeProcess', [()]

    def basis_decay(self):
        """MEMORYLESS: a future fixing's basis does not remember today's, so the projection is
        (0, 0) — the level decays to zero within a step. The dropped mean offset is the bridge
        premium, negligible by this law's own contract (a per-step log offset)."""
        return 0.0, 0.0

    def print_seed(self, factor_key, state, t):
        """Condition the PARENT's first step on the session print carried in `state`, per path -
        the bridge law's own unit loading, E[log P(t+1)/P(t) | print] = log(print/P(t)) - premium.
        Mean shift only. Any start whose state contains the print conditions on it; the full sim
        has the coupling by construction. The parent is upstream in topological order, so this
        relies on the caller publishing every seed before any generate."""
        P = state[self.linked_key][t]
        b = state[factor_key][t]
        g = ((P + b).clamp_min(1.0e-30) / P.clamp_min(1.0e-30)).log()
        return {(self.linked_key, 'print_drift'):
                (g - float(self.param.get('Bridge_Premium', 0.0))).reshape(-1)}

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        """The parent price: the name minus its last period - the open-link family's convention
        (a declared link is the chained class's contract)."""
        parent = factor.name[:-1]
        types = [t for t in utils.BASIS_COMPOSABLE_TYPES if utils.Factor(t, parent) in all_factors]
        if len(types) != 1:
            raise Exception('FixingBridgeModel {0}: parent {1} must resolve under exactly one '
                            'composable spot type, found {2}'.format(
                                utils.check_tuple_name(factor), '.'.join(parent), types))
        self.linked_key = utils.Factor(types[0], parent)

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        p = self.param
        self.w = float(p['Bridge_Weight'])
        assert 0.0 < self.w < 1.0, f'FixingBridgeModel needs Bridge_Weight in (0,1): {p}'
        self.premium = float(p.get('Bridge_Premium', 0.0))
        f = utils.trading_clock(ref_date, time_grid, shared.business_day)[1]
        if np.any(f > 1.0):
            raise ValueError('FixingBridgeModel: the bridge needs a grid no coarser than the '
                             'market day - h is not the interval variance across several '
                             '(the same bound GARCH replay enforces)')
        # a parent outliving this grid brackets its last market row against the parent's next row
        self.next, last = utils.market_rows(f)
        self.last = torch.as_tensor(last, device=shared.one.device)
        self.b0 = tensor

    def generate(self, shared_mem):
        """Vectorised bridge off the parent's finished path, held at its last row out to this grid;
        Z is (T, B) outer, (T, B, B2) inner. A market row brackets the parent's move to the next
        market row; one the parent does not reach draws the forward intraday half alone; a weekend or
        holiday row holds the last market row's."""
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        T, batch = Z.shape[0], Z.shape[1:]
        inner = Z.ndim == 3
        P = shared_mem.t_Scenario_Buffer[self.linked_key]
        h = utils.hold_last(shared_mem.t_Scenario_Buffer[(self.linked_key, 'garch_log_h')].squeeze(1), T)[:T].exp()
        inside, ahead = utils.bracket_rows(self.next, P)
        P = utils.hold_last(P, T)
        log_p, lp_next = P[:T].clamp_min(1.0e-30).log(), ahead.clamp_min(1.0e-30).log()
        log_b = torch.where(
            inside.view((-1,) + (1,) * len(batch)),
            log_p + self.w * (lp_next - log_p) + self.premium + (self.w * (1.0 - self.w) * h).sqrt() * Z,
            log_p + self.premium + (self.w * h).sqrt() * Z)
        out = log_b.clamp_min(-10.0).exp() - P[:T]
        out[0] = self.b0.unsqueeze(-1).expand(batch) if inner else self.b0.expand(batch)
        return out[self.last]


class FixingBridgeCalibration(object):
    """FixingBridgeModel by pooled bracket OLS on 1-CALENDAR-day pairs - a weekend bracket has a
    different clock share, and the data reads flat W on clean pairs. Slope is `Bridge_Weight`,
    intercept `Bridge_Premium`; the variance is the model's h*f, nothing to stamp."""
    documentation_calibration = ('Observed Basis', [
        'Estimates `FixingBridgeModel`, an intraday fixing bridged between consecutive closes of its parent,',
        'by pooled ordinary least squares. Takes no tuning.',
        '',
        '**Data.** The first `ObservedBasis` column, the fixing basis $b_t$ (fixing minus parent, in price',
        "units), and the parent's column $P_t$: `CommodityPrice`, `EquityPrice` or `FxRate` of the name",
        "between the basis's type and its last period. A frame without the parent is refused. Only pairs",
        '$(t,t+1)$ one CALENDAR day apart with every value finite and $P_t+b_t>0$ enter.',
        '',
        '**Estimator.**',
        '',
        '$$\\log\\frac{P_t+b_t}{P_t}=\\text{premium}+W\\log\\frac{P_{t+1}}{P_t}+e_t$$',
        '',
        "Under a Brownian bridge [@glasserman2003] between the two closes, $W$ is the fixing's share of the",
        "day's variance.",
        '',
        '**Writes.** `Bridge_Weight` $=\\hat W$, `Bridge_Premium` $=$ the intercept. `delta` is',
        '$e_t/\\mathrm{sd}(e)$ dated $t$; `correlation` is `[[1.0]]`. $\\hat W$, the',
        'intercept, the pair count and $\\mathrm{sd}(e)$ are logged.',
        '',
        '**Limitations.**',
        '',
        '- $\\hat W$ is not checked: a value outside $(0,1)$ is written and refused only when the process',
        '  precalculates.',
        '- Weekend and holiday brackets are excluded from the fit; the simulation applies the same $W$ to',
        '  them.',
        "- The bridge variance is not estimated: the process takes $W(1-W)h_tf$ from the parent's GARCH",
        '  variance.',
        ])
    model_type = 'FixingBridgeModel'
    fields = []

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        own_col = next(c for c in data_frame.columns if c.split('.', 1)[0] == 'ObservedBasis')
        parent = '.'.join(own_col.split(',', 1)[0].split('.')[1:-1])
        src_col = next((c for c in data_frame.columns if c.split(',', 1)[0] in
                        (f'CommodityPrice.{parent}', f'EquityPrice.{parent}',
                         f'FxRate.{parent}')), None)
        if src_col is None:
            raise ValueError(f'FixingBridgeCalibration: no parent price column for {parent!r} '
                             f'in the frame (have {list(data_frame.columns)})')
        panel = data_frame[[own_col, src_col]].astype(np.float64)
        idx = panel.index
        dd = np.diff(utils.excel_days(idx))
        b, P = panel[own_col].values, panel[src_col].values
        m = (dd == 1) & np.isfinite(b[:-1]) & np.isfinite(P[:-1]) & np.isfinite(P[1:]) \
            & (P[:-1] + b[:-1] > 0)
        y = np.log((P[:-1] + b[:-1]) / P[:-1])[m]
        x = np.log(P[1:] / P[:-1])[m]
        X = np.column_stack([np.ones(y.size), x])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        prem, w = float(beta[0]), float(beta[1])
        resid = y - X @ beta
        param = {'Bridge_Weight': w, 'Bridge_Premium': prem}
        logging.info('fixing bridge fit: W=%.3f premium=%+.6f (n=%d, resid sd %.5f)',
                     w, prem, m.sum(), resid.std())
        delta = pd.DataFrame({own_col: resid / resid.std()}, index=idx[:-1][m])
        return utils.CalibrationInfo(param, [[1.0]], delta)


class ChainedBasisCalibration(object):
    """ChainedBasisModel from the archive panel: own column plus the chain source's, found
    structurally as the other ObservedBasis column the prefix pull delivered (a chain whose link
    is not in the frame raises loud).

    Fits the two chain-link OLS residuals and the source's daily step std - the three measured
    objects the bridge is derived from - the premium net of the derived weight, and the cross-day
    carry-through regression `print_seed` publishes. `delta` is the standardized BRIDGE residual
    (b - P - w*dP), uncorrelated with the source's step by construction, so an estimated
    correlation matrix cannot double-count the news channel the bridge already carries."""
    documentation_calibration = ('Observed Basis', [
        'Estimates `ChainedBasisModel`, a basis drawn as a bridge between consecutive observations of its',
        'chain source, from three ordinary least-squares fits.',
        '',
        '**Data.** The first `ObservedBasis` column $b_t$ (this basis) and another `ObservedBasis` column',
        '$P_t$ (the chain source the framework pulled), both in price levels. A frame with no second basis',
        'column is refused, so a chain whose source is a primary price cannot be calibrated here.',
        '',
        '**Estimator.**',
        '',
        '| Quantity | Fit | Rows |',
        '|---|---|---|',
        '| $\\sigma_{ID}$ | sd of the residuals of $b_t=c+\\beta P_t$ | every row with both |',
        '| $\\sigma_{ON}$ | sd of the residuals of $P_{t+1}=c+\\beta b_t$ | calendar gap at most `Max_Session_Gap_Days` |',
        '| $\\sigma_D$ | $\\mathrm{sd}(P_{t+1}-P_t)$ | the same gap rule |',
        '',
        'The bridge $b_t=P_t+w(P_{t+1}-P_t)+\\text{premium}+\\sigma Z_t$ reproduces all three when',
        '',
        '$$w=\\frac12+\\frac{\\sigma_{ID}^2-\\sigma_{ON}^2}{2\\sigma_D^2},\\qquad \\sigma^2=\\sigma_{ID}^2-w^2\\sigma_D^2$$',
        '',
        'premium is the mean of $b_t-P_t-w(P_{t+1}-P_t)$, and a fourth regression',
        '$P_{t+1}=k+a\\,b_t+c\\,P_t$ gives the cross-day carry-through.',
        '',
        '**Writes.** `Link_ID_Sigma`, `Link_ON_Sigma`, `Link_Daily_Sigma`, `Bridge_Premium`,',
        '`Next_Print_Loading` $=a$, `Next_Self_Loading` $=c$, `Next_Const` $=k$. `delta` is the bridge',
        "residual less its mean over its sd; it is uncorrelated with the source's step by construction.",
        '`correlation` is `[[1.0]]`.',
        '',
        '**Tuning.** `Max_Session_Gap_Days`, default 4: the largest calendar gap an overnight pair may span.',
        '',
        '**Limitations.**',
        '',
        '- The identities hold for unit loadings ($b-P_t$ and $P_{t+1}-b$), while the two link regressions fit',
        '  a free slope; the difference is unmeasured.',
        '- Feasibility ($0<w<1$, $\\sigma^2>0$) is not checked here; an infeasible triple is refused when the',
        '  process precalculates.',
        ])
    model_type = 'ChainedBasisModel'
    fields = [
        F('Max_Session_Gap_Days', 'Integer', default=4,
          description='Largest calendar gap, in days, an overnight link pair may span')]

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        own_col = next(c for c in data_frame.columns if c.split('.', 1)[0] == 'ObservedBasis')
        src_col = next((c for c in data_frame.columns
                        if c != own_col and c.split('.', 1)[0] == 'ObservedBasis'), None)
        if src_col is None:
            raise ValueError(f'ChainedBasisCalibration: no chain-source basis column in the '
                             f'frame (have {list(data_frame.columns)})')

        panel = data_frame[[own_col, src_col]].astype(np.float64)
        idx = panel.index
        dd = np.diff(utils.excel_days(idx))
        max_gap = int(self.param.get('Max_Session_Gap_Days', 4))
        b, P = panel[own_col].values, panel[src_col].values

        def ols(X, y):
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            return beta, y - X @ beta

        m_id = np.isfinite(b) & np.isfinite(P)
        _, r_id = ols(np.column_stack([np.ones(m_id.sum()), P[m_id]]), b[m_id])
        m_on = (dd <= max_gap) & np.isfinite(b[:-1]) & np.isfinite(P[1:])
        _, r_on = ols(np.column_stack([np.ones(m_on.sum()), b[:-1][m_on]]), P[1:][m_on])
        sig_id, sig_on = float(r_id.std()), float(r_on.std())
        m_br = (dd <= max_gap) & np.isfinite(b[:-1]) & np.isfinite(P[:-1]) & np.isfinite(P[1:])
        step = (P[1:] - P[:-1])[m_br]
        sig_d = float(step.std())
        w = 0.5 + (sig_id ** 2 - sig_on ** 2) / (2.0 * sig_d ** 2)
        bridge = (b[:-1] - P[:-1] - w * (P[1:] - P[:-1]))[m_br]
        prem = float(bridge.mean())
        # cross-day carry-through of THIS print into the source's NEXT own-session value - the
        # partial loading `print_seed` publishes: src_next = a*print + c*src_today + k
        beta_cd, _ = ols(np.column_stack(
            [np.ones(m_br.sum()), b[:-1][m_br], P[:-1][m_br]]), P[1:][m_br])
        param = {'Link_ID_Sigma': sig_id, 'Link_ON_Sigma': sig_on, 'Link_Daily_Sigma': sig_d,
                 'Bridge_Premium': prem,
                 'Next_Print_Loading': float(beta_cd[1]),
                 'Next_Self_Loading': float(beta_cd[2]),
                 'Next_Const': float(beta_cd[0])}
        logging.info('chained bridge fit: ID $%.2f ON $%.2f daily $%.2f -> w=%.3f '
                     'premium=%+.3f | next = %.3f*print %+.3f*self %+.3f (n_id=%d n_on=%d)',
                     sig_id, sig_on, sig_d, w, prem, beta_cd[1], beta_cd[2], beta_cd[0],
                     m_id.sum(), m_on.sum())
        delta = pd.DataFrame({own_col: (bridge - prem) / bridge.std()}, index=idx[:-1][m_br])
        return utils.CalibrationInfo(param, [[1.0]], delta)


class BasisLinkedSpotModel(StochasticProcess):
    """Lagged-AR(1) basis driven by a sibling commodity-spot path and its HMM regime:

        b(t) = mu_t + a*dS(t) + phi*(b(t-1) - mu_t) + eta(t)
        eta(t) = sigma_t*sqrt((nu-2)/nu)*eps_t,    eps_t ~ t_nu

    dS is the linked spot's per-step diff and sigma_t the innovation std - regime-keyed
    sigma(s_t) off the linked spot's HMM state, or flat, or its own GARCH. The innovation is a
    framework-correlated Gaussian plus an internal Chi2(nu) draw, rescaled so sigma_t is eta's
    realised std for any nu. The linked parent is this factor's name minus its last period, and
    sim ordering follows the name-prefix chain. b(0) is the factor's `Spot`.

    mu_t and a time-varying sigma_t are the two OPTIONAL extensions, both off at their 0.0
    defaults and both deterministic recursions on the realised path, so neither consumes any
    randomness and the seeded draw order is the same on or off:

        mu_{t+1} = lam*mu_t + (1-lam)*b(t)                    `Slow_Mean_Lambda`, seed `Mu_0`
        sigma_t^2 = w_b + a_b*eta(t-1)^2 + b_b*sigma_{t-1}^2  `G_Omega/Alpha/Beta`, `Sig2_0`

    lam = 0 would make mu_t = b(t-1), so the mean switch is STRUCTURAL rather than arithmetic: at
    the default the term is absent from the expression and the loop re-executes the shipped one
    bitwise. Innovation precedence is `Sigma_By_State` > GARCH > flat `Sigma`, and the two Sigma
    forms are mutually exclusive.

    Both seeds follow the `H0` pattern - `Mu_0` is the mean the FIRST simulated step reverts to,
    `Sig2_0` the variance of the FIRST innovation - and both recursions are per-path state that
    forks with the path: `(key,'basis_mu')` and `(key,'basis_sig2')` publish what step t->t+1
    consumes, which is what `inner_fork_seed` hands an inner run as its t=0.
    The law steps once a market day, the job's business days in a row (`utils.trading_clock`), a
    weekend or holiday row holding every state.
    `reseed_from_path` runs both recursions along an observed path, holding them across a
    forward-filled row.

    JSON config: `A` (concurrent dS loading), `Phi`, `Nu`, `Sigma_By_State` or flat `Sigma`,
    `Slow_Mean_Lambda`/`Mu_0`, `G_Omega`/`G_Alpha`/`G_Beta`/`Sig2_0`."""

    documentation = ('Asset Pricing', [
        "A basis driven by its parent's path, under the historical measure. The parent (the name minus its",
        'last period, a spot or another basis) is simulated first; the basis reads its path in price levels,',
        '$\\Delta S_t$ its change over the step, and, for regime volatilities, its HMM regime path.',
        '',
        '**Linear** (`Reversion_Model` default): an AR(1) deviation from a mean $\\mu_t$,',
        '',
        '$$ b_t = \\mu_t + a\\Delta S_t + \\phi\\,(b_{t-1}-\\mu_t) + \\eta_t,\\qquad',
        '\\eta_t = \\sigma_t\\sqrt{(\\nu-2)/\\nu}\\,\\varepsilon_t,\\quad \\varepsilon_t \\sim t_\\nu $$',
        '',
        "so $\\sigma_t$ is $\\eta$'s standard deviation for any $\\nu$. $\\mu_t=0$ unless **Slow_Mean_Lambda**",
        '$\\lambda>0$, when it is an observable slow mean, $\\mu_{t+1}=\\lambda\\mu_t+(1-\\lambda)b_t$ seeded at',
        "**Mu_0**. $\\sigma_t$ is, by precedence, **Sigma_By_State** read at the parent's regime, the basis's",
        'own GARCH(1,1) $\\sigma_t^2=\\omega_b+\\alpha_b\\eta_{t-1}^2+\\beta_b\\sigma_{t-1}^2$ seeded at **Sig2_0**',
        '(when **G_Omega** $>0$ with a flat **Sigma**), or the flat **Sigma**; a block declares exactly one',
        'of **Sigma** and **Sigma_By_State**.',
        '',
        '**Band_Mixture**: a dead band of half-width $\\kappa$ around the slow mean (required) and Gaussian',
        'innovations whose scale follows a two-state Markov chain,',
        '',
        '$$ b_t = b_{t-1} + a\\Delta S_t - \\beta\\,\\mathrm{sign}(d)\\big(\\lvert d\\rvert-\\kappa\\big)^+ + \\eta_t,\\qquad d=b_{t-1}-\\mu_t $$',
        '',
        'with $\\eta_t$ normal of sd **Mix_Sigma_Quiet** or **Mix_Sigma_Stress** by state, the stress state',
        'persisting with probability **Mix_Stay_Stress**, entered with the probability that keeps',
        '**Mix_Q_Stress** stationary, and started in stress with probability **Mix_P0_Stress**. Under',
        '**G_Omega** $>0$ the two sds are relative scales $m_t$ on the GARCH(1,1) above,',
        '$\\eta_t=\\sigma_t m_t Z_t$, of unit stationary variance, $q\\,s_{\\text{stress}}^2+(1-q)\\,s_{\\text{quiet}}^2=1$',
        'with $q$ = **Mix_Q_Stress**, as the calibration writes them: the persistence is then',
        "**G_Alpha** + **G_Beta**, where other sds make it **G_Alpha** times that variance plus **G_Beta**. Held by",
        '`tests/test_chained_basis.py::test_a_band_basis_on_a_constant_garch_variance_is_the_band_with_its_sds_scaled`',
        'and `::test_the_garch_seed_sets_the_band_basis_dispersion_over_its_first_month`.',
        '',
        'The stress belief $p_t=P(\\text{stress}\\mid\\eta_1,\\dots,\\eta_t)$ is one filter step, the chain\'s move',
        'then Bayes on the two Gaussian likelihoods of $\\eta_t$ ($\\eta_t/\\sigma_t$ under GARCH). A replay',
        'filters it to draw its published stress state. Under **Reveal_Regime** Yes it is carried beside $\\mu$',
        'and $\\sigma^2$, updated on the drawn innovation of a simulated path and the realised one of a replay,',
        'from **Mix_P0_Stress** or the belief a fork or a burn-in carries over; under No nothing else computes',
        "it, and a burn-in's replay starts its filter from the drawn stress state. Held by",
        '`tests/test_basis_regime_state.py::test_the_revealed_belief_rises_on_a_large_innovation_and_decays_over_quiet_rows`',
        'and `::test_a_fork_starts_from_the_outer_path_s_belief_at_the_fork_row`.',
        '',
        'Every recursion is a deterministic function of the realised path and draws no randomness.',
        '',
        "The law steps as calibrated once a market day, the job's business days in a row counted by",
        "`utils.trading_clock` (`GARCHSpotModel`'s clock): a weekend or holiday row holds the level, $\\mu$,",
        '$\\sigma^2$ and the stress state, the parent\'s move since the last market row joining the next one,',
        "and a row of several days draws fresh Gaussians whose sum is the row's correlated draw",
        "(`utils.substep_normals`), sharing the parent's move equally among its days, the seam conditioning",
        'on the first market day. A calendar week on a daily grid is its five business days. Held by',
        '`tests/test_chained_basis.py::test_a_calendar_week_carries_its_five_business_days_and_holds_its_weekend`',
        'and `::test_a_coarse_row_walks_one_step_a_market_day`.',
        "The projection a pricer reads (`basis_decay`) is each row's pair, $\\phi$ and $\\lambda$ composed over",
        "its market days, $(1, 1)$ on a row of none, and the average-price swap composes the rows a fixing's",
        'projection spans. Held by',
        '`tests/test_chained_basis.py::test_the_average_price_swap_projects_the_basis_over_its_market_days`',
        'and `::test_a_coarse_row_walks_one_step_a_market_day`.',
        '',
        'A replay holds a row its scenario flags forward-filled (`<factor>,Filled_Rows`, its own column\'s) as',
        'one on which no market time passed: $\\mu$, $\\sigma^2$, the stress filter and the published regime',
        'hold, and the next market row is updated from the last market row\'s basis and parent as on the path',
        'without the filled rows, its regime drawn at its count of market rows, each market row one step as',
        'on a simulated path. Held by',
        '`tests/test_chained_basis.py::test_a_replay_holds_every_basis_recursion_across_a_forward_filled_row`.',
        '',
        'The hedging value net reads, before the level, the deviation $b_t-\\mu_t$ from the slow level the',
        "next step reverts to where the basis has a slow mean, $\\log\\sigma^2_t$ where it has the",
        "innovation's own GARCH, and the stress belief $p_t$ under **Reveal_Regime** Yes on a Band_Mixture",
        'basis, each off the published recursions on a simulated and a replayed path alike. Held by',
        '`tests/test_action_space_and_artifact.py::test_the_value_net_reads_the_band_deviation_the_world_declares`',
        'and `tests/test_basis_regime_state.py::test_the_revealed_belief_rises_on_a_large_innovation_and_decays_over_quiet_rows`.',
        '',
        "- **A**: the loading $a$ on the parent's concurrent move",
        '- **Phi**: the AR(1) coefficient (under Band_Mixture, an effective one used only to project the',
        "  basis's decay)",
        '- **Nu**: Student-t degrees of freedom of the Linear innovation',
        '- **Sigma_By_State** / **Sigma**: per-regime or flat innovation sd',
        '- **Slow_Mean_Lambda, Mu_0**: decay and seed of the slow mean',
        '- **G_Omega, G_Alpha, G_Beta, Sig2_0**: the own-GARCH innovation variance and its seed',
        '- **Band_Kappa, Band_Beta** and the **Mix_** fields: the Band_Mixture law',
        '- **Reveal_Regime**: Yes shows the hedging value net the Band_Mixture stress belief',
        '',
        '[BasisLinkedSpotCalibration](../calibration/observed_basis.md#basislinkedspotcalibration) estimates',
        'the block.',
        ])

    factor_types = ('ObservedBasis',)
    fields = [
        F('A', 'Float', default=0.0, description='Concurrent ΔS loading on the basis'),
        F('Phi', 'Float', default=0.0, description='AR(1) coefficient on the previous basis'),
        F('Nu', 'Float', default=5.0,
          description='Student-t degrees of freedom (basis innovation)'),
        F('Sigma_By_State', 'Container', default=[],
          description='Per-regime innovation std σ_s (indexed by linked-spot HMM state) - the '
                      'alternative to a flat Sigma'),
        F('Sigma', 'Float', default=0.0,
          description='Flat innovation std for a regime-free primary - the alternative to '
                      'Sigma_By_State'),
        F('Slow_Mean_Lambda', 'Float', default=0.0,
          description='Per-step decay of the slow observable mean the AR reverts to - 0 turns '
                      'the recursion off and the AR reverts to zero, as it always has'),
        F('Mu_0', 'Float', default=0.0,
          description='Mean the first simulated step reverts to - the slow-mean recursion\'s '
                      'seed, stamped from the end of the calibration sample'),
        F('G_Omega', 'Float', default=0.0,
          description='Variance intercept of the innovation\'s own GARCH(1,1) - > 0 turns it on, '
                      'replacing the flat Sigma or scaling the Band_Mixture sds, which are then '
                      'relative scales of unit stationary variance'),
        F('G_Alpha', 'Float', default=0.0,
          description='Weight on the last squared innovation'),
        F('G_Beta', 'Float', default=0.0,
          description='Weight on the last innovation variance'),
        F('Sig2_0', 'Float', default=0.0,
          description='Variance of the first simulated innovation - the GARCH recursion\'s seed, '
                      'stamped from the end of the calibration sample'),
        F('Reversion_Model', 'Text', default='Linear', values=['Linear', 'Band_Mixture'],
          description='Linear = the AR(1) deviation (the default, everything above). '
                      'Band_Mixture = dead-zone reversion around the slow level with 2-state '
                      'Markov mixture innovations - the Q-Q-ruled law for a physically '
                      'arbitraged spread'),
        F('Band_Kappa', 'Float', default=0.0,
          description='Half-width of the no-arbitrage dead zone around the slow level - '
                      'inside it the deviation feels no pull at all'),
        F('Band_Beta', 'Float', default=0.0,
          description='Per-step pull on the deviation beyond the band edge'),
        F('Mix_Q_Stress', 'Float', default=0.0,
          description='Stationary probability of the stress innovation state'),
        F('Mix_Sigma_Quiet', 'Float', default=0.0,
          description='Innovation std in the quiet state - when G_Omega > 0 a scale on the GARCH '
                      'sigma, the two sds of unit stationary variance'),
        F('Mix_Sigma_Stress', 'Float', default=0.0,
          description='Innovation std in the stress state - when G_Omega > 0 a scale on the GARCH '
                      'sigma, the two sds of unit stationary variance'),
        F('Mix_Stay_Stress', 'Float', default=0.0,
          description='P(stress tomorrow | stress today) - quiet persistence follows from '
                      'stationarity'),
        F('Mix_P0_Stress', 'Float', default=0.0,
          description='P(stress) at the first simulated step - the filtered posterior at the '
                      'end of the calibration sample'),
        F('Reveal_Regime', 'Text', default='No', values=['Yes', 'No'],
          description='Yes reveals the Band_Mixture stress belief to the hedging value net, before the level'),
    ]

    def __init__(self, factor, param, implied_factor=None):
        super().__init__(factor, param)

    @staticmethod
    def num_factors():
        return 1

    @property
    def correlation_name(self):
        return 'BasisLinkedSpotProcess', [()]

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        """Resolve `linked_key`, the primary spot factor this basis rides - the name minus its
        last period, ObservedBasis if that parent is itself a basis, else the one composable spot
        type it resolves under (loud if not exactly one). Here rather than in `generate` because
        the type needs all_factors; the graph stays acyclic.
        """
        parent = factor.name[:-1]
        if len(parent) > 1:
            self.linked_key = utils.Factor('ObservedBasis', parent)
        else:
            types = [t for t in utils.BASIS_COMPOSABLE_TYPES if utils.Factor(t, parent) in all_factors]
            if len(types) != 1:
                raise Exception('ObservedBasis {0}: parent {1} must resolve under exactly one composable '
                                'spot type, found {2}'.format(utils.check_tuple_name(factor), '.'.join(parent), types))
            self.linked_key = utils.Factor(types[0], parent)

    def basis_decay(self):
        """AR(1) toward the (possibly slow-moving) mean, per step: entry k the pair of the step into
        row k + 1, Phi and lambda composed over its market days, (1, 1) on a row of none, the slow
        mean's lambda 0 where that extension is off."""
        phi, lam = float(self.param['Phi']), float(self.param.get('Slow_Mean_Lambda', 0.0) or 0.0)
        pairs = []
        for n in self.clock[1:]:
            # the share of the deviation the level keeps, and the deviation's own decay
            keep, decay = 1.0, 1.0
            for _ in range(n):
                keep, decay = keep - decay * (1.0 - phi), decay * phi * (lam if lam else 1.0)
            pairs.append((keep, decay / keep))
        phis, lams = np.array(pairs).T
        return phis, (lams if lam else 0.0)

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """Precompute the OU basis parameters and the observed initial basis.

        Two innovation forms, chosen by whichever key the JSON block carries (exactly one):
        `Sigma_By_State`, regime-conditional off the primary's HMM path, or flat `Sigma`.
        `self.garch` is the third and can only be selected against a flat Sigma, so a
        regime-switching primary is unaffected by the GARCH fields being declared.
        `self.slow_mean` is the mean term's structural switch - lambda = 0 means "no mean term".

        `b0` stays on the autograd graph and unreshaped, so inner-MC mode can pass a `(B,)`
        vector of per-outer-path bases where outer mode passes `(1,)`.
        """
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        self.A = float(self.param['A'])
        self.Phi = float(self.param['Phi'])
        self.Nu = float(self.param['Nu'])
        # exactly one of Sigma_By_State / Sigma
        has_flat, has_regime = ('Sigma' in self.param), ('Sigma_By_State' in self.param)
        assert has_flat != has_regime, \
            f"BasisLinkedSpotModel needs exactly one of 'Sigma' / 'Sigma_By_State': {self.param}"
        self.sigma_by_state = (shared.one.new_tensor(np.array(self.param['Sigma_By_State'], dtype=np.float64))
                               if has_regime else None)
        self.sigma_flat = None if has_regime else shared.one.new_tensor(float(self.param['Sigma']))
        self.lam = float(self.param.get('Slow_Mean_Lambda', 0.0))
        self.g_omega = float(self.param.get('G_Omega', 0.0))
        self.g_alpha = float(self.param.get('G_Alpha', 0.0))
        self.g_beta = float(self.param.get('G_Beta', 0.0))
        self.slow_mean = self.lam != 0.0
        self.garch = self.sigma_by_state is None and self.g_omega > 0.0
        self.mu0 = shared.one.new_tensor(float(self.param.get('Mu_0', 0.0)))
        self.sig20 = shared.one.new_tensor(float(self.param.get('Sig2_0', 0.0)))
        # band+mixture reversion: a dead zone of width Band_Kappa around the slow level with
        # pull Band_Beta outside it, and Gaussian innovations whose scale is a 2-state Markov
        # mixture riding the GARCH variance when it is on - the mixture supplies the tails
        self.band = str(self.param.get('Reversion_Model', 'Linear')) == 'Band_Mixture'
        self.reveal_regime = self.band and str(self.param.get('Reveal_Regime', 'No')) == 'Yes'
        if self.band:
            assert self.slow_mean, 'Band_Mixture reversion needs Slow_Mean_Lambda > 0'
            # the mixture IS the innovation under the band, so a declared regime vector would be
            # silently ignored - the same either/or the Sigma pair gets
            assert self.sigma_by_state is None, \
                'Band_Mixture and Sigma_By_State are mutually exclusive (the mixture is the ' \
                'innovation law); declare a flat Sigma on a band basis'
            self.band_kappa = float(self.param['Band_Kappa'])
            self.band_beta = float(self.param['Band_Beta'])
            q, stay = float(self.param['Mix_Q_Stress']), float(self.param['Mix_Stay_Stress'])
            self.mix_sig2 = shared.one.new_tensor(
                [float(self.param['Mix_Sigma_Quiet']) ** 2, float(self.param['Mix_Sigma_Stress']) ** 2])
            self.mix_stay_s = stay
            self.mix_enter = q * (1.0 - stay) / (1.0 - q)          # quiet->stress, stationarity
            self.mix_q, self.p0_stress = q, float(self.param.get('Mix_P0_Stress', q))
        # per row the market days it steps, as GARCHSpotModel walks them
        self.clock = utils.trading_clock(ref_date, time_grid, shared.business_day)[1].astype(int)
        # b0 stays on the graph, unreshaped so inner MC can pass (B,)
        self.b0 = tensor

    def _chain_shift(self, shared_mem):
        """Row-1 partner-print conditioning, from STATE: a `ChainedBasisModel` partner's
        `print_seed` publishes the composed target level under
        `(self.factor_key, 'partner_print')` and row 1's mean re-anchors there instead of
        stepping blind off b(0). Stored on `self` so `_ds_linked` folds it identically in the
        forward sim and the replay.

        BAND BRANCH ONLY, refused loud otherwise: the additive `target - b(0)` shift lands the
        conditional mean on the target only where the un-conditioned row-1 mean carries b(0) at
        unit loading, which the Linear branch's `Phi*prev` does not."""
        p = shared_mem.t_Scenario_Buffer.get((self.factor_key, 'partner_print'))
        if p is None or self.scenario_horizon < 2:
            self.chain_t0_shift = None
            return
        if not self.band:
            raise ValueError(
                f'BasisLinkedSpotModel {utils.check_tuple_name(self.factor_key)}: partner-print '
                f'conditioning is defined for Reversion_Model=Band_Mixture only — the Linear '
                f'branch\'s Phi·prev mean does not carry b(0) at unit loading, so the additive '
                f'shift would mis-anchor row 1 by (1−Phi)·b(0)')
        self.chain_t0_shift = p.reshape(-1) - self.b0.reshape(-1)

    def _ds_linked(self, linked_path, t, k=None, share=1.0, since=None):
        """The concurrent-dS drive of step t, `share` of the parent's move over it on a market day
        of a row of several, from row `since` (t - 1 unless rows between held), with the row-1 seam
        conditioning folded in on the first market step, `k` counting them (t unless rows held, 0
        past a row's first day) - shared by the forward sim and the replay so the bias cannot drift
        between them."""
        ds = share * self.A * (linked_path[t] - linked_path[t - 1 if since is None else since])
        if (t if k is None else k) == 1 and self.chain_t0_shift is not None:
            s = self.chain_t0_shift
            ds = ds + (s.view(-1, 1) if ds.dim() == 2 and s.numel() > 1 else s)
        return ds

    def generate(self, shared_mem):
        """Simulate the OU basis on top of the linked primary spot path.

        The linked spot generates first, `ObservedBasis`'s `dependant_fields` making it a
        dependency the simulator topo-orders. Its path is read in PRICE LEVEL, not log space.

        One loop covers outer (T, B) and inner (T, B, B2) - every expression broadcasts, so only
        `b_init` needs the mode. The two extensions are the two `if`s inside it, and with both
        off the else arms are the shipped expression in the shipped order. Neither recursion
        draws: `W` is sampled once and the GARCH arm reuses the same `Z`/`W` element. A row of
        several market days draws its days' own (`_walk`); a row of none holds every state.
        """
        self._chain_shift(shared_mem)
        # Z is (T, B) outer / (T, B, B2) inner, correlated.
        Z = shared_mem.t_random_numbers[self.z_offset, :self.scenario_horizon]
        device = Z.device
        dtype = Z.dtype

        # Cross-process read; the linked spot is generated before us.
        linked_path = shared_mem.t_Scenario_Buffer[self.linked_key]
        # Device-side: a python `assert` on this would truth-test the tensor, i.e. one full
        # pipeline sync per generate() call (1125 per wf-gate solve). The invariant stays.
        torch._assert_async((linked_path > 0).all(), 'linked_path expected to be all positive')

        if self.sigma_by_state is not None:
            regimes = shared_mem.t_Scenario_Buffer.get((self.linked_key, 'regimes'))
            if regimes is None:
                raise KeyError(
                    f"{utils.check_tuple_name(self.factor_key)} uses regime-conditional "
                    f"Sigma_By_State but its primary {utils.check_tuple_name(self.linked_key)} "
                    f"publishes no regimes — give this basis a flat 'Sigma' (single-vol OU) or "
                    f"pair it with a regime-switching primary.")
            sigma_t = self.sigma_by_state[regimes]
        else:
            sigma_t = self.sigma_flat
        # Student-t innovation eta = sigma_t * eps * sqrt((nu-2)/nu) with eps = Z*sqrt(nu/W),
        # W ~ Chi2(nu); the combined rescale makes eta's marginal variance sigma_t^2 for any nu
        nu = self.Nu

        inner = Z.ndim == 3
        T, batch = Z.shape[0], Z.shape[1:]
        # floored, the same inf/NaN guard as the linked spot
        chi2 = torch.distributions.Chi2(shared_mem.one.new_tensor(nu), validate_args=False)
        scale = torch.sqrt((nu - 2.0) / chi2.sample(Z.shape).clamp_min(1.0e-6))
        sigma = None if self.garch or self.band else torch.broadcast_tensors(sigma_t, Z)[0]
        out = torch.empty(Z.shape, device=device, dtype=dtype)
        out[0] = self.b0.unsqueeze(-1).expand(batch) if inner else self.b0.expand(batch)
        # Per-path recursion state, seeded from the inner fork / burn-in when either published one.
        mu, sig2, mu_path, sig2_path = self._recursion_state(shared_mem, out, inner)

        s = regime_path = u_regime = belief = belief_path = None
        if self.band:
            # regime uniforms off the independent quasi stream, the HMM's own convention, so the
            # mixture switch never consumes or correlates with the Gaussian innovation
            if inner:
                u_regime = shared_mem.quasi_rng(T + 1, batch[0] * batch[1])[1].transpose(
                    0, 1).contiguous().reshape(T + 1, *batch)
            else:
                u_regime = shared_mem.quasi_rng(T + 1, batch[0])[1].transpose(0, 1).contiguous()
            seed = shared_mem.t_Scenario_Buffer.get(
                (self.factor_key, 'regime0' + ('_inner' if inner else '_outer')))
            if seed is None:
                s = (u_regime[0] < self.p0_stress).to(dtype)
            else:
                s = (seed.unsqueeze(-1).expand(batch) if inner else seed).to(dtype)
            regime_path = torch.empty(Z.shape, device=device, dtype=dtype)
            regime_path[0] = s
        if self.reveal_regime:
            belief = self._recursion_seed(shared_mem, 'belief0', Z.new_tensor(self.p0_stress), inner)
            belief_path = torch.empty(Z.shape, device=device, dtype=dtype)
            belief_path[0] = belief

        def drawn(mean, s2, j):
            """Forward sim: day j's eta is DRAWN - regime-scaled Gaussian under the band
            mixture, its state moved first and, under `Reveal_Regime`, its stress belief updated on
            it, rescaled by the live sigma^2 under GARCH (the mixture's too), else t-scaled."""
            nonlocal s, belief
            if self.band:
                s = torch.where(s > 0.5, (u[j] < self.mix_stay_s).to(dtype), (u[j] < self.mix_enter).to(dtype))
                eta_t = self.mix_sig2[s.long()].sqrt() * z[j]
                if self.garch:
                    eta_t = s2.sqrt() * eta_t
                if self.reveal_regime:
                    belief = self._believe(belief, eta_t, s2)
            else:
                eta_t = s2.sqrt() * z[j] * w[j] if self.garch else sigma[t] * z[j] * w[j]
            return eta_t, mean + eta_t

        k = last = 0
        for t in range(1, T):
            n, z, w = int(self.clock[t]), Z[t:t + 1], scale[t:t + 1]
            u = None if u_regime is None else u_regime[t:t + 1]
            if n > 1:
                # fresh draws whose sum is the row's framework draw, so the declared correlation
                # holds over the row, as GARCHSpotModel's coarse row
                z = utils.substep_normals(Z.new_ones((n, *batch)), Z[t])
                w = None if self.band else torch.sqrt((nu - 2.0) / chi2.sample(z.shape).clamp_min(1.0e-6))
                u = None if u is None else torch.cat([u, torch.rand(
                    (n - 1, *batch), dtype=u.dtype, device=u.device)])
            if n:
                k += 1
                out[t], mu, sig2 = self._walk(mu, sig2, out[last], linked_path, t, k, n, drawn, last)
                last = t
            else:
                out[t] = out[t - 1]
            if self.band:
                regime_path[t] = s
            if self.reveal_regime:
                belief_path[t] = belief
            if self.slow_mean:
                mu_path[t] = mu
            if self.garch:
                sig2_path[t] = sig2
        if inner and self.reveal_regime and logging.getLogger().isEnabledFor(logging.DEBUG):
            # the stress belief each outer path's fork starts from
            logging.debug('BASIS_FORK %r', belief_path[0].reshape(batch[0], -1)[:, 0].tolist())
        self._publish_recursions(shared_mem, mu_path, sig2_path, regime_path, belief_path)
        return out

    def _advance(self, mu, sig2, prev, ds, innovation):
        """One step of the coupled (b, mu, sigma^2) recursion, shared by the forward sim and the
        replay so forward == replay is STRUCTURAL. The only thing that differs is
        `innovation(mean, sig2) -> (eta_t, b_t)`: the forward sim draws eta and derives the
        level, replay is handed the level and derives eta as its deviation from the same
        conditional mean. Returning both is what makes the replayed mu exact - rebuilding `b` as
        `mean + (b - mean)` would be one rounding off the observed level.

        Returns `(b_t, mu_{t+1}, sigma^2_{t+1})`, both states in the published fork-index
        convention. Each extension's off arm returns its state untouched."""
        if self.band:
            d = prev - mu
            pull = self.band_beta * torch.sign(d) * (d.abs() - self.band_kappa).clamp_min(0.0)
            mean = prev + ds - pull
        else:
            mean = mu + ds + self.Phi * (prev - mu) if self.slow_mean else ds + self.Phi * prev
        eta, b = innovation(mean, sig2)
        return (b,
                self.lam * mu + (1.0 - self.lam) * b if self.slow_mean else mu,
                self.g_omega + self.g_alpha * eta * eta + self.g_beta * sig2 if self.garch else sig2)

    def _believe(self, p, eta, s2):
        """The stress belief after the innovation `eta` from `p` before it, `eta` standardised by the
        GARCH variance `s2` where the law has one: the one filter step the forward sim and the replay share."""
        return stress_belief(p, eta / s2.sqrt() if self.garch else eta, self.mix_stay_s, self.mix_enter,
                             self.mix_sig2)

    def _walk(self, mu, sig2, prev, linked_path, t, k, n, innovation, since=None):
        """Step t as its `n` market days: `_advance` on each in turn, the parent's move since row
        `since` shared equally among them and the seam conditioning on the first,
        `innovation(mean, sig2, j)` day j's supplier. Shared by the forward sim and the replay;
        returns `(b_t, mu, sigma^2)` after the last."""
        for j in range(n):
            prev, mu, sig2 = self._advance(
                mu, sig2, prev, self._ds_linked(linked_path, t, k if j == 0 else 0, 1.0 / n, since),
                lambda mean, s2: innovation(mean, s2, j))
        return prev, mu, sig2

    def _recursion_state(self, shared_mem, out, inner):
        """`(mu_0, sig2_0, mu path, sig2 path)` at t=0: the seeds (fork / burn-in / calibrated)
        and the per-path buffers each live recursion publishes - `None` for one that is off, so
        an off world allocates no `(T, B)` array nothing reads."""
        mu = self._recursion_seed(shared_mem, 'mu0', self.mu0, inner)
        sig2 = self._recursion_seed(shared_mem, 'sig20', self.sig20, inner)
        paths = [None, None]
        for i, (on, seed) in enumerate(((self.slow_mean, mu), (self.garch, sig2))):
            if on:
                paths[i] = torch.empty_like(out)
                paths[i][0] = seed
        return (mu, sig2, *paths)

    def _publish_recursions(self, shared_mem, mu_path, sig2_path, regime_path, belief_path):
        """Publish whichever recursions ran, and stash them for `outer_reseed`, so a replayed
        run's terminal state is the REPLAYED path's rather than the discarded simulated one's."""
        self.last_mu, self.last_sig2, self.last_regime, self.last_belief = mu_path, sig2_path, regime_path, belief_path
        for kind, path in (('basis_mu', mu_path), ('basis_sig2', sig2_path),
                           ('basis_regime', regime_path), ('basis_belief', belief_path)):
            if path is not None:
                shared_mem.t_Scenario_Buffer[(self.factor_key, kind)] = path

    def _recursion_seed(self, shared_mem, kind, calibrated, inner):
        """t=0 state for one observable recursion: the inner fork's `<kind>_inner` (a `(B,)`
        vector, unsqueezed to broadcast across the B2 fan-out), the burn-in's `<kind>_outer`,
        else the calibrated scalar - the `h0_inner`/`h0_outer` pair GARCH carries."""
        seed = shared_mem.t_Scenario_Buffer.get(
            (self.factor_key, kind + ('_inner' if inner else '_outer')))
        return calibrated if seed is None else (seed.unsqueeze(-1) if inner else seed)

    def reveal_state_at(self, t, buffer):
        """The level, CONTINUOUS, led by the state the law carries: with a slow mean b_t - mu_t, a
        price difference and CONTINUOUS too, mu_t the published `basis_mu` row t, the level step
        t->t+1 reverts to, with the own GARCH log sigma^2_t, SUFFICIENT, and under `Reveal_Regime`
        the stress belief, SUFFICIENT."""
        level = buffer[self.factor_key][t]
        state = [(level - buffer[(self.factor_key, 'basis_mu')][t], REVEAL_CONTINUOUS)] if self.slow_mean else []
        if self.garch:
            state.append((buffer[(self.factor_key, 'basis_sig2')][t].log(), REVEAL_SUFFICIENT))
        if self.reveal_regime:
            state.append((buffer[(self.factor_key, 'basis_belief')][t], REVEAL_SUFFICIENT))
        return state + [(level, REVEAL_CONTINUOUS)]

    def inner_fork_seed(self, factor_key, outer_buf, t, leaves=None):
        """Per-outer-path seeds for the two observable recursions, read at the fork row so the
        inner fan-out continues the forked path's state rather than restarting from `Mu_0`/
        `Sig2_0`. Both published arrays hold what step t->t+1 consumes, which IS the inner run's
        step 0->1, so the fork is an index read. Detached: the inner tape differentiates back to
        its own `state_t` leaves, never through the outer path.

        With `leaves` the revealed b_t - mu_t, log sigma^2_t and stress belief are the leaves
        `basis_dev`, `basis_log_sig2` and `basis_belief`, mu_t the level leaf less the deviation."""
        seeds = {(factor_key, seed): outer_buf[(factor_key, kind)][t].detach()
                 for kind, seed in (('basis_mu', 'mu0_inner'), ('basis_sig2', 'sig20_inner'),
                                    ('basis_regime', 'regime0_inner'), ('basis_belief', 'belief0_inner'))
                 if (factor_key, kind) in outer_buf}
        if leaves is None:
            return seeds
        if self.slow_mean:
            dev = leaves[(factor_key, 'basis_dev')] = (
                outer_buf[factor_key][t].detach() - seeds[(factor_key, 'mu0_inner')]).requires_grad_(True)
            seeds[(factor_key, 'mu0_inner')] = leaves[factor_key] - dev
        if self.garch:
            log_sig2 = leaves[(factor_key, 'basis_log_sig2')] = \
                seeds[(factor_key, 'sig20_inner')].log().requires_grad_(True)
            seeds[(factor_key, 'sig20_inner')] = log_sig2.exp()
        if self.reveal_regime:
            seeds[(factor_key, 'belief0_inner')] = leaves[(factor_key, 'basis_belief')] = \
                seeds[(factor_key, 'belief0_inner')].clone().requires_grad_(True)
        return seeds

    def diff_state_leaves(self):
        return ((('basis_dev',) if self.slow_mean else ()) + (('basis_log_sig2',) if self.garch else ())
                + (('basis_belief',) if self.reveal_regime else ()))

    def outer_reseed(self):
        """t=0 seeds for the next outer run's burn-in: this run's terminal mean / variance / stress
        state, so a burn-in that carries the terminal basis LEVEL over carries the state that level
        was generated under with it. Nothing to seed when every recursion is off."""
        return {(self.factor_key, seed): path[-1].detach()
                for seed, path in (('mu0_outer', self.last_mu), ('sig20_outer', self.last_sig2),
                                   ('regime0_outer', self.last_regime), ('belief0_outer', self.last_belief))
                if path is not None}

    def reseed_from_path(self, simulated, shared_mem):
        """Observed-path replay: rerun the observable recursions ALONG the supplied basis path
        and republish `basis_mu` / `basis_sig2` / `basis_belief`, so a fork or a reveal at any row
        reads the REPLAYED path's state rather than the discarded simulated one's.

        Both are pure functions of the realised path - mu_t needs only b, and sigma_t^2 needs
        eta_t, which is b_t minus the model's own conditional mean - so the replay is `_advance`
        again with the innovation handed in rather than drawn.

        Exactness is asymmetric and measured: mu comes back BITWISE, sigma^2 only to 1e-15
        relative in float64 and 6e-7 in float32, because `fl(b_t - mean)` differs from the drawn
        eta by the rounding of the forward pass's final addition. No spelling recovers eta
        exactly from a rounded sum, which is why `_advance` takes the level from the innovation
        supplier rather than re-deriving it.

        A row the tape flags filled (`FILLED_ROWS`) is one on which no market time passed: every
        recursion and the published regime hold their state, and the next market row is updated as
        one calibration step from the last market row's basis and parent, as a simulated market day
        is, its regime drawn off the quasi stream at its count of market rows, as on the path without
        the filled rows."""
        self._chain_shift(shared_mem)
        if not (self.slow_mean or self.garch):
            return
        obs = simulated.detach()
        linked_path = shared_mem.t_Scenario_Buffer[self.linked_key]
        inner = obs.ndim == 3
        mu, sig2, mu_path, sig2_path = self._recursion_state(shared_mem, obs, inner)
        T, batch = obs.shape[0], obs.shape[1:]
        filled = self.filled_rows(shared_mem, T)

        regime_path = belief_path = None
        if self.band:
            # the regime is UNOBSERVED on a realised path: forward-filter P(stress | eta_1..t)
            # and draw the published state off the quasi stream generate uses, so the replayed
            # regime is reproducible under the seed
            if inner:
                u = shared_mem.quasi_rng(T + 1, batch[0] * batch[1])[1].transpose(
                    0, 1).contiguous().reshape(T + 1, *batch)
            else:
                u = shared_mem.quasi_rng(T + 1, batch[0])[1].transpose(0, 1).contiguous()
            # a burn-in hands the filter its belief where the law carries one, else its drawn regime
            p = self._recursion_seed(shared_mem, 'belief0' if self.reveal_regime else 'regime0',
                                     obs.new_full(batch, self.p0_stress), inner)
            regime_path = torch.empty_like(obs)
            regime_path[0] = (u[0] < p).to(obs.dtype)
            if self.reveal_regime:
                belief_path = torch.empty_like(obs)
                belief_path[0] = p

        def realised(mean, s2, j):
            """Replay: the level is DATA and eta is its deviation from the conditional mean, the
            stress belief updated on it."""
            nonlocal p
            eta_t = obs[t] - mean
            if self.band:
                p = self._believe(p, eta_t, s2)
            return eta_t, obs[t]

        k = last = 0
        for t in range(1, T):
            if filled[t]:
                for path in (mu_path, sig2_path, regime_path, belief_path):
                    if path is not None:
                        path[t] = path[t - 1]
                continue
            k += 1
            _, mu, sig2 = self._walk(mu, sig2, obs[last], linked_path, t, k, 1, realised, last)
            last = t
            if self.slow_mean:
                mu_path[t] = mu
            if self.garch:
                sig2_path[t] = sig2
            if self.band:
                regime_path[t] = (u[k] < p).to(obs.dtype)
                if self.reveal_regime:
                    belief_path[t] = p
        self._publish_recursions(shared_mem, mu_path, sig2_path, regime_path, belief_path)
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            # the replayed recursions on the first path, which the filled-row gate reads
            logging.debug('BASIS_REPLAY %s %r', utils.check_tuple_name(self.factor_key), {
                kind: path.reshape(path.shape[0], -1)[:, 0].tolist()
                for kind, path in (('mu', mu_path), ('sig2', sig2_path), ('regime', regime_path),
                                   ('belief', belief_path))
                if path is not None})


class BasisLinkedSpotCalibration(object):
    """BasisLinkedSpotModel from the basis column (`ObservedBasis.<primary>.<basis>`) plus the
    linked spot column the archive-side name-prefix dependency pulls. OLS on
    `b(t) = a*dS + phi*b(t-1) + eta(t)` recovers (a, phi); nu from method-of-moments on eta's
    excess kurtosis; per-regime sigma from rolling-vol terciles of eta, indexed in
    sigma-ascending order to match the linked spot's HMM convention.

    Declaring either switch below moves the system onto ONE likelihood instead.

    `Slow_Mean_Span > 0` regresses the DEVIATION from the slow observable mean, mu_t being the
    span's EWMA of the basis through t-1 - strictly lagged, as the simulator has it - and stamps
    `Slow_Mean_Lambda = 1 - 2/(span+1)` and `Mu_0`.

    `GARCH_Innovation = 'Yes'` fits the innovation's own GARCH(1,1), stamping
    `G_Omega`/`G_Alpha`/`G_Beta`/`Sig2_0` plus a flat `Sigma` (eta's unconditional std) INSTEAD
    of `Sigma_By_State`, which the model's precedence would otherwise put first; under
    `Band_Mixture` it standardises the innovation the mixture is fitted on.

    ONE LIKELIHOOD: either switch routes the fit to `arx1_t_mle` with the EWMA handed in as
    `mean` and `garch` on, so (a, phi, omega_b, alpha_b, beta_b, nu) are estimated together
    rather than as a Gaussian-loss mean followed by a GARCH-t on its residual.

    THE IDENTIFIABILITY FINDING, the carry curve's Gamma-versus-rho one factor over: `A` and the
    spot/basis entry of the framework's R matrix are one coupling written twice, since
    Cov(b_t - E_{t-1}[b_t], dS) = A*Var(dS) + Cov(eta, dS) is one equation in two unknowns. The
    loss decides where on that line the fit lands - OLS puts all the coupling in A, the t
    likelihood downweights the tail days and halves it. What matters is that BOTH ends come from
    the same fit: one estimator's A beside another's residual simulates 150% of the coupling.

    `Sig2_0` is `garch11_t_mle`'s convention - the conditional variance OF the last observation -
    shared with `GARCHSpotCalibration`'s `H0` so the two seeds mean the same thing."""
    documentation_calibration = ('Observed Basis', [
        "Estimates `BasisLinkedSpotModel`, an AR(1) basis loaded on its parent's same-day move. Three fits,",
        'chosen by the tuning.',
        '',
        '**Data.** The first `ObservedBasis` column $b_t$ (`ObservedBasis.<parent>.<basis>`) and the parent',
        'column, `CommodityPrice.<parent>` or `ObservedBasis.<parent>`; a frame without the parent is',
        "refused. Rows missing either are dropped; $\\Delta S_t$ is the parent's daily change in price levels.",
        '',
        '| Tuning | Fit |',
        '|---|---|',
        '| default | ordinary least squares, moment $\\nu$, regime volatilities by rolling-volatility terciles |',
        '| `Slow_Mean_Span` $>0$ or `GARCH_Innovation` Yes | one Student-t likelihood for the whole system |',
        '| `Reversion_Model` `Band_Mixture` (needs `Slow_Mean_Span` $>0$, else refused) | band reversion by alternating least squares, a two-state Gaussian Markov chain by Baum-Welch [@baum1970], under `GARCH_Innovation` Yes on the innovation its own GARCH(1,1) standardises |',
        '',
        '**Default fit.** $b_t=a\\Delta S_t+\\phi b_{t-1}+\\eta_t$ by least squares with no intercept. With',
        "$\\hat K$ the sample excess kurtosis of $\\eta$ (a t's is $6/(\\nu-4)$),",
        '$\\nu=4+6/\\max(\\hat K,10^{-3})$ clipped to [`Nu_Min`, `Nu_Max`]. `Sigma_By_State` is the sd of',
        '$\\eta$ within the terciles of the `Vol_Window`-day rolling sd of $\\Delta S$ (rows before the first',
        'full window count as the middle tercile; fewer than 100 valid rows give three equal values',
        "$\\mathrm{sd}(\\eta)$), ordered low to high to match the parent HMM's ascending-$\\sigma$ regimes by",
        'position.',
        '',
        '**Joint fit.**',
        '',
        '$$b_t=\\mu_t+a\\Delta S_t+\\phi(b_{t-1}-\\mu_t)+\\sigma_te_t,\\qquad e_t\\sim t_\\nu\\ \\text{(unit variance)}$$',
        '',
        '$\\mu_t$ is the exponentially weighted mean of $b$ through $t-1$ with span `Slow_Mean_Span`',
        '($\\lambda=1-2/(\\text{span}+1)$), or 0 without a span. $\\sigma_t$ is constant, or under',
        '`GARCH_Innovation` follows $\\sigma_t^2=\\omega_b+\\alpha_b\\eta_{t-1}^2+\\beta_b\\sigma_{t-1}^2$ started at',
        'the least-squares residual variance. Every parameter and one $\\nu$ in [`Nu_Min`, `Nu_Max`] are fitted',
        'in one likelihood by L-BFGS-B from a least-squares start; $\\alpha_b+\\beta_b$ above `Max_Persistence`',
        'lowers $\\beta_b$ to it.',
        '',
        '**Band_Mixture fit.** On rows whose calendar gap is at most 4 days, with $d_t=b_t-\\mu_{t-1}$ the',
        'deviation from the lagged mean:',
        '',
        '$$d_t-d_{t-1}=A\\Delta S_t-\\beta\\,\\mathrm{sign}(d_{t-1})\\big(\\lvert d_{t-1}\\rvert-\\kappa\\big)^++\\eta_t$$',
        '',
        '$(A,\\kappa,\\beta)$ by three rounds of alternating least squares from $(0,5,0.2)$ with',
        '$\\kappa\\in[0,25]$, $\\beta\\in[0,1]$. $\\eta$ is a zero-mean two-state Gaussian hidden Markov chain',
        'fitted by Baum-Welch from sds $0.4\\,\\mathrm{sd}(\\eta)$ and $1.8\\,\\mathrm{sd}(\\eta)$ and transitions',
        '$P=[[0.9,0.1],[0.1,0.9]]$, started at its stationary law, to a relative log-likelihood change of',
        '$10^{-8}$ or 300 iterations, the states ordered by sd: `Mix_Sigma_Quiet` and `Mix_Sigma_Stress` are the',
        'two sds, `Mix_Stay_Stress` is $P_{ss}$, `Mix_Q_Stress` the stationary stress probability',
        "$q=(1-P_{qq})/(2-P_{qq}-P_{ss})$, at which the model's entry probability $q(1-P_{ss})/(1-q)$ is",
        "$1-P_{qq}$, and `Mix_P0_Stress` the stress belief the model's filter reaches at the sample's end",
        'from $q$. `Phi` is the no-intercept regression slope of $d_t$ on $d_{t-1}$, written for the',
        'basis-decay projection only. Held by',
        '`tests/test_basis_regime_state.py::test_the_fit_recovers_a_persistent_stress_chain`.',
        '',
        'Under `GARCH_Innovation` Yes a zero-mean GARCH(1,1)-t is first fitted to $\\eta$ (its $\\nu$ unused,',
        '`Max_Persistence` applied as in the joint fit), and the chain and the filter read',
        '$z_t=\\eta_t/\\sqrt{h_t}$, a move across a gap divided by $\\mathrm{sd}(\\eta)$. With',
        '$v=q\\,s_{\\text{stress}}^2+(1-q)\\,s_{\\text{quiet}}^2$ and $q$ = `Mix_Q_Stress`, the two sds are written',
        "divided by $\\sqrt v$, so the mixture's stationary variance is one; $h$ and the mixture's variance of $z$",
        "differ by $v$, a projection of the two-stage fit. The fit's own intercept is not written: `G_Omega` is",
        "$(1-\\alpha_b-\\beta_b)\\,\\mathrm{sd}(\\eta)^2$, so the law's unconditional variance is the window's by",
        'construction but for the covariance a persistent stress state builds between $m_t^2$ and $\\sigma_t^2$,',
        'and `Sig2_0` is the variance of the last `Vol_Window` innovations. Held by',
        '`tests/test_chained_basis.py::test_the_band_fit_under_garch_simulates_the_window_s_variance_from_its_trailing_level`.',
        '',
        '`Basis_Scale_Window` $N>0$ multiplies `Sigma` and the two mixture sds by one factor, the realised sd',
        "(ddof 1) of the fit's last $N$ innovations $\\eta$ before the calibration date, the frame's last, over",
        "the fitted law's stationary sd of them $\\sqrt v$; every other field is the fit's, for a fit",
        'without `GARCH_Innovation`, whose sds are relative and whose level is the recursion\'s. Held by',
        '`tests/test_chained_basis.py::test_a_scale_window_moves_the_band_fit_s_three_sds_by_the_trailing_level_alone`',
        'and `::test_a_window_spanning_the_fit_on_the_fit_s_own_law_leaves_its_sds`.',
        '',
        'A row more than 4 calendar days after its predecessor is one observation of a different law: a',
        'move across a holiday enters neither the location fit nor the mixture. Held by',
        '`tests/test_chained_basis.py::test_the_band_fit_leaves_a_jump_across_a_calendar_gap_out_of_the_innovation`.',
        '',
        '**Writes.**',
        '',
        '| Fit | Fields |',
        '|---|---|',
        '| every fit | `A`, `Phi`, `Nu` |',
        "| default, or joint without GARCH | `Sigma_By_State`, the terciles above applied to that fit's $\\eta$ |",
        '| joint with GARCH [@bollerslev1986] | `Sigma` $=\\mathrm{sd}(\\eta)$, `G_Omega`, `G_Alpha`, `G_Beta`, `Sig2_0` (the conditional variance of the last observation) |',
        "| with a span | `Slow_Mean_Lambda` $=\\lambda$, `Mu_0` the mean at the sample's end |",
        '| Band_Mixture | `Sigma` $=\\mathrm{sd}(\\eta)$, `Nu` 0, `Reversion_Model`, `Band_Kappa`, `Band_Beta`, `Mix_Q_Stress`, `Mix_Sigma_Quiet`, `Mix_Sigma_Stress`, `Mix_Stay_Stress`, `Mix_P0_Stress`, `Reveal_Regime` as stated, `Slow_Mean_Lambda`, `Mu_0` |',
        '| Band_Mixture with GARCH | also `G_Alpha`, `G_Beta`, `G_Omega` $=(1-\\alpha_b-\\beta_b)\\,$`Sigma`$^2$, `Sig2_0` the variance of the last `Vol_Window` innovations, the two mixture sds of unit stationary variance |',
        '',
        '`delta` is $\\eta_t$, standardised under GARCH, and under `Band_Mixture` divided by the',
        'sd the smoothed state probabilities blend (by the stationary one on rows outside the fit); `correlation` is',
        '`[[1.0]]`.',
        '',
        '**Tuning.**',
        '',
        '| Field | Default |',
        '|---|---|',
        '| `Nu_Min`, `Nu_Max` | 3, 50 |',
        '| `Vol_Window` | 21 |',
        '| `Max_Persistence` | 0.999 |',
        '| `Slow_Mean_Span` | 0 (off) |',
        '| `GARCH_Innovation` | No |',
        '| `Reversion_Model` | `Linear` |',
        '| `Basis_Scale_Window` | 0 (off) |',
        '| `Reveal_Regime` | No |',
        '',
        '**Limitations.**',
        '',
        "- The default regime volatilities partition by a rolling-volatility proxy, not by the parent HMM's",
        '  regime path the simulation uses ([Cross Factor](cross_factor.md)); the gap is unmeasured.',
        '- $a$ and the basis/parent entry of `Correlations` are one coupling written twice:',
        '  $\\mathrm{Cov}(\\eta+a\\Delta S,\\Delta S)=a\\,\\mathrm{Var}(\\Delta S)+\\mathrm{Cov}(\\eta,\\Delta S)$. Least squares puts it all in',
        '  $a$, the t likelihood splits it differently; both ends come from one fit.',
        '- The default fit pairs a Gaussian-loss regression with a moment-matched $\\nu$.',
        "- The `Band_Mixture` fit's left side is the change of the deviation, the process's the change of",
        "  the level; they differ by the slow mean's own daily change.",
        ])
    model_type = 'BasisLinkedSpotModel'
    fields = [
        F('Nu_Min', 'Float', default=3.0,
          description='Floor on the degrees of freedom - the moment-matched solve at the defaults, '
                      'the joint likelihood once either switch below is declared'),
        F('Nu_Max', 'Float', default=50.0, description='Ceiling on the same solve'),
        F('Vol_Window', 'Integer', default=21,
          description='Rolling window, in business days, the regime terciles are cut on, and the '
                      'trailing one whose variance seeds a Band_Mixture GARCH'),
        F('Max_Persistence', 'Float', default=0.999,
          description='Cap on G_Alpha + G_Beta of the basis GARCH - an escalating-variance '
                      'window can drive the MLE past a unit root, and an explosive basis '
                      'random-walks the simulation; beta is scaled down to the cap, matching '
                      'the spot calibration'),
        F('Slow_Mean_Span', 'Integer', default=0,
          description='EWMA span, in business days, of the slow observable mean the AR reverts '
                      'to - 0 fits the shipped zero-mean AR and stamps neither new field'),
        F('GARCH_Innovation', 'Text', default='No', values=['Yes', 'No'],
          description='Yes fits the innovation\'s own GARCH(1,1)-t, stamping a flat Sigma in '
                      'place of Sigma_By_State or, under Band_Mixture, the variance the '
                      'mixture\'s relative sds scale'),
        F('Reversion_Model', 'Text', default='Linear', values=['Linear', 'Band_Mixture'],
          description='Band_Mixture fits dead-band reversion around the slow level with 2-state '
                      'Markov mixture innovations (alternating least squares + Baum-Welch) in place of '
                      'the AR(1) fits - the Q-Q-ruled law for a physically arbitraged '
                      'spread. Needs Slow_Mean_Span > 0'),
        F('Basis_Scale_Window', 'Integer', default=0,
          description='Under Band_Mixture, the number of the fit\'s last innovations before the '
                      'calibration date whose realised sd the fitted sds are scaled to - 0 writes the fit\'s own'),
        F('Reveal_Regime', 'Text', default='No', values=['Yes', 'No'],
          description='Under Band_Mixture, the model block\'s Reveal_Regime, written as stated'),
    ]

    def __init__(self, model, param):
        self.model = model
        self.param = param
        self.num_factors = 1

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        from scipy import stats as scipy_stats

        nu_min = float(self.param.get('Nu_Min', 3.0))
        nu_max = float(self.param.get('Nu_Max', 50.0))
        vol_window = int(self.param.get('Vol_Window', 21))
        span = int(self.param.get('Slow_Mean_Span', 0))
        fit_garch = self.param.get('GARCH_Innovation', 'No') == 'Yes'

        # Basis col is `ObservedBasis.<primary>.<basis>`; the linked parent is the name minus the
        # last period (CommodityPrice.<parent> at depth 2, else the parent ObservedBasis chain).
        basis_col = next(c for c in data_frame.columns if c.split('.', 1)[0] == 'ObservedBasis')
        parent = '.'.join(basis_col.split(',', 1)[0].split('.')[1:-1])
        linked_col = next((c for c in data_frame.columns
                           if c.split(',', 1)[0] in (f'CommodityPrice.{parent}', f'ObservedBasis.{parent}')), None)
        if linked_col is None:
            raise ValueError(
                f'BasisLinkedSpotCalibration: no linked-spot column for parent {parent!r} '
                f'in data_frame (have {list(data_frame.columns)}). The framework should '
                f'have auto-pulled it from the {basis_col!r} name prefix.')

        joint = data_frame[[basis_col, linked_col]].astype(np.float64).dropna()
        b = joint[basis_col].values
        lme_v = joint[linked_col].values
        dlme = np.diff(lme_v)
        # The slow mean is a level SHIFT of both sides: the deviation is regressed against a moving
        # rather than a zero mean. `ewm(adjust=False)` IS the simulator's recursion; `[:-1]` lags it
        # to the filtration the step it drives actually has, and `[-1]` is Mu_0.
        ewm = pd.Series(b).ewm(span=span, adjust=False).mean().values if span else None

        if str(self.param.get('Reversion_Model', 'Linear')) == 'Band_Mixture':
            assert span, 'Band_Mixture calibration needs Slow_Mean_Span > 0 (the band is a ' \
                         'deviation from the slow level)'
            return self._calibrate_band_mixture(basis_col, b, dlme, ewm, joint.index, fit_garch,
                                                data_frame.index[-1])

        if span or fit_garch:
            # ONE likelihood for the whole system: (a, φ, ω_b, α_b, β_b, ν) fitted together, with
            # μ_t entering as the OBSERVABLE the simulator will run rather than as a parameter.
            (fit,), nu_hat, se = arx1_t_mle(
                [(b, dlme)], nu_bounds=(nu_min, nu_max), garch=fit_garch,
                mean=ewm[:-1] if span else np.zeros(b.size - 1))
            a_hat, phi_hat, sigma_t = fit.gamma, fit.phi, fit.sigma
            eta = fit.resid * sigma_t                                     # raw innovation
            logging.info('basis ARX(1)-t joint fit: a=%+.5f (%.1f se) phi=%.4f nu=%.2f | '
                         'sigma=%.4f corr(delta, dS)=%+.4f', a_hat, a_hat / se['gamma'][0],
                         phi_hat, nu_hat, float(eta.std()), float(np.corrcoef(fit.resid, dlme)[0, 1]))
        else:
            y = b[1:]
            X = np.column_stack([dlme, b[:-1]])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            a_hat, phi_hat = float(coef[0]), float(coef[1])
            eta = y - X @ coef
            eta_kurt = float(scipy_stats.kurtosis(eta, fisher=True))
            nu_hat = float(np.clip(4.0 + 6.0 / max(eta_kurt, 1.0e-3), nu_min, nu_max))

        if fit_garch:
            g_omega, g_alpha, g_beta = fit.garch
            g_beta = self._capped_beta(g_alpha, g_beta)
            vol = {'Sigma': float(eta.std()), 'G_Omega': g_omega, 'G_Alpha': g_alpha,
                   'G_Beta': g_beta, 'Sig2_0': float(sigma_t[-1] ** 2)}
            eta = fit.resid                                               # standardised for `delta`
            logging.info('basis GARCH(1,1)-t: omega=%.4f alpha=%.4f beta=%.4f nu=%.2f | '
                         'persistence=%.4f LR-sigma=%.4f Sig2_0=%.4f (flat Sigma %.4f)',
                         g_omega, g_alpha, g_beta, nu_hat, g_alpha + g_beta,
                         np.sqrt(g_omega / (1.0 - g_alpha - g_beta)), vol['Sig2_0'], vol['Sigma'])
        else:
            # Rolling-21d vol of ΔLME → tercile bins (low/mid/high). Index ascending in
            # vol matches the production HMM's σ-ascending state ordering, so per-regime σ
            # values are positionally consistent with the HMM regime path read at sim time.
            rolling_vol = pd.Series(dlme).rolling(vol_window, min_periods=vol_window).std()
            # Align rolling_vol to η (same length n-1)
            rolling_vol = rolling_vol.values
            valid = ~np.isnan(rolling_vol)
            if valid.sum() < 100:
                sigma_by_state = [float(eta.std())] * 3
            else:
                quantiles = np.quantile(rolling_vol[valid], [1.0 / 3, 2.0 / 3])
                tercile = np.zeros(len(eta), dtype=int)
                tercile[rolling_vol > quantiles[0]] = 1
                tercile[rolling_vol > quantiles[1]] = 2
                tercile[~valid] = 1                                                   # leading NaN → mid
                sigma_by_state = [float(eta[tercile == s].std()) if (tercile == s).sum() > 1
                                  else float(eta.std()) for s in range(3)]
            vol = {'Sigma_By_State': sigma_by_state}

        param = {
            'A': a_hat,
            'Phi': phi_hat,
            'Nu': nu_hat,
            **vol,
        }
        if span:
            param.update({'Slow_Mean_Lambda': 1.0 - 2.0 / (span + 1.0), 'Mu_0': float(ewm[-1])})
        delta = pd.DataFrame({basis_col: eta},
                             index=start_of_return(joint.index[1:], joint.index))
        return utils.CalibrationInfo(param, [[1.0]], delta)

    def _capped_beta(self, g_alpha, g_beta):
        """`g_beta`, lowered where `g_alpha + g_beta` exceeds `Max_Persistence` to meet it."""
        max_persistence = float(self.param.get('Max_Persistence', 0.999))
        if g_alpha + g_beta > max_persistence:
            # an escalating-variance window drives the MLE past a unit root, and an explosive
            # basis GARCH random-walks the simulated basis; same projection as GARCHSpotCalibration's
            logging.warning('basis GARCH persistence %.5f > %.5f - scaling beta down.',
                            g_alpha + g_beta, max_persistence)
            return max_persistence - g_alpha
        return g_beta

    def _calibrate_band_mixture(self, basis_col, b, dlme, ewm, index, fit_garch, end):
        """The Q-Q-ruled law: dead-band reversion around the lagged slow level plus a 2-state
        Gaussian scale mixture on a Markov chain. Location (A, kappa, beta) by alternating least
        squares, the chain by Baum-Welch on a zero-mean two-state Gaussian HMM of the innovations,
        and Mix_P0_Stress from the forward filter at the sample end. FIT on adjacent business days
        only (a hole spanning several days is one observation of a different law); the delta
        residuals cover every row so the correlation consolidation stays date-aligned with the
        other factors. The model's entry probability q (1 - stay) / (1 - q) is 1 - P_qq at the
        written stationary q.

        `fit_garch` fits the innovation's own GARCH(1,1) first: the chain and the filter read the
        innovation it standardises, the two sds are written at unit stationary variance,
        `G_Omega` targets the window's variance and `Sig2_0` is the last `Vol_Window`'s.

        `Basis_Scale_Window` N > 0 multiplies Sigma and the two mixture sds by the realised sd of
        the fit's last N innovations dated before `end`, the calibration date, over the fitted law's
        stationary sd of them."""
        from scipy import optimize
        span = int(self.param.get('Slow_Mean_Span', 0))
        scale_window = int(self.param.get('Basis_Scale_Window', 0))
        d = b[1:] - ewm[:-1]                                    # deviation from the LAGGED level
        dd, d0, ds = np.diff(d), d[:-1], dlme[1:]               # aligned to targets d[1:]
        fit_m = np.diff(utils.excel_days(index))[1:] <= 4       # adjacent business days (weekends ok)

        a_hat, kappa, beta = 0.0, 5.0, 0.2
        x, y, s_ = d0[fit_m], dd[fit_m], ds[fit_m]
        for _ in range(3):
            pull = -beta * np.sign(x) * np.clip(np.abs(x) - kappa, 0.0, None)
            a_hat = float((s_ * (y - pull)).sum() / max((s_ * s_).sum(), 1.0e-12))
            res = optimize.minimize(
                lambda p: (((y - a_hat * s_) + p[1] * np.sign(x) * np.clip(np.abs(x) - p[0], 0.0, None)) ** 2).sum(),
                [kappa, beta], bounds=[(0.0, 25.0), (0.0, 1.0)])
            kappa, beta = float(res.x[0]), float(res.x[1])

        pull_all = -beta * np.sign(d0) * np.clip(np.abs(d0) - kappa, 0.0, None)
        eta_all = dd - a_hat * ds - pull_all
        eta = eta_all[fit_m]
        sigma = float(eta.std())
        if fit_garch:
            # the t's nu is unused, the mixture carrying the tails; the intercept is targeted at the
            # window's variance, where a capped near-integrated fit's own would misstate the level
            _, g_alpha, g_beta, _, h, _ = garch11_t_mle(eta)
            g_beta = self._capped_beta(g_alpha, g_beta)
            window = int(self.param.get('Vol_Window', 21))
            garch = {
                'G_Omega': (1.0 - g_alpha - g_beta) * sigma ** 2, 'G_Alpha': g_alpha, 'G_Beta': g_beta,
                'Sig2_0': float(eta[-window:].var())
                }
            # a move across a gap is not on the recursion's clock and is read at the flat sd
            root_h = np.full_like(eta_all, sigma)
            root_h[fit_m] = np.sqrt(h)
            eta_all = eta_all / root_h
            eta = eta_all[fit_m]
        sd, P, last = eta.std() * np.array([0.4, 1.8]), np.array([[0.9, 0.1], [0.1, 0.9]]), -np.inf
        for _ in range(300):
            q = (1.0 - P[0, 0]) / (2.0 - P[0, 0] - P[1, 1])
            gamma, xi, log_lik = hmm_forward_backward(
                np.log([1.0 - q, q]), np.log(P), MarkovHMMSpotCalibration._emission_logprob(eta, 0.0, sd))
            if abs(log_lik - last) < 1.0e-8 * abs(log_lik):
                break
            last, P = log_lik, xi.sum(axis=0)
            P /= P.sum(axis=1, keepdims=True)
            sd = np.sqrt((gamma * eta[:, None] ** 2).sum(axis=0) / gamma.sum(axis=0))
        order = np.argsort(sd)
        (s1, s2), P, w = sd[order], P[np.ix_(order, order)], gamma[:, order[0]]
        q, stay = (1.0 - P[0, 0]) / (2.0 - P[0, 0] - P[1, 1]), float(P[1, 1])
        # forward filter over the full series for the t0 stress posterior
        p = q
        for e_t in eta_all:
            p = stress_belief(p, e_t, stay, 1.0 - P[0, 0], (s1 ** 2, s2 ** 2))
        phi_eff = float((d0[fit_m] * d[1:][fit_m]).sum() / max((d0[fit_m] ** 2).sum(), 1.0e-12))
        logging.info(
            'basis band+mixture fit: kappa=$%.2f beta=%.3f A=%+.4f | quiet %.0f%% sd %.2f, '
            'stress %.0f%% sd %.2f, stay=%.2f p0=%.2f | phi_eff=%.3f (n_fit=%d of %d)',
            kappa, beta, a_hat, 100 * (1 - q), s1, 100 * q, s2, stay, p, phi_eff,
            fit_m.sum(), len(dd))

        sig_blend = np.sqrt(w * s1 ** 2 + (1.0 - w) * s2 ** 2)   # posterior-blended per-obs scale
        z_all = np.empty_like(eta_all)
        z_all[fit_m] = eta / sig_blend
        z_all[~fit_m] = eta_all[~fit_m] / float(np.sqrt((1 - q) * s1 ** 2 + q * s2 ** 2))
        param = {
            'A': a_hat, 'Phi': phi_eff, 'Nu': 0.0,
            'Sigma': sigma,
            'Reversion_Model': 'Band_Mixture',
            'Band_Kappa': kappa, 'Band_Beta': beta,
            'Mix_Q_Stress': float(q), 'Mix_Sigma_Quiet': float(s1), 'Mix_Sigma_Stress': float(s2),
            'Mix_Stay_Stress': stay, 'Mix_P0_Stress': float(p),
            'Reveal_Regime': self.param.get('Reveal_Regime', 'No'),
            'Slow_Mean_Lambda': 1.0 - 2.0 / (span + 1.0), 'Mu_0': float(ewm[-1]),
        }
        v = q * s2 ** 2 + (1.0 - q) * s1 ** 2                   # the mixture's stationary variance
        if fit_garch:
            param.update(garch, Mix_Sigma_Quiet=s1 / v ** 0.5, Mix_Sigma_Stress=s2 / v ** 0.5)
            logging.info('basis band+mixture GARCH(1,1)-t: alpha=%.4f beta=%.4f persistence=%.4f | '
                         'G_Omega=%.4f targets Sigma^2=%.4f, Sig2_0=%.4f | mixture variance of '
                         'eta/sqrt(h) %.4f', g_alpha, g_beta, g_alpha + g_beta, garch['G_Omega'],
                         sigma ** 2, garch['Sig2_0'], v)
        if scale_window:
            # the statistic the law's sds measure: a raw change of b also carries A dS and the pull
            trailing = float(eta[index[2:][fit_m] < end][-scale_window:].std(ddof=1))
            scale = trailing / v ** 0.5
            param.update(Sigma=sigma * scale, Mix_Sigma_Quiet=s1 * scale, Mix_Sigma_Stress=s2 * scale)
            logging.info('basis band+mixture scale: the last %d innovations before the calibration date at '
                         'sd %.4f over the law\'s %.4f, x%.4f', scale_window, trailing, v ** 0.5, scale)
        delta = pd.DataFrame({basis_col: z_all}, index=start_of_return(index[2:], index))
        return utils.CalibrationInfo(param, [[1.0]], delta)


class BesselRatio(torch.autograd.Function):
    """`K_0(z)/K_1(z)` ON THE TAPE. Its own derivative is `r^2 + r/z - 1`, a function of itself, so
    one Bessel evaluation carries every order - which is what the standard errors need, torch
    registering no derivative for its Bessel ops at all."""

    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return (torch.special.scaled_modified_bessel_k0(z)
                / torch.special.scaled_modified_bessel_k1(z))

    @staticmethod
    def backward(ctx, grad):
        z, = ctx.saved_tensors
        ratio = BesselRatio.apply(z)
        return grad * (ratio * ratio + ratio / z - 1.0)


class LogBesselK1(torch.autograd.Function):
    """`log K_1(z)` off the SCALED op, so the exponential a daily clock's argument would overflow is
    never formed; `d/dz = -(K_0/K_1 + 1/z)` rides `BesselRatio` and is differentiable again."""

    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return torch.log(torch.special.scaled_modified_bessel_k1(z)) - z

    @staticmethod
    def backward(ctx, grad):
        z, = ctx.saved_tensors
        return -grad * (BesselRatio.apply(z) + 1.0 / z)



class LogVar2FJCalibration(object):
    """The P-measure historical estimate of the LogVar2FJ state, whose purpose is the
    correlation matrix and the priors and NOT the pricing parameters.

    `log RV_t = l_t + s_t + u_t` measures the two-factor OU state through a range estimator. The
    variance has its own shocks, so unlike GARCH the state is never a function of the observed
    returns and this is a filter, not a recursion: the Kalman likelihood is exact and maximised by
    AAD; the leverages are the regression of the diffusive remainder on the SMOOTHED state shocks;
    what is left of that remainder is the model's OWN NIG residual, fitted by maximum likelihood on
    the day's variance budget with the clock's SHARE fitted beside the law.

    THE ESTIMATOR'S MAP FROM A DAY BACK TO FOUR NORMALS IS THE PROCESS'S MAP FROM FOUR NORMALS TO
    A STEP, INVERTED, so a historically estimated row is the row the outer realises. `delta`
    carries one column per sub-factor of `LogVar2FJImpliedSpotModel.correlation_name`, in its
    order: the residual's Gaussian GIVEN THE MIXER, the fast and slow smoothed state shocks each
    divided by the sd the smoother left them (the correlation is scale-free, but an emitted column
    that is not a unit innovation is not the thing the row is a row OF), and the day's mixer back
    through its own inverse-Gaussian CDF and `Phi^-1`. Nothing is rescaled on the way in.

    THERE IS NO OUTLIER MASK. An NIG law has tails, so a day a Gaussian filter would have thrown
    away is a day the residual's own law explains, and only declared `Event_Days` are excluded; the
    count a 4-sigma threshold would have flagged is REPORTED beside the likelihood the tails buy.

    What crosses into a pricing model is that correlation, the two reversion
    speeds as priors, the slow pair `utils.LogVar2FJ.SLOW_HISTORY` names, which stage 4 pins by where the
    ladder carries no wing, `Rho_S` as the leverage prior's value and `alpha^P` as a seed and a
    sanity check. The vol-of-vols, `beta` and the leverages as VALUES are a sanity table against
    the fitted factor and nothing more - invariant in theory, and in practice neither
    risk-premium-free nor unattenuated - and the level never crosses at all. `Scale_To_Sector` is
    5.5.3's last row, for an underlying with no liquid surface: the history's parameters are taken
    to the sector's own implied values, per name, with the report stating each ratio.
    """
    documentation_calibration = ('Asset Pricing', [
        'Estimates, under the historical measure, the two-factor log-variance state of',
        '[LogVar2FJ](../theory/stochastic_volatility.md), its two leverages and its NIG residual from daily',
        'bars. It writes a `Price Models.LogVar2FJImpliedSpotModel.<Name>` block that the LogVar2FJ',
        "bootstrap reads as priors, and the four innovation columns that set the model's `Correlations`",
        'rows. It sets no pricing parameter directly.',
        '',
        '**Data.** The close column `<factor>` and, where present, `<factor>,OPEN`, `,HIGH`, `,LOW`; rows',
        "missing any are dropped. With $o,h,l,c$ the day's bar and $p$ the previous close, the daily variance",
        'measurement is the first of these the bar supports:',
        '',
        '| `Measurement` | Needs | $RV_t$ | Measurement noise |',
        '|---|---|---|---|',
        '| `Yang_Zhang` | OPEN, HIGH, LOW | $\\log^2\\frac op+\\log\\frac hc\\log\\frac ho+\\log\\frac lc\\log\\frac lo$ | $\\sigma_u$ fitted, offset $-\\sigma_u^2/2$ |',
        '| `Garman_Klass` | HIGH, LOW | $\\frac12\\log^2\\frac hl-(2\\log2-1)\\log^2\\frac cp$ | $\\sigma_u$ fitted, offset $-\\sigma_u^2/2$ |',
        '| `Log_Chi2` | close only | $\\log^2\\frac cp$ | $\\sigma_u=\\sqrt{4.93}$, offset $-1.27$, both fixed |',
        '',
        "`Yang_Zhang` here is one day's overnight term plus the Rogers-Satchell term [@rogers1991], without",
        'the multi-day weighting of Yang & Zhang [@yang2000]; `Garman_Klass` uses the close-to-close return',
        "where Garman & Klass [@garman1980] use open-to-close. `Log_Chi2`'s constants are the variance and",
        'mean of $\\log\\chi^2_1$ [@harvey1994]. The measurement is $y_t=\\log(252\\,RV_t)$; a day with',
        '$RV_t\\le0$ or declared in `Event_Days` is unmeasured and passes the filter as a prediction.',
        '',
        '**State-space fit.** With $\\delta=1/252$, $\\phi_i=e^{-\\kappa_i\\delta}$ and',
        '$w_i=\\sigma_i\\sqrt{(1-e^{-2\\kappa_i\\delta})/(2\\kappa_i)}$, started stationary:',
        '',
        '$$s_{t+1}=\\phi_ss_t+w_s\\eta^s_t,\\qquad \\ell_{t+1}=L+\\phi_\\ell(\\ell_t-L)+w_\\ell\\eta^\\ell_t,\\qquad',
        'y_t=\\ell_t+s_t+\\text{offset}+u_t,\\quad u_t\\sim N(0,\\sigma_u^2)$$',
        '',
        'The Kalman filter [@kalman1960] gives the exact Gaussian likelihood of this linear model. $(\\kappa_s,\\sigma_s,',
        '\\kappa_\\ell,\\sigma_\\ell,L,\\sigma_u)$ is fitted by L-BFGS-B on its AAD gradient, from moment starts',
        '($\\kappa_s=6$, $\\kappa_\\ell=0.5$, the sample variance net of $\\sigma_u^2$ split between the factors),',
        'inside the box',
        '',
        '| $\\kappa_s$ | $\\sigma_s$ | $\\kappa_\\ell$ | $\\sigma_\\ell$ | $L$ | $\\sigma_u$ |',
        '|---|---|---|---|---|---|',
        '| [2, 120] | [0.05, 8] | [0.02, 2] | [0.02, 4] | [$\\log10^{-4}$, $\\log4$] | [0.05, 3] |',
        '',
        'whose disjoint $\\kappa$ ranges decide which factor is the fast one. Standard errors are the square',
        "roots of the inverse AAD Hessian's diagonal (infinite where not positive); a parameter ending on",
        'its bound is logged.',
        '',
        '**Leverages.** One Rauch-Tung-Striebel backward pass [@rauch1965] gives the smoothed shocks $\\hat\\eta^s_t$,',
        '$\\hat\\eta^\\ell_t$. With $V_t=\\delta\\,E[e^{\\ell_t+s_t}\\mid y_{<t}]$ the predictable daily variance and',
        '$\\bar r$ the mean daily log return (event days excluded), $z_t=(r_t-\\bar r)/\\sqrt{V_t}$ is regressed',
        'on the two shocks without intercept. Where $\\rho_s^2+\\rho_\\ell^2$ exceeds $1-C_{min}$ ($C_{min}=0.12$)',
        'the regression is ridged [@hoerl1970] until it lands on that bound. Standard errors from the',
        'unridged normal equations; $c=1-\\rho_s^2-\\rho_\\ell^2$.',
        '',
        '**Residual.** The remainder $x_t=(z_t-\\rho\\cdot\\hat\\eta_t)\\sqrt{V_t}$ is fitted as',
        '$\\mathrm{NIG}(\\alpha,\\beta,\\delta_A,\\mu A)$ [@barndorffnielsen1997] on the clock $A_t=C_{Eff}V_t$,',
        'with $\\gamma=\\sqrt{\\alpha^2-\\beta^2}$, $\\delta_A=A\\gamma^3/\\alpha^2$ (so the variance is the',
        'clock) and a free location $\\mu$',
        '(`Residual_Drift`): maximum likelihood by L-BFGS-B over $\\alpha=e^a\\in[0.5,4000]$,',
        '$\\beta=\\alpha\\tanh b$ with $b\\in[-6,6]$, $C_{Eff}\\in[10^{-3},4]$, from moment starts ($\\alpha=44$,',
        '$\\beta/\\alpha=-0.5$ where the moments fall outside the admissible map); standard errors from the',
        'inverse Hessian. A Gaussian $N(mV,sV)$ at its closed-form $(m,s)$ gives the comparison',
        'log-likelihood.',
        '',
        '**Innovations.** With $\\hat G_t=E[G\\mid x_t]=(q/\\alpha)K_0(\\alpha q)/K_1(\\alpha q)$,',
        '$q=\\sqrt{\\delta_A^2+(x_t-\\mu A_t)^2}$, the posterior mean of the inverse-Gaussian mixer:',
        '',
        '| `delta` column | Innovation |',
        '|---|---|',
        '| `<Name>` | $(x_t-\\mu A_t-\\beta\\hat G_t)/\\sqrt{\\hat G_t}$ |',
        '| `<Name>.S`, `<Name>.L` | $\\hat\\eta^s_t$, $\\hat\\eta^\\ell_t$, each over its sample sd |',
        '| `<Name>.G` | $\\Phi^{-1}\\big(F_{IG}(\\hat G_t)\\big)$ |',
        '',
        'Event days are excluded. `correlation` is $I_4$, one row per sub-factor of',
        '`LogVar2FJImpliedSpotModel`.',
        '',
        '**Checks and refusals.**',
        '',
        '- A bootstrap particle filter [@gordon1993] on the same state and measurement (`Particle_Count`',
        '  particles, 4 replicates, seeded by `Random_Seed`, resampling when the effective sample size falls',
        '  below half)',
        "  must reproduce the Kalman filter's posterior-mean $h$ path within 10% RMS (relative), or the run",
        '  is refused. Both filters use the same Gaussian measurement density, so the gate checks the',
        '  filter, not the measurement model.',
        '- `Scale_To_Sector` Yes with a blank `Implied_Values` is refused.',
        '- Days with $\\lvert r_t-\\bar r\\rvert>$ `Jump_Threshold` $\\cdot\\sqrt{V_t}$ are counted (`Outlier_Count`) and',
        '  kept.',
        '',
        '**Writes.** Each estimate with its `<name>_SE`: `Kappa_S`, `Sigma_S`, `Kappa_L`, `Sigma_L`, `L`,',
        '`Sigma_U` (SE 0 when fixed), `Rho_S`, `Rho_L`, `Drift` (SE $\\mathrm{sd}(r)/\\sqrt N$), `Alpha`, `Beta`,',
        '`C_Eff`, `Residual_Drift`; and `Offset`, `Measurement`, `Outlier_Count`, `C`, `Jump_Threshold`,',
        '`Log_Likelihood`, `Residual_Log_Likelihood`, `Gaussian_Log_Likelihood`, `Calibration_DT_Years`.',
        "Under `Scale_To_Sector` Yes the values named in `Implied_Values` replace the history's, the",
        "standard errors stay the history's, and each ratio is logged. The log also carries the P-against-Q",
        'ratios for any `Implied_Values`.',
        '',
        '**Use downstream.** The bootstrap reads `Rho_S`, `Sigma_S`, `Rho_L`, `Sigma_L`, `Alpha` and `Beta`,',
        'each with a positive standard error (it refuses a block missing one), as soft prior rows weighted',
        'by those errors; `Alpha` and $\\beta/\\alpha$ only where their error is within the class spread and',
        "`C_Eff` is at most the bootstrap's `Contamination_Ratio` (default 2) times `C`. See",
        '[the fit](../bootstrapping/fx_and_equity.md#logvar2fjmodelparameters).',
        '',
        '**Tuning.**',
        '',
        '| Field | Default | Role |',
        '|---|---|---|',
        '| `Jump_Threshold` | 4.0 | Sds at which `Outlier_Count` counts a day; moves no estimate |',
        '| `Event_Days` | blank | Comma-separated dates excluded from the measurement and the regressions |',
        '| `Particle_Count` | 1000 | Particles per replicate in the gate |',
        '| `Random_Seed` | 0 | Seed of the gate |',
        "| `Implied_Values` | blank | `name=value` pairs of the fitted factor's Q values |",
        "| `Scale_To_Sector` | No | Yes writes the `Implied_Values` in place of the history's |",
        '',
        '**Limitations.**',
        '',
        '- The smoothed shocks keep only part of their unit variance (their sds are logged), so the',
        '  leverages are attenuated and the remainder keeps the rest; `C_Eff` against `c` reports it, and',
        '  past $C_{Eff}>2c$ the log flags that `Alpha` and `Beta` describe the remainder rather than the',
        '  residual.',
        '- The slow shock is weakly identified on a decade of daily data: the ridge bound, not the data,',
        '  can set $\\rho_\\ell$.',
        '- `Log_Chi2` is a quasi-likelihood: $\\log\\chi^2_1$ is not Gaussian.',
        '- The row clock assumes one business day per row; corporate events must be declared to be excluded.',
        ])
    model_type = utils.LogVar2FJ.SLOW_HISTORY[0]

    #: The daily variance the filter measures, in the order the frame's own columns decide. Each
    #: entry is the bar columns the estimator needs, the estimator on
    #: (open, high, low, close, previous close), and the law's OWN measurement noise where it has one:
    #: `log r^2` is log-chi^2_1 with mean -1.27 and variance 4.93 (Harvey-Ruiz-Shephard QML), while a
    #: range estimator fits its noise and carries the lognormal offset -sigma_u^2/2 instead.
    MEASURES = {
        'Yang_Zhang': (('OPEN', 'HIGH', 'LOW'),
                       lambda o, h, l, c, p: np.log(o / p) ** 2 + np.log(h / c) * np.log(h / o)
                       + np.log(l / c) * np.log(l / o), {}),
        'Garman_Klass': (('HIGH', 'LOW'),
                         lambda o, h, l, c, p: 0.5 * np.log(h / l) ** 2
                         - (2.0 * np.log(2.0) - 1.0) * np.log(c / p) ** 2, {}),
        'Log_Chi2': ((), lambda o, h, l, c, p: np.log(c / p) ** 2,
                     {'Sigma_U': float(np.sqrt(4.93)), 'Offset': -1.27})}

    #: The box the historical fit runs in, in the order the parameter vector takes. The two reversion
    #: speeds are DISJOINT at the six-month half-life: which factor is the fast one is structural, and
    #: a likelihood surface carrying two interchangeable labels should not have to decide it.
    HIST_BOX = {'Kappa_S': (2.0, 120.0), 'Sigma_S': (0.05, 8.0), 'Kappa_L': (0.02, 2.0),
                'Sigma_L': (0.02, 4.0), 'L': (float(np.log(1.0e-4)), float(np.log(4.0))),
                'Sigma_U': (0.05, 3.0)}

    #: The residual's P-law as it is written: the tail and skew of `NIG(alpha, beta, delta_A, mu A)`,
    #: the share of the day's variance budget its CLOCK is, and the free location per unit clock.
    #: `alpha` is searched in logs between these two, a decade either side of the Q-sized 44 - a sample
    #: cannot say a residual is more Gaussian than `NIG_MAX` nor a jump law sharper than `NIG_MIN`.
    NIG_NAMES = ('Alpha', 'Beta', 'C_Eff', 'Residual_Drift')
    NIG_MIN, NIG_MAX = 0.5, 4000.0
    num_factors = 4

    @classmethod
    def bars(cls, data_frame):
        """The factor's own bar and the measurement its columns decide: the unsuffixed archive column
        is the close and `,OPEN` / `,HIGH` / `,LOW` the rest, the mode the first of `MEASURES` the
        bar carries whole."""
        name = data_frame.columns[0].split(',')[0]
        bar = data_frame[[c for c in data_frame.columns if c.split(',')[0] == name]].dropna()
        bar.columns = [(c.split(',') + ['CLOSE'])[1] for c in bar.columns]
        return name, bar.astype(np.float64), next(
            m for m, (cols, _, _) in cls.MEASURES.items() if set(cols) <= set(bar.columns))

    @classmethod
    def filter(cls, y, seen, theta, delta, offset, r=None, start=None):
        """The exact Gaussian likelihood of `log RV_t = l_t + s_t + offset + u_t` on the model's own
        two-factor OU state with its own step coefficients, started stationary.

        `seen` masks a day the measurement does not carry - a jump day, whose range is the jump's, an
        event day, a non-positive range - which the filter passes through as a pure prediction.
        `r`, where given, is each row's own log return (NaN where it carries none), a second
        measurement and the leverage into the next row (`step`); `start` the first row's prior
        `(s, ell, ss, sl, ll)` in place of the stationary law. A `theta` of tensors gives tensors
        back and one of floats floats. Returns `(loglik, m, cov, ahead)`, the filtered mean [T, 2]
        and covariance [T, 3] as (ss, sl, ll) and the prior of the step after each row; without
        `r` the covariance is data-free, so the smoother needs nothing else.
        """
        aad = torch.is_tensor(theta['L'])
        stack = torch.stack if aad else np.array
        if aad:
            (phi_s, w_s), (phi_l, w_l) = (utils.LogVar2FJ.ou_step_weights(
                theta['Kappa_' + x], theta['Sigma_' + x], delta) for x in 'SL')
        else:
            (phi_s, phi_l), (w_s, w_l) = (x.tolist() for x in cls.ou_pair(theta, delta))
        level, su2, p11 = theta['L'], theta['Sigma_U'] ** 2, theta['Sigma_S'] ** 2 / (2.0 * theta['Kappa_S'])
        prior = start or (0.0 * level, level + 0.0, p11, 0.0 * p11,
                          theta['Sigma_L'] ** 2 / (2.0 * theta['Kappa_L']))
        loglik, rows, cov, ahead = 0.0 * level, [], [], []
        for t in range(len(seen)):
            ll, post, prior = cls.step(theta, (phi_s, phi_l, w_s, w_l, delta, su2), prior,
                                       y[t] if seen[t] else None,
                                       None if r is None or not r[t] == r[t] else r[t], offset, torch if aad else math)
            loglik = loglik + ll
            rows += post[:2]
            cov += post[2:]
            ahead.append(prior)
        return loglik, stack(rows).reshape(-1, 2), stack(cov).reshape(-1, 3), ahead

    @staticmethod
    def step(theta, k, prior, y, r, offset, xp):
        """One row: the measurement `y` updates the prior `(s, ell, ss, sl, ll)`, then the row's log
        return `r` by a Laplace step on log v, Newton from between the prior mean and the return's
        own log variance; the state then moves to the next row with the leverage the return implies
        through `Rho_S` and `Rho_L`, its moments under that posterior in lognormal closed form.
        `y` or `r` None where the row carries none, `k` the step's `(phi_s, phi_l, w_s, w_l, delta,
        Sigma_U^2)` and `xp` math or torch. Returns `(the log-likelihood of what the row measured,
        the posterior, the next row's prior)`."""
        phi_s, phi_l, w_s, w_l, delta, su2 = k
        m1, m2, p11, p12, p22 = prior
        ll, level = 0.0, theta['L']
        if y is not None:
            f = p11 + 2.0 * p12 + p22 + su2
            v = y - (m1 + m2 + offset)
            k1, k2 = (p11 + p12) / f, (p12 + p22) / f
            m1, m2 = m1 + k1 * v, m2 + k2 * v
            p11, p12, p22 = p11 - k1 * (p11 + p12), p12 - k1 * (p12 + p22), p22 - k2 * (p12 + p22)
            ll = -0.5 * (xp.log(2.0 * np.pi * f) + v * v / f)
        if r is None:
            return ll, (m1, m2, p11, p12, p22), (
                phi_s * m1, level + phi_l * (m2 - level), phi_s * phi_s * p11 + w_s * w_s, phi_s * phi_l * p12,
                phi_l * phi_l * p22 + w_l * w_l)
        mg, vg = m1 + m2, p11 + 2.0 * p12 + p22
        sd = (r - theta['Drift'] * delta / theta['Calibration_DT_Years']) / math.sqrt(delta)
        a = sd * sd + 1e-300
        x = xp.log(a) - mg
        g = mg + 0.5 * (x + abs(x)) * vg / (vg + 2.0)
        for _ in range(6):
            q = a * xp.exp(-g)
            g = g - (0.5 * q - 0.5 - (g - mg) / vg) / (-1.0 / vg - 0.5 * q)
        q = a * xp.exp(-g)
        vp = 1.0 / (1.0 / vg + 0.5 * q)
        ll = ll - 0.5 * (math.log(2.0 * math.pi * delta) + g + q + (g - mg) ** 2 / vg) + 0.5 * xp.log(vp / vg)
        k1, k2, dg, sh = (p11 + p12) / vg, (p12 + p22) / vg, g - mg, vg - vp
        m1, m2 = m1 + k1 * dg, m2 + k2 * dg
        p11, p12, p22 = p11 - k1 * k1 * sh, p12 - k1 * k2 * sh, p22 - k2 * k2 * sh
        e = sd * xp.exp(0.125 * vp - 0.5 * g)
        ve = sd * sd * xp.exp(0.25 * vp - g) * xp.expm1(0.25 * vp)
        c1, c2 = -0.5 * vp * e * k1, -0.5 * vp * e * k2
        rs, rl = theta['Rho_S'], theta['Rho_L']
        a1, a2 = w_s * rs, w_l * rl
        return ll, (m1, m2, p11, p12, p22), (
            phi_s * m1 + a1 * e, level + phi_l * (m2 - level) + a2 * e,
            phi_s * phi_s * p11 + w_s * w_s * (1.0 - rs * rs) + a1 * a1 * ve + 2.0 * phi_s * c1 * a1,
            phi_s * phi_l * p12 - w_s * w_l * rs * rl + a1 * a2 * ve + phi_s * c1 * a2 + phi_l * c2 * a1,
            phi_l * phi_l * p22 + w_l * w_l * (1.0 - rl * rl) + a2 * a2 * ve + 2.0 * phi_l * c2 * a2)

    @classmethod
    def history_start(cls, y, seen, fixed):
        """Moment starts inside the box: the level off the observed mean, the measurement noise off the
        one-day difference, the two vol-of-vols splitting what is left of the sample variance at the
        spec's own reversion priors."""
        obs = y[seen]
        su = fixed.get('Sigma_U', float(np.sqrt(max(0.4 * np.var(np.diff(obs)), 1.0e-4))))
        spread = max(float(np.var(obs)) - su * su, 1.0e-3)
        start = {'Kappa_S': 6.0, 'Sigma_S': np.sqrt(6.0 * spread), 'Kappa_L': 0.5,
                 'Sigma_L': np.sqrt(0.5 * spread), 'Sigma_U': su,
                 'L': float(np.mean(obs)) - fixed.get('Offset', -0.5 * su * su)}
        return {n: float(np.clip(v, *cls.HIST_BOX[n])) for n, v in start.items()}

    @classmethod
    def history_fit(cls, y, seen, delta, fixed):
        """The filter's MLE with standard errors off the inverse Hessian, returning
        `(theta, se, loglik, m, cov)`.

        AAD, not finite differences. The standard errors ARE the deliverable - stage 4 pins the slow
        pair by them - and a differenced Hessian of a 1,260-step filter has no step that is both large
        enough to see curvature and small enough not to be noise; the same tape gives L-BFGS-B its
        gradient, so there is one recursion and no second spelling of it.
        """
        from scipy.optimize import minimize
        free = [name for name in cls.HIST_BOX if name not in fixed]
        held = {n: torch.tensor(v, dtype=torch.float64) for n, v in fixed.items() if n in cls.HIST_BOX}

        def negative(vector):
            theta = dict(held, **{n: vector[i] for i, n in enumerate(free)})
            return -cls.filter(y, seen, theta, delta,
                               fixed.get('Offset', -0.5 * theta['Sigma_U'] ** 2))[0]

        def objective(x):
            vector = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            value = negative(vector)
            return float(value.detach()), torch.autograd.grad(value, vector)[0].numpy()

        start = cls.history_start(y, seen, fixed)
        best = minimize(objective, np.array([start[n] for n in free]), jac=True, method='L-BFGS-B',
                        bounds=[cls.HIST_BOX[n] for n in free])
        x = torch.tensor(best.x, dtype=torch.float64)
        spread = torch.linalg.inv(torch.autograd.functional.hessian(negative, x)).diagonal()
        theta = dict({n: float(v) for n, v in fixed.items() if n in cls.HIST_BOX},
                     **{n: float(best.x[i]) for i, n in enumerate(free)})
        se = dict({n: 0.0 for n in fixed if n in cls.HIST_BOX},
                  **{n: float(spread[i].sqrt()) if spread[i] > 0 else float('inf')
                     for i, n in enumerate(free)})
        loglik, m, cov, _ = cls.filter(
            y, seen, {n: torch.tensor(v, dtype=torch.float64) for n, v in theta.items()},
            delta, fixed.get('Offset', -0.5 * theta['Sigma_U'] ** 2))
        return theta, se, float(loglik), m.detach().numpy(), cov.detach().numpy()

    @staticmethod
    def ou_pair(theta, delta):
        """`(phi, w)` for the fast and slow factors as numpy pairs - `utils.LogVar2FJ.ou_step_weights` read
        at a fitted theta, so the smoother and the cross-check filter step the model itself rather
        than a second spelling of it."""
        return tuple(x.numpy() for x in utils.LogVar2FJ.ou_step_weights(
            torch.tensor([theta['Kappa_S'], theta['Kappa_L']], dtype=torch.float64),
            torch.tensor([theta['Sigma_S'], theta['Sigma_L']], dtype=torch.float64), delta))

    @staticmethod
    def predicted(m, cov, phi, w, level):
        """The PREDICTABLE daily variance `E[exp(l + s) | y_{<t}]` - the filter's one-step prediction,
        started stationary, which is the budget read at the START of the day.

        NOT the filtered variance. A range measurement is built from the DAY'S OWN path, so it carries
        the day's own residual: standardising the return by the filtered `h` shrinks exactly the days
        whose residual was large, which turns a left-skewed residual into a right-skewed remainder and
        is the endogeneity the predictable budget exists to forbid.
        """
        mean = np.vstack([[0.0, level], m[:-1] * phi + [0.0, level * (1.0 - phi[1])]])
        step = np.array([phi[0] * phi[0], phi[0] * phi[1], phi[1] * phi[1]])
        shock = np.array([w[0] * w[0], 0.0, w[1] * w[1]])
        var = np.vstack([shock / np.array([1.0 - phi[0] ** 2, 1.0, 1.0 - phi[1] ** 2]),
                         cov[:-1] * step + shock])
        return np.exp(mean.sum(1) + 0.5 * (var[:, 0] + 2.0 * var[:, 1] + var[:, 2]))

    @staticmethod
    def smooth_shocks(m, cov, phi, w, level):
        """The state's OWN per-step shocks `E[eta_t | y]` by one RTS backward pass over the filtered
        path - the object the leverage regression runs on.

        The FILTERED increment is `k_j v` in both components, PROPORTIONAL, so a regression on it
        cannot separate the two leverages at all; the smoother's increment is what distinguishes a
        shock that persists from one that decays, and its wide standard error on the slow side is
        5.5.2's poor identification measured rather than assumed.
        """
        step = np.diag(phi)
        drift = np.array([0.0, level * (1.0 - phi[1])])
        smooth, q = m.copy(), np.diag(w * w)
        for t in range(len(m) - 2, -1, -1):
            p = np.array([[cov[t, 0], cov[t, 1]], [cov[t, 1], cov[t, 2]]])
            gain = p @ step @ np.linalg.inv(step @ p @ step + q)
            smooth[t] = m[t] + gain @ (smooth[t + 1] - drift - step @ m[t])
        return (smooth[1:] - drift - smooth[:-1] @ step) / w

    @staticmethod
    def leverage(shocks, z, c_min):
        """The two leverages: the regression of the diffusive remainder on the state's own
        shocks, inside the MODEL's own box `1 - rho_s^2 - rho_l^2 >= c_min` (2.2.2).

        A decade of daily data holds few slow cycles, so the smoothed slow shock keeps a small
        fraction of its unit variance and is 0.7-0.8 correlated with the fast one; the normal
        equations will put anything at all on it. The ridge that lands the pair back on the box IS
        that box, and the standard error beside it is 5.5.2's poor identification as a number.
        """
        from scipy.optimize import brentq
        a, b, radius = shocks.T @ shocks, shocks.T @ z, np.sqrt(1.0 - c_min)
        ridge, rho = 0.0, np.linalg.solve(a, b)
        if rho @ rho > radius * radius:
            ridge = brentq(lambda x: np.linalg.norm(np.linalg.solve(a + x * np.eye(2), b)) - radius,
                           0.0, np.linalg.norm(b) / radius)
            rho = np.linalg.solve(a + ridge * np.eye(2), b)
        return rho, np.linalg.inv(a) * float((z - shocks @ rho).var(ddof=2)), ridge

    @staticmethod
    def nig_logpdf(x, clock, alpha, beta, mu):
        """The log-density of `NIG(alpha, beta, delta_A, mu A)` at `x` on the variance clock `A`:
        `utils.LogVar2FJ.nig_budget`'s own `delta_A`, so the variance IS the clock, and a location `mu A`
        LINEAR in it as `delta_A` is, so the law still composes. `mu` is free because P does not force
        the drift, where Q's `mu_A` is the martingale's."""
        delta, _, gamma = utils.LogVar2FJ.nig_budget(clock, alpha, beta)
        d = x - mu * clock
        q = torch.sqrt(delta * delta + d * d)
        return (torch.log(alpha * delta / np.pi) + delta * gamma + beta * d - torch.log(q)
                + LogBesselK1.apply(alpha * q))

    @staticmethod
    def nig_mixer(x, clock, alpha, beta, mu):
        """`E[G | x]`, the posterior mean of the residual's inverse-Gaussian mixer: `G | x` is a
        `GIG(-1, q^2, alpha^2)` in the density's own `q`, whose mean is `(q/alpha)K_0(z)/K_1(z)` at
        `z = alpha q`.

        The framework's cross-factor correlation sits on the Gaussian GIVEN THE MIXER, so
        this is what `eps` is standardised by - the law's own sd would leave the mixer's fat tails in
        the series the correlation is measured on.
        """
        delta, _, _ = utils.LogVar2FJ.nig_budget(clock, alpha, beta)
        q = torch.sqrt(delta * delta + (x - mu * clock) ** 2)
        return q * BesselRatio.apply(alpha * q) / alpha

    @classmethod
    def nig_fit(cls, x, budget):
        """The residual's P-law by maximum likelihood on the day's VARIANCE BUDGET `V`,
        returning `(values, se, loglik, gaussian_loglik)`.

        The clock is `A = c_eff V` with the SHARE FITTED. `c = 1 - rho_s^2 - rho_l^2` is the share the
        residual would carry if the leverage came out whole; the smoothed shocks are attenuated, so the
        remainder keeps what the regression could not take out and its variance is not `c V` at all.
        Fitting the share is what makes `Var(X_A) = A` hold on the object rather than on an assumption,
        and `c_eff` against `c` is that attenuation reported.

        Searched in `alpha = exp(a)`, `beta = alpha tanh(b)`, `c_eff = exp(e)`, which is `|beta| <
        alpha` at every iterate - `|beta+1| < alpha` is the MARTINGALE's constraint and P does not force
        the drift - off the AAD gradient, with the standard errors from the inverse Hessian of the same
        likelihood in the NATURAL coordinates, as the Kalman half takes its own. `gaussian_loglik` is
        the same remainder read as `N(m V, s V)` at its own closed-form `(m, s)`: the model comparison
        that says whether the tails are real, TWO free parameters apart.
        """
        from scipy.optimize import minimize
        x, budget = (torch.tensor(v, dtype=torch.float64) for v in (x, budget))
        negative = lambda v: -cls.nig_logpdf(x, v[2] * budget, v[0], v[1], v[3]).sum()

        def objective(vector):
            v = torch.tensor(vector, dtype=torch.float64, requires_grad=True)
            alpha = torch.exp(v[0])
            value = negative(torch.stack([alpha, alpha * torch.tanh(v[1]), torch.exp(v[2]), v[3]]))
            return float(value.detach()), torch.autograd.grad(value, v)[0].numpy()

        start = cls.nig_start(x.numpy(), budget.numpy())
        best = minimize(objective, start, jac=True, method='L-BFGS-B',
                        bounds=[(np.log(cls.NIG_MIN), np.log(cls.NIG_MAX)), (-6.0, 6.0),
                                (np.log(1.0e-3), np.log(4.0)), (None, None)])
        alpha, share = float(np.exp(best.x[0])), float(np.exp(best.x[2]))
        theta = torch.tensor([alpha, alpha * np.tanh(best.x[1]), share, best.x[3]],
                             dtype=torch.float64)
        spread = torch.linalg.inv(torch.autograd.functional.hessian(negative, theta)).diagonal()
        location = x.sum() / budget.sum()
        scale = ((x - location * budget) ** 2 / budget).mean()
        gaussian = -0.5 * (torch.log(2.0 * np.pi * scale * budget)
                           + (x - location * budget) ** 2 / (scale * budget)).sum()
        return (dict(zip(cls.NIG_NAMES, (float(v) for v in theta))),
                dict(zip(cls.NIG_NAMES, (float(v.sqrt()) if v > 0 else float('inf') for v in spread))),
                -float(best.fun), float(gaussian))

    @classmethod
    def nig_start(cls, x, budget):
        """`(a, b, log c_eff, mu)` from the remainder's own moments: the share is its variance over the
        budget, and on what is left an NIG's skewness `3 s/sqrt(delta gamma)` and excess kurtosis
        `3(1 + 4 s^2)/(delta gamma)` in `s = beta/alpha` invert in closed form. Moments those two do
        not place inside the admissible map take the index-sized default instead."""
        v = x / np.sqrt(budget)
        share = float(v.var())
        d = (v - v.mean()) / np.sqrt(share)
        g1, g2 = float((d ** 3).mean()), float((d ** 4).mean()) - 3.0
        mu = float(x.sum() / budget.sum() / share)
        ratio = g1 * g1 / (3.0 * g2 - 4.0 * g1 * g1) if 3.0 * g2 > 4.0 * g1 * g1 + 1.0e-9 else 1.0
        if not 0.0 <= ratio < 0.9:
            return [float(np.log(44.0)), float(np.arctanh(-0.5)), float(np.log(share)), mu]
        scale = (3.0 * (1.0 + 4.0 * ratio) / g2 / (share * float(budget.mean()))
                 / (1.0 - ratio) ** 2)
        return [float(np.log(np.clip(np.sqrt(scale), cls.NIG_MIN, cls.NIG_MAX))),
                float(np.arctanh(np.copysign(np.sqrt(ratio), g1))), float(np.log(share)), mu]

    @staticmethod
    def particle_gate(y, seen, theta, delta, particles, replicates, seed):
        """A batched bootstrap particle filter on the same state and the same measurement, WITHOUT the
        linear filter's two approximations.

        The measurement is the same one the Kalman reads, on the same mask - what this drops is the
        LOG-LINEARISATION of it and the forced Gaussian posterior, which are the two approximations the
        gate exists to size. Under the NIG residual no threshold hides a tail day from either filter,
        so the two now disagree about the MEASUREMENT alone and the gate says so when it refuses.
        `replicates` independent clouds run as ONE batch, so the gate carries its own noise. Returns
        the log-likelihood per replicate and the posterior-mean `h` path.
        """
        generator = torch.Generator().manual_seed(seed)
        shape, su2 = (replicates, particles), theta['Sigma_U'] ** 2
        phi, w = LogVar2FJCalibration.ou_pair(theta, delta)
        stationary = w / np.sqrt(1.0 - phi * phi)

        def draw():
            return torch.randn(shape, generator=generator, dtype=torch.float64)

        s = stationary[0] * draw()
        l = theta['L'] + stationary[1] * draw()
        weight = torch.full(shape, 1.0 / particles, dtype=torch.float64)
        loglik, path = torch.zeros(replicates, dtype=torch.float64), []
        for t in range(len(y)):
            if t:
                s = phi[0] * s + w[0] * draw()
                l = theta['L'] + phi[1] * (l - theta['L']) + w[1] * draw()
            h = torch.exp(l + s)
            if seen[t]:
                mean = torch.log(h) + theta['Offset']
                like = torch.exp(-0.5 * (y[t] - mean) ** 2 / su2) / np.sqrt(2.0 * np.pi * su2)
                loglik = loglik + torch.log((weight * like).sum(-1))
                weight = weight * like
                weight = weight / weight.sum(-1, keepdim=True)
            path.append((weight * h).sum(-1))
            # resample on effective sample size, not every step: the slow factor mixes over months, so
            # a step that resamples flat weights costs it ancestors it cannot draw back
            if float((1.0 / (weight * weight).sum(-1)).min()) < 0.5 * particles:
                index = torch.multinomial(weight, particles, replacement=True, generator=generator)
                s, l = s.gather(1, index), l.gather(1, index)
                weight = torch.full_like(weight, 1.0 / particles)
        return loglik.numpy(), torch.stack(path).mean(-1).numpy()
    fields = [
        F('Jump_Threshold', 'Float', default=4.0,
          description='Standard deviations of the filtered daily variance at which the outlier '
                      'count is REPORTED - the NIG residual explains those days and none is '
                      'masked, so this moves no estimate'),
        F('Event_Days', 'Text', default='',
          description='Declared corporate-event dates, comma separated - EXCLUDED, since a '
                      'scheduled event is not a draw of this law at all'),
        F('Particle_Count', 'Integer', default=1000,
          description='Particles per replicate in the cross-check filter'),
        F('Random_Seed', 'Integer', default=0,
          description='Seed of the cross-check filter - the gate is a number, so it repeats'),
        F('Implied_Values', 'Text', default='',
          description='The fitted factor\'s own Q values as name=value pairs - the RIGHT-hand '
                      'side of the P-vs-Q table, and what Scale_To_Sector scales onto'),
        F('Scale_To_Sector', 'Text', default='No', values=['Yes', 'No'],
          description='The no-liquid-surface mode: write the sector\'s implied values '
                      'in place of the history\'s own, stating each ratio')
    ]

    def __init__(self, model, param):
        self.model = model
        self.param = declared_defaults(type(self), param)

    def implied(self):
        """The declared Q values of `Implied_Values`, the sanity table's right-hand side."""
        rows = [x for x in str(self.param['Implied_Values']).split(',') if x.strip()]
        return {name.strip(): float(value) for name, value in (x.split('=') for x in rows)}

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        threshold = float(self.param['Jump_Threshold'])
        delta = 1.0 / float(num_business_days)
        name, bar, mode = self.bars(data_frame)
        sector = self.implied() if self.param['Scale_To_Sector'] == 'Yes' else {}
        if self.param['Scale_To_Sector'] == 'Yes' and not sector:
            raise ValueError(
                '{}: Scale_To_Sector is Yes and Implied_Values is blank. The sector mode lets a whole '
                'history cross into Q for an underlying with no liquid surface ONLY scaled to the '
                "sector's own implied values, with the report stating the scaling - and there is "
                'nothing here to scale to. Write the sector values, or leave the mode off and the '
                'history stands as the P-measure estimate it is'.format(name))
        _, estimator, fixed = self.MEASURES[mode]
        close = bar['CLOSE'].values
        arg = {'c': close[1:], 'p': close[:-1]}
        for key, fallback in (('OPEN', 'p'), ('HIGH', 'c'), ('LOW', 'c')):
            arg[key[0].lower()] = bar[key].values[1:] if key in bar else arg[fallback]
        rv, r = estimator(**arg), np.log(close[1:] / close[:-1])
        y = np.log(np.where(rv > 0.0, rv, 1.0) * num_business_days)
        event = np.isin(bar.index[1:], [(pd.Timestamp(x) - utils.excel_offset).days for x in
                                        str(self.param['Event_Days']).split(',') if x.strip()])
        seen = (rv > 0.0) & ~event

        theta, se, loglik, m, cov = self.history_fit(y, seen, delta, fixed)
        h = np.exp(m.sum(1) + 0.5 * (cov[:, 0] + 2.0 * cov[:, 1] + cov[:, 2]))
        drift = float(np.mean(r[~event]))
        theta['Offset'] = fixed.get('Offset', -0.5 * theta['Sigma_U'] ** 2)
        pair = self.ou_pair(theta, delta)
        shocks = self.smooth_shocks(m, cov, *pair, theta['L'])
        predicted = self.predicted(m, cov, *pair, theta['L'])
        z, keep = (r - drift) / np.sqrt(predicted * delta), ~event[:-1]
        rho, rho_cov, ridge = self.leverage(shocks[keep], z[:-1][keep], utils.LogVar2FJ.C_MIN)
        c = 1.0 - float(rho @ rho)

        # the remainder in RETURN units on the day's PREDICTABLE budget: the leverage compensator
        # -0.5 rho.rho V is linear in it, so the free location absorbs it with the drift
        budget = predicted[:-1] * delta
        remainder = (z[:-1] - shocks @ rho) * np.sqrt(budget)
        nig, nig_se, nig_loglik, gauss_loglik = self.nig_fit(remainder[keep], budget[keep])
        clock = nig['C_Eff'] * budget
        wide = lambda v: torch.tensor(v, dtype=torch.float64)
        mixer = self.nig_mixer(*(wide(v) for v in (
            remainder, clock, nig['Alpha'], nig['Beta'], nig['Residual_Drift']))).numpy()
        eps = (remainder - nig['Residual_Drift'] * clock - nig['Beta'] * mixer) / np.sqrt(mixer)
        # the mixer's own INNOVATION: the day's clock parameters put G back through its own
        # quantile, which is the process's map from the framework normal to G inverted
        budget_a, _, gamma_a = utils.LogVar2FJ.nig_budget(
            wide(clock), wide(nig['Alpha']), wide(nig['Beta']))
        g_eps = utils.norm_icdf(utils.LogVar2FJ.ig_cdf(
            wide(mixer), budget_a / gamma_a, budget_a * budget_a)).numpy()
        outliers = int((np.abs(np.where(event, 0.0, r - drift))
                        > threshold * np.sqrt(predicted * delta)).sum())

        pf_loglik, pf_h = self.particle_gate(
            y, seen, theta, delta, int(self.param['Particle_Count']), 4,
            int(self.param['Random_Seed']))
        miss = float(np.sqrt(np.mean((pf_h / h - 1.0) ** 2)))
        errors = dict(se, Rho_S=float(np.sqrt(rho_cov[0, 0])), Rho_L=float(np.sqrt(rho_cov[1, 1])),
                      Drift=float(np.std(r)) / np.sqrt(len(r)), **nig_se)
        values = dict(theta, Rho_S=float(rho[0]), Rho_L=float(rho[1]), Drift=drift, **nig)
        logging.info(
            'LogVar2FJ history %s: %s on %d days, %d measured (%d events); loglik %.2f',
            name, mode, len(r), int(seen.sum()), int(event.sum()), loglik)
        for row in (('Kappa_S', 'Sigma_S', 'Rho_S'), ('Kappa_L', 'Sigma_L', 'Rho_L'),
                    ('L', 'Sigma_U', 'Drift')) + (self.NIG_NAMES,):
            logging.info('  ' + '   '.join('%s %+.4f +- %.4f' % (n, values[n], errors[n])
                                           for n in row))
        pinned = [n for n in se if not self.HIST_BOX[n][0] < theta[n] < self.HIST_BOX[n][1]]
        logging.info(
            '  c %.4f (ridge %.3g, shock sd fast %.4f slow %.4f - what the smoother left of a '
            'unit innovation, divided out of the emitted column), eps sd %.4f, filtered h against '
            'RV %.4f RMS in logs%s', c, ridge, float(shocks[:, 0].std()), float(shocks[:, 1].std()),
            float(eps.std()),
            float(np.sqrt(np.mean((np.log(h[seen]) - (y[seen] - theta['Offset'])) ** 2))),
            '; ON ITS BOX BOUND: ' + ', '.join(pinned) if pinned else '')
        logging.info(
            '  residual: NIG loglik %.2f against the Gaussian %.2f on the same remainder, a gain '
            'of %.2f nats over 2 parameters; clock share %.4f against the model\'s c %.4f, which '
            'is what the smoothed shocks left in it; %d days a %g sigma mask would have thrown '
            'away, and none is masked%s%s', nig_loglik, gauss_loglik, nig_loglik - gauss_loglik,
            nig['C_Eff'], c, outliers, threshold,
            '' if nig['C_Eff'] < 2.0 * c else
            '. THE REMAINDER IS MOSTLY LEVERAGE - its clock is {:.1f}x the model\'s c, so Alpha '
            'and Beta are the REMAINDER\'s law and not the residual\'s, Alpha reading toward '
            'Gaussian; Alpha crosses as a SEED for that reason'.format(nig['C_Eff'] / c),
            '' if self.NIG_MIN * 1.001 < nig['Alpha'] < self.NIG_MAX * 0.999
            else '; ALPHA ON ITS BOX BOUND')
        for n, q in sorted(self.implied().items()):
            note = ''
            if n == 'Alpha' and not 0.5 <= abs(values[n] / q if q else 0.0) <= 2.0:
                note = (' - FLAGGED past 2x: alpha^P is a SEED and a sanity check, Esscher '
                        'invariance being an assumption about the risk premium')
            elif n == 'Beta':
                note = (' - reported, NEVER crossed: an Esscher tilt moves beta by one unit at '
                        'most, so the P and Q skews are not the same number')
            logging.info('  P vs Q %s: %+.4f against %+.4f, ratio %+.4f%s', n, values[n], q,
                         values[n] / q if q else float('nan'), note)
        logging.info(
            '  particle gate: %s - %d particles x 4 replicates, loglik %.2f (replicate sd %.2f) '
            "against the Kalman's %.2f, h path %.2f%% RMS",
            'PASS' if miss < 0.10 else 'FAIL', int(self.param['Particle_Count']),
            pf_loglik.mean(), pf_loglik.std(ddof=1), loglik, 100.0 * miss)
        if miss >= 0.10:
            raise ValueError(
                "{}: the particle filter reads the filtered h path {:.1f}% RMS from the Kalman's, "
                'past the 10% it is gated at. The two agree only where the linear '
                'measurement carries the whole of the variance, and nothing is masked out of it '
                'now, so what is wrong is the MEASUREMENT: sigma_u {:.4f} on the {} estimator, '
                'against 2.22 for squared returns and 0.8 for a finely printed bar'.format(
                    name, 100.0 * miss, theta['Sigma_U'], mode))

        for n, q in sorted(sector.items()):
            logging.info('  scaled to the sector: %s %+.4f -> %+.4f, ratio %+.4f', n, values[n], q,
                         q / values[n] if values[n] else float('nan'))

        param = dict({n: float(v) for n, v in dict(values, **sector).items()},
                     **{n + '_SE': float(errors[n]) for n in errors})
        param.update({'Measurement': mode, 'Outlier_Count': outliers, 'C': c,
                      'Jump_Threshold': threshold, 'Log_Likelihood': loglik,
                      'Residual_Log_Likelihood': nig_loglik,
                      'Gaussian_Log_Likelihood': gauss_loglik,
                      'Calibration_DT_Years': delta})
        # the four innovations in `LogVar2FJImpliedSpotModel.correlation_name`'s own order, each
        # unit-variance, so a row estimated here is the row the outer process realises
        columns = {name: eps, name + '.S': shocks[:, 0] / shocks[:, 0].std(),
                   name + '.L': shocks[:, 1] / shocks[:, 1].std(), name + '.G': g_eps}
        return utils.CalibrationInfo(param, np.eye(4).tolist(), pd.DataFrame(
            columns, index=start_of_return(bar.index[1:-1], bar.index)).loc[keep])


class LogVar2FJSpotCalibration(LogVar2FJCalibration):
    """`LogVar2FJSpotModel` by its own likelihood: the parent's filter, `step`, on another market's
    bar beside the fix and on the fix's own return, every parameter fitted, the block written with
    the filter's state after the last row."""
    documentation_calibration = ('Commodity Spot', [
        'Estimates [`LogVar2FJSpotModel`](../theory/asset_pricing.md#logvar2fjspotmodel) on the filter of',
        '[LogVar2FJCalibration](asset_pricing.md#logvar2fjcalibration). The factor\'s column is the',
        "fix and `<factor>,HIGH`, `,LOW` and `,CLOSE` another market's bar (PL1 for the LBMA fix), each on its",
        "own day. Row $t$ measures its log variance twice: with the bar of the row before, which closes",
        "after the fix, $y_t=\\log(\\mathrm{GK}_{t-1}/\\delta)$, its close-to-close term on the last close the",
        "bar carries; and with its own log return, a Laplace step on $\\log v$ whose shock then loads on the",
        "state's by $\\rho_s$ and $\\rho_\\ell$ into the next row. A blank or flat bar and a repeated fix",
        "measure nothing. All nine parameters, the Offset of the bar against the fix and both rhos signed,",
        'maximise that likelihood by L-BFGS-B on numerical gradients from two starts, the better kept,',
        '$\\kappa_s,\\sigma_s,\\kappa_\\ell,\\sigma_\\ell,\\sigma_u$ in logs inside its box, $\\kappa_s$ under',
        '`Kappa_S_Max`, the Offset in $[-3,3]$, each rho in $[-0.9,0.9]$ and the pair scaled onto',
        "$\\rho_s^2+\\rho_\\ell^2\\le1-C_{min}$: $\\kappa_\\ell,\\sigma_\\ell$ on `Slow_Window_Years`, then the rest on",
        '`Window_Years` at those two. It writes the nine, `Drift` (the mean return), `Mu` 0 and the state the',
        'filter leaves after the last row, `S0`, `Ell0` and `State_Cov`; `delta` is the return over the',
        "filter's predicted sd, the correlation loading it on the return row alone. No standard errors are",
        'written. On the platinum archive $\\kappa_s$ lands on its ceiling in nearly every five-year fit: the',
        "fix's return shares the afternoon of the bar before it, which the likelihood reads as a fast factor.",
        '**Held by** `tests/test_logvar2fj_spot.py::test_the_fit_writes_the_filter_s_state_after_its_last_row`.',
        '',
        '**Tuning.**',
        '',
        '| Field | Default | Role |',
        '|---|---|---|',
        '| `Window_Years` | 0 | Years the fit reads back from the last row, 0 every row |',
        '| `Slow_Window_Years` | 0 | Years the fit takes $\\kappa_\\ell,\\sigma_\\ell$ from, 0 the one window |',
        "| `Kappa_S_Max` | 120 | The ceiling on $\\kappa_s$ |",
        ])
    model_type = 'LogVar2FJSpotModel'
    num_factors = 3
    fields = [
        F('Window_Years', 'Float', default=0.0, description='Years the fit reads back from the last row, 0 all'),
        F('Slow_Window_Years', 'Float', default=0.0,
          description='Years the fit takes Kappa_L and Sigma_L from, 0 the one window'),
        F('Kappa_S_Max', 'Float', default=120.0, description="The ceiling on Kappa_S, per year")
    ]
    #: the fit's names in the order it searches them, the ones it searches in logs, its box and two
    #: starts, a daily and a monthly fast factor, the better fit kept
    SPOT_NAMES = ('Kappa_S', 'Sigma_S', 'Kappa_L', 'Sigma_L', 'L', 'Sigma_U', 'Offset', 'Rho_S', 'Rho_L')
    SPOT_LOGGED = ('Kappa_S', 'Sigma_S', 'Kappa_L', 'Sigma_L', 'Sigma_U')
    SPOT_BOX = dict(LogVar2FJCalibration.HIST_BOX, Offset=(-3.0, 3.0), Rho_S=(-0.9, 0.9), Rho_L=(-0.9, 0.9))
    SPOT_STARTS = (dict(Kappa_S=87.0, Sigma_S=4.9, Kappa_L=0.98, Sigma_L=0.85, Sigma_U=0.6, Offset=0.0, Rho_S=-0.05,
                        Rho_L=0.0),
                   dict(Kappa_S=10.0, Sigma_S=1.5, Kappa_L=0.5, Sigma_L=0.6, Sigma_U=0.8, Offset=0.0, Rho_S=0.0, Rho_L=0.0))

    @staticmethod
    def measured(px, high, low, close, delta):
        """Each row's measurements off the fix `px` and the bar of another market beside it: the
        previous row's Garman-Klass variance, the bar closing after this row's fix, as
        log(variance / delta) with the close-to-close term on the last close the bar series carries,
        and the row's own log return; NaN where the row carries none - no bar, a blank or flat bar,
        a repeated fix."""
        before = pd.Series(close).ffill().shift().to_numpy()
        rv = LogVar2FJCalibration.MEASURES['Garman_Klass'][1](None, high, low, close, before)
        with np.errstate(invalid='ignore', divide='ignore'):
            y = np.log(np.where(rv > 0.0, rv, np.nan) / delta)
            r = np.diff(np.log(px))
        return [math.nan] + y[:-1].tolist(), [math.nan] + np.where(r != 0.0, r, np.nan).tolist()

    def spot_fit(self, y, r, free, base):
        """`base` with `free` maximising `filter`'s likelihood of the bars `y` and the returns `r` on
        numerical gradients from the two starts, `L` from the returns' variance."""
        from scipy.optimize import minimize
        seen, rows = [x == x for x in y], [x for x in r if x == x]
        logged = [n in self.SPOT_LOGGED for n in free]
        bounds = dict(self.SPOT_BOX, Kappa_S=(self.SPOT_BOX['Kappa_S'][0], float(self.param['Kappa_S_Max'])))
        box = [tuple(np.log(bounds[n])) if g else bounds[n] for n, g in zip(free, logged)]

        def theta(z):
            th = dict(base, **{n: math.exp(v) if g else float(v) for n, v, g in zip(free, z, logged)})
            q = th['Rho_S'] ** 2 + th['Rho_L'] ** 2
            if q > 1.0 - utils.LogVar2FJ.C_MIN:
                th['Rho_S'], th['Rho_L'] = (th[x] * math.sqrt((1.0 - utils.LogVar2FJ.C_MIN) / q)
                                            for x in ('Rho_S', 'Rho_L'))
            return th

        def negative(z):
            th = theta(z)
            return -self.filter(y, seen, th, th['Calibration_DT_Years'], th['Offset'], r)[0] / len(y)

        best = None
        for x in self.SPOT_STARTS:
            x = dict(x, L=math.log(float(np.var(rows)) / base['Calibration_DT_Years']))
            res = minimize(negative, np.clip([math.log(x[n]) if g else x[n] for n, g in zip(free, logged)],
                                             *np.array(box).T), method='L-BFGS-B', bounds=box,
                           options=dict(maxiter=600, ftol=1e-11, gtol=1e-7))
            best = res if best is None or res.fun < best.fun else best
        bound = [n for n, v, (a, b) in zip(free, best.x, box) if min(v - a, b - v) < 1e-5]
        logging.info('LogVar2FJ spot fit of %s on %d rows, %d bars, %d returns: loglik %.2f%s', ', '.join(free),
                     len(y), sum(seen), len(rows), -best.fun * len(y), '; on its bound: ' + ', '.join(bound) if bound else '')
        return theta(best.x)

    def calibrate(self, data_frame, vol_shift, num_business_days=252.0):
        """Kappa_L and Sigma_L off the slow window, the rest off `Window_Years`, each by the
        likelihood of bars and returns; the block written is the process's with the filter's state
        after the last row."""
        delta = 1.0 / float(num_business_days)

        def window(years):
            name = data_frame.columns[0]
            frame = data_frame[data_frame.index > data_frame.index[-1] - 365.25 * years] if years else data_frame
            return (frame,) + tuple(self.measured(*(frame[name + x].values for x in ('', ',HIGH', ',LOW', ',CLOSE')),
                                                  delta))

        slow, base, held = float(self.param['Slow_Window_Years']), {'Calibration_DT_Years': delta}, {}
        if slow:
            _, y, r = window(slow)
            th = self.spot_fit(y, r, self.SPOT_NAMES, dict(base, Drift=float(np.nanmean(r))))
            held = {'Kappa_L': th['Kappa_L'], 'Sigma_L': th['Sigma_L']}
        frame, y, r = window(float(self.param['Window_Years']))
        theta = self.spot_fit(y, r, [n for n in self.SPOT_NAMES if n not in held],
                              dict(base, Drift=float(np.nanmean(r)), **held))
        ahead = self.filter(y, [x == x for x in y], theta, delta, theta['Offset'], r)[3]
        logging.info('LogVar2FJ spot %s: %s', frame.columns[0], ' '.join('%s %.4g' % (n, theta[n]) for n in self.SPOT_NAMES))
        keep = [t for t in range(1, len(r)) if r[t] == r[t]]
        eps = [(r[t] - theta['Drift']) * math.exp(-0.5 * (ahead[t - 1][0] + ahead[t - 1][1])) / math.sqrt(delta)
               for t in keep]
        return utils.CalibrationInfo(
            dict(theta, S0=ahead[-1][0], Ell0=ahead[-1][1], State_Cov=list(ahead[-1][2:]), Mu=0.0),
            [[1.0], [0.0], [0.0]],
            pd.DataFrame({frame.columns[0]: eps}, index=start_of_return(frame.index[keep], frame.index)))


class LogVar2FJImpliedSpotModel(StochasticProcess):
    """The xVA outer process of the LogVar2FJ model - the pricer's OWN walk on the trading day.

    An IMPLIED process reading the calibrated `LogVar2FJModelParameters` factor the OSS pricers
    consume, off `implied_tensor` so CVA vega reaches the SINGLE shared leaf; the carry comes from
    the underlying's own curves as `GBMAssetPriceTSModelImplied` takes it, per path where they are
    simulated. Whole trading days span each scenario interval and the remainder is ONE shorter
    step: the OU transitions are exact at any delta and the residual's clock is linear in it, so
    the fractional step is exact rather than blended.

    FOUR SUB-FACTORS PER NAME, so nothing in a step is private and the return correlation is a
    function of the declared rows alone. The framework hands one normal per sub-factor per
    scenario step and this process asks for all four: the return's Gaussian given the mixer (the
    row the implied GBM answers), each log-variance factor's own interval transition, and the
    mixer through its own quantile. Each variance factor's node-to-node step is the EXACT OU
    transition on the scenario interval driven by its framework normal; the daily path inside the
    interval is the OU bridge between those endpoints, its bridge noise the segment generator's as
    before, so node placement and the bridge move no endpoint.

    The daily shocks come from a `torch.Generator` per CALENDAR-ANCHORED segment of
    `pricing.LogVar2FJKit.CHECKPOINT_STEPS` days: never stored, redrawn inside the checkpoint's recompute,
    and grid-invariant - a day's shock is a function of the DAY, not of where the scenario nodes
    fall. `-eta` on the antithetic half, as the framework mirrors its own normals; the mixer is
    `Phi` of the fourth normal in DOUBLE, which mirrors as `1 - u` for free.
    `Checkpoint_Outer_Walk` (default Yes) puts the walk and the mixer under the non-reentrant
    checkpoint so the CVA's double backward passes through them. There is no drift correction and
    none is owed: the leverage factors have conditional mean one and `mu_A` forces the residual's.

    Replay is REFUSED - the variance is autonomous, so the state is not a function of realised
    returns (`reseed_from_path`).
    """

    documentation = ('Asset Pricing', [
        'The xVA scenario generator of the [LogVar2FJ model](stochastic_volatility.md). The state',
        'is two mean-reverting log-variance factors and the return over a scenario interval is,',
        'GIVEN the daily shocks and that interval\'s own inverse-Gaussian mixer $G_j$, exactly',
        'Gaussian:',
        '',
        '$$ \\log\\frac{S_{t_{j+1}}}{S_{t_j}} = b_j + M^{lev}_j + \\mu_{A_j} + \\beta_j G_j'
        ' + \\sqrt{G_j}\\,Z_j $$',
        '',
        'where $b_j$ is the carry read off the underlying\'s own zero and dividend curves between',
        'the spot dates of $t_j$ and $t_{j+1}$, the factor\'s **Settlement_Days** business days on,',
        '$M^{lev}_j$ the compensated leverage sum over the interval\'s trading days and $Z_j$ the',
        'framework\'s correlated Gaussian for this factor. The parameters are the calibrated',
        '`LogVar2FJModelParameters` factor the pricing kit reads, so the scenario generator and',
        'the pricer are ONE model on one set of AAD leaves.',
        '',
        'The process takes FOUR framework normals a step - $Z_j$, each log-variance factor\'s own',
        'interval transition and the mixer through its quantile - so every die of a step is a',
        'declared row and a cross-factor correlation is realised as it is declared.'])

    factor_types = ('EquityPrice', 'FxRate')
    fields = []

    #: The pricer's own mixer draw and shock stream, bound here as methods: outer == inner ==
    #: pricer is STRUCTURAL, so neither the root nor the draws have a second spelling.
    residual = pricing.LogVar2FJKit.residual
    draws = pricing.LogVar2FJKit.draws

    def __init__(self, factor, param, implied_factor=None):
        super(LogVar2FJImpliedSpotModel, self).__init__(factor, param)
        self.implied = implied_factor
        self.factor_type = None if factor is None else factor.__class__.__name__
        # the direct axis: a deal paying on 1/S carries that measure change inside its own pricer
        self.invert = False

    @staticmethod
    def num_factors():
        return 4

    @property
    def steps_per_year(self):
        """The fitted block's own trading-day clock, off the parameter factor - the step IS the
        trading day, and the scenario grid steps the one the parameters mean."""
        return float(self.implied.declared['Steps_Per_Year'])

    @property
    def correlation_name(self):
        # the return row keeps the key the implied GBM answers - a correlation is the factor's -
        # and the two log-variance shocks and the mixer are sub-factors of that same object
        return 'LognormalDiffusionProcess', [(), ('S',), ('L',), ('G',)][:self.num_factors()]

    def parameters(self, implied_tensor, shared):
        """`(structural facts, leaves)` the walk reads: the parameter factor's own."""
        return self.implied.curve_tenors(), implied_tensor

    def state0(self):
        """The `(ell, s)` a path starts from where no seed is published: the level, at rest."""
        return self.curve[0], 0.0

    def innovations(self, block):
        """The return's Gaussian given the mixer and the two variance transitions (slow, fast)."""
        return block[0], torch.stack([block[2], block[1]])

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        """The carry curves - the underlying's own, `GBMAssetPriceTSModelImplied`'s pair."""
        if self.factor_type == 'EquityPrice':
            self.r_t = get_equity_zero_rate_factor(
                factor.name, static_ofs, stoch_ofs, all_tenors, all_factors)
            self.q_t = get_dividend_rate_factor(factor.name, static_ofs, stoch_ofs, all_tenors)
        elif self.factor_type == 'FxRate':
            self.r_t = get_fx_zero_rate_factor(
                self.base_currency, static_ofs, stoch_ofs, all_tenors, all_factors)
            self.q_t = get_fx_zero_rate_factor(
                factor.name, static_ofs, stoch_ofs, all_tenors, all_factors)
        else:
            raise Exception('LogVar2FJImpliedSpotModel prices {}, not {}'.format(
                ' or '.join(self.factor_types), self.factor_type))

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """The trading-day clock between scenario nodes, the five curves read on it and the
        residual draws each interval owes.

        The curves are read at ABSOLUTE times - `xi` on its segments, the four levers on their
        calendar buckets - and a bucket knot inside a scenario interval CUTS that interval's clock
        into two residual draws under one Gaussian, never a law read at the wrong bucket. A
        zero-length interval (the t=0 anchor) takes no draw at all.
        """
        self.z_offset = process_ofs
        self.scenario_horizon = time_grid.scen_time_grid.size
        structural, implied_tensor = self.parameters(implied_tensor, shared)
        self.gaussian = str(structural['Residual_Law']) == 'Gaussian'
        self.curves = {c: utils.TermStructure(structural[c], implied_tensor[c])
                       for c in utils.LogVar2FJ.CURVE_NAMES}
        self.params = dict({x: implied_tensor[x] for x in utils.LogVar2FJ.PARAM_NAMES},
                           **{x: utils.LogVar2FJ.declared(structural.get(x))
                              for x in utils.LogVar2FJ.STRUCTURAL_NAMES})
        self.spot0 = tensor
        self.step_carry(ref_date, time_grid, shared)
        # the scenario grid a PRICER row matches itself against, in DOUBLE whatever the calculation
        # runs in: the match is a day count applied to both sides, and float32 rounding at a year
        # fraction is already wider than the tolerance it is matched within
        self.days = shared.one.new_tensor(
            time_grid.scen_time_grid.astype(np.float64), dtype=torch.float64)

        origin, self.years = self.clock(ref_date, time_grid, shared)
        sub = utils.substep_schedule(self.years * self.steps_per_year)
        step = np.concatenate([np.array(x) for x in sub]) / self.steps_per_year
        # the clock's times on the base calendar the curves are of, a fork's grid `origin` years in
        at = origin + np.concatenate([[0.0], np.cumsum(step)])
        # the clock, the curves read on it and the Jensen term in DOUBLE, cast ONCE into the job's
        # dtype (`HullWhite1FactorInterestRateModel.precalculate`'s pattern): the walk multiplies
        # and adds these and computes none of them
        self.wide = shared.one.new_tensor(step, dtype=torch.float64)
        t = shared.one.new_tensor(at, dtype=torch.float64)
        self.deltas = self.wide.to(shared.one.dtype)
        self.levers = {x: self.curves[x].at(t[:-1])
                       for x in pricing.LogVar2FJKit.step_names}
        self.log_xi = torch.log(utils.LogVar2FJ.wide(self.curves['Xi_Curve'].at(t)))
        self.curve, spread = self.level((0.0, 0.0))
        edge = np.cumsum([0] + [len(x) for x in sub]).tolist()
        # each factor's spread at every scenario node, which a pricer starting from the state there
        # builds its level from (`pricing.LogVar2FJKit.carried`)
        self.spread = spread[:, edge[1:]].T
        self.spans = list(zip(edge[:-1], edge[1:]))
        bucket, self.pieces = self.curves['Alpha'].index_at(at[:-1]), []
        for first, last in self.spans:
            rows, a = [], first
            for b in range(first + 1, last + 1):
                if b == last or bucket[b] != bucket[a]:
                    if step[a:b].sum() > 0.0:
                        rows.append((a, b, int(bucket[a])))
                    a = b
            self.pieces.append(rows)
        self.loadings = self.bridge(self.wide, shared)
        self.n_extra = 0 if self.gaussian else sum(max(len(x) - 1, 0) for x in self.pieces)
        if self.n_extra:
            logging.info('%s: a calendar bucket knot cuts %d scenario intervals, whose SECOND '
                         'mixer is the segment stream\'s own uniform and not a framework normal',
                         utils.check_tuple_name(self.factor_key), self.n_extra)
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            # the clock this grid actually built - the one thing a surprising scenario grid hides
            logging.debug('LogVar2FJ outer %s: %d nodes, %d daily steps, %d residual draws, day '
                          'fractions %s', utils.check_tuple_name(self.factor_key),
                          self.scenario_horizon, len(step),
                          0 if self.gaussian else sum(len(x) for x in self.pieces),
                          sorted({round(float(x) * self.steps_per_year, 6) for x in step}))

    def clock(self, ref_date, time_grid, shared):
        """`(origin, years)`: the years from the base date to the grid's own, and each scenario
        row's years since the row before, both on the parameter factor's day count, the one its
        knots are in."""
        years = utils.DayCount.accrual(
            ref_date, time_grid.scen_time_grid, self.implied.get_day_count())
        return accrued_origin(self.implied, ref_date, time_grid), np.diff(np.insert(years, 0, 0.0))

    def level(self, start):
        """`(L*, spread)` on the clock: the level the slow factor reverts to at each step time,
        `L*(u) = log xi(u) - Var(u)/2`, and each factor's spread `Var`, `[2, n+1]`, built from
        `start`, the `(Var l, Var s)` the state holds at the grid's first node: none at rest, the
        outer path's at a fork's node, so a fork reverts to the outer's own level."""
        spread = utils.LogVar2FJ.state_variance(
            dict(self.params, Sigma_S=self.levers['Sigma_S']), self.wide, start)
        return (self.log_xi - 0.5 * spread.sum(0)).to(self.deltas.dtype), spread

    def bridge(self, wide, shared):
        """Each daily step's loading on its own scenario interval's OU transition, `[2, n]` in the
        walk's draw order (slow, fast), a UNIT vector over every interval.

        `u_k = exp(-kappa (t_b - t_{k+1})) w_k / w_interval`, so conditioning the free daily shocks
        on `u'e = Z` leaves the endpoint `phi y_a + w_interval Z` - a function of the previous
        endpoint and the framework normal alone, with node placement and the bridge moving no
        endpoint. One step an interval gives `u = 1` exactly: the framework normal IS the day's
        shock. In DOUBLE and cast ONCE, being a function of the grid and the parameters.
        """
        at = torch.cat([wide.new_zeros(1), wide.cumsum(0)])
        rows = []
        # flattened as `utils.LogVar2FJ.state_variance` flattens: a scalar leaf arrives as [1, 1] to broadcast
        # against the walk's state, and would slice the wrong axis here
        for name, sigma in (('Kappa_L', self.params['Sigma_L']),
                            ('Kappa_S', self.levers['Sigma_S'])):
            kappa = utils.LogVar2FJ.wide(self.params[name]).reshape(-1)
            w = utils.LogVar2FJ.ou_step_weights(kappa, utils.LogVar2FJ.wide(sigma), wide)[1].reshape(-1)
            columns = []
            for first, last in self.spans:
                v = torch.exp(-kappa * (at[last] - at[first + 1:last + 1])) * w[first:last]
                norm = torch.sqrt((v * v).sum())
                columns.append(v / norm if float(norm) > 0.0 else torch.zeros_like(v))
            rows.append(torch.cat(columns))
        return torch.stack(rows).to(shared.one.dtype)

    def segment(self, key, offset, shape, mirror, params, curve, deltas, l, s, load, free, node):
        """One CALENDAR-ANCHORED segment of the walk, drawn WHOLE and read at this block's own
        columns - which is what makes a day's shock a function of the day rather than of where the
        scenario nodes fell - with each factor's draws CONDITIONED on its interval's framework
        normal, `e = z - u (u'z) + u Z`, which is the OU bridge between the endpoints that normal
        fixes. Spelled in that order so a one-step interval returns `Z` to the last bit."""
        z = self.draws(key, shape + [pricing.LogVar2FJKit.CHECKPOINT_STEPS], deltas, mirror)
        n = int(deltas.shape[0])
        u = load.reshape([2] + [1] * len(shape) + [n])
        eta = z[..., offset:offset + n] - u * free.unsqueeze(-1) + u * node.unsqueeze(-1)
        return utils.LogVar2FJ.walk(params, curve, deltas, eta[0], eta[1], (l, s), False)

    def project(self, key, offset, shape, mirror, deltas, load):
        """`u'z` over one segment, per factor - the component of the free draws the bridge
        replaces with the interval's framework normal."""
        z = self.draws(key, shape + [pricing.LogVar2FJKit.CHECKPOINT_STEPS], deltas, mirror)
        n = int(load.shape[-1])
        return (z[..., offset:offset + n] * load.reshape([2] + [1] * len(shape) + [n])).sum(-1)

    def mixers(self, shared_mem, shape, mirror):
        """The uniforms the EXTRA residual draws take - one per bucket knot cutting a scenario
        interval's clock in two - on `quasi_rng`, in the calc's own orientation and IN DOUBLE, with
        `1 - u` on the antithetic half. Every interval's FIRST draw takes the framework's own
        mixer normal instead."""
        if not self.n_extra:
            return None
        u = shared_mem.quasi_rng(self.n_extra, int(np.prod(shape)))[2].transpose(0, 1).reshape(
            [self.n_extra] + shape)
        return torch.cat([u, 1.0 - u], dim=-1) if mirror else u

    def generate(self, shared_mem):
        """Walk the daily clock between scenario nodes and return the spot path.

        FOUR ROWS of the correlated block, in `correlation_name`'s own order: the return's Gaussian
        given the mixer, the fast and slow log-variance transitions - stacked here in the walk's
        draw order (slow, fast) - and the mixer through `Phi` in DOUBLE, whose antithetic half is
        `1 - u` because the framework mirrors `Z`.

        Dual-mode on `Z.ndim` - outer (T, B) or inner MC (T, B, B2) - with the antithetic half
        detected on the LAST axis, the one the framework mirrors on in both modes.
        """
        block = shared_mem.t_random_numbers[
                self.z_offset:self.z_offset + self.num_factors(), :self.scenario_horizon]
        Z, node = self.innovations(block)
        batch, check = list(Z.shape[1:]), getattr(shared_mem, 'checkpoint_outer_walk', True)
        h = batch[-1] // 2
        mirror = not batch[-1] % 2 and torch.equal(Z[..., :h], -Z[..., h:])
        shape = batch[:-1] + [h] if mirror else list(batch)
        u = None if self.gaussian else utils.norm_cdf(block[3].to(torch.float64))
        extra = self.mixers(shared_mem, shape, mirror)
        # the segment stream's own key, off the plain generator, so a deterministic batch derives
        # it from that batch's seed and a checkpoint's recompute redraws exactly what it drew
        seed = int(torch.randint(1 << 42, (1,)).item()) << 20
        step = pricing.LogVar2FJKit.CHECKPOINT_STEPS

        def run(fn, *args):
            return torch.utils.checkpoint.checkpoint(
                fn, *args, use_reentrant=False, preserve_rng_state=False) if check else fn(*args)

        # a fork starts each outer path's row from that path's own state, broadcast over its draws
        mode = 'inner' if Z.ndim > 2 else 'outer'
        start = [shared_mem.t_Scenario_Buffer.get((self.factor_key, x + mode)) for x in ('ell0_', 's0_')]
        l, s = (torch.zeros(batch, dtype=Z.dtype, device=Z.device) + (
            x if y is None else y.reshape(list(y.shape) + [1] * (Z.ndim - 1 - y.dim()))) for x, y in zip(self.state0(), start))
        # and continues the spread the outer built to its node, the first of its seeded node series
        seeded = shared_mem.t_Scenario_Buffer.get((self.factor_key, 'lv_spread'))
        curve = self.curve if mode == 'outer' or seeded is None else self.level(seeded[0])[0]
        M, var, ell, fast, drawn = [], [], [], [], 0
        for j, rows in enumerate(self.pieces):
            m, v = torch.zeros_like(l), torch.zeros_like(l)
            # the whole interval's free component along each loading, before any of it is walked
            free, a = 0.0, rows[0][0] if rows else 0
            while rows and a < rows[-1][1]:
                b = min((a // step + 1) * step, rows[-1][1])
                free, a = free + run(self.project, seed + a // step, a % step, shape, mirror,
                                     self.deltas[a:b], self.loadings[:, a:b]), b
            for piece, (first, last, bucket) in enumerate(rows):
                clock, a = torch.zeros_like(l), first
                while a < last:
                    b = min((a // step + 1) * step, last)
                    dm, dA, l, s = run(
                        self.segment, seed + a // step, a % step, shape, mirror,
                        dict(self.params, **{x: self.levers[x][a:b]
                                             for x in pricing.LogVar2FJKit.step_names}),
                        curve[a:b + 1], self.deltas[a:b], l, s,
                        self.loadings[:, a:b], free, node[:, j])
                    m, clock, a = m + dm, clock + dA, b
                mix = None if self.gaussian else (u[j] if not piece else extra[drawn])
                drift, G = run(self.residual, clock, self.curves['Alpha'].values[bucket],
                               self.curves['Beta'].values[bucket], mix)
                m, v, drawn = m + drift, v + G, drawn + bool(piece)
            M.append(m)
            var.append(v)
            ell.append(l)
            fast.append(s)

        carry = self.carry(shared_mem, batch)
        spot = self.spot0 if Z.ndim == 2 else self.spot0.reshape(-1, 1)
        path = spot * torch.exp(torch.cumsum(
            carry + torch.stack(M) + utils.sqrt_or_zero(torch.stack(var)) * Z, dim=0))
        # the revealed state, B-last: ON THE TAPE in the buffer a pricer row starts from, which moves
        # with every leaf the walk reads; DETACHED for the state readers below
        state = [torch.stack(ell), torch.stack(fast)]
        self.last_state = [x.detach() for x in state]
        for name, value in zip(('lv_ell', 'lv_s'), state):
            shared_mem.t_Scenario_Buffer[(self.factor_key, name)] = value.unsqueeze(1)
        if mode == 'outer':
            # the node series the state is read on; a fork reads the outer's, which it continues
            shared_mem.t_Scenario_Buffer[(self.factor_key, 'lv_days')] = self.days
            shared_mem.t_Scenario_Buffer[(self.factor_key, 'lv_spread')] = self.spread
        return path

    @classmethod
    def privileged_layout(cls, param):
        return {'ell': 1, 's': 1}

    def privileged_factors(self, simulated):
        """The revealed state in the JOB's dtype - it is the walk's own coordinate, not a critic
        feature the process gets to round."""
        return {name: value.unsqueeze(-1) for name, value in zip(('ell', 's'), self.last_state)}

    def reveal_state_at(self, t, buffer):
        """State-first / price-last: `(ell_t, s_t)` is this model's SUFFICIENT statistic - the
        variance is autonomous, so no function of the price replaces it - and the spot the last
        continuous coordinate. The defensive fallback is the calibrated start."""
        key = self.factor_key
        price = buffer[key][t].unsqueeze(0)
        ell, s = buffer.get((key, 'lv_ell')), buffer.get((key, 'lv_s'))
        block = (torch.cat([ell[t], s[t]]) if ell is not None and ell.dim() == price.dim() + 1
                 else torch.cat([torch.zeros_like(price) + self.curve[0],
                                 torch.zeros_like(price)]))
        return [(block, REVEAL_SUFFICIENT), (price, REVEAL_CONTINUOUS)]

    def inner_fork_seed(self, factor_key, outer_buf, t, leaves=None):
        """The outer path's `(ell_t, s_t)`, which the fork's walk starts from, and the outer's node
        series from the fork's node on, `lv_days` and `lv_spread`, as they stand: the walk continues
        the spread there, and a pricer row in the fork reads the forked state on them."""
        return {**{(factor_key, name): outer_buf[(factor_key, series)][t].reshape(-1)
                   for name, series in (('ell0_inner', 'lv_ell'), ('s0_inner', 'lv_s'))},
                **{(factor_key, name): outer_buf[(factor_key, name)][t:]
                   for name in ('lv_days', 'lv_spread')}}

    def outer_reseed(self):
        """t=0 state for the next outer run's burn-in: this run's terminal pair."""
        return {(self.factor_key, name): value[-1] for name, value in
                zip(('ell0_outer', 's0_outer'), self.last_state)}

    def reseed_from_path(self, simulated, shared_mem):
        """REFUSED, by the model: the log-variance carries its OWN two shocks, so the state is not
        a function of the realised returns."""
        raise Exception(
            '{} {}: an observed price path does not determine (ell, s). The '
            'log-variance carries its own two shocks, so the state is not a function of realised '
            'returns and recovering it is a FILTERING problem, not a replay - a particle filter in '
            'the `_forward_belief` pattern is the later item. Drive the scenario with a process '
            'whose state its path determines, or run this factor forward'.format(
                type(self).__name__, utils.check_tuple_name(self.factor_key)))

    def calibrated_annual_vol(self):
        """The first `xi` segment's vol - `xi` being the expected TOTAL forward variance."""
        return float(np.sqrt(self.implied.param['Xi_Curve'].array[0, 1]))

    def revealed_annual_vol(self, log_h):
        """`sqrt(exp(log h))` at `log_h = ell + s`: `h` is the ANNUALISED variance already."""
        return torch.sqrt(torch.exp(log_h))


class LogVar2FJSpotModel(LogVar2FJImpliedSpotModel):
    """LogVar2FJ's two log-variance factors on a commodity spot under the historical measure, the
    parameters the block's own, so a history fit needs no option quotes: a Gaussian residual, the
    slow factor reverting to the constant `L`, and the framework's row the TOTAL return's
    innovation, which the two variance shocks load on by `Rho_S` and `Rho_L`. The state the value
    net reads is the one a live desk has, the filter `advance` run on a bar measurement simulated
    beside the path; the calibration fits on PL1 bars and the replay filters them."""

    documentation = ('Asset Pricing', [
        'LogVar2FJ on a commodity spot under the historical measure, every parameter on its `Price Models`',
        'block, so a [history fit](../calibration/commodity_spot.md#logvar2fjspotcalibration) is a world with',
        'no option quotes. The annualised variance is $v=e^{s+\\ell}$, and over a step $\\delta$',
        '',
        "$$ s' = \\phi_s s + w_s\\eta_s,\\quad \\ell' = L + \\phi_\\ell(\\ell - L) + w_\\ell\\eta_\\ell,\\quad",
        "\\log\\frac{S'}{S} = \\mu\\delta - \\tfrac12 v\\delta + \\sqrt{v\\delta}\\,\\varepsilon $$",
        '',
        "with $\\phi=e^{-\\kappa\\delta}$, $w=\\sigma\\sqrt{(1-\\phi^2)/2\\kappa}$ and $\\varepsilon$ the framework's row",
        "for the spot, so a declared correlation is the TOTAL return's. The variance shocks load on it,",
        '$\\mathrm{corr}(\\varepsilon,\\eta_s)=\\rho_s$, $\\mathrm{corr}(\\varepsilon,\\eta_\\ell)=\\rho_\\ell$, through two',
        'idiosyncratic rows `.S` and `.L`: the leverage is a signed parameter of each world. The walk is',
        "[LogVar2FJ](stochastic_volatility.md)'s at a Gaussian residual and the constant level $L$, and the",
        'price is a martingale at `Mu` 0, whatever curves the factor states. **Held by**',
        '`tests/test_logvar2fj_spot.py::test_a_commodity_with_no_drift_is_a_martingale`. A view is a value',
        'stated on the block: every field is what the simulation reads.',
        '',
        '**The state is filtered.** A bar measures $y=s+\\ell+\\text{Offset}+\\sigma_u u$. Each step the filter',
        'updates the state with the bar that closed inside it, then with the step\'s log return by a Laplace',
        'step on $\\log v$, and carries it to the next step with the leverage the return implies, its moments',
        'under that posterior in lognormal closed form. The outer path and each fork simulate the bar beside',
        "the walk and filter it, an outer path from a draw of $N((S_0,\\ell_0),\\text{State\\_Cov})$, the filter",
        "state its block declares, a fork from the outer path's true state and its filter state, and the value",
        'net reads the filtered slow factor and the filtered total $s+\\ell$, never the true fast factor:',
        "three columns with the price against the GARCH spot's two, so a checkpoint fitted in either world",
        'is refused in the other. The walk and its filter step once a market day, the job\'s business days',
        'counted by `utils.trading_clock`: a weekend or holiday row moves nothing and measures nothing, as',
        'in the fit\'s archive and a replay. The state-gradient label leaves both columns to the value term. **Held',
        'by** `tests/test_logvar2fj_spot.py::test_a_fork_starts_from_the_outer_path_s_state`,',
        '`::test_the_outer_walk_starts_from_the_filter_state_its_block_declares`,',
        '`::test_the_outer_walk_realises_the_variance_and_leverage_its_filter_forecasts`,',
        '`::test_the_value_net_reads_the_filtered_state_and_refuses_a_garch_checkpoint`,',
        '`::test_the_simulated_filter_is_as_certain_as_a_replay_of_its_own_law`,',
        '`::test_every_batch_draws_its_own_outer_starts`.',
        '',
        '**Replay.** On an observed scenario the filter runs on the fix and the bar series the scenario',
        "states beside it (`<factor>,HIGH`, `,LOW`, `,CLOSE`, each on its own day) from the block's `S0`,",
        "`Ell0` and `State_Cov`, as the calibration runs it on the archive: a market row is one calibration",
        "step whose bar is the previous market row's, its close-to-close term on the last close the bar",
        "carries, and a row the scenario's `<factor>,Filled_Rows` marks forward-filled holds the row before",
        'while its bar, a CME print on a London holiday, is not read: the filter reads the bars of London market days',
        'alone, as the calibration\'s archive, which has no holiday rows, gives them. A repeated fix is no',
        'return, and the first row\'s bar is',
        'unmeasured. A scenario stating no bars filters the returns alone. The path\'s simulated state is',
        "dropped, and each fork of a replayed row draws its own start from the filter's posterior",
        '$N(\\text{mean}, P)$ off its anchor\'s two unread variance rows. **Held by**',
        '`tests/test_logvar2fj_spot.py::test_a_replay_is_the_filter_on_the_bars_before_each_fix`,',
        '`::test_a_replayed_fork_draws_its_state_from_the_filter_s_posterior`.',
        '',
        "**Not modelled:** the residual's tails; a time-varying level; the bar's noise sharing an afternoon",
        'with the return the filter reads beside it (their innovations correlate about 0.19 on the platinum',
        'archive), so the filter is overconfident by an unmeasured amount; the Laplace step, which leaves the',
        'filtered log variance low by 0.017 of its posterior sd on the test world and 0.087 with bars as',
        'noisy as `Sigma_U` 1.5, so the mixed forecast reads realised variance 0.9% and 6% low; and a',
        'row of more than one market day in the simulated filter, which reads the bar once a row.'])

    factor_types = ('CommodityPrice',)
    fields = [
        F('Kappa_S', 'Float', default=0.0, description='Fast reversion speed, per year'),
        F('Sigma_S', 'Float', default=0.0, description='Fast vol of log variance'),
        F('Kappa_L', 'Float', default=0.0, description='Slow reversion speed, per year'),
        F('Sigma_L', 'Float', default=0.0, description='Slow vol of log variance'),
        F('L', 'Float', default=0.0, description='Log annualised variance the slow factor reverts to'),
        F('Rho_S', 'Float', default=0.0, description='Correlation of the return with the fast shock'),
        F('Rho_L', 'Float', default=0.0, description='Correlation of the return with the slow shock'),
        F('Sigma_U', 'Float', default=0.0, description='Sd of the bar measurement of log variance'),
        F('Offset', 'Float', default=0.0, description='Mean of the bar measurement less the log variance'),
        F('Drift', 'Float', default=0.0, description='Mean log return a market row the filter centres on'),
        F('Mu', 'Float', default=0.0, description='Annualised log drift of the simulated price'),
        F('Ell0', 'Float', default=0.0, description='Filtered slow factor for the first step'),
        F('S0', 'Float', default=0.0, description='Filtered fast factor for the first step'),
        F('State_Cov', 'Table', default=[], description='Filter covariance (ss, sl, ll) for the first step'),
        F('Calibration_DT_Years', 'Float', default=1.0 / 252.0, description='Years in one market row')]

    @staticmethod
    def num_factors():
        return 3

    @property
    def steps_per_year(self):
        return 1.0 / float(self.param['Calibration_DT_Years'])

    def parameters(self, implied_tensor, shared):
        """The block as a one-bucket parameter factor with a Gaussian residual."""
        p = self.param
        curves = {'Xi_Curve': 1.0, 'Rho_S': p['Rho_S'], 'Beta': 0.0, 'Sigma_S': p['Sigma_S'], 'Alpha': 1.0}
        return (dict({c: np.zeros(1) for c in curves}, Residual_Law='Gaussian'),
                dict({c: shared.one.new_tensor([float(v)]) for c, v in curves.items()},
                     **{x: shared.one.new_tensor(float(p[x])) for x in utils.LogVar2FJ.PARAM_NAMES}))

    def precalculate(self, ref_date, time_grid, tensor, shared, process_ofs, implied_tensor=None):
        """The parent's walk at the constant level, and the filter's step over each scenario row."""
        super().precalculate(ref_date, time_grid, tensor, shared, process_ofs, implied_tensor)
        self.coef = [tuple(np.concatenate(LogVar2FJCalibration.ou_pair(self.param, x)).tolist())
                     + (x, float(self.param['Sigma_U']) ** 2) for x in self.years]

    def clock(self, ref_date, time_grid, shared):
        """`(0, years)`: no origin, the block's curves being one bucket the same at any time, and
        each row's market days in years, as the fit's archive and a replay count them."""
        days = utils.trading_clock(ref_date, time_grid, shared.business_day)[1]
        return 0.0, days * float(self.param['Calibration_DT_Years'])

    def level(self, start):
        """The constant `L` the slow factor reverts to, whatever spread the state holds."""
        curve, spread = super().level(start)
        return torch.full_like(curve, float(self.param['L'])), spread

    def state0(self):
        return float(self.param['Ell0']), float(self.param['S0'])

    def prior0(self):
        """The filter's state for the first step: the `(s, ell)` means and the covariance (ss, sl, ll)."""
        p = self.param
        return (float(p['S0']), float(p['Ell0'])) + tuple(float(x) for x in p['State_Cov'])

    def innovations(self, block):
        """The return's innovation and two idiosyncratic rows, rotated into the residual given the two
        variance shocks and those shocks, each loading on the return by its rho."""
        rs, rl = float(self.param['Rho_S']), float(self.param['Rho_L'])
        c, cs = math.sqrt(1.0 - rs * rs - rl * rl), math.sqrt(1.0 - rs * rs)
        e_s = rs * block[0] + cs * block[1]
        e_l = rl * block[0] + (c * block[2] - rs * rl * block[1]) / cs
        return (block[0] - rs * e_s - rl * e_l) / c, torch.stack([e_l, e_s])

    def calc_references(self, factor, static_ofs, stoch_ofs, all_tenors, all_factors):
        """No curve: the price drifts at the block's `Mu`."""

    def carry(self, shared_mem, batch):
        return self.spot0.new_tensor(float(self.param['Mu']) * self.years).reshape([-1] + [1] * len(batch))

    def generate(self, shared_mem):
        """The parent's walk, then the bar measurement simulated beside it and filtered: the filter
        state `(T, 5, ...batch)` is published as `lv_filter`, started from the block's, the burn-in's
        or, in a fork, the outer path's."""
        buf, key = shared_mem.t_Scenario_Buffer, self.factor_key
        z = shared_mem.t_random_numbers[self.z_offset + 1:self.z_offset + 3, 0]
        mode = 'inner' if z.dim() > 2 else 'outer'
        if (key, 'ell0_' + mode) not in buf:
            # the state is known only as a filter's, the block's on an outer path and a replayed fork's
            # anchor's: each path draws its own off the anchor's two variance rows, which the walk leaves unread
            f = (buf[(key, 'lv_filter0_inner')].unsqueeze(-1) if mode == 'inner' else z.new_tensor(self.prior0(), dtype=torch.float64)).double()
            l11 = utils.sqrt_or_zero(f[2])
            l21 = f[3] / l11.clamp_min(1e-300)
            buf[(key, 's0_' + mode)] = (f[0] + l11 * z[0].double()).to(z.dtype)
            buf[(key, 'ell0_' + mode)] = (f[1] + l21 * z[0].double()
                                          + utils.sqrt_or_zero(f[4] - l21 * l21) * z[1].double()).to(z.dtype)
        path = super().generate(shared_mem)
        ell, fast = (x.double() for x in self.last_state)
        seed = buf.get((key, 'lv_filter0_' + ('inner' if path.dim() > 2 else 'outer')))
        prior = list(self.prior0()) if seed is None else seed.double().reshape([5, -1] + [1] * (path.dim() - 2))
        with torch.no_grad():
            prior = [torch.zeros_like(ell[0]) + x for x in prior]
            log_px, noise = path.detach().double().log(), float(self.param['Sigma_U']) * torch.randn_like(ell)
            rows = [torch.stack(prior)]
            for j in range(1, len(ell)):
                if self.years[j]:                                # a row of no market time prints no bar or fix
                    bar = ell[j - 1] + fast[j - 1] + float(self.param['Offset']) + noise[j]
                    prior = LogVar2FJCalibration.step(self.param, self.coef[j], prior, bar,
                                                      log_px[j] - log_px[j - 1], float(self.param['Offset']), torch)[2]
                rows.append(torch.stack(prior))
        self.last_filter = torch.stack(rows).to(path.dtype)
        shared_mem.t_Scenario_Buffer[(self.factor_key, 'lv_filter')] = self.last_filter
        if path.dim() > 2 and logging.getLogger().isEnabledFor(logging.DEBUG):
            # each outer path's start, and the spread of its fork's log return to the successor and its years
            f = rows[0]
            logging.debug('LV_FORK %r', {'state': (ell[0] + fast[0])[:, 0].tolist(),
                                         'mean': (f[0] + f[1])[:, 0].tolist(),
                                         'var': (f[2] + 2.0 * f[3] + f[4])[:, 0].tolist(),
                                         'sd': log_px[-1].sub(log_px[0]).std(-1, correction=0).tolist(),
                                         'dt': float(self.years[1:].sum())})
        return path

    def reveal_state_at(self, t, buffer):
        """The filtered slow factor and the filtered total log variance, then the price."""
        f = buffer[(self.factor_key, 'lv_filter')][t]
        return [(torch.stack([f[1], f[0] + f[1]]), REVEAL_SUFFICIENT),
                (buffer[self.factor_key][t].unsqueeze(0), REVEAL_CONTINUOUS)]

    def inner_fork_seed(self, factor_key, outer_buf, t, leaves=None):
        """The outer path's state where it simulated one, and its filter state, which the fork's own
        filter starts from and a replay's fork draws its state from."""
        own = super().inner_fork_seed(factor_key, outer_buf, t, leaves) if (factor_key, 'lv_ell') in outer_buf else {}
        return {**own, (factor_key, 'lv_filter0_inner'): outer_buf[(factor_key, 'lv_filter')][t]}

    def outer_reseed(self):
        return {**super().outer_reseed(), (self.factor_key, 'lv_filter0_outer'): self.last_filter[-1]}

    def reseed_from_path(self, simulated, shared_mem):
        """The filter on the observed fix and the bars the scenario states beside it, from the block's
        state at row 0, each market row one step; a row the tape flags filled (`FILLED_ROWS`) holds
        the row before and its bar is not read, as the calibration's archive carries no such row. The
        path's simulated state is dropped: a replay has the filter's alone."""
        buf, key, n = shared_mem.t_Scenario_Buffer, self.factor_key, len(simulated)
        px = simulated.detach().reshape(n, -1)[:, 0].double().cpu().numpy()
        high, low, close = (np.asarray(buf.get((key, x), np.full(n, np.nan)), np.float64)
                            for x in ('HIGH', 'LOW', 'CLOSE'))
        market = [t for t, held in enumerate(self.filled_rows(shared_mem, n)) if not (t and held)]
        dt = float(self.param['Calibration_DT_Years'])
        y, r = LogVar2FJSpotCalibration.measured(px[market], high[market], low[market], close[market], dt)
        rows = [self.prior0()] + LogVar2FJCalibration.filter(
            y[1:], [x == x for x in y[1:]], self.param, dt, float(self.param['Offset']), r[1:], self.prior0())[3]
        rows = [rows[i] for i in np.searchsorted(market, np.arange(n), side='right') - 1]
        buf[(key, 'lv_filter')] = simulated.new_tensor(rows).reshape([n, 5] + [1] * (simulated.dim() - 1)).expand(
            n, 5, *simulated.shape[1:])
        buf.pop((key, 'lv_ell'))
        buf.pop((key, 'lv_s'))
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug('LV_REPLAY %s %r', utils.check_tuple_name(key), {'filter': rows})

    def calibrated_annual_vol(self):
        """sqrt(E[v]) under the stationary law."""
        p = self.param
        return float(np.sqrt(np.exp(p['L'] + 0.25 * (p['Sigma_S'] ** 2 / p['Kappa_S'] + p['Sigma_L'] ** 2 / p['Kappa_L']))))


class SuppliedValuesModel(StochasticProcess):
    """The values its calculation supplies (`calculation.ScenarioValuation`): one row, the date
    the calculation values on, and one path a scenario, the factor as that scenario's market
    states it. It draws nothing, has no dynamics and is no simulation's, so it is constructed by
    its calculation alone, never named in `Model Configuration`, and `generate` is all it does. Its
    `leaves` are the factor's compiled leaves, a surface stating parameters one a parameter."""

    #: The spots, each published on one value a scenario.
    SPOTS = ('CommodityPrice', 'EquityPrice', 'FxRate', 'ObservedBasis', 'PriceIndex')
    #: The factor types a scenario axis is carried for, each read off `t_Scenario_Buffer` where a
    #: process publishes it: the spots and every curve, vol surface and vol space; a model's
    #: parameters are read off their static leaf alone, and a correlation mints none.
    factor_types = SPOTS + tuple(
        utils.OneDimensionalFactors + utils.TwoDimensionalFactors + utils.ThreeDimensionalFactors)

    def basis_decay(self):
        """A supplied basis has no dynamics, so it is held where it stands, as a static one is."""
        return 1.0, 0.0

    def generate(self, shared_mem):
        """`{leaf: values}` - the pass's values of each of `leaves` as its calculation supplied
        them, scenarios last (`calculation.Scenario_State.reset`), on the one row: `[1, scenarios]`
        a spot's, `[1, nodes, scenarios]` a curve's, a surface's or a surface parameter's."""
        return {leaf: shared_mem.t_Supplied[leaf].reshape(1, -1) if leaf.type in self.SPOTS else
                shared_mem.t_Supplied[leaf].unsqueeze(0) for leaf in self.leaves}


def process_class(sp_type):
    """The process `Model Configuration` names; an unknown name refuses by name."""
    cls = globals().get(sp_type)
    if not (isinstance(cls, type) and callable(getattr(cls, 'generate', None))):
        raise ValueError('Model Configuration names {}, which is no stochastic process; the processes '
                         'are {}'.format(sp_type, ', '.join(sorted(
                             k for k, v in globals().items()
                             if isinstance(v, type) and callable(getattr(v, 'generate', None))))))
    return cls


def construct_process(sp_type, factor, param, implied_factor=None):
    return process_class(sp_type)(factor, param, implied_factor)


def construct_calibration_config(calibration_model, param):
    return globals().get(param['Method'])(calibration_model, param)
