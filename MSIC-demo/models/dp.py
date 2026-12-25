import math

import numpy as np
from numba import njit, prange

from GenSO.problems.msic.training_case import HOLDING, LIMIT, ORDER_COST


@njit
def bellman_row(levels, forecast, draws, alpha, backlog, step, next_values,
                next_lower, next_forecasts, left_slope, right_slope):
    values = np.zeros(len(levels))
    columns = next_values.shape[1]
    for shock in draws:
        demand = forecast + shock
        if columns:
            target_v = forecast + alpha * shock
            position = 0.0
            if len(next_forecasts) > 1:
                position = ((target_v - next_forecasts[0]) / (next_forecasts[-1] - next_forecasts[0])
                            * (len(next_forecasts) - 1))
                position = max(0.0, min(len(next_forecasts) - 1.0, position))
            r1 = int(position)
            r2 = min(r1 + 1, len(next_forecasts) - 1)
            weight_v = position - r1
            offset = (levels[0] - demand - next_lower) / step
            first = math.floor(offset)
            weight_y = offset - first
            lo = ((1 - weight_v) * next_values[r1, 0] + weight_v * next_values[r2, 0])
            hi = ((1 - weight_v) * next_values[r1, -1] + weight_v * next_values[r2, -1])
        for j in range(len(levels)):
            balance = levels[j] - demand
            cost = HOLDING * balance if balance >= 0.0 else -backlog * balance
            if columns:
                index = j + first
                if index < 0:
                    cost += lo + (index + weight_y) * step * left_slope
                elif index >= columns - 1:
                    cost += hi + (index + weight_y - columns + 1) * step * right_slope
                else:
                    low = ((1 - weight_y) * next_values[r1, index]
                           + weight_y * next_values[r1, index + 1])
                    high = ((1 - weight_y) * next_values[r2, index]
                            + weight_y * next_values[r2, index + 1])
                    cost += (1 - weight_v) * low + weight_v * high
            values[j] += cost
    return ORDER_COST * levels + values / len(draws)


@njit(parallel=True)
def bellman(levels, forecasts, draws, alpha, backlog, step, next_values,
            next_lower, next_forecasts, left_slope, right_slope):
    result = np.empty((len(forecasts), len(levels)))
    for row in prange(len(forecasts)):
        result[row] = bellman_row(
            levels, forecasts[row], draws, alpha, backlog, step, next_values,
            next_lower, next_forecasts, left_slope, right_slope,
        )
    return result


@njit(parallel=True)
def replenish_in_place(curve, levels, opt, size, capacity_steps):
    for row in prange(len(opt)):
        for j in range(size):
            # The chosen post-order stock index is never below j.
            best = max(j, min(opt[row], j + capacity_steps))
            curve[row, j] = curve[row, best] - ORDER_COST * levels[j]


def solve(case, draws, step, conditional):
    horizon, backlog = case.horizon, case.backlog
    alpha = case.alpha if conditional else 0.0
    remaining = np.arange(1, horizon + 1)
    next_values, next_lower, next_forecasts = np.empty((1, 0)), 0.0, np.zeros(1)
    rules = []
    capacity_steps = round(LIMIT / step)
    for t in range(horizon - 1, -1, -1):
        k = remaining[:horizon - t]
        if conditional:
            width = t * alpha * case.bound
            forecasts = np.linspace(
                case.mu - width, case.mu + width, 1 + math.ceil(2 * width / (2 * step))
            )
            cumulative = k * case.bound + alpha * case.bound * k * (k - 1) / 2
            min_cumulative = k * forecasts[0] - cumulative
            max_cumulative = k * forecasts[-1] + cumulative
        else:
            forecasts = np.zeros(1)
            min_cumulative = draws[t:].min(axis=1).cumsum()
            max_cumulative = draws[t:].max(axis=1).cumsum()
        # All feasible policies remain backlogged below this range. Above it,
        # even ordering zero cannot deplete the inventory, so both tails are affine.
        lower = math.floor(min(0, (min_cumulative - k * LIMIT).min()) / step) * step
        upper = math.ceil(max(0, max_cumulative[-1]) / step) * step
        size = round((upper - lower) / step) + 1
        levels = lower + float(step) * np.arange(size + capacity_steps)
        curve = bellman(
            levels, forecasts, draws[t], alpha, backlog[t], step, next_values,
            next_lower, next_forecasts, -backlog[t + 1:].sum(), HOLDING * (horizon - t - 1),
        )
        opt = curve.argmin(axis=1)
        rows = np.arange(len(forecasts))
        target = levels[opt].copy()
        interior = (opt > 0) & (opt < len(levels) - 1)
        r, i = rows[interior], opt[interior]
        left, middle, right = curve[r, i - 1], curve[r, i], curve[r, i + 1]
        curvature = left - 2 * middle + right
        target[interior] += step * np.divide(
            left - right, 2 * curvature, out=np.zeros_like(curvature), where=curvature > 1e-10
        )
        if t == horizon - 1:
            p = (backlog[t] - ORDER_COST) / (backlog[t] + HOLDING)
            target = forecasts + np.quantile(draws[t], p, method="inverted_cdf")
        rules.append((forecasts, target))
        replenish_in_place(curve, levels, opt, size, capacity_steps)
        next_values = curve[:, :size]
        next_lower, next_forecasts = lower, forecasts
    objective = float(np.interp(0.0, next_lower + step * np.arange(size), next_values[0]))
    return rules[::-1], objective


def refined(case, draws, conditional, tolerance=0.0003):
    step = 2.0
    _, prior = solve(case, draws, step, conditional)
    for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
        rules, value = solve(case, draws, step, conditional)
        change = abs(value - prior) / max(1.0, abs(value))
        if change <= tolerance:
            break
        prior = value
    return rules, {"inventory_grid": step, "forecast_grid_max": 2 * step if conditional else 0,
                   "empirical_initial_cost": value, "relative_grid_change": change}


def costs(case, shocks, rules, conditional=True):
    demand = case.demands(shocks)
    forecasts = case.centers(shocks) if conditional else np.zeros_like(shocks)
    orders = np.empty_like(demand)
    stock = np.zeros(len(shocks))
    for t, (grid, target) in enumerate(rules):
        orders[:, t] = np.clip(np.interp(forecasts[:, t], grid, target) - stock, 0, LIMIT)
        stock += orders[:, t] - demand[:, t]
    return case.path_costs(orders, demand)


def myopic(case, samples, conditional=True):
    probabilities = (case.backlog - ORDER_COST) / (case.backlog + HOLDING)
    rules = []
    for t, probability in enumerate(probabilities):
        if conditional:
            width = t * case.alpha * case.bound
            forecasts = np.array([case.mu - width, case.mu + width])
        else:
            forecasts = np.zeros(1)
        target = forecasts + np.quantile(samples[:, t], probability, method="inverted_cdf")
        rules.append((forecasts, target))
    return rules

