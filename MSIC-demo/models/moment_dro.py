import gurobipy as gp
import numpy as np

from GenSO.problems.msic.training_case import HOLDING, LIMIT, ORDER_COST


def _moment_data(case, train, partial, demand_only):
    horizon = case.horizon
    if demand_only:
        lower, upper = train.min(axis=0), train.max(axis=0)
        origin = (lower + upper) / 2
        scale = (upper - lower) / 2
        if np.any(scale <= 0):
            raise ValueError("Demand support needs a positive width in each period.")
        demand_origin = origin
        demand_matrix = np.diag(scale)
    else:
        origin = np.zeros(horizon)
        scale = np.full(horizon, case.bound)
        demand_origin = np.full(horizon, case.mu)
        demand_matrix = case.demand_matrix(case.bound)

    samples = (train - origin) / scale
    if partial:
        pairs = [(start, end) for end in range(horizon) for start in range(end + 1)]
        indices = np.arange(horizon)
        factors = np.array([(indices >= r) & (indices <= t) for r, t in pairs], dtype=float)
        if demand_only:
            # Preserve the physical interval sums, up to normalization for the solver.
            factors *= scale
            factors /= np.linalg.norm(factors, axis=1, keepdims=True)
            mean = samples.mean(axis=0)
            sums = samples @ factors.T
            center = sums.mean(axis=0)
            moment = sums.var(axis=0, ddof=1)
        else:
            mean = np.zeros(horizon)
            center = np.zeros(len(pairs))
            moment = np.array([(t - r + 1) / 3 for r, t in pairs])
    else:
        mean = samples.mean(axis=0)
        factors, center = np.eye(horizon), mean
        moment = samples.var(axis=0, ddof=1)
    return origin, scale, demand_origin, demand_matrix, factors, mean, center, moment


def _nonpositive_on_box(model, offset, slopes):
    absolute = model.addMVar(slopes.shape)
    model.addConstr(absolute >= slopes)
    model.addConstr(absolute >= -slopes)
    model.addConstr(offset + absolute.sum(axis=1) <= 0)


def solve(case, train, partial=False, time_limit=240, *, truncated_bound=False, demand_only=False):
    """Conic counterpart of the affine cost envelope for moment ambiguity."""
    horizon = case.horizon
    origin, scale, demand_origin, demand_matrix, factors, mean, center, moment = _moment_data(
        case, train, partial, demand_only,
    )
    future = np.triu(np.ones((horizon, horizon), dtype=bool))
    cumulative = np.tril(np.ones((horizon, horizon)))

    with gp.Model("msic_moment_dro") as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 2
        model.Params.TimeLimit = time_limit
        intercept = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
        weights = model.addMVar((horizon, horizon), lb=-gp.GRB.INFINITY)
        model.addConstr(weights[future] == 0)
        if truncated_bound:
            upper = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
            lower = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
            upper_slopes = model.addMVar((horizon, horizon), lb=-gp.GRB.INFINITY)
            lower_slopes = model.addMVar((horizon, horizon), lb=-gp.GRB.INFINITY)
            model.addConstr(upper_slopes[future] == 0)
            model.addConstr(lower_slopes[future] == 0)
            _nonpositive_on_box(model, intercept - upper, weights - upper_slopes)
            _nonpositive_on_box(model, -upper, -upper_slopes)
            _nonpositive_on_box(model, lower - intercept, lower_slopes - weights)
            _nonpositive_on_box(model, lower - LIMIT, lower_slopes)
        else:
            absolute = model.addMVar((horizon, horizon))
            model.addConstr(absolute >= weights)
            model.addConstr(absolute >= -weights)
            model.addConstr(intercept >= absolute.sum(axis=1))
            model.addConstr(intercept + absolute.sum(axis=1) <= LIMIT)
            upper = lower = intercept
            upper_slopes = lower_slopes = weights

        upper_inventory = cumulative @ (upper - demand_origin)
        lower_inventory = cumulative @ (lower - demand_origin)
        upper_inventory_slopes = cumulative @ (upper_slopes - demand_matrix)
        lower_inventory_slopes = cumulative @ (lower_slopes - demand_matrix)
        holding = (HOLDING * upper_inventory, HOLDING * upper_inventory_slopes)
        shortage = (-case.backlog * lower_inventory, -case.backlog[:, None] * lower_inventory_slopes)
        pieces = [holding, shortage]
        if truncated_bound:
            pieces += [(np.zeros(horizon), np.zeros((horizon, horizon))),
                       (holding[0] + shortage[0], holding[1] + shortage[1])]
        y = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
        objective = ORDER_COST * (upper + upper_slopes @ mean).sum() + y.sum()

        for t in range(horizon):
            length = t + 1
            count = length * (length + 1) // 2 if partial else length
            gamma = model.addMVar(length, lb=-gp.GRB.INFINITY)
            delta = model.addMVar(count)
            objective = objective + mean[:length] @ gamma + moment[:count] @ delta
            for offset, slopes in pieces:
                p = model.addMVar(count, lb=-gp.GRB.INFINITY)
                quadratic = model.addMVar(count)
                box = model.addMVar(length)
                direction = gamma - slopes[t, :length] + (2 * factors[:count, :length].T) @ p
                model.addConstr(box >= direction)
                model.addConstr(box >= -direction)
                for j in range(count):
                    model.addConstr(p[j] * p[j] <= quadratic[j] * delta[j])
                model.addConstr(
                    y[t] - offset[t] >= box.sum() + quadratic.sum() + (2 * center[:count]) @ p
                )

        model.setObjective(objective)
        model.optimize()
        if model.Status not in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL):
            raise RuntimeError(f"Moment DRO solver status {model.Status}")
        raw_weights = weights.X / scale
        return np.column_stack((intercept.X - raw_weights @ origin, raw_weights)), model.Status
