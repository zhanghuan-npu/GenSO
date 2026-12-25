import gurobipy as gp
import numpy as np

from .training_case import HOLDING, LIMIT, ORDER_COST


def shock_features(shocks):
    horizon = shocks.shape[1]
    past = np.arange(horizon)[None, :] < np.arange(horizon)[:, None]
    return shocks[:, None, :] * past[None, :, :]


class _NumericalFitError(RuntimeError):
    pass


def solve(case, shocks, features=None, *, truncated_bound=False):
    """Fit the affine SAA rule or the LP upper bound for its truncated orders."""
    features = shock_features(shocks) if features is None else features
    try:
        return _solve_affine(case, shocks, features, truncated_bound, orthogonalize=False)
    except _NumericalFitError:
        return _solve_affine(case, shocks, features, truncated_bound, orthogonalize=True)


def _solve_affine(case, shocks, features, truncated_bound, *, orthogonalize):
    demand = case.demands(shocks)
    n, horizon, width = features.shape
    centers = features.mean(axis=0)
    scales = features.std(axis=0)
    active = scales > 1e-10
    coefficients = np.zeros((horizon, width + 1))
    with gp.Model("msic_saa") as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        model.Params.TimeLimit = 35 if orthogonalize else 15
        if orthogonalize:
            model.Params.Method = 2
            model.Params.Crossover = 0
            model.Params.NumericFocus = 3
        positive = model.addMVar((n, horizon))
        negative = model.addMVar((n, horizon))
        intercept = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
        if truncated_bound:
            upper_order = model.addMVar((n, horizon))
            lower_order = model.addMVar((n, horizon), lb=-gp.GRB.INFINITY, ub=LIMIT)
            upper_stock = model.addMVar((n, horizon), lb=-gp.GRB.INFINITY)
            lower_stock = model.addMVar((n, horizon), lb=-gp.GRB.INFINITY)
        weights = []
        mappings = []
        orders = []
        for t, selected in enumerate(active):
            order = intercept[t] * np.ones(n)
            mapping = None
            if selected.any():
                design = (features[:, t, selected] - centers[t, selected]) / scales[t, selected]
                if orthogonalize:
                    # Preserve the identifiable feature span and discard directions
                    # below the fitting solver's numerical resolution.
                    left, singular, right = np.linalg.svd(design, full_matrices=False)
                    retained = singular > 1e-9 * singular[0]
                    mapping = right[retained].T * (np.sqrt(n) / singular[retained])
                    design = left[:, retained] * np.sqrt(n)
                weight = model.addMVar(design.shape[1], lb=-gp.GRB.INFINITY)
                order = order + design @ weight
            else:
                weight = None
            weights.append(weight)
            mappings.append(mapping)
            if truncated_bound:
                # For q = clip(order, 0, LIMIT), lower_order <= q <= upper_order.
                model.addConstr(upper_order[:, t] >= order)
                model.addConstr(lower_order[:, t] <= order)
                previous_upper = upper_stock[:, t - 1] if t else 0.0
                previous_lower = lower_stock[:, t - 1] if t else 0.0
                model.addConstr(upper_stock[:, t] == previous_upper + upper_order[:, t] - demand[:, t])
                model.addConstr(lower_stock[:, t] == previous_lower + lower_order[:, t] - demand[:, t])
                model.addConstr(positive[:, t] >= upper_stock[:, t])
                model.addConstr(negative[:, t] >= -lower_stock[:, t])
                orders.append(upper_order[:, t])
            else:
                model.addConstr(order >= 0)
                model.addConstr(order <= LIMIT)
                previous = positive[:, t - 1] - negative[:, t - 1] if t else 0.0
                model.addConstr(positive[:, t] - negative[:, t] == previous + order - demand[:, t])
                orders.append(order)
        model.setObjective(
            (ORDER_COST * gp.quicksum(order.sum() for order in orders)
             + HOLDING * positive.sum() + negative.sum(axis=0) @ case.backlog) / n
        )
        model.optimize()
        retry_statuses = (gp.GRB.NUMERIC, gp.GRB.TIME_LIMIT, gp.GRB.INFEASIBLE,
                          gp.GRB.INF_OR_UNBD, gp.GRB.UNBOUNDED)
        if model.Status in retry_statuses and not orthogonalize:
            # A constant order is always feasible and costs have a finite lower bound.
            # Infeasibility or unboundedness here also calls for a numerical retry.
            raise _NumericalFitError(f"SAA solver status {model.Status}")
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"SAA solver status {model.Status}")
        coefficients[:, 0] = intercept.X
        for t, (weight, mapping) in enumerate(zip(weights, mappings)):
            if weight is not None:
                normalized = weight.X if mapping is None else mapping @ weight.X
                coefficients[t, 1:][active[t]] = normalized / scales[t, active[t]]
        coefficients[:, 0] -= (centers * coefficients[:, 1:]).sum(axis=1)
    return coefficients


def costs(case, shocks, coefficients, features=None):
    features = shock_features(shocks) if features is None else features
    orders = coefficients[:, 0] + np.einsum("nth,th->nt", features, coefficients[:, 1:])
    return case.path_costs(np.clip(orders, 0.0, LIMIT), case.demands(shocks))

