"""Convex-hull LP fitting for affine orders executed with truncation."""

import gurobipy as gp
import numpy as np

from GenSO.problems.msic import saa
from GenSO.problems.msic.training_case import HOLDING, LIMIT, ORDER_COST


# The affine proposal may cross either order limit on every fitting path.
PROPOSAL_BOUNDS = (-LIMIT / 4, 5 * LIMIT / 4)


def _fit(case, demand, features):
    """Fit the affine rule over the convex hull of the clipping graph."""
    n, horizon, width = features.shape
    lower, upper = PROPOSAL_BOUNDS
    centers = features.mean(axis=0)
    scales = features.std(axis=0)
    active = scales > 1e-10
    with gp.Model("msic_saa_clipping") as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        proposal = model.addMVar(demand.shape, lb=lower, ub=upper)
        order = model.addMVar(demand.shape, ub=LIMIT)
        stock = model.addMVar(demand.shape, lb=-gp.GRB.INFINITY)
        losses = model.addMVar(demand.shape)
        intercept = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
        weights = []
        for t, selected in enumerate(active):
            if selected.any():
                design = (features[:, t, selected] - centers[t, selected]) / scales[t, selected]
                weight = model.addMVar(int(selected.sum()), lb=-gp.GRB.INFINITY)
                model.addConstr(proposal[:, t] == intercept[t] + design @ weight)
            else:
                weight = None
                model.addConstr(proposal[:, t] == intercept[t])
                model.addConstr(order[:, t] == order[0, t])
            weights.append(weight)

        # The other two facets are the variable bounds 0 <= order <= LIMIT.
        model.addConstr(order >= (LIMIT / upper) * proposal)
        model.addConstr(order <= LIMIT / (LIMIT - lower) * (proposal - lower))

        model.addConstr(stock[:, 0] == order[:, 0] - demand[:, 0])
        model.addConstr(stock[:, 1:] == stock[:, :-1] + order[:, 1:] - demand[:, 1:])
        model.addConstr(losses >= HOLDING * stock)
        model.addConstr(losses >= -case.backlog * stock)
        model.setObjective((ORDER_COST * order.sum() + losses.sum()) / n)
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"SAA clipping LP solver status {model.Status}")
        coefficients = np.zeros((horizon, width + 1))
        for t, weight in enumerate(weights):
            if weight is not None:
                coefficients[t, 1:][active[t]] = weight.X / scales[t, active[t]]
        coefficients[:, 0] = intercept.X - (centers * coefficients[:, 1:]).sum(axis=1)
        return coefficients, model.ObjVal


def solve(case, shocks, features):
    """Use the relaxed coefficients and score their orders after truncation."""
    coefficients, lower_bound = _fit(case, case.demands(shocks), features)
    fitting_cost = float(saa.costs(case, shocks, coefficients, features).mean())
    if lower_bound > fitting_cost + 1e-6:
        raise RuntimeError("Clipping LP bound exceeds the feasible training cost")
    return coefficients, {
        "proposal_bounds": list(PROPOSAL_BOUNDS), "fitting_cost": fitting_cost,
        "relaxation_lower_bound": lower_bound, "candidate": "clipped_relaxation",
    }
