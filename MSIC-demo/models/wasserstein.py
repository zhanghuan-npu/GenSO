import gurobipy as gp
import numpy as np

from GenSO.problems.msic.training_case import HOLDING, LIMIT, ORDER_COST


class Wasserstein:
    """Exact L1 Wasserstein dual for the fitted convex cost on R^T."""

    def __init__(self, case, train, *, truncated_bound=False, demand_only=False):
        horizon = case.horizon
        self.model = model = gp.Model("msic_wasserstein")
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        model.Params.Method = 1
        model.Params.Aggregate = 0
        self.origin = (train.min(axis=0) + train.max(axis=0)) / 2 if demand_only else np.zeros(horizon)
        self.intercept = intercept = model.addMVar(horizon, lb=-gp.GRB.INFINITY)
        future = np.triu(np.ones((horizon, horizon), dtype=bool))
        self.weight = weight = model.addMVar((horizon, horizon), lb=-gp.GRB.INFINITY)
        model.addConstr(weight[future] == 0)
        centered = train - self.origin
        if not truncated_bound:
            absolute = model.addMVar((horizon, horizon))
            model.addConstr(absolute >= weight)
            model.addConstr(absolute >= -weight)
            half_width = (train.max(axis=0) - train.min(axis=0)) / 2 if demand_only else np.full(horizon, case.bound)
            span = absolute @ half_width
            model.addConstr(intercept >= span)
            model.addConstr(intercept + span <= LIMIT)
        order = centered @ weight.T + intercept
        cumulative = np.tril(np.ones((horizon, horizon)))
        demand = train if demand_only else case.demands(train)
        demand_slopes = cumulative if demand_only else cumulative @ case.demand_matrix()
        self.radius_price = model.addVar()
        if truncated_bound:
            upper = model.addMVar(train.shape)
            lower = model.addMVar(train.shape, lb=-gp.GRB.INFINITY, ub=LIMIT)
            model.addConstr(upper >= order)
            model.addConstr(lower <= order)
            inventory_upper = model.addMVar(train.shape, lb=-gp.GRB.INFINITY)
            inventory_lower = model.addMVar(train.shape, lb=-gp.GRB.INFINITY)
            for inventory, delivery in ((inventory_upper, upper), (inventory_lower, lower)):
                model.addConstr(inventory[:, 0] == delivery[:, 0] - demand[:, 0])
                model.addConstr(inventory[:, 1:] == inventory[:, :-1] + delivery[:, 1:] - demand[:, 1:])
            hold = model.addMVar(train.shape)
            debt = model.addMVar(train.shape)
            model.addConstr(hold >= HOLDING * inventory_upper)
            model.addConstr(debt >= -case.backlog * inventory_lower)
            self.empirical = (ORDER_COST * upper.sum() + hold.sum() + debt.sum()) / len(train)
            for sign in (-1, 1):
                # Recession slopes of max(0, order) and max(-LIMIT, -order).
                upper_direction = model.addMVar((horizon, horizon))
                debt_direction = model.addMVar((horizon, horizon))
                model.addConstr(upper_direction >= sign * weight)
                model.addConstr(debt_direction >= -sign * weight)
                hold_growth = model.addMVar((horizon, horizon))
                debt_growth = model.addMVar((horizon, horizon))
                model.addConstr(hold_growth >= HOLDING * (cumulative @ upper_direction - sign * demand_slopes))
                model.addConstr(
                    debt_growth >= case.backlog[:, None] * (cumulative @ debt_direction + sign * demand_slopes)
                )
                model.addConstr(self.radius_price >= ORDER_COST * upper_direction.sum(axis=0)
                                + hold_growth.sum(axis=0) + debt_growth.sum(axis=0))
        else:
            balance = model.addMVar(train.shape, lb=-gp.GRB.INFINITY)
            model.addConstr(balance[:, 0] == order[:, 0] - demand[:, 0])
            model.addConstr(balance[:, 1:] == balance[:, :-1] + order[:, 1:] - demand[:, 1:])
            losses = model.addMVar(train.shape)
            model.addConstr(losses >= HOLDING * balance)
            model.addConstr(losses >= -balance * case.backlog)
            average_orders = (intercept + weight @ centered.mean(axis=0)).sum()
            self.empirical = ORDER_COST * average_orders + losses.sum() / len(train)
            slopes = cumulative @ weight - demand_slopes
            for sign in (-1, 1):
                directional = sign * slopes
                hinges = model.addMVar((horizon, horizon))
                model.addConstr(hinges >= HOLDING * directional)
                model.addConstr(hinges >= -case.backlog[:, None] * directional)
                model.addConstr(self.radius_price >= sign * ORDER_COST * weight.sum(axis=0)
                                + hinges.sum(axis=0))

    def solve(self, radius):
        self.model.setObjective(self.empirical + radius * self.radius_price)
        self.model.optimize()
        if self.model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Wasserstein solver status {self.model.Status}")
        return np.column_stack((self.intercept.X - self.weight.X @ self.origin, self.weight.X))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.model.dispose()


def tune(case, train, score, *, truncated_bound=False, demand_only=False):
    radii = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    fold = np.arange(len(train)) % 5
    # Train-only 5-fold CV. Retain each fold's LP so simplex can reuse its basis.
    from contextlib import ExitStack

    fit_options = {"truncated_bound": truncated_bound, "demand_only": demand_only}
    with ExitStack() as stack:
        fits = [stack.enter_context(Wasserstein(case, train[fold != k], **fit_options)) for k in range(5)]
        history = {}

        def evaluate(candidates):
            for radius in sorted(set(candidates) - history.keys()):
                validation = [
                    score(case, train[fold == k], model.solve(radius)).mean()
                    for k, model in enumerate(fits)
                ]
                history[radius] = float(np.mean(validation))

        evaluate(radii)
        coarse = min(radii, key=lambda radius: (history[radius], radius))
        evaluate(round(coarse * multiplier, 10) for multiplier in
                 (*np.arange(1, 10) / 10, *range(2, 10)))
    best = min(history, key=lambda radius: (history[radius], radius))
    with Wasserstein(case, train, **fit_options) as model:
        coefficients = model.solve(best)
    return coefficients, coarse, best, history
