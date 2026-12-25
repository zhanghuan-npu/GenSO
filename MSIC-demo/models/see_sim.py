import gurobipy as gp
import numpy as np

from GenSO.problems.msic.training_case import HOLDING, LIMIT, ORDER_COST


class PositivePartBound:
    """See–Sim Theorem 1 with support and covariance (Section 5.3 variant)."""

    def __init__(self, model):
        self.model = model

    def __call__(self, offset, slope):
        m = self.model
        rows, width = slope.shape
        if not width:
            result = m.addMVar(rows)
            m.addConstr(result >= offset)
            return result
        a, b = m.addMVar((2, rows), lb=-gp.GRB.INFINITY)
        p, q = m.addMVar((2, rows, width), lb=-gp.GRB.INFINITY)
        pa, qa = m.addMVar((2, rows, width))
        m.addConstr(pa >= p)
        m.addConstr(pa >= -p)
        m.addConstr(qa >= q)
        m.addConstr(qa >= -q)
        u, v, radius = m.addMVar((3, rows))
        m.addConstr(u >= a + pa.sum(axis=1))
        m.addConstr(v >= b)
        m.addConstr(v >= qa.sum(axis=1))
        delta, vector = offset - a - b, (slope - p - q) / np.sqrt(3)
        # Gurobi recognizes a second-order cone with an explicit nonnegative radius.
        coords = m.addMVar((rows, width), lb=-gp.GRB.INFINITY)
        core = m.addMVar(rows, lb=-gp.GRB.INFINITY)
        m.addConstr(core == delta)
        m.addConstr(coords == vector)
        for i in range(rows):
            m.addConstr(coords[i] @ coords[i] + core[i] * core[i] <= radius[i] * radius[i])
        return u + v + 0.5 * (core + radius)

    def scalar(self, offset, slope):
        m = self.model
        scalar = m.addMVar(1, lb=-gp.GRB.INFINITY)
        row = m.addMVar((1, slope.shape[0]), lb=-gp.GRB.INFINITY)
        m.addConstr(scalar[0] == offset)
        m.addConstr(row[0] == slope)
        return self(scalar, row)[0]

    def nested(self, offset, slope, correction_offset, correction_slope):
        count, width = correction_slope.shape
        w0 = self.model.addMVar(count, lb=-gp.GRB.INFINITY)
        w = self.model.addMVar((count, width), lb=-gp.GRB.INFINITY)
        outside = self.scalar(offset + w0.sum(), slope + w.sum(axis=0))
        inside = self(-w0, -w).sum() + self(correction_offset - w0, correction_slope - w).sum()
        return outside + inside


def solve(case, method, time_limit=240):
    horizon = case.horizon
    demand = case.demand_matrix(case.bound)
    with gp.Model(method) as m:
        m.Params.OutputFlag = 0
        m.Params.Threads = 2
        m.Params.TimeLimit = time_limit
        m.Params.BarConvTol = 1e-7
        intercept = m.addMVar(horizon, lb=-gp.GRB.INFINITY)
        slopes = m.addMVar((horizon, horizon), lb=-gp.GRB.INFINITY)
        future = np.triu(np.ones((horizon, horizon), dtype=bool))
        m.addConstr(slopes[future] == 0)
        if method == "OR-SRP":
            m.addConstr(slopes == 0)
        if method != "OR-TLRP":
            absolute = m.addMVar((horizon, horizon))
            m.addConstr(absolute >= slopes)
            m.addConstr(absolute >= -slopes)
            m.addConstr(intercept >= absolute.sum(axis=1))
            m.addConstr(intercept + absolute.sum(axis=1) <= LIMIT)

        bound = PositivePartBound(m)
        objective = []
        for t in range(horizon):
            cumulative = slopes[:t + 1, :t + 1].sum(axis=0) - demand[:t + 1, :t + 1].sum(axis=0)
            level = intercept[:t + 1].sum() - (t + 1) * case.mu
            if method == "OR-TLRP":
                order = bound(intercept[t:t + 1], slopes[t:t + 1, :t])[0]
                history = slopes[:t + 1, :t + 1]
                past = intercept[:t + 1]
                hold = bound.nested(level, cumulative, -past, -history)
                debt = bound.nested(-level, -cumulative, past - LIMIT, history)
            else:
                order = intercept[t]
                hold = bound.scalar(level, cumulative)
                debt = bound.scalar(-level, -cumulative)
            objective.append(ORDER_COST * order + HOLDING * hold + case.backlog[t] * debt)
        m.setObjective(gp.quicksum(objective))
        m.optimize()
        if m.Status not in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL):
            raise RuntimeError(f"{method} solver status {m.Status}")
        return np.column_stack((intercept.X, slopes.X / case.bound)), m.Status

