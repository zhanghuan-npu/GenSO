from dataclasses import dataclass
from pathlib import Path

import numpy as np


DATA = Path(__file__).with_name("data")
SETTINGS = {5: (200, 40), 10: (200, 20), 20: (240, 12), 30: (240, 8)}
ALPHAS = (0.25, 0.50, 0.75, 1.00)
ORDER_COST = 0.1
HOLDING = 0.02
LIMIT = 260.0


@dataclass(frozen=True)
class Case:
    horizon: int
    alpha: float

    @property
    def name(self):
        return f"t{self.horizon:02}_a{self.alpha:.2f}"

    @property
    def mu(self):
        return SETTINGS[self.horizon][0]

    @property
    def bound(self):
        return SETTINGS[self.horizon][1]

    @property
    def backlog(self):
        return np.r_[np.full(self.horizon - 1, 0.4), 4.0]

    def path(self, data, split):
        return data / f"{self.name}_{split}.csv"

    def load(self, split, data=DATA):
        shared = data / f"t{self.horizon:02}_{split}_噪音.csv"
        return np.loadtxt(shared if shared.exists() else self.path(data, split), delimiter=",", skiprows=1, ndmin=2)

    def centers(self, shocks):
        return self.mu + self.alpha * (np.cumsum(shocks, axis=1) - shocks)

    def demands(self, shocks):
        return self.centers(shocks) + shocks

    def demand_matrix(self, scale=1.0):
        return scale * (
            np.eye(self.horizon) + self.alpha * np.tril(np.ones((self.horizon, self.horizon)), -1)
        )

    def path_costs(self, orders, demand):
        balance = np.cumsum(orders - demand, axis=1)
        return (
            ORDER_COST * orders
            + HOLDING * np.maximum(balance, 0)
            + self.backlog * np.maximum(-balance, 0)
        ).sum(axis=1)


class TrainingCases:
    def __init__(self, case, data=DATA):
        self.case = case
        self.fit, self.validation = np.split(case.load("train", data), [50])


def cases(horizons=SETTINGS):
    for horizon in horizons:
        for alpha in ALPHAS:
            yield Case(horizon, alpha)

