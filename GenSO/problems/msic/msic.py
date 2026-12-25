from inspect import signature

import numpy as np

from ...methods.LPBS_v2.individual import BasisError
from ...numerical_features import compile_numerical_feature
from . import inventory
from .prompts import BasisPrompts
from .training_case import DATA, Case, TrainingCases


ORDER_FIT = "inventory_truncated_lp"


class MSIC:
    def __init__(self, horizon=20, alpha=0.25, data=DATA, *, demand_only=False):
        self.case = Case(horizon, alpha)
        self.demand_only = demand_only
        datasets = TrainingCases(self.case, data)
        self.train, self.validation = datasets.fit, datasets.validation
        self.train.flags.writeable = False
        self.validation.flags.writeable = False
        self.basis_prompts = BasisPrompts(
            self.case, self.train, demand_only=demand_only,
        )

    def feature_values(self, code, shocks, demand=None):
        basis = compile_numerical_feature(code)
        parameters = self.basis_prompts.get_func_inputs()
        if tuple(signature(basis).parameters) != parameters:
            raise ValueError(f"A basis must accept ({', '.join(parameters)}).")
        horizon = self.case.horizon
        mu = self.case.mu
        demand_rows = self.case.demands(shocks) if demand is None else demand.view()
        demand_rows.flags.writeable = False
        if self.demand_only:
            result = np.array([
                [basis(t, d[:t], mu) for t in range(horizon)]
                for d in demand_rows
            ], dtype=float)
        else:
            noise_rows = shocks.view()
            noise_rows.flags.writeable = False
            result = np.array([
                [basis(t, z[:t], d[:t], mu) for t in range(horizon)]
                for z, d in zip(noise_rows, demand_rows)
            ], dtype=float)
        if result.shape != shocks.shape or not np.isfinite(result).all():
            raise ValueError("Each basis must return one finite scalar.")
        return result

    def _features(self, individual, shocks):
        demand = self.case.demands(shocks)
        values = []
        for index, code in enumerate(individual.basis_codes):
            try:
                values.append(self.feature_values(code, shocks, demand))
            except Exception as error:
                raise BasisError(index) from error
        return np.stack(values, axis=-1)

    def pilot_run(self, individual):
        individual.basis_error_index = None
        individual.traceback_message = ""
        try:
            self._features(individual, self.train)
            self._features(individual, self.validation)
        except BasisError as error:
            individual.basis_error_index = error.index
            cause = error.__cause__ or error
            individual.traceback_message = f"{type(cause).__name__} while evaluating the feature."
        return individual

    def evaluate_ind(self, individual):
        features = self._features(individual, self.train)
        coefficients = inventory.feedback_fit(self.case, self.train, features)
        individual.y_coef = coefficients.tolist()
        individual.fitness = float(self.costs(individual, self.validation).mean())
        return individual

    def costs(self, individual, shocks):
        values = inventory.costs(
            self.case, shocks, np.asarray(individual.y_coef), self._features(individual, shocks)
        )
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite policy costs")
        return values
