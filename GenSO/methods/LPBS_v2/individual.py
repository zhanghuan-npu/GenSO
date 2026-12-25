import math
from functools import lru_cache

import numpy as np


class BasisError(RuntimeError):
    def __init__(self, index):
        super().__init__(f"Basis function {index + 1} failed.")
        self.index = index


@lru_cache(maxsize=512)
def compile_basis(code):
    namespace = {"np": np, "math": math}
    exec(code, namespace)
    return namespace["get_feature"]


class Individual:
    def __init__(self, descriptions, basis_codes):
        self.descriptions = descriptions
        self.basis_codes = basis_codes
        self.y_coef = None
        self.fitness = None
        self.traceback_message = ""
        self.basis_error_index = None

    @property
    def H(self):
        return len(self.basis_codes)

    @classmethod
    def from_json(cls, data):
        return cls(data["descriptions"], data["basis_codes"])

    def get_features(self, t, history):
        values = []
        for index, code in enumerate(self.basis_codes):
            try:
                value = float(compile_basis(code)(t, history))
                if not math.isfinite(value):
                    raise ValueError(f"Expected a finite scalar, received {value}.")
            except Exception as exc:
                raise BasisError(index) from exc
            values.append(value)
        return values

    def print_as_json(self):
        return {
            "H": self.H,
            "descriptions": self.descriptions,
            "basis_codes": self.basis_codes,
            "y_coef": self.y_coef,
            "objective": self.fitness,
        }
