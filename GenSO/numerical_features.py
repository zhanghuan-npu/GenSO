import ast
import json
import math
from functools import lru_cache
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
FEATURE_ATTRIBUTES = frozenset("""
    T _alpha abs absolute all any append arange argmax argmin argsort array
    asarray astype average bool_ ceil clip concatenate convolve copy corrcoef
    cos count_nonzero cumprod cumsum diff divide dot e exp expm1 fabs finfo
    flatten flip float32 float64 floor full hstack hypot inf int64 interp
    isfinite isnan len linalg linspace log log1p lstsq max maximum mean median
    min minimum nanmean nanstd ndarray norm ones ones_like percentile pi
    polyfit polyval power prod ptp quantile ravel repeat reshape round searchsorted
    shape sign sin size sort sqrt stack std sum tan tanh transpose var vstack
    where zeros zeros_like
""".split())
FEATURE_BUILTINS = {
    function.__name__: function for function in (
        abs, all, any, bool, dict, enumerate, float, hasattr, int, isinstance, len, list, max,
        min, range, reversed, round, sorted, sum, tuple, zip, Exception, ValueError,
    )
}


def numerical_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in ("numpy.core._methods", "numpy._core._methods") and not fromlist:
        # ndarray reductions lazily import this module through the caller.
        return __import__(name, globals, locals, fromlist, level)
    if level or name not in ("numpy", "math") or any(
        item not in FEATURE_ATTRIBUTES for item in (fromlist or ())
    ):
        raise ImportError("Only numerical numpy and math imports are available.")
    return np if name == "numpy" else math


@lru_cache(maxsize=512)
def compile_numerical_feature(code):
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("A basis must define a single numerical function.")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            module.name not in ("numpy", "math") for module in node.names
        ):
            raise ValueError("A basis may only import numpy or math.")
        if isinstance(node, ast.ImportFrom) and node.module not in ("numpy", "math"):
            raise ValueError("A basis may only import numpy or math.")
        if isinstance(node, ast.Attribute) and node.attr not in FEATURE_ATTRIBUTES:
            raise ValueError(f"Unsupported numerical attribute: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Private names are unavailable to basis functions.")
        if isinstance(node, (ast.ClassDef, ast.While, ast.Global, ast.Nonlocal)):
            raise ValueError("A basis must operate only on its input demand history.")
    if tree.body[0].decorator_list:
        raise ValueError("Do not decorate basis functions.")
    builtins = dict(FEATURE_BUILTINS, __import__=numerical_import)
    namespace = {"np": np, "math": math, "__builtins__": builtins}
    exec(compile(tree, "<inventory basis>", "exec"), namespace)
    return namespace["get_feature"]


class ExperimentAPI:
    exchange = None

    def __init__(self, *_):
        pass

    def get_response(self, user_prompt, system_prompt=None, temperature=1.0):
        stem = self.exchange / uuid4().hex
        pending, request = stem.with_suffix(".submit"), stem.with_suffix(".request")
        response = stem.with_suffix(".response")
        pending.write_text(json.dumps({
            "user": user_prompt, "system": system_prompt, "temperature": temperature,
        }), encoding="utf-8")
        pending.replace(request)
        deadline = monotonic() + 390
        while not response.is_file():
            if monotonic() >= deadline:
                raise TimeoutError("No response from the DeepSeek relay.")
            sleep(0.1)
        result = json.loads(response.read_text(encoding="utf-8"))
        request.unlink()
        response.unlink()
        if "error" in result:
            raise ConnectionError(result["error"])
        return result["content"]


