import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from GenSO.problems.msic import saa
from GenSO.problems.msic.archive import BENCHMARKS, ROOT as ARCHIVE, scenario, update_index
from GenSO.problems.msic.training_case import ALPHAS, LIMIT, SETTINGS, cases


ROOT = Path(__file__).resolve().parent
METHODS = ("DDO", "DDM", "BSP", "SAA", "DRO-MV", "DRO-WASS", "DRO-PCM",
           "OR-SRP", "OR-LRP", "OR-TLRP")
DP_VARIANTS = ("DDO-v", "DDM-v", "DDO-d", "DDM-d")
SAA_VARIANTS = ("SAA-1-z", "SAA-1-d", "SAA-2-z", "SAA-2-d", "SAA-3-z", "SAA-3-d")
DRO_VARIANTS = tuple(
    f"{method}-{suffix}"
    for method in ("DRO-MV", "DRO-PCM", "DRO-WASS")
    for suffix in ("SAA3-z", "d", "1-z", "1-d", "3-z", "3-d")
)


def _demand_policy_cost(case, demand, coefficients):
    orders = coefficients[:, 0] + demand @ coefficients[:, 1:].T
    return case.path_costs(np.clip(orders, 0.0, LIMIT), demand)


def _evaluate_dro_variant(case, method, train, test):
    demand_only = method.endswith("-d")
    base_method = "-".join(method.split("-")[:2])
    fitting_paths = case.demands(train) if demand_only else train
    test_paths = case.demands(test) if demand_only else test
    score = _demand_policy_cost if demand_only else saa.costs
    options = {"truncated_bound": "-3-" in method or "-SAA3-" in method, "demand_only": demand_only}
    if base_method == "DRO-WASS":
        from models.wasserstein import tune

        coefficients, coarse, radius, cv = tune(case, fitting_paths, score, **options)
        details = {"coarse_radius": coarse, "radius": radius, "cv_cost": cv}
    else:
        from models.moment_dro import solve

        coefficients, status = solve(case, fitting_paths, partial=base_method == "DRO-PCM", **options)
        details = {"solver_status": status}
    return score(case, test_paths, coefficients), {"coefficients": coefficients.tolist(), **details}


def evaluate(case, method, train, test):
    if method in DRO_VARIANTS:
        return _evaluate_dro_variant(case, method, train, test)

    if method in ("DDO", "DDM", "BSP", *DP_VARIANTS):
        from models import dp

        conditional = method not in ("BSP", "DDO-d", "DDM-d")
        samples = train if conditional else case.demands(train)
        if method.startswith("DDM"):
            rules, details = dp.myopic(case, samples, conditional), {}
        else:
            rules, details = dp.refined(case, samples.T.copy(), conditional)
        return dp.costs(case, test, rules, conditional), details

    if method in SAA_VARIANTS:
        history = train if method.endswith("-z") else case.demands(train)
        features = saa.shock_features(history)
        if method.startswith("SAA-2"):
            from models import saa_clipping

            coefficients, details = saa_clipping.solve(case, train, features)
        else:
            coefficients = saa.solve(case, train, features, truncated_bound=method.startswith("SAA-3"))
            details = {"fitting_cost": float(saa.costs(case, train, coefficients, features).mean())}
        history = test if method.endswith("-z") else case.demands(test)
        costs = saa.costs(case, test, coefficients, saa.shock_features(history))
        return costs, {"coefficients": coefficients.tolist(), **details}

    details = {}
    if method == "SAA":
        coefficients = saa.solve(case, train)
    elif method == "DRO-WASS":
        from models.wasserstein import tune

        coefficients, coarse, radius, cv = tune(case, train, saa.costs)
        details = {"coarse_radius": coarse, "radius": radius, "cv_cost": cv}
    elif method in ("DRO-MV", "DRO-PCM"):
        from models.moment_dro import solve

        coefficients, status = solve(case, train, partial=method == "DRO-PCM")
        details = {"solver_status": status}
    else:
        from models.see_sim import solve

        coefficients, status = solve(case, method)
        details = {"solver_status": status}
    return saa.costs(case, test, coefficients), {"coefficients": coefficients.tolist(), **details}


def main():
    parser = argparse.ArgumentParser(description="Fit MSIC benchmarks and evaluate held-out paths.")
    parser.add_argument("--horizons", nargs="+", type=int, choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--alphas", nargs="+", type=float, choices=ALPHAS, default=ALPHAS)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, *DP_VARIANTS, *SAA_VARIANTS, *DRO_VARIANTS), default=BENCHMARKS)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=ARCHIVE)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.data is None:
        shared = args.results / "00_Data"
        args.data = shared if shared.is_dir() else ROOT / "data"
    failures = False

    for case in cases(args.horizons):
        if case.alpha not in args.alphas:
            continue
        train, test = (case.load(split, args.data) for split in ("train", "test"))
        for method in args.methods:
            target = scenario(args.results, case) / f"{case.name}_{method}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not args.refresh:
                continue
            start = perf_counter()
            try:
                costs, details = evaluate(case, method, train, test)
            except (RuntimeError, ValueError) as error:
                print(f"{case.name} {method}: {error}", flush=True)
                failures = True
                continue
            result = dict(
                horizon=case.horizon, alpha=case.alpha, method=method, paths=len(test),
                mean=float(costs.mean()), std=float(costs.std(ddof=1)),
                seconds=perf_counter() - start, **details,
            )
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(target)
            print(f"{case.name} {method}: {result['mean']:.5f} ({result['seconds']:.1f}s)", flush=True)
    update_index(args.results)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

