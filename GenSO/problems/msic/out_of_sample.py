import argparse
import random
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from ...methods.LPBS_v2 import llm_interface
from ...methods.LPBS_v2.individual import Individual
from ...methods.LPBS_v2.lpbs import LPBS
from ...numerical_features import ExperimentAPI
from ...utils.createFolders import create_folders
from ...utils.getParas import Paras
from .archive import ROOT as BASE, RUNS, scenario, update_index
from .msic import ORDER_FIT, MSIC
from .training_case import ALPHAS, DATA, SETTINGS


SEED = {
    "descriptions": ["Use the latest noise-adjusted demand relative to the nominal demand level."],
    "basis_codes": [
        "def get_feature(t, z, d, mu):\n    return float(d[-1] - z[-1] - mu) if t else 0.0"
    ],
}



def audit(problem, fit, test, checkpoints):
    """Check individual features against the true center on unseen histories."""
    if not problem.case.alpha:
        return {"status": "constant center", "features": []}
    train_target = problem.case.centers(fit)[:, 1:]
    test_target = problem.case.centers(test)[:, 1:]
    sample = test[:64]
    values = {}
    for generation, population in enumerate(checkpoints):
        for individual in population:
            for description, code in zip(individual["descriptions"], individual["basis_codes"]):
                if code not in values:
                    values[code] = (generation, description)
    hits = []
    best = None
    for code, (generation, description) in values.items():
        try:
            train_feature = problem.feature_values(code, fit)[:, 1:]
            audit_feature = problem.feature_values(code, sample)[:, 1:]
        except (ArithmeticError, ValueError, IndexError, TypeError):
            continue
        x_mean, y_mean = train_feature.mean(axis=0), train_target.mean(axis=0)
        centered = train_feature - x_mean
        variance = (centered ** 2).sum(axis=0)
        slope = np.divide(
            (centered * (train_target - y_mean)).sum(axis=0), variance,
            out=np.zeros_like(x_mean), where=variance > 1e-15,
        )
        intercept = y_mean - slope * x_mean
        direct = np.sqrt(np.mean((audit_feature - test_target[:len(sample)]) ** 2))
        affine = np.sqrt(np.mean((intercept + slope * audit_feature - test_target[:len(sample)]) ** 2))
        candidate = (direct, affine, generation, description, code, intercept, slope)
        if best is None or min(direct, affine) < min(best[:2]):
            best = candidate
        if min(direct, affine) < 1e-5:
            hits.append(candidate)
    if best is not None and not hits:
        hits.append(best)

    records = []
    for _, _, generation, description, code, intercept, slope in hits:
        feature = problem.feature_values(code, test)[:, 1:]
        direct = float(np.sqrt(np.mean((feature - test_target) ** 2)))
        affine = float(np.sqrt(np.mean((intercept + slope * feature - test_target) ** 2)))
        records.append(dict(generation=generation, description=description, code=code,
                            direct_rmse=direct, affine_rmse=affine,
                            seed=(code in SEED["basis_codes"])))
    records.sort(key=lambda record: (record["generation"], min(record["direct_rmse"], record["affine_rmse"])))
    return {"status": "evaluated", "features": records, "distinct_features": len(values)}


def reconstruct(problem, test, checkpoints, final):
    """Calibrate one affine predictor per period, then score periods 2 through T."""
    fit = problem.train
    y = problem.case.centers(fit)[:, 1:]
    target = problem.case.centers(test)[:, 1:]
    variance = np.var(target)
    records, invalid = {}, []
    groups = {"all": set(), "last_generation": set(), "selected": set(final["basis_codes"])}
    for gen, population in enumerate(checkpoints):
        for item in population:
            for desc, code in zip(item["descriptions"], item["basis_codes"]):
                if gen == len(checkpoints) - 1:
                    groups["last_generation"].add(code)
                if code in groups["all"]:
                    continue
                groups["all"].add(code)
                try:
                    x = problem.feature_values(code, fit)[:, 1:]
                    z = problem.feature_values(code, test)[:, 1:]
                    centered = x - x.mean(axis=0)
                    denom = (centered ** 2).sum(axis=0)
                    slope = np.divide((centered * (y - y.mean(axis=0))).sum(axis=0), denom,
                                      out=np.zeros_like(denom, dtype=float), where=denom > 1e-15)
                    pred = y.mean(axis=0) - slope * x.mean(axis=0) + slope * z
                    mse = float(np.mean((target - pred) ** 2))
                    if not np.isfinite(mse):
                        raise ValueError("nonfinite prediction")
                    records[code] = dict(code=code, generation=gen, description=desc,
                                         rmse=mse ** 0.5, r2=float(1 - mse / variance))
                except (ArithmeticError, ValueError, IndexError, TypeError) as exc:
                    invalid.append(dict(code=code, error=str(exc)))
    subsets, reported = {}, {}
    for label, codes in groups.items():
        valid = [v for k, v in records.items() if k in codes]
        if valid:
            best = min(valid, key=lambda row: row["rmse"])
            subsets[label] = dict(best, count=len(valid), archived=len(codes))
            reported[label] = {k: format(best[k], ".6f" if abs(best[k]) >= 1e-6 else ".6g")
                               for k in ("rmse", "r2")}
    return dict(features=list(records.values()), invalid_features=invalid,
                subsets=subsets, reported_metrics=reported)


class CheckpointLPBS(LPBS):
    def _save_generation(self, population, generation, output):
        marker = self.output_path / f"rng_{generation}.json"
        best = self.ec.get_best_individual(population)
        if marker.exists():
            return best
        name = f"population_generation_{generation}.json"
        for folder, data in (("pops", [i.print_as_json() for i in population]),
                             ("pops_best", best.print_as_json())):
            path = output / folder / name
            path.with_suffix(".tmp").write_text(json.dumps(data, allow_nan=False), encoding="utf8")
            path.with_suffix(".tmp").replace(path)
        marker.with_suffix(".tmp").write_text(json.dumps(random.getstate()))
        marker.with_suffix(".tmp").replace(marker)
        return best


def run(configuration, demand_only=False):
    order_fit = ORDER_FIT
    horizon, alpha, seeded, data, results, exchange, size, generations, run_id = configuration
    if demand_only and seeded:
        raise ValueError("Demand-only evolution starts without a seed.")
    problem = MSIC(horizon, alpha, data, demand_only=demand_only)
    feature_inputs = list(problem.basis_prompts.get_func_inputs())
    results = scenario(results, problem.case)
    group = "d" if demand_only else "z"
    prefix = f"{problem.case.name}_GenSO-{group}"
    if seeded:
        prefix += "-seeded"
    label = "Inventory + " + prefix.split("_", 1)[1]
    name = f"{prefix}_{run_id}"
    results.mkdir(parents=True, exist_ok=True)
    summary = results / f"{name}.json"
    if summary.exists():
        saved_result = json.loads(summary.read_text(encoding="utf-8"))
        if (saved_result.get("feature_inputs") != feature_inputs
                or saved_result.get("order_fit") != order_fit
                or saved_result.get("population_size") != size
                or saved_result.get("generations") != generations):
            raise ValueError(f"{summary} uses a different feature interface or order fit. "
                             "Choose another --results directory.")
        return name
    identity = (results.resolve(), data.resolve(), name, order_fit, size, generations)
    key = sha256(repr(identity).encode()).hexdigest()[:24]
    output = results.parents[1] / "02_Batch" / "checkpoints" / name / key
    create_folders(output)
    test = problem.case.load("test", data)
    seed_path = output / "seed.json"
    if seeded:
        seed_path.write_text(json.dumps([SEED], indent=2), encoding="utf-8")

    saved = output / "results_1" / "pops"
    complete = saved / f"population_generation_{generations}.json"
    llm_interface.InterfaceAPI = ExperimentAPI
    if not complete.exists() or not (output / f"rng_{generations}.json").exists():
        llm_interface.InterfaceAPI = ExperimentAPI
        ExperimentAPI.exchange = exchange
        settings = Paras()
        completed = -1
        for i in range(generations + 1):
            if not (output / f"rng_{i}.json").exists():
                break
            completed = i
        load = completed >= 0
        settings.set_paras(
            method="lpbs_v2", problem=problem, exp_output_path=output,
            llm_api_endpoint="api.deepseek.com", llm_api_key=None, llm_model="deepseek-v4-pro",
            ec_pop_size=size, ec_n_pop=generations,
            exp_use_seed=seeded and not load, exp_seed_path=seed_path,
            exp_use_continue=load, exp_continue_id=max(0,completed),
            exp_continue_path=saved / f"population_generation_{completed}.json" if load else None,
        )
        algorithm = CheckpointLPBS(settings, problem)
        random.seed(2023 + run_id)
        np.random.seed(2023 + run_id)
        if load:
            version, state, gauss = json.loads((output / f"rng_{completed}.json").read_text())
            random.setstate((version, tuple(state), gauss))
        algorithm.run()

    checkpoints = [
        json.loads((saved / f"population_generation_{generation}.json").read_text(encoding="utf-8"))
        for generation in range(generations + 1)
    ]
    final = min(checkpoints[-1], key=lambda item: item["objective"])
    individual = Individual.from_json(final)
    individual.y_coef = final["y_coef"]
    costs = problem.costs(individual, test)
    np.testing.assert_allclose(problem.costs(individual, problem.validation).mean(), final["objective"])
    from ...methods.LPBS_v2.llm_interface import Evolution
    prompt = Evolution(None, None, None, False, problem.basis_prompts).get_init_prompt()
    result = dict(
        inventory_coefficient=-1, prompt=prompt, model="deepseek-v4-pro",
        horizon=horizon, alpha=alpha, method=label, run_id=run_id, evolution_seed=2023 + run_id, population_size=size, generations=generations,
        paths=len(test), feature_inputs=feature_inputs, order_fit=order_fit,
        mean=float(costs.mean()), std=float(costs.std(ddof=1)),
        validation=final["objective"], individual=final,
        center=audit(problem, problem.train, test, checkpoints),
    )
    diagnostic = results / f"{prefix}_条件均值重构_{run_id}.json"
    archive = results / f"{prefix}_演化_{run_id}.zip"
    with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for folder in ("pops", "pops_best"):
            for generation in range(generations + 1):
                path = output / "results_1" / folder / f"population_generation_{generation}.json"
                z.write(path, path.relative_to(output))
    archive.with_suffix(".tmp").replace(archive)
    metrics = reconstruct(problem, test, checkpoints, final)
    metrics.update(horizon=horizon, alpha=alpha, method=label, run_id=run_id,
                   fitting_paths=len(problem.train), test_paths=len(test), periods=[2, horizon],
                   source_summary=summary.name, source_evolution=archive.name)
    diagnostic.with_suffix(".tmp").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    diagnostic.with_suffix(".tmp").replace(diagnostic)
    summary.with_suffix(".tmp").write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary.with_suffix(".tmp").replace(summary)
    print(f"{name}: {result['mean']:.5f}", flush=True)
    return name


def main():
    parser = argparse.ArgumentParser(description="Evolve MSIC order features and score held-out paths.")
    parser.add_argument("--horizon", type=int, choices=SETTINGS, default=20)
    parser.add_argument("--alphas", nargs="+", type=float, choices=ALPHAS, default=ALPHAS)
    parser.add_argument("--modes", nargs="+", choices=("seeded", "unseeded"),
                        default=("unseeded",))
    parser.add_argument("--demand-only", action="store_true", help="Use past demands without past noise.")
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-ids", nargs="+", type=int, choices=RUNS, default=list(RUNS))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--results", type=Path, default=BASE)
    parser.add_argument("--api-exchange", type=Path, required=True)
    args = parser.parse_args()
    if args.demand_only and "seeded" in args.modes:
        parser.error("--demand-only requires an unseeded run")
    if args.data is None:
        shared = args.results / "00_Data"
        args.data = shared if shared.is_dir() else DATA
    exchange = args.api_exchange.resolve(strict=True)
    runs = [
        (args.horizon, alpha, mode == "seeded", args.data,
          args.results, exchange,
          args.population_size, args.generations, run_id)
        for run_id in dict.fromkeys(args.run_ids)
        for alpha in dict.fromkeys(args.alphas)
        for mode in dict.fromkeys(args.modes)
    ]
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, runs, repeat(args.demand_only)))
    finally:
        update_index(args.results)


if __name__ == "__main__":
    main()

