import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiment import ROOT, evaluate
from GenSO.problems.msic.training_case import ALPHAS, Case


HORIZON = 20
SIZES = (5, 10, 20, 50)
REPEATS = 5
SEED = 20261201


def run_case(alpha):
    case = Case(HORIZON, alpha)
    data = ROOT / "data"
    train, test = (case.load(split, data) for split in ("train", "test"))
    rng = np.random.default_rng(SEED)
    runs = []
    for replicate in range(1, REPEATS + 1):
        order = rng.permutation(len(train))
        for size in SIZES:
            indices = order[:size]
            row = dict(alpha=alpha, size=size, replicate=replicate, indices=indices.tolist())
            for method in ("DDO", "BSP"):
                costs, grid = evaluate(case, method, train[indices], test)
                row[method] = dict(mean=float(costs.mean()), **grid)
            runs.append(row)
            print(f"alpha={alpha:g} n={size} repeat={replicate}: "
                  f"DDO={row['DDO']['mean']:.3f}, BSP={row['BSP']['mean']:.3f}", flush=True)
    return runs


def main():
    with ProcessPoolExecutor(max_workers=len(ALPHAS)) as pool:
        runs = [run for group in pool.map(run_case, ALPHAS) for run in group]
    output = ROOT / "results" / "small_sample.json"
    output.write_text(json.dumps(dict(horizon=HORIZON, seed=SEED, sizes=SIZES,
                                      repeats=REPEATS, runs=runs), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

