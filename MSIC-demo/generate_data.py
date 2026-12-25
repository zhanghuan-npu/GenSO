import argparse
from pathlib import Path

import numpy as np

from GenSO.problems.msic.training_case import DATA, SETTINGS, cases


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Generate independent MSIC training and test paths.")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--demo-data", type=Path, default=ROOT / "data")
    parser.add_argument("--genso-data", type=Path, default=DATA)
    args = parser.parse_args()

    for directory in (args.demo_data, args.genso_data):
        directory.mkdir(parents=True, exist_ok=True)
    # Reuse shock draws across alpha values at a fixed horizon for paired comparisons.
    draws = {}
    for horizon, (_, bound) in SETTINGS.items():
        train_rng, test_rng = (
            np.random.default_rng(child)
            for child in np.random.SeedSequence([args.seed, horizon]).spawn(2)
        )
        draws[horizon] = {
            "train": train_rng.uniform(-bound, bound, (100, horizon)),
            "test": test_rng.uniform(-bound, bound, (1000, horizon)),
        }
    for case in cases():
        header = ",".join(f"z{t + 1}" for t in range(case.horizon))
        for split, rows in draws[case.horizon].items():
            for directory in (args.demo_data, args.genso_data):
                np.savetxt(case.path(directory, split), rows, delimiter=",",
                           header=header, comments="", fmt="%.12f")


if __name__ == "__main__":
    main()

