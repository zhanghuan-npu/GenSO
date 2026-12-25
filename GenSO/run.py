import argparse
import os
from datetime import datetime
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "GenSO"

from .eoh import EVOL
from .utils.createFolders import OUT_DIR
from .utils.getParas import Paras


def main():
    parser = argparse.ArgumentParser(description="Run a GenSO experiment using LPBS_v2.")
    parser.add_argument("--problem", choices=("msic", "dc"), default="msic")
    parser.add_argument("--runs", type=int, default=5, help="Number of independent runs (default: 5).")
    parser.add_argument("--output", type=Path, help="Directory for the results of this experiment.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        parser.error("Set DEEPSEEK_API_KEY before starting an experiment.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    label = args.problem
    output = args.output or OUT_DIR / f"{label}_{stamp}"
    paras = Paras()
    paras.set_paras(
        method="lpbs_v2",
        problem=args.problem,
        llm_api_endpoint="api.deepseek.com",
        llm_api_key=api_key,
        llm_model="deepseek-v4-pro",
        ec_pop_size=10,
        ec_n_pop=10,
        exp_output_path=output,
    )

    try:
        EVOL(paras).run_multiple(args.runs)
    except ConnectionError as error:
        parser.exit(1, f"{error}\n")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
