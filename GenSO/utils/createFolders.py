from pathlib import Path


OUT_DIR = Path(__file__).resolve().parents[1] / "out"


def create_folders(results_path, job=1):
    folder = Path(results_path) / f"results_{job}"
    for subfolder in ("history", "pops", "pops_best"):
        (folder / subfolder).mkdir(parents=True, exist_ok=True)
