"""Paths and inventory for the MSIC main experiment."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from .training_case import cases

ROOT = Path(__file__).resolve().parents[3] / "Experiment-Results" / "MSIC"
RUNS = range(1, 6)
BENCHMARKS = (
    "DDO-v", "DDM-v", "DDO-d", "DDM-d", "OR-LRP", "OR-SRP", "OR-TLRP",
    *(f"{method}-{model}-{group}"
      for method in ("SAA", "DRO-MV", "DRO-PCM", "DRO-WASS")
      for model in ((1, 2, 3) if method == "SAA" else (1, 3))
      for group in ("z", "d")),
)


def scenario(root, case):
    return root / "01_Main" / ("T" + case.name[1:])


def update_index(root):
    root.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=root, mode="w", encoding="utf-8-sig", newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(["场景", "T", "alpha", "训练数据", "测试数据", "结果目录", "基准已完成数",
                         "GenSO-z已完成编号", "GenSO-d已完成编号", "每组目标次数", "主结果状态"])
        for case in cases():
            folder = scenario(root, case)
            folder.mkdir(parents=True, exist_ok=True)
            data = [f"00_Data/t{case.horizon:02}_{split}_噪音.csv" for split in ("train", "test")]
            count = sum((folder / f"{case.name}_{m}.json").is_file() for m in BENCHMARKS)
            groups = [[str(i) for i in RUNS if (folder / f"{case.name}_GenSO-{g}_{i}.json").is_file()]
                      for g in ("z", "d")]
            done = count + sum(map(len, groups))
            status = "已完成" if done == len(BENCHMARKS) + 2 * len(RUNS) else ("部分完成" if done else "待运行")
            writer.writerow([folder.name, case.horizon, f"{case.alpha:.2f}", *data,
                             folder.relative_to(root).as_posix(), count, *("|".join(g) for g in groups),
                             len(RUNS), status])
    Path(f.name).replace(root / "实验索引.csv")


if __name__ == "__main__":
    update_index(ROOT)
