# GenSO

[中文说明](README_CN.md)

## Beyond Linear Decision Rules: LLM-Guided Representation Discovery for Data-Driven Optimization

**Huan Zhang**, **Yang Wang**, **Hanzhang Qin**, and **Yue Zhao**

- Huan Zhang and Yang Wang: School of Management, Northwestern Polytechnical University
- Hanzhang Qin: Department of Industrial Systems Engineering and Management, National University of Singapore
- Yue Zhao: HSBC Business School, Peking University

[[SSRN Paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7127438)]

## LPBS_v2

GenSO searches for nonlinear basis functions for decision rules using [LPBS_v2](GenSO/methods/LPBS_v2). The evolutionary search builds on EoH by the MetaAI Group at CityU.

| Problem | Model | Baselines | Results |
| --- | --- | --- | --- |
| Multi-stage inventory control | [MSIC](GenSO/problems/msic) | [Demo](MSIC-demo) | [16 settings](Experiment-Results/MSIC/readme.md) |
| Data center location and scheduling | [DataCenter](GenSO/problems/dc) | [Demo](DataCenter-demo) | [Two and eight periods](Experiment-Results/DataCenter/readme.md) |

## Run a search

Use Python 3.10+ and a Gurobi license suitable for the problem size. Set DEEPSEEK_API_KEY in the environment before starting a search. API requests incur charges. Run generated Python in isolation. Install the maps extra for Cartopy.

    python -m pip install -e .
    python -m GenSO.run --problem msic --runs 1
    python -m GenSO.run --problem dc --runs 1

These examples start new searches in GenSO/out. Use --output to change the destination. The archived experiments use populations of 20 for MSIC and 15 for DataCenter over 10 generations. DataCenter run_01 is a pilot for each horizon. See the archive notes for batch settings. Batch scripts write to Experiment-Results, so use a separate checkout.

## Verify MSIC

The following check evaluates archived Python functions and recomputes inventory costs. Use a trusted checkout. Expect 160 runs and 32 groups.

    python -c "from GenSO.problems.msic.finalize import collect, summary; data, runs = collect(); print(len(runs), len(summary(data)))"
