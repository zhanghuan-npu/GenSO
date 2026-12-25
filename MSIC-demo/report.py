import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from experiment import METHODS, ROOT
from GenSO.problems.msic.training_case import ALPHAS, SETTINGS


DESCRIPTION = r"""
# 20261129 多阶段库存控制数值研究

## 1. 库存问题和训练数据

采用 See 和 Sim（2010）的需求过程。计划期数和参数分别为 $(T,\mu,\bar z)=(5,200,40),(10,200,20),(20,240,12),(30,240,8)$，每个 $T$ 与 $\alpha=0.25,0.50,0.75,1.00$ 交叉。每期冲击 $Z_t$ 独立同分布于 $U[-\bar z,\bar z]$。预测中心从 $v_0=\mu$ 开始，第 $t$ 期期初使用 $v_{t-1}$，需求实现后更新预测状态。

$$
d_t=v_{t-1}+z_t,\qquad v_t=v_{t-1}+\alpha z_t.
$$

如果在线只看到需求，那么在第 $t$ 期末可用 $z_t=d_t-v_{t-1}$ 恢复冲击。订货提前期为零，初始库存 $I_0=0$，每期先下单再观察需求，约束为 $0\le x_t\le260$。未满足需求结转。用 $a^+=\max(a,0)$ 表示正部，则

$$
I_t=I_{t-1}+x_t-d_t,\qquad
L(x,z)=\sum_{t=1}^T\bigl(0.1x_t+0.02I_t^++b_t(-I_t)^+\bigr),
\quad b_{1:T-1}=0.4,\quad b_T=4.
$$

每个场景保存 100 条训练和独立的 1,000 条测试冲击轨迹，CSV 每行是 $T$ 个冲击。固定 $T$ 时，各 $\alpha$ 共享同一组冲击抽样，以便比较相关性变化。常规方法使用全部 100 条训练轨迹。GenSO 用前 50 条拟合订货规则系数，用后 50 条计算适应度。所有样本外成本均在同场景的 1,000 条公共测试路径上计算。

## 2. 对比策略和核心公式

令 $G_t(u)=0.02u^++b_t(-u)^+$，$c=0.1$，$\operatorname{clip}(a)=\min(260,\max(0,a))$。

### 数据驱动最优 DDO、近视 DDM 和基库存 BSP

**DDO** 使用第 $t$ 列的 100 个冲击，逐期倒推。状态为期初库存 $y$ 和需求预测中心 $v$，终端值为零。每期只求一个当前订单，所有冲击情景共享该订单。

$$
\widehat J_t(y,v)=
\min_{0\le x\le260}\left\{
cx+\frac{1}{100}\sum_{i=1}^{100}
\left[G_t(y+x-v-z_{it})+
\widehat J_{t+1}(y+x-v-z_{it},v+\alpha z_{it})\right]\right\}.
$$

**DDM** 用同一条件经验分布，只最小化当期成本。令 $\widehat F_t$ 是训练冲击第 $t$ 列的经验分布，则临界分位数给出

$$
x_t=\operatorname{clip}\!\left(
v+\widehat F_t^{-1}\!\left(\frac{b_t-c}{b_t+0.02}\right)-y
\right).
$$

**BSP** 先把每条训练冲击转为需求轨迹，然后用每一列需求的边际经验分布递推。策略只把库存作为在线状态。令基库存目标为 $q_t$，则 $x_t=\operatorname{clip}(q_t-y)$。

$$
\widehat J_t^{\mathrm{BSP}}(y)=
\min_{0\le x\le260}
\left\{cx+\frac{1}{100}\sum_{i=1}^{100}
[G_t(y+x-d_{it})+\widehat J_{t+1}^{\mathrm{BSP}}(y+x-d_{it})]\right\}.
$$

DDO 和 BSP 利用订货后库存水平的凸性求基库存目标，并对连续状态插值。两端库存超出网格时，使用可解析的线性尾部。库存网格从 2 单位逐级减半，最细为 0.0625 单位。两层网格的初始经验价值相对变化低于 0.03% 时停止加密。表中的相对变化是数值收敛诊断。

### SAA 和 GenSO

**SAA** 用全部历史冲击作为特征，求一个线性规划。

$$
x_t=a_t+\sum_{j<t}w_{tj}z_j,\qquad
\min_{a,w}\frac{1}{100}\sum_{i=1}^{100}L(x(z_i),z_i).
$$

**GenSO-seeded** 和 **GenSO-unseeded** 使用相同的直接订货架构，由 LPBS v2 生成和组合特征 $f_h(t,z_{<t},\mu,\alpha)$。

$$
x_t=a_t+\sum_h w_{th}f_h(t,z_{<t},\mu,\alpha).
$$

系数用拟合集 SAA 求解，在拟合路径上施加订货上下界，验证和样本外执行时把订单截断到可行范围。两组的无先验提示只说明需求有自回归结构，并展示拟合集中的历史需求与冲击。种子组以准确预测中心为种子个体；无种子组独立初始化。当前实验计划在 $T=20$ 的四个场景各运行两组，种群 20，演化 10 代。

### DRO-MV、DRO-PCM 和 DRO-WASS

**DRO-MV** 采用冲击盒 $[-\bar z,\bar z]^T$、训练样本的逐期均值与方差上界，用 $u_t\ge(z_t-\hat\mu_t)^2$ 的辅助变量构造矩歧义集，并最小化最坏分布下的期望成本。

**DRO-PCM** 采用 RSOME 的部分交叉矩思路，用已知的零均值和连续区间冲击和的二阶矩上界。期末成本上界的仿射规则可使用当期及过去的冲击和辅助变量，订货规则使用已观测的冲击。

$$
u_{rt}\ge \left(\sum_{j=r}^t z_j\right)^2,\qquad
\mathbb E[u_{rt}]\le \bar z^2(t-r+1)/3,\quad 1\le r\le t\le T.
$$

**DRO-WASS** 使用经验冲击分布为中心的 1 阶 Wasserstein 球和 $\ell_1$ 地面距离。这里对期望成本使用 $\mathbb R^T$ 上的仿射规则成本延拓，订货上下界则在冲击盒内鲁棒地施加。对这个版本，分段线性凸成本的 Wasserstein 对偶可写成一次 LP。

$$
\min_{a,w}\ \frac{1}{N}\sum_{i=1}^N L(x(z_i),z_i)+\theta\lambda,
\qquad \lambda\ge\operatorname{Lip}_{1}(L(x(\cdot),\cdot)).
$$

半径用训练集内的五折交叉验证选择。先比较 $0.001,0.01,0.1,1,10,100$，再围绕粗选半径 $\theta_0$ 比较 $0.1\theta_0,\ldots,0.9\theta_0$ 与 $2\theta_0,\ldots,9\theta_0$。最后用全部 100 条训练轨迹按选定半径重拟合。样本外路径未参与半径选择。

### 2010 OR 策略 OR-SRP、OR-LRP 和 OR-TLRP

这组使用论文第 5.3 节所示的支持集与协方差版本。$\pi(a,w)$ 是论文定理 1 对 $\mathbb E[(a+w^\top Z)^+]$ 的上界；$\eta$ 是定理 4 对嵌套正部的上界。已知支持集为冲击盒，协方差为 $(\bar z^2/3)I$。

| 策略 | 下单规则 | 求解 |
|---|---|---|
| OR-SRP | $x_t=a_t$ | 用 $\pi$ 上界最小化期望持有与缺货成本，决策在期初固定。 |
| OR-LRP | $x_t=a_t+\sum_{j<t}w_{tj}z_j$ | 用 $\pi$ 上界最小化期望成本，订货上下界在整个盒内成立。 |
| OR-TLRP | $x_t=\operatorname{clip}(a_t+\sum_{j<t}w_{tj}z_j)$ | 求解与截断规则对应的论文模型（17）；用 $\pi$ 上界订货成本，用 $\eta$ 上界库存和缺货中出现的嵌套正部。 |

## 3. 样本外结果

每格为 1,000 条路径总成本的平均值（样本标准差）。空格中的“待完成”表示该运行尚无可报告的结果。
"""


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def main():
    parser = argparse.ArgumentParser(description="Render Markdown from completed MSIC results.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    results = {}
    for path in args.results.glob("t*_*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        results[record["horizon"], record["alpha"], record["method"]] = record

    all_methods = METHODS + ("GenSO-seeded", "GenSO-unseeded")
    parts = [DESCRIPTION]
    for horizon in SETTINGS:
        rows = []
        methods = all_methods if horizon == 20 else METHODS
        best = {}
        ranks = {method: [] for method in methods}
        if horizon == 20:
            for alpha in ALPHAS:
                best[alpha] = min((
                    results[horizon, alpha, method]["mean"]
                    for method in methods
                    if method != "DDO" and (horizon, alpha, method) in results
                ), default=None)
                costs = {
                    method: results[horizon, alpha, method]["mean"]
                    for method in methods if (horizon, alpha, method) in results
                }
                for method, cost in costs.items():
                    lower = sum(other < cost for other in costs.values())
                    tied = sum(other == cost for other in costs.values())
                    ranks[method].append(lower + (tied + 1) / 2)

        for method in methods:
            cells = [method]
            for alpha in ALPHAS:
                data = results.get((horizon, alpha, method))
                cell = f"{data['mean']:.3f}（{data['std']:.3f}）" if data else "待完成"
                if horizon == 20 and method != "DDO" and data and data["mean"] == best[alpha]:
                    cell = f"**{cell}**"
                cells.append(cell)
            if horizon == 20:
                scores = ranks[method]
                cells.append(f"{sum(scores) / len(scores):.2f}" if len(scores) == len(ALPHAS) else "待完成")
                if method == "DDO":
                    cells = [f'<span style="color: #0969da">{cell}</span>' for cell in cells]
            rows.append(cells)
        headers = ["策略", *[f"α = {a:g}" for a in ALPHAS]]
        if horizon == 20:
            headers.append("平均排名")
        parts.extend((f"### T = {horizon}", table(headers, rows)))

    radii = [
        (t, a, f"{r['coarse_radius']:g}", f"{r['radius']:g}", f"{min(r['cv_cost'].values()):.4f}")
        for (t, a, m), r in sorted(results.items()) if m == "DRO-WASS"
    ]
    parts.extend(("## 4. Wasserstein 半径选择",
                  table(["T", "α", "粗选半径", "最终半径", "交叉验证平均成本"], radii)))

    convergence = [
        (t, a, m, r["inventory_grid"], f"{r['empirical_initial_cost']:.4f}",
         f"{100*r['relative_grid_change']:.5f}%", f"{r['seconds']:.1f}")
        for (t, a, m), r in sorted(results.items()) if m in ("DDO", "BSP")
    ]
    parts.extend(("## 5. 动态规划网格收敛",
                  table(["T", "α", "策略", "库存网格", "初始经验价值", "与上一级相对变化", "耗时（秒）"], convergence)))

    parts.extend((
        "## 6. GenSO 是否发现了预测中心",
        "检查各代留存个体中的单个特征。直接误差以真实预测中心为比较对象。"
        "仿射误差允许每期分别用拟合集对该单个特征校准截距和斜率，再在样本外路径上计算 RMSE。"
        "判定数值吻合的阈值为 $10^{-5}$ 件。仿射吻合表示单个特征足以重构中心。"
        "种子脚本的原样保留单独标记。α=0 的中心恒等于 μ，仅列作常数场景。",
    ))
    unseeded = []
    for alpha in ALPHAS[1:]:
        row = results.get((20, alpha, "GenSO-unseeded"))
        if row is None:
            unseeded.append((alpha, "待完成", "待完成", "待完成"))
            continue
        features = row["center"]["features"]
        exact = [record for record in features if record["direct_rmse"] < 1e-5]
        equivalent = [record for record in features if record["affine_rmse"] < 1e-5]
        final_codes = set(row["individual"]["basis_codes"])
        unseeded.append((
            alpha,
            min((record["generation"] for record in exact), default="未出现"),
            min((record["generation"] for record in equivalent), default="未出现"),
            "有" if any(record["code"] in final_codes for record in exact + equivalent) else "无",
        ))
    parts.append(table(
        ["α", "无种子组首次直接吻合的代数", "首次仿射可重构的代数", "最终入选个体含可重构特征"],
        unseeded,
    ))
    resumes = sorted((args.results / "evolution").glob("*/resume_*"))
    if resumes:
        parts.append("以下运行从已保存种群恢复，训练划分和选择规则沿用原设置。"
                     + "、".join(f"{path.parent.name}（第 {path.name.split('_')[-1]} 代）" for path in resumes) + "。")
    for (t, alpha, m), data in sorted(results.items()):
        if "center" not in data:
            continue
        info = data["center"]
        parts.append(f"### T = {t}，α = {alpha:g}，{m}")
        if info["status"] == "constant center":
            parts.append("真实中心为常数。")
            continue
        for feature in info["features"]:
            identity = "原种子" if feature["seed"] else "生成特征"
            direct, affine = feature["direct_rmse"], feature["affine_rmse"]
            verdict = "直接吻合" if direct < 1e-5 else "仿射吻合" if affine < 1e-5 else "未吻合"
            parts.append(
                f"第 {feature['generation']} 代出现，{identity}，{verdict}。"
                f"直接 RMSE {direct:.6g}，仿射 RMSE {affine:.6g}。\n\n"
                + chr(96)*3 + "python\n" + feature["code"] + "\n" + chr(96)*3
            )
    small_sample = args.results / "small_sample.json"
    if small_sample.is_file():
        sample = json.loads(small_sample.read_text(encoding="utf-8"))
        size_rows = []
        for alpha in ALPHAS:
            for size in sample["sizes"]:
                pairs = [r for r in sample["runs"] if r["alpha"] == alpha and r["size"] == size]
                ddo = [r["DDO"]["mean"] for r in pairs]
                bsp = [r["BSP"]["mean"] for r in pairs]
                difference = [b - d for d, b in zip(ddo, bsp)]
                size_rows.append((
                    alpha, size, f"{mean(ddo):.3f}（{stdev(ddo):.3f}）",
                    f"{mean(bsp):.3f}（{stdev(bsp):.3f}）", f"{mean(difference):+.3f}",
                ))
            ddo = results[sample["horizon"], alpha, "DDO"]["mean"]
            bsp = results[sample["horizon"], alpha, "BSP"]["mean"]
            size_rows.append((alpha, 100, f"{ddo:.3f}", f"{bsp:.3f}", f"{bsp-ddo:+.3f}"))
        change = max(r[method]["relative_grid_change"] for r in sample["runs"] for method in ("DDO", "BSP"))
        parts.extend((
            "## 7. T=20 的小样本补货实验",
            f"对原 100 条训练轨迹做 {sample['repeats']} 次独立打乱。每次以排列的前 5、10、20、50 条作为嵌套子集。"
            "两个策略在每个子集上分别拟合，共用原来的 1,000 条样本外路径。"
            "括号内是不同训练子集所得样本外平均成本的标准差。100 条一行使用全训练集，只拟合一次。"
            "最后一列为配对的 BSP 成本减 DDO 成本，正数表示 DDO 的样本外成本更低。",
            table(["α", "训练轨迹数", "DDO", "BSP", "BSP − DDO"], size_rows),
            f"小样本实验最后两层网格的初始经验价值相对变化最大为 {100*change:.5f}%。",
        ))

    tick = chr(96)
    parts.extend((
        "## 复现入口",
        "从项目根目录安装可编辑包及演示依赖后运行以下命令。"
        "进化的 API 转发器会交互读取 DeepSeek 密钥，进化进程通过同一个交换目录发送请求。",
        tick * 3 + "powershell\n"
        'python -m pip install -e ".[msic-demo]"\n'
        "python MSIC-demo/generate_data.py\n"
        "python MSIC-demo/experiment.py\n"
        "python MSIC-demo/small_sample.py\n"
        '$exchange = Join-Path $env:TEMP "genso-msic-api"\n'
        "# 分别在两个终端中运行以下两条命令，使用同一个交换目录。\n"
        "python -m GenSO.experiment_relay $exchange --workers 8\n"
        "python -m GenSO.problems.msic.out_of_sample --horizon 20 --api-exchange $exchange\n"
        "python MSIC-demo/report.py\n" + tick * 3,
        "## 参考",
        "- See, C.-T. 和 Sim, M.（2010）。[Robust Approximation to Multiperiod Inventory Management](https://doi.org/10.1287/opre.1090.0746)。\n"
        "- RSOME。[Multi-Stage Inventory Control](https://xiongpengnus.github.io/rsome/example_dro_inv)。",
    ))
    (args.results / "20261129_MSIC库存数值研究.md").write_text(
        "\n\n".join(parts).strip() + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

