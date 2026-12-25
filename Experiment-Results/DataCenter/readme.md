# DataCenter 附录实验

00_Data来自同级「数据中心选址与调度问题/data/processed」，排除未按人口修正的 bak。params_T02 为原 params.json，params_T08 来自 GenSO/DataCenter-demo/data/processed，使用旧加载器时按组选择配置。d_hat 为 200 个候选场景，T02 用 20 个，T08 用 5 个。旧稿另设 100 个 Alibaba 验证场景，未核实具体索引。test 为 Alibaba，azur 为 Microsoft，各 500 个，取前 T 期。

01_Main保存原目录的逐场景成本及 solutions。两期 saa 和 saa_ldr 特别采用 GenSO/DataCenter-demo/results 下的 saa_s=20.json 和 saa_rh_t=2_s=20.json，原目录对应两份解与成本不匹配。GenSO/P15_G10/run_01 为预实验，run_02 至 run_05 为正式实验。各次以 selected.json 和 evaluation.json 为准。新版使用第 101–200 条路径验证。旧 LPSE、含旧算法的比较表与图不纳入。未完成的尝试与中继临时目录已清理，保留监控日志。

02_Batch/check.py 用 Python、numpy、openpyxl 读取每表 A2:A501，按固定成本、上期需求线性规则或固定调度、非负截断、分配限制、超容量同比缩减、积压及期末外包复算。验证保存解的测试成本，未重新求解训练模型。部分解首期无用系数含 NaN。

03_Summary/基线核验.md 报样本标准差和最高 25 项成本均值。旧稿 CVaR 不符合该定义，勿直接沿用。若变更输入、决策信息或评估规则，须重新核验比较条件。

