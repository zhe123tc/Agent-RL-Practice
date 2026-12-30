# verl-agent 实验记录

> 截至 2026-12-30。数据来自 `~/logs/` 下的训练/评测日志与 `/data/oss_bucket_0/zhq_graphgpo_runs/` 下的产物，逐项核对过；标注"推断"的是没有直接证据的判断。

## 1. 概览

| 项 | 内容 |
|---|---|
| 仓库 | `~/verl-agent`，基于 [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent)（verl 0.3.1.dev0） |
| 上游提交 | `234a913 Add recipe/GraphGPO`、`20bd331 fix(hgpo)`；之后的新增代码均未提交 |
| 自研代码目录 | `recipe/GraphGPO/`（算法、训练脚本、评测脚本、离线分析） |
| 硬件 | 2 × NVIDIA H20（96 GB）；Intel Xeon Platinum 8469C；容器内 20 逻辑核（cpuset `0-9,96-105`）、内存 120 GB |
| 系统与驱动 | Alibaba Cloud Linux 3，内核 5.10，NVIDIA 驱动 580.105.08（CUDA 12.9） |
| 环境 | ALFWorld（text）、WebShop |
| 模型 | Qwen2.5-1.5B-Instruct（主线）、Qwen3-8B（GiGPO 基线） |
| 训练框架 | verl + Ray + vLLM（TP=2）+ FSDP，Hydra 配置 |

## 2. 依赖环境

两个 conda 环境，位于 `/data/conda_envs/`（11-19 备份、12-03 机器重启后 12-03 23:49 恢复，见 `~/logs/conda_env_*.log`）。

| 包 | verl-agent（主环境） | verl-agent-webshop |
|---|---|---|
| Python | 3.12.0 | 3.10.22 |
| torch | 2.8.0+cu128 | 2.6.0 |
| vLLM | 0.11.0 | 0.8.2 |
| Ray | 2.50.0 | 2.50.0 |
| transformers | 4.57.3 | 4.51.1 |
| datasets | 3.0.2 | 5.0.1 |
| pyarrow | 15.0.2 | 25.0.1 |
| flash-attn | 2.7.4.post1 | 2.7.4.post1 |
| xformers | 0.0.32.post1 | 0.0.29.post2 |
| triton | 3.4.0 | 3.2.0 |
| tensordict | 0.10.0 | 0.10.0 |
| alfworld / textworld / gymnasium | 0.3.4 / 1.7.0 / 0.29.1 | 未安装 |
| pyserini（Lucene 检索） | 未安装 | 0.17.0 |
| 其他 | accelerate 1.15.0、peft 0.21.2、hydra-core 1.3.8、tensorboard 2.21.0、numpy 1.26.4 | accelerate 1.15.0、peft 0.17.0、numpy 1.26.4 |

ALFWorld 全部实验在 `verl-agent` 下运行。WebShop 因需要 pyserini/Lucene 单独建了 `verl-agent-webshop`；WebShop 日志里没有记录解释器路径，"它用的是后者"是按环境命名做的推断。

系统 python 是 3.6，没有 hydra，运行脚本前需要把 `/data/conda_envs/verl-agent/bin` 放到 `PATH` 前面。

## 3. 算法与代码位置（`recipe/GraphGPO/`）

统一入口 `python3 -m recipe.GraphGPO.main_graphgpo`，Hydra 配置 `config/graphgpo_trainer.yaml`，由 `algorithm.adv_estimator` 选择算法。

| 文件 | 作用 |
|---|---|
| `graphgpo_ray_trainer.py` | 训练主循环；优势计算分支 graphgpo / graphhca / ctdca |
| `rollout_loop.py` | 多轮 rollout 循环（生成 → 环境交互 → 采集轨迹） |
| `graphgpo_env_manager.py`、`alfworld_envs.py` | ALFWorld 环境封装 |
| `core_graph.py` | 状态转移图与反向 Dijkstra（GraphGPO 核心） |
| `subgoal_advantage.py`、`subgoal_memory.py`、`subgoal_predicates.py` | 子目标辅助优势、M_V 证据表、子目标谓词 |
| `counterfactual.py`、`cf_eval.py` | 反事实分支续跑（L3 表） |
| `ctdca_facts.py`、`ctdca.py` | CTDCA：状态事实抽取、依赖图、反向信用传播 |
| `ctdca_memory.py` | CTDCA 二期：状态签名、历史经验势能 Φ_M、读取必要性反事实表 |
| `ctdca_offline/` | CTDCA 离线验证（统计、校验、单元测试） |
| `ctdca_pair/` | 新版 CTDCA（WebShop）：`detect.py` 决策点与候选对、`resume.py`/`replay_actor.py` 前缀重放与强制候选续跑、`credit.py` 配对信用与段权重、`deps.py` 依赖子图特征、`features.py`/`memory.py` 预测器与历史库、`adapter.py` 接入 trainer |
| `offline_retrieval/` | 历史检索离线实验 stage0–6 |
| `pjt_audit.py`、`paired_flips.py`、`compare_advantages.py`、`merge_branches.py`、`visualize_task.py` | 分析与可视化脚本 |
| `writing-block.md` | 设计笔记 |

算法要点：

- **GraphGPO**（上游）：每个任务组内把观测当节点、动作当边建状态转移图，从成功状态反向 Dijkstra 求距离 d，步级回报 = 10 × γ^d（γ=0.10），组内归一化后与 episode 级优势相加。
- **GraphHCA**：用潜力函数 Φ(s) = γ̄·E[Φ(s')]、Ψ = log max(Φ, ε) 做基于势的信用分配（γ̄=0.95，ε=0.01）。
- **子目标辅助优势 V1/V2**：在 GraphGPO 优势上叠加门控的子目标项 `λ_k·ρ_j·clip(ΔQ_j)·p_jt`，λ_k 从 0.1（≤30 步）线性升到 1.0（80 步）；依赖两张离线表：M_V 证据表 `mv_table.pkl` 与反事实分支表 `stage2_branches.jsonl`（V1）/ `stage2_branches_merged.jsonl`（V2，扩大覆盖）。
- **CTDCA**：从环境状态差分抽事实，按动作读取集建依赖图，信用 `C_i = b_i + γ_d·Σ w_ij·max(C_j,0)`（γ_d=0.9），组内按步位归一化得 A_dep，`A_total = A_base + 0.5·A_dep`，A_base 取 GraphGPO。目标规格（任务类型、目标物、目的地、可移动容器、开关、是否需切开）取自每个游戏文件旁的 `traj_data.json`（`task_type`、`pddl_params`），读不到时才用 `subgoal_predicates.classify_task` 从任务文本解析（不提取可移动容器）。这是环境自带的标注，智能体在交互中只看到任务描述。
- **CTDCA 二期**（设计笔记第 6 节、4.3 节）：在一期上叠加两项。① 历史经验势能：状态签名 x =（任务类型，剩余子目标位置，手持物角色，所在位置角色，灯是否亮），按签名统计历史成功率得 `Φ_M(x) = (α·μ0 + k)/(α + n)`（α=2，每步衰减 0.98），`r_i^mem = Φ_M(x_{i+1}) − Φ_M(x_i)` 作为额外种子加进 `b_i`（λ_m=1.0）；只查询当前批次之前的经验，算完信用再入库。② 反事实校准：按（事实属性，事实种类，消费动作）统计"读取被满足 / 未满足"两臂下动作被环境接受的比例，两臂样本都够时，未满足臂几乎总能成功（≤0.1）判 verified（推断读取升为满置信度），常能成功（≥0.5）判 refuted（不建边）。`memory.enable=False` 或 `λ_m=0` 时与一期逐值一致。
- **新版 CTDCA**（`ctdca_pair/`，设计文档 `~/ctdca_r1_diagnosis/CTDCA_新版方法设计.docx`，与前三版不同，不建反向传播图）：在 WebShop 商品页上取"购买 / 返回搜索"或"选目标选项 / 直接购买"为候选对，用阶段 2 重放前缀、强制另一候选并续跑得到两臂回报差 D，与历史逻辑回归的预测 m = f_φ(S, p, yc) − yc 合成校正差 δ = m + (D − m)/u（u 为配对概率），再按候选概率 p 和续跑概率 ρ 分配到前缀、两条命令与两段续跑上。细节、两次运行与结果见 6.2。

## 4. 公共训练配置

| 项 | ALFWorld | WebShop |
|---|---|---|
| 训练任务数 × 每组轨迹数 | 16 × 8 | 16 × 8 |
| 验证局数 | 128（每 5 步） | 128（每 5 步） |
| 训练步数 / 每局最大步数 | 150 / 50 | 150 / 15 |
| prompt / response 长度 | 2048 / 512 | 2048 / 512 |
| 学习率 / KL | 1e-6 / low_var_kl，系数 0.01 | 同左 |
| PPO mini / micro batch | 256 / 32（每卡） | 64 / — |
| 无效动作惩罚 | 0.1 | — |
| rollout | vLLM，TP=2，显存占用 0.5 | 同左 |
| 存档 | 第 50 / 100 / 150 步 | 同左 |

## 5. ALFWorld 实验

### 5.1 训练与评测结果

"训练验证@150"是训练中第 150 步的验证成功率；"评测"是用第 150 步合并后的模型单独跑 `eval_alfworld_qwen2.5_1.5b*.sh`，ID = `eval_in_distribution`，OOD = `eval_out_of_distribution`，各 128 局，用的是脚本默认的 `env.seed=0`。只比较第 150 步，没有挑最优 checkpoint；三个方法训练中的验证峰值见 5.3、5.4。

| 方法 | 模型 | 训练验证@150 | 评测 ID | 评测 OOD | 存档目录 |
|---|---|---|---|---|---|
| 未训练基座 | Qwen3-8B | — | 0.250 | 0.117 | — |
| GiGPO（verl-agent 原版） | Qwen3-8B | 0.852 | — | — | 未在 OSS 存档目录中 |
| GraphGPO | Qwen2.5-1.5B | 0.953 | **0.961** | **0.867** | `graphgpo_qwen2.5_1.5b_alfworld` |
| GraphGPO + 子目标 V1 | Qwen2.5-1.5B | 0.914 | 0.953 | 0.898 | `graphgpo_subgoal_qwen2.5_1.5b_alfworld` |
| GraphGPO + 子目标 V2 | Qwen2.5-1.5B | 0.812 | 0.836 | 0.789 | `graphgpo_subgoal_v2_qwen2.5_1.5b_alfworld` |
| GraphHCA | Qwen2.5-1.5B | 0.875 | 0.859 | 0.789 | `graphhca_qwen2.5_1.5b_alfworld` |
| CTDCA | Qwen2.5-1.5B | 0.930 | 0.914 | **0.891** | `ctdca_qwen2.5_1.5b_alfworld` |
| CTDCA 二期（Memory Bootstrap） | Qwen2.5-1.5B | 0.938 | 0.930 | 0.852 | `ctdca2_qwen2.5_1.5b_alfworld` |

结论：GraphGPO、CTDCA、CTDCA 二期三个方法在 12-06 至 12-07 补做了三个评测种子的复测（见下面的"三种子复测"）。按三个种子的均值，CTDCA 与二期在 ID、OOD 上都高于 GraphGPO：ID 高 0.040 和 0.073，OOD 高 0.094 和 0.042。两期之间，二期的 ID 更高（均值高 0.034），一期的 OOD 更高（均值高 0.052）。上表中 GraphGPO 种子 0 的 0.961 / 0.867 是它三次里最好的一次，只看这一行会得出"GraphGPO 最好"的相反结论。

子目标 V1、V2 和 GraphHCA 没有做复测，仍是种子 0 的单次结果：V1 的 ID 0.953 高于 CTDCA 三次的结果、落在二期的三次范围之内，OOD 0.898 落在 CTDCA 三次的范围之内，所以不能说明 V1 与两期有差别；V2 和 GraphHCA 的单次成绩都低于三个复测方法的均值。未训练基座用的是 Qwen3-8B，和 1.5B 各行不是同一模型，只能看量级。

噪声参考：128 局、成功率 0.9 附近，单次成功率的标准差约 0.027，两次独立评测之差约 0.038；所以 0.04 以内的单次差距不能说明问题。实测的波动比这更大：同一个模型只换评测种子，成功率最多相差 0.12（GraphGPO 的 ID 从 0.781 到 0.961，相差 23 局；CTDCA 和二期只相差 3–6 局）。训练仍然是单种子，评测种子只影响抽到哪些题，不改变模型。

分任务数字的来源：下面三段里的分任务成功率都取自日志，评测日志里的这类指标是按步加权的（每局步数不同，权重就不同），与按局重算的结果不一致。按局重算的做法是每局取各步奖励的最大值，大于 5 记为成功，算出的总数与总成功率一致，所以分任务的比较以下面"三种子复测"里按局重算的表为准，日志里的分项只作参考。

按任务类型的验证成功率（第 150 步，取自训练日志）：

| 任务类型 | GraphGPO | 子目标 V1 | 子目标 V2 | GraphHCA | CTDCA | CTDCA 二期 |
|---|---|---|---|---|---|---|
| look_at_obj_in_light | 0.882 | 0.882 | 0.700 | 0.700 | 0.800 | 0.800 |
| pick_and_place | 0.971 | 1.000 | 0.868 | 0.947 | 1.000 | 0.974 |
| pick_clean | 1.000 | 1.000 | 0.864 | 0.909 | 0.909 | 0.909 |
| pick_cool | 1.000 | 0.923 | 0.850 | 0.850 | 0.900 | 1.000 |
| pick_heat | 1.000 | 0.929 | 0.833 | 1.000 | 0.917 | 1.000 |
| pick_two_obj | 0.857 | 0.667 | 0.692 | 0.769 | 0.923 | 0.885 |

CTDCA 独立评测的分项（种子 0，取自日志，按步加权；GraphGPO 括号内）：ID 上 pick_two_obj 0.955（0.789）、pick_and_place 0.900（0.967）、look_at 0.833（1.000）、pick_clean 0.880（1.000）；OOD 上 pick_two_obj 0.909（0.800）、pick_cool 1.000（0.833）。按这些数字，CTDCA 的 OOD 优势主要来自 pick_two_obj，ID 上的失分主要在 look_at_obj_in_light；后半句与按局重算不符：按三次合计，CTDCA 的 ID 在 look_at 上并不比 GraphGPO 低（24/27 对 21/24），低的是 pick_cool（见下面的表）。

CTDCA 二期独立评测的分项（括号内为一期；取自日志，按步加权）：ID 上 look_at 0.944（0.833）、pick_and_place 1.000（0.900）、pick_cool 1.000（0.933）、pick_heat 0.833（1.000）、pick_clean 0.840（0.880）、pick_two_obj 0.955（0.955）；OOD 上 pick_clean 0.703（0.811）、look_at 0.818（1.000）、pick_and_place 0.895（0.842）、pick_two_obj 0.909（0.909）、pick_heat 0.897（0.897）、pick_cool 1.000（1.000）。合计 ID 多 2 局、OOD 少 5 局，各类型的涨跌都是几局之差。其中 OOD 上 look_at 一项是错的：按局重算，种子 0 下两期都是 6/6。

#### 三种子复测（12-06 至 12-07）

GraphGPO、CTDCA、CTDCA 二期各用三个评测种子（0、1、500）评测了 ID 和 OOD，模型都是第 150 步。下表是按局重算的成功局数和成功率，均值是三次合计的成功局数除以 384。

| 方法 | ID 三次（种子 0 / 1 / 500） | ID 均值 | OOD 三次（种子 0 / 1 / 500） | OOD 均值 |
|---|---|---|---|---|
| GraphGPO | 123 / 112 / 100 局 = 0.961 / 0.875 / 0.781 | 0.872 | 111 / 97 / 106 局 = 0.867 / 0.758 / 0.828 | 0.818 |
| CTDCA | 117 / 118 / 115 局 = 0.914 / 0.922 / 0.898 | 0.912 | 114 / 120 / 116 局 = 0.891 / 0.938 / 0.906 | 0.912 |
| CTDCA 二期 | 119 / 123 / 121 局 = 0.930 / 0.961 / 0.945 | 0.945 | 109 / 109 / 112 局 = 0.852 / 0.852 / 0.875 | 0.859 |

读法：

- 三次评测里，CTDCA 和二期每一次都高于同种子的 GraphGPO。
- 二期的 ID 三次都高于一期（多 2、5、6 局）；一期的 OOD 三次都高于二期（多 5、11、4 局）。
- GraphGPO 的波动最大，ID 三次相差 23 局；CTDCA 和二期的极差是 3–6 局。只评一个种子时，GraphGPO 可以高于或低于另外两个方法。

按任务类型拆开（三次合计的成功局数 / 总局数）：

| 任务类型 | ID：GraphGPO | ID：CTDCA | ID：二期 | OOD：GraphGPO | OOD：CTDCA | OOD：二期 |
|---|---|---|---|---|---|---|
| pick_and_place | 129/150 | 138/155 | 150/155 | 126/149 | 131/141 | 123/141 |
| pick_clean | 71/74 | 68/74 | 67/74 | 71/94 | 82/98 | 69/98 |
| pick_heat | 16/18 | 19/19 | 15/19 | 30/42 | 39/45 | 39/45 |
| pick_cool | 67/76 | 55/62 | 61/62 | 56/61 | 63/64 | 63/64 |
| pick_two_obj | 31/42 | 46/47 | 46/47 | 14/21 | 20/21 | 21/21 |
| look_at_obj_in_light | 21/24 | 24/27 | 24/27 | 17/17 | 15/15 | 15/15 |

各方法抽到的局数不同（例如 ID 的 pick_and_place 是 150、155、155 局），因为题目是按种子抽的。读法：

- 相对 GraphGPO，CTDCA 在 ID 上多 15 局：pick_two_obj 多 15 局、pick_and_place 多 9 局、pick_cool 少 12 局；在 OOD 上多 36 局，除 look_at（都是全对，局数不同）外每类都多，pick_clean 多 11 局。二期在 ID 上多 28 局：pick_and_place 多 21 局、pick_two_obj 多 15 局、pick_cool 少 6 局；在 OOD 上多 16 局，pick_heat、pick_cool、pick_two_obj 各多 7–9 局，pick_clean、pick_and_place、look_at 各少 2–3 局。三类方法的总局数略有不同（相差不超过 14 局），上面的局数差没有按局数折算。
- 二期的 ID 比 CTDCA 多 13 局，其中 pick_and_place 多 12 局、pick_cool 多 6 局，pick_heat 少 4 局。二期的 OOD 比 CTDCA 少 20 局，其中 pick_clean 少 13 局、pick_and_place 少 8 局，其余四类合计多 1 局（这三个模型在 OOD 上各类的总局数相同）。

评测种子是怎么起作用的：

- 评测脚本把 `env.seed` 写死为 0，`data.val_batch_size=128`、`env.rollout.n=8`、`temperature=0.4`、`do_sample=True`。换种子是在命令行追加 `env.seed=<种子>`。
- 128 个验证进程的种子依次是 `env.seed + 1000 + i`（i = 0…127）。每个进程各自把完整题目列表（ID 140 局、OOD 134 局）打乱后玩第一局，进程之间不去重，所以 128 局里有重复的题目，三个模型的同一进程玩的是同一局。
- 种子加 1 只是把题目在进程之间轮换一位（种子 1 与种子 0 的题目列表有 127/128 相同），题目集合基本不变；种子 500 才是另一组题。种子 0 的 ID 有 90–91 种不同的题面，OOD 只有 56–57 种；三个种子合起来覆盖 ID 118 种、OOD 72 种题面。
- 种子 0 下 GraphGPO 的题目集合与 CTDCA、二期不同（GraphGPO 在 11-11 评测，两期在 12-05、12-06 评测），但属于同一题池，原因没有查明；`test.parquet` 在 11-11 之后重写过元数据（见 8.2），行顺序可能因此变了（推断）。种子 1 和 500 下三个方法的题目集合完全相同，这两个种子下的比较是同题比较。
- 一次评测实际约 5 分钟（ID 5.5 分钟、OOD 4.5 分钟）。

### 5.2 各次运行记录

| 日期 | 实验 | 日志 | 备注 |
|---|---|---|---|
| 11-07 | GiGPO，Qwen3-8B，150 步 | `gigpo_qwen3_8b.log` | 入口 `verl.trainer.main_ppo`，其余配置同上 |
| 11-09 | 基座评测 ID / OOD | `eval_base_id.log`、`eval_base_ood.log` | Qwen3-8B 未训练 |
| 11-11 | GraphGPO 150 步 + 评测 | `graphgpo_qwen2.5_1.5b.log`、`eval_graphgpo_1.5b_{id,ood}.log` | |
| 11-12 | 反事实分支 stage2 | `cf_stage2.log` | 产出 `stage2_branches.jsonl`；日志末尾有 vLLM 引擎退出报错，产物已生成 |
| 11-12 | 子目标 V1 150 步 + 评测 | `graphgpo_subgoal_1.5b.log`、`eval_subgoal_1.5b_{id,ood}.log` | |
| 11-13 | 子目标 V2 多次启动失败 | `graphgpo_subgoal_v2_1.5b{,_inproc,_tp1,_v8..v11}.log` | |
| 11-13 → 11-14 | 子目标 V2 150 步（v12）+ 评测 | `graphgpo_subgoal_v2_1.5b_v12.log`、`graphgpo_subgoal_v2_eval_{id,id2,ood}.log` | 用扩大覆盖后的 L3 表 |
| 11-26 | GraphHCA 8 次启动失败 | `graphhca_qwen2.5_1.5b_failed_{launch,env,whitelist,oom,cpulimit,gpu,lazyval_oom,xformers}.log` | 见第 8 节 |
| 11-27 → 11-28 | GraphHCA 150 步 + 评测 | `graphhca_qwen2.5_1.5b.log`、`graphhca_eval_{in,out_of}_distribution.log` | |
| 12-04 → 12-05 | CTDCA 150 步 + 评测 | `ctdca_qwen2.5_1.5b_alfworld.log`、`ctdca_eval_{id,ood}.log` | 见 5.3 |
| 12-06 | CTDCA 二期冒烟 + 150 步 + 评测 | `ctdca2_smoke.log`、`ctdca2_qwen2.5_1.5b_alfworld.log`、`ctdca2_eval_{id,ood}.log` | 见 5.4 |
| 12-06 夜 → 12-07 | GraphGPO、CTDCA、二期三个模型补做种子 1 和种子 500 的 ID / OOD 评测（共 12 次） | `seed{1,500}_eval_{graphgpo,ctdca,ctdca2}_{id,ood}.log`，总控输出 `seed{1,500}_eval_driver.log` | 驱动脚本 `~/logs/seed1_evals.sh`（种子由第一个参数传入）；GraphGPO 的合并模型从 `global_step_150` 重新合并到 `/dev/shm/graphgpo_merged_step_150`；结果见 5.1 的"三种子复测" |

### 5.3 CTDCA

- 12-03 至 12-04：实现、离线验证、集成、9 轮冒烟测试（`ctdca_smoke.log`、`ctdca_smoke_base_graphgpo.log`）。
- 12-04 04:22 首次启动，因走 GPU 虚拟化层，每步约 38 分钟，跑到第 10 步后停掉（`ctdca_qwen2.5_1.5b_alfworld_shim_slow.log`，结果已作废）。
- 12-04 13:01 用 GPU 直连重启，生成阶段回到 250–305 秒/步，12-05 08:55 跑完 150 步，全程无报错。
- 12-06 00:26 评测，用 `eval_alfworld_qwen2.5_1.5b_graphhca.sh`，ID 0.914、OOD 0.891。启动时额外传了 `ray_init.num_cpus=64`（当前容器核数少，防止资源等待卡死），并把实验名、输出目录改成 ctdca 前缀；评测配置本身未改。
- 目标规格的来源（12-06 核对代码）：`ctdca_facts.py` 的 `goal_for` 先读游戏文件旁 `traj_data.json` 里的 `task_type` 和 `pddl_params`（目标物、父节点、可移动容器、开关、是否切开），读不到时才用 `subgoal_predicates.classify_task` 从任务文本解析，文本解析不提取可移动容器。在离线轨迹 `offline_retrieval/eval_trajectories.jsonl` 的 30 个游戏（只有清洗、加热、冷却三类）上，两种来源得到的目标规格忽略大小写后完全一致；放置、放两个物体、灯下看物体三类没有做过这项比对。
- 训练中的验证峰值是 0.961（第 105 步），第 150 步比峰值低 4 局；第 105–150 步的五次验证均值是 0.922。

训练中的验证成功率（128 局）：

| 步 | CTDCA | GraphGPO | GraphHCA |
|---|---|---|---|
| 0 | 0.133 | 0.172 | 0.133 |
| 5 | 0.211 | 0.117 | 0.156 |
| 10 | 0.305 | 0.156 | 0.195 |
| 15 | 0.391 | 0.250 | 0.211 |
| 20 | 0.570 | 0.289 | 0.312 |
| 25 | 0.477 | 0.391 | 0.320 |
| 30 | 0.508 | 0.414 | 0.375 |
| 50 | 0.773 | 0.719 | 0.734 |
| 100 | 0.898 | 0.930 | 0.922 |
| 150 | 0.930 | 0.953 | 0.875 |

GraphGPO 与 GraphHCA 的第 35–45 步数值未抽取。读法：

- 前期收敛明显更快。第 20 步约为两条基线的两倍，第 50 步高 4–5 个点。
- 第 20–35 步有一段平台期（0.48–0.57），之后才继续上升。
- 后期被追平。第 100 步反而低 2–3 个点，最终与 GraphGPO 相差 2.3 个点，在噪声范围内。
- 训练全程稳定：梯度范数 1.2–2.8，依赖优势与基础优势之比 0.3–1.2，无异常放大。

### 5.4 CTDCA 二期（Memory Bootstrap 与反事实校准）

- 12-06：实现 `ctdca_memory.py` 并接入（见第 3 节）。单元测试覆盖一期逐值等价、无泄漏、保存往返、反事实升降级、DictConfig 输入（`ctdca_offline/test_ctdca_unit.py`）。
- 与设计笔记的一处差别：笔记里是"检索相似历史经验再按相似度加权"，这里改成按精确状态签名查表。原因是第 7 节的离线检索实验里，各种历史检索打分的排序准确率只有 0.45–0.52，与平局基线相当。ALFWorld 的任务结构只有 6 类，按子目标位置和角色做精确匹配就够用（训练中状态覆盖率一直是 1.00）。
- 离线验证（`ctdca_offline/validate_ctdca_mem.py`）：把 960 条历史轨迹按 14 个批次回放，每批先用旧记忆算信用、再入库。无泄漏；状态覆盖率 95.2%；Φ_M 预测最终成功的 AUC 0.81，Brier 0.048（基线 μ0 为 0.060），分桶单调；与一期 A_dep 的 Spearman 0.944，符号一致率 98.9%；λ_m 取 0.5 / 1.0 / 2.0 时 Spearman 为 0.954 / 0.944 / 0.917，据此 λ_m 定为 1.0。这批轨迹是原始策略采的（成功率 6.4%），只能说明机制正确，不能预测训练收益。
- 反事实校准在 ALFWorld 上只有降级一侧起作用。唯一靠推断（置信度 0.5）的读取是 `put` 对 `cleaned` 的读取，它被判为 refuted；另有 5 个读取模式判 verified，但对应的读取本来就有观测证据，升级触发为 0。
- 冒烟测试（`ctdca2_smoke.log`）前三次都没跑起来，都是启动命令的问题（见第 8 节）。第四次跑通后发现 memory 被静默忽略（Hydra 嵌套配置是 DictConfig），修掉后第五次通过。
- 12-06 02:05 用 GPU 直连启动，20:18 跑完 150 步，全程 18 小时 12 分（一期 19 小时 46 分），无报错。训练中验证@150 = 0.938。
- 12-06 20:46 评测，脚本与一期相同，ID 0.930、OOD 0.852。

训练中的验证成功率（128 局）：

| 步 | CTDCA 二期 | CTDCA | GraphGPO |
|---|---|---|---|
| 0 | 0.133 | 0.133 | 0.172 |
| 5 | 0.195 | 0.211 | 0.117 |
| 10 | 0.305 | 0.305 | 0.156 |
| 15 | 0.320 | 0.391 | 0.250 |
| 20 | 0.570 | 0.570 | 0.289 |
| 25 | 0.547 | 0.477 | 0.391 |
| 30 | 0.594 | 0.508 | 0.414 |
| 40 | 0.773 | 0.695 | — |
| 50 | 0.891 | 0.773 | 0.719 |
| 100 | 0.922 | 0.898 | 0.930 |
| 150 | 0.938 | 0.930 | 0.953 |

读法：

- 第 25–50 步高于一期：第 30 步 0.594（一期 0.508），第 50 步 0.891（一期 0.773、GraphGPO 0.719）。
- 第 20 步之前两期基本重合；第 20–35 步二期同样有一段平台，只是位置更高（0.55–0.59 对一期的 0.48–0.57）。
- 第 100 步后三条曲线都到 0.90–0.95 的平台，二期没有保住领先：第 100 步 0.922 低于 GraphGPO 的 0.930，最终训练验证只比一期高 0.008。
- 二期的验证峰值是 0.969（第 115 步），末步比峰值低 4 局；第 105–150 步的五次验证均值，二期 0.944、一期 0.922、GraphGPO 0.918。

训练中的 memory 指标：

| 步 | 状态键数 | μ0 | 状态覆盖率 | mean abs r_mem | r_mem 为正 | 为负 | Brier(Φ_M) | Brier(μ0) | 读取被 refuted |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 103 | 0.045 | 1.000 | 0.007 | 0.186 | 0.177 | 0.040 | 0.047 | 0.000 |
| 50 | 159 | 0.287 | 1.000 | 0.084 | 0.522 | 0.301 | 0.247 | 0.376 | 0.042 |
| 100 | 159 | 0.491 | 1.000 | 0.090 | 0.513 | 0.238 | 0.182 | 0.256 | 0.067 |
| 150 | 159 | 0.600 | 1.000 | 0.064 | 0.374 | 0.173 | 0.185 | 0.250 | 0.022 |

读法：

- 状态签名共 159 种，第 5 步之后没有未见过的状态。
- Φ_M 全程比全局成功率 μ0 更准，Brier 低 15–34%。
- 反事实校准只触发降级，影响 2–7% 的读取；verified 升级全程为 0。
- 梯度范数 0.93–1.55，依赖优势与基础优势之比 0.48–1.11，无异常放大。

后期回落的检查（12-06，三个方法都看了）：

- 平台期验证值的标准差是 0.016（二期）和 0.026（一期），不超过 128 局的二项噪声（成功率 0.9 附近约 0.027），所以末步比峰值低几局属于正常波动。
- 二期后期的梯度范数 0.7–1.5、裁剪比例约 0.003、单步策略变化量约 0.001，没有不稳定迹象。
- 训练集只有 16 个游戏，后期有 30–60% 的组内奖励完全相同，这些组没有优势信号。
- 没有解释的一点：三个方法的策略熵后期都从约 0.47 升到 0.7–0.8，原因没有定位。

结论：三个评测种子下，二期的 ID 每次都高于一期（均值高 0.034），一期的 OOD 每次都高于二期（均值高 0.052），差距集中在 pick_clean 和 pick_and_place（见 5.1 的"三种子复测"）。训练中段的领先仍是单次训练的观察，没有换训练种子验证；也没有做"只开 memory、不开反事实校准"的消融，所以不能把 OOD 的差距归到具体哪一项。

一个没有验证的解释：反事实校准删掉了 `put` 对 `cleaned`、`cooled`、`heated` 的读取边（训练末期，读取前置未满足时 `put` 仍被环境接受的比例分别是 0.94、0.95、0.90，于是判为 refuted）。判据用的是"动作是否被接受"，而这几个任务能否成功取决于物体是否带着这些属性，被接受不等于做对了；少建这几条边后，放置动作就分不到对应属性读取的信用。这个解释需要"只开 memory、关闭反事实校准"的消融才能确认。

## 6. WebShop 实验

默认搜索引擎在该容器上不可用，于是用 pyserini/Lucene 另建了环境，并分别用两种引擎训练和评测。配置同第 4 节，每局最多 15 步。

| 方法 | 训练用搜索引擎 | 训练验证@150 | 评测（128 局） | 存档目录 |
|---|---|---|---|---|
| GraphGPO | 默认 | 0.789 | 0.766 | `graphgpo_qwen2.5_1.5b_webshop` |
| 上面这个模型 | 评测时换 Lucene | — | 0.672 | — |
| GraphGPO | Lucene | 0.812 | 0.734 | `graphgpo_qwen2.5_1.5b_webshop_lucene` |
| GraphHCA | Lucene | 0.828 | 0.727 | `graphhca_qwen2.5_1.5b_webshop_lucene` |
| GraphGPO 原版第 150 步（记录轨迹） | — | — | 0.703（64 局） | `webshop_eval_trajs/original_step150` |

"哪个模型用哪种引擎评测"是按日志文件名和模型路径对应出来的。在 Lucene 下 GraphGPO 与 GraphHCA 基本持平（0.734 对 0.727）。

| 日期 | 日志 |
|---|---|
| 11-18 | `graphgpo_webshop_train.log`、`graphgpo_webshop_eval.log`、`graphgpo_webshop_eval_lucene.log` |
| 11-19 | `graphgpo_webshop_train_lucene.log`、`graphgpo_webshop_eval_lucene_retrain.log` |
| 11-24 | `graphgpo_webshop_eval_trajs.log`（评测循环中记录轨迹） |
| 11-28 | `graphhca_qwen2.5_1.5b_webshop.log`、`graphhca_webshop_eval.log` |

### 6.1 12-08 之后的 WebShop 实验（Lucene 引擎）

配置同上：16 任务 × 8 = 128 局/步，lr 1e-6，KL loss 0.01，每局最多 15 步，150 步，训练种子 0（除注明外）。评测脚本 `eval_webshop_qwen2.5_1.5b.sh`，128 局，评测种子只换题目、不换模型（见 8.2）。成功率与连续得分都来自各评测日志的最后一行。

| 方法 | 训练验证@150 | 评测 seed 0 / 1 / 500 | 均值 | 存档目录（`checkpoints/` 下） | 日志（`~/logs/`） |
|---|---|---|---|---|---|
| GraphGPO（Lucene） | 0.812 | 0.734 / 0.773 / 0.781 | 0.763 | `graphgpo_qwen2.5_1.5b_webshop_lucene` | 评测 12-15：`graphgpo_qwen2.5_1.5b_webshop_eval_seed{1,500}.log`（seed 0 见上表） |
| GraphGPO（训练种子 1） | 0.820 | 0.781 / 0.813 / 0.742 | 0.779 | `graphgpo_seed1_qwen2.5_1.5b_webshop` | `graphgpo_seed1_qwen2.5_1.5b_webshop{,_eval_seed0,_eval_seed1,_eval_seed500}.log` |
| GraphHCA | 0.828 | 0.727 / — / — | — | `graphhca_qwen2.5_1.5b_webshop_lucene` | 11-28（见上表），未补种子 1、500 |
| HGPO | 0.742 | 0.734 / 0.742 / 0.734 | 0.737 | `hgpo_qwen2.5_1.5b_webshop` | `hgpo_qwen2.5_1.5b_webshop.log`、`hgpo_qwen2.5_1.5b_webshop_eval_seed{0,1,500}.log` |
| Unified CTDCA | —（训练日志不在 `~/logs`） | 0.719 / 0.719 / 0.711 | 0.716 | `ctdca_unified_qwen2.5_1.5b_webshop_lucene` | `ctdca_unified_qwen2.5_1.5b_webshop_lucene_eval_seed{0,1,500}.log` |
| CTDCA | 0.727 | 0.672 / 0.742 / 0.680 | 0.698 | `ctdca_qwen2.5_1.5b_webshop_lucene` | `ctdca_qwen2.5_1.5b_webshop_lucene.log`、`ctdca_qwen2.5_1.5b_webshop_eval{,_seed1,_seed500}.log` |
| GRPO | 0.711 | 0.703 / 0.688 / 0.695 | 0.695 | `grpo_qwen2.5_1.5b_webshop_lucene` | `grpo_qwen2.5_1.5b_webshop_lucene.log`、`grpo_qwen2.5_1.5b_webshop_lucene_eval_seed{0,1,500}.log` |
| **ctdca_pair_dep**（新版 CTDCA，含依赖子图特征） | 0.680 | 0.594 / 0.656 / 0.539 | 0.596 | `ctdca_pair_dep_qwen2.5_1.5b_webshop_lucene` | 12-29 至 12-30：`ctdca_pair_dep_qwen2.5_1.5b_webshop_lucene.log`、`..._eval_seed{0,1,500}.log` |
| ctdca_pair（新版 CTDCA，仅目标字段） | 0.328 | 0.313 / 0.344 / 0.352 | 0.336 | `ctdca_pair_qwen2.5_1.5b_webshop_lucene` | 12-28 至 12-29：`ctdca_pair_qwen2.5_1.5b_webshop_lucene_{step0-51,resume7,resume8}.log`、`..._eval_seed{0,1,500}.log` |

GraphGPO 两个训练种子的三种子均值分别为 0.763 与 0.779，说明这套配置下 GraphGPO 在 WebShop 上的结果稳定。HGPO、Unified CTDCA、GRPO、CTDCA 四个方法落在 0.70–0.74，彼此差距在评测种子波动范围内。新版 CTDCA 两次运行见 6.2。

### 6.2 新版 CTDCA：配对反事实信用（`recipe/GraphGPO/ctdca_pair/`）

设计文档：`~/ctdca_r1_diagnosis/CTDCA_新版方法设计.docx`（同目录有提取的文本）。训练脚本 `run_qwen2.5_1.5b_webshop_train_ctdca_pair.sh`，`algorithm.adv_estimator=ctdca_pair`，`u0=0.2`，预测器 `min_records=20`、`C=1.0`。

**方法**。每条轨迹开局随机抽一种决策类型（config 或 switch），第一个"自然动作属于候选对且响应含 `<think>`"的位置为决策点。switch 对：c = `click[buy now]`，r = `click[back to search]`；config 对：c = `click[<目标选项>]`，r = `click[buy now]`。p = σ(lp_r − lp_c)，u = max(p, u0)。两阶段 rollout：阶段 1 自然 rollout 并记录决策点；阶段 2 按 env_seed 重建 WebShop 环境、重放前缀、校验决策 prompt 与自然轨迹逐字一致，强制执行另一候选，再用当前策略续跑到结束，得到 yc、yr。自然抽到 r 必补跑 c；自然抽到 c 以概率 η = (u − p)/(1 − p) 补跑 r；未命中的轨迹按普通样本更新。预测器 f_φ 为 L2 逻辑回归（sklearn），输入 S + p + yc，按 1/u 加权，记录不足 20 条或标签只有一类时输出 0.5；历史库 `pair_memory/pairs.jsonl` 只追加配对记录，每步重新拟合并保存 `predictor.pkl`，本轮预测用上一步的模型。信用：m = f − yc，D = yr − yc，δ = m + (D − m)/u（配对）或 m（未配对）；b 为同组其他自然轨迹的成功率；段权重 prefix = B、cmd_c = (1−p)(B − pδ)、cmd_r = p(B + (1−p)δ)、cont_c = (1−ρ)(yc − b)、cont_r = ρ(yr − b)，其中 B = yc − b + ρD，ρ = p/u（未配对时 ρ = 0）。另一臂的命令作为虚拟样本进入 batch，权重取对应 cmd 项。命中轨迹用段权重替换原优势，未命中轨迹用 GRPO 优势。

**两次运行**。

- `ctdca_pair`（12-28 至 12-29）：预测器只用目标字段（决策类型、`target_selected`、`missing_count`、步号、剩余预算）加 p、yc，不含依赖子图特征。原因是实现时漏掉了设计文档第 1、3 节；发现后决定跑完，作为"仅目标字段"对照。运行不顺利：第 51–54 步因 replay 的 goal 对应关系错误重跑，之后从 step 50 续训，续训后数据顺序与前 50 步不同；micro batch 从 8/16/16 调到 4/8/8，vLLM util 从 0.6 调到 0.5；pair_memory 中移除了 53 条未配对记录；step 101 起 replay server 改为每步重建（见 8.2）。训练验证 step 100 为 0.680，step 150 跌到 0.328，三种子评测 0.313 / 0.344 / 0.352。
- `ctdca_pair_dep`（12-29 至 12-30）：补齐 30 维依赖子图特征（`deps.py`）：从自然轨迹的观测文本解析事实（页面位置、可见与已选项、标题匹配、价格、是否购买），推断每步读集与写集，读取连到同事实的最近写入者，再统计决策点周围一跳、两跳依赖路径的类型计数、目标选项三态（可选 / 已选 / 不可确认）、标题与价格条件的 supported / conflict / unknown、目标写入是否被覆盖、两个候选的读取能否到达前缀写入的证据、剩余预算；不含绝对步号。第一次尝试在 step 45 验证后重建环境池时因一个 WebshopWorker SIGSEGV 崩溃（见 8.2），当时没有自动续训，约 6.5 小时后才发现；归档崩溃日志与 pair_memory 后从 step 0 重跑，驱动脚本 `~/logs/ctdca_pair_eval_then_dep_train.sh` 加了自动续训循环，`save_freq=25`。重跑 150 步无崩溃，训练验证 step 70 达到 0.688，step 150 为 0.680，三种子评测 0.594 / 0.656 / 0.539。

**结果**。含依赖子图特征的运行比仅目标字段的对照高 0.26（0.596 对 0.336），且没有重现对照的末段回落。这是单次训练的对比，两次运行之间除了预测器输入还差 micro batch、vLLM util 与 save_freq，不能把全部差距归到依赖特征上。dep 运行仍比 GRPO 低约 0.10，比 GraphGPO 低 0.17–0.18。

**配对指标**（dep 运行）。命中率 10–34%，配对率 7–33%；p_mean 从 step 45 的 0.50 降到后期的 0–0.15，策略几乎不再选"返回搜索"；另一分支的成功率 `other_success` 全程为 0（只有 step 114 一次为 0.2）；预测器输出均值 0.00–0.02。因此配对项几乎没有提供信息：δ ≈ m = −yc，D 项只在配对时以 1/u 放大，而配对样本中 r 分支从未成功。prompt 校验 `prompt_mismatch` 全程为 0，replay 环境与自然轨迹一致。历史库结束时对照 792 条、dep 785 条配对记录。

**与设计文档的差异**（逐条对照代码）：

1. 文档要求 c 为对内较常见者、0 < p ≤ 1/2；实现按规则固定 c、r（购买与选目标项为 c），不筛 p。前期 p_mean 0.5–0.83 时"稀有分支"实际是购买，此时 u = p、η = 0，自然抽到 c 不再补跑 r。校正公式的无偏性不依赖 p ≤ 1/2，但"抽查稀有分支"的预算含义与文档不同。
2. 文档按自然根轨迹数平均损失；实现按 token 平均（等预算设置）。文档第 5 节已指出这使"局部权重不变 ⇒ 整批梯度不变"的保证失效。
3. 文档写未命中轨迹用"回报减基线"的普通策略梯度；实现用 GRPO 组标准化优势，与其他方法一致。
4. 文档未提 KL；实现加了 KL loss 0.01。
5. 历史库记录缺"策略版本"和"根轨迹编号"字段，只有记录时的训练步。
6. switch 型应保留"当前商品是否确定缺少目标规格"，`detect.py` 没有单独记录；dep 运行由依赖特征间接覆盖，对照运行没有这项信息。
7. 事实只有（实体、属性、取值），没有显式作用范围与版本号，覆盖用写集的删除项表示；两跳路径只取写入者的第一条有写入者的读边，不枚举全部。
8. p 在固定同一段 think 的条件下比较两个 `<action>` 命令（含结束符）的对数概率，真实解码中 think 与命令联合生成，这是同一 think 下的近似。

**未解决**。配对分支"返回搜索"全程 0 成功，原因没有定位：可能是 15 步预算内返回搜索后重新搜索、进入商品、购买难以完成，也可能是策略的续跑能力不足。设计文档第 6 节的"固定决策位置、u = 1、Δ = D"自检和"无记忆 / 完整文本 / 仅目标字段 / 完整依赖图"的留出对比都没有做。两次运行都只有训练种子 0；dep 运行的三种子评测在 0.54–0.66 之间，方差大于其他方法。

## 7. 离线分析实验（不涉及训练）

| 实验 | 时间 | 做什么 | 产物 | 结果 |
|---|---|---|---|---|
| 反事实分支 stage2 | 11-12 | 从轨迹分叉点续跑，记录分支结局 | `analysis/subgoal_memory/stage2_branches.jsonl` | 作为子目标 V1 的 L3 表 |
| stage2 扩覆盖 | 11-12 前后 | 同上，扩大覆盖 | `analysis/subgoal_memory_exp/stage2_branches_merged.jsonl` | 作为子目标 V2 的 L3 表 |
| p_jt 过滤审计、配对翻转分析 | 11 月中 | 审计被过滤的 L3 命中；逐任务对比 ID/OOD 翻转 | `analysis/{ood_attrib,ood_fails}.json` | 用于确定 V2 改动清单 |
| 历史检索 stage0 / 0.5 | 11-19 | 调试实例、探针 | `offline_retrieval/debug_*`、`probe_trajectories.jsonl` | 验证流程可跑通 |
| stage1 历史库 | 11-19 | 30 个任务的 32 条 rollout 建历史库 | `history_trajectories.jsonl`、`history_transitions.db`、`history_coverage.json` | |
| stage2 评估轨迹 | 11-19 | 30 局 × 32 条 | `eval_trajectories.jsonl`（960 条） | 同一份轨迹后来用于 CTDCA 离线验证 |
| stage3 / 3b 分叉对 | 11-20、11-24 | 同局同状态下的分叉动作对 | `pairs.jsonl`（203 对，120 组，其中 73 组全败）、`pairs_mixed.jsonl`（取 30 对） | |
| stage4 / 4b 打分 | 11-20、11-24 | 用历史库估计动作价值，判断分叉对中哪个动作更好 | `scores.jsonl`（81 对）、`scores_credit*.jsonl`、`final_report.json` | 见下 |
| stage5 / 5b ΔTQ | 11-20、11-24 | 动作价值的差分统计 | `deltq.jsonl`（3104 行）、`deltq_mixed.jsonl`（1696 行） | |
| stage6 汇总 | — | 报告 | `final_report.{json,csv}` | |

stage4 结论：81 对可判定样本上，各种历史检索打分的排序准确率在 0.45–0.52，与平局基线（0.50）相当；结构化检索减去普通 TF-IDF 的 bootstrap 95% 置信区间为 [−0.12, 0.02]，跨过 0。stage4b 中 GraphGPO 图优势与 GiGPO 配对打分各只有 10 对能分出高低，准确率都是 0.50。这些离线信号后来没有作为训练信号采用。

## 8. 运行方式与踩过的坑

### 8.1 启动命令（当前可用的写法）

```bash
cd ~/verl-agent && \
AMP_AOA_ENABLE=0 LD_LIBRARY_PATH=$HOME/.local/lib/cuda-real \
PATH=/data/conda_envs/verl-agent/bin:$PATH \
HF_HOME=$HOME/.cache/huggingface CUDA_VISIBLE_DEVICES=0,1 \
CHECKPOINTS_DIR=/data/oss_bucket_0/zhq_graphgpo_runs/checkpoints \
WANDB_API_KEY= WANDB_DIR= \
nohup bash recipe/GraphGPO/run_qwen2.5_1.5b_alfworld_train_ctdca.sh \
  ray_init.num_cpus=64 +env.lazy_val_envs=True > ~/logs/<名字>.log 2>&1 &
```

把脚本名换成 `run_qwen2.5_1.5b_alfworld_train_ctdca2.sh` 就是 CTDCA 二期。`ray_init.num_cpus=64` 和 `+env.lazy_val_envs=True` 在冒烟测试时也必须带。

冒烟测试在一期脚本上追加这些覆盖项（以 ctdca2 脚本为例，记忆文件要指到 /tmp，免得污染正式目录）：

```
data.train_batch_size=4 env.rollout.n=4 env.max_steps=20 \
actor_rollout_ref.actor.ppo_mini_batch_size=16 \
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
trainer.total_epochs=1 trainer.test_freq=-1 trainer.val_before_train=False \
trainer.save_freq=-1 "trainer.logger=['console']" \
algorithm.ctdca.dump_dir=/tmp/ctdca2_dump \
algorithm.ctdca.memory.save_path=/tmp/ctdca2_mem/ctdca_memory.pkl \
algorithm.ctdca.memory.save_every=1
```

训练指标写在 `/tmp/ray/session_latest/logs/worker-*-<TaskRunner pid>.out`。nohup 日志里也有指标行（`step:N - ...`），但有输出缓冲，会滞后几十步，进程退出后才完整；每 5 步的验证指标拼在对应训练步那一行的末尾。GPU 吞吐行不打印（`VLLM_LOGGING_LEVEL=WARN`）。

评测的启动方式（12-06 核对可用；环境变量与训练相同）：

```bash
cd ~/verl-agent && \
AMP_AOA_ENABLE=0 LD_LIBRARY_PATH=$HOME/.local/lib/cuda-real \
PATH=/data/conda_envs/verl-agent/bin:$PATH \
HF_HOME=$HOME/.cache/huggingface \
bash recipe/GraphGPO/eval_alfworld_qwen2.5_1.5b_graphhca.sh vllm <划分> <合并后的模型目录> \
  env.seed=<评测种子> \
  trainer.experiment_name=<实验名> \
  trainer.val_dump_dir=$HOME/val_outputs/<实验名> > ~/logs/<名字>.log 2>&1
```

`<划分>` 取 `eval_in_distribution` 或 `eval_out_of_distribution`。第一个位置参数 `vllm` 是引擎名，Hydra 覆盖项要放在模型路径之后（旧脚本把第一个参数当成引擎名，见 8.2）。`trainer.val_dump_dir` 指定的目录里会写出 `val_step0_batch0.pth`，用 `DataProto.load_from_disk` 读取，`non_tensor_batch` 里有每局的奖励和初始观测，可以按局重算成功率和分任务结果。上面这条命令没有传 `ray_init.num_cpus=64` 和 `+env.lazy_val_envs=True`，12-06 至 12-07 补测的 12 次评测都是这样跑通的。多个评测要串行跑时，用 `~/logs/seed1_evals.sh` 的写法：一条 bash 脚本里顺序调用，每次结束后用 `pgrep -x raylet` 等 Ray 退出。

### 8.2 问题清单

| 问题 | 现象 | 处理 |
|---|---|---|
| GPU 虚拟化层 | 12-03 重启后容器多了 AMP 层，进程加载 `/usr/local/harp/lib` 的拦截库。12-04 首次启动 CTDCA 时漏了 `LD_LIBRARY_PATH`，生成阶段约 1700 秒/步（历史 230–260 秒），验证 35–52 分钟 | 加 `AMP_AOA_ENABLE=0` + `LD_LIBRARY_PATH=$HOME/.local/lib/cuda-real` 直连，重启后恢复到 270–305 秒 |
| vLLM 注意力后端 | XFORMERS 在 H20 上报 "Paged KV cache block size must be divisible by 256" | 不设 `VLLM_ATTENTION_BACKEND`，用默认后端 |
| Ray 资源等待 | 启动后永久卡在 placement group | 容器只有 20 逻辑核，而验证要起上百个环境 worker；传 `ray_init.num_cpus=64` 和 `+env.lazy_val_envs=True`，`+` 不能漏 |
| 新估计器的白名单 | 新增 `adv_estimator` 后启动即报错 | 加进 `use_critic=False` 的白名单（`graphgpo_ray_trainer.py` 约 495–510 行） |
| parquet 元数据 | `datasets 3.0.2` 不认旧的 `"_type": "List"` 元数据，读表报 `must be called with a dataclass type or instance` | 用 pyarrow `replace_schema_metadata(None)` 重写 `~/data/verl-agent/text/{train,test}.parquet`，原文件备份在 `backup_old_hf_meta/`。其他环境的 parquet 可能有同样问题 |
| 旧脚本的引擎参数 | `ENGINE=${1:-vllm}` 会把第一个 Hydra 覆盖项当成引擎名 | 只在 CTDCA 脚本里改了，其他脚本仍有这个问题 |
| 内存 | 验证后 128 个环境进程常驻，PSS 约 51 GB，整机可用内存只剩 13–15 GB | 暂未处理，目前无换页和报错 |
| 合并模型 | 评测脚本默认读 `/dev/shm/*_merged_step_150`（内存盘，重启即丢）；OSS 上 `merged_step_150/` 目前只有两个配置文件，没有权重 | 评测前需从 `global_step_150` 重新合并（11-13 做过一次，`merge_baseline_step150.log`） |
| 已知未修 | `alfworld_envs.py:176` 的 put 正则有 bug | 未改 |
| Hydra 嵌套配置被静默忽略 | 12-06 CTDCA 二期冒烟：4 步正常跑完，但指标里没有 `ctdca/mem_*`，记忆文件也没写出。`CTDCAConfig.from_cfg` 用 `isinstance(mem, dict)` 判断，trainer 传入的是 DictConfig，`dict()` 只做浅转换，嵌套的 `memory` 节点仍是 DictConfig，于是 `memory.enable=True` 被跳过，实际跑的是一期逻辑。单测传的是普通 dict，所以没暴露 | 改成直接取值判断，并补 DictConfig 输入的单测。教训：新开关要以"指标出现了"为准，不能只看训练不报错 |
| 配置键不存在 | yaml 的 `memory` 块缺 `save_every`，Hydra 报 `Could not override ... not in struct`，启动即退出 | 在 yaml 里补上这个键 |
| 冒烟启动漏参数 | 漏 `ray_init.num_cpus=64 +env.lazy_val_envs=True`：卡在环境 worker 排队，GPU 无占用、无报错（这次挂了 15 分钟才发现）。漏 micro batch=4：归一化后的 mini batch 8 不能被 32 整除，WorkerDict 创建时断言失败 | 冒烟覆盖项见 8.1；启动后要等到第一行 `step:1` 指标才算起来 |
| 串行跑两个评测 | 用 `while pgrep -f "..."; do sleep 5; done` 等上一个评测退出，`pgrep -f` 匹配到了这条命令自己的命令行，永远等下去（这次空转 50 分钟） | ID 和 OOD 分开启动，不写在同一条命令里；后来改成用 `~/logs/seed1_evals.sh` 顺序跑，等待时用 `pgrep -x raylet` |
| `nvidia-smi` 不可信 | 直连环境下两张卡都显示 0 MiB，但训练在正常跑 | 判断是否在计算看进程 CPU 占用（`ps --sort=-pcpu`），或看日志进度条 |
| 评测种子 1 没有换题 | 12-06 想换一批评测题目，先用 `env.seed=1`，跑完发现 128 局的题面与种子 0 完全相同：种子只决定每个进程打乱题目列表用的随机数，加 1 等于把题目在进程间轮换一位 | 要换题需要相差较大的种子，后来用 500；三个种子下的题目集合见 5.1 |
| 评测的 128 局有重复题目 | 128 个进程各自从完整列表里抽一局，互相不去重；种子 0 的 ID 只有 90–91 种题面，OOD 只有 56–57 种，没有覆盖全部题目 | 未改；改动方案见第 10 节 |
| 日志里的分任务成功率 | 评测日志按步加权统计分任务成功率，与按局重算的结果对不上（例：种子 0 的 OOD 上 look_at 一项，日志给二期 0.818、一期 1.000，按局重算都是 6/6） | 分任务数字以 `val_dump_dir` 的输出按局重算为准 |
| 往 /tmp 写脚本 | 用 Write 工具写 `/tmp/seed1_evals.sh` 时等待审批超时 | 脚本改放到 `~/logs/` 下 |
| replay server 常驻导致 Ray OOM | 12-29 ctdca_pair 对照 step 101：阶段 2 的 16 个 WebshopReplayServer（各约 0.5 GB，JVM + 商品表）常驻，验证时重建 128 个训练环境进程，节点超过 Ray 内存阈值被杀 | 每步结束时 `release()` 杀掉全部 replay server，下一步按需重建（`ctdca_pair/replay_actor.py`）；`RAY_memory_usage_threshold=0.97` |
| WebshopWorker 重建时 SIGSEGV | 12-29 ctdca_pair_dep 第一次运行在 step 45 验证后重建环境池时，一个 WebshopWorker 在 `__init__` 中 SIGSEGV（`PC: PyTraceBack_Here`），训练进程 exit 1、无 checkpoint。dmesg 无 OOM、Ray 无内存告警，此前所有运行没有出现过。当时没有自动续训，约 6.5 小时后才发现 | 驱动脚本 `~/logs/ctdca_pair_eval_then_dep_train.sh` 加自动续训循环（最多 6 次，`save_freq=25`，步数无进展则停），重跑 150 步未再出现。根因没有定位 |

## 9. 产物位置

| 内容 | 路径 |
|---|---|
| 训练存档（第 50/100/150 步） | `/data/oss_bucket_0/zhq_graphgpo_runs/checkpoints/<实验名>/global_step_*` |
| 合并后的模型 | `/data/oss_bucket_0/zhq_graphgpo_runs/merged_step_150{,_graphhca,_graphhca_webshop,_ctdca,_ctdca2,_ctdca_pair_webshop,_ctdca_pair_dep_webshop}` |
| 新版 CTDCA 的配对历史库（`pairs.jsonl` + `predictor.pkl`，每步覆盖快照） | `/data/oss_bucket_0/zhq_graphgpo_runs/checkpoints/ctdca_pair{,_dep}_qwen2.5_1.5b_webshop_lucene/pair_memory/`；dep 目录下的 `pair_memory_attempt1_crash45` 是 step 45 崩溃那次运行的记录 |
| 新版 CTDCA 的串联驱动脚本（评测对照 → 续训循环 → 合并 → 三种子评测） | `~/logs/ctdca_pair_eval_then_dep_train.sh`，日志 `~/logs/ctdca_pair_eval_then_dep_train_driver.log` |
| CTDCA 二期的记忆文件（状态成功率表 + 反事实表） | `/data/oss_bucket_0/zhq_graphgpo_runs/checkpoints/ctdca2_qwen2.5_1.5b_alfworld/ctdca_memory.pkl`（每 5 步覆盖写；同名实验目录下有这个文件时会被自动加载，重跑前要先删或改名） |
| 基座模型 | `/data/oss_bucket_0/Qwen2.5-1.5B_INS`、`/data/oss_bucket_0/Qwen3-8B` |
| 训练/评测日志 | `~/logs/*.log`。新版 CTDCA 两次运行的全套日志已复制到 `/data/oss_bucket_0/zhq_graphgpo_runs/train_logs/<实验名>/`：dep 目录含训练日志、崩溃那次、三种子评测、驱动脚本与日志、训练期 TaskRunner 的 Ray worker 输出（原文件名）、Hydra 配置；对照目录含 12 个日志（三段训练、各次失败的重启、三种子评测、合并）、三段训练各自的 Ray worker 输出（改名为 `ray_taskrunner_{step0-51,resume7,resume8}.out`）与 Hydra 配置（`hydra_config_<段名>/`）。其他实验的日志只在本地 |
| 多种子评测的驱动脚本 | `~/logs/seed1_evals.sh`（第一个参数是评测种子） |
| 评测的逐局输出 | `~/val_outputs/<实验名>/val_step0_batch0.pth`；种子 1、500 的实验名形如 `ctdca2_qwen2.5_1.5b_eval_id_seed1`，种子 0 的实验名没有 `_seed` 后缀（GraphGPO 的目录名多一层 `eval_eval_`）。2026-12-30 把全部 64 个目录（70 个文件，10.9 GB）打包备份到 `/data/oss_bucket_0/zhq_graphgpo_runs/backup/val_outputs_20261230.tar.gz`（132 MB，md5 `4bd724f1be98b8c3e773e467d34c1d99`，解压得到 `val_outputs/`）；`/data/oss_bucket_0/zhq_graphgpo_runs/eval_trajectories_json/` 下另有 18 个目录（GraphGPO、CTDCA 一/二期）的 episode 级 csv/json 摘要 |
| TensorBoard | `~/tensorboard_log/verl_agent_alfworld/<实验名>` |
| Hydra 运行日志 | `~/verl-agent/outputs/<日期>/` |
| 训练数据 | `~/data/verl-agent/text/{train,test}.parquet`（16 / 128 局） |
| ALFWorld 原始数据 | `~/.cache/alfworld/json_2.1.1` |
| 离线分析产物 | `/data/oss_bucket_0/zhq_graphgpo_runs/offline_retrieval/`、`analysis/`、`graphs/` |
| WebShop 评测轨迹 | `/data/oss_bucket_0/zhq_graphgpo_runs/webshop_eval_trajs/` |

## 10. 待办

- 训练都是单种子。GraphGPO、CTDCA、CTDCA 二期的评测已补到三个评测种子（5.1 的"三种子复测"），但评测种子只换题目、不换模型；"前期收敛更快"、二期第 25–50 步的领先、二期 ID 高而 OOD 低于一期，这三条都还需要换训练种子重跑才能确认。
- 子目标 V1、V2 和 GraphHCA 只有种子 0 的评测，要和另外三个方法比较，需要补种子 1 和 500 的评测。
- CTDCA 二期（Memory Bootstrap 与反事实校准）已于 12-06 实现并跑完，遗留三点：没有做"只开 memory、不开反事实校准"的消融（这是解释二期 OOD 落后于一期的前提，见 5.4）；反事实校准在 ALFWorld 上只有降级一侧生效（2–7% 的读取），升级为 0；设计笔记第 6 节里的"相似历史经验检索"用精确状态签名代替了（见 5.4 的离线验证依据）。
- 评测的抽题方式没有覆盖全部题目，128 局里有重复（见 8.2）。可以改成让每个进程固定玩一道不重复的题。
- 目标规格目前读环境的标注文件（见第 3 节、5.3）。如果要改成从任务文本解析，需要先补上可移动容器的提取，并在全部六类任务上做一致性比对。
- 三个方法的策略熵在训练后期都上升，原因没有定位（见 5.4）。
- WebShop 上 12-08 之后的七个方法里只有 GraphGPO 补了训练种子 1（6.1）；GraphHCA 没有补评测种子 1、500。
- 新版 CTDCA（6.2）：配对分支"返回搜索"在 150 步里几乎从未成功，预测器输出接近 0，配对信用实际退化为"命中且失败 → 负"。继续在线训练之前要先回答"15 步预算内从商品页返回搜索能否成功"——用冻结策略对固定决策位置做独立续跑估计；设计文档第 6 节的 u = 1 自检和"无记忆 / 完整文本 / 仅目标字段 / 完整依赖图"的留出对比也还没做。实现与文档的 8 处差异见 6.2，其中 c/r 不按概率筛选一条需要在下一轮实验前决定是改代码还是改文档。
