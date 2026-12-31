# ctdca_epbase 评测轨迹下载说明

`ctdca_epbase_qwen2.5_1.5b_alfworld` 第 150 步模型的评测原始轨迹文件（`val_step0_batch0.pth`）共 6 个、约 1.07GB，超过 GitHub 单文件 100MB 限制且超出免费 LFS 配额，因此作为 Release 附件发布。

**下载地址**：https://github.com/zhe123tc/Agent-RL-Practice/releases/tag/ctdca-epbase-eval-trajs

| 附件 | 原始路径 | 大小 |
|---|---|---|
| `ctdca_epbase_eval_id_seed0.pth` | `val_outputs/ctdca_epbase_eval_id_seed0/val_step0_batch0.pth` | 159MB |
| `ctdca_epbase_eval_ood_seed0.pth` | `val_outputs/ctdca_epbase_eval_ood_seed0/val_step0_batch0.pth` | 209MB |
| `ctdca_epbase_eval_id_seed1.pth` | `val_outputs/ctdca_epbase_eval_id_seed1/val_step0_batch0.pth` | 156MB |
| `ctdca_epbase_eval_ood_seed1.pth` | `val_outputs/ctdca_epbase_eval_ood_seed1/val_step0_batch0.pth` | 207MB |
| `ctdca_epbase_eval_id_seed500.pth` | `val_outputs/ctdca_epbase_eval_id_seed500/val_step0_batch0.pth` | 161MB |
| `ctdca_epbase_eval_ood_seed500.pth` | `val_outputs/ctdca_epbase_eval_ood_seed500/val_step0_batch0.pth` | 174MB |

数据集：ID（分布内）/ OOD（分布外）；评测种子：0 / 1 / 500。
