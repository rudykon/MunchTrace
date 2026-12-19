# 模型权重

[返回首页](../README.md) · [输入格式](../docs/formats.md) · [SHA-256 清单](SHA256SUMS)

推理使用九份模型权重和一份校准配置。从候选表开始时只读取前两类模型。若从窗口或原始信号开始，程序还会加载三个腕部模型与四个滑窗回归器。

| 模块 | 文件 | 用途 |
| --- | --- | --- |
| TabICL | [分类器检查点](tabicl/tabicl-classifier-v2-20260212.ckpt) | 共享一份模型，为 44 维锚点表和 78 维候选表分别打分 |
| 监督校正 | [supervised_bce.pt](meal_head/supervised_bce.pt) · [校准参数](meal_head/calibration_fusion.json) | 结合 41 维腕部证据和候选概率计算最终概率 |
| 双腕动作 | [bilateral.pt](wrist/bilateral.pt) | 提取手势相关的腕部动作分数 |
| 活动识别 | [activity_model.pt](wrist/activity_model.pt) | 区分进食、步行等日常活动 |
| 进食分类 | [meal_classifier.cbm](wrist/meal_classifier.cbm) | 根据运动特征估计进食概率 |
| 滑窗回归 | [折 0](sliding_interval/fold_0.cbm) · [折 1](sliding_interval/fold_1.cbm) · [折 2](sliding_interval/fold_2.cbm) · [折 3](sliding_interval/fold_3.cbm) | 对 536 维滑窗特征评分并取四个模型的均值 |

## 获取与校验

TabICL 检查点由 Git LFS 管理，其余模型随普通 Git 文件下载。在仓库根目录执行以下命令可检查所有模型和校准文件。

```bash
git lfs pull
(cd models && sha256sum -c SHA256SUMS)
```

若只得到一个很小的指针文件，请先安装 Git LFS，再运行 `git lfs pull`。推理时会校验 TabICL 和监督校正权重的摘要，程序不会自动联网下载模型。

## 来源与许可

TabICL 分类器来自 [jingang/TabICL](https://huggingface.co/jingang/TabICL/blob/main/tabicl-classifier-v2-20260212.ckpt)，保留原始检查点及其 [BSD 3-Clause 许可](tabicl/LICENSE)。运行时使用 `tabicl==2.2.0`。仓库中的其余模型以推理所需的参数形式提供，训练日志与上下文记录均不随权重分发。
