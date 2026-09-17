# MunchTrace

MunchTrace 是一个基于 Python 命令行的轻量基线项目，用于从智能手表 IMU/PPG 时间序列中检测完整进食事件，覆盖惯用手与非惯用手佩戴场景。

> 范围：只做算法与命令行，不做网页服务/UI。

## 当前实现（轻量基线）

- 数据审计（必需字段、分组时间戳单调性）
- 时间对齐与长缺口掩码保留（不跨长缺口插值）
- 多尺度滚动特征 + 帧级分类
- 双阈值候选事件生成
- 候选合并去重与事件边界输出
- 为后续能力预留接口：
  - PPG 质量融合：`src/munchtrace/ppg.py`
  - TCN 事件模型：`src/munchtrace/tcn.py`

## 指标与评估约定

- 主指标：事件级 F1，严格 IoU > 0.25
- 次指标：匹配事件的起止 MAE（秒）
- 匹配策略可配置（`matching_strategy`），当前实现 `greedy`
- 未经确认不宣称外部“官方口径”
- 训练中按受试者分组进行折外预测（`GroupKFold`）并用于阈值调参
- 禁止随机窗口划分；推理阶段不读取标签

## 项目结构

- `pyproject.toml`
- `configs/baseline.yaml`
- `src/munchtrace/`
- `tests/`（合成数据端到端测试）
- `.github/workflows/ci.yml`

## 输入数据格式（通用接口）

时间线 CSV：

- 必需：`timestamp`, `subject_id`
- 推荐：`file_id`
- 传感器列（任意子集）：`acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,ppg`
- 可选：`missing_mask`, `ppg_quality`
- `train` 与真值评估需要 `label`

项目不臆造采样率，不假设 PPG 列具体语义。

## 安装

```bash
pip install -e .[dev]
```

## 命令

```bash
munchtrace train --input /绝对路径/train.csv --config /绝对路径/configs/baseline.yaml --model-out /绝对路径/model.pkl
munchtrace predict --input /绝对路径/infer.csv --config /绝对路径/configs/baseline.yaml --model /绝对路径/model.pkl --output /绝对路径/pred_events.csv
munchtrace evaluate --pred-events /绝对路径/pred_events.csv --label-data /绝对路径/labels.csv --config /绝对路径/configs/baseline.yaml --output /绝对路径/metrics.json
```

`train` 会记录随机种子与最终阈值。

## 隐私与产物约束

- 真实数据、身份信息、模型权重不应入库
- 仓库仅提供通用算法与合成测试，不虚构真实训练结果
