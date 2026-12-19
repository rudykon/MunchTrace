# MunchTrace

MunchTrace 从腕部加速度、角速度和光学信号中检测进食时段。程序将信号整理为十秒窗口，汇总多个检测器给出的候选区间，再用 TabICL 和监督校正模型为每个区间打分，输出进食的开始与结束时间。

本仓库提供 V243 的 Python 源码、运行配置和测试。**事件评分和单元测试可独立运行。** 完整推理需要自行准备上下文特征、模型权重和 TabICL 源码。训练记录、标注、预测结果和模型均由使用者在本地管理。

## 安装与测试

使用 Python 3.11，在仓库根目录执行以下命令。基础安装只需 NumPy 和 SciPy。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests -v
v243-evaluate --help
```

测试在内存或临时目录构造输入，覆盖区间匹配、候选表对齐、运动信号缺口和概率校准。

## 事件评分

```bash
v243-evaluate --truth /path/to/labels.jsonl \
  --predictions /path/to/results.csv --output runs/metrics.json
```

两个输入都支持以下格式。时间单位为 Unix 毫秒，结束时间必须晚于开始时间。

| 格式 | 字段 | 约束 |
| --- | --- | --- |
| JSONL | `externalid`、`start_ms`、`end_ms` | 每行一个对象，记录标识为字符串 |
| CSV | `externalid,beforeTime,afterTime` | 表头顺序固定，标识大写且不含空白，时间戳为 13 位 |

评分器只在相同记录内匹配事件。两个区间的交并比（IoU）必须严格大于 0.25。每个区间最多匹配一次，程序先求最大匹配数，再汇总精确率、召回率和 F1。实现见 [evaluate.py](src/v243/evaluate.py)。

## 从特征推理

安装完整依赖。使用 GPU 时，请为当前平台选择兼容的 PyTorch 2.3.1 构建。

```bash
python -m pip install -r requirements.txt
```

建议将资源放在仓库外的独立目录，用 `--root` 指向它。未指定时使用当前工作目录。按下表准备资源，程序不会自动下载权重。

| 资源目录下的路径 | 用途 |
| --- | --- |
| `configs/tabicl_context.json` | 复制仓库中的[运行配置](configs/tabicl_context.json) |
| `vendor/tabicl/author/src/` | [TabICL 2.2.0 源码](https://github.com/soda-inria/tabicl/tree/0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3) 的 `src` 目录，内含 `tabicl/` |
| `models/tabicl/` | 配置指定的分类器检查点，加载前核验 SHA-256 |
| `models/meal_head/` | 配套的 `supervised_bce.pt` 和 `calibration_fusion.json` |
| `data/features/development/` | 带标签和上下文掩码的 `v224.npz` 和 `v232.npz` |
| `data/features/official/` | 待预测的三张候选表，也可用 `--features` 指定其他目录 |

候选表的 `x` 为有限的 float32 矩阵，`sid` 为字符串数组，`a` 为每行一对起止时间的整数矩阵。记录标识与起止时间共同组成唯一键。

| 候选表 | 特征列数 | 其他字段 |
| --- | ---: | --- |
| `v224.npz` | 44 | `old` 布尔标记 |
| `v232.npz` | 78 | `orig` 为真的行与第一张表逐键对应 |
| `v243.npz` | 41 | 全部行与第二张表逐键对应 |

```bash
v243-reproduce --root /path/to/resources --start features \
  --device cpu --output runs/inference
```

请选择新建或空的输出目录。输出位于其 `predictions/` 子目录，包括 `results.csv`、`predictions.jsonl` 和 `layer_scores.npz`。加上 `--truth /path/to/labels.jsonl` 可同时评分。输入校验与各阶段字段定义见 [inference.py](src/v243/inference.py)。

## 信号预处理与训练

### 预处理

将每条记录的 `collect_data*.txt` 放入独立子目录，使用 [signals.py](src/v243/raw_io/signals.py) 中定义的 53 列制表符分隔格式。下列命令可独立生成传感器窗口和时间戳包。

```bash
python -m v243.raw_windows --input /path/to/streams --output runs/windows
```

### 重建候选表

推理入口的 `--start raw` 从原始信号开始，`--start streams` 从预处理窗口开始。两者还需要 `models/wrist/` 和 `models/sliding_interval/` 下的权重，以及同一批记录的上游提议、密集分数、事件分数和滑窗输入。通过 `--upstream` 指定这些文件所在目录，具体结构见 [prepare_candidates.py](src/v243/prepare_candidates.py)。

### 训练校正模型

[train.py](src/v243/train.py) 从 `data/features/development/meal_training_regions.npz`、`data/labels/development_events.jsonl` 和 `data/labels/development_protocol.json` 读取区间、事件与四折分组。使用 `--mode both` 同时拟合校准参数时，还需开发集的 `v232.npz`、`v243.npz` 和折外先验概率表。

```bash
python -m v243.train --root /path/to/resources --mode both \
    --device cpu --output-dir runs/training
```

使用自训模型时，通过 `python -m v243.inference` 的 `--head` 和 `--head-sha256` 传入可信权重及其摘要，并将校准文件放在权重旁。

## 本地文件与许可

仅使用可信来源的模型和已获授权的输入。输出文件可能含记录标识和时间戳，请将它们保存在本地。`.gitignore` 默认忽略源码、测试、配置和项目说明以外的文件。

本项目采用 [Apache License 2.0](LICENSE)。第三方代码和模型适用各自的许可条款。
