# 数据格式

[返回首页](../README.md) · [特征表](#候选特征) · [事件文件](#事件文件) · [腕带信号](#腕带信号) · [训练](#训练与校准)

所有时间均为 Unix 毫秒。请使用不含个人信息的记录标识，并确保各表中的大小写、时间单位和时钟一致。仓库只提供格式定义。[合成示例](../src/munchtrace/demo.py)演示了如何用 NumPy 在临时目录创建五张推理输入表。

## 候选特征

`--context` 和 `--features` 分别指向带标签的参考目录和待推理目录。使用 `numpy.savez` 或 `numpy.savez_compressed` 保存命名数组，不要使用需要 pickle 的 object 数组。

| 目录 | 文件 | 特征矩阵 `x` | 同文件中的其他必需数组 |
| --- | --- | --- | --- |
| `--context` | `anchors.npz` | N × 44 | `y`、`context` |
| `--context` | `candidates.npz` | N × 78 | `y`、`context` |
| `--features` | `anchors.npz` | N × 44 | `sid`、`a`、`old` |
| `--features` | `candidates.npz` | N × 78 | `sid`、`a`、`orig` |
| `--features` | `evidence.npz` | N × 41 | `sid`、`a` |

每张表的 N 表示该表的行数。`x` 必须是元素有限的 `float32` 矩阵，列顺序见 [feature_columns.csv](feature_columns.csv)。列索引从 0 开始。

| 数组 | 类型与形状 | 含义 |
| --- | --- | --- |
| `y` | 整数，N | 二分类标签，取 0 或 1 |
| `context` | 布尔，N | 选入上下文的行。两张参考表各自选中的行都要覆盖两类标签 |
| `sid` | NumPy Unicode，N | 记录标识，建议仅使用大写字母和数字 |
| `a` | int64，N × 2 | 两列依次为开始、结束时间，结束必须晚于开始 |
| `old` | 布尔，N | 锚点是否来自基准检测器 |
| `orig` | 布尔，N | 扩展候选是否来自锚点表 |

**对齐规则**　每张待推理表内，记录标识与起止时间的组合必须唯一。`candidates.npz` 中 `orig=True` 的行与锚点表一一对应。全部候选与证据表一一对应。推理会按组合键重排这两组行。

## 事件文件

预测和评分接受以下两种格式。JSONL 文件的每个非空行都应符合[单事件 JSON Schema](event.schema.json)。时间先后关系由评分器另行校验。

| 格式 | 字段顺序或键名 | 约束 |
| --- | --- | --- |
| JSONL | `externalid`、`start_ms`、`end_ms` | 标识为字符串，时间为非负整数或十进制数字字符串 |
| CSV | `externalid,beforeTime,afterTime` | 必须有该表头，标识非空、大写且不含空白和逗号，时间为 13 位数字且首位非零 |

`layer_scores.npz` 中的 `sid`、`a` 对应全部待评估区间。`reference` 是校正前的参考概率，`probability` 是最终概率，`gate` 是逐行阈值。仅 `keep=True` 的区间写入事件文件。

## 腕带信号

每条记录放在独立子目录中，目录名为记录标识。原始文件名匹配 `collect_data*.txt`，文件直接放在对应记录目录下。下载[空表头](sensor_header.tsv)即可查看完整顺序。

| 列号（从 1 开始） | 名称 | 内容 |
| --- | --- | --- |
| 1–3 | `ACC_TIME`、`PPG_TIME`、`GYRO_TIME` | 三路独立时间戳 |
| 4–47 | `PPG1` 至 `PPG44` | 光学通道，当前光学处理要求第 21 至 44 通道无非零读数 |
| 48–50 | `ACC_X`、`ACC_Y`、`ACC_Z` | 三轴加速度 |
| 51–53 | `GYRO_X`、`GYRO_Y`、`GYRO_Z` | 三轴角速度 |

使用制表符分隔 53 列，数值应有限。同一时间戳下的多行可能属于同一个采样包，请保留它们。下面的命令只执行预处理，生成十秒窗口、运动张量和传感器包。

```bash
python -m munchtrace.raw_windows --input /path/to/streams --output runs/windows
```

## 上游检测结果

从原始信号开始时，使用下面的命令。已有十秒窗口时，可改用 `--start streams` 并省略 `--raw`。这两种入口都依赖以下上游检测结果。只有腕带 TXT 时，可以先独立完成上一节的预处理。

```bash
munchtrace-detect --start raw --raw /path/to/streams \
  --upstream /path/to/upstream --context /path/to/context \
  --device cpu --output runs/from_signals
```

| 相对于 `--upstream` 的路径 | 必需字段 |
| --- | --- |
| `proposals/historical_detectors.jsonl` | 每行一个区间，含整数 `detector`、`externalid`、`start_ms`、`end_ms` |
| `proposals/optical_candidates.json` | 对象数组，每项含 `externalid`、`start_ms`、`end_ms`、`quality` |
| `proposals/daily_actions.json` | 对象数组，每项含 `sid`、时间对 `a` 和分数 `p` |
| `sliding_inputs/*.npz` | 单条记录的标量 `sid`、N × 2 的 `a` 和 N × 536 的 `x` |
| `dense/<sid>.npz` | 时间轴 `t` 和形状为模型数 × 时间点数 × 3 的 `values` |
| `event_scores/<sid>.npz` | 时间轴 `t` 和与其等长的 `mlp`、`cat` |

`streams` 入口还需要 `sensors/<sid>.npz`、`packets/<sid>/` 和 `optical/<sid>.npz`。传感器表含 `times`、`raw`、`coverage` 和 `motion`。光学表含 `times` 与 14 列的 `x`。时间轴应按升序排列。检测器分组和特征组合见 [prepare_candidates.py](../src/munchtrace/prepare_candidates.py)。

## 训练与校准

使用 `--root` 指向本地训练目录。训练按人员分成 4 折，编号为 0 至 3，同一个人不能跨折。

| 相对于训练目录的路径 | 必需字段 |
| --- | --- |
| `data/features/development/meal_training_regions.npz` | 41 列特征 `x`、区间 `a`、记录 `sid`、人员分组 `group`、折号 `fold` |
| `data/labels/development_events.jsonl` | 与事件格式一致，起止时间使用整数 |
| `data/labels/development_protocol.json` | `subject_to_group` 将记录映射到分组，`group_to_fold` 将分组映射到折号 |

`--mode full` 仅训练监督校正头。`--mode both` 还会计算折外预测和拟合校准参数，要求在 `data/features/development/` 中提供以下三张行序一致的表。

- `candidates.npz` 需要 `sid`、`a`、`group`、`fold`、`old` 和 `y`。这里的 `old` 表示该候选是否通过锚点阶段筛选。
- `evidence.npz` 需要 41 列特征 `x`。
- `candidate_prior_single.npz` 需要一维数组 `single_context`，每项均为范围在 0 到 1 的折外参考概率。

```bash
python -m munchtrace.train --root /path/to/training --mode both \
  --device cpu --output-dir runs/training
```

在推理时使用自训模型，可向 `python -m munchtrace.inference` 传递 `--head` 和 `--head-sha256`，并将配套的 `calibration_fusion.json` 放在权重旁。用 `--root .` 指定当前仓库，以读取 TabICL 权重和配置。
