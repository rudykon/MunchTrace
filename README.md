<p align="center">
  <img src="docs/banner.svg" alt="MunchTrace · 腕部进食事件检测" width="100%">
</p>

<p align="center">
  <a href="#快速开始"><strong>快速开始</strong></a> ·
  <a href="docs/formats.md">数据格式</a> ·
  <a href="models/README.md">模型权重</a> ·
  <a href="#事件评分">事件评分</a> ·
  <a href="LICENSE">Apache 2.0</a>
</p>

**MunchTrace** 从腕部加速度、角速度和光学信号中识别进食时段。它将连续信号划分为十秒窗口，结合动作、光学变化和多个检测器的候选区间，输出每次进食的开始与结束时间。

| 输入 | 处理 | 输出 |
| :--- | :--- | :--- |
| 腕带信号、十秒窗口或候选特征 | 腕部模型提取证据，TabICL 为候选区间打分，校正模型融合概率 | 进食事件列表、逐层概率和可选评分 |

## 快速开始

使用 **Python 3.11** 和 **Git LFS**。仓库包含 [9 份推理权重及校准参数](models/README.md)。以下示例在本地生成合成特征，无需下载任何受试者记录。

```bash
git lfs install
git clone https://github.com/rudykon/MunchTrace.git
cd MunchTrace
git lfs pull

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install .
python -m munchtrace.demo
```

示例在 CPU 上运行。打开 `runs/demo/predictions/results.csv` 查看输出格式。再次运行时，用 `--output` 指定新目录。

> [!NOTE]
> 示例只用于检查安装和推理流程。对真实信号做预测时，需要自行提供带标签的上下文特征。若从原始信号或十秒窗口开始，还需要与输入记录对应的上游检测结果。

## 使用自己的特征

按照[数据格式说明](docs/formats.md)准备两个目录。上下文目录提供已标注的示例，待预测目录提供需要检测的区间。两个目录可以放在仓库之外。

```bash
munchtrace-detect --start features --device cpu \
  --context /path/to/context --features /path/to/query \
  --output runs/detection
```

| `runs/detection/predictions/` | 内容 |
| --- | --- |
| `results.csv` | 记录标识、开始时间、结束时间，适合表格查看 |
| `predictions.jsonl` | 每行一个事件，适合程序读取 |
| `layer_scores.npz` | 各阶段概率、判定阈值与保留标记，适合分析候选区间 |

需要 GPU 时，安装与环境匹配的 PyTorch 2.3.1 并指定 `--device cuda`。省略 `--device` 会自动选择设备。所有命令默认在仓库根目录执行。

## 事件评分

只做评分时，在 Python 3.11 环境执行 `python -m pip install .` 即可。评分器独立运行，无需模型或 GPU。

```bash
munchtrace-evaluate --truth /path/to/labels.jsonl \
  --predictions runs/detection/predictions/results.csv \
  --output runs/detection/metrics.json
```

评分器在同一记录内做一对一最大匹配，仅当区间交并比 **IoU > 0.25** 时计为命中。重复预测最多命中一次。最终汇总精确率、召回率和 F1。

## 进一步使用

| 任务 | 入口 |
| --- | --- |
| 准备腕带 TXT | [53 列空表头](docs/sensor_header.tsv) · [信号预处理](docs/formats.md#腕带信号) |
| 构建特征矩阵 | [特征列字典](docs/feature_columns.csv) · [候选生成代码](src/munchtrace/prepare_candidates.py) |
| 从原始信号或窗口推理 | [上游输入和命令](docs/formats.md#上游检测结果) |
| 训练监督校正模型 | [训练格式和命令](docs/formats.md#训练与校准) |
| 检查运行环境 | `python -m unittest discover -s tests -v` |

代码采用 [Apache License 2.0](LICENSE)。TabICL 权重的来源及授权见[模型说明](models/README.md)。请将原始记录、标注、上下文示例和预测结果保存在本地。
