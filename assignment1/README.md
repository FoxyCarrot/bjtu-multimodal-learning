# 作业一 · 基于 CLIP 的噪声标签检测与纠正

[实验报告](report.pdf) · [50 条纠错结果](noisy_labels.csv) · [441 张图片的评分明细](scores.csv)

在 97 个类别中对每张图片做零样本分类。把最高图文相似度减去原标签相似度，按分差降序选取题目指定的 50 张图。第 50 名分差为 0.1061，第 51 名为 0.0377。

对于前两类得分相差不足 0.02 的 5 张候选图，再比较候选集之外的 3 张视觉近邻。只有三者均支持第二名才改判。最终 49 张采用 CLIP 首选类别，1 张由和服改为障子门。没有独立真值，不能由入选数量推断准确率。

## 复现

使用独立的 Python 3.11 环境。将课程数据放在本目录下的 `Experiment1/`，包含 `experiment_1_infos.json` 和 `Experiment1_Image.zip`。图片无需解压。

从仓库根目录执行以下命令。Windows PowerShell 中用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
cd assignment1
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==68.0.0 wheel==0.43.0
python -m pip install --no-build-isolation -r requirements.txt
python detect.py --compare
```

首次运行会下载 [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/16 权重，约 335 MiB。程序依次尝试 CUDA、Apple MPS 和 CPU。不同设备的浮点结果可能略有差异。

默认在 `runs/` 写入两份 CSV，保留仓库中的提交结果。指定 `--data-dir` 可以直接使用其他目录下的课程数据，指定 `--output-dir` 可以另存复现结果。

```bash
python detect.py --data-dir /path/to/Experiment1 --output-dir runs/check --compare
```

- [detect.py](detect.py) 单独运行时只做检测。加入 `--compare` 后，检测和对照实验共享一次模型加载和 441 张图片的编码，单句式向量直接取自四句式中的第一种。
- [compare.py](compare.py) 可独立运行，比较三种文本输入、五个复核阈值和两种投票规则，只在终端显示结果。
- `noisy_labels.csv` 按分差降序排列。`filename` 保留扩展名，`true_label` 保留完整英文类别及同义词。`scores.csv` 中的 `selected=1` 表示该图入选纠错清单。

本机用合并命令重新运行后，两份 CSV 与仓库中的文件逐字节一致。仅核对现有结果时，可在仓库根目录运行 `python -m unittest discover -s tests -p test_submission.py`，无需模型和图片。
