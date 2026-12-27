# 作业一 · 基于 CLIP 的噪声标签检测与纠正

[实验报告](report.pdf) · [50 条纠错结果](noisy_labels.csv) · [441 张图片的评分明细](scores.csv)

在 97 个类别中对每张图片做零样本分类。把最高图文相似度减去原标签相似度，按分差降序选取题目指定的 50 张图。第 50 名分差为 0.1061，第 51 名为 0.0377。

对于前两类得分相差不足 0.02 的 5 张候选图，再比较候选集之外的 3 张视觉近邻。只有三者均支持第二名才改判。最终 49 张采用 CLIP 首选类别，1 张由和服改为障子门。没有独立真值，不能由入选数量推断准确率。

### 筛选边界

从分差最大的图片开始，依次计算相邻名次之间的降幅。441 张图共 440 个相邻差值，其中最大的两个如下。

| 相邻名次 | 分差降幅 |
| --- | ---: |
| 50 → 51 | 0.068372 |
| 48 → 49 | 0.017922 |

这项检查只看分差序列，最大降幅恰好出现在题目给定的 50 张边界。它能解释为什么在这里截断较稳定，无法确认单张图片的真实类别。可在仓库根目录运行 `python check_results.py` 复算。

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
python verify.py
```

首次运行会下载 [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/16 权重，约 335 MiB。程序依次尝试 CUDA、Apple MPS 和 CPU。不同设备的浮点结果可能略有差异。

默认在 `runs/` 写入两份 CSV，保留仓库中的提交结果。指定 `--data-dir` 可以直接使用其他目录下的课程数据，指定 `--output-dir` 可以另存复现结果。

```bash
python detect.py --data-dir /path/to/Experiment1 --output-dir runs/check --compare
python verify.py runs/check/noisy_labels.csv
```

- [detect.py](detect.py) 单独运行时只做检测。加入 `--compare` 后，检测和对照实验共享一次模型加载和 441 张图片的编码，单句式向量直接取自四句式中的第一种。
- [compare.py](compare.py) 可独立运行，比较三种文本输入、五个复核阈值和两种投票规则，只在终端显示结果。
- `noisy_labels.csv` 按分差降序排列。`filename` 保留扩展名，`true_label` 保留完整英文类别及同义词。`scores.csv` 中的 `selected=1` 表示该图入选纠错清单。

## 如何核对结果

[verify.py](verify.py) 按文件名比较复现结果和提交清单，忽略行序，检查重复、缺失、新增和标签变化。脚本只读两份 CSV，验证的是复现一致性。仅核对仓库中的清单和评分明细，可在仓库根目录执行 `python -m unittest discover -s tests -p test_submission.py`，无需安装模型。

报告使用的 Pillow 9.4.0 链接 libjpeg 9.0。原环境重跑时两份 CSV 均逐字节一致。在独立环境用 pip 安装同版本 Pillow 后，JPEG 解码器为 libjpeg-turbo 2.1.4，部分图像解码后的像素值有差异。此次复测中，开关图由第 26 名变为第 28 名，但 50 个入选文件及完整纠正标签全部一致。报告中的名次以提交的 `scores.csv` 为准。
