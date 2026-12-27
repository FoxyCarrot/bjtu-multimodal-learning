# 多模态机器学习 · 2026

北京交通大学《多模态机器学习》课程项目

| 作业 | 内容 | 入口 |
| --- | --- | --- |
| 一 | 基于 CLIP 的噪声标签检测与纠正 | [代码与复现](assignment1/README.md) · [报告](assignment1/report.pdf) · [结果](assignment1/noisy_labels.csv) |
| 二 | 本地文献与图像管理助手 | [命令行入口](main.py) · [报告](assignment2/report.pdf) · [截图](#demo) · [对照结果](assignment2/results.txt) · [论文排名](assignment2/paper_ranks.csv) · [图片排名](assignment2/image_ranks.csv) |

### 快速核对

在仓库根目录运行 `python check_results.py`。只需 Python 3.11 标准库，脚本会核对作业一清单与评分明细，并从作业二的逐题排名重算命中数和平均倒数排名。这个步骤不加载模型，完整推理的复现方法见下文。

## 作业一 · 噪声标签检测

在 441 张图像和 97 个类别上，按 CLIP 最高得分与原标签得分之差筛出 50 张候选图。结合视觉近邻复核，最终 49 张采用首选类别，1 张由和服改为障子门。详见[评分明细](assignment1/scores.csv)和[对照实验](assignment1/compare.py)。

两次作业分别使用独立的 Python 3.11 环境。作业一在 `assignment1/` 内按[复现说明](assignment1/README.md#复现)运行，完成后用 `python verify.py` 按文件名核对 50 条结果。作业二从仓库根目录运行。

## 作业二 · 本地文献与图像管理助手

在本地建立 PDF 和图片索引。输入中文问题可以查找英文论文、定位页码和原文片段，也可以用中文描述搜索图片。需要整理资料时，程序可对单篇或整个目录的论文按自定义主题分类、移动并更新索引。

[实验报告（PDF）](assignment2/report.pdf) 包含检索、归档和以文搜图的运行截图及对照分析。[LaTeX 源码](assignment2/tex/main.tex) 引用了仓库中的截图和检索代码。在装有 XeLaTeX 和 latexmk 的环境中，从仓库根目录运行 `(cd assignment2/tex && latexmk -xelatex -outdir=build main.tex)`，生成 `assignment2/tex/build/main.pdf`。

### 1. 安装与数据准备

在仓库根目录使用 Python 3.11。下列命令适用于 macOS 和 Linux，Windows PowerShell 的激活命令为 `.venv\Scripts\Activate.ps1`。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
```

将可提取文本的 PDF 放入 `data/papers/`。本次实验使用[课程清单中的 50 篇 arXiv 论文](assignment2/papers.csv)和 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 的 128 张照片。将图片压缩包解压到 `data/`，检索不需要标注。若要复现第 5 节评测，请保留 `data/coco128.zip` 或解压后的 `data/coco128/labels/train2017/`。也可把示例路径换成自己的资料目录。原始数据和模型权重不随仓库分发。

清单附有课程给出的 PDF 链接、本次使用的版本号和页数。SigLIP 原文首页没有版本号，该项留空。论文更新可能改变页码和分段数。只试用功能时可先导入少量文件。

第一次使用论文或图片功能时，程序分别从 Hugging Face 下载对应模型，合计约 1.2 GB。推理和检索均在本机进行，无需 API 密钥。设备优先级为 CUDA、Apple MPS、CPU。若需要强制使用 CPU，可设置环境变量 `MML_DEVICE=cpu`。模型缓存完整后可设置 `HF_HUB_OFFLINE=1` 离线运行。

### 2. 导入与查询

```bash
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
python main.py stats --json
python main.py search_paper "Transformer 的核心架构是什么？" --top-k 3
python main.py search_image "在雪地里滑雪的人" -k 6 --html data/demo/images.html
```

索引命令递归扫描目录，支持 PDF 及 JPG、PNG、WebP、BMP、TIFF 等图片。文件大小和修改时间均未变化时跳过，重新扫描同一目录会移除已删除的记录。加密文件或没有文字层的扫描件需先解密或做 OCR。部分文件失败时保留其他成功结果，并以非零状态退出。

搜索默认返回前 5 个文件。论文每篇只显示得分最高的片段，页码从 PDF 的第 1 页开始计算。加上 `--files-only` 可只输出路径，`--json` 可供脚本读取。加上 `--html` 会另存一个本地结果页，在浏览器中打开后可点击论文跳转到对应页，或点击缩略图查看原图。页面通过链接引用源文件，移动源文件后需重新导出。

```bash
python main.py search_paper "目标检测算法" -k 3 --html data/demo/papers.html
python main.py search_paper "用强化学习玩游戏" --files-only --json
python main.py search_image "厨房里的冰箱" --files-only
```

多次检索时，可以在一条命令里传入多个问题，复用同一个模型。批量模式下，`--json` 按输入顺序返回含 `query` 和 `results` 的记录。单个问题仍直接返回结果列表。导出 HTML 时每次使用一个问题。

```bash
python main.py search_paper "目标检测算法" "图像分类中的残差连接" "用强化学习玩游戏" -k 1 --files-only --json
python main.py search_image "在雪地里滑雪的人" "厨房里的冰箱" -k 2 --json
```

`python main.py stats` 显示索引中的论文数、有效页数、文本片段数和图片数，无需加载模型。手动移动或删除文件后，重新扫描原目录即可刷新统计。

索引默认写入 `.cache/library.sqlite3`，其中包含原文片段和本地路径。需要隔离不同资料库时，在子命令前给出 `--db`，导入和查询须用同一个文件。

```bash
python main.py --db data/other.sqlite3 index_papers data/papers
python main.py --db data/other.sqlite3 search_paper "图像分类中的残差连接"
```

### 3. 归档论文

**不加 `--dry-run` 会实际移动文件。** 以下示例使用放在 `data/inbox/` 里的论文副本。主题名同时作为子目录名，默认在输入目录下归档，也可以指定 `--output`。请先预览分类结果。示例使用单独的 `data/archive.sqlite3`，避免归档副本重复出现在 50 篇论文的检索对照里。

```bash
python main.py --db data/archive.sqlite3 add_paper "data/inbox/Mask R-CNN.pdf" --topics "CV,NLP,RL" --dry-run
python main.py --db data/archive.sqlite3 add_paper "data/inbox/Mask R-CNN.pdf" --topics "CV,NLP,RL"
python main.py --db data/archive.sqlite3 organize_papers data/inbox --topics "CV,NLP,RL" --dry-run
python main.py --db data/archive.sqlite3 organize_papers data/inbox --topics "CV,NLP,RL" --html data/demo/organize.html
```

归档后可用 `python main.py --db data/archive.sqlite3 search_paper "目标检测算法" --files-only` 检查新路径。程序会跳过已直接放入对应主题目录的文件。若目标同名，则追加 ` (1)`、` (2)` 等序号。已有索引的文件随路径更新，新文件归档后自动建索引。预览只给出计划，不移动文件。

### 4. 方法与限制

| 环节 | 实现 |
| --- | --- |
| 文献表示 | PyMuPDF 按页提取文本，每段最多 384 个 token，相邻段重叠 48 个。使用 [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) 的 query / passage 前缀、掩码均值池化和归一化，生成 384 维向量。 |
| 论文检索 | 中文专业词用小型词表补充英文检索词，融合原问题与扩展词向量。片段得分由余弦相似度、词项命中和引用或密集数字惩罚组成。按最佳片段 80%、首段 20% 排序，减少只在参考文献中提到主题的误匹配。 |
| 主题分类 | 优先提取前两个有效文本页中的摘要，与各主题描述比较余弦相似度。CV、NLP、RL、Multimodal、Generative、Robotics 有内置释义，其他主题直接用输入的文本。每篇只选一个主题，跨领域论文建议预览后再移动。 |
| 图像检索 | [Chinese-CLIP ViT-B/16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16) 将图片和中文查询编码为 512 维单位向量，按余弦相似度降序排列。 |
| 存储 | SQLite 保存路径、文件状态、文本与特征，NumPy 做精确向量比较。每批比较 256 个向量，跨批保留每篇论文的最佳命中。文本归一化和引用惩罚在建库时完成。旧索引首次打开时自动补齐缓存，无需重新编码。 |

不同检索方式的分数不能直接比较，也不能解释为正确概率。图片搜索只按相关度排序，即使没有完全匹配的图片也会返回近似结果。

<a id="demo"></a>

### 5. 实验记录与运行截图

在 macOS 上导入课程资料后，第二次扫描跳过了全部 178 个文件。运行 `python main.py stats --json` 得到以下统计。

```json
{"papers": 50, "images": 128, "pages": 1672, "chunks": 5295}
```

在仓库根目录执行 `python -m assignment2.compare` 可复现[三组对照结果](assignment2/results.txt)。脚本会核对索引中的论文与 `data/papers/` 中的文件是否一致，只预览分类，不移动文件。自定义目录和索引时使用 `python -m assignment2.compare --papers 论文目录 --db 索引文件`。以下截图来自命令行导出的 HTML 页面。

#### 论文检索

查询“目标检测算法”，前两条为 YOLO 和 DETR 的原论文，第三条指向 DINOv3 第 25 页的目标检测实验。由此可以直接打开相关章节。

![论文检索的文件、页码和片段](docs/papers.png)

#### 分类归档

单篇测试将 Mask R-CNN 放入 CV。另取 6 篇论文副本进行批量整理，得到 CV、NLP、RL 各 2 篇。下图展示这 6 篇的实际分类结果，未据此估算整个论文库的分类准确率。

![六篇论文的批量归档结果](docs/organize.png)

#### 以文搜图

查询“在雪地里滑雪的人”，首张照片能看到雪坡上的滑雪者。第二张只包含滑雪装备，后续还出现滑板，说明模型有时更看重器材外形，未能同时匹配人物、动作和场景。

![中文查询返回的图片及相似度](docs/images.png)

#### 检索效果

[30 个中文问题](assignment2/questions.csv) 覆盖六个研究方向，每题指定一篇目标论文。用开发组的 18 题排查问题，扩充中英文术语，并优先匹配长词。例如，“自编码器”整体匹配 autoencoder，避免先匹配到“编码器”。另用 12 题检查改动。两组均为自拟题，其他相关论文不计入目标命中。

| 题组 | 方法 | 首位命中 | 前五命中 | 平均倒数排名 |
| --- | --- | ---: | ---: | ---: |
| 开发组 | 纯向量 | 3/18 | 10/18 | 0.344 |
| 开发组 | 原词表 | 13/18 | 16/18 | 0.785 |
| 开发组 | 扩充词表 | 17/18 | 18/18 | 0.963 |
| 补充组 | 纯向量 | 1/12 | 4/12 | 0.221 |
| 补充组 | 原词表 | 4/12 | 7/12 | 0.476 |
| 补充组 | 扩充词表 | 7/12 | 9/12 | 0.683 |
| 图像类别 | 中文类名 | 50/71 | 67/71 | 0.813 |

COCO128 的图片和标注按文件名配对。图片 250、508 缺少标注，标注 656、659 缺少图片。检索覆盖 128 张图，评分只统计配对的 126 张，按[类别编号](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco128.yaml)逐一查询实际出现的 71 类。图片含有该类的标注框就算命中。以每个问题或类别首次命中的名次为 `r`，平均倒数排名为所有 `1/r` 的平均值。

建库前请按课程清单题名或 arXiv 编号命名 PDF，完成两项导入后使用下列命令复现。题名中的冒号等符号可以用空格替代。评测只用文件名确认目标论文和匹配图片标注，排序只使用文件内容与查询。

```bash
python -m assignment2.evaluate
```

默认结果写入 `data/evaluation/`，可与[论文逐题名次](assignment2/paper_ranks.csv)和[图像逐类名次](assignment2/image_ranks.csv)核对。更换资料路径时可指定 `--papers`、`--db`、`--labels` 和 `--out`。其中 `--labels` 接受原始 ZIP 或标注目录。

#### 检索耗时

在同一台 Mac 上使用上述 50 篇论文，预热一次后依次执行 8 个问题，每个问题查询 3 次，取 24 次查询的中位数。不计入首次加载模型、下载或建库时间。

| 版本 | 论文查询中位耗时 | 本地索引大小（含图片） |
| --- | ---: | ---: |
| [合并版](https://github.com/FoxyCarrot/bjtu-multimodal-learning/tree/e3014c61098801dffd3021bd90d2ff804a3b65bf) | 506 ms | 22 MiB |
| [分批检索和文本缓存](https://github.com/FoxyCarrot/bjtu-multimodal-learning/tree/80a35ac7fe9f6846b3b8c15403d512cae368471e) | 61 ms | 35 MiB |

上述两个版本使用相同的原词表。这 8 个问题的前 5 条结果在文件、页码、片段及输出得分上均一致。用 `python benchmark.py` 在本地已建好的索引上复测。机器、文献版本和索引规模都会影响耗时。

### 6. 测试

```bash
python -m unittest discover -s tests -v
```

作业一测试核对纠错清单与评分明细。作业二测试使用临时目录和可控向量，无需下载模型。覆盖增量索引、失效路径、同篇去重、损坏文件、归档预览、同名冲突、重复整理和输出转义。真实模型的运行示例见上文。
