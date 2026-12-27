"""对指定论文和 COCO128 中文类别查询做排序评测。仅在评分时读取标注。"""
import argparse
import csv
import re
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from assignment2.metrics import summarize
from assignment2.compare import check_inputs, dense_ranker
from library.index import connect, search
from library.ranking import TERMS
from main import DEFAULT_DB

ROOT = Path(__file__).resolve().parent
# 类别顺序见 https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco128.yaml
CLASSES = """
人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯
消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛
大象 熊 斑马 长颈鹿 双肩包 雨伞 手提包 领带 行李箱 飞盘
双板滑雪板 单板滑雪板 运动球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子
葡萄酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子
西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床
餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱
烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷
""".split()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paper_id_map(paths):
    # 用题名或编号识别目标文件。编号不传给检索函数。
    def key(text):
        return re.sub(r'[\W_]+', '', text.casefold())

    manifest = read_csv(ROOT / "papers.csv")
    titles = {key(r["title"]): r["pdf_url"].split("/")[-1] for r in manifest}
    result = {}
    for path in paths:
        stem = Path(path).stem
        ident = titles.get(key(stem), re.sub(r'v\d+$', '', stem))
        if ident not in titles.values() or ident in result:
            raise ValueError(f"请用课程清单中的题名或 arXiv 编号命名，检查重复项：{stem}")
        result[ident] = path
    if len(result) != len(titles):
        raise ValueError("评测需要清单中的全部 50 篇论文")
    return result


def paper_rows(db):
    paths = paper_id_map([p for p, in db.execute("SELECT path FROM files WHERE kind='paper'")])
    dense = dense_ranker(db)
    for r in read_csv(ROOT / "questions.csv"):
        q = r["query"]
        target = paths[r["arxiv_id"]]
        baseline = [path for path, page in dense(q)]
        before = search(db, "paper", q, len(paths), terms=TERMS)
        original = [hit["path"] for hit in before].index(target)
        hits = search(db, "paper", q, len(paths))
        position = [hit["path"] for hit in hits].index(target)
        yield dict(**r, dense_rank=baseline.index(target)+1, initial_rank=original+1, hybrid_rank=position+1,
                   target_page=hits[position]["page"], first_result=Path(hits[0]["path"]).stem)


def read_labels(location, names):
    if location.is_file():
        with ZipFile(location) as archive:
            prefix = "coco128/labels/train2017/"
            labels = {Path(n).stem: archive.read(n).decode("utf-8")
                      for n in archive.namelist() if n.startswith(prefix) and n.endswith(".txt")}
    else:
        labels = {p.stem: p.read_text(encoding="utf-8") for p in location.glob("*.txt")}
    # 原 ZIP 内两张图缺同名标注，另有两个标注缺图。只对可配对的图片评分。
    unlabeled = {"000000000250", "000000000508"}
    if len(names) != 128 or len(set(names)) != 128 or set(names) - set(labels) != unlabeled:
        raise ValueError("请检查 COCO128 图片及标注是否完整，或用 --labels 指定 ZIP 或标注目录")
    truth = {}
    for name in set(names) & set(labels):
        ids = {int(line.split()[0]) for line in labels[name].splitlines() if line.strip()}
        if any(i < 0 or i >= len(CLASSES) for i in ids):
            raise ValueError(f"非法类别编号：{name}")
        truth[name] = ids
    return truth


def image_rows(db, location):
    names = [Path(p).stem for p, in db.execute("SELECT path FROM files WHERE kind='image'")]
    truth = read_labels(location, names)
    print(f"按同名标注核对 {len(truth)} 张图，未配对图片不计名次")
    for i, q in enumerate(CLASSES):
        relevant = {n for n, ids in truth.items() if i in ids}
        if not relevant:
            continue
        ranked = [Path(r["path"]).stem for r in search(db, "image", q, len(names))]
        ranked = [name for name in ranked if name in truth]
        first = next(j for j, name in enumerate(ranked, 1) if name in relevant)
        yield dict(class_id=i, query=q, positives=len(relevant), first_hit=first,
                   hits_in_top5=sum(n in relevant for n in ranked[:5]),
                   first_image=ranked[0]+".jpg", first_match=ranked[first-1]+".jpg")


def evaluate(db, labels, out):
    papers = list(paper_rows(db))
    images = list(image_rows(db, labels))
    groups = [(part, [r for r in papers if r["split"] == part], col)
              for part in ("开发", "补充")
              for col in ("dense_rank", "initial_rank", "hybrid_rank")]
    for part, rows, column in groups + [("图像", images, "first_hit")]:
        top1, top5, mrr = summarize(rows, column)
        print(f"{part} {column}  Hit@1 {top1}/{len(rows)}  Hit@5 {top5}/{len(rows)}  MRR {mrr:.4f}")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("paper_ranks", papers), ("image_ranks", images)]:
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--papers", type=Path, default=Path("data/papers"))
    cli.add_argument("--db", type=Path, default=DEFAULT_DB)
    cli.add_argument("--labels", type=Path, help="coco128.zip 或 labels/train2017 目录")
    cli.add_argument("--out", type=Path, default=Path("data/evaluation"))
    args = cli.parse_args()
    labels = args.labels or Path("data/coco128/labels/train2017")
    if not args.labels and not labels.is_dir():
        labels = Path("data/coco128.zip")
    if not args.db.is_file():
        cli.error("请先建立索引")
    try:
        with closing(connect(args.db)) as db:
            check_inputs(db, args.papers.resolve())
            evaluate(db, labels, args.out)
    except (BadZipFile, OSError, ValueError) as error:
        cli.error(str(error))
