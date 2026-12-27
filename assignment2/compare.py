"""在仓库根目录执行 python -m assignment2.compare，复现实验报告中的对照。"""
from collections import Counter
from contextlib import closing
from pathlib import Path
import argparse

import numpy as np

from library.encoders import embed_text
from library.index import connect, scan, search, stats
from library.organize import organize
from main import DEFAULT_DB


def check_inputs(con, root):
    """两种检索和主题预览必须使用同一批未改动的文件。"""
    indexed = set()
    for name, kind, size, modified in con.execute("SELECT path,kind,size,modified FROM files"):
        path = Path(name)
        if kind == "paper":
            indexed.add(path)
        if not path.is_file():
            raise ValueError(f"找不到 {path.name}，请重新扫描原目录")
        st = path.stat()
        if (st.st_size, st.st_mtime_ns) != (size, modified):
            raise ValueError(f"{path.name} 已更改，请先更新索引")
    if not indexed or indexed != set(scan(root, "paper")):
        raise ValueError("请用 index_papers 导入 --papers 目录，并为归档副本使用单独的 --db")
    counts = stats(con)
    if not counts["images"]:
        raise ValueError("请先用 index_images 导入图片")
    print("资料库：{papers} 篇论文，{pages} 页，{chunks} 个片段，{images} 张图片".format(**counts))


def dense_ranker(con):
    # 纯向量基线只使用原问题，按每篇论文的最大片段相似度排序。
    rows = con.execute("SELECT path,page,vec FROM parts WHERE page IS NOT NULL "
                       "ORDER BY path,page,rowid").fetchall()
    vectors = np.stack([np.frombuffer(v, dtype="<f4") for _, _, v in rows])

    def rank(q):
        dense = vectors @ embed_text([q], query=True)[0]
        seen = set()
        for i in dense.argsort()[::-1]:
            path, page, _ = rows[i]
            if path not in seen:
                seen.add(path)
                yield path, page

    return rank


def compare_rankings(con):
    rank = dense_ranker(con)
    for q in ("目标检测算法", "图像分类中的残差连接", "Transformer 的核心架构是什么？"):
        print(q)
        for i, (path, page) in enumerate(rank(q), 1):
            print(f"  纯向量 {i}  第 {page} 页  {Path(path).name}")
            if i == 3:
                break
        for i, r in enumerate(search(con, "paper", q, 3), 1):
            print(f"  综合排序 {i}  第 {r['page']} 页  {Path(r['path']).name}")


def compare_topics(con, root):
    groups = []
    for topics in ("CV,NLP,RL", "CV,NLP,RL,Multimodal"):
        rows = organize(con, root, topics, dry_run=True)
        if not rows or any("error" in row for row in rows):
            raise ValueError("请检查论文目录和 PDF 文本层")
        labels = {r["source"]: r["topic"] for r in rows}
        groups.append(labels)
        print(topics, dict(Counter(labels.values())))
    before, after = groups
    if before.keys() != after.keys():
        raise ValueError("两组文件不同，请使用同一批未归档的论文")
    for name in before:
        if before[name] != after[name]:
            print(Path(name).name, before[name], "→", after[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=Path, default=Path("data/papers"))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error("未找到索引，请先导入论文和图片")
    try:
        with closing(connect(args.db)) as db:
            root = args.papers.resolve()
            check_inputs(db, root)
            print("\n一、论文检索前三条")
            compare_rankings(db)
            print("\n二、分类数量及改变主题的论文")
            compare_topics(db, root)
            print("\n三、以文搜图前六条")
            for q in ("滑雪板", "在雪地里滑雪的人", "滑板"):
                print(q)
                for i, hit in enumerate(search(db, "image", q, 6), 1):
                    print(f"  {i}  {Path(hit['path']).name}  {hit['score']:.5f}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
