"""在仓库根目录执行 python -m assignment2.compare，复现实验报告中的对照。"""
from collections import Counter
from contextlib import closing
from pathlib import Path
import argparse

import numpy as np

from library.encoders import embed_text
from library.index import connect, search
from library.organize import organize
from main import DEFAULT_DB


def compare_rankings(con):
    # 纯向量基线只使用原问题，按每篇论文的最大片段相似度排序。
    rows = con.execute("SELECT path,page,vec FROM parts WHERE page IS NOT NULL "
                       "ORDER BY path,page,rowid").fetchall()
    if not rows:
        raise ValueError("请先用 index_papers 建立索引")
    vectors = np.stack([np.frombuffer(v, dtype="<f4") for _, _, v in rows])
    for q in ("目标检测算法", "图像分类中的残差连接", "Transformer 的核心架构是什么？"):
        dense = vectors @ embed_text([q], query=True)[0]
        print(q)
        seen = set()
        for i in dense.argsort()[::-1]:
            path, page, _ = rows[i]
            if path not in seen and Path(path).is_file():
                seen.add(path)
                print("  纯向量", len(seen), Path(path).name, page)
                if len(seen) == 3:
                    break
        for i, r in enumerate(search(con, "paper", q, 3), 1):
            print("  综合排序", i, Path(r["path"]).name, r["page"])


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
    with closing(connect(args.db)) as db:
        compare_rankings(db)
        compare_topics(db, args.papers.resolve())
        for q in ("滑雪板", "在雪地里滑雪的人", "滑板"):
            print(q, [(Path(r["path"]).name, r["score"])
                      for r in search(db, "image", q, 6)])
