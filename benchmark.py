"""Measure warm paper searches against the local index, without recording paths."""
from contextlib import closing
from statistics import median
from time import perf_counter

from library.index import connect, search, stats
from main import DEFAULT_DB

QUERIES = (
    "目标检测算法", "Transformer 的核心架构是什么？", "图像分类中的残差连接",
    "如何用对比学习对齐图像和自然语言？", "用强化学习玩游戏", "扩散模型如何生成图片",
    "how does reinforcement learning work?", "视觉语言模型",
)


def benchmark():
    durations = []
    with closing(connect(DEFAULT_DB)) as db:
        print(stats(db))
        if not search(db, "paper", QUERIES[0], 5):
            raise SystemExit("没有可用的论文，请先用 index_papers 导入。")
        for _ in range(3):
            for query in QUERIES:
                start = perf_counter()
                search(db, "paper", query, 5)
                durations.append(perf_counter() - start)
    print(f"{len(durations)} 次查询，中位耗时 {1000 * median(durations):.1f} ms")


if __name__ == "__main__":
    benchmark()
