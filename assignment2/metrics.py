"""按首次命中的名次统计命中数和平均倒数排名。"""


def summarize(rows, column):
    ranks = [int(r[column]) for r in rows]
    if not ranks or min(ranks) < 1:
        raise ValueError("名次应从 1 开始，且至少包含一条查询")
    return (sum(k == 1 for k in ranks), sum(k <= 5 for k in ranks),
            sum(1 / k for k in ranks) / len(ranks))
