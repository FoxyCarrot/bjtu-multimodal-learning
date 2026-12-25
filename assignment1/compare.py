"""复现实验报告中的文本输入对照和近邻复核阈值对照，不改动原有 CSV。"""
import torch


def show_comparison(names, classes, labels, rankings, neighbors, k):
    values, best, _, order, _ = rankings["四句式"]
    selected = order[:k]
    baseline = set(selected.tolist())
    print(f"文本输入 | 首选与原标签不同 | 第{k}名 | 第{k+1}名 | 与四句式名单重合")
    for method, (_, pred, delta, indices, _) in rankings.items():
        same = baseline.intersection(indices[:k].tolist())
        print(method, int((delta > 0).sum()), f"{delta[indices[k-1]]:.4f}",
              f"{delta[indices[k]]:.4f}", len(same))
        changed = [(names[i], classes[pred[i, 0]], classes[best[i, 0]])
                   for i in sorted(same) if pred[i, 0] != best[i, 0]]
        print("首选不同的样本（文件、当前首选、四句式首选）", changed)
        print("相对四句式新入选的文件", [names[i] for i in indices[:k] if i.item() not in same])

    votes = (labels[neighbors] == best[selected, 1:2]).sum(dim=1)
    margin = values[selected, 0] - values[selected, 1]
    print("阈值 | 复核数 | 三票一致时改判的排名 | 两票及以上时改判的排名")
    for tau in (0.005, 0.01, 0.02, 0.03, 0.05):
        review = margin < tau
        amended = [(torch.where(review & (votes >= n))[0] + 1).tolist() for n in (3, 2)]
        print(tau, int(review.sum()), *amended)


if __name__ == "__main__":
    from detect import main
    main(compare_only=True)
