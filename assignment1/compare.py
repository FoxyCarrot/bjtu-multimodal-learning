"""复现实验报告中的文本输入对照和近邻复核阈值对照，不改动原有 CSV。"""
import torch
import torch.nn.functional as F
import clip

from detect import BATCH, K, TEMPLATES, encode, load_data


@torch.no_grad()
def compare():
    names, classes, labels = load_data()
    images, combined = encode(names, classes)
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    model = model.eval().to(device)

    def text_features(template):
        tokens = clip.tokenize([template.format(c) for c in classes])
        vectors = [model.encode_text(b.to(device)).cpu() for b in tokens.split(BATCH)]
        return F.normalize(torch.cat(vectors))

    def ranking(text):
        scores = images @ text.T
        values, best = scores.topk(2, dim=1)
        gap = values[:, 0] - scores[torch.arange(len(labels)), labels]
        order = gap.argsort(descending=True, stable=True)
        return values, best, gap, order

    values, best, gap, order = ranking(combined)
    selected, reference = order[:K], order[K:]
    baseline = set(selected.tolist())
    print("文本输入 | 首选与原标签不同 | 第50名 | 第51名 | 与四句式名单重合")
    for method, text in [("类别名", text_features("{}")),
                         ("单句式", text_features(TEMPLATES[0])), ("四句式", combined)]:
        _, pred, delta, indices = ranking(text)
        same = baseline.intersection(indices[:K].tolist())
        print(method, int((delta > 0).sum()), f"{delta[indices[K-1]]:.4f}",
              f"{delta[indices[K]]:.4f}", len(same))
        changed = [(names[i], classes[pred[i, 0]], classes[best[i, 0]])
                   for i in sorted(same) if pred[i, 0] != best[i, 0]]
        print("首选不同的样本（文件、当前首选、四句式首选）", changed)
        print("相对四句式新入选的文件", [names[i] for i in indices[:K] if i.item() not in same])

    neighbors = reference[(images[selected] @ images[reference].T).topk(3, dim=1).indices]
    votes = (labels[neighbors] == best[selected, 1:2]).sum(dim=1)
    margin = values[selected, 0] - values[selected, 1]
    print("阈值 | 复核数 | 三票一致时改判的排名 | 两票及以上时改判的排名")
    for tau in (0.005, 0.01, 0.02, 0.03, 0.05):
        review = margin < tau
        amended = [(torch.where(review & (votes >= n))[0] + 1).tolist() for n in (3, 2)]
        print(tau, int(review.sum()), *amended)


if __name__ == "__main__":
    compare()
