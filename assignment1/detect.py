"""实验一：用 CLIP 发现图像与标注不一致的样本。"""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import clip
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Experiment1"
K = 50
BATCH = 16
TEMPLATES = ("a photo of a {}.", "a close-up photo of a {}.",
             "a photo of the {}.", "a photo of a small {}.")


def load_data():
    rows = json.loads((DATA / "experiment_1_infos.json").read_text(encoding="utf-8"))
    names = [r["filename"] for r in rows]
    classes = sorted({r["annotation_cls"] for r in rows})
    if len(names) != 441 or len(set(names)) != 441 or len(classes) != 97:
        raise ValueError("请检查实验数据，应有 441 个不同文件名和 97 个类别。")
    labels = torch.tensor([classes.index(r["annotation_cls"]) for r in rows])
    return names, classes, labels


@torch.no_grad()
def encode(names, classes):
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"CLIP ViT-B/16  |  {device}  |  {len(classes)} 类", flush=True)
    model, preprocess = clip.load("ViT-B/16", device="cpu", jit=False)
    model = model.eval().to(device)

    prompts = [t.format(c) for c in classes for t in TEMPLATES]
    tokens = clip.tokenize(prompts)
    text = torch.cat([model.encode_text(b.to(device)).cpu() for b in tokens.split(BATCH)])
    text = F.normalize(text).reshape(len(classes), len(TEMPLATES), -1).mean(1)

    features = []
    with ZipFile(DATA / "Experiment1_Image.zip") as archive:
        for start in range(0, len(names), BATCH):
            batch = []
            for name in names[start:start + BATCH]:
                with archive.open("Experiment1_Image/" + name) as f, Image.open(f) as im:
                    batch.append(preprocess(im))
            features.append(model.encode_image(torch.stack(batch).to(device)).cpu())
            print(f"\r已编码 {start + len(batch)}/{len(names)}", end="", flush=True)
    print()
    return F.normalize(torch.cat(features)), F.normalize(text)


def detect(names, classes, labels, images, text):
    # 对所有类别计算余弦相似度，按最佳类别相对原标签的优势排序。
    scores = images @ text.T
    values, best = scores.topk(2, dim=1)
    original = scores[torch.arange(len(labels)), labels]
    gap = values[:, 0] - original
    order = gap.argsort(descending=True, stable=True)
    candidates, reference = order[:K], order[K:]
    if gap[candidates[-1]] <= 0:
        raise ValueError("原标签与首选类别不一致的图片不足 50 张，请检查模型和数据。")

    # 只使用候选集以外的图像作参考，避免待纠错的标注相互影响。
    neighbors = reference[(images[candidates] @ images[reference].T).topk(3, dim=1).indices]
    output, audit = [], []
    for rank, i in enumerate(order.tolist(), 1):
        first, second = best[i].tolist()
        selected = rank <= K
        final = first if selected else labels[i].item()
        votes = []
        if selected:
            votes = labels[neighbors[rank - 1]].tolist()
            # 两个类别分数接近时，要求三张近邻一致支持第二名才改判。
            if values[i, 0] - values[i, 1] < 0.02 and votes == [second] * 3:
                final = second
            output.append({"filename": names[i], "true_label": classes[final]})
        audit.append({
            "rank": rank, "filename": names[i], "annotation_cls": classes[labels[i]],
            "clip_top1": classes[first], "clip_top2": classes[second],
            "original_score": f"{original[i]:.6f}", "top1_score": f"{values[i, 0]:.6f}",
            "top2_score": f"{values[i, 1]:.6f}", "gap": f"{gap[i]:.6f}",
            "selected": int(selected), "final_label": classes[final],
            "neighbor_labels": " | ".join(classes[j] for j in votes)
        })
    return output, audit


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    names, classes, labels = load_data()
    images, text = encode(names, classes)
    results, audit = detect(names, classes, labels, images, text)
    write_csv(ROOT / "noisy_labels.csv", results)
    write_csv(ROOT / "scores.csv", audit)
    print(f"已输出 {len(results)} 条纠错记录。第 {K}、{K+1} 名差值分别为 "
          f"{audit[K-1]['gap']}、{audit[K]['gap']}。")


if __name__ == "__main__":
    main()
