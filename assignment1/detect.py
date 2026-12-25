"""实验一：用 CLIP 发现图像与标注不一致的样本。"""
import argparse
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


def load_data(data_dir):
    rows = json.loads((data_dir / "experiment_1_infos.json").read_text(encoding="utf-8"))
    names = [r["filename"] for r in rows]
    classes = sorted({r["annotation_cls"] for r in rows})
    if len(names) != 441 or len(set(names)) != 441 or len(classes) != 97:
        raise ValueError("请检查实验数据，应有 441 个不同文件名和 97 个类别。")
    with ZipFile(data_dir / "Experiment1_Image.zip") as archive:
        missing = {"Experiment1_Image/" + name for name in names} - set(archive.namelist())
        if missing:
            raise ValueError(f"图片压缩包缺少 {len(missing)} 张图片，例如 {min(missing)}")
    ids = {c: i for i, c in enumerate(classes)}
    labels = torch.tensor([ids[r["annotation_cls"]] for r in rows])
    return names, classes, labels


@torch.no_grad()
def encode(names, classes, data_dir, compare=False):
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"CLIP ViT-B/16  |  {device}  |  {len(classes)} 类", flush=True)
    model, preprocess = clip.load("ViT-B/16", device="cpu", jit=False)
    model = model.eval().to(device)

    # 对照实验中的单句式向量就是四句式的第一列。
    prompts = [t.format(c) for c in classes for t in TEMPLATES]
    tokens = clip.tokenize(prompts)
    text = torch.cat([model.encode_text(b.to(device)).cpu() for b in tokens.split(BATCH)])
    text = F.normalize(text).reshape(len(classes), len(TEMPLATES), -1)
    variants = {"四句式": F.normalize(text.mean(1))}
    if compare:
        bare = clip.tokenize(classes)
        vectors = [model.encode_text(b.to(device)).cpu() for b in bare.split(BATCH)]
        variants = {"类别名": F.normalize(torch.cat(vectors)), "单句式": text[:, 0], **variants}

    features = []
    with ZipFile(data_dir / "Experiment1_Image.zip") as archive:
        for start in range(0, len(names), BATCH):
            batch = []
            for name in names[start:start + BATCH]:
                with archive.open("Experiment1_Image/" + name) as f, Image.open(f) as im:
                    batch.append(preprocess(im))
            features.append(model.encode_image(torch.stack(batch).to(device)).cpu())
            print(f"\r已编码 {start + len(batch)}/{len(names)}", end="", flush=True)
    print()
    return F.normalize(torch.cat(features)), variants


def rank(images, text, labels):
    # 对所有类别计算余弦相似度，按最佳类别相对原标签的优势排序。
    scores = images @ text.T
    values, best = scores.topk(2, dim=1)
    original = scores[torch.arange(len(labels)), labels]
    gap = values[:, 0] - original
    order = gap.argsort(descending=True, stable=True)
    return values, best, gap, order, original


def detect(names, classes, labels, images, ranking):
    values, best, gap, order, original = ranking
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
    return output, audit, neighbors


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(*, compare_only=False):
    parser = argparse.ArgumentParser(description="CLIP 噪声检测与对照实验")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="课程 Experiment1 目录")
    if not compare_only:
        parser.add_argument("--output-dir", type=Path, default=ROOT / "runs",
                            help="结果目录，默认 assignment1/runs")
        parser.add_argument("--compare", action="store_true", help="同时输出对照实验")
    args = parser.parse_args()
    compare = compare_only or args.compare
    data_dir = args.data_dir.expanduser()
    try:
        names, classes, labels = load_data(data_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"请检查 --data-dir 和课程数据：{exc}")
    images, variants = encode(names, classes, data_dir, compare=compare)
    rankings = {key: rank(images, text, labels) for key, text in variants.items()}
    results, audit, neighbors = detect(names, classes, labels, images, rankings["四句式"])
    if not compare_only:
        out = args.output_dir.expanduser()
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "noisy_labels.csv", results)
        write_csv(out / "scores.csv", audit)
        print(f"已输出 {len(results)} 条纠错记录至 {out}。第 {K}、{K+1} 名差值分别为 "
              f"{audit[K-1]['gap']}、{audit[K]['gap']}。")
    if compare:
        from compare import show_comparison
        show_comparison(names, classes, labels, rankings, neighbors, K)


if __name__ == "__main__":
    main()
