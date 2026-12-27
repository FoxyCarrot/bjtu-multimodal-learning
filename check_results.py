"""从提交的 CSV 重算关键统计。无需课程原始数据、模型或第三方库。"""
import csv
from pathlib import Path
from assignment2.metrics import summarize

ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_labels():
    rows = read("assignment1/scores.csv")
    results = read("assignment1/noisy_labels.csv")
    classes = {r["annotation_cls"] for r in rows}
    require(len(rows) == len({r["filename"] for r in rows}) == 441 and len(classes) == 97,
            "图片数、文件名或类别数不符合课程数据")
    require(len(results) == 50, "纠错清单应有 50 行")
    gaps = [float(r["gap"]) for r in rows]
    require(gaps == sorted(gaps, reverse=True), "评分明细未按分差降序排列")
    for i, r in enumerate(rows):
        delta = float(r["top1_score"]) - float(r["original_score"])
        require(abs(delta - gaps[i]) < 0.000002 and int(r["rank"]) == i+1,
                f"第 {i+1} 行分差或排名有误")
        selected = i < len(results)
        require(r["selected"] == str(int(selected)), f"入选标记有误：{r['filename']}")
        if selected:
            require(results[i] == {"filename": r["filename"], "true_label": r["final_label"]}
                    and r["final_label"] in classes and r["annotation_cls"] != r["final_label"],
                    f"纠错结果有误：{r['filename']}")
    jumps = [a-b for a, b in zip(gaps, gaps[1:])]
    cut, second = sorted(range(1, len(gaps)), key=lambda i: jumps[i-1], reverse=True)[:2]
    print(f"作业一　{len(rows)} 张图，{len(classes)} 类，{len(results)} 条纠错与明细一致")
    print(f"相邻分差最大降幅 {max(jumps):.6f}，位于第 {cut} 和第 {cut+1} 名之间")
    print(f"第二大降幅 {jumps[second-1]:.6f}，位于第 {second} 和第 {second+1} 名之间")


def check_search():
    papers = read("assignment2/paper_ranks.csv")
    images = read("assignment2/image_ranks.csv")
    manifest = {r["pdf_url"].split("/")[-1]: int(r["pages"]) for r in read("assignment2/papers.csv")}
    questions = read("assignment2/questions.csv")
    require(len(papers) == len(questions) == len({r["arxiv_id"] for r in papers}) == 30,
            "缺少论文问题或目标重复")
    columns = ("dense_rank", "initial_rank", "hybrid_rank")
    for q, r in zip(questions, papers):
        require(q.items() <= r.items() and 1 <= int(r["target_page"]) <= manifest[r["arxiv_id"]]
                and all(1 <= int(r[c]) <= len(manifest) for c in columns), f"论文记录有误：{q['query']}")
    require(len(images) == len({r["class_id"] for r in images}) == 71, "图像类别数有误")
    for r in images:
        k, total, count = (int(r[c]) for c in ("first_hit", "positives", "hits_in_top5"))
        require(1 <= k <= 127-total and total > 0 and 0 <= count <= min(total, 5)
                and (k <= 5) == (count > 0), f"图片记录有误：{r['query']}")
    print("作业二　各组首位命中数、前五命中数及平均倒数排名")
    for part, n in [("开发", 18), ("补充", 12)]:
        rows = [r for r in papers if r["split"] == part]
        require(len(rows) == n, f"{part}组数量不符")
        for title, col in zip(("纯向量", "原词表", "扩充词表"), columns):
            first, five, mrr = summarize(rows, col)
            print(f"论文 {part}组 {title}　{first}/{n}　{five}/{n}　{mrr:.3f}")
    first, five, mrr = summarize(images, "first_hit")
    print(f"图像 中文类名　{first}/{len(images)}　{five}/{len(images)}　{mrr:.3f}")


if __name__ == "__main__":
    try:
        check_labels()
        check_search()
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        raise SystemExit(f"核对失败：{exc}")
