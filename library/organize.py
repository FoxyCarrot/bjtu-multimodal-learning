"""Classify abstracts against user topics, then move files without overwriting."""
from pathlib import Path
import re
import shutil

from .encoders import embed_text
from .index import index, pdf_pages, scan

DESCRIPTIONS = {
    "cv": "computer vision, visual recognition, image classification, object detection and segmentation",
    "nlp": "natural language processing, language modeling, text understanding, machine translation, question answering",
    "rl": "reinforcement learning, rewards, agents, policy optimization, Markov decision processes and control",
    "multimodal": "multimodal learning, vision language models, paired text and images, image captioning",
    "generative": "generative modeling, image synthesis, video generation, diffusion and adversarial networks",
    "robotics": "robotics, embodied intelligence, robot manipulation and navigation",
}


def parse_topics(raw):
    topics = list(dict.fromkeys(t.strip() for t in re.split("[,，]", raw) if t.strip()))
    if not topics:
        raise ValueError("请用逗号分隔主题，如 CV,NLP,RL")
    for t in topics:
        if t in (".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', t) or t.endswith('.'):
            raise ValueError(f"主题不能用作目录名：{t}")
    return topics


def summary(path):
    pages = pdf_pages(path)
    try:
        first = next(pages, (None, ""))[1]
        text = first + " " + next(pages, (None, ""))[1]
    finally:
        pages.close()
    if not text.strip():
        raise ValueError("首页和次页没有可提取的正文")
    abstract = re.split(r"\babstract\b|摘\s*要", text, maxsplit=1, flags=re.I)[-1]
    return re.split(r"\bintroduction\b|引言", abstract, maxsplit=1, flags=re.I)[0].strip()[:2000] or first


def destination(folder, name, reserved):
    candidate = folder / name
    n = 1
    while candidate.exists() or candidate.is_symlink() or candidate in reserved:
        candidate = folder / f"{Path(name).stem} ({n}){Path(name).suffix}"
        n += 1
    return candidate


def move(con, source, target):
    # Exclusive creation prevents a concurrent file from being overwritten.
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src:
        out = target.open("xb")
        try:
            with out:
                shutil.copyfileobj(src, out)
            shutil.copystat(source, target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    try:
        with con:
            con.execute("DELETE FROM files WHERE path=?", (str(target),))
            con.execute("UPDATE files SET path=? WHERE path=?", (str(target), str(source)))
            source.unlink()
    except BaseException:
        if source.exists():
            target.unlink(missing_ok=True)
        raise


def organize(con, path, raw, single=False, output=None, dry_run=False):
    topics = parse_topics(raw)
    if single:
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise ValueError("add_paper 需要一个 PDF 文件")
        if output is None and path.parent.name in topics:
            return []
        files, root = [path], path.parent
    else:
        files, root = scan(path, "paper"), path
    base = output or root
    for topic in topics:
        child = base / topic
        if child.is_symlink() or (child.exists() and not child.is_dir()):
            raise ValueError(f"目标路径不是普通目录：{child}")
    candidates, rows, reserved = [], [], set()
    for file in files:
        if file.parent.parent == base and file.parent.name in topics:
            continue
        try:
            candidates.append((file, summary(file)))
        except (RuntimeError, OSError, ValueError) as exc:
            rows.append(dict(source=str(file), error=str(exc)))
    if not candidates:
        return rows
    names = [DESCRIPTIONS.get(t.lower(), t) for t in topics]
    topic_vectors = embed_text(names, query=True)
    similarities = embed_text([text for _, text in candidates]) @ topic_vectors.T
    for (source, _), scores in zip(candidates, similarities):
        best = int(scores.argmax())
        topic = topics[best]
        target = destination(base / topic, source.name, reserved)
        reserved.add(target)
        row = dict(source=str(source), target=str(target), topic=topic,
                   score=round(float(scores[best]), 5), preview=dry_run)
        if not dry_run:
            try:
                move(con, source, target)
            except OSError as exc:
                row["error"] = str(exc)
        rows.append(row)
    if not dry_run and any("error" not in row for row in rows):
        # Include newly added papers, even when the library was previously empty.
        for topic in {r["topic"] for r in rows if "error" not in r}:
            index(con, base / topic, "paper")
    return rows
