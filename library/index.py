"""Persistent, file-level incremental indexing and exact cosine search."""
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
from PIL import Image, ImageOps
from .ranking import paper_scores, snippet
from .encoders import embed_images, embed_text, text_backend

EXTENSIONS = {"paper": {".pdf"}, "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}}


def connect(db):
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db, timeout=30)
    con.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS files(
            path TEXT PRIMARY KEY, kind TEXT, size INTEGER, modified INTEGER);
        CREATE TABLE IF NOT EXISTS parts(
            path TEXT REFERENCES files(path) ON DELETE CASCADE ON UPDATE CASCADE,
            page INTEGER, body TEXT, vec BLOB);
        CREATE INDEX IF NOT EXISTS parts_by_path ON parts(path);
    """)
    return con


def scan(root, kind):
    if not root.is_dir():
        raise ValueError(f"找不到目录：{root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS[kind]
                  and not p.is_symlink() and p.is_file() and not p.name.startswith("._"))


def pdf_pages(path):
    import pymupdf
    with pymupdf.open(path) as doc:
        if not doc.is_pdf:
            raise ValueError("文件不是 PDF")
        if doc.needs_pass:
            raise ValueError("PDF 已加密")
        for page in doc:
            text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", page.get_text())
            text = " ".join(text.split())
            if text:
                yield page.number + 1, text


def chunks(pages):
    tokenizer, _ = text_backend()
    for page, text in pages:
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            verbose=False)["offset_mapping"]
        # Page-local windows keep citations exact; adjacent windows overlap 48 tokens.
        for start in range(0, len(offsets), 336):
            window = offsets[start:start + 384]
            yield page, text[window[0][0]:window[-1][1]]
            if start + 384 >= len(offsets):
                break


def save(con, path, kind, parts, vectors, stat):
    with con:
        con.execute("DELETE FROM files WHERE path=?", (str(path),))
        con.execute("INSERT INTO files VALUES(?,?,?,?)",
                    (str(path), kind, stat.st_size, stat.st_mtime_ns))
        con.executemany("INSERT INTO parts VALUES(?,?,?,?)",
                        [(str(path), pg, text, vec.astype('<f4').tobytes())
                         for (pg, text), vec in zip(parts, vectors, strict=True)])


def load_image(path):
    with Image.open(path) as im:
        im.thumbnail((1024, 1024))
        return ImageOps.exif_transpose(im).convert("RGB")


def index(con, root, kind):
    files = scan(root, kind)
    stored = {Path(p): (size, stamp) for p, size, stamp in con.execute(
        "SELECT path,size,modified FROM files WHERE kind=?", (kind,))}
    removed = [p for p in stored if p.is_relative_to(root) and not p.exists()]
    with con:
        con.executemany("DELETE FROM files WHERE path=?", [(str(p),) for p in removed])
    pending = []
    for path in files:
        st = path.stat()
        if stored.get(path) != (st.st_size, st.st_mtime_ns):
            pending.append((path, st))
    failed = 0
    batch = 12 if kind == "image" else 1
    for start in range(0, len(pending), batch):
        group = pending[start:start + batch]
        valid = []
        for p, st in group:
            try:
                if kind == "paper":
                    pages = list(pdf_pages(p))
                    if not pages:
                        raise ValueError("未提取到文字，请先对扫描件做 OCR")
                    valid.append((p, st, pages))
                else:
                    valid.append((p, st, load_image(p)))
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
                print(f"跳过 {p.name}：{exc}", file=sys.stderr)
                failed += 1
        if not valid:
            continue
        if kind == "paper":
            p, st, pages = valid[0]
            parts = list(chunks(pages))
            save(con, p, kind, parts, embed_text([s for _, s in parts]), st)
        else:
            vectors = embed_images([im for _, _, im in valid])
            for (p, st, _), vec in zip(valid, vectors):
                save(con, p, kind, [(None, "")], [vec], st)
        print(f"[{start+len(group)}/{len(pending)}] {group[-1][0].name}",
              file=sys.stderr, flush=True)
    return dict(total=len(files), indexed=len(pending)-failed, unchanged=len(files)-len(pending),
                removed=len(removed), failed=failed)


def search(con, kind, query, limit):
    rows = con.execute("""SELECT path,page,body,vec FROM parts JOIN files USING(path)
                          WHERE kind=? ORDER BY path,page""", (kind,)).fetchall()
    if not rows:
        return []
    vectors = np.stack([np.frombuffer(r[3], dtype="<f4") for r in rows])
    scores = (paper_scores(query, rows, vectors) if kind == "paper"
              else vectors @ embed_images(query=query)[0])
    hits, seen = [], set()
    for i in scores.argsort()[::-1]:
        path, page, text, _ = rows[i]
        if path in seen:
            continue
        seen.add(path)
        try:
            stat = Path(path).stat()
        except OSError:
            continue
        if not con.execute("SELECT 1 FROM files WHERE path=? AND size=? AND modified=?",
                           (path, stat.st_size, stat.st_mtime_ns)).fetchone():
            continue
        hit = {"path": path, "score": round(float(scores[i]), 5)}
        if page:
            hit.update(page=page, snippet=snippet(text, query))
        hits.append(hit)
        if len(hits) == limit:
            break
    return hits
