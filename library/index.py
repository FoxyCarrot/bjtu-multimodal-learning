"""Persistent, file-level incremental indexing and exact cosine search."""
from pathlib import Path
import heapq
import re
import sqlite3
import sys

import numpy as np
from PIL import Image, ImageOps
from .ranking import FULL_TERMS, prepare_passage, prepare_query, snippet, term_bonus
from .encoders import embed_images, embed_text, text_backend

SEARCH_BATCH = 256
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
            page INTEGER, body TEXT, vec BLOB, folded TEXT, penalty REAL);
        CREATE INDEX IF NOT EXISTS parts_by_path ON parts(path);
    """)
    if "folded" not in {r[1] for r in con.execute("PRAGMA table_info(parts)")}:
        # Existing embeddings remain valid. Backfill the cached lexical features
        # in one transaction so interrupted upgrades can be retried safely.
        with con:
            con.execute("BEGIN IMMEDIATE")
            con.execute("ALTER TABLE parts ADD COLUMN folded TEXT")
            con.execute("ALTER TABLE parts ADD COLUMN penalty REAL")
            last = 0
            while True:
                rows = con.execute(
                    "SELECT rowid,body FROM parts WHERE rowid>? AND page IS NOT NULL "
                    "ORDER BY rowid LIMIT 256", (last,)).fetchall()
                if not rows:
                    break
                con.executemany("UPDATE parts SET folded=?,penalty=? WHERE rowid=?",
                                [(*prepare_passage(body), i) for i, body in rows])
                last = rows[-1][0]
    return con


def stats(con):
    counts = dict(con.execute("SELECT kind,count(*) FROM files GROUP BY kind"))
    pages, chunks = con.execute("""
        SELECT count(*),coalesce(sum(n),0) FROM (
            SELECT count(*) AS n FROM parts WHERE page IS NOT NULL GROUP BY path,page
        )""").fetchone()
    return dict(papers=counts.get("paper", 0), images=counts.get("image", 0),
                pages=pages, chunks=chunks)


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
        records = []
        for (page, body), vec in zip(parts, vectors, strict=True):
            features = prepare_passage(body) if page is not None else (None, None)
            records.append((str(path), page, body, vec.astype("<f4").tobytes(), *features))
        con.executemany("INSERT INTO parts(path,page,body,vec,folded,penalty) "
                        "VALUES(?,?,?,?,?,?)", records)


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


def search(con, kind, query, limit, *, terms=FULL_TERMS):
    cursor = con.execute("""
        SELECT parts.rowid,path,folded,penalty,vec,size,modified
        FROM parts JOIN files USING(path) WHERE kind=?
        ORDER BY path,page,parts.rowid""", (kind,))
    batch = cursor.fetchmany(SEARCH_BATCH)
    if not batch:
        return []
    if kind == "paper":
        query_vector, patterns = prepare_query(query, terms)
    else:
        query_vector = embed_images(query=query)[0]

    # Keep the first and the best score across batch boundaries. Only fetch
    # original text for the returned hits, never for every passage in memory.
    best = {}
    previous = None
    while batch:
        vectors = np.stack([np.frombuffer(r[4], dtype="<f4") for r in batch])
        for row, dense in zip(batch, vectors @ query_vector):
            rowid, path, body, penalty, _, size, modified = row
            score = float(dense)
            if kind == "paper":
                score += term_bonus(body, patterns) - penalty
                if path != previous:
                    first = score
                score = 0.8 * score + 0.2 * first
            previous = path
            if path not in best or score > best[path][0]:
                best[path] = score, rowid, size, modified
        batch = cursor.fetchmany(SEARCH_BATCH)

    def current_files():
        for path, (score, rowid, size, modified) in best.items():
            try:
                stat = Path(path).stat()
            except OSError:
                continue
            if (stat.st_size, stat.st_mtime_ns) == (size, modified):
                yield score, path, rowid

    hits = []
    for score, path, rowid in heapq.nlargest(limit, current_files()):
        hit = {"path": path, "score": round(score, 5)}
        if kind == "paper":
            part = con.execute("SELECT page,body FROM parts WHERE rowid=? AND path=?",
                               (rowid, path)).fetchone()
            if part is None:  # A concurrent archive operation moved the file.
                continue
            page, text = part
            hit.update(page=page, snippet=snippet(text, query, terms=terms))
        hits.append(hit)
    return hits
