"""Static, offline result pages. No document data is sent to a web service."""
from html import escape
import os
from pathlib import Path
from urllib.parse import quote


def render(args, rows):
    target = args.html.expanduser().resolve()
    target.parent.mkdir(exist_ok=True, parents=True)

    def link(path):
        try:
            return quote(Path(os.path.relpath(path, target.parent)).as_posix(), safe="/")
        except ValueError:  # Different Windows drive
            return Path(path).as_uri()

    mode = args.command
    if mode.startswith("search"):
        title = escape(args.query)
        kind, model = ("以文搜图", "Chinese-CLIP") if mode == "search_image" else (
            "论文检索", "Multilingual E5")
        label = f"前 {len(rows)} 条结果"
    else:
        title = "论文归档预览" if args.dry_run else "论文归档结果"
        kind, model = "主题分类", "Multilingual E5"
        label = f"{len(rows)} 篇论文"
    cards = []
    for rank, row in enumerate(rows, 1):
        if "error" in row:
            cards.append(f"<article>{escape(Path(row['source']).name)} · {escape(row['error'])}</article>")
            continue
        score = f"{row['score']:.4f}"
        if mode.startswith("search"):
            url = link(row["path"])
            name = escape(Path(row["path"]).name)
            if mode == "search_image":
                content = (f'<img src="{url}" alt="{name}"><div class="line">'
                           f'<b>{rank:02}</b>{name}<span>{score}</span></div>')
            else:
                url += f"#page={row['page']}"
                content = (f'<div class="line"><b>{rank:02}</b>第 {row["page"]} 页'
                           f'<span>综合得分　{score}</span></div><h2>{name}</h2>'
                           f'<p>{escape(row["snippet"])}</p>')
        else:
            url = link(row["source"] if row["preview"] else row["target"])
            name = escape(Path(row["target"]).name)
            content = (f'<div class="line"><b class="topic">{escape(row["topic"])}</b>'
                       f'{name}<span>{score}</span></div>')
        cards.append(f'<a href="{url}">{content}</a>')

    style = (Path(__file__).parent / "style.css").read_text(encoding="utf8")
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 本地资料库</title><style>{style}</style>
<header><strong>本地资料库</strong><i>/</i>{kind}<span>{model}</span></header>
<main><section><h1>{title}</h1><small>{label}</small></section>
<div class="{mode}">{''.join(cards) or '暂无结果'}</div></main></html>"""
    target.write_text(page, encoding="utf8")
