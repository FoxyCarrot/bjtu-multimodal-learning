"""Command-line entry for the local paper and image library."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from library.index import connect, index, search, stats
from library.organize import organize

DEFAULT_DB = Path(__file__).resolve().parent / ".cache" / "library.sqlite3"


def parser():
    cli = argparse.ArgumentParser(description="本地文献与图像管理助手")
    cli.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite 索引位置")
    commands = cli.add_subparsers(dest="command", required=True)
    status = commands.add_parser("stats", help="查看已索引文件、页数和片段数")
    status.add_argument("--json", action="store_true")
    for name, help_text in [
        ("index_papers", "递归导入 PDF"), ("index_images", "递归导入图片"),
        ("search_paper", "按内容检索论文"), ("search_image", "以文搜图"),
        ("add_paper", "分类并移动一篇论文"), ("organize_papers", "递归分类并移动论文")
    ]:
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("--json", action="store_true", help="以 JSON 输出结果")
        if name.startswith("search"):
            cmd.add_argument("query")
            cmd.add_argument("more", nargs="*", metavar="query", help="其他查询，共用已加载的模型")
            cmd.add_argument("--top-k", "-k", type=int, default=5)
            cmd.add_argument("--files-only", action="store_true", help="只列出匹配文件")
        else:
            cmd.add_argument("path", type=Path)
        if name in ("add_paper", "organize_papers"):
            cmd.add_argument("--topics", required=True, help="以逗号分隔的分类主题")
            cmd.add_argument("--output", type=Path, help="归档根目录，默认使用输入目录")
            cmd.add_argument("--dry-run", action="store_true", help="仅预览移动计划")
        if not name.startswith("index"):
            cmd.add_argument("--html", type=Path, help="额外生成可点击的本地 HTML 结果页")
    return cli


def run(args, db):
    cmd = args.command
    if cmd == "stats":
        result = stats(db)
        print(json.dumps(result) if args.json else
              "已索引 {papers} 篇论文，{pages} 页，{chunks} 个片段，{images} 张图片".format(**result))
        return 0
    if cmd.startswith("index"):
        kind = "paper" if cmd == "index_papers" else "image"
        result = index(db, args.path.expanduser().resolve(), kind)
        print(json.dumps(result) if args.json else
              "共 {total} 个文件，更新 {indexed}，未变 {unchanged}，清理 {removed}，失败 {failed}".format(**result))
        return int(result["failed"] > 0)

    is_search = cmd.startswith("search")
    if args.html and (args.html.suffix.lower() != ".html" or args.html.is_symlink()):
        raise ValueError("--html 请指定普通 .html 文件")
    if is_search:
        queries = [q.strip() for q in [args.query, *args.more]]
        if args.top_k <= 0 or not all(queries):
            raise ValueError("查询不能为空，--top-k 必须为正数")
        if args.html and args.more:
            raise ValueError("导出 HTML 时一次只支持一个查询")
        kind = "paper" if cmd == "search_paper" else "image"
        results = []
        for q in queries:
            rows = search(db, kind, q, args.top_k)
            if args.html:
                from library.view import render
                render(args, rows)
            if args.json:
                data = [r["path"] for r in rows] if args.files_only else rows
                results.append({"query": q, "results": data})
            else:
                if args.more:
                    print(f"【{q}】", file=sys.stderr if args.files_only else sys.stdout)
                print_rows(rows, True, args.files_only)
        if args.json:
            payload = results if args.more else results[0]["results"]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    path = args.path.expanduser()
    if path.is_symlink():
        raise ValueError("请指定实际路径，不通过符号链接移动文件")
    out = args.output.expanduser().resolve() if args.output else None
    rows = organize(db, path.resolve(), args.topics, cmd == "add_paper", out, args.dry_run)

    if args.html:
        from library.view import render
        render(args, rows)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print_rows(rows, False)
    return int(any("error" in row for row in rows))


def print_rows(rows, is_search, files_only=False):
    if not rows:
        print("暂无匹配文件，请先导入数据。" if is_search else "没有待整理的 PDF。", file=sys.stderr)
    else:
        for i, row in enumerate(rows, 1):
            if "error" in row:
                print(f"跳过 {row['source']}：{row['error']}", file=sys.stderr)
            elif is_search:
                if files_only:
                    print(row["path"])
                    continue
                page = f" | 第 {row['page']} 页" if "page" in row else ""
                print(f"{i}. {row['score']:.4f}{page} | {row['path']}")
                if "snippet" in row:
                    print("   " + row["snippet"])
            else:
                action = "预览" if row["preview"] else "已归档"
                print(f"{action} | {row['topic']} | {row['source']} → {row['target']}")


def main():
    args = parser().parse_args()
    try:
        with closing(connect(args.db.expanduser())) as db:
            return run(args, db)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"操作失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
