"""按文件名核对复现结果，只依赖 Python 标准库。"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def labels(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["filename", "true_label"]:
            raise ValueError(f"{path} 应包含 filename 和 true_label 两列")
        result = {}
        for row in reader:
            name, label = row["filename"], row["true_label"]
            if not name or not label or None in row or name in result:
                raise ValueError(f"{path} 第 {reader.line_num} 行缺失字段、列数异常或文件名重复")
            result[name] = label
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, nargs="?", default=ROOT / "runs/noisy_labels.csv")
    args = parser.parse_args()
    try:
        reference = labels(ROOT / "noisy_labels.csv")
        actual = labels(args.result)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    shared = reference.keys() & actual.keys()
    changed = sorted(n for n in shared if reference[n] != actual[n])
    print(f"提交清单 {len(reference)} 条，复现 {len(actual)} 条，"
          f"文件名相同 {len(shared)} 条，其中标签相同 {len(shared) - len(changed)} 条。")
    for name in sorted(reference.keys() - actual.keys()):
        print(f"缺少 {name}")
    for name in sorted(actual.keys() - reference.keys()):
        print(f"新增 {name}")
    for name in changed:
        print(f"{name} 提交值 {reference[name]}，复现值 {actual[name]}")
    return int(reference != actual or len(reference) != 50)


if __name__ == "__main__":
    raise SystemExit(main())
