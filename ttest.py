"""
T检验工具 — 支持独立样本、配对样本、单样本三种 t 检验。
用法示例:
  python ttest.py ind --file data.csv --group-col group --value-col score
  python ttest.py ind --a 1 2 3 --b 4 5 6
  python ttest.py pair --a 1 2 3 --b 1.5 2.5 3.5
  python ttest.py 1samp --data 1 2 3 --mean 2.5
"""

import argparse
import csv
import sys
import numpy as np
from scipy import stats


def load_csv(filepath, group_col, value_col, sep=","):
    groups = {}
    with open(filepath, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=sep):
            key = row[group_col]
            val = float(row[value_col])
            groups.setdefault(key, []).append(val)
    return groups


def print_result(name, statistic, pvalue, df=None):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  t 统计量 : {statistic:.6f}")
    print(f"  p 值     : {pvalue:.6f}")
    if df is not None:
        print(f"  自由度   : {df}")
    print(f"{'='*50}")

    if pvalue < 0.001:
        print("  结论: 在 α=0.001 水平上差异显著 (***)")
    elif pvalue < 0.01:
        print("  结论: 在 α=0.01 水平上差异显著 (**)")
    elif pvalue < 0.05:
        print("  结论: 在 α=0.05 水平上差异显著 (*)")
    else:
        print("  结论: 差异不显著 (p >= 0.05)")
    print()


def independent_ttest(a, b, equal_var=True):
    """独立样本 t 检验 (Welch's t-test when equal_var=False)"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    t, p = stats.ttest_ind(a, b, equal_var=equal_var)
    name = "独立样本 t 检验" if equal_var else "Welch t 检验 (不假设方差齐性)"
    df = len(a) + len(b) - 2 if equal_var else None
    print(f"  组 A: n={len(a)}, mean={a.mean():.4f}, sd={a.std(ddof=1):.4f}")
    print(f"  组 B: n={len(b)}, mean={b.mean():.4f}, sd={b.std(ddof=1):.4f}")
    if not equal_var:
        df_num = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2
        df_den = ((a.var(ddof=1)/len(a))**2/(len(a)-1) +
                  (b.var(ddof=1)/len(b))**2/(len(b)-1))
        df = df_num / df_den
        print(f"  Welch 近似自由度: {df:.2f}")
    print_result(name, t, p, df)


def paired_ttest(a, b):
    """配对样本 t 检验"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    if len(a) != len(b):
        sys.exit("错误: 配对样本的两组数据长度必须相等")
    t, p = stats.ttest_rel(a, b)
    diff = a - b
    print(f"  配对数量: n={len(a)}")
    print(f"  差值均值: {diff.mean():.4f}, 差值标准差: {diff.std(ddof=1):.4f}")
    print_result("配对样本 t 检验", t, p, len(a) - 1)


def one_sample_ttest(data, popmean):
    """单样本 t 检验"""
    data = np.array(data, dtype=float)
    t, p = stats.ttest_1samp(data, popmean)
    print(f"  样本数: n={len(data)}, mean={data.mean():.4f}, sd={data.std(ddof=1):.4f}")
    print(f"  总体均值 (H0): {popmean}")
    print_result("单样本 t 检验", t, p, len(data) - 1)


def parse_numbers(s):
    return [float(x) for x in s.split()]


def main():
    parser = argparse.ArgumentParser(description="T 检验工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 独立样本
    p_ind = sub.add_parser("ind", help="独立样本 t 检验")
    p_ind.add_argument("--a", type=parse_numbers, help='组A数据，空格分隔，如 "1 2 3"')
    p_ind.add_argument("--b", type=parse_numbers, help='组B数据，空格分隔')
    p_ind.add_argument("--file", help="CSV 文件路径")
    p_ind.add_argument("--group-col", help="CSV 中分组列名")
    p_ind.add_argument("--value-col", help="CSV 中数值列名")
    p_ind.add_argument("--sep", default=",", help="CSV 分隔符，默认逗号")
    p_ind.add_argument("--welch", action="store_true", help="使用 Welch t 检验")

    # 配对样本
    p_pair = sub.add_parser("pair", help="配对样本 t 检验")
    p_pair.add_argument("--a", type=parse_numbers, required=True, help='组A数据')
    p_pair.add_argument("--b", type=parse_numbers, required=True, help='组B数据')

    # 单样本
    p_one = sub.add_parser("1samp", help="单样本 t 检验")
    p_one.add_argument("--data", type=parse_numbers, required=True, help='样本数据')
    p_one.add_argument("--mean", type=float, required=True, help='原假设总体均值')

    args = parser.parse_args()

    if args.cmd == "ind":
        if args.file:
            groups = load_csv(args.file, args.group_col, args.value_col, args.sep)
            keys = list(groups.keys())
            if len(keys) < 2:
                sys.exit(f"错误: CSV 中至少需要 2 个分组，实际找到 {len(keys)} 个: {keys}")
            a, b = groups[keys[0]], groups[keys[1]]
            print(f"从 CSV 加载: 组 '{keys[0]}' (n={len(a)}), 组 '{keys[1]}' (n={len(b)})")
        elif args.a and args.b:
            a, b = args.a, args.b
        else:
            sys.exit("错误: 请通过 --a/--b 提供数据，或通过 --file 指定 CSV 文件")
        independent_ttest(a, b, equal_var=not args.welch)

    elif args.cmd == "pair":
        paired_ttest(args.a, args.b)

    elif args.cmd == "1samp":
        one_sample_ttest(args.data, args.mean)


if __name__ == "__main__":
    main()
