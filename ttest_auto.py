"""
T检验工具 (自动判断版本) — 无需指定检验类型，根据数据特征自动选择合适的 t 检验。
用法示例:
  python ttest_auto.py --a 1 2 3 4 5 --b 2 3 4 5 6
  python ttest_auto.py --data 1 2 3 4 5 --mean 3
  python ttest_auto.py --file data.csv --group-col group --value-col score
  python ttest_auto.py --file data.csv --group-col group --value-col score --mean 100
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
        print(f"  自由度   : {df:.2f}" if isinstance(df, float) else f"  自由度   : {df}")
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


def detect_and_run_ttest(a, b=None, popmean=None):
    """
    根据数据自动判断应使用的 t 检验类型并执行。

    判断逻辑:
    1. 只有一组数据 + popmean → 单样本 t 检验
    2. 两组数据长度不同 → 独立样本，用 Levene 检验判断方差齐性
       - 方差齐 → Student's t 检验
       - 方差不齐 → Welch's t 检验
    3. 两组数据长度相同 → 先检验相关性
       - 显著相关 (|r|>0.3 且 p<0.05) → 配对 t 检验
       - 不相关 → 按独立样本处理 (同第2步)
    """
    if b is None:
        if popmean is None:
            sys.exit("错误: 单样本 t 检验需要 --mean 指定总体均值")
        _one_sample_ttest(a, popmean)
        return

    a, b = np.array(a, dtype=float), np.array(b, dtype=float)

    print("\n" + "="*50)
    print("  自动判断检验类型")
    print("="*50)
    print(f"  组 A: n={len(a)}, mean={a.mean():.4f}, sd={a.std(ddof=1):.4f}")
    print(f"  组 B: n={len(b)}, mean={b.mean():.4f}, sd={b.std(ddof=1):.4f}")

    if len(a) != len(b):
        print(f"  两组样本量不同 (nA={len(a)}, nB={len(b)}) → 独立样本")
        _decide_independent(a, b)
    else:
        r, r_p = stats.pearsonr(a, b)
        print(f"  两组样本量相同 (n={len(a)})")
        print(f"  Pearson 相关系数 r={r:.4f}, p={r_p:.4f}")
        if abs(r) > 0.3 and r_p < 0.05:
            print(f"  存在显著相关 → 配对样本 t 检验")
            _paired_ttest(a, b)
        else:
            print(f"  无显著相关 → 按独立样本处理")
            _decide_independent(a, b)


def _decide_independent(a, b):
    """Levene 检验判断方差齐性，选择 Student 或 Welch t 检验"""
    stat, p = stats.levene(a, b)
    print(f"  Levene 方差齐性检验: stat={stat:.4f}, p={p:.4f}")
    if p >= 0.05:
        print(f"  方差齐 (p>=0.05) → 使用 Student's t 检验")
        _independent_ttest(a, b, equal_var=True)
    else:
        print(f"  方差不齐 (p<0.05) → 使用 Welch's t 检验")
        _independent_ttest(a, b, equal_var=False)


def _independent_ttest(a, b, equal_var=True):
    t, p = stats.ttest_ind(a, b, equal_var=equal_var)
    name = "独立样本 t 检验 (Student)" if equal_var else "Welch t 检验 (不假设方差齐性)"
    if equal_var:
        df = len(a) + len(b) - 2
    else:
        df_num = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2
        df_den = ((a.var(ddof=1)/len(a))**2/(len(a)-1) +
                   (b.var(ddof=1)/len(b))**2/(len(b)-1))
        df = df_num / df_den
    print_result(name, t, p, df)


def _paired_ttest(a, b):
    t, p = stats.ttest_rel(a, b)
    diff = a - b
    print(f"  配对数量: n={len(a)}")
    print(f"  差值均值: {diff.mean():.4f}, 差值标准差: {diff.std(ddof=1):.4f}")
    print_result("配对样本 t 检验", t, p, len(a) - 1)


def _one_sample_ttest(data, popmean):
    data = np.array(data, dtype=float)
    t, p = stats.ttest_1samp(data, popmean)
    print(f"  样本数: n={len(data)}, mean={data.mean():.4f}, sd={data.std(ddof=1):.4f}")
    print(f"  总体均值 (H0): {popmean}")
    print_result("单样本 t 检验", t, p, len(data) - 1)


def parse_numbers(s):
    return [float(x) for x in s.split()]


def main():
    parser = argparse.ArgumentParser(
        description="T 检验工具 (自动判断版本) — 无需指定检验类型，自动选择合适的 t 检验"
    )
    parser.add_argument("--a", type=parse_numbers, help='组A数据，空格分隔，如 "1 2 3"')
    parser.add_argument("--b", type=parse_numbers, help='组B数据，空格分隔')
    parser.add_argument("--data", type=parse_numbers, help='单组样本数据，空格分隔 (单样本检验)')
    parser.add_argument("--mean", type=float, help='原假设总体均值 (单样本检验时使用)')
    parser.add_argument("--file", help="CSV 文件路径")
    parser.add_argument("--group-col", help="CSV 中分组列名")
    parser.add_argument("--value-col", help="CSV 中数值列名")
    parser.add_argument("--sep", default=",", help="CSV 分隔符，默认逗号")

    args = parser.parse_args()

    if not any([args.a, args.data, args.file]):
        sys.exit("错误: 请提供数据。使用 --a/--b、--data 或 --file 指定数据源。")

    if args.file:
        if not args.group_col or not args.value_col:
            sys.exit("错误: CSV 输入需要 --group-col 和 --value-col")
        groups = load_csv(args.file, args.group_col, args.value_col, args.sep)
        keys = list(groups.keys())

        if len(keys) == 1:
            if args.mean is None:
                sys.exit(f"错误: 仅找到 1 个分组 '{keys[0]}'，需使用 --mean 指定总体均值进行单样本 t 检验")
            print(f"从 CSV 加载: 组 '{keys[0]}' (n={len(groups[keys[0]])})")
            a = groups[keys[0]]
            detect_and_run_ttest(a, b=None, popmean=args.mean)

        elif len(keys) >= 2:
            a, b = groups[keys[0]], groups[keys[1]]
            print(f"从 CSV 加载: 组 '{keys[0]}' (n={len(a)}), 组 '{keys[1]}' (n={len(b)})")
            if len(keys) > 2:
                print(f"注意: CSV 中有 {len(keys)} 个分组，仅使用前 2 个: '{keys[0]}', '{keys[1]}'")
            detect_and_run_ttest(a, b)

        else:
            sys.exit(f"错误: CSV 中未找到有效分组")

    elif args.a and args.b:
        detect_and_run_ttest(args.a, args.b)

    elif args.data:
        detect_and_run_ttest(args.data, b=None, popmean=args.mean)

    elif args.a and args.mean is not None:
        detect_and_run_ttest(args.a, b=None, popmean=args.mean)

    else:
        sys.exit("错误: 数据参数组合不完整。请使用 --a --b (双样本) 或 --data --mean (单样本)")


if __name__ == "__main__":
    main()
