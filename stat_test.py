"""
综合统计检验工具 — 自动判断并使用 Z / t / 卡方 / F 检验。
无需指定检验类型，根据用户提供的数据自动选择合适的检验方法。

用法示例:
  python stat_test.py --a 1 2 3 --b 4 5 6
  python stat_test.py --a 1 2 3 --b 4 5 6 --compare-var
  python stat_test.py --a 1 2 3 --b 4 5 6 --c 2 3 4
  python stat_test.py --data 100 102 98 --popmean 100 --popstd 2
  python stat_test.py --observed 20 30 25 25 --expected 25 25 25 25
  python stat_test.py --file data.csv --group-col group --value-col score
"""

import argparse
import csv
import sys
import numpy as np
from scipy import stats


# ============================================================
# 通用输出
# ============================================================

def print_header(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def print_result(name, statistic, pvalue, df=None):
    print(f"  检验方法   : {name}")
    print(f"  统计量     : {statistic:.6f}")
    print(f"  p 值       : {pvalue:.6f}")
    if df is not None:
        print(f"  自由度      : {df:.2f}" if isinstance(df, float) else f"  自由度      : {df}")
    print(f"{'='*55}")

    if pvalue < 0.001:
        print("  结论: 在 α=0.001 水平上差异显著 (***)")
    elif pvalue < 0.01:
        print("  结论: 在 α=0.01 水平上差异显著 (**)")
    elif pvalue < 0.05:
        print("  结论: 在 α=0.05 水平上差异显著 (*)")
    else:
        print("  结论: 差异不显著 (p >= 0.05)")
    print()


# ============================================================
# Z 检验
# ============================================================

def z_test_one_sample(data, popmean, popstd):
    """单样本 Z 检验：样本均值 vs 已知总体均值（总体标准差已知）"""
    data = np.array(data, dtype=float)
    n = len(data)
    se = popstd / np.sqrt(n)
    z = (np.mean(data) - popmean) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    print(f"  样本数: n={n}, mean={data.mean():.4f}, sd={data.std(ddof=1):.4f}")
    print(f"  总体均值 (H0): {popmean}, 总体标准差: {popstd}")
    print_result("单样本 Z 检验", z, p)


def z_test_two_sample(a, b, popstd_a, popstd_b):
    """独立双样本 Z 检验（总体标准差已知）"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    n1, n2 = len(a), len(b)
    se = np.sqrt(popstd_a**2 / n1 + popstd_b**2 / n2)
    z = (np.mean(a) - np.mean(b)) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    print(f"  组 A: n={n1}, mean={a.mean():.4f}, σ={popstd_a}")
    print(f"  组 B: n={n2}, mean={b.mean():.4f}, σ={popstd_b}")
    print_result("独立双样本 Z 检验", z, p)


# ============================================================
# t 检验 (从 ttest_auto.py 移植)
# ============================================================

def t_test_one_sample(data, popmean):
    data = np.array(data, dtype=float)
    t, p = stats.ttest_1samp(data, popmean)
    print(f"  样本数: n={len(data)}, mean={data.mean():.4f}, sd={data.std(ddof=1):.4f}")
    print(f"  总体均值 (H0): {popmean}")
    print_result("单样本 t 检验", t, p, len(data) - 1)


def t_test_independent(a, b, equal_var=True):
    t, p = stats.ttest_ind(a, b, equal_var=equal_var)
    name = "独立样本 t 检验 (Student)" if equal_var else "Welch t 检验 (不假设方差齐性)"
    print(f"  组 A: n={len(a)}, mean={a.mean():.4f}, sd={a.std(ddof=1):.4f}")
    print(f"  组 B: n={len(b)}, mean={b.mean():.4f}, sd={b.std(ddof=1):.4f}")
    if equal_var:
        df = len(a) + len(b) - 2
    else:
        df_num = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2
        df_den = ((a.var(ddof=1)/len(a))**2/(len(a)-1) +
                   (b.var(ddof=1)/len(b))**2/(len(b)-1))
        df = df_num / df_den
    print_result(name, t, p, df)


def t_test_paired(a, b):
    t, p = stats.ttest_rel(a, b)
    diff = a - b
    print(f"  配对数量: n={len(a)}")
    print(f"  差值均值: {diff.mean():.4f}, 差值标准差: {diff.std(ddof=1):.4f}")
    print_result("配对样本 t 检验", t, p, len(a) - 1)


# ============================================================
# 卡方检验
# ============================================================

def chi2_goodness_of_fit(observed, expected=None):
    """
    卡方拟合优度检验。
    若未提供 expected，则按均匀分布计算期望频数。
    """
    observed = np.array(observed, dtype=float)
    if expected is None:
        expected = np.full_like(observed, observed.sum() / len(observed))
    else:
        expected = np.array(expected, dtype=float)

    if len(observed) != len(expected):
        sys.exit(f"错误: 观测值与期望值长度不一致 ({len(observed)} vs {len(expected)})")
    if np.any(expected < 5):
        print("  警告: 部分期望频数 < 5，卡方近似可能不可靠")

    chisq, p = stats.chisquare(f_obs=observed, f_exp=expected)
    df = len(observed) - 1
    print(f"  观测频数: {observed.tolist()}")
    print(f"  期望频数: {expected.tolist()}")
    print_result("卡方拟合优度检验", chisq, p, df)


def chi2_independence(table):
    """
    卡方独立性检验（列联表）。
    table: 二维列表，如 [[10,20],[15,25]] 表示 2×2 列联表
    """
    table = np.array(table, dtype=float)
    chisq, p, dof, expected = stats.chi2_contingency(table)
    n_rows, n_cols = table.shape
    print(f"  列联表 ({n_rows}×{n_cols}):")
    for i, row in enumerate(table):
        print(f"    第{i+1}行: {row.tolist()}")
    print(f"  期望频数:")
    for i, row in enumerate(expected):
        print(f"    第{i+1}行: {[f'{x:.2f}' for x in row]}")
    if np.any(expected < 5):
        print("  警告: 部分期望频数 < 5，卡方近似可能不可靠")
    print_result("卡方独立性检验", chisq, p, dof)


# ============================================================
# F 检验
# ============================================================

def f_test_variance(a, b):
    """F 检验：比较两个总体的方差"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    # F = 较大方差 / 较小方差，进行双尾检验
    if var_a >= var_b:
        f_stat = var_a / var_b
        dfn, dfd = len(a) - 1, len(b) - 1
    else:
        f_stat = var_b / var_a
        dfn, dfd = len(b) - 1, len(a) - 1
    p = 2 * (1 - stats.f.cdf(f_stat, dfn, dfd))
    if p > 1:
        p = 2 * stats.f.cdf(f_stat, dfn, dfd)  # 修正极端情况
    print(f"  组 A: n={len(a)}, var={var_a:.4f}, sd={np.sqrt(var_a):.4f}")
    print(f"  组 B: n={len(b)}, var={var_b:.4f}, sd={np.sqrt(var_b):.4f}")
    print(f"  H0: 两组方差相等")
    print_result("F 检验 (方差比较)", f_stat, p, f"({dfn}, {dfd})")


def f_test_anova(*groups):
    """单因素方差分析 (One-way ANOVA)"""
    groups = [np.array(g, dtype=float) for g in groups]
    f_stat, p = stats.f_oneway(*groups)
    k = len(groups)
    N = sum(len(g) for g in groups)
    df_between = k - 1
    df_within = N - k
    for i, g in enumerate(groups):
        print(f"  组 {chr(65+i)}: n={len(g)}, mean={g.mean():.4f}, sd={g.std(ddof=1):.4f}")
    print(f"  组数: {k}, 总样本量: {N}")
    print(f"  H0: 所有组的均值相等")
    print_result("单因素方差分析 (ANOVA)", f_stat, p, f"({df_between}, {df_within})")


# ============================================================
# 核心：自动判断检验类型
# ============================================================

def auto_detect_and_run(groups, popmean=None, popstd=None, compare_var=False):
    """
    根据数据特征自动选择检验方法。

    判断逻辑:
      - 有 popstd → Z 检验
      - compare_var 且 2 组 → F 检验 (方差比较)
      - 3 组及以上 → F 检验 (ANOVA)
      - 2 组 → t 检验 (自动区分配对/独立/Welch)
      - 1 组 + popmean → t 检验
    """
    print_header("自动判断检验类型")

    k = len(groups)
    print(f"  数据: {k} 组连续数据")

    # ---- Z 检验: 总体标准差已知 ----
    if popstd is not None:
        if k == 1:
            if popmean is None:
                sys.exit("错误: 单样本 Z 检验需要 --popmean")
            print(f"  总体标准差已知 → 单样本 Z 检验")
            z_test_one_sample(groups[0], popmean, popstd)
        elif k == 2:
            if isinstance(popstd, (list, tuple)):
                print(f"  总体标准差已知 → 独立双样本 Z 检验")
                z_test_two_sample(groups[0], groups[1], popstd[0], popstd[1])
            else:
                print(f"  总体标准差已知 → 独立双样本 Z 检验")
                z_test_two_sample(groups[0], groups[1], popstd, popstd)
        else:
            sys.exit("错误: Z 检验仅支持 1 组或 2 组数据")
        return

    # ---- F 检验: 方差比较 ----
    if compare_var:
        if k == 2:
            print(f"  用户指定比较方差 → F 检验 (方差比较)")
            f_test_variance(groups[0], groups[1])
        else:
            sys.exit("错误: 方差比较 F 检验需要恰好 2 组数据")
        return

    # ---- 3 组及以上 → ANOVA ----
    if k >= 3:
        print(f"  检测到 {k} 组数据 → 单因素 ANOVA (F 检验)")
        f_test_anova(*groups)
        return

    # ---- 1 组: 单样本 t 检验 ----
    if k == 1:
        if popmean is None:
            sys.exit("错误: 单样本检验需要 --popmean 指定总体均值")
        print(f"  单组数据 + popmean={popmean} → 单样本 t 检验")
        t_test_one_sample(groups[0], popmean)
        return

    # ---- 2 组: 自动区分配对/独立/Welch ----
    a, b = groups[0], groups[1]
    print(f"\n  组 A: n={len(a)}, mean={a.mean():.4f}, sd={a.std(ddof=1):.4f}")
    print(f"  组 B: n={len(b)}, mean={b.mean():.4f}, sd={b.std(ddof=1):.4f}")

    if len(a) != len(b):
        print(f"  样本量不同 → 独立样本")
        _decide_independent_or_welch(a, b)
    else:
        r, r_p = stats.pearsonr(a, b)
        print(f"  样本量相同 (n={len(a)})")
        print(f"  Pearson r={r:.4f}, p={r_p:.4f}")
        if abs(r) > 0.3 and r_p < 0.05:
            print(f"  存在显著相关 → 配对样本 t 检验")
            t_test_paired(a, b)
        else:
            print(f"  无显著相关 → 按独立样本处理")
            _decide_independent_or_welch(a, b)


def _decide_independent_or_welch(a, b):
    """Levene 检验 → Student 或 Welch t 检验"""
    stat, p = stats.levene(a, b)
    print(f"  Levene 方差齐性检验: stat={stat:.4f}, p={p:.4f}")
    if p >= 0.05:
        print(f"  方差齐 → Student's t 检验")
        t_test_independent(a, b, equal_var=True)
    else:
        print(f"  方差不齐 → Welch's t 检验")
        t_test_independent(a, b, equal_var=False)


# ============================================================
# 卡方检验入口
# ============================================================

def run_chi2(observed, expected=None, contingency=None):
    """
    卡方检验入口：根据输入格式自动选择拟合优度或独立性检验。
    """
    print_header("自动判断检验类型")

    if contingency is not None:
        table = np.array(contingency, dtype=float)
        print(f"  数据: 列联表 ({table.shape[0]}×{table.shape[1]}) → 卡方独立性检验")
        chi2_independence(contingency)
        return

    if observed is not None:
        obs = np.array(observed, dtype=float)
        if expected is not None:
            exp = np.array(expected, dtype=float)
            print(f"  数据: 观测频数 + 期望频数 → 卡方拟合优度检验")
        else:
            exp = None
            print(f"  数据: 观测频数 (无期望值，默认均匀分布) → 卡方拟合优度检验")
        chi2_goodness_of_fit(obs, exp)
        return


# ============================================================
# 工具函数 & CSV
# ============================================================

def parse_numbers(s):
    return [float(x) for x in s.split()]


def parse_numbers_or_str(s):
    """解析数字列表，若 --popstd 传了两个值则返回列表"""
    parts = s.split()
    if len(parts) == 1:
        return float(parts[0])
    return [float(x) for x in parts]


def load_csv(filepath, group_col, value_col, sep=","):
    groups = {}
    with open(filepath, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=sep):
            key = row[group_col]
            val = float(row[value_col])
            groups.setdefault(key, []).append(val)
    return groups


# ============================================================
# 命令行入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="综合统计检验工具 — 自动判断 Z / t / 卡方 / F 检验"
    )

    # 连续数据输入
    parser.add_argument("--a", type=parse_numbers, help='组A数据，空格分隔')
    parser.add_argument("--b", type=parse_numbers, help='组B数据，空格分隔')
    parser.add_argument("--c", type=parse_numbers, help='组C数据 (3组以上使用ANOVA)')
    parser.add_argument("--d", type=parse_numbers, help='组D数据')
    parser.add_argument("--data", type=parse_numbers, help='单组样本数据 (与 --a 等价)')
    parser.add_argument("--popmean", type=float, help='原假设总体均值')
    parser.add_argument("--popstd", type=parse_numbers_or_str,
                        help='已知总体标准差。1个值=单样本Z检验, 2个值(空格分隔)=双样本Z检验')

    # 卡方检验输入
    parser.add_argument("--observed", type=parse_numbers,
                        help='观测频数，空格分隔 (卡方检验)')
    parser.add_argument("--expected", type=parse_numbers,
                        help='期望频数，空格分隔 (卡方拟合优度检验)')
    parser.add_argument("--contingency", type=parse_numbers, action="append",
                        help='列联表的一行，可多次使用 (卡方独立性检验)')

    # 其他选项
    parser.add_argument("--compare-var", action="store_true",
                        help='强制进行 F 检验比较两组方差')
    parser.add_argument("--file", help="CSV 文件路径")
    parser.add_argument("--group-col", help="CSV 中分组列名")
    parser.add_argument("--value-col", help="CSV 中数值列名")
    parser.add_argument("--sep", default=",", help="CSV 分隔符，默认逗号")

    args = parser.parse_args()

    # ================================================================
    # 分支1: 卡方检验 (观测频数 或 列联表)
    # ================================================================
    if args.observed or args.contingency:
        run_chi2(observed=args.observed, expected=args.expected,
                 contingency=args.contingency)
        return

    # ================================================================
    # 分支2: CSV 文件输入
    # ================================================================
    if args.file:
        if not args.group_col or not args.value_col:
            sys.exit("错误: CSV 输入需要 --group-col 和 --value-col")
        groups_dict = load_csv(args.file, args.group_col, args.value_col, args.sep)
        keys = list(groups_dict.keys())
        if len(keys) == 0:
            sys.exit("错误: CSV 中未找到有效分组")
        groups = [np.array(groups_dict[k]) for k in keys]
        print(f"从 CSV 加载 {len(groups)} 个分组: {keys}")
        for k in keys:
            print(f"  '{k}': n={len(groups_dict[k])}, "
                  f"mean={np.mean(groups_dict[k]):.4f}")
        auto_detect_and_run(groups, popmean=args.popmean,
                           popstd=args.popstd, compare_var=args.compare_var)
        return

    # ================================================================
    # 分支3: 命令行直接输入
    # ================================================================
    groups = []
    if args.a or args.data:
        groups.append(np.array(args.a or args.data, dtype=float))
    if args.b:
        groups.append(np.array(args.b, dtype=float))
    if args.c:
        groups.append(np.array(args.c, dtype=float))
    if args.d:
        groups.append(np.array(args.d, dtype=float))

    if not groups:
        sys.exit(
            "错误: 请提供数据。\n"
            "  连续数据: --a/--b/--c/--d 或 --data\n"
            "  频数数据: --observed [--expected]\n"
            "  列联表:   --contingency 行1 --contingency 行2\n"
            "  CSV文件:  --file --group-col --value-col"
        )

    auto_detect_and_run(groups, popmean=args.popmean,
                        popstd=args.popstd, compare_var=args.compare_var)


if __name__ == "__main__":
    main()
