# ttest.py 算法流程报告

## 概述

`ttest.py` 是一个 T 检验命令行工具，用户通过子命令 **手动指定** 检验类型。支持三种 t 检验：独立样本、配对样本、单样本。

---

## 算法流程图

```
                          +-------------------+
                          |  命令行参数解析     |
                          |  (argparse)        |
                          +--------+----------+
                                   |
                                   v
                     +-------------+-------------+
                     |  子命令路由 (cmd)          |
                     +-------------+-------------+
                    /              |              \
                   v               v               v
          +-----------+   +-----------+   +-----------+
          | cmd=ind   |   | cmd=pair  |   | cmd=1samp |
          +-----+-----+   +-----+-----+   +-----+-----+
                |                 |               |
                v                 v               v
     +----------+----------+     |               |
     | 数据来源?            |     |               |
     +----------+----------+     |               |
       /                \        |               |
      v                  v       v               v
  +-------+        +--------+  配对t检验     单样本t检验
  | CSV   |        | --a    |  scipy.ttest   scipy.ttest
  | 文件  |        | --b    |  _rel()        _1samp()
  +---+---+        +---+----+
      |                |
      v                v
  按 group-col   解析空格分隔
  分组列读取     的数字列表
      |                |
      +-------+--------+
              |
              v
    +------------------+
    | 独立样本 t 检验    |
    | scipy.ttest_ind() |
    +-------+----------+
            |
    +-------+--------+
    | equal_var?      |
    +----+--------+---+
        /              \
       v                v
   True               False
 Student's t        Welch's t
 df = n1+n2-2       Welch-Satterthwaite
                    近似自由度
```

---

## 模块结构

| 函数 | 功能 |
|------|------|
| `load_csv()` | 从 CSV 文件按分组列读取数据 |
| `print_result()` | 统一格式化输出 t 统计量、p 值、自由度和结论 |
| `independent_ttest(a, b, equal_var)` | 独立双样本 t 检验，equal_var=True 为 Student，False 为 Welch |
| `paired_ttest(a, b)` | 配对样本 t 检验 (scipy.ttest_rel) |
| `one_sample_ttest(data, popmean)` | 单样本 t 检验 (scipy.ttest_1samp) |
| `main()` | 命令行入口，子命令路由 |

---

## 检验类型选择（用户指定）

| 子命令 | 检验类型 | 公式 | scipy 函数 |
|--------|---------|------|-----------|
| `ind` (默认) | 独立样本 Student's t | `t = (x1 - x2) / (sp * sqrt(1/n1 + 1/n2))` | `ttest_ind(equal_var=True)` |
| `ind --welch` | Welch's t | `t = (x1 - x2) / sqrt(s1²/n1 + s2²/n2)` | `ttest_ind(equal_var=False)` |
| `pair` | 配对样本 t | `t = d_mean / (sd / sqrt(n))` | `ttest_rel()` |
| `1samp` | 单样本 t | `t = (x_mean - mu) / (s / sqrt(n))` | `ttest_1samp()` |

---

## 显著性判定

```
p < 0.001  →  *** (α=0.001 水平显著)
p < 0.01   →  **  (α=0.01 水平显著)
p < 0.05   →  *   (α=0.05 水平显著)
p >= 0.05  →  差异不显著
```
