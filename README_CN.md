# 对齐与概念检验工具包

双方对同一个词可能有不同指向。新规则也可能在几个场景里看起来一致，却一起犯错。这个库把两类问题分别写成可运行的选问、检索和抽查模型。输入的错误率、工时及预算须由使用者标定。

用 Python 3.10 或更新版本安装本地 wheel。运行时依赖为 NumPy 和 SciPy。

```bash
python -m pip install dist/alignment_and_invention_kit-0.1.0-py3-none-any.whl
```

```python
from alignment_and_invention_kit import reference_design, concept_threshold
ref = reference_design(4, 2, 1, contract="unit")
print(round(ref.high.gold_per_check, 3), round(ref.high.gold_share_spent, 3))  # 0.4, 0.571
rule = concept_threshold(6, .90, .35, 7, 9, ordered=True)
print(round(rule.randomized_risk, 3))  # 0.533
```

## 沟通时怎样提问

- **分配名额**。`open_quota` 接受预付问题数、细问和宽问的命中率、目标落在常用范围外的概率或概率区间，以及同一保底行动在两种环境中的损失。输出按“假想全未命中”路径事前选择的宽问数、随机比例及最坏损失。三问算例中，随着细问可靠度升高，宽问数依次为 **3→2→1→0→1→2**。
- **给配对证据定价**。`paired_calibration` 假定同一对象的两次读数独立翻转。强制两问且单价相同时，缺少配对资料的最坏超额损失为 `(1−2δ)²/6`。δ 为 0.4 时仍有 1/150。单价不同须说明是一定问满（`fixed`）还是允许立即猜测交付（`optional`）。两次错误相关时，要另估联合信道。
- **处理没见过的词**。`soft_retrieve` 用 α 给已登记的备选对象分配非零质量，并把同一个登记原型的各项属性证据相乘，再按对象汇总。输入为按相同顺序排列的原型归属、名称命中、逐字段命中向量和正的背景概率。无剩余支持时返回弃答。未登记对象需要单独的新增操作。七巧板的 2,482 个歧义名称上，用同一批回放回答，首选命中率从 12.59% 升到 19.67%；新任务要重新标定背景及 α。

![宽问配额与配对资料的价格](assets/alignment_prices.png)

## 什么情况下值得查标准、推广新规则

|函数|读结果时要区分什么|
|---|---|
|`reference_design(k,price_ratio,p,contract=...,beta=...)`|K 个新场景，横比价=1，标准核查价=λ。p 是已知划分有误时“所有场景一起翻转”的概率上界。分别返回每目标查标准的概率、已查次数中的标准占比、实际花费中的标准占比。平手时查看 low 和 high 两个最优端点。|
|`concept_threshold(m,q_real,q_spurious,miss_loss,false_loss,ordered=True)`|先冻结候选，再测 m 次条件独立、命中率已标定的见证。比较只按个数的硬门槛、可利用出现顺序的确定性政策，以及恰在证据边界随机试用。六次核查时的最坏损失分别为 0.800、0.543、0.533。|
|`joint_deployment`|允许把检查资源集中在本来会推广的案例，用 LP 联合选择检查和部署。在四场景、标准贵一倍的例子里，联合方案损失为 3/8；先单独优化检出率、再统一决定部署得到 5/12。|

每目标至多一查、平均经费等于一次横比用 `unit`。更紧的共享预算用 `sparse`，需满足 β≤min(1,λ)，省略 β 时取此上界的一半。一般平均经费用 `average`。这三种都允许跨目标共享经费。若逐个目标设硬上限，需要重新检查哪种操作买得起。

`unit` 合同内令 L=max(1,λ)。超过临界值 `(2L−1)/(K−1+2L)`，最优对称设计将实际经费的 `2λ/(K−1+2λ)` 用于标准。同价、四场景时就是超过 20% 后用 40% 查标准。标准贵一倍，临界为 3/7，经费份额为 4/7，而在真正做过的检查中仍只占 2/5。临界点多种安排平手。稀预算下标准若不到半价，可能从一开始就值得一直用。

![标准检查的经费份额与概念推广风险](assets/invention_frontiers.png)

## 命令行和复验

```bash
alignment-invention quota 3 0.8 0.5 0.16 --inside-loss 0.75 --outside-loss 0.75
alignment-invention calibration .25 --contract optional --detail-cost .01 --wide-cost .03
alignment-invention reference 4 2 1 --contract unit
alignment-invention deployment 4 2 1 --beta 1
alignment-invention threshold 6 .9 .35 7 9 --ordered
python examples/paired_checks.py
```

`alignment-invention retrieve FILE.json` 读取含 `owners`、`name_matches`、`field_matches`、`background_probs` 和 `alpha` 的请求。JSON 中对象名用字符串，零质量的对数输出为 null。`python -B verify_toolkit.py` 会独立构建两次，对源码、已安装 wheel、命令行及示例做复验。开发依赖可随 `.[release]` 安装。

代码按 MIT 发布。对应论文：Chengyi Liang，*Alignment Without a Dictionary* v1.1（Paper 4，[https://doi.org/10.5281/zenodo.24850818](https://doi.org/10.5281/zenodo.24850818)），以及 *When to Invent a Concept* v1.1（Paper 5，[https://doi.org/10.5281/zenodo.24850828](https://doi.org/10.5281/zenodo.24850828)）。配套论文：*The Price of Diagnosis* v1.3（Paper 3，[https://doi.org/10.5281/zenodo.24850738](https://doi.org/10.5281/zenodo.24850738)）及 Paper 1（[https://doi.org/10.5281/zenodo.24460714](https://doi.org/10.5281/zenodo.24460714)）。[MIT 许可](LICENSE) · [English README](README.md) · [可运行示例](examples/paired_checks.py)
