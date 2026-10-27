# g-xTB 原生 P 能量面与 ωB97M-V 自洽响应：结构性差异及 LiH 受控实验

日期：2026-10-23；研究范围：q-vSZP 原生 5 AO（4 个占据—虚轨道响应）、
def2-TZVP 父空间 20 AO、单重态 LiH，在 3.0235618、3.4015070 Bohr
两个几何下的价电子问题。原生 2 价电子，父空间 4 电子、Li 1s。
参考采用 ωB97M-V/def2-TZVP、grid XC2/NLC1；
所有针对数据的比较依赖已存活的当前 Rust fixed-density Fock 桥接、
SCF 对照与严格的能量/导数验证。保留 ±50 meV 研发筛选，
生产能量、Hamiltonian、默认参数不改。

## g-xTB 的重要物理近似

原始 g-xTB 论文 (Froitzheim et al., ChemRxiv 2025,
DOI 10.26434/chemrxiv-2025-bjxvt) 的主要模型：
- 选定原子参考密度，按原子/壳层将密度涨落映射为 Mulliken q，
  对局域 XC 作截至四阶的密度涨落展开；
- 对完整半局域短程 XC 泛函没有显式密度格点求值，
  相关效应通过 EHT/ACP/TB/交换/参数的相互补偿纳入；
- 采用 Mulliken-approximated range-separated Fock exchange 和
  onsite correction，连续四中心轨道乘积被近似；
- 电荷/CN 适配的 q-vSZP、EHT 的双原子框架重叠缩放、
  Gaussian-projector ACP 对缺失的极化与成键结构近似。
- 长程 VV10 换成 revD4。

具体 Rust owner：
`crates/tb/src/xtb/gxtb/model.rs`：
`fixed_density_electronic_component_set_from_wavefunction_pre_scf_state`
合计 `eeht`, `eacp`, `e1-e4`, `eaes`, `ekfock`；
`fixed_density_shell_tb_components_from_wavefunction_pre_scf_state`
构造 qsh/qat 响应，尤其 TB1 offsite 固定参考收入 TB2 owner；
`fixed_density_exchange_components_from_wavefunction_pre_scf_state`
将 MFX/OFX 概念合入唯一 runtime `ekfock` owner。
`crates/tb/src/xtb/gxtb/exchange/mulliken.rs`, `onsite.rs`,
`dense_fock.rs` 表示近似交换与 onsite 修正。
`exchange/mod.rs` 原生 `alpha=0.15`, `omega=0.2 bohr^-1`；
PySCF `rsh_and_hybrid_coeff("wb97m_v")` 返回
`omega=0.3`, `LR HF fraction=1.0`, `SR HF fraction=0.15`。
此参数差异是两种核结构不同的证据，尚未证明其单独造成
LiH 能量差偏差。短程 XC 被 g-xTB 参数补偿，对完整
交换 Fock 和短程 XC 的原子逐项比较不可直接做差。
`crates/tb/src/xtb/qvszp.rs` 的环境电荷/CN 决定
基组的预 SCF 适配，`gxtb/system.rs` 检查固定几何
prepared basis 的不可变性；同一几何 SCF 内不允许
任意随密度更新 basis。
`calculation/density.rs` 给出一致的总能量/物理 Fock
owner；`current_charge_repulsion` 有显式电荷依赖，
revD4 处于独立分项。

## 受控误差路径：基组与能量泛函的贡献

同一两个 LiH 几何的拉伸能量差，统一 meV：

| 模型 | ΔE |
| --- | ---: |
| 原生 g-xTB SCF | 23.671134 |
| 完整父空间 ωB97M-V，仅允许 4 个原生 P 轨道旋转，冻芯 | 54.099794 |
| ωB97M-V，4P+14Q、冻芯 | 106.903663 |
| ωB97M-V，完整全部电子 | 109.481223 |

沿这一固定顺序的严格恒等式：
`85.810089 = 30.428660 (原生 P 能量模型换成物理 P)
+52.803870 (父能量在真实外部 14Q 追加松弛)
+2.577559 (剩余芯层松弛)` meV。
这些是有路径依赖的反事实增量；P/Q 作用可非加性。
在共同 full 4P/14Q、冻芯且父 VV10 省略的
配对模型中，更直接的 P 算符置换差异为
`-58.572854 meV`（匹配 g-xTB 减同样物理父空间）。

完整 4P+14Q g-xTB/P+物理 Q 模型相对完整
ωB97M-V/def2-TZVP 的拉伸能量差为
`-60.872179 meV`；已明确距离 ±50 meV 还差
`10.872179 meV`。3Q 或 1P 路线会额外遗漏
可辨识的 P/Q 自洽通道，不能用于归因最后误差。

## 同密度的物理电子响应证据

在相同 g-xTB 收敛的原生 P 轨道上，
本地 g-xTB P 梯度范数近 0，
父 ωB97M-V 相同 4P 梯度分别
`0.2502056 / 0.2588073 Ha/rad`。
这是两种物理最优电子态不同的证据。
目前没有发现原生 Fock 的能量导数接线错误。

两步长 Richardson 严格比较相同原生 P 对象的
g-xTB 与父 WB97M-V（此 Hessian 独立对照移除
父空间 VV10）：

| 固定 native SCF 轨道 | g-xTB Hessian 特征值 (Ha/rad²) | 物理父 Hessian 特征值 |
| --- | --- | --- |
| LiH | 0.42759, 0.81601, 0.81601, 2.29039 | 0.29397, 0.61759, 0.61759, 3.02192 |
| LiH 拉伸 | 0.45821, 0.78687, 0.78687, 1.97738 | 0.21160, 0.51911, 0.51911, 2.65303 |

以共同父 AO Mulliken Li 人口算符的 P 梯度
`b=∂N_Li/∂P`，相同 native 轨道位置上的
局域曲率倒数指标 `b^T H^-1 b`：
g-xTB 对 LiH/拉伸 LiH 分别为 3.110/3.325，
父物理模型分别为 2.371/2.491 (单位 e²/Ha)，
原生局部电荷柔度高出约 31–33%。
注意：父模型在 native 坐标点并未达到自身的驻点，
这些是相同密度、同一基组度量下的二次指标，
不可直接宣称其为完整非线性电学极化率。

在共同的完整 def2-TZVP AO 度量下，
原生嵌入密度和父完整 SCF 的 Li Mulliken 净电荷：
`native: +0.370986 -> +0.430354 e`，
`ωB97M-V: +0.355539 -> +0.351851 e`，
几何变化分别 `+0.059368e` 与 `-0.003687e`；
键轴总偶极矩变化分别 `-0.680821D` 和
`-0.392832D`。Mulliken 电荷有基组与分割依赖，
偶极矩是独立的一阶矩验证。
父泛函仅在原生 P 内允许重新优化的 Li Mulliken
电荷由 `+0.140867e` 到 `+0.172131e`，
说明 Q 极化改变电荷分析本身；
不能将电荷差全归因于原生模型。
同一 P-only 父变分能量与 Fock 差分一致，
基组核积分及电子数均验证。

## 哪些原生能量项值得优先审查

原生平衡构型各分量的 P 轨道梯度范数：
`combined_exchange≈0.4581` Ha/rad；
`tb1≈0.2942`；
`tb2≈0.2754`；
`acp≈0.2174`；
`eht≈0.1669`。在相同父投影密度下，
父精确交换分量的 P 梯度范数约 0.1824 Ha/rad，
连续密度半局域 XC 约 0.4362 Ha/rad，
Hartree 约 1.1455 Ha/rad。
父短程 XC 的实际密度依赖在原生模型中
通过 TB/交换/其他项分配，直接比较单项范数
无法将误差唯一归因于某个被拟合的 kernel。

在两几何的原生总能量差中
`current_charge_repulsion -550.11meV`,
`combined_exchange -392.95meV`,
`acp +374.53meV`,
`eht +261.05meV`,
`tb1 +160.70meV`, `tb2 +164.21meV`。
大量相反符号的几何项互相抵消，仅少量相对误差
就可能影响几十 meV 的总能差。
其中 `current_charge_repulsion` 平衡电子 P
轨道梯度范数仅约 0.00753 Ha/rad，
应区分几何能量倾斜与电子响应误差。

**优先级建议（机理假说，有待受控替换）：**
首先对连续短程 XC 缺项与原生 TB1/TB2 的
标量/Fock 等价性做物理 owner 匹配；
随后检验完整的 MFX+OFX 交换近似能否
由正确 Gaussian Coulomb/ERF 核恢复；
最后审查 EHT/ACP 的静态成键势、
EEQBC-CN 适配及几何电荷排斥。
每个替换先证明完整统一标量
`E_new = E_native - E_old_owner + E_new_physical_owner`
的 Fock/力闭合，再在同一 4P+14Q SCF 与多分子中
检验化学误差。小基组换全 Q 的未使用方向和
芯层本身在本次反事实路径中已经分开计量。

## 结果与源码

数值记录：
`benchmarks/revgxtb-external-model-20261023/diagnose_P_only.py`，
`error-attribution-P-only-fullWB97MV-v1.json`；
`diagnose_P_hessian.py`、
`native-P-hessian-source-audit-v1/result.json`、
`error-attribution-P-soft-mode-CT-v1.json`；
`error-attribution-density-polar-CT-v1.json`、
`error-budget-isolation-4P14Q-v1.json`。
新的原生 P Hessian 对照和 P-only 源码文件均经过
Python 执行及独立标量—Fock 验收。
独立核心实验参考：
`docs/revgxtb-error-attribution-2026-10-23.md`。
