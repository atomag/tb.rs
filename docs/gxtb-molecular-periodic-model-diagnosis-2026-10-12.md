# 2026-10-12 g-xTB 锂—芳烃模型迁移性与 EEQBC 远距离可分性：现场实验

仓库：`ctb.rs`。证据生成器：`benchmarks/gxtb-molecular-vs-periodic-20261012/summarize-experiment.py`，数值结果：`results-v1.json`。实验包含中性 Li、Li⁺、苯、萘、蔻、有限双层苯以及相关的严格固定几何/SCF 对照。所有新物理试验都处于 audit 层。生产 Hamiltonian、2025 g-xTB 参数、周期交换、SCF 阈值和电压接受准则保持不变。本轮没有提交、部署或生成新验收电压。

## 判断摘要

**已经确定：** 当前有限分子 g-xTB 与其发布的 ARM64 实现一致；固定 Li⁰–苯的结合能较 \(\omega\)B97M-V/def2-SVP 对照高 \(0.47808\) eV；EEQBC 的一个全体系电荷约束与全体系局域 \(Q/N\) 预处理共同破坏了严格分离碎片的预处理电荷可加性；电荷误差进入 q-vSZP、重叠、EHT、ACP 与一电子 Hamiltonian。对完全分离碎片同时使用分片约束和分片局域电荷描述符的 audit 对照后，孤立片段电荷以及一电子块矩阵恢复到机器精度。

**尚待完成：** 含电荷修正的完整 SCF、受约束电子数/自旋态、几何梯度与力、接触区域的物理电荷转移、周期固体的 k 采样与相图、Li/石墨/LiC₁₂/LiC₆ 匹配端点、独立周期 DFT 和最终电压。单个分子结合误差不能直接按每 Li 映射为 0.82336 V 的历史电压偏差。

## 1. 独立有限分子与 DFT

固定 C–C=1.40 Å、C–H=1.09 Å，Li 在苯环中心上方 2.2 Å，保持同一几何、电子数、电荷与基态自旋设定：

| 方法 | \(\Delta E_\mathrm{Li^0-benzene}\) (eV) |
|---|---:|
| 2026-05-14 发布版 g-xTB / Rust-f64 | +0.34071903991 |
| PySCF 2.13.1, PBE0/def2-SVP | −0.15900150 |
| PySCF 2.13.1, PBE0/def2-TZVP | −0.14444241 |
| PBE0/def2-TZVP, Boys–Bernardi counterpoise | −0.14180358 |
| PySCF 2.13.1, \(\omega\)B97M-V/def2-SVP, grid=1, NLC grid=0 | −0.13855548 |
| PySCF 2.13.1, \(\omega\)B97M-V/def2-SVP, grid=2, NLC grid=1 | **−0.13736415** |

定义 \(\Delta E=E(\mathrm{Li{-}PAH})-E(\mathrm{PAH})-E(\mathrm{Li})\)；负号对应结合有利。较细 \(\omega\)B97M-V 网格与较粗网格相差 0.00119134 eV，其 VV10/NLC 实际启用。PBE0 的 TZVP counterpoise 修正为 0.00263883 eV。g-xTB 与第二个 \(\omega\)B97M-V 网格之间的差异为 **+0.47808319 eV**。目前仅测试这些积分网格与基组；没有宣称完全基组极限、完整 DFT 几何松弛或全局电子极小值。

二进制对照：2026-05-14 ARM64 发布版 SHA-256 `874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`。用 `xtb --gxtb --acc 0.001` 与 Rust 同结构比较 Li、Li⁺、苯、蔻和其中性/阳离子 Li 复合物，共八个案例，最大总能量绝对差 \(\leq4.6851\times10^{-10}\) Ha。默认较松的原始发布版 SCF 阈值曾产生更大的差异；收紧后差异消失。该结果支持原有限模型本身的行为存在于发布版中。

冻结几何 2.2 Å 的中性 Li 吸附能：苯 +0.3407 eV、蔻中央 +0.5773 eV、蔻外环 +0.4713 eV；对应 Li⁺：−1.6829、−1.9355、−1.9828 eV。苯的 3×3 横向/高度位置扫描中已收敛中性态均高于分离片段。含 Li⁰ 的 3.7/4.3 Å 双层苯部分态未收敛，严格保留为 null。

发布版几何优化：外环蔻–Li⁰ 从 2.2 Å 初值迁移到距平均碳平面约 6.78 Å；蔻–Li⁺ 优化后仍约 2.10 Å。该结果只对应检验过的初始条件和优化路径。

## 2. 能量分项的排查范围

在相同冻结苯–Li⁰ (2.2 Å) 下，g-xTB 能量差分项（单位 eV）：

| owner | 差值 |
|---|---:|
| current-charge repulsion | +0.934035 |
| EHT | −0.466538 |
| ACP | −0.302017 |
| TB1 | +0.154429 |
| spin polarization | +0.072903 |
| combined KFOCK | +0.040596 |
| dispersion | −0.076508 |
| 其余 | 依照 `benzene-ledger-v1.json` |
| 总结合能 | +0.340719 |

分项差与总能量闭合，误差 \(\sim10^{-12}\) eV。该表给出定位优先级；各 owner 之间相互补偿，直接删除任一项均构成新模型。尤其是远距离负残差已经使当前结合能看起来更有利。仅将 160 Å 的中性碎片 \(-0.05154856\) eV 残差作代数扣除，2.2 Å 的相对能量将从 +0.340719 增至 +0.392268 eV。这是诊断敏感度，不属于生产能量修正。

## 3. 无限分离极限：EEQBC 的两个明确原因

从 `crates/tb/src/multicharge/eeqbc2025.rs::assemble_validated` 可见，有限 EEQBC 解一个全体系约束方程：

\[
\begin{pmatrix} A & \mathbf 1\\\mathbf 1^\top&0\end{pmatrix}
\begin{pmatrix}\mathbf q\\\lambda\end{pmatrix}
=
\begin{pmatrix}\mathbf b\\Q\end{pmatrix}.
\]

即使跨碎片的原子 \(A_{AB}\)、bond-capacity \(C_{AB}\) 为零，同一个 \(\lambda\) 仍使两侧电荷可相互转移。

从同文件的 `coordination_state` 可见，局域电荷源又执行

\[
q_{A,\mathrm{local}}
=
q_{A,\mathrm{EN/CN}}
+
Q/N_{\mathrm{all}},
\]

所以带电碎片的总电荷会分配到不相连的中性分子，影响 EN/硬度、q-vSZP 基组和 ACP。

在 160/640 Å，实际跨碎片原子 \(A\)、\(C\) 的最大矩阵元素均为 **0**。对相同 EEQBC 系数做两个严格的 audit 干预：

1. 把总约束拆成 \(\sum_{A\in f}q_A=Q_f\)，其余原子行保留原矩阵；
2. 分片重建局域输入 \(q_{A,\mathrm{local}}=q_{A,\mathrm{EN/CN}}+Q_f/N_f\)，参数与几何不变。

| 控制 | 苯 + Li⁰ | 苯 + Li⁺ | 蔻 + Li⁰ | 蔻 + Li⁺ |
|---|---:|---:|---:|---:|
| 原 EEQBC Li charge | −0.053404 | +0.788169 | −0.058988 | +0.634077 |
| 分片约束 Li charge | 0.0 | +1.0 | 0.0 | +1.0 |

对 Li⁺ 情形，仅分片约束后，芳烃各原子与孤立态的最大差异为 0.00893487 e（苯）、0.00316303 e（蔻）。再改为 \(Q_f/N_f\) 后，最大差异不超过 \(6.94\times10^{-18}\) e。在两个盒子长度下结果不变。**这证明上述两种预处理非局域路径的作用，且与有限 Rust 的等式/求解完全相容。**

现有物理解释：EEQBC 原始论文将限制远距离人工电荷转移作为目标；现行全体系约束在本实验的断键极限仍有可测残差。必须同时验证官方版本、参考源码和参数后才能决定生产行为变更。参见 Froitzheim et al., *J. Chem. Phys.* 162, 214109 (2025), DOI 10.1063/5.0268978。

## 4. 通过 q-vSZP/ACP 重建接口进行一电子因果验证

对实际 `Model::one_electron_response_replay_from_atom_charges` 审计接口，提供严格分片的原子电荷，重建 H0/ACP 基组、重叠和 H，随后将它们的原子块直接与分别准备的孤立片段比较。无需改动生产代码。

160 Å 时的每元素最大绝对误差：

| 系统 | 原 ACP 矩阵差 (Ha) | 分片电荷重建后 (Ha) | 原重叠矩阵差（无量纲） |
|---|---:|---:|---:|
| 苯 + Li⁰ | 0.000476812 | 0 | 0.000941068 |
| 苯 + Li⁺ | 0.013628514 | 0 | 0.002805685 |
| 蔻 + Li⁰ | 0.000523149 | 0 | 0.000406659 |
| 蔻 + Li⁺ | 0.021472704 | 0 | 0.002143015 |

总共 32 个 owner×体系×距离结果，全部满足重建后的块误差 \(\leq1.11\times10^{-16}\)（各自天然单位）。这些结果包括 EHT、ACP、完整一电子 Hamiltonian 和 overlap。说明预处理电荷差确实传播到 Hamiltonian 和 AO metric；目前仍属于非自洽、固定源对照，未改变总能量泛函或验证完整自洽修复。

## 5. 离解极限与能量残差

理想化、未优化的苯/蔻参考，在 160 Å：

| 系统 | \(\Delta E_{\mathrm{diss}}\) (eV) |
|---|---:|
| 苯 + Li⁰ | −0.05154856 |
| 苯 + Li⁺ | −0.19161747 |
| 蔻 + Li⁰ | −0.05326959 |
| 蔻 + Li⁺ | −0.32261522 |

中性 Li 的残差在 160–640 Å 不变；带电体系还保留较小、随距离衰减的 Coulomb 尾项（苯 Li⁺ 160→640 Å 差约 \(5.5\times10^{-6}\) eV，蔻约 \(2.0\times10^{-5}\) eV）。EEQBC 源电荷自身在此区间不变。完整 energy owners 均闭合。几何优化后的独立中性 PAH 能量是另一参考状态，相应的残差数值不同，不能直接混合比较。

## 6. 对固体 LiC₆ 电压的意义与后续修复判据

当前结论与此前三维周期交换审计一致：BvK/Bloch 的有限表示内在代数通过测试，但真正的材料响应及稳定电子相仍需验证。分子有限体系已经存在独立的绑定误差及电荷可分性问题，因此先限定原始 g-xTB 的分子理论能力与参数域，再决定是否采用全周期固体电压作为直接目标。

建议后续任务依序：
- 设计满足可微分、远程分片可加性且保留接触区物理电荷转移的 EEQBC 约束/局域电荷改造；给出各态约束如何随片段成键变化的明确泛函和导数。直接对每个距离施加人工固定片段电荷只适合今日诊断，不能作为任意键距的生产近似。
- audit-only 在同几何、同电子数上完整自洽，比较受控 EEQBC 版本的 E/F/几何力/轨道稳定性。评估不同自旋与可能的离子性解。
- 对苯、蔻以及 Li–碳的多个初态逐步增加 DFT 参考（基组/Counterpoise、VV10 网格、弛豫）；分解结合能而不拟合一个电压常数。
- 再验证匹配实际晶胞的周期模型：WS 作用域、金属费米面、完整自旋稳定根、Li/石墨/LiC₁₂/LiC₆ 端点与周期 DFT。**保持历史形式电压未验收。**

## 7. 复现及验收

所有命令由仓库授权 osku 工作任务启动 Python 驱动，完整 stdout/stderr 和独立原始文件存放在 `benchmarks/gxtb-molecular-vs-periodic-20261012/`。

最终的非空测试：`gxtb_fragment_transferability` 8/8；独立 Bloch/WS/BO/解析金属 15/15；有限参考/稀疏周期盒 2/2。合计 **25/25**。重放和二进制参考的 SHA/运行数值由 `results-v1.json` 及 `final-fragment-suite-v2.json` 保存。无完整固体 SCF 的新资格、无参数变动、无新可接受电压、无完整 GPU/工作区回归。

代码：`crates/tb/tests/gxtb_fragment_transferability.rs`（所有试验均 `gxtb-audit`、显式 `#[ignore]`）；`benchmarks/gxtb-molecular-vs-periodic-20261012/{run.py,native_reference.py,native_relax.py,native_tail.py,native_far.py,pyscf_reference.py,pyscf_counterpoise.py,summarize-experiment.py}`。

参考：PySCF DFT/VV10 官方使用说明 https://pyscf.org/user/dft.html 。审计与发布版 g-xTB 同一组严格参数，DFT 使用独立的 PySCF 2.13.1 与 LibXC 7.0.0。所有物理上未确定的参数迁移结论均保留为待验证问题。
