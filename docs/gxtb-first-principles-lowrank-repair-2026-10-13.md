# g-xTB：第一性原理、低秩响应与小表蒸馏审计

日期：2026-10-13。仓库：ctb.rs。全部计算通过 osku 的 Python 工作任务执行。

## 判断

建议保留 EEQBC2025 发布兼容路径和已有 EEQBC-Fragment 原型，另建“原子局域响应基组 + 保持库仑度量的乘积空间 + 变分残差能量”原型。现有 Li–苯差异首先属于近似能量面的误差；此前在 2.8 Å 得到正的采样轨道曲率，不能把它解释成已经确认的 SCF 数值发散。

本轮有三个独立实验方向：大基组密度蒸馏到元素径向系数表、外空间二阶响应、轨道乘积的低秩积分表示。它们验证了构件和近似路线。所有能量改善均属于独立的 DFT 降阶试验，未接入 g-xTB 的生产 Hamiltonian，也没有产生新的电池电压。

生产源代码审计确认，此前 12 个生产 Rust 文件逐字节保持不变，见 [production-provenance.json](../benchmarks/gxtb-lowrank-distillation-20261013/production-provenance.json)。

## 1. 必须先更新参考精度

对相同冻结苯几何、相同中性双重态、相同 XC/NLC 网格等级重新计算了更大的 def2-TZVP 参考。复合物、苯及 Li 原子都用各自相同的方法和基组构成平衡能量差。

| Li 高度 / Å | 既有 wB97M-V/def2-SVP / eV | 新 wB97M-V/def2-TZVP / eV | EEQBC-Fragment g-xTB / eV | g-xTB − 新参考 / eV |
|---:|---:|---:|---:|---:|
| 2.8 | -0.135244769 | -0.069736604 | +0.193458363 | +0.263194966 |
| 3.6 | -0.072422279 | -0.034474698 | +0.198040201 | +0.232514899 |

这组数据说明，之前的 PBE0 counterpoise 与 wB97M-V 网格测试没有构成 wB97M-V 自身基组误差的完整上界。原先的 def2-SVP 数值可以继续作发布历史基准；新近似的评分应采用明确的大基组参考。def2-TZVP 仍未达到原 g-xTB 训练参考 def2-TZVPPD 或 CBS。此次没有大基组 counterpoise、全局电子根搜索或核几何优化。

## 2. 从泛函识别信息损失

参考的范围分离 KS 能量可以写为

\[
E[P,R]=E_{NN}+\mathrm{Tr}(Ph)+E_H[\rho]
+E_{xc}^{\mathrm{sl},\omega}[\rho,\nabla\rho,\tau]
+E_x^\omega[P_\alpha,P_\beta]+E_c^{NL}[\rho].
\]

实际 g-xTB 用小的 q-vSZP 变分空间、EHT、ACP、电荷展开、近似交换和 revD4 表示这些贡献。主要结构限制包括：部分项只使用电荷/CN 而不保留完整密度形状；极化自由度被压缩到小基组和经验势中；Mulliken 轨道乘积近似丢失若干过渡密度。原论文还明确讨论短程半局域 XC 的近似与其他项之间的参数补偿 [R1]。

特别地，在固定核几何、固定预处理电荷和基组下，

\[
E_{ACP}=\mathrm{Tr}(P V_{ACP}),\qquad
\frac{\partial^2E_{ACP}}{\partial P\,\partial P}=0.
\]

缺失的交换核一般贡献一个关于密度矩阵的二次型，具有非零的密度响应核。增加静态 ACP 参数可以在部分参考密度上补偿能量，却无法在所有电子态、外场和电荷状态上等价再现这个二次响应。这里讨论的是固定 AO 空间的密度二阶导数；轨道旋转坐标中的一电子项仍可具有非零曲率。

这些事实支持增加少量物理响应通道。它们没有把 Li–苯的全部 0.23–0.26 eV 偏差唯一分配给某个能量 owner。

## 3. 实验 A：大基组到元素径向小表

教师仅为 2.8 Å Li–苯的一个收敛 wB97M-V/def2-TZVP 密度。对同元素、同角动量的原子密度块按原子与磁量子数平均，构造

\[
M_{Zl}=S_{Zl}^{1/2}\overline P_{Zl}S_{Zl}^{1/2},\qquad
W_{Zl}=S_{Zl}^{-1/2}U_{Zl,\mathrm{keep}}.
\]

预先固定谱阈值 1e-2、1e-4、1e-6；保留完整的 2l+1 磁多重态。所有验证体系使用相同的 H/C/Li 径向系数，没有逐个目标重新训练。该方法受到 2026 年原子中心 NAO 压缩研究 [R2] 启发；元素与磁分量平均是本轮额外限制，实验并非对其算法的逐字复制。

| 阈值 | 新径向标量系数个数 | Li–苯 AO 数 | 甲烷 AO 数 |
|---:|---:|---:|---:|
| 1e-2 | 26 | 38 | 9 |
| 1e-4 | 59 | 147 | 38 |
| 1e-6 | 70 | 226 | 54 |
| 未压缩 | — | 236 | 55 |

系数个数不包含原 def2-TZVP 的高斯指数和收缩系数，这些原始基组定义也随表保存。没有拟合任何结合能或电压。

中等压缩的 59 系数表在两个距离产生如下结果：

| 高度 / Å | 未压缩 DFT / eV | 仅压缩基组 / eV | 基组误差 / meV |
|---:|---:|---:|---:|
| 2.8 | -0.069736604 | -0.090701892 | -20.9653 |
| 3.6 | -0.034474698 | -0.045484683 | -11.0100 |

单纯更严阈值不会保证相对能量误差单调缩小，因为单体与复合物的绝对误差相互抵消。激进压缩的 38 AO 结果在 3.6 Å 恰好只错 -4.91 微电子伏，但在 2.8 Å 错 +0.112683 eV；同一张表在甲烷上总能量错 +0.708799 eV。单个结合能的良好抵消不能支持可迁移性。

## 4. 一个实际数值不一致及修复

初版原型只把对角化限制到小空间 T，却保留了全空间 DIIS 残差。最激进压缩在 100 个 SCF 周期内没有收敛。原始任务为 task_5a6f28cdf31e48c2，原始脚本 SHA256 为 81c34deab4feedf32ff194b20c7b5eac6b75bf116aa4e0096901c1f2330f82a0。

投影问题的正确驻点条件为

\[
T^TST=I,\qquad T^T(FPS-SPF)T=0.
\]

根据 PySCF CDIIS 的 Corth 接口 [R8]，使 DIIS 与对角化使用同一个 T 后，同一个 38 AO 问题在 7 周期内收敛。最终投影残差为 4.27490e-7，全空间残差仍为 2.41423，说明全空间残差包含小空间无权消除的方向。能量及梯度阈值均保持不变。

这是本轮独立降阶原型的接线错误，已经修复。它没有解释原生产 g-xTB 的分子结合能偏差。

## 5. 实验 B：被删除自由度的二阶响应

从已经收敛的压缩密度及其大基组 Fock 中构造与保留空间 S-正交的外空间，分别对外空间 Fock 对角化。对于具有正间隙的外轨道 a 与占据轨道 i，测试

\[
\Delta E_{\mathrm{ext}}^{(2)}
=-\sum_{\sigma i a} n_{i\sigma}
\frac{|F^\sigma_{ai}|^2}{\epsilon^\sigma_a-\epsilon^\sigma_i}.
\]

这是一种非耦合外空间轨道松弛诊断，属于双基组/微扰路线 [R6]。它忽略完整 Hartree/XC 耦合响应，不构成变分上界。出现小于等于 1e-4 Ha 的外空间间隙时直接报错，要求显式保留该模式；没有裁剪分母来强行稳定结果。

以中等压缩的同一 59 系数表计算：

| 高度 / Å | 未压缩 DFT / eV | 小基组 + 外空间响应 / eV | 误差 / meV |
|---:|---:|---:|---:|
| 2.8 | -0.069736604 | -0.074591335 | -4.85473 |
| 3.6 | -0.034474698 | -0.037511549 | -3.03685 |

该修正没有使用目标结合能。它仍使用在线大基组 Fock 信息，不能称为已经实现 TB 速度的小表模型。生产化需要把外空间耦合及刚度蒸馏到可便宜重建的局域算符，或采用小型局域积分/数值网格。

进一步定义能量加权矩阵

\[
B_{ai}=\frac{\sqrt{n_i}F_{ai}}{\sqrt{\epsilon_a-\epsilon_i}},\qquad
\Delta E^{(2)}=-\|B\|_F^2=-\sum_k s_k^2.
\]

其 SVD 尾部平方和控制该二阶模型本身的截断误差。2.8 Å 中等压缩的外空间维数为 89，而两个自旋通道的占据维数为 23/22；达到 1e-6 Ha 的二阶能量尾误差仍需要 23/22 个奇异通道。数据没有支持把响应压成任意两个或三个模式。该误差界也不等价于完整 DFT 的误差界。

### 非锂分子留出验证

甲烷没有参与构建系数表。中等压缩下，其总能量误差从 +19.8646 meV 降到 +5.18588 meV。

额外只做一个 C–H 键从 1.09 Å 拉伸到 1.19 Å 的留出测试：

| 方法 | 拉伸能量 / eV | 相对未压缩参考误差 / meV |
|---|---:|---:|
| 未压缩 wB97M-V/def2-TZVP | 0.146873088 | 0 |
| 同一小表、无响应修正 | 0.146188235 | -0.684853 |
| 同一小表、外空间响应 | 0.146674465 | -0.198623 |

这是一项跨 sp2 到 sp3 环境的正面初步证据，不能代替广泛的分子无回归验收。最激进压缩的二阶修正也没有对所有结合能单调改善；完整阈值序列均保留在 JSON 中。

## 6. 实验 C：修复轨道乘积盲区及保持正定结构

对于实轨道乘积 d_(mu,nu)=phi_mu phi_nu，教科书 Mulliken 近似为

\[
\phi_\mu\phi_\nu\approx\tfrac12S_{\mu\nu}(\phi_\mu^2+\phi_\nu^2).
\]

S_(mu,nu)=0 不保证点乘积为零。def2-SVP C–Li 的离轴 p 轨道对给出零重叠，但精确的库仑自积分为 0.0150143718 Ha；该 Mulliken 近似将其置零。g-xTB 的同中心交换修正不能一般地替代所有跨原子过渡密度 [R1]。

实验用精确高斯四中心积分作为 oracle，在唯一 AO 对的打包矩阵 G 上比较教科书近似与库仑度量投影。以 I 表示对角密度子空间，

\[
G_0=G_{:,I}G_{I,I}^{+}G_{I,:},\qquad R=G-G_0\succeq0,
\qquad G_r=G_0+L_rL_r^T.
\]

采用带主元 Cholesky 压缩 R。最大剩余对角元阈值为 1e-6 Ha 时：

| 体系 | 唯一 AO 对数 | 教科书 Mulliken 相对 Frobenius 误差 | 投影 + 低秩残差相对误差 | 总因子秩上界 |
|---|---:|---:|---:|---:|
| 水 | 300 | 0.203546 | 2.63298e-7 | 180 |
| 甲烷 | 595 | 0.222949 | 9.12944e-7 | 264 |
| C–Li 几何 | 276 | 0.140808 | 2.10888e-7 | 146 |

这些数值是裸库仑积分张量的表示误差，受 AO 基组及打包范数定义影响。它们没有测量实际 g-xTB 的拟合屏蔽交换核误差，也没有自动解释整个分子结合能偏差。

一个重要反例：直接构造 G_exact−G_Mulliken，其最小特征值分别为 -1.02757、-1.21377、-0.354325 Ha，均为不定残差。因此不能不经证明就对“精确减旧近似”做正半定 Cholesky 补丁。库仑正交投影的剩余 Gram 矩阵才具有上述正半定保证。

同一个低秩核用于交换能、Fock 和密度方向曲率；全部三体系的一阶差分误差约 1e-12 Ha、二阶差分误差约 1e-9 Ha。此验证仅覆盖固定几何的密度方向，不包括核梯度或完整 g-xTB SCF。

## 7. 建议的变分修正形式

在适当的保留空间 P 与外空间 Q 上，正交化后的固定 Fock Schur 补为

\[
F_{eff}(\epsilon)=F_{PP}+F_{PQ}(\epsilon I-F_{QQ})^{-1}F_{QP}.
\]

它揭示外空间如何改变小空间算符，但其能量依赖与密度依赖禁止把轨道能级改变量直接作为总能量校正。

更适合生产实现的建议是先定义辅助响应能量

\[
E_{new}[P,z,R]=E_{base}[P,R]+r[P,R]^Tz+\tfrac12z^TK[P,R]z-E_{dc}[P,z,R].
\]

z 应采用保持电子数的轨道旋转或合法密度响应通道。仅对确实高能且稳定的被消去空间要求 K 正定；物理上低能、简并或金属模式应留在显式电子空间。在暂不写重复计数项的二次近似中，

\[
z_*=-K^{-1}r,\qquad \Delta E=-\tfrac12r^TK^{-1}r.
\]

令 y=K^-1 r，对任何变量 x 都有

\[
\partial_x\Delta E=-(\partial_xr)^Ty+\tfrac12y^T(\partial_xK)y.
\]

必须从同一能量导出 Fock、核力、应变和响应；包含投影矩阵、重叠、基组以及 EEQBC 几何链式项。直接给 Fock 加矩阵而不提供可积的能量，会重新引入变分不一致。

E_dc 需要对已由 EHT、ACP、TB 和 revD4 吸收的响应作一致匹配。静态 ACP 并不保证没有双计数；直接叠加全量极化或交换修正也不合格。推荐以同一基组、冻结核约定和电子态下的残差能量及响应核为训练目标，保留既有表作为明确基线。

## 8. 如何使用近期压缩研究

[R2] 原子中心 NAO 压缩直接支持用密度构建局域紧凑基组。其发表结果依赖收敛的大基组输入；本轮通过固定元素表检验了额外的迁移问题。正式蒸馏应将不同价态、sp/sp2/sp3、小外场和电荷响应共同纳入目标，而不能只保留大占据数。

[R3] 2026 年自适应实空间 ISDF 支持在一般局域基函数上便宜构建更完整的轨道乘积表示，减少对预制大辅助参数表的依赖。[R4] THC 研究支持在引入足够物理信息后再压缩四指标算符。它们的压缩误差、总能量误差及导数误差必须分别验证。

[R5] TTNOpt 可用于高维张量的树网络压缩。因此，在未来需要对距离、角度、电荷、外场等多个维度存储响应表时，tensor train/tree 是候选工具。当前 59 个径向系数和局部响应块更适合先用 SVD/Cholesky。压缩应作用在具有正确对称性和正定结构的因子上；任意压缩一个四指标数组会破坏这些性质。树结构本身也不会补回已经被 Mulliken 近似丢掉的信息。

[R7] NN-xTB 的算符内、受约束参数适配支持以能量/Fock 一致方式增加化学环境敏感性。但其广泛训练数据和部分域外回退规则不符合此次低数据、小表目标，也不能直接证明对本项目的开壳层 Li 或周期电子态有效。

## 9. 可迁移性与不退化的实施闸门

保留旧表，增加独立、显式选择的原型。蒸馏训练从原子/离子的多价态、微弱外场及少量通用分子开始；Li–芳烃和电池端点留作外部检验，避免按单一电压或几个 Li 距离选择参数。局域响应表示保留完整角动量多重态，远场保留解析静电/交换结构，碎片断开时保持指定极限。

参考空间必须覆盖 H/C/N/O 的常见中性分子与非共价相互作用、至少一种非 Li 金属、带电和开壳层体系。拟合同时约束平衡相对能量、密度/多极矩和响应；在已有表现好的分子集合上设置显式的最大退化预算。能量改进不自动保证偶极、力或振动曲率改进。

本轮仅有一个芳烃教师以及甲烷和离解片段等初步检查，远不足以宣称普遍可迁移。零温金属/简并电子态不可用简单分母裁剪处理，也不能为通过稳定性检查而强行制造能隙。保持适当电子支、温度、粒子数和自由能定义是独立验收工作。

建议下一阶段的顺序：先补齐局域极化/过渡密度响应与重复计数匹配；再在原 q-vSZP 空间上实现小型耦合响应能量；通过分子能量—Fock—核力闭合和无回归后，才做周期模型。THC/ISDF/TTN 的性能优化放在正确核与响应已经成立之后。

## 10. 运行证据与边界

共完成 22 个收敛 SCF 计算、3 个独立积分体系、16 个已保存状态的响应分析。保留了初版全空间 DIIS 的 1 次不收敛失败。最终主面板最大电子数误差为 2.416e-13 e，最大投影轨道梯度范数为 3.331e-7。没有新增 Rust 生产参数、核力/Hessian API、GPU 模型、周期电压或 TB 速度声明。

数据目录：[benchmarks/gxtb-lowrank-distillation-20261013](../benchmarks/gxtb-lowrank-distillation-20261013/)。主要文件为 summary.json、results.json、response-results.json、pair-results.json、methane-stretch-results.json，以及三张 element-table-cut*.json。四个 .py 文件给出完整计算路径。NPZ 保存密度、轨道、占据、重叠与 Fock。

首次运行 distill_audit.py 生成教师与验证数据；随后运行 pair_product_audit.py、methane_holdout.py、response_audit.py。保持输入、脚本和 PySCF/LibXC 版本与记录一致；已有同名 full JSON/NPZ 是该冻结实验的缓存，不应与另一个几何或方法混用。运行目录中的 source SHA256 与 task ID 可用于审计。

## 文献

[R1] Froitzheim et al., g-xTB main paper and SI, provided project versions. DOI 10.26434/chemrxiv-2025-bjxvt. 基组、ACP、近似交换及作者讨论的短程 XC 限制。

[R2] Lara, Talbot, Wang, Head-Gordon. An Algorithm for Atom-Centered Lossy Compression of the Atomic Orbital Basis in Density Functional Theory Calculations. JCTC 22, 3327–3340 (2026), online 2026-03-20. DOI 10.1021/acs.jctc.5c01988.

[R3] Zhu, Yeh, Morales, Greengard, Jiang, Kaye. Interpolative Separable Density Fitting on Adaptive Real Space Grids. JCTC 22, 2904–2916 (2026), online 2026-03-12. DOI 10.1021/acs.jctc.5c02008.

[R4] Hillers-Bendtsen and Martínez. Accelerating Hartree-Fock and Density Functional Theory Calculations using Tensor Hypercontraction. arXiv:2508.19212 (2025 preprint).

[R5] Watanabe et al. TTNOpt: Tree tensor network package for high-rank tensor compression. Comput. Phys. Commun. 319, 109918 (2026); arXiv:2505.05908. DOI 10.1016/j.cpc.2025.109918.

[R6] Coupled Perturbation Theory Approach to Dual Basis Sets for Molecules and Solids. 1. General Theory and Application to Molecules. JCTC 16, 340–353 (2020). DOI 10.1021/acs.jctc.9b00922. 本轮非耦合公式是受此类双基组思想启发的诊断，不是该论文完整耦合方法的复现。

[R7] Xia et al. NN-xTB: density functional accuracy at semi empirical speed with neural network extended tight binding. Nature Communications 17, 7302 (2026-05-20). DOI 10.1038/s41467-026-73184-z.

[R8] PySCF official modules pyscf.scf.hf, pyscf.scf.diis, pyscf.lo.iao, and user DFT documentation. CDIIS(Corth=T) 使用与变分空间一致的投影残差。本轮 PySCF 2.13.1 / LibXC 7.0.0。
