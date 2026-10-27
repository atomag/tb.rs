# g-xTB：周期交换判别、DIIS 数值修复与相验收修复

日期：2026-10-11（Asia/Tokyo）。工作区：ctb.rs。范围：CPU-f64。**两项代码问题已修复并经红/绿测试验证；面内 LiC6 自洽失败、平衡电压和体相理论验收继续开放。** 本轮没有修改 MFX/BO/AES 参数、SCF 收敛阈值或部署引擎。

## 1. 修复一：Fock DIIS 的公共矩阵消减误差

源文件：`crates/tb/src/scf/fock_diis.rs`，`extrapolate_fock_history`。

原算法直接求 $F_{\rm out}=\sum_i c_i F_i$。Pulay 系数满足 $\sum_i c_i=1$，但正负大系数乘公共的 $O(1)$ Fock 再相加会产生消减误差。新回归使用完全相同的三份 Fock 及精确可表示系数 $[-31.125,64.25,-32.125]$，旧算法把一个元素从 -1.259369673 改成 -1.2593696729999948。该测试确实先失败，原始证据是 `affine-red.stdout/stderr`。

现改为数学上等价的仿射形式：

\[
F_{\rm out}=F_m+\sum_{i<m}c_i(F_i-F_m).
\]

公共部分只载入一次，系数乘的是矩阵差值。这样相同历史矩阵严格不变，常数偏移和非零校正也得到独立测试。该修改没有新增 AO 矩阵分配，没有改变 Gram 求解器、物理 Hamiltonian、自旋/电子数、能量和 Fock 阈值，也没有增加迭代预算。浮点运算顺序有改变，因此没有声称所有轨迹逐位不变或性能已经加速。

验证：Fock-DIIS 相关 **25 项通过**，包括三项新增仿射测试、原生历史布局/重置/非有限输入、Periodic Pulay 和已捕获 released 分子轨迹。Li2、LiH、甲烷的独立 released 能量回归全部通过，最大误差 **2.6292×10⁻¹¹ Ha**；静态电子根、Cartesian/strain 导数相关 **8 项通过**。

**效果边界：** 这是一项真实的舍入稳定性修复。它没有解决本轮 $3\times3\times1$ LiC6 的非线性 SCF 失败，也没有证明其导致原来约 0.82 V 的电压偏差。

## 2. 修复二：未检查稳定性也会被标记为相验收通过

源文件：`crates/tb/tests/support/gxtb_p0_audit.rs` 和 `crates/tb/tests/gxtb_ws_matched_phase.rs`。

旧逻辑是“平移对称性通过，并且状态不等于 NegativeModeConfirmed”。这使 `NotAssessed` 和 `Inconclusive` 都有可能得到 `reference_phase_qualified=true`。新测试调用实际同一判定逻辑，在 `NotAssessed` 下先失败，见 `phase-red.stdout/stderr`。

现仅在平移通过且状态为 `NoNegativeModeResolved` 时，允许该**限定范围**的相验收字段为真；未检查、无结论、发现负模均拒绝。新增独立字段 `requested_real_stability_passed` 和可读的资格范围。这里仅指请求范围内的实轨道稳定性检查，不代表全局基态、非共线稳定性或平衡电压已经证明。`qualified` 保留独立电子根/导数资格语义；`equilibrium_voltage_qualified` 仍为 false。

相验收和关联物理拓扑测试 **4 项通过**，本次未请求的重材料测试明确计为 ignored。旧归档 JSON 没有被重新改写；其中历史 `reference_phase_qualified=true` 必须结合旧判定规则理解，不能补当成已完成的轨道稳定性证据。

## 3. 实际材料验证：原网格通过，新增面内网格失败

使用同一 12-C/2-Li LiC6 输入单元和相同核、色散半径、零温电子数约束，直接执行整个非线性 SCF、独立重启及导数资格检查。

| 实验 | 状态 | 可验收电子能量 |
|---|---|---|
| $2\times2\times2$：96 C + 16 Li，修复后 | 电子根/重启/导数通过 | -236.26087108192505 Ha/C6 |
| $3\times3\times1$：108 C + 18 Li，原 DIIS | 不收敛 | 无 |
| 同一 $3\times3\times1$，稳定仿射 DIIS | 不收敛 | 无 |
| 同一 $3\times3\times1$，显式 Periodic Pulay，间隔 3、混合 0.2 | 不收敛 | 无 |

原网格修复后与先前归档能量仅差 **-7.13385×10⁻¹¹ Ha/C6**，保持同一电子分支。实际记录同时是 `qualified=true`、`real_stability_status=NotAssessed`、`reference_phase_qualified=false`，验证新资格语义生效。

面内网格的前两段零温 SCF 分别用 250 和 242 轮。仿射 DIIS 末轮 Fock 残差为 **1.66075×10⁻⁷ / 2.62718×10⁻⁷ Ha**；显式阻尼 Pulay 为 **1.56404×10⁻⁷ / 1.51082×10⁻⁷ Ha**。资格目标仍为 $10^{-12}$。已有显式热初猜恢复也未收敛，没有进入冷却或电压输入。恢复算法可能使用其单独的默认策略，分析中已分开主 SCF、polish 和热恢复三段，未把热恢复轨迹误归给受测主算法。

因此该失败有独立的非线性收敛/分支问题，远高于舍入误差尺度。仅降低 Pulay 外推频率和增加线性阻尼未能解决。新开关 `GXTB_MATCHED_DAMPED_PULAY=1` 仅用于审计，调用已有求解器策略；默认值没有改变。

原先的 $2\times2\times1\to2\times2\times2\to2\times2\times3$ 主要检查了 c 轴；本轮暴露面内采样未覆盖。扩胞同时改变有限 BvK 电子表示和 WS 作用域，所以不能将该实验称为固定相互作用域的纯 k 积分误差测量。

## 4. 新反证：MFX 打开离散能隙，不足以证明其造成电压偏差

新脚本：`benchmarks/gxtb-periodic-discrimination-20261011/momentum_exchange.py`。对 11 个已保存 Li/C 电子态，把交换卷积的零动量转移项 $q=k-k'=0$ 单独取出；以实空间平移块平均核计算，并用独立复杂 Fourier 卷积交叉检查。最大一致性误差 **3.43495×10⁻¹² Ha**。

在 $2\times2\times2$ 网格：

| 冻结电子态 | 完整离散前沿间隙/eV | 从冻结 Fock 去掉 q=0 后/eV |
|---|---:|---:|
| 石墨 RHF | 3.42243 | 0.90640 |
| 石墨 UHF | 4.24827 | 1.72035 |
| LiC6 RHF | 5.05446 | 2.58596 |
| LiC12 UHF | 3.45433 | 1.01535 |

这些谱差中有约 2.4–2.5 eV 来自同一 k 点交换贡献。LiC6 原前沿轨道上的 q=0 贡献，在 $2\times2\times1/2/3$ 中依次约 **3.68502、2.46929、2.06540 eV**；UHF 石墨 $2\times2\times2/3/4$ 对应约 **2.52769、2.09291、1.69044 eV**。这暴露较大的有限网格交换效应，不能外推成无限晶体带隙或建议简单删除 q=0。

另做常数核 $\gamma_{ab}=c=0.01$ Ha 的负对照。当前 MFX 在原生 Slater 占据下满足：

\[
F_c=-\frac{n_{\rm spin}c}{2}SPS,
\qquad E_c=-\frac{c}{2}N_e.
\]

它把满占据轨道下移 c、空轨道保持不变，能隙可增加 **0.272113862 eV**；然而同一个 c 用于平衡反应 $\mathrm{C_6+Li\to LiC_6}$，反应能修正严格为零。11 个实际快照上的能量恒等式最大误差约 **4.18×10⁻¹¹ Ha**。这只适用于固定整数 Slater 占据的负对照；真实 q=0 核具有原子/壳依赖，不能据此假定其反应贡献也全部抵消。

**对上一轮结论的收紧：** MFX 谱消融证明敏感性，不能单独证明约 0.82 V 的偏差属于 MFX 模型错误。没有在本轮修改或删除 MFX 项、改变筛选符号、拟合电压。

## 5. 尚需修复的内容与可判别实验

**优先一：面内网格上的非线性自洽/分支延续。** 已有可复现失败输入。后续需保存失败终态的完整物理 Fock、密度、轨道占据和对易子，区分占据切换、受限自旋鞍点、平移扇区释放与 Jacobian 近单位模。基于完整泛函的轨道信赖域候选可作为显式恢复路线，候选必须在原零温 Hamiltonian 下重新独立验收。不能把不收敛总能量送入电压。

**优先二：真正的三维采样/作用域收敛。** 需要匹配宿主几何和电子分支，分别增加面内与层间采样，单独跟踪零转移贡献、总反应能、LiC12 凸包，而非只看平均电压接近。若构造独立复 k 实现，必须固定同一个有限周期能量定义，同时对照能量与 Fock、交换共轭和归一化；重新 Fourier 变换现有矩阵本身不证明 WS 截断的物理准确性。

**优先三：模型适用域。** 当前径向经验 MFX 具有版本特定、有限的屏蔽核。精确 1/r Coulomb 交换的 Ewald/Madelung 修正不能未经推导直接移植。只有在同一模型正确实现、网格/电子分支/几何收敛后，才可用独立金属/半金属参照区分周期模型和参数迁移问题。

## 6. 来源、复现与边界

理论背景：Pulay 仿射约束与 Periodic Pulay（Banerjee、Suryanarayana、Pask, CPL 647, 31–35, DOI 10.1016/j.cplett.2016.01.033，https://arxiv.org/abs/1512.01604）；PySCF 官方周期交换文档说明精确交换 G=0 有限尺寸和能带问题（https://pyscf.org/user/pbc/scf.html）。此背景不构成对经验 MFX 施加库仑奇点修正的授权。

原始文件、红/绿测试、成功与失败的物理算例、命令、源码哈希均位于 `benchmarks/gxtb-periodic-discrimination-20261011/`，汇总为 `summary.json`。关键源码分别是 `scf/fock_diis.rs`、`tests/support/gxtb_p0_audit.rs`、`tests/gxtb_ws_matched_phase.rs`。依赖保持 locked/offline，使用既有 `target/response-vendor` 覆盖；所有命令通过工作区 Python subprocess 执行。

未运行全工作区/GPU 验收或新性能基准。未提交、部署；没有新的合格电压。旧约 0.979 V 继续仅为未验收的形式数值。

