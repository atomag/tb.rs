# g-xTB 面内 LiC6：全响应轨道恢复的根因与验收

日期：2026-10-11（Asia/Tokyo）。工作区：ctb.rs。CPU-f64、固定几何、零温。**已修复该 3×3×1 失败输入的电子根恢复路径，并通过完整公开接口验证；恢复态破坏部分原胞平移，原 LiC6 材料相、全空间稳定性和电压仍未验收。** 没有修改 MFX/BO/AES 参数、电子数或 SCF 资格阈值，没有提交或部署。

## 1. 具体原因来自完整轨道响应

检查路径：scf/driver/state_machine.rs 的全 Fock DIIS 与终态判定；root_search/qualify.rs 的独立物理证书；real_stability.rs 的轨道响应；orbital_polish.rs 的已有试验性 Steihaug 求解器。普通主 SCF 和原恢复步骤反复执行 Roothaan/DIIS，但没有可从未收敛 Slater 行列式启动的全响应信赖域恢复。原 Frame::new 还要求中心已经驻定，这适用于稳定性分析，不适用于优化未收敛态。

对模型本身，给定原有 g-xTB 能量泛函：

\[
P=C f C^T,\qquad C^TSC=I,\qquad \delta P=C[K,f]C^T,
\]
\[
g_{ij}=2(f_i-f_j)(C^TFC)_{ji},\qquad
\delta(C^TFC)=C^T\delta F C+[C^TFC,K].
\]

完整 Hessian 同时包含固定 Fock 的轨道间隙/移动标架项，以及密度变化诱导的势响应。仅用 HOMO–LUMO 间隙不能判断集体恢复力。上述结构与 PySCF 官方 gen_g_hop_rhf/uhf 的完整响应相符；本实现保留自己定义的轨道参数与因子，并以独立标量能量作验证。

在原失败态、同一个归一化旋转方向上，直接冻结 Fock 以分离移动标架项，再重建全部物理 Fock 得到：

| 方向曲率构件 | Ha/rad² |
|---|---:|
| 固定 Fock 的间隙/移动标架项 | +0.447592555665855 |
| 诱导自洽势响应 | -0.447378696864832 |
| 完整净曲率 | +0.000213858801023 |
| 独立总能量二阶差分 Richardson 外推 | +0.000213961660241 |

约 99.95% 的正恢复力被诱导响应抵消，净曲率比间隙项小约 2093 倍。Fock 响应步长 1e-4→5e-5 的向量差范数为 **2.62745e-10**，独立能量曲率与响应曲率差 **1.02859e-7 Ha/rad²**。更小的标量差分步长开始受总能量相消舍入影响，不能盲目用最小 h 的值。

这是明确、非空的全响应软方向证据；它是沿已选方向的 Rayleigh 曲率，中心本身尚未驻定，**不声称测得最低 Hessian 本征值或初始态的稳定性证书**。恢复的后续轨迹还遇到负曲率，并经实际能量下降确认所取步骤有效。

## 2. 排除的简单解释

同一输入从实际 7 原子 LiC6 原胞先复制 c 轴两次，构造 12-C/2-Li common cell，再取 3×3×1 电子网格：共 108 C、18 Li、504 AO，Nalpha=Nbeta=225。

| 终态指标 | 自动平移分块 | 禁用平移分块，全 canonical |
|---|---:|---:|
| 250 轮主 SCF | 未收敛 | 未收敛 |
| 物理能量/Ha | -4252.493348359059 | -4252.493345102093 |
| 密度由原轨道/占据重建误差 | 0 | 0 |
| 物理对易子 Frobenius 范数 | 5.52100e-5 | 6.66563e-5 |
| 完整轨道梯度范数 | 9.80319e-5 | 1.18339e-4 |
| 一次物理 Aufbau 映射的密度距离 | 6.08633e-4 | 8.03765e-4 |
| 物理有限网格前沿间隙/Ha | 0.105419 | 0.105400 |

AO 重叠矩阵最小/最大本征值为 0.162437/5.465335，条件数约 33.65；该输入没有严重基组度量病态。重建总能量与 SCF 记录差约 2e-12 Ha，没有观察到能量/Fock 所有权失配。关闭平移分块仍失败，因此单独更换对角化表示不能解决。

沿当前密度映射残差方向，直接测量 SCF 映射的中心差分：自动路径的方向增益约 0.992467、响应范数 1.126753；canonical 对照为 1.001037、1.052934。h=1e-3 和 1e-4 结果一致。这是方向导数诊断，**没有把它冒称为完整 Jacobian 的本征值**。

初始失败态已经破坏面内原胞平移：自动路径的 a/b 密度最大差为 0.107819/0.113869，而 S 协变误差仅约 2e-15；canonical 对照相近。故不能把后续相身份问题全部归于新优化器。

## 3. 实现的修复

新增生产模块：crates/tb/src/xtb/gxtb/root_search/orbital_recovery.rs。

公开入口：GxtbCpuRootSearch::try_orbital_newton_candidate(CpuOrbitalRecoveryOptions, additional_cycles)。这条路径必须显式调用，普通 SCF 不自动启动额外工作。

修复分成三个保证：

1. Frame::from_slater 只负责有限性、维数、C^TSC=I、P=CfC^T、占据及粒子数。Frame::new 继续在此基础上执行原驻定检查，已有稳定性诊断没有放宽。
2. 从保留态的私有副本构造完整物理 g 和 Hessian-vector product，求解有界 Steihaug 信赖域子问题；用 Cayley 旋转维持原电子数、自旋和 Slater 约束。用完整总能量验证实际下降；临近标量舍入限时还要求明显的物理梯度下降。
3. 优化器达到自己的梯度目标后，仅将其作为 Restart 候选交给现有 try_candidate。普通零温 SCF、独立重启、物理 Fock/电子数/表示资格和与旧合格根的能量比较全部保持原样。失败、预算耗尽和较高能候选不能覆盖原合格电子态。

默认上限：24 个外步、512 次总 Hessian 乘积、每外步最多 96 次内迭代；初始半径 0.25 rad、Fock 差分步长 1e-4、优化梯度目标 1e-10。独立 SCF 预算另行显式提供，其中继续预留 8 轮重启。

实现没有按材料修改哈密顿量，没有加热最终电子态，没有 level shift、密度钳制或人为电压修正。新增工作计数报告区分优化步骤、全部 Hessian 乘积、Fock 构造和后续 SCF 周期。

## 4. 完整公开接口验收

测试：crates/tb/tests/gxtb_inplane_recovery.rs。

从原始几何重新冷启动，先确实复现 250 轮失败，再调用新生产接口，而非手工植入已经收敛的答案。实际通过：

| 项目 | 结果 |
|---|---:|
| 优化外步 | 21 |
| 总 Hessian-vector products（含预测检查） | 318 |
| 优化阶段完整 Fock 构造尝试 | 682 |
| 遇到负曲率的外步 | 1 |
| 初始轨道梯度范数 | 9.8031903e-5 |
| 结束优化的轨道梯度范数 | 1.8861833e-11 |
| 后续普通零温 SCF | 2 轮，收敛 |
| 独立普通重启 | 2 轮，通过 |
| 最终超胞能量/Ha | -4252.496745741642 |
| 相对失败终态的降低/Ha | -0.003397382581170 |
| 每 C6 能量/Ha | -236.24981920786902 |
| 重启密度距离 | 3.25391e-11 |
| 重启能量偏差/Ha | 9.09495e-13 |
| 终态 Fock RMS/Ha | 7.32300e-15 |

原验收阈值仍是能量 1e-11 Ha、Fock 1e-12、物理密度 1e-8。接口选择明确返回 Recovered。导数入口直接消费同一封存电子态；完整梯度有限，能量一致，调用前后密度逐元素完全不变。

此前独立试验版本从保存的相同失败态恢复了同一个能量根，优化用了 20 步、290 次 CG 乘积和 20 次预测检查。正式接口的微小浮点轨迹不同，实际次数以正式报告的 21/318 为准，不把不同计数混用。

## 5. 相身份仍被正确拒绝

生产原胞映射检查得到三轴最大 AO 密度差：

\[
(0.0654997447164,\quad 2.33610\times10^{-11},\quad 0.1208526023004).
\]

原胞平移阈值仍为 1e-7；a/c 轴破缺。因此 finish_for_reference_phase 明确拒绝该结果，并保持新合格电子根供后续研究。完整 Hessian 稳定性状态仍为 NotAssessed；公开报告包含：

- electronic_root_qualified = true
- immutable_gradient_verified = true
- primitive_phase_preserved = false
- global_stability_certified = false
- admitted_voltage_V = null

**关闭的是指定失败输入的非线性电子根恢复故障。原物理 LiC6 相、全三维网格相延续、结构平衡、周期模型及最终电压均未关闭。** 后续需独立研究破缺电子相的稳定性与真实材料适用性，不能把更低能且自洽自动等同于正确材料相。

## 6. 回归、来源与复现

新增恢复单元测试 4 项通过：真实 LiH 的 RHF/UHF 有效非驻定行列式恢复、预算耗尽不改变原态、非法控制不启动主 SCF、已合格最低根保留。相关 real_stability 测试组 14 项通过（含上述 4 项），另有 8 项重计算诊断保持 opt-in。stationary 相关组 10 项通过，部分测试与前组重叠。Li2、LiH、甲烷的独立 released 回归通过，最大能量误差 2.62919e-11 Ha。完整面内集成和独立软曲率各 1 项实跑通过；公开 crate 的 10 项文档测试全部通过。

理论参考：
- PySCF 官方完整轨道响应源码：https://pyscf.org/_modules/pyscf/soscf/newton_ah.html
- Helmich-Paris，受限与非限制 HF/KS 信赖域方法：https://arxiv.org/abs/2012.08306
- 本仓库已有 Steihaug 截断 Newton 核引用：SIAM J. Numer. Anal. 20, 626 (1983)，DOI 10.1137/0720042。

公开接口复现指令（通过 osku 的 Python subprocess 执行）：

```text
cargo test --locked --offline --release --config 'source.vendored-sources.directory="target/response-vendor"' -p tb --test gxtb_inplane_recovery -- --ignored --nocapture --test-threads=1
```

只读证据重建：python3 benchmarks/gxtb-inplane-repair-20261011/summarize.py。全部原始 stdout/stderr、源 SHA256、明确成功/失败状态和计数在同目录 summary.json 及 integrated-manifest.json；失败矩阵快照位于 crates/tb/target/gxtb-inplane-repair-20261011/。编译期 Option/Result 接口错误已修正并保留原失败日志，不算数值验收失败或成功。

未运行全工作区、GPU 或性能验收；无提交或部署。普通 SCF 默认策略以及物理核参数保持不变。

