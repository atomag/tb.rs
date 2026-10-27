# revgxtb 当前误差归因：LiH 两键长、4P+14Q、ωB97M-V 对照

日期：2026-10-23。独立研究路径，不更改生产 g-xTB 能量或 Rust SCF 默认实现。
本轮定位对象为同分子 LiH：键长分别为 3.0235618 和
3.4015070 Bohr；能量差定义为后者减前者。实验数据仅支持
本对固定电子数/自旋的几何；±50 meV 为研发筛选，5 meV 历史
严格门槛不变。

## 1. 数值参照已独立确认

使用当前 Rust native bridge 提供的原生 AO/密度，PySCF
`RKS(xc="wb97m_v").density_fit()` 在相同 def2-TZVP、
XC grid level=2、NLC level=1，分别从该嵌入密度进行
完整自洽计算。LiH 和拉伸 LiH 分别用 8、9 个周期收敛，
分别得到 -8.061893523844978 和 -8.057870163116913 Ha；
与历史 R9 R6-controlled 结果相差约 1e-13 Ha。
原生 g-xTB 能量 -8.069201404349592 和 -8.068331506220694 Ha。

| 状态 | 拉伸能差 / meV | 相对 ωB97M-V / meV |
| --- | ---: | ---: |
| 原生 g-xTB，电子自洽 | 23.671134 | -85.810089 |
| ωB97M-V，在原生嵌入的未松弛密度上 | 161.553791 | +52.072568 |
| ωB97M-V，4P+14Q 优化、冻结 Li 1s，完整 VV10 | 106.903663 | -2.577560 |
| 同物理父算符，4P+14Q，**移除父空间 VV10 能量和势** | 107.181895 | -2.299328 |
| g-xTB 原生 P + 父空间物理 Q，4P+14Q 联合非线性优化，移除父空间 VV10 | 48.609044 | -60.872179 |
| ωB97M-V，全部基组、全部电子自洽 | 109.481223 | 0 |

原生 g-xTB 使用 5 个 q-vSZP AO。所有父泛函与
外空间匹配模型共享同一 20-AO def2-TZVP 父表示，
并通过经过验证的重叠度量映射到原生 AO。
4P 是 *全部* 原生占据—虚轨道方向；14Q 是
与芯层及原生空间度量正交的完整外部 AO 正交补。
两套被称为 frozen-NLC 的实验实际使用的是
`CompleteTarget.fast_veff`、`mf.nlc=0` 路径，
**其父空间 VV10 能量及 Fock 均被省略**，这比只冻结
VV10 Hessian 更强，必须在方法学描述中明确。

误差恒等式：

\[
\underbrace{+85.810089}_{\Delta E_{\omega B97M-V}-\Delta E_{\rm native}}
=\underbrace{137.882657}_{\Delta E_{\rm parent(native\,density)}-
\Delta E_{\rm native}}
-\underbrace{52.072568}_{\rm parent\,full\,relaxation\,differential}
\quad {\rm meV}.
\]

对当前已包含全部 P 和 Q 的匹配模型：

\[
\underbrace{-60.872179}_{\Delta E_{\rm matched}-\Delta E_{\rm reference}}
=
\underbrace{-58.572851}_{\Delta E_{\rm matched}-
\Delta E_{\rm parent\,frozen\,core,no\,NLC}}
+
\underbrace{-2.299328}_{\Delta E_{\rm parent\,frozen\,core,no\,NLC}-
\Delta E_{\rm full\,reference}}
\quad {\rm meV}.
\]

对应父空间完整 VV10、冻结芯层和完整自洽之间的
拉伸差异仅约 -2.578 meV；其中切换到无父空间 VV10
改变能差约 +0.278 meV。这些差异针对这两点，
不是对其他非共价弱结合体系的 NLC 普遍误差界。
**当算符替换保持共同冻结芯层、Gaussian 空间和非局域
近似时，58.573 meV 的当前剩余误差定位在把父空间
P 能量项替换为原生 g-xTB 能量项所产生的自洽响应和
几何依赖上。** 这是明确的反事实替换归因，尚无法唯一分到
某个 native 命名组件。

历史 1P+14Q 联合非线性模型的误差 -104.32050 meV；
加入之前遗漏的另外三个原生 P 旋转后，误差改善
43.44832 meV 至 -60.87218 meV。只保留一个电荷转移
响应模式会产生结构性误差。两几何的父空间全 P/Q
驻点 Fock 梯度约 1.8e-9；原生匹配模型完整
4P+14Q 驻点约 5.7e-10 和 1.7e-9；
独立总能量差分与 Fock 梯度在非零 P/Q 状态下
优于 5e-10，电子驻点门槛通过。

## 2. Fock 直接把误差定位到原生 P

在**同一原生收敛密度**上，分别计算原生 Fock
与物理父空间 Fock 投影到同一个 4D 原生
占据—虚轨道方向。得到：

| Fock 原生 P 梯度范数，Ha/rad | 原生 g-xTB | ωB97M-V 在同一嵌入密度 |
| --- | ---: | ---: |
| LiH | 6.67e-14 | 0.250206 |
| LiH stretch | 2.92e-12 | 0.258807 |

原生梯度非常小，因为这是其自洽电子态；
父空间泛函在**同一个投影轨道状态**仍有明显松弛驱动。
这是能量泛函所定义的物理最优轨道不同的证据，
不会自动构成原生程序 Fock 导数接线错误。
自洽物理父空间的解明显需要这些 P 方向；
现有 Q-only 改进不能抵消这种能量面差异。

## 3. 原生电子能量贡献：优先审计哪些 owner

原生 `calculation/density.rs` 的固定密度
`energy_terms` 与总能量精确闭合。其 LiH 拉伸
能差的大幅度、相反符号分量（meV）：

| 原生能量分量 | 拉伸分量能差 / meV |
| --- | ---: |
| 当前电荷相关排斥 `current_charge_repulsion` | -550.110 |
| 完整交换 owner `combined_exchange` | -392.952 |
| `acp` | +374.530 |
| `eht` | +261.055 |
| `tb1` | +160.698 |
| `tb2` | +164.209 |
| 原生总能量差（全部分量相加） | +23.671 |

原生 **轨道旋转梯度范数** 的主分量（Ha/rad）
在 LiH 平衡构型是：
`combined_exchange` 0.45810、
`tb1` 0.29416、`tb2` 0.27543、
`acp` 0.21741、`eht` 0.16688。
`current_charge_repulsion` 的对应轨道响应范数
约 0.00753，说明其几何能差的重要性与轨道旋转
驱动力重要性不同。所有原生项梯度总和范数
约 3.21e-8（有限差分截断量）；不允许把
单个能量项的巨大变化直接视为 58.57 meV 的
独立物理误差。

同一父空间投影态的梯度贡献强度分别是
Hartree 1.14549、semilocal XC 0.43621、
一电子项 0.28684、范围分离交换 0.18235、
VV10 0.00132 Ha/rad；这些与 native
项的物理 owner 划分不同，直接逐项相减
没有唯一物理意义。

建议按现有 native owner 检查
`crates/tb/src/xtb/gxtb/model.rs` 中
`fixed_density_electronic_component_set_from_wavefunction_pre_scf_state`
的 EHT/ACP/TB1/TB2/combined exchange，
以及
`repulsion_energy_from_pre_scf_state_with_charges`。
`crates/tb/src/xtb/gxtb/calculation/density.rs`
提供同一标量和 Fock 的正确比较入口。
局部 `MFX/OFX` 若已归属完整 `KFOCK`，
不可再次与 `combined_exchange` 叠加。
要进一步确定责任，应从严格一致的标量建立
`E_native - E_owner_native + E_owner_physical`
逐 owner 受控物理替换，再独立验证 Fock/核力、
片段与两个几何下的反应能差；当前还没有
哪个单项通过这个证明。

## 4. 新筛选门槛与后续

允许 ±50 meV 的情况下，最新完整 4P+14Q
匹配模型的误差为 **-60.872 meV**，
尚差 **10.872 meV** 才能通过。
该门槛保存在
`benchmarks/revgxtb-external-model-20261023/screening-50meV-v2.json`。
历史 5 meV 严格门槛保留。

优先顺序：首先锁定完整 4P/14Q 响应及本轮能量/Fock
一致性；其次对以上五组变化大的 native owner 做独立
物理替换测试（明确唯一能量归属和去重）；然后再恢复
成本较高的父空间 VV10 与扩展化学集合。
本轮不改变原生 production `gxtb` 代码，也不提交 Git。

复现数据：
`error-budget-seed-parent-v1.json`、
`error-budget-full-parent-orbital-scf-v1.json`、
`error-budget-native-components-v1.json`、
`error-budget-isolation-4P14Q-v1.json`、
`error-budget-native-projected-P-gradient-v1.json`、
`error-attribution-P-term-gradients-v1/result.json`。
`diagnose_full_PQ.py` 是完整 4P+14Q 父空间与
匹配模型的独立能量/Fock 导数验证脚本。
