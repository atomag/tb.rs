# 2026-10-12: g-xTB 原理论与周期实现的因果判别

范围：固定几何、零温、CPU-f64、现行 finite-BvK 周期 g-xTB。分析 108-C/18-Li 的 3×3×1 已认证电子驻点。没有修改生产 Hamiltonian、MFX/BO/AES、参数、电子数、阈值或电压资格。

## 本轮最强结论

**电子负曲率是当前有限周期能量泛函的真实性质，不是 SCF 对角化或 Fock 变分求导误差。** 现有 E-F-Hessian、固定密度逐项导数、Bloch 一电子折叠、原胞平移协变性已通过；未证明模型本身符合固体实验。只有连续复 k 周期交换能量与独立 Fock 对照，才能把新增周期定义的 implementation 与原分子模型的参数适用域进一步分开。

### 新增非空分项曲率实验

新增 opt-in 单测：`crates/tb/src/xtb/gxtb/root_search/translation_probe.rs::broken_lic6_spin_odd_component_curvature`。
从原 `crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json` 恢复精确非正交电子态。将每个双占轨道复制到 α/β 两个独立的单占通道，保持 Nα=Nβ=225。
以完整物理 Fock 获取反向自旋负方向（α/β 模态重叠 -0.999999596）。使用 Cayley 旋转 ±0.02/±0.01 rad，分别从总能量标量、EHT、ACP、TB1–4、AES、spin、combined KFOCK、charge-dependent repulsion 与 revD4 的独立 owner 求二阶差分。MFX、OFX 这两个权重为零的辅助诊断条目绝不重复加到 combined KFOCK 里。

| 能量 owner | h=0.01 的曲率 (Ha/rad²) |
|---|---:|
| combined KFOCK | -0.080553741313 |
| EHT | +0.064830973088 |
| spin | -0.006985258635 |
| TB1 | +0.004868181396 |
| AES | +0.003075612109 |
| TB2 | -0.000265562196 |
| ACP | -0.000158815112 |
| current charge repulsion | -0.000075451467 |
| 其它合计 | 见 `broken-spin-curvature-owners.json` |
| 完整标量总曲率 | **-0.015259256543** |

h=0.02 时总标量曲率 -0.015248035652；本次 Ritz 方向曲率 -0.015262869745，Ritz residual 2.21278e-4（**未收敛**）。两个独立标量步长都为负；这足以证明该方向的真实下降，而非最低 Hessian 本征值已收敛。h=0.01 能量 owner 之和与总标量二阶差分误差 5.2916e-9 Ha/rad²。该试验通过。

**在该固定轨道方向，扣除 combined KFOCK 的曲率贡献之后，剩余项之和约 +0.0652945 Ha/rad²。** 因此 combined KFOCK 是观察到的负曲率的主导负贡献。spin 是次要负贡献，AES/TB1 与 EHT 提供正贡献。该条件因果仅针对同一固定轨道方向，不等于去掉 KFOCK 重新自洽会给出正确能量或电压，更不允许把 combined KFOCK 的数值全部归于 MFX：还包含 OFX/BO 等 local corrections。

证据：`benchmarks/gxtb-spin-theory-isolation-20261012/spin-odd.stdout`、`broken-spin-curvature-owners.json`、`spin-odd.stderr`。

## 论文 SI 与当前实现的分界

1. **有限分子理论本体**：上传的 `gxtb-si.pdf` Eq.15 包含 EHT、ACP、TB1–TB4、AES、spin、MFX/OFX、repulsion 和 revD4；轨道/密度变分一致性已检验。本轮未发现低级程序误植。
2. **TB2 长程**：SI Eq.101 定义 `gamma(R)=1/[R + 0.5(1/U_A+1/U_B) exp(-kR)]`；正确无限周期形式需要 Ewald 的 `1/R` 加一个短程、可求和的 `gamma(R)-1/R` 修正。生产 `charge/mod.rs` 使用 `GXTB_TB2_SCREENING_KX=0.294621155`，`coulomb/shell.rs` 存 Ewald + short-range owner，因此不是“整个周期 TB2 把指数项漏掉”的证据。仍需跨表示、固定密度严格比较。
3. **AES 长程**：SI Eq.117 的 `f3,f5` 长程极限为 `k3,k5`。生产 `multipole/electrostatics.rs` 的 `Variational` 版本在 reciprocal/self Ewald 中使用相同长程常数；另设 `UnscaledFirstDipoleNoTrace` 仅为复现已发布二进制与论文不完全一致的行为。不能因为官方 3D 二进制有某条行为就把其当作论文正确证明。
4. **MFX 核**：SI Eq.149 的两中心被屏蔽交换核以 `beta=k1+k2 R0` 控制。目前与已发布有限 g-xTB 二进制吻合的参数 `k1=-0.2960502355`、`k2=0.018511538388678535` 对当前 Li/C 的实际 `R0` 产生 beta<0。按印出的公式严格取 R→∞：`gamma_MFX ∼ U_eff exp(beta R)`，而不是 `1/R`。这是一项**参数/理论长程契约警讯**，不是已经证明的电压错误；参数还可能是版本相关的有意经验屏蔽。不应未经官方版本与完整能量验证就改 beta 符号。
5. **自旋项**：SI Eq.120b/121 使用仅一个原子内壳层的磁化二次型 `E_spin=0.5 Σ_A m_A^T W_A m_A`，代码 `xtb/gxtb/spin.rs` 按 wb97M-V 参考表和元素缩放实现。对零总自旋的 RHF 态，反向 α/β 轨道旋转的一阶总电荷改变抵消，因此自旋通道响应主要由同自旋交换和 W 决定；本轮量化它们的完整二阶贡献。
6. **周期扩展不是 2025 SI 给出的成熟固体模型**：`exchange/wigner_seitz.rs` 选择最近镜像的单电子超胞 WS `gamma(min_L |R_AB+L|)`，四个 SI Eq.153 位置共用；这一 finite-size 作用域是我们主动构造的额外建模假设，而非分子 SI 对晶体求和的唯一推论。已证明协变不等于证明尺寸无关、正确 q 采样、或对金属正确。
7. **参数适用域**：主文 `gxtb.pdf` 第 17 页明确写训练时一般排除 DFT 参考 HOMO-LUMO gap<2eV 或参考 SCF>500 轮的困难体系。原始参数平均分子 ~10–20 原子，金属与半金属没有相同范围的训练保真保障。官方 2026 v2.0.1 参数与 v1 论文已经大幅变化。不能以论文公式与某个发布二进制完全一致为唯一验收目标。

## 因果归因与实用判据

- **已证实的实现错误**：就本轮基础电子 Fock、周期平移协变与同一完整 energy 的 scalar Hessian，没有找到；不意味着其它未测的复 k 或 Ewald owner 一定正确。
- **已证实的模型现象**：3×3×1 symmetric RHF 在有限 q 方向曲率 -0.18159531 Ha/rad²；更低 broken RHF 还有自旋反向负模；本轮发现 KFOCK 主导后者的负曲率。
- **最高优先级尚待区分**：`exchange/wigner_seitz.rs`、`exchange/kernel/dense_fock.rs` 的有限 BvK 交换应严格核对独立复 k 泛函，特别是同一固定 P 的 E、F、轨道 Hessian、q 扇区相位和 WS 作用域。若不一致，修周期 implementation/定义，不能修改原子参数掩盖。
- **如果复 k 与 BvK 严格一致，仍对 LiC6/石墨给出错误磁序、能带和相对形成能**：需同结构/体积与独立周期 DFT/目标理论比较，优先归为有限 g-xTB **分子参数迁移到固体**的模型能力不足。还要检验 revD4 与冻结几何效应，才能进一步归责 g-xTB 原理论表达能力。
- **最终电压**：原 2×2×3 的 +0.97936V 相对 300K 参考 +0.82336V 是未验收的形式值；KFOCK 单个方向的曲率绝不是可直接从电压中扣除的数值。3×3 LiC6 stable UHF、石墨和 LiC12 同网格电子相、几何弛豫及 WS 尺寸验收尚未完成。

**本轮只新增 opt-in 定向诊断，无生产公式修改、无放宽阈值、无电压入账、无提交部署。**
