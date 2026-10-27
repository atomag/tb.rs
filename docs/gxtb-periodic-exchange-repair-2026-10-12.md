# 周期 g-xTB：交换对照与电子驻点恢复修复

日期：2026-10-12。仓库：`ctb.rs`。范围：CPU-f64、原有参数、固定几何、零电子温度、有限 Born–von Karman/WS 模型。

## 当前结果

已修复生产 Newton 恢复的舍入误差接受漏洞，并打通负模候选到 Newton、普通 SCF、独立重启的完整交接。未完成的候选可以显式保存和续算；它们不能覆盖已认证原根。

实际 108-C/18-Li、504-AO LiC6 已从原有反向自旋不稳定的 RHF 驻点恢复出更低的 UHF 驻点。新根通过原有普通 SCF、完整物理 Fock 与独立重启验收。其能量为 **-4252.500281156820 Ha**，Nα=Nβ=225，电子温度为零。

新根的 96/128-product 稳定性检验均为 **Inconclusive**，不能称为稳定基态。128-product 搜索返回正曲率 8.6552e-5 Ha/rad²，残差为 2.7326e-6，仍高于原有 1e-6 门槛；两个独立标量曲率均为正。本轮未确认新根的负方向，也未授予稳定性证书。三维热力学极限、独立周期 DFT、全部反应端点、几何和自由能尚未验收。`admitted_voltage_V` 保持 null。

## 1. 实际定位到的舍入误差漏洞

位置：`crates/tb/src/xtb/gxtb/root_search/orbital_recovery.rs`。相同条件还存在于两个 audit Newton 路径 `instability_probe.rs` 和 `translation_probe.rs`，已统一到同一判据。

原条件要求预测下降为负，然后接受下列任一条件：

\[
\Delta E < 0.1\,m(s)
\quad\lor\quad
\left(|\Delta E|\le\eta\ \land\ \|g_{\rm new}\|<0.8\|g\|\right),
\]

其中 \(m(s)\) 是二次模型的能量变化预测，\(\eta=16\epsilon(|E_0|+|E_1|)\) 是原有标量舍入误差界。

第一分支没有排除舍入误差范围内的能量变化。因此，当预测变化更小时，一个由舍入误差支配的负 ΔE 可以绕过梯度检查。

实际材料轨迹 `spin-stage-04.stdout` 给出：能量变化约 -1.7e-11 Ha；对应舍入界约 3.0216e-11 Ha；物理轨道梯度从 6.8675e-7 升至 1.4114e-6。原条件仍接受该步。该记录直接违反代码注释中“标量舍入区需要梯度实质降低”的契约。

新增 `roundoff_energy_drop_cannot_override_a_worse_gradient` 回归在修改条件前失败：7 个旧测试通过，1 个新测试失败；Cargo 返回 101。日志和源码身份保存在 `roundoff-before-fix.*`。修复后 8/8 通过，见 `roundoff-after-fix.*`。

修复后的两个分支互斥：

\[
\begin{cases}
\Delta E < 0.1\,m(s), & |\Delta E|>\eta,\\
\|g_{\rm new}\|<0.8\|g\|, & |\Delta E|\le\eta.
\end{cases}
\]

仍要求有限数值和负预测下降。信赖域扩张还要求已分辨的能量下降 \(\Delta E<-\eta\)。原有 η、梯度目标、SCF 和重启阈值均未放宽。新增测试同时覆盖真实能量下降、噪声区正负变化、梯度恶化、非有限数和无效误差界。

## 2. 候选状态交接与断点续算

原负模恢复可以生成较低能量的纯 UHF 行列式，随后送入普通 SCF。另一项 Newton 恢复入口仅能从当前保留状态重新开始。若候选没有通过 SCF，随后调用该 Newton 入口会从仍然保留的 RHF 鞍点开始，无法继续刚才的 UHF 候选。

现在新增两个显式入口：

```text
try_real_stability_newton_candidate(stability, recovery, cycles)
try_orbital_newton_seed_candidate(seed, recovery, cycles)
```

前者把经过独立标量能量确认的负模候选直接交给完整泛函 Newton 优化。后者继续调用者明确提供的候选。内部 `orbital_seed_from_state` 消费该状态，不会重新读取原根来替代它。

`CpuOrbitalRecoveryTrial` 保存最后一个有效但未认证的 `checkpoint` 与 `trust_radius`。达到工作上限时返回这些信息，保持原根不变。成功达到优化目标之后，仍须通过原有 `try_candidate` 的能量竞争、电子数、自旋布局、普通 SCF、物理 Fock 与独立重启检查。调试输出仅报告是否有检查点，不打印整个密度矩阵。

定向测试验证了传入 UHF 候选实际被优化、RHF 原根完整保留、预算耗尽后可续算、非更低能根被拒绝，以及原有检查点/无效参数保护。普通 SCF 默认策略没有变化。

## 3. 独立交换对照：必须保留两个动量指标

原破缺态不满足原胞平移对称性。只使用对角 P(k) 会丢弃其有限 q 有序分量。新参考使用完整的

\[
P_{kk'}=(U^\dagger P U)_{kk'},\qquad
U_{Rk}=N^{-1/2}e^{ikR}.
\]

在该约定下，实空间核的逐元素乘法变为

\[
\mathcal C_\Gamma[X]_{kk'}
=\frac1N\sum_q\widehat\Gamma(q)\odot X_{k-q,k'-q}.
\]

它同时平移两个动量指标。新 oracle 独立构造 MFX 的四项交换收缩、BO 标量能量和 Fock；保持相同 WS 作用域、S、P、电子数和自旋归一化。

实现位于 `crates/tb/tests/support/gxtb_bloch_exchange.rs`，不依赖生产 Fock、WS 几何或 SCF 构造器。三个普通测试覆盖非正交矩阵、非对易 S/P、真实复数相位、破缺密度、独立四指标标量能量、保持粒子数的导数、二阶响应、自旋归一化和纯 Slater 旋转。丢弃非对角动量块的负控制会产生有限密度与能量误差，接口明确拒绝这种无声投影。

实际 LiC6 在中心和 ±0.02/±0.01 rad 五个状态上通过对照：

| 项目 | 最大绝对误差 |
|---|---:|
| MFX Fock | 6.9389e-16 Ha |
| BO Fock | 5.2042e-17 Ha |
| MFX 完整超胞能量 | 2.6930e-12 Ha |
| BO 完整超胞能量 | 1.2834e-13 Ha |

因此本轮没有发现当前有限 WS-MFX/BO 的 Bloch 相位、矩阵顺序、自旋系数或能量归一化错误。该结果不证明所有周期模型、完整复数局域交换、三维尺寸极限或固体参数均正确。

来源：`material-v1/two-k-exchange-owners.json`。MFX/BO 的生产实现和经验参数没有修改。

## 4. 负曲率的进一步分解

在原来同一反向自旋方向、h=0.01 rad 下，单位为 Ha/rad²，完整超胞：

| 贡献 | 曲率 |
|---|---:|
| MFX | -0.077415246480 |
| BO | -0.002468226175 |
| 其余 live local KFOCK | -0.000670195033 |
| Combined KFOCK | -0.080553741384 |
| 完整总能量 | -0.015259256543 |

MFX 占该方向 combined KFOCK 负曲率的 **96.10385%**。每个扰动态都重新计算依赖壳层电荷的局域字段。分项闭合误差为 7.37e-8 Ha/rad²；这里包含独立复数收缩的舍入差异。

这比将全部 KFOCK 归于 MFX 更准确。该结论仍仅针对已测方向，不等于整个 Hessian 的最低本征值或某一项单独决定材料磁序。原 Ritz 残差未收敛；两个步长的负标量曲率足以证明方向不稳定。

## 5. 实际 LiC6 恢复结果

所有阶段使用相同固定几何和物理 Hamiltonian，保持精确整数占据。前六个阶段各使用 128 次 Hessian 乘积，第七阶段使用 97 次，合计 865 次 Newton Hessian 乘积和 21 个接受步。初始负模搜索另计。每段均保存源码/输入身份及独立候选，不把部分优化算作根验收。

| 量 | 结果 |
|---|---:|
| 原 RHF 驻点能量 | -4252.496745741642 Ha |
| 新 UHF 驻点能量 | -4252.500281156820 Ha |
| 自旋电子数 | 225 / 225 |
| 最后 Newton 轨道梯度范数 | 2.5979e-11 |
| 普通 SCF 轮数 | 2 |
| 独立重启轮数 | 2 |
| 独立重启能量误差 | 0 Ha |
| 终态 Fock RMS 变化 | 3.2609e-14 Ha |
| 最大自旋通道对易残差 | 3.5044e-13 |
| 保持的 SCF 能量/Fock 阈值 | 1e-11 / 1e-12 |

新状态位于 `spin-stage-07-fixed/qualified-state.json`。完整根证书和候选选择记录在同目录 `stage-result.json`。该文件中的 selected=true 表示驻点与能量竞争验收，不表示稳定性、全局基态或电压验收。

后验检验均在独立重载和再次通过 SCF/restart 的同一新 UHF 根上执行：

| Hessian 乘积数 | Ritz 曲率 / Ha/rad² | 残差 / Ha/rad² | 独立标量曲率 / Ha/rad² | 状态 |
|---|---:|---:|---|---|
| 96 | +8.80711424e-5 | 5.36896366e-4 | +8.90031515e-5 / +8.85847840e-5 | Inconclusive |
| 128 | +8.65521262e-5 | 2.73255524e-6 | +8.75024853e-5 / +8.66566552e-5 | Inconclusive |

128-product 的响应步长对照误差为 4.4329e-13。残差目标保持 1e-6。没有放宽门槛，也没有从正 Ritz 值推出全局正定性。完整记录在 `spin-post-fixed/post-stability.json` 与 `spin-post-128/post-stability.json`。

新增审计曾请求 192 次乘积，被生产已有的 128 次上限明确拒绝；该次 Hessian 搜索没有执行，记录于 `spin-post-192.*`。已把审计配置修正为 96/128，并在材料准备前验证参数。生产上限没有修改。

## 6. 对电压的定量意义

新根相对原 broken-RHF 根降低 0.003535415178 Ha，即整个超胞 0.09620355 eV，或 **5.344642 meV/Li**。

当石墨和 Li 金属参考固定时，LiC6 端点降低能量会使平均插层电压提高约 **5.344642 mV**。这是同一 3×3×1 模型内的条件灵敏度。历史 0.97936 V 来自另一个尚未验收的端点组合，不能把本次灵敏度直接加到该数值作为新预测。

该次自旋弛豫既不足以解释约 0.82336 V 的历史偏差，其条件变化方向也不会降低偏高电压。本轮没有重新计算完整反应端点，因此没有新的电压预测。

## 7. 金属极限、验证边界及复现

新增 `gxtb_exchange_metal_limit.rs` 使用明确定义的一维半填充能带和不变的 C-p 径向核，分别使用中心同壳层与非中心硬度。解析无限密度 P(R)=2 sin(πR/2)/(πR) 提供独立镜像分辨交换能。它分别测量 WS 作用域截断误差、离散占据误差以及历史相干镜像和的影响。N=4m+2 的网格保持严格整数 Slater 占据并避开费米点恰好落在网格上的歧义。

该测试只验证一个可解析金属模型，不能代替实际三维 LiC6/石墨的 k/WS 收敛、磁序和形成能比较。现场可找到 Quantum ESPRESSO 与 CP2K；本轮没有执行独立 DFT。

所有本轮证据位于 `benchmarks/gxtb-periodic-exchange-repair-20261012/`。`run.py` 每次执行一个固定上限的案例，保护既有日志，记录源码、可执行文件和检查点身份；`summarize.py` 从已有结果重建 `evidence.json`。实际例子：

```text
python3 benchmarks/gxtb-periodic-exchange-repair-20261012/run.py recovery fresh-recovery-label
python3 benchmarks/gxtb-periodic-exchange-repair-20261012/run.py exchange fresh-exchange-label
python3 benchmarks/gxtb-periodic-exchange-repair-20261012/run.py post fresh-post-label --resume benchmarks/gxtb-periodic-exchange-repair-20261012/spin-stage-07-fixed/qualified-state.json --products 128
```

早期两次单段恢复达到 240 秒限制，作为失败保留。新增审计曾出现一次路径所有权编译错误，修正后通过。舍入判据的失败测试、随后通过测试和修复前材料轨迹均保留。没有提高墙钟上限或放宽验收门槛；分段续算显式累计了额外工作，不据此声称性能提升。

工具调用中一次接口说明查询受到客户端限制，没有服务器执行回执。已核对官方 MCP 调用说明，并改用已公开的类型化 workspace_task 完成只读探测后继续；没有绕过安全确认，也没有把未知原因解释成服务器故障。

公式依据：上传 g-xTB SI148/149/153；原胞变换依据 PySCF `pbc.tools.k2gamma`；完整自旋轨道响应对照 PySCF `soscf.newton_ah`。WS 的 Coulomb 收敛论证参见 Sundararaman/Arias, Phys. Rev. B 87, 165122 (2013)。本轮没有把其收敛结论自动移植给经验 g-xTB 的三维金属模型。

## 最终回归状态

最终源码上的定向回归全部通过，总计 40 个普通单元/集成/文档测试：

| 验收组 | 结果 | 原始记录 |
|---|---:|---|
| Newton 恢复、检查点、舍入误差回归 | 8/8 | `final-recovery.*` |
| real-orbital Hessian/稳定性基础控制 | 7/7 | `final-stability.*` |
| 独立复数两动量 MFX | 3/3 | `final-exchange.*` |
| 解析金属能带镜像分辨极限 | 1/1 | `final-exchange.*` |
| 有限 BvK/交换理论控制 | 4/4 | `final-exchange.*` |
| WS BO 控制 | 4/4 | `final-exchange.*` |
| WS MFX 控制 | 3/3 | `final-exchange.*` |
| 库文档测试 | 10/10 | `final-doctests.*` |
| 不启用 gxtb-audit 的普通 CPU 库编译 | 通过 | `final-cpu-check.*` |

所有最终运行的源码前后指纹一致。普通 CPU 编译只证明构建通过，数值结论依据上列非空测试及独立材料级记录。40 项包含文档中的预期编译失败测试；它们按声明行为成功。没有执行全工作区或 GPU 总回归，也没有性能提升声明。

本轮完成的软件修复范围是：舍入误差下的线搜索错误、负模候选到 Newton 的状态交接，以及预算耗尽时的候选保留和显式续算。实际 LiC6 已获得更低且可独立重启的严格 UHF 驻点。其最低实轨道模仍未达到残差门槛，三维物理模型和电压均未验收。

全部既有工作区改动予以保留；未提交、未部署、未修改 Hamiltonian 或参数。
