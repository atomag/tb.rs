# Li⁰–苯：g-xTB 与 ωB97M-V 结合能偏差的最小审计（2026-10-13）

## 结论与作用域

在相同冻结几何与中性双重态下，分片修复后的 g-xTB 在 Li 到苯环平面
2.2、2.8、3.6 Å 时，对独立 ωB97M-V/def2-SVP 的结合能误差分别为
**+0.477308、+0.328703、+0.270462 eV**。改进 EEQBC 远程可分性
只令这三个点的结合能变化约 -0.775、-1.677、-4.482 meV。

**新证据排除将全部误差简单归因于短程原子对排斥：**
在 3.6 Å，原模型排斥结合能贡献已降为 +0.0053945 eV，
而总结合能仍为正，距 DFT 约 +0.27046 eV。原始 owner 账本中
ACP/EHT、近似交换、TB 电荷项和色散随距离强烈补偿。
每个 owner 的作用依赖于整套自洽模型，现有实验不能唯一分配
各个物理项相对于 DFT 的误差，也不能用删除某项来推导新参数。

此次仅新增两个 opt-in Rust audit 测试和一个孤立 DFT 参考脚本，
未修改生产 Hamiltonian、参数、SCF 策略、周期模型或电压接纳判据。

## 固定的输入和方法

- 苯：C–C 1.40 Å，C–H 1.09 Å，Li⁰ 在环心法向的指定高度，
  无核几何优化；全部三个点为总电荷 0、一个未成对电子，0 K。
- DFT：PySCF 2.13.1，LibXC 7.0.0，UKS ωB97M-V/def2-SVP，
  density-fitting，XC grid level 2、NLC grid level 1，VV10 开启；
  `conv_tol=1e-9` Ha；同一保存的苯与 Li⁰ 单体能量作为共同零点。
- 2.2 Å DFT 点来自
  [2026-10-12 已完成诊断](gxtb-molecular-periodic-model-diagnosis-2026-10-12.md)；
  2.8 和 3.6 Å 是本次新增的两次独立 DFT SCF。
- g-xTB：Rust CPU f64，零电子温度，精确同原子顺序与电子数；
  原 EEQBC2025 对照选用正式默认，修复版显式选用
  `Gxtb::with_eeqbc_fragment`。全部原子计数/自旋态/收敛受到单测检查。
- 结合能均为 `E(Li-C6H6)-E(C6H6)-E(Li0)`；负号表示结合有利。
  不跨 DFT 与 g-xTB 比较总能量的绝对零点。

## 最小距离对照

| R / Å | ωB97M-V / eV | 原 g-xTB / eV | EEQBC-Fragment / eV | 修复后误差 / eV |
|---:|---:|---:|---:|---:|
| 2.2 | -0.1373641454 | +0.3407190399 | +0.3399437961 | **+0.4773079415** |
| 2.8 | -0.1352447686 | +0.1951354670 | +0.1934583627 | **+0.3287031313** |
| 3.6 | -0.0724222786 | +0.2025220229 | +0.1980402009 | **+0.2704624795** |

三个点的 DFT 均收敛，VV10 实际启用。修复后 g-xTB 三个
SCF 均收敛，均为 2 个独立自旋通道，各 13 个 SCF cycle。

### Li Mulliken 净电荷

| R / Å | ωB97M-V / e | 原 g-xTB / e | Fragment / e | Fragment − DFT / e |
|---:|---:|---:|---:|---:|
| 2.2 | -0.1941054001 | -0.1982140110 | -0.1981923184 | -0.0040869183 |
| 2.8 | -0.1191107016 | -0.1304346119 | -0.1304773062 | -0.0113666045 |
| 3.6 | -0.0387213384 | -0.0398418273 | -0.0399117491 | -0.0011904107 |

原子净电荷非常接近仍与较大的能量误差共存。
Mulliken 布居不提供密度形状、交换能或 Pauli 相互作用的唯一信息。

## 原 g-xTB 结合能差的 owner 账本（eV）

| Owner | 2.2 Å | 2.8 Å | 3.6 Å |
|---|---:|---:|---:|
| current-charge repulsion | +0.934035 | +0.116116 | +0.005394 |
| EHT | -0.466538 | -0.132577 | +0.152374 |
| ACP | -0.302017 | +0.434664 | +0.255730 |
| TB1 | +0.154429 | -0.091655 | -0.080765 |
| combined Fock exchange | +0.040596 | +0.138174 | +0.038655 |
| spin polarization | +0.072903 | +0.024630 | +0.002032 |
| revD4 dispersion | -0.076508 | -0.214802 | -0.127210 |
| 其余 TB2/TB3/TB4/AES/H1 | 详见 JSON | 详见 JSON | 详见 JSON |

各点账本与原 g-xTB 结合能的闭合误差均小于
`4e-12 eV`。此表严格属于 **g-xTB 内部能量账本**，
不是 DFT-g-xTB 跨方法的物理能量分解。
其余项和上述项之间的抵消会随参数化或自洽密度改变。

## 进一步排除项

1. **Rust 与发布版差异。** 用
   `ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb`
   （2026-05-14 ARM64 发布版 SHA256
   `874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`）
   独立计算 2.8 Å，官方总能 -239.690904353304 Ha，
   Rust 原模型 -239.69090435319848 Ha，绝对差
   **1.0553e-10 Ha**。此前 2.2 Å 的发布版/移植实现也已对齐。
2. **EEQBC 远距离传输。** 分片修复的能量改变量在全部三个接触点
   仅为 meV 量级。远距离预处理电荷修复经此前 SCF 与矩阵分块检查，
   但无法修复已存在的约 0.27–0.48 eV 接触能误差。
3. **显著的 SCF 实轨道不稳定。** 修复版 2.8 Å 双重态执行了
   独立的有界实轨道 Hessian 搜索：40 次 Hessian-vector product、
   81 次 Fock 计算；最低 Ritz 曲率 **+0.1604357182 Ha/rad²**，
   residual **2.0598689e-7**，Ritz 收敛且状态为
   `NoNegativeModeResolved`。未发现经标量能量曲率验证的负模。
   这不排除其他 SCF 根、复轨道/非共线扰动或全局更低能态。
4. **DFT 网格与基组。** 2026-10-12 的 2.2 Å 独立检查中，
   ωB97M-V 两档网格相差约 0.00119 eV；
   PBE0/def2-TZVP Boys–Bernardi CP 修正仅 0.002639 eV；
   PBE0/def2-TZVP+CP 结合能 -0.141804 eV。
   当前的偏差远超过已测数值网格和 CP 敏感度；
   未声称 ωB97M-V 自身的完整基组极限。

## 结论与剩余最小因果实验

本次确定：错误随距离系统性存在；两种模型在 Mulliken Li 布居上
较为相似；修复 EEQBC 只改变几 meV；官方发布版也有同样的
2.8 Å 原模型能量；2.8 Å 修复版在受限实轨道扰动空间内未发现负模。

下一步若要推进参数或理论改进，优先检查 **ACP 与 EHT 的短中程
能量平衡、近似交换及 revD4 色散的密度/距离依赖**。有解释力的
后续实验应固定相同 R 与电子态，采用可重复的局部 parameter
sensitivity/重新自洽对照和独立高水平能量分解或更大基组；
简单扣掉某个 owner 的定值无物理资格。

仍需检查可能的其他开壳层分支、完整电子态/几何优化、
更高精度的大基组 DFT，以及周期 LiC6 端点。结合能偏差
**不能直接换算为固态插锂电压修正**；`admitted_voltage_V=null`。

## 新产生的数据、复现入口

- [完整对比和 owner 分解](../benchmarks/gxtb-lipah-minimal-20261013/comparison.json)
- [Rust 3 点实验](../benchmarks/gxtb-lipah-minimal-20261013/rust-results.json)
- [DFT 2 点新结果和 2.2 Å 旧参考](../benchmarks/gxtb-lipah-minimal-20261013/wb97mv-results.json)
- [发布版单点](../benchmarks/gxtb-lipah-minimal-20261013/native-2p8.json)
- [稳定性探针](../benchmarks/gxtb-lipah-minimal-20261013/stability-results.json)
- [DFT 复现脚本](../benchmarks/gxtb-lipah-minimal-20261013/wb97mv_two_distance.py)

Rust 新增的两个 opt-in 测试位于
`crates/tb/tests/gxtb_fragment_transferability.rs`：
`molecular_li_minimal_contact_curve_diagnosis` 和
`molecular_li_corrected_2p8_real_stability_probe`；
均使用 `--ignored --exact --nocapture` 单独选择。
2026-10-13 测试汇总：Rust **2/2**、PySCF **2/2**、
官方二进制 **1/1**，全部成功或正常收敛。
没有提交、部署、周期电压资格或性能基准声明。
