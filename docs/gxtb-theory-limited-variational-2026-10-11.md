# g-xTB 理论范围约束下的变分与有限 BvK 周期验收实验

日期：2026-10-11（Asia/Tokyo）。仓库：`ctb.rs`。状态：**本轮明确检验的实现恒等式通过；完整周期 g-xTB 模型与电子基态、电压验收继续开放。**

## 研究分界及理论来源

官方 g-xTB 开发仓库（https://github.com/grimme-lab/g-xtb）将现行实现描述为近似 ωB97M-V/def2-TZVPPD 性质的预备版半经验方法，并注明当前代码相对于第一版预印本有显著变化。2025 年第一版方法预印本（https://www.cambridge.org/engage/chemrxiv/article-details/685434533ba0887c335fc974）包含自适应原子轨道、近似屏蔽 Fock 交换、至四阶电荷涨落、ACP 和电荷相关排斥等构件；官方 2.x 发布说明（https://github.com/grimme-lab/g-xtb/releases）则指出参数化及模型已经有大幅修改。因此论文表达、特定发布版可执行代码和仓库中实际实现必须分别标记来源。以上公开资料不足以证明任何特定的周期 Bloch 交换、BO 或 AES 物理算子具有适当的热力学极限。

因此分开两道门槛：

1. **给定当前有限 g-xTB 泛函的实现一致性**：在真实 AO 重叠度量下，固定几何，使用精确整数电子数和零温占据，要求完整能量的一阶、二阶轨道变分等于物理 Fock 及其响应。测试包含当前生产 TB、AES、交换、电荷相关排斥和 native revD4 的唯一能量所有权；MFX/OFX 的诊断账本项绝不再次加到 combined KFOCK。
2. **现有有限 BvK 电子超胞的表示一致性**：从独立准备的 Li bcc 原胞 Γ 和双胞 Γ 一电子矩阵构造 $k=0,\pi$ 离散 Bloch 扇区；比较 AO 度量、本征谱以及同一双胞冻结电子态的完整物理 Fock 平移协变性。这里并未独立构造带 $k$ 标签的 AES、MFX/BO、自洽电荷泛函。

不以小分子拟合强行修补晶体相能量；不给算法引入有限温度 smearing、level shift 或人为轨道占据；不通过调参消除当前 LiC12 负曲率。所有测试为显式 opt-in 审计，没有生产公式修改。

## 实验 A：完整 g-xTB 能量、Fock、轨道 Hessian

测试源码：`crates/tb/tests/gxtb_variational_theory_gate.rs`；
证据：`benchmarks/gxtb-theory-variational-20261011/full-gates.{stdout,stderr}`、`evidence.json`。

选择独立的 $S$-正交轨道 $C$，按列填入精确 $f=0,1$（单自旋）或 $f=0,2$（限制自旋），由 $P=CfC^T$ 生成纯 Slater 密度，并验证每一通道的 $\operatorname{Tr}(PS)=N$。采用真实的 $S\ne I$ 非正交 AO 基。每次位移在允许的 occupied/virtual 子空间作严格正交旋转：$C(\theta)=C U(\theta)$，因此整个测试路径都精确保留电子数、占据本征值和 Slater 幂等性。

比较独立标量能量中心差分、`Tr(F δP)`、解析 $2(f_i-f_j)(C^TFC)_{ji}$，以及包含 orbital-gap/moving-frame 项的完整物理 Hessian-vector 曲率。对 $h=0.005,0.0025$ rad 进行四阶 Richardson 外推；保留各单独步长合理的 $O(h^2)$ 截断界。包括单独 α、单独 β、α/β 同向、α/β 反向和真正跨原子的电子转移，检测混合自旋及电荷响应。

测试物理表示包括有限 LiH、有限 LiC 开壳层、周期 bcc Li、LiC6 原胞 13/12、自旋不平衡 LiC12 原胞 25/24、**LiC12 双胞平衡 UHF 49/49**、石墨原胞平衡 UHF。将奇电子原胞（LiC12 的 25/24）与 96-C 所需的平衡总自旋分支分开，避免把奇电子原胞错误当成平衡晶体态。所有 7 个案例覆盖 **29 个独立方向**。

| 量 | 最大绝对误差 | 案例 |
|---|---:|---|
| Richardson 后总能量导数 / Fock (Ha/rad) | 9.2863×10⁻¹¹ | 有限 LiH 跨原子模式 |
| Richardson 后总能量二阶曲率 / 物理 Hessian (Ha/rad²) | 6.2572×10⁻⁸ | LiC12 双胞平衡 UHF |

非空测试证据：LiC12 双胞跨原子电子转移的 charge-dependent repulsion 方向导数约 **−2.31549×10⁻⁴ Ha/rad**，revD4 pair **−8.85224×10⁻⁵ Ha/rad**，combined KFOCK **−2.56600×10⁻³ Ha/rad**；源码对相关 Li/C 体系的前两项加入显式非零断言。直接用总能量差分恢复物理 Fock，未更改其计算公式。

**含义**：当前版本在这些零温、纯 Slater、固定几何、共线实轨道变化下实现了完整泛函的变分一致性。不同模型项有可能同时具有相同的错误物理定义；该测试不能判断参数是否准确，也不能证明其他变分方向、非共线态或热力学极限正确。

## 实验 B：有限 BvK 一电子 Bloch 与实际周期 Fock

在真实 2-Li 原胞上构造双胞一电子 H0/S，独立从双胞 `(00),(01)` 块构造两个 Bloch 实扇区：

- $M(0)=M_{00}+M_{01}$
- $M(\pi)=M_{00}-M_{01}$

直接比较单胞制备的 $M_{\Gamma}$ 与 $M(0)$，检查双胞平移协变，并用严格正定 AO 度量求广义本征谱，和完整双胞本征谱相对照。

| 指标 | 最大误差 |
|---|---:|
| 原胞 Γ 与双胞 (k=0) 的重叠 S | 3.2863×10⁻¹⁴ |
| 原胞 Γ 与双胞 (k=0) 的 H0 | 2.7311×10⁻¹⁴ Ha |
| 双胞完整广义本征谱 vs 两个 Bloch 扇区 | 5.8176×10⁻¹⁴ Ha |
| 双胞精确 4 电子 Slater 密度的完整 Fock 平移协变性 | 1.8627×10⁻¹⁵ Ha |

对原仓库其他独立测试的复验：

- bcc Li、石墨、LiC6，3 个晶轴与 2×/3× 扩胞，共 24 项 H0/S 原胞 Γ 折叠：最大误差 **3.6415×10⁻¹⁴**。
- 原胞和双胞的完整周期 EHT/ACP/TB1–TB4/AES/combined exchange 固定密度分项 Fock 差分：最大误差 **6.8440×10⁻¹¹ Ha**，生产物理 Fock 与独立分项 Fock 最大偏差 **3.5527×10⁻¹⁵ Ha**。
- 固定壳层电荷 TB1–TB4 在 Li、石墨、LiC6 的 9 项晶胞复制广延性：最大偏差 **2.5674×10⁻¹⁶ Ha/原胞**。

**必要限定**：有限双胞 H0 的数学 Fourier 同构只证明同一个实空间一电子算子的两种表示一致。它没有覆盖带真实复杂相位的独立 (k)-空间 AES/MFX/BO/Fock 自洽核，也没有证明原胞单点 Γ 自洽态与多 (k) 自洽态应相等。后者电子占据、密度与相互作用积分均不同。全 Fock 平移协变是在**同一个固定双胞态**下成立，不能替代独立周期泛函的复制广延性验收。

## 物理问题的剩余归因

对本轮受控范围，未发现一阶/二阶变分公式、周期一电子矩阵折叠和固定壳层电荷 TB1–TB4 复制公式的实现破坏。此前 96-C LiC12 根具有真实负模；较低能逃逸态未严格自洽，且旧 Ritz 搜索存在软模式。将其定为 g-xTB **理论本身错误**缺少依据。

下一轮应先为周期交换/多极静电建立独立的物理定义：从给定 (P_{\mu\nu}(R)) 和 (k)-扇区相位推导一套符合共轭、归一化、WS 域及电荷守恒的有限 BvK 自洽能量与伴随 Fock；显式说明长程与局域项各自的周期求和边界，并以 (k)-网格与扩胞的相同固定密度作核对。特别是论文有限模型的局域交换系数直接用于周期场时，**周期映射方式是新的模型选择**，需要独立物理验证。现有 BO/MFX 固定密度网格诊断（`docs/gxtb-p0-branch-continuation-2026-10-10.md`）已显示大小敏感性。

完成真实周期泛函一致性、SCF 驻点稳定性和跨网格相身份检查后，再用独立高层级周期 DFT 与实验温度效应区分参数问题和 g-xTB 理论表达能力。实验参照是验证域，不作为事后拟合当前电压的修正。

**未验收：** 完整 (k)-空间自洽交换/AES/BO 定义、96-C LiC12 稳定基态、石墨自旋相身份、相结构弛豫、LiC12→LiC6 阶段 II 电压尺寸收敛；所有电压认可标志继续为 null。未修改生产泛函参数、没有提交或部署。

## 精确复现

所有指令由 osku 工作区的 Python subprocess 执行，离线 Cargo 锁文件、vendored overlay 和同一工作树：

```text
cargo test --locked --offline --release --config 'source.vendored-sources.directory="target/response-vendor"' -p tb --features gxtb-audit --test gxtb_variational_theory_gate -- --ignored --nocapture --test-threads=1
cargo test --locked --offline --release --config 'source.vendored-sources.directory="target/response-vendor"' -p tb --test gxtb_periodic_replication periodic_electronic_fock_is_the_derivative_of_the_same_energy -- --exact --nocapture --test-threads=1
cargo test --locked --offline --release --config 'source.vendored-sources.directory="target/response-vendor"' -p tb --test gxtb_periodic_replication gamma_sector_folding_preserves_overlap_and_one_electron_hamiltonian -- --exact --nocapture --test-threads=1
cargo test --locked --offline --release --config 'source.vendored-sources.directory="target/response-vendor"' -p tb --test gxtb_periodic_replication frozen_charge_periodic_replication_is_extensive -- --exact --nocapture --test-threads=1
```

计算数值、原始 stdout/stderr、测试源码及关键生产源码 SHA256 位于 `benchmarks/gxtb-theory-variational-20261011/evidence.json`。仓库另有大量预先存在的未提交修改，记录这些 SHA 可避免把实验误认为干净 HEAD 的结果。
