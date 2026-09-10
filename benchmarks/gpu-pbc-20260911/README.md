# g-xTB resident bulk-PBC：最终验收与性能报告

## 版本与支持范围

最终采用 `freeze-v6.json` 对应的 release-LTO 二进制。本文所有性能数字来自 `release6-*`，没有混用中间候选版本的数据。

- Binary SHA256: `e0e67b2cb60ebec49961e3c8294792932f14897cc627e9d66d88a3f9da8c6598`
- Source manifest SHA256: `710221b45d29699a3d9ad991bf523febc6e120960466dd968f9b1b15980dc65d`
- 完整结果：`summary.json`，SHA256 `b03b8878fa33ed4718c73aeb77efa2e15fc9874a9851c7085003f8f2c5e92e5f`
- 测试日志：`verification.json.gz`，SHA256 `afb2b4f473eb287e7f09b145c095766121f9d21d9520b99b3b13eb53a4306907`

支持实数、restricted、零温整数占据的 bulk Γ 点 resident SCF，最多 1088 AO。周期 image-complete H0、S、多极积分、Ewald 静态算子、排斥核和 ATM 由维护中的 CPU f64 几何准备器构造一次；密度相关 SCF 循环在 GPU 执行。几何或晶胞变化会重新准备静态量。这里保留了明确的 CPU 几何 bootstrap，未宣称整个准备过程都在 GPU。

周期 gradient/stress、非 Γ 点采样、chain/slab、unrestricted 和不兼容的 host solver 扩展仍显式拒绝。历史 `MeasuredCrossover` 对 PBC 选择 CPU；使用 resident GPU 需要显式选择 `WebGpuF32ResidentScfRequired`。

## 测量方法

机器为 Mac Studio，Apple M4 Max，16 CPU cores（12P+4E）、40-core GPU、128 GB unified memory，Metal 后端。版本信息保存在 `environment.json`。

CPU f64 和 resident GPU f32 使用同一个冻结二进制、相同结构、物理模型与收敛设置。主表的 CPU 数值线程固定为 1；另做 8/16 线程 CPU 对照，GPU host thread 固定为 1。各点按 CPU→GPU、GPU→CPU 两种顺序串行运行。PBC steady fresh-state 每个进程取 5 次、丢弃首次，合计每后端 8 个计时样本；咖啡因、restart 和新会话测试每进程 3 次，丢弃首次；geometry-update 每进程预热后测 3 次更新。

定义 speedup = CPU time / GPU time，大于 1 表示 GPU 更快。这里测量的是满足收敛标准的完整计算用时，CPU/GPU 的迭代轮数允许因 f64/f32 轨迹而不同。它不能直接解释为单个 kernel 的吞吐比。

## TiO2 steady fresh-state

每次重置电子初猜，复用已准备几何和设备。此表不含首次 prepare/device 初始化。

| Rutile 体系 | 原子数 | AO | CPU 1-thread / ms | GPU / ms | Speedup | SCF CPU/GPU |
|---|---:|---:|---:|---:|---:|---:|
| 基础晶胞 | 6 | 34 | 3.04 | 31.27 | 0.097× | 20 / 20 |
| 1×1×2 | 12 | 68 | 6.16 | 53.06 | 0.116× | 18 / 18 |
| 2×2×2 | 48 | 272 | 71.85 | 104.69 | 0.686× | 12 / 11 |
| 3×3×2 | 108 | 612 | 569.18 | 298.11 | 1.909× | 9 / 8 |
| 4×4×2 | 192 | 1088 | 2505.41 | 869.06 | 2.883× | 10 / 7 |

在这组采样中，PBC fresh-state 的 CPU 单线程/GPU 交叉区间位于 272–612 AO。小体系仍由 CPU 占优。

## 多线程 CPU 对照

以下均为独立反向顺序配对的 steady fresh-state 结果，每个后端/线程配置 8 个 warm 样本。

| AO | CPU 线程预算 | CPU / ms | GPU / ms | Speedup |
|---:|---:|---:|---:|---:|
| 612 | 8 | 311.01 | 297.30 | 1.046× |
| 612 | 16 | 317.38 | 297.00 | 1.069× |
| 1088 | 8 | 1372.01 | 870.14 | 1.577× |
| 1088 | 16 | 1095.53 | 871.37 | 1.257× |

1088 AO 对 16 线程 CPU 的完整范围为 CPU 1089.28–1122.75 ms、GPU 867.05–876.03 ms。当前机器上，大周期体系的 GPU 优势也出现在多线程对照中。该结论限定于本机、这些结构及此测量协议。

## 生命周期成本

| 体系与模式 | CPU 1-thread / ms | GPU / ms | Speedup |
|---|---:|---:|---:|
| 612 AO device restart | 263.51 | 50.19 | 5.251× |
| 1088 AO device restart | 1300.70 | 271.74 | 4.787× |
| 612 AO geometry update | 3064.96 | 2620.92 | 1.169× |
| 1088 AO geometry update | 8325.39 | 5518.88 | 1.509× |
| 1088 AO 新建会话：prepare + SCF | 7020.43 | 5600.18 | 1.254× |

geometry-update 包含结构替换和重新准备，不能与 steady SCF 混为同一计时窗口。新建会话一行采用后续新会话的中位数；两次进程内首次计算分别为 CPU 7195.68/7184.89 ms，GPU 5728.60/5722.25 ms。进程启动及结构文件解析位于内部计时窗口之外。

所有 warm fresh-state/restart GPU 观测均未重新分配 GPU buffer、编译 pipeline 或请求 device。原始文件还保留每次迭代数、传输计数、时间范围及进程峰值 RSS。RSS 包含整个进程的准备工作，不能当作独立显存占用或单次操作内存增量。

## 咖啡因有限体系回归

同一个最终二进制，CPU 仍为单线程，steady fresh-state。每个后端取 4 个 warm 样本。

| 咖啡因分子数 | 原子数 | AO | CPU / ms | GPU / ms | Speedup | SCF CPU/GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 66 | 7.42 | 45.23 | 0.164× | 14 / 14 |
| 2 | 48 | 132 | 37.64 | 91.74 | 0.410× | 16 / 16 |
| 4 | 96 | 264 | 191.92 | 236.85 | 0.810× | 16 / 17 |
| 6 | 144 | 396 | 520.59 | 344.12 | 1.513× | 16 / 15 |
| 8 | 192 | 528 | 1095.21 | 544.92 | 2.010× | 16 / 15 |
| 12 | 288 | 792 | 3432.76 | 903.58 | 3.799× | 17 / 18 |

本次采样的有限团簇交叉区间为 264–396 AO。咖啡因12 的 GPU 多执行一轮 SCF，仍取得 3.80× 完整计算加速。

## 实现与修复

周期路径使用完整 image sums 和周期 Ewald sd/dd/sq GPU 收缩，保留 self/reciprocal 项及多极矩排列。PBC local KFOCK 保留 onsite lambda、rotational 项和 live shell-charge derivative，排除有限体系专有的 interatomic density/BO 项。排斥和 D4 的电荷响应继续在 GPU 执行，几何静态 D4/ATM 按几何生命周期缓存。

修复了 Jacobi 工作缓冲被 geometry pool 与 canonical 子问题重复占用的问题；几何替换明确使旧 resident graph 失效；device-only restart 的失败重试保存真实 GPU 密度副本，并保留通过验收的 robust solver tier。周期刚性电荷响应使用允许较小逆曲率步长的 secant 修正，仍由原始物理 Fock 残差控制接受。

性能优化包括 64-lane 并行 Mulliken 归约、FMA/TwoSum 补偿、已收敛 pivot 的恒等旋转快速路径、SCF 精度下对称 Jacobi tile 的单侧计算及镜像写回，以及基于前次收敛轮数的有界提交批次。严格 canonical 子问题保留原有双侧算术顺序，以满足既有能级精度门限。完整数学边界、失败案例及撤回候选见 `METHOD.md` 和两个 development/optimization evidence archives。

## 验收

维护回归：1288 passed、0 failed、7 ignored。七项 ignored 包括原有四项和三个显式 release acceptance 测试；这三个已单独运行，全部通过。串行部分 48.188 s < 55 s，最慢单测 6.943 s < 8 s，CPU partition 7.518 s < 30 s。增量测试构建 0.190 s；release-LTO 冻结构建另计，不能混用两种构建时间。

Production `webgpu` 与 `webgpu,gxtb-audit` 检查均为 0 warnings；冻结 benchmark binary 构建也是 0 warnings。测试构建仍有 19 条既存 warnings，本次未清理这些无关项。Doctest 5/5，通过。

最终 23 个基准点和 4 组多线程对照全部通过。10 个独立 CPU f64 terminal audits 全部通过，并验证审计运行的 energy/cycle 前缀与未审计运行一致。

| 数值量 | 最大观测误差 | 保持不变的门限 |
|---|---:|---:|
| TiO2 CPU/GPU 总能量 | 2.7271e-6 Eh | 每点 2e-5 或 5e-5 Eh |
| 咖啡因 CPU/GPU 总能量 | 3.0917e-5 Eh | 每点 2e-5 或 5e-5 Eh |
| 原始 Fock residual | 1.0922e-5 | 2e-5 |
| Metric error | 5.8079e-7 | 2e-6 |
| Density-projector error | 1.2666e-7 | 2e-6 |
| Electron-count error | 3.6276e-6 | 5e-5 |

能量门限按 AO 数分段：不超过 528 AO 为 2e-5 Eh，更大体系为 5e-5 Eh。误差表中的最大值来自不同测试点。

复现入口为 `run.py`、`thread_sweep.py`、`benchmarks/gxtb-fast-regression.py`。两个执行顺序中四次进程运行的原始结果、输入哈希、二进制哈希、线程控制和 RSS 均保存于对应 JSON。三个 PBC release tests 使用 `cargo test --offline --release -p tb --lib --features webgpu periodic_resident -- --ignored --nocapture --test-threads=1` 单独执行。

## 提交打包与原始证据

`benchmark-evidence.tar.gz` 包含本轮全部 380 个 JSON 证据文件，包括最终 143 个 `release6-*` 文件、各阶段 freeze、汇总、环境及打包验证记录。每个成员的原始字节均按 `benchmark-evidence.sha256` 校验。归档路径以仓库根目录为基准；在独立目录中安全解包即可重建原始目录。可读的最终 `summary.json`、`freeze-v6.json`、`environment.json`、`verification-summary.json` 和 `packaging.json` 另行纳入提交，未修改全局忽略规则。

归档 SHA256：`c4074c433b0d10443824ac29f0993e451ab1a8aaaf29043878b3483a9138bac5`。

提交前仅删除了 `pbc_resident_tests.rs` 末尾一个多余空行。实测 v6 源码及二进制 provenance 保持原记录；最终打包源码 manifest SHA256 为 `7acc10c6817b92f89ca834f63f7e7a5176794295b58ce5fbfe2bc64094cff450`。重新构建确认 production 二进制与实测版本逐字节一致。打包树再次运行 maintained gate：1288 passed、0 failed、7 ignored，构建 5.316 s、串行 47.727 s、最慢 6.933 s、CPU partition 7.487 s，全部满足原门限。完整差异、哈希和重跑日志保存在 `packaging.json`。
