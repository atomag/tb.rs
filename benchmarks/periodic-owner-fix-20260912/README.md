# Periodic resident owner repair — 2026-09-12

## 修复范围

本轮修复四个已复现的错误，保留原有物理模型、收敛容差和 Jacobi 12/16 sweep 预算。

`gxtb/system.rs` 保存 preparation 实际使用的 canonical structure。原来对已经 canonicalized 的坐标再次执行逆晶格/正晶格变换，再做浮点全等比较，会错误拒绝原 prepared owner，触发第二次 CPU H0/EHT 和多极积分构造。新测试同时检查 Arc identity、1e-10 的位置/晶胞变化及 response capability 升级。

`backend/webgpu/gxtb_potential.rs` 将 GPU 生成的 TB1/TB2/TB3 planes 在设备内复制到统一 packed static owner，并重定位所有 offset。旧独立 TB passes 使用正确 device buffer，实际 fused Fock/energy consumers 却仍读只有 compact host prefix 的 buffer，TB offset 为零并与 onsite plane 重叠。新回归直接检查实际 fused owner；生产路径无 dense host staging 或 matrix readback。

`gxtb_periodic_aes_static_main.wgsl` 对 same-atom pair 显式保留零位移。真实 rutile fixture 的旧 AES 自相互作用项出现 -9.409994e13，CPU oracle 为 -1.6943439e-3；修复后的完整 operator 最大误差为 2.7939677e-8。原零距离阈值保持不变。

`backend/webgpu/gxtb_prepared.rs` 在 onsite 写入前用 GPU clear_buffer 清零复用的 H0 accumulator。旧 kernel 只重写对角线，后续 periodic pair accumulation 会叠加上一次几何的非对角矩阵。红测试同几何首次复用产生 0.3559906 Eh 误差；修复后三次复用的完整 Hamiltonian 与首次结果逐元素一致。

生命周期 benchmark 现为 CPU 和 GPU 同时显式请求 Energy response，并在 prediction 中记录该能力。Gradient 默认请求与当前 bulk resident 支持范围不匹配；公共 API 的能力边界未改动。

## 验收

三项显式 release acceptance 全部通过：34/68/1088 AO，fresh state、device restart、三次位移、晶胞应变、周期等价位置，以及独立 f64 Fock/canonical state 检查。1088 AO fresh 能量误差为 1.9590967e-5 Eh，三次位移分别为 1.8815954e-5、1.9355015e-5、1.8473627e-5 Eh，均满足原 5e-5 Eh 门限。

Maintained gate 最终为 175 serial passed、7 ignored、1118 CPU passed，0 failed。Serial 51.4897 s < 55 s，最慢单测 7.0380 s < 8 s，CPU 6.8187 s < 30 s。Doctest 5/5，公开 geometry transaction/state ownership 15/15，webgpu,gxtb-audit production check 和 git diff --check 通过。

首次 maintained 运行因 55 s 总限中断，已完成 174 项且无断言失败。定位后仅删掉 W-only NaCl fixture 中未被该断言使用的 density-only derivative 计算；density-only case 仍完整计算和验证该响应。全部测试、数值断言及时间限均保留。此次 test-only 清理后重建的 production benchmark 二进制与实测冻结版逐字节一致，见 post-test-cleanup-provenance.json。失败证据保留在 maintained.json 和 proofs/。

## Benchmark 方法和结果

同一 release-LTO 二进制、Energy response、CPU 数值线程固定为 1、sygvd、相同收敛设置。每点 CPU→GPU 和 GPU→CPU 两种进程顺序串行执行，每进程 3 次运行，丢弃首次。Geometry update 为预热后 3 次位移（0.002/0.004/0.006 Bohr），包含 replace_structure 和重新 preparation；两种顺序提供每后端 6 个 update 样本。其余模式每后端 4 个 warm 样本。独立末态审计另行运行并校验 energy/cycle 前缀一致，不混入计时窗口。

| AO | 模式 | CPU / ms | GPU / ms | CPU/GPU |
|---:|---|---:|---:|---:|
| 612 | runtime-fresh | 574.628 | 301.483 | 1.906x |
| 612 | geometry-update | 2248.792 | 579.473 | 3.881x |
| 612 | fresh-session | 2237.781 | 754.311 | 2.967x |
| 612 | device-restart | 264.384 | 49.757 | 5.313x |
| 1088 | runtime-fresh | 2529.715 | 1115.743 | 2.267x |
| 1088 | geometry-update | 6875.904 | 1870.900 | 3.675x |
| 1088 | fresh-session | 5715.505 | 2576.435 | 2.218x |
| 1088 | device-restart | 1322.426 | 156.736 | 8.437x |

以上为中位数。Fresh-session 包含每次新会话的 prepare + SCF；这里报告进程内 warm 新会话，进程启动/输入解析在计时窗口之外。所有原始第一次运行、范围、RSS、迭代数和传输统计均保留。

612 AO update 的 GPU 范围为 572.921–581.602 ms，1088 AO 为 1525.022–1880.096 ms。Steady fresh 的 CPU/GPU cycles 分别为 9/8 和 10/9，restart 分别为 3/2 和 3/2。加速比衡量满足收敛条件的整个操作，不能作为单 kernel 吞吐比。

8 个点全部通过，最大 CPU/GPU 能量差为 1.9678082e-5 Eh。两个独立 geometry-update terminal audits 的 raw Fock residual 为 3.0851609e-6（612 AO）和 2.9322861e-6（1088 AO）；metric/projector/electron gates 也通过，重复 state 查询 readback 为零。

## Resident 和流量边界

全部实测 GPU 进程日志中均未出现第二次 CPU H0/EHT 或 S/multipole/H1 构造。Warm runtime-fresh/device-restart 的 buffer allocations、pipeline compilations、device requests 均为零。

完整 geometry update 尚有额外初始化流量：612 AO 每次 host API 写入约 2.339 MB；1088 AO 第一次为 6.513 MB，后两次约 60.719/60.738 MB。这里包含 initialization_bytes + upload_bytes；它们属于 API payload，不能当作物理总线流量。相应 GPU→CPU payload 分别为 38,392 B，以及 68,184/204,584/204,584 B。本轮未对额外初始化流量做逐 buffer 归因，因此未宣称整个 update 已达到 compact-only 目标。

历史 release6 的 1088 AO steady GPU 为约 869 ms、7 轮；当前为约 1116 ms、9 轮。当前数据不支持 steady SCF 提速的说法。本轮改进重点是正确的设备几何重建。历史版与当前版的 preparation capability 不同，历史 preparation wall time 不作为隔离 A/B 结论。

## 证据与复现

实测二进制：target/periodic-owner-fix-20260912/lifecycle-bench

Binary SHA256: 1c2512a44ef02f0854300779e10c27ced3aa50fca1a3e098fd8c7fe58a457707

源文件 manifest、build 命令和 hash 位于 freeze.json。summary.json 包含完整汇总；fixed-*.json 保存四种顺序/后端组合的原始数据及审计；proofs/ 保留红/绿测试、release、documentation 和公开接口测试日志。

复现示例（使用未占用的新 label，避免覆盖证据）：

```text
python3 benchmarks/periodic-owner-fix-20260912/run.py recheck-geometry-1088 --binary target/periodic-owner-fix-20260912/lifecycle-bench --fixture bench_data/pbc_supercells/TiO2_4x4x2.poscar --ao 1088 --mode geometry-update --repeats 3 --audit
```

当前修改未提交。
