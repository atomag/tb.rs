# Direct WGSL periodic nuclear-response track

Status on 2026-09-24: production wiring and retained-graph optimization complete. The original scoped release acceptance passed 69 tests. The final memory-optimization selection passed nine tests, the precompiled library check and the 1088-AO memory-cap/replay benchmark. The graph consumes accepted resident SCF state and raw geometry/model inputs. CPU response coefficient programs and explicit CN/charge Jacobians have been removed from the production response path. Independent CPU implementations remain as test oracles.

| Owner | Direct GPU numerical gate | Production routing |
|---|---|---|
| Repulsion | passed, including energy-consistent and historical self-image modes | connected |
| D4 pair / ATM / reference CN | passed | compact device task-domain graph |
| TB1 / TB2 / TB3 | passed | connected |
| CN reverse | passed | internal, D4 and q-vSZP channels connected |
| AES / Ewald | passed | accepted quadrupole ordering preserved |
| EEQBC primal / transpose reverse | passed | connected to dual q-vSZP descriptors |
| H0 / Pulay / q-vSZP integral response | passed | device shell-mask expansion; shared Jet scratch capped at 16 MiB |
| H0 anisotropy | passed | translated-self field adjoints corrected |
| Integer final reduction / lifecycle | passed | reset, recovery and invalidation verified |

Full Cartesian acceptance checks all 18 components of distorted TiO2 against independent tight f64 SCF energies at h=2e-4 bohr. Maximum GPU/FD error is 3.42760148397403e-6 Eh/bohr; CPU/FD error is 2.652604887479204e-8. The original 3e-5 gate was retained. Warm reset/response has zero new device requests, pipelines, buffers or staging allocations; total readback is 2708 bytes.

Acceptance exposed and fixed two shared periodic derivative defects: omitted translated-self H1 field adjoints, and half-weight repulsion CN/strain derivatives inconsistent with the doubled diagonal scalar matrix. The historical repulsion derivative convention remains explicitly selectable. Restricted fixed-density reconstruction now initializes g-xTB reference occupations.

D4 response, internal/D4 CN reverse, and q-vSZP CN reverse now use bounded 4096-record windows and compact integer image-product groups. This removed two 149,385,216-byte CN record bindings that exceeded the 128 MiB WebGPU storage-binding limit at 1088 AO. Native submissions are split every 128 stages with queue-ordered device scratch dependencies. Public compatibility sigma assignment and independent physical affine-strain derivatives remain separate contracts.

The commit-isolated precompiled library check passes with 193 SPIR-V compute entries. EEQBC compensated strain accumulation remains compatible with the SPIR-V backend.

The retained-response memory track reduced the 192-atom / 1088-AO graph from 741,620,036 B to 227,424,388 B (69.3341%). Peak GPU-process RSS fell from 2,694,234,112 B to 1,248,624,640 B. Three warm samples give a median 5.422638667 s against the historical GPU baseline 16.032963417 s. Changes comprise device H0 shell-product expansion, shared spherical-Jet lifetime, bounded numerical workspaces, direct endpoint gathers, compact D4 groups with shared pair-image ranges, and ordered image-list interning. A 256 MiB retained-memory cap and stable-replay size check now guard the 1088-AO fixture.

Commit-isolated validation passes 29 direct-WGSL tests, full six-atom periodic gradient/stress replay, the 1088-AO 256 MiB retained-memory cap, and the precompiled library check. Six-atom maximum errors are `1.5214007279890605e-5` Eh/bohr for the gradient and `1.863829854741733e-7` for public stress; replay readback is 2,708 bytes with zero new buffers or pipelines. The exact staged 1088-AO graph retains `227,424,388` bytes.

See `docs/gxtb-direct-wgsl-response.md` and `var/direct-response-acceptance/memory-final-1088.json` for exact scope, before/after metrics, allocation breakdown, source hashes and evidence logs. The original 69-test acceptance and earlier CPU/GPU timings remain historical records.
