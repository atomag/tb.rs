# g-xTB Paper and Binary Analysis

Date: 2026-06-10

This note records the current g-xTB evidence from the public preprint, supporting
information, and the `ref/xtb-gxtb` binary package. It is intended as the starting
point for a pure Rust implementation in this repository.

## Non-negotiable evidence and container policy

- Read the g-xTB paper and SI only from the rendered page PNGs under
  `tmp/pdfs/`. Do not parse the PDFs and do not consult OCR, extracted text, or
  manually transcribed equation files: known transcription errors are fatal to
  recovery work. Rendered images are the only paper/SI oracle.
- Use the symbol-rich x86-64 release as the primary binary recovery oracle.
  Triage symbols and xrefs with Rizin, use native-amd64 headless Ghidra for
  whole-program ownership and focused decompilation, and use GDB/QEMU for live
  call and descriptor confirmation.
- Docker is only the amd64 emulation/reverse-engineering host. Every newly
  created recovery container must use all of the following flags; no reduced
  capability recipe is valid:

  ```sh
  --platform linux/amd64 \
  --privileged \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --security-opt label=disable
  ```

  Before accepting a capture, verify the live container reports privileged
  mode, `CAP_SYS_PTRACE`, and unconfined seccomp/AppArmor. Do not treat Docker
  as a code-separation boundary; the repository remains mounted from the host.

### Canonical x86 recovery workflow

Start or recreate every x86 recovery container from this exact security
baseline. The image name may change, but the capability and security flags may
not be omitted:

```sh
docker run --rm -it --platform linux/amd64 \
  --privileged \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --security-opt label=disable \
  -v "$PWD:/work" -w /work IMAGE
```

Verify the effective configuration before trusting any live trace:

```sh
docker inspect CONTAINER --format \
  'privileged={{.HostConfig.Privileged}} caps={{json .HostConfig.CapAdd}} security={{json .HostConfig.SecurityOpt}}'
```

The accepted output must contain `privileged=true`, `CAP_SYS_PTRACE`,
`seccomp=unconfined`, `apparmor=unconfined`, and `label=disable`.

Use the tools in this order:

1. **Rizin for cheap whole-binary triage.** Run `aaa` once, resolve the exact
   symbol, then record `afi`, callers (`axt`), callees (`axf`), and focused
   disassembly (`pdf`/`pd`) before requesting decompilation. Prefer the x86
   release even when an ARM fixture exists because its ELF symbols and Fortran
   variants preserve substantially more ownership information.
2. **Native-amd64 Ghidra for ownership and implementations.** Import and fully
   analyze the x86 binary once into a persistent project. Reuse that saved
   project with `-process ... -noanalysis`; run `ExportOwnershipGraph.java` for
   the call graph and `ExportRequestedFunctions.java` for only the concrete
   `.A`/`.V` implementation variants. Do not repeatedly analyze the static
   executable or ask the decompiler for the entire 62 KiB singlepoint body.
3. **QEMU plus GDB for live causality.** Start the x86 executable with
   `qemu-x86_64 -g PORT`, attach `gdb-multiarch` with
   `target remote :PORT`, and use symbol breakpoints/counters to prove which
   recovered functions execute on the released route and in what order. A
   symbol or xref alone is not runtime ownership evidence.
4. **Cross-check all three evidence classes.** Treat a contract as recovered
   only when rendered theory, static ownership/decompilation, and a focused
   numerical or live-causality test agree. Raw breakpoint hit count is not an
   exactly-once ledger when a wrapper internally invokes the same worker.
5. **Five-failure method cutoff.** After five materially similar failed
   recovery attempts, stop that method before making another change. Record
   the invariant residual and what the attempts disproved, then switch evidence
   class or move outward to the owning call boundary. A sixth coefficient,
   sign, ordering, or candidate-formula variation is not an admissible next
   step. For O12 AES this rule retired local stress-formula patching and moved
   recovery to the x86 helper ABI plus the existing Rust periodic-multipole
   owner.

Current verified container tool versions are Rizin 0.9.1, GDB 15.1,
QEMU x86-64 8.2.2, and Ghidra 12.1.2. Install or update them inside the recovery
image; Docker is not used as a source-code separation mechanism.

## Inputs

Downloaded PDFs:

- `papers/gxtb-paper.pdf`
- `papers/gxtb-supporting-information.pdf`

The direct ChemRxiv PDF URL was blocked by a Cloudflare challenge for `curl`, so
the PDFs were fetched through the Cambridge/ChemRxiv asset URLs exposed by the
landing page:

- https://www.cambridge.org/engage/chemrxiv/article-details/685434533ba0887c335fc974
- https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/685434533ba0887c335fc974/original/g-x-tb-a-general-purpose-extended-tight-binding-electronic-structure-method-for-the-elements-h-to-lr-z-1-103.pdf
- https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/68555709c1cb1ecda0061157/original/supporting-information.pdf

Earlier work produced text extractions of these PDFs. Those files and the
commands that produced them are retired evidence and must not be used for
g-xTB theory recovery. All current equation reading is visual from rendered
page images.

Binary package inspected:

- `ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb`
- `ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib`
- `ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.a`
- `ref/xtb-gxtb/gxtb_arm64_parity_test/include/xtb.h`
- `ref/xtb-gxtb/gxtb_arm64_parity_test/share/xtb/*`

The package contains binaries, libraries, Fortran module files, headers, and old
GFN parameter files, but no g-xTB source tree or g-xTB text parameter file.

## Tool Notes

`rizin` is available as `/opt/homebrew/bin/rizin`, version `0.8.2 @ darwin-arm-64`.
The base Homebrew build had symbol/disassembly/call-analysis support but no
pseudo-C decompiler command. `rz-ghidra` was then built from source and installed
into `~/.local/lib/rizin/plugins`, which enables the `pdg` Ghidra decompiler
command.

`revng/revng` was installed through a persistent Docker/Colima workspace because
rev.ng runs natively on Linux x86-64. The current container is `ctb-revng`, with
the checkout mounted at `/work` and the decompiler cache mounted at
`/revng-cache`. Colima is configured for `--cpu 16 --memory 128`, and the
container is capped with `--cpus=16 --memory=128g --memory-swap=128g`; the
verified cgroup memory limit is `137438953472` bytes and `nproc` reports 16.

The Docker image `ctb-revng:latest` includes rev.ng, binutils/elfutils, gdb,
strace/ltrace, clang/LLVM, CMake/Ninja, OpenJDK, Ghidra headless, Rust, and
`c2rust`. Shared decompiler artifacts are kept under `tmp/decomp/revng`, and
generated Rust goes under `tmp/c2rust/gxtb_x64`.

The ARM64 package has been moved into
`ref/xtb-gxtb/gxtb_arm64_parity_test/` and is used for executable parity
fixtures. The x64 package under `ref/xtb-gxtb/gxtb_x64/` is the primary
implementation-recovery target for rev.ng/Ghidra because it carries richer ELF
metadata and can be processed inside the Linux container.

A full-module rev.ng `emit-c-as-single-file` run against the linked x64
`libtblite_repulsion_gxtb.so` was tested under the earlier 8 CPU / 128 GB cap.
It reached `124.6GiB / 125.5GiB` in Docker stats and was killed by the container
OOM handler before emitting C. The preserved resume directory is
`tmp/decomp/revng/repulsion/module_emit_c.resume`. This means the next exact
implementation-recovery step must be narrower than a whole repulsion-module
single-file emit, or use targeted Ghidra extraction from the same x64 objects.

The active rev.ng path is now per-function x64 extraction, driven by
`tmp/decomp/revng/repulsion/per_function/extract_gxtb_x64_functions.py` and the
manifest `gxtb_x64_targets.tsv`. Attempts to emit all 18 core repulsion
functions, or the four `get_scaled_alpha` functions, still reached the 128 GB
cap. Single-target `emit-c` is viable: `get_scaled_alpha_.V`
(`0x40a2a0:Code_x86_64`) and `get_scaled_zeff_.V`
(`0x40dfc0:Code_x86_64`) both have plain C artifacts in
`tmp/decomp/revng/repulsion/per_function/`. `emit-c-as-single-file` is not usable
with a function target in the current rev.ng build because it asserts during
target parsing.

For c2rust, rev.ng's model header and primitive headers are available in the
same directory. A generated c2rust input for `get_scaled_alpha_.V` parses with
clang after adding fixed helper/support prototypes, but c2rust held about 70 GB
RSS for more than seven minutes without emitting Rust files. The reproducible
input is
`tmp/decomp/revng/repulsion/per_function/c2rust/get_scaled_alpha_v/get_scaled_alpha_v.c`.

The host-side preprocessing tool is `scripts/preprocess_revng_gxtb_slice.py`.
It reads rev.ng/rizin C, normalizes helper wrappers such as `helper_addsd` and
`helper_fma4pd_xmm` into semantic operations, groups nearby helper-call windows,
and writes compact JSON/Markdown reports. Current reports:

- `tmp/decomp/revng/repulsion/per_function/slices/0x40a2a0_Code_x86_64.slice.md`
- `tmp/decomp/revng/repulsion/per_function/slices/get_scaled_zeff_v.emit-c.slice.md`

### Older `ref/g-xtb` x86 Binary

Per the recovery policy, the simpler Linux x86-64 binary from `ref/g-xtb`
commit `df43e00` (`v1.1.0`, "Update parametrization, fix molden files, add
GXTBHOME variable") is preserved under `target/gxtb-df43e00/` by exporting it
with `git archive`. Do not check out `ref/g-xtb` in place when it is dirty. This
binary is statically linked, unstripped, non-PIE, and carries useful Fortran
source/object labels such as `rdpar.f90`, `rdtm.f90`, `fock.f90`,
`fock_indo.f90`, and `eeq.f90`.

The unified recovery image is `ctb-static-analysis:latest`. It now contains
binutils, GDB, radare2, Rizin `0.8.2`, and Ghidra `12.1.2` headless with JDK 21.
The Rizin payload was installed from the upstream static
`rizin-v0.8.2-static-x86_64.tar.xz` release so the amd64 Docker image has a
single self-contained analysis toolchain.

Known useful entry points in the older binary:

- `rdpar_` at `0x50d410`, size `0x890`: reads the external `.gxtb` parameter
  file and first fills the two 10-scalar `parcom_mp_gp3_glob_` blocks.
- `rdpar_eeq_` at `0x562a60`, size `0x2c0`: reads one `.eeq` row per element
  into `eeq_xi`, `eeq_gam2`, `eeq_alp`, `eeq_cn1`, `eeq_rad`, `eeq_gamq`,
  `eeq_cn2`, and `eeq_boca` for `Z=1..103`.
- `rdtmeeq_` at `0x562210`, size `0x850`: probes `TZ/multiwfn.chg`,
  `SZ/pop.out`, and `TZ/control`, then fills reference charge/dipole state.
- `setfock_mat_`, `setfock_mat4_`, and `setfock_indo_`: older dense-Fock
  builders worth comparing against SI exchange equations when current
  `get_kfock` ownership is confusing.
- `eeq_bc_` at `0x55dd40`, size `0x3b40`: finite EEQ-BC solve entry point.

The old executable runs the checked water fixture with:

```sh
docker run --rm --platform linux/amd64 --privileged \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --security-opt label=disable \
  -v "$PWD:/repo" -w /repo ctb-static-analysis:latest \
  bash -lc 'GXTBHOME=/repo/target/gxtb-df43e00/parameters OMP_NUM_THREADS=1 \
    ./target/gxtb-df43e00/binary/gxtb \
    -c crates/tb/tests/fixtures/gxtb/water/water.xyz'
```

It reports EEQ charges `[-0.2902, 0.1451, 0.1451]`, `ncao = 6`, `nsao = 6`,
`npr = 40`, and a converged total energy of `-76.43215384 Eh` for this older
model/parameter set. These values are recovery landmarks only, not replacement
targets for the current binary fixtures.

A full Ghidra import/analysis can be run in the background for this static
binary. The focused post-analysis export script is
`scripts/ghidra/ExportGxtbNamedFunctions.java`; it exports only the parameter
readers, old Fock builders, and EEQ-BC entry point. The generated output remains
under `target/` and is provenance, not source.

After the full import succeeds, run the focused export with `-noanalysis` to
avoid redoing the whole static-binary analyzer pass:

```sh
docker run --rm --platform linux/amd64 --privileged \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --security-opt label=disable \
  -v "$PWD:/repo" -w /repo ctb-static-analysis:latest \
  analyzeHeadless \
    /repo/target/gxtb-df43e00/analysis/ghidra/project gxtb_df43e00 \
    -process gxtb \
    -noanalysis \
    -scriptPath /repo/scripts/ghidra \
    -postScript ExportGxtbNamedFunctions.java \
    /repo/target/gxtb-df43e00/analysis/ghidra/export
```

The current export manifest has clean Ghidra C for `rdpar_`, `rdpar_eeq_`,
`rdtmeeq_`, `setfock_mat_`, `setfock_mat4_`, and `eeq_bc_`. `setfock_indo_`
exports a listing but not useful C because the decompiler reports a low-level
free-varnode error.

The `get_scaled_alpha_.V` report recognizes only the CN-dependent atomic alpha
and reduced pair-alpha formulas, matching the current
`coordination_dependent_alpha` and `reduced_pair_alpha` Rust helpers. The
`get_scaled_zeff_.V` report recognizes only the effective-charge scaling formula,
matching `scaled_effective_charges`.

The H0 LLDB helper now decodes Fortran `cgto_type` payloads from the ARM64
runtime. The direct `overlap_cgto` arguments in the g-xTB binary are descriptor
records, not always the raw CGTO object, so the helper follows pointer
candidates and decodes the packed integer header plus `alpha(maxg=12)` and
`coeff(maxg=12)` arrays. The fixture command is:

```sh
python3 scripts/gxtb_h0_lldb_dump.py \
  --probe h0-overlap-cgto \
  --cgto-words 32 \
  --overlap-cgto-limit 8 \
  --double-count 64 \
  --out tmp/gxtb_h0_dump/lldb/water_h0_overlap_cgto_cgto_payload.json \
  --timeout 240
```

For the immediate water H0 path returning to `0x1001a4238`, the decoded CGTOs
show that H0 q-vSZP exponent scaling is correct in Rust: H s, O s, and O p
exponents are exactly `basisq_gxtb` times the extracted
`H0_QVSZP_EXP_SCALE` ratios `1.0620846674`, `1.0279753385`, and
`1.2723840699`. The first prepared coefficient block matches
`base_coefficient * primitive_gaussian_normalization(l, alpha_scaled)`, and the
adjacent block matches the primitive-normalized q-vSZP charge coefficients.
Rust now prepares H0 coefficients as
`(base + qeff*qcoeff) * primitive_gaussian_normalization(...)`, without generic
q-vSZP shell self-normalization.

That raw-payload match is not yet the final overlap-loop coefficient state. The
new materialized-coefficient probe uses the ARM64 internal breakpoint
`0x1000dc1d8`, immediately after `overlap_cgto` has called the descriptor
callbacks for both CGTO arguments:

```sh
python3 scripts/gxtb_h0_lldb_dump.py \
  --probe h0-overlap-materialized \
  --cgto-words 40 \
  --overlap-materialized-limit 8 \
  --out tmp/gxtb_h0_dump/lldb/water_h0_overlap_materialized_coeffs.json \
  --timeout 240
```

The probe captures the temporary coefficient arrays actually multiplied by the
primitive loop. For the first water O(s)-H(s) call, the materialized arrays begin
with O(s) `[-1.342634393091, 1.140219598446, 0.301416280111]` and H(s)
`[0.036515103352, 0.063899161322, 0.114115149056]`. For the first O(p)-H(s)
call, O(p) begins `[2.003039566869, 2.435552738066, 1.772937516429]`.

The x64 `qvszp_get_coeffs` decompile closes the callback formula:

```text
out[i] = normalization * (base_coeff[i] + qeff * qcoeff[i])
```

Fitting the ARM64 materialized arrays against the decoded raw base/qcoeff
columns reproduces them to roundoff. The first water calls give
normalization/qeff pairs O(s) `1.182448778192427` / `-0.0370214699409933`,
H(s) `0.5975241203560476` / `0.3062218254099106`, and O(p)
`0.632543435121114` / `-0.03702146994098896`. Later calls include ordinary
`basis_type` one-primitive shells with normalization `1.0` and a q-vSZP O(s)
state with normalization `1.180634869547674` / qeff
`-0.07690875892375672`.

A direct callback-state probe now captures the same state at
`___tblite_basis_qvszp_MOD_get_coeffs` after entering the H0 builder:

```sh
python3 scripts/gxtb_h0_lldb_dump.py \
  --probe qvszp-get-coeffs \
  --qvszp-get-coeffs-limit 12 \
  --cgto-words 40 \
  --out tmp/gxtb_h0_dump/lldb/water_h0_qvszp_get_coeffs_state.json \
  --timeout 240
```

For the immediate H0 `overlap_cgto` return path, the callback state is O(s)
qeff/norm `-0.03702146994098871` / `1.1824487781924267`, H(s)
`0.3062218254099106` / `0.5975241203560478`, and O(p)
`-0.03702146994098871` / `0.6325434351211138`. Adjacent
`multipole_cgto` callbacks in the same H0 entry use different state:
O qeff/norm `-0.07690875892375719` / `1.1806348695476747` for s and
`0.6310155343343576` for p, and H qeff/norm `0.45338274732884193` /
`0.6154140596206614`. The raw descriptors differ too: immediate H0 overlap uses
the H0 exponent-scaled O(s) descriptor with first exponent `3.5810496908301102`,
while adjacent multipole uses the normal q-vSZP O(s) descriptor with first
exponent `3.4835949431`. The mismatch is therefore no longer an unknown q-vSZP
callback formula. It is the path-specific qeff/normalization state and
descriptor selection, plus the source-block assembly around `0x1001a4238`. Rust
now has safe q-vSZP descriptor helpers that reproduce both the H0-overlap and
normal/multipole materialized coefficient sentinels. The decompiled
`get_normalization` non-gradient path is also matched by using the existing Rust
`overlap_cgto` kernel on the descriptor self-overlap.

A direct scalar helper probe was added for
`___tblite_basis_qvszp_MOD_get_qeff`:

```sh
python3 scripts/gxtb_h0_lldb_dump.py \
  --probe qvszp-get-qeff \
  --qvszp-get-qeff-limit 32 \
  --out tmp/gxtb_h0_dump/lldb/water_h0_qvszp_get_qeff_state.json \
  --timeout 180
```

The companion router probe is:

```sh
python3 scripts/gxtb_h0_lldb_dump.py \
  --probe qvszp-cgto-update \
  --qvszp-cgto-update-limit 48 \
  --out tmp/gxtb_h0_dump/lldb/water_h0_qvszp_cgto_update_state.json \
  --timeout 240
```

Together these probes show that `cgto_update` receives CN in `x3` and charge in
`x4`, then calls `get_qeff` with charge in `x1` and CN in `x2`. `get_qeff`
returns the qeff scalar in floating register `d1`; `d0` carries a secondary
scalar observed beside it. The `d1` sequence exactly matches the `get_coeffs`
qeff values: normal O/H `-0.07690875892375719` / `0.45338274732884193`, then H0
O/H `-0.03702146994098871` / `0.3062218254099106`. ARM64 Ghidra/Rizin resolves
the helper as:

```text
qeff = k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q
```

The live q-vSZP charge scalars entering this helper for water are O/H
`-0.33341855227710043` / `0.1667092761385502`; the current Rust EEQBC solve
gives O/H `-0.2902287581598819` / `0.14511437907994093`. The q-vSZP formula,
parameter slots, and H0 parameter scaling are therefore no longer the blocker.
The open q-vSZP implementation remains `ref/qvSZP` plus
`ref/qvSZP/q-vSZP_basis/basisq_gxtb`; the closed binary work should now target
the charge-model/router state that forms the normal and H0 charge inputs before
descriptor update.

The next Rust parity gate materializes the probed H0 O(s), O(p), and H(s)
descriptor states into `Cgto` values and feeds them to the existing
`overlap_cgto` implementation. It reproduces the binary raw H0 source values
O(s)-H(s) `0.5095849069868829`, O(p_y)-H(s)
`0.23588876067932163`, O(p_z)-H(s) `0.35485100782268475`, and
H(s)-H(s) `0.22394101782707865`. This means the overlap kernel and non-gradient
descriptor materialization are not the current blocker. Production
`gxtb_h0_basis_set` now applies the same descriptor self-normalization, and the
seeded source-block reducer reproduces the binary O-H/H-H post-transform source
values with max error `3.330669073875e-16` when supplied the probed qeffs. The
closed charge/router remains unknown.

Useful commands:

```sh
rz-bin -I ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb
rz-bin -I ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib
rz-bin -s ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib | rg 'gxtb|d4srev|eeqbc|exchange|spin'
strings -a ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib | rg 'gxtb\.f90|tblite/.*/gxtb'
rizin -q -A -c 's sym.___tblite_xtb_gxtb_MOD_new_gxtb_calculator; afi; axf' ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib
rizin -q -e scr.color=false -A -c 's sym.___tblite_repulsion_gxtb_MOD_get_scaled_zeff.constprop.0.isra.0; pdg' -c q ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib
docker exec ctb-revng bash -lc 'revng --version && c2rust --version && analyzeHeadless 2>&1 | head -n 3'
docker exec ctb-revng bash -lc 'revng artifact --analyze --debug-info=no --execute-concurrency=8 --resume /work/tmp/decomp/revng/repulsion/module_emit_c.resume -o /work/tmp/decomp/revng/repulsion/tblite_repulsion_gxtb.module.emit-c.revng.c emit-c-as-single-file /work/tmp/decomp/revng/inputs/libtblite_repulsion_gxtb.so'
python3 tmp/decomp/revng/repulsion/per_function/extract_gxtb_x64_functions.py core --address-regex '^0x40a2a0:' --label gxtb_x64_get_scaled_alpha_v
c2rust transpile tmp/c2rust/gxtb_x64/compile_commands.json
```

## Runtime Probe

The reference binary has an explicit `--gxtb` switch:

```sh
DYLD_LIBRARY_PATH=ref/xtb-gxtb/gxtb_arm64_parity_test/lib \
XTBPATH=ref/xtb-gxtb/gxtb_arm64_parity_test/share/xtb \
ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb --help
```

A water single point with `--gxtb --sp --ceasefiles` completed normally. The
binary reports `xtb version 6.7.1 (30c6303)` compiled on `2026-05-14`, and the
run exposed these g-xTB timing buckets:

- `increment`
- `repulsion`
- `dispersion`
- `coulomb`
- `exchange`
- `hamiltonian`
- `acp`
- `scc`
- matching gradient buckets for Coulomb, dispersion, exchange, repulsion, ACP,
  Hamiltonian, and total gradient

For the scratch water geometry, the reference result was:

- total energy: `-76.432502146434 Eh`
- electronic energy: `-7.0050850223875 Eh`
- core increment energy: `-69.427417220700 Eh`
- dispersion energy: `9.6653576483532e-08 Eh`
- HOMO-LUMO gap: `21.514379760728 eV`
- SCF cycles: `9`

This confirms that the binary implementation is already modularized around the
same components visible in the symbols.

## Reference Fixture Cache

A checked fixture generator now captures binary reference data:

```sh
scripts/generate_gxtb_reference_fixtures.py
cargo test -p tb --test gxtb_reference_fixtures
```

The current water cache is stored under
`crates/tb/tests/fixtures/gxtb/water/` and includes:

- `fixture.json`: parsed scalars, command lines, return codes, artifact sizes,
  and SHA-256 digests
- `water.xyz`: input geometry
- `reference/stdout.txt`, `reference/stderr.txt`
- `reference/charges`: Mulliken charges `[-0.65530845, 0.32765423,
  0.32765423]`
- `reference/wbo`: O-H WBOs `0.88469865075748189` and
  `0.88469865075748322`
- `reference/xtbrestart`: binary restart/wavefunction artifact
- `reference/xtbtopo.mol`
- `molden_threshold_export/molden.input`: Molden-style orbital export from
  `--molden 0.0`

Export-mode probes on 2026-06-10 showed:

- `--gxtb --sp --json --pop --wbo` terminates normally and produces the charge,
  WBO, restart, and topology files.
- `--json` is accepted but did not produce an `xtbout.json` file for this g-xTB
  single point.
- `--molden 0.0` terminates normally and writes `molden.input`.
- bare `--molden` segfaults with `SIGSEGV` before writing useful output.

The first fixture test currently validates the cached binary numbers and export
artifacts only. Once the Rust `gxtb` calculator is runnable, the same fixture
should drive numeric parity for total energy, Mulliken charges, WBOs, and the
Molden/restart-derived wavefunction data.

## g-xTB Theory Additions

The paper describes g-xTB as a TB approximation targeting `omegaB97M-V`/large
basis behavior for H-Lr (`Z=1..103`). Relative to the GFN1/GFN2 shape currently
implemented here, it is not just a new parameter set. The SI defines a new energy
model with all of these contributions:

- atomic energy increment
- charge-dependent semi-classical repulsion
- extended Huckel-type Hamiltonian
- atomic correction potentials
- first-order shell-resolved TB
- second-order shell-resolved TB
- anisotropic electrostatics
- spin polarization
- third-order shell-resolved TB
- fourth-order onsite atom-resolved TB
- range-separated Mulliken-approximated Fock exchange
- onsite correction for Mulliken-approximated Fock exchange
- self-consistent DFT-revD4 dispersion

Important differences from the current GFN2 path:

- **q-vSZP basis**: g-xTB uses a charge-dependent polarized valence single-zeta
  Gaussian basis with environment-specific contractions. The contraction
  coefficients depend on an effective charge descriptor built from atomic charge,
  charge squared, CN, and EEQBC charge. The Hamiltonian construction uses adapted
  q-vSZP exponent and charge-dependence scalings. First/second-row polarization
  functions are intentionally dropped and compensated through ACPs.

- **Multiple CN models**: the SI states that one g-xTB calculation uses separate
  CN parameterizations for q-vSZP, EEQBC, DFT-revD4, and internal Hamiltonian /
  repulsion / first-second order / Mulliken-Fock terms. A single shared GFN2 CN
  is not enough.

- **Charge-dependent repulsion**: the repulsion uses effective nuclear charges
  scaled by EEQBC charge, a kernel with inverse-distance terms through fourth
  order, an exponential damping exponent, CN-dependent atomic exponents, and
  element-wise offset radii.

- **EHT Hamiltonian**: the H0 block uses shell energy levels with CN dependence,
  diatomic-frame scaled overlaps, shell polynomials, Wolfsberg-style angular
  scaling, and q-vSZP-specific exponent scaling. The model includes `s`, `p`,
  `d`, and `f` shell categories.

- **ACPs**: atomic correction potentials are separate non-local one-electron
  contributions, used to recover anisotropy and missing polarization/core/exchange
  effects not represented by the minimal basis and Mulliken exchange.

- **First-order TB**: g-xTB adds an explicit first-order shell term with different
  behavior for positive and negative charges plus an offsite term coupled to the
  second-order kernel. This is a major reason it can handle ions and basic
  particles better than older xTB methods.

- **Second-, third-, and fourth-order TB**: the second-order term is shell
  resolved; the third-order term is shell resolved with offsite effects; the
  fourth-order term is a stabilizing onsite atom-resolved charge term.

- **Anisotropic electrostatics**: g-xTB extends multipole electrostatics to include
  monopole, dipole, and quadrupole interactions through the quadrupole-quadrupole
  level. The SI notes that only terms up to second order currently enter the Fock
  matrix; higher multipole terms are non-self-consistent corrections.

- **Fock exchange**: this is the largest architectural change. g-xTB adds
  range-separated Mulliken-approximated Fock exchange plus an onsite correction
  for missing same-center exchange integrals. These terms depend on the density
  matrix, not only on atom/shell charges.

- **DFT-revD4**: g-xTB uses a self-consistent revD4 variant with smoothed reference
  weights, a modified charge scaling function, two-body terms, and the ATM
  three-body term. The binary has g-xTB-specific D4S-rev reference charge and
  polarizability tables. The SI Eq. 167 tanh scaling is now implemented as
  `zeta_tanh(A,B,C,D,qref,q)`, and Eq. 175 is implemented as its charge
  derivative. The x64 `dftd4_model_utils` body confirms the same argument order.
  `set_refalpha_gxtb_num_` uses the secondary-system correction
  `ascale * max(0, ALPHAIW - HCOUNT * SSCALE * SECAIW * zeta_tanh(...))`; its
  decompiled `.a` body passes `qref = 0` and `qmod = GXTBH[ref]` for that
  reference-alpha correction. Runtime D4S-rev reference weighting uses the
  g-xTB `GXTBQ` row as the Eq. 167 denominator charge.

- **Spin constants**: the binary wires g-xTB spin polarization through
  `get_spin_constant_wb97mv_number`, not the existing PBE-like spin constant path.

The SCF consequence is explicit in the SI: because non-local Fock exchange is
density-matrix based, g-xTB cannot be implemented as a pure SCC charge update.
The Fock matrix has to be recalculated as a full matrix contribution each cycle,
with level shifting available for difficult cases.

## Binary Evidence

Both `xtb` and `libxtb.6.dylib` are Mach-O arm64 binaries and are not stripped.
Rizin reports `libxtb.6.dylib` as roughly `0x00ff2430` bytes with symbols.

Embedded source-path strings identify private tblite sources:

- `../subprojects/tblite/src/tblite/xtb/gxtb.f90`
- `../subprojects/tblite/src/tblite/repulsion/gxtb.f90`
- `../subprojects/tblite/src/tblite/coulomb/multipole/gxtb.f90`

The line-number strings cluster around the implementation region:

- `xtb/gxtb.f90`: around lines `2313..3446`
- `repulsion/gxtb.f90`: around lines `149..669`
- `coulomb/multipole/gxtb.f90`: around lines `143..321`

Key symbols found in `libxtb.6.dylib`:

| Area | Binary symbols |
| --- | --- |
| Calculator/spec | `___tblite_xtb_gxtb_MOD_new_gxtb_calculator`, `new_gxtb_h0spec`, `export_gxtb_param`, `get_selfenergy`, `get_cnshift`, `get_hscale`, `get_diat_scale`, `get_reference_occ`, `get_shpoly2`, `get_shpoly4`, `get_anisotropy`, `get_rad`, `get_rvdw` |
| q-vSZP basis | `___tblite_basis_qvszp_MOD_new_qvszp_cgto`, `new_qvszp_basis` |
| Repulsion | `___tblite_repulsion_gxtb_MOD_new_repulsion_gxtb`, `get_energy`, `get_gradient`, `get_potential`, `update`, local `get_scaled_zeff` |
| Coulomb/multipole | `___tblite_xtb_gxtb_MOD_add_coulomb`, `___tblite_coulomb_multipole_gxtb_MOD_new_gxtb_multipole`, `get_mrad_pair`, `get_damping_pair`, `get_mrad_derivs`, `get_damping_derivs`, `update` |
| First/third/fourth TB | `___tblite_coulomb_firstorder_MOD_new_onsite_firstorder`, `___tblite_coulomb_thirdorder_twobody_MOD_new_twobody_thirdorder`, `___tblite_coulomb_fourthorder_MOD_new_onsite_fourthorder` |
| Exchange | `___tblite_xtb_gxtb_MOD_add_exchange`, `___tblite_exchange_fock_MOD_new_exchange_fock`, `___tblite_data_onecxints_MOD_get_onecxints_number` |
| ACP | `___tblite_acp_type_MOD_new_acp` |
| EEQBC | `___multicharge_param_MOD_new_eeqbc2025_model`, `___multicharge_charge_MOD_get_eeqbc_charges`, `___multicharge_model_eeqbc_*` |
| Dispersion | `___tblite_disp_d4_MOD_new_d4srev_dispersion`, `___dftd4_model_reference_d4srev_MOD_set_refq_gxtb_*`, `set_refalpha_gxtb_*`, local `gxtbq`, `gxtbh` |
| Spin/SCF | `___tblite_data_spin_MOD_get_spin_constant_wb97mv_number`, `___tblite_spin_MOD_new_spin_polarization`, `___tblite_scf_iterator_MOD_new_iterator`, simple and DIIS mixer setup symbols |

Targeted Rizin function metadata:

- `new_gxtb_calculator`: offset `0x0041d0a0`, size `15372`, cyclomatic
  complexity `347`, `637` basic blocks, `63` loops, args in `x0..x3`.
- `add_repulsion`: offset `0x00417860`, size `2688`, calls
  `new_average`, `get_vdw_rad_pair_num`, and `new_repulsion_gxtb`.
- `add_exchange`: offset `0x004182e0`, size `4248`, calls `new_average`,
  `get_vdw_rad_pair_num`, `get_onecxints_number`, and `new_exchange_fock`.
- `add_coulomb`: offset `0x00419380`, size `5312`, calls `new_coulomb`,
  `new_onsite_firstorder`, `new_effective_coulomb`,
  `new_twobody_thirdorder`, `new_onsite_fourthorder`,
  `new_gxtb_multipole`, `new_average`, and `get_vdw_rad_pair_num`.

`new_gxtb_calculator` calls, among others:

- `new_eeqbc2025_model`
- `new_qvszp_cgto`
- `new_qvszp_basis`
- `new_acp`
- `new_ncoord`
- `new_core_increment`
- `new_gxtb_h0spec`
- `new_hamiltonian`
- `add_repulsion`
- `new_d4srev_dispersion`
- `add_coulomb`
- `add_exchange`
- `get_spin_constant_wb97mv_number`
- `new_spin_polarization`
- SCF simple/DIIS mixer constructors
- `new_iterator`

The local parameter accessor symbols reveal the parameter schema even though the
values are not in a text file:

- atom-wise: `pa_nshell`, `pa_increment`, `pa_cn_rcov`, `pa_cn_average`,
  `pa_hubbard_parameter`, `pa_rep_zeff`, `pa_rep_roffset`, `pa_rep_q`,
  `pa_rep_k1`, `pa_rep_cn`, `pa_rep_alpha`, `pa_h0_qvszp_k0_scal`,
  `pa_h0_qvszp_k2_scal`, `pa_h0_qvszp_k3_scal`, `pa_h0_dip_scale`,
  `pa_aes_dip_scale`, `pa_fock_cscale`, `pa_fock_crad`, `pa_nacp`,
  `pa_l_acp`.
- shell-wise: `ps_reference_occ`, `ps_h0_selfenergy`,
  `ps_h0_selfenergy_cn`, `ps_h0_qvszp_exp_scal`, `ps_h0_diat_scale`,
  `ps_tb1_ipea`, `ps_tb1_zeffsh`, `ps_tb2_shell_hubbard`,
  `ps_fock_shell_hubbard`, `ps_fock_avg_exp`, `ps_acp_level`, `ps_acp_exp`.
- global: `pg_h0_kshell`, `pg_h0_shpoly2`, `pg_fock_kq`,
  `pg_fock_offdiag_l`, `pg_tb3_kshell`, `pg_tb4_kshell`.

`export_gxtb_param` exists as a symbol. The CLI help does not expose a direct
parameter-dump option, but this symbol should be investigated before raw rodata
extraction because it may provide a structured parameter export path.

## Decompiled Implementation Findings

The first useful exact implementation snippet is
`___tblite_repulsion_gxtb_MOD_get_scaled_zeff.constprop.0.isra.0` at
`0x003c8fa4`. Rizin/Ghidra decompiles it clearly and the disassembly confirms
the fused multiply-subtract sign:

```text
fmsub d29, d0, d29, d31
fmul  d30, d29, d30
```

With `d31 = 1.0`, this is:

```text
scaled_zeff[i] = rep_zeff[Z_i] * (1.0 - rep_q[Z_i] * charge[i])
```

The helper first zeros the full output vector, then fills the first `natoms`
entries. It is called by g-xTB repulsion energy, potential, and gradient paths.
This confirms the charge-state vector supplied to repulsion directly rescales
the effective nuclear charges before the pairwise repulsion matrix/vector
contraction. EEQBC is the upstream pre-SCF charge model, but the isolated
ARM64 `get_energy` call captured for water receives a neutral runtime charge
state inferred from the same binary `scaled_zeff` slot:
`[-0.4610768114, 0.2305384057, 0.2305384057]`.

Paper/binary audit note, 2026-06-11: SI Sec. 1.6 Eq. 53 prints a quadratic
charge term, `+ kq,2 * q^2`, in the effective nuclear charge expression.
The recovered `get_scaled_zeff` slice and the extracted `pa_rep_*` table set
currently expose only the linear binary path above. Production Rust therefore
keeps the linear decompiled formula for executable parity, while the remaining
repulsion audit item is to search the x64 symbols/slices for a hidden `kq,2`
table or alternate call path before declaring full paper-level coverage.

`___tblite_repulsion_gxtb_MOD_get_repulsion_matrix._omp_fn.0` was also
decompiled. It builds a symmetric atom-atom repulsion matrix over atom pairs and
lattice/image translations. The scalar pair contribution has this structure:

```text
alpha_i = rep_alpha(Z_i) * (1 + rep_cn(Z_i) * (sqrt(CN_i + 1e-12) - 1e-6))
alpha_j = rep_alpha(Z_j) * (1 + rep_cn(Z_j) * (sqrt(CN_j + 1e-12) - 1e-6))
alpha_ij = alpha_i * alpha_j / (alpha_i + alpha_j)

rinv = 1 / r
x = inverse_scale(pair) * rinv
inverse_kernel =
    1
  + first_order(pair) * rinv
  + second_order(pair) * x^2
  + third_order * x^3
  + fourth_order * x^4

shifted = r + r_offset(pair)
damping =
    exp(-alpha_ij * shifted^primary_exponent)
  + secondary_weight
    * exp(-alpha_ij * secondary_alpha_scale * shifted^secondary_exponent)

matrix_ij += inverse_kernel * damping
```

The full matrix wrapper uses OpenMP atomic-add loops in the binary because the
Fortran implementation parallelizes pair/image traversal. The Rust port stores
the fixed pair tables separately from the dynamic `alpha_ij`, which is inserted
into `GxtbRepulsionPair` only for scalar evaluation.

The ARM64 object-slot probe also corrected the secondary damping constants:
offset `0x238` is the secondary weight `0.0046511298`, offset `0x240` is the
secondary alpha scale `0.73`, and offset `0x248` is the secondary exponent
`2.0`. The nearby `2.068` scalar belongs to the internal CN model, not the
secondary damping exponent.

`___tblite_repulsion_gxtb_MOD_get_energy` was decompiled at `0x003c97e8`. Its
non-gradient path is:

```text
scaled_zeff = get_scaled_zeff(...)
matvec = 0.5 * repulsion_matrix * scaled_zeff
energy(i) += scaled_zeff(i) * matvec(i)
```

`___tblite_repulsion_gxtb_MOD_get_potential` was decompiled at `0x003c96d0`.
It uses the same scaled charges but the unscaled matrix-vector product:

```text
matvec = repulsion_matrix * scaled_zeff
potential(i) -= rep_zeff(Z_i) * rep_q(Z_i) * matvec(i)
```

This sign is confirmed by the fused multiply-subtract in the disassembly.

Fresh and previously decompiled H0 helpers exposed exact access patterns:

- `get_diat_scale` forms sigma/pi/delta pair scales with harmonic means, not
  arithmetic or geometric means.
- `get_shpoly2` computes `2 * pa_h0_shpoly2[Z] * pg_h0_shpoly2[l]`, where `l`
  is the q-vSZP shell angular momentum.
- `get_selfenergy` copies `ps_h0_selfenergy[Z, shell]` by the real basis shell
  count. The same direct table pattern applies to the CN-shift/reference/q-vSZP
  exponent-scale tables extracted from the x64 object.
- `new_gxtb_h0spec` constructs a 4x4 angular Wolfsberg scale matrix from
  `pg_h0_kshell` in `s,p,d,f` order. All entries are arithmetic means of the
  diagonal angular values except the d/f and f/d cross terms, which are
  multiplied by 1.5 after averaging. The scalar `get_hscale` accessor copies
  this matrix by q-vSZP shell angular momentum.

The Rust H0 boundary now has a g-xTB construction shape through
`CoreMethod::Gxtb`, caller-supplied `GxtbH0ParameterTables`, and the real
default `CoreHamiltonian::new_gxtb` constructor. `ref/qvSZP` supplies the
q-vSZP shell order and basis lowering; the g-xTB-specific H0 spec constructor
and `get_hscale` were recovered from the x64 object because they are not present
in `ref/qvSZP`, open `ref/tblite`, or `ref/ptb`. The Rust constructor uses
atom-specific q-vSZP basis types, not unique element types, so repeated elements
with different q-vSZP contractions retain consistent shell metadata.

The x64 `add_coulomb -> new_gxtb_multipole` slice pins the g-xTB AES defaults
used by SI Eq. 117. The constructor passes `k3=0.3405910191`,
`k5=0.1691310614`, `k7=0.074034339`, `k9=-0.02`, followed by damping slopes
`0.5, 1.0, 1.0, 1.0`. `R0_AB` is built from `get_vdw_rad_pair_num` and
arithmetic averaging (`new_average(id=0)`) of `pa_rvdw_scale`; the atom-ordered
`pa_aes_dip_scale` descriptor is also materialized into the object state. The
2026-07-01 x86 disassembly of `new_gxtb_multipole` shows the third argument
copied into the reference-distance descriptor slot and the fourth argument
copied into the atom-ordered `pa_aes_dip_scale` slot; the `get_energy_aes` and
`get_potential` disassembly walks the SI Eq. 116 tensor slots (`0x3b0`,
`0x428`, `0x4b8`, `0x530`, `0x5c0`). The Rust producer now consumes the full
extracted `pa_aes_dip_scale` table for `Z=1..103` through the affine response
transform pinned by the recovered water cycle-1 H/O `vdp` boundary, rather than
using neutral non-H/O response scales. The binary evidence proves the raw table
descriptor is live; no separate all-element use-site transform has been proven
yet. The decompiled `update` path allocates all five SI Eq. 116 interaction
arrays through quadrupole-quadrupole. In Rust, those five terms are active in
energy, while the Fock/potential side follows SI Sec. 1.11.2: charge-dipole,
dipole-dipole, and charge-quadrupole are active, and the DQ/QQ Fock weights are
explicit zeros until the missing Fock contribution path is recovered.

Fixed-density closed xTB `xtbrestart` replay now reconstructs the SI Eq. 116
atomic multipole inputs from the density and prepared multipole integrals. The
old xTB restart records used by the fixtures contain shell charges and density
but not `dpat/qpat`; Rust preserves the recovered live `qsh/qat` channels and
refreshes only Mulliken atomic dipoles/quadrupoles before evaluating `EAES`.

June 11, 2026 H0 fixture update: the arm64 g-xTB binary was trapped at
`___tblite_xtb_h0_MOD_get_hamiltonian` for water. The cached Molden export and
LLDB matrix dump show that ordinary overlap and diagonal shell self-energies are
reproducible from Rust, but the full H0 matrix is not a scalar `S * hscale`
operator. The initial Rust H0 gate failed with max difference
`2.2493015447467063e-1 Eh` at AO `(0, 4)`. Reusing the CEH `diat_trafo` path
with g-xTB `ksig/kpi/kdel` tables and the SI Eq. 67 linear distance argument
reduces the same gate to `3.1503904833617813e-2 Eh` at AO `(3, 4)`, but parity
is still not reached.

The remaining H0 error means `S^sc` is necessary but not sufficient. Rizin
extraction now has x64 slices for `get_rad` and `get_shpoly4`, and both are
ported to safe Rust:

- `get_rad` sources `mctc_data_covrad::get_covalent_rad_num`, applies the
  compiled `0.75 / 1.88972612462044 * 1.889725949` scale, and overrides H, F,
  and Ne with compiled constants.
- `get_shpoly4` does not read an independent table. It derives the H0 object
  slot as `0.0804696812 * pa_h0_shpoly2[Z] * pg_h0_shpoly2[l]`.

After using the exact `get_rad` path in `CoreHamiltonian::new_gxtb`, the ignored
water full-H0 gate fails at `3.4286591871861838e-2 Eh` at AO `(3, 4)`, with Rust
`-2.9794498255108437e-1` versus binary `-2.6365839067922253e-1`. This is a
more faithful implementation but not a parity improvement, which points to the
H0 object polynomial combination and same-center rules rather than to the scalar
accessors themselves.

The generic H0 object is now part of the host pre-SCF manifest as
`h0-generic`. The linked x64 image exposes
`tblite_xtb_h0_mp_new_hamiltonian_` at `0x4021d0:Code_x86_64` and
`tblite_xtb_h0_mp_get_hamiltonian_` at `0x415050:Code_x86_64`. Rizin emits
public and compiler-variant C for both symbols, and the useful
`get_hamiltonian_.a` worker bodies are saved as
`h0_generic_get_hamiltonian_a_omp0.rz-ghidra.c` and
`h0_generic_get_hamiltonian_a_omp1.rz-ghidra.c`.

The first reduced generic H0 evidence is:

- `omp0` calls `tblite_integral_overlap_mp_overlap_cgto`, then
  `tblite_integral_diat_trafo_mp_diat_trafo` with the H0 `ksig`, `kpi`, and
  `kdel` arrays. This confirms the Rust move to a CEH-style `S^sc` block is in
  the correct family.
- Before the overlap/H0 writeback, the worker computes `r2`, `R`, the sum of
  two H0 radii, then carries `sqrt(R/(rad_i + rad_j))`,
  `R/(rad_i + rad_j)`, and `R * R/(rad_i + rad_j)`.
- The H0 writeback combines those distance factors with multiple table blocks
  at H0-object shell-polynomial offsets. Therefore the current Rust
  `shell_polynomial_argument` helper, which provides only one value, is not a
  faithful model of the closed generic implementation.
- Rizin `get_shpoly4` slices show no separate `shpoly4` table in the g-xTB
  object: the accessor derives non-zero values from `pa_h0_shpoly2` and
  `pg_h0_shpoly2` with a compiled `0.0804696812` scale. This must be mapped
  against the generic H0 object before changing production Rust, because the
  paper-level SI Eq. 67 still describes the g-xTB shell polynomial as
  first-order in the covalent-radius-scaled distance.
- The x64 generic H0 constructor stores `hscale` at object offset `0x1e0`, the
  first shell-polynomial slot at `0x270`, `shpoly2` at `0x2d0`, `shpoly4` at
  `0x330`, and `rad` at `0x390`. The g-xTB spec vtable supplies those slots as
  `get_hscale`, base `tblite_xtb_spec_mp_get_shpoly_`, `get_shpoly2`,
  `get_shpoly4`, and `get_rad`, respectively.
- The x64 FMA writeback sequence proves the compact per-atom shell polynomial:

  ```text
  pi(atom, shell) =
      1
    + shpoly(atom, shell)  * sqrt(R / rad_sum)
    + shpoly2(atom, shell) * (R / rad_sum)
    + shpoly4(atom, shell) * (R * R / rad_sum)
  ```

  The earlier Rust g-xTB path only had the legacy one-slot `shpoly` field and
  stored `get_shpoly2` there. That was paper-aligned for SI Eq. 67's first-order
  term, but not binary-aligned because the closed object has a separate non-zero
  `get_shpoly4` slot. The exact value of the base
  `tblite_xtb_spec_mp_get_shpoly_` slot is now resolved: after adding
  `src_tblite_xtb_spec.f90.o` to the pre-SCF pipeline, Rizin shows the scalar
  variant zero-fills the output array. Production g-xTB therefore has base
  `shpoly = 0`, plus active `shpoly2` and `shpoly4` slots.

The Rust H0 object now mirrors that shape. The legacy `shpoly` field remains the
GFN square-root slot; `shpoly2` stores the g-xTB linear `R/rad_sum` coefficient;
`shpoly4` stores the closed g-xTB `R*R/rad_sum` coefficient. This is covered by
the default q-vSZP constructor tests and focused H0 assembly tests. The active
overlap/diagonal binary water fixture still passes, but the ignored full-H0 gate
now fails at `3.6484826441417206e-2 Eh` at AO `(3,4)` with Rust
`-3.0014321712063974e-1` versus binary `-2.6365839067922253e-1`. That means the
constructor slot layout is no longer the blocker; the next binary slice should
isolate the shell-pair scalar and `S^sc` block for this AO pair.

June 11, 2026 scalar diagnostic update:
`cargo test -p tb --test gxtb_reference_fixtures diagnose_gxtb_water_h0_matrix_ratios -- --ignored --nocapture`
prints the shell-pair decomposition and AO-level `H/S` ratios for the same water
fixture. The current Rust values are exactly explained by
`0.5 * (eps_i + eps_j) * hscale * pi_i * pi_j * ksig` for the non-zero water
channels, so the CEH-style diatomic transform and AO orientation are not the
remaining root cause. The mismatch is shell-pair scalar dependent:

| Shell pair | Rust `H/S` | Binary `H/S` | Interpretation |
| --- | ---: | ---: | --- |
| O(s)-H(s) | `-0.7275367266375` | `-0.7256066131532` | essentially matched |
| O(p)-H(s) | `-0.7553363213927` | `-0.664..` | Rust p-s scalar is too strong |
| H(s)-H(s) | `-0.5665522248871` | `-0.6535630071939` | Rust H-H scalar is too weak |

This changes the next H0 task from "find an overlap orientation bug" to
"reconstruct the binary shell-pair scalar": exported shell levels after CN/basis
adaptation, H0-adapted q-vSZP source state, polynomial factors, and any
same-center/offsite branch state not yet represented in Rust.

The same evidence is now captured as a focused ignored parity gate:
`cargo test -p tb --test gxtb_reference_fixtures gxtb_water_h0_shell_pair_ratios_match_binary_fixture -- --ignored --nocapture`.
It intentionally fails until H0 scalar parity is closed, with frozen bucket
errors O(s)-H(s) `-1.9301134843037e-3`, O(p)-H(s)
`-9.1237375125689e-2`, and H-H `+8.7010782306760e-2`.

June 11, 2026 automated LLDB dump update:
`scripts/gxtb_h0_lldb_dump.py` now replaces the manual H0 entry/step-out matrix
dump for the ARM64 parity binary. The script finds
`___tblite_xtb_h0_MOD_get_hamiltonian` with `nm`, runs the binary under LLDB,
tags raw descriptor `memory read` sections, and classifies square matrix
payloads host-side. On the water fixture the ABI-visible descriptor mapping is
`stack0 -> overlap` and `stack3 -> hamiltonian`; the classified dump in
`tmp/gxtb_h0_dump/lldb/water_h0_state.json` matches
`tests/fixtures/gxtb/water/h0_matrix.json` with max differences `0.0` for
overlap and `2.1684043449710089e-19 Eh` for H0. The same helper now parses the
Molden shell map and records binary `H/S` ratio buckets directly:
O(s)-H(s) `-0.7256066131532`, O(p)-H(s) mean `-0.6640989462670`, and H-H
`-0.6535630071939`. This automates the baseline matrix and binary ratio
evidence, but it does not yet expose the missing H0 source-block construction or
internal shell-pair scalar formula.

June 11, 2026 H0 object probe update:
the public H0 entry receives the live generic H0 object in ARM64 register `x5`
(Fortran argument 6). A runtime object dump now succeeds with
`scripts/gxtb_h0_lldb_dump.py --probe h0-object`, and the companion
`--probe h0-object-scan` mode scans the object for descriptor-shaped views using
the ARM64 ABI layout observed in LLDB:

- `x5 + 0x000`: shell self-energy view; first water values are O(s)
  `-0.5112963121`, O(p) `-0.4568649354`, and H(s) `-0.2089753705`.
- `x5 + 0x1b8`: angular `hscale` view; first water values are
  `0.7129720394`, `0.75555523815`, `0.75555523815`, and `0.7981384369`.
- `x5 + 0x348`: H0 radius view; first water values are O
  `1.19052734787` and H `0.7615595574470001`.
- `x5 + 0x058`: compact H0 table stream. For the water shell order its first
  blocks are CN shift `[-0.0148361105, 0.0466200127, 0.0466775356, 0]`,
  `shpoly2` `[0.0451592072, 0.0677388108, 0.0405703032, 0]`,
  `shpoly4` `[0.00181697350331, 0.00272546025497, 0.00163233968235, 0]`,
  followed by sigma and pi pair scales.
- Shifted descriptor views expose the same semantic blocks directly:
  `x5 + 0x298` for `shpoly2`, `x5 + 0x2f0` for `shpoly4`,
  `x5 + 0x498` for sigma, `x5 + 0x4f0` for pi, and `x5 + 0x548`
  for the delta scale block.

This confirms the runtime object register and independently rules out the
self-energy, CN-shift, `shpoly2`, `shpoly4`, angular-hscale, sigma/pi/delta,
and H0-radius views as the current water H0 root cause. It also corrects an
important tooling assumption: the x64 Ghidra object offset table is semantic
evidence for the closed generic H0 constructor, but it cannot be applied blindly
to the ARM64 runtime object because the Fortran descriptor layout and array
views differ by compiler/build. The remaining H0 work is therefore not another
object-table label pass; it is to capture or reduce post-adaptation shell
energies, branch scalars, and the H0-specific `S^sc` source-block construction.

June 11, 2026 H0 `diat_trafo` probe update:
`scripts/gxtb_h0_lldb_dump.py --probe h0-diat-trafo` now sets an address
breakpoint on `___tblite_integral_diat_trafo_MOD_diat_trafo` after entering the
public H0 routine and captures the in-place Fortran descriptor before and after
return. The water run, forced to `OMP_NUM_THREADS=1`, captures 9 transform calls.
The first H0 O-H block has `maxl=(1,1)`, sigma `2.5699512641058604`, vector
`[1.433550017589, 0, 0.952958649028]`, pre first-column values
`[0.509584906987, 0, 0.235888760679, 0.354851007823]`, and post first-column
values `[1.309608375880, 0, 0.606222618696, 0.911949796123]`.

A Rust unit test now feeds that captured block to `ceh::diat_trafo` and matches
the binary post values. That rules out the transformation kernel itself. The
remaining H0 mismatch is therefore upstream or downstream of the transform: the
exact `overlap_cgto` buffer construction/reuse before `diat_trafo`, the
H0-adapted source-block state, or branch scalars before final writeback.

June 11, 2026 H0 `multipole_cgto` probe update:
`scripts/gxtb_h0_lldb_dump.py --probe h0-multipole-cgto` now breaks on
`___tblite_integral_multipole_MOD_multipole_cgto` during the first public H0
pass. The first attempt used the decompiler-inferred argument layout and produced
nonsense values, which exposed an important ARM64 ABI detail: for this build,
`r2`, `vec`, and `intcut` are pointer arguments in `x4`, `x5`, and `x6`, and the
overlap result is a raw output buffer pointer in `x7`, not a Fortran descriptor.
The probe now records entry/return stack words and stack-pointer candidate
buffers as evidence for the stack-passed dipole/quadrupole outputs.

The corrected water run captures 11 calls in the first H0 pass. Calls 1-5 are
offsite shell-pair integral calls and calls 6-11 are same-center calls. For the
first O-H direction, calls 1-2 have vector
`[1.433550017589315, 0, 0.952958649028094]`, `r2 = 2.963195839687777`, and
`intcut = 25`. The raw overlap output exposes:

```text
call 1 overlap: [0.504655832545, 0, 0, ...]
call 2 overlap: [0, 0.264149242789, 0.397363675783, 0, ...]
```

The sign-counterpart direction uses vector
`[-1.433550017589315, 0, 0.952958649028094]`; its raw overlap output includes
`[0.504655832545, 0.235888760679, 0.354851007823, ...]`. Buffer reuse means only
the shell-pair portion just written by a call should be treated as fresh.

Comparing this with the `diat_trafo` capture is the key result: the first
`diat_trafo` input block's first column is
`[0.509584906987, 0, 0.235888760679, 0.354851007823]`, which is not the direct
ordinary overlap block produced by a single `multipole_cgto` call and is not the
same direct atom-pair mapping used by the current Rust H0 helper. The H0 mismatch
is therefore now narrowed to the closed block assembly/reindexing/reuse step
before `diat_trafo`, the post-transform AO writeback, or a scalar branch coupled
to that mapping. Do not change the Rust H0 table accessors based on this evidence;
the next reducer should slice the generic H0 worker around the integral buffer
copy/assembly and H0 writeback.

June 11, 2026 H0 `overlap_cgto` probe update:
`scripts/gxtb_h0_lldb_dump.py --probe h0-overlap-cgto` now breaks on
`___tblite_integral_overlap_MOD_overlap_cgto` during the first public H0 pass.
The initial implementation treated `x7` as a Fortran descriptor; the runtime
values proved that assumption wrong because the apparent descriptor base word was
the first overlap double. The corrected ABI is the same raw-buffer convention as
the multipole probe: `r2`, `vec`, and `intcut` are pointer arguments in `x4`,
`x5`, and `x6`, and the overlap output is a raw buffer pointer in `x7`.

The corrected water run captures 16 calls. Calls 1-5 return to `0x1001a4238`,
which is the H0 worker site immediately before the first `diat_trafo` calls.
For the first O-H direction:

```text
call 1 post overlap: [0.509584906987, 0.264149242789, 0.397363675783, ...]
call 2 post overlap: [stale s/s, 0.235888760679, 0.354851007823, ...]
first diat_trafo input: [0.509584906987, 0, 0.235888760679, 0.354851007823]
```

For the sign-counterpart O-H direction, the z-like p/s component changes sign in
the same way as the first two `diat_trafo` records. For H-H, call 5 writes the
H0 s/s pre-transform source `0.22394101782707865`, which the third
`diat_trafo` call turns into the writeback source `0.6938730506311249` through
`ksig(H,H) = 3.098463414`.

This is the current best localization of the H0 mismatch. The first matrix
writeback source blocks are fed by `overlap_cgto -> in-place buffer reuse/copy
-> diat_trafo -> scaled writeback`, not directly by the earlier
`multipole_cgto` records and not by the ordinary Molden/SCF overlap export. The
next source-code recovery target is therefore the generic H0 worker span around
the overlap-buffer copy/reindex/reuse at return site `0x1001a4238` and the
subsequent `diat_trafo` call at `0x1001a4458`.

June 11, 2026 H0 writeback probe update:
`scripts/gxtb_h0_lldb_dump.py --probe h0-writeback` now breaks on the local
ARM64 CAS-add sites inside the H0 worker: forward writeback at `0x1001a4050`
and reverse writeback at `0x1001a4088`. The probe captures the post-transform
source block value, the scale factor in `d29`, the target AO address/index, and
the old matrix value before the atomic add.

The water run captures 18 additions in the first pass. The final matrix values
are explained exactly by `old + d29 * source`:

| AO target | Source | Scale `d29` | Old target | Final target |
| --- | ---: | ---: | ---: | ---: |
| `(4,0)` and `(0,4)` | `1.3096083758802068` | `-0.2791783548144846` | `-0.0005672976314631277` | `-0.3661816094609684` |
| `(4,2)` and `(2,4)` | `0.6062226186961875` | `-0.2888557523752931` | `-0.00046350768533329054` | `-0.17557439831574096` |
| `(4,3)` and `(3,4)` | `0.9119497961231474` | `-0.2888557523752931` | `-0.00023644619157564225` | `-0.26365839067922253` |
| `(5,4)` and `(4,5)` | `0.6938730506311249` | `-0.1828494157223911` | `-0.00033134601818022864` | `-0.1272056279115945` |

This resolves one major ambiguity: the binary final H0 writeback is a direct
symmetric scaled-add loop, not an AO orientation mistake. The source block is
the unresolved piece. For H-H, the source value equals the binary H0
pre-transform value `0.22394101782707865` multiplied by `ksig(H,H) =
3.098463414`, while the ordinary exported Molden/SCF overlap is
`0.1946340697246`. That mismatch is too large to hide in the final scalar or
writeback loop. It points back to the paper-required H0-adapted q-vSZP
basis/integral path: SI Sec. 1.2 says g-xTB modifies q-vSZP for H0 through
exponent scaling, selected effective-charge parameter scaling, and removal of
first/second-row polarization functions. Production Rust now has a dedicated
H0-adapted q-vSZP lowering path with extracted exponent and `k0/k2/k3`
effective-charge scales; the remaining audit is whether that path reproduces
the binary H0 source blocks before any residual scalar/branch reconstruction.

There is one q-vSZP theory/binary detail to keep explicit while recovering that
state. The printed g-xTB SI Eq. 28 and the open `ref/qvSZP` basis writer use a
CN-charge cross term in the effective-charge descriptor. The ARM64
`cgto_update` and `get_qeff` probes now prove the executable helper receives
the charge and CN separately and computes the same `CN*q` cross term, while it
keeps the standalone q-vSZP quadratic sign convention and the guarded square
root. The next decompile target is therefore not the q-vSZP formula; it is the
charge-model/router state that supplies the charge scalar differing from the
current Rust EEQBC solve.

June 11, 2026 H0-adapted q-vSZP source-block reducer update:
`cargo test -p tb xtb::h0::tests::diagnose_gxtb_h0_qvszp_source_blocks_against_binary -- --ignored --nocapture`
now scans water O/H effective charges through the production H0-adapted q-vSZP
lowering and compares the resulting post-`diat_trafo` source blocks with the
LLDB writeback targets. Before descriptor self-normalization was moved into the
production H0 q-vSZP basis path, restoring only the prepared H0 CGTO qeff
dependency gave a non-exact best fit: `qeff_O = 3.01`,
`qeff_H = 0.7175`, max source-block error `8.849581974933e-2`, O-H first
values `[1.2211125561308787, 0.0, 0.664683044318372, 0.9998926929785706]`,
and H-H `0.7771469588781711`. The binary targets are O-H
`[1.3096083758802068, 0.0, 0.6062226186961875, +/-0.9119497961231474]` and
H-H `0.6938730506311249`.

That negative result is useful: the current H0 gap is already visible in raw
`overlap_cgto` output at the best qeff pair, before `diat_trafo`. The next
target is the binary state that feeds the now-recovered
`normalization * (base + qeff*qcoeff)` callback: the charge/router state that
produces the path-specific qeffs, overlap-derived normalization, descriptor
selection, and then the source-block assembly/reindexing convention.

Follow-up: production H0 q-vSZP lowering now applies descriptor self-overlap
normalization before constructing the `BasisSet`. When the reducer is seeded
with the ARM64-probed immediate-overlap qeffs, `qeff_O=-0.03702146994098871`
and `qeff_H=0.3062218254099106`, it matches the captured O-H/H-H
post-transform source blocks to max error `3.330669073875e-16`. The remaining
source-path recovery target is therefore the charge/router and path-specific
descriptor selection, not the overlap kernel, descriptor normalization, q-vSZP
helper formula, or first source-block assembly.

ACP means **atomic correction potential**. The Rust ACP module currently
implements the table-driven one-electron operator from g-xTB SI Sec. 1.8:

- Eq. 72: ACP/ECP potential family.
- Eq. 75c: `E_ACP = Tr(H_ACP o P)`.
- Eq. 78c: reduced g-xTB Hamiltonian `H_ACP = S_ACP S_ACP^T`.
- Eq. 79: one auxiliary Gaussian projector per angular channel.
- Eq. 80: CN-scaled auxiliary coefficient
  `c_ACP = c_ACP,0 * (1 + k_ACP,CN * CN_A / CN_avg,A)`.

The implementation is intentionally table-driven. The real default `pa_nacp`,
`pa_l_acp`, `ps_acp_exp`, `ps_acp_level`, and `pa_cn_average` tables are now
generated into `xtb::gxtb_xtb_param_data`, and
`AcpParameters::from_gxtb_tables` wires them into the safe Rust ACP model. The
x64 `add_acp -> new_acp -> get_acp` slice passes only the level matrix into the
ACP object; no CN-average or non-zero global scale is visible on that production
path, so the binary-parity constructor uses the stored levels directly while
leaving the SI Eq. 80 helper available. `get_acp` computes the production form
as an overlap product with a separate signed level matrix; in Rust this is
`H_ACP = S_ACP diag(c_ACP) S_ACP^T` with primitive-normalized unit auxiliary
projectors. This is equivalent to the split-coefficient SI form for positive
levels and is required for negative `ps_acp_level` entries.

The revng raw-slice output for `get_scaled_zeff` is saved at
`tmp/revng/get_scaled_zeff.revng.ptml.txt`. The cleaner Rizin/Ghidra output is
saved at `tmp/revng/get_scaled_zeff.rizin-ghidra.c`. The c2rust experiment is in
`tmp/c2rust/`, with generated Rust at `tmp/c2rust/gxtb_scaled_zeff.rs`; it
compiles as a standalone Rust 2021 library, but remains unsafe pointer-oriented
translation output.

## Current Rust Gap

There is no `tb.rs` file in this repository. The relevant Rust implementation
surface is currently:

- `crates/tb/src/xtb/calculator.rs`
- `crates/tb/src/xtb/h0.rs`
- `crates/tb/src/xtb/spec.rs`
- `crates/tb/src/xtb/gfn2.rs`
- `crates/tb/src/scf/fock.rs`
- `crates/tb/src/scf/driver.rs`
- `crates/tb/src/coulomb/*`
- `crates/tb/src/repulsion/*`
- `crates/tb/src/disp/*`
- `crates/tb/src/ceh/*`

The current `XtbCalculator` has fields for `basis`, `h0`, `coulomb`,
`repulsion`, `dispersion`, optional `halogen`, `interactions`, and optional spin
polarization. `CalculatorBuilder` exposes `gfn2`, `gfn1`, `ipea1`, and `ceh`.

The current Fock builder in `crates/tb/src/scf/fock.rs` starts from the
preassembled H0 matrix and then applies SCC potential channels through overlap,
dipole, and quadrupole integral kernels. That is structurally sufficient for
GFN-like charge-potential terms, but it has no hook for a dense density-matrix
exchange build like g-xTB `Elr,MFX` or `EOFX`.

The current generic H0 derivative implementation also needs a g-xTB guardrail:
the non-gradient H0 assembly now carries the recovered `shpoly`/`shpoly2`/
`shpoly4` object shape, but the derivative metadata still stores only the
legacy `get_shpoly` slot and differentiates the old one-slot expression. Until
the H0 source-block/scalar path and its derivative are recovered, that code
should not be considered g-xTB gradient coverage.

The CEH module already contains useful pieces for q-vSZP-like work:

- `crates/tb/src/ceh/basis.rs`
- `crates/tb/src/ceh/diat_trafo.rs`
- `crates/tb/src/ceh/hamiltonian.rs`
- `crates/tb/src/ceh/parameters.rs`

Those should be mined before adding new math for diatomic-frame transformations.

## Current Implementation Status

The first exact g-xTB helpers have been added:

- `crates/tb/src/repulsion/gxtb.rs`
- `crates/tb/src/multicharge/eeqbc2025.rs`
- `crates/tb/src/multicharge/mod.rs`
- `crates/tb/src/repulsion/mod.rs`
- `crates/tb/src/xtb/gxtb.rs`
- `crates/tb/src/xtb/mod.rs`

Implemented functions:

- `scaled_effective_charges`, matching the decompiled `get_scaled_zeff` formula.
- `repulsion_pair_kernel`, matching the scalar contribution recovered from
  `get_repulsion_matrix._omp_fn.0`.
- `coordination_dependent_alpha` and `reduced_pair_alpha`, matching the
  decompiled `update` and matrix alpha path.
- `GxtbRepulsionCache` and `update_repulsion_cache`, filling the non-gradient
  symmetric repulsion matrix from fixed pair tables and geometry/CN data.
- `repulsion_energy_atomwise`, `repulsion_energy`, and
  `repulsion_charge_potential`, matching the decompiled non-gradient
  `get_energy`/`get_potential` matrix-vector contractions.

These live under the Rust/domain `gxtb` module and are deliberately separate
from the current GFN2 repulsion path: g-xTB repulsion is charge-dependent and
must not be represented as a GFN2 parameter tweak.

The xtb-level wiring now adds:

- `GxtbAtomMap`, a fixed atom/element layout for a structure.
- `GxtbRepulsionModel`, which owns decompiled repulsion parameter tables.
- `Eeqbc2025Model`, currently the validated model/cache boundary for decompiled
  EEQBC2025 work arrays.
- `GxtbRepulsionInput`, which requires explicit positions, translations, g-xTB
  CN, and the current repulsion charge-state vector.
- `GxtbModelCache`, carrying the EEQBC2025 and repulsion caches.
- `GxtbModel`, which validates the explicit runtime state and routes energy and
  charge-potential calls to the safe decompiled repulsion port.

This is the correct insertion point for the continuing EEQBC/CN/q-vSZP/H0/ACP
work. It is not a complete `gxtb` calculator yet: EEQBC finite/PBC charges,
q-vSZP lowering, repulsion, ACP defaults, scalar H0 table accessors including
`get_rad`/`get_shpoly2`/`get_shpoly4`, the `new_gxtb_h0spec`/`get_hscale`
angular matrix, and an initial diatomic-frame H0 path exist. Full H0 matrix
parity, calculator wiring, D4S-rev, Coulomb/TB terms, dense Fock exchange, and
gradients are still open.

Validation run:

```sh
cargo test -p tb repulsion::gxtb::tests::scaled_effective_charges_match_decompiled_formula_and_zero_tail
cargo test -p tb repulsion::gxtb::tests::repulsion_pair_kernel_matches_decompiled_matrix_formula
cargo test -p tb repulsion::gxtb::tests::repulsion_cache_update_fills_symmetric_matrix
cargo test -p tb repulsion::gxtb::tests::repulsion_energy_and_charge_potential_match_decompiled_path
cargo test -p tb xtb::gxtb
cargo test -p tb repulsion::
```

The focused g-xTB repulsion tests and broader `repulsion::` slice passed on
2026-06-10.

## Implementation Map

Do not implement g-xTB as a fake GFN2 parameter set. The minimum parity-oriented
path is a new g-xTB model stack with shared infrastructure where it is genuinely
compatible.

1. **Reference fixture generation**

   Keep the binary as the authoritative reference until public source appears.
   Generate fixtures with `ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb --gxtb` for atoms, small neutral
   molecules, ions, open-shell cases, and heavy elements. Capture energy,
   charges, shell populations, orbital energies, SCF cycles, and gradients when
   available. Start with restricted single points before gradients.

2. **Parameter extraction**

   Investigate `___tblite_xtb_gxtb_MOD_export_gxtb_param` first. If it is callable
   through a small harness or C/Rust FFI wrapper, use it to dump structured
   parameters. If not, extract rodata tables using Rizin plus symbol/data refs.
   Do not substitute fitted placeholders: parity requires the actual g-xTB data.

3. **q-vSZP basis**

   Keep q-vSZP source-backed. The Rust module now parses
   `ref/qvSZP/q-vSZP_basis/basisq_gxtb`, ports the standalone q-vSZP coefficient
   scaling and finite `ncoord_basq` CN from `ref/qvSZP`, and lowers atom-specific
   shells into `BasisSet`. Decompile is only useful around q-vSZP when it exposes
   closed g-xTB caller state such as H0-adapted qeff routing, descriptor
   normalization, or binary table selection.

4. **EEQBC2025 charge model**

   Add a multicharge/EEQBC implementation or port it into `crates/tb/src`.
   g-xTB uses EEQBC charges to build the pre-SCF charge state for q-vSZP and
   later charge-dependent components, so this must be available before most
   components can be validated. The repulsion kernel itself consumes the current
   charge-state vector supplied by the caller; the isolated water `get_energy`
   fixture is therefore pinned with its binary-inferred charge state.

5. **g-xTB H0 spec**

   `CoreHamiltonian::new_gxtb` now installs the recovered H0 defaults. The
   remaining H0 work is matrix parity against exported g-xTB binary fixtures and
   validating the H0-adapted q-vSZP source block and shell-pair scalar state.
   q-vSZP exponent scaling, `get_rad`, `get_shpoly2`, `get_shpoly4`, the base
   zero `get_shpoly` accessor, and separate square-root/linear/quadratic
   polynomial fields are now explicit. The ignored water diagnostic shows that
   AO orientation and `S^sc` sign are not the remaining issue; O(p)-H(s) and
   H-H need binary-scalar reconstruction.

6. **Core increment and repulsion**

   Add a core increment interaction and `crates/tb/src/repulsion/gxtb.rs`.
   Repulsion needs EEQBC charge-dependent effective nuclear charges,
   CN-dependent exponents, inverse-distance kernel terms through fourth order,
   and potential/gradient paths.

7. **ACPs**

   The table-driven atomic correction potential operator is implemented under
   `crates/tb/src/xtb/acp.rs` from SI Eqs. 75c, 78c, 79, and 80, and real
   `nacp`/angular/level/exponent defaults are extracted from the x64 binary.
   Remaining ACP work is calculator wiring, potential derivative, and gradients.

8. **Coulomb/TB terms**

   Implemented and fixture-gated for the water component path:

   - onsite first-order shell potential from SI Eqs. 83/89 and binary literals
   - Eq. 86 offsite first-order shell potential, with the sign pinned by the
     ARM64 `tblite_coulomb_charge_type::get_potential` fixture
   - g-xTB effective Coulomb / second-order shell TB with x64-decompiled
     square-root CN shell hardness and SI Eq. 101 screening
   - finite two-body third-order shell TB from rendered SI Eqs. 129/132/133/137/138
     and x64 `new_twobody_thirdorder` literals `1.3`, `0.2093327496`, `2.3`
   - finite onsite fourth-order atom TB from SI Eqs. 140/143 and extracted
     g-xTB descriptor tables

   Still missing:

   - periodic TB3 tau from the binary `get_taumat_3d` path
   - TB3/TB4 gradients
   - g-xTB multipole damping/radius model

   The existing GFN2 multipole and third-order code may be reusable, but the
   binary has separate g-xTB modules and parameter accessors, so treat reuse as
   an implementation optimization, not an assumption.

9. **Exchange**

   Add `crates/tb/src/exchange/fock.rs` or equivalent. Implement:

   - range-separated Mulliken-approximated exchange with the matrix formula from
     the SI
   - onsite correction for missing same-center exchange terms
   - energy and Fock contributions from the density matrix
   - spin-aware behavior consistent with the unrestricted formalism

   This is the main SCF architecture change.

10. **DFT-revD4**

   Add a D4S-rev model path with g-xTB reference charges/polarizabilities and
   the modified charge scaling. The binary symbols show g-xTB-specific reference
   tables, so the existing D4/D4S code must be extended rather than reused as-is.
   Current Rust status: `dftd4::model::GxtbD4SRevModel` is table-backed for
   `Z=1..103`, precomputes reference C6 values with the existing D4 quadrature,
   and implements the pairwise D4S-rev reference weighting. `tblite` exposes
   `D4Dispersion::from_gxtb(structure)` with the x64 call-site parameters
   `s6 = 1.0`, `s8 = 8.5302496868`, `a1 = 0.5395219242`, `a2 = 0`, and
   `s9 = 1.826410691`, plus the lower-level
   `new_d4srev_dispersion(structure, s6, s8, a1, s9)`. The current
   released-binary path is represented by
   `D4Dispersion::from_gxtb_binary_wired(structure)`, which multiplies the SI
   Eq. 161 two-body and ATM scales by named zero constants. This follows the
   SI statement that the DFT-revD4 charge dependency and ATM term were still
   subject to future changes and avoids deleting implemented equations merely
   because the executable has not exposed their SCF/printed-energy wiring.
   The prepared internal g-xTB SCF runtime now owns this binary-wired D4S-rev
   object and cache, and routes it through the existing dispersion potential and
   energy hooks when no explicit dispersion object is supplied. A nonzero
   full-D4S-rev test probe verifies the prepared slot is actually consumed by
   the driver; the public `CalculatorBuilder::gxtb` path is still intentionally
   deferred.

11. **SCF integration**

   Introduce a component interface that can add dense Fock-matrix contributions
   from the current density matrix, not only atom/shell potential channels. The
   SCF loop must rebuild the full Fock matrix each iteration for exchange and
   self-consistent revD4. Existing level-shift code should be reused where it
   already matches the SI behavior.

12. **Builder/API**

   Add `CalculatorBuilder::gxtb` and a Rust/domain-shaped g-xTB calculator path.
   Do not expose `new_gxtb` naming in the repo API. A separate `GxtbCalculator`
   may be cleaner because g-xTB has extra required state: EEQBC model, q-vSZP
   basis state, ACPs, exchange, D4S-rev, multiple CN models, and dense Fock
   builders.

13. **Validation**

   Use binary-generated references at every stage:

   - parameter accessor sanity tests
   - basis dimensions and shell maps by element
   - H0 matrix fixtures for tiny systems if output can be exposed
   - single-point total energy/components/charges/orbitals
   - spin-polarized fixtures
   - gradients after energy parity is stable

## Open Questions

- **Current H0 mismatch, 2026-06-11.** The water H0 binary fixture now gives a
  concrete failure target for the Rust H0 implementation. The original ordinary
  overlap gate failed with max difference `2.2493015447467063e-1 Eh` at AO
  `(0, 4)`. After adding the CEH-style diatomic-frame scaled overlap with
  extracted `ksig`/`kpi`/`kdel`, the same ignored gate failed with max
  difference `3.1503904833617813e-2 Eh` at AO `(3, 4)`. After porting the exact
  `get_rad` accessor into `CoreHamiltonian::new_gxtb`, then adding the proven
  zero base `get_shpoly` slot plus separate `shpoly2`/`shpoly4`, the current
  failure is `3.6484826441417206e-2 Eh` at AO `(3, 4)`. The shell-scalar
  diagnostic shows O(s)-H(s) is nearly matched, O(p)-H(s) is too strong, and
  H-H is too weak. The remaining target is no longer ordinary overlap, scalar
  radius lookup, polynomial slot storage, the `diat_trafo` kernel, or the final
  symmetric writeback loop. The `h0-overlap-cgto`, `diat_trafo`, and writeback
  probes show that overlap output is assembled into an H0-specific source block
  before the final multiply/add. The exact remaining target is the H0-adapted
  q-vSZP source block, then any residual binary shell-pair scalar state and
  same-center/offsite branch semantics.

- Can `export_gxtb_param` be called safely from a harness to dump parameters?
- Does the reference binary expose enough component values through verbosity or
  JSON to avoid black-box finite-difference-only validation?
- Which closed g-xTB caller states around q-vSZP are not covered by
  `ref/qvSZP`, especially H0-adapted descriptor normalization, source-block
  reuse, and binary table selection?
- Which g-xTB gradient paths are analytic in this binary and which are numerical?
  The SI marks many nuclear-gradient sections as future work, while the binary
  reports gradient timing buckets.
- How much of CEH diatomic-frame code is numerically identical to the g-xTB H0
  construction?

## Immediate Next Steps

1. Keep q-vSZP implementation work source-first through `ref/qvSZP` and
   `basisq_gxtb`; use Rizin/rev.ng only for the closed g-xTB caller state around
   q-vSZP, not for regenerating q-vSZP itself.
2. Validate the implemented H0-adapted q-vSZP lowering/source-block path against
   the binary `h0-overlap-cgto`, `diat_trafo`, and `h0-writeback` source values,
   not only against ordinary Molden/SCF overlap. If the H-H/O-H source block
   still differs, use the generic H0 source-block decompile before changing
   production formulas.
3. Extend the H0 fixture extraction only where it still informs the source block
   and branch rules: shell energies after CN/basis adaptation, polynomial
   factors, branch selectors/scalars, deeper `multipole_cgto` block
   construction/reindexing, and same-center paths. Runtime probes already match
   Rust for `get_hscale`, `get_diat_scale`, CN shift, `shpoly2`, `shpoly4`,
   radii, `diat_trafo`, and final symmetric writeback.
4. Normalize the remaining generic H0 `get_hamiltonian` Rizin workers into
   compact Rust-like slice reports focused on source-block assembly and branch
   rules.
5. Use the focused ignored H0 shell-pair ratio gate as the reducer acceptance
   check for O(p)-H(s) and H-H, then port the exact source/scalar fix before
   enabling the full water H0 matrix gate at the existing `3.0e-12` tolerance.
6. Extend `scripts/gxtb_h0_lldb_dump.py` to more molecules and deeper
   breakpoints so shell-pair rules are not inferred from one public wrapper
   matrix.
7. Broaden first-/second-order shell TB parity beyond the water fixture, then
   wire the component into the public g-xTB calculator path after the
   one-electron `HEHT + HACP` orchestration is stable.
8. Add dense Fock contribution plumbing before implementing range-separated
   Mulliken Fock exchange, so the exchange module has a correct SCF insertion
   point.
