# tblite Fortran → Rust Translation Plan

## Status: In Progress

## Scope

Translation of remaining untranslated Fortran files in `ref/tblite/src/tblite/` to Rust in `crates/tblite/src/`.

**Convention:** Each `.f90` file → one `.rs` file in the corresponding `crates/tblite/src/<module>/` dir. Module structure mirrors Fortran.

---

## Gap Summary

### Gaps in already-translated modules

| File | Lines | Description |
|------|-------|-------------|
| `container/list.f90` | 425 | Neighbor list logic |
| `container/type.f90` | 178 | Container types |
| `container/cache.f90` | 83 | Cache mechanism |
| `disp/cache.f90` | 38 | D3/D4 cache |
| `scf/diag.f90` | 210 | SCF eigenvalue diagnostics |
| `wavefunction/mulliken.f90` | ? | Mulliken population analysis |
| `integral/diat_trafo.f90` | 817 | Diatomic transformation (→ `ceh/diat_trafo.rs` exists, check parity) |

### Untranslated modules (by priority)

| Module | Files | Total Lines | Note |
|--------|-------|-------------|------|
| `param/` | 14 | ~3232 | TOML param parsing |
| `data/` | 1 | 169 | Element/spin data |
| `io/` | 14 | ~2814 | numpy file I/O |
| `context/` | 3 | 356 | Logger, solver, terminal |
| `output/` | 3 | 424 | ascii, format, property |
| `blas/` | 3 | 1040 | BLAS wrappers (check if covered by existing lapack/) |
| `mesh/` | 1 | 5115 | Lebedev-Laikov grids (mostly data) |
| `post_processing/` | 13 | ~2747 | list, molmom, wbo, xtb-ml |

---

## Phase 1: Critical Gaps (fix incomplete translations)

### 1.1 `container/` subdir — existing `container.rs` needs breaking into 3 files

**`crates/tblite/src/container/` (new subdir)**

- [ ] `container/type.f90` (178 lines) → `container/type.rs`
  - Functions: `container` type, `container_cache` type, `next`, `reset`, `update`
- [ ] `container/cache.f90` (83 lines) → `container/cache.rs`
  - Functions: `cache` type, `get`, `set`, `clear`
- [ ] `container/list.f90` (425 lines) → `container/list.rs`
  - Functions: `list` type, `init`, `push`, `get_neighbor`, `update`, `empty`, `resize`

**Existing:** `crates/tblite/src/container.rs` (533 lines) — rename to `container/mod.rs` or integrate.

---

### 1.2 `disp/cache.f90` (38 lines) → `crates/tblite/src/disp/cache.rs`

- [ ] `cache` type + `get_cache`, `set_cache`, `clear_cache`
- Small file, easy verify against Fortran

---

### 1.3 `scf/diag.f90` (210 lines) → `crates/tblite/src/scf/diag.rs`

- [ ] `diag` type for eigenvalue diagnostics
- Functions: `write_eig`, `print_eig`, `get_homo`, `get_lumo`, `eig_error`

---

### 1.4 `wavefunction/mulliken.f90` → `crates/tblite/src/wavefunction/mulliken.rs`

- [ ] Check if already implied by `bondorder.rs` or `charge.rs`
- If distinct: Mulliken population analysis routines

---

## Phase 2: `param/` — TOML parameter parsing (14 files, ~3232 lines)

**All param files follow the same serde pattern:** `load_from_toml`, `dump_to_toml`, `load_from_array`, `dump_to_array`.

### Group A — Record types (serde pattern, ~150-750 lines each)

- [ ] `param/element.f90` (751 lines) → `crates/tblite/src/param/element.rs`
  - Types: `element_record`, `element_mask`
  - Functions: `load_from_toml`, `dump_to_toml`, `load_from_array`, `dump_to_array`, `get_*` helpers (multipole, shells, levels, slater, refocc, ngauss, kcn, lgam)

- [ ] `param/mask.f90` (442 lines) → `crates/tblite/src/param/mask.rs`
  - Types: `param_mask`, `allowed_records`
  - Functions: `load_from_toml`, `dump_to_toml`, `load_from_array`, `dump_to_array`
  - Contains: `hamiltonian_mask`, `dispersion_mask`, `repulsion_mask`, `charge_mask`, `multipole_mask`, `halogen_mask`, `thirdorder_mask`, `element_mask`

- [ ] `param/hamiltonian.f90` (290 lines) → `crates/tblite/src/param/hamiltonian.rs`
  - Types: `hamiltonian_record`, `hamiltonian_mask`
  - Functions: `load_from_toml`, `dump_to_toml`, `load_from_array`, `dump_to_array`

### Group B — Shorter param files (~150-250 lines each)

- [ ] `param/dispersion.f90` (208 lines) → `param/dispersion.rs`
- [ ] `param/repulsion.f90` (150 lines) → `param/repulsion.rs`
- [ ] `param/multipole.f90` (172 lines) → `param/multipole.rs`
- [ ] `param/halogen.f90` (143 lines) → `param/halogen.rs`
- [ ] `param/charge.f90` (168 lines) → `param/charge.rs`
- [ ] `param/thirdorder.f90` (161 lines) → `param/thirdorder.rs`
- [ ] `param/serde.f90` (170 lines) → `param/serde.rs` (base trait)

### Group C — ML param

- [ ] `param/xtbml.f90` (254 lines) → `param/xtbml.rs`
- [ ] `param/molmom.f90` (156 lines, in `param/post_processing/`) → `param/molmom.rs`
- [ ] `param/post_processing.f90` (167 lines) → `param/post_processing.rs`

---

## Phase 3: `data/` — Element data (1 file)

- [ ] `data/spin.f90` (169 lines) → `crates/tblite/src/data/spin.rs`
  - Types: spin channel data, atomic spin properties
  - Functions: `get_nalpha`, `get_nbeta`, `get_multiplicity`

---

## Phase 4: `context/` — Context/logger (3 files, 356 lines)

- [ ] `context/logger.f90` (49 lines) → `crates/tblite/src/context/logger.rs`
- [ ] `context/solver.f90` (65 lines) → `crates/tblite/src/context/solver.rs`
- [ ] `context/terminal.f90` (242 lines) → `crates/tblite/src/context/terminal.rs`
  - Note: `context.rs` already exists in `crates/tblite/src/` as a single file — needs splitting

---

## Phase 5: `output/` — Output formatting (3 files, 424 lines)

- [ ] `output/property.f90` (70 lines) → `crates/tblite/src/output/property.rs`
- [ ] `output/format.f90` (67 lines) → `crates/tblite/src/output/format.rs`
- [ ] `output/ascii.f90` (287 lines) → `crates/tblite/src/output/ascii.rs`
  - Note: `output.rs` already exists — needs splitting/integration

---

## Phase 6: `blas/` — BLAS wrappers (3 files, 1040 lines)

- [ ] `blas/level1.f90` (155 lines) → `crates/tblite/src/blas/level1.rs`
- [ ] `blas/level2.f90` (410 lines) → `crates/tblite/src/blas/level2.rs`
- [ ] `blas/level3.f90` (475 lines) → `crates/tblite/src/blas/level3.rs`
  - Note: `blas.rs` already exists and wraps `algebra::blas` — check if level1/2/3 add new functionality or just re-export

---

## Phase 7: `mesh/` — Lebedev grids (5115 lines)

- [ ] `mesh/lebedev.f90` (5115 lines) → `crates/tblite/src/mesh/lebedev.rs`
  - Mostly pre-computed data tables (LD0006 through LD5810 subroutines)
  - Public API: `get_angular_grid`, `grid_size`, `list_bisection`
  - 32 grid sizes from 6 to 5810 points
  - Helper: `gen_oh1` through `gen_oh6` for octahedron symmetry

---

## Phase 8: `io/` — numpy file I/O (14 files, ~2814 lines)

### Core I/O

- [ ] `io/tag.f90` (299 lines) → `crates/tblite/src/io/tag.rs`
- [ ] `io/numpy.f90` (30 lines) → `crates/tblite/src/io/numpy.rs` (module entry)

### numpy/ subdir

- [ ] `io/numpy/constants.f90` (45 lines) → `io/numpy/constants.rs`
- [ ] `io/numpy/crc32.f90` (209 lines) → `io/numpy/crc32.rs`
- [ ] `io/numpy/utils.f90` (199 lines) → `io/numpy/utils.rs`
- [ ] `io/numpy/zip.f90` (190 lines) → `io/numpy/zip.rs`
- [ ] `io/numpy/save.f90` (251 lines) → `io/numpy/save.rs`
- [ ] `io/numpy/savez.f90` (363 lines) → `io/numpy/savez.rs`
- [ ] `io/numpy/load.f90` (845 lines) → `io/numpy/load.rs`
- [ ] `io/numpy/loadz.f90` (363 lines) → `io/numpy/loadz.rs`

---

## Phase 9: `post_processing/` — Post-processing (13 files, ~2747 lines)

### Core post-processing

- [ ] `post_processing/type.f90` (118 lines) → `crates/tblite/src/post_processing/type.rs`
- [ ] `post_processing/molmom.f90` (125 lines) → `crates/tblite/src/post_processing/molmom.rs`
- [ ] `post_processing/list.f90` (293 lines) → `crates/tblite/src/post_processing/list.rs`
- [ ] `post_processing/wbo.f90` (141 lines) → `crates/tblite/src/post_processing/wbo.rs`

### xtb-ml/ subdir (ML-based post-processing)

- [ ] `post_processing/xtb-ml/geometry.f90` (154 lines) → `post_processing/xtb_ml/geometry.rs`
- [ ] `post_processing/xtb-ml/features.f90` (115 lines) → `post_processing/xtb_ml/features.rs`
- [ ] `post_processing/xtb-ml/orbital_energy.f90` (306 lines) → `post_processing/xtb_ml/orbital_energy.rs`
- [ ] `post_processing/xtb-ml/atomic_frontier_orbitals.f90` (211 lines) → `post_processing/xtb_ml/atomic_frontier_orbitals.rs`
- [ ] `post_processing/xtb-ml/convolution.f90` (196 lines) → `post_processing/xtb_ml/convolution.rs`
- [ ] `post_processing/xtb-ml/density.f90` (849 lines) → `post_processing/xtb_ml/density.rs`
- [ ] `post_processing/xtb-ml/energy.f90` (219 lines) → `post_processing/xtb_ml/energy.rs`
- [ ] `post_processing/xtb-ml/xtbml.f90` (260 lines) → `post_processing/xtb_ml/xtbml.rs`

---

## Subagent Dispatch Order

```
1. container/list.rs       (425 lines — neighbor list, critical)
2. container/type.rs      (178 lines)
3. container/cache.rs     (83 lines)
4. disp/cache.rs           (38 lines)
5. scf/diag.rs             (210 lines)
6. wavefunction/mulliken.rs (check if needed first)
7. param/element.rs        (751 lines — largest param file)
8. param/mask.rs           (442 lines)
9. param/hamiltonian.rs     (290 lines)
10-18. param/* (remaining 9 param files)
19. data/spin.rs
20-22. context/* (3 files)
23-25. output/* (3 files)
26-28. blas/* (3 files)
29. mesh/lebedev.rs        (5115 lines — data driven)
30-37. io/* (8 files + numpy.rs)
38-51. post_processing/* (13 files)
```

---

## Translation Conventions

1. **Module header**: `//! Reference: tblite/src/tblite/<module>/<file>.f90`
2. **Types first**: translate Fortran `type` → Rust `struct`/`enum`
3. **Functions**: translate `subroutine` → `fn`, `function` → `fn` with return value
4. **Error handling**: Fortran `error` out-param → Rust `Result<T>` or `anyhow::Result`
5. **Array shapes**: Fortran explicit-shape `real(wp) :: arr(n)` → `ndarray::Array1<Real>` or `ArrayView1`
6. **No LAPACK calls**: use existing patterns from `crates/algebra/src/lapack/`
7. **Tests**: one `#[cfg(test)]` module per file with parity check against Fortran reference values

## Verification

After each file:
- `cargo check -p tblite` passes
- Any existing tests continue to pass
- Parity test if reference output exists
