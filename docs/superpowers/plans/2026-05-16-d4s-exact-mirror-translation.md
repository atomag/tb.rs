# D4S Exact Mirror Translation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` when splitting this work across agents, or `superpowers:executing-plans` when implementing it in one session. Execute this plan task-by-task and keep checkbox state updated as each item is completed.

**Goal:** translate the upstream Fortran D4S dispersion backend and tests into Rust with a 1:1 mirror of file naming, structure, variable names, and data flow wherever Rust allows it.

**Non-goal:** do not change GFN2 production behavior to use D4S. Upstream `tblite` GFN2 uses D4, not D4S. D4S is needed for test-suite parity and the generic smooth dispersion path.

**Reference sources:**

- `ref/tblite/build/_deps/dftd4-src/src/dftd4/model/d4s.f90`
- `ref/tblite/build/_deps/dftd4-src/src/dftd4/model/d4.f90`
- `ref/tblite/build/_deps/dftd4-src/src/dftd4/model/type.f90`
- `ref/tblite/build/_deps/dftd4-src/src/dftd4/data/wfpair.f90`
- `ref/tblite/src/tblite/disp/d4.f90`
- `ref/tblite/test/unit/test_dispersion.f90`

**Rust targets:**

- `crates/dftd4/src/data/wfpair.rs`
- `crates/dftd4/src/data/mod.rs`
- `crates/dftd4/src/model/type.rs`
- `crates/dftd4/src/model/d4.rs`
- `crates/dftd4/src/model/d4s.rs`
- `crates/dftd4/src/model/mod.rs`
- `crates/dftd4/src/lib.rs`
- `crates/tblite/src/disp/d4.rs`
- `crates/tblite/tests/test_dispersion.rs`
- `docs/tblite-gfn2-d4-test-translation-inventory.md`

## What D4S Is Missing Now

- `crates/dftd4/src/model.rs` only contains `D4Model`. There is no `D4SModel` mirror for Fortran `type, extends(dispersion_model) :: d4s_model`.
- The Rust D4 model has a scalar `wf: Real`; D4S needs `wf: Array2<Real>` indexed by element pair, mirroring Fortran `real(wp), allocatable :: wf(:, :)`.
- The Rust model weight path uses `Array2<Real>` for `gwvec`, `gwdcn`, and `gwdq`. Fortran D4S requires `Array3<Real>` with shape `(mref, nat, ncoup)`, where `ncoup = mol%nat`.
- `DispersionCache` in `crates/tblite/src/disp/d4.rs` collapsed Fortran arrays to `Array2`. D4S requires the original Fortran shape for `vvec`, `gwvec`, `dgwdq`, and cached `gwdcn`.
- Rust has no translation of `dftd4_data_wfpair` / `get_wfpair_val`, so D4S cannot construct its pair-dependent exponent matrix.
- `D4Dispersion` has no D4S constructor matching Fortran `new_d4s_dispersion`.
- `get_energy` and `get_potential` only implement the `ncoup == 1` D4 fast path. Fortran has separate pairwise loops for `ncoup > 1`.
- The mirrored Rust `test_dispersion.rs` includes D4 cases only. Upstream D4S cases are not translated:
  - `test_e_d4s_mb01`
  - `test_e_d4s_mb02`
  - `test_p_d4s_mb03`
  - `test_p_d4s_mb04`

## File Mapping

Keep these names and module boundaries so source-to-source review stays mechanical:

| Fortran source | Rust mirror |
| --- | --- |
| `dftd4/data/wfpair.f90` | `crates/dftd4/src/data/wfpair.rs` |
| `dftd4/model/type.f90` | `crates/dftd4/src/model/type.rs` |
| `dftd4/model/d4.f90` | `crates/dftd4/src/model/d4.rs` |
| `dftd4/model/d4s.f90` | `crates/dftd4/src/model/d4s.rs` |
| `tblite/disp/d4.f90` | `crates/tblite/src/disp/d4.rs` |
| `test/unit/test_dispersion.f90` | `crates/tblite/tests/test_dispersion.rs` |

## Implementation Tasks

- [x] 1. Add the first failing D4S mirror test.

  Edit `crates/tblite/tests/test_dispersion.rs`. Add `test_e_d4s_mb01` beside `test_e_d4_mb01`, preserving the upstream name and reference value:

  ```rust
  #[test]
  fn test_e_d4s_mb01() {
      let thr = 1.0e-9;
      let mol = get_structure("mindless01");
      let qat = Array1::from_vec(qat());
      let disp = D4Dispersion::new_d4s_dispersion(&mol, DampingParam::Rational(RationalDampingParam::new(
          1.0, 0.0, 0.4, 5.0, 1.0, 14.0,
      )));
      let ref_ = -2.5035710126985792E-03;
      test_e(&mol, &qat, &disp, ref_, thr);
  }
  ```

  Run:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p tblite --test test_dispersion test_e_d4s_mb01 -- --nocapture
  ```

  Expected failure at this point: `D4Dispersion::new_d4s_dispersion` does not exist.

- [x] 2. Split `crates/dftd4/src/model.rs` into Fortran-shaped modules without changing behavior.

  Create `crates/dftd4/src/model/` and move the current D4 implementation into `crates/dftd4/src/model/d4.rs`. Add `crates/dftd4/src/model/mod.rs`:

  ```rust
  pub mod d4;
  pub mod r#type;

  pub use d4::{D4Model, D4QMod};
  pub use r#type::DispersionModel;
  ```

  Add `crates/dftd4/src/model/type.rs` with the shared trait shape needed by both D4 and D4S:

  ```rust
  use ndarray::{Array1, Array2, Array3};

  use crate::{D4Result, Real};
  use crate::cutoff::RealspaceCutoff;
  use crate::ncoord::NCoord;
  use mctc::{Molecule, RadialMoments};

  pub trait DispersionModel {
      fn ncoup(&self) -> usize;
      fn ref_charges(&self) -> &Array2<Real>;
      fn r4r2(&self) -> &Array1<Real>;
      fn rcov(&self) -> &Array1<Real>;
      fn en(&self) -> &Array1<Real>;

      fn weight_references(
          &self,
          mol: &Molecule,
          cn: &Array1<Real>,
          dcndr: Option<&Array3<Real>>,
          dcndl: Option<&Array3<Real>>,
          q: &Array1<Real>,
          with_dq: bool,
          gwvec: &mut Array3<Real>,
          gwdcn: Option<&mut Array3<Real>>,
          gwdq: Option<&mut Array3<Real>>,
      ) -> D4Result<()>;

      fn get_atomic_c6(
          &self,
          mol: &Molecule,
          gwvec: &Array3<Real>,
          gwdcn: Option<&Array3<Real>>,
          gwdq: Option<&Array3<Real>>,
      ) -> D4Result<(Array2<Real>, Option<Array3<Real>>, Option<Array3<Real>>)>;

      fn get_polarizabilities(
          &self,
          mol: &Molecule,
          cn: &Array1<Real>,
          q: &Array1<Real>,
      ) -> D4Result<Array2<Real>>;
  }
  ```

  Keep `dftd4::model::D4Model` and `dftd4::model::D4QMod` public paths unchanged. Update `crates/dftd4/src/lib.rs` only if the module declaration has to switch from the old file module to the new directory module.

  Run:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p dftd4
  RUSTFLAGS=-Awarnings cargo test -q -p tblite --test test_dispersion -- --nocapture
  ```

- [x] 3. Translate `dftd4/data/wfpair.f90` exactly.

  Add `crates/dftd4/src/data/mod.rs`:

  ```rust
  pub mod wfpair;
  ```

  Add `pub mod data;` to `crates/dftd4/src/lib.rs`.

  Add `crates/dftd4/src/data/wfpair.rs` mirroring the Fortran public API:

  ```rust
  use crate::Real;

  pub const MAX_ELEM: usize = 118;

  pub fn get_wfpair_val(numi: usize, numj: usize) -> Real {
      get_wfpair_val_num(numi, numj)
  }

  pub fn get_wfpair_val_sym(symi: &str, symj: &str) -> Real {
      let numi = element_number(symi);
      let numj = element_number(symj);
      get_wfpair_val_num(numi, numj)
  }

  pub fn get_wfpair_val_num(numi: usize, numj: usize) -> Real {
      WEIGHT_FACTORS[numi - 1][numj - 1]
  }
  ```

  Translate the Fortran `weight_factors(max_elem,max_elem)` table as `WEIGHT_FACTORS: [[Real; MAX_ELEM]; MAX_ELEM]` using the same row/column orientation as Fortran lookup `weight_factors(numi, numj)`. Use a one-shot parser so the table is not hand-transcribed. The script should parse all `data weight_factors(:, <col>) / ... /` blocks from `wfpair.f90`, emit Rust numeric literals, and fail unless it emits exactly `118 * 118` values.

  Add tests in `wfpair.rs` using direct values from the Fortran file:

  ```rust
  #[test]
  fn get_wfpair_val_num_matches_table() {
      assert_eq!(get_wfpair_val_num(1, 1), WEIGHT_FACTORS[0][0]);
      assert_eq!(get_wfpair_val_num(118, 118), WEIGHT_FACTORS[117][117]);
  }
  ```

  Run:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p dftd4 data::wfpair -- --nocapture
  ```

- [x] 4. Convert D4 model weights to the Fortran 3D cache shape while preserving D4 results.

  In `crates/dftd4/src/model/d4.rs`, keep `pub struct D4Model` field names matching existing Rust and Fortran names. Make D4 return `ncoup() == 1`.

  Change D4 weight arrays from `Array2` to `Array3` and index the single coupling plane exactly like Fortran `gwvec(iref, iat, 1)`:

  ```rust
  impl DispersionModel for D4Model {
      fn ncoup(&self) -> usize {
          1
      }

      fn weight_references(
          &self,
          mol: &Molecule,
          cn: &Array1<Real>,
          dcndr: Option<&Array3<Real>>,
          dcndl: Option<&Array3<Real>>,
          q: &Array1<Real>,
          with_dq: bool,
          gwvec: &mut Array3<Real>,
          gwdcn: Option<&mut Array3<Real>>,
          gwdq: Option<&mut Array3<Real>>,
      ) -> D4Result<()> {
          // Existing D4 loop body remains atom-local; writes go to [iref, iat, 0].
      }
  }
  ```

  Update `get_atomic_c6` for D4 to read only coupling plane `0`, preserving the existing formula:

  ```rust
  let gw_i = gwvec[[iref, iat, 0]];
  let gw_j = gwvec[[jref, jat, 0]];
  ```

  Run:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p dftd4
  ```

- [x] 5. Refactor `tblite` D4 cache to mirror Fortran allocation.

  In `crates/tblite/src/disp/d4.rs`, change cache fields to the Fortran dimensionality:

  ```rust
  pub struct DispersionCache {
      pub dispmat: Option<Array4<Real>>,
      pub vvec: Option<Array3<Real>>,
      pub gwvec: Option<Array3<Real>>,
      pub dgwdq: Option<Array3<Real>>,
      pub cached_gwdcn: Option<Array3<Real>>,
      pub cached_c6: Option<Array2<Real>>,
      pub cached_dc6dcn: Option<Array3<Real>>,
      pub cached_dc6dq: Option<Array3<Real>>,
      pub last_mref: usize,
      pub last_nat: usize,
      pub last_ncoup: usize,
  }
  ```

  Replace `ensure_allocated(mref, nat)` with:

  ```rust
  pub fn ensure_allocated(&mut self, mref: usize, nat: usize, ncoup: usize) {
      // Allocate vvec, gwvec, dgwdq, and cached_gwdcn as [mref, nat, ncoup].
      // Allocate dispmat as [mref, nat, mref, nat].
      // Allocate c6 and derivative arrays unchanged.
  }
  ```

  Keep the D4 fast path by passing coupling plane `0` as an `ArrayView2`:

  ```rust
  use ndarray::{ArrayView2, ArrayViewMut2, Axis};

  fn apply_dispmat_fortran(
      dispmat: &Array4<Real>,
      gwvec: ArrayView2<'_, Real>,
      alpha: Real,
      vvec: ArrayViewMut2<'_, Real>,
  ) {
      // Existing routine body remains unchanged except for view types.
  }
  ```

  In D4-only branches:

  ```rust
  let gwvec0 = gwvec.index_axis(Axis(2), 0);
  let vvec0 = vvec.index_axis_mut(Axis(2), 0);
  apply_dispmat_fortran(dispmat, gwvec0, 1.0, vvec0);
  ```

  Run the existing D4 tests after this refactor:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p tblite --test test_dispersion -- --nocapture
  ```

- [x] 6. Translate `dftd4/model/d4s.f90` as `crates/dftd4/src/model/d4s.rs`.

  Add `pub mod d4s;` and `pub use d4s::D4SModel;` to `crates/dftd4/src/model/mod.rs`.

  Mirror the Fortran model fields and constructor:

  ```rust
  pub struct D4SModel {
      pub ncoup: usize,
      pub ga: Real,
      pub gc: Real,
      pub wf: Array2<Real>,
      pub ref_: Vec<usize>,
      pub zeff: Array1<Real>,
      pub eta: Array1<Real>,
      pub rcov: Array1<Real>,
      pub en: Array1<Real>,
      pub r4r2: Array1<Real>,
      pub q: Array2<Real>,
      pub cn: Array2<Real>,
      pub aiw: Array2<Real>,
      pub c6: Array3<Real>,
      pub ngw: Array2<usize>,
  }
  ```

  Use Rust field name `ref_` for Fortran `ref`, as current D4 already does.

  Constructor behavior must match Fortran `new_d4s_model`:

  ```rust
  impl D4SModel {
      pub fn new_d4s_model(
          mol: &Molecule,
          ga: Option<Real>,
          gc: Option<Real>,
          qmod: Option<D4QMod>,
      ) -> D4Result<Self> {
          // Reject elements 104..111 like Fortran.
          // ncoup = mol.numbers.len().
          // ga default = 3.0, gc default = 2.0.
          // wf(izp, jzp) = get_wfpair_val(izp, jzp) for unique species pairs.
          // Copy D4 reference loading for rcov, en, zeff, eta, r4r2, ref_, cn, q, aiw, ngw, c6.
          // Keep qmod branches eeq, eeqbc, and gfn2 aligned with D4.
      }
  }
  ```

  Translate D4S `weight_references` with pair-dependent coupling:

  ```rust
  for iat in 0..mol.numbers.len() {
      let izp = mol.numbers[iat] as usize;
      for jat in 0..mol.numbers.len() {
          let jsp = species_id[jat];
          let jzp = mol.numbers[jat] as usize;
          let wf = igw * self.wf[[izp - 1, jzp - 1]];
          for iref in 0..self.ref_[isp] {
              gwvec[[iref, iat, jat]] = ...;
              if let Some(gwdcn) = gwdcn.as_deref_mut() {
                  gwdcn[[iref, iat, jat]] = ...;
              }
              if with_dq {
                  if let Some(gwdq) = gwdq.as_deref_mut() {
                      gwdq[[iref, iat, jat]] = ...;
                  }
              }
          }
      }
  }
  ```

  Translate D4S `get_atomic_c6` with the Fortran pair-specific product:

  ```rust
  let gw_i = gwvec[[iref, iat, jat]];
  let gw_j = gwvec[[jref, jat, iat]];
  let c6ij = self.c6[[iref, jref, ij]];
  c6[[iat, jat]] += gw_i * gw_j * c6ij;
  ```

  Translate D4S `get_polarizabilities` using the diagonal partner slot:

  ```rust
  let gw = gwvec[[iref, iat, iat]];
  ```

  Run:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p dftd4
  ```

- [x] 7. Add D4S support to `D4Dispersion` without changing D4 callers.

  In `crates/tblite/src/disp/d4.rs`, use an enum or boxed trait object that preserves the public D4 constructor while allowing D4S:

  ```rust
  pub enum D4DispersionModel {
      D4(D4Model),
      D4S(D4SModel),
  }

  impl D4DispersionModel {
      fn as_model(&self) -> &dyn DispersionModel {
          match self {
              Self::D4(model) => model,
              Self::D4S(model) => model,
          }
      }
  }
  ```

  Keep existing constructors and add the Fortran mirror constructor:

  ```rust
  impl D4Dispersion {
      pub fn new_d4_dispersion(mol: &Molecule, param: DampingParam) -> Self {
          Self::new_fortran(mol, param)
      }

      pub fn new_d4s_dispersion(mol: &Molecule, param: DampingParam) -> Self {
          let model = D4SModel::new_d4s_model(mol, None, None, None).unwrap();
          Self {
              model: D4DispersionModel::D4S(model),
              param,
              cutoff: RealspaceCutoff::default(),
          }
      }
  }
  ```

  Update `get_energy` to match the Fortran `ncoup > 1` branch:

  ```rust
  if model.ncoup() > 1 {
      for iat in 0..nat {
          for jat in 0..nat {
              for iref in 0..mref {
                  for jref in 0..mref {
                      energies[iat] += 0.5
                          * dispmat[[iref, iat, jref, jat]]
                          * gwvec[[iref, iat, jat]]
                          * gwvec[[jref, jat, iat]];
                  }
              }
          }
      }
  } else {
      // Existing D4 plane-0 path.
  }
  ```

  Update `get_potential` to match the Fortran `ncoup > 1` branch:

  ```rust
  if model.ncoup() > 1 {
      let mut tmp_vat = Array1::<Real>::zeros(nat);
      for iat in 0..nat {
          for jat in 0..nat {
              for iref in 0..mref {
                  for jref in 0..mref {
                      tmp_vat[iat] += dispmat[[iref, iat, jref, jat]]
                          * dgwdq[[iref, iat, jat]]
                          * gwvec[[jref, jat, iat]];
                  }
              }
          }
      }
      for iat in 0..nat {
          vat[iat] += tmp_vat[iat];
      }
  } else {
      // Existing D4 plane-0 path.
  }
  ```

  Run the first D4S test:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p tblite --test test_dispersion test_e_d4s_mb01 -- --nocapture
  ```

- [x] 8. Translate the remaining upstream D4S dispersion tests 1:1.

  Add these tests to `crates/tblite/tests/test_dispersion.rs` with names and reference values from `ref/tblite/test/unit/test_dispersion.f90`:

  ```rust
  #[test]
  fn test_e_d4s_mb02() {
      let thr = 1.0e-9;
      let mol = get_structure("mindless02");
      let qat = Array1::from_vec(qat());
      let disp = D4Dispersion::new_d4s_dispersion(&mol, DampingParam::Rational(RationalDampingParam::new(
          1.0, 0.0, 0.4, 5.0, 1.0, 14.0,
      )));
      let ref_ = -4.0744895782408065E-03;
      test_e(&mol, &qat, &disp, ref_, thr);
  }

  #[test]
  fn test_p_d4s_mb03() {
      let thr = 1.0e-9;
      let mol = get_structure("mindless03");
      let qat = Array1::from_vec(qat());
      let disp = D4Dispersion::new_d4s_dispersion(&mol, DampingParam::Rational(RationalDampingParam::new(
          1.0, 0.0, 0.4, 5.0, 1.0, 14.0,
      )));
      test_p(&mol, &qat, &disp, thr);
  }

  #[test]
  fn test_p_d4s_mb04() {
      let thr = 1.0e-9;
      let mol = get_structure("mindless04");
      let qat = Array1::from_vec(qat());
      let disp = D4Dispersion::new_d4s_dispersion(&mol, DampingParam::Rational(RationalDampingParam::new(
          1.0, 0.0, 0.4, 5.0, 1.0, 14.0,
      )));
      test_p(&mol, &qat, &disp, thr);
  }
  ```

  Run:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p tblite --test test_dispersion -- --nocapture
  ```

- [x] 9. Wire the generic smooth dispersion path.

  Inspect the Rust parameter calculator path that mirrors `ref/tblite/src/tblite/xtb/calculator.f90::add_dispersion`. If the Rust parameter object exposes `param.dispersion.smooth`, route it exactly like Fortran:

  ```rust
  if param.dispersion.smooth {
      D4Dispersion::new_d4s_dispersion(mol, damping_param)
  } else {
      D4Dispersion::new_d4_dispersion(mol, damping_param)
  }
  ```

  Keep GFN2-specific construction on D4:

  ```rust
  // GFN2 mirrors ref/tblite/src/tblite/xtb/gfn2.f90::add_dispersion.
  D4Dispersion::new_d4_dispersion(mol, damping_param)
  ```

  Execution note: the Rust GFN2/GFN1/IPEA1 calculator constructors are currently hard-coded and do not expose the generic `param_record` dispersion-construction path from Fortran `calculator.f90`. GFN2 remains on D4 by `D4Dispersion::from_gfn2`; the new `D4Dispersion::new_d4s_dispersion` constructor is available for a future generic parameter builder that reads `DispersionRecord::smooth`.

- [x] 10. Update translation inventory and verification notes.

  Update `docs/tblite-gfn2-d4-test-translation-inventory.md`:

  - Move `test_e_d4s_mb01`, `test_e_d4s_mb02`, `test_p_d4s_mb03`, and `test_p_d4s_mb04` from missing to translated.
  - Add `dftd4/data/wfpair.f90`, `dftd4/model/type.f90`, `dftd4/model/d4.f90`, and `dftd4/model/d4s.f90` to backend mirror status.
  - Note that GFN2 production still uses D4 by design.

  Final verification commands:

  ```bash
  RUSTFLAGS=-Awarnings cargo test -q -p dftd4
  RUSTFLAGS=-Awarnings cargo test -q -p tblite --test test_dispersion -- --nocapture
  RUSTFLAGS=-Awarnings cargo test -q -p tblite -- --list
  ```

  If `cargo test -p tblite -- --list` is still blocked by unrelated test-only `Cgto { gamma }` initializers, record that blocker in the final handoff and keep the focused D4/D4S evidence.

## Acceptance Criteria

- `crates/dftd4/src/data/wfpair.rs` mirrors `dftd4/data/wfpair.f90` and exposes `get_wfpair_val`.
- `crates/dftd4/src/model/d4s.rs` mirrors `dftd4/model/d4s.f90` with pair-dependent `wf`, `ncoup = nat`, pairwise `weight_references`, pairwise `get_atomic_c6`, and diagonal-slot `get_polarizabilities`.
- D4 remains numerically unchanged after the internal `Array3` cache refactor.
- `D4Dispersion::new_d4s_dispersion` exists and mirrors Fortran naming.
- The four upstream D4S tests in `test_dispersion.f90` are translated into `crates/tblite/tests/test_dispersion.rs` and pass with the upstream thresholds.
- GFN2 still constructs D4, not D4S.
