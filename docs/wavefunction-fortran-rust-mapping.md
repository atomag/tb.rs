# Wavefunction Fortran-to-Rust Routine Mapping

Scope: `tblite/src/tblite/wavefunction/{guess,restart,spin,mulliken}.f90` to Rust under `crates/tb/src/wavefunction/` and `crates/tb/src/scf/iterator.rs`.

## guess.f90

| Fortran routine | Rust implementation | Status | Notes |
| --- | --- | --- | --- |
| `sad_guess_qat` | `wavefunction::guess::sad_guess_atomic_charges` | Implemented | Faithful equal-charge partition (`mol%charge / mol%nat`). |
| `sad_guess_qsh` | `wavefunction::guess::shell_partition` (+ SCF-side initialization) | Implemented | Partition formula is implemented and wired via initial-guess setup. |
| `eeq_guess_qat` | `wavefunction::guess::eeq_guess_atomic_charges` | Implemented | Uses D4 EEQ backend and explicit total-charge conservation correction. |
| `eeq_guess_qsh` | `wavefunction::guess::eeq_guess_shell_charges` + `scf::iterator::InitialGuess::Eeq` | Implemented | EEQ atom charges are partitioned with `shell_partition` and used in EEQ initial-guess Fock build. |
| `shell_partition` | `wavefunction::guess::shell_partition` | Implemented | Uses `qsh = (n0sh/n0at) * qat` per atom/shell. |

## restart.f90

| Fortran routine | Rust implementation | Status | Notes |
| --- | --- | --- | --- |
| `load_wavefunction` | `wavefunction::load_restart_data` + `scf::iterator::initial_guess_restart` + `validate_restart_compatibility` | Implemented (native HDF5 + JSON + NPZ compatibility) | Loads the versioned, shape-validated native HDF5 archive by default; explicit `.json` and upstream-compatible `.npz` remain supported. |
| `save_wavefunction` | `wavefunction::save_wavefunction` | Implemented (native HDF5 + JSON + NPZ compatibility) | Extension-aware: `.h5`/`.hdf5`/`.hdf`, unknown extensions, and extensionless paths write rich native HDF5; `.json` and `.npz` retain their explicit compatibility layouts. |

## spin.f90

| Fortran routine | Rust implementation | Status | Notes |
| --- | --- | --- | --- |
| `magnet_to_updown_1..4` | `wavefunction::spin::magnet_to_updown_1..4` | Implemented | Same algebraic in-place conversion for last axis size 2. |
| `updown_to_magnet_1..4` | `wavefunction::spin::updown_to_magnet_1..4` | Implemented | Same inverse conversion as Fortran routines. |

## mulliken.f90

| Fortran routine | Rust implementation | Status | Notes |
| --- | --- | --- | --- |
| `get_mulliken_shell_charges` | `Wavefunction::compute_charges` (shell branch) | Partial | Computes shell populations and reference-subtracted shell charge; explicit up/down-to-magnet conversion is separate utility. |
| `get_mulliken_atomic_multipoles` | `wavefunction::moment::{compute_dipoles,compute_quadrupoles}` | Partial | Molecule-level moments available; atom-resolved multipole assembly differs from Fortran split. |
| `get_mulliken_shell_multipoles` | `wavefunction::moment::compute_shell_multipoles` | Implemented (diagonal Mulliken partition) | Uses diagonal accumulation of `P*S`, `P*D`, `P*Q` by shell index, matching current Rust charge partitioning style. |
| `get_molecular_dipole_moment` | `wavefunction::moment::get_molecular_dipole_moment` | Implemented | Dedicated routine from site charges + intrinsic site dipoles and Cartesian positions. |
| `get_molecular_quadrupole_moment` | `wavefunction::moment::get_molecular_quadrupole_moment` | Implemented | Dedicated routine from site charges/dipoles/quadrupoles with Cartesian `(xx,xy,xz,yy,yz,zz)` output. |
| `get_mayer_bond_orders` / `_uhf` | `wavefunction::bondorder::{get_mayer_bond_orders,get_mayer_bond_orders_by_spin,get_mayer_bond_orders_uhf}` | Implemented | Includes RHF total-density form and channel-aware API compatible with UHF-style alpha/beta inputs. |

## MAP-9 (electronic gradient/stress plumbing)

| Area | Rust implementation | Status | Notes |
| --- | --- | --- | --- |
| Electronic gradient contribution in single-point path | `xtb::singlepoint::compute_electronic_gradient` | Implemented | Runtime electronic gradient hook is integrated into post-SCF gradient assembly and no longer returns a placeholder zero tensor. |
| Stress tensor plumbing | `xtb::singlepoint::compute_stress` + `SinglepointResult::stress` | Implemented | Stress hook is wired into single-point runtime and propagated through result structs. |

## Added parity tests in this patch

- `wavefunction/tests/mod.rs`
  - `test_sad_guess_atomic_charges_parity`
  - `test_shell_partition_parity`
  - `test_eeq_guess_atomic_charges_conserve_total_charge`
  - `test_spin_updown_magnet_roundtrip_2d`
  - `test_mulliken_atomic_population_sum`
  - `test_compute_shell_multipoles_diagonal_partition`
  - `test_mayer_bond_orders_rhf_matches_spin_channel_form`
  - `test_molecular_moment_helpers`
  - `test_save_wavefunction_json_restart_roundtrip`
  - `test_load_restart_json_npz_compatible_keys`
  - `test_save_wavefunction_npz_json_keyset`

- `scf/iterator.rs` tests
  - `test_eeq_initial_guess_conserves_total_charge`
  - `test_scf_accepts_odd_electron_with_fortran_default_uhf`
  - `test_scf_accepts_uhf_request_with_valid_parity`
  - `test_scf_rejects_invalid_spin_parity_request`

- `integral/overlap.rs` tests
  - `test_transform_h_moment_panics_with_fortran_message`
  - `test_compute_overlap_returns_error_for_h_moment`
