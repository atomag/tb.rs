# Native HDF5 Wavefunction Design

## Goal

Make HDF5 the native ctb.rs wavefunction archive while preserving explicit NPZ and JSON compatibility. A bare `--wfn` or `--restart` uses `tblite-restart.h5`, and `.h5`, `.hdf5`, or `.hdf` files can be written and loaded without a C HDF5 library.

## Format selection

`RestartFormat` gains an `Hdf5` variant. `.npz` selects the upstream-compatible tblite NPZ layout, `.json` selects the optional JSON layout, and every other extension or extensionless path selects native HDF5. Existing explicit legacy paths therefore keep their behavior while HDF5 becomes the default.

## Native archive schema

The writer follows the proven pure-Rust construction used by `../qc.rs/src/tools/chkfile.rs`, but records ctb.rs state rather than pretending it is a qc.rs/PySCF calculation.

- `scf/mo_energy`, `scf/mo_occ`, and `scf/mo_coeff` provide conventional, easy-to-consume orbital datasets. Restricted tensors omit the spin axis; unrestricted tensors retain it.
- `tb/schema_version` and `tb/format` identify the native schema.
- `tb/wavefunction/*` stores all restart-bearing ctb.rs fields: temperature and electron counts, density, coefficients, orbital energies and occupations, atomic and shell charges, atomic dipoles, and atomic quadrupoles.
- `tb/structure/*` stores atomic numbers, Cartesian coordinates in Bohr, charge, unpaired-electron count, periodicity, and lattice vectors when present.
- `tb/basis/*` stores AO/shell/atom mappings and flattened primitive Gaussian metadata so downstream tools can interpret the orbitals without reconstructing the calculator.

All numeric arrays have explicit HDF5 shapes. Channel matrices use logical Rust order `(spin, row, column)` when more than one channel exists and omit the leading spin axis for restricted data, matching qc.rs's public SCF convention. Exact restart datasets retain a spin axis even for restricted calculations so loading is unambiguous.

## API and data flow

`save_wavefunction` accepts the `BasisSet` alongside the existing wavefunction and structure. The artifact pipeline already owns all three, so it supplies the basis directly. `load_wavefunction` continues to receive the active basis and structure, reads the exact `tb/wavefunction/*` datasets, validates schema and tensor shapes, and rebuilds runtime-only workspaces through the existing `Wavefunction::new` path.

The localized `hdf5-lite` implementation from qc.rs is imported as a workspace crate with its writer and reader features. It is a native Rust implementation and keeps ctb.rs standalone; ctb.rs will not depend on the sibling `../qc.rs` checkout or a system HDF5 installation.

## Errors and compatibility

The HDF5 reader rejects an unsupported schema version, missing required datasets, rank/shape mismatches, inconsistent spin-channel counts, and values that cannot be represented as ctb.rs dimensions. Errors include the archive path and dataset name. NPZ and JSON paths keep their existing encoding and decoding behavior.

## Tests

Tests are added before production wiring and must demonstrate the following behavior:

1. format selection makes HDF5 native while retaining explicit NPZ and JSON;
2. a restricted archive contains the HDF5 signature, conventional `scf/*` datasets, exact restart data, structure metadata, and basis metadata with the expected shapes and values;
3. unrestricted spin axes and occupation semantics are preserved;
4. HDF5 save/load round-trips the restart-bearing wavefunction state;
5. malformed or incompatible native archives fail explicitly;
6. the CLI defaults for bare `--wfn` and `--restart` are `tblite-restart.h5`;
7. existing NPZ/JSON tests continue to pass.

