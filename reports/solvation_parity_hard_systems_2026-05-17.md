# GFN2 Solvation Hard-System Parity Sweep

Date: 2026-05-17

Scope: additional checked-in GFN2 solvation fixtures generated from the local
Fortran `ref/tblite/build/app/tblite` reference and replayed by the Rust
`crates/tblite/tests/solvation_parity.rs` harness.

Parity gate:

- energy: `2e-8 Ha`
- per-atom energy: `2e-8 Ha`
- gradient: `1e-6 Ha/Bohr`
- virial/stress: `1e-6`

Added amplifier fixtures:

| Fixture | Stress target | Solvation path |
| --- | --- | --- |
| `h4_square_gfn2_alpb_water_reference` | near-degenerate compact H4 geometry | ALPB + CDS + shift + CM5 |
| `i2_gfn2_gbsa_water_reference` | heavy halogen radii and CDS surface response | GBSA + CDS + shift + CM5 |
| `kmno4_gfn2_gbsa_water_reference` | transition-metal oxo surface and CM5/CDS coupling | GBSA + CDS + shift + CM5 |
| `lacl3_gfn2_cpcm_water` | f-block/high-Z C-PCM cavity and ddCOSMO solve | C-PCM |
| `luf3_gfn2_cpcm_water` | f-block/high-Z C-PCM cavity and ddCOSMO solve | C-PCM |
| `xef2_gfn2_cpcm_water` | noble-gas/heavy-atom linear cavity | C-PCM |

Rejected candidate:

- `I9_minus.xyz` with GFN2 GBSA or C-PCM water was attempted as a strong
  charged heavy-halogen amplifier. The Fortran reference itself failed to
  converge within 250 SCF cycles and stopped with floating-point exceptions, so
  it is not suitable as a checked-in parity fixture.

Fresh verification:

- `cargo test -p tblite --test solvation_parity -- --nocapture`: 6 passed, 0
  failed, 0 ignored.

Result: the expanded hard-system fixture matrix passes the current Rust-vs-
Fortran numerical parity gate for energy, per-atom energy, gradient, and virial.
