# Periodic resident nuclear response

Starting HEAD: adcd6533721863d6c772c82130aec30ed1b56e54, with pre-existing uncommitted changes preserved.
Hardware: Apple M4 Max, 16 logical CPUs, 128 GiB unified memory.

## Contract

Restricted bulk Gamma-point g-xTB response must retain accepted density, energy-weighted density, exchange handoffs and response contractions on the calculation-owned GPU. Host preparation may supply geometry-only constants, as in the existing periodic resident energy contract; it must not consume a live electronic state. No silent CPU response fallback. Cartesian gradients are Hartree/Bohr; the public stress is the maintained unnormalized 3x3 deformation response, not pressure.

## Missing owners identified

- Model and singlepoint preparation reject periodic nuclear response.
- The existing public gradient method materializes pending resident state.
- The resident terminal path downloads weighted density and exchange source for the CPU derivative writer.
- The CPU ladder owns classical/ATM, TB/AES, D4 pair, exchange overlap handoff, charge-dependent repulsion, dual-basis H0/Pulay, q-vSZP/EEQBC and CN chains, and periodic post-H0 anisotropy.
- Released periodic exchange assigns sigma from the first three Cartesian-gradient rows. Preserve and test this explicit existing convention; do not mistake it for an energy-derived pressure tensor.

## Provenance and gates

Reuse maintained source-backed owners in xtb/h0/derivatives.rs, xtb/singlepoint/final_derivatives.rs, xtb/gxtb/charge, multipole/electrostatics.rs, exchange/dense_fock.rs, repulsion and disp/d4. No fitted numerical correction.

1. Pin distorted TiO2 CPU-versus-resident force/stress acceptance before integration.
2. Implement geometry-static preparation and device-only electronic response contractions.
3. Preserve same-generation exchange/Pulay ownership and deferred public state.
4. Test nonfinite rejection, reset, restart, geometry/lattice replacement and explicit state materialization.
5. Run affected bounded regression and doctests, then serialized reversed CPU/GPU measurements with source/binary/input hashes. Include geometry preparation, cold/warm costs, peak process RSS and device allocation telemetry separately.

Status: investigation and initial failing acceptance test; implementation and performance gates not yet passed.
