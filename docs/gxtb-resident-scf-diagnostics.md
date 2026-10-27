# Resident g-xTB convergence diagnostics

Rust callers can request `GxtbCalculation::resident_scf_diagnostics()`.
Atomli Python exposes `calculator.get_gxtb_scf_diagnostics(atoms=None)`.
These accessors never run SCF or materialize dense electronic matrices.
Python returns None before a calculation, for unsupported backends, after
cache invalidation, or when supplied atoms differ from the retained geometry.
Omitting atoms reads the existing cached calculation.

The explicit native query synchronizes 64 bytes of scalar control payload,
plus 48 bytes when a terminal certificate is allocated. This is payload size,
not a wall-time or total-transfer guarantee. Ordinary calculations incur no
new readback. Existing energy/convergence result structures are unchanged.

The versioned Python record has schema gxtb-resident-scf-diagnostics-v1:
- solve_generation and macrocycle identify the retained solve and final macrocycle
- input_fock_rms is historical macrocycle-input RMS(F_input - M_previous),
  divided by the AO matrix element count before taking the square root, in Hartree
- input_fock_rms_limit is the effective method stopping threshold
- input_fock_rms_below_limit compares this latest historical sample with the limit
- historical_fock_passed and historical_energy_passed are independent latched
  flags and may have become true in different earlier macrocycles
- energy_limit_hartree is the effective energy stopping threshold
- terminal is None unless a physical terminal certificate executed this solve

An evaluated terminal record includes corrections, passed, stationarity,
and optional metric, electron_count and canonical_residual checks.
Each check provides value, limit, passed, unit and norm. Stationarity is the
maximum AO-row occupation-block 2-norm of S C H_off, limited to 1.8e-5 Hartree.
It is not full-Fock RMS. Metric and electron-count checks are absent when no
density-changing terminal correction ran. Canonical residual is absent until
successful explicit orbital publication; its limit is 2e-5 Hartree.
Absent checks are None, never fabricated zero-valued passes.

A later successful orbital materialization can enrich canonical metadata
without changing solve_generation. State/Hamiltonian mutation, reset, geometry
replacement (including a rejected attempt), or a failed solve invalidates
the diagnostic view until another completed solve. A budget-exhausted solve
can return diagnostics with converged=False.

Converged denotes method-specific stopping controls and applicable backend
checks, not a physical accuracy guarantee. Explicit tight DIIS settings do not
tighten the separate orbital-certificate threshold. The accessor does not
claim that old mixed Fock generated orbitals changed by terminal corrections.
