# g-xTB Atom-Resolved Initial Magnetic Moments Design

## Goal

Add a normal atom-resolved initial magnetic moment input for g-xTB and pass it
through `ase.rs`, while preserving the released-binary default, GFN2 behavior,
and the rule that only converged electronic states may be reused.

## Evidence boundary

The g-xTB SI defines the shell magnetization
`m_lA = q_lA^alpha - q_lA^beta` in Eq. 119b and its onsite energy and potential
in Eqs. 120 and 124. It does not define an atom-resolved initial-guess input.
The released xTB 6.7.1 CLI and C API expose only global UHF. `.UHFfrag` belongs
to the two-fragment DIPRO workflow and is ignored by normal g-xTB SCF.

The checked-in `ref/tblite/src/tblite/wavefunction/guess.f90` supplies the
atom-to-shell mapping used here. `shell_partition` applies
`q_lA = (n0_lA / n0_A) q_A` to every population channel, including the
magnetization channel. This source-backed mapping avoids an Fe-specific or
d-shell-specific heuristic.

## Input and invariants

- `ase.rs::Atoms::initial_magnetic_moments()` uses the usual signed spin
  population convention, positive for alpha excess.
- `tb.rs` receives an optional atom-length vector through `AccuracySettings`.
- Values must be finite and the vector length must equal the atom count.
- Its sum must equal the requested global `Nalpha - Nbeta` within numerical
  tolerance. Inputs are never silently rescaled or repaired.
- A nonzero local vector requests two spin channels even when its sum and the
  global UHF are zero, supporting collinear antiferromagnetic guesses.
- tblite population variables are partial charges. Consequently the internal
  magnetization charge seed is the negative of the ASE spin population:
  `q_A^mag = -m_A`.
- The shell seed is produced only by the checked-in `shell_partition` rule.

## Runtime data flow

1. `ase.rs` reads initial moments from `Atoms` for each calculation.
2. Nonzero moments enable the unrestricted calculator and are copied into the
   per-run accuracy settings.
3. A compatible converged wavefunction remains the preferred warm start.
4. If a cold guess is required, g-xTB first builds its normal EEQBC charge
   seed, then installs atomic and shell magnetization channels before the first
   Fock build.
5. Initial moments are not constraints. The converged moments are obtained
   from the final Mulliken magnetization channel.
6. Unconverged states are not retained or reused.

Changing the initial moment vector invalidates ASE result and wavefunction
caches. Geometry-only changes may continue to reuse a compatible converged
wavefunction, as already implemented.

## Scope

The new seed is enabled for g-xTB only. GFN2 receives no new seed or automatic
behavior. The no-input g-xTB path retains its binary-faithful zero initial
magnetization.

## Tests

- Unit tests pin length, finite-value, total-spin, and AFM validation.
- A non-vacuous multi-shell test pins sign conversion, atom conservation, and
  exact parity with checked-in tblite `shell_partition`.
- A g-xTB integration test proves the moment seed reaches the first SCF state.
- ASE tests prove automatic forwarding, cache invalidation, AFM unrestricted
  activation, final moment reporting, and converged-only warm starts.
- Default g-xTB released ARM comparisons must remain unchanged.
- Existing GFN2 suites and a focused no-moment regression must pass.
- The 7-atom Fe3O4 cell is run with one thread, UHF 4, and the ferrimagnetic
  seed `[-5, 4.5, 4.5, 0, 0, 0, 0]` at zero electronic temperature. The
  harder 14-atom cell is a separate negative test; convergence alone is not
  accepted if its final Fe moments lose the ferrimagnetic sign pattern.
