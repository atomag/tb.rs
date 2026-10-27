# g-xTB GPU cutoff and physical Ewald follow-up

Status at 2026-10-02 21:53 UTC: GPU cutoff/AES numerical checks and all other maintained tests pass. The complete gate is explicitly FAILED only by cold SCF nonconvergence in the neutral, 26-atom doubled LiC12 fixture on both CPU and GPU. No exception or relaxed criterion was added for that case.

## Contract

The historical default revD4 radii (CN 30, pair 50, ATM 25 Bohr) and zero switch widths remain unchanged. The new explicit numerical cutoff policy is opt-in and changes the evaluated energy. Its scientific radius/width convergence is a separate CPU acceptance exercise.

The physical periodic AES convention now follows the full positive/negative reciprocal-vector representation of its scalar Green function: SD = -gradient(B), DD = -Hessian(B), SQ = Hessian(B)/3. Accordingly the nonzero-G coefficients are G sin, GG cos, and -GG cos/3. The independent review visually checked arXiv:1805.10363 Eq. 6/7 and verified the signs against native direct-space derivatives. Existing constants, self terms, and the explicitly historical mode 2 are preserved.

## Repairs

- Molecular resident ATM energy now receives the effective numerical cutoff width and multiplies all three edge switches. Previously that GPU forward path omitted the width even though the corresponding response path differentiated the switched energy.
- Direct pair and ATM response evaluates the existing quintic in distance from the outer boundary: y=(cutoff-r)/width, S=y^3(10-15y+6y^2), S'=-30y^2(1-y)^2/width. This is algebraically identical to the CPU smooth_cutoff and avoids f32 cancellation close to the cutoff.
- Pair energy, charge/CN response, radial gradient, and virial all use the same switched scalar. ATM uses the product of three switches and its full product derivative, with no division by a vanishing switch.
- CPU export normalizes widths larger than the radius to the effective radius before sending direct_cutoffs to the GPU.
- Physical static AES and direct response modes 0/1 now use the corrected Fourier coefficients consistently in energy, potential, force, reciprocal-projection strain, and dipole scale/CN response. Mode 0 retains full affine strain; mode 1 retains symmetric strain.
- Physical direct/reciprocal image support now follows the CPU's independently converged 1e-12 policy. The physical and historical GPU parity fixtures construct their respective image domains separately.
- The coordinate-owner audit reuses identical displaced geometry preparations across its fixed-moment and fixed-density contractions. Every target, step, field endpoint, and assertion is preserved. Strained public fixtures reconstruct Lattice objects to keep cached volume/reciprocal data consistent.
- Shared singlepoint preparation now reconstructs the selected calculation dispersion into the SCF runtime through rebuilt_for_geometry. Previously the prepared SCF object retained default cutoff settings, producing a confirmed resident GPU policy mismatch. The CPU path already honored the selected policy through its shared cache: all seven pinned before/after CPU cutoff energies are bit-identical, including a nonzero pair-only switch effect. The outer runtime remains the sole geometry-cache owner; stale resident factors are invalidated.

The CPU cutoff builder, scalar factorization, rebuild persistence, and physical AES implementation are documented by their respective CPU tests. No installed extension was replaced.

## Nonvacuous regression evidence

Red GPU executable SHA256 f8d974bc1d31d77f07834d25d97af6ca2111b2e3587cac5bb9847557bab3cd11, task task_f317456f369609c8:

- Three ATM edge switches of 1/2 should multiply the scalar by 1/8. The old GPU returned 0.017361997 Ha instead of 0.002170249607 Ha.
- A direct pair 0.002 Bohr inside the outer boundary returned -2.8143576e-11 Ha instead of -1.798683339e-11 Ha.

Combined numerical run task_3bab2fa534832e76:

- Direct pair/ATM boundary tests pass. The preceding pair error becomes 2.62e-18 Ha; all 32 response components are checked against an independent f64 scalar and finite differences.
- Real molecular revD4 CPU/GPU ATM scalar checks pass for hard, finite-width, and width-larger-than-radius policies, including radius crossings and nonfinite/negative input rejection.
- All physical AES rank energy/Cartesian/CN/nine-strain FD checks pass; maximum component error 6.12e-10.
- Fixed oversized reciprocal/direct domains with alpha 0.22, 0.31, and 0.43 give physical response spans at most 9.32e-10 across SD/DD/SQ, including self terms.
- Static periodic AES CPU/GPU operator parity is within 2.24e-8.
- Historical mode 2 parity remains green.

After the shared policy handoff, task_c7ad67a0ca8b4177:

- Public periodic Li with explicit pair/ATM radius 8 Bohr and widths 3 Bohr passes CPU/GPU energy, gradient, virial, strain FD, and retained geometry-replacement checks.
- The selected policy changes scalar energy by 4.28e-4 Ha, proving activation.
- Maximum CPU/GPU virial component error is 2.14e-6 Ha; strain FD error is 5.60e-6 Ha.
- Complete physical response wiring passes with nonzero moments, maximum error 1.93e-6.
- Runtime preparation check passes.

## Exact artifact and limits

Final isolated executable (Apple M4 Max):

target/gxtb-cutoff-aes-20261002/1e232760e27b5ed0/tb-tests

SHA256: 1e232760e27b5ed0533c3d6a1aa73eb6d3185f1f339ebb4126781ae78b42f1ee

The adjacent provenance.json records 22 exact source/configuration hashes, hardware, binary identity, build/gate task IDs, and the failed test. Manifest SHA256: af1e53c67f6d63956b7d0ef47afb1714964b6519482f4c88c37b68baadb17290. All recorded sources predate the final build start; git diff --check passed.

Evidence:
- target/gxtb-cutoff-gpu-red-tests.json
- target/gxtb-cutoff-aes-gpu-focused.json
- target/gxtb-cutoff-handoff-public.json
- target/gxtb-physical-support-gpu-focused.json
- target/gxtb-cutoff-aes-final-regression.json (SHA256 9bf9c14aaea928fc9d122fa39e09edb4ca68b07b8ea6973942367dd39150bc85)

The final two-job build took 25.43 seconds, within the maintained 30-second cap. Earlier single-job timeouts remain recorded as failed attempts. No numerical tolerances, iteration caps, or per-test limits were loosened.

Final complete gate: 1,393 listed; resource-sensitive 233 passed, 1 failed, 13 ignored in 16.22 seconds; complementary CPU 1,145 passed, 0 failed, 1 ignored in 0.333 seconds. The coordinate audit passes at 7.404 seconds under the unchanged 8-second limit. Total run 17.52 seconds. Build task task_f5005a6fd4f0d5a8; gate task task_89080d82a4e6235f.

This staged test executable is separate from the installed Python module; no extension was installed or replaced. The sole remaining gate failure is doubled LiC12 SCF: CPU reaches 250 cycles without convergence, and GPU correctly rejects response admission with converged=0, scf=6, exchange=0, sources=0, physical=0. Solver robustness remains under separate diagnosis. The full gate must be rerun after any solver repair before declaring whole-suite acceptance.
