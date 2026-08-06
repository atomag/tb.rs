import assert from "node:assert/strict";
import test from "node:test";

import {
  parseCandidateLog,
  parseTaggedResults,
  relativeL2Error,
} from "./measure_pbc_translation_accuracy.mjs";

test("classifies a roundoff-exact translation run", () => {
  const parsed = parseCandidateLog(`
DBG_GXTB_PBC_TRANSLATION_SUBGROUP_POLICY policy=maximal_roundoff_overlap_subgroup available_two_torsion_order=8 selected_order=4
DBG_GXTB_PBC_TRANSLATION_SUMMARY converged=true selected_translation_order=4 eta_s=1.0e-15 roundoff_gate=1.5e-11 max_eta_f=7.7e-15 constrained_cycles=20 roundoff_exact_spin_solves=20 canonical_validation_cycles=1 solve_calls=20 no_silent_fallback=true
Total Energy: -10.5 Ha
Converged: true
Iterations: 21
`);
  assert.equal(parsed.classification, "roundoff_exact");
  assert.equal(parsed.translationOrder, 4);
  assert.equal(parsed.noSilentFallback, true);
});

test("classifies a Reynolds-projected translation run", () => {
  const parsed = parseCandidateLog(`
DBG_GXTB_PBC_TRANSLATION_SUBGROUP_POLICY policy=minimum_overlap_commutator_approximate_involution available_two_torsion_order=4 selected_mask=2 selected_eta_s=2.5e-5
DBG_GXTB_PBC_TRANSLATION_SUMMARY converged=true selected_translation_order=2 eta_s=2.5e-5 roundoff_gate=1.0e-11 max_eta_f=7.0e-4 constrained_cycles=18 roundoff_exact_spin_solves=0 canonical_validation_cycles=2 solve_calls=18 no_silent_fallback=true
Total Energy: -20.25 Ha
Converged: true
Iterations: 20
`);
  assert.equal(parsed.classification, "reynolds_projected");
  assert.equal(parsed.etaS, 2.5e-5);
  assert.equal(parsed.maxEtaF, 7e-4);
});

test("parses tagged energy, gradient, and virial arrays", () => {
  const parsed = parseTaggedResults(`
energy             :real:0
  -1.2500000000000000E1
gradient           :real:2:2,3
   1.0000000000000000E0
   2.0000000000000000E0
   3.0000000000000000E0
  -1.0000000000000000E0
  -2.0000000000000000E0
  -3.0000000000000000E0
virial             :real:2:3,3
   1.0000000000000000E-1
   0.0000000000000000E0
   0.0000000000000000E0
   0.0000000000000000E0
   2.0000000000000000E-1
   0.0000000000000000E0
   0.0000000000000000E0
   0.0000000000000000E0
   3.0000000000000000E-1
`);
  assert.equal(parsed.energyHartree, -12.5);
  assert.deepEqual(parsed.gradient, [1, 2, 3, -1, -2, -3]);
  assert.deepEqual(parsed.virial, [0.1, 0, 0, 0, 0.2, 0, 0, 0, 0.3]);
});

test("uses the reference Frobenius norm for relative vector error", () => {
  assert.equal(relativeL2Error([2, 4], [1, 2]), 1);
  assert.equal(relativeL2Error([1, 2], [1, 2]), 0);
});
