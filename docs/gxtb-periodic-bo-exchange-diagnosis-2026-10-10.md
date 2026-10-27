# Periodic g-xTB BO exchange: isolated finite-size failure

Date: 2026-10-10 (Asia/Tokyo). Repository: `ctb.rs`, atomli g-xTB CPU-f64, real Gamma electronic supercells.
Status: investigation only; all production periodic exchange coefficients remain unchanged. The new injection method exists only under `gxtb-audit`.

## Decision

The remaining 33.588795 eV/C6 drift in graphite combined KFOCK between original-cell 2x2x1 and 2x2x2 electronic supercells is almost entirely attributable to the image-summed *bond-order (BO) correction*, independent of the already repaired Wigner-Seitz Mulliken gamma coefficients.

A fixed-density production KFOCK ablation isolates +33.644180 eV/C6 of mesh drift in BO, -0.055180 eV/C6 in WS gamma, and -0.000205 eV/C6 in the remaining KFOCK terms. The BO excess comprises +16.747376 eV/C6 from same-atom periodic image coefficients and +16.896804 eV/C6 from the remaining offsite BO coefficients. **Removing same-atom images alone would leave approximately half the observed problem.**

An opt-in, independent nearest-image BO *candidate*, using the original finite radial formula and setting BO(A,A)=0, reduces the fixed-density BO mesh drift to -0.000476 eV/C6; its complete fixed-density KFOCK drift becomes -0.055861 eV/C6. This strongly supports a restricted interaction-domain repair. The candidate has neither a self-consistent voltage acceptance nor a geometry-response acceptance, and no production switch was installed.

## Source localization

- `crates/tb/src/xtb/gxtb/exchange/periodic.rs::bocorr` forms the BO atom-pair scale from an image sum of the finite `erfc` correction. Central same-atom self is excluded; all nonzero same-atom lattice translations are admitted within its geometric cutoff. All offsite images are summed into one atom-pair scalar before the combined KFOCK density contraction.
- `crates/tb/src/xtb/gxtb/exchange/kernel/hadamard.rs::GxtbKfockLocalCorrectionScales::from_gxtb_tables` installs that periodic BO matrix in production.
- `crates/tb/src/xtb/gxtb/exchange/kernel/dense_fock.rs` combines `parameter_table.density` with `base_sp = base - 4.0 * BO[atom_i,atom_j]` and the separate onsite live fields.
- `crates/tb/src/xtb/gxtb/exchange/wigner_seitz.rs` remains the validated WS source of MFX gamma and is unchanged by this investigation.
- The static released x64 `get_gbocorr_3d_` branch recovered in `exchange/mulliken.rs::gxtb_bocorr_periodic_kmatrix` zeroes its BO result. This is a released-code boundary observation with an unqualified top-level periodic behavior; zero BO is **not** accepted as a physical replacement on that basis.

The periodized BO coefficient is a separate image-folding problem from WS gamma. A short-ranged finite radial function by itself does not certify correct coupling to the translationally coherent electronic-supercell density.

## Frozen-density evidence

Each phase was first solved to its existing strict CPU root certificate. The audit then held the actual accepted density matrices, overlap, shell charges, geometry, spin and reference tables fixed. KFOCK was replayed with gamma scales 0/0.5/1 and independently zeroed BO, onsite-FX and onsite-RI scale slots. Gamma-scale linearity, additivity of the three local-scale slots, and BO diagonal/offsite additivity were asserted. The replay of full KFOCK agreed with production.

The table gives extensive energies, followed by changes per C6. The 2x2x1 / 2x2x2 cases contain 16 / 32 carbon atoms, respectively.

| KFOCK sector | 2x2x1, Ha/supercell | 2x2x2, Ha/supercell | Delta eV/C6 |
|---|---:|---:|---:|
| WS gamma-dependent | -6.053766157608102 | -12.118347453077580 | -0.055180293 |
| Image-summed BO | -9.559654624780444 | -12.525171589643906 | +33.644180029 |
| Other KFOCK at gamma=BO=0 | -0.367358251259261 | -0.734756639373490 | -0.000204784 |
| Full production KFOCK | -15.980779033647808 | -25.378275682094976 | +33.588794953 |
| BO same-atom image coefficients | -4.482658817494449 | -5.682892449270441 | +16.747376166 |
| BO offsite coefficients | -5.076995807286066 | -6.842279140373595 | +16.896803863 |

Additional controls: maximum full-replay versus production error 3.55e-15 Ha; maximum gamma linearity error 3.45e-13 Ha; maximum BO diagonal/offsite partition error 1.31e-13 Ha; three-scale additivity error 0 Ha. Ablating the separate onsite-FX and onsite-RI *scale tensors* had no effect in these two replay paths; the remaining -0.023 Ha/C onsite/live contribution was retained. These zero-difference tensor ablations do not independently eliminate every onsite term.

The mean graphite C s/p populations were 1.0255416 / 2.9744584 and 1.0254779 / 2.9745221 electrons, respectively. Mean shell filling changes are tiny relative to the BO energy drift. Accepted densities may still differ in offsite coherence and orbital-resolved populations, and the ablation alone does not isolate those effects.

## Experimental finite-pair WS BO control

Using the unchanged finite-system BO pair strength `c_AB`, radius `r_AB^BO`, damping width `R_AB^0` and recovered `k_BO = 1.8897261246204404`, the diagnostic replaces the BO scale by

```text
B_WS(A,A) = 0
B_WS(A,B) = (c_AB / 2) * erfc[(k_BO / R0_AB) *
                                    (d_WS(A,B) - r_BO_AB)]   for A != B
d_WS(A,B) = min_L |R_A - R_B + L|
```

The test computes closest images independently by bounded exhaustive enumeration centered on wrapped fractional coordinates; that bound is specific to these graphite fixtures. A production implementation must use the existing complete skew-cell nearest-image metric algorithm.

| Candidate sector | 2x2x1, Ha/supercell | 2x2x2, Ha/supercell | Delta eV/C6 |
|---|---:|---:|---:|
| Nearest-pair WS BO | -0.404394305737511 | -0.808881810129661 | -0.000475512 |
| WS BO with unchanged WS-gamma and remaining KFOCK | -6.825518714604874 | -13.661985902580733 | -0.055860588 |

This is a *fixed-state diagnostic* evaluated on densities that were optimized with production BO. It cannot establish the new SCF ground states, reoptimized phase energies, credible Li insertion voltages, or complete physical correctness of BO. Graphite small cells may represent multiple distinct nearest neighbor bonds by translations of the same atom index. Their multiplicity requires explicit acceptance before using a one-image kernel in production.

## Required physical implementation repair

1. Specify a finite-size BO exchange energy functional at the actual electronic-supercell level. A shortest-image pair kernel with zero same-site BO is the leading inexpensive candidate. The alternate reference is an image-resolved pair/density contraction, including explicit density-translation labels. Determine bond multiplicities in primitive graphite and skew cells to choose the correct contract.
2. Implement its energy and Fock response with one common symmetric coefficient entering all corresponding contractions. Keep the existing finite/nonperiodic `get_gbocorr_0d` contract unchanged. Maintain the onsite shell-charge response, spin normalization and remaining combined KFOCK terms.
3. Derive coordinate and affine-strain derivatives of the BO coefficient from the same metric and branch convention as the scalar preparation. Reuse `exchange/wigner_seitz.rs` nearest-vector geometry rather than separately approximating skew cells. Treat WS-face ties explicitly.
4. Add isolated occupied-band limits for BO under `S=I`; four-index nonorthogonal density/Fock checks; skew-lattice translations and unimodular relabeling; offsite bond multiplicity; isolated Li2/LiH/methane finite limits; graphite and LiC mixed-spin density/response checks; and complete fixed-P/metric-transport finite differences.
5. After physical gates, rerun qualified Li metal / graphite / LiC6 / LiC12 phases on *matched physical cells*, successively refine electron sampling, and relax each phase. Reject failed roots. Require 10-20 meV per inserted Li voltage convergence and phase-identity retention.
6. Preserve the cheap prepared Fock path. Time BO coefficient preparation separately, confirm no new AO matrix operations per SCF cycle, and measure whole-SCF convergence and RSS independently.

The released-kernel screening sign/asymptote remains a separate unresolved contract in `mulliken.rs::mfx_screened_gamma_from_effective_hardness`. It was preserved. The proof of WS truncation for full exact Coulomb exchange in Sundararaman and Arias, *Phys. Rev. B* 87, 165122 (2013), DOI:10.1103/PhysRevB.87.165122, must not be transferred automatically to this empirical atom-pair BO correction.

## Execution, provenance and scope

New opt-in diagnostic:
`crates/tb/tests/gxtb_voltage_diagnostic.rs`, guarded by `GXTB_VOLT_EXCHANGE_ABLATE=1`. Audit-only coefficient injection:
`crates/tb/src/xtb/gxtb/exchange/kernel/dense_fock.rs::with_local_correction_scales_for_audit`, `cfg(feature = "gxtb-audit")`.

The final source hashes are:
- diagnostic test: `d6ab321bf04b6742e6fa1b5ec4576c7497860709245d525187fc785f02bab85e`
- audit injection owner: `028cb585edb4fac62e54cc44618b63494fbfea4caa091884dd60fcc0a2765b73`
- compiled final test executable: SHA256 `9dccbaa2aea8dc40aec3a4b826e98917529e33ec3f2bf5959f1b88a55d22ce2c` (`target/debug/build/tb/c35d46d58e1ba4e4/out/gxtb_voltage_diagnostic-c35d46d58e1ba4e4`).

Commands were run through the osku sandboxed Python process runner. Test entry point:
`cargo test --locked --offline -p tb --features gxtb-audit --test gxtb_voltage_diagnostic phase_energy_components_diagnostic -- --ignored --exact --nocapture`
with `GXTB_VOLT_PHASE=graphite`, `GXTB_VOLT_MESH=2,2,1` or `2,2,2`, and `GXTB_VOLT_EXCHANGE_ABLATE=1`. The existing `.cargo/config.toml` vendored source was missing four locked crates (`fixedbitset`, `foldhash`, `hashbrown`, `petgraph`). An ephemeral vendor overlay copied only their already-cached sources with content checksums and used a CLI `--config source.vendored-sources.directory=...` override; no repository dependency configuration changed.

Final candidate audit processes: `task_e48516b0179dcc8f` (16 carbons, exit 0) and `task_7efee49cbbe0637d` (32 carbons, exit 0). Prior production gamma/BO split runs: `task_d23f29531a338c76`, `task_11a5444f5a84b13e`, `task_8d647b357015e662`, and `task_d0cdb308415fdd12`, all exit 0. SCF qualification and phase identities were inherited from the existing accepted graphite diagnostic; this investigation changed no accepted production electronic result or public atomli interface.

Post-audit control: the ordinary population-reporting regression passes 1/1 (task `task_7412a2db01abf84d`), and the isolated WS exchange controls pass 3/3 (task `task_010853b23fceea1e`). Full-workspace, GPU, and total voltage convergence remain independent unexecuted gates.

**Scientific admission**: localized WS MFX is accepted for its tested limit. Production BO is diagnosed as the dominant finite-size artifact. The BO WS candidate is a promising, unaccepted physical implementation proposal. No battery voltage is admitted.

