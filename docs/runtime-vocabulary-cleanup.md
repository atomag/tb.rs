# Runtime vocabulary cleanup

Date: 2026-09-23

## Scope and result

Renamed **259 identifier names** at **2,331 code occurrences** across **90 source files** (80 Rust and 10 WGSL files). The count includes consumers in audit code and tests. Three source assets/modules were renamed. Guard and report files are counted separately.

The cleanup covers dense exchange, onsite caches, source matrices, derivatives, SCF state, repulsion choices, multipole/dispersion derivative conventions, ordered integral evaluation, WebGPU dispatch, and sTDA exchange. Runtime names describe implemented behavior and data. Scientific references and captured-binary provenance remain in documentation and audit-only code.

## Changes by responsibility

### Exchange selection and runtime state

`PaperMfxOfx` and `ReleasedKfock` became `SeparateMfxOfx` and `CombinedMfxOfx`. The weight and energy field `recovered_kfock_hadamard` became `combined_exchange`; `with_recovered_kfock_runtime` became `with_kfock_runtime`. Default selection APIs now use `production_defaults` and `production_fock_defaults`. The numerical formulations remain distinct and retain their exclusive ownership rule.

`GxtbKfockDenseReplayForDensity`, the recovered source-stage type, derivative split types, convergence latch, and next-Fock cache now describe density evaluation, source staging, derivative components, convergence, and cache reuse. The application audit probe now calls `kfock_runtime_status()` and prints its typed status under the existing output field key.

### Onsite tensors and cache contents

`GxtbGetGonsReleasedCacheFields` became `GxtbOnsiteExchangeCache`. The production `exchange/get_gons.rs` module is now `exchange/onsite_cache.rs`; the separate binary-audit `get_gons` module remains at its original path. Offset-derived fields now identify `charge_scaled_lambda`, `lambda_charge_derivative`, `rotational_same_shell_scale`, and `rotational_same_shell_charge_derivative`. Their original offsets are documented as provenance.

### Mathematical operations and intermediate matrices

Equation-number types and methods now identify Fock components, energy components, coordinate/overlap/kernel derivatives, dual-density charge windows, and tensor construction. Numbered cluster stages now distinguish overlap-density, sandwiched-density, and density terms. Line-number accumulators now identify left-overlap and two-sided-overlap products; scatter helpers identify diagonal scatter operations. These distinctions preserve the separate source matrices and evaluation order.

### Other model and numerical conventions

`DecompiledLinear` and `Eq53Quadratic` became `Linear` and `Quadratic`. `ReleasedBinary` became `UnscaledFirstDipoleNoTrace`; `ReleasedDftd4Source` became `UnitCartesianWeight`. `Binary3dStubZero` became `ZeroPeriodicContribution`. These names retain the actual numerical choices, including zero-contribution behavior.

Integral, diatomic-transform, and bond-order routines formerly named after a release now use `gxtb_ordered` names. The ordering distinction remains explicit. `PaperScreenedCoulombCache` and `PaperExchangeTda*` became `ScreenedCoulombCache` and `ExchangeTda*`. H0 anisotropy helpers and WebGPU selectors also use behavior-based names.

### Shader entry points and files

- `crates/tb/src/xtb/gxtb/exchange/get_gons.rs` → `crates/tb/src/xtb/gxtb/exchange/onsite_cache.rs`
- `crates/tb/shaders/native_f32/wgsl/gxtb_h1_binary_field_main.wgsl` → `crates/tb/shaders/native_f32/wgsl/gxtb_h1_anisotropy_field_main.wgsl`
- `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_cluster1_main.wgsl` → `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_overlap_density_main.wgsl`

The shader transform helper `build_released_gxtb_transform` is now `build_gxtb_ordered_transform`. Shader function names, registry entries, include paths, and host selectors were updated together.

### Audit boundary and compatibility

Five address-only multipole metadata items are now compiled only under `test` or `gxtb-audit`:

- `GXTB_ADD_VMP_TO_H1_CALL_DIPOLE`
- `GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE`
- `GxtbAddVmpToH1Rank`
- `GxtbAddVmpToH1CallSite`
- `gxtb_add_vmp_to_h1_recovered_rank_call_sites`

Audit transcripts, archived fixture keys, binary symbols, scientific equation references, and genuinely diagnostic replay names remain intact where they represent evidence. The serialization review found no implicitly renamed serde field keys. Live component labels changed to `combined_exchange` or `combined exchange`; corresponding runtime assertions were updated. Archived O8 fixture labels retain their original values.

The renamed Rust APIs are source-level changes. Runtime compatibility aliases for the retired names were not added. Existing workspace changes, manifests, dependency versions, numerical coefficients, spin handling, source layouts, and arithmetic order were preserved.

## Verification

The expected migration token streams matched the final sources after accounting for the explicit audit-reporting adapter, formatting/import order, and audit gates. All **48,462 numeric literals** matched the original source snapshots.

| Validation | Result |
|---|---|
| Runtime components (exchange, repulsion, SCF energy, H0, multipoles, dispersion) | 186 passed, 0 failed, 1 ignored |
| sTDA library | 82 passed, 0 failed, 2 ignored |
| Exchange ownership/shell-charge integration | 2 passed, 0 failed, 0 ignored |
| WGSL registry, entry-point and f32 validation | 1 passed, 0 failed, 0 ignored |
| Architecture-audit and vocabulary guard | 8 passed, 0 failed, 0 ignored |
| Exchange recovery/gradient/component/ownership integration targets | All four compiled with their required features |
| Migrated Rust files and guard | Focused rustfmt check passed |
| Active vocabulary | 33852 identifiers checked across three Rust expansions and 93 WGSL sources; zero matches |

**Broad-build limitation:** the all-test compile still encounters the existing `crates/tb/tests/gxtb_public_api.rs:219` call to `.is_none()` on a `Result`. That file was unchanged by this cleanup. This report does not claim a passing full workspace test suite. The application recovery probe was updated at its API call site; its optional recovery-tools binary was not separately compiled in this verification set.

Logs and the detailed migration audit are retained under `var/runtime-name-cleanup/`. No commit was created.

## Regression guard

The architecture auditor accepts `--check-runtime-vocabulary` for compiler-expanded Rust and canonical WGSL inputs. It checks identifiers and shader asset stems, rejects empty inputs, and leaves comments and literals available for provenance. The driver covers normal CPU, WebGPU, and sTDA configurations and all canonical WGSL sources:

```text
python3 scripts/check_runtime_vocabulary.py
```

The driver requires the workspace nightly compiler and invokes Cargo with the existing lockfile. It runs from the parent directory so the check can use the locked registry dependencies when the optional local vendor tree is incomplete. It adds no new dependency and is available for CI integration; CI wiring was outside this change.

Guard files: `scripts/check_runtime_vocabulary.py`, `tools/architecture-audit/src/runtime_vocabulary.rs`, and the CLI integration in `tools/architecture-audit/src/main.rs`.

## Complete identifier map

| Previous identifier | Replacement |
|---|---|
| `Binary3dStubZero` | `ZeroPeriodicContribution` |
| `DecompiledLinear` | `Linear` |
| `Eq53Quadratic` | `Quadratic` |
| `GXTB_H0_BINARY_ANISOTROPY_CUTOFF` | `GXTB_H0_ANISOTROPY_CUTOFF` |
| `GXTB_H0_BINARY_ANISOTROPY_STEEPNESS` | `GXTB_H0_ANISOTROPY_STEEPNESS` |
| `GXTB_KFOCK_HADAMARD_GATE` | `GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT` |
| `GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR` | `GXTB_KFOCK_DIAGONAL_SCATTER_PREFACTOR` |
| `GXTB_MFX_EQ153_DENSE_ASSEMBLY_TERM_MAPPINGS` | `GXTB_MFX_TERM_REFERENCES` |
| `GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE` | `GXTB_REPULSION_LINEAR_QUADRATIC_SCALE` |
| `GxtbGetGonsCompletedSourceFields` | `GxtbOnsiteExchangeNormalizedFields` |
| `GxtbGetGonsReleasedCacheFields` | `GxtbOnsiteExchangeCache` |
| `GxtbGetGonsSourceProducts` | `GxtbOnsiteExchangeSourceProducts` |
| `GxtbKfockCluster1ScaleFields` | `GxtbKfockLocalCorrectionScales` |
| `GxtbKfockCompactGradientReplay` | `GxtbKfockGradientIntermediates` |
| `GxtbKfockDenseReplayForDensity` | `GxtbKfockDensityEvaluation` |
| `GxtbKfockDsymmDgemmSourceFields` | `GxtbKfockOverlapTransform` |
| `GxtbKfockEq153Eq159SourceProducerSourceFamily` | `GxtbKfockDensityProducts` |
| `GxtbKfockGeneralSourceProducerShellPairCoefficients` | `GxtbKfockShellPairCoefficients` |
| `GxtbKfockGeneralSourceProducerSourceFamily` | `GxtbKfockProductSources` |
| `GxtbKfockHadamardCallsiteSourceMatrices` | `GxtbKfockHadamardSources` |
| `GxtbKfockHadamardClusterLiteralPrefactorSet` | `GxtbKfockTermPrefactors` |
| `GxtbKfockHadamardLiteralPrefactors` | `GxtbKfockHadamardPrefactors` |
| `GxtbKfockOnsiteRiBoReplaySources` | `GxtbKfockLocalCorrectionSources` |
| `GxtbKfockPostCluster3AoCacheMutation` | `GxtbKfockCacheAssembly` |
| `GxtbKfockPostCluster3LateScaleVectors` | `GxtbKfockCacheScaleVectors` |
| `GxtbKfockRecoveredSourceStage` | `GxtbKfockSourceStage` |
| `GxtbKfockShellCallsiteSourceArg5Matrices` | `GxtbKfockSourceMatrices` |
| `GxtbMfxEq153DenseAssembly` | `GxtbMfxFockComponents` |
| `GxtbMfxEq153DenseAssemblyTermMapping` | `GxtbMfxTermReference` |
| `GxtbMfxEq153FockCoordinateDerivative` | `GxtbMfxFockCoordinateDerivative` |
| `GxtbMfxEq153FockGammaDerivative` | `GxtbMfxFockGammaDerivative` |
| `GxtbMfxEq153FockOverlapDerivative` | `GxtbMfxFockOverlapDerivative` |
| `GxtbOfxEq155ChargeScaledLambdaFields` | `GxtbOnsiteExchangeColumnFields` |
| `GxtbOfxEq155EnergyAssembly` | `GxtbOfxEnergyComponents` |
| `GxtbOfxEq155Eq159TermMapping` | `GxtbOfxTermReference` |
| `GxtbOfxEq155GetGonsOnecenterTensorDerivative` | `GxtbOnsiteExchangeSourceTensorDerivative` |
| `GxtbOfxEq155GetGonsOnecenterTensors` | `GxtbOnsiteExchangeSourceTensors` |
| `GxtbOfxEq156DualDensityChargeSourceWindow` | `GxtbOfxDualDensityChargeWindow` |
| `GxtbOfxEq156DualDensityChargeSourceWindowOverlapDerivative` | `GxtbOfxDualDensityChargeWindowOverlapDerivative` |
| `GxtbOfxEq159FockAssembly` | `GxtbOfxFockComponents` |
| `GxtbPeriodicDerivativeReplayInput` | `GxtbPeriodicDerivativeInput` |
| `GxtbReleasedConvergenceLatch` | `GxtbConvergenceLatch` |
| `GxtbReleasedExchangeFixedDensityResponse` | `GxtbExchangeFixedDensityResponse` |
| `GxtbReleasedExchangeRuntimeDerivative` | `GxtbExchangeRuntimeDerivative` |
| `GxtbReleasedExternalGeneration` | `GxtbExchangeGenerationResult` |
| `GxtbReleasedKfockDerivativeSplit` | `GxtbKfockDerivativeComponents` |
| `GxtbReleasedKfockRuntimeDerivative` | `GxtbKfockRuntimeDerivative` |
| `GxtbReleasedNextFockCache` | `GxtbNextFockCache` |
| `PaperExchangeTdaBlocks` | `ExchangeTdaBlocks` |
| `PaperExchangeTdaBuild` | `ExchangeTdaBuild` |
| `PaperMfxOfx` | `SeparateMfxOfx` |
| `PaperScreenedCoulombCache` | `ScreenedCoulombCache` |
| `PaperVariational` | `Variational` |
| `RELEASED_GXTB` | `GXTB_ORDERED_ACCUMULATION` |
| `RecoveredKfockHadamard` | `CombinedFockExchange` |
| `ReleasedBinary` | `UnscaledFirstDipoleNoTrace` |
| `ReleasedDftd4Source` | `UnitCartesianWeight` |
| `ReleasedExchange` | `CombinedExchange` |
| `ReleasedKfock` | `CombinedMfxOfx` |
| `ReleasedProduction` | `Combined` |
| `SETVSDQ_SHAPE_TO_BINARY_QPAT_INDEX` | `SETVSDQ_SHAPE_TO_PACKED_QPAT_INDEX` |
| `_cluster1` | `_overlap_density_terms` |
| `_cluster2` | `_sandwiched_density_terms` |
| `add_recovered_kfock_hadamard_gradient_sigma_for_input` | `add_kfock_hadamard_gradient_sigma_for_input` |
| `add_scaled_recovered_kfock_hadamard_contribution` | `add_scaled_kfock_hadamard_contribution` |
| `aes_pair_paper_terms` | `aes_pair_energy_terms` |
| `all_paper_terms` | `all_multipole_terms` |
| `apply_gxtb_h0_binary_anisotropy_field` | `apply_gxtb_h0_anisotropy_field` |
| `apply_gxtb_released_periodic_exchange_3d_sigma_assignment` | `assign_gxtb_periodic_exchange_sigma` |
| `binary_electronic_trace_ao_energies` | `columnwise_electronic_trace_ao_energies` |
| `binary_for_structure` | `for_structure` |
| `binary_parameter_source` | `parameter_source` |
| `binary_parity_defaults` | `production_defaults` |
| `binary_parity_fock_defaults` | `production_fock_defaults` |
| `binary_reduce_ao_energies_to_atoms` | `reduce_ao_energies_to_atoms_ordered` |
| `build_paper_exchange_tda_blocks` | `build_exchange_tda_blocks` |
| `build_released_gxtb_transform` | `build_gxtb_ordered_transform` |
| `cache_1a0` | `lambda_cache` |
| `cache_1a0_charge_scaled_lambda` | `charge_scaled_lambda` |
| `cache_1a0_derivative` | `lambda_cache_derivative` |
| `cache_218_charge_derivative` | `lambda_charge_derivative` |
| `cache_290` | `rotational_cache` |
| `cache_290_derivative` | `rotational_cache_derivative` |
| `cache_290_rotational_same_shell_scale` | `rotational_same_shell_scale` |
| `cache_2f0_rotational_same_shell_charge_derivative` | `rotational_same_shell_charge_derivative` |
| `cluster1` | `overlap_density_terms` |
| `cluster1_adjoint` | `overlap_density_term_adjoint` |
| `cluster1_derivative` | `overlap_density_term_derivative` |
| `cluster1_elapsed` | `overlap_density_term_elapsed` |
| `cluster1_hadamard_source` | `overlap_density_hadamard_source` |
| `cluster1_overlap_density` | `overlap_density_source` |
| `cluster1_scale_fields` | `local_correction_scales` |
| `cluster1_scale_inputs_from_recovered_literals` | `scale_inputs_with_prefactors` |
| `cluster1_scale_views` | `scale_views` |
| `cluster1_scales` | `local_correction_scale_fields` |
| `cluster1_started` | `overlap_density_term_started` |
| `cluster1_weight` | `overlap_density_term_weight` |
| `cluster2` | `sandwiched_density_terms` |
| `cluster2_density` | `sandwiched_density_source` |
| `cluster2_density_derivative` | `sandwiched_density_source_derivative` |
| `cluster2_derivative` | `sandwiched_density_term_derivative` |
| `cluster2_elapsed` | `sandwiched_density_term_elapsed` |
| `cluster2_hadamard_source` | `sandwiched_density_hadamard_source` |
| `cluster2_overlap_density_overlap` | `half_overlap_density_overlap_source` |
| `cluster2_started` | `sandwiched_density_term_started` |
| `cluster3` | `density_terms` |
| `cluster3_density` | `untransformed_density_source` |
| `cluster3_hadamard_source` | `density_hadamard_source` |
| `decompiled_linear` | `linear` |
| `dense_exchange_product_after_line_3244` | `two_sided_overlap_product` |
| `density_overlap_after_line1468` | `density_overlap_workspace` |
| `diat_trafo_released_gxtb` | `diat_trafo_gxtb_ordered` |
| `dispatch_gxtb_h1_binary_field` | `dispatch_gxtb_h1_anisotropy_field` |
| `e_recovered` | `e_combined` |
| `eq155_charge_scaled_lambda` | `source_charge_scaled_lambda` |
| `eq155_charge_scaled_lambda_derivative` | `source_charge_scaled_lambda_derivative` |
| `eq159_negative_charge_derivative_lambda` | `negative_lambda_charge_derivative` |
| `eq159_negative_charge_derivative_lambda_derivative` | `negative_lambda_charge_derivative_differential` |
| `eq159_normalized_charge_scaled_lambda` | `normalized_charge_scaled_lambda` |
| `eq159_normalized_charge_scaled_lambda_derivative` | `normalized_charge_scaled_lambda_derivative` |
| `eq159_normalized_negative_charge_derivative_lambda` | `normalized_negative_lambda_charge_derivative` |
| `eq159_normalized_negative_charge_derivative_lambda_derivative` | `normalized_negative_lambda_charge_derivative_differential` |
| `eq53_quadratic` | `quadratic` |
| `explicit_eq152_fock` | `unsymmetrized_mfx_fock` |
| `explicit_eq153_symmetric_fock` | `symmetrized_mfx_fock` |
| `fixed_density_released_exchange_component_from_spin_densities_pre_scf_state` | `fixed_density_exchange_component_from_spin_densities_pre_scf_state` |
| `form_product_released_gxtb` | `form_product_gxtb_ordered` |
| `from_gxtb_tables_with_eq156_dual_density_charge_source` | `from_gxtb_tables_with_dual_density_charge_source` |
| `get_gons` | `onsite_cache` |
| `get_gons_shell_pair_charge_source_window` | `shell_pair_charge_window` |
| `get_gons_shell_pair_charge_source_window_derivative` | `shell_pair_charge_window_derivative` |
| `get_mayer_bond_order_channels_released_gxtb` | `get_mayer_bond_order_channels_gxtb_ordered` |
| `gxtb_bocorr_periodic_kmatrix_binary` | `gxtb_bocorr_periodic_kmatrix` |
| `gxtb_get_gons_angular_normalization` | `gxtb_onsite_exchange_angular_normalization` |
| `gxtb_get_gons_cache290_shell_scales` | `gxtb_onsite_rotational_shell_scales` |
| `gxtb_get_gons_completed_source_fields` | `gxtb_onsite_exchange_normalized_fields` |
| `gxtb_get_gons_released_cache_fields_from_shell_charges` | `gxtb_onsite_exchange_cache_from_shell_charges` |
| `gxtb_get_gons_released_cache_fields_from_shell_charges_with_exchange_fraction` | `gxtb_onsite_exchange_cache_from_shell_charges_with_exchange_fraction` |
| `gxtb_get_gons_source_products` | `gxtb_onsite_exchange_source_products` |
| `gxtb_get_kfock_apply_post_cluster3_ao_cache_row_daxpy_update` | `gxtb_kfock_add_row_scaled_overlap` |
| `gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment` | `gxtb_kfock_apply_two_sided_overlap_transform` |
| `gxtb_get_kfock_apply_recovered_quarter_scatter_add` | `gxtb_kfock_add_diagonal_scatter` |
| `gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update` | `gxtb_kfock_add_symmetric_onsite_source` |
| `gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap` | `gxtb_kfock_hadamard_sources_from_density_overlap` |
| `gxtb_get_kfock_hadamard_recovered_literal_prefactors` | `gxtb_kfock_hadamard_prefactors` |
| `gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers` | `gxtb_kfock_onsite_fx_input_vectors` |
| `gxtb_get_kfock_scalar_response_replay` | `gxtb_kfock_shell_charge_response` |
| `gxtb_get_kfock_scalar_response_replay_with_blocks` | `gxtb_kfock_shell_charge_response_with_blocks` |
| `gxtb_h0_binary_anisotropy_field` | `gxtb_h0_anisotropy_field` |
| `gxtb_h0_binary_anisotropy_pair_scale` | `gxtb_h0_anisotropy_pair_scale` |
| `gxtb_h0_binary_anisotropy_reference_distance` | `gxtb_h0_anisotropy_reference_distance` |
| `gxtb_h1_binary_field_buffer_f32` | `gxtb_h1_anisotropy_field_buffer_f32` |
| `gxtb_h1_binary_field_f32` | `gxtb_h1_anisotropy_field_f32` |
| `gxtb_h1_binary_field_indexed_buffer_f32` | `gxtb_h1_anisotropy_field_indexed_buffer_f32` |
| `gxtb_h1_binary_field_main` | `gxtb_h1_anisotropy_field_main` |
| `gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density` | `gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density` |
| `gxtb_kfock_cluster1_main` | `gxtb_kfock_overlap_density_main` |
| `gxtb_kfock_cluster1_product_source_directional_derivative` | `gxtb_kfock_overlap_density_source_directional_derivative` |
| `gxtb_kfock_cluster1_product_source_from_prepared_fields` | `gxtb_kfock_overlap_density_source_from_prepared_fields` |
| `gxtb_kfock_cluster1_product_source_from_prepared_fields_in_blocks` | `gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks` |
| `gxtb_kfock_eq153_eq159_source_producer_source_family` | `gxtb_kfock_density_products` |
| `gxtb_kfock_general_source_producer_source_family` | `gxtb_kfock_product_sources` |
| `gxtb_kfock_post3_cache_update_from_late_scales_sym` | `gxtb_kfock_assemble_cache_from_scale_vectors_sym` |
| `gxtb_kfock_post3_cache_update_from_stage_sym` | `gxtb_kfock_assemble_cache_from_source_stage_sym` |
| `gxtb_kfock_post3_cache_update_sym` | `gxtb_kfock_assemble_cache_sym` |
| `gxtb_kfock_post3_late_scales` | `gxtb_kfock_cache_scale_vectors` |
| `gxtb_mfx_eq153_dense_assembly_term_mappings` | `gxtb_mfx_dense_assembly_term_mappings` |
| `gxtb_ofx_eq155_charge_scaled_lambda_fields` | `gxtb_onsite_exchange_column_fields` |
| `gxtb_ofx_eq155_eq159_term_mappings` | `gxtb_ofx_term_mappings` |
| `gxtb_ofx_eq155_get_gons_onecenter_tensor_derivative_from_charge_source_window_derivative` | `gxtb_onsite_source_tensor_derivative_from_charge_window_derivative` |
| `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window` | `gxtb_onsite_source_tensors_from_charge_window` |
| `gxtb_ofx_eq156_dual_density_charge_source_window` | `gxtb_ofx_dual_density_charge_source_window` |
| `gxtb_ofx_eq156_dual_density_charge_source_window_overlap_derivative` | `gxtb_ofx_dual_density_charge_source_window_overlap_derivative` |
| `gxtb_released_exchange_fixed_density_lagrangian` | `gxtb_exchange_fixed_density_lagrangian` |
| `gxtb_released_exchange_fixed_density_response` | `gxtb_exchange_fixed_density_response` |
| `gxtb_released_exchange_fixed_density_response_split` | `gxtb_exchange_fixed_density_response_split` |
| `gxtb_released_exchange_fixed_density_response_split_with_shell_charges` | `gxtb_exchange_fixed_density_response_split_with_shell_charges` |
| `gxtb_released_exchange_runtime_derivative_split_with_shell_charges` | `gxtb_exchange_runtime_derivative_split_with_shell_charges` |
| `harmtr_released_gxtb_accumulation` | `harmtr_gxtb_ordered_accumulation` |
| `has_recovered_kfock_runtime` | `has_kfock_runtime` |
| `line_3220_symmetric` | `left_symmetric_matrix` |
| `line_3244_rhs` | `right_product_matrix` |
| `mfx_fock_matrix_eq153_assembly` | `mfx_fock_matrix_assembly` |
| `mfx_fock_matrix_eq153_coordinate_derivative` | `mfx_fock_matrix_coordinate_derivative` |
| `mfx_fock_matrix_eq153_gamma_derivative` | `mfx_fock_matrix_gamma_derivative` |
| `mfx_fock_matrix_eq153_lambda_kappa_handoff` | `mfx_fock_matrix_lambda_kappa_handoff` |
| `mfx_fock_matrix_eq153_lambda_kappa_product_source` | `mfx_fock_matrix_lambda_kappa_product_source` |
| `mfx_fock_matrix_eq153_overlap_derivative` | `mfx_fock_matrix_overlap_derivative` |
| `multipole_grad_cgto_h0_released_gxtb_into` | `multipole_grad_cgto_h0_gxtb_ordered_into` |
| `multipole_grad_cgto_released_gxtb` | `multipole_grad_cgto_gxtb_ordered` |
| `ofx_energy_eq155_assembly` | `ofx_energy_assembly` |
| `ofx_energy_eq155_directional_derivative` | `ofx_energy_directional_derivative` |
| `ofx_fock_from_oriented_dual_density_eq155` | `ofx_fock_from_oriented_dual_density` |
| `ofx_fock_matrix_eq159_assembly` | `ofx_fock_matrix_assembly` |
| `overlap_grad_and_both_coefficient_derivatives_cgto_released_gxtb` | `overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered` |
| `overlap_grad_cgto_released_gxtb` | `overlap_grad_cgto_gxtb_ordered` |
| `owned_replay` | `owned_density_evaluation` |
| `paper_a_asymmetry` | `exchange_a_asymmetry` |
| `paper_active` | `separate_active` |
| `paper_apb_asymmetry` | `exchange_apb_asymmetry` |
| `paper_boundary` | `reference_description` |
| `paper_energy_terms` | `variational_energy_terms` |
| `paper_exchange_tda_blocks` | `exchange_tda_blocks` |
| `paper_gamma_default` | `screened_gamma_default` |
| `paper_reconstruction_error` | `exchange_reconstruction_error` |
| `paper_source_family` | `density_products` |
| `paper_symbol` | `reference_symbol` |
| `post_cluster3` | `cache_assembly` |
| `post_cluster3_handoff_role` | `cache_assembly_role` |
| `prepared_replay` | `prepared_density_evaluation` |
| `prepared_replays` | `prepared_density_evaluations` |
| `recovered` | `assembled_result` |
| `recovered_default` | `production_defaults` |
| `recovered_kfock_compact_gradient_replays_for_input` | `kfock_gradient_intermediates_for_input` |
| `recovered_kfock_dense_replays_for_input` | `kfock_density_evaluations_for_input` |
| `recovered_kfock_explicit_adjoint_gradient_sigma_for_compact_input` | `kfock_explicit_adjoint_gradient_sigma_for_compact_input` |
| `recovered_kfock_explicit_adjoint_gradient_sigma_from_source_adjoints` | `kfock_explicit_adjoint_gradient_sigma_from_source_adjoints` |
| `recovered_kfock_explicit_source_adjoints_for_compact_input` | `kfock_explicit_source_adjoints_for_compact_input` |
| `recovered_kfock_hadamard` | `combined_exchange` |
| `recovered_kfock_hadamard_directional_fock_derivative_with_prepared_replay` | `kfock_hadamard_directional_fock_derivative_with_prepared_evaluation` |
| `recovered_kfock_hadamard_energy` | `kfock_hadamard_energy` |
| `recovered_kfock_hadamard_gradient_sigma_for_input_channel` | `kfock_hadamard_gradient_sigma_for_input_channel` |
| `recovered_kfock_hadamard_gradient_sigma_for_prepared_input_channel` | `kfock_hadamard_gradient_sigma_for_prepared_input_channel` |
| `recovered_kfock_overlap_handoff_adjoint_for_compact_input` | `kfock_overlap_handoff_adjoint_for_compact_input` |
| `recovered_kfock_overlap_handoff_adjoint_for_input` | `kfock_overlap_handoff_adjoint_for_input` |
| `recovered_kfock_product_source_directional_derivative_from_parameter_tables` | `kfock_product_source_directional_derivative_from_parameter_tables` |
| `recovered_kfock_source_ownership` | `kfock_runtime_status` |
| `recovered_kfock_source_stage_overlap_derivative` | `kfock_source_stage_overlap_derivative` |
| `recovered_live_qsh_kfock_directional_fock_derivative` | `live_qsh_kfock_directional_fock_derivative` |
| `recovered_overlap_adjoint` | `combined_overlap_adjoint` |
| `recovered_weight` | `combined_weight` |
| `released_accepted` | `convergence_latched` |
| `released_active` | `combined_active` |
| `released_exchange` | `combined_exchange_response` |
| `released_external_generation` | `exchange_generation_result` |
| `released_gxtb_transform_f32` | `gxtb_ordered_transform_f32` |
| `released_kfock_derivative_split_for_density_with_shell_charges` | `kfock_derivative_split_for_density_with_shell_charges` |
| `released_kfock_runtime_derivative_for_density_with_shell_charges` | `kfock_runtime_derivative_for_density_with_shell_charges` |
| `released_next_fock_cache` | `next_fock_cache` |
| `released_periodic_owner` | `periodic_exchange_owner` |
| `released_scale_adjoint` | `exchange_scale_adjoint` |
| `released_value` | `ordered_contraction_value` |
| `replay` | `density_evaluation` |
| `replay_exchange_shell_potential_handoff` | `exchange_shell_potential_handoff` |
| `replay_for_density` | `evaluate_density` |
| `replay_for_density_with_nspin` | `evaluate_density_with_nspin` |
| `replay_periodic_derivatives` | `evaluate_periodic_derivatives` |
| `replays` | `density_evaluations` |
| `si_eq153_expression` | `mfx_fock_expression` |
| `source_accumulator_after_line_3220` | `left_overlap_product` |
| `total_energy_without_recovered_kfock` | `total_energy_without_combined_exchange` |
| `total_without_recovered_kfock` | `separate_exchange_total` |
| `uses_released_default_topology` | `uses_combined_exchange_topology` |
| `validate_gxtb_get_kfock_shell_callsite_source_inputs` | `validate_gxtb_kfock_source_inputs` |
| `validate_gxtb_get_kfock_shell_callsite_source_output` | `validate_gxtb_kfock_source_output` |
| `validate_gxtb_ofx_eq156_density_overlap_inputs` | `validate_gxtb_ofx_density_overlap_inputs` |
| `validate_gxtb_periodic_derivative_replay_input` | `validate_gxtb_periodic_derivative_input` |
| `with_recovered_kfock_runtime` | `with_kfock_runtime` |
| `with_released_binary_periodic_boundary` | `with_unscaled_dipole_no_trace_periodic_derivatives` |

## Migrated source-file index

| Original path | Final path | Renamed code occurrences |
|---|---|---:|
| `app/examples/recovery/gxtb_dump_one_electron.rs` | `app/examples/recovery/gxtb_dump_one_electron.rs` | 5 |
| `app/examples/recovery/gxtb_parity_probe.rs` | `app/examples/recovery/gxtb_parity_probe.rs` | 11 |
| `crates/stda/src/gxtb_kernel.rs` | `crates/stda/src/gxtb_kernel.rs` | 27 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_diatomic_scaled_overlap_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_diatomic_scaled_overlap_main.wgsl` | 2 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_h1_binary_field_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_h1_anisotropy_field_main.wgsl` | 1 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_cluster1_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_overlap_density_main.wgsl` | 3 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_coefficients_resident_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_coefficients_resident_main.wgsl` | 2 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_finalize_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_finalize_main.wgsl` | 2 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_hadamard_direct_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_hadamard_direct_main.wgsl` | 6 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_invariant_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_invariant_main.wgsl` | 2 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_source_combine_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_source_combine_main.wgsl` | 2 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_source_matmul_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_kfock_source_matmul_main.wgsl` | 2 |
| `crates/tb/shaders/native_f32/wgsl/gxtb_periodic_h0_accumulate_main.wgsl` | `crates/tb/shaders/native_f32/wgsl/gxtb_periodic_h0_accumulate_main.wgsl` | 2 |
| `crates/tb/src/ceh/diat_trafo.rs` | `crates/tb/src/ceh/diat_trafo.rs` | 5 |
| `crates/tb/src/coulomb/multipole.rs` | `crates/tb/src/coulomb/multipole.rs` | 10 |
| `crates/tb/src/disp/d4/mod.rs` | `crates/tb/src/disp/d4/mod.rs` | 10 |
| `crates/tb/src/electronic/bondorder.rs` | `crates/tb/src/electronic/bondorder.rs` | 1 |
| `crates/tb/src/electronic/mod.rs` | `crates/tb/src/electronic/mod.rs` | 1 |
| `crates/tb/src/electronic/state.rs` | `crates/tb/src/electronic/state.rs` | 12 |
| `crates/tb/src/electronic/tests.rs` | `crates/tb/src/electronic/tests.rs` | 1 |
| `crates/tb/src/integral/multipole_grad.rs` | `crates/tb/src/integral/multipole_grad.rs` | 18 |
| `crates/tb/src/integral/overlap.rs` | `crates/tb/src/integral/overlap.rs` | 17 |
| `crates/tb/src/integral/recurrence.rs` | `crates/tb/src/integral/recurrence.rs` | 4 |
| `crates/tb/src/repulsion/gxtb.rs` | `crates/tb/src/repulsion/gxtb.rs` | 28 |
| `crates/tb/src/scf/driver.rs` | `crates/tb/src/scf/driver.rs` | 1 |
| `crates/tb/src/scf/driver/iteration_policy.rs` | `crates/tb/src/scf/driver/iteration_policy.rs` | 10 |
| `crates/tb/src/scf/driver/state_machine.rs` | `crates/tb/src/scf/driver/state_machine.rs` | 2 |
| `crates/tb/src/scf/energy.rs` | `crates/tb/src/scf/energy.rs` | 18 |
| `crates/tb/src/scf/f32_native/mod.rs` | `crates/tb/src/scf/f32_native/mod.rs` | 0 |
| `crates/tb/src/scf/f32_native/tests.rs` | `crates/tb/src/scf/f32_native/tests.rs` | 3 |
| `crates/tb/src/scf/f32_native/webgpu.rs` | `crates/tb/src/scf/f32_native/webgpu.rs` | 1 |
| `crates/tb/src/scf/f32_native/webgpu/diis.rs` | `crates/tb/src/scf/f32_native/webgpu/diis.rs` | 2 |
| `crates/tb/src/scf/fock_diis.rs` | `crates/tb/src/scf/fock_diis.rs` | 12 |
| `crates/tb/src/xtb/acp.rs` | `crates/tb/src/xtb/acp.rs` | 5 |
| `crates/tb/src/xtb/gxtb/audit/binary/exchange/get_gons.rs` | `crates/tb/src/xtb/gxtb/audit/binary/exchange/get_gons.rs` | 28 |
| `crates/tb/src/xtb/gxtb/audit/binary/exchange/hadamard.rs` | `crates/tb/src/xtb/gxtb/audit/binary/exchange/hadamard.rs` | 67 |
| `crates/tb/src/xtb/gxtb/audit/binary/exchange/handoff.rs` | `crates/tb/src/xtb/gxtb/audit/binary/exchange/handoff.rs` | 59 |
| `crates/tb/src/xtb/gxtb/audit/binary/exchange/source_stage.rs` | `crates/tb/src/xtb/gxtb/audit/binary/exchange/source_stage.rs` | 34 |
| `crates/tb/src/xtb/gxtb/audit/exchange_recovery.rs` | `crates/tb/src/xtb/gxtb/audit/exchange_recovery.rs` | 36 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/gxtb_diatomic.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/gxtb_diatomic.rs` | 2 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/gxtb_h1_field.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/gxtb_h1_field.rs` | 1 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/gxtb_prepared.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/gxtb_prepared.rs` | 9 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_charge_pair.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_charge_pair.rs` | 1 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_diatomic.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_diatomic.rs` | 2 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_h1.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_h1.rs` | 2 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_h1_field.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_h1_field.rs` | 12 |
| `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_scf.rs` | `crates/tb/src/xtb/gxtb/backend/cpu_f32/tests/gxtb_scf.rs` | 11 |
| `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_h1_field.rs` | `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_h1_field.rs` | 7 |
| `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_kfock.rs` | `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_kfock.rs` | 42 |
| `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_periodic.rs` | `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_periodic.rs` | 2 |
| `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_prepared.rs` | `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_prepared.rs` | 1 |
| `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs` | `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs` | 3 |
| `crates/tb/src/xtb/gxtb/backend/webgpu/pbc_kernel_tests.rs` | `crates/tb/src/xtb/gxtb/backend/webgpu/pbc_kernel_tests.rs` | 1 |
| `crates/tb/src/xtb/gxtb/calculation.rs` | `crates/tb/src/xtb/gxtb/calculation.rs` | 2 |
| `crates/tb/src/xtb/gxtb/charge/mod.rs` | `crates/tb/src/xtb/gxtb/charge/mod.rs` | 17 |
| `crates/tb/src/xtb/gxtb/exchange/dense_fock.rs` | `crates/tb/src/xtb/gxtb/exchange/dense_fock.rs` | 385 |
| `crates/tb/src/xtb/gxtb/exchange/get_gons.rs` | `crates/tb/src/xtb/gxtb/exchange/onsite_cache.rs` | 99 |
| `crates/tb/src/xtb/gxtb/exchange/kernel/dense_fock.rs` | `crates/tb/src/xtb/gxtb/exchange/kernel/dense_fock.rs` | 213 |
| `crates/tb/src/xtb/gxtb/exchange/kernel/dense_fock_memory_tests.rs` | `crates/tb/src/xtb/gxtb/exchange/kernel/dense_fock_memory_tests.rs` | 1 |
| `crates/tb/src/xtb/gxtb/exchange/kernel/hadamard.rs` | `crates/tb/src/xtb/gxtb/exchange/kernel/hadamard.rs` | 25 |
| `crates/tb/src/xtb/gxtb/exchange/kernel/handoff.rs` | `crates/tb/src/xtb/gxtb/exchange/kernel/handoff.rs` | 72 |
| `crates/tb/src/xtb/gxtb/exchange/kernel/mod.rs` | `crates/tb/src/xtb/gxtb/exchange/kernel/mod.rs` | 28 |
| `crates/tb/src/xtb/gxtb/exchange/kernel/source_stage.rs` | `crates/tb/src/xtb/gxtb/exchange/kernel/source_stage.rs` | 36 |
| `crates/tb/src/xtb/gxtb/exchange/mod.rs` | `crates/tb/src/xtb/gxtb/exchange/mod.rs` | 4 |
| `crates/tb/src/xtb/gxtb/exchange/mulliken.rs` | `crates/tb/src/xtb/gxtb/exchange/mulliken.rs` | 46 |
| `crates/tb/src/xtb/gxtb/exchange/onsite.rs` | `crates/tb/src/xtb/gxtb/exchange/onsite.rs` | 29 |
| `crates/tb/src/xtb/gxtb/exchange/source_field.rs` | `crates/tb/src/xtb/gxtb/exchange/source_field.rs` | 40 |
| `crates/tb/src/xtb/gxtb/exchange/tests.rs` | `crates/tb/src/xtb/gxtb/exchange/tests.rs` | 49 |
| `crates/tb/src/xtb/gxtb/model.rs` | `crates/tb/src/xtb/gxtb/model.rs` | 21 |
| `crates/tb/src/xtb/gxtb/model/tests.rs` | `crates/tb/src/xtb/gxtb/model/tests.rs` | 6 |
| `crates/tb/src/xtb/gxtb/multipole/electrostatics.rs` | `crates/tb/src/xtb/gxtb/multipole/electrostatics.rs` | 47 |
| `crates/tb/src/xtb/h0.rs` | `crates/tb/src/xtb/h0.rs` | 4 |
| `crates/tb/src/xtb/h0/anisotropy.rs` | `crates/tb/src/xtb/h0/anisotropy.rs` | 20 |
| `crates/tb/src/xtb/h0/derivatives.rs` | `crates/tb/src/xtb/h0/derivatives.rs` | 7 |
| `crates/tb/src/xtb/h0/tests.rs` | `crates/tb/src/xtb/h0/tests.rs` | 13 |
| `crates/tb/src/xtb/singlepoint.rs` | `crates/tb/src/xtb/singlepoint.rs` | 39 |
| `crates/tb/src/xtb/singlepoint/final_derivatives.rs` | `crates/tb/src/xtb/singlepoint/final_derivatives.rs` | 7 |
| `crates/tb/src/xtb/singlepoint/fixed_density.rs` | `crates/tb/src/xtb/singlepoint/fixed_density.rs` | 10 |
| `crates/tb/tests/gxtb_acp.rs` | `crates/tb/tests/gxtb_acp.rs` | 2 |
| `crates/tb/tests/gxtb_aes.rs` | `crates/tb/tests/gxtb_aes.rs` | 3 |
| `crates/tb/tests/gxtb_aes_per_term_gradient_parity.rs` | `crates/tb/tests/gxtb_aes_per_term_gradient_parity.rs` | 1 |
| `crates/tb/tests/gxtb_component_boundary.rs` | `crates/tb/tests/gxtb_component_boundary.rs` | 15 |
| `crates/tb/tests/gxtb_dual_exchange_ledger.rs` | `crates/tb/tests/gxtb_dual_exchange_ledger.rs` | 52 |
| `crates/tb/tests/gxtb_exchange_recovery.rs` | `crates/tb/tests/gxtb_exchange_recovery.rs` | 449 |
| `crates/tb/tests/gxtb_gradient.rs` | `crates/tb/tests/gxtb_gradient.rs` | 7 |
| `crates/tb/tests/gxtb_heavy_final_products.rs` | `crates/tb/tests/gxtb_heavy_final_products.rs` | 2 |
| `crates/tb/tests/gxtb_pbc.rs` | `crates/tb/tests/gxtb_pbc.rs` | 24 |
| `crates/tb/tests/gxtb_properties.rs` | `crates/tb/tests/gxtb_properties.rs` | 2 |
| `crates/tb/tests/gxtb_qvszp.rs` | `crates/tb/tests/gxtb_qvszp.rs` | 5 |
| `crates/tb/tests/gxtb_reference_fixtures.rs` | `crates/tb/tests/gxtb_reference_fixtures.rs` | 1 |

The machine-readable companion `docs/runtime-vocabulary-renames.json` contains the same map, per-file occurrence counts, file moves, gated audit items, and verification results.
