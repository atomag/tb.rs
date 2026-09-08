@group(0) @binding(0) var<storage, read> complete_fock: array<f32>;
@group(0) @binding(1) var<storage, read_write> current_fock: array<f32>;
@group(0) @binding(2) var<storage, read> spectral_state: array<u32>;
@group(0) @binding(3) var<storage, read_write> external_status: array<u32>;
@group(0) @binding(4) var<storage, read> orthogonalizer_status: array<u32>;

@compute @workgroup_size(64)
fn gxtb_resident_scf_handoff_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&complete_fock)) {
        current_fock[id.x] = complete_fock[id.x];
    }
    if (id.x == 0u) {
        external_status[0] = orthogonalizer_status[0];
        // Jacobi exposes [error, active, sweeps, converged].
        external_status[2] = spectral_state[0];
        external_status[3] = spectral_state[1];
    }
}
