@group(0) @binding(0) var<storage, read> complete_fock: array<f32>;
@group(0) @binding(1) var<storage, read_write> current_fock: array<f32>;
@group(0) @binding(2) var<storage, read> spectral_state: array<u32>;
@group(0) @binding(3) var<storage, read_write> external_status: array<u32>;
@group(0) @binding(4) var<storage, read> orthogonalizer_status: array<u32>;
@group(0) @binding(5) var<storage, read> complete_fock_beta: array<f32>;
@group(0) @binding(6) var<storage, read> spectral_state_beta: array<u32>;

@compute @workgroup_size(64)
fn gxtb_resident_scf_handoff_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let id = vec3<u32>(gid.y * nwg.x * 64u + gid.x, 0u, 0u);
    let src_len = arrayLength(&complete_fock);
    let dst_len = arrayLength(&current_fock);
    if (src_len == 2u * dst_len) {
        if (id.x < dst_len) {
            current_fock[id.x] = complete_fock[dst_len + id.x];
        }
        return;
    }
    if (id.x < src_len) {
        current_fock[id.x] = complete_fock[id.x];
        if (dst_len >= 2u * src_len) {
            current_fock[src_len + id.x] = complete_fock_beta[id.x];
        }
    }
    if (id.x == 0u) {
        external_status[0] = orthogonalizer_status[0];
        // Jacobi exposes [error, active, sweeps, converged].
        let err0 = spectral_state[0];
        let err1 = spectral_state_beta[0];
        external_status[2] = select(err0, err1, err0 == 0u);
        external_status[3] = spectral_state[1] | spectral_state_beta[1];
    }
}
