[[vk::binding(0, 0)]] StructuredBuffer<float> complete_fock;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> current_fock;
[[vk::binding(2, 0)]] StructuredBuffer<uint> spectral_state;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> external_status;
[[vk::binding(4, 0)]] StructuredBuffer<uint> orthogonalizer_status;
[[vk::binding(5, 0)]] StructuredBuffer<float> complete_fock_beta;
[[vk::binding(6, 0)]] StructuredBuffer<uint> spectral_state_beta;

uint complete_fock_length()
{
    uint count, stride;
    complete_fock.GetDimensions(count, stride);
    return count;
}

uint current_fock_length()
{
    uint count, stride;
    current_fock.GetDimensions(count, stride);
    return count;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_resident_scf_handoff_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let id = uint3(gid.y * grid.x * 64u + gid.x, 0u, 0u);
    let src_len = complete_fock_length();
    let dst_len = current_fock_length();
    if (src_len == 2u * dst_len)
    {
        if (id.x < dst_len)
        {
            current_fock[id.x] = complete_fock[dst_len + id.x];
        }
        return;
    }
    if (id.x < src_len)
    {
        current_fock[id.x] = complete_fock[id.x];
        if (dst_len >= 2u * src_len)
        {
            current_fock[src_len + id.x] = complete_fock_beta[id.x];
        }
    }
    if (id.x == 0u)
    {
        external_status[0] = orthogonalizer_status[0];
        // Jacobi exposes [error, active, sweeps, converged].
        let err0 = spectral_state[0];
        let err1 = spectral_state_beta[0];
        external_status[2] = select(err0 == 0u, err1, err0);
        external_status[3] = spectral_state[1] | spectral_state_beta[1];
    }
}
