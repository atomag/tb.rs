// Regenerate the charge-dependent released get_gons/KFOCK coefficient fields
// directly from the resident Mulliken shell charges.

struct Params
{
    uint n;
    uint shell_count;
    uint reserved0;
    uint reserved1;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> shell_state;
[[vk::binding(2, 0)]] StructuredBuffer<float2> pair_base_sp;
[[vk::binding(3, 0)]] StructuredBuffer<float> pair_prefactor;
[[vk::binding(4, 0)]] StructuredBuffer<float2> coefficients;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> invariant_scale;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> shell_scales;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> molecular_shells;

// Only onsite pairs carry Lambda. Offsite pairs carry the BO correction
// in the SP coefficient. The reverse triangle holds radial derivatives.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_molecular_coefficients_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let n = params.shell_count;
    if (index >= n * n)
    {
        return;
    }
    let i = index / n;
    let j = index % n;
    if (i > j)
    {
        return;
    }
    let pair = pair_base_sp[index];
    var invariant = pair.x;
    var scales = float2(pair.y, 0.0);
    if (molecular_shells[i].x == molecular_shells[j].x)
    {
        let q = coefficients[i].x * shell_state[i].x + coefficients[j].x * shell_state[j].x;
        let lambda = pair.y * (1.0 - 0.5 * q);
        let rotation = select(i == j, 2.0 * (lambda * coefficients[i].y), 0.0);
        invariant = (pair.x + 0.5 * lambda) - rotation;
        scales = float2(pair.x - rotation, lambda);
    }
    invariant_scale[index] = invariant;
    shell_scales[index] = scales;
    if (i != j)
    {
        invariant_scale[j * n + i] = invariant;
        shell_scales[j * n + i] = scales;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_coefficients_resident_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.shell_count * params.shell_count;
    if (index >= square)
    {
        return;
    }
    let row_shell = index / params.shell_count;
    let col_shell = index % params.shell_count;
    let row = coefficients[row_shell];
    let col = coefficients[col_shell];
    let row_charge = shell_state[row_shell].x;
    let col_charge = shell_state[col_shell].x;
    let fixed = pair_base_sp[index];
    let lambda = pair_prefactor[index] * (1.0 - 0.5 * (row.x * row_charge + col.x * col_charge));
    var invariant = fixed.x + 0.5 * lambda;
    var sp_scale = fixed.y;
    if (row_shell == col_shell)
    {
        let rotational = lambda * row.y;
        invariant = invariant - 2.0 * rotational;
        sp_scale = sp_scale - 2.0 * rotational;
    }
    invariant_scale[index] = invariant;
    shell_scales[index] = float2(sp_scale, lambda);
}
