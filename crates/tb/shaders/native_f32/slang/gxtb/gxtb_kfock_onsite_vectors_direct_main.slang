// Three one-center AO vectors from the prepared live Lambda matrix.
struct KfockParams
{
    uint n;
    uint shell_count;
    uint atom_count;
    uint nspin;
    float spin_scale;
    float r0;
    float r1;
    float r2;
};

[[vk::binding(0, 0)]] ConstantBuffer<KfockParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> onsite_lambda;
[[vk::binding(2, 0)]] StructuredBuffer<float4> source_vectors;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> onsite_vectors;
struct ShellMeta
{
    uint2 owner_local;
    uint2 ao_range;
    uint2 angular_pad;
    uint2 reserved;
};

[[vk::binding(4, 0)]] StructuredBuffer<ShellMeta> shells;
[[vk::binding(5, 0)]] StructuredBuffer<float2> shell_scales;
[[vk::binding(6, 0)]] StructuredBuffer<uint> source_shells;
[[vk::binding(7, 0)]] StructuredBuffer<float> density;
[[vk::binding(8, 0)]] StructuredBuffer<float> ps;
[[vk::binding(9, 0)]] StructuredBuffer<float> ps_transpose_s;

// All target AOs in a shell have the same one-center coefficient.

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_onsite_shell_main(uint3 gid : SV_DispatchThreadID)
{
    let shell = gid.x;
    if (shell >= params.shell_count)
    {
        return;
    }
    var value = float3(0.0);
    for (var k = source_shells[shell]; k < source_shells[shell + 1u]; k++)
    {
        let source = source_shells[k];
        let lambda = shell_scales[shell * params.shell_count + source].y;
        if (lambda == 0.0)
        {
            continue;
        }
        let range = shells[source].ao_range;
        for (var ao = range.x; ao < range.x + range.y; ao++)
        {
            let ii = ao * (params.n + 1u);
            // The diagonal of (PS)^T S contains the overlap-weighted column sums.
            let terms = float3(density[ii], ps[ii], ps_transpose_s[ii]);
            value = fma(float3(lambda), terms, value);
        }
    }
    let range = shells[shell].ao_range;
    for (var ao = range.x; ao < range.x + range.y; ao++)
    {
        onsite_vectors[ao] = float4(value, 0.0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_onsite_vectors_direct_main(uint3 gid : SV_DispatchThreadID)
{
    let target_ao = gid.x;
    if (target_ao >= params.n)
    {
        return;
    }
    var value = float3(0.0);
    for (var source = 0u; source < params.n; source = source + 1u)
    {
        value =
            fma(float3(onsite_lambda[target_ao * params.n + source]), source_vectors[source].xyz, value);
    }
    onsite_vectors[target_ao] = float4(value, 0.0);
}
