// The accepted shell scales contain the SP coefficient and onsite Lambda.
// The periodic BO term is zero. Only molecular SP contains BO damping.
struct Params
{
    uint n;
    uint rounding_mask;
    float scale;
    uint shell_count;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> density;
[[vk::binding(2, 0)]] StructuredBuffer<float2> density_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float2> shell_scales;
[[vk::binding(4, 0)]] StructuredBuffer<float> invariant_scale;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> density_source;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> product_source;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> onsite;
[[vk::binding(8, 0)]] StructuredBuffer<uint> ao_shell;
[[vk::binding(9, 0)]] StructuredBuffer<uint> metadata;

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.rounding_mask);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return float2(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

float2 add_ds(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

float2 mul_scalar(float2 a, float b)
{
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + rounded(a.y * b)));
}

float2 cluster_one(uint i, uint pair)
{
    let row = i / params.n;
    let col = i % params.n;
    let coefficient = shell_scales[pair];
    let sp_scale = coefficient.x;
    let ps_scale = 0.5 * coefficient.y;
    product_source[i] = add_ds(mul_scalar(density_overlap[i], ps_scale),
                               mul_scalar(density_overlap[col * params.n + row], sp_scale));
    return float2(ps_scale, sp_scale);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_exchange_sources_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    if (i >= params.n * params.n)
    {
        return;
    }
    let pair = ao_shell[i / params.n] * params.shell_count + ao_shell[i % params.n];
    let scales = cluster_one(i, pair);
    density_source[i] = add_ds(mul_scalar(density[i], scales.x), mul_scalar(density[i], scales.y));
    if (i < params.n)
    {
        var p = float2(0.0);
        var ps = float2(0.0);
        for (var k = 0u; k < params.n; k += 1u)
        {
            let lambda = shell_scales[ao_shell[i] * params.shell_count + ao_shell[k]].y;
            p = add_ds(p, mul_scalar(density[k * params.n + k], lambda));
            ps = add_ds(ps, mul_scalar(density_overlap[k * params.n + k], lambda));
        }
        onsite[i] = float4(p, ps);
    }
}

uint2 ao_range(uint shell)
{
    let base = metadata[0] + 8u * shell;
    return uint2(metadata[base + 2u], metadata[base + 3u]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_molecular_exchange_sources_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    if (i >= params.n * params.n)
    {
        return;
    }
    let pair = ao_shell[i / params.n] * params.shell_count + ao_shell[i % params.n];
    cluster_one(i, pair);
    density_source[i] = mul_scalar(density[i], invariant_scale[pair]);
    if (i >= params.shell_count)
    {
        return;
    }
    // The SCF support directory lists only same-atom sources in AO order.
    // All AOs in the target shell share the same two diagonal contractions.
    let directory = metadata[2];
    var p = float2(0.0);
    var ps = float2(0.0);
    for (var k = metadata[directory + i]; k < metadata[directory + i + 1u]; k++)
    {
        let shell = metadata[directory + k];
        let lambda = shell_scales[i * params.shell_count + shell].y;
        let range = ao_range(shell);
        for (var ao = range.x; ao < range.x + range.y; ao++)
        {
            let diagonal = ao * (params.n + 1u);
            p = add_ds(p, mul_scalar(density[diagonal], lambda));
            ps = add_ds(ps, mul_scalar(density_overlap[diagonal], lambda));
        }
    }
    let range = ao_range(i);
    for (var ao = range.x; ao < range.x + range.y; ao++)
    {
        onsite[ao] = float4(p, ps);
    }
}
