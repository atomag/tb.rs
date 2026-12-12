// Bulk Gamma-point derivative: kernel/dense_fock.rs local product and cluster-1.
// local_scales = [Gamma - 2*g (same shell), 0.5*lambda (same atom)].
// Gamma is the configured periodic fixed-radius table; periodic BO is zero.
// Both scales are borrowed from the accepted forward-Fock generation.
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
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> density_source;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> product_source;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> onsite;
[[vk::binding(8, 0)]] StructuredBuffer<uint> ao_shell;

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

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_exchange_sources_main(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    if (i >= params.n * params.n)
    {
        return;
    }
    let row = i / params.n;
    let col = i % params.n;
    let coefficient = shell_scales[ao_shell[row] * params.shell_count + ao_shell[col]];
    let sp_scale = coefficient.x;
    let ps_scale = 0.5 * coefficient.y;
    density_source[i] = add_ds(mul_scalar(density[i], ps_scale), mul_scalar(density[i], sp_scale));
    product_source[i] = add_ds(mul_scalar(density_overlap[i], ps_scale),
                               mul_scalar(density_overlap[col * params.n + row], sp_scale));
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
