// dense_fock.rs::kfock_overlap_handoff_adjoint_for_compact_input:
// B = P*A + 0.5*P*diag(Lambda*diag(PS)) + 0.5*PS*diag(Lambda*diag(P)).
// Adjoint = (B+B^T)*(0.25*spin_scale*exchange_weight); scale is 0.125 for RKS.
struct Params
{
    uint n;
    uint rounding_mask;
    float scale;
    uint reserved;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> density;
[[vk::binding(2, 0)]] StructuredBuffer<float2> density_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float2> product;
[[vk::binding(4, 0)]] StructuredBuffer<float4> onsite;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> adjoint;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;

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

float2 mul_ds(float2 a, float2 b)
{
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

// Source: dense_fock.rs::kfock_explicit_source_adjoints_for_compact_input.
// For symmetric restricted P/S, spin_scale=1/2:
// dE/dGamma = -weight/8 * [P .* (S*P*S) + (P*S) .* (P*S)^T].
// Here product contains S*P*S; the ordinary finish entry uses its original P*A.

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_exchange_gamma_main(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    if (i >= params.n * params.n)
    {
        return;
    }
    let transpose = (i % params.n) * params.n + i / params.n;
    let value = mul_scalar(
        add_ds(mul_ds(density[i], product[i]), mul_ds(density_overlap[i], density_overlap[transpose])),
        -params.scale);
    adjoint[i] = value;
    if (any((asuint(value) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (8u);
    }
}

float2 destination(uint row, uint col)
{
    let index = row * params.n + col;
    let seed =
        add_ds(mul_ds(density[index], onsite[col].zw), mul_ds(density_overlap[index], onsite[col].xy));
    return add_ds(product[index], mul_scalar(seed, 0.5));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_exchange_finish_main(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    if (i >= params.n * params.n)
    {
        return;
    }
    let row = i / params.n;
    let col = i % params.n;
    if (row > col)
    {
        return;
    }
    let value = mul_scalar(add_ds(destination(row, col), destination(col, row)), params.scale);
    adjoint[i] = value;
    if (row != col)
    {
        adjoint[col * params.n + row] = value;
    }
    if (any((asuint(value) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (8u);
    }
}
