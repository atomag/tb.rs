// Released ___tblite_xtb_h0_MOD_get_hamiltonian / h0-entry-return,
// tests/fixtures/gxtb/water/one_electron.json: SI Eq. 64 diagonal level.
// H_mu,mu = epsilon_l - k_CN,l * CN_A. High/low input parts retain the
// maintained table precision before the final f32 matrix rounding.
struct Params
{
    uint nao;
    uint shell_count;
    uint rounding_barrier;
    uint reserved;
};

struct Onsite
{
    float2 level;
    float2 coefficient;
    float2 coordination;
    uint2 ao_range;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Onsite> onsite;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> h0;

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.rounding_barrier);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return float2(sum, rounded(a_error + b_error));
}

float2 add_ds(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

float2 add_product(float2 value, float a, float b)
{
    let product = rounded(a * b);
    return add_ds(value, float2(product, fma(a, b, -product)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_h0_onsite_main(uint3 gid : SV_DispatchThreadID)
{
    let shell = gid.x;
    if (shell >= params.shell_count)
    {
        return;
    }
    let input = onsite[shell];
    var shift = float2(0.0);
    shift = add_product(shift, input.coefficient.x, input.coordination.x);
    shift = add_product(shift, input.coefficient.x, input.coordination.y);
    shift = add_product(shift, input.coefficient.y, input.coordination.x);
    shift = add_product(shift, input.coefficient.y, input.coordination.y);
    let shifted = add_ds(input.level, -shift);
    let value = rounded(shifted.x + shifted.y);
    for (var ao = input.ao_range.x; ao < input.ao_range.x + input.ao_range.y; ao += 1u)
    {
        h0[ao * params.nao + ao] = value;
    }
}
