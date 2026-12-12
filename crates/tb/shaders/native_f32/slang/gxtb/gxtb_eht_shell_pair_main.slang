// Maintained g-xTB EHT/H0 offsite shell-pair scalar and explicit sensitivities.

struct EhtParams
{
    uint pair_count;
    uint shell_count;
    uint reserved0;
    uint reserved1;
};

struct EhtShell
{
    float4 level_cn;
    float4 polynomial;
};

struct EhtPair
{
    uint2 shell_indices;
    uint block_index;
    float hscale;
};

struct EhtPairOutput
{
    float4 values;
    float4 polynomial_data;
};

[[vk::binding(0, 0)]] ConstantBuffer<EhtParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<EhtShell> shells;
[[vk::binding(2, 0)]] StructuredBuffer<EhtPair> pairs;
[[vk::binding(3, 0)]] RWStructuredBuffer<EhtPairOutput> pair_output;
[[vk::binding(4, 0)]] StructuredBuffer<float4> block_geometry;

float2 shell_polynomial(EhtShell shell, float distance, float radius_sum)
{
    let scaled_distance = max(distance / radius_sum, 0.0);
    let sqrt_argument = sqrt(scaled_distance);
    let linear_argument = scaled_distance;
    let quadratic_argument = distance * scaled_distance;
    var d_sqrt_argument_dr = 0.0;
    if (abs(sqrt_argument) > 1.0e-16)
    {
        d_sqrt_argument_dr = 0.5 / (radius_sum * sqrt_argument);
    }
    let d_linear_argument_dr = 1.0 / radius_sum;
    let d_quadratic_argument_dr = 2.0 * distance / radius_sum;
    let value = 1.0 + shell.polynomial.x * sqrt_argument + shell.polynomial.y * linear_argument +
                shell.polynomial.z * quadratic_argument;
    let derivative = shell.polynomial.x * d_sqrt_argument_dr + shell.polynomial.y * d_linear_argument_dr +
                     shell.polynomial.z * d_quadratic_argument_dr;
    return float2(value, derivative);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eht_shell_pair_main(uint3 global_id : SV_DispatchThreadID)
{
    let pair_index = global_id.x;
    if (pair_index >= params.pair_count)
    {
        return;
    }
    let pair = pairs[pair_index];
    let shell_a = shells[pair.shell_indices.x];
    let shell_b = shells[pair.shell_indices.y];
    let distance = block_geometry[pair.block_index].w;
    let hscale = pair.hscale;
    let radius_sum = max(shell_a.level_cn.w + shell_b.level_cn.w, 1.0e-12);
    let polynomial_a = shell_polynomial(shell_a, distance, radius_sum);
    let polynomial_b = shell_polynomial(shell_b, distance, radius_sum);
    let polynomial_product = polynomial_a.x * polynomial_b.x;
    let d_polynomial_product_dr = polynomial_a.y * polynomial_b.x + polynomial_a.x * polynomial_b.y;
    let level_a = shell_a.level_cn.x - shell_a.level_cn.y * shell_a.level_cn.z;
    let level_b = shell_b.level_cn.x - shell_b.level_cn.y * shell_b.level_cn.z;
    let average_level = 0.5 * (level_a + level_b);
    let scaled_polynomial = hscale * polynomial_product;
    pair_output[pair_index].values = float4(
        average_level * scaled_polynomial, average_level * hscale * d_polynomial_product_dr,
        -0.5 * shell_a.level_cn.y * scaled_polynomial, -0.5 * shell_b.level_cn.y * scaled_polynomial);
    pair_output[pair_index].polynomial_data =
        float4(polynomial_product, d_polynomial_product_dr, polynomial_a.x, polynomial_b.x);
}
