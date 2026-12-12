// dense_fock.rs::kfock_overlap_handoff_adjoint_for_compact_input:
// B = P*A + 0.5*P*diag(Lambda*diag(PS)) + 0.5*PS*diag(Lambda*diag(P)).
// Adjoint = (B+B^T)*(0.25*spin_scale*exchange_weight); scale is 0.125 for RKS.
struct Params
{
    uint n;
    uint rounding_mask;
    float scale;
    uint shell_count;
    uint4 response; // accumulate beta, atom count, gradient offset, sigma offset
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> density;
[[vk::binding(2, 0)]] StructuredBuffer<float2> density_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float2> product;
[[vk::binding(4, 0)]] StructuredBuffer<float4> onsite;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> adjoint;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> atoms;
[[vk::binding(8, 0)]] StructuredBuffer<uint4> shells;
[[vk::binding(9, 0)]] StructuredBuffer<float2> pairs;
[[vk::binding(10, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(11, 0)]] RWStructuredBuffer<float2> rows;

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
void gxtb_exchange_gamma_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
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
void gxtb_response_exchange_finish_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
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
    var value = mul_scalar(add_ds(destination(row, col), destination(col, row)), params.scale);
    if (params.response.x != 0u)
    {
        value = add_ds(adjoint[i], value);
    }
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

uint pair_index(uint high, uint low)
{
    return high * (high - 1u) / 2u + low;
}

// Contract both directed AO rectangles before discarding the spin products.
// Gamma weights P .* SPS and the two directed PS factors.
// BO weights only the latter with a factor of -4.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_molecular_exchange_radial_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let nat = params.response.y;
    let task_index = gid.x + gid.y * grid.x * 64u;
    let i = task_index / nat;
    let j = task_index % nat;
    if (i >= nat || j >= i)
    {
        return;
    }
    let left = atoms[i];
    let right = atoms[j];
    var total = float2(0.0);
    for (var a = left.x; a < left.x + left.y; a++)
    {
        let ra = shells[a].zw;
        for (var b = right.x; b < right.x + right.y; b++)
        {
            let rb = shells[b].zw;
            let slopes = pairs[a * params.shell_count + b];
            var direct = float2(0.0);
            var crossed = float2(0.0);
            for (var mu = ra.x; mu < ra.x + ra.y; mu++)
            {
                for (var nu = rb.x; nu < rb.x + rb.y; nu++)
                {
                    let mn = mu * params.n + nu;
                    let nm = nu * params.n + mu;
                    direct = add_ds(direct, add_ds(mul_ds(density[mn], product[mn]),
                                                   mul_ds(density[nm], product[nm])));
                    crossed = add_ds(crossed, mul_ds(density_overlap[mn], density_overlap[nm]));
                }
            }
            let gamma = mul_scalar(add_ds(direct, 2.0 * crossed), slopes.x);
            total = add_ds(total, add_ds(gamma, mul_scalar(crossed, -8.0 * slopes.y)));
        }
    }
    let index = pair_index(i, j);
    var value = mul_scalar(total, -params.scale);
    if (params.response.x != 0u)
    {
        value = add_ds(adjoint[index], value);
    }
    adjoint[index] = value;
    if (any((asuint(value) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (8u);
    }
}

float2 delta(uint i, uint j, uint axis)
{
    let base = 1u + params.response.y;
    let a = base + 2u * i;
    let b = base + 2u * j;
    return add_ds(float2(positions[a][axis], positions[a + 1u][axis]),
                 -float2(positions[b][axis], positions[b + 1u][axis]));
}

// Each atom owns its three gradient rows. The virial uses the same
// displacement and radial derivative once per unordered pair.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_molecular_exchange_rows_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let nat = params.response.y;
    let index = gid.x + gid.y * grid.x * 64u;
    if (index >= 3u * nat + 9u)
    {
        return;
    }
    var value = float2(0.0);
    if (index < 3u * nat)
    {
        let i = index / 3u;
        for (var j = 0u; j < nat; j++)
        {
            if (i != j)
            {
                let radial = adjoint[pair_index(max(i, j), min(i, j))];
                value = add_ds(value, mul_ds(radial, delta(i, j, index % 3u)));
            }
        }
        rows[params.response.z + index] = value;
    }
    else
    {
        let component = index - 3u * nat;
        for (var i = 1u; i < nat; i++)
        {
            for (var j = 0u; j < i; j++)
            {
                let g = mul_ds(adjoint[pair_index(i, j)], delta(i, j, component / 3u));
                value = add_ds(value, mul_ds(g, delta(i, j, component % 3u)));
            }
        }
        rows[params.response.w + component] = value;
    }
    if (any((asuint(value) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (8u);
    }
}
