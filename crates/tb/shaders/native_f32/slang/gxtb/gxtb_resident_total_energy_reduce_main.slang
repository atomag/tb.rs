// Device-resident electronic-energy reduction for the canonical g-xTB SCF
// graph.  Tr(P H0) is accumulated with an error-free product residual in two
// stages (element groups, then one group) and combined with shell, exchange,
// and externally produced compensated f32 terms.

struct EnergyParams
{
    uint n;
    uint shell_count;
    uint extra_count;
    uint reserved0;
};

struct ScfControl
{
    uint4 flags;
    uint4 latch;
    float4 energy;
    float4 diagnostics;
};

struct CompensatedF32
{
    float hi;
    float lo;
};

[[vk::binding(0, 0)]] ConstantBuffer<EnergyParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<ScfControl> control;
[[vk::binding(2, 0)]] StructuredBuffer<float> density;
[[vk::binding(3, 0)]] StructuredBuffer<float> h0;
[[vk::binding(4, 0)]] StructuredBuffer<float2> potential_energy;
[[vk::binding(5, 0)]] StructuredBuffer<float> exchange_energy;
[[vk::binding(6, 0)]] StructuredBuffer<float2> extra_energy;
[[vk::binding(7, 0)]] RWStructuredBuffer<float2> total_energy;
[[vk::binding(8, 0)]] StructuredBuffer<float> density_beta;
// One compensated Tr(P H0) partial per element group.
[[vk::binding(9, 0)]] RWStructuredBuffer<float2> partials;

uint exchange_energy_length()
{
    uint count, stride;
    exchange_energy.GetDimensions(count, stride);
    return count;
}

uint partials_length()
{
    uint count, stride;
    partials.GetDimensions(count, stride);
    return count;
}

static const uint ELEMENTS_PER_GROUP = 4096u;

groupshared float partial_hi[256];
groupshared float partial_lo[256];

CompensatedF32 make_ds(float hi, float lo)
{
    CompensatedF32 result = (CompensatedF32)0;
    result.hi = hi;
    result.lo = lo;
    return result;
}

// The zero uniform preserves TwoSum rounding boundaries under Metal fast-math.
// Same transform as gxtb_kfock_energy_pair_main; Ogita/Rump/Oishi 10.1137/030601818.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.reserved0);
}

CompensatedF32 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return make_ds(sum, rounded(a_error + b_error));
}

CompensatedF32 add_ds(CompensatedF32 lhs, CompensatedF32 rhs)
{
    let sum = two_sum(lhs.hi, rhs.hi);
    return two_sum(sum.hi, rounded(rounded(sum.lo + lhs.lo) + rhs.lo));
}

CompensatedF32 add_scalar(CompensatedF32 value, float scalar)
{
    return add_ds(value, make_ds(scalar, 0.0));
}

CompensatedF32 add_product(CompensatedF32 value, float lhs, float rhs)
{
    let product = rounded(lhs * rhs);
    let product_error = fma(lhs, rhs, -product);
    return add_ds(value, make_ds(product, product_error));
}

// Stage 1: every group owns ELEMENTS_PER_GROUP contiguous AO-square entries.

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_total_energy_partial_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                             uint3 local : SV_GroupThreadID)
{
    if (control[0].flags.x == 0u)
    {
        return;
    }
    let lane = local.x;
    let linear_value = group.y * grid.x + group.x;
    let square = params.n * params.n;
    let has_beta = (params.extra_count >> 8u) != 0u;
    let first = linear_value * ELEMENTS_PER_GROUP;
    var local_sum = make_ds(0.0, 0.0);
    for (var offset = lane; offset < ELEMENTS_PER_GROUP; offset += 256u)
    {
        let index = first + offset;
        if (index >= square)
        {
            break;
        }
        let h0_value = h0[index];
        local_sum = add_product(local_sum, density[index], h0_value);
        if (has_beta)
        {
            local_sum = add_product(local_sum, density_beta[index], h0_value);
        }
    }
    partial_hi[lane] = local_sum.hi;
    partial_lo[lane] = local_sum.lo;
    GroupMemoryBarrierWithGroupSync();

    var stride = 128u;
    while (true)
    {
        if (stride == 0u)
        {
            break;
        }
        if (lane < stride)
        {
            let combined = add_ds(make_ds(partial_hi[lane], partial_lo[lane]),
                                  make_ds(partial_hi[lane + stride], partial_lo[lane + stride]));
            partial_hi[lane] = combined.hi;
            partial_lo[lane] = combined.lo;
        }
        GroupMemoryBarrierWithGroupSync();
        stride = stride / 2u;
    }
    if (lane == 0u && linear_value < partials_length())
    {
        partials[linear_value] = float2(partial_hi[0], partial_lo[0]);
    }
}

// Stage 2: one group folds the partials and the scalar energy terms.

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_total_energy_reduce_main(uint3 local : SV_GroupThreadID)
{
    if (control[0].flags.x == 0u)
    {
        return;
    }
    let lane = local.x;
    let square = params.n * params.n;
    let extra_count = params.extra_count & 0xffu;
    let group_count = (square + ELEMENTS_PER_GROUP - 1u) / ELEMENTS_PER_GROUP;
    var local_sum = make_ds(0.0, 0.0);
    for (var group = lane; group < group_count; group += 256u)
    {
        let partial = partials[group];
        local_sum = add_ds(local_sum, make_ds(partial.x, partial.y));
    }
    // gxtb_resident_potential_energy_reduce_main writes one partial per
    // (256-shell target, 256-shell source) block pair.
    let potential_blocks = (params.shell_count + 255u) / 256u;
    let potential_count = max(potential_blocks * potential_blocks, 1u);
    for (var block = lane; block < potential_count; block += 256u)
    {
        let partial = potential_energy[block];
        local_sum = add_ds(local_sum, make_ds(partial.x, partial.y));
    }
    if (lane == 0u)
    {
        var exchange_low = 0.0;
        if (exchange_energy_length() > 1u)
        {
            exchange_low = exchange_energy[1];
        }
        local_sum = add_ds(local_sum, make_ds(exchange_energy[0], exchange_low));
        var extra = 0u;
        while (true)
        {
            if (extra >= extra_count)
            {
                break;
            }
            local_sum = add_ds(local_sum, make_ds(extra_energy[extra].x, extra_energy[extra].y));
            extra = extra + 1u;
        }
    }
    partial_hi[lane] = local_sum.hi;
    partial_lo[lane] = local_sum.lo;
    GroupMemoryBarrierWithGroupSync();

    var stride = 128u;
    while (true)
    {
        if (stride == 0u)
        {
            break;
        }
        if (lane < stride)
        {
            let combined = add_ds(make_ds(partial_hi[lane], partial_lo[lane]),
                                  make_ds(partial_hi[lane + stride], partial_lo[lane + stride]));
            partial_hi[lane] = combined.hi;
            partial_lo[lane] = combined.lo;
        }
        GroupMemoryBarrierWithGroupSync();
        stride = stride / 2u;
    }
    if (lane == 0u)
    {
        total_energy[0] = float2(partial_hi[0], partial_lo[0]);
    }
}
