typedef float2 Float2Array3[3];
struct Cell
{
    uint4 dims;
    float4 rows[12];
};

[[vk::binding(0, 0)]] ConstantBuffer<Cell> cell;
[[vk::binding(1, 0)]] StructuredBuffer<float2> trial;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> failure;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> packed;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> generation;

float pround(float value)
{
    return asfloat(asuint(value) ^ cell.dims.w);
}
#include "common/periodic_twofold.slang"

float2 central(float2 value)
{
    let relative = padd(value, float2(-1.0, 0.0));
    if (abs(relative.x) < 1.0e-14)
    {
        return relative;
    }
    if (value.x < -1.0e-14 || relative.x > 1.0e-14)
    {
        let remainder = padd(psum(value.x, -trunc(value.x)), float2(value.y, 0.0));
        var reduced = padd(remainder, float2(-floor(remainder.x), 0.0));
        if (reduced.x < 0.0 || (reduced.x == 0.0 && reduced.y < 0.0))
        {
            reduced = padd(reduced, float2(1.0, 0.0));
        }
        return reduced;
    }
    return value;
}

float2 row_product(uint offset, Float2Array3 values)
{
    var result = float2(0.0);
    for (var axis = 0u; axis < 3u; axis++)
    {
        result =
            padd(result, pmul(float2(cell.rows[offset][axis], cell.rows[offset + 1u][axis]), values[axis]));
    }
    return result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_trial_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let atom = id.x + id.y * grid.x * 64u;
    if (atom >= cell.dims.x)
    {
        return;
    }
    if (atom == 0u)
    {
        generation[0]++;
        if (generation[0] == 0u)
        {
            status[0].or (16u);
        }
    }
    if (failure[0].load() != 0u)
    {
        status[0].or (16u);
        return;
    }
    if (status[0].load() != 0u)
    {
        return;
    }
    float2 positions[3] = {};
    float2 fractional[3] = {};
    for (var axis = 0u; axis < 3u; axis++)
    {
        positions[axis] = trial[(3u * atom + axis) * cell.dims.y];
    }
    for (var axis = 0u; axis < 3u; axis++)
    {
        fractional[axis] = central(row_product(2u * axis, positions));
    }
    var high = float4(0.0);
    var low = float4(0.0);
    for (var axis = 0u; axis < 3u; axis++)
    {
        let point = row_product(6u + 2u * axis, fractional);
        if (any((asuint(point) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
        {
            status[0].or (4u);
            return;
        }
        high[axis] = point.x;
        low[axis] = point.y;
    }
    let first = 1u + cell.dims.x + 2u * atom;
    packed[first] = high;
    packed[first + 1u] = low;
}

[[vk::binding(6, 0)]] StructuredBuffer<uint> result_status;
[[vk::binding(7, 0)]] StructuredBuffer<uint> result_generation;

uint trial_length()
{
    uint count, stride;
    trial.GetDimensions(count, stride);
    return count;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_trial_certificate_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let row = id.x + id.y * grid.x * 64u;
    if (row >= trial_length())
    {
        return;
    }
    if (row == 0u)
    {
        if (result_generation[0] != generation[0])
        {
            failure[0].or (16u);
        }
        if (result_status[0] != 1u ||
            (result_status[1] | result_status[2] | result_status[3] | result_status[4]) != 0u)
        {
            failure[0].or (1u);
        }
        if (any(trial[0] != float2(1.0, 0.0)))
        {
            failure[0].or (2u);
        }
    }
    if (any((asuint(trial[row]) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        failure[0].or (4u);
    }
}
