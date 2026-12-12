// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common/intrinsics.slang"
// Pivoted resident LU and normal/transpose RHS solves for EEQBC response.
// Row-major PA=LU. Encode copy, pivot/update for k=0..n, then two solve passes.
// Separate RHS passes prevent concurrent component stores to a shared vec4.
// Every pivot is selected on device; host encodes the known extent only.
// Pivot is one 64-lane workgroup; the Schur update is a 2D parallel dispatch.
// General nonsymmetric matrices are supported so the transpose contract is tested.
// Explicit KKT mode validates A=[B,1;1^T,0]. For either solve, subtracting
// c from every atomic RHS and restoring c to the multiplier is exact:
// A*[0,...,0,c]^T = [c,...,c,0]^T, also for A^T. This removes the large
// common RHS before cancellation-prone triangular solves; original A/b and
// their residual thresholds remain unchanged.
struct Params
{
    uint4 counts;
    float4 values;
}; // n,k,transpose,flags (1 preserve primal, 2 molecular)
// Absolute pivot floor, residual tolerance, relative pivot floor, KKT gauge mode (0/1).
struct State
{
    float4 descriptor;
    float4 chain;
    float4 solve;
    float4 adjoints;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> matrix_value;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> factors;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> pivots;
[[vk::binding(4, 0)]] RWStructuredBuffer<State> states;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint factors_length()
{
    uint count, stride;
    factors.GetDimensions(count, stride);
    return count;
}

uint matrix_value_length()
{
    uint count, stride;
    matrix_value.GetDimensions(count, stride);
    return count;
}

uint pivots_length()
{
    uint count, stride;
    pivots.GetDimensions(count, stride);
    return count;
}

uint states_length()
{
    uint count, stride;
    states.GetDimensions(count, stride);
    return count;
}

groupshared float maxima[64];
groupshared uint indices[64];
groupshared uint chosen;
groupshared float scratch[64];

// The solve pass always has pivot index zero. Use it as a runtime rounding mask.
float pround(float value)
{
    return asfloat(asuint(value) ^ params.counts.y);
}
#include "common/periodic_twofold.slang"

bool finite(float x)
{
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool valid()
{
    let n = params.counts.x;
    return n > 0u && n <= states_length() && n <= pivots_length() && n <= matrix_value_length() / n &&
           n <= factors_length() / n && params.values.x > 0.0 && params.values.y > 0.0 &&
           finite(params.values.x) && finite(params.values.y) &&
           (params.values.w == 0.0 || (params.values.w == 1.0 && n >= 2u));
}

float solution(uint i, bool transpose)
{
    if (transpose)
    {
        return states[i].solve.w;
    }
    return states[i].solve.z;
}

void write_solution(uint i, bool transpose, float x)
{
    if (transpose)
    {
        states[i].solve.w = x;
    }
    else
    {
        states[i].solve.z = x;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_lu_copy_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    if (!valid())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    let i = gid.x + gid.y * grid.x * 64u;
    if (i >= n * n)
    {
        return;
    }
    let value = matrix_value[i];
    if (!finite(value))
    {
        status[0].or (4u);
    }
    factors[i] = value;
    if (i < n)
    {
        pivots[i] = i;
        if ((params.counts.w & 1u) == 0u)
        {
            states[i].solve.z = 0.0;
        }
        states[i].solve.w = 0.0;
        if (params.values.w == 1.0)
        {
            if (i + 1u < n)
            {
                if (matrix_value[i * n + n - 1u] != 1.0 || matrix_value[(n - 1u) * n + i] != 1.0)
                {
                    status[0].or (2u);
                }
            }
            else if (matrix_value[n * n - 1u] != 0.0)
            {
                status[0].or (2u);
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_lu_pivot_main(uint lane : SV_GroupIndex)
{
    if (!valid())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    let k = params.counts.y;
    if (k >= n)
    {
        status[0].or (1u);
        return;
    }
    var maximum = -1.0;
    var selected = k;
    for (var row = k + lane; row < n; row += 64u)
    {
        let a = abs(factors[row * n + k]);
        if (a > maximum)
        {
            maximum = a;
            selected = row;
        }
    }
    maxima[lane] = maximum;
    indices[lane] = selected;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            let other = lane + stride;
            if (maxima[other] > maxima[lane] ||
                (maxima[other] == maxima[lane] && indices[other] < indices[lane]))
            {
                maxima[lane] = maxima[other];
                indices[lane] = indices[other];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        chosen = indices[0];
        pivots[k] = chosen;
        var column_scale = 0.0;
        for (var row = 0u; row < n; row += 1u)
        {
            column_scale = max(column_scale, abs(matrix_value[row * n + k]));
        }
        if (!finite(maxima[0]) || maxima[0] <= max(params.values.x, params.values.z * column_scale))
        {
            status[0].or (16u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (status[0].load() == 0u)
    {
        for (var col = lane; col < n; col += 64u)
        {
            let a = factors[k * n + col];
            factors[k * n + col] = factors[chosen * n + col];
            factors[chosen * n + col] = a;
        }
    }
    storage_barrier();
    GroupMemoryBarrierWithGroupSync();
    if (status[0].load() == 0u)
    {
        let pivot = factors[k * n + k];
        for (var row = k + 1u + lane; row < n; row += 64u)
        {
            factors[row * n + k] /= pivot;
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_response_lu_update_main(uint3 gid : SV_DispatchThreadID)
{
    if (!valid())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    let k = params.counts.y;
    let offset = (params.counts.w & 2u) != 0u ? k + 1u : 0u;
    let col = gid.x + offset;
    let row = gid.y + offset;
    if (col >= n || row >= n || col <= k || row <= k || status[0].load() != 0u)
    {
        return;
    }
    let index = row * n + col;
    factors[index] -= factors[row * n + k] * factors[k * n + col];
}

void solve_factors(uint lane, uint n, bool transpose, bool correction)
{
    var rhs_gauge = 0.0;
    if (params.values.w == 1.0)
    {
        rhs_gauge = correction ? states[0].adjoints.y : select(transpose, states[0].solve.y, states[0].solve.x);
    }
    for (var row = lane; row < n; row += 64u)
    {
        var b = correction ? states[row].adjoints.y : select(transpose, states[row].solve.y, states[row].solve.x);
        if (params.values.w == 1.0 && row + 1u < n)
        {
            b -= rhs_gauge;
        }
        write_solution(row, transpose, b);
    }
    storage_barrier();
    GroupMemoryBarrierWithGroupSync();
    if (!transpose && lane == 0u)
    {
        for (var k = 0u; k < n; k += 1u)
        {
            let p = pivots[k];
            if (p >= n)
            {
                status[0].or (1u);
                continue;
            }
            let b = solution(k, false);
            write_solution(k, false, solution(p, false));
            write_solution(p, false, b);
        }
    }
    storage_barrier();
    GroupMemoryBarrierWithGroupSync();
    // Forward L or U^T solve. Reductions and storage barriers are unconditional.
    for (var row = 0u; row < n; row += 1u)
    {
        var sum = 0.0;
        var error = 0.0;
        for (var col = lane; col < row; col += 64u)
        {
            let coefficient = select(transpose, factors[col * n + row], factors[row * n + col]);
            let value = coefficient * solution(col, transpose) - error;
            let next = sum + value;
            error = (next - sum) - value;
            sum = next;
        }
        scratch[lane] = sum - error;
        GroupMemoryBarrierWithGroupSync();
        for (var stride = 32u; stride > 0u; stride /= 2u)
        {
            if (lane < stride)
            {
                scratch[lane] += scratch[lane + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u)
        {
            let diag = select(transpose, factors[row * n + row], 1.0);
            write_solution(row, transpose, (solution(row, transpose) - scratch[0]) / diag);
        }
        storage_barrier();
        GroupMemoryBarrierWithGroupSync();
    }
    // Backward U or L^T solve.
    for (var step = 0u; step < n; step += 1u)
    {
        let row = n - 1u - step;
        var sum = 0.0;
        var error = 0.0;
        for (var col = row + 1u + lane; col < n; col += 64u)
        {
            let coefficient = select(transpose, factors[col * n + row], factors[row * n + col]);
            let value = coefficient * solution(col, transpose) - error;
            let next = sum + value;
            error = (next - sum) - value;
            sum = next;
        }
        scratch[lane] = sum - error;
        GroupMemoryBarrierWithGroupSync();
        for (var stride = 32u; stride > 0u; stride /= 2u)
        {
            if (lane < stride)
            {
                scratch[lane] += scratch[lane + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u)
        {
            let diag = select(transpose, 1.0, factors[row * n + row]);
            write_solution(row, transpose, (solution(row, transpose) - scratch[0]) / diag);
        }
        storage_barrier();
        GroupMemoryBarrierWithGroupSync();
    }
    if (transpose && lane == 0u)
    {
        for (var step = 0u; step < n; step += 1u)
        {
            let k = n - 1u - step;
            let p = pivots[k];
            if (p >= n)
            {
                continue;
            }
            let b = solution(k, true);
            write_solution(k, true, solution(p, true));
            write_solution(p, true, b);
        }
    }
    storage_barrier();
    GroupMemoryBarrierWithGroupSync();
    if (params.values.w == 1.0 && lane == 0u)
    {
        write_solution(n - 1u, transpose, solution(n - 1u, transpose) + rhs_gauge);
    }
    storage_barrier();
    GroupMemoryBarrierWithGroupSync();
}

// Use the original matrix for both residuals. The adjoint fields are
// available until the geometry reverse pass starts.
float2 molecular_residual(uint row, uint n, bool transpose)
{
    let b = select(transpose, states[row].solve.y, states[row].solve.x);
    var gap = float2(b, 0.0);
    var norm = 0.0;
    for (var col = 0u; col < n; col++)
    {
        let a = select(transpose, matrix_value[col * n + row], matrix_value[row * n + col]);
        let x = solution(col, transpose);
        let high = pround(a * x);
        gap = padd(gap, -float2(high, fma(a, x, -high)));
        norm += abs(high);
    }
    let delta = gap.x + gap.y;
    return float2(delta, max(abs(delta) / (norm + abs(b) + 1.0e-20), abs(delta) / (1.0 + abs(b))));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_lu_solve_main(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (!valid())
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    let transpose = params.counts.z == 1u;
    if (group.x >= 1u) return;
    solve_factors(lane, n, transpose, false);
    if ((params.counts.w & 2u) != 0u)
    {
        // One correction with the same factors suffices to remove first-order
        // factorization error for well-conditioned systems. Keep the original
        // acceptance test for the final solution in both directions.
        var needs_correction = 0u;
        for (var row = lane; row < n; row += 64u)
        {
            let residual = molecular_residual(row, n, transpose);
            let x = solution(row, transpose);
            states[row].adjoints.xy = float2(x, residual.x);
            if (transpose) states[row].adjoints.w = residual.y;
            else states[row].adjoints.z = residual.y;
            if (!finite(residual.y) || !finite(x)) status[0].or (32u);
            if (residual.y > min(params.values.y, 1.1920928955078125e-7)) needs_correction = 1u;
        }
        indices[lane] = needs_correction;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u)
        {
            var any_row = 0u;
            for (var i = 0u; i < 64u; i++) any_row |= indices[i];
            chosen = any_row;
        }
        before_uniform_load();
        if (uniform_load(chosen) == 0u) return;
        // Only a correction reads the residual RHS across lanes.
        storage_barrier();
        solve_factors(lane, n, transpose, true);
        for (var row = lane; row < n; row += 64u)
            write_solution(row, transpose, states[row].adjoints.x + solution(row, transpose));
        storage_barrier();
        for (var row = lane; row < n; row += 64u)
        {
            let residual = molecular_residual(row, n, transpose).y;
            if (transpose) states[row].adjoints.w = residual;
            else states[row].adjoints.z = residual;
            if (!finite(residual) || !finite(solution(row, transpose)) || residual > params.values.y)
                status[0].or (32u);
        }
        return;
    }
    for (var row = lane; row < n; row += 64u)
    {
        var sum = 0.0;
        var error = 0.0;
        var norm = 0.0;
        for (var col = 0u; col < n; col += 1u)
        {
            let a = select(transpose, matrix_value[col * n + row], matrix_value[row * n + col]);
            let value = a * solution(col, transpose);
            let y = value - error;
            let t = sum + y;
            error = (t - sum) - y;
            sum = t;
            norm += abs(value);
        }
        let b = select(transpose, states[row].solve.y, states[row].solve.x);
        let absolute_residual = abs(sum - error - b);
        let residual =
            max(absolute_residual / (norm + abs(b) + 1.0e-20), absolute_residual / (1.0 + abs(b)));
        if (transpose)
        {
            states[row].adjoints.w = residual;
        }
        else
        {
            states[row].adjoints.z = residual;
        }
        if (!finite(residual) || !finite(solution(row, transpose)) || residual > params.values.y)
        {
            status[0].or (32u);
        }
    }
}
