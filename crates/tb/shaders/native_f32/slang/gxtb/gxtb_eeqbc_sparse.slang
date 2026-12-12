// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common/intrinsics.slang"
// Finite EEQBC2025, multicharge/eeqbc2025.rs::bicgstab_solve.
// One workgroup owns the recurrence. A lane owns the same rows at every step.
// Only the input to a matrix product crosses lanes in storage.
struct Params
{
    uint4 counts; // atoms, rounding mask, transpose, reserved
};
struct State
{
    float4 descriptor;
    float4 chain;
    float4 solve;
    float4 adjoints;
};
struct VectorRow
{
    float2 x;
    float2 r;
    float2 shadow;
    float2 p;
    float2 v;
    float2 t;
    float2 source;
    float2 inv;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> rows;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> direction;
[[vk::binding(3, 0)]] RWStructuredBuffer<VectorRow> work;
[[vk::binding(4, 0)]] RWStructuredBuffer<State> states;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;

groupshared float4 partials[64];
groupshared uint failed;

bool finite(float x)
{
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

float pround(float x)
{
    return asfloat(asuint(x) ^ params.counts.y);
}
#include "common/periodic_twofold.slang"

// The 1e-12 recurrence target requires two words. WGSL permits an unfused
// fma, so split each significand into two 12-bit parts for the product error.
float2 product(float2 a, float2 b)
{
    let hi = pround(a.x * b.x);
    let ah = asfloat((asuint(a.x) + 0x800u) & 0xfffff000u);
    let bh = asfloat((asuint(b.x) + 0x800u) & 0xfffff000u);
    let al = pround(a.x - ah);
    let bl = pround(b.x - bh);
    let e = pround(pround(pround(ah * bh) - hi) + pround(ah * bl));
    let lo = pround(pround(e + pround(al * bh)) + pround(al * bl));
    return psum(hi, pround(pround(lo + a.x * b.y) + a.y * b.x));
}

float2 ratio(float2 a, float2 b)
{
    let q = pround(a.x / b.x);
    let error = padd(a, -product(float2(q, 0.0), b));
    return psum(q, (error.x + error.y) / b.x);
}

float4 accumulate(float4 a, float2 b, float2 c)
{
    return float4(padd(a.xy, b), padd(a.zw, c));
}

// A uniform result keeps every convergence decision and barrier collective.
float4 reduce_pair(uint lane, float4 local)
{
    partials[lane] = local;
    for (var stride = 32u; stride != 0u; stride >>= 1u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride)
        {
            let other = partials[lane + stride];
            partials[lane] = accumulate(partials[lane], other.xy, other.zw);
        }
    }
    before_uniform_load();
    return uniform_load(partials[0]);
}

float2 apply_row(uint i, uint n)
{
    let base = i * n;
    let header = rows[base];
    var sum = product(float2(header.y, 0.0), work[i].source);
    for (var k = 1u; k <= uint(header.x); k++)
    {
        let edge = rows[base + k];
        sum = padd(sum, product(float2(edge.y, 0.0), work[uint(edge.x)].source));
    }
    return sum;
}

float2 rhs(uint i, bool unit, bool adjoint)
{
    if (unit) return float2(1.0, 0.0);
    return float2(adjoint ? states[i].solve.y : states[i].solve.x, 0.0);
}

bool bicgstab(uint lane, uint n, bool unit, bool adjoint)
{
    let one = float2(1.0, 0.0);
    var local = float4(0.0);
    for (var i = lane; i < n; i += 64u)
    {
        let b = rhs(i, unit, adjoint);
        let d = rows[i * n].y;
        work[i].inv = abs(d) > 1.0e-14 ? ratio(one, float2(d, 0.0)) : one;
        work[i].x = float2(0.0);
        work[i].r = b;
        work[i].shadow = b;
        local.xy = padd(local.xy, product(b, b));
    }
    let initial = reduce_pair(lane, local).xy;
    if (!finite(initial.x)) return false;
    let target = 1.0e-24 * max(initial.x, 1.0);
    if (initial.x <= target) return true;
    var rho = initial;
    var beta = float2(0.0);
    var omega = one;
    var fresh = true;
    for (var iteration = 0u; iteration < 200u; iteration++)
    {
        if (!finite(rho.x) || abs(rho.x) <= 1.0e-30) return false;
        for (var i = lane; i < n; i += 64u)
        {
            var p = work[i].r;
            if (!fresh)
                p = padd(p, product(beta, padd(work[i].p, -product(omega, work[i].v))));
            work[i].p = p;
            work[i].source = product(work[i].inv, p);
        }
        storage_barrier();
        local = float4(0.0);
        for (var i = lane; i < n; i += 64u)
        {
            let v = apply_row(i, n);
            work[i].v = v;
            local.xy = padd(local.xy, product(work[i].shadow, v));
        }
        storage_barrier();
        let denominator = reduce_pair(lane, local).xy;
        if (!finite(denominator.x) || abs(denominator.x) <= 1.0e-30) return false;
        let alpha = ratio(rho, denominator);
        local = float4(0.0);
        for (var i = lane; i < n; i += 64u)
        {
            let s = padd(work[i].r, -product(alpha, work[i].v));
            work[i].x = padd(work[i].x, product(alpha, work[i].source));
            work[i].r = s;
            work[i].source = product(work[i].inv, s);
            local.xy = padd(local.xy, product(s, s));
        }
        var norm2 = reduce_pair(lane, local).x;
        if (norm2 > target)
        {
            storage_barrier();
            local = float4(0.0);
            for (var i = lane; i < n; i += 64u)
            {
                let t = apply_row(i, n);
                work[i].t = t;
                local = accumulate(local, product(t, work[i].r), product(t, t));
            }
            storage_barrier();
            let dots = reduce_pair(lane, local);
            if (!finite(dots.z) || dots.z <= 1.0e-30) return false;
            omega = ratio(dots.xy, dots.zw);
            if (!finite(omega.x)) return false;
            local = float4(0.0);
            for (var i = lane; i < n; i += 64u)
            {
                let r = padd(work[i].r, -product(omega, work[i].t));
                work[i].x = padd(work[i].x, product(omega, work[i].source));
                work[i].r = r;
                local = accumulate(local, product(r, r), product(work[i].shadow, r));
            }
            let next = reduce_pair(lane, local);
            norm2 = next.x;
            if (norm2 > target)
            {
                if (abs(omega.x) <= 1.0e-30) return false;
                beta = product(ratio(next.zw, rho), ratio(alpha, omega));
                rho = next.zw;
                fresh = false;
            }
        }
        if (!finite(norm2)) return false;
        if (norm2 <= target || iteration == 199u)
        {
            // Recursive residuals can drift. Accept only the original operator.
            // Continue from its residual within the same iteration budget.
            for (var i = lane; i < n; i += 64u) work[i].source = work[i].x;
            storage_barrier();
            local = float4(0.0);
            for (var i = lane; i < n; i += 64u)
            {
                let r = padd(rhs(i, unit, adjoint), -apply_row(i, n));
                work[i].r = r;
                work[i].shadow = r;
                local.xy = padd(local.xy, product(r, r));
            }
            storage_barrier();
            rho = reduce_pair(lane, local).xy;
            if (!finite(rho.x)) return false;
            if (rho.x <= target) return true;
            fresh = true;
        }
    }
    return false;
}

float published(uint i, bool adjoint)
{
    return adjoint ? states[i].solve.w : states[i].solve.z;
}

// Use the same componentwise and absolute tests as molecular_residual in LU.
// The final row tests the total charge (zero for the transpose).
void certify(uint i, uint n, bool adjoint)
{
    let b = rhs(i, false, adjoint).x;
    var gap = float2(b, 0.0);
    var norm = 0.0;
    if (i == n)
    {
        for (var j = 0u; j < n; j++)
        {
            let x = published(j, adjoint);
            gap = padd(gap, float2(-x, 0.0));
            norm += abs(x);
        }
    }
    else
    {
        let base = i * n;
        let count = uint(rows[base].x);
        for (var k = 0u; k <= count; k++)
        {
            let edge = rows[base + k];
            let j = k == 0u ? i : uint(edge.x);
            let term = product(float2(edge.y, 0.0), float2(published(j, adjoint), 0.0));
            gap = padd(gap, -term);
            norm += abs(term.x);
        }
        let lambda = published(n, adjoint);
        gap = padd(gap, float2(-lambda, 0.0));
        norm += abs(lambda);
    }
    let delta = abs(gap.x + gap.y);
    let error = max(delta / (norm + abs(b) + 1.0e-20), delta / (1.0 + abs(b)));
    if (adjoint) states[i].adjoints.w = error;
    else states[i].adjoints.z = error;
    if (!finite(delta) || !finite(norm) || !finite(error) || error > 4.0e-5)
        status[0].or (32u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eeqbc_sparse_solve_main(uint lane : SV_GroupIndex)
{
    let n = params.counts.x;
    let adjoint = params.counts.z != 0u;
    if (lane == 0u)
    {
        uint r, d, w, s, stride;
        rows.GetDimensions(r, stride);
        direction.GetDimensions(d, stride);
        work.GetDimensions(w, stride);
        states.GetDimensions(s, stride);
        if (n == 0u || n > r / max(n, 1u) || n >= d || n > w || n >= s)
            status[0].or (1u);
        failed = status[0].load();
    }
    before_uniform_load();
    if (uniform_load(failed) != 0u) return;

    // M is symmetric. Keep v = M^-1 1 across all adjoints of this geometry.
    for (var solve_index = adjoint ? 1u : 0u; solve_index < 2u; solve_index++)
    {
        if (!bicgstab(lane, n, solve_index == 0u, adjoint))
        {
            if (lane == 0u) status[0].or (16u);
            return;
        }
        if (solve_index == 0u)
        {
            for (var i = lane; i < n; i += 64u) direction[i] = work[i].x;
        }
    }
    var local = float4(0.0);
    if (lane == 0u)
    {
        local.xy = -rhs(n, false, adjoint);
        if (adjoint) local.zw = direction[n];
    }
    for (var i = lane; i < n; i += 64u)
    {
        local.xy = padd(local.xy, work[i].x);
        if (!adjoint) local.zw = padd(local.zw, direction[i]);
    }
    let sums = reduce_pair(lane, local);
    if (!finite(sums.x) || !finite(sums.z) || abs(sums.z) <= 1.0e-15)
    {
        if (lane == 0u) status[0].or (16u);
        return;
    }
    let lambda = ratio(sums.xy, sums.zw);
    if (lane == 0u)
    {
        if (!adjoint) direction[n] = sums.zw;
        if (adjoint) states[n].solve.w = lambda.x;
        else states[n].solve.z = lambda.x;
    }
    for (var i = lane; i < n; i += 64u)
    {
        let value = padd(work[i].x, -product(lambda, direction[i]));
        if (adjoint) states[i].solve.w = value.x;
        else states[i].solve.z = value.x;
    }
    storage_barrier();
    for (var i = lane; i <= n; i += 64u) certify(i, n, adjoint);
}
