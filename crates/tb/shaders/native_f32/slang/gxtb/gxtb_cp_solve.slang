// SPDX-License-Identifier: LGPL-3.0-or-later
// One independent, diagonally preconditioned CG solve per workgroup.
// The operator is row major. RHS and workspace vectors are column major.
#include "common/intrinsics.slang"

struct Params { uint n; uint iterations; float tolerance; uint rounding_mask; };
struct State { float2 residual; float2 direction; float2 product; };

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> matrix_a;
[[vk::binding(2, 0)]] StructuredBuffer<float2> rhs;
[[vk::binding(3, 0)]] RWStructuredBuffer<State> work;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> solution;

groupshared float2 partial[64];

float rounded(float x) { return asfloat(asuint(x) ^ params.rounding_mask); }

float2 two_sum(float a, float b)
{
    let s = rounded(a + b);
    let p = rounded(s - a);
    return float2(s, rounded(rounded(a - rounded(s - p)) + rounded(b - p)));
}

float2 add(float2 a, float2 b)
{
    let s = two_sum(a.x, b.x);
    return two_sum(s.x, rounded(rounded(s.y + a.y) + b.y));
}

float2 mul(float2 a, float2 b)
{
    let p = rounded(a.x * b.x);
    // Split the factors explicitly: WGSL fma may round before adding.
    let ah = asfloat(asuint(a.x) & 0xfffff000u);
    let bh = asfloat(asuint(b.x) & 0xfffff000u);
    let al = rounded(a.x - ah);
    let bl = rounded(b.x - bh);
    var e = rounded(rounded(ah * bh) - p);
    e = rounded(e + rounded(ah * bl));
    e = rounded(e + rounded(al * bh));
    e = rounded(e + rounded(al * bl));
    return two_sum(p, rounded(e + rounded(a.x * b.y + a.y * b.x)));
}

float2 quotient(float2 a, float2 b)
{
    let q = rounded(a.x / b.x);
    let r = add(a, -mul(float2(q, 0.0), b));
    return two_sum(q, rounded(r.x / b.x));
}

float2 reduce_sum(uint lane, float2 v)
{
    partial[lane] = v;
    for (uint d = 32; d > 0; d >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < d) partial[lane] = add(partial[lane], partial[lane + d]);
    }
    before_uniform_load();
    return uniform_load(partial[0]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_cp_solve_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let n = params.n;
    let base = group.x * n;
    float2 sum = float2(0.0);
    for (uint i = lane; i < n; i += 64)
    {
        let r = rhs[base + i];
        let z = quotient(r, matrix_a[i * n + i]);
        work[base + i].residual = r;
        work[base + i].direction = z;
        solution[base + i] = float2(0.0);
        sum = add(sum, mul(r, z));
    }
    storage_barrier();
    float2 rz = reduce_sum(lane, sum);
    for (uint iter = 0; iter < params.iterations; ++iter)
    {
        if (rz.x <= 0.0) break;
        sum = float2(0.0);
        for (uint i = lane; i < n; i += 64)
        {
            float2 ap = float2(0.0);
            for (uint j = 0; j < n; ++j)
                ap = add(ap, mul(matrix_a[i * n + j], work[base + j].direction));
            work[base + i].product = ap;
            sum = add(sum, mul(ap, work[base + i].direction));
        }
        storage_barrier();
        let curvature = reduce_sum(lane, sum);
        if (curvature.x <= 0.0) break;
        let alpha = quotient(rz, curvature);
        sum = float2(0.0);
        for (uint i = lane; i < n; i += 64)
        {
            let k = base + i;
            solution[k] = add(solution[k], mul(alpha, work[k].direction));
            let r = add(work[k].residual, -mul(alpha, work[k].product));
            work[k].residual = r;
            sum = add(sum, mul(r, quotient(r, matrix_a[i * n + i])));
        }
        storage_barrier();
        let next_rz = reduce_sum(lane, sum);
        if (next_rz.x <= params.tolerance * params.tolerance) break;
        let beta = quotient(next_rz, rz);
        rz = next_rz;
        for (uint i = lane; i < n; i += 64)
        {
            let k = base + i;
            let z = quotient(work[k].residual, matrix_a[i * n + i]);
            work[k].direction = add(z, mul(beta, work[k].direction));
        }
        storage_barrier();
    }
    // A normalized float-float never has zero high and unit low.
    // Report invalid preconditioners through the existing readback.
    if (group.x == 0)
        for (uint row = lane; row < n; row += 64)
            if (!(matrix_a[row * n + row].x > 0.0))
                solution[row] = float2(0.0, 1.0);
}

// Assembly shares the solver's arithmetic and bindings. The two inputs
// are transition features and their linear responses.
// Each 8x8 tile reuses both input strips across eight contractions.
groupshared float2 left_tile[64];
groupshared float2 right_tile[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_cp_assemble_main(uint3 id : SV_DispatchThreadID, uint3 tid : SV_GroupThreadID)
{
    let n = params.n;
    let width = params.iterations;
    let row = id.y;
    let col = id.x;
    let slot = tid.y * 8 + tid.x;
    float2 v = float2(0.0);
    for (uint k = 0; k < width; k += 8)
    {
        left_tile[slot] = row < n && k + tid.x < width ?
            matrix_a[row * width + k + tid.x] : float2(0.0);
        right_tile[slot] = col < n && k + tid.y < width ?
            rhs[col * width + k + tid.y] : float2(0.0);
        GroupMemoryBarrierWithGroupSync();
        for (uint j = 0; j < 8; ++j)
            v = add(v, mul(left_tile[tid.y * 8 + j], right_tile[j * 8 + tid.x]));
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < n && col < n)
        // For Cartesian relaxation the left panel is the negative
        // mixed derivative already resident as the solver RHS.
        solution[row * n + col] = params.tolerance < 0.0 ? -v :
            (row == col ? add(v, float2(1.0, 0.0)) : v);
}

// C and S C are stored in consecutive spin blocks. A transition is
// (spin, i, j, factor) with i occupied and j virtual.
[[vk::binding(5, 0)]] StructuredBuffer<uint> offsets;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_cp_metric_main(uint3 id : SV_DispatchThreadID)
{
    let nao = params.n;
    let area = nao * nao;
    if (id.x >= area) return;
    let base = id.y * area;
    let slot = base + id.x;
    solution[slot] = matrix_a[slot];
    float2 v = float2(0.0);
    for (uint k = 0; k < nao; ++k)
        v = add(v, mul(rhs[(id.x / nao) * nao + k], matrix_a[base + k * nao + id.x % nao]));
    solution[params.iterations * area + slot] = v;
}

float2 orbital_product(uint a, uint b, uint i, uint j)
{
    return add(mul(matrix_a[a+i],matrix_a[b+j]),mul(matrix_a[a+j],matrix_a[b+i]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_cp_transition_main(uint3 id : SV_DispatchThreadID)
{
    let nao = params.n;
    let area = nao * nao;
    if (id.x >= area) return;
    let spin = offsets[1+3*id.y];
    let i = offsets[2+3*id.y];
    let j = offsets[3+3*id.y];
    let a = spin * area + (id.x / nao) * nao;
    let b = spin * area + (id.x % nao) * nao;
    let sc = offsets[0] * area;
    let base = id.y * params.iterations + 3 * spin * area + id.x;
    let f = rhs[id.y];
    solution[base] = mul(f,orbital_product(a,b,i,j));
    solution[base+area] = mul(f,orbital_product(a,b+sc,i,j));
    solution[base+2*area] = mul(f * 0.5,orbital_product(a+sc,b+sc,i,j));
}

// Apply a sparse feature map to every transition. In the projection
// pass source and destination occupy disjoint regions of the same row.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_cp_sparse_main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.n) return;
    let base = id.y * params.iterations;
    let start = offsets[0];
    float2 v = float2(0.0);
    for (uint k = offsets[id.x+1]; k < offsets[id.x+2]; ++k)
    {
        let col = base + offsets[params.n+2+k];
        let x = start == 0 ? matrix_a[col] : solution[col];
        v = add(v,mul(x,rhs[k]));
    }
    solution[base+start+id.x] = v;
}
