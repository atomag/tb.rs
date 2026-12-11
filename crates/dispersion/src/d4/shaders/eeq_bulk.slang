// SPDX-License-Identifier: LGPL-3.0-or-later
// Resident 3D-periodic EEQ2019 charge solve and adjoint response in Slang.
// Compiled to WGSL via `slangc eeq_bulk.slang -target wgsl -o eeq_bulk.wgsl`.
// Source model: ref/multicharge/src/multicharge/model/eeq.f90 get_amat_3d.
//
// Operator: A = D + C^T W C + S^T W S, with
// - D: dense N x N f32 plane of the real-space Ewald image sums
//   sum_T [erfc(alpha r) - erfc(gamma_ij r)] / r plus the atomic diagonal;
// - C, S: cos/sin(G.r_i) structure-factor table over the half reciprocal
//   sphere, applied matrix-free in N x K work per product.
// Every pass over the plane or the table runs one workgroup per row with 64
// lanes and a groupshared reduction, so no thread walks a row serially.
// Solver: iterative refinement. The residual b - A x is accumulated in
// float-float; each correction is solved in f32 by Jacobi-preconditioned CG
// in the sum-zero subspace. Convergence is decided on the device; the host
// reads back the terminal control record only.

struct BulkParams
{
    uint4 counts;  // [n, k, zero_mask, sigma]
    float4 cell0;  // lattice vector a; w = |row a of the inverse cell|
    float4 cell1;  // lattice vector b; w = |row b of the inverse cell|
    float4 cell2;  // lattice vector c; w = |row c of the inverse cell|
    float4 ewald;  // [alpha, loop_radius, sum_G w_G, direct_radius]
    float4 solve;  // [total_charge, outer_relative, inner_relative, cn_cutoff]
};

struct Site
{
    float4 hi;  // fractional coordinate, multiple of 2^-12; w = 4/3 covalent radius
    float4 lo;  // fractional remainder; w = EEQ Gaussian radius
    float4 par; // chi, eta, kcnchi, 0
};

struct GVec
{
    float4 gw;  // G (Bohr^-1), half-sphere weight
    int4 hkl;   // integer reciprocal indices
};

struct State
{
    float4 x;   // q_hi, q_lo, z_hi, z_lo
    float4 cg;  // correction d, residual r, preconditioned residual, A p
    float4 rhs; // b_q, b_z, preconditioner 1/diag, capped EEQ CN
};

struct Control
{
    uint4 head;  // [outer_done, error, iterations, sweeps]: the terminal record
    uint4 sel;   // [mode (0 charges, 1 adjoint), inner_done, 0, 0]
    float4 norm; // [r.z, max|r|, inner_target, outer_target]
    float4 step; // [sum 1/diag, 0, 0, 0]
};

[[vk::binding(0, 0)]] ConstantBuffer<BulkParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<Site> sites;
[[vk::binding(2, 0)]] StructuredBuffer<GVec> gvecs;
// Real-space plane D; rebound to the f32 charge output and to the response output.
[[vk::binding(3, 0)]] RWStructuredBuffer<float> plane;
// Structure-factor table [g * n + i] = (cos, sin); rebound to the D4 result records.
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> table;
[[vk::binding(5, 0)]] RWStructuredBuffer<State> state;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> sf; // two records per G
[[vk::binding(7, 0)]] RWStructuredBuffer<Control> control;
// Compact solver operand: (p, 0) during CG, (x_hi, x_lo) during a residual.
[[vk::binding(8, 0)]] RWStructuredBuffer<float2> operand;

groupshared float4 part0[64];
groupshared float4 part1[64];
groupshared float4 part2[64];
groupshared float4 part3[64];
groupshared float4 shared0;
groupshared float4 shared1;
groupshared float4 shared2;
groupshared uint sharedStop;

static const float TWO_PI = 6.283185307179586f;
static const float TWO_OVER_SQRT_PI = 1.1283791670955126f;
static const float SQRT_PI = 1.772453850905516f;
static const float SQRT_2_OVER_PI = 0.7978845608028654f;
static const float EEQ_KCN = 7.5f;
static const float EEQ_REG = 1.0e-14f;
static const float EEQ_CN_MAX = 8.0f;
// log(1 + exp(-EEQ_CN_MAX)) and log(1 + exp(EEQ_CN_MAX)).
static const float CAP_SMALL = 3.3540637289566238e-4f;
static const float CAP_LIMIT = 8.000335406372896f;

bool isFinite1(float x)
{
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

// Opaque rounding point: the runtime-zero mask keeps the compiler from
// reassociating error-free transformations.
float rnd(float value, uint zero)
{
    return asfloat(asuint(value) ^ zero);
}

float2 twoSum(float a, float b, uint zero)
{
    float s = rnd(a + b, zero);
    float bb = rnd(s - a, zero);
    float e = rnd(rnd(a - rnd(s - bb, zero), zero) + rnd(b - bb, zero), zero);
    return float2(s, e);
}

float2 quickTwoSum(float a, float b, uint zero)
{
    float s = rnd(a + b, zero);
    return float2(s, rnd(b - rnd(s - a, zero), zero));
}

float2 split(float a, uint zero)
{
    float t = rnd(4097.0f * a, zero);
    float hi = rnd(t - rnd(t - a, zero), zero);
    return float2(hi, rnd(a - hi, zero));
}

float2 twoProd(float a, float b, uint zero)
{
    float p = rnd(a * b, zero);
    float2 sa = split(a, zero);
    float2 sb = split(b, zero);
    float e = rnd(rnd(sa.x * sb.x, zero) - p, zero);
    e = rnd(e + rnd(sa.x * sb.y, zero), zero);
    e = rnd(e + rnd(sa.y * sb.x, zero), zero);
    e = rnd(e + rnd(sa.y * sb.y, zero), zero);
    return float2(p, e);
}

float2 ddAdd(float2 a, float2 b, uint zero)
{
    float2 s = twoSum(a.x, b.x, zero);
    return quickTwoSum(s.x, rnd(s.y + rnd(a.y + b.y, zero), zero), zero);
}

float2 ddMul(float2 a, float b, uint zero)
{
    float2 p = twoProd(a.x, b, zero);
    return quickTwoSum(p.x, rnd(p.y + rnd(a.y * b, zero), zero), zero);
}

// Complementary error function, fractional error below 1.2e-7 for all x
// (Chebyshev fit, Numerical Recipes erfcc).
float erfcFit(float x)
{
    float z = abs(x);
    float t = 1.0f / (1.0f + 0.5f * z);
    float poly = -1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                 t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                 t * (-0.82215223f + t * 0.17087277f))))))));
    float ans = t * exp(-z * z + poly);
    return x >= 0.0f ? ans : 2.0f - ans;
}

float softplus(float x)
{
    return max(x, 0.0f) + log(1.0f + exp(-abs(x)));
}

// Smoothly capped CN: log(1 + e^8) - log(1 + e^(8 - cn)) in a form that keeps
// the correction terms small.
float cappedCn(float cn)
{
    return cn + CAP_SMALL - softplus(cn - EEQ_CN_MAX);
}

float3 fractionalDelta(Site a, Site b, uint zero)
{
    float3 coarse = asfloat(asuint(a.hi.xyz - b.hi.xyz) ^ uint3(zero, zero, zero));
    return coarse + (a.lo.xyz - b.lo.xyz);
}

float3 cartesian(float3 s)
{
    return params.cell0.xyz * s.x + params.cell1.xyz * s.y + params.cell2.xyz * s.z;
}

float2 solveX(State s, uint mode)
{
    return mode == 0u ? s.x.xy : s.x.zw;
}

float solveB(State s, uint mode)
{
    return mode == 0u ? s.rhs.x : s.rhs.y;
}

// ============================================================================
// Entry 1: structure-factor table, real-space plane row, EEQ CN and right-hand
// side for one atom per workgroup.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_setup(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint zero = params.counts.z;
    uint i = gid.x;
    uint lane = tid.x;
    if (i >= n)
        return;
    Site si = sites[i];

    for (uint g = lane; g < k; g += 64u)
    {
        float3 h = float3(gvecs[g].hkl.xyz);
        float coarse = dot(h, si.hi.xyz);
        coarse = coarse - floor(coarse + 0.5f);
        float fine = TWO_PI * dot(h, si.lo.xyz);
        float major = TWO_PI * coarse;
        float cm = cos(major);
        float sm = sin(major);
        float cf = cos(fine);
        float sfine = sin(fine);
        table[g * n + i] = float2(cm * cf - sm * sfine, sm * cf + cm * sfine);
    }

    float alpha = params.ewald.x;
    float loopRadius = params.ewald.y;
    float directRadius = params.ewald.w;
    float cnCutoff = params.solve.w;
    float loop2 = loopRadius * loopRadius;
    float3 reach = loopRadius * float3(params.cell0.w, params.cell1.w, params.cell2.w);
    float cnSum = 0.0f;
    for (uint j = lane; j < n; j += 64u)
    {
        Site sj = sites[j];
        float3 df = fractionalDelta(si, sj, zero);
        int3 lo = int3(ceil(-df - reach));
        int3 hi = int3(floor(-df + reach));
        float gamma = rsqrt(si.lo.w * si.lo.w + sj.lo.w * sj.lo.w);
        float rc = si.hi.w + sj.hi.w;
        float pairCut = min(2.2f * rc, cnCutoff);
        float sum = 0.0f;
        for (int a = lo.x; a <= hi.x; ++a)
        {
            for (int b = lo.y; b <= hi.y; ++b)
            {
                for (int c = lo.z; c <= hi.z; ++c)
                {
                    float3 v = cartesian(df + float3(float(a), float(b), float(c)));
                    float r2 = dot(v, v);
                    if (r2 > loop2 || r2 < 1.0e-8f)
                        continue;
                    float r = sqrt(r2);
                    if (r <= directRadius)
                        sum += (erfcFit(alpha * r) - erfcFit(gamma * r)) / r;
                    if (r <= pairCut)
                        cnSum += 0.5f * erfcFit(EEQ_KCN * (r - rc) / rc);
                }
            }
        }
        if (j == i)
        {
            sum += si.par.y + SQRT_2_OVER_PI / si.lo.w - TWO_OVER_SQRT_PI * alpha;
            shared0 = float4(sum, 0.0f, 0.0f, 0.0f);
        }
        plane[i * n + j] = sum;
    }
    part0[lane] = float4(cnSum, 0.0f, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float cn = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
            cn += part0[l].x;
        cn = cappedCn(cn);
        float diag = shared0.x + params.ewald.z;
        State s = state[i];
        s.cg = float4(0.0f);
        s.rhs = float4(-si.par.x + si.par.z * cn / sqrt(cn + EEQ_REG), 0.0f,
                       1.0f / max(diag, 0.1f), cn);
        state[i] = s;
        if (i == 0u)
        {
            Control ctl;
            ctl.head = uint4(0u);
            ctl.sel = uint4(0u, 1u, 0u, 0u);
            ctl.norm = float4(0.0f);
            ctl.step = float4(0.0f);
            control[0] = ctl;
        }
    }
}

// ============================================================================
// Entry 2: fold the converged f32 correction into the float-float solution.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_fold(uint3 id : SV_DispatchThreadID)
{
    uint n = params.counts.x;
    uint zero = params.counts.z;
    uint i = id.x;
    Control ctl = control[0];
    if (i >= n || ctl.head.x != 0u)
        return;
    State s = state[i];
    float2 x = ddAdd(solveX(s, ctl.sel.x), float2(s.cg.x, 0.0f), zero);
    if (ctl.sel.x == 0u)
        s.x.xy = x;
    else
        s.x.zw = x;
    s.cg.x = 0.0f;
    state[i] = s;
    operand[i] = x;
}

// ============================================================================
// Entry 3: float-float weighted structure factors of the current solution.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_sf_exact(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint zero = params.counts.z;
    uint g = gid.x;
    uint lane = tid.x;
    Control ctl = control[0];
    if (g >= k || ctl.head.x != 0u)
        return;
    float2 sc = float2(0.0f);
    float2 ss = float2(0.0f);
    for (uint i = lane; i < n; i += 64u)
    {
        float2 ph = table[g * n + i];
        float2 x = operand[i];
        sc = ddAdd(sc, ddMul(x, ph.x, zero), zero);
        ss = ddAdd(ss, ddMul(x, ph.y, zero), zero);
    }
    part0[lane] = float4(sc, ss);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        sc = float2(0.0f);
        ss = float2(0.0f);
        for (uint l = 0u; l < 64u; ++l)
        {
            sc = ddAdd(sc, part0[l].xy, zero);
            ss = ddAdd(ss, part0[l].zw, zero);
        }
        float w = gvecs[g].gw.w;
        sf[2u * g] = float4(ddMul(sc, w, zero), ddMul(ss, w, zero));
    }
}

// ============================================================================
// Entry 4: float-float residual R = b - A x, stored as (low, high) in cg.zw.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_residual(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint zero = params.counts.z;
    uint i = gid.x;
    uint lane = tid.x;
    Control ctl = control[0];
    if (i >= n || ctl.head.x != 0u)
        return;
    float2 acc = float2(0.0f);
    for (uint j = lane; j < n; j += 64u)
        acc = ddAdd(acc, ddMul(operand[j], -plane[i * n + j], zero), zero);
    for (uint g = lane; g < k; g += 64u)
    {
        float2 ph = table[g * n + i];
        float4 ws = sf[2u * g];
        acc = ddAdd(acc, ddMul(ws.xy, -ph.x, zero), zero);
        acc = ddAdd(acc, ddMul(ws.zw, -ph.y, zero), zero);
    }
    part0[lane] = float4(acc, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        State s = state[i];
        acc = float2(solveB(s, ctl.sel.x), 0.0f);
        for (uint l = 0u; l < 64u; ++l)
            acc = ddAdd(acc, part0[l].xy, zero);
        // The constraint multiplier is a constant O(1) component of R: keep
        // both words until bulk_start has removed the mean.
        s.cg.z = acc.y;
        s.cg.w = acc.x;
        state[i] = s;
    }
}

// ============================================================================
// Entry 5: one-workgroup sweep start. Projects the residual, tests the outer
// tolerance, restores the charge constraint and seeds the CG correction.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_start(uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint zero = params.counts.z;
    uint lane = tid.x;
    Control ctl = control[0];
    if (ctl.head.x != 0u)
        return;
    uint mode = ctl.sel.x;

    // Sums of the residual, the right-hand side, 1/diag and the solution.
    float2 sumR = float2(0.0f);
    float sumB = 0.0f;
    float sumD = 0.0f;
    float2 sumX = float2(0.0f);
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        sumR = ddAdd(sumR, s.cg.wz, zero);
        sumB += solveB(s, mode);
        sumD += s.rhs.z;
        sumX = ddAdd(sumX, solveX(s, mode), zero);
    }
    part0[lane] = float4(0.0f, sumB, sumD, 0.0f);
    part1[lane] = float4(sumX, sumR);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float3 total = float3(0.0f);
        float2 x = float2(0.0f);
        float2 r = float2(0.0f);
        for (uint l = 0u; l < 64u; ++l)
        {
            total += part0[l].xyz;
            x = ddAdd(x, part1[l].xy, zero);
            r = ddAdd(r, part1[l].zw, zero);
        }
        float target = mode == 0u ? params.solve.x : 0.0f;
        float shift = ((target - x.x) - x.y) / float(n);
        float scale = -1.0f / float(n);
        float high = rnd(r.x * scale, zero);
        // Mean of the residual to float-float accuracy: one Newton correction
        // of the rounded quotient.
        float2 back = ddAdd(r, ddMul(float2(high, 0.0f), float(n), zero), zero);
        shared0 = float4(0.0f, total.y / float(n), total.z, shift);
        shared2 = float4(high, (back.x + back.y) * scale, 0.0f, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float2 negMeanR = shared2.xy;
    float meanB = shared0.y;
    float shift = shared0.w;
    float sumT = 0.0f;
    float maxR = 0.0f;
    float maxB = 0.0f;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        float2 exact = ddAdd(s.cg.wz, negMeanR, zero);
        float r = exact.x + exact.y;
        float2 x = ddAdd(solveX(s, mode), float2(shift, 0.0f), zero);
        if (mode == 0u)
            s.x.xy = x;
        else
            s.x.zw = x;
        s.cg = float4(0.0f, r, 0.0f, 0.0f);
        state[i] = s;
        sumT += s.rhs.z * r;
        maxR = max(maxR, abs(r));
        maxB = max(maxB, abs(solveB(s, mode) - meanB));
    }
    part0[lane] = float4(sumT, maxR, maxB, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float t = 0.0f;
        float mr = 0.0f;
        float mb = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
        {
            t += part0[l].x;
            mr = max(mr, part0[l].y);
            mb = max(mb, part0[l].z);
        }
        shared1 = float4(t / shared0.z, mr, params.solve.y * mb, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float mu = shared1.x;
    float rz = 0.0f;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        float z = s.rhs.z * (s.cg.y - mu);
        operand[i] = float2(z, 0.0f);
        rz += (s.cg.y - mu) * z;
    }
    part0[lane] = float4(rz, 0.0f, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float total = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
            total += part0[l].x;
        float maxR = shared1.y;
        float outer = shared1.z;
        bool bad = !isFinite1(total) || !isFinite1(maxR) || total < 0.0f;
        bool done = maxR <= outer;
        ctl.head.x = (done || bad) ? 1u : 0u;
        ctl.head.y = bad ? 1u : ctl.head.y;
        ctl.head.w += done ? 0u : 1u;
        ctl.sel.y = (done || bad || total == 0.0f) ? 1u : 0u;
        ctl.norm = float4(total, maxR, max(params.solve.z * maxR, 0.5f * outer), outer);
        ctl.step = float4(shared0.z, 0.0f, 0.0f, 0.0f);
        control[0] = ctl;
    }
}

// ============================================================================
// Entry 6: weighted structure factors of the CG direction.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_sf(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint g = gid.x;
    uint lane = tid.x;
    Control ctl = control[0];
    if (g >= k || ctl.head.x != 0u || ctl.sel.y != 0u)
        return;
    float2 acc = float2(0.0f);
    for (uint i = lane; i < n; i += 64u)
        acc += table[g * n + i] * operand[i].x;
    part0[lane] = float4(acc, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        acc = float2(0.0f);
        for (uint l = 0u; l < 64u; ++l)
            acc += part0[l].xy;
        sf[2u * g] = float4(gvecs[g].gw.w * acc, 0.0f, 0.0f);
    }
}

// ============================================================================
// Entry 7: A p = D p + C^T (W C p) + S^T (W S p).
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_matvec(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint i = gid.x;
    uint lane = tid.x;
    Control ctl = control[0];
    if (i >= n || ctl.head.x != 0u || ctl.sel.y != 0u)
        return;
    float ap = 0.0f;
    for (uint j = lane; j < n; j += 64u)
        ap += plane[i * n + j] * operand[j].x;
    for (uint g = lane; g < k; g += 64u)
        ap += dot(table[g * n + i], sf[2u * g].xy);
    part0[lane] = float4(ap, 0.0f, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        ap = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
            ap += part0[l].x;
        state[i].cg.w = ap;
    }
}

// ============================================================================
// Entry 8: one-workgroup CG update in the sum-zero subspace.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_step(uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint lane = tid.x;
    Control ctl = control[0];
    if (ctl.head.x != 0u || ctl.sel.y != 0u)
        return;

    float pap = 0.0f;
    float sumAp = 0.0f;
    for (uint i = lane; i < n; i += 64u)
    {
        float ap = state[i].cg.w;
        pap += operand[i].x * ap;
        sumAp += ap;
    }
    part0[lane] = float4(pap, sumAp, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float2 total = float2(0.0f);
        for (uint l = 0u; l < 64u; ++l)
            total += part0[l].xy;
        bool bad = !isFinite1(total.x) || total.x <= 0.0f;
        sharedStop = bad ? 1u : 0u;
        shared0 = float4(bad ? 0.0f : ctl.norm.x / total.x, total.y / float(n), 0.0f, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float alpha = shared0.x;
    float meanAp = shared0.y;
    float sumR = 0.0f;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        s.cg.x += alpha * operand[i].x;
        s.cg.y -= alpha * (s.cg.w - meanAp);
        state[i] = s;
        sumR += s.cg.y;
    }
    part0[lane] = float4(sumR, 0.0f, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float total = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
            total += part0[l].x;
        shared0 = float4(total / float(n), 0.0f, 0.0f, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    // Rounding in the update leaves a constant component; remove it so the
    // residual stays in the sum-zero subspace the tolerance is measured in.
    float meanR = shared0.x;
    float sumT = 0.0f;
    float maxR = 0.0f;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        s.cg.y -= meanR;
        state[i] = s;
        sumT += s.rhs.z * s.cg.y;
        maxR = max(maxR, abs(s.cg.y));
    }
    part0[lane] = float4(sumT, maxR, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float t = 0.0f;
        float mr = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
        {
            t += part0[l].x;
            mr = max(mr, part0[l].y);
        }
        shared1 = float4(t / ctl.step.x, mr, 0.0f, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float mu = shared1.x;
    float rz = 0.0f;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        float w = s.cg.y - mu;
        rz += w * s.rhs.z * w;
    }
    part0[lane] = float4(rz, 0.0f, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float total = 0.0f;
        for (uint l = 0u; l < 64u; ++l)
            total += part0[l].x;
        float maxR = shared1.y;
        bool bad = sharedStop != 0u || !isFinite1(total) || !isFinite1(maxR) || total < 0.0f;
        bool done = maxR <= ctl.norm.z || total == 0.0f;
        shared0 = float4(bad ? 0.0f : total / ctl.norm.x, 0.0f, 0.0f, 0.0f);
        ctl.head.x = bad ? 1u : 0u;
        ctl.head.y = bad ? 2u : ctl.head.y;
        ctl.head.z += 1u;
        ctl.sel.y = (done || bad) ? 1u : 0u;
        ctl.norm.x = total;
        ctl.norm.y = maxR;
        control[0] = ctl;
    }
    GroupMemoryBarrierWithGroupSync();

    float beta = shared0.x;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        operand[i] = float2(s.rhs.z * (s.cg.y - mu) + beta * operand[i].x, 0.0f);
    }
}

// ============================================================================
// Entry 9: f32 charges for the dispersion pass (plane slot bound to them).
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_export(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.counts.x)
        return;
    State s = state[i];
    plane[i] = s.x.x + s.x.y;
}

// ============================================================================
// Entry 10: import dE/dq from the D4 high/low result records (table slot
// bound to them; 32 f32 per record, dE/dq at f32 offset 28) and arm the
// adjoint solve.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_import(uint3 id : SV_DispatchThreadID)
{
    uint n = params.counts.x;
    uint i = id.x;
    if (i >= n)
        return;
    float high = table[16u * (2u + i) + 14u].x;
    float low = table[16u * (2u + n + i) + 14u].x;
    State s = state[i];
    s.rhs.y = high + low;
    s.cg = float4(0.0f);
    state[i] = s;
    if (i == 0u)
    {
        Control ctl = control[0];
        ctl.head = uint4(0u, ctl.head.y, 0u, 0u);
        ctl.sel = uint4(1u, 1u, 0u, 0u);
        control[0] = ctl;
    }
}

// ============================================================================
// Entry 11: structure factors of the charges and of the adjoint.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_sf_response(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint g = gid.x;
    uint lane = tid.x;
    if (g >= k)
        return;
    float4 acc = float4(0.0f);
    for (uint i = lane; i < n; i += 64u)
    {
        float2 ph = table[g * n + i];
        float4 x = state[i].x;
        acc += float4(ph * (x.x + x.y), ph * (x.z + x.w));
    }
    part0[lane] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        acc = float4(0.0f);
        for (uint l = 0u; l < 64u; ++l)
            acc += part0[l];
        sf[2u * g + 1u] = acc;
    }
}

// ============================================================================
// Entry 12: charge-response gradient and virial rows for one atom per
// workgroup (plane slot bound to the 16-f32 response records).
// dE = z^T (db - dA q): CN chain of the right-hand side, real-space image
// derivatives and reciprocal structure-factor derivatives.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_response(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint zero = params.counts.z;
    bool sigma = params.counts.w != 0u;
    uint i = gid.x;
    uint lane = tid.x;
    if (i >= n)
        return;
    Site si = sites[i];
    State st = state[i];
    float qi = st.x.x + st.x.y;
    float zi = st.x.z + st.x.w;
    float cni = st.rhs.w;
    float wi = zi * si.par.z * (0.5f * cni + EEQ_REG) / pow(cni + EEQ_REG, 1.5f) *
               (1.0f - exp(cni - CAP_LIMIT));

    float alpha = params.ewald.x;
    float loopRadius = params.ewald.y;
    float directRadius = params.ewald.w;
    float cnCutoff = params.solve.w;
    float loop2 = loopRadius * loopRadius;
    float3 reach = loopRadius * float3(params.cell0.w, params.cell1.w, params.cell2.w);
    float3 grad = float3(0.0f);
    float3 s0 = float3(0.0f);
    float3 s1 = float3(0.0f);
    float3 s2 = float3(0.0f);

    for (uint j = lane; j < n; j += 64u)
    {
        Site sj = sites[j];
        State tj = state[j];
        float qj = tj.x.x + tj.x.y;
        float zj = tj.x.z + tj.x.w;
        float weight = -(zi * qj + zj * qi);
        float3 df = fractionalDelta(si, sj, zero);
        int3 lo = int3(ceil(-df - reach));
        int3 hi = int3(floor(-df + reach));
        float gamma = rsqrt(si.lo.w * si.lo.w + sj.lo.w * sj.lo.w);
        float rc = si.hi.w + sj.hi.w;
        float pairCut = min(2.2f * rc, cnCutoff);
        float cnj = tj.rhs.w;
        for (int a = lo.x; a <= hi.x; ++a)
        {
            for (int b = lo.y; b <= hi.y; ++b)
            {
                for (int c = lo.z; c <= hi.z; ++c)
                {
                    float3 v = cartesian(df + float3(float(a), float(b), float(c)));
                    float r2 = dot(v, v);
                    if (r2 > loop2 || r2 < 1.0e-8f)
                        continue;
                    float r = sqrt(r2);
                    float radial = 0.0f;
                    if (r <= directRadius)
                    {
                        float ar = alpha * r;
                        float gr = gamma * r;
                        float value = (erfcFit(ar) - erfcFit(gr)) / r;
                        radial = weight * (TWO_OVER_SQRT_PI * (gamma * exp(-gr * gr) - alpha * exp(-ar * ar)) - value) / r2;
                    }
                    if (r <= pairCut)
                    {
                        float wj = zj * sj.par.z * (0.5f * cnj + EEQ_REG) / pow(cnj + EEQ_REG, 1.5f) *
                                   (1.0f - exp(cnj - CAP_LIMIT));
                        float arg = EEQ_KCN * (r - rc) / rc;
                        radial += (wi + wj) * (-EEQ_KCN / (SQRT_PI * rc)) * exp(-arg * arg) / r;
                    }
                    float3 dv = radial * v;
                    if (j != i)
                        grad += dv;
                    if (sigma)
                    {
                        s0 += 0.5f * dv.x * v;
                        s1 += 0.5f * dv.y * v;
                        s2 += 0.5f * dv.z * v;
                    }
                }
            }
        }
    }

    float invTwoAlpha2 = 0.5f / (alpha * alpha);
    for (uint g = lane; g < k; g += 64u)
    {
        float4 gw = gvecs[g].gw;
        float2 ph = table[g * n + i];
        float4 s = sf[2u * g + 1u];
        float coef = gw.w * ((zi * s.x + qi * s.z) * ph.y - (zi * s.y + qi * s.w) * ph.x);
        grad += coef * gw.xyz;
        if (sigma)
        {
            float rho = gw.w * zi * (ph.x * s.x + ph.y * s.y);
            float scale = rho * (2.0f / dot(gw.xyz, gw.xyz) + invTwoAlpha2);
            s0 -= scale * gw.x * gw.xyz - float3(rho, 0.0f, 0.0f);
            s1 -= scale * gw.y * gw.xyz - float3(0.0f, rho, 0.0f);
            s2 -= scale * gw.z * gw.xyz - float3(0.0f, 0.0f, rho);
        }
    }

    part0[lane] = float4(grad, 0.0f);
    part1[lane] = float4(s0, 0.0f);
    part2[lane] = float4(s1, 0.0f);
    part3[lane] = float4(s2, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float4 t0 = float4(0.0f);
        float4 t1 = float4(0.0f);
        float4 t2 = float4(0.0f);
        float4 t3 = float4(0.0f);
        for (uint l = 0u; l < 64u; ++l)
        {
            t0 += part0[l];
            t1 += part1[l];
            t2 += part2[l];
            t3 += part3[l];
        }
        uint base = 16u * i;
        for (uint c = 0u; c < 3u; ++c)
        {
            plane[base + c] = t0[c];
            plane[base + 4u + c] = t1[c];
            plane[base + 8u + c] = t2[c];
            plane[base + 12u + c] = t3[c];
        }
        plane[base + 3u] = 0.0f;
        plane[base + 7u] = 0.0f;
        plane[base + 11u] = 0.0f;
        plane[base + 15u] = 0.0f;
    }
}
