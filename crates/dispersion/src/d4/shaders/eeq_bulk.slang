// SPDX-License-Identifier: LGPL-3.0-or-later
// Resident periodic EEQ2019 charge solve and adjoint response in Slang.
// Run `cargo xtask shaders generate` to update the WGSL module.
// Source model: ref/multicharge/src/multicharge/model/eeq.f90 get_amat_3d.
//
// Operator: A = D + C^T W C + S^T W S, with
// - D: packed lower triangle of 8x8 tiles. Partial cells include the
//   integrated reciprocal sum in D. Only bulk cells need C and S.
// - C, S: cos/sin(G.r_i) applied matrix-free in N x K work per product.
// Solver: iterative refinement. The residual b - A x is accumulated in
// float-float; each correction is solved in f32 by Jacobi-preconditioned CG
// in the sum-zero subspace. Convergence is decided on the device; the host
// reads back the terminal control record only.

struct BulkParams
{
    uint4 boundary; // periodic dimension, slab modes, tile count, CG steps per group
    uint4 counts;  // [n, k, zero_mask, sigma]
    float4 cell0;  // lattice vector a; w = |row a of the inverse cell|
    float4 cell1;  // lattice vector b; w = |row b of the inverse cell|
    float4 cell2;  // lattice vector c; w = |row c of the inverse cell|
    float4 ewald;  // [alpha, loop_radius, sum_G w_G, direct_radius]
    float4 dual0;
    float4 dual1;
    float4 dual2;
    float4 solve;  // [total_charge, outer_relative, inner_relative, cn_cutoff]
};

struct Site
{
    float4 position;   // Same wrapped position as D4, w = 4/3 covalent radius
    float4 fractional; // Dual basis applied to position, w = EEQ Gaussian radius
    float4 par; // chi, eta, kcnchi, 0
};

struct GVec
{
    float4 gw;  // G (Bohr^-1), bulk weight or slab |G|
    int4 hkl;   // integer reciprocal indices
};

struct State
{
    float4 x;   // q_hi, q_lo, z_hi, z_lo
    float4 cg;  // correction d, residual r, preconditioned residual, A p
    float4 rhs; // b_q, b_z, preconditioner 1/diag, capped EEQ CN or db/dCN
};

struct Control
{
    uint4 head;  // [done, error, current steps, charge sweeps or final charge steps]
    uint4 sel;   // [mode (0 charges, 1 adjoint), inner_done, zero_adjoint, 0]
    float4 norm; // [r.z, max|r|, inner_target, outer_target]
    float4 step; // [sum 1/diag, 0, 0, 0]
};

[[vk::binding(0, 0)]] ConstantBuffer<BulkParams> params;
[[vk::binding(1, 0)]] RWStructuredBuffer<Site> sites;
[[vk::binding(2, 0)]] StructuredBuffer<GVec> gvecs;
// Real-space plane D; rebound to the f32 charge output and to the response output.
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> plane;
// Structure-factor table [g * n + i] = (cos, sin); rebound to the D4 result records.
[[vk::binding(4, 0)]] RWStructuredBuffer<float> table;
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

// Numerical Recipes erfcc fit for exp(exponent+z²) erfc(z).
// The fit error excludes f32 evaluation and rounding.
float erfcPositive(float z, float exponent)
{
    if (z == 0.0f) return exp(exponent);
    float t = 1.0f / (1.0f + 0.5f * z);
    float poly = -1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                 t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                 t * (-0.82215223f + t * 0.17087277f))))))));
    return t*exp(exponent+poly);
}

float erfcFit(float x)
{
    float ans = erfcPositive(abs(x),-x*x);
    return x >= 0.0f ? ans : 2.0f - ans;
}

// The fourth-order remainder relative to x is at most x^4/120.
float expMinusOne(float x)
{
    if (x < 0.03125f)
        return x * (-1.0f + x * (0.5f + x * (-1.0f/6.0f + x/24.0f)));
    return exp(-x)-1.0f;
}

float softplus(float x)
{
    return max(x, 0.0f) + log(1.0f + exp(-abs(x)));
}

// Smoothly capped CN: log(1 + e^8) - log(1 + e^(8 - cn)) in a form that keeps
// the correction terms small.
float cappedCn(float cn)
{
    // At low CN a rounded log(1+x) can dominate the square-root RHS.
    if (cn < 1.0f) {
        float delta = -expMinusOne(cn);
        float small = exp(-EEQ_CN_MAX);
        float x = small*delta/((1.0f-delta)*(1.0f+small));
        return cn-x*(1.0f-0.5f*x);
    }
    return min(CAP_LIMIT, cn + CAP_SMALL - softplus(cn - EEQ_CN_MAX));
}

float3 cartesian(float3 s)
{
    return params.cell0.xyz * s.x + params.cell1.xyz * s.y + params.cell2.xyz * s.z;
}

// Only active lattice columns generate images. Open coordinates are distances
// along the orthonormal columns supplied by the cell plan.
void imageBox(float3 df, float3 reach, out int3 lo, out int3 hi)
{
    lo = int3(ceil(-df-reach));
    hi = int3(floor(-df+reach));
    for (uint axis = params.boundary.x; axis < 3u; ++axis) {
        lo[axis] = 0;
        hi[axis] = 0;
    }
}

// Each tile in the lower triangle stores eight contiguous rows. Both
// orientations of a pair read the same coefficient, including in CG.
uint pairIndex(uint i, uint j)
{
    uint a = max(i,j);
    uint b = min(i,j);
    uint row = a / 8u;
    return 64u * (row*(row+1u)/2u + b/8u) + 8u*(a%8u) + b%8u;
}

float2 loadPair(uint index)
{
    return float2(table[2u*index], table[2u*index+1u]);
}

void storePair(uint index, float2 value)
{
    table[2u*index] = value.x;
    table[2u*index+1u] = value.y;
}

struct MixedPair
{
    // Chain: axial gradient, radial factor, axial strain.
    // Slab: Cartesian gradient and in-plane strain in an orthonormal frame.
    float3 grad;
    float3 tangent;
};

float3 tangentProducts(float u, float v)
{
    return float3(u*u, u*v, v*v);
}

// Ein(x) = gamma_E + log(x) + E1(x). Below one the alternating
// series error is <= 1/(11*11!). Above one use A&S 5.1.56.
float ein(float x)
{
    if (x < 1.0f) {
        float a = 0.0f;
        for (int k = 10; k > 0; --k)
            a = (1.0f/float(k) - a)*x/float(k);
        return a;
    }
    float result = 0.5772156649015329f + log(x);
    if (x >= 16.0f) return result; // E1(x) <= exp(-16)/16
    float p = (((x+8.5733287401f)*x+18.0590169730f)*x+8.6347608925f)*x+0.2677737343f;
    float q = (((x+9.5733223454f)*x+25.6329561486f)*x+21.0996530827f)*x+3.9584969228f;
    return result + exp(-x)*p/(x*q);
}

// The chain split leaves only the neutral zero mode. Its value is
// -Ein(alpha² rho²)/L. Its axial strain derivative is minus the value.
float chainZero(float3 df, out MixedPair pair)
{
    float rho2 = dot(df.yz,df.yz);
    float alpha = params.ewald.x;
    float x = alpha*alpha*rho2;
    float value = -0.5f*params.ewald.z*ein(x);
    float slope = rho2 > 0.0f ? expMinusOne(x)/rho2 : -alpha*alpha;
    pair.grad = float3(0.0f, params.ewald.z*slope, -value);
    pair.tangent = float3(0.0f);
    return value;
}

// Integrate the slab Gaussian analytically. For p=|G|/(2 alpha),
// y=alpha |z| the two terms are exp(±2py) erfc(p±y).
// Use the same exponent -p²-y² so neither term can overflow.
float slabKernel(float3 df, float3 a, float3 b, out MixedPair pair)
{
    float alpha = params.ewald.x;
    float pref = params.ewald.z;
    float z = abs(df.z);
    float y = alpha*z;
    float erfY = y < 0.03125f ? TWO_OVER_SQRT_PI*y*(1.0f+y*y*(-1.0f/3.0f+0.1f*y*y)) : 1.0f-erfcFit(y);
    float2 scalar = float2(pref*(-expMinusOne(y*y)/alpha - SQRT_PI*z*erfY),0.0f);
    pair.grad = -pref*SQRT_PI*sign(df.z)*erfY*params.cell2.xyz;
    pair.tangent = float3(0.0f);
    for (uint j = 0u; j < params.boundary.y; ++j) {
        GVec mode = gvecs[j];
        float3 g = mode.gw.xyz;
        float norm = mode.gw.w;
        float p = norm/(2.0f*alpha);
        float gaussianExponent = -p*p-y*y;
        float plus = erfcPositive(p+y,gaussianExponent);
        float minus = p >= y ? erfcPositive(p-y,gaussianExponent)
                             : 2.0f*exp(-norm*z)-erfcPositive(y-p,gaussianExponent);
        // The half lattice includes both signs of G.
        float value = pref*SQRT_PI*(plus+minus)/norm;
        float dz = pref*SQRT_PI*(plus-minus);
        float reciprocal = (value-z*dz+2.0f*pref*exp(gaussianExponent)/alpha)/(norm*norm);
        float phase = dot(float2(mode.hkl.xy),df.xy);
        phase = TWO_PI*(phase-floor(phase+0.5f));
        float cosine = cos(phase);
        scalar = ddAdd(scalar,float2(cosine*value,0.0f),params.counts.z);
        pair.grad += cosine*sign(df.z)*dz*params.cell2.xyz - sin(phase)*value*g;
        pair.tangent += cosine*reciprocal*tangentProducts(dot(g,a),dot(g,b));
    }
    float potential = scalar.x + scalar.y;
    pair.tangent -= float3(potential,0.0f,potential);
    return potential;
}

float2 solveX(State s, uint mode)
{
    return mode == 0u ? s.x.xy : s.x.zw;
}

float solveB(State s, uint mode)
{
    return mode == 0u ? s.rhs.x : s.rhs.y;
}

// A workgroup owns one 8x8 tile. Cyclic distances up to half the
// block count cover every unordered tile once. Each tile emits one
// CN partial sum per endpoint. The first fold reduces the tile sums.
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_setup(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint blocks = params.boundary.z;
    uint x = gid.x;
    uint y = (x+gid.y)%blocks;
    if (2u*gid.y == blocks && x > y) return;
    uint row = max(x,y);
    uint col = min(x,y);
    uint lane = tid.x;
    uint i = row*8u + lane/8u;
    uint j = col*8u + lane%8u;
    uint zero = params.counts.z;
    uint d = params.boundary.x;
    float cn = 0.0f;
    if (i < n && i >= j) {
        Site si = sites[i];
        Site sj = sites[j];
        float3 df = si.fractional.xyz-sj.fractional.xyz;
        float3 dr = si.position.xyz-sj.position.xyz;
        float alpha = params.ewald.x;
        float directRadius = params.ewald.w;
        float gamma = rsqrt(si.fractional.w*si.fractional.w + sj.fractional.w*sj.fractional.w);
        float rc = si.position.w+sj.position.w;
        float pairCut = min(2.2f*rc,params.solve.w);
        float radius = max(directRadius,pairCut);
        float3 reach = radius*float3(params.cell0.w,params.cell1.w,params.cell2.w);
        int3 lo,hi;
        imageBox(df,reach,lo,hi);
        float3 axis = normalize(params.cell0.xyz);
        float3 second = cross(params.cell2.xyz,axis);
        MixedPair pair = (MixedPair)0;
        float2 sum = float2(0.0f);
        if (d == 1u) sum.x = chainZero(df,pair);
        if (d == 2u) sum.x = slabKernel(df,axis,second,pair);
        for (int a = lo.x; a <= hi.x; ++a)
        for (int b = lo.y; b <= hi.y; ++b)
        for (int c = lo.z; c <= hi.z; ++c)
        {
            float3 v = dr+cartesian(float3(float(a),float(b),float(c)));
            float r2 = dot(v,v);
            if (r2 > radius*radius || r2 < 1.0e-12f) continue;
            float r = sqrt(r2);
            if (r <= directRadius) {
                float ar = alpha*r;
                float gr = gamma*r;
                // At gr >= alpha*R, the narrower Gaussian is already
                // below the direct truncation level for a periodic cell.
                bool narrow = d == 0u || d == 3u || gr < alpha*directRadius;
                float value = (erfcFit(ar)-(narrow ? erfcFit(gr) : 0.0f))/r;
                sum = ddAdd(sum,float2(value,0.0f),zero);
                if (d == 1u || d == 2u) {
                    float shortSlope = narrow ? gamma*exp(-gr*gr) : 0.0f;
                    float slope = (TWO_OVER_SQRT_PI*(shortSlope-alpha*exp(-ar*ar))-value)/r2;
                    float u = dot(v,axis);
                    if (d == 1u)
                        pair.grad += slope*float3(u,1.0f,u*u);
                    else {
                        pair.grad += slope*v;
                        pair.tangent += slope*tangentProducts(u,dot(v,second));
                    }
                }
            }
            if (r <= pairCut)
                cn += 0.5f*erfcFit(EEQ_KCN*(r-rc)/rc);
        }
        if (j == i) {
            sum = ddAdd(sum,float2(si.par.y+SQRT_2_OVER_PI/si.fractional.w-TWO_OVER_SQRT_PI*alpha,0.0f),zero);
        }
        uint index = pairIndex(i,j);
        plane[index] = asuint(sum.x+sum.y);
        if (d == 1u || d == 2u) {
            uint start = index*(3u*d);
            for (uint m = 0u; m < 3u; ++m) {
                table[start+m] = pair.grad[m];
                if (d == 2u) table[start+3u+m] = pair.tangent[m];
            }
        }
    }
    if (row == col && i < n && params.counts.y > 0u) {
        Site si = sites[i];
        float3 hi = floor(si.fractional.xyz*4096.0f)/4096.0f;
        float3 lo = si.fractional.xyz-hi;
        for (uint g = lane%8u; g < params.counts.y; g += 8u) {
            float3 h = float3(gvecs[g].hkl.xyz);
            float coarse = dot(h,hi);
            float major = TWO_PI*(coarse-floor(coarse+0.5f));
            float fine = TWO_PI*dot(h,lo);
            float cm = cos(major), sm = sin(major);
            float cf = cos(fine), sfine = sin(fine);
            storePair(g*n+i,float2(cm*cf-sm*sfine,sm*cf+cm*sfine));
        }
    }
    part0[lane].x = cn;
    GroupMemoryBarrierWithGroupSync();
    if (lane < (row == col ? 2u : 4u)) {
        float4 sums = float4(0.0f);
        for (uint m = 0u; m < 4u; ++m) {
            uint a = (lane%2u)*4u+m;
            for (uint b = 0u; b < 8u; ++b) {
                uint pos = lane >= 2u || (row == col && a < b) ? b*8u+a : a*8u+b;
                sums[m] += part0[pos].x;
            }
        }
        uint tile = lane < 2u ? row*blocks+col : col*blocks+row;
        sf[2u*tile+lane%2u] = sums;
    }
    if (x == 0u && y == 0u && lane == 0u) {
        Control ctl = (Control)0;
        ctl.sel.y = 1u;
        control[0] = ctl;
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
    if (ctl.sel.x == 0u && ctl.head.w == 0u) {
        uint blocks = params.boundary.z;
        float cn = 0.0f;
        for (uint b = 0u; b < blocks; ++b)
            cn += sf[2u*((i/8u)*blocks+b)+(i%8u)/4u][i%4u];
        cn = max(0.0f,cappedCn(cn));
        Site site = sites[i];
        float diag = asfloat(plane[pairIndex(i,i)]) + (params.boundary.x == 3u ? params.ewald.z : 0.0f);
        s.cg = float4(0.0f);
        s.rhs = float4(-site.par.x+site.par.z*cn/sqrt(cn+EEQ_REG),0.0f,1.0f/max(diag,0.1f),cn);
    }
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
        float2 ph = loadPair(g*n+i);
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
        acc = ddAdd(acc, ddMul(operand[j], -asfloat(plane[pairIndex(i,j)]), zero), zero);
    for (uint g = lane; g < k; g += 64u)
    {
        float2 ph = loadPair(g*n+i);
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
        // For a constant right-hand side the projected norm can vanish.
        // Bound the residual floor by the float-float rounding scale.
        float outer = params.solve.y*max(mb,params.solve.y*abs(shared0.y));
        shared1 = float4(t / shared0.z, mr, outer, 0.0f);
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
        bool done = maxR <= outer;
        bool bad = !isFinite1(total) || !isFinite1(maxR) || !isFinite1(outer)
                || !isFinite1(shared0.w) || !isFinite1(shared0.z) || shared0.z <= 0.0f
                || total < 0.0f || (!done && total == 0.0f);
        ctl.head.x = (done || bad) ? 1u : 0u;
        ctl.head.y = bad ? 1u : ctl.head.y;
        if (mode == 0u) {
            if (done && !bad) {
                // The same record serves energy-only and complete requests.
                ctl.head.w = ctl.head.z;
                ctl.head.z = 0u;
            } else ctl.head.w += 1u;
        }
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
        acc += loadPair(g*n+i) * operand[i].x;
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
        ap += asfloat(plane[pairIndex(i,j)]) * operand[j].x;
    for (uint g = lane; g < k; g += 64u)
        ap += dot(loadPair(g*n+i), sf[2u * g].xy);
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

// Both launch schedules use the same projected PCG recurrence.
void correctionStep(uint n, uint lane, inout Control ctl)
{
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
        bool bad = !isFinite1(total.x) || !isFinite1(total.y) || total.x <= 0.0f;
        float scale = bad ? 0.0f : ctl.norm.x / total.x;
        bad = bad || !isFinite1(scale);
        sharedStop = bad ? 1u : 0u;
        shared0 = float4(bad ? 0.0f : scale, total.y / float(n), 0.0f, 0.0f);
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
        bool done = maxR <= ctl.norm.z;
        bad = bad || (!done && (total == 0.0f || !isFinite1(total / ctl.norm.x)));
        shared0 = float4(bad ? 0.0f : total / ctl.norm.x, 0.0f, 0.0f, 0.0f);
        ctl.head.x = bad ? 1u : 0u;
        ctl.head.y = bad ? 2u : ctl.head.y;
        ctl.head.z += 1u;
        ctl.sel.y = (done || bad) ? 1u : 0u;
        ctl.norm.x = total;
        ctl.norm.y = maxR;
        sharedStop = ctl.sel.y;
    }
    GroupMemoryBarrierWithGroupSync();

    float beta = shared0.x;
    for (uint i = lane; i < n; i += 64u)
    {
        State s = state[i];
        operand[i] = float2(s.rhs.z * (s.cg.y - mu) + beta * operand[i].x, 0.0f);
    }
}

// One lane owns each atom and each reciprocal vector when both fit.
// Only the direction and structure factors cross lanes between steps.
// The outer float-float residual and convergence test are unchanged.
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_step(uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint k = params.counts.y;
    uint lane = tid.x;
    Control ctl = control[0];
    if (ctl.head.x != 0u || ctl.sel.y != 0u) return;
    uint steps = params.boundary.w;
    for (uint step = 0u; step < steps; ++step) {
        if (steps > 1u) {
            if (lane < n) part1[lane].x = operand[lane].x;
            GroupMemoryBarrierWithGroupSync();
            if (lane < k) {
                float2 acc = float2(0.0f);
                for (uint i = 0u; i < n; ++i)
                    acc += loadPair(lane*n+i)*part1[i].x;
                part2[lane].xy = gvecs[lane].gw.w*acc;
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane < n) {
                float ap = 0.0f;
                for (uint j = 0u; j < n; ++j)
                    ap += asfloat(plane[pairIndex(lane,j)])*part1[j].x;
                for (uint g = 0u; g < k; ++g)
                    ap += dot(loadPair(g*n+lane),part2[g].xy);
                state[lane].cg.w = ap;
            }
        }
        correctionStep(n,lane,ctl);
        if (sharedStop != 0u) break;
    }
    if (lane == 0u) control[0] = ctl;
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
    // D4 checks every input charge. Failed solves must also set its
    // status for energy-only requests, which do not run bulk_merge.
    uint4 head = control[0].head;
    plane[i] = head.x == 1u && head.y == 0u ? asuint(s.x.x + s.x.y) : 0x7fc00000u;
}

// ============================================================================
// Entry 10: import dE/dq from the D4 high/low result records (table slot
// bound to them; 32 f32 per record, dE/dq at f32 offset 28) and arm the
// adjoint solve.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_import(uint3 tid : SV_GroupThreadID)
{
    uint n = params.counts.x;
    uint lane = tid.x;
    float first = 0.0f;
    bool uniformRhs = true;
    bool valid = true;
    for (uint i = lane; i < n; i += 64u) {
        uint offset = 32u*(2u+i)+28u;
        State s = state[i];
        s.rhs.y = table[offset]+table[offset+32u*n];
        if (i == lane) first = s.rhs.y;
        uniformRhs = uniformRhs && s.rhs.y == first;
        valid = valid && isFinite1(s.rhs.y);
        // The adjoint only needs db/dCN. Compute it once per site.
        float cn = s.rhs.w;
        s.rhs.w = sites[i].par.z*(0.5f*cn+EEQ_REG)/pow(cn+EEQ_REG,1.5f) *
                  (1.0f-exp(cn-CAP_LIMIT));
        s.cg = float4(0.0f);
        state[i] = s;
    }
    part0[lane] = float4(first, uniformRhs ? 1.0f : 0.0f, valid ? 1.0f : 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        for (uint l = 1u; l < min(64u,n); ++l) {
            uniformRhs = uniformRhs && part0[l].x == first && part0[l].y != 0.0f;
            valid = valid && part0[l].z != 0.0f;
        }
        Control ctl = control[0];
        // Carry the charge certificate through the adjoint solve.
        uint failure = ctl.head.x == 0u ? 3u : ctl.head.y;
        if (plane[0] != 0u && failure == 0u) failure = 4u;
        if (!valid && failure == 0u) failure = 6u;
        // A constant potential lies in the constraint direction. Its
        // projected RHS and exact adjoint are zero even after a warm start.
        sharedStop = uniformRhs && failure == 0u ? 1u : 0u;
        ctl.head = uint4(failure != 0u ? 1u : sharedStop, failure, 0u, ctl.head.w);
        ctl.sel = uint4(1u, 1u, sharedStop, 0u);
        ctl.norm = float4(0.0f);
        control[0] = ctl;
    }
    GroupMemoryBarrierWithGroupSync();
    if (sharedStop != 0u) {
        for (uint i = lane; i < n; i += 64u)
            state[i].x.zw = float2(0.0f);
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
    if (g >= k || control[0].head.x != 1u || control[0].head.y != 0u || control[0].sel.z != 0u)
        return;
    float4 acc = float4(0.0f);
    for (uint i = lane; i < n; i += 64u)
    {
        float2 ph = loadPair(g*n+i);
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
    bool sigma = params.counts.w != 0u;
    uint i = gid.x;
    uint lane = tid.x;
    if (i >= n || control[0].head.x != 1u || control[0].head.y != 0u || control[0].sel.z != 0u)
        return;
    Site si = sites[i];
    State st = state[i];
    float qi = st.x.x + st.x.y;
    float zi = st.x.z + st.x.w;
    float wi = zi*st.rhs.w;
    uint d = params.boundary.x;
    bool mixed = d == 1u || d == 2u;
    float3 axis = normalize(params.cell0.xyz);
    float3 second = cross(params.cell2.xyz,axis);
    float alpha = params.ewald.x;
    float directRadius = mixed ? 0.0f : params.ewald.w;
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
        float3 df = si.fractional.xyz-sj.fractional.xyz;
        float3 dr = si.position.xyz-sj.position.xyz;
        if (mixed) {
            uint base = 3u*d*pairIndex(i,j);
            float3 data = float3(table[base],table[base+1u],table[base+2u]);
            float3 rho = df.z*params.cell2.xyz;
            if (d == 1u) rho += df.y*params.cell1.xyz;
            float orientation = i >= j ? 1.0f : -1.0f;
            float3 force = d == 1u ? orientation*data.x*axis + data.y*rho : orientation*data;
            if (i != j) grad += weight*force;
            if (sigma && i >= j) {
                // Each open column of the strain derivative equals grad
                // times the open displacement. Symmetry gives the rows.
                float3 t = float3(data.z,0.0f,0.0f);
                if (d == 2u) t = float3(table[base+3u],table[base+4u],table[base+5u]);
                float3 u = t.x*axis+t.y*second;
                float3 v = t.y*axis+t.z*second;
                float3 parallelGrad = dot(force,axis)*axis;
                if (d == 2u) parallelGrad += dot(force,second)*second;
                float w = i == j ? 0.5f*weight : weight;
                s0 += w*(axis.x*u+second.x*v+force.x*rho+rho.x*parallelGrad);
                s1 += w*(axis.y*u+second.y*v+force.y*rho+rho.y*parallelGrad);
                s2 += w*(axis.z*u+second.z*v+force.z*rho+rho.z*parallelGrad);
            }
        }
        // Only the short CN derivative remains for partial cells.
        float rc = si.position.w + sj.position.w;
        float pairCut = min(2.2f*rc,params.solve.w);
        float loopRadius = max(pairCut,directRadius);
        float loop2 = loopRadius*loopRadius;
        float3 reach = loopRadius*float3(params.cell0.w,params.cell1.w,params.cell2.w);
        int3 lo, hi;
        imageBox(df,reach,lo,hi);
        float gamma = rsqrt(si.fractional.w*si.fractional.w + sj.fractional.w*sj.fractional.w);
        for (int a = lo.x; a <= hi.x; ++a)
        {
            for (int b = lo.y; b <= hi.y; ++b)
            {
                for (int c = lo.z; c <= hi.z; ++c)
                {
                    float3 v = dr+cartesian(float3(float(a),float(b),float(c)));
                    float r2 = dot(v, v);
                    if (r2 > loop2 || r2 < 1.0e-12f)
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
                        float wj = zj*tj.rhs.w;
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

    float invTwoAlpha2 = k > 0u ? 0.5f / (alpha * alpha) : 0.0f;
    for (uint g = lane; g < k; g += 64u)
    {
        float4 gw = gvecs[g].gw;
        float2 ph = loadPair(g*n+i);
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
            plane[base + c] = asuint(t0[c]);
            plane[base + 4u + c] = asuint(t1[c]);
            plane[base + 8u + c] = asuint(t2[c]);
            plane[base + 12u + c] = asuint(t3[c]);
        }
        plane[base + 3u] = asuint(qi);
        plane[base + 7u] = asuint(0.0f);
        plane[base + 11u] = asuint(0.0f);
        plane[base + 15u] = asuint(0.0f);
    }
}

// Merge each response into its D4 atom record before the compensated final
// reduction. Bind the response as sf, the result as table and status as plane.
[shader("compute")]
[numthreads(64, 1, 1)]
void bulk_merge(uint3 tid : SV_GroupThreadID)
{
    uint lane = tid.x;
    uint n = params.counts.x;
    Control ctl = control[0];
    if (ctl.sel.z != 0u) return;
    bool solved = ctl.head.x == 1u && ctl.head.y == 0u;
    bool valid = solved;
    for (uint i = lane; i < n && solved; i += 64u) {
        for (uint row = 0u; row < 4u; ++row) {
            uint offset = row == 0u ? 0u : 4u+2u*row;
            uint hi = 16u*(2u+i)+offset;
            uint lo = hi+16u*n;
            float4 delta = sf[4u*i+row];
            float2 h0 = loadPair(hi), h1 = loadPair(hi+1u);
            float2 l0 = loadPair(lo), l1 = loadPair(lo+1u);
            uint zero = params.counts.z;
            float2 x = ddAdd(float2(h0.x,l0.x),float2(delta.x,0.0f),zero);
            float2 y = ddAdd(float2(h0.y,l0.y),float2(delta.y,0.0f),zero);
            float2 z = ddAdd(float2(h1.x,l1.x),float2(delta.z,0.0f),zero);
            valid = valid && isFinite1(x.x) && isFinite1(y.x) && isFinite1(z.x)
                    && isFinite1(x.y) && isFinite1(y.y) && isFinite1(z.y);
            storePair(hi,float2(x.x,y.x));
            storePair(lo,float2(x.y,y.y));
            storePair(hi+1u,float2(z.x,h1.y));
            storePair(lo+1u,float2(z.y,l1.y));
        }
    }
    part0[lane].x = valid ? 0.0f : 1.0f;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        for (uint l = 0u; l < 64u; ++l) {
            if (part0[l].x != 0.0f && ctl.head.y == 0u) ctl.head.y = 5u;
        }
        // Preserve existing dispersion errors. One lane owns both records.
        if (ctl.head.y != 0u) {
            if (ctl.head.y != 4u) plane[0] = plane[0] | 32u;
            control[0] = ctl;
        }
    }
}

// Import Cartesian vec4 positions from a preceding device producer.
// Center on atom zero and wrap only active fractional coordinates.
// The raw input occupies plane and the D4 coordinate output occupies sf.
[shader("compute")]
[numthreads(64, 1, 1)]
void eeq_positions(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.counts.x) return;
    uint j = 4u*i;
    float3 r = asfloat(uint3(plane[j],plane[j+1u],plane[j+2u])) - asfloat(uint3(plane[0],plane[1],plane[2]));
    bool valid = all(abs(r) <= float3(4096.0f));
    float3 shift = float3(0.0f);
    if (params.boundary.x >= 1u) shift.x = round(dot(params.dual0.xyz,r));
    if (params.boundary.x >= 2u) shift.y = round(dot(params.dual1.xyz,r));
    if (params.boundary.x >= 3u) shift.z = round(dot(params.dual2.xyz,r));
    float3 position = r-cartesian(shift);
    float3 f = float3(dot(params.dual0.xyz,position),dot(params.dual1.xyz,position),
                      dot(params.dual2.xyz,position));
    valid = valid && all(abs(position) <= float3(4096.0f))
          && isFinite1(f.x) && isFinite1(f.y) && isFinite1(f.z);
    // D4 rejects the out-of-domain sentinel. Keep invalid inputs out of
    // the integer image bounds before the D4 status check.
    Site site = sites[i];
    site.position.xyz = valid ? position : float3(0.0f);
    site.fractional.xyz = valid ? f : float3(0.0f);
    sites[i] = site;
    sf[i] = float4(valid ? position : float3(4097.0f),0.0f);
}
