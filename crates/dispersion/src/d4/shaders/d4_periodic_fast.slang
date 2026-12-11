// SPDX-License-Identifier: LGPL-3.0-or-later
// Fast periodic D4/D4S/revD4 GPU compute kernels in Slang.
// Compiled to WGSL via `slangc d4_periodic_fast.slang -target wgsl -o d4_periodic_fast.wgsl`.
//
// Features:
// - Precomputed Cartesian cell translations from pruned nested stencil prefixes
//   (CN, Pair, ATM) with zero-shift pinned at index 0.
// - 64-lane per-atom workgroup parallelism for CN, ATM neighbor-list construction,
//   2-body BJ/screened pair + compact neighbor-list 3-body ATM, and CN-chain.
// - Exact Neumaier high/low f32 compensated accumulation with runtime-zero mask.
// - Optional skip-sigma flag (`params.flags.z == 0u`) to skip virial/stress
//   accumulation when only energy and Cartesian forces are needed.

struct PeriodicParams
{
    uint4 counts0;  // [n, charge_law, precision, zero_mask]
    uint4 images;   // [cn_images, pair_images, atm_images, all_images]
    uint4 flags;    // [c6_mode (1=neutral ATM, 2=live ATM), atm_cap, compute_sigma, grid_x]
    float4 cutoffs; // [cn_cutoff, disp2_cutoff, disp3_cutoff, screened]
    float4 pair;    // [s6, s8, a1, a2]
    float4 atm;     // [beta, rs, s9, alp]
    float4 widths;  // [pair_width, atm_width, 0, 0]
};

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
};

struct Response
{
    float4 gi;
    float4 gj;
    float4 gk;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
    float4 cn;
    float4 q;
};

struct D4Sum4
{
    float4 hi;
    float4 lo;
};

struct D4Sum1
{
    float hi;
    float lo;
};

struct Owned
{
    float4 gi;
    float4 extra;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
};

struct Expansion
{
    Owned hi;
    Owned lo;
};

// Layout P0 (CN / CN-chain): bindings 0(U), 1(RW), 2(R), 3(RW), 4(RW), 5(RW), 6(R), 7(R) -> 7 storage buffers.
// Layout P1 (ATM neighbors / Pair+ATM): bindings 0(U), 1(RW), 2(R), 3(RW), 5(RW), 8(R), 9(RW), 10(RW) -> 7 storage buffers.
[[vk::binding(0, 0)]] ConstantBuffer<PeriodicParams> params;
[[vk::binding(1, 0)]] RWStructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<float4> metadata;
[[vk::binding(3, 0)]] RWStructuredBuffer<Response> direct;
[[vk::binding(4, 0)]] RWStructuredBuffer<Response> result;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(6, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(7, 0)]] StructuredBuffer<float> charges;
[[vk::binding(8, 0)]] StructuredBuffer<float4> factors;
[[vk::binding(9, 0)]] RWStructuredBuffer<float4> atm_nbr_vecs;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> atm_nbr_meta;

groupshared Owned partial_hi[64];
groupshared Owned partial_lo[64];
groupshared Atomic<uint> wg_count;

static const float SQRT_PI = 1.772453850905516f;
static const float INV_THREE = 1.0f / 3.0f;

bool isFinite1(float x)
{
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool isFinite4(float4 x)
{
    uint4 mask = uint4(0x7f800000u, 0x7f800000u, 0x7f800000u, 0x7f800000u);
    return all((asuint(x) & mask) != mask);
}

float portableErf(float x)
{
    float a = abs(x);
    if (a == 0.0f)
        return 0.0f;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float res = 1.0f - p * exp(-a * a);
    return x < 0.0f ? -res : res;
}

float d4_round1(float value, uint zero)
{
    return asfloat(asuint(value) ^ zero);
}

float4 d4_round4(float4 value, uint zero)
{
    return asfloat(asuint(value) ^ uint4(zero, zero, zero, zero));
}

D4Sum1 d4_add1(D4Sum1 a, float value, bool compensated, uint zero)
{
    D4Sum1 out;
    if (!compensated)
    {
        out.hi = a.hi + value;
        out.lo = 0.0f;
        return out;
    }
    float b = d4_round1(value, zero);
    float s = d4_round1(a.hi + b, zero);
    bool order = abs(a.hi) >= abs(b);
    float large = order ? a.hi : b;
    float small = order ? b : a.hi;
    float residual = d4_round1(d4_round1(large - s, zero) + small, zero);
    out.hi = s;
    out.lo = d4_round1(a.lo + residual, zero);
    return out;
}

D4Sum4 d4_add4(D4Sum4 a, float4 value, bool compensated, uint zero)
{
    D4Sum4 out;
    if (!compensated)
    {
        out.hi = a.hi + value;
        out.lo = float4(0.0f);
        return out;
    }
    float4 b = d4_round4(value, zero);
    float4 s = d4_round4(a.hi + b, zero);
    bool4 order = abs(a.hi) >= abs(b);
    float4 large = select(order, a.hi, b);
    float4 small = select(order, b, a.hi);
    float4 residual = d4_round4(d4_round4(large - s, zero) + small, zero);
    out.hi = s;
    out.lo = d4_round4(a.lo + residual, zero);
    return out;
}

Owned zeroOwned()
{
    Owned z;
    z.gi = float4(0.0f);
    z.extra = float4(0.0f);
    z.sigma0 = float4(0.0f);
    z.sigma1 = float4(0.0f);
    z.sigma2 = float4(0.0f);
    return z;
}

Expansion zeroExpansion()
{
    Expansion e;
    e.hi = zeroOwned();
    e.lo = zeroOwned();
    return e;
}

Expansion accumulateOwned(Expansion a, Owned b, bool compensated, bool computeSigma, uint zero)
{
    Expansion out;
    D4Sum4 p0 = d4_add4(D4Sum4(a.hi.gi, a.lo.gi), b.gi, compensated, zero);
    D4Sum4 p1 = d4_add4(D4Sum4(a.hi.extra, a.lo.extra), b.extra, compensated, zero);
    out.hi.gi = p0.hi;
    out.lo.gi = p0.lo;
    out.hi.extra = p1.hi;
    out.lo.extra = p1.lo;
    if (computeSigma)
    {
        D4Sum4 p2 = d4_add4(D4Sum4(a.hi.sigma0, a.lo.sigma0), b.sigma0, compensated, zero);
        D4Sum4 p3 = d4_add4(D4Sum4(a.hi.sigma1, a.lo.sigma1), b.sigma1, compensated, zero);
        D4Sum4 p4 = d4_add4(D4Sum4(a.hi.sigma2, a.lo.sigma2), b.sigma2, compensated, zero);
        out.hi.sigma0 = p2.hi;
        out.lo.sigma0 = p2.lo;
        out.hi.sigma1 = p3.hi;
        out.lo.sigma1 = p3.lo;
        out.hi.sigma2 = p4.hi;
        out.lo.sigma2 = p4.lo;
    }
    else
    {
        out.hi.sigma0 = float4(0.0f);
        out.lo.sigma0 = float4(0.0f);
        out.hi.sigma1 = float4(0.0f);
        out.lo.sigma1 = float4(0.0f);
        out.hi.sigma2 = float4(0.0f);
        out.lo.sigma2 = float4(0.0f);
    }
    return out;
}

Expansion accumulateChain(Expansion a, Owned b, bool compensated, bool computeSigma, uint zero)
{
    Expansion out;
    D4Sum4 p0 = d4_add4(D4Sum4(a.hi.gi, a.lo.gi), b.gi, compensated, zero);
    out.hi.gi = p0.hi;
    out.lo.gi = p0.lo;
    out.hi.extra = float4(0.0f);
    out.lo.extra = float4(0.0f);
    if (computeSigma)
    {
        D4Sum4 p2 = d4_add4(D4Sum4(a.hi.sigma0, a.lo.sigma0), b.sigma0, compensated, zero);
        D4Sum4 p3 = d4_add4(D4Sum4(a.hi.sigma1, a.lo.sigma1), b.sigma1, compensated, zero);
        D4Sum4 p4 = d4_add4(D4Sum4(a.hi.sigma2, a.lo.sigma2), b.sigma2, compensated, zero);
        out.hi.sigma0 = p2.hi;
        out.lo.sigma0 = p2.lo;
        out.hi.sigma1 = p3.hi;
        out.lo.sigma1 = p3.lo;
        out.hi.sigma2 = p4.hi;
        out.lo.sigma2 = p4.lo;
    }
    else
    {
        out.hi.sigma0 = float4(0.0f);
        out.lo.sigma0 = float4(0.0f);
        out.hi.sigma1 = float4(0.0f);
        out.lo.sigma1 = float4(0.0f);
        out.hi.sigma2 = float4(0.0f);
        out.lo.sigma2 = float4(0.0f);
    }
    return out;
}

Response expandOwned(Owned v)
{
    Response r;
    r.gi = v.gi;
    r.gj = float4(0.0f, 0.0f, 0.0f, v.extra.x);
    r.gk = float4(0.0f, 0.0f, 0.0f, v.extra.y);
    r.sigma0 = v.sigma0;
    r.sigma1 = v.sigma1;
    r.sigma2 = v.sigma2;
    r.cn = float4(v.extra.z, 0.0f, 0.0f, 0.0f);
    r.q = float4(v.extra.w, 0.0f, 0.0f, 0.0f);
    return r;
}

void storeDirect(uint index, Response v)
{
    if (!(isFinite4(v.gi) && isFinite4(v.gj) && isFinite4(v.gk) &&
          isFinite4(v.sigma0) && isFinite4(v.sigma1) && isFinite4(v.sigma2) &&
          isFinite4(v.cn) && isFinite4(v.q)))
    {
        status[0].or(8u);
        return;
    }
    direct[index] = v;
}

float2 switchValue(float r, float cutoff, float width)
{
    if (r > cutoff)
        return float2(0.0f, 0.0f);
    if (width == 0.0f || r <= cutoff - width)
        return float2(1.0f, 0.0f);
    float x = (cutoff - r) / width;
    float x2 = x * x;
    return float2(x2 * x * (10.0f + x * (-15.0f + 6.0f * x)), -30.0f * x2 * (1.0f - x) * (1.0f - x) / width);
}

float2 screenedDistance(float r, float rdamp)
{
    float arg = -params.atm.x * (r - params.atm.y * rdamp);
    float screen = 0.5f * (1.0f + portableErf(arg));
    float dr = -params.atm.x / SQRT_PI * exp(-arg * arg);
    float offset = params.pair.z * rdamp + params.pair.w;
    return float2(r + offset * screen, 1.0f + offset * dr);
}

float2 pairKernel(float r, float rdamp, float r2, out bool bad)
{
    bad = false;
    float value = 0.0f;
    float radial = 0.0f;
    float rrij = rdamp * rdamp;
    if (params.cutoffs.w == 1.0f)
    {
        float2 d = screenedDistance(r, rdamp);
        if (d.x <= 0.0f)
        {
            bad = true;
            return float2(0.0f, 0.0f);
        }
        float inv = 1.0f / d.x;
        float inv2 = inv * inv;
        float inv6 = inv2 * inv2 * inv2;
        float inv8 = inv6 * inv2;
        value = params.pair.x * inv6 + params.pair.y * rrij * inv8;
        radial = d.y * inv * (-6.0f * params.pair.x * inv6 - 8.0f * params.pair.y * rrij * inv8);
    }
    else
    {
        float r0 = params.pair.z * rdamp + params.pair.w;
        float r02 = r0 * r0;
        float r6 = r2 * r2 * r2;
        float r06 = r02 * r02 * r02;
        float t6 = 1.0f / (r6 + r06);
        float t8 = 1.0f / (r6 * r2 + r06 * r02);
        value = params.pair.x * t6 + params.pair.y * rrij * t8;
        radial = -6.0f * params.pair.x * r2 * r2 * r * t6 * t6 - 8.0f * params.pair.y * rrij * r6 * r * t8 * t8;
    }
    if (params.widths.x > 0.0f)
    {
        float2 sw = switchValue(r, params.cutoffs.y, params.widths.x);
        return float2(value * sw.x, radial * sw.x + value * sw.y);
    }
    return float2(value, radial);
}

float cnEnFactor(float en_i, float en_j, uint chargeLaw)
{
    if (chargeLaw == 3u)
        return 1.0f;
    float d = abs(en_i - en_j) + 19.08857f;
    return 4.10451f * exp(-d * d / (2.0f * 11.28174f * 11.28174f));
}

void reduceCnStep(uint lane, uint stride, bool compensated, uint zero)
{
    if (lane < stride)
    {
        float2 a = partial_hi[lane].gi.xy;
        float2 b = partial_hi[lane + stride].gi.xy;
        D4Sum1 acc;
        acc.hi = a.x;
        acc.lo = a.y;
        acc = d4_add1(acc, b.x, compensated, zero);
        acc = d4_add1(acc, b.y, compensated, zero);
        partial_hi[lane].gi = float4(acc.hi, acc.lo, 0.0f, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();
}

void reduceOwnedStep(uint lane, uint stride, bool compensated, bool computeSigma, uint zero)
{
    if (lane < stride)
    {
        Expansion first = accumulateOwned(
            Expansion(partial_hi[lane], partial_lo[lane]),
            partial_hi[lane + stride],
            compensated,
            computeSigma,
            zero);
        Expansion total = accumulateOwned(
            first,
            partial_lo[lane + stride],
            compensated,
            computeSigma,
            zero);
        partial_hi[lane] = total.hi;
        partial_lo[lane] = total.lo;
    }
    GroupMemoryBarrierWithGroupSync();
}

void reduceChainStep(uint lane, uint stride, bool compensated, bool computeSigma, uint zero)
{
    if (lane < stride)
    {
        Expansion first = accumulateChain(
            Expansion(partial_hi[lane], partial_lo[lane]),
            partial_hi[lane + stride],
            compensated,
            computeSigma,
            zero);
        Expansion total = accumulateChain(
            first,
            partial_lo[lane + stride],
            compensated,
            computeSigma,
            zero);
        partial_hi[lane] = total.hi;
        partial_lo[lane] = total.lo;
    }
    GroupMemoryBarrierWithGroupSync();
}

bool invalidCnDims()
{
    uint n = params.counts0.x;
    uint cn_images = params.images.x;
    uint all_images = params.images.w;
    uint atoms_len, atoms_stride;
    uint pos_len, pos_stride;
    uint meta_len, meta_stride;
    uint chg_len, chg_stride;
    atoms.GetDimensions(atoms_len, atoms_stride);
    positions.GetDimensions(pos_len, pos_stride);
    metadata.GetDimensions(meta_len, meta_stride);
    charges.GetDimensions(chg_len, chg_stride);
    uint bad = uint(n == 0u) | uint(cn_images == 0u) | uint(cn_images > all_images) |
               uint(n > atoms_len) | uint(n > pos_len) | uint(n > meta_len) | uint(n > chg_len) |
               uint(all_images > (meta_len - min(n, meta_len)) / 2u);
    return bad != 0u;
}

bool invalidAtmNbrDims()
{
    uint n = params.counts0.x;
    uint atm_images = params.images.z;
    uint all_images = params.images.w;
    uint atm_cap = params.flags.y;
    uint atoms_len, atoms_stride;
    uint meta_len, meta_stride;
    uint vecs_len, vecs_stride;
    uint nbr_meta_len, nbr_meta_stride;
    atoms.GetDimensions(atoms_len, atoms_stride);
    metadata.GetDimensions(meta_len, meta_stride);
    atm_nbr_vecs.GetDimensions(vecs_len, vecs_stride);
    atm_nbr_meta.GetDimensions(nbr_meta_len, nbr_meta_stride);
    uint bad = uint(n == 0u) | uint(atm_images == 0u) | uint(atm_cap == 0u) |
               uint(atm_images > all_images) | uint(n > atoms_len) |
               uint(all_images > (meta_len - min(n, meta_len)) / 2u) |
               uint(n * atm_cap > vecs_len) | uint(n + n * atm_cap > nbr_meta_len);
    return bad != 0u;
}

bool invalidPairAtmDims()
{
    uint n = params.counts0.x;
    uint pair_images = params.images.y;
    uint atm_images = params.images.z;
    uint all_images = params.images.w;
    uint c6_mode = params.flags.x;
    uint atm_cap = params.flags.y;
    uint atm_enabled = uint(params.atm.z != 0.0f) & uint(atm_images > 0u);
    uint atoms_len, atoms_stride;
    uint meta_len, meta_stride;
    uint factors_len, factors_stride;
    uint direct_len, direct_stride;
    uint vecs_len, vecs_stride;
    uint nbr_meta_len, nbr_meta_stride;
    atoms.GetDimensions(atoms_len, atoms_stride);
    metadata.GetDimensions(meta_len, meta_stride);
    factors.GetDimensions(factors_len, factors_stride);
    direct.GetDimensions(direct_len, direct_stride);
    atm_nbr_vecs.GetDimensions(vecs_len, vecs_stride);
    atm_nbr_meta.GetDimensions(nbr_meta_len, nbr_meta_stride);
    uint planes = (c6_mode == 1u) ? 2u : 1u;
    uint n_safe = max(n, 1u);
    uint bad_mode = uint(c6_mode != 1u) & uint(c6_mode != 2u);
    uint bad_atm = atm_enabled & (uint(atm_cap == 0u) | uint(n * atm_cap > vecs_len) | uint(n + n * atm_cap > nbr_meta_len));
    uint bad = uint(n == 0u) | bad_mode | uint(pair_images == 0u) | uint(pair_images > all_images) |
               uint(n > atoms_len) | uint(n > direct_len / 2u) |
               uint(n > factors_len / planes / n_safe) |
               uint(all_images > (meta_len - min(n, meta_len)) / 2u) | bad_atm;
    return bad != 0u;
}

bool invalidCnChainDims()
{
    uint n = params.counts0.x;
    uint cn_images = params.images.x;
    uint all_images = params.images.w;
    uint atoms_len, atoms_stride;
    uint pos_len, pos_stride;
    uint meta_len, meta_stride;
    uint direct_len, direct_stride;
    uint result_len, result_stride;
    atoms.GetDimensions(atoms_len, atoms_stride);
    positions.GetDimensions(pos_len, pos_stride);
    metadata.GetDimensions(meta_len, meta_stride);
    direct.GetDimensions(direct_len, direct_stride);
    result.GetDimensions(result_len, result_stride);
    uint bad = uint(n == 0u) | uint(cn_images == 0u) | uint(cn_images > all_images) |
               uint(n > atoms_len) | uint(n > pos_len) | uint(n > meta_len) |
               uint(n > direct_len / 2u) | uint((n + 1u) > result_len / 2u) |
               uint(all_images > (meta_len - min(n, meta_len)) / 2u);
    return bad != 0u;
}

// ============================================================================
// Entry 1: Parallel Periodic Coordination Number (64 lanes per atom)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_periodic_cn_main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    if (invalidCnDims())
    {
        if (tid.x == 0u)
            status[0].or(1u);
        return;
    }

    uint n = params.counts0.x;
    uint cn_images = params.images.x;
    uint i = gid.x + gid.y * params.flags.w;
    if (i >= n)
        return;

    uint lane = tid.x;
    uint chargeLaw = params.counts0.y;
    bool compensated = params.counts0.z != 0u;
    uint zero = params.counts0.w;
    float cn2 = params.cutoffs.x * params.cutoffs.x;

    float4 pos_i = positions[i];
    float chg_i = charges[i];
    float4 meta_i = metadata[i];

    bool valid_i = isFinite4(pos_i) && all(abs(pos_i.xyz) <= float3(4096.0f)) &&
                   isFinite1(chg_i) && abs(chg_i) <= 128.0f &&
                   isFinite4(meta_i) && meta_i.x > 0.0f && meta_i.z > 0.0f;
    if (!valid_i && lane == 0u)
    {
        status[0].or(4u);
    }

    D4Sum1 cn_sum;
    cn_sum.hi = 0.0f;
    cn_sum.lo = 0.0f;

    if (valid_i)
    {
        uint sites = n * cn_images;
        for (uint site = lane; site < sites; site += 64u)
        {
            uint t = site / n;
            uint j = site - t * n;
            if (j == i && t == 0u)
                continue;
            float3 v = pos_i.xyz - positions[j].xyz - metadata[n + t].xyz;
            float r2 = dot(v, v);
            if (!isFinite1(r2) || r2 < 1.0e-4f)
            {
                status[0].or(2u);
                continue;
            }
            if (r2 > cn2)
                continue;
            float r = sqrt(r2);
            float4 meta_j = metadata[j];
            float rc = meta_i.x + meta_j.x;
            float arg = -7.5f * (r - rc) / rc;
            float en = cnEnFactor(meta_i.y, meta_j.y, chargeLaw);
            float val = 0.5f * en * (1.0f + portableErf(arg));
            cn_sum = d4_add1(cn_sum, val, compensated, zero);
        }
    }

    partial_hi[lane].gi = float4(cn_sum.hi, cn_sum.lo, 0.0f, 0.0f);
    GroupMemoryBarrierWithGroupSync();

    reduceCnStep(lane, 32u, compensated, zero);
    reduceCnStep(lane, 16u, compensated, zero);
    reduceCnStep(lane, 8u, compensated, zero);
    reduceCnStep(lane, 4u, compensated, zero);
    reduceCnStep(lane, 2u, compensated, zero);
    reduceCnStep(lane, 1u, compensated, zero);

    if (lane == 0u && valid_i)
    {
        float2 total = partial_hi[0].gi.xy;
        Atom a;
        a.position = pos_i;
        a.descriptor = float4(total.x + total.y, chg_i, meta_i.z, 0.0f);
        a.coefficients = float4(1.0f, 0.0f, 0.0f, 0.0f);
        a.adjoint = float4(0.0f, 0.0f, 0.0f, 0.0f);
        atoms[i] = a;
    }
}

// ============================================================================
// Entry 2: Compact Periodic ATM Neighbor List Builder (64 lanes per atom)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_periodic_atm_neighbors_main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    if (invalidAtmNbrDims())
    {
        if (tid.x == 0u)
            status[0].or(1u);
        return;
    }

    uint n = params.counts0.x;
    uint atm_images = params.images.z;
    uint atm_cap = params.flags.y;
    uint i = gid.x + gid.y * params.flags.w;
    if (i >= n)
        return;

    uint lane = tid.x;
    if (lane == 0u)
        wg_count.store(0u);
    GroupMemoryBarrierWithGroupSync();

    float3 pos_i = atoms[i].position.xyz;
    float atm2 = params.cutoffs.z * params.cutoffs.z;
    uint sites = n * atm_images;
    uint row_base = i * atm_cap;

    for (uint site = lane; site < sites; site += 64u)
    {
        uint t = site / n;
        uint j = site - t * n;
        if (j == i && t == 0u)
            continue;
        float3 rij = pos_i - atoms[j].position.xyz - metadata[n + t].xyz;
        float r2 = dot(rij, rij);
        if (!isFinite1(r2))
        {
            status[0].or(8u);
            continue;
        }
        if (r2 > atm2 || r2 < 1.0e-4f)
            continue;
        uint slot = wg_count.add(1u);
        if (slot < atm_cap)
        {
            uint out_idx = row_base + slot;
            atm_nbr_vecs[out_idx] = float4(rij, r2);
            atm_nbr_meta[n + out_idx] = j;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        uint final_count = wg_count.load();
        atm_nbr_meta[i] = final_count;
        if (final_count > atm_cap)
            status[0].or(16u);
    }
}

// ============================================================================
// Entry 3: Periodic 2-Body Pair + Compact Neighbor-List 3-Body ATM (64 lanes/atom)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_periodic_pair_atm_main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    if (invalidPairAtmDims())
    {
        if (tid.x == 0u)
            status[0].or(1u);
        return;
    }

    uint n = params.counts0.x;
    uint pair_images = params.images.y;
    uint atm_images = params.images.z;
    uint c6_mode = params.flags.x;
    uint atm_cap = params.flags.y;
    bool computeSigma = params.flags.z != 0u;
    bool compensated = params.counts0.z != 0u;
    uint zero = params.counts0.w;
    bool atm_enabled = (params.atm.z != 0.0f) && (atm_images > 0u);

    uint i = gid.x + gid.y * params.flags.w;
    if (i >= n)
        return;

    uint lane = tid.x;
    Atom ai = atoms[i];
    bool valid_i = isFinite4(ai.position) && isFinite4(ai.descriptor) && ai.descriptor.z > 0.0f;
    if (!valid_i && lane == 0u)
        status[0].or(4u);

    Expansion sum = zeroExpansion();

    if (valid_i)
    {
        float3 pos_i = ai.position.xyz;
        float r4r2_i = ai.descriptor.z;
        float pair2 = params.cutoffs.y * params.cutoffs.y;
        uint pair_sites = n * pair_images;

        // Part 1: 2-body dispersion over pruned pair stencil [0..pair_images)
        for (uint site = lane; site < pair_sites; site += 64u)
        {
            uint t = site / n;
            uint j = site - t * n;
            if (j == i && t == 0u)
                continue;
            float3 pos_j = atoms[j].position.xyz;
            float3 rij = pos_i - pos_j - metadata[n + t].xyz;
            float a = dot(rij, rij);
            if (!isFinite1(a))
            {
                status[0].or(8u);
                continue;
            }
            if (a > pair2 || a < 1.0e-4f)
                continue;
            float4 desc_j = atoms[j].descriptor;
            if (!isFinite4(desc_j) || desc_j.z <= 0.0f)
            {
                status[0].or(4u);
                continue;
            }
            float4 cij = factors[i * n + j];
            if (!isFinite4(cij) || cij.x < 0.0f)
            {
                status[0].or(4u);
                continue;
            }
            float dij = sqrt(a);
            float rdij = sqrt(3.0f * r4r2_i * desc_j.z);
            bool bad = false;
            float2 kernel = pairKernel(dij, rdij, a, bad);
            if (bad)
            {
                status[0].or(2u);
                continue;
            }
            float3 g = -cij.x * (kernel.y / dij) * rij;
            float e_half = -0.5f * cij.x * kernel.x;
            Owned contrib;
            contrib.gi = float4((i != j) ? g : float3(0.0f), e_half);
            contrib.extra = float4(e_half, 0.0f, -kernel.x * cij.y, -kernel.x * cij.w);
            if (computeSigma)
            {
                contrib.sigma0 = float4(0.5f * g.x * rij, 0.0f);
                contrib.sigma1 = float4(0.5f * g.y * rij, 0.0f);
                contrib.sigma2 = float4(0.5f * g.z * rij, 0.0f);
            }
            else
            {
                contrib.sigma0 = float4(0.0f);
                contrib.sigma1 = float4(0.0f);
                contrib.sigma2 = float4(0.0f);
            }
            sum = accumulateOwned(sum, contrib, compensated, computeSigma, zero);
        }

        // Part 2: 3-body ATM over compact per-atom active neighbor list
        if (atm_enabled)
        {
            uint raw_count = atm_nbr_meta[i];
            uint count_i = min(raw_count, atm_cap);
            uint atm_plane = (c6_mode == 1u) ? (n * n) : 0u;
            bool atm_live = (c6_mode == 2u);
            float atm_cutoff = params.cutoffs.z;
            float atm2 = atm_cutoff * atm_cutoff;
            float atm_width = params.widths.y;
            bool screened = params.cutoffs.w == 1.0f;
            float atm_s9 = params.atm.z;
            float atm_alp = params.atm.w;
            float atm_alp_third = atm_alp * INV_THREE;
            float pair_a1 = params.pair.z;
            float pair_a2 = params.pair.w;
            uint row_base = i * atm_cap;

            for (uint m1 = lane; m1 < count_i; m1 += 64u)
            {
                float4 v1 = atm_nbr_vecs[row_base + m1];
                float3 rij = v1.xyz;
                float a = v1.w;
                uint j = atm_nbr_meta[n + row_base + m1];
                float r4r2_j = atoms[j].descriptor.z;
                if (!isFinite1(r4r2_j) || r4r2_j <= 0.0f)
                {
                    status[0].or(4u);
                    continue;
                }
                float4 cij = factors[atm_plane + i * n + j];
                if (!isFinite4(cij) || cij.x < 0.0f)
                {
                    status[0].or(4u);
                    continue;
                }
                if (cij.x == 0.0f)
                    continue;

                float dij = sqrt(a);
                float rdij = sqrt(3.0f * r4r2_i * r4r2_j);
                float sqrt_cij = sqrt(cij.x);
                float inv_cij = 1.0f / cij.x;
                float dcn_ij = cij.y * inv_cij;
                float dq_ij = atm_live ? (cij.w * inv_cij) : 0.0f;

                float r0_ij = pair_a1 * rdij + pair_a2;
                float edge_ij = 0.0f;
                float deriv_ij = 0.0f;
                if (screened)
                {
                    float2 d_ij = screenedDistance(dij, rdij);
                    if (d_ij.x <= 0.0f)
                    {
                        status[0].or(2u);
                        continue;
                    }
                    float ratio_ij = dij / d_ij.x;
                    edge_ij = ratio_ij * ratio_ij * ratio_ij;
                    deriv_ij = 3.0f * (1.0f - dij * d_ij.y / d_ij.x);
                }
                float2 sw0 = (atm_width > 0.0f) ? switchValue(dij, atm_cutoff, atm_width) : float2(1.0f, 0.0f);

                for (uint m2 = 0u; m2 < m1; ++m2)
                {
                    float4 v2 = atm_nbr_vecs[row_base + m2];
                    float3 rik = v2.xyz;
                    float b = v2.w;
                    float3 rjk = rik - rij;
                    float c = dot(rjk, rjk);
                    if (!isFinite1(c))
                    {
                        status[0].or(8u);
                        continue;
                    }
                    if (c > atm2 || c < 1.0e-4f)
                        continue;

                    uint k = atm_nbr_meta[n + row_base + m2];
                    float4 cik = factors[atm_plane + i * n + k];
                    float4 cjk = factors[atm_plane + j * n + k];
                    if (!isFinite4(cik) || !isFinite4(cjk) || cik.x < 0.0f || cjk.x < 0.0f)
                    {
                        status[0].or(4u);
                        continue;
                    }
                    if (cik.x == 0.0f || cjk.x == 0.0f)
                        continue;

                    float r4r2_k = atoms[k].descriptor.z;
                    if (!isFinite1(r4r2_k) || r4r2_k <= 0.0f)
                    {
                        status[0].or(4u);
                        continue;
                    }

                    float dik = sqrt(b);
                    float djk = sqrt(c);
                    float rdik = sqrt(3.0f * r4r2_i * r4r2_k);
                    float rdjk = sqrt(3.0f * r4r2_j * r4r2_k);

                    float abc = a * b * c;
                    float rprod = sqrt(abc);
                    float inv3 = 1.0f / (abc * rprod);
                    float inv5 = inv3 / abc;
                    float x = a + c - b;
                    float y = a - c + b;
                    float z = -a + c + b;
                    float xyz = x * y * z;
                    float angle = 0.375f * xyz * inv5 + inv3;
                    float base_la = 1.875f * xyz * inv5 + 3.0f * inv3;
                    float la_x = 0.75f * a * (y * z + x * z - x * y) * inv5 - base_la;
                    float la_y = 0.75f * b * (-y * z + x * z + x * y) * inv5 - base_la;
                    float la_z = computeSigma ? (0.75f * c * (y * z - x * z + x * y) * inv5 - base_la) : 0.0f;

                    float damping = 0.0f;
                    float3 log_damping = float3(0.0f);
                    if (screened)
                    {
                        float2 d_ik = screenedDistance(dik, rdik);
                        float2 d_jk = screenedDistance(djk, rdjk);
                        if (d_ik.x <= 0.0f || d_jk.x <= 0.0f)
                        {
                            status[0].or(2u);
                            continue;
                        }
                        float ratio_ik = dik / d_ik.x;
                        float ratio_jk = djk / d_jk.x;
                        float edge_ik = ratio_ik * ratio_ik * ratio_ik;
                        float edge_jk = ratio_jk * ratio_jk * ratio_jk;
                        float deriv_ik = 3.0f * (1.0f - dik * d_ik.y / d_ik.x);
                        float deriv_jk = 3.0f * (1.0f - djk * d_jk.y / d_jk.x);
                        damping = atm_s9 * edge_ij * edge_ik * edge_jk;
                        log_damping = damping * float3(deriv_ij, deriv_ik, deriv_jk);
                    }
                    else
                    {
                        float r0_ik = pair_a1 * rdik + pair_a2;
                        float r0_jk = pair_a1 * rdjk + pair_a2;
                        float power = pow(r0_ij * r0_ik * r0_jk / rprod, atm_alp_third);
                        float base = 1.0f / (1.0f + 6.0f * power);
                        damping = atm_s9 * base;
                        float ld = 2.0f * atm_s9 * atm_alp * power * base * base;
                        log_damping = float3(ld, ld, ld);
                    }

                    if (atm_width > 0.0f)
                    {
                        float2 sw1 = switchValue(dik, atm_cutoff, atm_width);
                        float2 sw2 = switchValue(djk, atm_cutoff, atm_width);
                        float prod = sw0.x * sw1.x * sw2.x;
                        log_damping = log_damping * prod +
                                      damping * float3(dij, dik, djk) * float3(sw0.y, sw1.y, sw2.y) *
                                          float3(sw1.x * sw2.x, sw0.x * sw2.x, sw0.x * sw1.x);
                        damping *= prod;
                    }

                    float c9 = sqrt_cij * sqrt(cik.x) * sqrt(cjk.x);
                    float energy = c9 * angle * damping;
                    float e_owned = INV_THREE * energy;
                    float rad_x = c9 * (la_x * damping + angle * log_damping.x) / a;
                    float rad_y = c9 * (la_y * damping + angle * log_damping.y) / b;
                    float3 gij = rad_x * rij;
                    float3 gik = rad_y * rik;

                    float inv_cik = 1.0f / cik.x;
                    float cn_i = 0.5f * energy * (dcn_ij + cik.y * inv_cik);
                    float q_i = atm_live ? (0.5f * energy * (dq_ij + cik.w * inv_cik)) : 0.0f;

                    Owned contrib;
                    contrib.gi = float4(gij + gik, e_owned);
                    contrib.extra = float4(0.0f, e_owned, cn_i, q_i);
                    if (computeSigma)
                    {
                        float rad_z = c9 * (la_z * damping + angle * log_damping.z) / c;
                        float3 gjk = rad_z * rjk;
                        contrib.sigma0 = float4(INV_THREE * (gij.x * rij + gik.x * rik + gjk.x * rjk), 0.0f);
                        contrib.sigma1 = float4(INV_THREE * (gij.y * rij + gik.y * rik + gjk.y * rjk), 0.0f);
                        contrib.sigma2 = float4(INV_THREE * (gij.z * rij + gik.z * rik + gjk.z * rjk), 0.0f);
                    }
                    else
                    {
                        contrib.sigma0 = float4(0.0f);
                        contrib.sigma1 = float4(0.0f);
                        contrib.sigma2 = float4(0.0f);
                    }
                    sum = accumulateOwned(sum, contrib, compensated, computeSigma, zero);
                }
            }
        }
    }

    partial_hi[lane] = sum.hi;
    partial_lo[lane] = sum.lo;
    GroupMemoryBarrierWithGroupSync();

    reduceOwnedStep(lane, 32u, compensated, computeSigma, zero);
    reduceOwnedStep(lane, 16u, compensated, computeSigma, zero);
    reduceOwnedStep(lane, 8u, compensated, computeSigma, zero);
    reduceOwnedStep(lane, 4u, compensated, computeSigma, zero);
    reduceOwnedStep(lane, 2u, compensated, computeSigma, zero);
    reduceOwnedStep(lane, 1u, compensated, computeSigma, zero);

    if (lane == 0u)
    {
        storeDirect(i, expandOwned(partial_hi[0]));
        storeDirect(n + i, expandOwned(partial_lo[0]));
    }
}

// ============================================================================
// Entry 4: Parallel Periodic CN-Chain Derivative Pass (64 lanes per atom)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_periodic_cn_chain_main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    if (invalidCnChainDims())
    {
        if (tid.x == 0u)
            status[0].or(1u);
        return;
    }

    uint n = params.counts0.x;
    uint cn_images = params.images.x;
    uint i = gid.x + gid.y * params.flags.w;
    if (i >= n)
        return;

    uint lane = tid.x;
    uint chargeLaw = params.counts0.y;
    bool compensated = params.counts0.z != 0u;
    uint zero = params.counts0.w;
    bool computeSigma = params.flags.z != 0u;
    float cn2 = params.cutoffs.x * params.cutoffs.x;

    Response h = direct[i];
    Response l = direct[n + i];
    float ci = h.cn.x + l.cn.x;
    float3 pos_i = positions[i].xyz;
    float2 meta_i = metadata[i].xy;

    Expansion delta = zeroExpansion();
    uint sites = n * cn_images;

    for (uint site = lane; site < sites; site += 64u)
    {
        uint t = site / n;
        uint j = site - t * n;
        if (j == i && t == 0u)
            continue;
        float3 v = pos_i - positions[j].xyz - metadata[n + t].xyz;
        float r2 = dot(v, v);
        if (r2 < 1.0e-4f || r2 > cn2)
            continue;
        float r = sqrt(r2);
        float cj = direct[j].cn.x + direct[n + j].cn.x;
        float2 meta_j = metadata[j].xy;
        float rc = meta_i.x + meta_j.x;
        float arg = -7.5f * (r - rc) / rc;
        float en = cnEnFactor(meta_i.y, meta_j.y, chargeLaw);
        float dcn_dr = -en * 7.5f / (rc * SQRT_PI) * exp(-arg * arg);
        float3 grad = (ci + cj) * (dcn_dr / r) * v;

        Owned term = zeroOwned();
        if (i != j)
            term.gi = float4(grad, 0.0f);
        if (computeSigma)
        {
            term.sigma0 = float4(0.5f * grad.x * v, 0.0f);
            term.sigma1 = float4(0.5f * grad.y * v, 0.0f);
            term.sigma2 = float4(0.5f * grad.z * v, 0.0f);
        }
        delta = accumulateChain(delta, term, compensated, computeSigma, zero);
    }

    partial_hi[lane] = delta.hi;
    partial_lo[lane] = delta.lo;
    GroupMemoryBarrierWithGroupSync();

    reduceChainStep(lane, 32u, compensated, computeSigma, zero);
    reduceChainStep(lane, 16u, compensated, computeSigma, zero);
    reduceChainStep(lane, 8u, compensated, computeSigma, zero);
    reduceChainStep(lane, 4u, compensated, computeSigma, zero);
    reduceChainStep(lane, 2u, compensated, computeSigma, zero);
    reduceChainStep(lane, 1u, compensated, computeSigma, zero);

    if (lane == 0u)
    {
        D4Sum4 g = d4_add4(D4Sum4(h.gi, l.gi), partial_hi[0].gi, compensated, zero);
        g = d4_add4(g, partial_lo[0].gi, compensated, zero);
        h.gi = g.hi;
        l.gi = g.lo;
        if (computeSigma)
        {
            D4Sum4 s0 = d4_add4(D4Sum4(h.sigma0, l.sigma0), partial_hi[0].sigma0, compensated, zero);
            s0 = d4_add4(s0, partial_lo[0].sigma0, compensated, zero);
            D4Sum4 s1 = d4_add4(D4Sum4(h.sigma1, l.sigma1), partial_hi[0].sigma1, compensated, zero);
            s1 = d4_add4(s1, partial_lo[0].sigma1, compensated, zero);
            D4Sum4 s2 = d4_add4(D4Sum4(h.sigma2, l.sigma2), partial_hi[0].sigma2, compensated, zero);
            s2 = d4_add4(s2, partial_lo[0].sigma2, compensated, zero);
            h.sigma0 = s0.hi;
            l.sigma0 = s0.lo;
            h.sigma1 = s1.hi;
            l.sigma1 = s1.lo;
            h.sigma2 = s2.hi;
            l.sigma2 = s2.lo;
        }
        else
        {
            h.sigma0 = float4(0.0f);
            l.sigma0 = float4(0.0f);
            h.sigma1 = float4(0.0f);
            l.sigma1 = float4(0.0f);
            h.sigma2 = float4(0.0f);
            l.sigma2 = float4(0.0f);
        }
        h.cn.z = atoms[i].descriptor.x;
        l.cn.z = 0.0f;
        result[2u + i] = h;
        result[2u + n + i] = l;
    }
}
