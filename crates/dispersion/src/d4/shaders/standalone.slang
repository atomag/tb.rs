// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../../shader_math.slang"
#include "precision.slang"

// CN provenance: dftd4/src/ncoord.rs, erf_count(KCN=7.5), K4/K5/K6.
// The geometry kernel supplies dE/dCN. This pass contracts its complete chain.
// All input charges are held fixed in Cartesian/strain derivatives.
// Config.counts: [n, charge_law, precision (0=F32, 1=Compensated), runtime_zero_mask].
// Config.cutoffs: [cn_cutoff, image_count (0=molecular), skip_sigma (nonzero=skip), 0].
struct Config
{
    uint4 counts;
    float4 cutoffs;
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

struct Pair1
{
    float hi;
    float lo;
};

struct Chain4
{
    float4 v0;
    float4 v1;
    float4 v2;
    float4 v3;
};

[[vk::binding(0, 0)]] ConstantBuffer<Config> config;
[[vk::binding(1, 0)]] RWStructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<float4> metadata;   // rcov,en,r4r2,0
[[vk::binding(3, 0)]] StructuredBuffer<Response> direct;   // hi[N],lo[N]
[[vk::binding(4, 0)]] RWStructuredBuffer<Response> result; // total hi/lo,atom hi[N],atom lo[N]
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(6, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(7, 0)]] StructuredBuffer<float> charges;

// Shared workgroup reduction buffers: 64 * 64 * 2 = 8192 bytes (<= 10240 B limit).
groupshared Chain4 wg_hi[64];
groupshared Chain4 wg_lo[64];

static const float CN_EN_SCALE = 4.10451;
static const float CN_EN_OFFSET = 19.08857;
static const float CN_EN_NEG_INV_2SIGMA2 = -1.0 / (2.0 * 11.28174 * 11.28174);
static const float CN_KCN_OVER_SQRT_PI = 7.5 / 1.772453850905516;

uint result_length()
{
    uint count, stride;
    result.GetDimensions(count, stride);
    return count;
}

uint positions_length()
{
    uint count, stride;
    positions.GetDimensions(count, stride);
    return count;
}

uint metadata_length()
{
    uint count, stride;
    metadata.GetDimensions(count, stride);
    return count;
}

uint direct_length()
{
    uint count, stride;
    direct.GetDimensions(count, stride);
    return count;
}

uint charges_length()
{
    uint count, stride;
    charges.GetDimensions(count, stride);
    return count;
}

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

bool finite(float x)
{
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float erf_value(float x)
{
    let a = abs(x);
    if (a == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p =
        t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - p * exp(-a * a));
}

float d4_round1(float value, uint zero)
{
    return asfloat(asuint(value) ^ zero);
}

Pair1 add1(Pair1 a, float value)
{
    if (config.counts.z == 0u)
    {
        return Pair1(a.hi + value, 0.0);
    }
    let zero = config.counts.w;
    let b = d4_round1(value, zero);
    let s = d4_round1(a.hi + b, zero);
    let order = abs(a.hi) >= abs(b);
    let large = select(order, a.hi, b);
    let small = select(order, b, a.hi);
    let residual = d4_round1(d4_round1(large - s, zero) + small, zero);
    return Pair1(s, d4_round1(a.lo + residual, zero));
}

typedef D4Sum4 Pair4;
Pair4 add4(Pair4 a, float4 b)
{
    if (config.counts.z == 0u)
    {
        return Pair4(a.hi + b, float4(0.0));
    }
    return d4_accumulate4(a, b, config.counts.w);
}

bool dimensions()
{
    let n = config.counts.x;
    return n > 0u && n <= atoms_length() && n <= positions_length() && n <= metadata_length() &&
           n <= charges_length() && n <= direct_length() / 2u && n + 1u <= result_length() / 2u &&
           uint(config.cutoffs.y) <= (metadata_length() - n) / 2u;
}

uint image_count()
{
    return max(1u, uint(config.cutoffs.y));
}

float3 image(uint t)
{
    if (config.cutoffs.y == 0.0)
    {
        return float3(0.0);
    }
    return metadata[config.counts.x + t].xyz;
}

float cn_en(float en_i, float en_j)
{
    if (config.counts.y == 3u)
    {
        return 1.0;
    }
    let d = abs(en_i - en_j) + CN_EN_OFFSET;
    return CN_EN_SCALE * exp(d * d * CN_EN_NEG_INV_2SIGMA2);
}

float cn_value(float2 meta_i, float2 meta_j, float r)
{
    let inv_rc = 1.0 / (meta_i.x + meta_j.x);
    let arg = 7.5 - r * (7.5 * inv_rc);
    return 0.5 * cn_en(meta_i.y, meta_j.y) * (1.0 + erf_value(arg));
}

float cn_deriv(float2 meta_i, float2 meta_j, float r)
{
    let inv_rc = 1.0 / (meta_i.x + meta_j.x);
    let arg = 7.5 - r * (7.5 * inv_rc);
    return -cn_en(meta_i.y, meta_j.y) * CN_KCN_OVER_SQRT_PI * inv_rc * exp(-arg * arg);
}

// 64-lane per-atom coordination number (dispatch n workgroups).
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_coordination_main(
    uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID,
    uint3 grid : NUM_WORKGROUPS)
{
    let lane = local.x;
    if (!dimensions())
    {
        if (lane == 0u)
        {
            status[0].or (1u);
        }
        return;
    }
    let n = config.counts.x;
    let i = group.x + group.y * grid.x;
    if (i >= n)
    {
        return;
    }

    let pos_i = positions[i];
    let chg_i = charges[i];
    let meta_i = metadata[i];
    let valid_i = finite4(pos_i) && all(abs(pos_i.xyz) <= float3(4096.0)) && finite(chg_i) &&
                  abs(chg_i) <= 128.0 && finite4(meta_i) && meta_i.x > 0.0 && meta_i.z > 0.0;
    if (!valid_i && lane == 0u)
    {
        status[0].or (4u);
    }

    let compensated = config.counts.z != 0u;
    let periodic = config.cutoffs.y != 0.0;
    let cn2 = config.cutoffs.x * config.cutoffs.x;
    var cn = Pair1(0.0, 0.0);

    if (valid_i)
    {
        let sites = n * image_count();
        for (var site = lane; site < sites; site += 64u)
        {
            var j = site;
            var shift = float3(0.0);
            if (periodic)
            {
                let t = site / n;
                j = site - t * n;
                shift = image(t);
                if (i == j && all(shift == float3(0.0)))
                {
                    continue;
                }
            }
            else if (i == j)
            {
                continue;
            }
            let v = pos_i.xyz - positions[j].xyz - shift;
            let r2 = dot(v, v);
            if (!finite(r2) || r2 < 1.0e-4)
            {
                status[0].or (2u);
                continue;
            }
            if (r2 > cn2)
            {
                continue;
            }
            cn = add1(cn, cn_value(meta_i.xy, metadata[j].xy, sqrt(r2)));
        }
    }

    wg_hi[lane].v0 = float4(cn.hi, cn.lo, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            if (compensated)
            {
                let a = wg_hi[lane].v0.xy;
                let b = wg_hi[lane + stride].v0.xy;
                let acc = add1(add1(Pair1(a.x, a.y), b.x), b.y);
                wg_hi[lane].v0 = float4(acc.hi, acc.lo, 0.0, 0.0);
            }
            else
            {
                wg_hi[lane].v0.x += wg_hi[lane + stride].v0.x;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u && valid_i)
    {
        let total = wg_hi[0].v0.xy;
        Atom a = (Atom)0;
        a.position = pos_i;
        a.descriptor = float4(total.x + total.y, chg_i, meta_i.z, 0.0);
        a.coefficients = float4(1.0, 0.0, 0.0, 0.0);
        a.adjoint = float4(0.0);
        atoms[i] = a;
    }
}

// 64-lane per-atom CN-chain derivative contraction (dispatch n workgroups).
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_cn_chain_main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let lane = local.x;
    if (!dimensions())
    {
        if (lane == 0u)
        {
            status[0].or (1u);
        }
        return;
    }
    let n = config.counts.x;
    let i = group.x + group.y * grid.x;
    if (i >= n)
    {
        return;
    }

    let compensated = config.counts.z != 0u;
    let skip_sigma = config.cutoffs.z != 0.0;
    let periodic = config.cutoffs.y != 0.0;
    let cn2 = config.cutoffs.x * config.cutoffs.x;
    let pos_i = positions[i].xyz;
    let meta_i = metadata[i].xy;
    var ci = direct[i].cn.x;
    if (compensated)
    {
        ci += direct[n + i].cn.x;
    }

    var g = Pair4(float4(0.0), float4(0.0));
    var s0 = Pair4(float4(0.0), float4(0.0));
    var s1 = Pair4(float4(0.0), float4(0.0));
    var s2 = Pair4(float4(0.0), float4(0.0));

    let sites = n * image_count();
    for (var site = lane; site < sites; site += 64u)
    {
        var j = site;
        var shift = float3(0.0);
        if (periodic)
        {
            let t = site / n;
            j = site - t * n;
            shift = image(t);
            if (i == j && all(shift == float3(0.0)))
            {
                continue;
            }
        }
        else if (i == j)
        {
            continue;
        }
        let v = pos_i - positions[j].xyz - shift;
        let r2 = dot(v, v);
        if (r2 < 1.0e-4 || r2 > cn2)
        {
            continue;
        }
        let inv_r = inverse_sqrt(r2);
        let r = r2 * inv_r;
        var cj = direct[j].cn.x;
        if (compensated)
        {
            cj += direct[n + j].cn.x;
        }
        let gradient = (ci + cj) * cn_deriv(meta_i, metadata[j].xy, r) * inv_r * v;
        if (i != j)
        {
            g = add4(g, float4(gradient, 0.0));
        }
        if (!skip_sigma)
        {
            s0 = add4(s0, float4(0.5 * gradient.x * v, 0.0));
            s1 = add4(s1, float4(0.5 * gradient.y * v, 0.0));
            s2 = add4(s2, float4(0.5 * gradient.z * v, 0.0));
        }
    }

    wg_hi[lane].v0 = g.hi;
    if (!skip_sigma)
    {
        wg_hi[lane].v1 = s0.hi;
        wg_hi[lane].v2 = s1.hi;
        wg_hi[lane].v3 = s2.hi;
    }
    if (compensated)
    {
        wg_lo[lane].v0 = g.lo;
        if (!skip_sigma)
        {
            wg_lo[lane].v1 = s0.lo;
            wg_lo[lane].v2 = s1.lo;
            wg_lo[lane].v3 = s2.lo;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (var stride = 32u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            if (compensated)
            {
                let p0 = add4(add4(Pair4(wg_hi[lane].v0, wg_lo[lane].v0), wg_hi[lane + stride].v0),
                              wg_lo[lane + stride].v0);
                wg_hi[lane].v0 = p0.hi;
                wg_lo[lane].v0 = p0.lo;
                if (!skip_sigma)
                {
                    let p1 = add4(add4(Pair4(wg_hi[lane].v1, wg_lo[lane].v1), wg_hi[lane + stride].v1),
                                  wg_lo[lane + stride].v1);
                    let p2 = add4(add4(Pair4(wg_hi[lane].v2, wg_lo[lane].v2), wg_hi[lane + stride].v2),
                                  wg_lo[lane + stride].v2);
                    let p3 = add4(add4(Pair4(wg_hi[lane].v3, wg_lo[lane].v3), wg_hi[lane + stride].v3),
                                  wg_lo[lane + stride].v3);
                    wg_hi[lane].v1 = p1.hi;
                    wg_lo[lane].v1 = p1.lo;
                    wg_hi[lane].v2 = p2.hi;
                    wg_lo[lane].v2 = p2.lo;
                    wg_hi[lane].v3 = p3.hi;
                    wg_lo[lane].v3 = p3.lo;
                }
            }
            else
            {
                wg_hi[lane].v0 += wg_hi[lane + stride].v0;
                if (!skip_sigma)
                {
                    wg_hi[lane].v1 += wg_hi[lane + stride].v1;
                    wg_hi[lane].v2 += wg_hi[lane + stride].v2;
                    wg_hi[lane].v3 += wg_hi[lane + stride].v3;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u)
    {
        var h = direct[i];
        var l = direct[n + i];
        var mg = add4(Pair4(h.gi, l.gi), wg_hi[0].v0);
        if (compensated)
        {
            mg = add4(mg, wg_lo[0].v0);
        }
        h.gi = mg.hi;
        l.gi = mg.lo;
        if (skip_sigma)
        {
            h.sigma0 = float4(0.0);
            l.sigma0 = float4(0.0);
            h.sigma1 = float4(0.0);
            l.sigma1 = float4(0.0);
            h.sigma2 = float4(0.0);
            l.sigma2 = float4(0.0);
        }
        else
        {
            var ms0 = add4(Pair4(h.sigma0, l.sigma0), wg_hi[0].v1);
            var ms1 = add4(Pair4(h.sigma1, l.sigma1), wg_hi[0].v2);
            var ms2 = add4(Pair4(h.sigma2, l.sigma2), wg_hi[0].v3);
            if (compensated)
            {
                ms0 = add4(ms0, wg_lo[0].v1);
                ms1 = add4(ms1, wg_lo[0].v2);
                ms2 = add4(ms2, wg_lo[0].v3);
            }
            h.sigma0 = ms0.hi;
            l.sigma0 = ms0.lo;
            h.sigma1 = ms1.hi;
            l.sigma1 = ms1.lo;
            h.sigma2 = ms2.hi;
            l.sigma2 = ms2.lo;
        }
        h.cn.z = atoms[i].descriptor.x;
        l.cn.z = 0.0;
        result[2u + i] = h;
        result[2u + n + i] = l;
    }
}

// 64-lane parallel tree reduction over atoms (dispatch [1, 1, 1]).
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_reduce_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    if (!dimensions())
    {
        if (lane == 0u)
        {
            status[0].or (1u);
        }
        return;
    }
    let n = config.counts.x;
    let compensated = config.counts.z != 0u;

    var s0 = Pair4(float4(0.0), float4(0.0));
    var s1 = Pair4(float4(0.0), float4(0.0));
    var s2 = Pair4(float4(0.0), float4(0.0));
    var s3 = Pair4(float4(0.0), float4(0.0));
    var s4 = Pair4(float4(0.0), float4(0.0));
    var s5 = Pair4(float4(0.0), float4(0.0));
    var s6 = Pair4(float4(0.0), float4(0.0));
    var s7 = Pair4(float4(0.0), float4(0.0));

    for (var i = lane; i < n; i += 64u)
    {
        let h = result[2u + i];
        let l = result[2u + n + i];
        if (!(finite4(h.gi) && finite4(h.gj) && finite4(h.gk) && finite4(h.sigma0) && finite4(h.sigma1) &&
              finite4(h.sigma2) && finite4(h.cn) && finite4(h.q) && finite4(l.gi) && finite4(l.gj) &&
              finite4(l.gk) && finite4(l.sigma0) && finite4(l.sigma1) && finite4(l.sigma2) &&
              finite4(l.cn) && finite4(l.q)))
        {
            status[0].or (8u);
        }
        s0 = add4(add4(s0, h.gi), l.gi);
        s1 = add4(add4(s1, h.gj), l.gj);
        s2 = add4(add4(s2, h.gk), l.gk);
        s3 = add4(add4(s3, h.sigma0), l.sigma0);
        s4 = add4(add4(s4, h.sigma1), l.sigma1);
        s5 = add4(add4(s5, h.sigma2), l.sigma2);
        s6 = add4(add4(s6, h.cn), l.cn);
        s7 = add4(add4(s7, h.q), l.q);
    }

    // Pass 1: reduce gi, gj, gk, sigma0
    wg_hi[lane] = Chain4(s0.hi, s1.hi, s2.hi, s3.hi);
    if (compensated)
    {
        wg_lo[lane] = Chain4(s0.lo, s1.lo, s2.lo, s3.lo);
    }
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            if (compensated)
            {
                let p0 = add4(add4(Pair4(wg_hi[lane].v0, wg_lo[lane].v0), wg_hi[lane + stride].v0),
                              wg_lo[lane + stride].v0);
                let p1 = add4(add4(Pair4(wg_hi[lane].v1, wg_lo[lane].v1), wg_hi[lane + stride].v1),
                              wg_lo[lane + stride].v1);
                let p2 = add4(add4(Pair4(wg_hi[lane].v2, wg_lo[lane].v2), wg_hi[lane + stride].v2),
                              wg_lo[lane + stride].v2);
                let p3 = add4(add4(Pair4(wg_hi[lane].v3, wg_lo[lane].v3), wg_hi[lane + stride].v3),
                              wg_lo[lane + stride].v3);
                wg_hi[lane] = Chain4(p0.hi, p1.hi, p2.hi, p3.hi);
                wg_lo[lane] = Chain4(p0.lo, p1.lo, p2.lo, p3.lo);
            }
            else
            {
                wg_hi[lane].v0 += wg_hi[lane + stride].v0;
                wg_hi[lane].v1 += wg_hi[lane + stride].v1;
                wg_hi[lane].v2 += wg_hi[lane + stride].v2;
                wg_hi[lane].v3 += wg_hi[lane + stride].v3;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    Chain4 out_hi0 = (Chain4)0;
    Chain4 out_lo0 = (Chain4)0;
    if (lane == 0u)
    {
        out_hi0 = wg_hi[0];
        if (compensated)
        {
            out_lo0 = wg_lo[0];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 2: reduce sigma1, sigma2, cn, q
    wg_hi[lane] = Chain4(s4.hi, s5.hi, s6.hi, s7.hi);
    if (compensated)
    {
        wg_lo[lane] = Chain4(s4.lo, s5.lo, s6.lo, s7.lo);
    }
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            if (compensated)
            {
                let p0 = add4(add4(Pair4(wg_hi[lane].v0, wg_lo[lane].v0), wg_hi[lane + stride].v0),
                              wg_lo[lane + stride].v0);
                let p1 = add4(add4(Pair4(wg_hi[lane].v1, wg_lo[lane].v1), wg_hi[lane + stride].v1),
                              wg_lo[lane + stride].v1);
                let p2 = add4(add4(Pair4(wg_hi[lane].v2, wg_lo[lane].v2), wg_hi[lane + stride].v2),
                              wg_lo[lane + stride].v2);
                let p3 = add4(add4(Pair4(wg_hi[lane].v3, wg_lo[lane].v3), wg_hi[lane + stride].v3),
                              wg_lo[lane + stride].v3);
                wg_hi[lane] = Chain4(p0.hi, p1.hi, p2.hi, p3.hi);
                wg_lo[lane] = Chain4(p0.lo, p1.lo, p2.lo, p3.lo);
            }
            else
            {
                wg_hi[lane].v0 += wg_hi[lane + stride].v0;
                wg_hi[lane].v1 += wg_hi[lane + stride].v1;
                wg_hi[lane].v2 += wg_hi[lane + stride].v2;
                wg_hi[lane].v3 += wg_hi[lane + stride].v3;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u)
    {
        let out_hi1 = wg_hi[0];
        Chain4 out_lo1 = (Chain4)0;
        if (compensated)
        {
            out_lo1 = wg_lo[0];
        }
        result[0] = Response(out_hi0.v0, out_hi0.v1, out_hi0.v2, out_hi0.v3, out_hi1.v0, out_hi1.v1,
                             out_hi1.v2, out_hi1.v3);
        result[1] = Response(out_lo0.v0, out_lo0.v1, out_lo0.v2, out_lo0.v3, out_lo1.v0, out_lo1.v1,
                             out_lo1.v2, out_lo1.v3);
    }
}
