// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../../shader_math.slang"
// Molecular and periodic D3 share the buffer layout and damping functions.
struct Config
{
    uint4 dims;     // N, species, reserved, periodic axis mask (periodic extension only)
    float4 scales;  // s6, s8, s9, alp+2
    float4 damping; // scheme-specific p1..p4
    float4 cutoffs; // CN^2, two-body^2, ATM^2, reserved
    uint4 flags;    // damping scheme 0..5, periodic energy-derivative convention, reserved, reserved
};

struct Atom
{
    float4 radial; // covalent radius, r4r2
    uint4 info;    // species, number of references, highest reference, Z
    float4 refs[2];
};

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] StructuredBuffer<float4> pos;
[[vk::binding(2, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(3, 0)]] StructuredBuffer<float> tables;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> weights; // 7 w, 7 dw, CN, error per atom
// Molecular: ATM adjacency bitmask, ceil(N/32) words per atom row (bit k of row i: r_ik <= ATM cutoff).
// Periodic extension: basis-pair records [sqrt(C6), dC6/dCN_i/sqrt(C6), dC6/dCN_j/sqrt(C6), R0] as f32 bits.
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> link;
// Molecular: 2 records per atom [E, pair, ATM, 0], [gradient, dE/dCN], then the species
// projections Y_a^s[b] = sum_r w_a[r] C6ref(s_a, s; r, b), two vec4 per (atom, species),
// slot 7 = R0(s_a, s) = 4/3 R_vdW. C6_ab = Y_a^{s_b} . w_b and dC6_ab/dCN_b = Y_a^{s_b} . dw_b.
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> partial;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> output; // header 5 vectors + 2/atom
groupshared float4 red0[64];
groupshared float4 red1[64];
groupshared float4 red2[64];
groupshared float4 red3[64];
groupshared float4 red4[64];

bool valid_position(float3 p)
{
    return all((asuint(p) & uint3(0x7f800000u)) != uint3(0x7f800000u)) && all(abs(p) <= float3(4096.0));
}

float ref_cn(uint i, uint r)
{
    return atoms[i].refs[r / 4u][r % 4u];
}

// Stable sigmoid: exp is evaluated only at a nonpositive argument.
float2 sigmoid(float t)
{
    let e = exp(-abs(t));
    let q = 1.0 / (1.0 + e);
    return float2(select(t >= 0.0, q, e * q), e * q * q);
}

// Seven reference weights (offset 0) or CN derivatives (offset 7), slot 7 zeroed so the
// R0 slot of a projection never contributes to a dot product.
struct Ref8
{
    float4 lo;
    float4 hi;
};

Ref8 load_ref8(uint i, uint offset)
{
    let b = 16u * i + offset;
    return Ref8(float4(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]),
                float4(weights[b + 4u], weights[b + 5u], weights[b + 6u], 0.0));
}

uint proj_base(uint a, uint s)
{
    return 2u * cfg.dims.x + 2u * (a * cfg.dims.y + s);
}

float dot8(float4 lo, float4 hi, Ref8 w)
{
    return dot(lo, w.lo) + dot(hi, w.hi);
}

// Owner-side ATM triangle, SymPy-verified against damping/atm.f90 (see module docs).
// x,y,z: squared distances ij, ik, jk; ir*: inverse distances; r0: R0ij R0ik R0jk;
// s9s = s9 sqrt(C6ij); s9d = s9 dsC6ij / 2; sik, dik: sqrt(C6ik) and dC6ik/dCN_i/sqrt(C6ik);
// sjk = sqrt(C6jk). Cosines are dimensionless, so every intermediate stays inside
// [1e-35, 1e35] for r in [0.01, 4096] bohr; e = 2^-|s| in [0, 1] is the only value that may
// underflow, which is the exact f -> 0 or 1 - f -> 0 limit. One division per triangle.
// Returns the full triangle energy, owner dE/dCN_i and W*L_x, W*L_y with
// grad_i = -2 (W L_x / r_ij) u_ij - 2 (W L_y / r_ik) u_ik and owner sigma W (L_x u_ij u_ij + L_y u_ik u_ik).
struct AtmTerm
{
    float energy;
    float dedcn;
    float wlx;
    float wly;
};

static const float LOG2_6 = 2.584962500721156;
AtmTerm atm_triangle(float x, float y, float z, float irij, float irik, float irjk, float r0, float s9s,
                     float s9d, float sik, float dik, float sjk)
{
    let hi = irij * irik;
    let hj = irij * irjk;
    let hk = irik * irjk;
    let ci = (x + y - z) * (0.5 * hi);
    let cj = (x + z - y) * (0.5 * hj);
    let ck = (y + z - x) * (0.5 * hk);
    let q = hi * irjk;
    let cc = ci * cj * ck;
    let a1 = 1.0 + 3.0 * cc;
    // 6 (R0/(r_ij r_ik r_jk))^((alp+2)/3) = 2^s; logistic evaluated at -|s|.
    let s = log2(r0 * q) * (cfg.scales.w / 3.0) + LOG2_6;
    let e = exp2(-abs(s));
    let d = 1.0 / (1.0 + e);
    let ed = e * d;
    let f = select(s >= 0.0, ed, d);
    let g6 = select(s >= 0.0, d, ed); // 1 - f = 6 p f
    let fq = f * (q * q * q);
    let w = s9s * sik * sjk * fq;
    let base = (cfg.scales.w / 6.0) * a1 * g6 - 1.5 - 7.5 * cc;
    let mi = hi * cj * ck;
    let mj = hj * ci * ck;
    let mk = hk * ci * cj;
    AtmTerm result_value = (AtmTerm)0;
    result_value.energy = w * a1;
    result_value.dedcn = sjk * fq * a1 * (s9d * sik + 0.5 * s9s * dik);
    result_value.wlx = w * (base + 1.5 * x * (mi + mj - mk));
    result_value.wly = w * (base + 1.5 * y * (mi + mk - mj));
    return result_value;
}

// Return (energy factor, radial gradient factor, dE_pair/dC6) for one pair.
// The radial scalar multiplies C6*r_vec. Zero-family powers use log/sigmoid
// identities; BJ/CSO denominators use a common scale; Z keeps the C6-dependent
// denominator derivative explicit for the coordination-number chain rule.
float3 pair_damping(uint i, uint j, float x, float ratio, float rvdw, float c6)
{
    let scheme = cfg.flags.x;
    let inv2 = 1.0 / x;
    let inv6r = inv2 * inv2 * inv2;
    let inv8r = inv6r * inv2;
    let r = sqrt(x);
    if (scheme == 0u)
    {
        let r0 = cfg.damping.x * sqrt(ratio) + cfg.damping.y;
        let scale = max(x, r0 * r0);
        let u = x / scale;
        let d = r0 * r0 / scale;
        let invs = 1.0 / scale;
        let invs3 = invs * invs * invs;
        let inv6 = invs3 / (u * u * u + d * d * d);
        let inv8 = invs3 * invs / (u * u * u * u + d * d * d * d);
        let ef = cfg.scales.x * inv6 + cfg.scales.y * ratio * inv8;
        let gf = -6.0 * cfg.scales.x * (x * inv6) * (x * inv6) -
                 8.0 * cfg.scales.y * ratio * (x * inv8) * (x * inv8) * x;
        return float3(ef, gf, -ef);
    }

    let alp6 = cfg.scales.w - 2.0;
    let alp8 = cfg.scales.w;
    let log6 = 1.791759469228055;
    if (scheme == 1u)
    {
        let s6 = sigmoid(alp6 * log(r / (cfg.damping.x * rvdw)) - log6);
        let s8 = sigmoid(alp8 * log(r / (cfg.damping.y * rvdw)) - log6);
        let ef = cfg.scales.x * s6.x * inv6r + cfg.scales.y * ratio * s8.x * inv8r;
        let g6 = (-6.0 * s6.x + alp6 * s6.y) * inv6r * inv2;
        let g8 = (-8.0 * s8.x + alp8 * s8.y) * inv8r * inv2;
        return float3(ef, cfg.scales.x * g6 + cfg.scales.y * ratio * g8, -ef);
    }
    if (scheme == 2u)
    {
        let beta = cfg.damping.z;
        let base6 = r / (cfg.damping.x * rvdw) + beta * rvdw;
        let base8 = r / (cfg.damping.y * rvdw) + beta * rvdw;
        let s6 = sigmoid(alp6 * log(base6) - log6);
        let s8 = sigmoid(alp8 * log(base8) - log6);
        let ef = cfg.scales.x * s6.x * inv6r + cfg.scales.y * ratio * s8.x * inv8r;
        let d6 = x + cfg.damping.x * beta * rvdw * rvdw * r;
        let d8 = x + cfg.damping.y * beta * rvdw * rvdw * r;
        let g6 = (-6.0 * s6.x * inv2 + alp6 * s6.y / d6) * inv6r;
        let g8 = (-8.0 * s8.x * inv2 + alp8 * s8.y / d8) * inv8r;
        return float3(ef, cfg.scales.x * g6 + cfg.scales.y * ratio * g8, -ef);
    }
    if (scheme == 3u)
    {
        let r0 = cfg.damping.x * sqrt(ratio) + cfg.damping.y;
        let beta = cfg.damping.z;
        let s6 = sigmoid((beta + 6.0) * log(r / r0));
        let s8 = sigmoid((beta + 8.0) * log(r / r0));
        let ef = cfg.scales.x * s6.x * inv6r + cfg.scales.y * ratio * s8.x * inv8r;
        let g6 = (-6.0 * s6.x + (beta + 6.0) * s6.y) * inv6r * inv2;
        let g8 = (-8.0 * s8.x + (beta + 8.0) * s8.y) * inv8r * inv2;
        return float3(ef, cfg.scales.x * g6 + cfg.scales.y * ratio * g8, -ef);
    }
    if (scheme == 4u)
    {
        let reference_radius = sqrt(ratio);
        let r0 = cfg.damping.z * reference_radius + cfg.damping.w;
        let scale_r2 = max(x, r0 * r0);
        let u = x / scale_r2;
        let d = r0 * r0 / scale_r2;
        let invs = 1.0 / scale_r2;
        let invs3 = invs * invs * invs;
        let inv6 = invs3 / (u * u * u + d * d * d);
        let blend = sigmoid(cfg.damping.y * reference_radius - r);
        let sigma = cfg.scales.x + cfg.damping.x * blend.x;
        let dsigma = -cfg.damping.x * blend.y / r;
        let dinv6 = -6.0 * (x * inv6) * (x * inv6);
        let ef = sigma * inv6;
        return float3(ef, dsigma * inv6 + sigma * dinv6, -ef);
    }
    let species_sum = float(atoms[i].info.x + atoms[j].info.x + 2u);
    let zradius = cfg.damping.x / species_sum;
    let r6 = x * x * x;
    let r8 = r6 * x;
    let q6 = zradius * c6;
    let q8 = zradius * c6 * ratio;
    let scale6 = max(r6, q6);
    let scale8 = max(r8, q8);
    let inv6 = (1.0 / scale6) / (r6 / scale6 + q6 / scale6);
    let inv8 = (1.0 / scale8) / (r8 / scale8 + q8 / scale8);
    let ef = cfg.scales.x * inv6 + cfg.scales.y * ratio * inv8;
    let gf = -6.0 * cfg.scales.x * x * x * inv6 * inv6 - 8.0 * cfg.scales.y * ratio * r6 * inv8 * inv8;
    let dc6 = -(cfg.scales.x * r6 * inv6 * inv6 + cfg.scales.y * ratio * r8 * inv8 * inv8);
    return float3(ef, gf, dc6);
}
