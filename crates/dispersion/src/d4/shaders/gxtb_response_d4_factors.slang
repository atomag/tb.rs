// SPDX-License-Identifier: LGPL-3.0-or-later
#include "precision.slang"

// Shared species-compressed D4/D4S/revD4 interpolation and charge/CN derivatives.
// bases.w: 0=legacy revD4 geometry factor; 1=D4; 2=D4S; 3=full revD4.
// Optional bases.w flags: 0x100=atom-local D4 weights, 0x200=omit neutral,
// 0x400=triangular C6 dispatch for an exactly symmetric packed reference table.
// Mode zero accepts 0 or 0x400. Both use one weight plane and zero padding in C6.w.
// Unflagged modes preserve the legacy layouts. Full weights are live,dq[,neutral];
// C6 planes are live[,neutral], each vec4 storing [C6,dCN_i,dCN_j,dq_i].
// Source: disp/d4/rev_factor.rs::RevD4Factors::build (revd4 SI 165/167/175).
// Atom ABI matches gxtb_response_geometry_pairs; descriptor.x is the D4 CN.
// Immutable tables hold [CN,q,Gaussian multiplicity,inverse denominator], pair wf
// and the global reference C6 matrix. Only mode zero uses the fourth word.
// Dispatch weights first, then C6. WebGPU dispatch boundaries order storage hazards.
// Reset status once before the chain.
struct Params
{
    uint4 counts; // Atom, species, maximum reference and total reference counts.
    uint4 bases;  // Reference, weight and C6 offsets in floats, then model flags.
};

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
};

struct Species
{
    uint4 ref_info; // First reference, reference count and two unused words.
    float4 charge;  // Charge scaling coefficients a, b, c and d.
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<uint> atom_species;
[[vk::binding(3, 0)]] StructuredBuffer<Species> species;
[[vk::binding(4, 0)]] StructuredBuffer<float> tables;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> weights; // W,dW/dCN; (atom,species,ref)
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> factors; // C6,dC6/dCN_i,dC6/dCN_j,0; (i,j)
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint weights_length()
{
    uint count, stride;
    weights.GetDimensions(count, stride);
    return count;
}

uint tables_length()
{
    uint count, stride;
    tables.GetDimensions(count, stride);
    return count;
}

uint species_length()
{
    uint count, stride;
    species.GetDimensions(count, stride);
    return count;
}

uint factors_length()
{
    uint count, stride;
    factors.GetDimensions(count, stride);
    return count;
}

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

uint atom_species_length()
{
    uint count, stride;
    atom_species.GetDimensions(count, stride);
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

bool fits(uint a, uint b, uint limit)
{
    return a == 0u || b <= limit / a;
}

uint model_kind()
{
    return params.bases.w & 3u;
}

uint coupling_count()
{
    return select((params.bases.w & 256u) != 0u, 1u, params.counts.y);
}

uint coefficient_planes()
{
    return select(model_kind() == 0u || (params.bases.w & 512u) != 0u, 1u, 2u);
}

uint weight_planes()
{
    return select(model_kind() == 0u, 1u, 1u + coefficient_planes());
}

bool compact_mode()
{
    return (params.bases.w & 2048u) != 0u;
}

bool layout_ok()
{
    let n = params.counts.x;
    let u = params.counts.y;
    let m = params.counts.z;
    let nr = params.counts.w;
    let size = tables_length();
    if (n == 0u || u == 0u || m == 0u || nr == 0u || n > atoms_length() || n > atom_species_length() ||
        u > species_length() || any(params.bases.xyz > uint3(size)))
    {
        return false;
    }
    if (!fits(nr, 4u, size - params.bases.x) || !fits(u, u, size - params.bases.y) ||
        !fits(nr, nr, size - params.bases.z) || (!compact_mode() && !fits(n, n, factors_length())) ||
        (compact_mode() && !fits(n, 2u * m + 1u, factors_length())) ||
        !fits(coupling_count(), m, weights_length()))
    {
        return false;
    }
    if ((params.bases.w & ~3843u) != 0u ||
        (model_kind() == 0u && (params.bases.w & ~1024u) != 0u) ||
        ((params.bases.w & 256u) != 0u && model_kind() != 1u))
    {
        return false;
    }
    return fits(n, coupling_count() * m, weights_length() / weight_planes()) &&
           (compact_mode() || fits(n, n, factors_length() / coefficient_planes()));
}

bool valid_species(Species s)
{
    return s.ref_info.x <= params.counts.w && s.ref_info.y > 0u && s.ref_info.y <= params.counts.z &&
           s.ref_info.y <= params.counts.w - s.ref_info.x && finite4(s.charge);
}

float4 reference(uint global_ref)
{
    let base = params.bases.x + 4u * global_ref;
    return float4(tables[base], tables[base + 1u], tables[base + 2u], tables[base + 3u]);
}

// Exponential law: model/d4.rs::charge_scaling/zeta/dzeta.
// Tanh law: model/rev.rs::zeta_tanh/dzeta_tanh (SI 167/175).
float2 reference_charge_scale(float4 p, float qr, float q)
{
    if (!finite(q))
    {
        status[0].or (4u);
        return float2(0.0);
    }
    if (model_kind() == 3u)
    {
        let denominator = p.x + p.y * tanh(p.z * qr + p.w);
        if (!finite(denominator) || denominator == 0.0)
        {
            status[0].or (2u);
            return float2(0.0);
        }
        let inv_denom = 1.0 / denominator;
        let arg = p.z * q + p.w;
        let th = tanh(arg);
        var sech2 = 1.0 - th * th;
        if (abs(arg) > 2.0)
        {
            let e = exp(-2.0 * abs(arg));
            let inv1e = 1.0 / (1.0 + e);
            sech2 = 4.0 * e * inv1e * inv1e;
        }
        return float2(p.x + p.y * th, p.y * p.z * sech2) * inv_denom;
    }
    let qm = q + p.z;
    let qref = qr + p.z;
    if (qm < 0.0)
    {
        return float2(exp(p.x), 0.0);
    }
    if (qm == 0.0)
    {
        status[0].or (2u);
        return float2(0.0);
    }
    let inv_qm = 1.0 / qm;
    let qref_inv_qm = qref * inv_qm;
    let exponent = p.y * (1.0 - qref_inv_qm);
    if (exponent > 80.0)
    {
        return float2(0.0);
    }
    let e = exp(exponent);
    let scale = exp(p.x * (1.0 - e));
    if (scale == 0.0)
    {
        return float2(0.0);
    }
    return float2(scale, -p.x * p.y * e * scale * qref_inv_qm * inv_qm);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_d4_weights_main(
    uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    let index = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    let u = params.counts.y;
    let m = params.counts.z;
    let couplings = coupling_count();
    if (index >= n * couplings)
    {
        return;
    }
    let atom = index / couplings;
    let partner = index % couplings;
    let z = atom_species[atom];
    let weight_plane = n * couplings * m;
    for (var r = 0u; r < m; r += 1u)
    {
        weights[index * m + r] = float2(0.0);
        if (model_kind() != 0u)
        {
            weights[weight_plane + index * m + r] = float2(0.0);
            if (coefficient_planes() == 2u)
            {
                weights[2u * weight_plane + index * m + r] = float2(0.0);
            }
        }
    }
    if (z >= u)
    {
        status[0].or (1u);
        return;
    }
    let s = species[z];
    if (!valid_species(s))
    {
        status[0].or (1u);
        return;
    }
    let cn = atoms[atom].descriptor.x;
    let wf = tables[params.bases.y + z * u + partner];
    if (!finite(cn) || !finite(wf) || wf <= 0.0)
    {
        status[0].or (4u);
        return;
    }
    var maximum_log = -3.402823e38;
    var maximum_cn = 0.0;
    for (var r = 0u; r < s.ref_info.y; r += 1u)
    {
        let ref_value = reference(s.ref_info.x + r);
        if (!finite4(ref_value) || ref_value.z < 1.0 || ref_value.z > 64.0 ||
            floor(ref_value.z) != ref_value.z)
        {
            status[0].or (4u);
            return;
        }
        maximum_cn = max(maximum_cn, ref_value.x);
        let delta = cn - ref_value.x;
        maximum_log = max(maximum_log, -wf * delta * delta);
    }
    // Log-shifted evaluation prevents premature f32 underflow. The historical
    // all-Gaussians-underflow branch is retained at the f64 exponential limit.
    let underflow = maximum_log < -745.0;
    var norm = 0.0;
    var dnorm = 0.0;
    var inv_norm = 0.0;
    if (!underflow && s.ref_info.y > 1u)
    {
        let two_wf = 2.0 * wf;
        for (var r = 0u; r < s.ref_info.y; r += 1u)
        {
            let ref_value = reference(s.ref_info.x + r);
            let delta = ref_value.x - cn;
            let d2 = wf * delta * delta;
            let ngw = uint(ref_value.z);
            var val = exp(-d2 - maximum_log);
            var sum_w = val;
            var sum_kw = val;
            if (ngw > 1u)
            {
                let q_step = exp(-d2);
                for (var k = 2u; k <= ngw; k += 1u)
                {
                    val *= q_step;
                    sum_w += val;
                    sum_kw += float(k) * val;
                }
            }
            let raw_dw = two_wf * delta * sum_kw;
            norm += sum_w;
            dnorm += raw_dw;
            // This invocation exclusively owns the row; reuse it as normalization scratch.
            weights[index * m + r] = float2(sum_w, raw_dw);
        }
        inv_norm = 1.0 / norm;
    }
    for (var r = 0u; r < s.ref_info.y; r += 1u)
    {
        let ref_value = reference(s.ref_info.x + r);
        var w = 1.0;
        var dw = 0.0;
        if (s.ref_info.y > 1u)
        {
            if (underflow)
            {
                w = select(abs(maximum_cn - ref_value.x) < 1.0e-12, 1.0, 0.0);
            }
            else
            {
                let raw = weights[index * m + r];
                w = raw.x * inv_norm;
                dw = (raw.y - w * dnorm) * inv_norm;
            }
        }
        if (model_kind() == 0u)
        {
            // The weight and its CN derivative share the SI Eq. 167 inverse.
            if (ref_value.w == 0.0)
            {
                status[0].or (2u);
                return;
            }
            let value = float2(w, dw) * ref_value.w;
            if (!finite(value.x) || !finite(value.y))
            {
                status[0].or (8u);
                return;
            }
            weights[index * m + r] = value;
        }
        else
        {
            let live = reference_charge_scale(s.charge, ref_value.y, atoms[atom].descriptor.y);
            let value = float4(w * live.x, dw * live.x, w * live.y, 0.0);
            if (!finite4(value))
            {
                status[0].or (8u);
                return;
            }
            weights[index * m + r] = value.xy;
            weights[weight_plane + index * m + r] = value.zw;
            if (coefficient_planes() == 2u)
            {
                let neutral = reference_charge_scale(s.charge, ref_value.y, 0.0);
                let zero = float2(w, dw) * neutral.x;
                if (!finite(zero.x) || !finite(zero.y))
                {
                    status[0].or (8u);
                    return;
                }
                weights[2u * weight_plane + index * m + r] = zero;
            }
        }
    }
}

// Successful contractions overwrite every pair. Clear the first plane only on failure.
void clear_pair(uint i, uint j, uint n, bool symmetric)
{
    factors[i * n + j] = float4(0.0);
    if (symmetric && i != j)
    {
        factors[j * n + i] = float4(0.0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_d4_c6_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    if (!layout_ok())
    {
        status[0].or (1u);
        return;
    }
    let ordinal = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    let u = params.counts.y;
    let m = params.counts.z;
    let symmetric = (params.bases.w & 1024u) != 0u;
    let count = select(symmetric, n * (n + 1u) / 2u, n * n);
    if (ordinal >= count)
    {
        return;
    }
    var i = ordinal / n;
    var j = ordinal % n;
    if (symmetric)
    {
        i = uint((sqrt(float(8u * ordinal + 1u)) - 1.0) * 0.5);
        if (i * (i + 1u) / 2u > ordinal)
        {
            i -= 1u;
        }
        if ((i + 1u) * (i + 2u) / 2u <= ordinal)
        {
            i += 1u;
        }
        j = ordinal - i * (i + 1u) / 2u;
    }
    let index = i * n + j;
    if (status[0].load() != 0u)
    {
        clear_pair(i, j, n, symmetric);
        return;
    }
    let zi = atom_species[i];
    let zj = atom_species[j];
    if (zi >= u || zj >= u)
    {
        clear_pair(i, j, n, symmetric);
        status[0].or (1u);
        return;
    }
    let si = species[zi];
    let sj = species[zj];
    if (!valid_species(si) || !valid_species(sj))
    {
        clear_pair(i, j, n, symmetric);
        status[0].or (1u);
        return;
    }
    let full = model_kind() != 0u;
    let couplings = coupling_count();
    let weight_plane = n * couplings * m;
    let partner_i = select(couplings == 1u, 0u, zj);
    let partner_j = select(couplings == 1u, 0u, zi);
    let offset_i = (i * couplings + partner_i) * m;
    let offset_j = (j * couplings + partner_j) * m;
    // Both charge states use the same reference matrix. Contract each row once.
    // The neutral plane has no charge derivative. Its spare lane holds dq_j
    // for the reciprocal live pair when the reference matrix is symmetric.
    let neutral = coefficient_planes() == 2u;
    let mirror = symmetric && i != j;
    let reverse_charge = mirror && full;
    let has_extra = neutral || reverse_charge;
    let neutral_base = 2u * weight_plane;
    let mask = si.ref_info.z;
    let c6_col = params.bases.z + sj.ref_info.x;
    D4Sum4 live = (D4Sum4)0;
    D4Sum4 extra = (D4Sum4)0;
    for (var r = 0u; r < si.ref_info.y; r += 1u)
    {
        let wi = weights[offset_i + r];
        let c6_row = c6_col + (si.ref_info.x + r) * params.counts.w;
        var sum = float2(0.0);
        var neutral_sum = float2(0.0);
        var dqj = 0.0;
        for (var t = 0u; t < sj.ref_info.y; t += 1u)
        {
            let c6 = tables[c6_row + t];
            sum += c6 * weights[offset_j + t];
            if (neutral)
            {
                neutral_sum += c6 * weights[neutral_base + offset_j + t];
            }
            if (reverse_charge)
            {
                dqj += c6 * weights[weight_plane + offset_j + t].x;
            }
        }
        var live_term = float4(wi * sum.x, wi.x * sum.y, 0.0);
        if (full)
        {
            live_term.w = weights[weight_plane + offset_i + r].x * sum.x;
        }
        live = d4_accumulate4(live, live_term, mask);
        if (has_extra)
        {
            var term = float4(0.0, 0.0, 0.0, wi.x * dqj);
            if (neutral)
            {
                let ni = weights[neutral_base + offset_i + r];
                term.xyz = float3(ni * neutral_sum.x, ni.x * neutral_sum.y);
            }
            extra = d4_accumulate4(extra, term, mask);
        }
    }
    let value = d4_round4(live.hi + live.lo, mask);
    var other = float4(0.0);
    if (has_extra)
    {
        other = d4_round4(extra.hi + extra.lo, mask);
    }
    if (!finite4(value) || !finite4(other))
    {
        clear_pair(i, j, n, symmetric);
        status[0].or (8u);
        return;
    }
    factors[index] = value;
    if (neutral)
    {
        factors[n * n + index] = float4(other.xyz, 0.0);
    }
    if (mirror)
    {
        let reverse = j * n + i;
        factors[reverse] = float4(value.xzy, other.w);
        if (neutral)
        {
            factors[n * n + reverse] = float4(other.xzy, 0.0);
        }
    }
}

// Internal molecular D4 feature representation. One header and two vec4s
// per active reference replace a full N*N plane. Reference-model C6 remains
// in the existing immutable tables allocation. No host pair-list transfer.
// This is selected only by the independent EEQ GPU compact path; the normal
// C6 matrix ABI and all legacy integration entry points remain unchanged.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_d4_compact_main(
    uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    if (!layout_ok() || !compact_mode() || model_kind() != 1u || coupling_count() != 1u)
    {
        status[0].or (1u);
        return;
    }
    let n = params.counts.x;
    let i = gid.x + gid.y * grid.x * 64u;
    if (i >= n)
    {
        return;
    }
    let m = params.counts.z;
    let sid = atom_species[i];
    if (sid >= params.counts.y)
    {
        status[0].or (1u);
        return;
    }
    let s = species[sid];
    if (!valid_species(s))
    {
        status[0].or (1u);
        return;
    }
    let weight_plane = n * m;
    let base = i * (2u * m + 1u);
    factors[base] = asfloat(uint4(s.ref_info.x, s.ref_info.y, params.bases.z, params.counts.w));
    for (var r = 0u; r < m; r += 1u)
    {
        let w = weights[i * m + r];
        let dq = weights[weight_plane + i * m + r].x;
        var neutral_w = w;
        if (coefficient_planes() == 2u)
        {
            neutral_w = weights[2u * weight_plane + i * m + r];
        }
        factors[base + 1u + 2u * r] = float4(w.x, w.y, dq, neutral_w.x);
        factors[base + 2u + 2u * r] = float4(neutral_w.y, 0.0, 0.0, 0.0);
    }
}
