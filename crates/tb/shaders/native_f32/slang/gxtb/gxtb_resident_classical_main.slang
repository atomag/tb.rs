#include "common/intrinsics.slang"
// Finite-system ATM energy follows D4Dispersion::compute_non_scf_energies.
// Each atom owns one third of every distinct triple containing that atom.
struct ClassicalParams
{
    uint4 counts;
    float4 damping;
    float4 screening;
    float4 cutoff; // radius, numerical switch width; width=0 retains hard cutoff
};

[[vk::binding(0, 0)]] ConstantBuffer<ClassicalParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<float> c6;
[[vk::binding(3, 0)]] StructuredBuffer<float2> increments;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> atom_words;
[[vk::binding(5, 0)]] StructuredBuffer<float2> electronic_energy;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> final_energy;

groupshared float2 partial[256];

// Preserve TwoSum rounding boundaries under the native backend's fast-math.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.counts.y);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return float2(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

float2 add_ds(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

// Same approximation as the native AES and shell-potential kernels.

float portable_erf(float value)
{
    let magnitude = abs(value);
    if (magnitude == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * magnitude);
    let polynomial =
        t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(value >= 0.0, result, -result);
}

float screened_edge(float distance, float reference)
{
    let screen =
        0.5 * (1.0 + portable_erf(-params.screening.x * (distance - params.screening.y * reference)));
    let denominator = distance + (params.damping.z * reference + params.damping.w) * screen;
    let ratio = distance / denominator;
    return ratio * ratio * ratio;
}

// Same quintic as disp/d4/mod.rs::smooth_cutoff; this is an explicit
// numerical truncation policy, separate from the physical damping law.

float cutoff_switch(float distance)
{
    let width = params.cutoff.y;
    if (width == 0.0 || distance <= params.cutoff.x - width)
    {
        return 1.0;
    }
    if (distance >= params.cutoff.x)
    {
        return 0.0;
    }
    let x = (params.cutoff.x - distance) / width;
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x));
}

// The first 2*n words retain the original atom-energy byte layout. Each
// workgroup owns a disjoint row of ordered neighbor indices in the suffix.

void store_atom_energy(uint atom, float2 value)
{
    let bits = asuint(value);
    atom_words[2u * atom] = bits.x;
    atom_words[2u * atom + 1u] = bits.y;
}

float2 load_atom_energy(uint atom)
{
    return asfloat(uint2(atom_words[2u * atom], atom_words[2u * atom + 1u]));
}

struct AtmFactors
{
    float angular;
    float damping;
    float c9;
    uint accepted;
};

groupshared uint neighbor_scan[64];
groupshared float triangle_angular[64];
groupshared float triangle_damping[64];
groupshared float triangle_c9[64];
groupshared uint triangle_accepted[64];

AtmFactors atm_triangle_factors(uint atom, uint j, uint k)
{
    let n = params.counts.x;
    let a = max(atom, max(j, k));
    let c = min(atom, min(j, k));
    let b = atom + j + k - a - c;
    // Keep the original displacement and dot-product expressions.
    // The outer i-j calculation serves only the candidate guard.
    let ab = atoms[b].xyz - atoms[a].xyz;
    let ac = atoms[c].xyz - atoms[a].xyz;
    let bc = atoms[c].xyz - atoms[b].xyz;
    let ab2 = dot(ab, ab);
    let ac2 = dot(ac, ac);
    let bc2 = dot(bc, bc);
    if (min(ab2, min(ac2, bc2)) < 2.220446049250313e-16 || max(ab2, max(ac2, bc2)) > params.damping.x)
    {
        return AtmFactors(0.0, 0.0, 0.0, 0u);
    }
    // Retain the canonical radial expression in each triangle.
    // Hoisting these values changes native shader rounding for real elements.
    let rab = sqrt(3.0 * atoms[b].w * atoms[a].w);
    let rac = sqrt(3.0 * atoms[c].w * atoms[a].w);
    let rbc = sqrt(3.0 * atoms[c].w * atoms[b].w);
    let r2 = ab2 * ac2 * bc2;
    let r1 = sqrt(r2);
    let r3 = r2 * r1;
    let r5 = r3 * r2;
    float damping = (float)0;
    if (params.screening.w != 0.0)
    {
        damping = params.damping.y * screened_edge(sqrt(ab2), rab) * screened_edge(sqrt(ac2), rac) *
                  screened_edge(sqrt(bc2), rbc);
    }
    else
    {
        let r0 = (params.damping.z * rab + params.damping.w) * (params.damping.z * rac + params.damping.w) *
                 (params.damping.z * rbc + params.damping.w);
        damping = params.damping.y / (1.0 + 6.0 * pow(r0 / r1, params.screening.z));
    }
    damping *= cutoff_switch(sqrt(ab2)) * cutoff_switch(sqrt(ac2)) * cutoff_switch(sqrt(bc2));
    let angular = 0.375 * (ab2 + bc2 - ac2) * (ab2 - bc2 + ac2) * (-ab2 + bc2 + ac2) / r5 + 1.0 / r3;
    let c9 = sqrt(abs(c6[b * n + a] * c6[c * n + a] * c6[c * n + b]));
    return AtmFactors(angular, damping, c9, 1u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_resident_classical_main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    let atom = group.x;
    let lane = local.x;
    let n = params.counts.x;
    if (atom >= n)
    {
        return;
    }
    var energy = increments[atom];
    if (n >= 3u && params.damping.y != 0.0)
    {
        // One workgroup owns a contiguous row; each tile writes in atom order.
        let neighbor_base = 2u * n + atom * n;
        var degree = 0u;
        let candidate_cutoff = params.damping.x * (1.0 + 8.0 * 1.1920928955078125e-7);
        for (var base = 0u; base < n; base += 64u)
        {
            let j = base + lane;
            var present = 0u;
            if (j < n && j != atom)
            {
                let lower = min(atom, j);
                let upper = max(atom, j);
                let ij = atoms[lower].xyz - atoms[upper].xyz;
                let ij2 = dot(ij, ij);
                if (!(ij2 > candidate_cutoff))
                {
                    present = 1u;
                }
            }
            neighbor_scan[lane] = present;
            GroupMemoryBarrierWithGroupSync();
            for (var offset = 1u; offset < 64u; offset *= 2u)
            {
                let current = neighbor_scan[lane];
                var previous = 0u;
                if (lane >= offset)
                {
                    previous = neighbor_scan[lane - offset];
                }
                GroupMemoryBarrierWithGroupSync();
                neighbor_scan[lane] = current + previous;
                GroupMemoryBarrierWithGroupSync();
            }
            let prefix = neighbor_scan[lane];
            if (present != 0u)
            {
                atom_words[neighbor_base + degree + prefix - 1u] = j;
            }
            degree += uniform_load(neighbor_scan[63u]);
        }
        // Neighbor slots are written by other lanes of this workgroup.
        storage_barrier();
        for (var local_j = 1u; local_j < degree; local_j += 1u)
        {
            let j = atom_words[neighbor_base + local_j];
            for (var base = 0u; base < local_j; base += 64u)
            {
                let local_k = base + lane;
                var factors = AtmFactors(0.0, 0.0, 0.0, 0u);
                if (local_k < local_j)
                {
                    let k = atom_words[neighbor_base + local_k];
                    factors = atm_triangle_factors(atom, j, k);
                }
                triangle_angular[lane] = factors.angular;
                triangle_damping[lane] = factors.damping;
                triangle_c9[lane] = factors.c9;
                triangle_accepted[lane] = factors.accepted;
                GroupMemoryBarrierWithGroupSync();
                if (lane == 0u)
                {
                    let count = min(64u, local_j - base);
                    for (var slot = 0u; slot < count; slot += 1u)
                    {
                        if (triangle_accepted[slot] != 0u)
                        {
                            // Keep the original product inside add_ds to preserve contraction.
                            let angular = triangle_angular[slot];
                            let damping = triangle_damping[slot];
                            let c9 = triangle_c9[slot];
                            energy = add_ds(energy, float2(angular * damping * c9 / 3.0, 0.0));
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }
    if (lane == 0u)
    {
        store_atom_energy(atom, energy);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_final_energy_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    var value = float2(0.0);
    if (lane < params.counts.x)
    {
        value = load_atom_energy(lane);
    }
    for (var atom = lane + 256u; atom < params.counts.x; atom += 256u)
    {
        value = add_ds(value, load_atom_energy(atom));
    }
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 128u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let total = add_ds(partial[0], electronic_energy[0]);
        final_energy[0] = float4(partial[0], total);
    }
}

[[vk::binding(7, 0)]] StructuredBuffer<float4> periodic_records;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_d4_lattice_energy_main(uint3 id : SV_DispatchThreadID)
{
    let n = params.counts.x;
    let atom = id.x;
    if (atom >= n)
    {
        return;
    }
    let value = float2(periodic_records[8u * atom + 2u].w, periodic_records[8u * (n + atom) + 2u].w);
    store_atom_energy(atom, add_ds(increments[atom], value));
}
