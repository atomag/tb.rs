#define GXTB_D4_CUTOFF_ONLY
#include "../../../../../dispersion/src/d4/shaders/gxtb_response_d4_geometry.slang"
#undef GXTB_D4_CUTOFF_ONLY

struct Channel
{
    uint4 counts;
    float4 law;
    float4 cell[3];
};

struct Atom
{
    float4 pos;
    float4 state;
    float4 coefficients;
    float4 adjoint;
};

struct Record
{
    float4 components[8];
};

struct Sums
{
    float3 gradient;
    float3 xx;
    float3 yy;
    float3 zz;
};

[[vk::binding(0, 0)]] ConstantBuffer<Channel> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<float> radii;
[[vk::binding(3, 0)]] StructuredBuffer<int4> images;
[[vk::binding(4, 0)]] RWStructuredBuffer<Record> records;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> output;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;
groupshared Sums partial[64];
groupshared Sums residual[64];

float pround(float value)
{
    return asfloat(asuint(value) ^ asuint(params.law.w));
}
#include "common/periodic_twofold.slang"

float3 round3(float3 value)
{
    return asfloat(asuint(value) ^ uint3(asuint(params.law.w)));
}

// Opposite forces can cancel. Keep the residual of each molecular sum.
void add_cn(inout float3 hi, inout float3 lo, float3 term)
{
    if (params.law.z == 0.0)
    {
        hi += term;
        return;
    }
    let b = round3(term);
    let sum = round3(hi + b);
    let order = abs(hi) >= abs(b);
    let large = select(order, hi, b);
    let small = select(order, b, hi);
    lo = round3(lo + round3(round3(large - sum) + small));
    hi = sum;
}

float3 coordinate_tail(Atom a)
{
    return float3(a.pos.w, a.adjoint.w, a.state.w);
}

bool cn_near_limit(float squared)
{
    return d4_near_cutoff(squared, 1.0e-12) || d4_near_cutoff(squared, params.law.x);
}

bool cn_outside(D4Magnitude norm)
{
    // The CPU compares the squared norm directly with binary64 1e-12
    // (0x1.19799812dea11p-40). Both endpoints belong to the CN interval.
    let minimum = D4Magnitude(uint2(0x00119799u, 0x812dea11u), -40);
    let radius = d4_unpack(params.cell[0].w, uint(images[0].w));
    return d4_less(norm, minimum) || d4_less(d4_square53(radius), norm);
}

bool finite(float3 value)
{
    return all((asuint(value) & uint3(0x7f800000u)) != uint3(0x7f800000u));
}

void add_force(inout Sums total, inout Sums low, float3 delta, float squared, float reference,
               float adjoint, bool same, bool first)
{
    let distance = sqrt(squared);
    let argument = params.law.y * (distance / reference - 1.0);
    let force = (-adjoint * params.law.y * exp(-argument * argument) /
                 (reference * 1.772453850905516 * distance)) * delta;
    if (!same)
    {
        add_cn(total.gradient, low.gradient, select(first, force, -force));
    }
    if (first)
    {
        add_cn(total.xx, low.xx, force.x * delta);
        add_cn(total.yy, low.yy, force.y * delta);
        add_cn(total.zz, low.zz, force.z * delta);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_cn_atom_gradient_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                uint lane : SV_GroupIndex)
{
    let owner = group.x + grid.x * group.y;
    if (owner >= params.counts.x)
    {
        return;
    }
    Sums total = (Sums)0;
    Sums low = (Sums)0;
    let split = params.law.z != 0.0;
    // Molecules distribute partners across lanes. Periodic cells distribute images.
    let first_image = select(split, 0u, lane);
    let partner_stride = select(split, 64u, 1u);
    for (var other = select(split, lane, 0u); other < params.counts.x; other += partner_stride)
    {
        if (split && other == owner)
        {
            continue;
        }
        let first = max(owner, other);
        let second = min(owner, other);
        let same = first == second;
        float3 displacement;
        float adjoint;
        if (split)
        {
            let a = atoms[first];
            let b = atoms[second];
            displacement = d4_molecular_delta(a.pos.xyz, a.adjoint.xyz, coordinate_tail(a),
                                               b.pos.xyz, b.adjoint.xyz, coordinate_tail(b), asuint(params.law.w));
            adjoint = a.state.y + b.state.y;
        }
        else
        {
            displacement = atoms[first].pos.xyz - atoms[second].pos.xyz;
            let channel = params.counts.z;
            adjoint = atoms[first].adjoint[channel] + select(same, 0.0, atoms[second].adjoint[channel]);
        }
        let reference = radii[first] + radii[second];
        for (var image = first_image; image < params.counts.y; image += 64u)
        {
            var delta = displacement;
            if (!split)
            {
                if (images[image].w < 0)
                {
                    continue;
                }
                let shift = float3(images[image].xyz);
                delta = displacement - params.cell[0].xyz * shift.x - params.cell[1].xyz * shift.y -
                        params.cell[2].xyz * shift.z;
            }
            let squared = dot(delta, delta);
            var outside = squared < 1.0e-12 || (params.law.x != 0.0 && squared > params.law.x);
            if (split && cn_near_limit(squared))
            {
                let a = atoms[first];
                let b = atoms[second];
                let norm = d4_norm53(a.pos.xyz, a.adjoint.xyz, coordinate_tail(a),
                                     b.pos.xyz, b.adjoint.xyz, coordinate_tail(b));
                outside = cn_outside(norm);
            }
            if (outside)
            {
                continue;
            }
            add_force(total, low, delta, squared, reference, adjoint, same, owner == first);
        }
    }
    finish_cn(owner, lane, total, low);
}

void finish_cn(uint owner, uint lane, inout Sums total, inout Sums low)
{
    let split = params.law.z != 0.0;
    partial[lane] = total;
    if (split)
    {
        residual[lane] = low;
    }
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride)
        {
            let right = partial[lane + stride];
            add_cn(total.gradient, low.gradient, right.gradient);
            add_cn(total.xx, low.xx, right.xx);
            add_cn(total.yy, low.yy, right.yy);
            add_cn(total.zz, low.zz, right.zz);
            if (split)
            {
                let tail = residual[lane + stride];
                low.gradient = round3(low.gradient + tail.gradient);
                low.xx = round3(low.xx + tail.xx);
                low.yy = round3(low.yy + tail.yy);
                low.zz = round3(low.zz + tail.zz);
                residual[lane] = low;
            }
            partial[lane] = total;
        }
    }
    if (lane == 0u)
    {
        if (split)
        {
            total.xx = round3(total.xx + low.xx);
            total.yy = round3(total.yy + low.yy);
            total.zz = round3(total.zz + low.zz);
        }
        if (!finite(total.gradient) || !finite(low.gradient) ||
            !finite(total.xx) || !finite(total.yy) || !finite(total.zz))
        {
            status[0].or (4u);
            return;
        }
        records[owner].components[3] = float4(total.xx, 0.0);
        records[owner].components[4] = float4(total.yy, 0.0);
        records[owner].components[5] = float4(total.zz, 0.0);
        for (var axis = 0u; axis < 3u; axis++)
        {
            let row = params.counts.w + 3u * owner + axis;
            output[row] = padd(output[row], float2(total.gradient[axis], low.gradient[axis]));
        }
    }
}

struct StaticAtom
{
    float4 position_internal;
    float4 rep0;
    float4 rep1;
    float4 charge;
};

[[vk::binding(7, 0)]] StructuredBuffer<float4> geometry;
[[vk::binding(8, 0)]] RWStructuredBuffer<StaticAtom> inputs;
groupshared float2 coordination[64];

// Final molecular gradients add both channels. Both channels use the
// same internal CN derivative and the same strain rows.
float2 internal_adjoint(uint atom)
{
    return padd(output[params.counts.y + atom], output[params.counts.z + atom]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_internal_cn_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                  uint lane : SV_GroupIndex)
{
    let owner = group.x + grid.x * group.y;
    let n = params.counts.x;
    if (owner >= n) return;
    if (lane == 0u && any(images[0].xyz != int3(0))) status[0].or (1u);
    let first = 1u + n + 2u * owner;
    let hi = geometry[first].xyz;
    let lo = geometry[first + 1u].xyz;
    let own = internal_adjoint(owner);
    Sums total = (Sums)0;
    Sums low = (Sums)0;
    for (var j = lane; j < n; j += 64u)
    {
        if (j == owner) continue;
        let second = 1u + n + 2u * j;
        let delta = round3(round3(hi - geometry[second].xyz) + round3(lo - geometry[second + 1u].xyz));
        let squared = dot(delta, delta);
        if (squared < 1.0e-12 || squared > params.law.x) continue;
        let adjoint = padd(own, internal_adjoint(j));
        // Orient the pair as in the forward CN pass. Only the larger index owns strain.
        let upper = owner > j;
        add_force(total, low, select(upper, delta, -delta), squared, radii[owner] + radii[j],
                  adjoint.x + adjoint.y, false, upper);
    }
    finish_cn(owner, lane, total, low);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_geometry_atoms_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                       uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    let nat = params.counts.x;
    if (owner >= nat)
    {
        return;
    }
    var sum = float2(0.0);
    let split = params.law.z != 0.0;
    let first_image = select(split, 0u, lane);
    let partner_stride = select(split, 64u, 1u);
    for (var other = select(split, lane, 0u); other < nat; other += partner_stride)
    {
        if (split && other == owner)
        {
            continue;
        }
        let i = max(other, owner);
        let j = min(other, owner);
        let first = 1u + nat + 2u * i;
        let second = 1u + nat + 2u * j;
        let ref_radius = radii[other] + radii[owner];
        let ah = geometry[first].xyz;
        let am = geometry[first + 1u].xyz;
        let bh = geometry[second].xyz;
        let bm = geometry[second + 1u].xyz;
        float3 delta;
        var mid = float3(0.0);
        if (split)
        {
            delta = d4_molecular_delta(ah, am, geometry[1u + i].xyz,
                                       bh, bm, geometry[1u + j].xyz, asuint(params.law.w));
        }
        else
        {
            delta = ah - bh;
            mid = am - bm;
        }
        for (var image = first_image; image < params.counts.y; image += 64u)
        {
            var dr = delta;
            if (!split)
            {
                let shift = float3(images[image].xyz);
                dr = delta - (params.cell[0].xyz * shift.x + params.cell[1].xyz * shift.y +
                              params.cell[2].xyz * shift.z) + mid;
            }
            let r2 = dot(dr, dr);
            var outside = r2 < 1.0e-12 || r2 > params.law.x;
            if (split && cn_near_limit(r2))
            {
                let norm = d4_norm53(ah, am, geometry[1u + i].xyz, bh, bm, geometry[1u + j].xyz);
                outside = cn_outside(norm);
            }
            if (outside)
            {
                continue;
            }
            let argument = -params.law.y * (sqrt(r2) - ref_radius) / ref_radius;
            let t = 1.0 / (1.0 + 0.3275911 * abs(argument));
            let polynomial =
                t * (0.254829592 +
                     t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
            let tail = 0.5 * polynomial * exp(-argument * argument);
            let count = select(argument >= 0.0, 1.0 - tail, tail);
            sum = padd(sum, float2(count, 0.0));
        }
    }
    coordination[lane] = sum;
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride)
        {
            sum = padd(sum, coordination[lane + stride]);
            coordination[lane] = sum;
        }
    }
    if (lane == 0u)
    {
        let slot = 1u + nat + 2u * owner;
        let hi = geometry[slot];
        let mid = geometry[slot + 1u];
        let count = sum.x + sum.y;
        if (!finite(hi.xyz) || !finite(mid.xyz) || !finite(float3(count, hi.w, mid.w)))
        {
            status[0].or (4u);
            return;
        }
        if (split)
        {
            // Only periodic atoms use the internal CN and repulsion fields.
            let tail = geometry[1u + owner].xyz;
            if (!finite(tail))
            {
                status[0].or (4u);
                return;
            }
            inputs[owner].position_internal = float4(hi.xyz, tail.x);
            inputs[owner].rep0 = float4(mid.xyz, tail.y);
            inputs[owner].rep1.w = tail.z;
        }
        else
        {
            let values = hi + mid;
            if (!finite(values.xyz) || !finite(float3(values.w, 0.0, 0.0)))
            {
                status[0].or (4u);
                return;
            }
            inputs[owner].position_internal = values;
        }
        inputs[owner].rep1.y = count;
    }
}
