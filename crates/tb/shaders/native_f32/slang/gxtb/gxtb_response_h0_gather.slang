// SPDX-License-Identifier: LGPL-3.0-or-later
// One group per incident atom and one per strain row. The last count stays
// zero at runtime to retain the rounding boundaries in two_sum.
struct Params
{
    uint4 counts; // pairs, incident atoms, total atoms, opaque zero
    uint4 bases0; // gradient, strain, CN, normal effective charge
    uint4 bases1; // H0 effective charge, field adjoint, ACP, reserved
    uint4 starts; // first atom of each span and molecular AO shell count
    uint4 limits; // cumulative group counts and molecular shell count
};

struct Pair
{
    uint4 info;
    int4 image_scale;
};

struct Ds
{
    float4 hi;
    float4 lo;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<uint> routes;
[[vk::binding(2, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(3, 0)]] StructuredBuffer<float4> records;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> output;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint pairs_length()
{
    uint count, stride;
    pairs.GetDimensions(count, stride);
    return count;
}

uint records_length()
{
    uint count, stride;
    records.GetDimensions(count, stride);
    return count;
}

uint routes_length()
{
    uint count, stride;
    routes.GetDimensions(count, stride);
    return count;
}

groupshared Ds p0[64];
groupshared Ds p1[64];
groupshared Ds p2[64];
groupshared uint invalid[64];

float4 rounded(float4 v)
{
    return asfloat(asuint(v) ^ uint4(params.counts.w));
}

bool finite4(float4 v)
{
    return all((asuint(v) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

Ds two_sum(float4 a, float4 b)
{
    let s = rounded(a + b);
    let t = rounded(s - a);
    return Ds(s, rounded(rounded(a - rounded(s - t)) + rounded(b - t)));
}

Ds add_ds(Ds a, Ds b)
{
    let s = two_sum(a.hi, b.hi);
    return two_sum(s.hi, rounded(rounded(s.lo + a.lo) + b.lo));
}

void add_value(inout Ds sum, float4 v)
{
    sum = add_ds(sum, Ds(v, float4(0.0)));
}

void accumulate(inout Ds sum, float4 v, inout uint bad)
{
    if (!finite4(v))
    {
        bad |= 4u;
    }
    else
    {
        add_value(sum, v);
    }
}

// Bit zero selects the row and bit one selects the column. H0 stores the
// column first. Preserve the original lane and the order for same-atom pairs.
void h0_run(uint begin, uint end, uint mask, uint lane, inout Ds a, inout Ds b, inout Ds c, inout uint bad)
{
    let first = begin + ((lane + 64u - (begin & 63u)) & 63u);
    for (var k = first; k < end; k += 64u)
    {
        let base = 10u * k;
        let cn = records[base + 6u];
        let q = records[base + 7u];
        if ((mask & 2u) != 0u)
        {
            accumulate(a, float4(records[base].xyz, cn.x), bad);
            accumulate(b, float4(records[base + 8u].xyz, q.x), bad);
            accumulate(c, float4(q.z, 0.0, 0.0, 0.0), bad);
        }
        if ((mask & 1u) != 0u)
        {
            accumulate(a, float4(records[base + 1u].xyz, cn.y), bad);
            accumulate(b, float4(records[base + 9u].xyz, q.y), bad);
            accumulate(c, float4(q.w, 0.0, 0.0, 0.0), bad);
        }
    }
}

// ACP previously reduced three separate incidence lists. Keep each lane's
// ordinal in those lists, including both gradients for a common owner.
void acp_run(uint begin, uint end, uint mask, uint lane, inout uint3 offsets,
             inout Ds a, inout Ds b, inout Ds c, inout uint bad)
{
    let length = end - begin;
    let both = mask == 3u;
    let gradients = select(both, 2u * length, length);
    let first = (uint3(lane + 64u) - (offsets & uint3(63u))) & uint3(63u);
    for (var k = first.x; k < gradients; k += 64u)
    {
        let pair = begin + select(both, k / 2u, k);
        let side = select(both, k & 1u, mask - 1u);
        accumulate(a, float4(records[8u * pair + side].xyz, 0.0), bad);
    }
    offsets.x += gradients;
    if ((mask & 2u) != 0u)
    {
        for (var k = first.y; k < length; k += 64u)
        {
            accumulate(b, float4(records[8u * (begin + k) + 6u].y, 0.0, 0.0, 0.0), bad);
        }
        offsets.y += length;
    }
    if ((mask & 1u) != 0u)
    {
        for (var k = first.z; k < length; k += 64u)
        {
            accumulate(c, float4(records[8u * (begin + k) + 7u].x, 0.0, 0.0, 0.0), bad);
        }
        offsets.z += length;
    }
}

void visit(uint begin, uint end, uint mask, uint lane, inout uint3 offsets,
           inout Ds a, inout Ds b, inout Ds c, inout uint bad)
{
    if (begin >= end || mask == 0u) return;
    if (params.bases1.z != 0u)
    {
        acp_run(begin, end, mask, lane, offsets, a, b, c, bad);
    }
    else
    {
        h0_run(begin, end, mask, lane, a, b, c, bad);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_h0_gather_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                  uint lane : SV_GroupIndex)
{
    let slot = group.x + group.y * grid.x;
    let nat = params.counts.z;
    let groups = params.counts.y;
    if (slot >= groups + 3u) return;
    let count = params.counts.x;
    let acp = params.bases1.z != 0u;
    let width = select(acp, 8u, 10u);
    let nsh = params.starts.w;
    let required = select(nsh == 0u, 3u * groups, 4u * nat + nsh);
    if (count > pairs_length() || count > records_length() / width || required > routes_length())
    {
        if (lane == 0u) status[0].or (1u);
        return;
    }
    Ds a = (Ds)0;
    Ds b = (Ds)0;
    Ds c = (Ds)0;
    var bad = 0u;
    var offsets = uint3(0u);
    var destination = 0u;
    if (slot >= groups)
    {
        let row = slot - groups;
        destination = nat + row;
        for (var k = lane; k < count; k += 64u)
        {
            accumulate(a, records[width * k + 3u + row], bad);
        }
    }
    else if (nsh == 0u)
    {
        destination = routes[3u * slot];
        let begin = routes[3u * slot + 1u];
        let end = routes[3u * slot + 2u];
        if (destination >= nat || begin > end || end > routes_length())
        {
            bad |= 1u;
        }
        else
        {
            for (var r = begin; r < end; r++)
            {
                let run = routes[r];
                let lo = run & 1023u;
                let hi = ((run >> 10u) & 1023u) + 1u;
                if (hi > count || lo >= hi) bad |= 1u;
                else visit(lo, hi, run >> 20u, lane, offsets, a, b, c, bad);
            }
        }
    }
    else
    {
        destination = params.starts.x + slot;
        if (slot >= params.limits.x) destination = params.starts.y + (slot - params.limits.x);
        if (slot >= params.limits.y) destination = params.starts.z + (slot - params.limits.y);
        let owner = 4u * destination;
        let row0 = routes[owner];
        let row1 = routes[owner + 1u];
        let col0 = select(acp, routes[owner + 2u], row0);
        let col1 = select(acp, routes[owner + 3u], row1);
        // A clipped column contains at most three runs for this atom.
        for (var start = 0u; start < count;)
        {
            let pair = pairs[start].info;
            let col = pair.y;
            if (col >= params.limits.w || (acp ? col < nsh : col >= nsh))
            {
                bad |= 1u;
                break;
            }
            var height = nsh;
            if (!acp) height = routes[4u * nat + col];
            if (pair.x >= height)
            {
                bad |= 1u;
                break;
            }
            let length = min(height - pair.x, count - start);
            let stop = start + length;
            let lo = start + min(max(row0, pair.x) - pair.x, length);
            let hi = start + min(max(row1, pair.x) - pair.x, length);
            let column = col >= col0 && col < col1;
            if (column) visit(start, lo, 2u, lane, offsets, a, b, c, bad);
            visit(lo, hi, select(column, 3u, 1u), lane, offsets, a, b, c, bad);
            if (column) visit(hi, stop, 2u, lane, offsets, a, b, c, bad);
            start = stop;
        }
    }
    // Strain needs only p0. ACP packs both scalar adjoints into p0.w and p1.w.
    let atom_group = slot < groups;
    let h0_group = atom_group && !acp;
    if (acp && atom_group)
    {
        a.hi.w = b.hi.x;
        a.lo.w = b.lo.x;
        b = Ds(float4(0.0, 0.0, 0.0, c.hi.x), float4(0.0, 0.0, 0.0, c.lo.x));
    }
    p0[lane] = a;
    if (atom_group) p1[lane] = b;
    if (h0_group) p2[lane] = c;
    invalid[lane] = bad;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            p0[lane] = add_ds(p0[lane], p0[lane + stride]);
            if (atom_group) p1[lane] = add_ds(p1[lane], p1[lane + stride]);
            if (h0_group) p2[lane] = add_ds(p2[lane], p2[lane + stride]);
            invalid[lane] |= invalid[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        var flags = invalid[0];
        if (atom_group && destination >= nat)
        {
            status[0].or (1u);
            return;
        }
        if (atom_group)
        {
            let g = params.bases0.x + 3u * destination;
            let s = params.bases0.y;
            let cn = params.bases0.z + destination;
            let qn = params.bases0.w + destination;
            let qh = params.bases1.x + destination;
            let anis = params.bases1.y + 3u * destination;
            let n = output_length();
            if (g > n || 3u > n - g || cn >= n || qn >= n || qh >= n || anis > n || 3u > n - anis || s > n)
            {
                status[0].or (1u);
                return;
            }
            let og0 = output[g];
            let og1 = output[g + 1u];
            let og2 = output[g + 2u];
            let ocn = output[cn];
            let oqn = output[qn];
            let v0 =
                add_ds(Ds(float4(og0.x, og1.x, og2.x, ocn.x), float4(og0.y, og1.y, og2.y, ocn.y)), p0[0]);
            var prior = Ds(float4(0.0, 0.0, 0.0, oqn.x), float4(0.0, 0.0, 0.0, oqn.y));
            var v2 = (Ds)0;
            if (h0_group)
            {
                let oa0 = output[anis];
                let oa1 = output[anis + 1u];
                let oa2 = output[anis + 2u];
                prior.hi.xyz = float3(oa0.x, oa1.x, oa2.x);
                prior.lo.xyz = float3(oa0.y, oa1.y, oa2.y);
                let oqh = output[qh];
                v2 = add_ds(Ds(float4(oqh.x, 0.0, 0.0, 0.0), float4(oqh.y, 0.0, 0.0, 0.0)), p2[0]);
                if (!finite4(v2.hi) || !finite4(v2.lo)) flags |= 8u;
            }
            let v1 = add_ds(prior, p1[0]);
            if (!finite4(v0.hi) || !finite4(v0.lo) || !finite4(v1.hi) || !finite4(v1.lo))
            {
                flags |= 8u;
            }
            if (flags != 0u)
            {
                status[0].or (flags);
                return;
            }
            output[g] = float2(v0.hi.x, v0.lo.x);
            output[g + 1u] = float2(v0.hi.y, v0.lo.y);
            output[g + 2u] = float2(v0.hi.z, v0.lo.z);
            output[cn] = float2(v0.hi.w, v0.lo.w);
            if (h0_group)
            {
                output[anis] = float2(v1.hi.x, v1.lo.x);
                output[anis + 1u] = float2(v1.hi.y, v1.lo.y);
                output[anis + 2u] = float2(v1.hi.z, v1.lo.z);
                output[qh] = float2(v2.hi.x, v2.lo.x);
            }
            output[qn] = float2(v1.hi.w, v1.lo.w);
        }
        else
        {
            let row = destination - nat;
            let base = params.bases0.y + 3u * row;
            let n = output_length();
            if (base > n || 3u > n - base)
            {
                status[0].or (1u);
                return;
            }
            let o0 = output[base];
            let o1 = output[base + 1u];
            let o2 = output[base + 2u];
            var v = add_ds(Ds(float4(o0.x, o1.x, o2.x, 0.0), float4(o0.y, o1.y, o2.y, 0.0)), p0[0]);
            if (!finite4(v.hi) || !finite4(v.lo))
            {
                flags |= 8u;
            }
            if (flags != 0u)
            {
                status[0].or (flags);
                return;
            }
            output[base] = float2(v.hi.x, v.lo.x);
            output[base + 1u] = float2(v.hi.y, v.lo.y);
            output[base + 2u] = float2(v.hi.z, v.lo.z);
        }
    }
}
