// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct H0 endpoint gather from the pair table itself. No retained scalar
// incidence-index expansion is required.
struct Params
{
    uint4 counts;
    uint4 bases0;
    uint4 bases1;
}; // pairs,shells,atoms,opaque0; grad,sigma,cn,qnormal; qh0,anis,0,0
struct Shell
{
    uint4 indices;
    float4 parameters;
    float4 polynomial;
};

struct Pair
{
    uint4 info;
    int4 image_scale;
};

struct Record
{
    float4 gi;
    float4 gj;
    float4 gk;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
    float4 cn;
    float4 q;
    float4 anis_i;
    float4 anis_j;
};

struct Ds
{
    float4 hi;
    float4 lo;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Shell> shells;
[[vk::binding(2, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(3, 0)]] StructuredBuffer<Record> records;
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

uint shells_length()
{
    uint count, stride;
    shells.GetDimensions(count, stride);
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

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_h0_gather_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                  uint lane : SV_GroupIndex)
{
    let destination = group.x + group.y * grid.x;
    let nat = params.counts.z;
    if (destination >= nat + 3u)
    {
        return;
    }
    let count = params.counts.x;
    if (count > pairs_length() || count > records_length() || params.counts.y > shells_length())
    {
        if (lane == 0u)
        {
            status[0].or (1u);
        }
        return;
    }
    Ds a = (Ds)0;
    Ds b = (Ds)0;
    Ds c = (Ds)0;
    var bad = 0u;
    for (var index = lane; index < count;)
    {
        let pair = pairs[index];
        if (pair.info.x >= params.counts.y || pair.info.y >= params.counts.y)
        {
            bad |= 1u;
        }
        else
        {
            let r = records[index];
            if (destination < nat)
            {
                let i = shells[pair.info.y].indices.x;
                let j = shells[pair.info.x].indices.x;
                if (i >= nat || j >= nat)
                {
                    bad |= 1u;
                }
                if (i == destination)
                {
                    let v0 = float4(r.gi.xyz, r.cn.x);
                    let v1 = float4(r.anis_i.xyz, r.q.x);
                    let v2 = float4(r.q.z, 0.0, 0.0, 0.0);
                    if (!finite4(v0) || !finite4(v1) || !finite4(v2))
                    {
                        bad |= 4u;
                    }
                    else
                    {
                        add_value(a, v0);
                        add_value(b, v1);
                        add_value(c, v2);
                    }
                }
                if (j == destination)
                {
                    let v0 = float4(r.gj.xyz, r.cn.y);
                    let v1 = float4(r.anis_j.xyz, r.q.y);
                    let v2 = float4(r.q.w, 0.0, 0.0, 0.0);
                    if (!finite4(v0) || !finite4(v1) || !finite4(v2))
                    {
                        bad |= 4u;
                    }
                    else
                    {
                        add_value(a, v0);
                        add_value(b, v1);
                        add_value(c, v2);
                    }
                }
            }
            else
            {
                let row = destination - nat;
                let v = select(row == 2u, r.sigma2, select(row == 1u, r.sigma1, r.sigma0));
                if (!finite4(v))
                {
                    bad |= 4u;
                }
                else
                {
                    add_value(a, v);
                }
            }
        }
        if (count - index <= 64u)
        {
            break;
        }
        index += 64u;
    }
    p0[lane] = a;
    p1[lane] = b;
    p2[lane] = c;
    invalid[lane] = bad;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            p0[lane] = add_ds(p0[lane], p0[lane + stride]);
            p1[lane] = add_ds(p1[lane], p1[lane + stride]);
            p2[lane] = add_ds(p2[lane], p2[lane + stride]);
            invalid[lane] |= invalid[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        var flags = invalid[0];
        if (destination < nat)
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
            let oa0 = output[anis];
            let oa1 = output[anis + 1u];
            let oa2 = output[anis + 2u];
            let oqn = output[qn];
            let oqh = output[qh];
            var v0 =
                add_ds(Ds(float4(og0.x, og1.x, og2.x, ocn.x), float4(og0.y, og1.y, og2.y, ocn.y)), p0[0]);
            var v1 =
                add_ds(Ds(float4(oa0.x, oa1.x, oa2.x, oqn.x), float4(oa0.y, oa1.y, oa2.y, oqn.y)), p1[0]);
            var v2 = add_ds(Ds(float4(oqh.x, 0.0, 0.0, 0.0), float4(oqh.y, 0.0, 0.0, 0.0)), p2[0]);
            if (!finite4(v0.hi) || !finite4(v0.lo) || !finite4(v1.hi) || !finite4(v1.lo) ||
                !finite4(v2.hi) || !finite4(v2.lo))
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
            output[anis] = float2(v1.hi.x, v1.lo.x);
            output[anis + 1u] = float2(v1.hi.y, v1.lo.y);
            output[anis + 2u] = float2(v1.hi.z, v1.lo.z);
            output[qn] = float2(v1.hi.w, v1.lo.w);
            output[qh] = float2(v2.hi.x, v2.lo.x);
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
