// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common.slang"
#include "../../d4/shaders/precision.slang"

// The header holds the cell, reciprocal rows, admission status and row (size, start).
// `link` (binding 5) holds N*N basis-pair records [sqrt(C6), dsC6_i, dsC6_j, R0] where
// dsC6_i = (dC6/dCN_i)/sqrt(C6) and R0 = 4/3 R_vdW, written by periodic_c6_pairs.
// Each owner has five vec4 per active pair stripe. ATM adds 64 vec4 of lane offsets.
// After fill, ATM reuses the offsets for its four reductions. Gather then
// replaces the first pair stripe with the owner total. Edges follow the rows.
// Every ATM edge list holds all images within the ATM cutoff, so each owner gathers its own
// energy, CN derivative, gradient and sigma in registers: no per-edge scatter/gather.
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> images;
static const uint stripes = 4u;
static const uint batch_rows = 64u;

uint partial_length()
{
    uint count, stride;
    partial.GetDimensions(count, stride);
    return count;
}

uint atom_partial(uint i)
{
    return cfg.dims.z * i;
}

uint lane_offsets(uint i)
{
    return atom_partial(i) + cfg.dims.z - 64u;
}

uint edge_slot(uint edge)
{
    return atom_partial(cfg.dims.x) + 2u * edge;
}

uint row_start(uint i)
{
    return asuint(images[8u + i].y);
}

float4 pair_rec(uint i, uint j)
{
    let b = 4u * (i * cfg.dims.x + j);
    return asfloat(uint4(link[b], link[b + 1u], link[b + 2u], link[b + 3u]));
}

void store_pair(uint i, uint j, float4 v)
{
    let b = 4u * (i * cfg.dims.x + j);
    let u = asuint(v);
    link[b] = u.x;
    link[b + 1u] = u.y;
    link[b + 2u] = u.z;
    link[b + 3u] = u.w;
}

// Count and fill use the same rounding boundaries for the cutoff predicate.
float4 image_sample(float3 d, int3 t)
{
    let zero = cfg.flags.z;
    var v = d4_round4(images[0] * float(t.x), zero);
    if (cfg.dims.w != 1u)
        v = d4_round4(v + d4_round4(images[1] * float(t.y), zero), zero);
    if (cfg.dims.w == 7u)
        v = d4_round4(v + d4_round4(images[2] * float(t.z), zero), zero);
    v = d4_round4(v + float4(d, 0.0), zero);
    let sq = d4_round4(v * v, zero);
    let xy = asfloat(asuint(sq.x + sq.y) ^ zero);
    return float4(v.xyz, asfloat(asuint(xy + sq.z) ^ zero));
}

bool atm_edge(float rr)
{
    return cfg.scales.z != 0.0 && rr >= 1e-4 && rr <= cfg.cutoffs.z;
}

struct Bounds
{
    int3 lo;
    int3 hi;
    float scale;
};

// Allow for the dot, cross, normalization and endpoint rounding in f32.
static const float bound_error = 16.0 * 1.1920929e-7;

int2 image_interval(float center, float radius)
{
    let outward = radius + bound_error * (abs(center) + radius + 1.0);
    return int2(int(ceil(center - outward)), int(floor(center + outward)));
}

// Intersect the last periodic line with the cutoff sphere. Round outward
// for f32 dot, cross and translation error. The final test uses the actual rr.
int2 line_bounds(float3 v, float r, float scale)
{
    let axis = images[6];
    let perp = cross(v, axis.xyz);
    let padded = r + bound_error * (r + scale);
    let remaining = padded * padded - dot(perp, perp);
    if (remaining < 0.0) return int2(1, 0);
    let center = -dot(v, axis.xyz) * axis.w;
    return image_interval(center, sqrt(remaining) * axis.w);
}

Bounds image_bounds(float3 v, float r)
{
    Bounds limits = (Bounds)0;
    limits.scale = length(v);
    if (cfg.dims.w == 1u)
    {
        let x = line_bounds(v, r, limits.scale);
        limits.lo.x = x.x;
        limits.hi.x = x.y;
        return limits;
    }
    let dims = select(cfg.dims.w == 3u, 1u, 3u);
    let padded = r + images[3].z * (r + limits.scale);
    for (var a = 0u; a < dims; a++)
    {
        let axis = images[4u + a];
        let center = -dot(axis.xyz, v);
        let interval = image_interval(center, padded * axis.w);
        limits.lo[a] = interval.x;
        limits.hi[a] = interval.y;
    }
    return limits;
}

int2 y_bounds(Bounds bounds, float3 v, int x, float r)
{
    if (cfg.dims.w != 3u) return int2(bounds.lo.y, bounds.hi.y);
    let shift = images[0].xyz * float(x);
    return line_bounds(v + shift, r, bounds.scale + abs(float(x)) * images[3].y);
}

bool admitted()
{
    return asuint(images[7].z) == 0u;
}

void reduce_five(uint lane)
{
    GroupMemoryBarrierWithGroupSync();
    for (var step = 32u; step > 0u; step /= 2u)
    {
        if (lane < step)
        {
            red0[lane] += red0[lane + step];
            red1[lane] += red1[lane + step];
            red2[lane] += red2[lane + step];
            red3[lane] += red3[lane + step];
            red4[lane] += red4[lane + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

void save_partial(uint b)
{
    partial[b] = red0[0];
    partial[b + 1u] = red1[0];
    partial[b + 2u] = red2[0];
    partial[b + 3u] = red3[0];
    partial[b + 4u] = red4[0];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void periodic_cell()
{
    let a = images[0].xyz;
    let b = images[1].xyz;
    let c = images[2].xyz;
    images[3] = float4(0.0, 0.0, 0.0, 1.0);
    // Peak required edge count (lo, hi), overflow flag, next owner.
    images[7] = float4(0.0);
    if (!valid_position(a) || (cfg.dims.w != 1u && !valid_position(b)) ||
        (cfg.dims.w == 7u && !valid_position(c)))
    {
        return;
    }
    // Resident producers may supply zero open columns. Form the dual of
    // the active subspace without dividing by a fictitious volume.
    float3 u, v = float3(0.0), w = float3(0.0);
    if (cfg.dims.w == 1u)
    {
        if (length(a) < 1e-3) return;
        u = a / dot(a,a);
    }
    else if (cfg.dims.w == 3u)
    {
        let normal = cross(a,b);
        if (length(normal) < 1e-3) return;
        u = cross(b,normal) / dot(normal,normal);
        v = cross(normal,a) / dot(normal,normal);
    }
    else
    {
        let det = dot(a, cross(b,c));
        if (abs(det) < 1e-3) return;
        u = cross(b,c) / det;
        v = cross(c,a) / det;
        w = cross(a,b) / det;
    }
    let radius =
        sqrt(max(cfg.cutoffs.x, max(cfg.cutoffs.y, select(cfg.scales.z != 0.0, cfg.cutoffs.z, 0.0))));
    let lengths = float3(length(u), length(v), length(w));
    for (var k = 0u; k < 3u; k++)
    {
        if ((cfg.dims.w & (1u << k)) != 0u && ceil(radius * lengths[k]) + 1.0 > 32.0)
        {
            return;
        }
    }
    images[4] = float4(u, lengths.x);
    images[5] = float4(v, lengths.y);
    if (cfg.dims.w != 7u)
    {
        let axis = select(cfg.dims.w == 1u, a, b);
        let inv = 1.0 / length(axis);
        images[6] = float4(axis * inv, inv);
    }
    else
    {
        images[6] = float4(w, lengths.z);
    }
    // Sum |a_i| |dual_i| bounds the scale of cancelling image shifts.
    // Count and fill share the same search radius whenever ATM is enabled.
    let la = length(a);
    var scale = la * lengths.x;
    if (cfg.dims.w != 1u) scale += length(b) * lengths.y;
    if (cfg.dims.w == 7u) scale += length(c) * lengths.z;
    let reach = select(cfg.scales.z != 0.0, radius, sqrt(cfg.cutoffs.y));
    images[3] = float4(reach, la, bound_error * (1.0 + scale), 0.0);
}

// Split the radius once per basis pair. The leading 12 significant bits
// square exactly in f32. Keep the rest of rc² separate until subtracting rr.
float3 cn_radius(float2 a, float2 b)
{
    let zero = cfg.flags.z;
    let rc = asfloat(asuint(a.x + b.x) ^ zero);
    let rem = asfloat(asuint(max(a.x, b.x) - rc) ^ zero);
    let residual = asfloat(asuint(rem + min(a.x, b.x)) ^ zero) + (a.y + b.y);
    let hi = asfloat(asuint(rc) & 0xfffff000u);
    let lo = asfloat(asuint(rc - hi) ^ zero) + residual;
    return float3(rc, hi * hi, lo * (2.0 * hi + lo));
}

// (rc/r - 1) = (rc² - rr)/(rr + rc*r). Rounding sqrt(rr) now perturbs
// only the denominator. Return the count, its low part and d(count)/dt.
float3 cn_factor(float3 rc, float rr, float r)
{
    let zero = cfg.flags.z;
    let delta = asfloat(asuint(rc.y - rr) ^ zero) + rc.z;
    let t = 16.0 * delta / (rr + rc.x * r);
    if (abs(t) <= 0.25)
    {
        // The first omitted sigmoid term is at most 8.2e-11 here.
        // Preserve the offset from 1/2 across equivalent neighbors.
        let x = t * t;
        let offset = t * (0.25 + x * (-1.0 / 48.0 + x * (1.0 / 480.0 - x * (17.0 / 80640.0))));
        let hi = asfloat(asuint(0.5 + offset) ^ zero);
        let lo = asfloat(asuint(0.5 - hi) ^ zero) + offset;
        return float3(hi, lo, 0.25 - offset * offset);
    }
    let e = exp(-abs(t));
    let q = 1.0 / (1.0 + e);
    let count = select(t >= 0.0, 0.5 + 0.5 * (1.0 - e) * q, e * q);
    return float3(count, 0.0, e * q * q);
}

// CN, reference weights and ATM edge counts of row i. Lane l visits j = l + 64 m; that j
// belongs to fill stripe m % 4, so per-(stripe, lane) edge offsets reproduce exactly the
// write positions of periodic_fill, which visits the same images with the same predicate.
groupshared uint4 counts[64];
[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_count(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let i = gid.x;
    let n = cfg.dims.x;
    let pi = pos[i].xyz;
    let rci = atoms[i].radial.xz;
    let atm = cfg.scales.z != 0.0;
    let reach = select(atm, images[3].x, sqrt(cfg.cutoffs.x));
    D4Sum4 cn = (D4Sum4)0;
    var bad = images[3].w;
    uint cnt[4] = {};
    var m = 0u;
    for (var j = lane; j < n; j += 64u)
    {
        let stripe = m & 3u;
        m++;
        if (!valid_position(pos[j].xyz) || !valid_position(pi))
        {
            bad = 1.0;
        }
        if (bad != 0.0)
        {
            continue;
        }
        let d = pos[j].xyz - pi;
        let rc = cn_radius(rci, atoms[j].radial.xz);
        let bounds = image_bounds(d, reach);
        var c = 0u;
        for (var x = bounds.lo.x; x <= bounds.hi.x; x++)
        {
            let ys = y_bounds(bounds, d, x, reach);
            for (var y = ys.x; y <= ys.y; y++)
            {
                for (var z = bounds.lo.z; z <= bounds.hi.z; z++)
                {
                    let t = int3(x, y, z);
                    let rr = image_sample(d, t).w;
                    if (rr < 1e-4)
                    {
                        if (i != j || any(t != int3(0)))
                        {
                            bad = 1.0;
                        }
                        continue;
                    }
                    if (rr <= cfg.cutoffs.x)
                    {
                        let value = cn_factor(rc, rr, sqrt(rr));
                        cn = d4_accumulate4(cn, float4(value.x, 0.0, 0.0, 0.0), cfg.flags.z);
                        cn.lo.x = asfloat(asuint(cn.lo.x + value.y) ^ cfg.flags.z);
                    }
                    if (atm_edge(rr))
                    {
                        c++;
                    }
                }
            }
        }
        // The host admits N times this per-pair limit in a u32 row.
        // Reject excess hits before the scan if large shifts lose precision.
        let max_hits = select(cfg.dims.w == 7u, 63u * 63u * 63u,
                              select(cfg.dims.w == 3u, 63u * 63u, 63u));
        if (c > max_hits) bad = 1.0;
        else cnt[stripe] += c;
    }
    red0[lane] = float4(cn.hi.x, bad, cn.lo.x, 0.0);
    if (atm)
    {
        let mine = uint4(cnt[0], cnt[1], cnt[2], cnt[3]);
        counts[lane] = mine;
        GroupMemoryBarrierWithGroupSync();
        for (var step = 1u; step < 64u; step *= 2u)
        {
            var add = uint4(0u);
            if (lane >= step)
            {
                add = counts[lane - step];
            }
            GroupMemoryBarrierWithGroupSync();
            counts[lane] += add;
            GroupMemoryBarrierWithGroupSync();
        }
        let total = counts[63];
        let stripe_base = uint4(0u, total.x, total.x + total.y, total.x + total.y + total.z);
        partial[lane_offsets(i) + lane] = asfloat(stripe_base + counts[lane] - mine);
        if (lane == 0u)
        {
            images[8u + i] = asfloat(uint4(stripe_base.w + total.w, 0u, 0u, 0u));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (var step = 32u; step > 0u; step /= 2u)
    {
        if (lane < step)
        {
            let left = red0[lane];
            let right = red0[lane + step];
            let seed = D4Sum4(float4(left.x, 0.0, 0.0, 0.0), float4(left.z + right.z, 0.0, 0.0, 0.0));
            let sum = d4_accumulate4(seed, float4(right.x, 0.0, 0.0, 0.0), cfg.flags.z);
            red0[lane] = float4(sum.hi.x, left.y + right.y, sum.lo.x, 0.0);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        for (var r = 0u; r < 16u; r++)
        {
            weights[16u * i + r] = 0.0;
        }
        let cn_i = red0[0].xz;
        weights[16u * i + 14u] = cn_i.x + cn_i.y;
        weights[16u * i + 15u] = red0[0].y;
        if (red0[0].y == 0.0)
        {
            float logs[7] = {};
            var largest = -1e30;
            var pivot = 0u;
            for (var r = 0u; r < atoms[i].info.y; r++)
            {
                let d = asfloat(asuint(cn_i.x - ref_cn(i, r)) ^ cfg.flags.z) + cn_i.y;
                logs[r] = -4.0 * d * d;
                if (logs[r] > largest)
                {
                    largest = logs[r];
                    pivot = r;
                }
            }
            if (largest < -700.0)
            {
                weights[16u * i + 15u] = 1.0;
            }
            else
            {
                // Center on the largest weight. Normalization implies sum(dw) = 0.
                let origin = ref_cn(i, pivot);
                var norm = 0.0;
                var mean = 0.0;
                for (var r = 0u; r < atoms[i].info.y; r++)
                {
                    logs[r] = exp(logs[r] - largest);
                    norm += logs[r];
                    mean += logs[r] * (ref_cn(i, r) - origin);
                }
                mean /= norm;
                var others = 0.0;
                for (var r = 0u; r < atoms[i].info.y; r++)
                {
                    let w = logs[r] / norm;
                    weights[16u * i + r] = w;
                    if (r != pivot)
                    {
                        let dw = 8.0 * w * ((ref_cn(i, r) - origin) - mean);
                        weights[16u * i + 7u + r] = dw;
                        others += dw;
                    }
                }
                weights[16u * i + 7u + pivot] = -others;
            }
        }
    }
}

// 64-lane row scan with a 64-bit carry so admission can report requirements above 4 GiB.
groupshared uint2 scan64[64];
uint2 add64(uint2 a, uint2 b)
{
    let lo = a.x + b.x;
    return uint2(lo, a.y + b.y + select(lo < a.x, 1u, 0u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_scan(uint lane : SV_GroupIndex)
{
    // Only lane zero accesses the cursor. Publish it in shared memory.
    if (lane == 0u)
    {
        scan64[0] = asuint(images[7].zw);
    }
    GroupMemoryBarrierWithGroupSync();
    let i = scan64[0].y + lane;
    var count = 0u;
    if (i < cfg.dims.x)
    {
        count = asuint(images[8u + i].x);
    }
    GroupMemoryBarrierWithGroupSync();
    scan64[lane] = uint2(count, 0u);
    GroupMemoryBarrierWithGroupSync();
    for (var step = 1u; step < 64u; step *= 2u)
    {
        var add = uint2(0u);
        if (lane >= step)
        {
            add = scan64[lane - step];
        }
        GroupMemoryBarrierWithGroupSync();
        scan64[lane] = add64(scan64[lane], add);
        GroupMemoryBarrierWithGroupSync();
    }
    if (i < cfg.dims.x)
    {
        images[8u + i].y = asfloat(scan64[lane].x - count);
    }
    if (lane == 0u)
    {
        let total = scan64[63];
        let prev = asuint(images[7].xy);
        let peak = select(total.y > prev.y || (total.y == prev.y && total.x > prev.x), total, prev);
        let room = (partial_length() - atom_partial(cfg.dims.x)) / 2u;
        images[7] = asfloat(uint4(peak, uint(peak.y != 0u || peak.x > room), i + batch_rows));
    }
}

// Basis-pair C6 records, factored as sum_a w_i[a] (sum_b C_ab w_j[b]) with 2 products per term.
[shader("compute")]
[numthreads(8, 8, 1)]
void periodic_c6_pairs(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    let j = gid.y;
    let n = cfg.dims.x;
    let ns = cfg.dims.y;
    if (i >= n || j >= n || j < i)
    {
        return;
    }
    let block = atoms[i].info.x * ns + atoms[j].info.x;
    var c6 = 0.0;
    var di = 0.0;
    var dj = 0.0;
    if (weights[16u * i + 15u] == 0.0 && weights[16u * j + 15u] == 0.0)
    {
        let start = ns * ns + 49u * block;
        // Sum(dw) = 0 permits subtracting a constant from each derivative
        // contraction. This removes the common C6 term before cancellation.
        var first_row = 0.0;
        for (var a = 0u; a < atoms[i].info.y; a++)
        {
            let first = tables[start + 7u * a];
            var row = first * weights[16u * j];
            var drow = 0.0;
            for (var b = 1u; b < atoms[j].info.y; b++)
            {
                let value = tables[start + 7u * a + b];
                row += value * weights[16u * j + b];
                drow += (value - first) * weights[16u * j + 7u + b];
            }
            c6 += weights[16u * i + a] * row;
            if (a == 0u) first_row = row;
            else di += weights[16u * i + 7u + a] * (row - first_row);
            dj += weights[16u * i + a] * drow;
        }
    }
    // C6 = 0 implies dC6 = 0 (non-negative references and weights), so the guard is exact.
    let rs = inverse_sqrt(max(c6, 1e-30));
    let r0 = (4.0 / 3.0) * tables[block];
    store_pair(i, j, float4(c6 * rs, di * rs, dj * rs, r0));
    if (i != j)
    {
        store_pair(j, i, float4(c6 * rs, dj * rs, di * rs, r0));
    }
}

// Two-body image sums plus compact ATM edge records for stripe gid.y of row i.
[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_fill(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let atm = cfg.scales.z != 0.0;
    let i = gid.x + asuint(images[7].w) - select(atm, batch_rows, 0u);
    let n = cfg.dims.x;
    let stripe = gid.y;
    var bj = 0.0;
    var mismatch = 0.0;
    var grad = float3(0.0);
    var dc = 0.0;
    var sx = float3(0.0);
    var sy = float3(0.0);
    var sz = float3(0.0);
    if (admitted() && weights[16u * i + 15u] == 0.0)
    {
        var edge = 0u;
        var stop = 0u;
        if (atm)
        {
            // Each lane owns [edge, stop). The next stripe starts after lane 63.
            let base = lane_offsets(i);
            let start = row_start(i);
            edge = start + asuint(partial[base + lane])[stripe];
            if (lane < 63u)
                stop = start + asuint(partial[base + lane + 1u])[stripe];
            else if (stripe + 1u < stripes)
                stop = start + asuint(partial[base])[stripe + 1u];
            else
                stop = start + asuint(images[8u + i].x);
        }
        let pi = pos[i].xyz;
        let si = atoms[i].info.x;
        let r4i = 3.0 * atoms[i].radial.y;
        for (var j = stripe * 64u + lane; j < n; j += stripes * 64u)
        {
            let rec = pair_rec(i, j);
            let c6 = rec.x * rec.x;
            let dc6 = rec.y * rec.x;
            let record = float4(rec.w, rec.x, rec.y, asfloat(j));
            let d = pos[j].xyz - pi;
            let bounds = image_bounds(d, images[3].x);
            let rvdw = tables[si * cfg.dims.y + atoms[j].info.x];
            let ratio = r4i * atoms[j].radial.y;
            for (var x = bounds.lo.x; x <= bounds.hi.x; x++)
            {
                let ys = y_bounds(bounds, d, x, images[3].x);
                for (var y = ys.x; y <= ys.y; y++)
                {
                    for (var z = bounds.lo.z; z <= bounds.hi.z; z++)
                    {
                        let geom = image_sample(d, int3(x, y, z));
                        let v = geom.xyz;
                        let rr = geom.w;
                        if (rr < 1e-4)
                        {
                            continue;
                        }
                        if (atm_edge(rr))
                        {
                            if (edge < stop)
                            {
                                let slot = edge_slot(edge);
                                partial[slot] = float4(v, inverse_sqrt(rr));
                                partial[slot + 1u] = record;
                                edge++;
                            }
                            else
                            {
                                mismatch = 1.0;
                            }
                        }
                        if (c6 > 0.0 && rr <= cfg.cutoffs.y)
                        {
                            let damp = pair_damping(i, j, rr, ratio, rvdw, c6);
                            let g = c6 * damp.y * v;
                            bj -= 0.5 * c6 * damp.x;
                            grad += g;
                            dc += dc6 * damp.z;
                            sx -= 0.5 * g.x * v;
                            sy -= 0.5 * g.y * v;
                            sz -= 0.5 * g.z * v;
                        }
                    }
                }
            }
        }
        if (edge != stop) mismatch = 1.0;
    }
    red0[lane] = float4(bj, bj, 0.0, mismatch);
    red1[lane] = float4(grad, dc);
    red2[lane] = float4(sx, 0.0);
    red3[lane] = float4(sy, 0.0);
    red4[lane] = float4(sz, 0.0);
    reduce_five(lane);
    if (lane == 0u)
    {
        save_partial(atom_partial(i) + 5u * stripe);
    }
}

// Owner-side periodic ATM: thread (stripe, lane) hoists edge a and pairs it with every later
// edge b of row i. All sums stay in registers; one reduction and one write per workgroup.
[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_atm(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let i = gid.x + asuint(images[7].w) - batch_rows;
    let stripe = gid.y;
    // A failed fill must never expose stale edges from the preceding batch.
    var live = admitted() && weights[16u * i + 15u] == 0.0;
    for (var s = 0u; s < min((cfg.dims.x + 63u) / 64u, stripes); s++)
    {
        if (partial[atom_partial(i) + 5u * s].w != 0.0) live = false;
    }
    let size = select(live, asuint(images[8u + i].x), 0u);
    let start = row_start(i);
    let s9 = cfg.scales.z;
    let reference = cfg.flags.y == 0u;
    var energy = 0.0;
    var dedcn = 0.0;
    var grad = float3(0.0);
    var sx = float3(0.0);
    var sy = float3(0.0);
    var sz = float3(0.0);
    for (var a = stripe * 64u + lane; a < size; a += stripes * 64u)
    {
        let sa = edge_slot(start + a);
        let ea = partial[sa];
        let ra = partial[sa + 1u];
        let vij = ea.xyz;
        let irij = ea.w;
        let x = dot(vij, vij);
        let j = asuint(ra.w);
        let s9s = s9 * ra.y;
        let s9d = 0.5 * s9 * ra.z;
        let r0ij = ra.x;
        var cx = 0.0;
        var cs = 0.0;
        for (var b = a + 1u; b < size; b++)
        {
            let sb = edge_slot(start + b);
            let eb = partial[sb];
            let vjk = eb.xyz - vij;
            let z = dot(vjk, vjk);
            if (z > cfg.cutoffs.z || z < 1e-4)
            {
                continue;
            }
            let rb = partial[sb + 1u];
            let k = asuint(rb.w);
            let jk = pair_rec(j, k);
            let vik = eb.xyz;
            let irik = eb.w;
            let term = atm_triangle(x, dot(vik, vik), z, irij, irik, inverse_sqrt(z), r0ij * rb.x * jk.w, s9s, s9d,
                                    rb.y, rb.z, jk.x);
            // ReferenceV121 omits repeated-basis multiplicities in Cartesian updates only.
            var gm = 1.0;
            if (reference)
            {
                if (i == j && j == k)
                {
                    gm = 6.0;
                }
                else if (i == j || i == k || j == k)
                {
                    gm = 2.0;
                }
            }
            energy += term.energy;
            dedcn += term.dedcn;
            cx += gm * term.wlx;
            cs += term.wlx;
            let uik = vik * irik;
            grad -= (2.0 * gm * term.wly * irik) * uik;
            let wu = term.wly * uik;
            sx += wu.x * uik;
            sy += wu.y * uik;
            sz += wu.z * uik;
        }
        let uij = vij * irij;
        grad -= (2.0 * cx * irij) * uij;
        let wu = cs * uij;
        sx += wu.x * uij;
        sy += wu.y * uij;
        sz += wu.z * uij;
    }
    red0[lane] = float4(energy / 3.0, 0.0, energy / 3.0, 0.0);
    red1[lane] = float4(grad, dedcn);
    red2[lane] = float4(sx, 0.0);
    red3[lane] = float4(sy, 0.0);
    red4[lane] = float4(sz, 0.0);
    reduce_five(lane);
    if (lane == 0u)
    {
        save_partial(lane_offsets(i) + 5u * stripe);
    }
}

// Each invocation owns one row and can reuse it after the last stripe read.
[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_gather(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    if (i >= cfg.dims.x)
    {
        return;
    }
    D4Sum4 acc[5] = {};
    let a = atom_partial(i);
    let slots = min((cfg.dims.x + 63u) / 64u, stripes) + select(cfg.scales.z != 0.0, stripes, 0u);
    for (var s = 0u; s < slots; s++)
    {
        let b = a + 5u * s;
        for (var r = 0u; r < 5u; r++)
        {
            acc[r] = d4_accumulate4(acc[r],partial[b+r],cfg.flags.z);
        }
    }
    for (var r = 0u; r < 5u; r++)
    {
        partial[a + r] = acc[r].hi + acc[r].lo;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_cn_gradient(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let i = gid.x;
    let n = cfg.dims.x;
    let a = atom_partial(i);
    var g = float3(0.0);
    var sx = float3(0.0);
    var sy = float3(0.0);
    var sz = float3(0.0);
    if (weights[16u * i + 15u] == 0.0)
    {
        let di = partial[a + 1u].w;
        for (var j = lane; j < n; j += 64u)
        {
            if (weights[16u * j + 15u] != 0.0)
            {
                continue;
            }
            let deriv = di + partial[atom_partial(j) + 1u].w;
            if (deriv == 0.0)
            {
                continue;
            }
            let d = pos[j].xyz - pos[i].xyz;
            let bounds = image_bounds(d, sqrt(cfg.cutoffs.x));
            let rc = cn_radius(atoms[i].radial.xz, atoms[j].radial.xz);
            for (var x = bounds.lo.x; x <= bounds.hi.x; x++)
            {
                let ys = y_bounds(bounds, d, x, sqrt(cfg.cutoffs.x));
                for (var y = ys.x; y <= ys.y; y++)
                {
                    for (var z = bounds.lo.z; z <= bounds.hi.z; z++)
                    {
                        let geom = image_sample(d, int3(x, y, z));
                        let v = geom.xyz;
                        let rr = geom.w;
                        if (rr < 1e-4 || rr > cfg.cutoffs.x)
                        {
                            continue;
                        }
                        let r = sqrt(rr);
                        let radial = -16.0 * rc.x * cn_factor(rc, rr, r).z / (rr * r);
                        let dv = radial * deriv * v;
                        g -= dv;
                        sx += 0.5 * dv.x * v;
                        sy += 0.5 * dv.y * v;
                        sz += 0.5 * dv.z * v;
                    }
                }
            }
        }
    }
    red0[lane] = float4(g, 0.0);
    red1[lane] = float4(sx, 0.0);
    red2[lane] = float4(sy, 0.0);
    red3[lane] = float4(sz, 0.0);
    red4[lane] = float4(0.0);
    reduce_five(lane);
    if (lane == 0u)
    {
        output[5u + 2u * i] = float4(partial[a].xyz, weights[16u * i + 14u]);
        output[6u + 2u * i] = partial[a + 1u] + red0[0];
        partial[a + 2u] += red1[0];
        partial[a + 3u] += red2[0];
        partial[a + 4u] += red3[0];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_result(uint lane : SV_GroupIndex)
{
    D4Sum4 totals[5] = {};
    for (var i = lane; i < cfg.dims.x; i += 64u)
    {
        let a = atom_partial(i);
        let zero = cfg.flags.z;
        let bad = weights[16u * i + 15u] + partial[a].w;
        totals[0] = d4_accumulate4(totals[0],float4(output[5u+2u*i].xyz,bad),zero);
        totals[1] = d4_accumulate4(totals[1],partial[a+2u],zero);
        totals[2] = d4_accumulate4(totals[2],partial[a+3u],zero);
        totals[3] = d4_accumulate4(totals[3],partial[a+4u],zero);
        totals[4] = d4_accumulate4(totals[4],float4(output[6u+2u*i].xyz,0.0),zero);
    }
    red0[lane] = totals[0].hi + totals[0].lo;
    red1[lane] = totals[1].hi + totals[1].lo;
    red2[lane] = totals[2].hi + totals[2].lo;
    red3[lane] = totals[3].hi + totals[3].lo;
    red4[lane] = totals[4].hi + totals[4].lo;
    reduce_five(lane);
    if (lane == 0u)
    {
        output[0] = red0[0];
        output[1] = red1[0];
        output[2] = red2[0];
        output[3] = red3[0];
        output[4] = red4[0];
        if (!admitted())
        {
            // Negative status distinguishes capacity errors. Preserve the
            // exact peak in the unused sigma components for one final read.
            let peak = asuint(images[7].xy);
            output[0].w = -1.0;
            output[1].w = float(peak.x & 65535u);
            output[2].w = float(peak.x >> 16u);
            output[3].w = float(peak.y);
        }
    }
}
