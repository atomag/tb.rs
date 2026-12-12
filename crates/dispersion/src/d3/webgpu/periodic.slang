// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common.slang"

// The header holds the cell, reciprocal rows, admission status and row (size, start).
// `link` (binding 5) holds N*N basis-pair records [sqrt(C6), dsC6_i, dsC6_j, R0] where
// dsC6_i = (dC6/dCN_i)/sqrt(C6) and R0 = 4/3 R_vdW, written by periodic_c6_pairs.
// Workspace (`partial`) layout in vec4 units:
//   [0, 40N)      8 five-vec4 tile slots per atom (4 two-body stripes, 4 ATM stripes)
//   [40N, 45N)    five-vec4 atom totals
//   [45N, 109N)   per-thread ATM edge offsets within each row (vec4<u32> per lane, one per stripe)
//   [109N, ...)   2 vec4 (32 bytes) per ATM edge: [v_ij.xyz, 1/r_ij], [R0_ij, sC6_ij, dsC6_ij, bitcast(j)]
// Every ATM edge list holds all images within the ATM cutoff, so each owner gathers its own
// energy, CN derivative, gradient and sigma in registers: no per-edge scatter/gather.
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> images;
static const uint stripes = 4u;
static const uint header_vec4 = 109u;

uint partial_length()
{
    uint count, stride;
    partial.GetDimensions(count, stride);
    return count;
}

uint atom_partial(uint i)
{
    return 5u * (8u * cfg.dims.x + i);
}

uint lane_offsets(uint i)
{
    return 45u * cfg.dims.x + 64u * i;
}

uint edge_slot(uint edge)
{
    return header_vec4 * cfg.dims.x + 2u * edge;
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

float3 lattice_mul(int3 t)
{
    return images[0].xyz * float(t.x) + images[1].xyz * float(t.y) + images[2].xyz * float(t.z);
}

struct Bounds
{
    int3 lo;
    int3 hi;
};

Bounds image_bounds(float3 v, float r)
{
    Bounds limits = (Bounds)0;
    for (var a = 0u; a < 3u; a++)
    {
        if ((cfg.dims.w & (1u << a)) != 0u)
        {
            let axis = images[4u + a];
            let center = -dot(axis.xyz, v);
            let radius = r * axis.w + 0.0001;
            limits.lo[a] = int(ceil(center - radius));
            limits.hi[a] = int(floor(center + radius));
        }
    }
    return limits;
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
    if (!valid_position(a) || !valid_position(b) || !valid_position(c))
    {
        return;
    }
    let det = dot(a, cross(b, c));
    if (abs(det) < 1e-3)
    {
        return;
    }
    let u = cross(b, c) / det;
    let v = cross(c, a) / det;
    let w = cross(a, b) / det;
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
    images[6] = float4(w, lengths.z);
    images[3] = float4(radius, 0.0, 0.0, 0.0);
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
    let rci = atoms[i].radial.x;
    let atm = cfg.scales.z != 0.0;
    let reach = sqrt(max(cfg.cutoffs.x, select(atm, cfg.cutoffs.z, 0.0)));
    var cn = 0.0;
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
        let rc = rci + atoms[j].radial.x;
        let bounds = image_bounds(d, reach);
        var c = 0u;
        for (var x = bounds.lo.x; x <= bounds.hi.x; x++)
        {
            for (var y = bounds.lo.y; y <= bounds.hi.y; y++)
            {
                for (var z = bounds.lo.z; z <= bounds.hi.z; z++)
                {
                    let t = int3(x, y, z);
                    let v = d + lattice_mul(t);
                    let rr = dot(v, v);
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
                        cn += sigmoid(16.0 * (rc * inverse_sqrt(rr) - 1.0)).x;
                    }
                    if (atm && rr <= cfg.cutoffs.z)
                    {
                        c++;
                    }
                }
            }
        }
        cnt[stripe] += c;
    }
    let mine = uint4(cnt[0], cnt[1], cnt[2], cnt[3]);
    counts[lane] = mine;
    red0[lane] = float4(cn, bad, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();
    // Inclusive Hillis-Steele scan of per-stripe counts across lanes.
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
    for (var step = 32u; step > 0u; step /= 2u)
    {
        if (lane < step)
        {
            red0[lane] += red0[lane + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    let total = counts[63];
    let stripe_base = uint4(0u, total.x, total.x + total.y, total.x + total.y + total.z);
    partial[lane_offsets(i) + lane] = asfloat(stripe_base + counts[lane] - mine);
    if (lane == 0u)
    {
        images[8u + i] = asfloat(uint4(stripe_base.w + total.w, 0u, 0u, 0u));
        for (var r = 0u; r < 16u; r++)
        {
            weights[16u * i + r] = 0.0;
        }
        let cn_i = red0[0].x;
        weights[16u * i + 14u] = cn_i;
        weights[16u * i + 15u] = red0[0].y;
        if (red0[0].y == 0.0)
        {
            float logs[7] = {};
            var largest = -1e30;
            for (var r = 0u; r < atoms[i].info.y; r++)
            {
                let d = cn_i - ref_cn(i, r);
                logs[r] = -4.0 * d * d;
                largest = max(largest, logs[r]);
            }
            if (largest < -700.0)
            {
                weights[16u * i + 15u] = 1.0;
            }
            else
            {
                var norm = 0.0;
                var mean = 0.0;
                for (var r = 0u; r < atoms[i].info.y; r++)
                {
                    logs[r] = exp(logs[r] - largest);
                    norm += logs[r];
                    mean += logs[r] * ref_cn(i, r);
                }
                mean /= norm;
                for (var r = 0u; r < atoms[i].info.y; r++)
                {
                    let w = logs[r] / norm;
                    weights[16u * i + r] = w;
                    weights[16u * i + 7u + r] = 8.0 * w * (ref_cn(i, r) - mean);
                }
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
    let n = cfg.dims.x;
    let chunk = (n + 63u) / 64u;
    let first = min(lane * chunk, n);
    let last = min(first + chunk, n);
    var sum = uint2(0u);
    for (var i = first; i < last; i++)
    {
        sum = add64(sum, uint2(asuint(images[8u + i].x), 0u));
    }
    scan64[lane] = sum;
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
    let total = scan64[63];
    var run = select(lane > 0u, scan64[max(lane, 1u) - 1u], uint2(0u));
    for (var i = first; i < last; i++)
    {
        images[8u + i].y = asfloat(run.x);
        run = add64(run, uint2(asuint(images[8u + i].x), 0u));
    }
    if (lane == 0u)
    {
        let room = (partial_length() - header_vec4 * n) / 2u;
        images[7] = asfloat(uint4(total.x, total.y, uint(total.y != 0u || total.x > room), 0u));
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
        for (var a = 0u; a < atoms[i].info.y; a++)
        {
            var row = 0.0;
            var drow = 0.0;
            for (var b = 0u; b < atoms[j].info.y; b++)
            {
                let value = tables[start + 7u * a + b];
                row += value * weights[16u * j + b];
                drow += value * weights[16u * j + 7u + b];
            }
            c6 += weights[16u * i + a] * row;
            di += weights[16u * i + 7u + a] * row;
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
    let i = gid.x;
    let n = cfg.dims.x;
    let stripe = gid.y;
    var bj = 0.0;
    var grad = float3(0.0);
    var dc = 0.0;
    var sx = float3(0.0);
    var sy = float3(0.0);
    var sz = float3(0.0);
    if (admitted() && weights[16u * i + 15u] == 0.0)
    {
        let offsets = asuint(partial[lane_offsets(i) + lane]);
        var edge = row_start(i) + offsets[stripe];
        let pi = pos[i].xyz;
        let si = atoms[i].info.x;
        let r4i = 3.0 * atoms[i].radial.y;
        let atm = cfg.scales.z != 0.0;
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
                for (var y = bounds.lo.y; y <= bounds.hi.y; y++)
                {
                    for (var z = bounds.lo.z; z <= bounds.hi.z; z++)
                    {
                        let t = int3(x, y, z);
                        let v = d + lattice_mul(t);
                        let rr = dot(v, v);
                        if (rr < 1e-4)
                        {
                            continue;
                        }
                        if (atm && rr <= cfg.cutoffs.z)
                        {
                            let slot = edge_slot(edge);
                            partial[slot] = float4(v, inverse_sqrt(rr));
                            partial[slot + 1u] = record;
                            edge++;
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
    }
    red0[lane] = float4(bj, bj, 0.0, 0.0);
    red1[lane] = float4(grad, dc);
    red2[lane] = float4(sx, 0.0);
    red3[lane] = float4(sy, 0.0);
    red4[lane] = float4(sz, 0.0);
    reduce_five(lane);
    if (lane == 0u)
    {
        save_partial(5u * (8u * i + stripe));
    }
}

// Owner-side periodic ATM: thread (stripe, lane) hoists edge a and pairs it with every later
// edge b of row i. All sums stay in registers; one reduction and one write per workgroup.
[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_atm(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    let i = gid.x;
    let stripe = gid.y;
    let live = admitted() && weights[16u * i + 15u] == 0.0 && cfg.scales.z != 0.0;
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
        save_partial(5u * (8u * i + stripes + stripe));
    }
}

// Sum the 4 two-body and 4 ATM workgroup slots of each atom (one thread per atom).
[shader("compute")]
[numthreads(64, 1, 1)]
void periodic_gather(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    if (i >= cfg.dims.x)
    {
        return;
    }
    float4 acc[5] = {};
    for (var s = 0u; s < 8u; s++)
    {
        let b = 5u * (8u * i + s);
        for (var r = 0u; r < 5u; r++)
        {
            acc[r] += partial[b + r];
        }
    }
    let a = atom_partial(i);
    for (var r = 0u; r < 5u; r++)
    {
        partial[a + r] = acc[r];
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
            let rc = atoms[i].radial.x + atoms[j].radial.x;
            for (var x = bounds.lo.x; x <= bounds.hi.x; x++)
            {
                for (var y = bounds.lo.y; y <= bounds.hi.y; y++)
                {
                    for (var z = bounds.lo.z; z <= bounds.hi.z; z++)
                    {
                        let v = d + lattice_mul(int3(x, y, z));
                        let rr = dot(v, v);
                        if (rr < 1e-4 || rr > cfg.cutoffs.x)
                        {
                            continue;
                        }
                        let ir = inverse_sqrt(rr);
                        let radial = -16.0 * rc * ir * ir * ir * sigmoid(16.0 * (rc * ir - 1.0)).y;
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
    var e = float4(0.0);
    var sx = float4(0.0);
    var sy = float4(0.0);
    var sz = float4(0.0);
    var net = float4(0.0);
    for (var i = lane; i < cfg.dims.x; i += 64u)
    {
        e += float4(output[5u + 2u * i].xyz, weights[16u * i + 15u]);
        let a = atom_partial(i);
        sx += partial[a + 2u];
        sy += partial[a + 3u];
        sz += partial[a + 4u];
        net += float4(output[6u + 2u * i].xyz, 0.0);
    }
    red0[lane] = e;
    red1[lane] = sx;
    red2[lane] = sy;
    red3[lane] = sz;
    red4[lane] = net;
    reduce_five(lane);
    if (lane == 0u)
    {
        output[0] = red0[0] + float4(0.0, 0.0, 0.0, float(asuint(images[7].z)));
        output[1] = red1[0];
        output[2] = red2[0];
        output[3] = red3[0];
        output[4] = red4[0];
    }
}
