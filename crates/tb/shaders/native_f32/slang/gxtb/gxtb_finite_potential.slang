// SPDX-License-Identifier: LGPL-3.0-or-later
// Molecular operators use the central image and the internal coordination channel.
#include "common/repulsion_radial.slang"

struct Params
{
    uint4 counts;   // atoms, shells, lower triangle including diagonal, spin
    uint4 offsets0; // onsite, offsite, TB2, gamma
    uint4 offsets1; // tau, TB4, spin, reserved
    uint4 tables;   // radii, optional atomic quadratic, shell auxiliaries, rounding mask
    float4 tb;      // screening, TB3 strength, range, onsite exponent
    float4 amplitudes;
    float4 slopes;
    float4 fourth;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> geometry;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> laws;
[[vk::binding(3, 0)]] StructuredBuffer<float> constants;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> shells;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> positions;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> scales;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> factors;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(9, 0)]] StructuredBuffer<uint> owners;
[[vk::binding(12, 0)]] StructuredBuffer<Species> species;

float pround(float value)
{
    return asfloat(asuint(value) ^ params.tables.w);
}
#include "common/periodic_twofold.slang"

bool valid4(float4 value)
{
    return all((asuint(value) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

uint row_start(uint i)
{
    return i * (i + 1u) / 2u;
}

uint2 endpoints(uint index)
{
    var i = uint(sqrt(2.0 * float(index) + 0.25) - 0.5);
    if (row_start(i) > index) { i--; }
    if (row_start(i + 1u) <= index) { i++; }
    return uint2(i, index - row_start(i));
}

uint slot(uint i)
{
    return 1u + params.counts.x + 2u * i;
}

struct Point
{
    float3 r;
    float2 square;
};

Point separation(uint i, uint j)
{
    let a = slot(i);
    let b = slot(j);
    Point point = (Point)0;
    for (var k = 0u; k < 3u; k++)
    {
        let v = padd(float2(geometry[a][k], geometry[a + 1u][k]),
                    -float2(geometry[b][k], geometry[b + 1u][k]));
        point.r[k] = v.x + v.y;
        point.square = padd(point.square, pmul(v, v));
    }
    return point;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_potential_inputs_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    if (i >= n) { return; }
    let a = slot(i);
    let hi = geometry[a];
    let lo = geometry[a + 1u];
    let cn = hi.w + lo.w;
    if (!valid4(hi) || !valid4(lo) || cn < 0.0)
    {
        status[0].or (4u);
        return;
    }
    // AES reads the centered coordinates in two planes.
    positions[i] = float4(hi.xyz, 0.0);
    positions[n + i] = float4(lo.xyz, 0.0);
    let root = sqrt(cn + 1.0e-12);
    let x = root - 1.0e-6;
    let dx = 0.5 / root;
    let block = laws[2u * i];
    let atom = asfloat(laws[2u * i + 1u]);
    scales[i] = 1.0 + atom.x * x;
    scales[n + i] = atom.x * dx;
    let rep_atom = species[i];
    scales[2u * n + i] = rep_atom.alpha * (1.0 + rep_atom.scale * x);
    scales[3u * n + i] = rep_atom.alpha * rep_atom.scale * dx;
    for (var local = 0u; local < block.y; local++)
    {
        let s = block.x + local;
        let base = 2u * n + 3u * s;
        let law = asfloat(laws[base]);
        let table = asfloat(laws[base + 1u]);
        let weights = asfloat(laws[base + 2u]);
        let u0 = law.z * table.x;
        let u = u0 * (1.0 + law.w * x);
        if (!(u > 0.0))
        {
            status[0].or (2u);
            return;
        }
        shells[params.offsets0.x + s] = law.x * (1.0 + law.y * x);
        shells[params.offsets0.w + s] = table.w * weights.x;
        shells[params.offsets1.y + s] = params.fourth.x * weights.y;
        let aux = params.tables.z + 4u * s;
        let inv = 1.0 / u;
        shells[aux] = inv;
        // Each endpoint contributes one half of d(1/U)/dCN to h.
        shells[aux + 1u] = -0.5 * inv * inv * u0 * law.w * dx;
        shells[aux + 2u] = padd(float2(table.y, weights.z), -float2(table.z, weights.w)).x;
        shells[aux + 3u] = law.x * law.y * dx;
        if (params.counts.w != 0u)
        {
            for (var k = 0u; k < block.y; k++)
            {
                let w = constants[block.w + local * block.y + k];
                shells[params.offsets1.z + s * params.counts.y + block.x + k] = atom.z * w;
            }
        }
    }
}

// Evaluate the small tail directly when the argument is negative.
float cdf(float x)
{
    if (x == 0.0) { return 0.5; }
    let t = 1.0 / (1.0 + 0.3275911 * abs(x));
    let tail = 0.5 * t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
               t * (-1.453152027 + t * 1.061405429)))) * exp(-x * x);
    return select(x < 0.0, tail, 1.0 - tail);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_potential_pairs_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = gid.x + gid.y * grid.x * 64u;
    if (index >= params.counts.z) { return; }
    let ij = endpoints(index);
    let i = ij.x;
    let j = ij.y;
    let left = laws[2u * i];
    let right = laws[2u * j];
    var distance = 0.0;
    var screen = 1.0;
    if (i != j)
    {
        let point = separation(i, j);
        if (!(point.square.x > 1.0e-24))
        {
            status[0].or (2u);
            return;
        }
        distance = sqrt(point.square.x);
        screen = exp(-params.tb.x * distance);
        let pair = row_start(max(left.z, right.z)) + min(left.z, right.z);
        let radius = constants[params.tables.x + pair];
        let reference = radius * (0.5 * (asfloat(laws[2u * i + 1u].y) + asfloat(laws[2u * j + 1u].y)));
        let arg = params.slopes * (distance - reference);
        // The released fifth, seventh and ninth powers share one damping slope.
        let tail = cdf(arg.y);
        let damp = params.amplitudes * float4(cdf(arg.x), tail, tail, tail);
        let r3 = distance * point.square.x;
        let r5 = r3 * point.square.x;
        let r7 = r5 * point.square.x;
        let r9 = r7 * point.square.x;
        let f = damp / float4(r3, r5, r7, 3.0 * r9);
        if (!valid4(f)) { status[0].or (8u); return; }
        let base = 5u * (index - i);
        for (var k = 0u; k < 4u; k++) { factors[base + k] = f[k]; }
        factors[base + 4u] = distance - reference;
    }
    for (var a = 0u; a < left.y; a++)
    {
        let s = left.x + a;
        let end = select(i == j, a + 1u, right.y);
        for (var b = 0u; b < end; b++)
        {
            let t = right.x + b;
            let h = 0.5 * (shells[params.tables.z + 4u * s] + shells[params.tables.z + 4u * t]);
            let kernel = 1.0 / (distance + screen * h);
            var tau = 0.0;
            if (i == j) { tau = -params.tb.w / (h * h); }
            else
            {
                let hr = h * distance;
                let y = params.tb.y * hr;
                tau = params.tb.z * hr * (1.0 - 0.5 * y) * exp(-y);
            }
            if (!valid4(float4(kernel, tau, h, distance))) { status[0].or (8u); return; }
            let st = s * params.counts.y + t;
            let ts = t * params.counts.y + s;
            shells[params.offsets0.z + st] = kernel;
            shells[params.offsets1.x + st] = tau;
            if (s != t)
            {
                shells[params.offsets0.z + ts] = kernel;
                shells[params.offsets1.x + ts] = tau;
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_potential_offsite_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let s = gid.x + gid.y * grid.x * 64u;
    if (s >= params.counts.y) { return; }
    let i = owners[s];
    var sum = float2(0.0);
    for (var t = 0u; t < params.counts.y; t++)
    {
        let j = owners[t];
        let row = params.offsets0.z + s * params.counts.y + t;
        let kernel = shells[row];
        if (i != j)
        {
            let q = shells[params.tables.z + 4u * t + 2u];
            sum = padd(sum, pmul(float2(kernel, 0.0), float2(q, 0.0)));
        }
        // An external atomic quadratic acts on TB2 only. Each invocation owns a full row.
        if (params.tables.y != 0u)
        {
            let v = kernel + constants[params.tables.y + i * params.counts.x + j];
            if (!valid4(float4(v))) { status[0].or (8u); return; }
            shells[row] = v;
        }
    }
    if (!valid4(float4(sum, 0.0, 0.0))) { status[0].or (8u); return; }
    shells[params.offsets0.y + s] = sum.x + sum.y;
}

// Fixed-state derivatives. Magnetic and TB4 coefficients have no explicit geometry dependence.
struct ResponseParams
{
    uint4 charge; // qsh, switched qsh, qat, effective repulsion charge
    uint4 moment; // dipole, quadrupole, sigma, reserved
    uint4 rows;   // pre and post gradients, pre and post CN
};

struct RepulsionParams
{
    uint4 dims;
    float2 cutoff;
    uint finite_layout;
    uint pad;
};

[[vk::binding(10, 0)]] ConstantBuffer<ResponseParams> response;
[[vk::binding(11, 0)]] ConstantBuffer<RepulsionParams> rep;
[[vk::binding(13, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(14, 0)]] StructuredBuffer<float2> sources;
[[vk::binding(15, 0)]] RWStructuredBuffer<float> records;
[[vk::binding(16, 0)]] RWStructuredBuffer<float2> output;

float source(uint index)
{
    let v = sources[index];
    return v.x + v.y;
}

struct Moment
{
    float q;
    float3 mu;
    float4 q0;
    float2 q1;
};

Moment moment_at(uint i)
{
    let d = response.moment.x + 3u * i;
    let q = response.moment.y + 6u * i;
    Moment m;
    m.q = source(response.charge.z + i);
    m.mu = float3(source(d), source(d + 1u), source(d + 2u));
    m.q0 = float4(source(q), source(q + 1u), source(q + 2u), source(q + 3u));
    m.q1 = float2(source(q + 4u), source(q + 5u));
    return m;
}

float3 qm(Moment m, float3 r)
{
    return float3(m.q0.x * r.x + m.q0.y * r.y + m.q0.w * r.z,
                  m.q0.y * r.x + m.q0.z * r.y + m.q1.x * r.z,
                  m.q0.w * r.x + m.q1.x * r.y + m.q1.y * r.z);
}

// Eq. 116 uses r = Rj - Ri. The two rank-five numerators share one damping law.
float3 aes_gradient(uint i, uint j, uint base, float3 r, float r2, float distance, out float2 cn)
{
    let left = moment_at(i);
    let right = moment_at(j);
    let mi = scales[i] * left.mu;
    let mj = scales[j] * right.mu;
    let a = qm(left, r);
    let b = qm(right, r);
    let u = dot(r, a);
    let v = dot(r, b);
    let x = dot(mi, r);
    let y = dot(mj, r);
    let mm = dot(mi, mj);
    let c = dot(mi, b) - dot(mj, a);
    let ab = dot(a, b);
    let tr = left.q0.x * right.q0.x + left.q0.z * right.q0.z + left.q1.y * right.q1.y +
             2.0 * (left.q0.y * right.q0.y + left.q0.w * right.q0.w + left.q1.x * right.q1.x);
    let numerator = float4(right.q * x - left.q * y,
                           r2 * mm - 3.0 * x * y + right.q * u + left.q * v,
                           5.0 * (x * v - y * u) - 2.0 * r2 * c,
                           35.0 * u * v - 20.0 * r2 * ab + 3.0 * r2 * r2 * tr);
    let g3 = right.q * mi - left.q * mj;
    let g5 = 2.0 * (mm * r + right.q * a + left.q * b) - 3.0 * (x * mj + y * mi);
    let g7 = 5.0 * (mi * v + 2.0 * x * b - mj * u - 2.0 * y * a) -
             4.0 * r * c - 2.0 * r2 * (qm(right, mi) - qm(left, mj));
    let g9 = 70.0 * (u * b + v * a) - 40.0 * r * ab -
             20.0 * r2 * (qm(left, b) + qm(right, a)) + 12.0 * r2 * tr * r;
    let f = float4(factors[base], factors[base + 1u], factors[base + 2u], factors[base + 3u]);
    let arg = params.slopes * factors[base + 4u];
    let decay = exp(-arg.xy * arg.xy);
    let df = params.amplitudes * params.slopes * decay.xyyy / 1.772453850905516;
    let r3 = distance * r2;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    let radial_derivative = df / float4(r3, r5, r7, 3.0 * r9) / distance -
                            float4(3.0, 5.0, 7.0, 9.0) * f / r2;
    let di = f.x * right.q * r + f.y * (r2 * mj - 3.0 * y * r) +
             f.z * (5.0 * v * r - 2.0 * r2 * b);
    let dj = -f.x * left.q * r + f.y * (r2 * mi - 3.0 * x * r) -
             f.z * (5.0 * u * r - 2.0 * r2 * a);
    cn = float2(scales[params.counts.x + i] * dot(left.mu, di),
                scales[params.counts.x + j] * dot(right.mu, dj));
    return f.x * g3 + f.y * g5 + f.z * g7 + f.w * g9 + dot(numerator, radial_derivative) * r;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_potential_response_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = gid.x + gid.y * grid.x * 64u;
    if (index >= params.counts.z) { return; }
    let ij = endpoints(index);
    let i = ij.x;
    let j = ij.y;
    let left = laws[2u * i];
    let right = laws[2u * j];
    let point = separation(i, j);
    let distance = sqrt(point.square.x);
    let screen = exp(-params.tb.x * distance);
    var dr = float2(0.0);
    var dleft = float2(0.0);
    var dright = float2(0.0);
    for (var a = 0u; a < left.y; a++)
    {
        let s = left.x + a;
        let si = params.tables.z + 4u * s;
        let qi = source(response.charge.x + s);
        let gi = shells[params.offsets0.w + s] * qi;
        if (i == j)
        {
            let switched = sources[response.charge.y + s];
            dleft = padd(dleft, pmul(switched, float2(shells[si + 3u], 0.0)));
        }
        let end = select(i == j, a + 1u, right.y);
        for (var b = 0u; b < end; b++)
        {
            let t = right.x + b;
            let sj = params.tables.z + 4u * t;
            let qj = source(response.charge.x + t);
            let gj = shells[params.offsets0.w + t] * qj;
            let h = 0.5 * (shells[si] + shells[sj]);
            // Combine both directed cubic weights. The diagonal has one direction.
            let product = qi * qj;
            let cubic = product * select(s == t, gi, gi + gj) / 3.0;
            let st = params.offsets0.z + s * params.counts.y + t;
            var kernel = shells[st];
            if (params.tables.y != 0u)
            {
                // The external quadratic has its own response. Differentiate only bare TB2 here.
                kernel = 1.0 / (distance + screen * h);
            }
            var dh = 0.0;
            if (i == j)
            {
                let weight = select(s == t, 0.5, 1.0) * product;
                dh = -weight * kernel * kernel + cubic * 2.0 * params.tb.w / (h * h * h);
            }
            else
            {
                let weight = product + qi * shells[sj + 2u] + qj * shells[si + 2u];
                let y = params.tb.y * h * distance;
                let shape = cubic * params.tb.z * (1.0 - 2.0 * y + 0.5 * y * y) * exp(-y);
                let dk = -weight * kernel * kernel;
                dr = padd(dr, float2(dk * (1.0 - params.tb.x * screen * h) + h * shape, 0.0));
                dh = dk * screen + distance * shape;
            }
            dleft = padd(dleft, float2(dh * shells[si + 1u], 0.0));
            dright = padd(dright, float2(dh * shells[sj + 1u], 0.0));
        }
    }
    if (i == j)
    {
        let onsite = padd(dleft, dright);
        records[8u * (params.counts.z - params.counts.x) + i] = onsite.x + onsite.y;
        return;
    }
    let pair = index - i;
    float2 cn;
    let aes = aes_gradient(i, j, 5u * pair, -point.r, point.square.x, distance, cn);
    let grad = (dr.x + dr.y) / distance * point.r - aes;
    cn += float2(dleft.x + dleft.y, dright.x + dright.y);
    var repulsion = float3(0.0);
    // The basis template pass stores the squared cutoff for both repulsion passes.
    if (padd(point.square, -rep.cutoff).x <= 0.0 && point.square.x >= 1.0e-12)
    {
        let n = params.counts.x;
        let ai = scales[2u * n + i];
        let aj = scales[2u * n + j];
        let denominator = ai + aj;
        let alpha = ai * aj / denominator;
        let ratio = float2(aj, ai) / denominator;
        let da = float2(scales[3u * n + i], scales[3u * n + j]);
        let law = pairs[species[j].type_id * rep.dims.z + species[i].type_id];
        let slope = radial(distance, alpha, law);
        let z = pmul(sources[response.charge.w + i], sources[response.charge.w + j]);
        repulsion = (z.x + z.y) * float3(slope.y / distance, slope.z * ratio * ratio * da);
    }
    if (!valid4(float4(grad, cn.x)) || !valid4(float4(repulsion, cn.y))) { status[0].or (8u); }
    // Store one signed gradient and both endpoint CN derivatives for each owner.
    let base = 8u * pair;
    for (var k = 0u; k < 3u; k++) { records[base + k] = grad[k]; }
    records[base + 3u] = cn.x;
    records[base + 4u] = cn.y;
    for (var k = 0u; k < 3u; k++) { records[base + 5u + k] = repulsion[k]; }
}

groupshared float2 partial[9][64];

void accumulate_row(uint row, float2 term)
{
    let value = padd(output[row], term);
    if (!valid4(float4(value, 0.0, 0.0))) { status[0].or (8u); }
    output[row] = value;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_potential_gather_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                       uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    let n = params.counts.x;
    if (owner > n) { return; }
    let strain = owner == n;
    let count = select(strain, params.counts.z - n, n);
    float2 sum[9] = {};
    for (var k = lane; k < count; k += 64u)
    {
        var i = max(owner, k);
        var j = min(owner, k);
        if (strain)
        {
            let ij = endpoints(k);
            i = ij.x + 1u;
            j = ij.y;
        }
        else if (owner == k)
        {
            sum[3] = padd(sum[3], float2(records[8u * (params.counts.z - n) + owner], 0.0));
            continue;
        }
        let base = 8u * (i * (i - 1u) / 2u + j);
        let r = separation(i, j).r;
        let g = float3(records[base], records[base + 1u], records[base + 2u]);
        let rep_grad = records[base + 5u] * r;
        if (strain)
        {
            for (var a = 0u; a < 3u; a++)
            {
                let total = psum(g[a], rep_grad[a]);
                for (var b = 0u; b < 3u; b++)
                {
                    let c = 3u * a + b;
                    sum[c] = padd(sum[c], pmul(total, float2(r[b], 0.0)));
                }
            }
        }
        else
        {
            let direction = select(owner == i, 1.0, -1.0);
            for (var a = 0u; a < 3u; a++)
            {
                sum[a] = padd(sum[a], float2(direction * g[a], 0.0));
                sum[4u + a] = padd(sum[4u + a], float2(direction * rep_grad[a], 0.0));
            }
            let side = select(owner == i, 0u, 1u);
            sum[3] = padd(sum[3], float2(records[base + 3u + side], 0.0));
            sum[7] = padd(sum[7], float2(records[base + 6u + side], 0.0));
        }
    }
    for (var c = 0u; c < 9u; c++) { partial[c][lane] = sum[c]; }
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            for (var c = 0u; c < 9u; c++)
            {
                partial[c][lane] = padd(partial[c][lane], partial[c][lane + stride]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane != 0u) { return; }
    if (strain)
    {
        for (var c = 0u; c < 9u; c++) { accumulate_row(response.moment.z + c, partial[c][0]); }
        return;
    }
    for (var a = 0u; a < 3u; a++)
    {
        accumulate_row(response.rows.x + 3u * owner + a, partial[a][0]);
        accumulate_row(response.rows.y + 3u * owner + a, partial[4u + a][0]);
    }
    accumulate_row(response.rows.z + owner, partial[3][0]);
    accumulate_row(response.rows.w + owner, partial[7][0]);
}
