// SPDX-License-Identifier: LGPL-3.0-or-later
#include "precision.slang"

// Both finite CN passes include only this arithmetic. The error bound covers
// the rounded edge, the three-term dot product and a truncated cutoff word.
// 32 binary32 unit roundoffs leave room for separate multiply and add steps.
float d4_cutoff_band(float cutoff2)
{
    return (32.0 * 5.9604644775390625e-8) * cutoff2;
}

bool d4_near_cutoff(float squared, float cutoff2)
{
    return abs(cutoff2 - squared) <= d4_cutoff_band(cutoff2);
}

// Only boundary decisions need the CPU rounding points. Store a nonnegative
// magnitude as (m.x * 2^32 + m.y) * 2^(e-52). Bit 52 is set except for zero.
// Normal f32 coordinate words keep all intermediate exponents above -1024.
struct D4Magnitude
{
    uint2 m;
    int e;
};

D4Magnitude d4_zero()
{
    return D4Magnitude(uint2(0u), -1024);
}

bool d4_less_words(uint2 a, uint2 b)
{
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

bool d4_less(D4Magnitude a, D4Magnitude b)
{
    return a.e < b.e || (a.e == b.e && d4_less_words(a.m, b.m));
}

uint2 d4_plus(uint2 a, uint2 b)
{
    let low = a.y + b.y;
    return uint2(a.x + b.x + uint(low < a.y), low);
}

uint2 d4_minus(uint2 a, uint2 b)
{
    return uint2(a.x - b.x - uint(a.y < b.y), a.y - b.y);
}

uint2 d4_left(uint2 a, uint n)
{
    if (n == 0u) return a;
    if (n >= 32u) return uint2(a.y << (n - 32u), 0u);
    return uint2((a.x << n) | (a.y >> (32u - n)), a.y << n);
}

// Shift by at most 54 places. Preserve a sticky bit for round-to-nearest-even.
uint2 d4_align(uint2 a, uint n)
{
    if (n == 0u) return a;
    if (n >= 32u)
    {
        let shift = n - 32u;
        let lost = a.y | (a.x & ((1u << shift) - 1u));
        return uint2(0u, (a.x >> shift) | uint(lost != 0u));
    }
    let lost = a.y & ((1u << n) - 1u);
    return uint2(a.x >> n, (a.x << (32u - n)) | (a.y >> n) | uint(lost != 0u));
}

// The input exponent refers to bit 55. Remove guard, round and sticky bits
// only after normalization, including cancellation across a power of two.
D4Magnitude d4_round53(uint2 words, int exponent)
{
    if (all(words == uint2(0u))) return d4_zero();
    let top = words.x != 0u ? 32 + int(firstbithigh(words.x)) : int(firstbithigh(words.y));
    let shift = top - 55;
    var m = words;
    if (shift > 0) m = d4_align(m, uint(shift));
    if (shift < 0) m = d4_left(m, uint(-shift));
    m = d4_plus(m, uint2(0u, 3u + ((m.y >> 3u) & 1u)));
    if (m.x >= 0x01000000u)
        return D4Magnitude(uint2(0x00100000u, 0u), exponent + shift + 1);
    return D4Magnitude(uint2(m.x >> 3u, (m.x << 29u) | (m.y >> 3u)), exponent + shift);
}

// Undo the host normalization of a 24-bit or 5-bit significand chunk.
uint d4_chunk(float word, int leading)
{
    let bits = asuint(word) & 0x7fffffffu;
    if (bits == 0u) return 0u;
    return ((bits & 0x007fffffu) | 0x00800000u) >> uint(leading - int(bits >> 23u));
}

D4Magnitude d4_unpack(float high, uint residual)
{
    let bits = asuint(high) & 0x7fffffffu;
    if (bits == 0u) return d4_zero();
    let h = (bits & 0x007fffffu) | 0x00800000u;
    return D4Magnitude(uint2(h >> 3u, (h << 29u) | residual), int(bits >> 23u) - 127);
}

uint d4_residual_bits(float3 words)
{
    let e = int((asuint(words.x) >> 23u) & 255u);
    let mid = d4_chunk(words.y, e - 24);
    let tail = d4_chunk(words.z, e - 29);
    return (mid << 5u) | tail;
}

D4Magnitude d4_words(float3 words)
{
    return d4_unpack(words.x, d4_residual_bits(words));
}

// The 29 low bits can cancel a whole high-word step only for adjacent
// high words. Subtract those bits as integers before the first f32 rounding.
float3 d4_molecular_delta(float3 ah, float3 am, float3 al, float3 bh, float3 bm, float3 bl, uint zero)
{
    let hi = d4_round4(float4(ah - bh, 0.0), zero);
    let leading = d4_accumulate4(D4Sum4(hi, float4(0.0)), float4(am - bm, 0.0), zero);
    let tail = d4_round4(float4(al - bl, 0.0), zero);
    var delta = d4_round4(leading.hi + d4_round4(leading.lo + tail, zero), zero).xyz;
    let a = asuint(ah);
    let b = asuint(bh);
    let adjacent = (max(a, b) - min(a, b)) == uint3(1u);
    if (any(adjacent))
    {
        for (var axis = 0u; axis < 3u; axis++)
        {
            if (!adjacent[axis]) continue;
            let ar = d4_residual_bits(float3(ah[axis], am[axis], al[axis]));
            let br = d4_residual_bits(float3(bh[axis], bm[axis], bl[axis]));
            // The larger magnitude has twice the spacing across a power of two.
            // The signed high difference supplies the scale and direction.
            let larger = a[axis] > b[axis];
            let shift = (max(a[axis], b[axis]) >> 23u) - (min(a[axis], b[axis]) >> 23u);
            let units = (1u << 29u) - select(larger, br, ar) + (select(larger, ar, br) << shift);
            delta[axis] = hi[axis] * (float(units) / float(1u << 29u));
        }
    }
    return delta;
}

// Return the rounded sum or absolute difference. Beyond 54 bits the smaller
// operand cannot reach even half the spacing below a power of two.
D4Magnitude d4_combine(D4Magnitude a, D4Magnitude b, bool subtract)
{
    var large = a;
    var small = b;
    if (d4_less(a, b))
    {
        large = b;
        small = a;
    }
    let shift = uint(large.e - small.e);
    if (shift > 54u) return large;
    let x = d4_left(large.m, 3u);
    let y = d4_align(d4_left(small.m, 3u), shift);
    return d4_round53(subtract ? d4_minus(x, y) : d4_plus(x, y), large.e);
}

// Four radix-2^14 digits give an exact 106-bit product. Each column fits
// in 30 bits. Retain the leading 64 of 112 bits and fold the rest into bit 0.
D4Magnitude d4_square53(D4Magnitude a)
{
    if (a.m.x == 0u) return a;
    let d = uint4(a.m.y, a.m.y >> 14u, (a.m.y >> 28u) | (a.m.x << 4u),
                      a.m.x >> 10u) & uint4(0x3fffu);
    var p = uint2(0u);
    var lost = 0u;
    var carry = 0u;
    for (var k = 0u; k < 8u; k++)
    {
        var column = carry;
        for (var i = k > 3u ? k - 3u : 0u; i <= min(k, 3u); i++)
        {
            column += d[i] * d[k - i];
        }
        carry = column >> 14u;
        lost |= p.y & 0x3fffu;
        p = uint2((column << 18u) | (p.x >> 14u), (p.x << 18u) | (p.y >> 14u));
    }
    p.y |= uint(lost != 0u);
    return d4_round53(p, 2 * a.e - 1);
}

// The molecular CPU kernels round each subtraction and product separately,
// then evaluate (x*x + y*y) + z*z. The cutoff square has its own rounding.
D4Magnitude d4_norm53(float3 ah, float3 am, float3 al, float3 bh, float3 bm, float3 bl)
{
    var sum = d4_zero();
    for (var axis = 0u; axis < 3u; axis++)
    {
        let a = d4_words(float3(ah[axis], am[axis], al[axis]));
        let b = d4_words(float3(bh[axis], bm[axis], bl[axis]));
        let same_sign = ((asuint(ah[axis]) ^ asuint(bh[axis])) >> 31u) == 0u;
        let delta = d4_combine(a, b, same_sign);
        sum = d4_combine(sum, d4_square53(delta), false);
    }
    return sum;
}

#ifndef GXTB_D4_CUTOFF_ONLY
#include "../../shader_math.slang"

// Shared D4 pair/ATM energy and analytical response.
// Provenance: tb/disp/d4 two-body and ATM traversals and their pinned source tests.
// Legacy task ABI and entry points are preserved. counts.z selects the C6 ABI:
// 0=revD4 geometry-factorized, 1=full coefficients with neutral ATM, 2=full live ATM,
// 3=compact molecular EEQ features.
// counts.w retains ATM Cartesian multiplicity: 0=variational,1=legacy.
struct Params
{
    uint4 counts;
    float4 cell0;
    float4 cell1;
    float4 cell2;
};

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
};

struct Task
{
    uint4 atoms;
    int4 image_j;
    int4 image_k;
    float4 p0;
    float4 p1;
    float4 p2;
    float4 p3;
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

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<Task> tasks;
[[vk::binding(3, 0)]] RWStructuredBuffer<Response> output;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(5, 0)]] StructuredBuffer<float4> factors;
// Standalone periodic image metadata; unused by legacy explicit-task entry points.
[[vk::binding(6, 0)]] StructuredBuffer<float4> periodic;
// Standalone molecules use row bounds and bit adjacency. Periodic g-xTB
// uses image masks. Finite g-xTB stores one switch and derivative per edge.
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> neighbor_bits;

uint tasks_length()
{
    uint count, stride;
    tasks.GetDimensions(count, stride);
    return count;
}

uint periodic_length()
{
    uint count, stride;
    periodic.GetDimensions(count, stride);
    return count;
}

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint neighbor_bits_length()
{
    uint count, stride;
    neighbor_bits.GetDimensions(count, stride);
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

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float portable_erf(float x)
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

float3 shift(int4 image)
{
    return params.cell0.xyz * float(image.x) + params.cell1.xyz * float(image.y) +
           params.cell2.xyz * float(image.z);
}

float3 coordinate_tail(Atom a)
{
    return float3(a.position.w, a.adjoint.w, a.descriptor.w);
}

// In the g-xTB lattice entries, cell1.w selects the finite, zero-image layout.
float3 lattice_displacement(Atom a, Atom b, int4 image)
{
    if (params.cell1.w != 0.0)
    {
        return d4_molecular_delta(a.position.xyz, a.adjoint.xyz, coordinate_tail(a),
                                  b.position.xyz, b.adjoint.xyz, coordinate_tail(b), asuint(params.cell2.w));
    }
    return a.position.xyz - b.position.xyz - shift(image);
}

// Scale both endpoint differences by the width's exponent before narrowing.
// This keeps a small but nonzero fraction normal even for very short widths.
float d4_scaled_float(D4Magnitude a, int scale)
{
    if (a.m.x == 0u) return 0.0;
    let significand = (a.m.x << 3u) | (a.m.y >> 29u);
    let tail = a.m.y & 0x1fffffffu;
    let up = tail > 0x10000000u || (tail == 0x10000000u && (significand & 1u) != 0u);
    return asfloat((uint(a.e - scale + 126) << 23u) + significand + uint(up));
}

// Restoring square root consumes one pair of bits per step. At the end,
// N = root^2 + remainder. Round up when remainder > root. A half tie would
// require a fractional remainder. Only smooth edges in the interval need it.
D4Magnitude d4_root53(D4Magnitude a)
{
    if (a.m.x == 0u) return a;
    let odd = uint(a.e & 1);
    var source = d4_left(a.m, 10u + odd);
    var root = uint2(0u);
    var remainder = uint2(0u);
    for (var bit = 0u; bit < 53u; bit++)
    {
        remainder = d4_left(remainder, 2u);
        remainder.y |= source.x >> 30u;
        source = d4_left(source, 2u);
        root = d4_left(root, 1u);
        var trial = d4_left(root, 1u);
        trial.y |= 1u;
        if (!d4_less_words(remainder, trial))
        {
            remainder = d4_minus(remainder, trial);
            root.y |= 1u;
        }
    }
    root = d4_plus(root, uint2(0u, uint(d4_less_words(root, remainder))));
    return D4Magnitude(root, (a.e - int(odd)) / 2);
}

struct EdgeCutoff
{
    bool outside;
    bool refined;
    float2 weights;
};

float2 d4_switch_polynomial(float x, float y, float width)
{
    let x2 = x * x;
    return float2(x2 * x * (10.0 + x * (-15.0 + 6.0 * x)), -30.0 * x2 * y * y / width);
}

EdgeCutoff edge_cutoff(float squared, Atom a, Atom b, Task t, bool molecular)
{
    let cutoff2 = t.p3.x * t.p3.x;
    if (!molecular) return EdgeCutoff(squared > cutoff2, false, float2(0.0));

    let full = EdgeCutoff(false, true, float2(1.0, 0.0));
    let excluded = EdgeCutoff(true, true, float2(0.0));
    let minimum = 2.220446049250313e-16;
    let near_minimum = d4_near_cutoff(squared, minimum);
    if (!near_minimum && squared < minimum) return excluded;

    // Pad both ends for the f32 edge, dot product, radius and width errors.
    // The entire switching interval can lose bits in cutoff - sqrt(squared).
    if (!near_minimum && !d4_near_cutoff(squared, cutoff2))
    {
        if (squared > cutoff2) return excluded;
        if (t.p2.y == 0.0) return full;
        let inner = t.p3.x - t.p2.y;
        if (squared < inner * inner - d4_cutoff_band(cutoff2))
            return full;
    }

    let radius = d4_words(float3(t.p2.zw, t.p3.y));
    let limit = d4_square53(radius);
    let norm = d4_norm53(a.position.xyz, a.adjoint.xyz, coordinate_tail(a),
                         b.position.xyz, b.adjoint.xyz, coordinate_tail(b));
    // Both molecular kernels accept a squared distance equal to 2^-52.
    let epsilon = D4Magnitude(uint2(0x00100000u, 0u), -52);
    if (d4_less(norm, epsilon) || d4_less(limit, norm)) return excluded;
    if (t.p2.y == 0.0) return full;

    let width = d4_unpack(t.p2.y, asuint(t.p3.w) & 0x1fffffffu);
    let onset = d4_combine(radius, width, true);
    // Pairs exclude squared equality first. ATM tests the rounded onset
    // before the outer endpoint, even when both round to the same radius.
    let pair = t.atoms.w == 2u;
    if (pair && !d4_less(norm, limit)) return excluded;
    if (pair && !d4_less(d4_square53(onset), norm)) return full;
    let distance = d4_root53(norm);
    if (!pair && !d4_less(onset, distance)) return full;
    if (!d4_less(distance, radius)) return excluded;

    // Keep both endpoint distances. Forming 1-x from rounded x would
    // discard the derivative close to the start of a narrow interval.
    let remaining = d4_combine(radius, distance, true);
    let scaled_width = d4_scaled_float(width, width.e);
    let x = d4_scaled_float(remaining, width.e) / scaled_width;
    let y = d4_scaled_float(d4_combine(width, remaining, true), width.e) / scaled_width;
    return EdgeCutoff(false, true, d4_switch_polynomial(x, y, d4_scaled_float(width, 0)));
}

float2 switch_value(float r, Task t, EdgeCutoff edge)
{
    if (edge.refined) return edge.weights;
    let width = t.p2.y;
    let cutoff = t.p3.x;
    if (r > cutoff) return float2(0.0);
    if (width == 0.0 || r <= cutoff - width) return float2(1.0, 0.0);
    let x = (cutoff - r) / width;
    return d4_switch_polynomial(x, 1.0 - x, width);
}

float2 screened_distance(float r, float rdamp, Task t, bool need_radial)
{
    let arg = -t.p1.x * (r - t.p1.y * rdamp);
    let screen = 0.5 * (1.0 + portable_erf(arg));
    let offset = t.p0.z * rdamp + t.p0.w;
    if (!need_radial) return float2(r + offset * screen, 0.0);
    let dr = -t.p1.x / 1.772453850905516 * exp(-arg * arg);
    return float2(r + offset * screen, 1.0 + offset * dr);
}

float2 pair_kernel(float r, float rdamp, Task t, EdgeCutoff edge, bool need_radial)
{
    var value = 0.0;
    var radial = 0.0;
    let rrij = rdamp * rdamp;
    if (t.p2.x == 1.0)
    {
        let d = screened_distance(r, rdamp, t, need_radial);
        if (d.x <= 0.0)
        {
            status[0].or (2u);
            return float2(0.0);
        }
        let inverse = 1.0 / d.x;
        let inverse2 = inverse * inverse;
        let inverse6 = inverse2 * inverse2 * inverse2;
        let inverse8 = inverse6 * inverse2;
        value = t.p0.x * inverse6 + t.p0.y * rrij * inverse8;
        if (need_radial)
            radial = d.y * inverse * (-6.0 * t.p0.x * inverse6 - 8.0 * t.p0.y * rrij * inverse8);
    }
    else
    {
        let r0 = t.p0.z * rdamp + t.p0.w;
        let r2 = r * r;
        let r02 = r0 * r0;
        let r6 = r2 * r2 * r2;
        let r06 = r02 * r02 * r02;
        let t6 = 1.0 / (r6 + r06);
        let t8 = 1.0 / (r6 * r2 + r06 * r02);
        value = t.p0.x * t6 + t.p0.y * rrij * t8;
        if (need_radial)
            radial = -6.0 * t.p0.x * r2 * r2 * r * t6 * t6 - 8.0 * t.p0.y * rrij * r6 * r * t8 * t8;
    }
    let sw = switch_value(r, t, edge);
    if (!need_radial) return float2(value * sw.x, 0.0);
    return float2(value * sw.x, radial * sw.x + value * sw.y);
}

float2 charge_factor(Atom a, bool live)
{
    let q = select(live, a.descriptor.y, 0.0);
    let p = a.coefficients;
    let arg = p.z * q + p.w;
    let th = tanh(arg);
    let e = exp(-2.0 * abs(arg));
    let derivative = 4.0 * p.y * p.z * e / ((1.0 + e) * (1.0 + e));
    return float2(p.x + p.y * th, derivative);
}

// Internal EEQ/D4 feature mode: O(N * M) retained per-atom weights.
// The immutable C6 reference matrix is aliased into binding 6 on molecules;
// the result exactly contracts the same reference weights as the dense kernel.
float4 compact_c6(uint i, uint j, bool live)
{
    let m = (params.counts.w >> 8u) & 255u;
    let base_i = i * (2u * m + 1u);
    let base_j = j * (2u * m + 1u);
    let ai = asuint(factors[base_i]);
    let aj = asuint(factors[base_j]);
    if (m == 0u || ai.y > m || aj.y > m || ai.w != aj.w || ai.z != aj.z)
    {
        status[0].or (1u);
        return float4(0.0);
    }
    let neutral = (params.counts.w & 4u) != 0u && !live;
    D4Sum4 sum = (D4Sum4)0;
    for (var r = 0u; r < ai.y; r += 1u)
    {
        let wi = factors[base_i + 1u + 2u * r];
        let ni = factors[base_i + 2u + 2u * r].x;
        let x = select(neutral, wi.w, wi.x);
        let dx = select(neutral, ni, wi.y);
        let dq = select(neutral, 0.0, wi.z);
        for (var t = 0u; t < aj.y; t += 1u)
        {
            let wj = factors[base_j + 1u + 2u * t];
            let nj = factors[base_j + 2u + 2u * t].x;
            let y = select(neutral, wj.w, wj.x);
            let dy = select(neutral, nj, wj.y);
            let offset = ai.z + (ai.x + r) * ai.w + aj.x + t;
            let index = offset / 4u;
            if (index >= periodic_length())
            {
                status[0].or (1u);
                return float4(0.0);
            }
            let reference_c6 = periodic[index][offset % 4u];
            sum = d4_accumulate4(sum, reference_c6 * float4(x * y, dx * y, x * dy, dq * y), 0u);
        }
    }
    return d4_round4(sum.hi + sum.lo, 0u);
}

float4 read_c6(uint i, uint j, bool live)
{
    if (params.counts.z == 3u)
    {
        return compact_c6(i, j, live);
    }
    let n = params.counts.y;
    if (params.counts.z != 0u)
    {
        let plane = select(live || params.counts.z == 2u, 0u, n * n);
        return factors[plane + i * n + j];
    }
    let f = factors[i * n + j];
    let ni = charge_factor(atoms[i], live);
    let nj = charge_factor(atoms[j], live);
    return float4(f.xyz * (ni.x * nj.x), f.x);
}

void store(uint index, Response v)
{
    if (!(finite4(v.gi) && finite4(v.gj) && finite4(v.gk) && finite4(v.sigma0) && finite4(v.sigma1) &&
          finite4(v.sigma2) && finite4(v.cn) && finite4(v.q)))
    {
        status[0].or (8u);
        return;
    }
    output[index] = v;
}

// Only the finite ATM traversal reads binding 7 for these three edges.
Response evaluate_task(Task t, uint arity, bool lattice,
                       EdgeCutoff cached_ij, EdgeCutoff cached_ik, EdgeCutoff cached_jk)
{
    Response result = (Response)0;
    let n = params.counts.y;
    let planes = select(params.counts.z == 1u, 2u, 1u);
    let compact = params.counts.z == 3u;
    let m = (params.counts.w >> 8u) & 255u;
    if (n == 0u || n > atoms_length() || (!compact && n > factors_length() / planes / n) ||
        (compact && (m == 0u || n > factors_length() / (2u * m + 1u))))
    {
        status[0].or (1u);
        return result;
    }
    if (t.atoms.w != arity || t.atoms.x >= n || t.atoms.y >= n || (arity == 3u && t.atoms.z >= n))
    {
        status[0].or (1u);
        return result;
    }
    if (!finite4(t.p0) || !finite4(t.p1) || !finite4(t.p2) || !finite4(t.p3) || !finite4(params.cell0) ||
        !finite4(params.cell1) || !finite4(params.cell2))
    {
        status[0].or (4u);
        return result;
    }
    if (t.p3.x <= 0.0 || t.p2.y < 0.0 || t.p2.y > t.p3.x || (t.p2.x != 0.0 && t.p2.x != 1.0) ||
        (params.counts.w & ~0xff0fu) != 0u || params.counts.z > 3u)
    {
        status[0].or (2u);
        return result;
    }
    for (var endpoint = 0u; endpoint < arity; endpoint += 1u)
    {
        let a = atoms[t.atoms[endpoint]];
        if (!finite4(a.position) || !finite4(a.descriptor) || !finite4(a.coefficients) ||
            a.descriptor.z <= 0.0)
        {
            status[0].or (4u);
            return result;
        }
    }
    let i = t.atoms.x;
    let j = t.atoms.y;
    let ai = atoms[i];
    let aj = atoms[j];
    let rij = lattice ? lattice_displacement(ai, aj, t.image_j)
                      : ai.position.xyz - aj.position.xyz - shift(t.image_j);
    let a = dot(rij, rij);
    if (!finite4(float4(rij, a)))
    {
        status[0].or (8u);
        return result;
    }
    let molecular = lattice && params.cell1.w != 0.0;
    var edge_ij = cached_ij;
    var kernel = float2(0.0);
    if (!molecular)
    {
        edge_ij = edge_cutoff(a, ai, aj, t, false);
    }
    else if (arity == 2u)
    {
        if (params.cell1.w != 2.0)
        {
            status[0].or (1u);
            return result;
        }
        if (i == j || a == 0.0) return result;
        // The matrix pass stores the value below the diagonal and dK/dr above it.
        let hi = max(i, j);
        let lo = min(i, j);
        kernel = float2(factors[hi * n + lo].w, factors[lo * n + hi].w);
        if (all(kernel == float2(0.0))) return result;
    }
    if ((!molecular && a < 2.220446049250313e-16) || edge_ij.outside)
    {
        return result;
    }
    let dij = sqrt(a);
    let cij = read_c6(i, j, arity == 2u);
    if (!finite4(cij) || cij.x < 0.0)
    {
        status[0].or (4u);
        return result;
    }
    if (arity == 2u)
    {
        if (!molecular)
        {
            let rdij = sqrt(3.0 * ai.descriptor.z * aj.descriptor.z);
            kernel = pair_kernel(dij, rdij, t, edge_ij, true);
        }
        let w = select(i == j && t.p3.z == 0.0, 0.5, 1.0);
        let g = -w * cij.x * kernel.y / dij * rij;
        if (i != j)
        {
            result.gi = float4(g, 0.0);
            result.gj = float4(-g, 0.0);
        }
        result.gi.w = -w * cij.x * kernel.x;
        result.sigma0 = float4(g.x * rij, 0.0);
        result.sigma1 = float4(g.y * rij, 0.0);
        result.sigma2 = float4(g.z * rij, 0.0);
        result.cn = float4(-w * kernel.x * cij.yz, 0.0, 0.0);
        if (params.counts.z != 0u)
        {
            result.q = float4(-w * kernel.x * float2(cij.w, read_c6(j, i, true).w), 0.0, 0.0);
        }
        else
        {
            let ni = charge_factor(ai, true);
            let nj = charge_factor(aj, true);
            result.q = float4(-w * kernel.x * cij.w * float2(ni.y * nj.x, ni.x * nj.y), 0.0, 0.0);
        }
        return result;
    }
    let k = t.atoms.z;
    let ak = atoms[k];
    let rik = lattice ? lattice_displacement(ai, ak, t.image_k)
                      : ai.position.xyz - ak.position.xyz - shift(t.image_k);
    // Two rounded edges from i can coincide even when j and k are distinct.
    let rjk = molecular ? lattice_displacement(aj, ak, int4(0)) : rik - rij;
    let b = dot(rik, rik);
    let c = dot(rjk, rjk);
    if (!finite4(float4(rik, b)) || !finite4(float4(rjk, c)))
    {
        status[0].or (8u);
        return result;
    }
    var edge_ik = cached_ik;
    var edge_jk = cached_jk;
    if (!molecular)
    {
        edge_ik = edge_cutoff(b, ai, ak, t, false);
        edge_jk = edge_cutoff(c, aj, ak, t, false);
    }
    if ((!molecular && (b < 2.220446049250313e-16 || c < 2.220446049250313e-16)) ||
        edge_ik.outside || edge_jk.outside)
    {
        return result;
    }
    let cik = read_c6(i, k, false);
    let cjk = read_c6(j, k, false);
    if (!finite4(cik) || !finite4(cjk) || cij.x < 0.0 || cik.x < 0.0 || cjk.x < 0.0)
    {
        status[0].or (4u);
        return result;
    }
    if (cij.x == 0.0 || cik.x == 0.0 || cjk.x == 0.0)
    {
        if (params.counts.z == 0u)
        {
            status[0].or (4u);
        }
        return result;
    }
    let distances = float3(dij, sqrt(b), sqrt(c));
    let rdij = sqrt(3.0 * ai.descriptor.z * aj.descriptor.z);
    let rdamps = float3(rdij, sqrt(3.0 * ai.descriptor.z * ak.descriptor.z),
                        sqrt(3.0 * aj.descriptor.z * ak.descriptor.z));
    let abc = a * b * c;
    let rprod = sqrt(abc);
    let inverse3 = 1.0 / (abc * rprod);
    let inverse5 = inverse3 / abc;
    let x = a + c - b;
    let y = a - c + b;
    let z = -a + c + b;
    let xyz = x * y * z;
    let angle = 0.375 * xyz * inverse5 + inverse3;
    let dproduct = float3(y * z + x * z - x * y, -y * z + x * z + x * y, y * z - x * z + x * y);
    let log_angle =
        0.75 * float3(a, b, c) * dproduct * inverse5 - float3(1.875 * xyz * inverse5 + 3.0 * inverse3);
    var damping = 0.0;
    var log_damping = float3(0.0);
    if (t.p2.x == 1.0)
    {
        var edges = float3(0.0);
        var derivatives = float3(0.0);
        for (var edge = 0u; edge < 3u; edge += 1u)
        {
            let d = screened_distance(distances[edge], rdamps[edge], t, true);
            if (d.x <= 0.0)
            {
                status[0].or (2u);
                return result;
            }
            let ratio = distances[edge] / d.x;
            edges[edge] = ratio * ratio * ratio;
            derivatives[edge] = 3.0 * (1.0 - distances[edge] * d.y / d.x);
        }
        damping = t.p1.z * edges.x * edges.y * edges.z;
        log_damping = damping * derivatives;
    }
    else
    {
        let shifted = t.p0.z * rdamps + float3(t.p0.w);
        let power = pow(shifted.x * shifted.y * shifted.z / rprod, t.p1.w / 3.0);
        let base = 1.0 / (1.0 + 6.0 * power);
        damping = t.p1.z * base;
        log_damping = float3(2.0 * t.p1.z * t.p1.w * power * base * base);
    }
    let sw0 = switch_value(distances.x, t, edge_ij);
    let sw1 = switch_value(distances.y, t, edge_ik);
    let sw2 = switch_value(distances.z, t, edge_jk);
    let sw = float3(sw0.x, sw1.x, sw2.x);
    let ds = float3(sw0.y, sw1.y, sw2.y);
    let product = sw.x * sw.y * sw.z;
    log_damping =
        log_damping * product + damping * distances * ds * float3(sw.y * sw.z, sw.x * sw.z, sw.x * sw.y);
    damping *= product;
    var weight = 1.0;
    if (t.p3.z == 0.0)
    {
        if (i == j && j == k)
        {
            weight = 1.0 / 6.0;
        }
        else if (i == j || i == k || j == k)
        {
            weight = 0.5;
        }
    }
    let c9 = sqrt(cij.x) * sqrt(cik.x) * sqrt(cjk.x);
    let energy = weight * c9 * angle * damping;
    let radial = c9 * (log_angle * damping + angle * log_damping) / float3(a, b, c);
    let gij = radial.x * rij;
    let gik = radial.y * rik;
    let gjk = radial.z * rjk;
    let cart_weight = select((params.counts.w & 1u) == 1u, 1.0, weight);
    result.gi = float4(cart_weight * (gij + gik), energy);
    result.gj = float4(cart_weight * (-gij + gjk), 0.0);
    result.gk = float4(cart_weight * (-gik - gjk), 0.0);
    result.sigma0 = float4(weight * (gij.x * rij + gik.x * rik + gjk.x * rjk), 0.0);
    result.sigma1 = float4(weight * (gij.y * rij + gik.y * rik + gjk.y * rjk), 0.0);
    result.sigma2 = float4(weight * (gij.z * rij + gik.z * rik + gjk.z * rjk), 0.0);
    result.cn = 0.5 * energy *
                float4(cij.y / cij.x + cik.y / cik.x, cij.z / cij.x + cjk.y / cjk.x,
                       cik.z / cik.x + cjk.z / cjk.x, 0.0);
    if (params.counts.z == 2u || (params.counts.z == 3u && (params.counts.w & 4u) == 0u))
    {
        result.q = 0.5 * energy *
                   float4(cij.w / cij.x + cik.w / cik.x, read_c6(j, i, true).w / cij.x + cjk.w / cjk.x,
                          read_c6(k, i, true).w / cik.x + read_c6(k, j, true).w / cjk.x, 0.0);
    }
    return result;
}

Response evaluate_task(Task t, uint arity, bool lattice)
{
    let unused = (EdgeCutoff)0;
    return evaluate_task(t, arity, lattice, unused, unused, unused);
}

void evaluate(uint index, uint arity)
{
    if (index >= params.counts.x)
    {
        return;
    }
    if (index >= output_length() || index >= tasks_length())
    {
        status[0].or (1u);
        return;
    }
    store(index, evaluate_task(tasks[index], arity, false));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_d4_pair_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 2u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_d4_atm_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    evaluate(gid.x + gid.y * grid.x * 64u, 3u);
}

// Molecular execution owns one atom per workgroup; no O(N^3) task/response storage.
// Recompute a triple at its three endpoints, retaining only the owned derivative.
// Pair energy/virial use half weight and ATM uses one-third weight. Charge/CN
// adjoints and the owned gradient retain full weight. No floating-point atomics.
// Only the owned atom's gradient, energy split, CN/q adjoints and virial
// participate in this reduction. Other endpoint lanes are identically zero.
struct Owned
{
    float4 gi;
    float4 extra;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
};

struct Expansion
{
    Owned hi;
    Owned lo;
};

Owned response_add(Owned a, Owned b)
{
    return Owned(a.gi + b.gi, a.extra + b.extra, a.sigma0 + b.sigma0, a.sigma1 + b.sigma1,
                 a.sigma2 + b.sigma2);
}

Expansion accumulate(Expansion a, Owned b)
{
    Owned zero = (Owned)0;
    if (params.cell0.w == 0.0)
    {
        return Expansion(response_add(a.hi, b), zero);
    }
    let mask = asuint(params.cell2.w);
    let p0 = d4_accumulate4(D4Sum4(a.hi.gi, a.lo.gi), b.gi, mask);
    let p1 = d4_accumulate4(D4Sum4(a.hi.extra, a.lo.extra), b.extra, mask);
    let p2 = d4_accumulate4(D4Sum4(a.hi.sigma0, a.lo.sigma0), b.sigma0, mask);
    let p3 = d4_accumulate4(D4Sum4(a.hi.sigma1, a.lo.sigma1), b.sigma1, mask);
    let p4 = d4_accumulate4(D4Sum4(a.hi.sigma2, a.lo.sigma2), b.sigma2, mask);
    return Expansion(Owned(p0.hi, p1.hi, p2.hi, p3.hi, p4.hi), Owned(p0.lo, p1.lo, p2.lo, p3.lo, p4.lo));
}

Owned owned_response(Response r, uint arity)
{
    let f = select(arity == 3u, 1.0 / 3.0, 0.5);
    Owned result_value = (Owned)0;
    result_value.gi = float4(r.gi.xyz, f * r.gi.w);
    result_value.extra =
        float4(select(arity == 3u, 0.0, f * r.gi.w), select(arity == 3u, f * r.gi.w, 0.0), r.cn.x, r.q.x);
    result_value.sigma0 = f * r.sigma0;
    result_value.sigma1 = f * r.sigma1;
    result_value.sigma2 = f * r.sigma2;
    return result_value;
}

Response expand_owned(Owned v)
{
    Response result = (Response)0;
    result.gi = v.gi;
    result.gj.w = v.extra.x;
    result.gk.w = v.extra.y;
    result.cn.x = v.extra.z;
    result.q.x = v.extra.w;
    result.sigma0 = v.sigma0;
    result.sigma1 = v.sigma1;
    result.sigma2 = v.sigma2;
    return result;
}

// Ordered physical neighbors (atom,lattice image). The central endpoint owns
// its derivative; 1/2 pair and 1/3 unordered-neighbor ATM weights count each
// interaction once per cell. Repeated base indices are distinct physical sites.
Expansion periodic_sum(uint i, uint lane, uint n)
{
    Expansion sum = (Expansion)0;
    let images = uint(params.cell1.w);
    let all_images = uint(tasks[0].p3.w);
    if (images == 0u || images > all_images || all_images > (periodic_length() - n) / 2u)
    {
        status[0].or (1u);
        return sum;
    }
    let sites = n * images;
    let pi = atoms[i].position.xyz;
    let pair_template = tasks[0];
    let atm_template = tasks[1];
    let pair2 = pair_template.p3.x * pair_template.p3.x;
    let atm2 = atm_template.p3.x * atm_template.p3.x;
    for (var b = lane; b < sites; b += 64u)
    {
        let j = b % n;
        let tj = b / n;
        let ij = asint(periodic[n + all_images + tj]);
        if (j == i && all(ij.xyz == int3(0)))
        {
            continue;
        }
        let rij = pi - atoms[j].position.xyz - shift(ij);
        let a = dot(rij, rij);
        if (a <= pair2 && a >= 1.0e-4)
        {
            var pair = pair_template;
            pair.atoms = uint4(i, j, 0u, 2u);
            pair.image_j = ij;
            sum = accumulate(sum, owned_response(evaluate_task(pair, 2u, false), 2u));
        }
        if (atm_template.p1.z == 0.0 || a > atm2 || a < 1.0e-4)
        {
            continue;
        }
        for (var c = 0u; c < b; c += 1u)
        {
            let k = c % n;
            let tk = c / n;
            let ik = asint(periodic[n + all_images + tk]);
            if (k == i && all(ik.xyz == int3(0)))
            {
                continue;
            }
            let rik = pi - atoms[k].position.xyz - shift(ik);
            let b2 = dot(rik, rik);
            if (b2 > atm2 || b2 < 1.0e-4)
            {
                continue;
            }
            let rjk = rik - rij;
            let c2 = dot(rjk, rjk);
            if (c2 > atm2 || c2 < 1.0e-4)
            {
                continue;
            }
            var triple = atm_template;
            triple.atoms = uint4(i, j, k, 3u);
            triple.image_j = ij;
            triple.image_k = ik;
            sum = accumulate(sum, owned_response(evaluate_task(triple, 3u, false), 3u));
        }
    }
    return sum;
}

float2 switch_value_p(float r, float cutoff, float width)
{
    if (r > cutoff)
    {
        return float2(0.0);
    }
    if (width == 0.0 || r <= cutoff - width)
    {
        return float2(1.0, 0.0);
    }
    let x = (cutoff - r) / width;
    let x2 = x * x;
    return float2(x2 * x * (10.0 + x * (-15.0 + 6.0 * x)), -30.0 * x2 * (1.0 - x) * (1.0 - x) / width);
}

float2 screened_distance_p(float r, float rdamp, float a1, float a2, float beta, float alpha)
{
    let arg = -beta * (r - alpha * rdamp);
    let screen = 0.5 * (1.0 + portable_erf(arg));
    let dr = -beta * 0.5641895835477563 * exp(-arg * arg);
    let offset = a1 * rdamp + a2;
    return float2(r + offset * screen, 1.0 + offset * dr);
}

// Build local ATM neighbor masks and tight [min_word, max_word_plus_1] row bounds
// after the D4 CN stage has populated atoms. One 64-lane workgroup owns one atom i
// and reduces bounds in shared memory with zero global atomics.
groupshared uint nb_min[64];
groupshared uint nb_max[64];
[shader("compute")]
[numthreads(64, 1, 1)]
void d4_molecular_neighbors_main(
    uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID,
    uint3 grid : NUM_WORKGROUPS)
{
    let n = params.counts.y;
    let i = group.x + group.y * grid.x;
    let lane = local.x;
    if (i >= n || params.cell1.w != 0.0 || tasks_length() < 2u || n > atoms_length())
    {
        return;
    }
    let words = (n + 31u) / 32u;
    if (neighbor_bits_length() < 2u * n + n * words)
    {
        return;
    }
    let pos_i = atoms[i].position.xyz;
    let cutoff2 = tasks[1].p3.x * tasks[1].p3.x;
    let row_base = 2u * n + i * words;
    var local_min = words;
    var local_max = 0u;
    for (var word = lane; word < words; word += 64u)
    {
        var bits = 0u;
        let base_j = 32u * word;
        let limit_b = min(32u, n - base_j);
        for (var b = 0u; b < limit_b; b += 1u)
        {
            let j = base_j + b;
            if (i == j)
            {
                continue;
            }
            let d = pos_i - atoms[j].position.xyz;
            let r2 = dot(d, d);
            if (r2 <= cutoff2 && r2 >= 1.0e-4)
            {
                bits |= 1u << b;
            }
        }
        neighbor_bits[row_base + word] = bits;
        if (bits != 0u)
        {
            local_min = min(local_min, word);
            local_max = max(local_max, word + 1u);
        }
    }
    nb_min[lane] = local_min;
    nb_max[lane] = local_max;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            nb_min[lane] = min(nb_min[lane], nb_min[lane + stride]);
            nb_max[lane] = max(nb_max[lane], nb_max[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        neighbor_bits[2u * i] = nb_min[0];
        neighbor_bits[2u * i + 1u] = nb_max[0];
    }
}

groupshared Owned partial_hi[64];
groupshared Owned partial_lo[64];

// The buffer layout is fixed for the entire pass. Keep the reference contraction
// out of the dense kernel and reuse the same pair and triangle equations.
float4 molecular_c6<let compact : bool>(uint i, uint j, bool live)
{
    if (compact)
    {
        return compact_c6(i, j, live);
    }
    let n = params.counts.y;
    let plane = select(live || params.counts.z == 2u, 0u, n * n);
    return factors[plane + i * n + j];
}

void molecular_sum<let compact : bool>(uint i, uint lane)
{
    let n = params.counts.y;
    // Uniform guards precede the first barrier.
    if (i >= n)
    {
        return;
    }
    let c6_mode = params.counts.z;
    let flags = params.counts.w;
    let planes = select(c6_mode == 1u, 2u, 1u);
    let m = (flags >> 8u) & 255u;
    if (compact != (c6_mode == 3u) || c6_mode == 0u || tasks_length() < 2u ||
        n > atoms_length() || n > output_length() / 2u ||
        (!compact && n > factors_length() / planes / n) ||
        (compact && (m == 0u || n > factors_length() / (2u * m + 1u))))
    {
        if (lane == 0u)
        {
            status[0].or (1u);
        }
        return;
    }
    if (c6_mode > 3u || (flags & ~0xff0fu) != 0u)
    {
        if (lane == 0u)
        {
            status[0].or (2u);
        }
        return;
    }
    if (!finite4(params.cell0) || !finite4(params.cell1) || !finite4(params.cell2))
    {
        if (lane == 0u)
        {
            status[0].or (4u);
        }
        return;
    }
    let comp = params.cell0.w != 0.0;
    let mask = asuint(params.cell2.w);
    let skip_sigma = (flags & 8u) != 0u;
    let atm_live = (c6_mode == 2u) || (compact && (flags & 4u) == 0u);
    var gi_hi = float4(0.0);
    var ex_hi = float4(0.0);
    var s0_hi = float4(0.0);
    var s1_hi = float4(0.0);
    var s2_hi = float4(0.0);
    var gi_lo = float4(0.0);
    var ex_lo = float4(0.0);
    var s0_lo = float4(0.0);
    var s1_lo = float4(0.0);
    var s2_lo = float4(0.0);
    if (params.cell1.w != 0.0)
    {
        let sum = periodic_sum(i, lane, n);
        gi_hi = sum.hi.gi;
        ex_hi = sum.hi.extra;
        s0_hi = sum.hi.sigma0;
        s1_hi = sum.hi.sigma1;
        s2_hi = sum.hi.sigma2;
        if (comp)
        {
            gi_lo = sum.lo.gi;
            ex_lo = sum.lo.extra;
            s0_lo = sum.lo.sigma0;
            s1_lo = sum.lo.sigma1;
            s2_lo = sum.lo.sigma2;
        }
    }
    else
    {
        let pair_t = tasks[0];
        let atm_t = tasks[1];
        let ai = atoms[i];
        var valid = true;
        if (!finite4(pair_t.p0) || !finite4(pair_t.p1) || !finite4(pair_t.p2) || !finite4(pair_t.p3) ||
            !finite4(atm_t.p1))
        {
            if (lane == 0u)
            {
                status[0].or (4u);
            }
            valid = false;
        }
        else if (pair_t.p3.x <= 0.0 || pair_t.p2.y < 0.0 || pair_t.p2.y > pair_t.p3.x ||
                 (pair_t.p2.x != 0.0 && pair_t.p2.x != 1.0))
        {
            if (lane == 0u)
            {
                status[0].or (2u);
            }
            valid = false;
        }
        let atm_s9 = atm_t.p1.z;
        let atm_active = atm_s9 != 0.0;
        if (valid && atm_active)
        {
            if (!finite4(atm_t.p0) || !finite4(atm_t.p2) || !finite4(atm_t.p3))
            {
                if (lane == 0u)
                {
                    status[0].or (4u);
                }
                valid = false;
            }
            else if (atm_t.p3.x <= 0.0 || atm_t.p2.y < 0.0 || atm_t.p2.y > atm_t.p3.x ||
                     (atm_t.p2.x != 0.0 && atm_t.p2.x != 1.0))
            {
                if (lane == 0u)
                {
                    status[0].or (2u);
                }
                valid = false;
            }
        }
        // Every atom owns a workgroup. Validate its record here once for all
        // pairs and triangles. Any error invalidates the entire dispatch.
        if (valid && (!finite4(ai.position) || !finite4(ai.descriptor) || !finite4(ai.coefficients) ||
                      ai.descriptor.z <= 0.0))
        {
            if (lane == 0u)
            {
                status[0].or (4u);
            }
            valid = false;
        }
        if (valid)
        {
            let pi = ai.position.xyz;
            let zi = ai.descriptor.z;
            let s3_zi = sqrt(3.0 * zi);
            // Hoisted 2-body pair parameters
            let pair_s6 = pair_t.p0.x;
            let pair_s8 = pair_t.p0.y;
            let pair_a1 = pair_t.p0.z;
            let pair_a2 = pair_t.p0.w;
            let pair_beta = pair_t.p1.x;
            let pair_alpha = pair_t.p1.y;
            let pair_screened = pair_t.p2.x == 1.0;
            let pair_w = pair_t.p2.y;
            let pair_cut = pair_t.p3.x;
            let pair_radius2 = pair_cut * pair_cut;
            let pair_inner = pair_cut - pair_w;
            let pair_inner2 = pair_inner * pair_inner;
            // Hoisted 3-body ATM parameters
            let atm_a1 = atm_t.p0.z;
            let atm_a2 = atm_t.p0.w;
            let atm_beta = atm_t.p1.x;
            let atm_alpha = atm_t.p1.y;
            let atm_alp = atm_t.p1.w;
            let atm_alp3 = atm_alp / 3.0;
            let atm_two_alp = 2.0 * atm_alp;
            let atm_screened = atm_t.p2.x == 1.0;
            let atm_w = atm_t.p2.y;
            let atm_cut = atm_t.p3.x;
            let atm_radius2 = atm_cut * atm_cut;
            let atm_inner = atm_cut - atm_w;
            let atm_inner2 = atm_inner * atm_inner;
            let a1_s3_zi = atm_a1 * s3_zi;

            let words = (n + 31u) / 32u;
            let has_neighbors =
                (flags & 2u) != 0u && atm_active && neighbor_bits_length() >= 2u * n + n * words;
            let row_i = 2u * n + i * words;
            var min_i = 0u;
            var max_i = 0u;
            if (has_neighbors)
            {
                min_i = neighbor_bits[2u * i];
                max_i = neighbor_bits[2u * i + 1u];
            }

            for (var j = lane; j < n; j += 64u)
            {
                if (i == j)
                {
                    continue;
                }
                let aj = atoms[j];
                let rij = pi - aj.position.xyz;
                let a = dot(rij, rij);
                if (!finite4(float4(rij, a)))
                {
                    status[0].or (8u);
                    continue;
                }
                let in_pair = a <= pair_radius2 && a >= 2.220446049250313e-16;
                let in_atm = atm_active && a <= atm_radius2 && a >= 2.220446049250313e-16;
                if (!in_pair && !in_atm)
                {
                    continue;
                }
                let zj = aj.descriptor.z;
                let s_zj = sqrt(zj);
                let rdij = s3_zi * s_zj;
                var cij_pair = float4(0.0);
                var has_cij_pair = false;

                // Inlined molecular 2-body pair kernel (owned endpoint i only).
                if (in_pair)
                {
                    cij_pair = molecular_c6<compact>(i, j, true);
                    has_cij_pair = true;
                    if (!finite4(cij_pair) || cij_pair.x < 0.0)
                    {
                        status[0].or (4u);
                        continue;
                    }
                    let rrij = 3.0 * zi * zj;
                    var kx = 0.0;
                    var ky_over_r = 0.0;
                    var pair_ok = true;
                    if (pair_screened)
                    {
                        let ir_ij = inverse_sqrt(a);
                        let dij = a * ir_ij;
                        let d = screened_distance_p(dij, rdij, pair_a1, pair_a2, pair_beta, pair_alpha);
                        if (d.x <= 0.0)
                        {
                            status[0].or (2u);
                            pair_ok = false;
                        }
                        else
                        {
                            let inv = 1.0 / d.x;
                            let inv2 = inv * inv;
                            let inv6 = inv2 * inv2 * inv2;
                            let inv8 = inv6 * inv2;
                            let e6 = pair_s6 * inv6;
                            let e8 = pair_s8 * rrij * inv8;
                            let val = e6 + e8;
                            let rad = d.y * inv * (-6.0 * e6 - 8.0 * e8);
                            if (pair_w > 0.0 && a > pair_inner2)
                            {
                                let sw = switch_value_p(dij, pair_cut, pair_w);
                                kx = val * sw.x;
                                ky_over_r = (rad * sw.x + val * sw.y) * ir_ij;
                            }
                            else
                            {
                                kx = val;
                                ky_over_r = rad * ir_ij;
                            }
                        }
                    }
                    else
                    {
                        let r0 = pair_a1 * rdij + pair_a2;
                        let r4 = a * a;
                        let r6 = r4 * a;
                        let r02 = r0 * r0;
                        let r06 = r02 * r02 * r02;
                        let t6 = 1.0 / (r6 + r06);
                        let t8 = 1.0 / (r6 * a + r06 * r02);
                        let e6 = pair_s6 * t6;
                        let e8 = pair_s8 * rrij * t8;
                        let val = e6 + e8;
                        let g0 = -6.0 * (e6 * t6) * r4 - 8.0 * (e8 * t8) * r6;
                        if (pair_w > 0.0 && a > pair_inner2)
                        {
                            let ir_ij = inverse_sqrt(a);
                            let dij = a * ir_ij;
                            let sw = switch_value_p(dij, pair_cut, pair_w);
                            kx = val * sw.x;
                            ky_over_r = g0 * sw.x + val * sw.y * ir_ij;
                        }
                        else
                        {
                            kx = val;
                            ky_over_r = g0;
                        }
                    }
                    if (pair_ok)
                    {
                        let g = (-cij_pair.x * ky_over_r) * rij;
                        let e_half = -0.5 * cij_pair.x * kx;
                        let d_gi = float4(g, e_half);
                        let d_ex = float4(e_half, 0.0, -kx * cij_pair.y, -kx * cij_pair.w);
                        if (comp)
                        {
                            let p0 = d4_accumulate4(D4Sum4(gi_hi, gi_lo), d_gi, mask);
                            gi_hi = p0.hi;
                            gi_lo = p0.lo;
                            let p1 = d4_accumulate4(D4Sum4(ex_hi, ex_lo), d_ex, mask);
                            ex_hi = p1.hi;
                            ex_lo = p1.lo;
                        }
                        else
                        {
                            gi_hi += d_gi;
                            ex_hi += d_ex;
                        }
                        if (!skip_sigma)
                        {
                            let hg = 0.5 * g;
                            let d_s0 = float4(hg.x * rij, 0.0);
                            let d_s1 = float4(hg.y * rij, 0.0);
                            let d_s2 = float4(hg.z * rij, 0.0);
                            if (comp)
                            {
                                let p2 = d4_accumulate4(D4Sum4(s0_hi, s0_lo), d_s0, mask);
                                s0_hi = p2.hi;
                                s0_lo = p2.lo;
                                let p3 = d4_accumulate4(D4Sum4(s1_hi, s1_lo), d_s1, mask);
                                s1_hi = p3.hi;
                                s1_lo = p3.lo;
                                let p4 = d4_accumulate4(D4Sum4(s2_hi, s2_lo), d_s2, mask);
                                s2_hi = p4.hi;
                                s2_lo = p4.lo;
                            }
                            else
                            {
                                s0_hi += d_s0;
                                s1_hi += d_s1;
                                s2_hi += d_s2;
                            }
                        }
                    }
                }

                // Inlined molecular 3-body ATM kernel (hoisted (i,j) edge invariants).
                if (!in_atm || j == 0u)
                {
                    continue;
                }
                var w_start = 0u;
                var w_end = 0u;
                var row_j = 0u;
                let j_word = j >> 5u;
                let j_mask = (1u << (j & 31u)) - 1u;
                if (has_neighbors)
                {
                    row_j = 2u * n + j * words;
                    w_start = max(min_i, neighbor_bits[2u * j]);
                    w_end = min(min(max_i, neighbor_bits[2u * j + 1u]), (j + 31u) >> 5u);
                    if (w_start >= w_end)
                    {
                        continue;
                    }
                }
                float4 cij = (float4)0;
                if (atm_live && has_cij_pair)
                {
                    cij = cij_pair;
                }
                else
                {
                    cij = molecular_c6<compact>(i, j, false);
                    if (!finite4(cij) || cij.x < 0.0)
                    {
                        status[0].or (4u);
                        continue;
                    }
                }
                if (cij.x == 0.0)
                {
                    continue;
                }

                let ir_ij = inverse_sqrt(a);
                let dij = a * ir_ij;
                let ir2_ij = ir_ij * ir_ij;
                let s3_zj = 1.7320508075688772 * s_zj;
                let a1_s3_zj = atm_a1 * s3_zj;
                let sc6_ij = sqrt(cij.x);
                let inv_cij = 1.0 / cij.x;
                let dcn_ij = cij.y * inv_cij;
                let dq_ij = select(atm_live, cij.w * inv_cij, 0.0);
                var t_ij = 0.0;
                var edge_ij = 0.0;
                var deriv_ij = 0.0;
                if (atm_screened)
                {
                    let d_ij = screened_distance_p(dij, rdij, atm_a1, atm_a2, atm_beta, atm_alpha);
                    if (d_ij.x <= 0.0)
                    {
                        status[0].or (2u);
                        continue;
                    }
                    let ratio_ij = dij / d_ij.x;
                    edge_ij = ratio_ij * ratio_ij * ratio_ij;
                    deriv_ij = 3.0 * (1.0 - ratio_ij * d_ij.y);
                }
                else
                {
                    let r0_ij = atm_a1 * rdij + atm_a2;
                    t_ij = pow(r0_ij * ir_ij, atm_alp3);
                }
                var sw0 = float2(1.0, 0.0);
                var r_dsw0 = 0.0;
                if (atm_w > 0.0 && a > atm_inner2)
                {
                    sw0 = switch_value_p(dij, atm_cut, atm_w);
                    r_dsw0 = dij * sw0.y;
                }

                // Unified k-loop: tight [w_start, w_end) bitset scan or dense fallback.
                // Increasing k order preserves the original reduction order.
                var word = w_start;
                var bits = 0u;
                var dense_k = 0u;
                while (true)
                {
                    var k = 0u;
                    if (has_neighbors)
                    {
                        while (bits == 0u)
                        {
                            if (word >= w_end)
                            {
                                break;
                            }
                            bits = neighbor_bits[row_i + word] & neighbor_bits[row_j + word];
                            if (word == j_word)
                            {
                                bits &= j_mask;
                            }
                            word += 1u;
                        }
                        if (bits == 0u)
                        {
                            break;
                        }
                        let bit = uint(firstbitlow(bits));
                        bits &= bits - 1u;
                        k = 32u * (word - 1u) + bit;
                    }
                    else
                    {
                        if (dense_k >= j)
                        {
                            break;
                        }
                        k = dense_k;
                        dense_k += 1u;
                        if (k == i)
                        {
                            continue;
                        }
                    }
                    let ak_pos = atoms[k].position;
                    let rik = pi - ak_pos.xyz;
                    let b = dot(rik, rik);
                    if (!has_neighbors && b > atm_radius2)
                    {
                        continue;
                    }
                    let rjk = rik - rij;
                    let c = dot(rjk, rjk);
                    if (!finite4(float4(rik, b)) || !finite4(float4(rjk, c)))
                    {
                        status[0].or (8u);
                        continue;
                    }
                    if (b < 2.220446049250313e-16 || c < 2.220446049250313e-16 || b > atm_radius2 ||
                        c > atm_radius2)
                    {
                        continue;
                    }
                    let ak_desc = atoms[k].descriptor;
                    let cik = molecular_c6<compact>(i, k, false);
                    let cjk = molecular_c6<compact>(j, k, false);
                    if (!finite4(cik) || !finite4(cjk) || cik.x < 0.0 || cjk.x < 0.0)
                    {
                        status[0].or (4u);
                        continue;
                    }
                    if (cik.x == 0.0 || cjk.x == 0.0)
                    {
                        continue;
                    }

                    let ir_ik = inverse_sqrt(b);
                    let ir_jk = inverse_sqrt(c);
                    let ir2_ik = ir_ik * ir_ik;
                    let ir2_jk = ir_jk * ir_jk;
                    let ir1 = ir_ij * ir_ik * ir_jk;
                    let ir2 = ir1 * ir1;
                    let ir3 = ir2 * ir1;
                    let angf = 0.375 * ir2 * ir3;

                    let x = a + c - b;
                    let y = a - c + b;
                    let z = -a + c + b;
                    let yz = y * z;
                    let xz = x * z;
                    let xy = x * y;
                    let xyz = x * yz;
                    let t5 = angf * xyz;
                    let ang = t5 + ir3;
                    let base_la = 3.0 * ang + 2.0 * t5;
                    let sum_p = yz + xz + xy;
                    let two_angf = 2.0 * angf;
                    let la_x = two_angf * a * (sum_p - 2.0 * xy) - base_la;
                    let la_y = two_angf * b * (sum_p - 2.0 * yz) - base_la;

                    let s_zk = sqrt(ak_desc.z);
                    let c9 = sc6_ij * sqrt(cik.x * cjk.x);
                    var c9_f0 = 0.0;
                    var d_la_x = 0.0;
                    var d_la_y = 0.0;
                    var d_la_z = 0.0;
                    if (atm_screened)
                    {
                        let dik = b * ir_ik;
                        let djk = c * ir_jk;
                        let d_ik =
                            screened_distance_p(dik, s3_zi * s_zk, atm_a1, atm_a2, atm_beta, atm_alpha);
                        let d_jk =
                            screened_distance_p(djk, s3_zj * s_zk, atm_a1, atm_a2, atm_beta, atm_alpha);
                        if (d_ik.x <= 0.0 || d_jk.x <= 0.0)
                        {
                            status[0].or (2u);
                            continue;
                        }
                        let ratio_ik = dik / d_ik.x;
                        let ratio_jk = djk / d_jk.x;
                        let edge_ik = ratio_ik * ratio_ik * ratio_ik;
                        let edge_jk = ratio_jk * ratio_jk * ratio_jk;
                        let deriv_ik = 3.0 * (1.0 - ratio_ik * d_ik.y);
                        let deriv_jk = 3.0 * (1.0 - ratio_jk * d_jk.y);
                        c9_f0 = (c9 * atm_s9) * (edge_ij * edge_ik * edge_jk);
                        d_la_x = la_x + ang * deriv_ij;
                        d_la_y = la_y + ang * deriv_ik;
                        if (!skip_sigma)
                        {
                            let la_z = two_angf * c * (sum_p - 2.0 * xz) - base_la;
                            d_la_z = la_z + ang * deriv_jk;
                        }
                    }
                    else
                    {
                        let r0_ik = a1_s3_zi * s_zk + atm_a2;
                        let r0_jk = a1_s3_zj * s_zk + atm_a2;
                        let power = t_ij * pow((r0_ik * ir_ik) * (r0_jk * ir_jk), atm_alp3);
                        let base = 1.0 / (1.0 + 6.0 * power);
                        c9_f0 = (c9 * atm_s9) * base;
                        let ang_sc = ang * (atm_two_alp * power * base);
                        d_la_x = la_x + ang_sc;
                        d_la_y = la_y + ang_sc;
                        if (!skip_sigma)
                        {
                            let la_z = two_angf * c * (sum_p - 2.0 * xz) - base_la;
                            d_la_z = la_z + ang_sc;
                        }
                    }

                    var energy = 0.0;
                    var rad_x = 0.0;
                    var rad_y = 0.0;
                    var rad_z = 0.0;
                    if (atm_w > 0.0)
                    {
                        var sw1 = float2(1.0, 0.0);
                        var r_dsw1 = 0.0;
                        if (b > atm_inner2)
                        {
                            let dik = b * ir_ik;
                            sw1 = switch_value_p(dik, atm_cut, atm_w);
                            r_dsw1 = dik * sw1.y;
                        }
                        var sw2 = float2(1.0, 0.0);
                        var r_dsw2 = 0.0;
                        if (c > atm_inner2)
                        {
                            let djk = c * ir_jk;
                            sw2 = switch_value_p(djk, atm_cut, atm_w);
                            r_dsw2 = djk * sw2.y;
                        }
                        let prod = sw0.x * sw1.x * sw2.x;
                        let c9_f0_sw = c9_f0 * prod;
                        let c9_f0_ang = c9_f0 * ang;
                        energy = c9_f0_sw * ang;
                        rad_x = (c9_f0_sw * d_la_x + c9_f0_ang * (r_dsw0 * sw1.x * sw2.x)) * ir2_ij;
                        rad_y = (c9_f0_sw * d_la_y + c9_f0_ang * (r_dsw1 * sw0.x * sw2.x)) * ir2_ik;
                        if (!skip_sigma)
                        {
                            rad_z = (c9_f0_sw * d_la_z + c9_f0_ang * (r_dsw2 * sw0.x * sw1.x)) * ir2_jk;
                        }
                    }
                    else
                    {
                        energy = c9_f0 * ang;
                        rad_x = c9_f0 * d_la_x * ir2_ij;
                        rad_y = c9_f0 * d_la_y * ir2_ik;
                        if (!skip_sigma)
                        {
                            rad_z = c9_f0 * d_la_z * ir2_jk;
                        }
                    }

                    let gij = rad_x * rij;
                    let gik = rad_y * rik;
                    let e_third = (1.0 / 3.0) * energy;
                    let half_e = 0.5 * energy;
                    let inv_cik = 1.0 / cik.x;
                    let cn_i = half_e * (dcn_ij + cik.y * inv_cik);
                    let q_i = select(atm_live, half_e * (dq_ij + cik.w * inv_cik), 0.0);
                    let d_gi = float4(gij + gik, e_third);
                    let d_ex = float4(0.0, e_third, cn_i, q_i);
                    if (comp)
                    {
                        let p0 = d4_accumulate4(D4Sum4(gi_hi, gi_lo), d_gi, mask);
                        gi_hi = p0.hi;
                        gi_lo = p0.lo;
                        let p1 = d4_accumulate4(D4Sum4(ex_hi, ex_lo), d_ex, mask);
                        ex_hi = p1.hi;
                        ex_lo = p1.lo;
                    }
                    else
                    {
                        gi_hi += d_gi;
                        ex_hi += d_ex;
                    }
                    if (!skip_sigma)
                    {
                        let gjk = rad_z * rjk;
                        let third = 1.0 / 3.0;
                        let d_s0 = float4(third * (gij.x * rij + gik.x * rik + gjk.x * rjk), 0.0);
                        let d_s1 = float4(third * (gij.y * rij + gik.y * rik + gjk.y * rjk), 0.0);
                        let d_s2 = float4(third * (gij.z * rij + gik.z * rik + gjk.z * rjk), 0.0);
                        if (comp)
                        {
                            let p2 = d4_accumulate4(D4Sum4(s0_hi, s0_lo), d_s0, mask);
                            s0_hi = p2.hi;
                            s0_lo = p2.lo;
                            let p3 = d4_accumulate4(D4Sum4(s1_hi, s1_lo), d_s1, mask);
                            s1_hi = p3.hi;
                            s1_lo = p3.lo;
                            let p4 = d4_accumulate4(D4Sum4(s2_hi, s2_lo), d_s2, mask);
                            s2_hi = p4.hi;
                            s2_lo = p4.lo;
                        }
                        else
                        {
                            s0_hi += d_s0;
                            s1_hi += d_s1;
                            s2_hi += d_s2;
                        }
                    }
                }
            }
        }
    }
    if (comp)
    {
        partial_hi[lane].gi = gi_hi;
        partial_hi[lane].extra = ex_hi;
        partial_lo[lane].gi = gi_lo;
        partial_lo[lane].extra = ex_lo;
        if (!skip_sigma)
        {
            partial_hi[lane].sigma0 = s0_hi;
            partial_hi[lane].sigma1 = s1_hi;
            partial_hi[lane].sigma2 = s2_hi;
            partial_lo[lane].sigma0 = s0_lo;
            partial_lo[lane].sigma1 = s1_lo;
            partial_lo[lane].sigma2 = s2_lo;
        }
        GroupMemoryBarrierWithGroupSync();
        for (var stride = 32u; stride > 0u; stride /= 2u)
        {
            if (lane < stride)
            {
                let o = lane + stride;
                var g = d4_accumulate4(D4Sum4(partial_hi[lane].gi, partial_lo[lane].gi), partial_hi[o].gi,
                                       mask);
                g = d4_accumulate4(g, partial_lo[o].gi, mask);
                partial_hi[lane].gi = g.hi;
                partial_lo[lane].gi = g.lo;
                var e = d4_accumulate4(D4Sum4(partial_hi[lane].extra, partial_lo[lane].extra),
                                       partial_hi[o].extra, mask);
                e = d4_accumulate4(e, partial_lo[o].extra, mask);
                partial_hi[lane].extra = e.hi;
                partial_lo[lane].extra = e.lo;
                if (!skip_sigma)
                {
                    var s0 = d4_accumulate4(D4Sum4(partial_hi[lane].sigma0, partial_lo[lane].sigma0),
                                            partial_hi[o].sigma0, mask);
                    s0 = d4_accumulate4(s0, partial_lo[o].sigma0, mask);
                    partial_hi[lane].sigma0 = s0.hi;
                    partial_lo[lane].sigma0 = s0.lo;
                    var s1 = d4_accumulate4(D4Sum4(partial_hi[lane].sigma1, partial_lo[lane].sigma1),
                                            partial_hi[o].sigma1, mask);
                    s1 = d4_accumulate4(s1, partial_lo[o].sigma1, mask);
                    partial_hi[lane].sigma1 = s1.hi;
                    partial_lo[lane].sigma1 = s1.lo;
                    var s2 = d4_accumulate4(D4Sum4(partial_hi[lane].sigma2, partial_lo[lane].sigma2),
                                            partial_hi[o].sigma2, mask);
                    s2 = d4_accumulate4(s2, partial_lo[o].sigma2, mask);
                    partial_hi[lane].sigma2 = s2.hi;
                    partial_lo[lane].sigma2 = s2.lo;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u)
        {
            Owned out_hi = (Owned)0;
            Owned out_lo = (Owned)0;
            out_hi.gi = partial_hi[0].gi;
            out_hi.extra = partial_hi[0].extra;
            out_lo.gi = partial_lo[0].gi;
            out_lo.extra = partial_lo[0].extra;
            if (!skip_sigma)
            {
                out_hi.sigma0 = partial_hi[0].sigma0;
                out_hi.sigma1 = partial_hi[0].sigma1;
                out_hi.sigma2 = partial_hi[0].sigma2;
                out_lo.sigma0 = partial_lo[0].sigma0;
                out_lo.sigma1 = partial_lo[0].sigma1;
                out_lo.sigma2 = partial_lo[0].sigma2;
            }
            store(i, expand_owned(out_hi));
            store(n + i, expand_owned(out_lo));
        }
    }
    else
    {
        partial_hi[lane].gi = gi_hi;
        partial_hi[lane].extra = ex_hi;
        if (!skip_sigma)
        {
            partial_hi[lane].sigma0 = s0_hi;
            partial_hi[lane].sigma1 = s1_hi;
            partial_hi[lane].sigma2 = s2_hi;
        }
        GroupMemoryBarrierWithGroupSync();
        for (var stride = 32u; stride > 0u; stride /= 2u)
        {
            if (lane < stride)
            {
                let o = lane + stride;
                partial_hi[lane].gi += partial_hi[o].gi;
                partial_hi[lane].extra += partial_hi[o].extra;
                if (!skip_sigma)
                {
                    partial_hi[lane].sigma0 += partial_hi[o].sigma0;
                    partial_hi[lane].sigma1 += partial_hi[o].sigma1;
                    partial_hi[lane].sigma2 += partial_hi[o].sigma2;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u)
        {
            Owned out_hi = (Owned)0;
            out_hi.gi = partial_hi[0].gi;
            out_hi.extra = partial_hi[0].extra;
            if (!skip_sigma)
            {
                out_hi.sigma0 = partial_hi[0].sigma0;
                out_hi.sigma1 = partial_hi[0].sigma1;
                out_hi.sigma2 = partial_hi[0].sigma2;
            }
            Response zero_resp = (Response)0;
            store(i, expand_owned(out_hi));
            output[n + i] = zero_resp;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void d4_molecular_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uint3 grid : NUM_WORKGROUPS)
{
    molecular_sum<false>(group.x + group.y * grid.x, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void d4_molecular_compact_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uint3 grid : NUM_WORKGROUPS)
{
    molecular_sum<true>(group.x + group.y * grid.x, lane);
}

[[vk::binding(8, 0)]] RWStructuredBuffer<float> lattice_kernel;
// Only the matrix entry needs write access. All readers retain binding 5.
[[vk::binding(9, 0)]] RWStructuredBuffer<float4> matrix_factors;

// A switch is nonnegative. Its sign bit marks membership even when it rounds
// to zero. The opposite word retains all bits of the radial derivative.
static const uint ATM_ACTIVE = 0x80000000u;

EdgeCutoff finite_atm_edge(uint i, uint j, uint n)
{
    let hi = max(i, j);
    let lo = min(i, j);
    let tagged = neighbor_bits[hi * n + lo];
    if ((tagged & ATM_ACTIVE) == 0u) return EdgeCutoff(true, true, float2(0.0));
    let derivative = neighbor_bits[lo * n + hi];
    return EdgeCutoff(false, true, asfloat(uint2(tagged & ~ATM_ACTIVE, derivative)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_d4_lattice_matrix_main(
    uint3 group : SV_GroupID,
    uint3 grid : NUM_WORKGROUPS,
    uint lane : SV_GroupIndex)
{
    let index = group.x + group.y * grid.x;
    let n = params.counts.y;
    // The finite cell has one zero image. All lanes return together before
    // the periodic barriers, including padding lanes in the last group.
    if (params.cell1.w != 0.0)
    {
        let ordinal = index * 64u + lane;
        if (ordinal < n * (n + 1u) / 2u)
        {
            // Match the C6 lower triangle. Integer bounds correct the rounded root.
            var i = uint((sqrt(float(8u * ordinal + 1u)) - 1.0) * 0.5);
            if (i * (i + 1u) / 2u > ordinal)
            {
                i -= 1u;
            }
            if ((i + 1u) * (i + 2u) / 2u <= ordinal)
            {
                i += 1u;
            }
            let j = ordinal - i * (i + 1u) / 2u;
            let ij = i * n + j;
            let ji = j * n + i;
            if (i == j)
            {
                neighbor_bits[ij] = 0u;
                lattice_kernel[ij] = 0.0;
            }
            else
            {
                let ai = atoms[i];
                let aj = atoms[j];
                let delta = lattice_displacement(ai, aj, int4(0));
                let squared = dot(delta, delta);
                var atm_words = uint2(0u);
                var kernel = 0.0;
                if (finite4(float4(delta, squared)))
                {
                    let task = tasks[0];
                    let atm_task = tasks[1];
                    if (atm_task.p1.z != 0.0)
                    {
                        let atm_edge = edge_cutoff(squared, ai, aj, atm_task, true);
                        if (!atm_edge.outside)
                        {
                            atm_words = asuint(atm_edge.weights);
                            atm_words.x |= ATM_ACTIVE;
                        }
                    }
                    let pair_edge = edge_cutoff(squared, ai, aj, task, true);
                    if (!pair_edge.outside)
                    {
                        let reference = sqrt(3.0 * ai.descriptor.z * aj.descriptor.z);
                        let cache_pair = params.cell1.w == 2.0;
                        let pair = pair_kernel(sqrt(squared), reference, task, pair_edge, cache_pair);
                        kernel = pair.x;
                        // Mode zero already cleared both w lanes for inactive pairs.
                        if (cache_pair)
                        {
                            matrix_factors[ij].w = pair.x;
                            matrix_factors[ji].w = pair.y;
                        }
                    }
                }
                neighbor_bits[ij] = atm_words.x;
                neighbor_bits[ji] = atm_words.y;
                let value = -matrix_factors[ij].x * kernel;
                if (!finite4(float4(value)))
                {
                    status[0].or (8u);
                }
                else
                {
                    lattice_kernel[ij] = value;
                    lattice_kernel[ji] = value;
                }
            }
        }
        return;
    }
    if (index >= n * n)
    {
        return;
    }
    let i = index / n;
    let j = index % n;
    let count = periodic_length();
    let words = (count + 31u) / 32u;
    let task = tasks[0];
    let ai = atoms[i];
    let aj = atoms[j];
    let reference = sqrt(3.0 * ai.descriptor.z * aj.descriptor.z);
    D4Sum4 total = (D4Sum4)0;
    for (var word = lane; word < words; word += 64u)
    {
        var mask = 0u;
        for (var bit = 0u; bit < min(32u, count - 32u * word); bit++)
        {
            let image = asint(periodic[32u * word + bit]);
            let delta = lattice_displacement(ai, aj, image);
            let squared = dot(delta, delta);
            if (squared < 2.220446049250313e-16)
            {
                continue;
            }
            if (squared <= tasks[1].p3.x * tasks[1].p3.x)
            {
                mask |= 1u << bit;
            }
            if (i >= j && squared <= task.p3.x * task.p3.x)
            {
                total = d4_accumulate4(
                    total, float4(pair_kernel(sqrt(squared), reference, task, (EdgeCutoff)0, false).x,
                                  0.0, 0.0, 0.0), 0u);
            }
        }
        neighbor_bits[index * words + word] = mask;
    }
    partial_hi[lane].gi = total.hi;
    partial_lo[lane].gi = total.lo;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            var sum = D4Sum4(partial_hi[lane].gi, partial_lo[lane].gi);
            sum = d4_accumulate4(d4_accumulate4(sum, partial_hi[lane + stride].gi, 0u),
                                 partial_lo[lane + stride].gi, 0u);
            partial_hi[lane].gi = sum.hi;
            partial_lo[lane].gi = sum.lo;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u && i >= j)
    {
        let value = -matrix_factors[index].x * (partial_hi[0].gi.x + partial_lo[0].gi.x);
        if (!finite4(float4(value)))
        {
            status[0].or (8u);
            return;
        }
        lattice_kernel[index] = value;
        if (i != j)
        {
            lattice_kernel[j * n + i] = value;
        }
    }
}

void finish_lattice_response(uint owner, uint lane, uint n, Expansion sum)
{
    partial_hi[lane] = sum.hi;
    partial_lo[lane] = sum.lo;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            let merged = accumulate(
                accumulate(Expansion(partial_hi[lane], partial_lo[lane]), partial_hi[lane + stride]),
                partial_lo[lane + stride]);
            partial_hi[lane] = merged.hi;
            partial_lo[lane] = merged.lo;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        store(owner, expand_owned(partial_hi[0]));
        store(n + owner, expand_owned(partial_lo[0]));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_d4_lattice_atm_main(
    uint3 group : SV_GroupID,
    uint3 grid : NUM_WORKGROUPS,
    uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    let n = params.counts.y;
    if (owner >= n)
    {
        return;
    }
    Expansion sum = (Expansion)0;
    let atm_task = tasks[1];
    if (params.cell1.w != 0.0 && atm_task.p1.z != 0.0)
    {
        // One zero image per site. Keep the original lane and neighbor order.
        for (var j = lane; j < n; j += 64u)
        {
            let ij = finite_atm_edge(owner, j, n);
            if (ij.outside) continue;
            for (var k = 0u; k < j; k++)
            {
                let ik = finite_atm_edge(owner, k, n);
                if (ik.outside) continue;
                let jk = finite_atm_edge(j, k, n);
                if (jk.outside) continue;
                var task = atm_task;
                task.atoms = uint4(owner, j, k, 3u);
                let response = evaluate_task(task, 3u, true, ij, ik, jk);
                sum = accumulate(sum, owned_response(response, 3u));
            }
        }
    }
    else if (atm_task.p1.z != 0.0)
    {
        let words = (periodic_length() + 31u) / 32u;
        let base = owner * n * words;
        for (var upper = lane; upper < n * words; upper += 64u)
        {
            var selected = neighbor_bits[base + upper];
            while (selected != 0u)
            {
                let bit = uint(firstbitlow(selected));
                selected &= selected - 1u;
                let j = upper / words;
                let ij = asint(periodic[(upper % words) * 32u + bit]);
                for (var lower = 0u; lower <= upper; lower++)
                {
                    var earlier = neighbor_bits[base + lower];
                    if (lower == upper)
                    {
                        earlier &= (1u << bit) - 1u;
                    }
                    while (earlier != 0u)
                    {
                        let kbit = uint(firstbitlow(earlier));
                        earlier &= earlier - 1u;
                        var task = atm_task;
                        task.atoms = uint4(owner, j, lower / words, 3u);
                        task.image_j = ij;
                        task.image_k = asint(periodic[(lower % words) * 32u + kbit]);
                        sum = accumulate(sum, owned_response(evaluate_task(task, 3u, true), 3u));
                    }
                }
            }
        }
    }
    finish_lattice_response(owner, lane, n, sum);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_d4_lattice_pair_main(
    uint3 group : SV_GroupID,
    uint3 grid : NUM_WORKGROUPS,
    uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    let n = params.counts.y;
    if (owner >= n)
    {
        return;
    }
    Expansion sum = (Expansion)0;
    let count = periodic_length();
    for (var site = lane; site < n * count; site += 64u)
    {
        var task = tasks[0];
        task.atoms = uint4(owner, site / count, 0u, 2u);
        task.image_j = asint(periodic[site % count]);
        sum = accumulate(sum, owned_response(evaluate_task(task, 2u, true), 2u));
    }
    finish_lattice_response(owner, lane, n, sum);
}
#endif
