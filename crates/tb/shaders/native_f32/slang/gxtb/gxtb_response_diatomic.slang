// SPDX-License-Identifier: LGPL-3.0-or-later
typedef uint UintArray3[3];
typedef float4 Float4Array3[3];
// Source-backed sigma/pi/delta scaling of physical two-centre Gaussian overlaps.
// Sources: ceh/diat_trafo.rs and gxtb_diatomic_scaled_overlap_main.wgsl.
// An adaptive orthonormal frame replaces singular polar-angle derivatives. The
// roll is arbitrary: equal pi and delta scaling makes the transformed physical
// Gaussian block gauge independent. f functions are unchanged by the model.
// Jet ABI matches gxtb_response_integrals.wgsl. Input channels are strided by 19;
// output has one scaled-overlap Jet per spherical AO pair. No CPU rotation/dO.
struct Jet
{
    float4 g;
    float4 q;
};

struct Params
{
    uint4 counts;
    float4 cell0;
    float4 cell1;
    float4 cell2;
}; // pairs,shells,atoms,0
struct Shell
{
    uint4 indices;
    float4 scales;
}; // owner,l,0,0; sigma,pi,delta,0
struct Pair
{
    uint4 info;
    int4 image_scale;
}; // row shell,col shell,mode,multiplicity bits; image xyz,hscale bits
[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(2, 0)]] StructuredBuffer<Shell> shells;
[[vk::binding(3, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(4, 0)]] StructuredBuffer<Jet> input;
[[vk::binding(5, 0)]] RWStructuredBuffer<Jet> output;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint input_length()
{
    uint count, stride;
    input.GetDimensions(count, stride);
    return count;
}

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

uint positions_length()
{
    uint count, stride;
    positions.GetDimensions(count, stride);
    return count;
}

uint shells_length()
{
    uint count, stride;
    shells.GetDimensions(count, stride);
    return count;
}

groupshared float4 row_rotation[49];
groupshared float4 col_rotation[49];
groupshared Jet stage0[49];
groupshared Jet stage1[49];
groupshared uint valid;

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float4 constant(float x)
{
    return float4(x, 0.0, 0.0, 0.0);
}

float4 multiply(float4 a, float4 b)
{
    return float4(a.x * b.x, a.yzw * b.x + a.x * b.yzw);
}

float4 reciprocal(float4 a)
{
    return float4(1.0 / a.x, -a.yzw / (a.x * a.x));
}

float4 square_root(float4 a)
{
    let root = sqrt(a.x);
    return float4(root, 0.5 * a.yzw / root);
}

Jet jmul(Jet a, float4 b)
{
    return Jet(multiply(a.g, b), a.q * b.x);
}

Jet jadd(Jet a, Jet b)
{
    return Jet(a.g + b.g, a.q + b.q);
}

Float4Array3 cross_dual(Float4Array3 a, Float4Array3 b)
{
    return Float4Array3(multiply(a[1], b[2]) - multiply(a[2], b[1]),
                        multiply(a[2], b[0]) - multiply(a[0], b[2]),
                        multiply(a[0], b[1]) - multiply(a[1], b[0]));
}

Float4Array3 normalize_dual(Float4Array3 a)
{
    let inv = reciprocal(square_root(multiply(a[0], a[0]) + multiply(a[1], a[1]) + multiply(a[2], a[2])));
    return Float4Array3(multiply(a[0], inv), multiply(a[1], inv), multiply(a[2], inv));
}

float4 rotation(uint l, uint row, uint col, float3 r)
{
    if (l == 0u || l == 3u || dot(r, r) <= 1.0e-24)
    {
        return constant(select(row == col, 1.0, 0.0));
    }
    let n = normalize_dual(
        Float4Array3(float4(r.x, 1.0, 0.0, 0.0), float4(r.y, 0.0, 1.0, 0.0), float4(r.z, 0.0, 0.0, 1.0)));
    var axis = Float4Array3(constant(1.0), constant(0.0), constant(0.0));
    if (abs(n[0].x) > 0.8)
    {
        axis = Float4Array3(constant(0.0), constant(1.0), constant(0.0));
    }
    let x = normalize_dual(cross_dual(axis, n));
    let y = cross_dual(n, x);
    if (l == 1u)
    {
        let component = UintArray3(1u, 2u, 0u)[row];
        if (col == 0u)
        {
            return y[component];
        }
        if (col == 1u)
        {
            return n[component];
        }
        return x[component];
    }
    // Build one entry of the traceless quadratic harmonic tensor, then project
    // onto the global xy,yz,z2,xz,x2-y2 normalized spherical basis.
    float4 tensor[9] = {};
    for (var a = 0u; a < 3u; a += 1u)
    {
        for (var b = 0u; b < 3u; b += 1u)
        {
            var value = constant(0.0);
            switch (col)
            {
            case 0u: {
                value = 0.8660254037844386 * (multiply(x[a], y[b]) + multiply(y[a], x[b]));
                break;
            }
            case 1u: {
                value = 0.8660254037844386 * (multiply(y[a], n[b]) + multiply(n[a], y[b]));
                break;
            }
            case 2u: {
                value = 1.5 * multiply(n[a], n[b]) - constant(select(a == b, 0.5, 0.0));
                break;
            }
            case 3u: {
                value = 0.8660254037844386 * (multiply(x[a], n[b]) + multiply(n[a], x[b]));
                break;
            }
            default: {
                value = 0.8660254037844386 * (multiply(x[a], x[b]) - multiply(y[a], y[b]));
            }
            }
            tensor[a * 3u + b] = value;
        }
    }
    switch (row)
    {
    case 0u: {
        return 1.1547005383792515 * tensor[1];
    }
    case 1u: {
        return 1.1547005383792515 * tensor[5];
    }
    case 2u: {
        return tensor[8];
    }
    case 3u: {
        return 1.1547005383792515 * tensor[2];
    }
    default: {
        return 0.5773502691896258 * (tensor[0] - tensor[4]);
    }
    }
}

uint orbital(uint l, uint a)
{
    return l * l + a;
}

float scale(uint lr, uint lc, uint a, uint b, float3 s)
{
    let i = orbital(lr, a);
    let j = orbital(lc, b);
    let sigma_i = i == 0u || i == 2u || i == 6u;
    let sigma_j = j == 0u || j == 2u || j == 6u;
    if (sigma_i && sigma_j)
    {
        return s.x;
    }
    if (((i == 1u || i == 5u) && (j == 1u || j == 5u)) || ((i == 3u || i == 7u) && (j == 3u || j == 7u)))
    {
        return s.y;
    }
    if ((i == 4u && j == 4u) || (i == 8u && j == 8u))
    {
        return s.z;
    }
    return 1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_diatomic_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                 uint lane : SV_GroupIndex)
{
    let index = group.x + group.y * grid.x;
    if (index >= params.counts.x)
    {
        return;
    }
    if (index >= pairs_length() || params.counts.y > shells_length() ||
        params.counts.z > positions_length())
    {
        status[0].or (1u);
        return;
    }
    let pair = pairs[index];
    if (pair.info.z == 0xffffffffu)
    {
        return;
    }
    if (pair.info.x >= params.counts.y || pair.info.y >= params.counts.y || params.counts.w == 0u)
    {
        status[0].or (1u);
        return;
    }
    let sr = shells[pair.info.x];
    let sc = shells[pair.info.y];
    let lr = sr.indices.y;
    let lc = sc.indices.y;
    let nr = 2u * lr + 1u;
    let nc = 2u * lc + 1u;
    if (index > 0xffffffffu / params.counts.w || index > 0xffffffffu / (19u * params.counts.w))
    {
        status[0].or (1u);
        return;
    }
    let input_base = index * 19u * params.counts.w;
    let output_base = index * params.counts.w;
    if (lr > 3u || lc > 3u || sr.indices.x >= params.counts.z || sc.indices.x >= params.counts.z ||
        input_base > input_length() || output_base > output_length())
    {
        status[0].or (1u);
        return;
    }
    if (19u * nr * nc > input_length() - input_base || nr * nc > output_length() - output_base)
    {
        status[0].or (1u);
        return;
    }
    let image = float3(pair.image_scale.xyz);
    let r = positions[sc.indices.x].xyz - positions[sr.indices.x].xyz - params.cell0.xyz * image.x -
            params.cell1.xyz * image.y - params.cell2.xyz * image.z;
    // Only common sigma/pi/delta channels enter this shell block. H and He
    // have no pi channel: their zero table entries must never form 0/0.
    // Central blocks and f-shell blocks use the unscaled CPU convention.
    var scaling = float3(1.0);
    var scales_valid = true;
    if (dot(r, r) > 1.0e-24 && lr <= 2u && lc <= 2u)
    {
        for (var channel = 0u; channel <= min(lr, lc); channel += 1u)
        {
            let denominator = sr.scales[channel] + sc.scales[channel];
            if (denominator <= 0.0)
            {
                scales_valid = false;
            }
            else
            {
                scaling[channel] = 2.0 * sr.scales[channel] * sc.scales[channel] / denominator;
            }
        }
    }
    if (lane == 0u)
    {
        valid = 1u;
        if (!finite4(float4(r, 0.0)) || !finite4(sr.scales) || !finite4(sc.scales) || !scales_valid)
        {
            valid = 0u;
            status[0].or (4u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < nr * nr)
    {
        row_rotation[lane] = rotation(lr, lane / nr, lane % nr, r);
    }
    if (lane < nc * nc)
    {
        col_rotation[lane] = rotation(lc, lane / nc, lane % nc, r);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < nr * nc)
    {
        let a = lane / nc;
        let c = lane % nc;
        Jet sum = (Jet)0;
        if (valid != 0u)
        {
            for (var row = 0u; row < nr; row += 1u)
            {
                sum = jadd(sum, jmul(input[input_base + 19u * (row * nc + c)], row_rotation[row * nr + a]));
            }
        }
        stage0[lane] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < nr * nc)
    {
        let a = lane / nc;
        let b = lane % nc;
        Jet sum = (Jet)0;
        for (var c = 0u; c < nc; c += 1u)
        {
            sum = jadd(sum, jmul(stage0[a * nc + c], col_rotation[c * nc + b]));
        }
        stage1[lane] = jmul(sum, constant(select(dot(r, r) <= 1.0e-24, 1.0, scale(lr, lc, a, b, scaling))));
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < nr * nc)
    {
        let row = lane / nc;
        let b = lane % nc;
        Jet sum = (Jet)0;
        for (var a = 0u; a < nr; a += 1u)
        {
            sum = jadd(sum, jmul(stage1[a * nc + b], row_rotation[row * nr + a]));
        }
        stage0[lane] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < nr * nc)
    {
        let row = lane / nc;
        let col = lane % nc;
        Jet sum = (Jet)0;
        for (var b = 0u; b < nc; b += 1u)
        {
            sum = jadd(sum, jmul(stage0[row * nc + b], col_rotation[col * nc + b]));
        }
        if (!finite4(sum.g) || !finite4(sum.q))
        {
            status[0].or (8u);
            Jet zero = (Jet)0;
            sum = zero;
        }
        output[output_base + lane] = sum;
    }
}
