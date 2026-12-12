struct Params
{
    uint4 dims;
    float2 cutoff;
    float2 pad;
};

struct Species
{
    uint type_id;
    float alpha;
    float scale;
    uint pad;
};

struct Pair
{
    float4 first;
    float4 second;
    float4 damping;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> geometry;
[[vk::binding(2, 0)]] StructuredBuffer<float4> images;
[[vk::binding(3, 0)]] StructuredBuffer<Species> species;
[[vk::binding(4, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> matrix_value;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;
groupshared float2 partial[64];

float pround(float value)
{
    return asfloat(asuint(value) ^ params.dims.w);
}
#include "common/periodic_twofold.slang"

float atomic_alpha(uint owner, float cn)
{
    return species[owner].alpha * (1.0 + species[owner].scale * (sqrt(cn + 1.0e-12) - 1.0e-6));
}

struct Separation
{
    float3 r;
    float2 square;
};

Separation separation(uint left, uint right, uint image)
{
    Separation result = (Separation)0;
    for (var axis = 0u; axis < 3u; axis++)
    {
        let delta = float2(geometry[left][axis], geometry[left + 1u][axis]);
        let offset = padd(padd(delta, -float2(geometry[right][axis], geometry[right + 1u][axis])),
                          -float2(images[2u * image][axis], images[2u * image + 1u][axis]));
        result.square = padd(result.square, pmul(offset, offset));
        result.r[axis] = offset.x + offset.y;
    }
    return result;
}

float3 radial(float distance, float alpha, Pair pair)
{
    let inv = 1.0 / distance;
    let scaled = pair.first.z * inv;
    let squared = scaled * scaled;
    let cubic = pair.second.x * scaled * squared;
    let quartic = pair.second.y * squared * squared;
    let kernel = 1.0 + pair.first.y * inv + pair.first.w * squared + cubic + quartic;
    let shifted = distance + pair.first.x;
    let primary = pow(shifted, pair.second.z);
    let secondary = pair.damping.x * pow(shifted, pair.second.w);
    let p = exp(-alpha * primary);
    let q = pair.damping.y * exp(-alpha * secondary);
    let dkernel = -inv * (pair.first.y * inv + 2.0 * pair.first.w * squared + 3.0 * cubic + 4.0 * quartic);
    let dr = dkernel * (p + q) -
             kernel * alpha / shifted * (pair.second.z * primary * p + pair.second.w * secondary * q);
    return float3(kernel * (p + q), dr, -kernel * (primary * p + secondary * q));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_repulsion_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                  uint lane : SV_GroupIndex)
{
    let nat = params.dims.x;
    let index = group.x + grid.x * group.y;
    let row = index / nat;
    let col = index % nat;
    if (row >= nat || col > row)
    {
        return;
    }
    let left = 1u + nat + 2u * row;
    let right = 1u + nat + 2u * col;
    let a = atomic_alpha(row, geometry[left].w + geometry[left + 1u].w);
    let b = atomic_alpha(col, geometry[right].w + geometry[right + 1u].w);
    let alpha = a * b / (a + b);
    let pair = pairs[species[col].type_id * params.dims.z + species[row].type_id];
    var sum = float2(0.0);
    for (var image = lane; image < params.dims.y; image += 64u)
    {
        if (images[2u * image].w < 0.0)
        {
            continue;
        }
        let square = separation(left, right, image).square;
        if (padd(square, -params.cutoff).x > 0.0 || square.x < 1.0e-12)
        {
            continue;
        }
        let value = radial(sqrt(square.x), alpha, pair).x;
        sum = padd(sum, float2(value, 0.0));
    }
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane] = padd(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let value = partial[0].x + partial[0].y;
        if ((asuint(value) & 0x7f800000u) == 0x7f800000u)
        {
            status[0].or (8u);
            return;
        }
        matrix_value[index] = value;
        if (row != col)
        {
            matrix_value[col * nat + row] = value;
        }
    }
}

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
};

struct Response
{
    float4 grad_cn;
    float4 sigma[3];
};

[[vk::binding(7, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(8, 0)]] RWStructuredBuffer<Response> records;
groupshared Response workspace[64];

float zeff(Atom atom)
{
    let q = atom.descriptor.y;
    return atom.coefficients.x * (1.0 - atom.coefficients.y * q + atom.coefficients.z * q * q);
}

bool valid(float4 value)
{
    return all((asuint(value) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_repulsion_gradient_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                           uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    let nat = params.dims.x;
    if (owner >= nat)
    {
        return;
    }
    Response total = (Response)0;
    let cn = (1u + nat) + 2u * owner;
    let root = sqrt(geometry[cn].w + geometry[cn + 1u].w + 1.0e-12);
    let da = species[owner].alpha * species[owner].scale * 0.5 / root;
    for (var other = 0u; other < nat; other++)
    {
        let row = max(owner, other);
        let col = min(owner, other);
        let left = 1u + nat + 2u * row;
        let right = 1u + nat + 2u * col;
        let first = atomic_alpha(row, geometry[left].w + geometry[left + 1u].w);
        let second = atomic_alpha(col, geometry[right].w + geometry[right + 1u].w);
        let denominator = first + second;
        let alpha = first * second / denominator;
        let ratio = select(owner == row, second, first) / denominator;
        let pair = pairs[species[col].type_id * params.dims.z + species[row].type_id];
        let z = zeff(atoms[row]) * zeff(atoms[col]);
        for (var image = lane; image < params.dims.y; image += 64u)
        {
            if (images[2u * image].w < 0.0)
            {
                continue;
            }
            let point = separation(left, right, image);
            if (padd(point.square, -params.cutoff).x > 0.0 || point.square.x < 1.0e-12)
            {
                continue;
            }
            let distance = sqrt(point.square.x);
            let value = radial(distance, alpha, pair);
            let grad = (z * value.y / distance) * point.r;
            total.grad_cn.w += z * value.z * ratio * ratio * da;
            if (row != col)
            {
                total.grad_cn += float4(select(owner == row, grad, -grad), 0.0);
            }
            if (owner == row)
            {
                let strain = select(row == col, 0.5, 1.0) * point.r;
                for (var axis = 0u; axis < 3u; axis++)
                {
                    total.sigma[axis] += float4(grad[axis] * strain, 0.0);
                }
            }
        }
    }
    workspace[lane] = total;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            workspace[lane].grad_cn += workspace[lane + stride].grad_cn;
            for (var axis = 0u; axis < 3u; axis++)
            {
                workspace[lane].sigma[axis] += workspace[lane + stride].sigma[axis];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let value = workspace[0];
        if (!valid(value.grad_cn) || !valid(value.sigma[0]) || !valid(value.sigma[1]) ||
            !valid(value.sigma[2]))
        {
            status[0].or (8u);
            return;
        }
        records[owner] = value;
    }
}
