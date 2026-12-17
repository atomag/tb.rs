struct Params
{
    uint4 dims;
    float2 cutoff;
    uint finite_layout;
    uint pad;
};

#include "common/repulsion_radial.slang"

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

// Molecular lanes can return independently before the bulk reduction.
void molecular_repulsion(uint k, uint nat)
{
    let i = k / nat;
    let j = k % nat;
    if (i >= nat || j > i)
    {
        return;
    }
    if (i == j)
    {
        matrix_value[k] = 0.0;
        return;
    }
    let a0 = 1u + nat + 2u * i;
    let b0 = 1u + nat + 2u * j;
    let d2 = separation(a0, b0, 0u).square;
    var energy = 0.0;
    if (padd(d2, -params.cutoff).x <= 0.0 && d2.x >= 1.0e-12)
    {
        let ai = atomic_alpha(i, geometry[a0].w + geometry[a0 + 1u].w);
        let aj = atomic_alpha(j, geometry[b0].w + geometry[b0 + 1u].w);
        let law = pairs[species[j].type_id * params.dims.z + species[i].type_id];
        energy = radial(sqrt(d2.x), ai * aj / (ai + aj), law).x;
    }
    if ((asuint(energy) & 0x7f800000u) == 0x7f800000u)
    {
        status[0].or (8u);
    }
    matrix_value[k] = energy;
    matrix_value[j * nat + i] = energy;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_repulsion_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                  uint lane : SV_GroupIndex)
{
    let nat = params.dims.x;
    let index = group.x + grid.x * group.y;
    if (params.finite_layout != 0u)
    {
        molecular_repulsion(64u * index + lane, nat);
        return;
    }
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

struct WorkgroupResponse
{
    float4 grad_cn;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
};

[[vk::binding(7, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(8, 0)]] RWStructuredBuffer<Response> records;
groupshared WorkgroupResponse workspace[64];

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
    workspace[lane].grad_cn = total.grad_cn;
    workspace[lane].sigma0 = total.sigma[0];
    workspace[lane].sigma1 = total.sigma[1];
    workspace[lane].sigma2 = total.sigma[2];
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            workspace[lane].grad_cn += workspace[lane + stride].grad_cn;
            workspace[lane].sigma0 += workspace[lane + stride].sigma0;
            workspace[lane].sigma1 += workspace[lane + stride].sigma1;
            workspace[lane].sigma2 += workspace[lane + stride].sigma2;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let value = workspace[0];
        if (!valid(value.grad_cn) || !valid(value.sigma0) || !valid(value.sigma1) ||
            !valid(value.sigma2))
        {
            status[0].or (8u);
            return;
        }
        Response record;
        record.grad_cn = value.grad_cn;
        record.sigma[0] = value.sigma0;
        record.sigma[1] = value.sigma1;
        record.sigma[2] = value.sigma2;
        records[owner] = record;
    }
}
