// The H1 field and its gradient share species parameters and lattice shifts.

static const float ERF_P = 0.3275911;
static const float ERF_A1 = 0.254829592;
static const float ERF_A2 = -0.284496736;
static const float ERF_A3 = 1.421413741;
static const float ERF_A4 = -1.453152027;
static const float ERF_A5 = 1.061405429;

struct H1FieldParams
{
    uint atom_count;
    uint term_count;
    uint pair_count;
    uint reserved0;
    float steepness;
    float reserved1;
    float reserved2;
    float reserved3;
};

struct H1FieldPair
{
    uint2 atoms;
    float2 scale_reference;
};

[[vk::binding(0, 0)]] ConstantBuffer<H1FieldParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets;
[[vk::binding(3, 0)]] StructuredBuffer<H1FieldPair> pairs;
[[vk::binding(4, 0)]] StructuredBuffer<float4> pair_geometry;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> field;

float portable_erf(float value)
{
    let magnitude = abs(value);
    if (magnitude == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    if (value < 0.0)
    {
        return -result;
    }
    return result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_h1_anisotropy_field_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let atom = id.x + id.y * grid.x * 64u;
    if (atom >= params.atom_count)
    {
        return;
    }
    var sum = float3(0.0);
    var correction = float3(0.0);
    for (var other = 0u; other < params.atom_count; other++)
    {
        if (other == atom)
        {
            continue;
        }
        let first = max(atom, other);
        let second = min(atom, other);
        let coeff = pairs[offsets[first] * params.pair_count + offsets[second]].scale_reference;
        let first_slot = 1u + params.atom_count + 2u * first;
        let second_slot = 1u + params.atom_count + 2u * second;
        let delta_hi = field[first_slot].xyz - field[second_slot].xyz;
        let delta_lo = field[first_slot + 1u].xyz - field[second_slot + 1u].xyz;
        for (var image = 0u; image < params.term_count; image++)
        {
            if (pair_geometry[2u * image].w < 0.0)
            {
                continue;
            }
            let delta = (delta_hi - pair_geometry[2u * image].xyz) +
                        (delta_lo - pair_geometry[2u * image + 1u].xyz);
            let squared = dot(delta, delta);
            if (squared <= params.reserved2 || squared > params.reserved1)
            {
                continue;
            }
            let count = 0.5 * (1.0 + portable_erf(-params.steepness * (sqrt(squared) - coeff.y)));
            let contribution = select(first == atom, -1.0, 1.0) * coeff.x * count * delta;
            let adjusted = contribution - correction;
            let next = sum + adjusted;
            correction = (next - sum) - adjusted;
            sum = next;
        }
    }
    field[1u + atom] = float4(sum, 0.0);
}

struct Response
{
    float4 grad;
    float4 sigma[3];
};

struct WorkgroupResponse
{
    float4 grad;
    float4 sigma0;
    float4 sigma1;
    float4 sigma2;
};

[[vk::binding(6, 0)]] StructuredBuffer<float2> adjoints;
[[vk::binding(7, 0)]] RWStructuredBuffer<Response> records;
[[vk::binding(8, 0)]] ConstantBuffer<uint4> layout_offset;
[[vk::binding(9, 0)]] RWStructuredBuffer<Atomic<uint>> status;
groupshared WorkgroupResponse partial[64];

float3 adjoint(uint atom)
{
    var result = float3(0.0);
    for (var axis = 0u; axis < 3u; axis++)
    {
        let term = adjoints[layout_offset.x + 3u * atom + axis];
        result[axis] = term.x + term.y;
    }
    return result;
}

bool finite(float4 value)
{
    return all((asuint(value) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_h1_field_gradient_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                          uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    if (owner >= params.atom_count)
    {
        return;
    }
    Response result = (Response)0;
    for (var other = 0u; other < params.atom_count; other++)
    {
        if (owner == other)
        {
            continue;
        }
        let first = max(owner, other);
        let second = min(owner, other);
        let left = 1u + params.atom_count + 2u * first;
        let right = 1u + params.atom_count + 2u * second;
        let high = field[left].xyz - field[right].xyz;
        let low = field[left + 1u].xyz - field[right + 1u].xyz;
        let coeff = pairs[offsets[first] * params.pair_count + offsets[second]].scale_reference;
        let adj = adjoint(second) - adjoint(first);
        for (var image = lane; image < params.term_count; image += 64u)
        {
            if (pair_geometry[2u * image].w < 0.0)
            {
                continue;
            }
            let delta = (high - pair_geometry[2u * image].xyz) + (low - pair_geometry[2u * image + 1u].xyz);
            let r2 = dot(delta, delta);
            if (r2 <= params.reserved2 || r2 > params.reserved1)
            {
                continue;
            }
            let distance = sqrt(r2);
            let argument = params.steepness * (distance - coeff.y);
            let count = 0.5 * (1.0 + portable_erf(-argument));
            let slope = -params.steepness * exp(-argument * argument) / 1.772453850905516;
            let grad = coeff.x * (count * adj + slope * dot(adj, delta) / distance * delta);
            result.grad += float4(select(owner == first, grad, -grad), 0.0);
            // Only periodic strain includes the change of the field itself.
            if (layout_offset.y == 0u && owner == first)
            {
                for (var axis = 0u; axis < 3u; axis++)
                {
                    result.sigma[axis] += float4(grad[axis] * delta, 0.0);
                }
            }
        }
    }
    partial[lane].grad = result.grad;
    partial[lane].sigma0 = result.sigma[0];
    partial[lane].sigma1 = result.sigma[1];
    partial[lane].sigma2 = result.sigma[2];
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane].grad += partial[lane + stride].grad;
            partial[lane].sigma0 += partial[lane + stride].sigma0;
            partial[lane].sigma1 += partial[lane + stride].sigma1;
            partial[lane].sigma2 += partial[lane + stride].sigma2;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let value = partial[0];
        if (!finite(value.grad) || !finite(value.sigma0) || !finite(value.sigma1) ||
            !finite(value.sigma2))
        {
            status[0].or (8u);
            return;
        }
        Response record;
        record.grad = value.grad;
        record.sigma[0] = value.sigma0;
        record.sigma[1] = value.sigma1;
        record.sigma[2] = value.sigma2;
        records[owner] = record;
    }
}
