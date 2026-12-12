// The exchange scalar acts on the charge channel for both spin layouts.
// TB switch, repulsion polynomial and D4 factor match their resident energy owners.
struct Params
{
    uint4 counts;
    uint4 offsets0;
    uint4 offsets1;
    uint4 offsets2;
    uint4 offsets3;
    float4 switch_values;
    uint4 magnetic_fields;
    uint4 magnetic_state;
};

struct AtomState
{
    float4 charge_magnet;
    float4 dipole_charge;
    float4 dipole_magnet;
    float4 quadrupole_charge0;
    float4 quadrupole_charge1;
    float4 quadrupole_magnet0;
    float4 quadrupole_magnet1;
};

struct AtomPotential
{
    float4 dipole_charge;
    float4 dipole_magnet;
    float4 quadrupole_charge0;
    float4 quadrupole_charge1;
    float4 quadrupole_magnet0;
    float4 quadrupole_magnet1;
};

// One record per max(nsh,nat); shell owner and atom charge-law parameters
// occupy independent fields. No electronic state is uploaded in this table.
struct StaticRecord
{
    uint4 owner;
    float4 repulsion;
    float4 d4;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> shell_state;
[[vk::binding(2, 0)]] StructuredBuffer<AtomState> atom_state;
[[vk::binding(3, 0)]] StructuredBuffer<float4> shell_potential;
[[vk::binding(4, 0)]] StructuredBuffer<AtomPotential> atom_potential;
[[vk::binding(5, 0)]] StructuredBuffer<float> exchange_scalar;
[[vk::binding(6, 0)]] StructuredBuffer<StaticRecord> constants;
[[vk::binding(7, 0)]] RWStructuredBuffer<float2> sources;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> status;

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.offsets3.w);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return float2(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

float2 add_ds(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

float2 mul_scalar(float2 a, float b)
{
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + a.y * b));
}

void store_source(uint index, float2 value)
{
    sources[index] = value;
    if (any((asuint(value) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (2u);
    }
}

float portable_erf(float value)
{
    let magnitude = abs(value);
    if (magnitude == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.32759109139442444 * magnitude);
    let polynomial =
        t * (0.25482958555221558 +
             t * (-0.2844967246055603 +
                  t * (1.42141377925872803 + t * (-1.45315206050872803 + t * 1.06140542030334473))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(value < 0.0, -result, result);
}

float first_order_switch(float charge)
{
    let v = params.switch_values;
    return 1.0 + (v.z * v.w) * (portable_erf((charge - v.y) * v.x) + portable_erf((charge + v.y) * v.x));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_state_sources_main(uint3 gid : SV_DispatchThreadID)
{
    let index = gid.x;
    let fields = params.magnetic_fields;
    let moments = params.magnetic_state;
    if (index == 0u)
    {
        sources[0] = float2(1.0, 0.0);
    }
    if (index < params.counts.y)
    {
        let q = shell_state[index].x;
        let atom = constants[index].owner.x;
        store_source(params.offsets0.z + index, two_sum(shell_potential[index].x, exchange_scalar[index]));
        if (fields.x != 0u)
        {
            store_source(fields.y + index, float2(shell_potential[index].y, 0.0));
            store_source(moments.x + index, float2(shell_state[index].y, 0.0));
        }
        store_source(params.offsets1.y + index, float2(q, 0.0));
        store_source(params.offsets1.z + index, mul_scalar(float2(q, 0.0), q));
        store_source(params.offsets1.w + index,
                     mul_scalar(float2(q, 0.0), first_order_switch(atom_state[atom].charge_magnet.x)));
    }
    if (index < params.counts.z)
    {
        let state = atom_state[index];
        let potential = atom_potential[index];
        let q = state.charge_magnet.x;
        store_source(params.offsets2.x + index, float2(q, 0.0));
        if (fields.x != 0u)
        {
            store_source(moments.y + index, float2(state.charge_magnet.y, 0.0));
        }
        for (var axis = 0u; axis < 3u; axis += 1u)
        {
            store_source(params.offsets0.w + 3u * index + axis, float2(potential.dipole_charge[axis], 0.0));
            store_source(params.offsets2.y + 3u * index + axis, float2(state.dipole_charge[axis], 0.0));
            if (fields.x != 0u)
            {
                store_source(fields.z + 3u * index + axis, float2(potential.dipole_magnet[axis], 0.0));
                store_source(moments.z + 3u * index + axis, float2(state.dipole_magnet[axis], 0.0));
            }
        }
        for (var axis = 0u; axis < 6u; axis += 1u)
        {
            float moment = (float)0;
            float field = (float)0;
            if (axis < 4u)
            {
                moment = state.quadrupole_charge0[axis];
                field = potential.quadrupole_charge0[axis];
            }
            else
            {
                moment = state.quadrupole_charge1[axis - 4u];
                field = potential.quadrupole_charge1[axis - 4u];
            }
            store_source(params.offsets1.x + 6u * index + axis, float2(field, 0.0));
            store_source(params.offsets2.z + 6u * index + axis, float2(moment, 0.0));
            if (fields.x != 0u)
            {
                if (axis < 4u)
                {
                    moment = state.quadrupole_magnet0[axis];
                    field = potential.quadrupole_magnet0[axis];
                }
                else
                {
                    moment = state.quadrupole_magnet1[axis - 4u];
                    field = potential.quadrupole_magnet1[axis - 4u];
                }
                store_source(fields.w + 6u * index + axis, float2(field, 0.0));
                store_source(moments.w + 6u * index + axis, float2(moment, 0.0));
            }
        }
        let rep = constants[index].repulsion;
        let polynomial = add_ds(mul_scalar(float2(rep.z, 0.0), q), float2(-rep.y, 0.0));
        let scale = mul_scalar(add_ds(float2(1.0, 0.0), mul_scalar(polynomial, q)), rep.x);
        store_source(params.offsets2.w + index, scale);
        let d4 = constants[index].d4;
        store_source(params.offsets3.y + index, float2(d4.x + d4.y * tanh(d4.z * q + d4.w), 0.0));
        // Reserved source ranges are reset on every generation, including restarts.
        sources[params.offsets3.x + index] = float2(0.0);
        sources[params.offsets3.z + index] = float2(0.0);
    }
}
