// Uniform electric field at the laboratory origin, in atomic units.
// Reference: ref/tblite/src/tblite/external/field.f90:get_potential/get_energy.
// Separate V0 = -E.R0 from Vi - V0 before the f32 eigensolve. The constant
// cancels between the scalar potential and W in the overlap response.
// The laboratory energy retains Q V0 and the API retains the orbital shift.
struct FieldParams
{
    float4 field; // electric field and total charge
    uint4 counts; // atom count, extra-energy slot, zero rounding mask, reserved
    float4 low;
};

struct AtomMullikenState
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

[[vk::binding(0, 0)]] ConstantBuffer<FieldParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(2, 0)]] StructuredBuffer<AtomMullikenState> atoms;
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> atom_terms; // repulsion/D4 energy and scalar
[[vk::binding(4, 0)]] RWStructuredBuffer<AtomPotential> atom_potential;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> extra_energy;

groupshared float2 partial[256];

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.counts.z);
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

#include "common/field_product.slang"

float2 mul_ds(float2 a, float2 b)
{
    let high = rounded(a.x * b.x);
    return two_sum(high, field_product_error(a, b, high));
}

float2 scale_ds(float2 a, float b)
{
    return mul_ds(a, float2(b, 0.0));
}

float2 field_word(uint axis)
{
    return float2(params.field[axis], params.low[axis]);
}

// Both passes read R_i - R_0 from the same interleaved molecular geometry.
float2 coordinate(uint atom, uint axis)
{
    let i = 1u + params.counts.x + 2u * atom;
    return float2(positions[i][axis], positions[i + 1u][axis]);
}

float3 laboratory_origin(uint axis)
{
    let i = 3u + 3u * params.counts.x;
    return float3(positions[i][axis], positions[i + 1u][axis], positions[i + 2u][axis]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_electric_field_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    var energy = float2(0.0);
    for (var atom = lane; atom < params.counts.x; atom += 256u)
    {
        let state = atoms[atom];
        let q = state.charge_magnet.x;
        var scalar = float2(0.0);
        var dipole = atom_potential[atom].dipole_charge;
        var local_energy = float2(0.0);
        for (var axis = 0u; axis < 3u; axis++)
        {
            let dr = coordinate(atom, axis);
            let v = -field_word(axis);
            scalar = add_ds(scalar, mul_ds(dr, v));
            let updated = add_ds(float2(dipole[axis], 0.0), v);
            // AES already contracts half the dipole change stored in the Fock potential.
            let applied = two_sum(updated.x, -dipole[axis]);
            let correction = add_ds(v, -0.5 * applied);
            local_energy = add_ds(local_energy, scale_ds(correction, state.dipole_charge[axis]));
            dipole[axis] = updated.x;
        }
        atom_potential[atom].dipole_charge = dipole;
        atom_terms[atom].y = add_ds(float2(atom_terms[atom].y, 0.0), scalar).x;
        local_energy = add_ds(local_energy, scale_ds(scalar, q));
        energy = add_ds(energy, local_energy);
        // The terminal partition reads the local energy from unused quadrupole lanes.
        atom_potential[atom].quadrupole_charge1.zw = local_energy;
    }
    partial[lane] = energy;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 128u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        // Enforce the charge constraint in the constant term. Otherwise a
        // small population residual grows in proportion to the translation.
        // Each coordinate word needs its own product residual until the
        // opposing field components cancel. Strain uses the same ordering.
        var high = float2(0.0);
        var middle = float2(0.0);
        var tail = float2(0.0);
        for (var axis = 0u; axis < 3u; axis++)
        {
            let r = laboratory_origin(axis);
            let v = -field_word(axis);
            high = add_ds(high, scale_ds(v, r.x));
            middle = add_ds(middle, scale_ds(v, r.y));
            tail = add_ds(tail, scale_ds(v, r.z));
        }
        let origin = add_ds(add_ds(high, middle), tail);
        atom_potential[0].quadrupole_magnet1.zw = origin;
        extra_energy[params.counts.y] = add_ds(partial[0], mul_ds(origin, field_word(3u)));
    }
}

// The accepted potential already includes the field in the overlap and
// dipole contractions. Only the explicit derivative of -q E.R remains.
struct ResponseLayout
{
    uint4 offsets; // pre-gradient, post-gradient, strain, reserved
};
[[vk::binding(6, 0)]] ConstantBuffer<ResponseLayout> layout_info;
[[vk::binding(7, 0)]] StructuredBuffer<float2> response;
[[vk::binding(8, 0)]] StructuredBuffer<float2> dispersion;
[[vk::binding(9, 0)]] RWStructuredBuffer<float2> result;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> status;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_response_finish_main(uint3 gid : SV_DispatchThreadID)
{
    let n = params.counts.x;
    if (gid.x == 0u)
    {
        result[0] = response[0];
        return;
    }
    let row = gid.x - 1u;
    if (row >= 3u * n + 9u)
    {
        return;
    }
    let field = params.field.xyz;
    let offsets = layout_info.offsets;
    var value = dispersion[row];
    if (row < 3u * n)
    {
        value = add_ds(value, response[offsets.x + row]);
        value = add_ds(value, response[offsets.y + row]);
        if (any(field != float3(0.0)))
        {
            let atom = row / 3u;
            var charge = float2(atoms[atom].charge_magnet.x, 0.0);
            if (atom == 0u)
            {
                charge = field_word(3u);
                for (var other = 1u; other < n; other++)
                {
                    charge = add_ds(charge, float2(-atoms[other].charge_magnet.x, 0.0));
                }
            }
            value = add_ds(value, mul_ds(charge, -field_word(row % 3u)));
        }
    }
    else
    {
        let component = row - 3u * n;
        value = add_ds(value, response[offsets.z + component]);
        if (any(field != float3(0.0)))
        {
            let a = component / 3u;
            let b = component % 3u;
            var ra = float2(0.0);
            var rb = float2(0.0);
            for (var atom = 1u; atom < n; atom++)
            {
                let q = atoms[atom].charge_magnet.x;
                ra = add_ds(ra, scale_ds(coordinate(atom, a), q));
                rb = add_ds(rb, scale_ds(coordinate(atom, b), q));
            }
            let ea = field_word(a);
            let eb = field_word(b);
            let local_strain = add_ds(mul_ds(rb, ea), mul_ds(ra, eb));
            let a0 = laboratory_origin(a);
            let b0 = laboratory_origin(b);
            let high = add_ds(scale_ds(ea, b0.x), scale_ds(eb, a0.x));
            let middle = add_ds(scale_ds(ea, b0.y), scale_ds(eb, a0.y));
            let tail = add_ds(scale_ds(ea, b0.z), scale_ds(eb, a0.z));
            let lab = add_ds(add_ds(high, middle), tail);
            let strain = add_ds(local_strain, mul_ds(lab, field_word(3u)));
            value = add_ds(value, -0.5 * strain);
        }
    }
    if (any((asuint(value) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (8u);
    }
    result[gid.x] = value;
}
