typedef uint UintArray6[6];
// Periodic AES: geometry-static Ewald SD/DD/SQ and real-space DQ/QQ matrices.
// Mirrors electrostatics.rs::accumulate_periodic_ewald_potential_into.
// Self, reciprocal and surface terms belong to the supplied operator.
struct Params
{
    uint atom_count;
    uint r0;
    uint r1;
    uint r2;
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

static const UintArray6 QMAP = UintArray6(0u, 1u, 3u, 2u, 4u, 5u);
[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(2, 0)]] StructuredBuffer<AtomState> atoms;
[[vk::binding(4, 0)]] StructuredBuffer<float> kernel;
[[vk::binding(5, 0)]] StructuredBuffer<AtomPotential> cpu_atom;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> scalar;
[[vk::binding(7, 0)]] RWStructuredBuffer<AtomPotential> potential;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_scf_periodic_atom_potential_main(uint3 gid : SV_DispatchThreadID)
{
    let target_atom = gid.x;
    let n = params.atom_count;
    if (target_atom >= n)
    {
        return;
    }
    float sums[10] = {};
    float corrections[10] = {};
    for (var source = 0u; source < n; source += 1u)
    {
        let pair = (target_atom * n + source) * 72u;
        let transpose = (source * n + target_atom) * 72u;
        let state = atoms[source];
        float terms[10] = {};
        for (var axis = 0u; axis < 3u; axis += 1u)
        {
            terms[0] += kernel[transpose + axis] * state.dipole_charge[axis];
            terms[1u + axis] = kernel[pair + axis] * state.charge_magnet.x;
            for (var b = 0u; b < 3u; b += 1u)
            {
                terms[1u + axis] += kernel[pair + 3u + axis * 3u + b] * state.dipole_charge[b];
            }
        }
        for (var c = 0u; c < 6u; c += 1u)
        {
            var q = 0.0;
            if (c < 4u)
            {
                q = state.quadrupole_charge0[c];
            }
            else
            {
                q = state.quadrupole_charge1[c - 4u];
            }
            terms[0] += kernel[transpose + 12u + c] * q;
            terms[4u + QMAP[c]] = kernel[pair + 12u + c] * state.charge_magnet.x;
        }
        for (var c = 0u; c < 6u; c += 1u)
        {
            var quad = 0.0;
            if (c < 4u)
            {
                quad = state.quadrupole_charge0[c];
            }
            else
            {
                quad = state.quadrupole_charge1[c - 4u];
            }
            for (var axis = 0u; axis < 3u; axis += 1u)
            {
                terms[1u + axis] += kernel[pair + 18u + axis * 6u + c] * quad;
                terms[4u + QMAP[c]] += kernel[transpose + 18u + axis * 6u + c] * state.dipole_charge[axis];
            }
            for (var b = 0u; b < 6u; b += 1u)
            {
                terms[4u + QMAP[b]] += kernel[pair + 36u + b * 6u + c] * quad;
            }
        }
        for (var c = 0u; c < 10u; c += 1u)
        {
            let adjusted = terms[c] - corrections[c];
            let updated = sums[c] + adjusted;
            corrections[c] = (updated - sums[c]) - adjusted;
            sums[c] = updated;
        }
    }
    var out_value = cpu_atom[target_atom];
    for (var c = 0u; c < 3u; c += 1u)
    {
        out_value.dipole_charge[c] += sums[1u + c] - corrections[1u + c];
    }
    for (var c = 0u; c < 4u; c += 1u)
    {
        out_value.quadrupole_charge0[c] += sums[4u + c] - corrections[4u + c];
    }
    for (var c = 0u; c < 2u; c += 1u)
    {
        out_value.quadrupole_charge1[c] += sums[8u + c] - corrections[8u + c];
    }
    scalar[target_atom] = sums[0] - corrections[0];
    potential[target_atom] = out_value;
}
