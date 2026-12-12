typedef float FloatArray10[10];
// Exact dense form of the production shell-overlap and directed local-origin
// dipole/quadrupole Fock lowering. Unrestricted output uses the released
// charge/magnetization-to-alpha/beta boundary.

struct FockParams
{
    uint n;
    uint nspin;
    uint reserved0;
    uint reserved1;
};

struct DirectedIntegral
{
    float4 overlap_and_pad;
    float4 dipole;
    float4 quadrupole0;
    float4 quadrupole1;
};

struct AoOwner
{
    uint atom;
    uint shell;
    uint reserved0;
    uint reserved1;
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

[[vk::binding(0, 0)]] ConstantBuffer<FockParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> h0;
[[vk::binding(2, 0)]] StructuredBuffer<FloatArray10> integrals;
[[vk::binding(3, 0)]] StructuredBuffer<AoOwner> owners;
[[vk::binding(4, 0)]] StructuredBuffer<float4> shell_potential;
[[vk::binding(5, 0)]] StructuredBuffer<AtomPotential> atom_potential;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> alpha_output;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> beta_output;

uint integrals_length()
{
    uint count, stride;
    integrals.GetDimensions(count, stride);
    return count;
}

DirectedIntegral load_integral(uint index)
{
    let v = read_integral_record(index);
    return DirectedIntegral(float4(v[0], 0.0, 0.0, 0.0), float4(v[1], v[2], v[3], 0.0),
                            float4(v[4], v[5], v[6], v[7]), float4(v[8], v[9], 0.0, 0.0));
}

DirectedIntegral load_tile_integral(uint start, uint row, uint col)
{
    if (start == 0u)
    {
        return DirectedIntegral(float4(0.0), float4(0.0), float4(0.0), float4(0.0));
    }
    let v = integrals[start + (row & 15u) * 16u + (col & 15u)];
    return DirectedIntegral(float4(v[0], 0.0, 0.0, 0.0), float4(v[1], v[2], v[3], 0.0),
                            float4(v[4], v[5], v[6], v[7]), float4(v[8], v[9], 0.0, 0.0));
}

uint tile_start(uint row, uint col, uint side)
{
    let tile = (row >> 4u) * side + (col >> 4u);
    return asuint(integrals[1u + tile / 10u][tile % 10u]);
}

float quadrupole_dot(float4 q0, float4 q1, float4 p0, float4 p1)
{
    return dot(q0, p0) + dot(q1.xy, p1.xy);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_scf_fock_main(uint3 gid : SV_DispatchThreadID)
{
    let row = gid.y;
    let col = gid.x;
    if (row >= params.n || col >= params.n)
    {
        return;
    }
    let index = row * params.n + col;
    let reverse_index = col * params.n + row;
    DirectedIntegral direct = (DirectedIntegral)0;
    DirectedIntegral reverse = (DirectedIntegral)0;
    if (integrals_length() == params.n * params.n)
    {
        direct = load_integral(index);
        reverse = load_integral(reverse_index);
    }
    else
    {
        let side = asuint(integrals[0][0]);
        let direct_start = tile_start(row, col, side);
        let reverse_start = tile_start(col, row, side);
        if (direct_start == 0u && reverse_start == 0u)
        {
            let h0_value = h0[index];
            alpha_output[index] = h0_value;
            beta_output[index] = select(params.nspin != 1u, h0_value, 0.0);
            return;
        }
        direct = load_tile_integral(direct_start, row, col);
        reverse = load_tile_integral(reverse_start, col, row);
    }
    let row_owner = owners[row];
    let col_owner = owners[col];
    let row_potential = atom_potential[row_owner.atom];
    let col_potential = atom_potential[col_owner.atom];

    let shell_charge = 0.5 * direct.overlap_and_pad.x *
                       (shell_potential[row_owner.shell].x + shell_potential[col_owner.shell].x);
    let dipole_charge = 0.5 * (dot(direct.dipole.xyz, col_potential.dipole_charge.xyz) +
                               dot(reverse.dipole.xyz, row_potential.dipole_charge.xyz));
    let quadrupole_charge =
        0.5 * (quadrupole_dot(direct.quadrupole0, direct.quadrupole1, col_potential.quadrupole_charge0,
                              col_potential.quadrupole_charge1) +
               quadrupole_dot(reverse.quadrupole0, reverse.quadrupole1, row_potential.quadrupole_charge0,
                              row_potential.quadrupole_charge1));
    let charge = h0[index] - shell_charge - dipole_charge - quadrupole_charge;

    if (params.nspin == 1u)
    {
        alpha_output[index] = charge;
        beta_output[index] = 0.0;
        return;
    }

    let shell_magnet = 0.5 * direct.overlap_and_pad.x *
                       (shell_potential[row_owner.shell].y + shell_potential[col_owner.shell].y);
    let dipole_magnet = 0.5 * (dot(direct.dipole.xyz, col_potential.dipole_magnet.xyz) +
                               dot(reverse.dipole.xyz, row_potential.dipole_magnet.xyz));
    let quadrupole_magnet =
        0.5 * (quadrupole_dot(direct.quadrupole0, direct.quadrupole1, col_potential.quadrupole_magnet0,
                              col_potential.quadrupole_magnet1) +
               quadrupole_dot(reverse.quadrupole0, reverse.quadrupole1, row_potential.quadrupole_magnet0,
                              row_potential.quadrupole_magnet1));
    let magnet = -shell_magnet - dipole_magnet - quadrupole_magnet;
    alpha_output[index] = charge + magnet;
    beta_output[index] = charge - magnet;
}

// Dense records retain their original layout. Sparse records have an opaque
// u32 tile directory followed by dense 16x16 local blocks, each with 10 floats.
FloatArray10 read_integral_record(uint index)
{
    let n = params.n;
    if (integrals_length() == n * n)
    {
        return integrals[index];
    }
    let row = index / n;
    let col = index % n;
    let side = asuint(integrals[0][0]);
    let tile = (row >> 4u) * side + (col >> 4u);
    let start = asuint(integrals[1u + tile / 10u][tile % 10u]);
    if (start == 0u)
    {
        float zero[10] = {};
        return zero;
    }
    return integrals[start + (row & 15u) * 16u + (col & 15u)];
}
