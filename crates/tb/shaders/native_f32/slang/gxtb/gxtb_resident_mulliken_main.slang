typedef float4 Float4Array2[2];
typedef float FloatArray10[10];
// Projects one or two logical-spin AO density matrices directly to the compact
// shell charge/magnetization and atomic multipole state consumed by g-xTB SCF.

struct MullikenParams
{
    uint n;
    uint shell_count;
    uint atom_count;
    uint nspin;
    uint4 rounding;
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

[[vk::binding(0, 0)]] ConstantBuffer<MullikenParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> density0;
[[vk::binding(2, 0)]] StructuredBuffer<float> density1;
[[vk::binding(3, 0)]] StructuredBuffer<FloatArray10> integrals;
[[vk::binding(4, 0)]] StructuredBuffer<uint2> ao_owners;
[[vk::binding(5, 0)]] StructuredBuffer<float> reference_shell;
[[vk::binding(6, 0)]] StructuredBuffer<float> reference_atom;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> shell_state;
[[vk::binding(8, 0)]] RWStructuredBuffer<AtomMullikenState> atom_state;

uint integrals_length()
{
    uint count, stride;
    integrals.GetDimensions(count, stride);
    return count;
}

// Match the total-energy kernel's protected TwoSum. The uniform mask is zero.
// mulliken.f90::get_mulliken_shell_charges subtracts the population from n0;
// retain low parts until that cancellation, including product rounding errors.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.rounding.x);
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

float2 add_product(float2 sum, float p, float s)
{
    let product = rounded(p * s);
    return add_ds(sum, float2(product, fma(p, s, -product)));
}

// ref/tblite/src/tblite/wavefunction/mulliken.f90::get_mulliken_atomic_multipoles
// contracts the already-traceless integral directly. Convert native integral
// [xx,xy,xz,yy,yz,zz] to the Fortran [xx,xy,yy,xz,yz,zz] AES state once.
Float4Array2 fortran_quadrupole(float4 q0, float2 q1)
{
    return Float4Array2(float4(q0.x, q0.y, q0.w, q0.z), float4(q1.x, q1.y, 0.0, 0.0));
}

// One workgroup owns each shell/atom. Ten charge/multipole channels and
// two logical-spin twofold accumulators fit in 10 KiB of shared storage.
groupshared float4 work[640];
groupshared Atomic<uint> owner_min;
groupshared Atomic<uint> owner_max;

float4 merge_spin(float4 a, float4 b)
{
    return float4(add_ds(a.xy, b.xy), add_ds(a.zw, b.zw));
}

float4 spin_product(float4 sum, float p0, float p1, float value)
{
    var second = sum.zw;
    if (params.nspin == 2u)
    {
        second = add_product(second, p1, value);
    }
    return float4(add_product(sum.xy, p0, value), second);
}

float2 moment(uint channel)
{
    let value = work[channel * 64u];
    let total = add_ds(value.xy, value.zw);
    let difference = add_ds(-value.xy, value.zw);
    return float2(-(total.x + total.y), select(params.nspin == 2u, difference.x + difference.y, 0.0));
}

uint tile_start(uint row, uint col, uint side)
{
    let tile = (row >> 4u) * side + (col >> 4u);
    return asuint(integrals[1u + tile / 10u][tile % 10u]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_resident_mulliken_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let owner = group.x;
    let is_dense = integrals_length() == params.n * params.n;
    let side = select(is_dense, 0u, asuint(integrals[0][0]));
    if (owner < params.shell_count)
    {
        if (lane == 0u)
        {
            owner_min.store(params.n);
            owner_max.store(0u);
        }
        GroupMemoryBarrierWithGroupSync();
        var local_min = params.n;
        var local_max = 0u;
        for (var mu = lane; mu < params.n; mu += 64u)
        {
            if (ao_owners[mu].x == owner)
            {
                local_min = min(local_min, mu);
                local_max = max(local_max, mu + 1u);
            }
        }
        if (local_min < local_max)
        {
            owner_min.min(local_min);
            owner_max.max(local_max);
        }
        GroupMemoryBarrierWithGroupSync();
        let mu_start = owner_min.load();
        let mu_end = owner_max.load();

        var population = float4(0.0);
        for (var mu = mu_start; mu < mu_end; mu += 1u)
        {
            if (ao_owners[mu].x != owner)
            {
                continue;
            }
            for (var nu = lane; nu < params.n; nu += 64u)
            {
                let index = mu * params.n + nu;
                var value = 0.0;
                if (is_dense)
                {
                    value = integrals[nu * params.n + mu][0];
                }
                else
                {
                    let start = tile_start(nu, mu, side);
                    if (start != 0u)
                    {
                        value = integrals[start + (nu & 15u) * 16u + (mu & 15u)][0];
                    }
                }
                let p0 = select(value != 0.0, density0[index], 0.0);
                let p1 = select(value != 0.0 && params.nspin == 2u, density1[index], 0.0);
                population = spin_product(population, p0, p1, value);
            }
        }
        work[lane] = population;
        GroupMemoryBarrierWithGroupSync();
        for (var stride = 32u; stride > 0u; stride /= 2u)
        {
            if (lane < stride)
            {
                work[lane] = merge_spin(work[lane], work[lane + stride]);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u)
        {
            let value = work[0];
            let charge = add_ds(float2(reference_shell[owner], 0.0), -add_ds(value.xy, value.zw));
            let magnet = add_ds(-value.xy, value.zw);
            shell_state[owner] =
                float4(charge.x + charge.y, select(params.nspin == 2u, magnet.x + magnet.y, 0.0), 0.0, 0.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (owner >= params.atom_count)
    {
        return;
    }
    if (lane == 0u)
    {
        owner_min.store(params.n);
        owner_max.store(0u);
    }
    GroupMemoryBarrierWithGroupSync();
    var atom_min = params.n;
    var atom_max = 0u;
    for (var mu = lane; mu < params.n; mu += 64u)
    {
        if (ao_owners[mu].y == owner)
        {
            atom_min = min(atom_min, mu);
            atom_max = max(atom_max, mu + 1u);
        }
    }
    if (atom_min < atom_max)
    {
        owner_min.min(atom_min);
        owner_max.max(atom_max);
    }
    GroupMemoryBarrierWithGroupSync();
    let atom_mu_start = owner_min.load();
    let atom_mu_end = owner_max.load();

    float4 sums[10] = {};
    for (var mu = atom_mu_start; mu < atom_mu_end; mu += 1u)
    {
        if (ao_owners[mu].y != owner)
        {
            continue;
        }
        for (var nu = lane; nu < params.n; nu += 64u)
        {
            float values[10] = {};
            var has_tile = true;
            if (is_dense)
            {
                values = integrals[nu * params.n + mu];
            }
            else
            {
                let start = tile_start(nu, mu, side);
                if (start == 0u)
                {
                    has_tile = false;
                }
                else
                {
                    values = integrals[start + (nu & 15u) * 16u + (mu & 15u)];
                }
            }
            let p0 = select(has_tile, density0[mu * params.n + nu], 0.0);
            let p1 = select(has_tile && params.nspin == 2u, density1[mu * params.n + nu], 0.0);
            for (var c = 0u; c < 10u; c += 1u)
            {
                sums[c] = spin_product(sums[c], p0, p1, values[c]);
            }
        }
    }
    for (var c = 0u; c < 10u; c += 1u)
    {
        work[c * 64u + lane] = sums[c];
    }
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            for (var c = 0u; c < 10u; c += 1u)
            {
                let index = c * 64u + lane;
                work[index] = merge_spin(work[index], work[index + stride]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let value = work[0];
        let charge = add_ds(float2(reference_atom[owner], 0.0), -add_ds(value.xy, value.zw));
        let magnet = add_ds(-value.xy, value.zw);
        AtomMullikenState out_value = (AtomMullikenState)0;
        out_value.charge_magnet =
            float4(charge.x + charge.y, select(params.nspin == 2u, magnet.x + magnet.y, 0.0), 0.0, 0.0);
        var qc0 = float4(0.0);
        var qc1 = float2(0.0);
        var qm0 = float4(0.0);
        var qm1 = float2(0.0);
        for (var c = 1u; c < 10u; c += 1u)
        {
            let m = moment(c);
            if (c < 4u)
            {
                out_value.dipole_charge[c - 1u] = m.x;
                out_value.dipole_magnet[c - 1u] = m.y;
            }
            else if (c < 8u)
            {
                qc0[c - 4u] = m.x;
                qm0[c - 4u] = m.y;
            }
            else
            {
                qc1[c - 8u] = m.x;
                qm1[c - 8u] = m.y;
            }
        }
        let theta = fortran_quadrupole(qc0, qc1);
        let spin_theta = fortran_quadrupole(qm0, qm1);
        out_value.quadrupole_charge0 = theta[0];
        out_value.quadrupole_charge1 = theta[1];
        out_value.quadrupole_magnet0 = spin_theta[0];
        out_value.quadrupole_magnet1 = spin_theta[1];
        atom_state[owner] = out_value;
    }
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
