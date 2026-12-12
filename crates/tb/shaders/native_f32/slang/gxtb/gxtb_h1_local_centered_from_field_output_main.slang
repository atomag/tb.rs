typedef float FloatArray10[10];
// Released finite static-H1 local-origin writer consuming the resident atom field.

struct H1Params
{
    uint nao;
    uint atom_count;
    uint reserved0;
    uint reserved1;
};

[[vk::binding(0, 0)]] ConstantBuffer<H1Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<uint> ao_atoms;
[[vk::binding(2, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(3, 0)]] StructuredBuffer<float4> field;
[[vk::binding(4, 0)]] StructuredBuffer<float> overlap;
// The SCF integral plane already owns the same column-origin dipoles.
[[vk::binding(5, 0)]] StructuredBuffer<FloatArray10> integrals;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> directed_h1;

uint integrals_length()
{
    uint count, stride;
    integrals.GetDimensions(count, stride);
    return count;
}

float evaluate_directed_h1(uint row, uint col, uint row_atom, uint col_atom)
{
    let index = row * params.nao + col;
    let overlap_value = overlap[index];
    let integral = read_integral_record(index);
    let dipole_at_col = float3(integral[1], integral[2], integral[3]);
    let shift = positions[col_atom].xyz - positions[row_atom].xyz;
    let dipole_at_row = fma(shift, float3(overlap_value), dipole_at_col);
    return -0.5 * (dot(field[col_atom].xyz, dipole_at_col) + dot(field[row_atom].xyz, dipole_at_row));
}

bool has_integral_tile(uint row, uint col)
{
    let n = params.nao;
    if (integrals_length() == n * n)
    {
        return true;
    }
    let side = asuint(integrals[0][0]);
    let tile = (row >> 4u) * side + (col >> 4u);
    let start = asuint(integrals[1u + tile / 10u][tile % 10u]);
    return start != 0u;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_h1_local_centered_from_field_output_main(uint3 invocation : SV_DispatchThreadID)
{
    let col = invocation.x;
    let row = invocation.y;
    if (row >= params.nao || col >= params.nao)
    {
        return;
    }
    let row_atom = ao_atoms[row];
    let col_atom = ao_atoms[col];
    let index = row * params.nao + col;
    if (params.reserved0 != 0u)
    {
        if (!has_integral_tile(row, col) && !has_integral_tile(col, row))
        {
            return;
        }
        let d_rc = evaluate_directed_h1(row, col, row_atom, col_atom);
        let d_cr = evaluate_directed_h1(col, row, col_atom, row_atom);
        let sym_h1 = 0.5 * (d_rc + d_cr);
        directed_h1[index] = directed_h1[index] + sym_h1;
    }
    else
    {
        directed_h1[index] = evaluate_directed_h1(row, col, row_atom, col_atom);
    }
}

// Dense records retain their original layout. Sparse records have an opaque
// u32 tile directory followed by dense 16x16 local blocks, each with 10 floats.
FloatArray10 read_integral_record(uint index)
{
    let n = params.nao;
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
