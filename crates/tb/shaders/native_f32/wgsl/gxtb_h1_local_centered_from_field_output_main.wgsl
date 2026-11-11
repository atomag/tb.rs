// Canonical direct WGSL source: gxtb_h1_local_centered_from_field_output_main.wgsl
// Released finite static-H1 local-origin writer consuming the resident atom field.

struct H1Params {
    nao: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<uniform> params: H1Params;
@group(0) @binding(1) var<storage, read> ao_atoms: array<u32>;
@group(0) @binding(2) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> field: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> overlap: array<f32>;
// The SCF integral plane already owns the same column-origin dipoles.
@group(0) @binding(5) var<storage, read> integrals: array<array<f32, 10>>;
@group(0) @binding(6) var<storage, read_write> directed_h1: array<f32>;

fn evaluate_directed_h1(row: u32, col: u32, row_atom: u32, col_atom: u32) -> f32 {
    let index = row * params.nao + col;
    let overlap_value = overlap[index];
    let integral = read_integral_record(index);
    let dipole_at_col = vec3<f32>(integral[1], integral[2], integral[3]);
    let shift = positions[col_atom].xyz - positions[row_atom].xyz;
    let dipole_at_row = fma(shift, vec3<f32>(overlap_value), dipole_at_col);
    return -0.5 * (
        dot(field[col_atom].xyz, dipole_at_col)
        + dot(field[row_atom].xyz, dipole_at_row)
    );
}

fn has_integral_tile(row: u32, col: u32) -> bool {
    let n = params.nao;
    if arrayLength(&integrals) == n * n {
        return true;
    }
    let side = bitcast<u32>(integrals[0][0]);
    let tile = (row >> 4u) * side + (col >> 4u);
    let start = bitcast<u32>(integrals[1u + tile / 10u][tile % 10u]);
    return start != 0u;
}

@compute @workgroup_size(8, 8, 1)
fn gxtb_h1_local_centered_from_field_output_main(
    @builtin(global_invocation_id) invocation: vec3<u32>,
) {
    let col = invocation.x;
    let row = invocation.y;
    if row >= params.nao || col >= params.nao {
        return;
    }
    let row_atom = ao_atoms[row];
    let col_atom = ao_atoms[col];
    let index = row * params.nao + col;
    if params.reserved0 != 0u {
        if !has_integral_tile(row, col) && !has_integral_tile(col, row) {
            return;
        }
        let d_rc = evaluate_directed_h1(row, col, row_atom, col_atom);
        let d_cr = evaluate_directed_h1(col, row, col_atom, row_atom);
        let sym_h1 = 0.5 * (d_rc + d_cr);
        directed_h1[index] = directed_h1[index] + sym_h1;
    } else {
        directed_h1[index] = evaluate_directed_h1(row, col, row_atom, col_atom);
    }
}

// Dense records retain their original layout. Sparse records have an opaque
// u32 tile directory followed by dense 16x16 local blocks, each with 10 floats.
fn read_integral_record(index: u32) -> array<f32, 10> {
    let n = params.nao;
    if arrayLength(&integrals) == n*n { return integrals[index]; }
    let row = index/n;
    let col = index%n;
    let side = bitcast<u32>(integrals[0][0]);
    let tile = (row >> 4u)*side + (col >> 4u);
    let start = bitcast<u32>(integrals[1u+tile/10u][tile%10u]);
    if start == 0u { var zero: array<f32,10>; return zero; }
    return integrals[start + (row & 15u)*16u + (col & 15u)];
}
