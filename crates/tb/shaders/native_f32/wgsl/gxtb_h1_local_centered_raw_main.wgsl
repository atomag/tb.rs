// Canonical direct WGSL source: gxtb_h1_local_centered_raw_main.wgsl
// Separately named released-binary g-xTB static H1 boundary. This operation is
// absent from rendered SI Eq. 64 and is not paper theory.
// H[row,col] -= 0.5 * (F_col . D_col + F_row . D_row),
// D_row = D_col + (R_col - R_row) * S.

struct H1Params {
    nao: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
};

struct AtomRecord {
    position: vec4<f32>,
    field: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: H1Params;
@group(0) @binding(1) var<storage, read> ao_atoms: array<u32>;
@group(0) @binding(2) var<storage, read> atoms: array<AtomRecord>;
@group(0) @binding(3) var<storage, read> overlap: array<f32>;
@group(0) @binding(4) var<storage, read> dipole_col: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> directed_h1: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn gxtb_h1_local_centered_raw_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let col = invocation.x;
    let row = invocation.y;
    if row >= params.nao || col >= params.nao {
        return;
    }
    let row_atom = ao_atoms[row];
    let col_atom = ao_atoms[col];
    let row_record = atoms[row_atom];
    let col_record = atoms[col_atom];
    let index = row * params.nao + col;
    let overlap_value = overlap[index];
    let dipole_at_col = dipole_col[index].xyz;
    let shift = col_record.position.xyz - row_record.position.xyz;
    let dipole_at_row = fma(shift, vec3<f32>(overlap_value), dipole_at_col);
    directed_h1[index] = -0.5 * (
        dot(col_record.field.xyz, dipole_at_col)
        + dot(row_record.field.xyz, dipole_at_row)
    );
}
