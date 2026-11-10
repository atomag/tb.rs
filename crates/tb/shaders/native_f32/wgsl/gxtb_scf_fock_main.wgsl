// Canonical direct WGSL source: gxtb_scf_fock_main.wgsl
// Exact dense form of the production shell-overlap and directed local-origin
// dipole/quadrupole Fock lowering. Unrestricted output uses the released
// charge/magnetization-to-alpha/beta boundary.

struct FockParams {
    n: u32,
    nspin: u32,
    reserved0: u32,
    reserved1: u32,
};

struct DirectedIntegral {
    overlap_and_pad: vec4<f32>,
    dipole: vec4<f32>,
    quadrupole0: vec4<f32>,
    quadrupole1: vec4<f32>,
};

struct AoOwner {
    atom: u32,
    shell: u32,
    reserved0: u32,
    reserved1: u32,
};

struct AtomPotential {
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: FockParams;
@group(0) @binding(1) var<storage, read> h0: array<f32>;
@group(0) @binding(2) var<storage, read> integrals: array<array<f32, 10>>;
@group(0) @binding(3) var<storage, read> owners: array<AoOwner>;
@group(0) @binding(4) var<storage, read> shell_potential: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> atom_potential: array<AtomPotential>;
@group(0) @binding(6) var<storage, read_write> alpha_output: array<f32>;
@group(0) @binding(7) var<storage, read_write> beta_output: array<f32>;

fn load_integral(index: u32) -> DirectedIntegral {
    let v = read_integral_record(index);
    return DirectedIntegral(vec4<f32>(v[0], 0.0, 0.0, 0.0),
        vec4<f32>(v[1], v[2], v[3], 0.0), vec4<f32>(v[4], v[5], v[6], v[7]),
        vec4<f32>(v[8], v[9], 0.0, 0.0));
}

fn load_tile_integral(start: u32, row: u32, col: u32) -> DirectedIntegral {
    if start == 0u {
        return DirectedIntegral(
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0));
    }
    let v = integrals[start + (row & 15u) * 16u + (col & 15u)];
    return DirectedIntegral(vec4<f32>(v[0], 0.0, 0.0, 0.0),
        vec4<f32>(v[1], v[2], v[3], 0.0), vec4<f32>(v[4], v[5], v[6], v[7]),
        vec4<f32>(v[8], v[9], 0.0, 0.0));
}

fn tile_start(row: u32, col: u32, side: u32) -> u32 {
    let tile = (row >> 4u) * side + (col >> 4u);
    return bitcast<u32>(integrals[1u + tile / 10u][tile % 10u]);
}

fn quadrupole_dot(q0: vec4<f32>, q1: vec4<f32>, p0: vec4<f32>, p1: vec4<f32>) -> f32 {
    return dot(q0, p0) + dot(q1.xy, p1.xy);
}

@compute @workgroup_size(8, 8, 1)
fn gxtb_scf_fock_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if row >= params.n || col >= params.n {
        return;
    }
    let index = row * params.n + col;
    let reverse_index = col * params.n + row;
    var direct: DirectedIntegral;
    var reverse: DirectedIntegral;
    if arrayLength(&integrals) == params.n * params.n {
        direct = load_integral(index);
        reverse = load_integral(reverse_index);
    } else {
        let side = bitcast<u32>(integrals[0][0]);
        let direct_start = tile_start(row, col, side);
        let reverse_start = tile_start(col, row, side);
        if direct_start == 0u && reverse_start == 0u {
            let h0_value = h0[index];
            alpha_output[index] = h0_value;
            beta_output[index] = select(0.0, h0_value, params.nspin != 1u);
            return;
        }
        direct = load_tile_integral(direct_start, row, col);
        reverse = load_tile_integral(reverse_start, col, row);
    }
    let row_owner = owners[row];
    let col_owner = owners[col];
    let row_potential = atom_potential[row_owner.atom];
    let col_potential = atom_potential[col_owner.atom];

    let shell_charge = 0.5 * direct.overlap_and_pad.x
        * (shell_potential[row_owner.shell].x + shell_potential[col_owner.shell].x);
    let dipole_charge = 0.5 * (
        dot(direct.dipole.xyz, col_potential.dipole_charge.xyz)
        + dot(reverse.dipole.xyz, row_potential.dipole_charge.xyz));
    let quadrupole_charge = 0.5 * (
        quadrupole_dot(direct.quadrupole0, direct.quadrupole1,
            col_potential.quadrupole_charge0, col_potential.quadrupole_charge1)
        + quadrupole_dot(reverse.quadrupole0, reverse.quadrupole1,
            row_potential.quadrupole_charge0, row_potential.quadrupole_charge1));
    let charge = h0[index] - shell_charge - dipole_charge - quadrupole_charge;

    if params.nspin == 1u {
        alpha_output[index] = charge;
        beta_output[index] = 0.0;
        return;
    }

    let shell_magnet = 0.5 * direct.overlap_and_pad.x
        * (shell_potential[row_owner.shell].y + shell_potential[col_owner.shell].y);
    let dipole_magnet = 0.5 * (
        dot(direct.dipole.xyz, col_potential.dipole_magnet.xyz)
        + dot(reverse.dipole.xyz, row_potential.dipole_magnet.xyz));
    let quadrupole_magnet = 0.5 * (
        quadrupole_dot(direct.quadrupole0, direct.quadrupole1,
            col_potential.quadrupole_magnet0, col_potential.quadrupole_magnet1)
        + quadrupole_dot(reverse.quadrupole0, reverse.quadrupole1,
            row_potential.quadrupole_magnet0, row_potential.quadrupole_magnet1));
    let magnet = -shell_magnet - dipole_magnet - quadrupole_magnet;
    alpha_output[index] = charge + magnet;
    beta_output[index] = charge - magnet;
}

// Dense records retain their original layout. Sparse records have an opaque
// u32 tile directory followed by dense 16x16 local blocks, each with 10 floats.
fn read_integral_record(index: u32) -> array<f32, 10> {
    let n = params.n;
    if arrayLength(&integrals) == n*n { return integrals[index]; }
    let row = index/n;
    let col = index%n;
    let side = bitcast<u32>(integrals[0][0]);
    let tile = (row >> 4u)*side + (col >> 4u);
    let start = bitcast<u32>(integrals[1u+tile/10u][tile%10u]);
    if start == 0u { var zero: array<f32,10>; return zero; }
    return integrals[start + (row & 15u)*16u + (col & 15u)];
}
