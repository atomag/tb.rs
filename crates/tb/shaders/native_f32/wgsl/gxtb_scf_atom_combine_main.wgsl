// Canonical source: crates/tb/shaders/native_f32/wgsl/gxtb_scf_atom_combine_main.wgsl
// wgsl/gxtb_scf_atom_combine_main.wgsl
struct PackParams {
    shell_count: u32,
    atom_count: u32,
    third_active: u32,
    spin_active: u32,
};

struct AtomPotential {
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> cpu_atom: array<AtomPotential>;
@group(0) @binding(2) var<storage, read> aes_dipole: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aes_quadrupole0: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> aes_quadrupole1: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> packed_atom: array<AtomPotential>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_scf_atom_combine_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let atom = gid.x;
    if (atom >= params.atom_count) {
        return;
    }
    let residual = cpu_atom[atom];
    packed_atom[atom] = AtomPotential(
        residual.dipole_charge + aes_dipole[atom],
        residual.dipole_magnet,
        residual.quadrupole_charge0 + aes_quadrupole0[atom],
        residual.quadrupole_charge1 + aes_quadrupole1[atom],
        residual.quadrupole_magnet0,
        residual.quadrupole_magnet1,
    );
}
