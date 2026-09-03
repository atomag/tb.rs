// Canonical direct WGSL source: gxtb_resident_mulliken_main.wgsl
// Projects one or two logical-spin AO density matrices directly to the compact
// shell charge/magnetization and atomic multipole state consumed by g-xTB SCF.

struct MullikenParams {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
};

struct AoIntegral {
    overlap_and_pad: vec4<f32>,
    dipole: vec4<f32>,
    quadrupole0: vec4<f32>,
    quadrupole1: vec4<f32>,
};

struct AtomMullikenState {
    charge_magnet: vec4<f32>,
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: MullikenParams;
@group(0) @binding(1) var<storage, read> density0: array<f32>;
@group(0) @binding(2) var<storage, read> density1: array<f32>;
@group(0) @binding(3) var<storage, read> integrals: array<AoIntegral>;
@group(0) @binding(4) var<storage, read> ao_owners: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> reference_shell: array<f32>;
@group(0) @binding(6) var<storage, read> reference_atom: array<f32>;
@group(0) @binding(7) var<storage, read_write> shell_state: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> atom_state: array<AtomMullikenState>;

fn traceless_quadrupole(q0: vec4<f32>, q1: vec2<f32>) -> array<vec4<f32>, 2> {
    let half_trace = 0.5 * (q0.x + q0.y + q0.z);
    return array<vec4<f32>, 2>(
        vec4<f32>(1.5 * q0.x - half_trace, 1.5 * q0.y - half_trace,
                  1.5 * q0.z - half_trace, 1.5 * q0.w),
        vec4<f32>(1.5 * q1.x, 1.5 * q1.y, 0.0, 0.0),
    );
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_resident_mulliken_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let owner = gid.x;
    if owner < params.shell_count {
        var population0 = 0.0;
        var population1 = 0.0;
        for (var mu = 0u; mu < params.n; mu = mu + 1u) {
            if ao_owners[mu].x != owner { continue; }
            for (var nu = 0u; nu < params.n; nu = nu + 1u) {
                let overlap = integrals[nu * params.n + mu].overlap_and_pad.x;
                population0 = fma(density0[mu * params.n + nu], overlap, population0);
                if params.nspin == 2u {
                    population1 = fma(density1[mu * params.n + nu], overlap, population1);
                }
            }
        }
        let charge = reference_shell[owner] - population0 - population1;
        let magnet = select(0.0, -population0 + population1, params.nspin == 2u);
        shell_state[owner] = vec4<f32>(charge, magnet, 0.0, 0.0);
    }

    if owner < params.atom_count {
        var population0 = 0.0;
        var population1 = 0.0;
        var dipole0 = vec3<f32>(0.0);
        var dipole1 = vec3<f32>(0.0);
        var quadrupole00 = vec4<f32>(0.0);
        var quadrupole01 = vec2<f32>(0.0);
        var quadrupole10 = vec4<f32>(0.0);
        var quadrupole11 = vec2<f32>(0.0);
        for (var mu = 0u; mu < params.n; mu = mu + 1u) {
            if ao_owners[mu].y != owner { continue; }
            for (var nu = 0u; nu < params.n; nu = nu + 1u) {
                let integral = integrals[nu * params.n + mu];
                let p0 = density0[mu * params.n + nu];
                population0 = fma(p0, integral.overlap_and_pad.x, population0);
                dipole0 = dipole0 - p0 * integral.dipole.xyz;
                quadrupole00 = quadrupole00 - p0 * integral.quadrupole0;
                quadrupole01 = quadrupole01 - p0 * integral.quadrupole1.xy;
                if params.nspin == 2u {
                    let p1 = density1[mu * params.n + nu];
                    population1 = fma(p1, integral.overlap_and_pad.x, population1);
                    dipole1 = dipole1 - p1 * integral.dipole.xyz;
                    quadrupole10 = quadrupole10 - p1 * integral.quadrupole0;
                    quadrupole11 = quadrupole11 - p1 * integral.quadrupole1.xy;
                }
            }
        }
        let theta0 = traceless_quadrupole(quadrupole00, quadrupole01);
        let theta1 = traceless_quadrupole(quadrupole10, quadrupole11);
        let charge = reference_atom[owner] - population0 - population1;
        let magnet = select(0.0, -population0 + population1, params.nspin == 2u);
        atom_state[owner].charge_magnet = vec4<f32>(charge, magnet, 0.0, 0.0);
        atom_state[owner].dipole_charge = vec4<f32>(dipole0 + dipole1, 0.0);
        atom_state[owner].dipole_magnet = vec4<f32>(
            select(vec3<f32>(0.0), dipole0 - dipole1, params.nspin == 2u), 0.0);
        atom_state[owner].quadrupole_charge0 = theta0[0] + theta1[0];
        atom_state[owner].quadrupole_charge1 = theta0[1] + theta1[1];
        atom_state[owner].quadrupole_magnet0 = select(
            vec4<f32>(0.0), theta0[0] - theta1[0], params.nspin == 2u);
        atom_state[owner].quadrupole_magnet1 = select(
            vec4<f32>(0.0), theta0[1] - theta1[1], params.nspin == 2u);
    }
}
