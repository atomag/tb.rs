// Canonical direct WGSL source: gxtb_resident_mulliken_main.wgsl
// Projects one or two logical-spin AO density matrices directly to the compact
// shell charge/magnetization and atomic multipole state consumed by g-xTB SCF.

struct MullikenParams {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    rounding: vec4<u32>,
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

// Match the total-energy kernel's protected TwoSum. The uniform mask is zero.
// mulliken.f90::get_mulliken_shell_charges subtracts the population from n0;
// retain low parts until that cancellation, including product rounding errors.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.rounding.x);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

fn add_product(sum: vec2<f32>, p: f32, s: f32) -> vec2<f32> {
    let product = rounded(p * s);
    return add_ds(sum, vec2<f32>(product, fma(p, s, -product)));
}

// ref/tblite/src/tblite/wavefunction/mulliken.f90::get_mulliken_atomic_multipoles
// contracts the already-traceless integral directly. Convert native integral
// [xx,xy,xz,yy,yz,zz] to the Fortran [xx,xy,yy,xz,yz,zz] AES state once.
fn fortran_quadrupole(q0: vec4<f32>, q1: vec2<f32>) -> array<vec4<f32>, 2> {
    return array<vec4<f32>, 2>(
        vec4<f32>(q0.x, q0.y, q0.w, q0.z),
        vec4<f32>(q1.x, q1.y, 0.0, 0.0),
    );
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_resident_mulliken_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let owner = gid.x;
    if owner < params.shell_count {
        var population0 = vec2<f32>(0.0);
        var population1 = vec2<f32>(0.0);
        for (var mu = 0u; mu < params.n; mu = mu + 1u) {
            if ao_owners[mu].x != owner { continue; }
            for (var nu = 0u; nu < params.n; nu = nu + 1u) {
                let overlap = integrals[nu * params.n + mu].overlap_and_pad.x;
                population0 = add_product(population0, density0[mu * params.n + nu], overlap);
                if params.nspin == 2u {
                    population1 = add_product(population1, density1[mu * params.n + nu], overlap);
                }
            }
        }
        let charge = add_ds(vec2<f32>(reference_shell[owner], 0.0), -add_ds(population0, population1));
        let magnet = add_ds(-population0, population1);
        shell_state[owner] = vec4<f32>(charge.x + charge.y,
            select(0.0, magnet.x + magnet.y, params.nspin == 2u), 0.0, 0.0);
    }

    if owner < params.atom_count {
        var population0 = vec2<f32>(0.0);
        var population1 = vec2<f32>(0.0);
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
                population0 = add_product(population0, p0, integral.overlap_and_pad.x);
                dipole0 = dipole0 - p0 * integral.dipole.xyz;
                quadrupole00 = quadrupole00 - p0 * integral.quadrupole0;
                quadrupole01 = quadrupole01 - p0 * integral.quadrupole1.xy;
                if params.nspin == 2u {
                    let p1 = density1[mu * params.n + nu];
                    population1 = add_product(population1, p1, integral.overlap_and_pad.x);
                    dipole1 = dipole1 - p1 * integral.dipole.xyz;
                    quadrupole10 = quadrupole10 - p1 * integral.quadrupole0;
                    quadrupole11 = quadrupole11 - p1 * integral.quadrupole1.xy;
                }
            }
        }
        let theta0 = fortran_quadrupole(quadrupole00, quadrupole01);
        let theta1 = fortran_quadrupole(quadrupole10, quadrupole11);
        let charge = add_ds(vec2<f32>(reference_atom[owner], 0.0), -add_ds(population0, population1));
        let magnet = add_ds(-population0, population1);
        atom_state[owner].charge_magnet = vec4<f32>(charge.x + charge.y,
            select(0.0, magnet.x + magnet.y, params.nspin == 2u), 0.0, 0.0);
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
