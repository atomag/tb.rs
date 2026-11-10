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
@group(0) @binding(3) var<storage, read> integrals: array<array<f32, 10>>;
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

// One workgroup owns each shell/atom. Ten charge/multipole channels and
// two logical-spin twofold accumulators fit in 10 KiB of shared storage.
var<workgroup> work: array<vec4<f32>, 640>;
var<workgroup> owner_min: atomic<u32>;
var<workgroup> owner_max: atomic<u32>;

fn merge_spin(a:vec4<f32>, b:vec4<f32>) -> vec4<f32> {
    return vec4<f32>(add_ds(a.xy,b.xy),add_ds(a.zw,b.zw));
}
fn spin_product(sum:vec4<f32>, p0:f32, p1:f32, value:f32) -> vec4<f32> {
    var second=sum.zw;
    if params.nspin==2u { second=add_product(second,p1,value); }
    return vec4<f32>(add_product(sum.xy,p0,value),second);
}
fn moment(channel:u32) -> vec2<f32> {
    let value=work[channel*64u];
    let total=add_ds(value.xy,value.zw);
    let difference=add_ds(-value.xy,value.zw);
    return vec2<f32>(-(total.x+total.y),select(0.0,difference.x+difference.y,params.nspin==2u));
}

fn tile_start(row: u32, col: u32, side: u32) -> u32 {
    let tile = (row >> 4u) * side + (col >> 4u);
    return bitcast<u32>(integrals[1u + tile / 10u][tile % 10u]);
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_resident_mulliken_main(@builtin(workgroup_id) group:vec3<u32>,
    @builtin(local_invocation_index) lane:u32) {
    let owner=group.x;
    let is_dense = arrayLength(&integrals) == params.n * params.n;
    let side = select(bitcast<u32>(integrals[0][0]), 0u, is_dense);
    if owner<params.shell_count {
        if lane == 0u {
            atomicStore(&owner_min, params.n);
            atomicStore(&owner_max, 0u);
        }
        workgroupBarrier();
        var local_min = params.n;
        var local_max = 0u;
        for (var mu = lane; mu < params.n; mu += 64u) {
            if ao_owners[mu].x == owner {
                local_min = min(local_min, mu);
                local_max = max(local_max, mu + 1u);
            }
        }
        if local_min < local_max {
            atomicMin(&owner_min, local_min);
            atomicMax(&owner_max, local_max);
        }
        workgroupBarrier();
        let mu_start = atomicLoad(&owner_min);
        let mu_end = atomicLoad(&owner_max);

        var population=vec4<f32>(0.0);
        for (var mu=mu_start;mu<mu_end;mu+=1u) {
            if ao_owners[mu].x!=owner {continue;}
            for (var nu=lane;nu<params.n;nu+=64u) {
                let index=mu*params.n+nu;
                var value = 0.0;
                if is_dense {
                    value = integrals[nu*params.n+mu][0];
                } else {
                    let start = tile_start(nu, mu, side);
                    if start != 0u {
                        value = integrals[start + (nu & 15u)*16u + (mu & 15u)][0];
                    }
                }
                let p0 = select(0.0, density0[index], value != 0.0);
                let p1 = select(0.0, density1[index], value != 0.0 && params.nspin == 2u);
                population=spin_product(population,p0,p1,value);
            }
        }
        work[lane]=population;
        workgroupBarrier();
        for (var stride=32u;stride>0u;stride/=2u) {
            if lane<stride {work[lane]=merge_spin(work[lane],work[lane+stride]);}
            workgroupBarrier();
        }
        if lane==0u {
            let value=work[0];
            let charge=add_ds(vec2<f32>(reference_shell[owner],0.0),-add_ds(value.xy,value.zw));
            let magnet=add_ds(-value.xy,value.zw);
            shell_state[owner]=vec4<f32>(charge.x+charge.y,
                select(0.0,magnet.x+magnet.y,params.nspin==2u),0.0,0.0);
        }
    }
    workgroupBarrier();
    if owner>=params.atom_count {return;}
    if lane == 0u {
        atomicStore(&owner_min, params.n);
        atomicStore(&owner_max, 0u);
    }
    workgroupBarrier();
    var atom_min = params.n;
    var atom_max = 0u;
    for (var mu = lane; mu < params.n; mu += 64u) {
        if ao_owners[mu].y == owner {
            atom_min = min(atom_min, mu);
            atom_max = max(atom_max, mu + 1u);
        }
    }
    if atom_min < atom_max {
        atomicMin(&owner_min, atom_min);
        atomicMax(&owner_max, atom_max);
    }
    workgroupBarrier();
    let atom_mu_start = atomicLoad(&owner_min);
    let atom_mu_end = atomicLoad(&owner_max);

    var sums:array<vec4<f32>,10>;
    for (var mu=atom_mu_start;mu<atom_mu_end;mu+=1u) {
        if ao_owners[mu].y!=owner {continue;}
        for (var nu=lane;nu<params.n;nu+=64u) {
            var values: array<f32, 10>;
            var has_tile = true;
            if is_dense {
                values = integrals[nu*params.n+mu];
            } else {
                let start = tile_start(nu, mu, side);
                if start == 0u {
                    has_tile = false;
                } else {
                    values = integrals[start + (nu & 15u)*16u + (mu & 15u)];
                }
            }
            let p0 = select(0.0, density0[mu*params.n+nu], has_tile);
            let p1 = select(0.0, density1[mu*params.n+nu], has_tile && params.nspin == 2u);
            for (var c=0u;c<10u;c+=1u) {sums[c]=spin_product(sums[c],p0,p1,values[c]);}
        }
    }
    for (var c=0u;c<10u;c+=1u) {work[c*64u+lane]=sums[c];}
    workgroupBarrier();
    for (var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {
            for (var c=0u;c<10u;c+=1u) {
                let index=c*64u+lane;
                work[index]=merge_spin(work[index],work[index+stride]);
            }
        }
        workgroupBarrier();
    }
    if lane==0u {
        let value=work[0];
        let charge=add_ds(vec2<f32>(reference_atom[owner],0.0),-add_ds(value.xy,value.zw));
        let magnet=add_ds(-value.xy,value.zw);
        var out:AtomMullikenState;
        out.charge_magnet=vec4<f32>(charge.x+charge.y,
            select(0.0,magnet.x+magnet.y,params.nspin==2u),0.0,0.0);
        var qc0=vec4<f32>(0.0);var qc1=vec2<f32>(0.0);
        var qm0=vec4<f32>(0.0);var qm1=vec2<f32>(0.0);
        for (var c=1u;c<10u;c+=1u) {
            let m=moment(c);
            if c<4u {out.dipole_charge[c-1u]=m.x;out.dipole_magnet[c-1u]=m.y;}
            else if c<8u {qc0[c-4u]=m.x;qm0[c-4u]=m.y;}
            else {qc1[c-8u]=m.x;qm1[c-8u]=m.y;}
        }
        let theta=fortran_quadrupole(qc0,qc1);
        let spin_theta=fortran_quadrupole(qm0,qm1);
        out.quadrupole_charge0=theta[0];out.quadrupole_charge1=theta[1];
        out.quadrupole_magnet0=spin_theta[0];out.quadrupole_magnet1=spin_theta[1];
        atom_state[owner]=out;
    }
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
