// Periodic AES: geometry-static Ewald SD/DD/SQ and real-space DQ/QQ matrices.
// Mirrors electrostatics.rs::accumulate_periodic_ewald_potential_into.
// Self, reciprocal and surface terms belong to the supplied operator.
struct Params { atom_count:u32, r0:u32, r1:u32, r2:u32 };
struct AtomState {
    charge_magnet:vec4<f32>, dipole_charge:vec4<f32>, dipole_magnet:vec4<f32>,
    quadrupole_charge0:vec4<f32>, quadrupole_charge1:vec4<f32>,
    quadrupole_magnet0:vec4<f32>, quadrupole_magnet1:vec4<f32>,
};
struct AtomPotential {
    dipole_charge:vec4<f32>, dipole_magnet:vec4<f32>,
    quadrupole_charge0:vec4<f32>, quadrupole_charge1:vec4<f32>,
    quadrupole_magnet0:vec4<f32>, quadrupole_magnet1:vec4<f32>,
};
const QMAP:array<u32,6> = array<u32,6>(0u,1u,3u,2u,4u,5u);
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(2) var<storage,read> atoms:array<AtomState>;
@group(0) @binding(4) var<storage,read> kernel:array<f32>;
@group(0) @binding(5) var<storage,read> cpu_atom:array<AtomPotential>;
@group(0) @binding(6) var<storage,read_write> scalar:array<f32>;
@group(0) @binding(7) var<storage,read_write> potential:array<AtomPotential>;

@compute @workgroup_size(64)
fn gxtb_scf_periodic_atom_potential_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    let target_atom = gid.x;
    let n = params.atom_count;
    if target_atom >= n { return; }
    var sums:array<f32,10>;
    var corrections:array<f32,10>;
    for (var source=0u; source<n; source+=1u) {
        let pair=(target_atom*n+source)*72u;
        let transpose=(source*n+target_atom)*72u;
        let state=atoms[source];
        var terms:array<f32,10>;
        for (var axis=0u; axis<3u; axis+=1u) {
            terms[0]+=kernel[transpose+axis]*state.dipole_charge[axis];
            terms[1u+axis]=kernel[pair+axis]*state.charge_magnet.x;
            for (var b=0u; b<3u; b+=1u) {
                terms[1u+axis]+=kernel[pair+3u+axis*3u+b]*state.dipole_charge[b];
            }
        }
        for (var c=0u; c<6u; c+=1u) {
            var q=0.0;
            if c<4u { q=state.quadrupole_charge0[c]; }
            else { q=state.quadrupole_charge1[c-4u]; }
            terms[0]+=kernel[transpose+12u+c]*q;
            terms[4u+QMAP[c]]=kernel[pair+12u+c]*state.charge_magnet.x;
        }
        for(var c=0u;c<6u;c+=1u){
            var quad=0.0;if c<4u {quad=state.quadrupole_charge0[c];}else{quad=state.quadrupole_charge1[c-4u];}
            for(var axis=0u;axis<3u;axis+=1u){
                terms[1u+axis]+=kernel[pair+18u+axis*6u+c]*quad;
                terms[4u+QMAP[c]]+=kernel[transpose+18u+axis*6u+c]*state.dipole_charge[axis];
            }
            for(var b=0u;b<6u;b+=1u){terms[4u+QMAP[b]]+=kernel[pair+36u+b*6u+c]*quad;}
        }
        for (var c=0u; c<10u; c+=1u) {
            let adjusted=terms[c]-corrections[c];
            let updated=sums[c]+adjusted;
            corrections[c]=(updated-sums[c])-adjusted;
            sums[c]=updated;
        }
    }
    var out=cpu_atom[target_atom];
    for (var c=0u; c<3u; c+=1u) { out.dipole_charge[c]+=sums[1u+c]-corrections[1u+c]; }
    for (var c=0u; c<4u; c+=1u) { out.quadrupole_charge0[c]+=sums[4u+c]-corrections[4u+c]; }
    for (var c=0u; c<2u; c+=1u) { out.quadrupole_charge1[c]+=sums[8u+c]-corrections[8u+c]; }
    scalar[target_atom]=sums[0]-corrections[0];
    potential[target_atom]=out;
}
