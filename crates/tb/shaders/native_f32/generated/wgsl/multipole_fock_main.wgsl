// Generated from Slang source `electronic.slang`, entry `multipole_fock_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ElectronicParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) potentialCount_0 : u32,
    @align(4) elementCount_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : ElectronicParams_std140_0;
@binding(3) @group(0) var<storage, read> aoToAtom_0 : array<u32>;

struct AoIntegral_std430_0
{
    @align(16) overlapAndPad_0 : vec4<f32>,
    @align(16) dipole_0 : vec4<f32>,
    @align(16) quadrupole0_0 : vec4<f32>,
    @align(16) quadrupole1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> aoIntegrals_0 : array<AoIntegral_std430_0>;

struct AtomPotential_std430_0
{
    @align(16) scalarAndPad_0 : vec4<f32>,
    @align(16) dipole_1 : vec4<f32>,
    @align(16) quadrupole0_1 : vec4<f32>,
    @align(16) quadrupole1_1 : vec4<f32>,
};

@binding(9) @group(0) var<storage, read> atomPotentials_0 : array<AtomPotential_std430_0>;

@binding(16) @group(0) var<storage, read_write> fockOutput_0 : array<f32>;

@binding(8) @group(0) var<storage, read> h0_0 : array<f32>;

@compute
@workgroup_size(8, 8, 1)
fn multipole_fock_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var row_0 : u32 = dispatchThreadID_0.y;
    var col_0 : u32 = dispatchThreadID_0.x;
    var _S1 : bool;
    if(row_0 >= (params_0.n_0))
    {
        _S1 = true;
    }
    else
    {
        _S1 = col_0 >= (params_0.n_0);
    }
    if(_S1)
    {
        return;
    }
    var index_0 : u32 = row_0 * params_0.n_0 + col_0;
    var integral_0 : AoIntegral_std430_0 = aoIntegrals_0[index_0];
    var potentialRow_0 : AtomPotential_std430_0 = atomPotentials_0[aoToAtom_0[row_0]];
    var potentialCol_0 : AtomPotential_std430_0 = atomPotentials_0[aoToAtom_0[col_0]];
    fockOutput_0[index_0] = h0_0[index_0] + 0.5f * (integral_0.overlapAndPad_0.x * (potentialRow_0.scalarAndPad_0.x + potentialCol_0.scalarAndPad_0.x) + dot(integral_0.dipole_0.xyz, potentialRow_0.dipole_1.xyz + potentialCol_0.dipole_1.xyz) + dot(integral_0.quadrupole0_0, potentialRow_0.quadrupole0_1 + potentialCol_0.quadrupole0_1) + dot(integral_0.quadrupole1_0.xy, potentialRow_0.quadrupole1_1.xy + potentialCol_0.quadrupole1_1.xy));
    return;
}
