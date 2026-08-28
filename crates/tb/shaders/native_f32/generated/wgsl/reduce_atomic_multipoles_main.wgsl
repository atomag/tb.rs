// Generated from Slang source `electronic.slang`, entry `reduce_atomic_multipoles_main`.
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

struct AoMultipole_std430_0
{
    @align(16) populationAndPad_0 : vec4<f32>,
    @align(16) dipole_0 : vec4<f32>,
    @align(16) quadrupole0_0 : vec4<f32>,
    @align(16) quadrupole1_0 : vec4<f32>,
};

@binding(13) @group(0) var<storage, read_write> aoMultipoles_0 : array<AoMultipole_std430_0>;

@binding(4) @group(0) var<storage, read> referenceCharge_0 : array<f32>;

struct AtomicMultipole_std430_0
{
    @align(16) chargeAndPad_0 : vec4<f32>,
    @align(16) dipole_1 : vec4<f32>,
    @align(16) quadrupole0_1 : vec4<f32>,
    @align(16) quadrupole1_1 : vec4<f32>,
};

@binding(14) @group(0) var<storage, read_write> atomicMultipoles_0 : array<AtomicMultipole_std430_0>;

struct AtomicMultipole_0
{
     chargeAndPad_0 : vec4<f32>,
     dipole_1 : vec4<f32>,
     quadrupole0_1 : vec4<f32>,
     quadrupole1_1 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn reduce_atomic_multipoles_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var atom_0 : u32 = dispatchThreadID_0.x;
    if(atom_0 >= (params_0.atomCount_0))
    {
        return;
    }
    var _S1 : vec4<f32> = vec4<f32>(0.0f);
    var ao_0 : u32 = u32(0);
    var population_0 : f32 = 0.0f;
    var dipole_2 : vec4<f32> = _S1;
    var quadrupole0_2 : vec4<f32> = _S1;
    var quadrupole1_2 : vec4<f32> = _S1;
    for(;;)
    {
        if(ao_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        if(aoToAtom_0[ao_0] == atom_0)
        {
            var dipole_3 : vec4<f32> = dipole_2 + aoMultipoles_0[ao_0].dipole_0;
            var quadrupole0_3 : vec4<f32> = quadrupole0_2 + aoMultipoles_0[ao_0].quadrupole0_0;
            var quadrupole1_3 : vec4<f32> = quadrupole1_2 + aoMultipoles_0[ao_0].quadrupole1_0;
            population_0 = population_0 + aoMultipoles_0[ao_0].populationAndPad_0.x;
            dipole_2 = dipole_3;
            quadrupole0_2 = quadrupole0_3;
            quadrupole1_2 = quadrupole1_3;
        }
        ao_0 = ao_0 + u32(1);
    }
    var result_0 : AtomicMultipole_0;
    result_0.chargeAndPad_0 = vec4<f32>(referenceCharge_0[atom_0] - population_0, 0.0f, 0.0f, 0.0f);
    result_0.dipole_1 = dipole_2;
    result_0.quadrupole0_1 = quadrupole0_2;
    result_0.quadrupole1_1 = quadrupole1_2;
    atomicMultipoles_0[atom_0].chargeAndPad_0 = result_0.chargeAndPad_0;
    atomicMultipoles_0[atom_0].dipole_1 = result_0.dipole_1;
    atomicMultipoles_0[atom_0].quadrupole0_1 = result_0.quadrupole0_1;
    atomicMultipoles_0[atom_0].quadrupole1_1 = result_0.quadrupole1_1;
    return;
}
