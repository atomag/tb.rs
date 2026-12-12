// Generated from Slang source `gxtb_resident_scf_handoff_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(0) @group(0) var<storage, read> complete_fock_0 : array<f32>;

@binding(1) @group(0) var<storage, read_write> current_fock_0 : array<f32>;

@binding(5) @group(0) var<storage, read> complete_fock_beta_0 : array<f32>;

@binding(3) @group(0) var<storage, read_write> external_status_0 : array<u32>;

@binding(4) @group(0) var<storage, read> orthogonalizer_status_0 : array<u32>;

@binding(2) @group(0) var<storage, read> spectral_state_0 : array<u32>;

@binding(6) @group(0) var<storage, read> spectral_state_beta_0 : array<u32>;

fn complete_fock_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&complete_fock_0), 4);
    return _S1.x;
}

fn current_fock_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&current_fock_0), 4);
    return _S2.x;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_resident_scf_handoff_main( _S3 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S4 : u32 = gid_0.y * _S3.grid_0.x * u32(64) + gid_0.x;
    var _S5 : u32 = complete_fock_length_0();
    var _S6 : u32 = current_fock_length_0();
    if(_S5 == (u32(2) * _S6))
    {
        if(_S4 < _S6)
        {
            current_fock_0[_S4] = complete_fock_0[_S6 + _S4];
        }
        return;
    }
    if(_S4 < _S5)
    {
        current_fock_0[_S4] = complete_fock_0[_S4];
        if(_S6 >= (u32(2) * _S5))
        {
            current_fock_0[_S5 + _S4] = complete_fock_beta_0[_S4];
        }
    }
    if(_S4 == u32(0))
    {
        external_status_0[i32(0)] = orthogonalizer_status_0[i32(0)];
        var _S7 : u32 = spectral_state_0[i32(0)];
        external_status_0[i32(2)] = select(_S7, spectral_state_beta_0[i32(0)], _S7 == u32(0));
        external_status_0[i32(3)] = (spectral_state_0[i32(1)] | (spectral_state_beta_0[i32(1)]));
    }
    return;
}
