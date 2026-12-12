// Generated from Slang source `gxtb_scf_fock_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct FockParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) nspin_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : FockParams_std140_0;
@binding(2) @group(0) var<storage, read> integrals_0 : array<array<f32, i32(10)>>;

@binding(1) @group(0) var<storage, read> h0_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> alpha_output_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> beta_output_0 : array<f32>;

struct AoOwner_std430_0
{
    @align(4) atom_0 : u32,
    @align(4) shell_0 : u32,
    @align(4) reserved0_1 : u32,
    @align(4) reserved1_1 : u32,
};

@binding(3) @group(0) var<storage, read> owners_0 : array<AoOwner_std430_0>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_0 : vec4<f32>,
    @align(16) dipole_magnet_0 : vec4<f32>,
    @align(16) quadrupole_charge0_0 : vec4<f32>,
    @align(16) quadrupole_charge1_0 : vec4<f32>,
    @align(16) quadrupole_magnet0_0 : vec4<f32>,
    @align(16) quadrupole_magnet1_0 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> atom_potential_0 : array<AtomPotential_std430_0>;

@binding(4) @group(0) var<storage, read> shell_potential_0 : array<vec4<f32>>;

fn integrals_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&integrals_0), 40);
    return _S1.x;
}

fn read_integral_record_0( index_0 : u32,  _S2 : ptr<function, array<f32, i32(10)>>)
{
    var _S3 : u32 = params_0.n_0;
    if((integrals_length_0()) == (params_0.n_0 * params_0.n_0))
    {
        (*_S2) = integrals_0[index_0];
        return;
    }
    var _S4 : u32 = index_0 / _S3;
    var _S5 : u32 = index_0 % _S3;
    var _S6 : u32 = ((_S4 >> (u32(4)))) * (bitcast<u32>((integrals_0[i32(0)][i32(0)]))) + ((_S5 >> (u32(4))));
    var _S7 : u32 = (bitcast<u32>((integrals_0[u32(1) + _S6 / u32(10)][_S6 % u32(10)])));
    if(_S7 == u32(0))
    {
        (*_S2)[i32(0)] = 0.0f;
        (*_S2)[i32(1)] = 0.0f;
        (*_S2)[i32(2)] = 0.0f;
        (*_S2)[i32(3)] = 0.0f;
        (*_S2)[i32(4)] = 0.0f;
        (*_S2)[i32(5)] = 0.0f;
        (*_S2)[i32(6)] = 0.0f;
        (*_S2)[i32(7)] = 0.0f;
        (*_S2)[i32(8)] = 0.0f;
        (*_S2)[i32(9)] = 0.0f;
        return;
    }
    (*_S2) = integrals_0[_S7 + ((_S4 & (u32(15)))) * u32(16) + ((_S5 & (u32(15))))];
    return;
}

struct DirectedIntegral_0
{
     overlap_and_pad_0 : vec4<f32>,
     dipole_0 : vec4<f32>,
     quadrupole0_0 : vec4<f32>,
     quadrupole1_0 : vec4<f32>,
};

fn DirectedIntegral_x24init_0( overlap_and_pad_1 : vec4<f32>,  dipole_1 : vec4<f32>,  quadrupole0_1 : vec4<f32>,  quadrupole1_1 : vec4<f32>) -> DirectedIntegral_0
{
    var _S8 : DirectedIntegral_0;
    _S8.overlap_and_pad_0 = overlap_and_pad_1;
    _S8.dipole_0 = dipole_1;
    _S8.quadrupole0_0 = quadrupole0_1;
    _S8.quadrupole1_0 = quadrupole1_1;
    return _S8;
}

fn load_integral_0( index_1 : u32) -> DirectedIntegral_0
{
    var _S9 : array<f32, i32(10)>;
    read_integral_record_0(index_1, &(_S9));
    return DirectedIntegral_x24init_0(vec4<f32>(_S9[i32(0)], 0.0f, 0.0f, 0.0f), vec4<f32>(_S9[i32(1)], _S9[i32(2)], _S9[i32(3)], 0.0f), vec4<f32>(_S9[i32(4)], _S9[i32(5)], _S9[i32(6)], _S9[i32(7)]), vec4<f32>(_S9[i32(8)], _S9[i32(9)], 0.0f, 0.0f));
}

fn tile_start_0( row_0 : u32,  col_0 : u32,  side_0 : u32) -> u32
{
    var _S10 : u32 = ((row_0 >> (u32(4)))) * side_0 + ((col_0 >> (u32(4))));
    return (bitcast<u32>((integrals_0[u32(1) + _S10 / u32(10)][_S10 % u32(10)])));
}

fn load_tile_integral_0( start_0 : u32,  row_1 : u32,  col_1 : u32) -> DirectedIntegral_0
{
    if(start_0 == u32(0))
    {
        var _S11 : vec4<f32> = vec4<f32>(0.0f);
        return DirectedIntegral_x24init_0(_S11, _S11, _S11, _S11);
    }
    return DirectedIntegral_x24init_0(vec4<f32>(integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(0)], 0.0f, 0.0f, 0.0f), vec4<f32>(integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(1)], integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(2)], integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(3)], 0.0f), vec4<f32>(integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(4)], integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(5)], integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(6)], integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(7)]), vec4<f32>(integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(8)], integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))][i32(9)], 0.0f, 0.0f));
}

fn quadrupole_dot_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  p0_0 : vec4<f32>,  p1_0 : vec4<f32>) -> f32
{
    return dot(q0_0, p0_0) + dot(q1_0.xy, p1_0.xy);
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_scf_fock_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S12 : u32 = gid_0.y;
    var _S13 : u32 = gid_0.x;
    var _S14 : bool;
    if(_S12 >= (params_0.n_0))
    {
        _S14 = true;
    }
    else
    {
        _S14 = _S13 >= (params_0.n_0);
    }
    if(_S14)
    {
        return;
    }
    var _S15 : u32 = _S12 * params_0.n_0 + _S13;
    var _S16 : u32 = _S13 * params_0.n_0 + _S12;
    var direct_0 : DirectedIntegral_0;
    var reverse_0 : DirectedIntegral_0;
    if((integrals_length_0()) == (params_0.n_0 * params_0.n_0))
    {
        var _S17 : DirectedIntegral_0 = load_integral_0(_S15);
        var _S18 : DirectedIntegral_0 = load_integral_0(_S16);
        direct_0 = _S17;
        reverse_0 = _S18;
    }
    else
    {
        var _S19 : u32 = (bitcast<u32>((integrals_0[i32(0)][i32(0)])));
        var _S20 : u32 = tile_start_0(_S12, _S13, _S19);
        var _S21 : u32 = tile_start_0(_S13, _S12, _S19);
        if(_S20 == u32(0))
        {
            _S14 = _S21 == u32(0);
        }
        else
        {
            _S14 = false;
        }
        if(_S14)
        {
            var _S22 : f32 = h0_0[_S15];
            alpha_output_0[_S15] = _S22;
            beta_output_0[_S15] = select(0.0f, _S22, (params_0.nspin_0) != u32(1));
            return;
        }
        var _S23 : DirectedIntegral_0 = load_tile_integral_0(_S21, _S13, _S12);
        direct_0 = load_tile_integral_0(_S20, _S12, _S13);
        reverse_0 = _S23;
    }
    var _S24 : AoOwner_std430_0 = owners_0[_S12];
    var _S25 : AoOwner_std430_0 = owners_0[_S13];
    var _S26 : AtomPotential_std430_0 = atom_potential_0[_S24.atom_0];
    var _S27 : AtomPotential_std430_0 = atom_potential_0[_S25.atom_0];
    var _S28 : f32 = 0.5f * direct_0.overlap_and_pad_0.x;
    var _S29 : vec3<f32> = direct_0.dipole_0.xyz;
    var _S30 : vec3<f32> = reverse_0.dipole_0.xyz;
    var _S31 : DirectedIntegral_0 = direct_0;
    var _S32 : DirectedIntegral_0 = direct_0;
    var _S33 : DirectedIntegral_0 = reverse_0;
    var _S34 : DirectedIntegral_0 = reverse_0;
    var _S35 : f32 = h0_0[_S15] - _S28 * (shell_potential_0[_S24.shell_0].x + shell_potential_0[_S25.shell_0].x) - 0.5f * (dot(_S29, _S27.dipole_charge_0.xyz) + dot(_S30, _S26.dipole_charge_0.xyz)) - 0.5f * (quadrupole_dot_0(direct_0.quadrupole0_0, direct_0.quadrupole1_0, _S27.quadrupole_charge0_0, _S27.quadrupole_charge1_0) + quadrupole_dot_0(reverse_0.quadrupole0_0, reverse_0.quadrupole1_0, _S26.quadrupole_charge0_0, _S26.quadrupole_charge1_0));
    if((params_0.nspin_0) == u32(1))
    {
        alpha_output_0[_S15] = _S35;
        beta_output_0[_S15] = 0.0f;
        return;
    }
    var _S36 : f32 = - (_S28 * (shell_potential_0[_S24.shell_0].y + shell_potential_0[_S25.shell_0].y)) - 0.5f * (dot(_S29, _S27.dipole_magnet_0.xyz) + dot(_S30, _S26.dipole_magnet_0.xyz)) - 0.5f * (quadrupole_dot_0(_S31.quadrupole0_0, _S32.quadrupole1_0, _S27.quadrupole_magnet0_0, _S27.quadrupole_magnet1_0) + quadrupole_dot_0(_S33.quadrupole0_0, _S34.quadrupole1_0, _S26.quadrupole_magnet0_0, _S26.quadrupole_magnet1_0));
    alpha_output_0[_S15] = _S35 + _S36;
    beta_output_0[_S15] = _S35 - _S36;
    return;
}
