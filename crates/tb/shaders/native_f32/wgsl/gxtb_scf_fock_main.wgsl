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
    var count_0 : u32 = _S1.x;
    return count_0;
}

fn read_integral_record_0( index_0 : u32,  _S2 : ptr<function, array<f32, i32(10)>>)
{
    var _S3 : u32 = params_0.n_0;
    var _S4 : u32 = integrals_length_0();
    var _S5 : bool = _S4 == (_S3 * _S3);
    if(_S5)
    {
        (*_S2) = integrals_0[index_0];
        return;
    }
    var _S6 : u32 = index_0 / _S3;
    var _S7 : u32 = index_0 % _S3;
    var _S8 : u32 = (bitcast<u32>((integrals_0[i32(0)][i32(0)])));
    var _S9 : u32 = ((_S6 >> (u32(4)))) * _S8 + ((_S7 >> (u32(4))));
    var _S10 : u32 = (bitcast<u32>((integrals_0[u32(1) + _S9 / u32(10)][_S9 % u32(10)])));
    var _S11 : bool = _S10 == u32(0);
    if(_S11)
    {
        var zero_0 : array<f32, i32(10)> = array<f32, i32(10)>(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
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
    (*_S2) = integrals_0[_S10 + ((_S6 & (u32(15)))) * u32(16) + ((_S7 & (u32(15))))];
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
    var _S12 : DirectedIntegral_0;
    _S12.overlap_and_pad_0 = overlap_and_pad_1;
    _S12.dipole_0 = dipole_1;
    _S12.quadrupole0_0 = quadrupole0_1;
    _S12.quadrupole1_0 = quadrupole1_1;
    return _S12;
}

fn load_integral_0( index_1 : u32) -> DirectedIntegral_0
{
    var _S13 : array<f32, i32(10)>;
    read_integral_record_0(index_1, &(_S13));
    var _S14 : array<f32, i32(10)> = _S13;
    return DirectedIntegral_x24init_0(vec4<f32>(_S14[i32(0)], 0.0f, 0.0f, 0.0f), vec4<f32>(_S14[i32(1)], _S14[i32(2)], _S14[i32(3)], 0.0f), vec4<f32>(_S14[i32(4)], _S14[i32(5)], _S14[i32(6)], _S14[i32(7)]), vec4<f32>(_S14[i32(8)], _S14[i32(9)], 0.0f, 0.0f));
}

fn tile_start_0( row_0 : u32,  col_0 : u32,  side_0 : u32) -> u32
{
    var _S15 : u32 = ((row_0 >> (u32(4)))) * side_0 + ((col_0 >> (u32(4))));
    return (bitcast<u32>((integrals_0[u32(1) + _S15 / u32(10)][_S15 % u32(10)])));
}

fn load_tile_integral_0( start_0 : u32,  row_1 : u32,  col_1 : u32) -> DirectedIntegral_0
{
    var _S16 : bool = start_0 == u32(0);
    if(_S16)
    {
        var _S17 : vec4<f32> = vec4<f32>(0.0f);
        return DirectedIntegral_x24init_0(_S17, _S17, _S17, _S17);
    }
    var _S18 : array<f32, i32(10)> = integrals_0[start_0 + ((row_1 & (u32(15)))) * u32(16) + ((col_1 & (u32(15))))];
    return DirectedIntegral_x24init_0(vec4<f32>(_S18[i32(0)], 0.0f, 0.0f, 0.0f), vec4<f32>(_S18[i32(1)], _S18[i32(2)], _S18[i32(3)], 0.0f), vec4<f32>(_S18[i32(4)], _S18[i32(5)], _S18[i32(6)], _S18[i32(7)]), vec4<f32>(_S18[i32(8)], _S18[i32(9)], 0.0f, 0.0f));
}

fn quadrupole_dot_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  p0_0 : vec4<f32>,  p1_0 : vec4<f32>) -> f32
{
    return dot(q0_0, p0_0) + dot(q1_0.xy, p1_0.xy);
}

struct AoOwner_0
{
     atom_0 : u32,
     shell_0 : u32,
     reserved0_1 : u32,
     reserved1_1 : u32,
};

struct AtomPotential_0
{
     dipole_charge_0 : vec4<f32>,
     dipole_magnet_0 : vec4<f32>,
     quadrupole_charge0_0 : vec4<f32>,
     quadrupole_charge1_0 : vec4<f32>,
     quadrupole_magnet0_0 : vec4<f32>,
     quadrupole_magnet1_0 : vec4<f32>,
};

@compute
@workgroup_size(8, 8, 1)
fn gxtb_scf_fock_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S19 : u32 = gid_0.y;
    var _S20 : u32 = gid_0.x;
    var _S21 : bool = _S19 >= (params_0.n_0);
    var _S22 : bool;
    if(_S21)
    {
        _S22 = true;
    }
    else
    {
        _S22 = _S20 >= (params_0.n_0);
    }
    if(_S22)
    {
        return;
    }
    var _S23 : u32 = _S19 * params_0.n_0 + _S20;
    var _S24 : u32 = _S20 * params_0.n_0 + _S19;
    var _S25 : vec4<f32> = vec4<f32>(0.0f);
    var _S26 : DirectedIntegral_0 = DirectedIntegral_0( _S25, _S25, _S25, _S25 );
    var _S27 : u32 = integrals_length_0();
    var _S28 : bool = _S27 == (params_0.n_0 * params_0.n_0);
    var direct_0 : DirectedIntegral_0;
    var reverse_0 : DirectedIntegral_0;
    if(_S28)
    {
        var _S29 : DirectedIntegral_0 = load_integral_0(_S23);
        var _S30 : DirectedIntegral_0 = load_integral_0(_S24);
        direct_0 = _S29;
        reverse_0 = _S30;
    }
    else
    {
        var _S31 : u32 = (bitcast<u32>((integrals_0[i32(0)][i32(0)])));
        var _S32 : u32 = tile_start_0(_S19, _S20, _S31);
        var _S33 : u32 = tile_start_0(_S20, _S19, _S31);
        var _S34 : bool = _S32 == u32(0);
        if(_S34)
        {
            _S22 = _S33 == u32(0);
        }
        else
        {
            _S22 = false;
        }
        if(_S22)
        {
            var _S35 : f32 = h0_0[_S23];
            alpha_output_0[_S23] = _S35;
            beta_output_0[_S23] = select(0.0f, _S35, (params_0.nspin_0) != u32(1));
            return;
        }
        var _S36 : DirectedIntegral_0 = load_tile_integral_0(_S32, _S19, _S20);
        var _S37 : DirectedIntegral_0 = load_tile_integral_0(_S33, _S20, _S19);
        direct_0 = _S36;
        reverse_0 = _S37;
    }
    var _S38 : AoOwner_std430_0 = owners_0[_S19];
    var _S39 : AoOwner_0 = AoOwner_0( _S38.atom_0, _S38.shell_0, _S38.reserved0_1, _S38.reserved1_1 );
    var _S40 : AoOwner_std430_0 = owners_0[_S20];
    var _S41 : AoOwner_0 = AoOwner_0( _S40.atom_0, _S40.shell_0, _S40.reserved0_1, _S40.reserved1_1 );
    var _S42 : AtomPotential_std430_0 = atom_potential_0[_S38.atom_0];
    var _S43 : AtomPotential_0 = AtomPotential_0( _S42.dipole_charge_0, _S42.dipole_magnet_0, _S42.quadrupole_charge0_0, _S42.quadrupole_charge1_0, _S42.quadrupole_magnet0_0, _S42.quadrupole_magnet1_0 );
    var _S44 : AtomPotential_std430_0 = atom_potential_0[_S40.atom_0];
    var _S45 : AtomPotential_0 = AtomPotential_0( _S44.dipole_charge_0, _S44.dipole_magnet_0, _S44.quadrupole_charge0_0, _S44.quadrupole_charge1_0, _S44.quadrupole_magnet0_0, _S44.quadrupole_magnet1_0 );
    var _S46 : f32 = 0.5f * direct_0.overlap_and_pad_0.x;
    var _S47 : f32 = _S46 * (shell_potential_0[_S38.shell_0].x + shell_potential_0[_S40.shell_0].x);
    var _S48 : vec3<f32> = direct_0.dipole_0.xyz;
    var _S49 : vec3<f32> = reverse_0.dipole_0.xyz;
    var _S50 : f32 = 0.5f * (dot(_S48, _S44.dipole_charge_0.xyz) + dot(_S49, _S42.dipole_charge_0.xyz));
    var _S51 : DirectedIntegral_0 = direct_0;
    var _S52 : DirectedIntegral_0 = direct_0;
    var _S53 : f32 = quadrupole_dot_0(direct_0.quadrupole0_0, direct_0.quadrupole1_0, _S44.quadrupole_charge0_0, _S44.quadrupole_charge1_0);
    var _S54 : DirectedIntegral_0 = reverse_0;
    var _S55 : DirectedIntegral_0 = reverse_0;
    var _S56 : f32 = quadrupole_dot_0(reverse_0.quadrupole0_0, reverse_0.quadrupole1_0, _S42.quadrupole_charge0_0, _S42.quadrupole_charge1_0);
    var _S57 : f32 = 0.5f * (_S53 + _S56);
    var _S58 : f32 = h0_0[_S23] - _S47 - _S50 - _S57;
    var _S59 : bool = (params_0.nspin_0) == u32(1);
    if(_S59)
    {
        alpha_output_0[_S23] = _S58;
        beta_output_0[_S23] = 0.0f;
        return;
    }
    var _S60 : f32 = _S46 * (shell_potential_0[_S38.shell_0].y + shell_potential_0[_S40.shell_0].y);
    var _S61 : f32 = 0.5f * (dot(_S48, _S44.dipole_magnet_0.xyz) + dot(_S49, _S42.dipole_magnet_0.xyz));
    var _S62 : f32 = quadrupole_dot_0(_S51.quadrupole0_0, _S52.quadrupole1_0, _S44.quadrupole_magnet0_0, _S44.quadrupole_magnet1_0);
    var _S63 : f32 = quadrupole_dot_0(_S54.quadrupole0_0, _S55.quadrupole1_0, _S42.quadrupole_magnet0_0, _S42.quadrupole_magnet1_0);
    var _S64 : f32 = 0.5f * (_S62 + _S63);
    var _S65 : f32 = - _S60 - _S61 - _S64;
    alpha_output_0[_S23] = _S58 + _S65;
    beta_output_0[_S23] = _S58 - _S65;
    return;
}
