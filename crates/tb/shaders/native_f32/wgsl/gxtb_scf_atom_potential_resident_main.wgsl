// Generated from Slang source `gxtb_scf_atom_potential_resident_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct AesParams_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(8) reserved1_0 : u32,
    @align(4) reserved2_0 : u32,
    @align(16) amplitudes_0 : vec4<f32>,
    @align(16) slopes_0 : vec4<f32>,
    @align(16) weights0_0 : vec4<f32>,
    @align(16) weights1_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : AesParams_std140_0;
@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

struct AtomMullikenState_std430_0
{
    @align(16) charge_magnet_0 : vec4<f32>,
    @align(16) dipole_charge_0 : vec4<f32>,
    @align(16) dipole_magnet_0 : vec4<f32>,
    @align(16) quadrupole_charge0_0 : vec4<f32>,
    @align(16) quadrupole_charge1_0 : vec4<f32>,
    @align(16) quadrupole_magnet0_0 : vec4<f32>,
    @align(16) quadrupole_magnet1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> atoms_0 : array<AtomMullikenState_std430_0>;

@binding(3) @group(0) var<storage, read> dipole_response_0 : array<f32>;

@binding(4) @group(0) var<storage, read> reference_distance_0 : array<f32>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_1 : vec4<f32>,
    @align(16) dipole_magnet_1 : vec4<f32>,
    @align(16) quadrupole_charge0_1 : vec4<f32>,
    @align(16) quadrupole_charge1_1 : vec4<f32>,
    @align(16) quadrupole_magnet0_1 : vec4<f32>,
    @align(16) quadrupole_magnet1_1 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> cpu_atom_0 : array<AtomPotential_std430_0>;

@binding(6) @group(0) var<storage, read_write> scalar_output_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> packed_atom_0 : array<AtomPotential_std430_0>;

var<private> FORTRAN_TO_INTERNAL_0 : array<u32, i32(6)> = array<u32, i32(6)>( u32(0), u32(1), u32(3), u32(2), u32(4), u32(5) );
var<workgroup> shared_pos_0 : array<vec4<f32>, i32(64)>;

var<workgroup> shared_low_0 : array<vec4<f32>, i32(64)>;

struct AtomMullikenState_0
{
     charge_magnet_0 : vec4<f32>,
     dipole_charge_0 : vec4<f32>,
     dipole_magnet_0 : vec4<f32>,
     quadrupole_charge0_0 : vec4<f32>,
     quadrupole_charge1_0 : vec4<f32>,
     quadrupole_magnet0_0 : vec4<f32>,
     quadrupole_magnet1_0 : vec4<f32>,
};

var<workgroup> shared_atom_0 : array<AtomMullikenState_0, i32(64)>;

var<workgroup> shared_resp_0 : array<f32, i32(64)>;

fn aes_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>(params_0.reserved1_0))))));
}

fn aes_delta_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  low_a_0 : vec3<f32>,  low_b_0 : vec3<f32>) -> vec3<f32>
{
    var _S1 : vec3<f32> = aes_round_0(a_0 - b_0);
    var _S2 : vec3<f32> = aes_round_0(_S1 - a_0);
    var _S3 : vec3<f32> = aes_round_0(_S1 - _S2);
    var _S4 : vec3<f32> = aes_round_0(a_0 - _S3);
    var _S5 : vec3<f32> = aes_round_0((vec3<f32>(0) - b_0) - _S2);
    var _S6 : vec3<f32> = aes_round_0(_S4 + _S5);
    var _S7 : vec3<f32> = aes_round_0(_S6 + low_a_0);
    var _S8 : vec3<f32> = aes_round_0(_S7 - low_b_0);
    return _S1 + _S8;
}

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S9 : f32 = abs(value_0);
    var _S10 : bool = _S9 == 0.0f;
    if(_S10)
    {
        return 0.0f;
    }
    var _S11 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S9);
    var _S12 : f32 = _S11 * (0.25482958555221558f + _S11 * (-0.2844967246055603f + _S11 * (1.42141377925872803f + _S11 * (-1.45315206050872803f + _S11 * 1.06140542030334473f))));
    var _S13 : f32 = 1.0f - _S12 * exp(- _S9 * _S9);
    return select(_S13, - _S13, value_0 < 0.0f);
}

fn damping_0( amplitude_0 : f32,  slope_0 : f32,  distance_0 : f32,  reference_0 : f32) -> f32
{
    var _S14 : f32 = 0.5f * amplitude_0;
    var _S15 : f32 = portable_erf_0(- slope_0 * (distance_0 - reference_0));
    return _S14 * (1.0f - _S15);
}

struct AesRadial_0
{
     sd_0 : f32,
     dd_0 : f32,
     sq_0 : f32,
     dq_0 : f32,
     qq_0 : f32,
};

fn aes_radial_0( i_0 : u32,  j_0 : u32,  r2_0 : f32) -> AesRadial_0
{
    var result_0 : AesRadial_0;
    var _S16 : bool = (params_0.reserved0_0) != u32(0);
    if(_S16)
    {
        var _S17 : u32 = u32(5) * (j_0 * (j_0 - u32(1)) / u32(2) + i_0);
        var _S18 : f32 = reference_distance_0[_S17];
        result_0.sd_0 = _S18;
        var _S19 : f32 = reference_distance_0[_S17 + u32(1)];
        result_0.dd_0 = _S19;
        result_0.sq_0 = result_0.dd_0;
        var _S20 : f32 = reference_distance_0[_S17 + u32(2)];
        result_0.dq_0 = _S20;
        var _S21 : f32 = reference_distance_0[_S17 + u32(3)];
        result_0.qq_0 = _S21;
    }
    else
    {
        var _S22 : f32 = sqrt(r2_0);
        var _S23 : f32 = _S22 * r2_0;
        var _S24 : f32 = _S23 * r2_0;
        var _S25 : f32 = _S24 * r2_0;
        var _S26 : f32 = _S25 * r2_0;
        var _S27 : f32 = reference_distance_0[i_0 * params_0.atom_count_0 + j_0];
        var _S28 : f32 = damping_0(params_0.amplitudes_0.x, params_0.slopes_0.x, _S22, _S27);
        var _S29 : f32 = damping_0(params_0.amplitudes_0.y, params_0.slopes_0.y, _S22, _S27);
        var _S30 : f32 = damping_0(params_0.amplitudes_0.z, params_0.slopes_0.z, _S22, _S27);
        var _S31 : f32 = damping_0(params_0.amplitudes_0.w, params_0.slopes_0.w, _S22, _S27);
        var _S32 : f32 = params_0.weights0_0.x * _S28 / _S23;
        result_0.sd_0 = _S32;
        var _S33 : f32 = params_0.weights0_0.y * _S29 / _S24;
        result_0.dd_0 = _S33;
        var _S34 : f32 = params_0.weights0_0.z * _S29 / _S24;
        result_0.sq_0 = _S34;
        var _S35 : f32 = params_0.weights0_0.w * _S30 / _S25;
        result_0.dq_0 = _S35;
        var _S36 : f32 = params_0.weights1_0.x * _S31 / (3.0f * _S26);
        result_0.qq_0 = _S36;
    }
    return result_0;
}

fn quadrupole_vector_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  v_1 : vec3<f32>) -> vec3<f32>
{
    var _S37 : f32 = v_1.x;
    var _S38 : f32 = q0_0.y;
    var _S39 : f32 = v_1.y;
    var _S40 : f32 = q0_0.w;
    var _S41 : f32 = v_1.z;
    var _S42 : f32 = q1_0.x;
    return vec3<f32>(q0_0.x * _S37 + _S38 * _S39 + _S40 * _S41, _S38 * _S37 + q0_0.z * _S39 + _S42 * _S41, _S40 * _S37 + _S42 * _S39 + q1_0.y * _S41);
}

fn quadrupole_scalar_0( q0_1 : vec4<f32>,  q1_1 : vec4<f32>,  v_2 : vec3<f32>) -> f32
{
    var _S43 : vec3<f32> = quadrupole_vector_0(q0_1, q1_1, v_2);
    return dot(v_2, _S43);
}

fn scalar_shape_0( v_3 : vec3<f32>,  _S44 : ptr<function, array<f32, i32(6)>>)
{
    var _S45 : f32 = v_3.x;
    var _S46 : f32 = 2.0f * _S45;
    var _S47 : f32 = v_3.y;
    var _S48 : f32 = _S46 * _S47;
    var _S49 : f32 = _S47 * _S47;
    var _S50 : f32 = v_3.z;
    var _S51 : f32 = _S46 * _S50;
    var _S52 : f32 = 2.0f * _S47 * _S50;
    var _S53 : f32 = _S50 * _S50;
    (*_S44)[i32(0)] = _S45 * _S45;
    (*_S44)[i32(1)] = _S48;
    (*_S44)[i32(2)] = _S49;
    (*_S44)[i32(3)] = _S51;
    (*_S44)[i32(4)] = _S52;
    (*_S44)[i32(5)] = _S53;
    return;
}

fn vector_dot_shape_0( v_4 : vec3<f32>,  w_0 : vec3<f32>,  _S54 : ptr<function, array<f32, i32(6)>>)
{
    var _S55 : f32 = v_4.x;
    var _S56 : f32 = w_0.x;
    var _S57 : f32 = v_4.y;
    var _S58 : f32 = w_0.y;
    var _S59 : f32 = _S57 * _S56 + _S55 * _S58;
    var _S60 : f32 = _S57 * _S58;
    var _S61 : f32 = v_4.z;
    var _S62 : f32 = w_0.z;
    var _S63 : f32 = _S61 * _S56 + _S55 * _S62;
    var _S64 : f32 = _S61 * _S58 + _S57 * _S62;
    var _S65 : f32 = _S61 * _S62;
    (*_S54)[i32(0)] = _S55 * _S56;
    (*_S54)[i32(1)] = _S59;
    (*_S54)[i32(2)] = _S60;
    (*_S54)[i32(3)] = _S63;
    (*_S54)[i32(4)] = _S64;
    (*_S54)[i32(5)] = _S65;
    return;
}

fn trace_shape_0( q0_2 : vec4<f32>,  q1_2 : vec4<f32>,  _S66 : ptr<function, array<f32, i32(6)>>)
{
    var _S67 : f32 = 2.0f * q0_2.y;
    var _S68 : f32 = q0_2.z;
    var _S69 : f32 = 2.0f * q0_2.w;
    var _S70 : f32 = 2.0f * q1_2.x;
    var _S71 : f32 = q1_2.y;
    (*_S66)[i32(0)] = q0_2.x;
    (*_S66)[i32(1)] = _S67;
    (*_S66)[i32(2)] = _S68;
    (*_S66)[i32(3)] = _S69;
    (*_S66)[i32(4)] = _S70;
    (*_S66)[i32(5)] = _S71;
    return;
}

struct AtomPotential_0
{
     dipole_charge_1 : vec4<f32>,
     dipole_magnet_1 : vec4<f32>,
     quadrupole_charge0_1 : vec4<f32>,
     quadrupole_charge1_1 : vec4<f32>,
     quadrupole_magnet0_1 : vec4<f32>,
     quadrupole_magnet1_1 : vec4<f32>,
};

fn AtomPotential_x24init_0( dipole_charge_2 : vec4<f32>,  dipole_magnet_2 : vec4<f32>,  quadrupole_charge0_2 : vec4<f32>,  quadrupole_charge1_2 : vec4<f32>,  quadrupole_magnet0_2 : vec4<f32>,  quadrupole_magnet1_2 : vec4<f32>) -> AtomPotential_0
{
    var _S72 : AtomPotential_0;
    _S72.dipole_charge_1 = dipole_charge_2;
    _S72.dipole_magnet_1 = dipole_magnet_2;
    _S72.quadrupole_charge0_1 = quadrupole_charge0_2;
    _S72.quadrupole_charge1_1 = quadrupole_charge1_2;
    _S72.quadrupole_magnet0_1 = quadrupole_magnet0_2;
    _S72.quadrupole_magnet1_1 = quadrupole_magnet1_2;
    return _S72;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_scf_atom_potential_resident_main(@builtin(global_invocation_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S73 : u32 = gid_0.x;
    var _S74 : bool = _S73 < (params_0.atom_count_0);
    var _S75 : vec3<f32> = vec3<f32>(0.0f);
    var _S76 : bool = (params_0.reserved0_0) != u32(0);
    var _S77 : vec4<f32> = vec4<f32>(0.0f);
    var _S78 : AtomMullikenState_0 = AtomMullikenState_0( _S77, _S77, _S77, _S77, _S77, _S77, _S77 );
    var target_pos_0 : vec3<f32>;
    var target_low_0 : vec3<f32>;
    var target_state_0 : AtomMullikenState_0;
    var target_resp_0 : f32;
    if(_S74)
    {
        var _S79 : vec3<f32> = positions_0[_S73].xyz;
        if(_S76)
        {
            var _S80 : vec3<f32> = positions_0[params_0.atom_count_0 + _S73].xyz;
            target_pos_0 = _S80;
        }
        else
        {
            target_pos_0 = _S75;
        }
        var _S81 : AtomMullikenState_std430_0 = atoms_0[_S73];
        var _S82 : AtomMullikenState_0 = AtomMullikenState_0( _S81.charge_magnet_0, _S81.dipole_charge_0, _S81.dipole_magnet_0, _S81.quadrupole_charge0_0, _S81.quadrupole_charge1_0, _S81.quadrupole_magnet0_0, _S81.quadrupole_magnet1_0 );
        var _S83 : f32 = dipole_response_0[_S73];
        var _S84 : vec3<f32> = target_pos_0;
        target_pos_0 = _S79;
        target_state_0.charge_magnet_0 = _S81.charge_magnet_0;
        target_state_0.dipole_charge_0 = _S81.dipole_charge_0;
        target_state_0.dipole_magnet_0 = _S81.dipole_magnet_0;
        target_state_0.quadrupole_charge0_0 = _S81.quadrupole_charge0_0;
        target_state_0.quadrupole_charge1_0 = _S81.quadrupole_charge1_0;
        target_state_0.quadrupole_magnet0_0 = _S81.quadrupole_magnet0_0;
        target_state_0.quadrupole_magnet1_0 = _S81.quadrupole_magnet1_0;
        target_resp_0 = _S83;
        target_low_0 = _S84;
    }
    else
    {
        target_pos_0 = _S75;
        target_state_0.charge_magnet_0 = _S77;
        target_state_0.dipole_charge_0 = _S77;
        target_state_0.dipole_magnet_0 = _S77;
        target_state_0.quadrupole_charge0_0 = _S77;
        target_state_0.quadrupole_charge1_0 = _S77;
        target_state_0.quadrupole_magnet0_0 = _S77;
        target_state_0.quadrupole_magnet1_0 = _S77;
        target_resp_0 = 0.0f;
        target_low_0 = _S75;
    }
    var _S85 : array<f32, i32(6)> = array<f32, i32(6)>(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    var quadrupole_0 : array<f32, i32(6)>;
    quadrupole_0[i32(0)] = 0.0f;
    quadrupole_0[i32(1)] = 0.0f;
    quadrupole_0[i32(2)] = 0.0f;
    quadrupole_0[i32(3)] = 0.0f;
    quadrupole_0[i32(4)] = 0.0f;
    quadrupole_0[i32(5)] = 0.0f;
    var component_0 : u32 = u32(0);
    for(;;)
    {
        if(component_0 < u32(6))
        {
        }
        else
        {
            break;
        }
        quadrupole_0[component_0] = 0.0f;
        var _S86 : u32 = component_0 + u32(1);
        component_0 = _S86;
    }
    var tile_base_0 : u32 = u32(0);
    var scalar_0 : f32 = 0.0f;
    var dipole_0 : vec3<f32> = _S75;
    for(;;)
    {
        if(tile_base_0 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        var _S87 : u32 = tile_base_0 + lane_0;
        var _S88 : bool = _S87 < (params_0.atom_count_0);
        if(_S88)
        {
            shared_pos_0[lane_0] = positions_0[_S87];
            if(_S76)
            {
                shared_low_0[lane_0] = positions_0[params_0.atom_count_0 + _S87];
            }
            var _S89 : AtomMullikenState_std430_0 = atoms_0[_S87];
            shared_atom_0[lane_0].charge_magnet_0 = _S89.charge_magnet_0;
            shared_atom_0[lane_0].dipole_charge_0 = _S89.dipole_charge_0;
            shared_atom_0[lane_0].dipole_magnet_0 = _S89.dipole_magnet_0;
            shared_atom_0[lane_0].quadrupole_charge0_0 = _S89.quadrupole_charge0_0;
            shared_atom_0[lane_0].quadrupole_charge1_0 = _S89.quadrupole_charge1_0;
            shared_atom_0[lane_0].quadrupole_magnet0_0 = _S89.quadrupole_magnet0_0;
            shared_atom_0[lane_0].quadrupole_magnet1_0 = _S89.quadrupole_magnet1_0;
            shared_resp_0[lane_0] = dipole_response_0[_S87];
        }
        workgroupBarrier();
        var _S90 : u32 = min(u32(64), params_0.atom_count_0 - tile_base_0);
        var dipole_1 : vec3<f32>;
        var scalar_1 : f32;
        if(_S74)
        {
            var local_src_0 : u32 = u32(0);
            scalar_1 = scalar_0;
            dipole_1 = dipole_0;
            for(;;)
            {
                if(local_src_0 < _S90)
                {
                }
                else
                {
                    break;
                }
                var _S91 : u32 = tile_base_0 + local_src_0;
                var _S92 : bool = _S91 == _S73;
                if(_S92)
                {
                    var _S93 : u32 = local_src_0 + u32(1);
                    local_src_0 = _S93;
                    continue;
                }
                var _S94 : vec3<f32> = shared_pos_0[local_src_0].xyz;
                var _S95 : AtomMullikenState_0 = shared_atom_0[local_src_0];
                var _S96 : f32 = shared_resp_0[local_src_0];
                var _S97 : bool = _S73 < _S91;
                var _S98 : u32 = select(_S91, _S73, _S97);
                var _S99 : u32 = select(_S73, _S91, _S97);
                var _S100 : vec3<f32> = select(_S94, target_pos_0, _S97);
                var _S101 : vec3<f32> = select(target_pos_0, _S94, _S97);
                var atom_i_0 : AtomMullikenState_0;
                var atom_j_0 : AtomMullikenState_0;
                if(_S97)
                {
                    atom_i_0 = target_state_0;
                    atom_j_0 = _S95;
                }
                else
                {
                    atom_i_0 = _S95;
                    atom_j_0 = target_state_0;
                }
                var _S102 : f32 = select(_S96, target_resp_0, _S97);
                var _S103 : f32 = select(target_resp_0, _S96, _S97);
                var _S104 : vec3<f32> = _S101 - _S100;
                var rvec_0 : vec3<f32>;
                if(_S76)
                {
                    var _S105 : vec3<f32> = shared_low_0[local_src_0].xyz;
                    var _S106 : vec3<f32> = aes_delta_0(_S101, _S100, select(target_low_0, _S105, _S97), select(_S105, target_low_0, _S97));
                    rvec_0 = _S106;
                }
                else
                {
                    rvec_0 = _S104;
                }
                var _S107 : f32 = dot(rvec_0, rvec_0);
                var _S108 : bool = !_S76;
                var _S109 : bool;
                if(_S108)
                {
                    _S109 = _S107 <= 9.99999968265522539e-21f;
                }
                else
                {
                    _S109 = false;
                }
                if(_S109)
                {
                    var _S93 : u32 = local_src_0 + u32(1);
                    local_src_0 = _S93;
                    continue;
                }
                var _S110 : AesRadial_0 = aes_radial_0(_S98, _S99, _S107);
                var _S111 : f32 = atom_i_0.charge_magnet_0.x;
                var _S112 : f32 = atom_j_0.charge_magnet_0.x;
                var _S113 : vec3<f32> = atom_i_0.dipole_charge_0.xyz;
                var _S114 : vec3<f32> = atom_j_0.dipole_charge_0.xyz;
                var _S115 : f32 = dot(rvec_0, _S113);
                var _S116 : f32 = dot(rvec_0, _S114);
                var _S117 : AtomMullikenState_0 = atom_i_0;
                var _S118 : AtomMullikenState_0 = atom_i_0;
                var _S119 : f32 = quadrupole_scalar_0(atom_i_0.quadrupole_charge0_0, atom_i_0.quadrupole_charge1_0, rvec_0);
                var _S120 : AtomMullikenState_0 = atom_j_0;
                var _S121 : AtomMullikenState_0 = atom_j_0;
                var _S122 : f32 = quadrupole_scalar_0(atom_j_0.quadrupole_charge0_0, atom_j_0.quadrupole_charge1_0, rvec_0);
                var _S123 : vec3<f32> = quadrupole_vector_0(_S117.quadrupole_charge0_0, _S118.quadrupole_charge1_0, rvec_0);
                var _S124 : vec3<f32> = quadrupole_vector_0(_S120.quadrupole_charge0_0, _S121.quadrupole_charge1_0, rvec_0);
                var _S125 : array<f32, i32(6)>;
                scalar_shape_0(rvec_0, &(_S125));
                var _S126 : array<f32, i32(6)> = _S125;
                var _S127 : array<f32, i32(6)>;
                vector_dot_shape_0(rvec_0, _S114, &(_S127));
                var _S128 : array<f32, i32(6)> = _S127;
                var _S129 : array<f32, i32(6)>;
                vector_dot_shape_0(rvec_0, _S113, &(_S129));
                var _S130 : array<f32, i32(6)> = _S129;
                var _S131 : array<f32, i32(6)>;
                vector_dot_shape_0(rvec_0, _S124, &(_S131));
                var _S132 : array<f32, i32(6)> = _S131;
                var _S133 : array<f32, i32(6)>;
                vector_dot_shape_0(rvec_0, _S123, &(_S133));
                var _S134 : array<f32, i32(6)> = _S133;
                var _S135 : array<f32, i32(6)>;
                trace_shape_0(_S120.quadrupole_charge0_0, _S121.quadrupole_charge1_0, &(_S135));
                var _S136 : array<f32, i32(6)> = _S135;
                var _S137 : array<f32, i32(6)>;
                trace_shape_0(_S117.quadrupole_charge0_0, _S118.quadrupole_charge1_0, &(_S137));
                var _S138 : array<f32, i32(6)> = _S137;
                var _S139 : f32 = _S117.quadrupole_charge0_0.x + _S117.quadrupole_charge0_0.z + _S118.quadrupole_charge1_0.y;
                var _S140 : f32 = _S120.quadrupole_charge0_0.x + _S120.quadrupole_charge0_0.z + _S121.quadrupole_charge1_0.y;
                var _S141 : f32 = _S107 * _S107;
                var dipole_2 : vec3<f32>;
                var scalar_2 : f32;
                var _S142 : bool;
                var _S143 : bool;
                if(_S97)
                {
                    var _S144 : f32 = scalar_1 - _S103 * _S110.sd_0 * _S116 + _S110.sq_0 * _S122;
                    var _S145 : f32 = 2.0f * _S107;
                    var _S146 : vec3<f32> = dipole_1 + vec3<f32>((_S102 * _S110.sd_0 * _S112)) * rvec_0 + vec3<f32>((_S102 * _S103 * _S110.dd_0)) * (vec3<f32>(_S107) * _S114 - vec3<f32>((3.0f * _S116)) * rvec_0) + vec3<f32>((_S102 * _S110.dq_0)) * (vec3<f32>((5.0f * _S122)) * rvec_0 - vec3<f32>(_S145) * _S124);
                    component_0 = u32(0);
                    for(;;)
                    {
                        if(component_0 < u32(6))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S147 : u32 = component_0;
                        var _S148 : bool = component_0 == u32(0);
                        if(_S148)
                        {
                            _S142 = true;
                        }
                        else
                        {
                            _S142 = component_0 == u32(2);
                        }
                        if(_S142)
                        {
                            _S143 = true;
                        }
                        else
                        {
                            _S143 = component_0 == u32(5);
                        }
                        var _S149 : f32 = select(0.0f, 1.0f, _S143);
                        var _S150 : u32 = component_0;
                        var _S151 : f32 = 5.0f * _S116 * _S126[component_0] - _S145 * _S128[component_0] - _S149 * _S107 * _S116;
                        var _S152 : f32 = 35.0f * _S126[_S150] * _S122 - 20.0f * _S107 * _S132[component_0] + 3.0f * _S141 * _S136[component_0] - _S149 * (5.0f * _S107 * _S122 + _S141 * _S140);
                        var _S153 : f32 = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S147]] + _S112 * _S110.sq_0 * _S126[_S150] - _S103 * _S110.dq_0 * _S151 + _S110.qq_0 * _S152;
                        quadrupole_0[FORTRAN_TO_INTERNAL_0[_S147]] = _S153;
                        var _S154 : u32 = component_0 + u32(1);
                        component_0 = _S154;
                    }
                    scalar_2 = _S144;
                    dipole_2 = _S146;
                }
                else
                {
                    var _S155 : f32 = scalar_1 + _S102 * _S110.sd_0 * _S115 + _S110.sq_0 * _S119;
                    var _S156 : f32 = 2.0f * _S107;
                    var _S157 : vec3<f32> = dipole_1 - vec3<f32>((_S103 * _S110.sd_0 * _S111)) * rvec_0 + vec3<f32>((_S102 * _S103 * _S110.dd_0)) * (vec3<f32>(_S107) * _S113 - vec3<f32>((3.0f * _S115)) * rvec_0) - vec3<f32>((_S103 * _S110.dq_0)) * (vec3<f32>((5.0f * _S119)) * rvec_0 - vec3<f32>(_S156) * _S123);
                    component_0 = u32(0);
                    for(;;)
                    {
                        if(component_0 < u32(6))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S158 : u32 = component_0;
                        var _S159 : bool = component_0 == u32(0);
                        if(_S159)
                        {
                            _S142 = true;
                        }
                        else
                        {
                            _S142 = component_0 == u32(2);
                        }
                        if(_S142)
                        {
                            _S143 = true;
                        }
                        else
                        {
                            _S143 = component_0 == u32(5);
                        }
                        var _S160 : f32 = select(0.0f, 1.0f, _S143);
                        var _S161 : u32 = component_0;
                        var _S162 : f32 = 5.0f * _S115 * _S126[component_0] - _S156 * _S130[component_0] - _S160 * _S107 * _S115;
                        var _S163 : f32 = 35.0f * _S119 * _S126[_S161] - 20.0f * _S107 * _S134[component_0] + 3.0f * _S141 * _S138[component_0] - _S160 * (5.0f * _S107 * _S119 + _S141 * _S139);
                        var _S164 : f32 = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S158]] + _S111 * _S110.sq_0 * _S126[_S161] + _S102 * _S110.dq_0 * _S162 + _S110.qq_0 * _S163;
                        quadrupole_0[FORTRAN_TO_INTERNAL_0[_S158]] = _S164;
                        var _S165 : u32 = component_0 + u32(1);
                        component_0 = _S165;
                    }
                    scalar_2 = _S155;
                    dipole_2 = _S157;
                }
                scalar_1 = scalar_2;
                dipole_1 = dipole_2;
                var _S93 : u32 = local_src_0 + u32(1);
                local_src_0 = _S93;
            }
        }
        else
        {
            scalar_1 = scalar_0;
            dipole_1 = dipole_0;
        }
        workgroupBarrier();
        var _S166 : u32 = tile_base_0 + u32(64);
        tile_base_0 = _S166;
        scalar_0 = scalar_1;
        dipole_0 = dipole_1;
    }
    var _S167 : bool = !_S74;
    if(_S167)
    {
        return;
    }
    var _S168 : vec4<f32> = vec4<f32>(dipole_0, 0.0f);
    var _S169 : vec4<f32> = vec4<f32>(quadrupole_0[i32(0)], quadrupole_0[i32(1)], quadrupole_0[i32(2)], quadrupole_0[i32(3)]);
    var _S170 : vec4<f32> = vec4<f32>(quadrupole_0[i32(4)], quadrupole_0[i32(5)], 0.0f, 0.0f);
    var _S171 : AtomPotential_std430_0 = cpu_atom_0[_S73];
    var _S172 : AtomPotential_0 = AtomPotential_0( _S171.dipole_charge_1, _S171.dipole_magnet_1, _S171.quadrupole_charge0_1, _S171.quadrupole_charge1_1, _S171.quadrupole_magnet0_1, _S171.quadrupole_magnet1_1 );
    scalar_output_0[_S73] = scalar_0;
    var _S173 : AtomPotential_0 = AtomPotential_x24init_0(_S171.dipole_charge_1 + _S168, _S171.dipole_magnet_1, _S171.quadrupole_charge0_1 + _S169, _S171.quadrupole_charge1_1 + _S170, _S171.quadrupole_magnet0_1, _S171.quadrupole_magnet1_1);
    packed_atom_0[_S73].dipole_charge_1 = _S173.dipole_charge_1;
    packed_atom_0[_S73].dipole_magnet_1 = _S173.dipole_magnet_1;
    packed_atom_0[_S73].quadrupole_charge0_1 = _S173.quadrupole_charge0_1;
    packed_atom_0[_S73].quadrupole_charge1_1 = _S173.quadrupole_charge1_1;
    packed_atom_0[_S73].quadrupole_magnet0_1 = _S173.quadrupole_magnet0_1;
    packed_atom_0[_S73].quadrupole_magnet1_1 = _S173.quadrupole_magnet1_1;
    return;
}
