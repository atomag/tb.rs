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

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S1 : f32 = abs(value_0);
    if(_S1 == 0.0f)
    {
        return 0.0f;
    }
    var _S2 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S1);
    var _S3 : f32 = 1.0f - _S2 * (0.25482958555221558f + _S2 * (-0.2844967246055603f + _S2 * (1.42141377925872803f + _S2 * (-1.45315206050872803f + _S2 * 1.06140542030334473f)))) * exp(- _S1 * _S1);
    return select(_S3, - _S3, value_0 < 0.0f);
}

fn damping_0( amplitude_0 : f32,  slope_0 : f32,  distance_0 : f32,  reference_0 : f32) -> f32
{
    return 0.5f * amplitude_0 * (1.0f - portable_erf_0(- slope_0 * (distance_0 - reference_0)));
}

fn quadrupole_vector_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  v_0 : vec3<f32>) -> vec3<f32>
{
    var _S4 : f32 = v_0.x;
    var _S5 : f32 = q0_0.y;
    var _S6 : f32 = v_0.y;
    var _S7 : f32 = q0_0.w;
    var _S8 : f32 = v_0.z;
    var _S9 : f32 = q1_0.x;
    return vec3<f32>(q0_0.x * _S4 + _S5 * _S6 + _S7 * _S8, _S5 * _S4 + q0_0.z * _S6 + _S9 * _S8, _S7 * _S4 + _S9 * _S6 + q1_0.y * _S8);
}

fn quadrupole_scalar_0( q0_1 : vec4<f32>,  q1_1 : vec4<f32>,  v_1 : vec3<f32>) -> f32
{
    return dot(v_1, quadrupole_vector_0(q0_1, q1_1, v_1));
}

fn scalar_shape_0( v_2 : vec3<f32>,  _S10 : ptr<function, array<f32, i32(6)>>)
{
    var _S11 : f32 = v_2.x;
    var _S12 : f32 = 2.0f * _S11;
    var _S13 : f32 = v_2.y;
    var _S14 : f32 = _S12 * _S13;
    var _S15 : f32 = _S13 * _S13;
    var _S16 : f32 = v_2.z;
    var _S17 : f32 = _S12 * _S16;
    var _S18 : f32 = 2.0f * _S13 * _S16;
    var _S19 : f32 = _S16 * _S16;
    (*_S10)[i32(0)] = _S11 * _S11;
    (*_S10)[i32(1)] = _S14;
    (*_S10)[i32(2)] = _S15;
    (*_S10)[i32(3)] = _S17;
    (*_S10)[i32(4)] = _S18;
    (*_S10)[i32(5)] = _S19;
    return;
}

fn vector_dot_shape_0( v_3 : vec3<f32>,  w_0 : vec3<f32>,  _S20 : ptr<function, array<f32, i32(6)>>)
{
    var _S21 : f32 = v_3.x;
    var _S22 : f32 = w_0.x;
    var _S23 : f32 = v_3.y;
    var _S24 : f32 = w_0.y;
    var _S25 : f32 = _S23 * _S22 + _S21 * _S24;
    var _S26 : f32 = _S23 * _S24;
    var _S27 : f32 = v_3.z;
    var _S28 : f32 = w_0.z;
    var _S29 : f32 = _S27 * _S22 + _S21 * _S28;
    var _S30 : f32 = _S27 * _S24 + _S23 * _S28;
    var _S31 : f32 = _S27 * _S28;
    (*_S20)[i32(0)] = _S21 * _S22;
    (*_S20)[i32(1)] = _S25;
    (*_S20)[i32(2)] = _S26;
    (*_S20)[i32(3)] = _S29;
    (*_S20)[i32(4)] = _S30;
    (*_S20)[i32(5)] = _S31;
    return;
}

fn trace_shape_0( q0_2 : vec4<f32>,  q1_2 : vec4<f32>,  _S32 : ptr<function, array<f32, i32(6)>>)
{
    var _S33 : f32 = 2.0f * q0_2.y;
    var _S34 : f32 = q0_2.z;
    var _S35 : f32 = 2.0f * q0_2.w;
    var _S36 : f32 = 2.0f * q1_2.x;
    var _S37 : f32 = q1_2.y;
    (*_S32)[i32(0)] = q0_2.x;
    (*_S32)[i32(1)] = _S33;
    (*_S32)[i32(2)] = _S34;
    (*_S32)[i32(3)] = _S35;
    (*_S32)[i32(4)] = _S36;
    (*_S32)[i32(5)] = _S37;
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
    var _S38 : AtomPotential_0;
    _S38.dipole_charge_1 = dipole_charge_2;
    _S38.dipole_magnet_1 = dipole_magnet_2;
    _S38.quadrupole_charge0_1 = quadrupole_charge0_2;
    _S38.quadrupole_charge1_1 = quadrupole_charge1_2;
    _S38.quadrupole_magnet0_1 = quadrupole_magnet0_2;
    _S38.quadrupole_magnet1_1 = quadrupole_magnet1_2;
    return _S38;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_scf_atom_potential_resident_main(@builtin(global_invocation_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S39 : u32 = gid_0.x;
    var _S40 : bool = _S39 < (params_0.atom_count_0);
    var _S41 : vec3<f32> = vec3<f32>(0.0f);
    var _S42 : vec4<f32> = vec4<f32>(0.0f);
    var target_pos_0 : vec3<f32>;
    var target_state_0 : AtomMullikenState_0;
    var target_resp_0 : f32;
    if(_S40)
    {
        var _S43 : AtomMullikenState_std430_0 = atoms_0[_S39];
        var _S44 : f32 = dipole_response_0[_S39];
        target_pos_0 = positions_0[_S39].xyz;
        target_state_0.charge_magnet_0 = _S43.charge_magnet_0;
        target_state_0.dipole_charge_0 = _S43.dipole_charge_0;
        target_state_0.dipole_magnet_0 = _S43.dipole_magnet_0;
        target_state_0.quadrupole_charge0_0 = _S43.quadrupole_charge0_0;
        target_state_0.quadrupole_charge1_0 = _S43.quadrupole_charge1_0;
        target_state_0.quadrupole_magnet0_0 = _S43.quadrupole_magnet0_0;
        target_state_0.quadrupole_magnet1_0 = _S43.quadrupole_magnet1_0;
        target_resp_0 = _S44;
    }
    else
    {
        target_pos_0 = _S41;
        target_state_0.charge_magnet_0 = _S42;
        target_state_0.dipole_charge_0 = _S42;
        target_state_0.dipole_magnet_0 = _S42;
        target_state_0.quadrupole_charge0_0 = _S42;
        target_state_0.quadrupole_charge1_0 = _S42;
        target_state_0.quadrupole_magnet0_0 = _S42;
        target_state_0.quadrupole_magnet1_0 = _S42;
        target_resp_0 = 0.0f;
    }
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
        component_0 = component_0 + u32(1);
    }
    var tile_base_0 : u32 = u32(0);
    var scalar_0 : f32 = 0.0f;
    var dipole_0 : vec3<f32> = _S41;
    for(;;)
    {
        if(tile_base_0 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        var _S45 : u32 = tile_base_0 + lane_0;
        if(_S45 < (params_0.atom_count_0))
        {
            shared_pos_0[lane_0] = positions_0[_S45];
            var _S46 : AtomMullikenState_std430_0 = atoms_0[_S45];
            shared_atom_0[lane_0].charge_magnet_0 = _S46.charge_magnet_0;
            shared_atom_0[lane_0].dipole_charge_0 = _S46.dipole_charge_0;
            shared_atom_0[lane_0].dipole_magnet_0 = _S46.dipole_magnet_0;
            shared_atom_0[lane_0].quadrupole_charge0_0 = _S46.quadrupole_charge0_0;
            shared_atom_0[lane_0].quadrupole_charge1_0 = _S46.quadrupole_charge1_0;
            shared_atom_0[lane_0].quadrupole_magnet0_0 = _S46.quadrupole_magnet0_0;
            shared_atom_0[lane_0].quadrupole_magnet1_0 = _S46.quadrupole_magnet1_0;
            shared_resp_0[lane_0] = dipole_response_0[_S45];
        }
        workgroupBarrier();
        var _S47 : u32 = min(u32(64), params_0.atom_count_0 - tile_base_0);
        var dipole_1 : vec3<f32>;
        var scalar_1 : f32;
        if(_S40)
        {
            var local_src_0 : u32 = u32(0);
            scalar_1 = scalar_0;
            dipole_1 = dipole_0;
            for(;;)
            {
                if(local_src_0 < _S47)
                {
                }
                else
                {
                    break;
                }
                var _S48 : u32 = tile_base_0 + local_src_0;
                if(_S48 == _S39)
                {
                    local_src_0 = local_src_0 + u32(1);
                    continue;
                }
                var _S49 : vec3<f32> = shared_pos_0[local_src_0].xyz;
                var _S50 : AtomMullikenState_0 = shared_atom_0[local_src_0];
                var _S51 : f32 = shared_resp_0[local_src_0];
                var _S52 : bool = _S39 < _S48;
                var _S53 : u32 = select(_S48, _S39, _S52);
                var _S54 : u32 = select(_S39, _S48, _S52);
                var _S55 : vec3<f32> = select(_S49, target_pos_0, _S52);
                var _S56 : vec3<f32> = select(target_pos_0, _S49, _S52);
                var atom_i_0 : AtomMullikenState_0;
                var atom_j_0 : AtomMullikenState_0;
                if(_S52)
                {
                    atom_i_0 = target_state_0;
                    atom_j_0 = _S50;
                }
                else
                {
                    atom_i_0 = _S50;
                    atom_j_0 = target_state_0;
                }
                var _S57 : f32 = select(_S51, target_resp_0, _S52);
                var _S58 : f32 = select(target_resp_0, _S51, _S52);
                var _S59 : vec3<f32> = _S56 - _S55;
                var _S60 : f32 = dot(_S59, _S59);
                if(_S60 <= 9.99999968265522539e-21f)
                {
                    local_src_0 = local_src_0 + u32(1);
                    continue;
                }
                var _S61 : f32 = sqrt(_S60);
                var _S62 : f32 = _S61 * _S60;
                var _S63 : f32 = _S62 * _S60;
                var _S64 : f32 = _S63 * _S60;
                var _S65 : f32 = reference_distance_0[_S53 * params_0.atom_count_0 + _S54];
                var _S66 : f32 = damping_0(params_0.amplitudes_0.y, params_0.slopes_0.y, _S61, _S65);
                var _S67 : f32 = params_0.weights0_0.x * damping_0(params_0.amplitudes_0.x, params_0.slopes_0.x, _S61, _S65) / _S62;
                var _S68 : f32 = params_0.weights0_0.y * _S66 / _S63;
                var _S69 : f32 = params_0.weights0_0.z * _S66 / _S63;
                var _S70 : f32 = params_0.weights0_0.w * damping_0(params_0.amplitudes_0.z, params_0.slopes_0.z, _S61, _S65) / _S64;
                var _S71 : f32 = params_0.weights1_0.x * damping_0(params_0.amplitudes_0.w, params_0.slopes_0.w, _S61, _S65) / (3.0f * (_S64 * _S60));
                var _S72 : f32 = atom_i_0.charge_magnet_0.x;
                var _S73 : f32 = atom_j_0.charge_magnet_0.x;
                var _S74 : vec3<f32> = atom_i_0.dipole_charge_0.xyz;
                var _S75 : vec3<f32> = atom_j_0.dipole_charge_0.xyz;
                var _S76 : f32 = dot(_S59, _S74);
                var _S77 : f32 = dot(_S59, _S75);
                var _S78 : f32 = quadrupole_scalar_0(atom_i_0.quadrupole_charge0_0, atom_i_0.quadrupole_charge1_0, _S59);
                var _S79 : f32 = quadrupole_scalar_0(atom_j_0.quadrupole_charge0_0, atom_j_0.quadrupole_charge1_0, _S59);
                var _S80 : vec3<f32> = quadrupole_vector_0(atom_i_0.quadrupole_charge0_0, atom_i_0.quadrupole_charge1_0, _S59);
                var _S81 : vec3<f32> = quadrupole_vector_0(atom_j_0.quadrupole_charge0_0, atom_j_0.quadrupole_charge1_0, _S59);
                var _S82 : array<f32, i32(6)>;
                scalar_shape_0(_S59, &(_S82));
                var _S83 : array<f32, i32(6)> = _S82;
                var _S84 : array<f32, i32(6)>;
                vector_dot_shape_0(_S59, _S75, &(_S84));
                var _S85 : array<f32, i32(6)> = _S84;
                var _S86 : array<f32, i32(6)>;
                vector_dot_shape_0(_S59, _S74, &(_S86));
                var _S87 : array<f32, i32(6)> = _S86;
                var _S88 : array<f32, i32(6)>;
                vector_dot_shape_0(_S59, _S81, &(_S88));
                var _S89 : array<f32, i32(6)> = _S88;
                var _S90 : array<f32, i32(6)>;
                vector_dot_shape_0(_S59, _S80, &(_S90));
                var _S91 : array<f32, i32(6)> = _S90;
                var _S92 : array<f32, i32(6)>;
                trace_shape_0(atom_j_0.quadrupole_charge0_0, atom_j_0.quadrupole_charge1_0, &(_S92));
                var _S93 : array<f32, i32(6)> = _S92;
                var _S94 : array<f32, i32(6)>;
                trace_shape_0(atom_i_0.quadrupole_charge0_0, atom_i_0.quadrupole_charge1_0, &(_S94));
                var _S95 : array<f32, i32(6)> = _S94;
                var _S96 : f32 = atom_i_0.quadrupole_charge0_0.x + atom_i_0.quadrupole_charge0_0.z + atom_i_0.quadrupole_charge1_0.y;
                var _S97 : f32 = atom_j_0.quadrupole_charge0_0.x + atom_j_0.quadrupole_charge0_0.z + atom_j_0.quadrupole_charge1_0.y;
                var _S98 : f32 = _S60 * _S60;
                var dipole_2 : vec3<f32>;
                var scalar_2 : f32;
                var _S99 : bool;
                var _S100 : bool;
                if(_S52)
                {
                    var _S101 : f32 = scalar_1 - _S58 * _S67 * _S77 + _S69 * _S79;
                    var _S102 : f32 = 2.0f * _S60;
                    var _S103 : vec3<f32> = dipole_1 + vec3<f32>((_S57 * _S67 * _S73)) * _S59 + vec3<f32>((_S57 * _S58 * _S68)) * (vec3<f32>(_S60) * _S75 - vec3<f32>((3.0f * _S77)) * _S59) + vec3<f32>((_S57 * _S70)) * (vec3<f32>((5.0f * _S79)) * _S59 - vec3<f32>(_S102) * _S81);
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
                        var _S104 : u32 = component_0;
                        if(component_0 == u32(0))
                        {
                            _S99 = true;
                        }
                        else
                        {
                            _S99 = component_0 == u32(2);
                        }
                        if(_S99)
                        {
                            _S100 = true;
                        }
                        else
                        {
                            _S100 = component_0 == u32(5);
                        }
                        var _S105 : f32 = select(0.0f, 1.0f, _S100);
                        quadrupole_0[FORTRAN_TO_INTERNAL_0[_S104]] = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S104]] + _S73 * _S69 * _S83[component_0] - _S58 * _S70 * (5.0f * _S77 * _S83[component_0] - _S102 * _S85[component_0] - _S105 * _S60 * _S77) + _S71 * (35.0f * _S83[component_0] * _S79 - 20.0f * _S60 * _S89[component_0] + 3.0f * _S98 * _S93[component_0] - _S105 * (5.0f * _S60 * _S79 + _S98 * _S97));
                        component_0 = component_0 + u32(1);
                    }
                    scalar_2 = _S101;
                    dipole_2 = _S103;
                }
                else
                {
                    var _S106 : f32 = scalar_1 + _S57 * _S67 * _S76 + _S69 * _S78;
                    var _S107 : f32 = 2.0f * _S60;
                    var _S108 : vec3<f32> = dipole_1 - vec3<f32>((_S58 * _S67 * _S72)) * _S59 + vec3<f32>((_S57 * _S58 * _S68)) * (vec3<f32>(_S60) * _S74 - vec3<f32>((3.0f * _S76)) * _S59) - vec3<f32>((_S58 * _S70)) * (vec3<f32>((5.0f * _S78)) * _S59 - vec3<f32>(_S107) * _S80);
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
                        var _S109 : u32 = component_0;
                        if(component_0 == u32(0))
                        {
                            _S99 = true;
                        }
                        else
                        {
                            _S99 = component_0 == u32(2);
                        }
                        if(_S99)
                        {
                            _S100 = true;
                        }
                        else
                        {
                            _S100 = component_0 == u32(5);
                        }
                        var _S110 : f32 = select(0.0f, 1.0f, _S100);
                        quadrupole_0[FORTRAN_TO_INTERNAL_0[_S109]] = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S109]] + _S72 * _S69 * _S83[component_0] + _S57 * _S70 * (5.0f * _S76 * _S83[component_0] - _S107 * _S87[component_0] - _S110 * _S60 * _S76) + _S71 * (35.0f * _S78 * _S83[component_0] - 20.0f * _S60 * _S91[component_0] + 3.0f * _S98 * _S95[component_0] - _S110 * (5.0f * _S60 * _S78 + _S98 * _S96));
                        component_0 = component_0 + u32(1);
                    }
                    scalar_2 = _S106;
                    dipole_2 = _S108;
                }
                scalar_1 = scalar_2;
                dipole_1 = dipole_2;
                local_src_0 = local_src_0 + u32(1);
            }
        }
        else
        {
            scalar_1 = scalar_0;
            dipole_1 = dipole_0;
        }
        workgroupBarrier();
        tile_base_0 = tile_base_0 + u32(64);
        scalar_0 = scalar_1;
        dipole_0 = dipole_1;
    }
    if(!_S40)
    {
        return;
    }
    var _S111 : vec4<f32> = vec4<f32>(dipole_0, 0.0f);
    var _S112 : vec4<f32> = vec4<f32>(quadrupole_0[i32(0)], quadrupole_0[i32(1)], quadrupole_0[i32(2)], quadrupole_0[i32(3)]);
    var _S113 : vec4<f32> = vec4<f32>(quadrupole_0[i32(4)], quadrupole_0[i32(5)], 0.0f, 0.0f);
    var _S114 : AtomPotential_std430_0 = cpu_atom_0[_S39];
    scalar_output_0[_S39] = scalar_0;
    var _S115 : AtomPotential_0 = AtomPotential_x24init_0(_S114.dipole_charge_1 + _S111, _S114.dipole_magnet_1, _S114.quadrupole_charge0_1 + _S112, _S114.quadrupole_charge1_1 + _S113, _S114.quadrupole_magnet0_1, _S114.quadrupole_magnet1_1);
    packed_atom_0[_S39].dipole_charge_1 = _S115.dipole_charge_1;
    packed_atom_0[_S39].dipole_magnet_1 = _S115.dipole_magnet_1;
    packed_atom_0[_S39].quadrupole_charge0_1 = _S115.quadrupole_charge0_1;
    packed_atom_0[_S39].quadrupole_charge1_1 = _S115.quadrupole_charge1_1;
    packed_atom_0[_S39].quadrupole_magnet0_1 = _S115.quadrupole_magnet0_1;
    packed_atom_0[_S39].quadrupole_magnet1_1 = _S115.quadrupole_magnet1_1;
    return;
}
