// Generated from Slang source `gxtb_response_qvszp.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct BasisAtom_std430_0
{
    @align(16) charge_cn_0 : vec4<f32>,
    @align(16) parameters_0 : vec4<f32>,
};

@binding(8) @group(0) var<storage, read_write> h0_atoms_0 : array<BasisAtom_std430_0>;

@binding(9) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

struct State_std430_0
{
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) chain_0 : vec4<f32>,
    @align(16) solve_0 : vec4<f32>,
    @align(16) adjoints_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read_write> states_0 : array<State_std430_0>;

@binding(2) @group(0) var<storage, read> cn_0 : array<vec2<f32>>;

struct Constants_std430_0
{
    @align(16) normal_0 : vec4<f32>,
    @align(16) h0_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> constants_0 : array<Constants_std430_0>;

@binding(5) @group(0) var<storage, read_write> basis_atoms_0 : array<BasisAtom_std430_0>;

@binding(7) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(6) @group(0) var<storage, read_write> response_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> basis_adjoints_0 : array<vec2<f32>>;

fn states_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&states_0), 64);
    return _S1.x;
}

fn cn_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&cn_0), 8);
    return _S2.x;
}

fn constants_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&constants_0), 32);
    return _S3.x;
}

fn index_valid_0( i_0 : u32) -> bool
{
    var _S4 : u32 = states_length_0();
    var _S5 : bool;
    if(i_0 < _S4)
    {
        _S5 = i_0 < (cn_length_0());
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = i_0 < (constants_length_0());
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = (params_0.counts_0.y) <= u32(1);
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = (params_0.counts_0.z) <= u32(1);
    }
    else
    {
        _S5 = false;
    }
    return _S5;
}

fn basis_atoms_length_0() -> u32
{
    var _S6 : vec2<u32> = vec2<u32>(arrayLength(&basis_atoms_0), 32);
    return _S6.x;
}

fn charge_parameters_0( i_1 : u32,  role_0 : u32) -> vec4<f32>
{
    var _S7 : Constants_std430_0 = constants_0[i_1];
    if(role_0 == u32(0))
    {
        return _S7.normal_0;
    }
    var _S8 : vec4<f32>;
    if((params_0.counts_0.w) == u32(1))
    {
        _S8 = _S7.normal_0 * _S7.h0_0;
    }
    else
    {
        _S8 = _S7.h0_0;
    }
    return _S8;
}

fn descriptor_1( q_0 : f32,  c_0 : f32,  k_0 : vec4<f32>) -> f32
{
    return k_0.x * (q_0 - k_0.y * q_0 * q_0) + k_0.z * (sqrt(c_0 + 9.999999960041972e-13f) - 9.99999997475242708e-07f) + k_0.w * c_0 * q_0;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S9 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S9))) != _S9)));
}

fn inputs_valid_0( i_2 : u32) -> bool
{
    var _S10 : bool;
    if(finite4_0(vec4<f32>(cn_0[i_2], states_0[i_2].solve_0.z, 0.0f)))
    {
        _S10 = finite4_0(constants_0[i_2].normal_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(constants_0[i_2].h0_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = (cn_0[i_2].x + cn_0[i_2].y + 9.999999960041972e-13f) > 0.0f;
    }
    else
    {
        _S10 = false;
    }
    return _S10;
}

struct BasisAtom_0
{
     charge_cn_0 : vec4<f32>,
     parameters_0 : vec4<f32>,
};

fn BasisAtom_x24init_0( charge_cn_1 : vec4<f32>,  parameters_1 : vec4<f32>) -> BasisAtom_0
{
    var _S11 : BasisAtom_0;
    _S11.charge_cn_0 = charge_cn_1;
    _S11.parameters_0 = parameters_1;
    return _S11;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_qvszp_prepare_main( _S12 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S13 : u32 = gid_0.x + gid_0.y * _S12.grid_0.x * u32(64);
    var _S14 : u32 = params_0.counts_0.x;
    if(_S13 >= _S14)
    {
        return;
    }
    var _S15 : vec2<u32> = vec2<u32>(arrayLength(&h0_atoms_0), 32);
    var h0_count_0 : u32 = _S15.x;
    var _S16 : vec2<u32> = vec2<u32>(arrayLength(&geometry_0), 16);
    var geometry_count_0 : u32 = _S16.x;
    var _S17 : bool;
    if((params_0.counts_0.w) != u32(1))
    {
        _S17 = true;
    }
    else
    {
        var _S18 : bool = index_valid_0(_S13);
        _S17 = !_S18;
    }
    if(_S17)
    {
        _S17 = true;
    }
    else
    {
        var _S19 : u32 = basis_atoms_length_0();
        _S17 = _S14 > _S19;
    }
    if(_S17)
    {
        _S17 = true;
    }
    else
    {
        _S17 = _S14 > h0_count_0;
    }
    if(_S17)
    {
        _S17 = true;
    }
    else
    {
        _S17 = (u32(1) + u32(3) * _S14) > geometry_count_0;
    }
    if(_S17)
    {
        var _S20 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S21 : u32 = u32(1) + _S14 + u32(2) * _S13;
    var _S22 : vec2<f32> = vec2<f32>(geometry_0[_S21].w, geometry_0[_S21 + u32(1)].w);
    var _S23 : f32 = states_0[_S13].solve_0.z;
    var _S24 : f32 = cn_0[_S13].x + cn_0[_S13].y;
    var _S25 : vec4<f32> = charge_parameters_0(_S13, u32(0));
    var _S26 : vec4<f32> = charge_parameters_0(_S13, u32(1));
    var _S27 : f32 = descriptor_1(_S23, _S24, _S25);
    var _S28 : f32 = descriptor_1(_S23, _S24, _S26);
    var _S29 : vec4<f32> = vec4<f32>(states_0[_S13].descriptor_0.w, _S23, vec2<f32>(_S27, _S28));
    if(!inputs_valid_0(_S13))
    {
        _S17 = true;
    }
    else
    {
        _S17 = !finite4_0(vec4<f32>(_S22, cn_0[_S13]));
    }
    if(_S17)
    {
        _S17 = true;
    }
    else
    {
        _S17 = !finite4_0(_S29);
    }
    if(_S17)
    {
        var _S30 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    var _S31 : BasisAtom_0 = BasisAtom_x24init_0(vec4<f32>(_S23, _S24, _S23, _S27), _S25);
    basis_atoms_0[_S13].charge_cn_0 = _S31.charge_cn_0;
    basis_atoms_0[_S13].parameters_0 = _S31.parameters_0;
    var _S32 : BasisAtom_0 = BasisAtom_x24init_0(vec4<f32>(_S23, _S24, _S23, _S28), _S26);
    h0_atoms_0[_S13].charge_cn_0 = _S32.charge_cn_0;
    h0_atoms_0[_S13].parameters_0 = _S32.parameters_0;
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_qvszp_prepare_main( _S33 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S34 : u32 = gid_1.x + gid_1.y * _S33.grid_1.x * u32(64);
    if(_S34 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S35 : u32 = basis_atoms_length_0();
    if(_S34 >= _S35)
    {
        var _S36 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S37 : vec4<f32> = vec4<f32>(0.0f);
    basis_atoms_0[_S34].charge_cn_0 = _S37;
    basis_atoms_0[_S34].parameters_0 = _S37;
    var _S38 : bool = index_valid_0(_S34);
    if(!_S38)
    {
        var _S39 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if(!inputs_valid_0(_S34))
    {
        var _S40 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S41 : f32 = states_0[_S34].solve_0.z;
    var _S42 : f32 = cn_0[_S34].x + cn_0[_S34].y;
    var _S43 : vec4<f32> = select(constants_0[_S34].normal_0, constants_0[_S34].h0_0, (params_0.counts_0.y) == u32(1));
    if(!finite4_0(vec4<f32>(descriptor_1(_S41, _S42, _S43), 0.0f, 0.0f, 0.0f)))
    {
        var _S44 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    var _S45 : BasisAtom_0 = BasisAtom_x24init_0(vec4<f32>(_S41, _S42, _S41, 0.0f), _S43);
    basis_atoms_0[_S34].charge_cn_0 = _S45.charge_cn_0;
    basis_atoms_0[_S34].parameters_0 = _S45.parameters_0;
    return;
}

fn response_length_0() -> u32
{
    var _S46 : vec2<u32> = vec2<u32>(arrayLength(&response_0), 16);
    return _S46.x;
}

fn basis_adjoints_length_0() -> u32
{
    var _S47 : vec2<u32> = vec2<u32>(arrayLength(&basis_adjoints_0), 8);
    return _S47.x;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_qvszp_reverse_main( _S48 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    var _S49 : u32 = gid_2.x + gid_2.y * _S48.grid_2.x * u32(64);
    if(_S49 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S50 : u32 = response_length_0();
    if(_S49 >= _S50)
    {
        var _S51 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if((params_0.counts_0.w) != u32(1))
    {
        response_0[_S49] = vec4<f32>(0.0f);
    }
    var _S52 : bool = index_valid_0(_S49);
    var _S53 : bool;
    if(!_S52)
    {
        _S53 = true;
    }
    else
    {
        _S53 = (params_0.offsets_0.x) > (basis_adjoints_length_0());
    }
    if(_S53)
    {
        _S53 = true;
    }
    else
    {
        _S53 = (params_0.offsets_0.y) > (basis_adjoints_length_0());
    }
    if(_S53)
    {
        _S53 = true;
    }
    else
    {
        _S53 = _S49 >= (basis_adjoints_length_0() - params_0.offsets_0.x);
    }
    if(_S53)
    {
        _S53 = true;
    }
    else
    {
        _S53 = _S49 >= (basis_adjoints_length_0() - params_0.offsets_0.y);
    }
    if(_S53)
    {
        var _S54 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if(!inputs_valid_0(_S49))
    {
        var _S55 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S56 : f32 = states_0[_S49].solve_0.z;
    var _S57 : f32 = cn_0[_S49].x + cn_0[_S49].y;
    var _S58 : f32 = sqrt(_S57 + 9.999999960041972e-13f);
    var _S59 : vec2<f32> = basis_adjoints_0[params_0.offsets_0.x + _S49];
    var _S60 : vec2<f32> = basis_adjoints_0[params_0.offsets_0.y + _S49];
    if(!finite4_0(vec4<f32>(_S59, _S60)))
    {
        var _S61 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S62 : vec2<f32> = vec2<f32>(0.0f);
    var role_1 : u32 = u32(0);
    var reverse_0 : vec2<f32> = _S62;
    for(;;)
    {
        if(role_1 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S63 : vec4<f32> = charge_parameters_0(_S49, role_1);
        var _S64 : vec2<f32> = select(_S59, _S60, role_1 == u32(1));
        var _S65 : f32 = _S63.w;
        var reverse_1 : vec2<f32> = reverse_0 + vec2<f32>((_S64.x + _S64.y)) * vec2<f32>(_S63.x * (1.0f - 2.0f * _S63.y * _S56) + _S65 * _S57, 0.5f * _S63.z / _S58 + _S65 * _S56);
        role_1 = role_1 + u32(1);
        reverse_0 = reverse_1;
    }
    var rhs_0 : f32 = reverse_0.x;
    var rhs_1 : f32;
    if((params_0.counts_0.z) == u32(1))
    {
        rhs_1 = rhs_0 + states_0[_S49].solve_0.y;
    }
    else
    {
        rhs_1 = rhs_0;
    }
    if((params_0.counts_0.w) == u32(1))
    {
        if(!finite4_0(vec4<f32>(reverse_0, rhs_1, 0.0f)))
        {
            var _S66 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        states_0[_S49].solve_0[i32(1)] = rhs_1;
        states_0[_S49].chain_0[i32(3)] = reverse_0.y;
        return;
    }
    var _S67 : vec4<f32> = vec4<f32>(reverse_0, descriptor_1(_S56, _S57, constants_0[_S49].normal_0), descriptor_1(_S56, _S57, constants_0[_S49].h0_0));
    if(!finite4_0(_S67))
    {
        _S53 = true;
    }
    else
    {
        _S53 = !finite4_0(vec4<f32>(rhs_1, 0.0f, 0.0f, 0.0f));
    }
    if(_S53)
    {
        var _S68 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    states_0[_S49].solve_0[i32(1)] = rhs_1;
    response_0[_S49] = _S67;
    return;
}
