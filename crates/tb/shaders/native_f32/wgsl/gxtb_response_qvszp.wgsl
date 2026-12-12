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

@binding(5) @group(0) var<storage, read_write> basis_atoms_0 : array<BasisAtom_std430_0>;

@binding(7) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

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

@binding(6) @group(0) var<storage, read_write> response_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> basis_adjoints_0 : array<vec2<f32>>;

fn basis_atoms_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&basis_atoms_0), 32);
    return _S1.x;
}

fn states_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&states_0), 64);
    return _S2.x;
}

fn cn_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&cn_0), 8);
    return _S3.x;
}

fn constants_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&constants_0), 32);
    return _S4.x;
}

fn index_valid_0( i_0 : u32) -> bool
{
    var _S5 : u32 = states_length_0();
    var _S6 : bool;
    if(i_0 < _S5)
    {
        _S6 = i_0 < (cn_length_0());
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = i_0 < (constants_length_0());
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.counts_0.y) <= u32(1);
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.counts_0.z) <= u32(1);
    }
    else
    {
        _S6 = false;
    }
    return _S6;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S7 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S7))) != _S7)));
}

fn inputs_valid_0( i_1 : u32) -> bool
{
    var _S8 : bool;
    if(finite4_0(vec4<f32>(cn_0[i_1], states_0[i_1].solve_0.z, 0.0f)))
    {
        _S8 = finite4_0(constants_0[i_1].normal_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(constants_0[i_1].h0_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = (cn_0[i_1].x + cn_0[i_1].y + 9.999999960041972e-13f) > 0.0f;
    }
    else
    {
        _S8 = false;
    }
    return _S8;
}

fn descriptor_1( q_0 : f32,  c_0 : f32,  k_0 : vec4<f32>) -> f32
{
    return k_0.x * (q_0 - k_0.y * q_0 * q_0) + k_0.z * (sqrt(c_0 + 9.999999960041972e-13f) - 9.99999997475242708e-07f) + k_0.w * c_0 * q_0;
}

struct BasisAtom_0
{
     charge_cn_0 : vec4<f32>,
     parameters_0 : vec4<f32>,
};

fn BasisAtom_x24init_0( charge_cn_1 : vec4<f32>,  parameters_1 : vec4<f32>) -> BasisAtom_0
{
    var _S9 : BasisAtom_0;
    _S9.charge_cn_0 = charge_cn_1;
    _S9.parameters_0 = parameters_1;
    return _S9;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_qvszp_prepare_main( _S10 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S11 : u32 = gid_0.x + gid_0.y * _S10.grid_0.x * u32(64);
    if(_S11 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S12 : u32 = basis_atoms_length_0();
    if(_S11 >= _S12)
    {
        var _S13 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S14 : vec4<f32> = vec4<f32>(0.0f);
    basis_atoms_0[_S11].charge_cn_0 = _S14;
    basis_atoms_0[_S11].parameters_0 = _S14;
    var _S15 : bool = index_valid_0(_S11);
    if(!_S15)
    {
        var _S16 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if(!inputs_valid_0(_S11))
    {
        var _S17 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S18 : f32 = states_0[_S11].solve_0.z;
    var _S19 : f32 = cn_0[_S11].x + cn_0[_S11].y;
    var _S20 : vec4<f32> = select(constants_0[_S11].normal_0, constants_0[_S11].h0_0, (params_0.counts_0.y) == u32(1));
    if(!finite4_0(vec4<f32>(descriptor_1(_S18, _S19, _S20), 0.0f, 0.0f, 0.0f)))
    {
        var _S21 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    var _S22 : BasisAtom_0 = BasisAtom_x24init_0(vec4<f32>(_S18, _S19, _S18, 0.0f), _S20);
    basis_atoms_0[_S11].charge_cn_0 = _S22.charge_cn_0;
    basis_atoms_0[_S11].parameters_0 = _S22.parameters_0;
    return;
}

fn response_length_0() -> u32
{
    var _S23 : vec2<u32> = vec2<u32>(arrayLength(&response_0), 16);
    return _S23.x;
}

fn basis_adjoints_length_0() -> u32
{
    var _S24 : vec2<u32> = vec2<u32>(arrayLength(&basis_adjoints_0), 8);
    return _S24.x;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_qvszp_reverse_main( _S25 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S26 : u32 = gid_1.x + gid_1.y * _S25.grid_1.x * u32(64);
    if(_S26 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S27 : u32 = response_length_0();
    if(_S26 >= _S27)
    {
        var _S28 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    response_0[_S26] = vec4<f32>(0.0f);
    var _S29 : bool = index_valid_0(_S26);
    var _S30 : bool;
    if(!_S29)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (params_0.offsets_0.x) > (basis_adjoints_length_0());
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (params_0.offsets_0.y) > (basis_adjoints_length_0());
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S26 >= (basis_adjoints_length_0() - params_0.offsets_0.x);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S26 >= (basis_adjoints_length_0() - params_0.offsets_0.y);
    }
    if(_S30)
    {
        var _S31 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if(!inputs_valid_0(_S26))
    {
        var _S32 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S33 : f32 = states_0[_S26].solve_0.z;
    var _S34 : f32 = cn_0[_S26].x + cn_0[_S26].y;
    var _S35 : f32 = sqrt(_S34 + 9.999999960041972e-13f);
    var _S36 : vec2<f32> = basis_adjoints_0[params_0.offsets_0.x + _S26];
    var _S37 : vec2<f32> = basis_adjoints_0[params_0.offsets_0.y + _S26];
    if(!finite4_0(vec4<f32>(_S36, _S37)))
    {
        var _S38 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S39 : vec2<f32> = vec2<f32>(0.0f);
    var role_0 : u32 = u32(0);
    var reverse_0 : vec2<f32> = _S39;
    for(;;)
    {
        if(role_0 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S40 : bool = role_0 == u32(1);
        var _S41 : vec4<f32> = select(constants_0[_S26].normal_0, constants_0[_S26].h0_0, _S40);
        var _S42 : vec2<f32> = select(_S36, _S37, _S40);
        var _S43 : f32 = _S41.w;
        var reverse_1 : vec2<f32> = reverse_0 + vec2<f32>((_S42.x + _S42.y)) * vec2<f32>(_S41.x * (1.0f - 2.0f * _S41.y * _S33) + _S43 * _S34, 0.5f * _S41.z / _S35 + _S43 * _S33);
        role_0 = role_0 + u32(1);
        reverse_0 = reverse_1;
    }
    var rhs_0 : f32 = reverse_0.x;
    var rhs_1 : f32;
    if((params_0.counts_0.z) == u32(1))
    {
        rhs_1 = rhs_0 + states_0[_S26].solve_0.y;
    }
    else
    {
        rhs_1 = rhs_0;
    }
    var _S44 : vec4<f32> = vec4<f32>(reverse_0, descriptor_1(_S33, _S34, constants_0[_S26].normal_0), descriptor_1(_S33, _S34, constants_0[_S26].h0_0));
    if(!finite4_0(_S44))
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(vec4<f32>(rhs_1, 0.0f, 0.0f, 0.0f));
    }
    if(_S30)
    {
        var _S45 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    states_0[_S26].solve_0[i32(1)] = rhs_1;
    response_0[_S26] = _S44;
    return;
}
