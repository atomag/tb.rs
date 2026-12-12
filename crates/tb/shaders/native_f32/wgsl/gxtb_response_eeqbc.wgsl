// Generated from Slang source `gxtb_response_eeqbc.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) ranges_0 : vec4<u32>,
    @align(16) global_values_0 : vec4<f32>,
    @align(16) options_0 : vec4<f32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) p0_0 : vec4<f32>,
    @align(16) p1_0 : vec4<f32>,
    @align(16) p2_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

struct State_std430_0
{
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) chain_0 : vec4<f32>,
    @align(16) solve_0 : vec4<f32>,
    @align(16) adjoints_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> states_0 : array<State_std430_0>;

struct Response_std430_0
{
    @align(16) gi_0 : vec4<f32>,
    @align(16) gj_0 : vec4<f32>,
    @align(16) gk_0 : vec4<f32>,
    @align(16) sigma0_0 : vec4<f32>,
    @align(16) sigma1_0 : vec4<f32>,
    @align(16) sigma2_0 : vec4<f32>,
    @align(16) cn_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read_write> response_0 : array<Response_std430_0>;

struct Pair_std430_0
{
    @align(16) topology_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

@binding(5) @group(0) var<storage, read_write> couplings_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read_write> system_0 : array<f32>;

@binding(3) @group(0) var<storage, read> images_0 : array<vec4<i32>>;

@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

fn atoms_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S2.x;
}

fn states_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&states_0), 64);
    return _S3.x;
}

fn response_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&response_0), 128);
    return _S4.x;
}

fn pairs_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S5.x;
}

fn couplings_length_0() -> u32
{
    var _S6 : vec2<u32> = vec2<u32>(arrayLength(&couplings_0), 8);
    return _S6.x;
}

fn system_length_0() -> u32
{
    var _S7 : vec2<u32> = vec2<u32>(arrayLength(&system_0), 4);
    return _S7.x;
}

fn images_length_0() -> u32
{
    var _S8 : vec2<u32> = vec2<u32>(arrayLength(&images_0), 16);
    return _S8.x;
}

fn range_ok_0( first_0 : u32,  count_0 : u32) -> bool
{
    var _S9 : bool;
    if(first_0 <= (params_0.counts_0.y))
    {
        _S9 = count_0 <= (params_0.counts_0.y - first_0);
    }
    else
    {
        _S9 = false;
    }
    return _S9;
}

fn layout_ok_0() -> bool
{
    var _S10 : u32 = params_0.counts_0.x;
    var _S11 : bool;
    if(_S10 == u32(0))
    {
        _S11 = true;
    }
    else
    {
        _S11 = _S10 == u32(4294967295);
    }
    if(_S11)
    {
        return false;
    }
    var _S12 : u32 = _S10 + u32(1);
    if(_S10 <= (atoms_length_0()))
    {
        var _S13 : u32 = states_length_0();
        _S11 = _S12 <= _S13;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        var _S14 : u32 = response_length_0();
        _S11 = _S10 <= _S14;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        var _S15 : u32 = pairs_length_0() / _S10;
        _S11 = _S10 <= _S15;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        var _S16 : u32 = couplings_length_0();
        var _S17 : u32 = _S16 / _S10;
        _S11 = _S10 <= _S17;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        var _S18 : u32 = system_length_0();
        var _S19 : u32 = _S18 / _S12;
        _S11 = _S12 <= _S19;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        _S11 = (params_0.counts_0.y) <= (images_length_0());
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        _S11 = range_ok_0(params_0.counts_0.z, params_0.counts_0.w);
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        _S11 = range_ok_0(params_0.ranges_0.x, params_0.ranges_0.y);
    }
    else
    {
        _S11 = false;
    }
    return _S11;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S20 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S20))) != _S20)));
}

fn parameters_valid_0() -> bool
{
    var _S21 : bool;
    if(finite4_0(params_0.global_values_0))
    {
        _S21 = finite4_0(params_0.options_0);
    }
    else
    {
        _S21 = false;
    }
    if(_S21)
    {
        _S21 = finite4_0(params_0.cell0_0);
    }
    else
    {
        _S21 = false;
    }
    if(_S21)
    {
        _S21 = finite4_0(params_0.cell1_0);
    }
    else
    {
        _S21 = false;
    }
    if(_S21)
    {
        _S21 = finite4_0(params_0.cell2_0);
    }
    else
    {
        _S21 = false;
    }
    if(_S21)
    {
        _S21 = (params_0.global_values_0.y) > 0.0f;
    }
    else
    {
        _S21 = false;
    }
    if(_S21)
    {
        _S21 = (params_0.global_values_0.z) > 0.0f;
    }
    else
    {
        _S21 = false;
    }
    if(_S21)
    {
        _S21 = (abs(dot(params_0.cell0_0.xyz, cross(params_0.cell1_0.xyz, params_0.cell2_0.xyz)))) > 1.49011611938476562e-08f;
    }
    else
    {
        _S21 = false;
    }
    return _S21;
}

fn atom_valid_0( a_0 : ptr<function, Atom_std430_0>) -> bool
{
    var _S22 : bool;
    if(finite4_0((*a_0).position_0))
    {
        _S22 = finite4_0((*a_0).p0_0);
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = finite4_0((*a_0).p1_0);
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = finite4_0((*a_0).p2_0);
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = ((*a_0).p0_0.z) > 0.0f;
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = ((*a_0).p0_0.w) > 0.0f;
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = ((*a_0).p1_0.w) >= 0.0f;
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = ((*a_0).p2_0.x) > 0.0f;
    }
    else
    {
        _S22 = false;
    }
    return _S22;
}

fn translation_0( index_0 : u32) -> vec3<f32>
{
    var _S23 : vec3<f32> = vec3<f32>(images_0[index_0].xyz);
    return params_0.cell0_0.xyz * vec3<f32>(_S23.x) + params_0.cell1_0.xyz * vec3<f32>(_S23.y) + params_0.cell2_0.xyz * vec3<f32>(_S23.z);
}

fn erf_value_0( x_1 : f32) -> f32
{
    var _S24 : f32 = abs(x_1);
    if(_S24 == 0.0f)
    {
        return 0.0f;
    }
    var _S25 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S24);
    return f32((i32(sign((x_1))))) * (1.0f - _S25 * (0.25482958555221558f + _S25 * (-0.2844967246055603f + _S25 * (1.42141377925872803f + _S25 * (-1.45315206050872803f + _S25 * 1.06140542030334473f)))) * exp(- _S24 * _S24));
}

fn count_value_0( r_0 : f32,  rcov_0 : f32) -> vec2<f32>
{
    var _S26 : f32 = - (params_0.global_values_0.w / pow(rcov_0, params_0.options_0.x));
    var _S27 : f32 = _S26 * (r_0 - rcov_0);
    return vec2<f32>(0.5f * (1.0f + erf_value_0(_S27)), _S26 / 1.7724539041519165f * exp(- _S27 * _S27));
}

fn add2_0( sum_0 : ptr<function, vec2<f32>>,  error_0 : ptr<function, vec2<f32>>,  value_1 : vec2<f32>)
{
    var _S28 : vec2<f32> = value_1 - (*error_0);
    var _S29 : vec2<f32> = (*sum_0) + _S28;
    (*error_0) = _S29 - (*sum_0) - _S28;
    (*sum_0) = _S29;
    return;
}

fn initialize_atom_0( i_0 : u32)
{
    if(i_0 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S30 : bool = layout_ok_0();
    if(!_S30)
    {
        var _S31 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S32 : vec4<f32> = vec4<f32>(0.0f);
    states_0[i_0].descriptor_0 = _S32;
    states_0[i_0].chain_0 = _S32;
    states_0[i_0].adjoints_0 = _S32;
    var _S33 : Atom_std430_0 = atoms_0[i_0];
    var _S34 : bool;
    if(!parameters_valid_0())
    {
        _S34 = true;
    }
    else
    {
        var _S35 : bool = atom_valid_0(&(_S33));
        _S34 = !_S35;
    }
    if(_S34)
    {
        var _S36 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S37 : vec2<f32> = vec2<f32>(0.0f);
    var sums_0 : vec2<f32> = _S37;
    var errors_0 : vec2<f32> = _S37;
    var j_0 : u32 = u32(0);
    for(;;)
    {
        if(j_0 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S38 : Atom_std430_0 = atoms_0[j_0];
        var _S39 : bool = atom_valid_0(&(_S38));
        if(!_S39)
        {
            var _S40 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        var _S41 : f32 = _S38.p2_0.y - _S33.p2_0.y;
        var _S42 : f32 = _S33.p2_0.x + _S38.p2_0.x;
        var image_0 : u32 = u32(0);
        for(;;)
        {
            if(image_0 < (params_0.counts_0.w))
            {
            }
            else
            {
                break;
            }
            var _S43 : vec3<f32> = _S33.position_0.xyz - _S38.position_0.xyz - translation_0(params_0.counts_0.z + image_0);
            var _S44 : f32 = dot(_S43, _S43);
            if(_S44 < 9.999999960041972e-13f)
            {
                _S34 = true;
            }
            else
            {
                _S34 = _S44 > (params_0.global_values_0.z * params_0.global_values_0.z);
            }
            if(_S34)
            {
                image_0 = image_0 + u32(1);
                continue;
            }
            add2_0(&(sums_0), &(errors_0), vec2<f32>(count_value_0(sqrt(_S44), _S42).x) * vec2<f32>(1.0f, _S41));
            image_0 = image_0 + u32(1);
        }
        j_0 = j_0 + u32(1);
    }
    var _S45 : f32 = sums_0.x - errors_0.x;
    var _S46 : f32 = sums_0.y - errors_0.y + params_0.options_0.y / f32(params_0.counts_0.x);
    var _S47 : f32 = _S33.p0_0.z;
    var _S48 : f32 = - _S47 * params_0.global_values_0.x / pow(_S33.p0_0.w, params_0.options_0.x);
    var _S49 : f32 = _S47 + _S48 * _S45;
    var _S50 : f32 = _S33.p0_0.x + _S33.p0_0.y * _S46;
    var _S51 : f32 = - _S33.p1_0.x + _S33.p1_0.y * _S45 + _S33.p1_0.z * _S46 + _S33.position_0.w;
    if(_S49 <= 0.0f)
    {
        _S34 = true;
    }
    else
    {
        _S34 = !finite4_0(vec4<f32>(_S49, _S50, _S51, _S45));
    }
    if(_S34)
    {
        var _S52 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    states_0[i_0].descriptor_0 = vec4<f32>(_S49, _S50, _S51, _S45);
    states_0[i_0].chain_0 = vec4<f32>(_S46, _S48, 0.0f, 0.0f);
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_descriptors_main( _S53 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    initialize_atom_0(gid_0.x + gid_0.y * _S53.grid_0.x * u32(64));
    return;
}

fn valid_pair_0( p_0 : ptr<function, Pair_std430_0>) -> bool
{
    var _S54 : vec4<u32> = (*p_0).topology_0;
    var _S55 : bool;
    if(range_ok_0((*p_0).topology_0.x, u32(27)))
    {
        _S55 = (_S54.y) == (u32(1) + countOneBits(_S54.w));
    }
    else
    {
        _S55 = false;
    }
    if(_S55)
    {
        _S55 = (_S54.z) < u32(27);
    }
    else
    {
        _S55 = false;
    }
    if(_S55)
    {
        _S55 = (_S54.w) < u32(134217728);
    }
    else
    {
        _S55 = false;
    }
    if(_S55)
    {
        _S55 = (((_S54.w) & (((u32(1) << ((_S54.z))))))) == u32(0);
    }
    else
    {
        _S55 = false;
    }
    if(_S55)
    {
        _S55 = finite4_0((*p_0).values_0);
    }
    else
    {
        _S55 = false;
    }
    if(_S55)
    {
        _S55 = ((*p_0).values_0.x) > 0.0f;
    }
    else
    {
        _S55 = false;
    }
    return _S55;
}

fn next_ws_0( p_1 : ptr<function, Pair_std430_0>,  ordinal_0 : u32,  bits_0 : ptr<function, u32>) -> vec3<f32>
{
    var _S56 : vec4<u32> = (*p_1).topology_0;
    var _S57 : u32 = (*p_1).topology_0.z;
    var index_1 : u32;
    if(ordinal_0 != u32(0))
    {
        var _S58 : u32 = firstbitlow_0((*bits_0));
        (*bits_0) = ((*bits_0) & (((*bits_0) - u32(1))));
        index_1 = _S58;
    }
    else
    {
        index_1 = _S57;
    }
    return translation_0(_S56.x + index_1);
}

fn kernel_0( r_1 : f32,  gamma_0 : f32,  rvdw_0 : f32,  capi_0 : f32,  capj_0 : f32) -> vec4<f32>
{
    var _S59 : f32 = params_0.global_values_0.y / rvdw_0;
    var _S60 : f32 = - _S59 * (r_1 - rvdw_0);
    var _S61 : f32 = sqrt(capi_0 * capj_0);
    var _S62 : f32 = 0.5f * _S61 * (1.0f + erf_value_0(_S60));
    var _S63 : f32 = - _S61 * _S59 / 1.7724539041519165f * exp(- _S60 * _S60);
    var _S64 : f32 = erf_value_0(gamma_0 * r_1) / r_1;
    return vec4<f32>(_S62, - _S62 * _S64, _S63, - _S63 * _S64 - _S62 * (2.0f * gamma_0 / 1.7724539041519165f * exp(- gamma_0 * gamma_0 * r_1 * r_1) / r_1 - _S64 / r_1));
}

fn prepare_pair_0( index_2 : u32)
{
    var _S65 : bool = layout_ok_0();
    if(!_S65)
    {
        var _S66 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S67 : u32 = params_0.counts_0.x;
    if(index_2 >= (_S67 * _S67))
    {
        return;
    }
    var _S68 : vec2<f32> = vec2<f32>(0.0f);
    couplings_0[index_2] = _S68;
    var _S69 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S69 != u32(0))
    {
        return;
    }
    var _S70 : u32 = index_2 / _S67;
    var _S71 : u32 = index_2 % _S67;
    var _S72 : Pair_std430_0 = pairs_0[index_2];
    var _S73 : bool = valid_pair_0(&(_S72));
    if(!_S73)
    {
        var _S74 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S75 : Atom_std430_0 = atoms_0[_S70];
    var _S76 : Atom_std430_0 = atoms_0[_S71];
    var _S77 : f32 = states_0[_S70].descriptor_0.x;
    var _S78 : f32 = states_0[_S71].descriptor_0.x;
    var _S79 : f32 = inverseSqrt(_S77 * _S77 + _S78 * _S78);
    var sum_1 : vec2<f32> = _S68;
    var error_1 : vec2<f32> = _S68;
    var _S80 : u32 = _S72.topology_0.y;
    var _S81 : f32 = 1.0f / f32(_S80);
    var bits_1 : u32 = _S72.topology_0.w;
    var ws_0 : u32 = u32(0);
    for(;;)
    {
        if(ws_0 < _S80)
        {
        }
        else
        {
            break;
        }
        var _S82 : vec3<f32> = next_ws_0(&(_S72), ws_0, &(bits_1));
        var _S83 : vec3<f32> = select(_S75.position_0.xyz - _S76.position_0.xyz - _S82, _S82, _S70 == _S71);
        var image_1 : u32 = u32(0);
        for(;;)
        {
            if(image_1 < (params_0.ranges_0.y))
            {
            }
            else
            {
                break;
            }
            var _S84 : f32 = length(_S83 + translation_0(params_0.ranges_0.x + image_1));
            if(_S84 < 1.49011611938476562e-08f)
            {
                image_1 = image_1 + u32(1);
                continue;
            }
            add2_0(&(sum_1), &(error_1), vec2<f32>(_S81) * kernel_0(_S84, _S79, _S72.values_0.x, _S75.p1_0.w, _S76.p1_0.w).xy);
            image_1 = image_1 + u32(1);
        }
        ws_0 = ws_0 + u32(1);
    }
    var _S85 : vec2<f32> = sum_1 - error_1;
    if(!finite4_0(vec4<f32>(_S85, 0.0f, 0.0f)))
    {
        var _S86 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    couplings_0[index_2] = _S85;
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_couplings_main( _S87 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    prepare_pair_0(gid_1.x + gid_1.y * _S87.grid_1.x * u32(64));
    return;
}

fn assemble_0( i_1 : u32)
{
    var _S88 : bool = layout_ok_0();
    if(!_S88)
    {
        var _S89 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S90 : u32 = params_0.counts_0.x;
    var _S91 : u32 = _S90 + u32(1);
    if(i_1 >= _S91)
    {
        return;
    }
    var j_1 : u32;
    if(i_1 == _S90)
    {
        j_1 = u32(0);
        for(;;)
        {
            if(j_1 < _S90)
            {
            }
            else
            {
                break;
            }
            system_0[i_1 * _S91 + j_1] = 1.0f;
            j_1 = j_1 + u32(1);
        }
        system_0[i_1 * _S91 + _S90] = 0.0f;
        states_0[i_1].solve_0 = vec4<f32>(params_0.options_0.y, 0.0f, 0.0f, 0.0f);
        return;
    }
    var _S92 : vec2<f32> = vec2<f32>(0.0f);
    var sums_1 : vec2<f32> = _S92;
    var errors_1 : vec2<f32> = _S92;
    var _S93 : f32 = states_0[i_1].descriptor_0.z;
    j_1 = u32(0);
    for(;;)
    {
        if(j_1 < _S90)
        {
        }
        else
        {
            break;
        }
        var _S94 : vec2<f32> = couplings_0[i_1 * _S90 + j_1];
        system_0[i_1 * _S91 + j_1] = couplings_0[i_1 * _S90 + j_1].y;
        var _S95 : f32 = _S94.x;
        add2_0(&(sums_1), &(errors_1), vec2<f32>(_S95, select(_S95 * (_S93 - states_0[j_1].descriptor_0.z), 0.0f, i_1 == j_1)));
        j_1 = j_1 + u32(1);
    }
    var _S96 : vec2<f32> = sums_1 - errors_1;
    var _S97 : f32 = _S96.x;
    states_0[i_1].chain_0[i32(2)] = _S97;
    states_0[i_1].solve_0[i32(0)] = _S96.y;
    var _S98 : u32 = i_1 * _S91;
    system_0[_S98 + i_1] = system_0[_S98 + i_1] + (_S97 * (states_0[i_1].descriptor_0.y + 0.79788458347320557f / states_0[i_1].descriptor_0.x) + 1.0f);
    system_0[_S98 + _S90] = 1.0f;
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_system_main( _S99 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    assemble_0(gid_2.x + gid_2.y * _S99.grid_2.x * u32(64));
    return;
}

fn add4_0( sum_2 : ptr<function, vec4<f32>>,  error_2 : ptr<function, vec4<f32>>,  value_2 : vec4<f32>)
{
    var _S100 : vec4<f32> = value_2 - (*error_2);
    var _S101 : vec4<f32> = (*sum_2) + _S100;
    (*error_2) = _S101 - (*sum_2) - _S100;
    (*sum_2) = _S101;
    return;
}

struct Response_0
{
     gi_0 : vec4<f32>,
     gj_0 : vec4<f32>,
     gk_0 : vec4<f32>,
     sigma0_0 : vec4<f32>,
     sigma1_0 : vec4<f32>,
     sigma2_0 : vec4<f32>,
     cn_0 : vec4<f32>,
     q_0 : vec4<f32>,
};

fn reverse_0( i_2 : u32)
{
    var _S102 : bool = layout_ok_0();
    if(!_S102)
    {
        var _S103 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S104 : u32 = params_0.counts_0.x;
    if(i_2 >= _S104)
    {
        return;
    }
    var _S105 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S105;
    result_0.gj_0 = _S105;
    result_0.gk_0 = _S105;
    result_0.sigma0_0 = _S105;
    result_0.sigma1_0 = _S105;
    result_0.sigma2_0 = _S105;
    result_0.cn_0 = _S105;
    result_0.q_0 = _S105;
    response_0[i_2].gi_0 = _S105;
    response_0[i_2].gj_0 = _S105;
    response_0[i_2].gk_0 = _S105;
    response_0[i_2].sigma0_0 = _S105;
    response_0[i_2].sigma1_0 = _S105;
    response_0[i_2].sigma2_0 = _S105;
    response_0[i_2].cn_0 = _S105;
    response_0[i_2].q_0 = _S105;
    states_0[i_2].adjoints_0[i32(0)] = 0.0f;
    states_0[i_2].adjoints_0[i32(1)] = 0.0f;
    var _S106 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S106 != u32(0))
    {
        return;
    }
    var _S107 : Atom_std430_0 = atoms_0[i_2];
    var _S108 : State_std430_0 = states_0[i_2];
    var _S109 : f32 = states_0[i_2].descriptor_0.x;
    var _S110 : f32 = states_0[i_2].solve_0.z;
    var _S111 : f32 = states_0[i_2].solve_0.w;
    var _S112 : f32 = states_0[i_2].descriptor_0.y + 0.79788458347320557f / _S109;
    var gradient_0 : vec4<f32> = _S105;
    var gradient_error_0 : vec4<f32> = _S105;
    var sigma_0 : array<vec4<f32>, i32(3)>;
    sigma_0[i32(0)] = _S105;
    sigma_0[i32(1)] = _S105;
    sigma_0[i32(2)] = _S105;
    var sigma_error_0 : array<vec4<f32>, i32(3)>;
    sigma_error_0[i32(0)] = _S105;
    sigma_error_0[i32(1)] = _S105;
    sigma_error_0[i32(2)] = _S105;
    var _S113 : f32 = _S111 * _S110;
    var _S114 : f32 = states_0[i_2].chain_0.z;
    var _S115 : f32 = _S109 * _S109;
    var _S116 : f32 = _S113 * _S114 * 0.79788458347320557f / _S115;
    var _S117 : f32 = - _S111 * _S110;
    var _S118 : f32 = _S117 * _S114;
    var j_2 : u32 = u32(0);
    var adj_chi_0 : f32 = 0.0f;
    var adj_radius_0 : f32 = _S116;
    for(;;)
    {
        if(j_2 < _S104)
        {
        }
        else
        {
            break;
        }
        var _S119 : Atom_std430_0 = atoms_0[j_2];
        var _S120 : f32 = states_0[j_2].descriptor_0.x;
        var _S121 : f32 = states_0[j_2].solve_0.z;
        var _S122 : f32 = states_0[j_2].solve_0.w;
        var _S123 : u32 = i_2 * _S104 + j_2;
        var _S124 : Pair_std430_0 = pairs_0[_S123];
        var _S125 : f32 = inverseSqrt(_S115 + _S120 * _S120);
        var _S126 : bool = i_2 == j_2;
        var _S127 : f32 = _S111 - _S122;
        var _S128 : f32 = _S127 * (_S108.descriptor_0.z - states_0[j_2].descriptor_0.z) - _S113 * _S112 - _S122 * _S121 * (states_0[j_2].descriptor_0.y + 0.79788458347320557f / _S120);
        var _S129 : f32 = - (_S111 * _S121 + _S122 * _S110);
        var bc_0 : f32;
        var bf_0 : f32;
        if(_S126)
        {
            bc_0 = _S117 * _S112;
            bf_0 = _S117;
        }
        else
        {
            bc_0 = _S128;
            bf_0 = _S129;
        }
        var _S130 : bool = !_S126;
        if(_S130)
        {
            adj_chi_0 = adj_chi_0 + couplings_0[_S123].x * _S127;
        }
        var _S131 : u32 = _S124.topology_0.y;
        var _S132 : f32 = 1.0f / f32(_S131);
        var bits_2 : u32 = _S124.topology_0.w;
        var ws_1 : u32 = u32(0);
        for(;;)
        {
            if(ws_1 < _S131)
            {
            }
            else
            {
                break;
            }
            var _S133 : vec3<f32> = next_ws_0(&(_S124), ws_1, &(bits_2));
            var _S134 : vec3<f32> = select(_S107.position_0.xyz - _S119.position_0.xyz - _S133, _S133, _S126);
            var image_2 : u32 = u32(0);
            var adj_radius_1 : f32 = adj_radius_0;
            for(;;)
            {
                if(image_2 < (params_0.ranges_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S135 : vec3<f32> = _S134 + translation_0(params_0.ranges_0.x + image_2);
                var _S136 : f32 = length(_S135);
                if(_S136 < 1.49011611938476562e-08f)
                {
                    image_2 = image_2 + u32(1);
                    continue;
                }
                var _S137 : vec4<f32> = kernel_0(_S136, _S125, _S124.values_0.x, _S107.p1_0.w, _S119.p1_0.w);
                var _S138 : vec3<f32> = vec3<f32>((_S132 * (bc_0 * _S137.z + bf_0 * _S137.w) / _S136)) * _S135;
                if(_S130)
                {
                    add4_0(&(gradient_0), &(gradient_error_0), vec4<f32>(_S138, 0.0f));
                }
                var axis_0 : u32 = u32(0);
                for(;;)
                {
                    if(axis_0 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var sum_3 : vec4<f32> = sigma_0[axis_0];
                    var error_3 : vec4<f32> = sigma_error_0[axis_0];
                    add4_0(&(sum_3), &(error_3), vec4<f32>(vec3<f32>((select(0.5f, 1.0f, _S126) * _S138[axis_0])) * _S135, 0.0f));
                    sigma_0[axis_0] = sum_3;
                    sigma_error_0[axis_0] = error_3;
                    axis_0 = axis_0 + u32(1);
                }
                adj_radius_1 = adj_radius_1 + _S132 * bf_0 * - _S137.x * 2.0f / 1.7724539041519165f * exp(- _S125 * _S125 * _S136 * _S136) * (- select(_S109, 2.0f * _S109, _S126) * _S125 * _S125 * _S125);
                image_2 = image_2 + u32(1);
            }
            ws_1 = ws_1 + u32(1);
            adj_radius_0 = adj_radius_1;
        }
        j_2 = j_2 + u32(1);
    }
    states_0[i_2].adjoints_0[i32(0)] = _S108.chain_0.y * adj_radius_0 + _S107.p1_0.y * adj_chi_0;
    states_0[i_2].adjoints_0[i32(1)] = _S107.p0_0.y * _S118 + _S107.p1_0.z * adj_chi_0;
    var _S139 : vec4<f32> = gradient_0 - gradient_error_0;
    result_0.gi_0 = _S139;
    result_0.sigma0_0 = sigma_0[i32(0)] - sigma_error_0[i32(0)];
    result_0.sigma1_0 = sigma_0[i32(1)] - sigma_error_0[i32(1)];
    result_0.sigma2_0 = sigma_0[i32(2)] - sigma_error_0[i32(2)];
    var _S140 : bool;
    if(!finite4_0(_S139))
    {
        _S140 = true;
    }
    else
    {
        _S140 = !finite4_0(result_0.sigma0_0);
    }
    if(_S140)
    {
        _S140 = true;
    }
    else
    {
        _S140 = !finite4_0(result_0.sigma1_0);
    }
    if(_S140)
    {
        _S140 = true;
    }
    else
    {
        _S140 = !finite4_0(result_0.sigma2_0);
    }
    if(_S140)
    {
        _S140 = true;
    }
    else
    {
        _S140 = !finite4_0(states_0[i_2].adjoints_0);
    }
    if(_S140)
    {
        var _S141 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    response_0[i_2].gi_0 = result_0.gi_0;
    response_0[i_2].gj_0 = result_0.gj_0;
    response_0[i_2].gk_0 = result_0.gk_0;
    response_0[i_2].sigma0_0 = result_0.sigma0_0;
    response_0[i_2].sigma1_0 = result_0.sigma1_0;
    response_0[i_2].sigma2_0 = result_0.sigma2_0;
    response_0[i_2].cn_0 = result_0.cn_0;
    response_0[i_2].q_0 = result_0.q_0;
    return;
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_eeqbc_reverse_main( _S142 : computeInput_3, @builtin(global_invocation_id) gid_3 : vec3<u32>)
{
    reverse_0(gid_3.x + gid_3.y * _S142.grid_3.x * u32(64));
    return;
}

fn reverse_cn_0( i_3 : u32)
{
    var _S143 : bool;
    var _S144 : bool = layout_ok_0();
    if(!_S144)
    {
        var _S145 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S146 : u32 = params_0.counts_0.x;
    if(i_3 >= _S146)
    {
        return;
    }
    var _S147 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S147 != u32(0))
    {
        var _S148 : vec4<f32> = vec4<f32>(0.0f);
        response_0[i_3].gi_0 = _S148;
        response_0[i_3].gj_0 = _S148;
        response_0[i_3].gk_0 = _S148;
        response_0[i_3].sigma0_0 = _S148;
        response_0[i_3].sigma1_0 = _S148;
        response_0[i_3].sigma2_0 = _S148;
        response_0[i_3].cn_0 = _S148;
        response_0[i_3].q_0 = _S148;
        return;
    }
    var _S149 : Atom_std430_0 = atoms_0[i_3];
    var _S150 : vec2<f32> = states_0[i_3].adjoints_0.xy;
    var result_1 : Response_0;
    result_1.gi_0 = response_0[i_3].gi_0;
    result_1.gj_0 = response_0[i_3].gj_0;
    result_1.gk_0 = response_0[i_3].gk_0;
    result_1.sigma0_0 = response_0[i_3].sigma0_0;
    result_1.sigma1_0 = response_0[i_3].sigma1_0;
    result_1.sigma2_0 = response_0[i_3].sigma2_0;
    result_1.cn_0 = response_0[i_3].cn_0;
    result_1.q_0 = response_0[i_3].q_0;
    var _S151 : vec4<f32> = vec4<f32>(0.0f);
    var gradient_1 : vec4<f32> = _S151;
    var ge_0 : vec4<f32> = _S151;
    var sigma_1 : array<vec4<f32>, i32(3)>;
    sigma_1[i32(0)] = _S151;
    sigma_1[i32(1)] = _S151;
    sigma_1[i32(2)] = _S151;
    var se_0 : array<vec4<f32>, i32(3)>;
    se_0[i32(0)] = _S151;
    se_0[i32(1)] = _S151;
    se_0[i32(2)] = _S151;
    var j_3 : u32 = u32(0);
    for(;;)
    {
        if(j_3 < _S146)
        {
        }
        else
        {
            break;
        }
        var _S152 : Atom_std430_0 = atoms_0[j_3];
        var _S153 : vec2<f32> = states_0[j_3].adjoints_0.xy;
        var _S154 : f32 = _S150.x + _S153.x + (_S152.p2_0.y - _S149.p2_0.y) * (_S150.y - _S153.y);
        var image_3 : u32 = u32(0);
        for(;;)
        {
            if(image_3 < (params_0.counts_0.w))
            {
            }
            else
            {
                break;
            }
            var _S155 : vec3<f32> = _S149.position_0.xyz - _S152.position_0.xyz - translation_0(params_0.counts_0.z + image_3);
            var _S156 : f32 = dot(_S155, _S155);
            if(_S156 < 9.999999960041972e-13f)
            {
                _S143 = true;
            }
            else
            {
                _S143 = _S156 > (params_0.global_values_0.z * params_0.global_values_0.z);
            }
            if(_S143)
            {
                image_3 = image_3 + u32(1);
                continue;
            }
            var _S157 : f32 = sqrt(_S156);
            var _S158 : vec3<f32> = vec3<f32>((_S154 * count_value_0(_S157, _S149.p2_0.x + _S152.p2_0.x).y / _S157)) * _S155;
            if(i_3 != j_3)
            {
                add4_0(&(gradient_1), &(ge_0), vec4<f32>(_S158, 0.0f));
            }
            var axis_1 : u32 = u32(0);
            for(;;)
            {
                if(axis_1 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var sum_4 : vec4<f32> = sigma_1[axis_1];
                var error_4 : vec4<f32> = se_0[axis_1];
                add4_0(&(sum_4), &(error_4), vec4<f32>(vec3<f32>((0.5f * _S158[axis_1])) * _S155, 0.0f));
                sigma_1[axis_1] = sum_4;
                se_0[axis_1] = error_4;
                axis_1 = axis_1 + u32(1);
            }
            image_3 = image_3 + u32(1);
        }
        j_3 = j_3 + u32(1);
    }
    var _S159 : vec4<f32> = result_1.gi_0 + (gradient_1 - ge_0);
    result_1.gi_0 = _S159;
    result_1.sigma0_0 = result_1.sigma0_0 + (sigma_1[i32(0)] - se_0[i32(0)]);
    result_1.sigma1_0 = result_1.sigma1_0 + (sigma_1[i32(1)] - se_0[i32(1)]);
    result_1.sigma2_0 = result_1.sigma2_0 + (sigma_1[i32(2)] - se_0[i32(2)]);
    if(!finite4_0(_S159))
    {
        _S143 = true;
    }
    else
    {
        _S143 = !finite4_0(result_1.sigma0_0);
    }
    if(_S143)
    {
        _S143 = true;
    }
    else
    {
        _S143 = !finite4_0(result_1.sigma1_0);
    }
    if(_S143)
    {
        _S143 = true;
    }
    else
    {
        _S143 = !finite4_0(result_1.sigma2_0);
    }
    if(_S143)
    {
        var _S160 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    response_0[i_3].gi_0 = result_1.gi_0;
    response_0[i_3].gj_0 = result_1.gj_0;
    response_0[i_3].gk_0 = result_1.gk_0;
    response_0[i_3].sigma0_0 = result_1.sigma0_0;
    response_0[i_3].sigma1_0 = result_1.sigma1_0;
    response_0[i_3].sigma2_0 = result_1.sigma2_0;
    response_0[i_3].cn_0 = result_1.cn_0;
    response_0[i_3].q_0 = result_1.q_0;
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_eeqbc_cn_reverse_main( _S161 : computeInput_4, @builtin(global_invocation_id) gid_4 : vec3<u32>)
{
    reverse_cn_0(gid_4.x + gid_4.y * _S161.grid_4.x * u32(64));
    return;
}
