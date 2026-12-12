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
@binding(9) @group(0) var<storage, read_write> canonical_positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> images_0 : array<vec4<i32>>;

@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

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

fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

fn molecular_0() -> bool
{
    return (params_0.ranges_0.z) != u32(0);
}

fn images_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&images_0), 16);
    return _S2.x;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S3 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S3))) != _S3)));
}

fn atoms_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S4.x;
}

fn states_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&states_0), 64);
    return _S5.x;
}

fn response_length_0() -> u32
{
    var _S6 : vec2<u32> = vec2<u32>(arrayLength(&response_0), 128);
    return _S6.x;
}

fn pairs_length_0() -> u32
{
    var _S7 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S7.x;
}

fn sparse_rows_0() -> bool
{
    var _S8 : bool;
    if(molecular_0())
    {
        _S8 = (params_0.ranges_0.x) != u32(0);
    }
    else
    {
        _S8 = false;
    }
    return _S8;
}

fn couplings_length_0() -> u32
{
    var _S9 : vec2<u32> = vec2<u32>(arrayLength(&couplings_0), 8);
    return _S9.x;
}

fn system_length_0() -> u32
{
    var _S10 : vec2<u32> = vec2<u32>(arrayLength(&system_0), 4);
    return _S10.x;
}

fn range_ok_0( first_0 : u32,  count_0 : u32) -> bool
{
    var _S11 : bool;
    if(first_0 <= (params_0.counts_0.y))
    {
        _S11 = count_0 <= (params_0.counts_0.y - first_0);
    }
    else
    {
        _S11 = false;
    }
    return _S11;
}

fn layout_ok_0() -> bool
{
    var _S12 : u32 = params_0.counts_0.x;
    var _S13 : bool;
    if(_S12 == u32(0))
    {
        _S13 = true;
    }
    else
    {
        _S13 = _S12 == u32(4294967295);
    }
    if(_S13)
    {
        return false;
    }
    var _S14 : u32 = _S12 + u32(1);
    if(molecular_0())
    {
        var _S15 : u32 = params_0.ranges_0.z;
        if(_S12 <= u32(65534))
        {
            _S13 = _S15 <= _S12;
        }
        else
        {
            _S13 = false;
        }
        if(_S13)
        {
            _S13 = _S12 <= (atoms_length_0());
        }
        else
        {
            _S13 = false;
        }
        if(_S13)
        {
            var _S16 : u32 = states_length_0();
            _S13 = _S14 <= _S16;
        }
        else
        {
            _S13 = false;
        }
        if(_S13)
        {
            var _S17 : u32 = response_length_0();
            _S13 = _S12 <= _S17;
        }
        else
        {
            _S13 = false;
        }
        if(_S13)
        {
            _S13 = (_S15 * (_S15 + u32(1)) / u32(2)) <= (pairs_length_0());
        }
        else
        {
            _S13 = false;
        }
        if(_S13)
        {
            _S13 = (u32(1) + u32(3) * _S12) <= (images_length_0());
        }
        else
        {
            _S13 = false;
        }
        if(_S13)
        {
            if(sparse_rows_0())
            {
                if((params_0.counts_0.w) == u32(1))
                {
                    var _S18 : u32 = couplings_length_0();
                    var _S19 : u32 = _S18 / _S12;
                    _S13 = _S12 <= _S19;
                }
                else
                {
                    _S13 = false;
                }
                if(_S13)
                {
                    var _S20 : u32 = u32(2) * _S14;
                    var _S21 : u32 = system_length_0();
                    _S13 = _S20 <= _S21;
                }
                else
                {
                    _S13 = false;
                }
            }
            else
            {
                var _S22 : u32 = _S12 * (_S12 - u32(1)) / u32(2);
                var _S23 : u32 = couplings_length_0();
                if(_S22 <= _S23)
                {
                    var _S24 : u32 = system_length_0();
                    var _S25 : u32 = _S24 / _S14;
                    _S13 = _S14 <= _S25;
                }
                else
                {
                    _S13 = false;
                }
            }
        }
        else
        {
            _S13 = false;
        }
        return _S13;
    }
    if(_S12 <= (atoms_length_0()))
    {
        var _S26 : u32 = states_length_0();
        _S13 = _S14 <= _S26;
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        var _S27 : u32 = response_length_0();
        _S13 = _S12 <= _S27;
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        var _S28 : u32 = pairs_length_0() / _S12;
        _S13 = _S12 <= _S28;
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        var _S29 : u32 = couplings_length_0();
        var _S30 : u32 = _S29 / _S12;
        _S13 = _S12 <= _S30;
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        var _S31 : u32 = system_length_0();
        var _S32 : u32 = _S31 / _S14;
        _S13 = _S14 <= _S32;
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = (params_0.counts_0.y) <= (images_length_0());
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = range_ok_0(params_0.counts_0.z, params_0.counts_0.w);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = range_ok_0(params_0.ranges_0.x, params_0.ranges_0.y);
    }
    else
    {
        _S13 = false;
    }
    return _S13;
}

fn parameters_valid_0() -> bool
{
    var _S33 : bool;
    if(finite4_0(params_0.global_values_0))
    {
        _S33 = finite4_0(params_0.options_0);
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        _S33 = finite4_0(params_0.cell0_0);
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        _S33 = finite4_0(params_0.cell1_0);
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        _S33 = finite4_0(params_0.cell2_0);
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        _S33 = (params_0.global_values_0.y) > 0.0f;
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        _S33 = (params_0.global_values_0.z) > 0.0f;
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        if(molecular_0())
        {
            _S33 = true;
        }
        else
        {
            _S33 = (abs(dot(params_0.cell0_0.xyz, cross(params_0.cell1_0.xyz, params_0.cell2_0.xyz)))) > 1.49011611938476562e-08f;
        }
    }
    else
    {
        _S33 = false;
    }
    return _S33;
}

fn atom_valid_0( a_0 : ptr<function, Atom_std430_0>) -> bool
{
    var _S34 : bool;
    if(finite4_0((*a_0).position_0))
    {
        _S34 = finite4_0((*a_0).p0_0);
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        _S34 = finite4_0((*a_0).p1_0);
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        _S34 = finite4_0((*a_0).p2_0);
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        _S34 = ((*a_0).p0_0.z) > 0.0f;
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        _S34 = ((*a_0).p0_0.w) > 0.0f;
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        _S34 = ((*a_0).p1_0.w) >= 0.0f;
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        _S34 = ((*a_0).p2_0.x) > 0.0f;
    }
    else
    {
        _S34 = false;
    }
    return _S34;
}

fn en_difference_0( a_1 : ptr<function, Atom_std430_0>,  b_0 : ptr<function, Atom_std430_0>) -> f32
{
    var _S35 : f32 = (*b_0).p2_0.y - (*a_1).p2_0.y;
    var _S36 : f32;
    if(molecular_0())
    {
        _S36 = _S35 / 3.98000001907348633f;
    }
    else
    {
        _S36 = _S35;
    }
    return _S36;
}

fn en_difference_1( a_2 : ptr<function, Atom_std430_0>,  b_1 : ptr<function, Atom_std430_0>) -> f32
{
    var _S37 : f32 = (*b_1).p2_0.y - (*a_2).p2_0.y;
    var _S38 : f32;
    if(molecular_0())
    {
        _S38 = _S37 / 3.98000001907348633f;
    }
    else
    {
        _S38 = _S37;
    }
    return _S38;
}

fn rounded3_0( value_1 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((value_1))) ^ (vec3<u32>(params_0.ranges_0.w))))));
}

fn displacement_0( i_0 : u32,  j_0 : u32,  a_3 : ptr<function, Atom_std430_0>,  b_2 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    if(!molecular_0())
    {
        return (*a_3).position_0.xyz - (*b_2).position_0.xyz;
    }
    var _S39 : u32 = u32(1) + params_0.counts_0.x + u32(2) * i_0;
    var _S40 : u32 = u32(1) + params_0.counts_0.x + u32(2) * j_0;
    return rounded3_0(rounded3_0((bitcast<vec3<f32>>((images_0[_S39].xyz))) - (bitcast<vec3<f32>>((images_0[_S40].xyz)))) + rounded3_0((bitcast<vec3<f32>>((images_0[_S39 + u32(1)].xyz))) - (bitcast<vec3<f32>>((images_0[_S40 + u32(1)].xyz)))));
}

fn displacement_1( i_1 : u32,  j_1 : u32,  a_4 : ptr<function, Atom_std430_0>,  b_3 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    if(!molecular_0())
    {
        return (*a_4).position_0.xyz - (*b_3).position_0.xyz;
    }
    var _S41 : u32 = u32(1) + params_0.counts_0.x + u32(2) * i_1;
    var _S42 : u32 = u32(1) + params_0.counts_0.x + u32(2) * j_1;
    return rounded3_0(rounded3_0((bitcast<vec3<f32>>((images_0[_S41].xyz))) - (bitcast<vec3<f32>>((images_0[_S42].xyz)))) + rounded3_0((bitcast<vec3<f32>>((images_0[_S41 + u32(1)].xyz))) - (bitcast<vec3<f32>>((images_0[_S42 + u32(1)].xyz)))));
}

fn translation_0( index_0 : u32) -> vec3<f32>
{
    var _S43 : vec3<f32> = vec3<f32>(images_0[index_0].xyz);
    return params_0.cell0_0.xyz * vec3<f32>(_S43.x) + params_0.cell1_0.xyz * vec3<f32>(_S43.y) + params_0.cell2_0.xyz * vec3<f32>(_S43.z);
}

fn erf_tail_0( a_5 : f32) -> f32
{
    var _S44 : f32 = 1.0f / (1.0f + 0.32759109139442444f * a_5);
    return _S44 * (0.25482958555221558f + _S44 * (-0.2844967246055603f + _S44 * (1.42141377925872803f + _S44 * (-1.45315206050872803f + _S44 * 1.06140542030334473f)))) * exp(- a_5 * a_5);
}

fn erf_value_0( x_1 : f32) -> f32
{
    if(x_1 == 0.0f)
    {
        return 0.0f;
    }
    return f32((i32(sign((x_1))))) * (1.0f - erf_tail_0(abs(x_1)));
}

fn one_plus_erf_0( x_2 : f32) -> f32
{
    var _S45 : bool;
    if(molecular_0())
    {
        _S45 = x_2 < 0.0f;
    }
    else
    {
        _S45 = false;
    }
    if(_S45)
    {
        return erf_tail_0(- x_2);
    }
    return 1.0f + erf_value_0(x_2);
}

fn count_value_0( r_0 : f32,  rcov_0 : f32) -> vec2<f32>
{
    var _S46 : f32 = - (params_0.global_values_0.w / pow(rcov_0, params_0.options_0.x));
    var _S47 : f32 = _S46 * (r_0 - rcov_0);
    return vec2<f32>(0.5f * one_plus_erf_0(_S47), _S46 / 1.7724539041519165f * exp(- _S47 * _S47));
}

fn add2_0( sum_0 : ptr<function, vec2<f32>>,  error_0 : ptr<function, vec2<f32>>,  value_2 : vec2<f32>)
{
    if(molecular_0())
    {
        var _S48 : vec2<u32> = vec2<u32>(params_0.ranges_0.w);
        var _S49 : vec2<f32> = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((value_2 - (*error_0)))) ^ (_S48)))));
        var _S50 : vec2<f32> = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>(((*sum_0) + _S49))) ^ (_S48)))));
        (*error_0) = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((_S50 - (*sum_0)))) ^ (_S48))))) - _S49;
        (*sum_0) = _S50;
        return;
    }
    var _S51 : vec2<f32> = value_2 - (*error_0);
    var _S52 : vec2<f32> = (*sum_0) + _S51;
    (*error_0) = _S52 - (*sum_0) - _S51;
    (*sum_0) = _S52;
    return;
}

fn add2_1( sum_1 : ptr<function, vec2<f32>>,  error_1 : ptr<function, vec2<f32>>,  value_3 : vec2<f32>)
{
    if(molecular_0())
    {
        var _S53 : vec2<u32> = vec2<u32>(params_0.ranges_0.w);
        var _S54 : vec2<f32> = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((value_3 - (*error_1)))) ^ (_S53)))));
        var _S55 : vec2<f32> = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>(((*sum_1) + _S54))) ^ (_S53)))));
        (*error_1) = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((_S55 - (*sum_1)))) ^ (_S53))))) - _S54;
        (*sum_1) = _S55;
        return;
    }
    var _S56 : vec2<f32> = value_3 - (*error_1);
    var _S57 : vec2<f32> = (*sum_1) + _S56;
    (*error_1) = _S57 - (*sum_1) - _S56;
    (*sum_1) = _S57;
    return;
}

fn initialize_atom_0( i_2 : u32)
{
    if(i_2 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S58 : bool = layout_ok_0();
    if(!_S58)
    {
        var _S59 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S60 : vec4<f32> = vec4<f32>(0.0f);
    states_0[i_2].descriptor_0 = _S60;
    states_0[i_2].chain_0 = _S60;
    states_0[i_2].adjoints_0 = _S60;
    var _S61 : Atom_std430_0 = atoms_0[i_2];
    var _S62 : bool;
    if(!parameters_valid_0())
    {
        _S62 = true;
    }
    else
    {
        var _S63 : bool = atom_valid_0(&(_S61));
        _S62 = !_S63;
    }
    if(_S62)
    {
        var _S64 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S65 : vec2<f32> = vec2<f32>(0.0f);
    var sums_0 : vec2<f32> = _S65;
    var errors_0 : vec2<f32> = _S65;
    var _S66 : u32 = i_2 * params_0.counts_0.x;
    var j_2 : u32 = u32(0);
    var neighbors_0 : u32 = u32(0);
    for(;;)
    {
        if(j_2 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S67 : Atom_std430_0 = atoms_0[j_2];
        var _S68 : bool = atom_valid_0(&(_S67));
        if(!_S68)
        {
            var _S69 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        var _S70 : bool = molecular_0();
        if(_S70)
        {
            _S62 = i_2 == j_2;
        }
        else
        {
            _S62 = false;
        }
        var neighbors_1 : u32;
        if(_S62)
        {
            neighbors_1 = neighbors_0;
            j_2 = j_2 + u32(1);
            neighbors_0 = neighbors_1;
            continue;
        }
        var _S71 : f32 = en_difference_0(&(_S61), &(_S67));
        var _S72 : f32 = _S61.p2_0.x + _S67.p2_0.x;
        var _S73 : vec3<f32> = displacement_0(i_2, j_2, &(_S61), &(_S67));
        var image_0 : u32 = u32(0);
        neighbors_1 = neighbors_0;
        for(;;)
        {
            if(image_0 < (params_0.counts_0.w))
            {
            }
            else
            {
                break;
            }
            var v_0 : vec3<f32>;
            if(!_S70)
            {
                v_0 = _S73 - translation_0(params_0.counts_0.z + image_0);
            }
            else
            {
                v_0 = _S73;
            }
            var _S74 : f32 = dot(v_0, v_0);
            var _S75 : bool;
            if(_S70)
            {
                if(!finite4_0(vec4<f32>(v_0, _S74)))
                {
                    _S75 = true;
                }
                else
                {
                    _S75 = _S74 < 9.999999960041972e-13f;
                }
            }
            else
            {
                _S75 = false;
            }
            if(_S75)
            {
                var _S76 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                return;
            }
            var _S77 : bool;
            if(sparse_rows_0())
            {
                _S77 = _S74 <= system_0[i32(0)];
            }
            else
            {
                _S77 = false;
            }
            if(_S77)
            {
                var neighbors_2 : u32 = neighbors_1 + u32(1);
                couplings_0[_S66 + neighbors_2] = vec2<f32>(f32(j_2), sqrt(_S74));
                neighbors_1 = neighbors_2;
            }
            var _S78 : bool;
            if(_S74 < 9.999999960041972e-13f)
            {
                _S78 = true;
            }
            else
            {
                _S78 = _S74 > (params_0.global_values_0.z * params_0.global_values_0.z);
            }
            if(_S78)
            {
                image_0 = image_0 + u32(1);
                continue;
            }
            add2_0(&(sums_0), &(errors_0), vec2<f32>(count_value_0(sqrt(_S74), _S72).x) * vec2<f32>(1.0f, _S71));
            image_0 = image_0 + u32(1);
        }
        j_2 = j_2 + u32(1);
        neighbors_0 = neighbors_1;
    }
    if(sparse_rows_0())
    {
        couplings_0[_S66] = vec2<f32>(f32(neighbors_0), 0.0f);
    }
    var _S79 : f32 = sums_0.x - errors_0.x;
    var _S80 : f32 = sums_0.y - errors_0.y + params_0.options_0.y / f32(params_0.counts_0.x);
    var _S81 : f32 = _S61.p0_0.z;
    var _S82 : f32 = - _S81 * params_0.global_values_0.x / pow(_S61.p0_0.w, params_0.options_0.x);
    var _S83 : f32 = _S81 + _S82 * _S79;
    var _S84 : f32 = _S61.p0_0.x + _S61.p0_0.y * _S80;
    var _S85 : f32 = - _S61.p1_0.x + _S61.p1_0.y * _S79 + _S61.p1_0.z * _S80 + _S61.position_0.w;
    if(_S83 <= 0.0f)
    {
        _S62 = true;
    }
    else
    {
        _S62 = !finite4_0(vec4<f32>(_S83, _S84, _S85, _S79));
    }
    if(_S62)
    {
        var _S86 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    states_0[i_2].descriptor_0 = vec4<f32>(_S83, _S84, _S85, _S79);
    states_0[i_2].chain_0 = vec4<f32>(_S80, _S82, 0.0f, 0.0f);
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_finite_descriptors_main( _S87 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S88 : u32 = gid_0.x + gid_0.y * _S87.grid_0.x * u32(64);
    if(_S88 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S89 : u32 = u32(1) + params_0.counts_0.x + u32(2) * _S88;
    var _S90 : vec2<u32> = vec2<u32>(arrayLength(&canonical_positions_0), 16);
    var count_1 : u32 = _S90.x;
    var _S91 : bool;
    if(!molecular_0())
    {
        _S91 = true;
    }
    else
    {
        _S91 = _S88 >= count_1;
    }
    if(_S91)
    {
        _S91 = true;
    }
    else
    {
        _S91 = (_S89 + u32(1)) >= (images_length_0());
    }
    if(_S91)
    {
        var _S92 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S93 : vec4<f32> = vec4<f32>((bitcast<vec3<f32>>((images_0[_S89].xyz))) + (bitcast<vec3<f32>>((images_0[_S89 + u32(1)].xyz))), 0.0f);
    if(!finite4_0(_S93))
    {
        var _S94 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    canonical_positions_0[_S88] = _S93;
    initialize_atom_0(_S88);
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_descriptors_main( _S95 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    initialize_atom_0(gid_1.x + gid_1.y * _S95.grid_1.x * u32(64));
    return;
}

fn molecular_vdw_0( a_6 : ptr<function, Atom_std430_0>,  b_4 : ptr<function, Atom_std430_0>) -> f32
{
    var _S96 : f32 = (*a_6).position_0.x;
    var _S97 : f32 = (*b_4).position_0.x;
    var _S98 : u32 = u32(max(_S96, _S97));
    return pairs_0[_S98 * (_S98 + u32(1)) / u32(2) + u32(min(_S96, _S97))].values_0.x * 0.5f * ((*a_6).position_0.y + (*b_4).position_0.y);
}

fn coupling_terms_0( r_1 : f32,  gamma_0 : f32,  rvdw_0 : f32,  capi_0 : f32,  capj_0 : f32) -> vec2<f32>
{
    return vec2<f32>(0.5f * sqrt(capi_0 * capj_0) * one_plus_erf_0(- (params_0.global_values_0.y / rvdw_0) * (r_1 - rvdw_0)), erf_value_0(gamma_0 * r_1) / r_1);
}

fn valid_pair_0( p_0 : ptr<function, Pair_std430_0>) -> bool
{
    var _S99 : vec4<u32> = (*p_0).topology_0;
    var _S100 : bool;
    if(range_ok_0((*p_0).topology_0.x, u32(27)))
    {
        _S100 = (_S99.y) == (u32(1) + countOneBits(_S99.w));
    }
    else
    {
        _S100 = false;
    }
    if(_S100)
    {
        _S100 = (_S99.z) < u32(27);
    }
    else
    {
        _S100 = false;
    }
    if(_S100)
    {
        _S100 = (_S99.w) < u32(134217728);
    }
    else
    {
        _S100 = false;
    }
    if(_S100)
    {
        _S100 = (((_S99.w) & (((u32(1) << ((_S99.z))))))) == u32(0);
    }
    else
    {
        _S100 = false;
    }
    if(_S100)
    {
        _S100 = finite4_0((*p_0).values_0);
    }
    else
    {
        _S100 = false;
    }
    if(_S100)
    {
        _S100 = ((*p_0).values_0.x) > 0.0f;
    }
    else
    {
        _S100 = false;
    }
    return _S100;
}

fn next_ws_0( p_1 : ptr<function, Pair_std430_0>,  ordinal_0 : u32,  bits_0 : ptr<function, u32>) -> vec3<f32>
{
    var _S101 : vec4<u32> = (*p_1).topology_0;
    var _S102 : u32 = (*p_1).topology_0.z;
    var index_1 : u32;
    if(ordinal_0 != u32(0))
    {
        var _S103 : u32 = firstbitlow_0((*bits_0));
        (*bits_0) = ((*bits_0) & (((*bits_0) - u32(1))));
        index_1 = _S103;
    }
    else
    {
        index_1 = _S102;
    }
    return translation_0(_S101.x + index_1);
}

struct Pair_0
{
     topology_0 : vec4<u32>,
     values_0 : vec4<f32>,
};

fn next_ws_1( p_2 : Pair_0,  ordinal_1 : u32,  bits_1 : ptr<function, u32>) -> vec3<f32>
{
    var _S104 : u32 = p_2.topology_0.z;
    var index_2 : u32;
    if(ordinal_1 != u32(0))
    {
        var _S105 : u32 = firstbitlow_0((*bits_1));
        (*bits_1) = ((*bits_1) & (((*bits_1) - u32(1))));
        index_2 = _S105;
    }
    else
    {
        index_2 = _S104;
    }
    return translation_0(p_2.topology_0.x + index_2);
}

fn prepare_pair_0( index_3 : u32)
{
    var _S106 : bool = layout_ok_0();
    if(!_S106)
    {
        var _S107 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S108 : u32 = params_0.counts_0.x;
    var k_0 : u32;
    var _S109 : bool;
    if(sparse_rows_0())
    {
        if(index_3 != u32(0))
        {
            return;
        }
        var _S110 : u32 = params_0.ranges_0.z;
        var radius_0 : f32 = 0.0f;
        k_0 = u32(0);
        for(;;)
        {
            if(k_0 < (_S110 * (_S110 + u32(1)) / u32(2)))
            {
            }
            else
            {
                break;
            }
            var _S111 : Pair_std430_0 = pairs_0[k_0];
            var _S112 : f32 = _S111.values_0.x * 0.5f * (_S111.values_0.y + _S111.values_0.z);
            if(!(_S112 > 0.0f))
            {
                _S109 = true;
            }
            else
            {
                _S109 = !finite4_0(_S111.values_0);
            }
            if(_S109)
            {
                var _S113 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            var _S114 : f32 = max(radius_0, _S112);
            var _S115 : u32 = k_0 + u32(1);
            radius_0 = _S114;
            k_0 = _S115;
        }
        var _S116 : f32 = radius_0 * (1.0f + 8.0f / params_0.global_values_0.y);
        system_0[i32(0)] = _S116 * _S116;
        return;
    }
    var _S117 : bool = molecular_0();
    if(_S117)
    {
        k_0 = _S108 * (_S108 - u32(1)) / u32(2);
    }
    else
    {
        k_0 = _S108 * _S108;
    }
    if(index_3 >= k_0)
    {
        return;
    }
    var _S118 : vec2<f32> = vec2<f32>(0.0f);
    couplings_0[index_3] = _S118;
    var _S119 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S119 != u32(0))
    {
        return;
    }
    if(_S117)
    {
        var i_3 : u32 = u32((sqrt(8.0f * f32(index_3) + 1.0f) + 1.0f) * 0.5f);
        var _S120 : u32 = i_3 - u32(1);
        if((i_3 * _S120 / u32(2)) > index_3)
        {
            k_0 = _S120;
        }
        else
        {
            k_0 = i_3;
        }
        var _S121 : u32 = k_0 + u32(1);
        if((k_0 * _S121 / u32(2)) <= index_3)
        {
            k_0 = _S121;
        }
        var _S122 : u32 = index_3 - k_0 * (k_0 - u32(1)) / u32(2);
        var _S123 : Atom_std430_0 = atoms_0[k_0];
        var _S124 : Atom_std430_0 = atoms_0[_S122];
        var _S125 : vec3<f32> = displacement_1(k_0, _S122, &(_S123), &(_S124));
        var _S126 : f32 = length(_S125);
        var _S127 : f32 = states_0[k_0].descriptor_0.x;
        var _S128 : f32 = states_0[_S122].descriptor_0.x;
        var _S129 : f32 = molecular_vdw_0(&(_S123), &(_S124));
        var _S130 : f32 = inverseSqrt(_S127 * _S127 + _S128 * _S128);
        var _S131 : vec2<f32> = coupling_terms_0(_S126, _S130, _S129, _S123.p1_0.w, _S124.p1_0.w);
        if(!(_S129 > 0.0f))
        {
            _S109 = true;
        }
        else
        {
            _S109 = !finite4_0(vec4<f32>(_S131, _S126, _S129));
        }
        if(_S109)
        {
            var _S132 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        couplings_0[index_3] = _S131;
        return;
    }
    var _S133 : u32 = index_3 / _S108;
    var _S134 : u32 = index_3 % _S108;
    var _S135 : Pair_std430_0 = pairs_0[index_3];
    var _S136 : bool = valid_pair_0(&(_S135));
    if(!_S136)
    {
        var _S137 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S138 : Atom_std430_0 = atoms_0[_S133];
    var _S139 : Atom_std430_0 = atoms_0[_S134];
    var _S140 : f32 = states_0[_S133].descriptor_0.x;
    var _S141 : f32 = states_0[_S134].descriptor_0.x;
    var _S142 : f32 = inverseSqrt(_S140 * _S140 + _S141 * _S141);
    var sum_2 : vec2<f32> = _S118;
    var error_2 : vec2<f32> = _S118;
    var _S143 : u32 = _S135.topology_0.y;
    var _S144 : f32 = 1.0f / f32(_S143);
    var bits_2 : u32 = _S135.topology_0.w;
    k_0 = u32(0);
    for(;;)
    {
        if(k_0 < _S143)
        {
        }
        else
        {
            break;
        }
        var _S145 : vec3<f32> = next_ws_0(&(_S135), k_0, &(bits_2));
        var _S146 : vec3<f32> = select(_S138.position_0.xyz - _S139.position_0.xyz - _S145, _S145, _S133 == _S134);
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
            var _S147 : f32 = length(_S146 + translation_0(params_0.ranges_0.x + image_1));
            if(_S147 < 1.49011611938476562e-08f)
            {
                image_1 = image_1 + u32(1);
                continue;
            }
            var _S148 : vec2<f32> = coupling_terms_0(_S147, _S142, _S135.values_0.x, _S138.p1_0.w, _S139.p1_0.w);
            var _S149 : f32 = _S148.x;
            add2_1(&(sum_2), &(error_2), vec2<f32>(_S144) * vec2<f32>(_S149, - _S149 * _S148.y));
            image_1 = image_1 + u32(1);
        }
        k_0 = k_0 + u32(1);
    }
    var _S150 : vec2<f32> = sum_2 - error_2;
    if(!finite4_0(vec4<f32>(_S150, 0.0f, 0.0f)))
    {
        var _S151 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    couplings_0[index_3] = _S150;
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_couplings_main( _S152 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    prepare_pair_0(gid_2.x + gid_2.y * _S152.grid_2.x * u32(64));
    return;
}

fn sparse_gamma_0( ri_0 : f32,  rj_0 : f32) -> f32
{
    var _S153 : vec2<f32> = vec2<f32>(ri_0, rj_0);
    var _S154 : vec2<f32> = (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((_S153 * _S153))) ^ (vec2<u32>(params_0.ranges_0.w))))));
    var _S155 : f32 = inverseSqrt(_S154.x + _S154.y);
    return _S155;
}

fn coupling_index_0( i_4 : u32,  j_3 : u32) -> u32
{
    if(!molecular_0())
    {
        return i_4 * params_0.counts_0.x + j_3;
    }
    var _S156 : u32 = max(i_4, j_3);
    return _S156 * (_S156 - u32(1)) / u32(2) + min(i_4, j_3);
}

fn assemble_0( i_5 : u32)
{
    var _S157 : bool = layout_ok_0();
    if(!_S157)
    {
        var _S158 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S159 : u32 = params_0.counts_0.x;
    var _S160 : u32 = _S159 + u32(1);
    if(i_5 >= _S160)
    {
        return;
    }
    var j_4 : u32;
    if(i_5 == _S159)
    {
        states_0[i_5].solve_0 = vec4<f32>(params_0.options_0.y, 0.0f, 0.0f, 0.0f);
        if(sparse_rows_0())
        {
            return;
        }
        j_4 = u32(0);
        for(;;)
        {
            if(j_4 < _S159)
            {
            }
            else
            {
                break;
            }
            system_0[i_5 * _S160 + j_4] = 1.0f;
            j_4 = j_4 + u32(1);
        }
        system_0[i_5 * _S160 + _S159] = 0.0f;
        return;
    }
    var _S161 : vec2<f32> = vec2<f32>(0.0f);
    var sums_1 : vec2<f32> = _S161;
    var errors_1 : vec2<f32> = _S161;
    var _S162 : f32 = states_0[i_5].descriptor_0.z;
    var _S163 : u32 = i_5 * _S159;
    var _S164 : bool = sparse_rows_0();
    var _S165 : bool;
    if(_S164)
    {
        var _S166 : u32 = atomicLoad(&(status_0[i32(0)]));
        _S165 = _S166 != u32(0);
    }
    else
    {
        _S165 = false;
    }
    if(_S165)
    {
        return;
    }
    var count_2 : u32;
    if(_S164)
    {
        count_2 = u32(couplings_0[_S163].x);
    }
    else
    {
        count_2 = _S159;
    }
    var k_1 : u32 = u32(0);
    var degree_0 : u32 = u32(0);
    for(;;)
    {
        if(k_1 < count_2)
        {
        }
        else
        {
            break;
        }
        var degree_1 : u32;
        var pair_0 : vec2<f32>;
        if(_S164)
        {
            var _S167 : f32 = couplings_0[_S163 + k_1 + u32(1)].x;
            var j_5 : u32 = u32(_S167);
            var _S168 : f32 = sparse_gamma_0(states_0[i_5].descriptor_0.x, states_0[j_5].descriptor_0.x);
            var _S169 : f32 = couplings_0[_S163 + k_1 + u32(1)].y;
            var _S170 : Atom_std430_0 = atoms_0[i_5];
            var _S171 : Atom_std430_0 = atoms_0[j_5];
            var _S172 : f32 = molecular_vdw_0(&(_S170), &(_S171));
            var pair_1 : vec2<f32> = coupling_terms_0(_S169, _S168, _S172, atoms_0[i_5].p1_0.w, atoms_0[j_5].p1_0.w);
            if(!finite4_0(vec4<f32>(couplings_0[_S163 + k_1 + u32(1)], pair_1)))
            {
                var _S173 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                return;
            }
            var _S174 : f32 = pair_1.x;
            if(_S174 == 0.0f)
            {
                k_1 = k_1 + u32(1);
                continue;
            }
            var degree_2 : u32 = degree_0 + u32(1);
            couplings_0[_S163 + degree_2] = vec2<f32>(_S167, - _S174 * pair_1.y);
            pair_0 = pair_1;
            j_4 = j_5;
            degree_1 = degree_2;
        }
        else
        {
            var _S175 : bool = molecular_0();
            if(_S175)
            {
                _S165 = i_5 == k_1;
            }
            else
            {
                _S165 = false;
            }
            if(_S165)
            {
                k_1 = k_1 + u32(1);
                continue;
            }
            var pair_2 : vec2<f32> = couplings_0[coupling_index_0(i_5, k_1)];
            var _S176 : f32;
            if(_S175)
            {
                _S176 = - pair_2.x * pair_2.y;
            }
            else
            {
                _S176 = pair_2.y;
            }
            system_0[i_5 * _S160 + k_1] = _S176;
            pair_0 = pair_2;
            j_4 = k_1;
            degree_1 = degree_0;
        }
        var _S177 : f32 = pair_0.x;
        add2_1(&(sums_1), &(errors_1), vec2<f32>(_S177, select(_S177 * (_S162 - states_0[j_4].descriptor_0.z), 0.0f, i_5 == j_4)));
        degree_0 = degree_1;
        k_1 = k_1 + u32(1);
    }
    var _S178 : vec2<f32> = sums_1 - errors_1;
    var _S179 : f32 = _S178.x;
    states_0[i_5].chain_0[i32(2)] = _S179;
    states_0[i_5].solve_0[i32(0)] = _S178.y;
    var _S180 : f32 = _S179 * (states_0[i_5].descriptor_0.y + 0.79788458347320557f / states_0[i_5].descriptor_0.x) + 1.0f;
    if(_S164)
    {
        if(!finite4_0(vec4<f32>(_S178, _S180, 0.0f)))
        {
            var _S181 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        }
        couplings_0[_S163] = vec2<f32>(f32(degree_0), _S180);
        return;
    }
    if(molecular_0())
    {
        system_0[i_5 * _S160 + i_5] = _S180;
    }
    else
    {
        system_0[i_5 * _S160 + i_5] = system_0[i_5 * _S160 + i_5] + _S180;
    }
    system_0[i_5 * _S160 + _S159] = 1.0f;
    return;
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_system_main( _S182 : computeInput_3, @builtin(global_invocation_id) gid_3 : vec3<u32>)
{
    assemble_0(gid_3.x + gid_3.y * _S182.grid_3.x * u32(64));
    return;
}

fn coupling_derivatives_0( r_2 : f32,  gamma_1 : f32,  rvdw_1 : f32,  capi_1 : f32,  capj_1 : f32,  terms_0 : vec2<f32>) -> vec2<f32>
{
    var _S183 : f32 = params_0.global_values_0.y / rvdw_1;
    var _S184 : f32 = - _S183 * (r_2 - rvdw_1);
    var _S185 : f32 = - sqrt(capi_1 * capj_1) * _S183 / 1.7724539041519165f * exp(- _S184 * _S184);
    var _S186 : f32 = terms_0.y;
    return vec2<f32>(_S185, - _S185 * _S186 - terms_0.x * (2.0f * gamma_1 / 1.7724539041519165f * exp(- gamma_1 * gamma_1 * r_2 * r_2) / r_2 - _S186 / r_2));
}

fn add4_0( sum_3 : ptr<function, vec4<f32>>,  error_3 : ptr<function, vec4<f32>>,  value_4 : vec4<f32>)
{
    if(molecular_0())
    {
        var _S187 : vec4<u32> = vec4<u32>(params_0.ranges_0.w);
        var _S188 : vec4<f32> = (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_4 - (*error_3)))) ^ (_S187)))));
        var _S189 : vec4<f32> = (bitcast<vec4<f32>>((((bitcast<vec4<u32>>(((*sum_3) + _S188))) ^ (_S187)))));
        (*error_3) = (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((_S189 - (*sum_3)))) ^ (_S187))))) - _S188;
        (*sum_3) = _S189;
        return;
    }
    var _S190 : vec4<f32> = value_4 - (*error_3);
    var _S191 : vec4<f32> = (*sum_3) + _S190;
    (*error_3) = _S191 - (*sum_3) - _S190;
    (*sum_3) = _S191;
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

fn reverse_0( i_6 : u32)
{
    var _S192 : bool;
    var _S193 : bool = layout_ok_0();
    if(!_S193)
    {
        var _S194 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S195 : u32 = params_0.counts_0.x;
    if(i_6 >= _S195)
    {
        return;
    }
    var _S196 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S196;
    result_0.gj_0 = _S196;
    result_0.gk_0 = _S196;
    result_0.sigma0_0 = _S196;
    result_0.sigma1_0 = _S196;
    result_0.sigma2_0 = _S196;
    result_0.cn_0 = _S196;
    result_0.q_0 = _S196;
    response_0[i_6].gi_0 = _S196;
    response_0[i_6].gj_0 = _S196;
    response_0[i_6].gk_0 = _S196;
    response_0[i_6].sigma0_0 = _S196;
    response_0[i_6].sigma1_0 = _S196;
    response_0[i_6].sigma2_0 = _S196;
    response_0[i_6].cn_0 = _S196;
    response_0[i_6].q_0 = _S196;
    states_0[i_6].adjoints_0[i32(0)] = 0.0f;
    states_0[i_6].adjoints_0[i32(1)] = 0.0f;
    var _S197 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S197 != u32(0))
    {
        return;
    }
    var _S198 : Atom_std430_0 = atoms_0[i_6];
    var _S199 : State_std430_0 = states_0[i_6];
    var _S200 : f32 = states_0[i_6].descriptor_0.x;
    var _S201 : f32 = states_0[i_6].solve_0.z;
    var _S202 : f32 = states_0[i_6].solve_0.w;
    var _S203 : f32 = states_0[i_6].descriptor_0.y + 0.79788458347320557f / _S200;
    var gradient_0 : vec4<f32> = _S196;
    var gradient_error_0 : vec4<f32> = _S196;
    var sigma_0 : array<vec4<f32>, i32(3)>;
    sigma_0[i32(0)] = _S196;
    sigma_0[i32(1)] = _S196;
    sigma_0[i32(2)] = _S196;
    var sigma_error_0 : array<vec4<f32>, i32(3)>;
    sigma_error_0[i32(0)] = _S196;
    sigma_error_0[i32(1)] = _S196;
    sigma_error_0[i32(2)] = _S196;
    var _S204 : f32 = _S202 * _S201;
    var _S205 : f32 = states_0[i_6].chain_0.z;
    var _S206 : f32 = _S200 * _S200;
    var adj_radius_0 : f32 = _S204 * _S205 * 0.79788458347320557f / _S206;
    var _S207 : f32 = - _S202 * _S201;
    var _S208 : f32 = _S207 * _S205;
    var chain_1 : vec2<f32> = vec2<f32>(adj_radius_0, 0.0f);
    var chain_error_0 : vec2<f32> = vec2<f32>(0.0f);
    var _S209 : bool = sparse_rows_0();
    var count_3 : u32;
    if(_S209)
    {
        count_3 = u32(couplings_0[i_6 * _S195].x);
    }
    else
    {
        count_3 = _S195;
    }
    var k_2 : u32 = u32(0);
    var adj_chi_0 : f32 = 0.0f;
    var adj_radius_1 : f32 = adj_radius_0;
    for(;;)
    {
        if(k_2 < count_3)
        {
        }
        else
        {
            break;
        }
        var j_6 : u32;
        if(_S209)
        {
            j_6 = u32(couplings_0[i_6 * _S195 + k_2 + u32(1)].x);
        }
        else
        {
            j_6 = k_2;
        }
        var _S210 : bool = molecular_0();
        if(_S210)
        {
            _S192 = i_6 == j_6;
        }
        else
        {
            _S192 = false;
        }
        if(_S192)
        {
            k_2 = k_2 + u32(1);
            continue;
        }
        var _S211 : Atom_std430_0 = atoms_0[j_6];
        var _S212 : vec4<f32> = states_0[j_6].descriptor_0;
        var _S213 : f32 = states_0[j_6].descriptor_0.x;
        var _S214 : f32 = states_0[j_6].solve_0.z;
        var _S215 : f32 = states_0[j_6].solve_0.w;
        var p_3 : Pair_0;
        p_3.topology_0 = vec4<u32>(u32(0));
        p_3.values_0 = _S196;
        if(_S210)
        {
            p_3.topology_0[i32(1)] = u32(1);
            var _S216 : f32 = molecular_vdw_0(&(_S198), &(_S211));
            p_3.values_0[i32(0)] = _S216;
        }
        else
        {
            var _S217 : Pair_std430_0 = pairs_0[i_6 * _S195 + j_6];
            p_3.topology_0 = _S217.topology_0;
            p_3.values_0 = _S217.values_0;
        }
        var _S218 : f32;
        if(_S209)
        {
            var _S219 : f32 = sparse_gamma_0(_S200, _S213);
            _S218 = _S219;
        }
        else
        {
            var _S220 : f32 = inverseSqrt(_S206 + _S213 * _S213);
            _S218 = _S220;
        }
        var _S221 : bool = i_6 == j_6;
        var _S222 : f32 = _S202 - _S215;
        var _S223 : f32 = _S222 * (_S199.descriptor_0.z - _S212.z) - _S204 * _S203 - _S215 * _S214 * (_S212.y + 0.79788458347320557f / _S213);
        var _S224 : f32 = - (_S202 * _S214 + _S215 * _S201);
        var bc_0 : f32;
        var bf_0 : f32;
        if(_S221)
        {
            bc_0 = _S207 * _S203;
            bf_0 = _S207;
        }
        else
        {
            bc_0 = _S223;
            bf_0 = _S224;
        }
        var _S225 : vec3<f32> = displacement_1(i_6, j_6, &(_S198), &(_S211));
        var pair_3 : vec2<f32>;
        if(_S209)
        {
            pair_3 = coupling_terms_0(sqrt(dot(_S225, _S225)), _S218, p_3.values_0.x, _S198.p1_0.w, _S211.p1_0.w);
        }
        else
        {
            pair_3 = couplings_0[coupling_index_0(i_6, j_6)];
        }
        var _S226 : f32 = pair_3.x * _S222;
        var _S227 : bool = !_S210;
        var _S228 : bool;
        if(_S227)
        {
            _S228 = !_S221;
        }
        else
        {
            _S228 = false;
        }
        var adj_chi_1 : f32;
        if(_S228)
        {
            adj_chi_1 = adj_chi_0 + _S226;
        }
        else
        {
            adj_chi_1 = adj_chi_0;
        }
        var _S229 : f32 = 1.0f / f32(p_3.topology_0.y);
        var bits_3 : u32 = p_3.topology_0.w;
        var ws_0 : u32 = u32(0);
        var adj_radius_2 : f32 = adj_radius_1;
        for(;;)
        {
            if(ws_0 < (p_3.topology_0.y))
            {
            }
            else
            {
                break;
            }
            var rij_0 : vec3<f32>;
            if(_S227)
            {
                var _S230 : vec3<f32> = next_ws_1(p_3, ws_0, &(bits_3));
                rij_0 = select(_S225 - _S230, _S230, _S221);
            }
            else
            {
                rij_0 = _S225;
            }
            var image_2 : u32 = u32(0);
            var adj_radius_3 : f32 = adj_radius_2;
            for(;;)
            {
                if(image_2 < (params_0.ranges_0.y))
                {
                }
                else
                {
                    break;
                }
                var v_1 : vec3<f32>;
                if(_S227)
                {
                    v_1 = rij_0 + translation_0(params_0.ranges_0.x + image_2);
                }
                else
                {
                    v_1 = rij_0;
                }
                var _S231 : f32 = length(v_1);
                if(_S231 < 1.49011611938476562e-08f)
                {
                    image_2 = image_2 + u32(1);
                    continue;
                }
                var terms_1 : vec2<f32>;
                if(_S227)
                {
                    terms_1 = coupling_terms_0(_S231, _S218, p_3.values_0.x, _S198.p1_0.w, _S211.p1_0.w);
                }
                else
                {
                    terms_1 = pair_3;
                }
                var _S232 : vec2<f32> = coupling_derivatives_0(_S231, _S218, p_3.values_0.x, _S198.p1_0.w, _S211.p1_0.w, terms_1);
                var _S233 : vec3<f32> = vec3<f32>((_S229 * (bc_0 * _S232.x + bf_0 * _S232.y) / _S231)) * v_1;
                if(!_S221)
                {
                    add4_0(&(gradient_0), &(gradient_error_0), vec4<f32>(_S233, 0.0f));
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
                    var sum_4 : vec4<f32> = sigma_0[axis_0];
                    var error_4 : vec4<f32> = sigma_error_0[axis_0];
                    add4_0(&(sum_4), &(error_4), vec4<f32>(vec3<f32>((select(0.5f, 1.0f, _S221) * _S233[axis_0])) * v_1, 0.0f));
                    sigma_0[axis_0] = sum_4;
                    sigma_error_0[axis_0] = error_4;
                    axis_0 = axis_0 + u32(1);
                }
                var _S234 : f32 = _S229 * bf_0 * - terms_1.x * 2.0f / 1.7724539041519165f * exp(- _S218 * _S218 * _S231 * _S231) * (- select(_S200, 2.0f * _S200, _S221) * _S218 * _S218 * _S218);
                var adj_radius_4 : f32;
                if(_S210)
                {
                    add2_1(&(chain_1), &(chain_error_0), vec2<f32>(_S234, _S226));
                    adj_radius_4 = adj_radius_3;
                }
                else
                {
                    adj_radius_4 = adj_radius_3 + _S234;
                }
                adj_radius_3 = adj_radius_4;
                image_2 = image_2 + u32(1);
            }
            ws_0 = ws_0 + u32(1);
            adj_radius_2 = adj_radius_3;
        }
        adj_chi_0 = adj_chi_1;
        adj_radius_1 = adj_radius_2;
        k_2 = k_2 + u32(1);
    }
    if(molecular_0())
    {
        var _S235 : f32 = chain_1.y - chain_error_0.y;
        adj_radius_1 = chain_1.x - chain_error_0.x;
        adj_chi_0 = _S235;
    }
    states_0[i_6].adjoints_0[i32(0)] = _S199.chain_0.y * adj_radius_1 + _S198.p1_0.y * adj_chi_0;
    states_0[i_6].adjoints_0[i32(1)] = _S198.p0_0.y * _S208 + _S198.p1_0.z * adj_chi_0;
    var _S236 : vec4<f32> = gradient_0 - gradient_error_0;
    result_0.gi_0 = _S236;
    result_0.sigma0_0 = sigma_0[i32(0)] - sigma_error_0[i32(0)];
    result_0.sigma1_0 = sigma_0[i32(1)] - sigma_error_0[i32(1)];
    result_0.sigma2_0 = sigma_0[i32(2)] - sigma_error_0[i32(2)];
    if(!finite4_0(_S236))
    {
        _S192 = true;
    }
    else
    {
        _S192 = !finite4_0(result_0.sigma0_0);
    }
    if(_S192)
    {
        _S192 = true;
    }
    else
    {
        _S192 = !finite4_0(result_0.sigma1_0);
    }
    if(_S192)
    {
        _S192 = true;
    }
    else
    {
        _S192 = !finite4_0(result_0.sigma2_0);
    }
    if(_S192)
    {
        _S192 = true;
    }
    else
    {
        _S192 = !finite4_0(states_0[i_6].adjoints_0);
    }
    if(_S192)
    {
        var _S237 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    response_0[i_6].gi_0 = result_0.gi_0;
    response_0[i_6].gj_0 = result_0.gj_0;
    response_0[i_6].gk_0 = result_0.gk_0;
    response_0[i_6].sigma0_0 = result_0.sigma0_0;
    response_0[i_6].sigma1_0 = result_0.sigma1_0;
    response_0[i_6].sigma2_0 = result_0.sigma2_0;
    response_0[i_6].cn_0 = result_0.cn_0;
    response_0[i_6].q_0 = result_0.q_0;
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_eeqbc_reverse_main( _S238 : computeInput_4, @builtin(global_invocation_id) gid_4 : vec3<u32>)
{
    reverse_0(gid_4.x + gid_4.y * _S238.grid_4.x * u32(64));
    return;
}

fn reverse_cn_0( i_7 : u32)
{
    var _S239 : bool;
    var _S240 : bool = layout_ok_0();
    if(!_S240)
    {
        var _S241 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S242 : u32 = params_0.counts_0.x;
    if(i_7 >= _S242)
    {
        return;
    }
    var _S243 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S243 != u32(0))
    {
        var _S244 : vec4<f32> = vec4<f32>(0.0f);
        response_0[i_7].gi_0 = _S244;
        response_0[i_7].gj_0 = _S244;
        response_0[i_7].gk_0 = _S244;
        response_0[i_7].sigma0_0 = _S244;
        response_0[i_7].sigma1_0 = _S244;
        response_0[i_7].sigma2_0 = _S244;
        response_0[i_7].cn_0 = _S244;
        response_0[i_7].q_0 = _S244;
        return;
    }
    var _S245 : Atom_std430_0 = atoms_0[i_7];
    var _S246 : vec2<f32> = states_0[i_7].adjoints_0.xy;
    var result_1 : Response_0;
    result_1.gi_0 = response_0[i_7].gi_0;
    result_1.gj_0 = response_0[i_7].gj_0;
    result_1.gk_0 = response_0[i_7].gk_0;
    result_1.sigma0_0 = response_0[i_7].sigma0_0;
    result_1.sigma1_0 = response_0[i_7].sigma1_0;
    result_1.sigma2_0 = response_0[i_7].sigma2_0;
    result_1.cn_0 = response_0[i_7].cn_0;
    result_1.q_0 = response_0[i_7].q_0;
    var _S247 : vec4<f32> = vec4<f32>(0.0f);
    var gradient_1 : vec4<f32> = _S247;
    var ge_0 : vec4<f32> = _S247;
    var sigma_1 : array<vec4<f32>, i32(3)>;
    sigma_1[i32(0)] = _S247;
    sigma_1[i32(1)] = _S247;
    sigma_1[i32(2)] = _S247;
    var se_0 : array<vec4<f32>, i32(3)>;
    se_0[i32(0)] = _S247;
    se_0[i32(1)] = _S247;
    se_0[i32(2)] = _S247;
    var j_7 : u32 = u32(0);
    for(;;)
    {
        if(j_7 < _S242)
        {
        }
        else
        {
            break;
        }
        var _S248 : bool = molecular_0();
        if(_S248)
        {
            _S239 = i_7 == j_7;
        }
        else
        {
            _S239 = false;
        }
        if(_S239)
        {
            j_7 = j_7 + u32(1);
            continue;
        }
        var _S249 : Atom_std430_0 = atoms_0[j_7];
        var _S250 : vec2<f32> = states_0[j_7].adjoints_0.xy;
        var _S251 : f32 = _S246.x + _S250.x;
        var _S252 : f32 = en_difference_1(&(_S245), &(_S249));
        var _S253 : f32 = _S251 + _S252 * (_S246.y - _S250.y);
        var _S254 : vec3<f32> = displacement_1(i_7, j_7, &(_S245), &(_S249));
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
            var _S255 : bool = !_S248;
            var v_2 : vec3<f32>;
            if(_S255)
            {
                v_2 = _S254 - translation_0(params_0.counts_0.z + image_3);
            }
            else
            {
                v_2 = _S254;
            }
            var _S256 : f32 = dot(v_2, v_2);
            var _S257 : bool = _S256 > (params_0.global_values_0.z * params_0.global_values_0.z);
            var _S258 : bool;
            if(_S256 < 9.999999960041972e-13f)
            {
                _S258 = true;
            }
            else
            {
                if(_S255)
                {
                    _S258 = _S257;
                }
                else
                {
                    _S258 = false;
                }
            }
            if(_S258)
            {
                image_3 = image_3 + u32(1);
                continue;
            }
            var _S259 : f32 = sqrt(_S256);
            var radial_0 : f32;
            if(!_S257)
            {
                radial_0 = _S253 * count_value_0(_S259, _S245.p2_0.x + _S249.p2_0.x).y;
            }
            else
            {
                radial_0 = 0.0f;
            }
            var radial_1 : f32;
            if(_S248)
            {
                var _S260 : f32 = _S245.position_0.z + _S249.position_0.z;
                var _S261 : f32 = 3.75f * (_S259 / _S260 - 1.0f);
                radial_1 = radial_0 - (states_0[i_7].chain_0.w + states_0[j_7].chain_0.w) * 3.75f * exp(- _S261 * _S261) / (1.7724539041519165f * _S260);
            }
            else
            {
                radial_1 = radial_0;
            }
            var _S262 : vec3<f32> = vec3<f32>((radial_1 / _S259)) * v_2;
            if(i_7 != j_7)
            {
                add4_0(&(gradient_1), &(ge_0), vec4<f32>(_S262, 0.0f));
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
                var sum_5 : vec4<f32> = sigma_1[axis_1];
                var error_5 : vec4<f32> = se_0[axis_1];
                add4_0(&(sum_5), &(error_5), vec4<f32>(vec3<f32>((0.5f * _S262[axis_1])) * v_2, 0.0f));
                sigma_1[axis_1] = sum_5;
                se_0[axis_1] = error_5;
                axis_1 = axis_1 + u32(1);
            }
            image_3 = image_3 + u32(1);
        }
        j_7 = j_7 + u32(1);
    }
    var _S263 : vec4<f32> = result_1.gi_0 + (gradient_1 - ge_0);
    result_1.gi_0 = _S263;
    result_1.sigma0_0 = result_1.sigma0_0 + (sigma_1[i32(0)] - se_0[i32(0)]);
    result_1.sigma1_0 = result_1.sigma1_0 + (sigma_1[i32(1)] - se_0[i32(1)]);
    result_1.sigma2_0 = result_1.sigma2_0 + (sigma_1[i32(2)] - se_0[i32(2)]);
    if(!finite4_0(_S263))
    {
        _S239 = true;
    }
    else
    {
        _S239 = !finite4_0(result_1.sigma0_0);
    }
    if(_S239)
    {
        _S239 = true;
    }
    else
    {
        _S239 = !finite4_0(result_1.sigma1_0);
    }
    if(_S239)
    {
        _S239 = true;
    }
    else
    {
        _S239 = !finite4_0(result_1.sigma2_0);
    }
    if(_S239)
    {
        var _S264 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    response_0[i_7].gi_0 = result_1.gi_0;
    response_0[i_7].gj_0 = result_1.gj_0;
    response_0[i_7].gk_0 = result_1.gk_0;
    response_0[i_7].sigma0_0 = result_1.sigma0_0;
    response_0[i_7].sigma1_0 = result_1.sigma1_0;
    response_0[i_7].sigma2_0 = result_1.sigma2_0;
    response_0[i_7].cn_0 = result_1.cn_0;
    response_0[i_7].q_0 = result_1.q_0;
    return;
}

struct computeInput_5
{
    @builtin(num_workgroups) grid_5 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_eeqbc_cn_reverse_main( _S265 : computeInput_5, @builtin(global_invocation_id) gid_5 : vec3<u32>)
{
    reverse_cn_0(gid_5.x + gid_5.y * _S265.grid_5.x * u32(64));
    return;
}
