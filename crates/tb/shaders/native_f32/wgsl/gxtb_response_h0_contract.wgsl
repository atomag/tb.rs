// Generated from Slang source `gxtb_response_h0_contract.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(9) @group(0) var<uniform> window_0 : vec4<u32>;
struct Column_std430_0
{
    @align(16) indices_0 : vec4<u32>,
    @align(16) scales_0 : vec4<f32>,
};

@binding(10) @group(0) var<storage, read> columns_0 : array<Column_std430_0>;

@binding(11) @group(0) var<storage, read> ranges_0 : array<u32>;

@binding(14) @group(0) var<storage, read> periodic_data_0 : array<vec4<f32>>;

@binding(12) @group(0) var<storage, read> angular_scale_0 : array<vec4<f32>>;

struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

@binding(13) @group(0) var<storage, read_write> window_pairs_0 : array<Pair_std430_0>;

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets_0 : vec4<u32>,
    @align(16) more_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
    @align(16) magnetic_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(3) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

struct Output_std430_0
{
    @align(16) gi_0 : vec4<f32>,
    @align(16) gj_0 : vec4<f32>,
    @align(16) gk_0 : vec4<f32>,
    @align(16) sigma0_0 : vec4<f32>,
    @align(16) sigma1_0 : vec4<f32>,
    @align(16) sigma2_0 : vec4<f32>,
    @align(16) cn_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
    @align(16) anis_i_0 : vec4<f32>,
    @align(16) anis_j_0 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read_write> output_0 : array<Output_std430_0>;

@binding(4) @group(0) var<storage, read> sources_0 : array<vec2<f32>>;

struct Shell_std430_0
{
    @align(16) indices_1 : vec4<u32>,
    @align(16) parameters_0 : vec4<f32>,
    @align(16) polynomial_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(1) @group(0) var<storage, read> atoms_0 : array<vec4<f32>>;

@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Jet_std430_0
{
    @align(16) g_0 : vec4<f32>,
    @align(16) q_1 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> normal_0 : array<Jet_std430_0>;

@binding(6) @group(0) var<storage, read> scaled_0 : array<Jet_std430_0>;

fn periodic_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>((bitcast<u32>((periodic_data_0[i32(0)].z)))))))));
}

fn periodic_difference_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  _S1 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S2 : vec3<f32> = periodic_round_0(a_0 - b_0);
    var _S3 : vec3<f32> = periodic_round_0(a_0 - _S2);
    var _S4 : vec3<f32> = periodic_round_0(periodic_round_0(a_0 - periodic_round_0(_S2 + _S3)) + periodic_round_0(_S3 - b_0));
    (*_S1)[i32(0)] = _S2;
    (*_S1)[i32(1)] = _S4;
    return;
}

fn periodic_displacement_0( row_atom_0 : u32,  col_atom_0 : u32,  image_0 : u32,  _S5 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S6 : u32 = u32(periodic_data_0[i32(0)].x);
    var _S7 : u32 = u32(1) + _S6;
    var _S8 : u32 = _S7 + u32(2) * row_atom_0;
    var _S9 : u32 = _S7 + u32(2) * col_atom_0;
    var _S10 : u32 = u32(1) + u32(3) * _S6 + u32(2) * image_0;
    var _S11 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(periodic_data_0[_S9].xyz, periodic_data_0[_S8].xyz, &(_S11));
    var _S12 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(_S11[i32(0)], periodic_data_0[_S10].xyz, &(_S12));
    var _S13 : vec3<f32> = _S11[i32(1)] + _S12[i32(1)] + periodic_data_0[_S9 + u32(1)].xyz - periodic_data_0[_S8 + u32(1)].xyz - periodic_data_0[_S10 + u32(1)].xyz;
    (*_S5)[i32(0)] = _S12[i32(0)];
    (*_S5)[i32(1)] = _S13;
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

struct Pair_0
{
     info_0 : vec4<u32>,
     image_scale_0 : vec4<i32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_h0_window_main( _S14 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S15 : u32 = id_0.x + id_0.y * _S14.grid_0.x * u32(64);
    var _S16 : vec4<u32> = window_0;
    if(_S15 >= (window_0.y))
    {
        return;
    }
    var row_0 : u32 = _S16.x + _S15;
    var _S17 : u32 = _S16.z;
    var lo_0 : u32 = u32(0);
    var hi_0 : u32 = _S17;
    for(;;)
    {
        if(lo_0 < hi_0)
        {
        }
        else
        {
            break;
        }
        var _S18 : u32 = lo_0 + (hi_0 - lo_0) / u32(2);
        if((columns_0[_S18].indices_0.z) <= row_0)
        {
            lo_0 = _S18 + u32(1);
        }
        else
        {
            hi_0 = _S18;
        }
    }
    var row_1 : u32;
    if(lo_0 != u32(0))
    {
        row_1 = row_0 - columns_0[lo_0 - u32(1)].indices_0.z;
    }
    else
    {
        row_1 = row_0;
    }
    var _S19 : Column_std430_0 = columns_0[lo_0];
    var _S20 : Column_std430_0 = columns_0[row_1];
    var _S21 : vec4<i32> = vec4<i32>(i32(0));
    var pair_0 : Pair_0;
    pair_0.info_0 = vec4<u32>(u32(0));
    pair_0.image_scale_0 = _S21;
    pair_0.info_0 = vec4<u32>(row_1, lo_0, u32(4294967295), u32(0));
    var _S22 : u32 = _S19.indices_0.x;
    var _S23 : u32 = _S20.indices_0.x;
    if(_S22 == _S23)
    {
        pair_0.info_0[i32(2)] = (u32(42) | (select(u32(0), u32(16), row_1 <= lo_0)));
    }
    else
    {
        var _S24 : u32 = _S22 * (_S22 + u32(1)) + u32(2) * _S23;
        var _S25 : u32 = _S16.w;
        var _S26 : u32 = _S24 + _S25 * (_S25 + u32(1));
        var _S27 : bool = ranges_0[_S24] != ranges_0[_S24 + u32(1)];
        var _S28 : bool = ranges_0[_S26] != ranges_0[_S26 + u32(1)];
        var _S29 : bool;
        if(_S27)
        {
            _S29 = true;
        }
        else
        {
            _S29 = _S28;
        }
        if(_S29)
        {
            pair_0.info_0[i32(2)] = (((u32(36) | (select(u32(0), u32(18), _S27)))) | (select(u32(0), u32(1), _S28)));
            pair_0.info_0[i32(3)] = (bitcast<u32>((2.0f)));
            var _S30 : array<vec3<f32>, i32(2)>;
            periodic_displacement_0(_S23, _S22, u32(0), &(_S30));
            var _S31 : vec3<i32> = (bitcast<vec3<i32>>((_S30[i32(0)] + _S30[i32(1)])));
            pair_0.image_scale_0.x = _S31.x;
            pair_0.image_scale_0.y = _S31.y;
            pair_0.image_scale_0.z = _S31.z;
            pair_0.image_scale_0[i32(3)] = (bitcast<i32>((angular_scale_0[_S20.indices_0.y][_S19.indices_0.y])));
        }
    }
    window_pairs_0[_S15].info_0 = pair_0.info_0;
    window_pairs_0[_S15].image_scale_0 = pair_0.image_scale_0;
    return;
}

fn pairs_length_0() -> u32
{
    var _S32 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S32.x;
}

fn output_length_0() -> u32
{
    var _S33 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 160);
    return _S33.x;
}

fn sources_length_0() -> u32
{
    var _S34 : vec2<u32> = vec2<u32>(arrayLength(&sources_0), 8);
    return _S34.x;
}

fn shells_length_0() -> u32
{
    var _S35 : vec2<u32> = vec2<u32>(arrayLength(&shells_0), 48);
    return _S35.x;
}

fn atoms_length_0() -> u32
{
    var _S36 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 16);
    return _S36.x;
}

fn source_range_0( offset_0 : u32,  count_0 : u32) -> bool
{
    var _S37 : u32 = sources_length_0();
    var _S38 : bool;
    if(offset_0 <= _S37)
    {
        _S38 = count_0 <= (_S37 - offset_0);
    }
    else
    {
        _S38 = false;
    }
    return _S38;
}

fn layout_valid_0() -> bool
{
    var _S39 : u32 = params_0.counts_0.w;
    var _S40 : bool;
    if(_S39 > u32(0))
    {
        var _S41 : u32 = sources_length_0() / _S39;
        _S40 = _S39 <= _S41;
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = (params_0.counts_0.y) <= (shells_length_0());
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = (atoms_length_0()) > u32(0);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = (params_0.counts_0.z) <= ((atoms_length_0() - u32(1)) / u32(3));
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = source_range_0(params_0.offsets_0.x, _S39 * _S39);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = source_range_0(params_0.offsets_0.y, _S39 * _S39);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = source_range_0(params_0.offsets_0.z, params_0.counts_0.y);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = source_range_0(params_0.offsets_0.w, u32(3) * params_0.counts_0.z);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = source_range_0(params_0.more_0.x, u32(6) * params_0.counts_0.z);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = (params_0.more_0.y) <= u32(1);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = (params_0.more_0.z) <= u32(1);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        _S40 = (params_0.more_0.w) > u32(0);
    }
    else
    {
        _S40 = false;
    }
    if(_S40)
    {
        if((params_0.magnetic_0.x) == u32(0))
        {
            _S40 = true;
        }
        else
        {
            if(source_range_0(params_0.magnetic_0.x, _S39 * _S39))
            {
                _S40 = source_range_0(params_0.magnetic_0.y, params_0.counts_0.y);
            }
            else
            {
                _S40 = false;
            }
            if(_S40)
            {
                _S40 = source_range_0(params_0.magnetic_0.z, u32(3) * params_0.counts_0.z);
            }
            else
            {
                _S40 = false;
            }
            if(_S40)
            {
                _S40 = source_range_0(params_0.magnetic_0.w, u32(6) * params_0.counts_0.z);
            }
            else
            {
                _S40 = false;
            }
        }
    }
    else
    {
        _S40 = false;
    }
    return _S40;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S42 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S42))) != _S42)));
}

fn shell_valid_0( s_0 : ptr<function, Shell_std430_0>) -> bool
{
    var _S43 : vec4<u32> = (*s_0).indices_1;
    var _S44 : bool;
    if(((*s_0).indices_1.x) < (params_0.counts_0.z))
    {
        _S44 = (_S43.z) <= u32(3);
    }
    else
    {
        _S44 = false;
    }
    if(_S44)
    {
        _S44 = (_S43.w) < (params_0.counts_0.y);
    }
    else
    {
        _S44 = false;
    }
    if(_S44)
    {
        _S44 = (_S43.y) <= (params_0.counts_0.w);
    }
    else
    {
        _S44 = false;
    }
    if(_S44)
    {
        _S44 = (u32(2) * _S43.z + u32(1)) <= (params_0.counts_0.w - _S43.y);
    }
    else
    {
        _S44 = false;
    }
    if(_S44)
    {
        _S44 = finite4_0((*s_0).parameters_0);
    }
    else
    {
        _S44 = false;
    }
    if(_S44)
    {
        _S44 = finite4_0((*s_0).polynomial_0);
    }
    else
    {
        _S44 = false;
    }
    return _S44;
}

fn normal_length_0() -> u32
{
    var _S45 : vec2<u32> = vec2<u32>(arrayLength(&normal_0), 32);
    return _S45.x;
}

fn scaled_length_0() -> u32
{
    var _S46 : vec2<u32> = vec2<u32>(arrayLength(&scaled_0), 32);
    return _S46.x;
}

struct Atom_0
{
     position_cn_0 : vec4<f32>,
     field_0 : vec4<f32>,
};

fn Atom_x24init_0( position_cn_1 : vec4<f32>,  field_1 : vec4<f32>) -> Atom_0
{
    var _S47 : Atom_0;
    _S47.position_cn_0 = position_cn_1;
    _S47.field_0 = field_1;
    return _S47;
}

fn atom_state_0( index_0 : u32) -> Atom_0
{
    return Atom_x24init_0(atoms_0[u32(1) + params_0.counts_0.z + u32(2) * index_0], atoms_0[u32(1) + index_0]);
}

fn value_0( index_1 : u32) -> f32
{
    var _S48 : vec2<f32> = sources_0[index_1];
    return _S48.x + _S48.y;
}

fn polynomial_1( s_1 : ptr<function, Shell_std430_0>,  r_0 : f32,  rad_0 : f32) -> vec2<f32>
{
    var _S49 : f32 = sqrt(r_0 / rad_0);
    var _S50 : vec3<f32> = (*s_1).polynomial_0.xyz;
    var _S51 : f32 = _S50.x;
    var _S52 : f32 = _S50.y;
    var _S53 : f32 = _S50.z;
    return vec2<f32>(1.0f + _S51 * _S49 + _S52 * r_0 / rad_0 + _S53 * r_0 * r_0 / rad_0, _S51 * 0.5f / (rad_0 * _S49) + _S52 / rad_0 + 2.0f * _S53 * r_0 / rad_0);
}

struct Jet_0
{
     g_0 : vec4<f32>,
     q_1 : vec4<f32>,
};

fn add_jet_0( sum_0 : ptr<function, Jet_0>,  v_1 : ptr<function, Jet_std430_0>,  coefficient_0 : f32)
{
    var _S54 : vec4<f32> = vec4<f32>(coefficient_0);
    (*sum_0).g_0 = (*sum_0).g_0 + _S54 * (*v_1).g_0;
    (*sum_0).q_1 = (*sum_0).q_1 + _S54 * (*v_1).q_1;
    return;
}

fn moment_weight_0( atom_0 : u32,  component_0 : u32,  quadrupole_0 : bool,  p_0 : f32,  magnet_0 : f32) -> f32
{
    var weight_0 : f32;
    if(!quadrupole_0)
    {
        var _S55 : u32 = u32(3) * atom_0 + component_0;
        var weight_1 : f32 = -0.5f * p_0 * (value_0(params_0.offsets_0.w + _S55) + atom_state_0(atom_0).field_0[component_0]);
        if((params_0.magnetic_0.x) != u32(0))
        {
            weight_0 = weight_1 - 0.5f * magnet_0 * value_0(params_0.magnetic_0.z + _S55);
        }
        else
        {
            weight_0 = weight_1;
        }
        return weight_0;
    }
    var c_0 : u32;
    if((params_0.more_0.y) == u32(0))
    {
        var _S56 : array<u32, i32(6)> = array<u32, i32(6)>( u32(0), u32(1), u32(3), u32(2), u32(4), u32(5) );
        c_0 = _S56[component_0];
    }
    else
    {
        c_0 = component_0;
    }
    var _S57 : u32 = u32(6) * atom_0 + c_0;
    var weight_2 : f32 = -0.5f * p_0 * value_0(params_0.more_0.x + _S57);
    if((params_0.magnetic_0.x) != u32(0))
    {
        weight_0 = weight_2 - 0.5f * magnet_0 * value_0(params_0.magnetic_0.w + _S57);
    }
    else
    {
        weight_0 = weight_2;
    }
    return weight_0;
}

var<workgroup> gradients_0 : array<vec4<f32>, i32(64)>;

var<workgroup> basis_adjoints_0 : array<vec4<f32>, i32(64)>;

var<workgroup> cn_adjoints_0 : array<vec4<f32>, i32(64)>;

var<workgroup> anis_i_1 : array<vec4<f32>, i32(64)>;

var<workgroup> anis_j_1 : array<vec4<f32>, i32(64)>;

struct Output_0
{
     gi_0 : vec4<f32>,
     gj_0 : vec4<f32>,
     gk_0 : vec4<f32>,
     sigma0_0 : vec4<f32>,
     sigma1_0 : vec4<f32>,
     sigma2_0 : vec4<f32>,
     cn_0 : vec4<f32>,
     q_0 : vec4<f32>,
     anis_i_0 : vec4<f32>,
     anis_j_0 : vec4<f32>,
};

fn store_0( index_2 : u32,  o_0 : Output_0)
{
    var _S58 : bool;
    if(!finite4_0(o_0.gi_0))
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.gj_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.sigma0_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.sigma1_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.sigma2_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.cn_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.q_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.anis_i_0);
    }
    if(_S58)
    {
        _S58 = true;
    }
    else
    {
        _S58 = !finite4_0(o_0.anis_j_0);
    }
    if(_S58)
    {
        var _S59 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        var _S60 : vec4<f32> = vec4<f32>(0.0f);
        output_0[index_2].gi_0 = _S60;
        output_0[index_2].gj_0 = _S60;
        output_0[index_2].gk_0 = _S60;
        output_0[index_2].sigma0_0 = _S60;
        output_0[index_2].sigma1_0 = _S60;
        output_0[index_2].sigma2_0 = _S60;
        output_0[index_2].cn_0 = _S60;
        output_0[index_2].q_0 = _S60;
        output_0[index_2].anis_i_0 = _S60;
        output_0[index_2].anis_j_0 = _S60;
        return;
    }
    output_0[index_2].gi_0 = o_0.gi_0;
    output_0[index_2].gj_0 = o_0.gj_0;
    output_0[index_2].gk_0 = o_0.gk_0;
    output_0[index_2].sigma0_0 = o_0.sigma0_0;
    output_0[index_2].sigma1_0 = o_0.sigma1_0;
    output_0[index_2].sigma2_0 = o_0.sigma2_0;
    output_0[index_2].cn_0 = o_0.cn_0;
    output_0[index_2].q_0 = o_0.q_0;
    output_0[index_2].anis_i_0 = o_0.anis_i_0;
    output_0[index_2].anis_j_0 = o_0.anis_j_0;
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_contract_main( _S61 : computeInput_1, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S62 : u32 = group_0.x + group_0.y * _S61.grid_1.x;
    if(_S62 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S63 : bool;
    if(_S62 >= (pairs_length_0()))
    {
        _S63 = true;
    }
    else
    {
        var _S64 : u32 = output_length_0();
        _S63 = _S62 >= _S64;
    }
    if(_S63)
    {
        _S63 = true;
    }
    else
    {
        var _S65 : bool = layout_valid_0();
        _S63 = !_S65;
    }
    if(_S63)
    {
        var _S66 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S67 : Pair_std430_0 = pairs_0[_S62];
    var _S68 : u32 = _S67.info_0.z;
    if(_S68 == u32(4294967295))
    {
        if(lane_0 == u32(0))
        {
            var _S69 : vec4<f32> = vec4<f32>(0.0f);
            output_0[_S62].gi_0 = _S69;
            output_0[_S62].gj_0 = _S69;
            output_0[_S62].gk_0 = _S69;
            output_0[_S62].sigma0_0 = _S69;
            output_0[_S62].sigma1_0 = _S69;
            output_0[_S62].sigma2_0 = _S69;
            output_0[_S62].cn_0 = _S69;
            output_0[_S62].q_0 = _S69;
            output_0[_S62].anis_i_0 = _S69;
            output_0[_S62].anis_j_0 = _S69;
        }
        return;
    }
    var _S70 : u32 = _S67.info_0.x;
    if(_S70 >= (params_0.counts_0.y))
    {
        _S63 = true;
    }
    else
    {
        _S63 = (_S67.info_0.y) >= (params_0.counts_0.y);
    }
    if(_S63)
    {
        var _S71 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S72 : Shell_std430_0 = shells_0[_S70];
    var _S73 : u32 = _S67.info_0.y;
    var _S74 : Shell_std430_0 = shells_0[_S73];
    var _S75 : bool = shell_valid_0(&(_S74));
    if(!_S75)
    {
        _S63 = true;
    }
    else
    {
        var _S76 : bool = shell_valid_0(&(_S72));
        _S63 = !_S76;
    }
    if(_S63)
    {
        var _S77 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S78 : vec4<u32> = _S74.indices_1;
    var _S79 : u32 = _S74.indices_1.x;
    var _S80 : vec4<u32> = _S72.indices_1;
    var _S81 : u32 = _S72.indices_1.x;
    var _S82 : u32 = u32(2) * _S74.indices_1.z + u32(1);
    var _S83 : u32 = _S82 * (u32(2) * _S72.indices_1.z + u32(1));
    var _S84 : u32 = u32(4294967295) / params_0.more_0.w;
    if(_S62 > _S84)
    {
        _S63 = true;
    }
    else
    {
        var _S85 : u32 = u32(4294967295) / (u32(19) * params_0.more_0.w);
        _S63 = _S62 > _S85;
    }
    if(_S63)
    {
        var _S86 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S87 : u32 = _S62 * u32(19) * params_0.more_0.w;
    var _S88 : u32 = _S62 * params_0.more_0.w;
    var _S89 : u32 = normal_length_0();
    if(_S87 > _S89)
    {
        _S63 = true;
    }
    else
    {
        _S63 = (u32(19) * _S83) > (_S89 - _S87);
    }
    if(_S63)
    {
        _S63 = true;
    }
    else
    {
        _S63 = _S88 > (scaled_length_0());
    }
    if(_S63)
    {
        _S63 = true;
    }
    else
    {
        _S63 = _S83 > (scaled_length_0() - _S88);
    }
    if(_S63)
    {
        var _S90 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S91 : vec3<i32> = _S67.image_scale_0.xyz;
    var _S92 : vec3<f32> = (bitcast<vec3<f32>>((_S91)));
    var r_1 : vec3<f32>;
    if(((_S68 & (u32(32)))) == u32(0))
    {
        var _S93 : vec3<f32> = vec3<f32>(_S91);
        r_1 = atom_state_0(_S79).position_cn_0.xyz - atom_state_0(_S81).position_cn_0.xyz - params_0.cell0_0.xyz * vec3<f32>(_S93.x) - params_0.cell1_0.xyz * vec3<f32>(_S93.y) - params_0.cell2_0.xyz * vec3<f32>(_S93.z);
    }
    else
    {
        r_1 = _S92;
    }
    var _S94 : f32 = length(r_1);
    var _S95 : bool = _S94 < 9.999999960041972e-13f;
    var _S96 : f32 = (bitcast<f32>((_S67.info_0.w)));
    var _S97 : f32 = (bitcast<f32>((_S67.image_scale_0.w)));
    var _S98 : u32 = (_S68 & (u32(8)));
    var _S99 : f32 = select(_S96, 2.0f, _S98 != u32(0));
    var ge_0 : vec4<f32> = vec4<f32>(0.0f);
    var adi_0 : vec4<f32> = ge_0;
    var adj_0 : vec4<f32> = ge_0;
    var ge_1 : vec4<f32>;
    var ba_0 : vec4<f32>;
    var ca_0 : vec4<f32>;
    var stride_0 : u32;
    if(lane_0 < _S83)
    {
        var _S100 : u32 = _S80.y;
        var _S101 : u32 = lane_0 / _S82;
        var _S102 : u32 = _S100 + _S101;
        var _S103 : u32 = _S78.y;
        var _S104 : u32 = lane_0 % _S82;
        var _S105 : u32 = _S103 + _S104;
        var _S106 : u32 = _S102 * params_0.counts_0.w + _S105;
        var weight_3 : f32 = value_0(params_0.offsets_0.x + _S106);
        var _S107 : f32 = value_0(params_0.offsets_0.y + _S106);
        var _S108 : u32 = _S78.w;
        var _S109 : u32 = _S80.w;
        var _S110 : f32 = value_0(params_0.offsets_0.z + _S108) + value_0(params_0.offsets_0.z + _S109);
        if(!finite4_0(vec4<f32>(weight_3, _S107, _S110, _S94)))
        {
            _S63 = true;
        }
        else
        {
            _S63 = !finite4_0(vec4<f32>(_S96, _S97, 0.0f, 0.0f));
        }
        if(_S63)
        {
            _S63 = true;
        }
        else
        {
            _S63 = !finite4_0(atom_state_0(_S79).position_cn_0);
        }
        if(_S63)
        {
            _S63 = true;
        }
        else
        {
            _S63 = !finite4_0(atom_state_0(_S81).position_cn_0);
        }
        if(_S63)
        {
            _S63 = true;
        }
        else
        {
            _S63 = !finite4_0(atom_state_0(_S79).field_0);
        }
        if(_S63)
        {
            _S63 = true;
        }
        else
        {
            _S63 = !finite4_0(atom_state_0(_S81).field_0);
        }
        if(_S63)
        {
            var _S111 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        if(((_S68 & (u32(1)))) != u32(0))
        {
            _S63 = !_S95;
        }
        else
        {
            _S63 = false;
        }
        if(_S63)
        {
            var _S112 : vec4<f32> = _S74.parameters_0;
            var _S113 : vec4<f32> = _S72.parameters_0;
            var _S114 : f32 = max(_S74.parameters_0.z + _S72.parameters_0.z, 9.999999960041972e-13f);
            var _S115 : vec2<f32> = polynomial_1(&(_S74), _S94, _S114);
            var _S116 : vec2<f32> = polynomial_1(&(_S72), _S94, _S114);
            var _S117 : f32 = _S112.y;
            var _S118 : f32 = _S113.y;
            var _S119 : f32 = _S115.x;
            var _S120 : f32 = _S116.x;
            var _S121 : f32 = _S97 * _S119 * _S120;
            var _S122 : f32 = 0.5f * (_S112.x + _S117 * atom_state_0(_S79).position_cn_0.w + (_S113.x + _S118 * atom_state_0(_S81).position_cn_0.w));
            var _S123 : f32 = _S122 * _S121;
            var _S124 : Jet_std430_0 = scaled_0[_S88 + lane_0];
            var _S125 : f32 = _S96 * weight_3;
            var _S126 : f32 = _S124.g_0.x;
            var _S127 : vec4<f32> = vec4<f32>(0.0f, 0.0f, vec2<f32>((_S125 * _S123)) * _S124.q_1.xy);
            var _S128 : vec4<f32> = vec4<f32>(vec2<f32>((0.5f * _S96 * weight_3 * _S126 * _S121)) * vec2<f32>(_S117, _S118), 0.0f, 0.0f);
            ge_1 = vec4<f32>(_S125) * vec4<f32>(vec3<f32>(_S123) * _S124.g_0.yzw + vec3<f32>((_S126 * (_S122 * _S97 * (_S115.y * _S120 + _S119 * _S116.y)))) * r_1 / vec3<f32>(_S94), _S123 * _S126);
            ba_0 = _S127;
            ca_0 = _S128;
        }
        else
        {
            ge_1 = ge_0;
            ba_0 = ge_0;
            ca_0 = ge_0;
        }
        var weight_4 : f32;
        if(((_S68 & (u32(2)))) != u32(0))
        {
            var _S129 : u32 = _S87 + u32(19) * lane_0;
            var contraction_0 : Jet_0;
            contraction_0.g_0 = ge_0;
            contraction_0.q_1 = ge_0;
            var overlap_0 : f32 = -0.5f * weight_3 * _S110 - _S107;
            var overlap_1 : f32;
            if((params_0.magnetic_0.x) != u32(0))
            {
                var magnet_1 : f32 = value_0(params_0.magnetic_0.x + _S106);
                var overlap_2 : f32 = overlap_0 - 0.5f * magnet_1 * (value_0(params_0.magnetic_0.y + _S108) + value_0(params_0.magnetic_0.y + _S109));
                weight_4 = magnet_1;
                overlap_1 = overlap_2;
            }
            else
            {
                weight_4 = 0.0f;
                overlap_1 = overlap_0;
            }
            var _S130 : Jet_std430_0 = normal_0[_S129];
            add_jet_0(&(contraction_0), &(_S130), overlap_1);
            stride_0 = u32(0);
            for(;;)
            {
                if(stride_0 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var _S131 : Jet_std430_0 = normal_0[_S129 + u32(1) + stride_0];
                add_jet_0(&(contraction_0), &(_S131), moment_weight_0(_S79, stride_0, false, weight_3, weight_4));
                if(_S98 == u32(0))
                {
                    var _S132 : Jet_std430_0 = normal_0[_S129 + u32(10) + stride_0];
                    add_jet_0(&(contraction_0), &(_S132), moment_weight_0(_S81, stride_0, false, weight_3, weight_4));
                }
                stride_0 = stride_0 + u32(1);
            }
            stride_0 = u32(0);
            for(;;)
            {
                if(stride_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var _S133 : Jet_std430_0 = normal_0[_S129 + u32(4) + stride_0];
                add_jet_0(&(contraction_0), &(_S133), moment_weight_0(_S79, stride_0, true, weight_3, weight_4));
                if(_S98 == u32(0))
                {
                    var _S134 : Jet_std430_0 = normal_0[_S129 + u32(13) + stride_0];
                    add_jet_0(&(contraction_0), &(_S134), moment_weight_0(_S81, stride_0, true, weight_3, weight_4));
                }
                stride_0 = stride_0 + u32(1);
            }
            var ba_1 : vec4<f32> = ba_0 + vec4<f32>(vec2<f32>(_S99) * contraction_0.q_1.xy, 0.0f, 0.0f);
            ge_1 = ge_1 + vec4<f32>(_S96) * vec4<f32>(contraction_0.g_0.yzw, contraction_0.g_0.x);
            ba_0 = ba_1;
        }
        if(((_S68 & (u32(16)))) != u32(0))
        {
            var _S135 : u32 = _S87 + u32(19) * lane_0;
            if(!_S95)
            {
                if(_S79 != _S81)
                {
                    weight_4 = weight_3 + value_0(params_0.offsets_0.x + _S105 * params_0.counts_0.w + _S102);
                }
                else
                {
                    weight_4 = weight_3;
                }
                var _S136 : f32 = -0.5f * weight_4;
                stride_0 = u32(0);
                for(;;)
                {
                    if(stride_0 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    adi_0[stride_0] = _S136 * normal_0[_S135 + u32(1) + stride_0].g_0.x;
                    adj_0[stride_0] = _S136 * normal_0[_S135 + u32(10) + stride_0].g_0.x;
                    stride_0 = stride_0 + u32(1);
                }
            }
            else
            {
                var _S137 : f32 = - weight_3 * select(1.0f, 2.0f, _S70 != _S73);
                stride_0 = u32(0);
                for(;;)
                {
                    if(stride_0 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    adi_0[stride_0] = _S137 * normal_0[_S135 + u32(1) + stride_0].g_0.x;
                    stride_0 = stride_0 + u32(1);
                }
            }
        }
    }
    else
    {
        ge_1 = ge_0;
        ba_0 = ge_0;
        ca_0 = ge_0;
    }
    gradients_0[lane_0] = ge_1;
    basis_adjoints_0[lane_0] = ba_0;
    cn_adjoints_0[lane_0] = ca_0;
    anis_i_1[lane_0] = adi_0;
    anis_j_1[lane_0] = adj_0;
    workgroupBarrier();
    stride_0 = u32(32);
    for(;;)
    {
        if(stride_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < stride_0)
        {
            gradients_0[lane_0] = gradients_0[lane_0] + gradients_0[lane_0 + stride_0];
            basis_adjoints_0[lane_0] = basis_adjoints_0[lane_0] + basis_adjoints_0[lane_0 + stride_0];
            cn_adjoints_0[lane_0] = cn_adjoints_0[lane_0] + cn_adjoints_0[lane_0 + stride_0];
            anis_i_1[lane_0] = anis_i_1[lane_0] + anis_i_1[lane_0 + stride_0];
            anis_j_1[lane_0] = anis_j_1[lane_0] + anis_j_1[lane_0 + stride_0];
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var o_1 : Output_0;
        o_1.gi_0 = ge_0;
        o_1.gj_0 = ge_0;
        o_1.gk_0 = ge_0;
        o_1.sigma0_0 = ge_0;
        o_1.sigma1_0 = ge_0;
        o_1.sigma2_0 = ge_0;
        o_1.cn_0 = ge_0;
        o_1.q_0 = ge_0;
        o_1.anis_i_0 = ge_0;
        o_1.anis_j_0 = ge_0;
        var _S138 : vec3<f32> = gradients_0[i32(0)].xyz;
        o_1.gi_0[i32(3)] = gradients_0[i32(0)].w;
        if(((_S68 & (u32(4)))) != u32(0))
        {
            if(_S79 != _S81)
            {
                o_1.gi_0 = gradients_0[i32(0)];
                o_1.gj_0 = vec4<f32>((vec3<f32>(0) - _S138), 0.0f);
            }
            var sigma0_1 : vec3<f32> = vec3<f32>(_S138.x) * r_1;
            var sigma1_1 : vec3<f32> = vec3<f32>(_S138.y) * r_1;
            var sigma2_1 : vec3<f32> = vec3<f32>(_S138.z) * r_1;
            var sigma0_2 : vec3<f32>;
            var sigma1_2 : vec3<f32>;
            var sigma2_2 : vec3<f32>;
            if((params_0.more_0.z) == u32(1))
            {
                var _S139 : vec3<f32> = vec3<f32>(0.5f);
                var _S140 : vec3<f32> = _S139 * (sigma1_1 + vec3<f32>(r_1.y) * _S138);
                var _S141 : vec3<f32> = _S139 * (sigma2_1 + vec3<f32>(r_1.z) * _S138);
                sigma0_2 = _S139 * (sigma0_1 + vec3<f32>(r_1.x) * _S138);
                sigma1_2 = _S140;
                sigma2_2 = _S141;
            }
            else
            {
                sigma0_2 = sigma0_1;
                sigma1_2 = sigma1_1;
                sigma2_2 = sigma2_1;
            }
            o_1.sigma0_0 = vec4<f32>(sigma0_2, 0.0f);
            o_1.sigma1_0 = vec4<f32>(sigma1_2, 0.0f);
            o_1.sigma2_0 = vec4<f32>(sigma2_2, 0.0f);
        }
        o_1.q_0 = basis_adjoints_0[i32(0)];
        o_1.cn_0 = cn_adjoints_0[i32(0)];
        o_1.anis_i_0 = anis_i_1[i32(0)];
        o_1.anis_j_0 = anis_j_1[i32(0)];
        store_0(_S62, o_1);
    }
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_onsite_main( _S142 : computeInput_2, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S143 : vec4<u32>;
    var _S144 : u32 = gid_0.x + gid_0.y * _S142.grid_2.x * u32(64);
    if(_S144 >= (params_0.counts_0.y))
    {
        return;
    }
    var _S145 : bool = layout_valid_0();
    var _S146 : bool;
    if(!_S145)
    {
        _S146 = true;
    }
    else
    {
        var _S147 : u32 = output_length_0();
        _S146 = _S144 >= _S147;
    }
    if(_S146)
    {
        var _S148 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S149 : Shell_std430_0 = shells_0[_S144];
    var _S150 : bool = shell_valid_0(&(_S149));
    if(!_S150)
    {
        var _S151 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var c_1 : u32 = u32(0);
    var sum_1 : f32 = 0.0f;
    for(;;)
    {
        var _S152 : vec4<u32> = _S149.indices_1;
        _S143 = _S149.indices_1;
        if(c_1 < (u32(2) * _S149.indices_1.z + u32(1)))
        {
        }
        else
        {
            break;
        }
        var _S153 : u32 = _S152.y + c_1;
        var sum_2 : f32 = sum_1 + value_0(params_0.offsets_0.x + _S153 * params_0.counts_0.w + _S153);
        c_1 = c_1 + u32(1);
        sum_1 = sum_2;
    }
    var _S154 : vec4<f32> = vec4<f32>(0.0f);
    var o_2 : Output_0;
    o_2.gi_0 = _S154;
    o_2.gj_0 = _S154;
    o_2.gk_0 = _S154;
    o_2.sigma0_0 = _S154;
    o_2.sigma1_0 = _S154;
    o_2.sigma2_0 = _S154;
    o_2.cn_0 = _S154;
    o_2.q_0 = _S154;
    o_2.anis_i_0 = _S154;
    o_2.anis_j_0 = _S154;
    var _S155 : f32 = _S149.parameters_0.y;
    o_2.gi_0[i32(3)] = sum_1 * (_S149.parameters_0.x + _S155 * atom_state_0(_S143.x).position_cn_0.w);
    o_2.cn_0[i32(0)] = sum_1 * _S155;
    store_0(_S144, o_2);
    return;
}
