// Generated from Slang source `gxtb_response_h0_contract.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets_0 : vec4<u32>,
    @align(16) more_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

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
    @align(16) indices_0 : vec4<u32>,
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

fn pairs_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S1.x;
}

fn output_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 160);
    return _S2.x;
}

fn sources_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&sources_0), 8);
    return _S3.x;
}

fn shells_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&shells_0), 48);
    return _S4.x;
}

fn atoms_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 16);
    return _S5.x;
}

fn source_range_0( offset_0 : u32,  count_0 : u32) -> bool
{
    var _S6 : u32 = sources_length_0();
    var _S7 : bool;
    if(offset_0 <= _S6)
    {
        _S7 = count_0 <= (_S6 - offset_0);
    }
    else
    {
        _S7 = false;
    }
    return _S7;
}

fn layout_valid_0() -> bool
{
    var _S8 : u32 = params_0.counts_0.w;
    var _S9 : bool;
    if(_S8 > u32(0))
    {
        var _S10 : u32 = sources_length_0() / _S8;
        _S9 = _S8 <= _S10;
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (params_0.counts_0.y) <= (shells_length_0());
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (atoms_length_0()) > u32(0);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (params_0.counts_0.z) <= ((atoms_length_0() - u32(1)) / u32(3));
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = source_range_0(params_0.offsets_0.x, _S8 * _S8);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = source_range_0(params_0.offsets_0.y, _S8 * _S8);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = source_range_0(params_0.offsets_0.z, params_0.counts_0.y);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = source_range_0(params_0.offsets_0.w, u32(3) * params_0.counts_0.z);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = source_range_0(params_0.more_0.x, u32(6) * params_0.counts_0.z);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (params_0.more_0.y) <= u32(1);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (params_0.more_0.z) <= u32(1);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (params_0.more_0.w) > u32(0);
    }
    else
    {
        _S9 = false;
    }
    return _S9;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S11 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S11))) != _S11)));
}

fn shell_valid_0( s_0 : ptr<function, Shell_std430_0>) -> bool
{
    var _S12 : vec4<u32> = (*s_0).indices_0;
    var _S13 : bool;
    if(((*s_0).indices_0.x) < (params_0.counts_0.z))
    {
        _S13 = (_S12.z) <= u32(3);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = (_S12.w) < (params_0.counts_0.y);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = (_S12.y) <= (params_0.counts_0.w);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = (u32(2) * _S12.z + u32(1)) <= (params_0.counts_0.w - _S12.y);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = finite4_0((*s_0).parameters_0);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        _S13 = finite4_0((*s_0).polynomial_0);
    }
    else
    {
        _S13 = false;
    }
    return _S13;
}

fn normal_length_0() -> u32
{
    var _S14 : vec2<u32> = vec2<u32>(arrayLength(&normal_0), 32);
    return _S14.x;
}

fn scaled_length_0() -> u32
{
    var _S15 : vec2<u32> = vec2<u32>(arrayLength(&scaled_0), 32);
    return _S15.x;
}

struct Atom_0
{
     position_cn_0 : vec4<f32>,
     field_0 : vec4<f32>,
};

fn Atom_x24init_0( position_cn_1 : vec4<f32>,  field_1 : vec4<f32>) -> Atom_0
{
    var _S16 : Atom_0;
    _S16.position_cn_0 = position_cn_1;
    _S16.field_0 = field_1;
    return _S16;
}

fn atom_state_0( index_0 : u32) -> Atom_0
{
    return Atom_x24init_0(atoms_0[u32(1) + params_0.counts_0.z + u32(2) * index_0], atoms_0[u32(1) + index_0]);
}

fn value_0( index_1 : u32) -> f32
{
    var _S17 : vec2<f32> = sources_0[index_1];
    return _S17.x + _S17.y;
}

fn polynomial_1( s_1 : ptr<function, Shell_std430_0>,  r_0 : f32,  rad_0 : f32) -> vec2<f32>
{
    var _S18 : f32 = sqrt(r_0 / rad_0);
    var _S19 : vec3<f32> = (*s_1).polynomial_0.xyz;
    var _S20 : f32 = _S19.x;
    var _S21 : f32 = _S19.y;
    var _S22 : f32 = _S19.z;
    return vec2<f32>(1.0f + _S20 * _S18 + _S21 * r_0 / rad_0 + _S22 * r_0 * r_0 / rad_0, _S20 * 0.5f / (rad_0 * _S18) + _S21 / rad_0 + 2.0f * _S22 * r_0 / rad_0);
}

struct Jet_0
{
     g_0 : vec4<f32>,
     q_1 : vec4<f32>,
};

fn add_jet_0( sum_0 : ptr<function, Jet_0>,  v_0 : ptr<function, Jet_std430_0>,  coefficient_0 : f32)
{
    var _S23 : vec4<f32> = vec4<f32>(coefficient_0);
    (*sum_0).g_0 = (*sum_0).g_0 + _S23 * (*v_0).g_0;
    (*sum_0).q_1 = (*sum_0).q_1 + _S23 * (*v_0).q_1;
    return;
}

fn field_2( atom_0 : u32,  component_0 : u32,  quadrupole_0 : bool) -> f32
{
    if(!quadrupole_0)
    {
        return value_0(params_0.offsets_0.w + u32(3) * atom_0 + component_0) + atom_state_0(atom_0).field_0[component_0];
    }
    var c_0 : u32;
    if((params_0.more_0.y) == u32(0))
    {
        var _S24 : array<u32, i32(6)> = array<u32, i32(6)>( u32(0), u32(1), u32(3), u32(2), u32(4), u32(5) );
        c_0 = _S24[component_0];
    }
    else
    {
        c_0 = component_0;
    }
    return value_0(params_0.more_0.x + u32(6) * atom_0 + c_0);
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
    var _S25 : bool;
    if(!finite4_0(o_0.gi_0))
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.gj_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.sigma0_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.sigma1_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.sigma2_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.cn_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.q_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.anis_i_0);
    }
    if(_S25)
    {
        _S25 = true;
    }
    else
    {
        _S25 = !finite4_0(o_0.anis_j_0);
    }
    if(_S25)
    {
        var _S26 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        var _S27 : vec4<f32> = vec4<f32>(0.0f);
        output_0[index_2].gi_0 = _S27;
        output_0[index_2].gj_0 = _S27;
        output_0[index_2].gk_0 = _S27;
        output_0[index_2].sigma0_0 = _S27;
        output_0[index_2].sigma1_0 = _S27;
        output_0[index_2].sigma2_0 = _S27;
        output_0[index_2].cn_0 = _S27;
        output_0[index_2].q_0 = _S27;
        output_0[index_2].anis_i_0 = _S27;
        output_0[index_2].anis_j_0 = _S27;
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

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_contract_main( _S28 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S29 : u32 = group_0.x + group_0.y * _S28.grid_0.x;
    if(_S29 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S30 : bool;
    if(_S29 >= (pairs_length_0()))
    {
        _S30 = true;
    }
    else
    {
        var _S31 : u32 = output_length_0();
        _S30 = _S29 >= _S31;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        var _S32 : bool = layout_valid_0();
        _S30 = !_S32;
    }
    if(_S30)
    {
        var _S33 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S34 : Pair_std430_0 = pairs_0[_S29];
    var _S35 : u32 = _S34.info_0.z;
    if(_S35 == u32(4294967295))
    {
        if(lane_0 == u32(0))
        {
            var _S36 : vec4<f32> = vec4<f32>(0.0f);
            output_0[_S29].gi_0 = _S36;
            output_0[_S29].gj_0 = _S36;
            output_0[_S29].gk_0 = _S36;
            output_0[_S29].sigma0_0 = _S36;
            output_0[_S29].sigma1_0 = _S36;
            output_0[_S29].sigma2_0 = _S36;
            output_0[_S29].cn_0 = _S36;
            output_0[_S29].q_0 = _S36;
            output_0[_S29].anis_i_0 = _S36;
            output_0[_S29].anis_j_0 = _S36;
        }
        return;
    }
    var _S37 : u32 = _S34.info_0.x;
    if(_S37 >= (params_0.counts_0.y))
    {
        _S30 = true;
    }
    else
    {
        _S30 = (_S34.info_0.y) >= (params_0.counts_0.y);
    }
    if(_S30)
    {
        var _S38 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S39 : Shell_std430_0 = shells_0[_S37];
    var _S40 : u32 = _S34.info_0.y;
    var _S41 : Shell_std430_0 = shells_0[_S40];
    var _S42 : bool = shell_valid_0(&(_S41));
    if(!_S42)
    {
        _S30 = true;
    }
    else
    {
        var _S43 : bool = shell_valid_0(&(_S39));
        _S30 = !_S43;
    }
    if(_S30)
    {
        var _S44 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S45 : vec4<u32> = _S41.indices_0;
    var _S46 : u32 = _S41.indices_0.x;
    var _S47 : vec4<u32> = _S39.indices_0;
    var _S48 : u32 = _S39.indices_0.x;
    var _S49 : u32 = u32(2) * _S41.indices_0.z + u32(1);
    var _S50 : u32 = _S49 * (u32(2) * _S39.indices_0.z + u32(1));
    var _S51 : u32 = u32(4294967295) / params_0.more_0.w;
    if(_S29 > _S51)
    {
        _S30 = true;
    }
    else
    {
        var _S52 : u32 = u32(4294967295) / (u32(19) * params_0.more_0.w);
        _S30 = _S29 > _S52;
    }
    if(_S30)
    {
        var _S53 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S54 : u32 = _S29 * u32(19) * params_0.more_0.w;
    var _S55 : u32 = _S29 * params_0.more_0.w;
    var _S56 : u32 = normal_length_0();
    if(_S54 > _S56)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (u32(19) * _S50) > (_S56 - _S54);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S55 > (scaled_length_0());
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S50 > (scaled_length_0() - _S55);
    }
    if(_S30)
    {
        var _S57 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S58 : vec3<f32> = vec3<f32>(_S34.image_scale_0.xyz);
    var _S59 : vec3<f32> = atom_state_0(_S46).position_cn_0.xyz - atom_state_0(_S48).position_cn_0.xyz - params_0.cell0_0.xyz * vec3<f32>(_S58.x) - params_0.cell1_0.xyz * vec3<f32>(_S58.y) - params_0.cell2_0.xyz * vec3<f32>(_S58.z);
    var _S60 : f32 = length(_S59);
    var _S61 : bool = _S60 < 9.999999960041972e-13f;
    var _S62 : f32 = (bitcast<f32>((_S34.info_0.w)));
    var _S63 : f32 = (bitcast<f32>((_S34.image_scale_0.w)));
    var _S64 : u32 = (_S35 & (u32(8)));
    var _S65 : f32 = select(_S62, 2.0f, _S64 != u32(0));
    var ge_0 : vec4<f32> = vec4<f32>(0.0f);
    var adi_0 : vec4<f32> = ge_0;
    var adj_0 : vec4<f32> = ge_0;
    var ge_1 : vec4<f32>;
    var ba_0 : vec4<f32>;
    var ca_0 : vec4<f32>;
    var stride_0 : u32;
    if(lane_0 < _S50)
    {
        var _S66 : u32 = _S47.y;
        var _S67 : u32 = lane_0 / _S49;
        var _S68 : u32 = _S66 + _S67;
        var _S69 : u32 = _S45.y;
        var _S70 : u32 = lane_0 % _S49;
        var _S71 : u32 = _S69 + _S70;
        var _S72 : u32 = _S68 * params_0.counts_0.w + _S71;
        var weight_0 : f32 = value_0(params_0.offsets_0.x + _S72);
        var _S73 : f32 = value_0(params_0.offsets_0.y + _S72);
        var _S74 : f32 = value_0(params_0.offsets_0.z + _S45.w) + value_0(params_0.offsets_0.z + _S47.w);
        if(!finite4_0(vec4<f32>(weight_0, _S73, _S74, _S60)))
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite4_0(vec4<f32>(_S62, _S63, 0.0f, 0.0f));
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite4_0(atom_state_0(_S46).position_cn_0);
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite4_0(atom_state_0(_S48).position_cn_0);
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite4_0(atom_state_0(_S46).field_0);
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite4_0(atom_state_0(_S48).field_0);
        }
        if(_S30)
        {
            var _S75 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        if(((_S35 & (u32(1)))) != u32(0))
        {
            _S30 = !_S61;
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            var _S76 : vec4<f32> = _S41.parameters_0;
            var _S77 : vec4<f32> = _S39.parameters_0;
            var _S78 : f32 = max(_S41.parameters_0.z + _S39.parameters_0.z, 9.999999960041972e-13f);
            var _S79 : vec2<f32> = polynomial_1(&(_S41), _S60, _S78);
            var _S80 : vec2<f32> = polynomial_1(&(_S39), _S60, _S78);
            var _S81 : f32 = _S76.y;
            var _S82 : f32 = _S77.y;
            var _S83 : f32 = _S79.x;
            var _S84 : f32 = _S80.x;
            var _S85 : f32 = _S63 * _S83 * _S84;
            var _S86 : f32 = 0.5f * (_S76.x + _S81 * atom_state_0(_S46).position_cn_0.w + (_S77.x + _S82 * atom_state_0(_S48).position_cn_0.w));
            var _S87 : f32 = _S86 * _S85;
            var _S88 : Jet_std430_0 = scaled_0[_S55 + lane_0];
            var _S89 : f32 = _S62 * weight_0;
            var _S90 : f32 = _S88.g_0.x;
            var _S91 : vec4<f32> = vec4<f32>(0.0f, 0.0f, vec2<f32>((_S89 * _S87)) * _S88.q_1.xy);
            var _S92 : vec4<f32> = vec4<f32>(vec2<f32>((0.5f * _S62 * weight_0 * _S90 * _S85)) * vec2<f32>(_S81, _S82), 0.0f, 0.0f);
            ge_1 = vec4<f32>(_S89) * vec4<f32>(vec3<f32>(_S87) * _S88.g_0.yzw + vec3<f32>((_S90 * (_S86 * _S63 * (_S79.y * _S84 + _S83 * _S80.y)))) * _S59 / vec3<f32>(_S60), _S87 * _S90);
            ba_0 = _S91;
            ca_0 = _S92;
        }
        else
        {
            ge_1 = ge_0;
            ba_0 = ge_0;
            ca_0 = ge_0;
        }
        if(((_S35 & (u32(2)))) != u32(0))
        {
            var _S93 : u32 = _S54 + u32(19) * lane_0;
            var contraction_0 : Jet_0;
            contraction_0.g_0 = ge_0;
            contraction_0.q_1 = ge_0;
            var _S94 : Jet_std430_0 = normal_0[_S93];
            var _S95 : f32 = -0.5f * weight_0;
            add_jet_0(&(contraction_0), &(_S94), _S95 * _S74 - _S73);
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
                var _S96 : Jet_std430_0 = normal_0[_S93 + u32(1) + stride_0];
                add_jet_0(&(contraction_0), &(_S96), _S95 * field_2(_S46, stride_0, false));
                if(_S64 == u32(0))
                {
                    var _S97 : Jet_std430_0 = normal_0[_S93 + u32(10) + stride_0];
                    add_jet_0(&(contraction_0), &(_S97), _S95 * field_2(_S48, stride_0, false));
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
                var _S98 : Jet_std430_0 = normal_0[_S93 + u32(4) + stride_0];
                add_jet_0(&(contraction_0), &(_S98), _S95 * field_2(_S46, stride_0, true));
                if(_S64 == u32(0))
                {
                    var _S99 : Jet_std430_0 = normal_0[_S93 + u32(13) + stride_0];
                    add_jet_0(&(contraction_0), &(_S99), _S95 * field_2(_S48, stride_0, true));
                }
                stride_0 = stride_0 + u32(1);
            }
            var ba_1 : vec4<f32> = ba_0 + vec4<f32>(vec2<f32>(_S65) * contraction_0.q_1.xy, 0.0f, 0.0f);
            ge_1 = ge_1 + vec4<f32>(_S62) * vec4<f32>(contraction_0.g_0.yzw, contraction_0.g_0.x);
            ba_0 = ba_1;
        }
        if(((_S35 & (u32(16)))) != u32(0))
        {
            var _S100 : u32 = _S54 + u32(19) * lane_0;
            if(!_S61)
            {
                var weight_1 : f32;
                if(_S46 != _S48)
                {
                    weight_1 = weight_0 + value_0(params_0.offsets_0.x + _S71 * params_0.counts_0.w + _S68);
                }
                else
                {
                    weight_1 = weight_0;
                }
                var _S101 : f32 = -0.5f * weight_1;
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
                    adi_0[stride_0] = _S101 * normal_0[_S100 + u32(1) + stride_0].g_0.x;
                    adj_0[stride_0] = _S101 * normal_0[_S100 + u32(10) + stride_0].g_0.x;
                    stride_0 = stride_0 + u32(1);
                }
            }
            else
            {
                var _S102 : f32 = - weight_0 * select(1.0f, 2.0f, _S37 != _S40);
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
                    adi_0[stride_0] = _S102 * normal_0[_S100 + u32(1) + stride_0].g_0.x;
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
        var _S103 : vec3<f32> = gradients_0[i32(0)].xyz;
        o_1.gi_0[i32(3)] = gradients_0[i32(0)].w;
        if(((_S35 & (u32(4)))) != u32(0))
        {
            if(_S46 != _S48)
            {
                o_1.gi_0 = gradients_0[i32(0)];
                o_1.gj_0 = vec4<f32>((vec3<f32>(0) - _S103), 0.0f);
            }
            var sigma0_1 : vec3<f32> = vec3<f32>(_S103.x) * _S59;
            var sigma1_1 : vec3<f32> = vec3<f32>(_S103.y) * _S59;
            var sigma2_1 : vec3<f32> = vec3<f32>(_S103.z) * _S59;
            var sigma0_2 : vec3<f32>;
            var sigma1_2 : vec3<f32>;
            var sigma2_2 : vec3<f32>;
            if((params_0.more_0.z) == u32(1))
            {
                var _S104 : vec3<f32> = vec3<f32>(0.5f);
                var _S105 : vec3<f32> = _S104 * (sigma1_1 + vec3<f32>(_S59.y) * _S103);
                var _S106 : vec3<f32> = _S104 * (sigma2_1 + vec3<f32>(_S59.z) * _S103);
                sigma0_2 = _S104 * (sigma0_1 + vec3<f32>(_S59.x) * _S103);
                sigma1_2 = _S105;
                sigma2_2 = _S106;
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
        store_0(_S29, o_1);
    }
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_onsite_main( _S107 : computeInput_1, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S108 : vec4<u32>;
    var _S109 : u32 = gid_0.x + gid_0.y * _S107.grid_1.x * u32(64);
    if(_S109 >= (params_0.counts_0.y))
    {
        return;
    }
    var _S110 : bool = layout_valid_0();
    var _S111 : bool;
    if(!_S110)
    {
        _S111 = true;
    }
    else
    {
        var _S112 : u32 = output_length_0();
        _S111 = _S109 >= _S112;
    }
    if(_S111)
    {
        var _S113 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S114 : Shell_std430_0 = shells_0[_S109];
    var _S115 : bool = shell_valid_0(&(_S114));
    if(!_S115)
    {
        var _S116 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var c_1 : u32 = u32(0);
    var sum_1 : f32 = 0.0f;
    for(;;)
    {
        var _S117 : vec4<u32> = _S114.indices_0;
        _S108 = _S114.indices_0;
        if(c_1 < (u32(2) * _S114.indices_0.z + u32(1)))
        {
        }
        else
        {
            break;
        }
        var _S118 : u32 = _S117.y + c_1;
        var sum_2 : f32 = sum_1 + value_0(params_0.offsets_0.x + _S118 * params_0.counts_0.w + _S118);
        c_1 = c_1 + u32(1);
        sum_1 = sum_2;
    }
    var _S119 : vec4<f32> = vec4<f32>(0.0f);
    var o_2 : Output_0;
    o_2.gi_0 = _S119;
    o_2.gj_0 = _S119;
    o_2.gk_0 = _S119;
    o_2.sigma0_0 = _S119;
    o_2.sigma1_0 = _S119;
    o_2.sigma2_0 = _S119;
    o_2.cn_0 = _S119;
    o_2.q_0 = _S119;
    o_2.anis_i_0 = _S119;
    o_2.anis_j_0 = _S119;
    var _S120 : f32 = _S114.parameters_0.y;
    o_2.gi_0[i32(3)] = sum_1 * (_S114.parameters_0.x + _S120 * atom_state_0(_S108.x).position_cn_0.w);
    o_2.cn_0[i32(0)] = sum_1 * _S120;
    store_0(_S109, o_2);
    return;
}
