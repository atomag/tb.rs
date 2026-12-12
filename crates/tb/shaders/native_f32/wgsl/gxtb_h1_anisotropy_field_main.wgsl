// Generated from Slang source `gxtb_h1_anisotropy_field_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct H1FieldParams_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) term_count_0 : u32,
    @align(8) pair_count_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(16) steepness_0 : f32,
    @align(4) reserved1_0 : f32,
    @align(8) reserved2_0 : f32,
    @align(4) reserved3_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : H1FieldParams_std140_0;
@binding(1) @group(0) var<storage, read> offsets_0 : array<u32>;

struct H1FieldPair_std430_0
{
    @align(8) atoms_0 : vec2<u32>,
    @align(8) scale_reference_0 : vec2<f32>,
};

@binding(3) @group(0) var<storage, read> pairs_0 : array<H1FieldPair_std430_0>;

@binding(5) @group(0) var<storage, read_write> field_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> pair_geometry_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> term_pairs_0 : array<u32>;

@binding(8) @group(0) var<uniform> layout_offset_0 : vec4<u32>;
@binding(6) @group(0) var<storage, read> adjoints_0 : array<vec2<f32>>;

@binding(9) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Response_std430_0
{
    @align(16) grad_0 : vec4<f32>,
    @align(16) sigma_0 : array<vec4<f32>, i32(3)>,
};

@binding(7) @group(0) var<storage, read_write> records_0 : array<Response_std430_0>;

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S1 : f32 = abs(value_0);
    if(_S1 == 0.0f)
    {
        return 0.0f;
    }
    var _S2 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S1);
    var _S3 : f32 = 1.0f - _S2 * (0.25482958555221558f + _S2 * (-0.2844967246055603f + _S2 * (1.42141377925872803f + _S2 * (-1.45315206050872803f + _S2 * 1.06140542030334473f)))) * exp(- _S1 * _S1);
    if(value_0 < 0.0f)
    {
        return - _S3;
    }
    return _S3;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_h1_anisotropy_field_main( _S4 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S5 : u32 = id_0.x + id_0.y * _S4.grid_0.x * u32(64);
    if(_S5 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S6 : vec3<f32> = vec3<f32>(0.0f);
    var correction_0 : vec3<f32> = _S6;
    var sum_0 : vec3<f32> = _S6;
    var other_0 : u32 = u32(0);
    for(;;)
    {
        if(other_0 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        var correction_1 : vec3<f32>;
        var sum_1 : vec3<f32>;
        if(other_0 == _S5)
        {
            correction_1 = correction_0;
            sum_1 = sum_0;
            var _S7 : u32 = other_0 + u32(1);
            correction_0 = correction_1;
            sum_0 = sum_1;
            other_0 = _S7;
            continue;
        }
        var _S8 : u32 = max(_S5, other_0);
        var _S9 : u32 = min(_S5, other_0);
        var _S10 : H1FieldPair_std430_0 = pairs_0[offsets_0[_S8] * params_0.pair_count_0 + offsets_0[_S9]];
        var _S11 : u32 = u32(1) + params_0.atom_count_0 + u32(2) * _S8;
        var _S12 : u32 = u32(1) + params_0.atom_count_0 + u32(2) * _S9;
        var _S13 : vec3<f32> = field_0[_S11].xyz - field_0[_S12].xyz;
        var _S14 : vec3<f32> = field_0[_S11 + u32(1)].xyz - field_0[_S12 + u32(1)].xyz;
        correction_1 = correction_0;
        sum_1 = sum_0;
        var image_0 : u32 = u32(0);
        for(;;)
        {
            if(image_0 < (params_0.term_count_0))
            {
            }
            else
            {
                break;
            }
            var _S15 : u32 = u32(2) * image_0;
            if((pair_geometry_0[_S15].w) < 0.0f)
            {
                image_0 = image_0 + u32(1);
                continue;
            }
            var _S16 : vec3<f32> = _S13 - pair_geometry_0[_S15].xyz + (_S14 - pair_geometry_0[_S15 + u32(1)].xyz);
            var _S17 : f32 = dot(_S16, _S16);
            var _S18 : bool;
            if(_S17 <= (params_0.reserved2_0))
            {
                _S18 = true;
            }
            else
            {
                _S18 = _S17 > (params_0.reserved1_0);
            }
            if(_S18)
            {
                image_0 = image_0 + u32(1);
                continue;
            }
            var _S19 : vec3<f32> = vec3<f32>((select(1.0f, -1.0f, _S8 == _S5) * _S10.scale_reference_0.x * (0.5f * (1.0f + portable_erf_0(- params_0.steepness_0 * (sqrt(_S17) - _S10.scale_reference_0.y)))))) * _S16 - correction_1;
            var _S20 : vec3<f32> = sum_1 + _S19;
            correction_1 = _S20 - sum_1 - _S19;
            sum_1 = _S20;
            image_0 = image_0 + u32(1);
        }
        var _S7 : u32 = other_0 + u32(1);
        correction_0 = correction_1;
        sum_0 = sum_1;
        other_0 = _S7;
    }
    field_0[u32(1) + _S5] = vec4<f32>(sum_0, 0.0f);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_h1_anisotropy_field_main(@builtin(global_invocation_id) invocation_0 : vec3<u32>)
{
    var _S21 : u32 = invocation_0.x;
    if(_S21 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S22 : u32 = offsets_0[_S21];
    var _S23 : u32 = offsets_0[_S21 + u32(1)];
    var value_1 : vec3<f32> = vec3<f32>(0.0f);
    var term_index_0 : u32 = _S22;
    for(;;)
    {
        if(term_index_0 < _S23)
        {
        }
        else
        {
            break;
        }
        var _S24 : u32 = term_pairs_0[term_index_0];
        var _S25 : H1FieldPair_std430_0 = pairs_0[_S24];
        var _S26 : vec3<f32> = pair_geometry_0[_S24].xyz;
        var term_index_1 : u32 = term_index_0 + u32(1);
        value_1 = fma(vec3<f32>((select(1.0f, -1.0f, (_S25.atoms_0.x) == _S21) * _S25.scale_reference_0.x * (0.5f * (1.0f + portable_erf_0(- params_0.steepness_0 * (sqrt(dot(_S26, _S26)) - _S25.scale_reference_0.y)))))), _S26, value_1);
        term_index_0 = term_index_1;
    }
    field_0[_S21] = vec4<f32>(value_1, 0.0f);
    return;
}

fn adjoint_0( atom_0 : u32) -> vec3<f32>
{
    var result_0 : vec3<f32> = vec3<f32>(0.0f);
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
        var _S27 : vec2<f32> = adjoints_0[layout_offset_0.x + u32(3) * atom_0 + axis_0];
        result_0[axis_0] = _S27.x + _S27.y;
        axis_0 = axis_0 + u32(1);
    }
    return result_0;
}

struct Response_0
{
     grad_0 : vec4<f32>,
     sigma_0 : array<vec4<f32>, i32(3)>,
};

var<workgroup> partial_0 : array<Response_0, i32(64)>;

fn finite_0( value_2 : vec4<f32>) -> bool
{
    var _S28 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((value_2))) & (_S28))) != _S28)));
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_h1_field_gradient_main( _S29 : computeInput_1, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var image_1 : u32;
    var axis_1 : u32;
    var _S30 : bool;
    var _S31 : u32 = group_0.x + group_0.y * _S29.grid_1.x;
    if(_S31 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S32 : vec4<f32> = vec4<f32>(0.0f);
    var _S33 : array<vec4<f32>, i32(3)> = array<vec4<f32>, i32(3)>(_S32, _S32, _S32);
    var result_1 : Response_0;
    result_1.grad_0 = _S32;
    result_1.sigma_0 = _S33;
    var other_1 : u32 = u32(0);
    for(;;)
    {
        if(other_1 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        if(_S31 == other_1)
        {
            other_1 = other_1 + u32(1);
            continue;
        }
        var _S34 : u32 = max(_S31, other_1);
        var _S35 : u32 = min(_S31, other_1);
        var _S36 : u32 = u32(1) + params_0.atom_count_0 + u32(2) * _S34;
        var _S37 : u32 = u32(1) + params_0.atom_count_0 + u32(2) * _S35;
        var _S38 : vec3<f32> = field_0[_S36].xyz - field_0[_S37].xyz;
        var _S39 : vec3<f32> = field_0[_S36 + u32(1)].xyz - field_0[_S37 + u32(1)].xyz;
        var _S40 : H1FieldPair_std430_0 = pairs_0[offsets_0[_S34] * params_0.pair_count_0 + offsets_0[_S35]];
        var _S41 : vec3<f32> = adjoint_0(_S35) - adjoint_0(_S34);
        image_1 = lane_0;
        for(;;)
        {
            if(image_1 < (params_0.term_count_0))
            {
            }
            else
            {
                break;
            }
            var _S42 : u32 = u32(2) * image_1;
            if((pair_geometry_0[_S42].w) < 0.0f)
            {
                image_1 = image_1 + u32(64);
                continue;
            }
            var _S43 : vec3<f32> = _S38 - pair_geometry_0[_S42].xyz + (_S39 - pair_geometry_0[_S42 + u32(1)].xyz);
            var _S44 : f32 = dot(_S43, _S43);
            if(_S44 <= (params_0.reserved2_0))
            {
                _S30 = true;
            }
            else
            {
                _S30 = _S44 > (params_0.reserved1_0);
            }
            if(_S30)
            {
                image_1 = image_1 + u32(64);
                continue;
            }
            var _S45 : f32 = sqrt(_S44);
            var _S46 : f32 = params_0.steepness_0 * (_S45 - _S40.scale_reference_0.y);
            var _S47 : f32 = - _S46;
            var _S48 : vec3<f32> = vec3<f32>(_S40.scale_reference_0.x) * (vec3<f32>((0.5f * (1.0f + portable_erf_0(_S47)))) * _S41 + vec3<f32>((- params_0.steepness_0 * exp(_S47 * _S46) / 1.7724539041519165f * dot(_S41, _S43) / _S45)) * _S43);
            var _S49 : bool = _S31 == _S34;
            result_1.grad_0 = result_1.grad_0 + vec4<f32>(select((vec3<f32>(0) - _S48), _S48, _S49), 0.0f);
            if(_S49)
            {
                axis_1 = u32(0);
                for(;;)
                {
                    if(axis_1 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    result_1.sigma_0[axis_1] = result_1.sigma_0[axis_1] + vec4<f32>(vec3<f32>(_S48[axis_1]) * _S43, 0.0f);
                    axis_1 = axis_1 + u32(1);
                }
            }
            image_1 = image_1 + u32(64);
        }
        other_1 = other_1 + u32(1);
    }
    partial_0[lane_0] = result_1;
    workgroupBarrier();
    image_1 = u32(32);
    for(;;)
    {
        if(image_1 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < image_1)
        {
            partial_0[lane_0].grad_0 = partial_0[lane_0].grad_0 + partial_0[lane_0 + image_1].grad_0;
            axis_1 = u32(0);
            for(;;)
            {
                if(axis_1 < u32(3))
                {
                }
                else
                {
                    break;
                }
                partial_0[lane_0].sigma_0[axis_1] = partial_0[lane_0].sigma_0[axis_1] + partial_0[lane_0 + image_1].sigma_0[axis_1];
                axis_1 = axis_1 + u32(1);
            }
        }
        workgroupBarrier();
        image_1 = image_1 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var _S50 : Response_0 = partial_0[i32(0)];
        if(!finite_0(partial_0[i32(0)].grad_0))
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite_0(_S50.sigma_0[i32(0)]);
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite_0(_S50.sigma_0[i32(1)]);
        }
        if(_S30)
        {
            _S30 = true;
        }
        else
        {
            _S30 = !finite_0(_S50.sigma_0[i32(2)]);
        }
        if(_S30)
        {
            var _S51 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        records_0[_S31].grad_0 = _S50.grad_0;
        records_0[_S31].sigma_0 = _S50.sigma_0;
    }
    return;
}
