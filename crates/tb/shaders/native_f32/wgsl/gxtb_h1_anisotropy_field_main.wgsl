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
        var _S21 : vec2<f32> = adjoints_0[layout_offset_0.x + u32(3) * atom_0 + axis_0];
        result_0[axis_0] = _S21.x + _S21.y;
        axis_0 = axis_0 + u32(1);
    }
    return result_0;
}

struct WorkgroupResponse_0
{
     grad_1 : vec4<f32>,
     sigma0_0 : vec4<f32>,
     sigma1_0 : vec4<f32>,
     sigma2_0 : vec4<f32>,
};

var<workgroup> partial_0 : array<WorkgroupResponse_0, i32(64)>;

fn finite_0( value_1 : vec4<f32>) -> bool
{
    var _S22 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((value_1))) & (_S22))) != _S22)));
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

struct Response_0
{
     grad_0 : vec4<f32>,
     sigma_0 : array<vec4<f32>, i32(3)>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_h1_field_gradient_main( _S23 : computeInput_1, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var image_1 : u32;
    var _S24 : bool;
    var _S25 : u32 = group_0.x + group_0.y * _S23.grid_1.x;
    if(_S25 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S26 : vec4<f32> = vec4<f32>(0.0f);
    var _S27 : array<vec4<f32>, i32(3)> = array<vec4<f32>, i32(3)>(_S26, _S26, _S26);
    var result_1 : Response_0;
    result_1.grad_0 = _S26;
    result_1.sigma_0 = _S27;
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
        if(_S25 == other_1)
        {
            other_1 = other_1 + u32(1);
            continue;
        }
        var _S28 : u32 = max(_S25, other_1);
        var _S29 : u32 = min(_S25, other_1);
        var _S30 : u32 = u32(1) + params_0.atom_count_0 + u32(2) * _S28;
        var _S31 : u32 = u32(1) + params_0.atom_count_0 + u32(2) * _S29;
        var _S32 : vec3<f32> = field_0[_S30].xyz - field_0[_S31].xyz;
        var _S33 : vec3<f32> = field_0[_S30 + u32(1)].xyz - field_0[_S31 + u32(1)].xyz;
        var _S34 : H1FieldPair_std430_0 = pairs_0[offsets_0[_S28] * params_0.pair_count_0 + offsets_0[_S29]];
        var _S35 : vec3<f32> = adjoint_0(_S29) - adjoint_0(_S28);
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
            var _S36 : u32 = u32(2) * image_1;
            if((pair_geometry_0[_S36].w) < 0.0f)
            {
                image_1 = image_1 + u32(64);
                continue;
            }
            var _S37 : vec3<f32> = _S32 - pair_geometry_0[_S36].xyz + (_S33 - pair_geometry_0[_S36 + u32(1)].xyz);
            var _S38 : f32 = dot(_S37, _S37);
            if(_S38 <= (params_0.reserved2_0))
            {
                _S24 = true;
            }
            else
            {
                _S24 = _S38 > (params_0.reserved1_0);
            }
            if(_S24)
            {
                image_1 = image_1 + u32(64);
                continue;
            }
            var _S39 : f32 = sqrt(_S38);
            var _S40 : f32 = params_0.steepness_0 * (_S39 - _S34.scale_reference_0.y);
            var _S41 : f32 = - _S40;
            var _S42 : vec3<f32> = vec3<f32>(_S34.scale_reference_0.x) * (vec3<f32>((0.5f * (1.0f + portable_erf_0(_S41)))) * _S35 + vec3<f32>((- params_0.steepness_0 * exp(_S41 * _S40) / 1.7724539041519165f * dot(_S35, _S37) / _S39)) * _S37);
            var _S43 : bool = _S25 == _S28;
            result_1.grad_0 = result_1.grad_0 + vec4<f32>(select((vec3<f32>(0) - _S42), _S42, _S43), 0.0f);
            var _S44 : bool;
            if((layout_offset_0.y) == u32(0))
            {
                _S44 = _S43;
            }
            else
            {
                _S44 = false;
            }
            if(_S44)
            {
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
                    result_1.sigma_0[axis_1] = result_1.sigma_0[axis_1] + vec4<f32>(vec3<f32>(_S42[axis_1]) * _S37, 0.0f);
                    axis_1 = axis_1 + u32(1);
                }
            }
            image_1 = image_1 + u32(64);
        }
        other_1 = other_1 + u32(1);
    }
    partial_0[lane_0].grad_1 = result_1.grad_0;
    partial_0[lane_0].sigma0_0 = result_1.sigma_0[i32(0)];
    partial_0[lane_0].sigma1_0 = result_1.sigma_0[i32(1)];
    partial_0[lane_0].sigma2_0 = result_1.sigma_0[i32(2)];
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
            partial_0[lane_0].grad_1 = partial_0[lane_0].grad_1 + partial_0[lane_0 + image_1].grad_1;
            partial_0[lane_0].sigma0_0 = partial_0[lane_0].sigma0_0 + partial_0[lane_0 + image_1].sigma0_0;
            partial_0[lane_0].sigma1_0 = partial_0[lane_0].sigma1_0 + partial_0[lane_0 + image_1].sigma1_0;
            partial_0[lane_0].sigma2_0 = partial_0[lane_0].sigma2_0 + partial_0[lane_0 + image_1].sigma2_0;
        }
        workgroupBarrier();
        image_1 = image_1 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var _S45 : WorkgroupResponse_0 = partial_0[i32(0)];
        if(!finite_0(partial_0[i32(0)].grad_1))
        {
            _S24 = true;
        }
        else
        {
            _S24 = !finite_0(_S45.sigma0_0);
        }
        if(_S24)
        {
            _S24 = true;
        }
        else
        {
            _S24 = !finite_0(_S45.sigma1_0);
        }
        if(_S24)
        {
            _S24 = true;
        }
        else
        {
            _S24 = !finite_0(_S45.sigma2_0);
        }
        if(_S24)
        {
            var _S46 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var record_0 : Response_0;
        record_0.grad_0 = _S45.grad_1;
        record_0.sigma_0[i32(0)] = _S45.sigma0_0;
        record_0.sigma_0[i32(1)] = _S45.sigma1_0;
        record_0.sigma_0[i32(2)] = _S45.sigma2_0;
        records_0[_S25].grad_0 = record_0.grad_0;
        records_0[_S25].sigma_0 = record_0.sigma_0;
    }
    return;
}
