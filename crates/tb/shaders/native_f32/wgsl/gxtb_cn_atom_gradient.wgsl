// Generated from Slang source `gxtb_cn_atom_gradient.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Channel_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) law_0 : vec4<f32>,
    @align(16) cell_0 : array<vec4<f32>, i32(3)>,
};

@binding(0) @group(0) var<uniform> params_0 : Channel_std140_0;
struct Atom_std430_0
{
    @align(16) pos_0 : vec4<f32>,
    @align(16) state_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

@binding(2) @group(0) var<storage, read> radii_0 : array<f32>;

@binding(3) @group(0) var<storage, read> images_0 : array<vec4<i32>>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Record_std430_0
{
    @align(16) components_0 : array<vec4<f32>, i32(8)>,
};

@binding(4) @group(0) var<storage, read_write> records_0 : array<Record_std430_0>;

@binding(5) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

struct StaticAtom_std430_0
{
    @align(16) position_internal_0 : vec4<f32>,
    @align(16) rep0_0 : vec4<f32>,
    @align(16) rep1_0 : vec4<f32>,
    @align(16) charge_0 : vec4<f32>,
};

@binding(8) @group(0) var<storage, read_write> inputs_0 : array<StaticAtom_std430_0>;

struct Sums_0
{
     gradient_0 : vec3<f32>,
     xx_0 : vec3<f32>,
     yy_0 : vec3<f32>,
     zz_0 : vec3<f32>,
};

var<workgroup> partial_0 : array<Sums_0, i32(64)>;

fn finite_0( value_0 : vec3<f32>) -> bool
{
    var _S1 : vec3<u32> = vec3<u32>(u32(2139095040));
    return (all(((((bitcast<vec3<u32>>((value_0))) & (_S1))) != _S1)));
}

fn pround_0( value_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_1))) ^ ((bitcast<u32>((params_0.law_0.w))))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S2 : f32 = pround_0(a_0 + b_0);
    var _S3 : f32 = pround_0(_S2 - a_0);
    return vec2<f32>(_S2, pround_0(pround_0(a_0 - pround_0(_S2 - _S3)) + pround_0(b_0 - _S3)));
}

fn padd_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S4 : vec2<f32> = psum_0(a_1.x, b_1.x);
    return psum_0(_S4.x, pround_0(pround_0(_S4.y + a_1.y) + b_1.y));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_cn_atom_gradient_main( _S5 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var image_0 : u32;
    var _S6 : bool;
    var _S7 : u32 = group_0.x + _S5.grid_0.x * group_0.y;
    if(_S7 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S8 : vec3<f32> = vec3<f32>(0.0f);
    var total_0 : Sums_0;
    total_0.gradient_0 = _S8;
    total_0.xx_0 = _S8;
    total_0.yy_0 = _S8;
    total_0.zz_0 = _S8;
    var other_0 : u32 = u32(0);
    for(;;)
    {
        if(other_0 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S9 : u32 = max(_S7, other_0);
        var _S10 : u32 = min(_S7, other_0);
        var _S11 : bool = _S9 == _S10;
        var _S12 : vec3<f32> = atoms_0[_S9].pos_0.xyz - atoms_0[_S10].pos_0.xyz;
        var _S13 : f32 = radii_0[_S9] + radii_0[_S10];
        var _S14 : u32 = params_0.counts_0.z;
        var _S15 : f32 = atoms_0[_S9].adjoint_0[_S14] + select(atoms_0[_S10].adjoint_0[_S14], 0.0f, _S11);
        image_0 = lane_0;
        for(;;)
        {
            if(image_0 < (params_0.counts_0.y))
            {
            }
            else
            {
                break;
            }
            if((images_0[image_0].w) < i32(0))
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            var _S16 : vec3<f32> = vec3<f32>(images_0[image_0].xyz);
            var _S17 : vec3<f32> = _S12 - params_0.cell_0[i32(0)].xyz * vec3<f32>(_S16.x) - params_0.cell_0[i32(1)].xyz * vec3<f32>(_S16.y) - params_0.cell_0[i32(2)].xyz * vec3<f32>(_S16.z);
            var _S18 : f32 = dot(_S17, _S17);
            if(_S18 < 9.999999960041972e-13f)
            {
                _S6 = true;
            }
            else
            {
                if((params_0.law_0.x) != 0.0f)
                {
                    _S6 = _S18 > (params_0.law_0.x);
                }
                else
                {
                    _S6 = false;
                }
            }
            if(_S6)
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            var _S19 : f32 = sqrt(_S18);
            var _S20 : f32 = params_0.law_0.y * (_S19 / _S13 - 1.0f);
            var _S21 : vec3<f32> = vec3<f32>((- _S15 * params_0.law_0.y * exp(- _S20 * _S20) / (_S13 * 1.7724539041519165f * _S19))) * _S17;
            if(!_S11)
            {
                total_0.gradient_0 = total_0.gradient_0 + select((vec3<f32>(0) - _S21), _S21, _S7 == _S9);
            }
            if(_S7 == _S9)
            {
                total_0.xx_0 = total_0.xx_0 + vec3<f32>(_S21.x) * _S17;
                total_0.yy_0 = total_0.yy_0 + vec3<f32>(_S21.y) * _S17;
                total_0.zz_0 = total_0.zz_0 + vec3<f32>(_S21.z) * _S17;
            }
            image_0 = image_0 + u32(64);
        }
        other_0 = other_0 + u32(1);
    }
    partial_0[lane_0] = total_0;
    workgroupBarrier();
    image_0 = u32(32);
    for(;;)
    {
        if(image_0 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < image_0)
        {
            var _S22 : Sums_0 = partial_0[lane_0 + image_0];
            partial_0[lane_0].gradient_0 = partial_0[lane_0].gradient_0 + partial_0[lane_0 + image_0].gradient_0;
            partial_0[lane_0].xx_0 = partial_0[lane_0].xx_0 + _S22.xx_0;
            partial_0[lane_0].yy_0 = partial_0[lane_0].yy_0 + _S22.yy_0;
            partial_0[lane_0].zz_0 = partial_0[lane_0].zz_0 + _S22.zz_0;
        }
        workgroupBarrier();
        image_0 = image_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var _S23 : Sums_0 = partial_0[i32(0)];
        if(!finite_0(partial_0[i32(0)].gradient_0))
        {
            _S6 = true;
        }
        else
        {
            _S6 = !finite_0(_S23.xx_0);
        }
        if(_S6)
        {
            _S6 = true;
        }
        else
        {
            _S6 = !finite_0(_S23.yy_0);
        }
        if(_S6)
        {
            _S6 = true;
        }
        else
        {
            _S6 = !finite_0(_S23.zz_0);
        }
        if(_S6)
        {
            var _S24 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        records_0[_S7].components_0[i32(3)] = vec4<f32>(_S23.xx_0, 0.0f);
        records_0[_S7].components_0[i32(4)] = vec4<f32>(_S23.yy_0, 0.0f);
        records_0[_S7].components_0[i32(5)] = vec4<f32>(_S23.zz_0, 0.0f);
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
            var _S25 : u32 = params_0.counts_0.w + u32(3) * _S7 + axis_0;
            output_0[_S25] = padd_0(output_0[_S25], vec2<f32>(_S23.gradient_0[axis_0], 0.0f));
            axis_0 = axis_0 + u32(1);
        }
    }
    return;
}

var<workgroup> coordination_0 : array<vec2<f32>, i32(64)>;

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_geometry_atoms_main( _S26 : computeInput_1, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var image_1 : u32;
    var _S27 : bool;
    var _S28 : u32 = group_1.x + group_1.y * _S26.grid_1.x;
    var _S29 : u32 = params_0.counts_0.x;
    if(_S28 >= _S29)
    {
        return;
    }
    var sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var other_1 : u32 = u32(0);
    for(;;)
    {
        if(other_1 < _S29)
        {
        }
        else
        {
            break;
        }
        var _S30 : u32 = u32(1) + _S29;
        var _S31 : u32 = _S30 + u32(2) * max(other_1, _S28);
        var _S32 : u32 = _S30 + u32(2) * min(other_1, _S28);
        var _S33 : f32 = radii_0[other_1] + radii_0[_S28];
        var _S34 : vec3<f32> = geometry_0[_S31].xyz - geometry_0[_S32].xyz;
        var _S35 : vec3<f32> = geometry_0[_S31 + u32(1)].xyz - geometry_0[_S32 + u32(1)].xyz;
        var sum_1 : vec2<f32> = sum_0;
        image_1 = lane_1;
        for(;;)
        {
            if(image_1 < (params_0.counts_0.y))
            {
            }
            else
            {
                break;
            }
            var _S36 : vec3<f32> = vec3<f32>(images_0[image_1].xyz);
            var _S37 : vec3<f32> = _S34 - (params_0.cell_0[i32(0)].xyz * vec3<f32>(_S36.x) + params_0.cell_0[i32(1)].xyz * vec3<f32>(_S36.y) + params_0.cell_0[i32(2)].xyz * vec3<f32>(_S36.z)) + _S35;
            var _S38 : f32 = dot(_S37, _S37);
            if(_S38 < 9.999999960041972e-13f)
            {
                _S27 = true;
            }
            else
            {
                _S27 = _S38 > (params_0.law_0.x);
            }
            if(_S27)
            {
                image_1 = image_1 + u32(64);
                continue;
            }
            var _S39 : f32 = - params_0.law_0.y * (sqrt(_S38) - _S33) / _S33;
            var _S40 : f32 = 1.0f / (1.0f + 0.32759109139442444f * abs(_S39));
            var _S41 : f32 = 0.5f * (_S40 * (0.25482958555221558f + _S40 * (-0.2844967246055603f + _S40 * (1.42141377925872803f + _S40 * (-1.45315206050872803f + _S40 * 1.06140542030334473f))))) * exp(- _S39 * _S39);
            sum_1 = padd_0(sum_1, vec2<f32>(select(_S41, 1.0f - _S41, _S39 >= 0.0f), 0.0f));
            image_1 = image_1 + u32(64);
        }
        var _S42 : u32 = other_1 + u32(1);
        sum_0 = sum_1;
        other_1 = _S42;
    }
    coordination_0[lane_1] = sum_0;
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
        if(lane_1 < image_1)
        {
            coordination_0[lane_1] = padd_0(coordination_0[lane_1], coordination_0[lane_1 + image_1]);
        }
        workgroupBarrier();
        image_1 = image_1 / u32(2);
    }
    if(lane_1 == u32(0))
    {
        var _S43 : u32 = u32(1) + _S29 + u32(2) * _S28;
        var _S44 : vec4<f32> = geometry_0[_S43] + geometry_0[_S43 + u32(1)];
        var _S45 : f32 = coordination_0[i32(0)].x + coordination_0[i32(0)].y;
        if(!finite_0(_S44.xyz))
        {
            _S27 = true;
        }
        else
        {
            _S27 = !finite_0(vec3<f32>(_S45, _S44.w, 0.0f));
        }
        if(_S27)
        {
            var _S46 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        inputs_0[_S28].position_internal_0 = _S44;
        inputs_0[_S28].rep1_0[i32(1)] = _S45;
    }
    return;
}
