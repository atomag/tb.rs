// Generated from Slang source `gxtb_periodic_repulsion.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) dims_0 : vec4<u32>,
    @align(16) cutoff_0 : vec2<f32>,
    @align(8) finite_layout_0 : u32,
    @align(4) pad_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(5) @group(0) var<storage, read_write> matrix_value_0 : array<f32>;

@binding(1) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> images_0 : array<vec4<f32>>;

struct Species_std430_0
{
    @align(4) type_id_0 : u32,
    @align(4) alpha_0 : f32,
    @align(4) scale_0 : f32,
    @align(4) pad_1 : u32,
};

@binding(3) @group(0) var<storage, read> species_0 : array<Species_std430_0>;

struct Pair_std430_0
{
    @align(16) first_0 : vec4<f32>,
    @align(16) second_0 : vec4<f32>,
    @align(16) damping_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

struct Response_std430_0
{
    @align(16) grad_cn_0 : vec4<f32>,
    @align(16) sigma_0 : array<vec4<f32>, i32(3)>,
};

@binding(8) @group(0) var<storage, read_write> records_0 : array<Response_std430_0>;

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.dims_0.w))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = pround_0(a_0 + b_0);
    var _S2 : f32 = pround_0(_S1 - a_0);
    return vec2<f32>(_S1, pround_0(pround_0(a_0 - pround_0(_S1 - _S2)) + pround_0(b_0 - _S2)));
}

fn padd_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : vec2<f32> = psum_0(a_1.x, b_1.x);
    return psum_0(_S3.x, pround_0(pround_0(_S3.y + a_1.y) + b_1.y));
}

fn pmul_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S4 : f32 = a_2.x;
    var _S5 : f32 = b_2.x;
    var _S6 : f32 = pround_0(_S4 * _S5);
    return psum_0(_S6, pround_0(pround_0(fma(_S4, _S5, - _S6) + _S4 * b_2.y) + a_2.y * _S5));
}

struct Separation_0
{
     r_0 : vec3<f32>,
     square_0 : vec2<f32>,
};

fn separation_0( left_0 : u32,  right_0 : u32,  image_0 : u32) -> Separation_0
{
    var _S7 : vec2<f32> = vec2<f32>(0.0f);
    var result_0 : Separation_0;
    result_0.r_0 = vec3<f32>(0.0f);
    result_0.square_0 = _S7;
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
        var _S8 : u32 = u32(2) * image_0;
        var _S9 : vec2<f32> = padd_0(padd_0(vec2<f32>(geometry_0[left_0][axis_0], geometry_0[left_0 + u32(1)][axis_0]), (vec2<f32>(0) - vec2<f32>(geometry_0[right_0][axis_0], geometry_0[right_0 + u32(1)][axis_0]))), (vec2<f32>(0) - vec2<f32>(images_0[_S8][axis_0], images_0[_S8 + u32(1)][axis_0])));
        result_0.square_0 = padd_0(result_0.square_0, pmul_0(_S9, _S9));
        result_0.r_0[axis_0] = _S9.x + _S9.y;
        axis_0 = axis_0 + u32(1);
    }
    return result_0;
}

fn atomic_alpha_0( owner_0 : u32,  cn_0 : f32) -> f32
{
    return species_0[owner_0].alpha_0 * (1.0f + species_0[owner_0].scale_0 * (sqrt(cn_0 + 9.999999960041972e-13f) - 9.99999997475242708e-07f));
}

fn radial_0( distance_0 : f32,  alpha_1 : f32,  pair_0 : ptr<function, Pair_std430_0>) -> vec3<f32>
{
    var _S10 : f32 = 1.0f / distance_0;
    var _S11 : f32 = (*pair_0).first_0.z * _S10;
    var _S12 : f32 = _S11 * _S11;
    var _S13 : f32 = (*pair_0).second_0.x * _S11 * _S12;
    var _S14 : f32 = (*pair_0).second_0.y * _S12 * _S12;
    var _S15 : f32 = (*pair_0).first_0.y * _S10;
    var _S16 : f32 = (*pair_0).first_0.w;
    var _S17 : f32 = 1.0f + _S15 + _S16 * _S12 + _S13 + _S14;
    var _S18 : f32 = distance_0 + (*pair_0).first_0.x;
    var _S19 : f32 = (*pair_0).second_0.z;
    var _S20 : f32 = pow(_S18, _S19);
    var _S21 : f32 = (*pair_0).second_0.w;
    var _S22 : f32 = (*pair_0).damping_0.x * pow(_S18, _S21);
    var _S23 : f32 = - alpha_1;
    var _S24 : f32 = exp(_S23 * _S20);
    var _S25 : f32 = (*pair_0).damping_0.y * exp(_S23 * _S22);
    var _S26 : f32 = _S24 + _S25;
    return vec3<f32>(_S17 * _S26, - _S10 * (_S15 + 2.0f * _S16 * _S12 + 3.0f * _S13 + 4.0f * _S14) * _S26 - _S17 * alpha_1 / _S18 * (_S19 * _S20 * _S24 + _S21 * _S22 * _S25), - _S17 * (_S20 * _S24 + _S22 * _S25));
}

fn radial_1( distance_1 : f32,  alpha_2 : f32,  pair_1 : ptr<function, Pair_std430_0>) -> vec3<f32>
{
    var _S27 : f32 = 1.0f / distance_1;
    var _S28 : f32 = (*pair_1).first_0.z * _S27;
    var _S29 : f32 = _S28 * _S28;
    var _S30 : f32 = (*pair_1).second_0.x * _S28 * _S29;
    var _S31 : f32 = (*pair_1).second_0.y * _S29 * _S29;
    var _S32 : f32 = (*pair_1).first_0.y * _S27;
    var _S33 : f32 = (*pair_1).first_0.w;
    var _S34 : f32 = 1.0f + _S32 + _S33 * _S29 + _S30 + _S31;
    var _S35 : f32 = distance_1 + (*pair_1).first_0.x;
    var _S36 : f32 = (*pair_1).second_0.z;
    var _S37 : f32 = pow(_S35, _S36);
    var _S38 : f32 = (*pair_1).second_0.w;
    var _S39 : f32 = (*pair_1).damping_0.x * pow(_S35, _S38);
    var _S40 : f32 = - alpha_2;
    var _S41 : f32 = exp(_S40 * _S37);
    var _S42 : f32 = (*pair_1).damping_0.y * exp(_S40 * _S39);
    var _S43 : f32 = _S41 + _S42;
    return vec3<f32>(_S34 * _S43, - _S27 * (_S32 + 2.0f * _S33 * _S29 + 3.0f * _S30 + 4.0f * _S31) * _S43 - _S34 * alpha_2 / _S35 * (_S36 * _S37 * _S41 + _S38 * _S39 * _S42), - _S34 * (_S37 * _S41 + _S39 * _S42));
}

fn molecular_repulsion_0( k_0 : u32,  nat_0 : u32)
{
    var _S44 : u32 = k_0 / nat_0;
    var _S45 : u32 = k_0 % nat_0;
    var _S46 : bool;
    if(_S44 >= nat_0)
    {
        _S46 = true;
    }
    else
    {
        _S46 = _S45 > _S44;
    }
    if(_S46)
    {
        return;
    }
    if(_S44 == _S45)
    {
        matrix_value_0[k_0] = 0.0f;
        return;
    }
    var _S47 : u32 = u32(1) + nat_0;
    var _S48 : u32 = _S47 + u32(2) * _S44;
    var _S49 : u32 = _S47 + u32(2) * _S45;
    var _S50 : Separation_0 = separation_0(_S48, _S49, u32(0));
    if((padd_0(_S50.square_0, (vec2<f32>(0) - params_0.cutoff_0)).x) <= 0.0f)
    {
        _S46 = (_S50.square_0.x) >= 9.999999960041972e-13f;
    }
    else
    {
        _S46 = false;
    }
    var energy_0 : f32;
    if(_S46)
    {
        var _S51 : f32 = atomic_alpha_0(_S44, geometry_0[_S48].w + geometry_0[_S48 + u32(1)].w);
        var _S52 : f32 = atomic_alpha_0(_S45, geometry_0[_S49].w + geometry_0[_S49 + u32(1)].w);
        var _S53 : Pair_std430_0 = pairs_0[species_0[_S45].type_id_0 * params_0.dims_0.z + species_0[_S44].type_id_0];
        var _S54 : vec3<f32> = radial_0(sqrt(_S50.square_0.x), _S51 * _S52 / (_S51 + _S52), &(_S53));
        energy_0 = _S54.x;
    }
    else
    {
        energy_0 = 0.0f;
    }
    if((((bitcast<u32>((energy_0))) & (u32(2139095040)))) == u32(2139095040))
    {
        var _S55 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    matrix_value_0[k_0] = energy_0;
    matrix_value_0[_S45 * nat_0 + _S44] = energy_0;
    return;
}

var<workgroup> partial_0 : array<vec2<f32>, i32(64)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_repulsion_main( _S56 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S57 : u32 = params_0.dims_0.x;
    var _S58 : u32 = group_0.x + _S56.grid_0.x * group_0.y;
    if((params_0.finite_layout_0) != u32(0))
    {
        molecular_repulsion_0(u32(64) * _S58 + lane_0, _S57);
        return;
    }
    var _S59 : u32 = _S58 / _S57;
    var _S60 : u32 = _S58 % _S57;
    var _S61 : bool;
    if(_S59 >= _S57)
    {
        _S61 = true;
    }
    else
    {
        _S61 = _S60 > _S59;
    }
    if(_S61)
    {
        return;
    }
    var _S62 : u32 = u32(1) + _S57;
    var _S63 : u32 = _S62 + u32(2) * _S59;
    var _S64 : u32 = _S62 + u32(2) * _S60;
    var _S65 : f32 = atomic_alpha_0(_S59, geometry_0[_S63].w + geometry_0[_S63 + u32(1)].w);
    var _S66 : f32 = atomic_alpha_0(_S60, geometry_0[_S64].w + geometry_0[_S64 + u32(1)].w);
    var _S67 : f32 = _S65 * _S66 / (_S65 + _S66);
    var _S68 : Pair_std430_0 = pairs_0[species_0[_S60].type_id_0 * params_0.dims_0.z + species_0[_S59].type_id_0];
    var sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var image_1 : u32 = lane_0;
    for(;;)
    {
        if(image_1 < (params_0.dims_0.y))
        {
        }
        else
        {
            break;
        }
        if((images_0[u32(2) * image_1].w) < 0.0f)
        {
            image_1 = image_1 + u32(64);
            continue;
        }
        var _S69 : Separation_0 = separation_0(_S63, _S64, image_1);
        if((padd_0(_S69.square_0, (vec2<f32>(0) - params_0.cutoff_0)).x) > 0.0f)
        {
            _S61 = true;
        }
        else
        {
            _S61 = (_S69.square_0.x) < 9.999999960041972e-13f;
        }
        if(_S61)
        {
            image_1 = image_1 + u32(64);
            continue;
        }
        var _S70 : vec3<f32> = radial_1(sqrt(_S69.square_0.x), _S67, &(_S68));
        sum_0 = padd_0(sum_0, vec2<f32>(_S70.x, 0.0f));
        image_1 = image_1 + u32(64);
    }
    partial_0[lane_0] = sum_0;
    workgroupBarrier();
    var stride_0 : u32 = u32(32);
    for(;;)
    {
        if(stride_0 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < stride_0)
        {
            partial_0[lane_0] = padd_0(partial_0[lane_0], partial_0[lane_0 + stride_0]);
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var _S71 : f32 = partial_0[i32(0)].x + partial_0[i32(0)].y;
        if((((bitcast<u32>((_S71))) & (u32(2139095040)))) == u32(2139095040))
        {
            var _S72 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        matrix_value_0[_S58] = _S71;
        if(_S59 != _S60)
        {
            matrix_value_0[_S60 * _S57 + _S59] = _S71;
        }
    }
    return;
}

fn zeff_0( atom_0 : ptr<function, Atom_std430_0>) -> f32
{
    var _S73 : f32 = (*atom_0).descriptor_0.y;
    return (*atom_0).coefficients_0.x * (1.0f - (*atom_0).coefficients_0.y * _S73 + (*atom_0).coefficients_0.z * _S73 * _S73);
}

struct WorkgroupResponse_0
{
     grad_cn_1 : vec4<f32>,
     sigma0_0 : vec4<f32>,
     sigma1_0 : vec4<f32>,
     sigma2_0 : vec4<f32>,
};

var<workgroup> workspace_0 : array<WorkgroupResponse_0, i32(64)>;

fn valid_0( value_1 : vec4<f32>) -> bool
{
    var _S74 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((value_1))) & (_S74))) != _S74)));
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

struct Response_0
{
     grad_cn_0 : vec4<f32>,
     sigma_0 : array<vec4<f32>, i32(3)>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_repulsion_gradient_main( _S75 : computeInput_1, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var image_2 : u32;
    var _S76 : bool;
    var _S77 : u32 = group_1.x + group_1.y * _S75.grid_1.x;
    var _S78 : u32 = params_0.dims_0.x;
    if(_S77 >= _S78)
    {
        return;
    }
    var _S79 : vec4<f32> = vec4<f32>(0.0f);
    var _S80 : array<vec4<f32>, i32(3)> = array<vec4<f32>, i32(3)>(_S79, _S79, _S79);
    var total_0 : Response_0;
    total_0.grad_cn_0 = _S79;
    total_0.sigma_0 = _S80;
    var _S81 : u32 = u32(1) + _S78;
    var _S82 : u32 = _S81 + u32(2) * _S77;
    var _S83 : f32 = species_0[_S77].alpha_0 * species_0[_S77].scale_0 * 0.5f / sqrt(geometry_0[_S82].w + geometry_0[_S82 + u32(1)].w + 9.999999960041972e-13f);
    var other_0 : u32 = u32(0);
    for(;;)
    {
        if(other_0 < _S78)
        {
        }
        else
        {
            break;
        }
        var _S84 : u32 = max(_S77, other_0);
        var _S85 : u32 = min(_S77, other_0);
        var _S86 : u32 = _S81 + u32(2) * _S84;
        var _S87 : u32 = _S81 + u32(2) * _S85;
        var _S88 : f32 = atomic_alpha_0(_S84, geometry_0[_S86].w + geometry_0[_S86 + u32(1)].w);
        var _S89 : f32 = atomic_alpha_0(_S85, geometry_0[_S87].w + geometry_0[_S87 + u32(1)].w);
        var _S90 : f32 = _S88 + _S89;
        var _S91 : f32 = _S88 * _S89 / _S90;
        var _S92 : bool = _S77 == _S84;
        var _S93 : f32 = select(_S88, _S89, _S92) / _S90;
        var _S94 : Pair_std430_0 = pairs_0[species_0[_S85].type_id_0 * params_0.dims_0.z + species_0[_S84].type_id_0];
        var _S95 : Atom_std430_0 = atoms_0[_S84];
        var _S96 : f32 = zeff_0(&(_S95));
        var _S97 : Atom_std430_0 = atoms_0[_S85];
        var _S98 : f32 = zeff_0(&(_S97));
        var _S99 : f32 = _S96 * _S98;
        image_2 = lane_1;
        for(;;)
        {
            if(image_2 < (params_0.dims_0.y))
            {
            }
            else
            {
                break;
            }
            if((images_0[u32(2) * image_2].w) < 0.0f)
            {
                image_2 = image_2 + u32(64);
                continue;
            }
            var _S100 : Separation_0 = separation_0(_S86, _S87, image_2);
            if((padd_0(_S100.square_0, (vec2<f32>(0) - params_0.cutoff_0)).x) > 0.0f)
            {
                _S76 = true;
            }
            else
            {
                _S76 = (_S100.square_0.x) < 9.999999960041972e-13f;
            }
            if(_S76)
            {
                image_2 = image_2 + u32(64);
                continue;
            }
            var _S101 : f32 = sqrt(_S100.square_0.x);
            var _S102 : vec3<f32> = radial_1(_S101, _S91, &(_S94));
            var _S103 : vec3<f32> = vec3<f32>((_S99 * _S102.y / _S101)) * _S100.r_0;
            total_0.grad_cn_0[i32(3)] = total_0.grad_cn_0[i32(3)] + _S99 * _S102.z * _S93 * _S93 * _S83;
            if(_S84 != _S85)
            {
                total_0.grad_cn_0 = total_0.grad_cn_0 + vec4<f32>(select((vec3<f32>(0) - _S103), _S103, _S92), 0.0f);
            }
            if(_S92)
            {
                var _S104 : vec3<f32> = vec3<f32>(select(1.0f, 0.5f, _S84 == _S85)) * _S100.r_0;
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
                    total_0.sigma_0[axis_1] = total_0.sigma_0[axis_1] + vec4<f32>(vec3<f32>(_S103[axis_1]) * _S104, 0.0f);
                    axis_1 = axis_1 + u32(1);
                }
            }
            image_2 = image_2 + u32(64);
        }
        other_0 = other_0 + u32(1);
    }
    workspace_0[lane_1].grad_cn_1 = total_0.grad_cn_0;
    workspace_0[lane_1].sigma0_0 = total_0.sigma_0[i32(0)];
    workspace_0[lane_1].sigma1_0 = total_0.sigma_0[i32(1)];
    workspace_0[lane_1].sigma2_0 = total_0.sigma_0[i32(2)];
    workgroupBarrier();
    image_2 = u32(32);
    for(;;)
    {
        if(image_2 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_1 < image_2)
        {
            workspace_0[lane_1].grad_cn_1 = workspace_0[lane_1].grad_cn_1 + workspace_0[lane_1 + image_2].grad_cn_1;
            workspace_0[lane_1].sigma0_0 = workspace_0[lane_1].sigma0_0 + workspace_0[lane_1 + image_2].sigma0_0;
            workspace_0[lane_1].sigma1_0 = workspace_0[lane_1].sigma1_0 + workspace_0[lane_1 + image_2].sigma1_0;
            workspace_0[lane_1].sigma2_0 = workspace_0[lane_1].sigma2_0 + workspace_0[lane_1 + image_2].sigma2_0;
        }
        workgroupBarrier();
        image_2 = image_2 / u32(2);
    }
    if(lane_1 == u32(0))
    {
        var _S105 : WorkgroupResponse_0 = workspace_0[i32(0)];
        if(!valid_0(workspace_0[i32(0)].grad_cn_1))
        {
            _S76 = true;
        }
        else
        {
            _S76 = !valid_0(_S105.sigma0_0);
        }
        if(_S76)
        {
            _S76 = true;
        }
        else
        {
            _S76 = !valid_0(_S105.sigma1_0);
        }
        if(_S76)
        {
            _S76 = true;
        }
        else
        {
            _S76 = !valid_0(_S105.sigma2_0);
        }
        if(_S76)
        {
            var _S106 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var record_0 : Response_0;
        record_0.grad_cn_0 = _S105.grad_cn_1;
        record_0.sigma_0[i32(0)] = _S105.sigma0_0;
        record_0.sigma_0[i32(1)] = _S105.sigma1_0;
        record_0.sigma_0[i32(2)] = _S105.sigma2_0;
        records_0[_S77].grad_cn_0 = record_0.grad_cn_0;
        records_0[_S77].sigma_0 = record_0.sigma_0;
    }
    return;
}
