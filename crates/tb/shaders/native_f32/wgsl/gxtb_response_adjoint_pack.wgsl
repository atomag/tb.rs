// Generated from Slang source `gxtb_response_adjoint_pack.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) bases_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read_write> atoms_0 : array<Atom_std430_0>;

@binding(4) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(2) @group(0) var<storage, read> positions_0 : array<Atom_std430_0>;

@binding(5) @group(0) var<storage, read> basis_response_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> rows_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read> mulliken_0 : array<f32>;

@binding(9) @group(0) var<storage, read_write> derivatives_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read> pair_records_0 : array<f32>;

@binding(8) @group(0) var<storage, read> atm_records_0 : array<f32>;

fn atoms_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S1.x;
}

fn positions_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 64);
    return _S2.x;
}

fn basis_response_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&basis_response_0), 16);
    return _S3.x;
}

fn finite4_0( v_0 : vec4<f32>) -> bool
{
    var _S4 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((v_0))) & (_S4))) != _S4)));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

struct Atom_0
{
     position_0 : vec4<f32>,
     descriptor_0 : vec4<f32>,
     coefficients_0 : vec4<f32>,
     adjoint_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_basis_cn_pack_main( _S5 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S6 : u32 = gid_0.x + gid_0.y * _S5.grid_0.x * u32(64);
    var _S7 : u32 = params_0.counts_0.x;
    if(_S6 >= _S7)
    {
        return;
    }
    var _S8 : u32 = atoms_length_0();
    if(_S6 >= _S8)
    {
        var _S9 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S10 : vec4<f32> = vec4<f32>(0.0f);
    var a_0 : Atom_0;
    a_0.position_0 = _S10;
    a_0.descriptor_0 = _S10;
    a_0.coefficients_0 = _S10;
    a_0.adjoint_0 = _S10;
    atoms_0[_S6].position_0 = _S10;
    atoms_0[_S6].descriptor_0 = _S10;
    atoms_0[_S6].coefficients_0 = _S10;
    atoms_0[_S6].adjoint_0 = _S10;
    var _S11 : bool;
    if(_S7 > (positions_length_0()))
    {
        _S11 = true;
    }
    else
    {
        _S11 = _S7 > (basis_response_length_0());
    }
    if(_S11)
    {
        var _S12 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S13 : Atom_std430_0 = positions_0[_S6];
    a_0.position_0 = _S13.position_0;
    a_0.adjoint_0[i32(0)] = basis_response_0[_S6].y;
    if(!finite4_0(_S13.position_0))
    {
        _S11 = true;
    }
    else
    {
        _S11 = !finite4_0(basis_response_0[_S6]);
    }
    if(_S11)
    {
        var _S14 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    atoms_0[_S6].position_0 = a_0.position_0;
    atoms_0[_S6].descriptor_0 = a_0.descriptor_0;
    atoms_0[_S6].coefficients_0 = a_0.coefficients_0;
    atoms_0[_S6].adjoint_0 = a_0.adjoint_0;
    return;
}

fn rows_length_0() -> u32
{
    var _S15 : vec2<u32> = vec2<u32>(arrayLength(&rows_0), 8);
    return _S15.x;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_adjoint_pack_main( _S16 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S17 : u32 = gid_1.x + gid_1.y * _S16.grid_1.x * u32(64);
    var _S18 : u32 = params_0.counts_0.x;
    if(_S17 >= _S18)
    {
        return;
    }
    var _S19 : u32 = atoms_length_0();
    if(_S17 >= _S19)
    {
        var _S20 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S21 : vec4<f32> = vec4<f32>(0.0f);
    var a_1 : Atom_0;
    a_1.position_0 = _S21;
    a_1.descriptor_0 = _S21;
    a_1.coefficients_0 = _S21;
    a_1.adjoint_0 = _S21;
    atoms_0[_S17].position_0 = _S21;
    atoms_0[_S17].descriptor_0 = _S21;
    atoms_0[_S17].coefficients_0 = _S21;
    atoms_0[_S17].adjoint_0 = _S21;
    var _S22 : u32 = rows_length_0();
    var _S23 : bool;
    if(_S18 > (positions_length_0()))
    {
        _S23 = true;
    }
    else
    {
        _S23 = (any(((params_0.bases_0.xyz) > vec3<u32>(_S22))));
    }
    if(_S23)
    {
        var _S24 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    if((any((vec3<u32>(_S18) > (vec3<u32>(_S22) - params_0.bases_0.xyz)))))
    {
        var _S25 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    a_1.position_0 = positions_0[_S17].position_0;
    var c_0 : u32 = u32(0);
    for(;;)
    {
        if(c_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S26 : vec2<f32> = rows_0[params_0.bases_0[c_0] + _S17];
        a_1.adjoint_0[c_0] = _S26.x + _S26.y;
        c_0 = c_0 + u32(1);
    }
    if(!finite4_0(a_1.position_0))
    {
        _S23 = true;
    }
    else
    {
        _S23 = !finite4_0(a_1.adjoint_0);
    }
    if(_S23)
    {
        var _S27 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    atoms_0[_S17].position_0 = a_1.position_0;
    atoms_0[_S17].descriptor_0 = a_1.descriptor_0;
    atoms_0[_S17].coefficients_0 = a_1.coefficients_0;
    atoms_0[_S17].adjoint_0 = a_1.adjoint_0;
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_d4_charges_main( _S28 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    var _S29 : u32 = gid_2.x + gid_2.y * _S28.grid_2.x * u32(64);
    if(_S29 < (params_0.counts_0.x))
    {
        atoms_0[_S29].descriptor_0[i32(1)] = mulliken_0[_S29 * params_0.counts_0.y];
    }
    return;
}

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.counts_0.w))))));
}

fn psum_0( a_2 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S30 : f32 = pround_0(a_2 + b_0);
    var _S31 : f32 = pround_0(_S30 - a_2);
    return vec2<f32>(_S30, pround_0(pround_0(a_2 - pround_0(_S30 - _S31)) + pround_0(b_0 - _S31)));
}

fn padd_0( a_3 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S32 : vec2<f32> = psum_0(a_3.x, b_1.x);
    return psum_0(_S32.x, pround_0(pround_0(_S32.y + a_3.y) + b_1.y));
}

fn finite_component_0( index_0 : u32,  plane_0 : u32) -> vec2<f32>
{
    var _S33 : u32 = index_0 + plane_0;
    var _S34 : vec2<f32> = psum_0(pair_records_0[index_0], pair_records_0[_S33]);
    var _S35 : vec2<f32> = psum_0(atm_records_0[index_0], atm_records_0[_S33]);
    var _S36 : vec2<f32> = padd_0(_S34, _S35);
    if(!finite4_0(vec4<f32>(_S36, _S34.x, _S35.x)))
    {
        var _S37 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return vec2<f32>(0.0f);
    }
    return _S36;
}

var<workgroup> strain_0 : array<vec4<f32>, i32(64)>;

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_d4_gather_main( _S38 : computeInput_3, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S39 : u32 = group_0.x + group_0.y * _S38.grid_3.x;
    var _S40 : u32 = params_0.counts_0.x;
    var _S41 : u32 = (_S40 + u32(63)) / u32(64);
    var axis_0 : u32;
    if(_S39 < _S41)
    {
        var _S42 : u32 = u32(64) * _S39 + lane_0;
        if(_S42 < _S40)
        {
            axis_0 = u32(0);
            for(;;)
            {
                if(axis_0 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var _S43 : vec2<f32> = finite_component_0(u32(32) * _S42 + axis_0, u32(32) * _S40);
                derivatives_0[u32(3) * _S42 + axis_0] = _S43;
                axis_0 = axis_0 + u32(1);
            }
            var _S44 : vec2<f32> = finite_component_0(u32(32) * _S42 + u32(24), u32(32) * _S40);
            atoms_0[_S42].descriptor_0[i32(1)] = pround_0(_S44.x + _S44.y);
        }
        return;
    }
    var _S45 : u32 = _S39 - _S41;
    if(_S45 >= u32(9))
    {
        return;
    }
    var _S46 : u32 = u32(12) + u32(4) * (_S45 / u32(3)) + _S45 % u32(3);
    var _S47 : vec2<f32> = vec2<f32>(0.0f);
    var pair_0 : vec2<f32> = _S47;
    var atm_0 : vec2<f32> = _S47;
    axis_0 = lane_0;
    for(;;)
    {
        if(axis_0 < (u32(2) * _S40))
        {
        }
        else
        {
            break;
        }
        var _S48 : u32 = u32(32) * (axis_0 / u32(2) + axis_0 % u32(2) * _S40) + _S46;
        var _S49 : vec2<f32> = padd_0(pair_0, vec2<f32>(pair_records_0[_S48], 0.0f));
        var _S50 : vec2<f32> = padd_0(atm_0, vec2<f32>(atm_records_0[_S48], 0.0f));
        var item_0 : u32 = axis_0 + u32(64);
        pair_0 = _S49;
        atm_0 = _S50;
        axis_0 = item_0;
    }
    strain_0[lane_0] = vec4<f32>(pair_0, atm_0);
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
        workgroupBarrier();
        if(lane_0 < stride_0)
        {
            var pair_1 : vec2<f32> = padd_0(pair_0, strain_0[lane_0 + stride_0].xy);
            var atm_1 : vec2<f32> = padd_0(atm_0, strain_0[lane_0 + stride_0].zw);
            strain_0[lane_0] = vec4<f32>(pair_1, atm_1);
            pair_0 = pair_1;
            atm_0 = atm_1;
        }
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var sum_0 : vec2<f32> = padd_0(pair_0, atm_0);
        var sum_1 : vec2<f32>;
        if(!finite4_0(vec4<f32>(sum_0, pair_0.x, atm_0.x)))
        {
            var _S51 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            sum_1 = _S47;
        }
        else
        {
            sum_1 = sum_0;
        }
        derivatives_0[u32(3) * _S40 + _S45] = sum_1;
    }
    return;
}
