// Generated from Slang source `gxtb_resident_scf_control_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ControlParams_std140_0
{
    @align(16) limits_0 : vec4<u32>,
    @align(16) thresholds_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : ControlParams_std140_0;
struct ScfControl_std430_0
{
    @align(16) flags_0 : vec4<u32>,
    @align(16) latch_0 : vec4<u32>,
    @align(16) energy_0 : vec4<f32>,
    @align(16) diagnostics_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read_write> control_0 : array<ScfControl_std430_0>;

@binding(2) @group(0) var<storage, read> total_energy_0 : array<vec2<f32>>;

struct DiisState_std430_0
{
    @align(4) cycle_0 : u32,
    @align(4) history_len_0 : u32,
    @align(4) head_0 : u32,
    @align(4) flags_1 : u32,
    @align(4) error_rmsd_0 : f32,
    @align(4) reserved0_0 : f32,
    @align(4) reserved1_0 : f32,
    @align(4) reserved2_0 : f32,
};

@binding(3) @group(0) var<storage, read> diis_state_0 : array<DiisState_std430_0>;

@binding(4) @group(0) var<storage, read> external_status_0 : array<u32>;

@binding(6) @group(0) var<storage, read> eigensolve_alpha_0 : array<u32>;

@binding(7) @group(0) var<storage, read> eigensolve_beta_0 : array<u32>;

struct DispatchIndirectArgs_std430_0
{
    @align(4) x_0 : u32,
    @align(4) y_0 : u32,
    @align(4) z_0 : u32,
};

@binding(5) @group(0) var<storage, read_write> dispatch_args_0 : array<DispatchIndirectArgs_std430_0>;

var<workgroup> cycle_active_0 : u32;

var<workgroup> clear_from_0 : u32;

fn finite_value_0( value_0 : f32) -> bool
{
    var _S1 : bool;
    if(value_0 == value_0)
    {
        _S1 = (abs(value_0)) <= 3.4028234663852886e+38f;
    }
    else
    {
        _S1 = false;
    }
    return _S1;
}

struct CompensatedF32_0
{
     hi_0 : f32,
     lo_0 : f32,
};

fn make_ds_0( hi_1 : f32,  lo_1 : f32) -> CompensatedF32_0
{
    var result_0 : CompensatedF32_0;
    result_0.hi_0 = 0.0f;
    result_0.lo_0 = 0.0f;
    result_0.hi_0 = hi_1;
    result_0.lo_0 = lo_1;
    return result_0;
}

fn rounded_0( value_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_1))) ^ ((params_0.limits_0.w))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> CompensatedF32_0
{
    var _S2 : f32 = rounded_0(a_0 + b_0);
    var _S3 : f32 = rounded_0(_S2 - a_0);
    return make_ds_0(_S2, rounded_0(rounded_0(a_0 - rounded_0(_S2 - _S3)) + rounded_0(b_0 - _S3)));
}

fn add_ds_0( lhs_0 : CompensatedF32_0,  rhs_0 : CompensatedF32_0) -> CompensatedF32_0
{
    var _S4 : CompensatedF32_0 = two_sum_0(lhs_0.hi_0, rhs_0.hi_0);
    return two_sum_0(_S4.hi_0, rounded_0(rounded_0(_S4.lo_0 + lhs_0.lo_0) + rhs_0.lo_0));
}

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_scf_control_main(@builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var _S5 : u32 = local_0.x;
    var _S6 : u32 = params_0.limits_0.z;
    var _S7 : bool = _S5 == u32(0);
    if(_S7)
    {
        cycle_active_0 = control_0[i32(0)].flags_0.x;
        clear_from_0 = _S6;
    }
    workgroupBarrier();
    var _S8 : u32 = (workgroupUniformLoad(&(cycle_active_0)));
    if(_S8 == u32(0))
    {
        return;
    }
    var index_0 : u32;
    if(_S7)
    {
        var _S9 : vec2<f32> = total_energy_0[i32(0)];
        var _S10 : DiisState_std430_0 = diis_state_0[i32(0)];
        var error_code_0 : u32 = external_status_0[i32(0)];
        var _S11 : bool;
        if(error_code_0 == u32(0))
        {
            _S11 = external_status_0[i32(1)] != u32(0);
        }
        else
        {
            _S11 = false;
        }
        if(_S11)
        {
            index_0 = u32(6);
        }
        else
        {
            index_0 = error_code_0;
        }
        if(index_0 == u32(0))
        {
            if(external_status_0[i32(2)] != u32(0))
            {
                _S11 = true;
            }
            else
            {
                _S11 = external_status_0[i32(3)] != u32(0);
            }
        }
        else
        {
            _S11 = false;
        }
        if(_S11)
        {
            index_0 = u32(4);
        }
        else
        {
        }
        if(index_0 == u32(0))
        {
            if(!finite_value_0(_S9.x))
            {
                _S11 = true;
            }
            else
            {
                _S11 = !finite_value_0(_S9.y);
            }
        }
        else
        {
            _S11 = false;
        }
        if(_S11)
        {
            index_0 = u32(1);
        }
        else
        {
        }
        if(index_0 == u32(0))
        {
            _S11 = !finite_value_0(_S10.error_rmsd_0);
        }
        else
        {
            _S11 = false;
        }
        if(_S11)
        {
            index_0 = u32(2);
        }
        else
        {
        }
        if(index_0 == u32(0))
        {
            _S11 = (diis_state_0[i32(0)].flags_1) != u32(0);
        }
        else
        {
            _S11 = false;
        }
        if(_S11)
        {
            index_0 = u32(3);
        }
        else
        {
        }
        var _S12 : u32 = control_0[i32(0)].flags_0.y + u32(1);
        var _S13 : f32 = _S9.x;
        var _S14 : f32 = _S9.y;
        var _S15 : CompensatedF32_0 = add_ds_0(make_ds_0(_S13, _S14), make_ds_0(- control_0[i32(0)].energy_0.x, - control_0[i32(0)].energy_0.y));
        var _S16 : f32 = abs(_S15.hi_0 + _S15.lo_0);
        var _S17 : u32 = control_0[i32(0)].latch_0.x;
        var _S18 : u32 = control_0[i32(0)].latch_0.y;
        var energy_passed_0 : u32;
        var density_passed_0 : u32;
        if((params_0.thresholds_0.z) > 0.0f)
        {
            energy_passed_0 = u32(0);
            density_passed_0 = u32(0);
        }
        else
        {
            energy_passed_0 = _S17;
            density_passed_0 = _S18;
        }
        if(_S16 < (params_0.thresholds_0.x))
        {
            energy_passed_0 = u32(1);
        }
        else
        {
        }
        if((params_0.thresholds_0.z) == 0.0f)
        {
            _S11 = true;
        }
        else
        {
            if(finite_value_0(diis_state_0[i32(0)].reserved0_0))
            {
                _S11 = (diis_state_0[i32(0)].reserved0_0) <= (params_0.thresholds_0.z);
            }
            else
            {
                _S11 = false;
            }
        }
        var _S19 : bool;
        if(_S12 > u32(1))
        {
            _S19 = (_S10.error_rmsd_0) < (params_0.thresholds_0.y);
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
        }
        else
        {
            _S11 = false;
        }
        if(_S11)
        {
            density_passed_0 = u32(1);
        }
        else
        {
        }
        if(eigensolve_alpha_0[i32(3)] != u32(0))
        {
            _S11 = eigensolve_beta_0[i32(3)] != u32(0);
        }
        else
        {
            _S11 = false;
        }
        if(index_0 == u32(0))
        {
            _S19 = energy_passed_0 != u32(0);
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            _S19 = density_passed_0 != u32(0);
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
        }
        else
        {
            _S11 = false;
        }
        var _S20 : bool = _S12 >= (params_0.limits_0.x);
        control_0[i32(0)].flags_0[i32(1)] = _S12;
        control_0[i32(0)].flags_0[i32(2)] = select(u32(0), u32(1), _S11);
        control_0[i32(0)].flags_0[i32(3)] = index_0;
        if(_S11)
        {
            _S19 = true;
        }
        else
        {
            _S19 = _S20;
        }
        if(_S19)
        {
            _S19 = true;
        }
        else
        {
            _S19 = index_0 != u32(0);
        }
        control_0[i32(0)].flags_0[i32(0)] = select(u32(1), u32(0), _S19);
        control_0[i32(0)].latch_0[i32(0)] = energy_passed_0;
        control_0[i32(0)].latch_0[i32(1)] = density_passed_0;
        if(_S11)
        {
            control_0[i32(0)].latch_0[i32(2)] = _S12;
        }
        control_0[i32(0)].latch_0[i32(3)] = u32(0);
        control_0[i32(0)].energy_0 = vec4<f32>(_S9, control_0[i32(0)].energy_0.xy);
        control_0[i32(0)].diagnostics_0 = vec4<f32>(_S16, _S10.error_rmsd_0, _S13, _S14);
        if((control_0[i32(0)].flags_0.x) == u32(0))
        {
            clear_from_0 = u32(0);
        }
    }
    workgroupBarrier();
    index_0 = clear_from_0 + _S5;
    for(;;)
    {
        if(index_0 < _S6)
        {
        }
        else
        {
            break;
        }
        dispatch_args_0[index_0].x_0 = u32(0);
        dispatch_args_0[index_0].y_0 = u32(0);
        dispatch_args_0[index_0].z_0 = u32(0);
        index_0 = index_0 + u32(256);
    }
    return;
}
