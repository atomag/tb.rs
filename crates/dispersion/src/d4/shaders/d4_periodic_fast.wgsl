// Generated from Slang source `d4/shaders/d4_periodic_fast.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct PeriodicParams_std140_0
{
    @align(16) counts0_0 : vec4<u32>,
    @align(16) images_0 : vec4<u32>,
    @align(16) flags_0 : vec4<u32>,
    @align(16) cutoffs_0 : vec4<f32>,
    @align(16) pair_0 : vec4<f32>,
    @align(16) atm_0 : vec4<f32>,
    @align(16) widths_0 : vec2<f32>,
    @align(8) batch_0 : vec2<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : PeriodicParams_std140_0;
struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read_write> atoms_0 : array<Atom_std430_0>;

@binding(6) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> metadata_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read> charges_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(8) @group(0) var<storage, read> factors_0 : array<vec4<f32>>;

@binding(9) @group(0) var<storage, read_write> atm_nbr_vecs_0 : array<vec4<f32>>;

@binding(10) @group(0) var<storage, read_write> atm_nbr_meta_0 : array<u32>;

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

@binding(3) @group(0) var<storage, read_write> direct_0 : array<Response_std430_0>;

@binding(4) @group(0) var<storage, read_write> result_0 : array<Response_std430_0>;

fn rsqrt_0( x_0 : f32) -> f32
{
    return 1.0f / sqrt(x_0);
}

fn invalidCnDims_0() -> bool
{
    var n_0 : u32 = params_0.counts0_0.x;
    var cn_images_0 : u32 = params_0.images_0.x;
    var all_images_0 : u32 = params_0.images_0.w;
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_0 : u32 = _S1.x;
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    var pos_len_0 : u32 = _S2.x;
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_0 : u32 = _S3.x;
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&charges_0), 4);
    return ((((((((((((((u32(n_0 == u32(0)) | (u32(cn_images_0 == u32(0))))) | (u32(cn_images_0 > all_images_0)))) | (u32(n_0 > atoms_len_0)))) | (u32(n_0 > pos_len_0)))) | (u32(n_0 > meta_len_0)))) | (u32(n_0 > (_S4.x))))) | (u32(all_images_0 > (meta_len_0 - min(n_0, meta_len_0)))))) != u32(0);
}

fn isFinite4_0( x_1 : vec4<f32>) -> bool
{
    const mask_0 : vec4<u32> = vec4<u32>(u32(2139095040), u32(2139095040), u32(2139095040), u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_1))) & (mask_0))) != mask_0)));
}

fn isFinite1_0( x_2 : f32) -> bool
{
    return (((bitcast<u32>((x_2))) & (u32(2139095040)))) != u32(2139095040);
}

fn cnEnFactor_0( en_i_0 : f32,  en_j_0 : f32,  chargeLaw_0 : u32) -> f32
{
    if(chargeLaw_0 == u32(3))
    {
        return 1.0f;
    }
    var d_0 : f32 = abs(en_i_0 - en_j_0) + 19.08856964111328125f;
    return 4.10450983047485352f * exp(d_0 * d_0 * -0.00392841920256615f);
}

fn portableErf_0( x_3 : f32) -> f32
{
    var a_0 : f32 = abs(x_3);
    if(a_0 == 0.0f)
    {
        return 0.0f;
    }
    var t_0 : f32 = 1.0f / (1.0f + 0.32759109139442444f * a_0);
    var res_0 : f32 = 1.0f - t_0 * (0.25482958555221558f + t_0 * (-0.2844967246055603f + t_0 * (1.42141377925872803f + t_0 * (-1.45315206050872803f + t_0 * 1.06140542030334473f)))) * exp(- a_0 * a_0);
    var _S5 : f32;
    if(x_3 < 0.0f)
    {
        _S5 = - res_0;
    }
    else
    {
        _S5 = res_0;
    }
    return _S5;
}

fn d4_round1_0( value_0 : f32,  zero_0 : u32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ (zero_0)))));
}

struct D4Sum1_0
{
     hi_0 : f32,
     lo_0 : f32,
};

fn d4_add1_0( a_1 : D4Sum1_0,  value_1 : f32,  compensated_0 : bool,  zero_1 : u32) -> D4Sum1_0
{
    var out_0 : D4Sum1_0;
    if(!compensated_0)
    {
        out_0.hi_0 = a_1.hi_0 + value_1;
        out_0.lo_0 = 0.0f;
        return out_0;
    }
    var b_0 : f32 = d4_round1_0(value_1, zero_1);
    var s_0 : f32 = d4_round1_0(a_1.hi_0 + b_0, zero_1);
    var order_0 : bool = (abs(a_1.hi_0)) >= (abs(b_0));
    var large_0 : f32;
    if(order_0)
    {
        large_0 = a_1.hi_0;
    }
    else
    {
        large_0 = b_0;
    }
    var small_0 : f32;
    if(order_0)
    {
        small_0 = b_0;
    }
    else
    {
        small_0 = a_1.hi_0;
    }
    var residual_0 : f32 = d4_round1_0(d4_round1_0(large_0 - s_0, zero_1) + small_0, zero_1);
    out_0.hi_0 = s_0;
    out_0.lo_0 = d4_round1_0(a_1.lo_0 + residual_0, zero_1);
    return out_0;
}

struct Owned_0
{
     gi_1 : vec4<f32>,
     extra_0 : vec4<f32>,
     sigma0_1 : vec4<f32>,
     sigma1_1 : vec4<f32>,
     sigma2_1 : vec4<f32>,
};

var<workgroup> partial_hi_0 : array<Owned_0, i32(64)>;

fn reduceCnStep_0( lane_0 : u32,  stride_0 : u32,  compensated_1 : bool,  zero_2 : u32)
{
    if(lane_0 < stride_0)
    {
        if(compensated_1)
        {
            var a_2 : vec2<f32> = partial_hi_0[lane_0].gi_1.xy;
            var b_1 : vec2<f32> = partial_hi_0[lane_0 + stride_0].gi_1.xy;
            var acc_0 : D4Sum1_0;
            acc_0.hi_0 = a_2.x;
            acc_0.lo_0 = a_2.y;
            acc_0 = d4_add1_0(d4_add1_0(acc_0, b_1.x, true, zero_2), b_1.y, true, zero_2);
            partial_hi_0[lane_0].gi_1 = vec4<f32>(acc_0.hi_0, acc_0.lo_0, 0.0f, 0.0f);
        }
        else
        {
            partial_hi_0[lane_0].gi_1[i32(0)] = partial_hi_0[lane_0].gi_1.x + partial_hi_0[lane_0 + stride_0].gi_1.x;
        }
    }
    workgroupBarrier();
    return;
}

struct Atom_0
{
     position_0 : vec4<f32>,
     descriptor_0 : vec4<f32>,
     coefficients_0 : vec4<f32>,
     adjoint_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_periodic_cn_main(@builtin(workgroup_id) gid_0 : vec3<u32>, @builtin(local_invocation_id) tid_0 : vec3<u32>)
{
    var _S6 : bool = invalidCnDims_0();
    if(_S6)
    {
        if((tid_0.x) == u32(0))
        {
            var _S7 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var n_1 : u32 = params_0.counts0_0.x;
    var cn_images_1 : u32 = params_0.images_0.x;
    var i_0 : u32 = gid_0.x + gid_0.y * params_0.flags_0.w;
    if(i_0 >= n_1)
    {
        return;
    }
    var lane_1 : u32 = tid_0.x;
    var _S8 : u32 = params_0.counts0_0.y;
    var compensated_2 : bool = (params_0.counts0_0.z) != u32(0);
    var zero_3 : u32 = params_0.counts0_0.w;
    var _S9 : f32 = params_0.cutoffs_0.x * params_0.cutoffs_0.x;
    var pos_i_0 : vec4<f32> = positions_0[i_0];
    var chg_i_0 : f32 = charges_0[i_0];
    var meta_i_0 : vec4<f32> = metadata_0[i_0];
    var valid_i_0 : bool;
    if(isFinite4_0(pos_i_0))
    {
        valid_i_0 = (all(((abs(pos_i_0.xyz)) <= vec3<f32>(4096.0f))));
    }
    else
    {
        valid_i_0 = false;
    }
    if(valid_i_0)
    {
        valid_i_0 = isFinite1_0(chg_i_0);
    }
    else
    {
        valid_i_0 = false;
    }
    if(valid_i_0)
    {
        valid_i_0 = (abs(chg_i_0)) <= 128.0f;
    }
    else
    {
        valid_i_0 = false;
    }
    if(valid_i_0)
    {
        valid_i_0 = isFinite4_0(meta_i_0);
    }
    else
    {
        valid_i_0 = false;
    }
    if(valid_i_0)
    {
        valid_i_0 = (meta_i_0.x) > 0.0f;
    }
    else
    {
        valid_i_0 = false;
    }
    if(valid_i_0)
    {
        valid_i_0 = (meta_i_0.z) > 0.0f;
    }
    else
    {
        valid_i_0 = false;
    }
    var _S10 : bool;
    if(!valid_i_0)
    {
        _S10 = lane_1 == u32(0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        var _S11 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    var cn_sum_0 : D4Sum1_0;
    cn_sum_0.hi_0 = 0.0f;
    cn_sum_0.lo_0 = 0.0f;
    if(valid_i_0)
    {
        var _S12 : u32 = n_1 * cn_images_1;
        var site_0 : u32 = lane_1;
        for(;;)
        {
            if(site_0 < _S12)
            {
            }
            else
            {
                break;
            }
            var t_1 : u32 = site_0 / n_1;
            var j_0 : u32 = site_0 - t_1 * n_1;
            if(j_0 == i_0)
            {
                _S10 = t_1 == u32(0);
            }
            else
            {
                _S10 = false;
            }
            if(_S10)
            {
                site_0 = site_0 + u32(64);
                continue;
            }
            var v_0 : vec3<f32> = pos_i_0.xyz - positions_0[j_0].xyz - metadata_0[n_1 + t_1].xyz;
            var r2_0 : f32 = dot(v_0, v_0);
            var _S13 : bool;
            if(!isFinite1_0(r2_0))
            {
                _S13 = true;
            }
            else
            {
                _S13 = r2_0 < 0.00009999999747379f;
            }
            if(_S13)
            {
                var _S14 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                site_0 = site_0 + u32(64);
                continue;
            }
            if(r2_0 > _S9)
            {
                site_0 = site_0 + u32(64);
                continue;
            }
            var meta_j_0 : vec4<f32> = metadata_0[j_0];
            cn_sum_0 = d4_add1_0(cn_sum_0, 0.5f * cnEnFactor_0(meta_i_0.y, meta_j_0.y, _S8) * (1.0f + portableErf_0(7.5f - sqrt(r2_0) * (7.5f * (1.0f / (meta_i_0.x + meta_j_0.x))))), compensated_2, zero_3);
            site_0 = site_0 + u32(64);
        }
    }
    partial_hi_0[lane_1].gi_1 = vec4<f32>(cn_sum_0.hi_0, cn_sum_0.lo_0, 0.0f, 0.0f);
    workgroupBarrier();
    reduceCnStep_0(lane_1, u32(32), compensated_2, zero_3);
    reduceCnStep_0(lane_1, u32(16), compensated_2, zero_3);
    reduceCnStep_0(lane_1, u32(8), compensated_2, zero_3);
    reduceCnStep_0(lane_1, u32(4), compensated_2, zero_3);
    reduceCnStep_0(lane_1, u32(2), compensated_2, zero_3);
    reduceCnStep_0(lane_1, u32(1), compensated_2, zero_3);
    if(lane_1 == u32(0))
    {
    }
    else
    {
        valid_i_0 = false;
    }
    if(valid_i_0)
    {
        var total_0 : vec2<f32> = partial_hi_0[i32(0)].gi_1.xy;
        var a_3 : Atom_0;
        a_3.position_0 = pos_i_0;
        var _S15 : f32;
        if(compensated_2)
        {
            _S15 = total_0.x + total_0.y;
        }
        else
        {
            _S15 = total_0.x;
        }
        a_3.descriptor_0 = vec4<f32>(_S15, chg_i_0, meta_i_0.z, 0.0f);
        a_3.coefficients_0 = vec4<f32>(1.0f, 0.0f, 0.0f, 0.0f);
        a_3.adjoint_0 = vec4<f32>(0.0f, 0.0f, 0.0f, 0.0f);
        atoms_0[i_0].position_0 = a_3.position_0;
        atoms_0[i_0].descriptor_0 = a_3.descriptor_0;
        atoms_0[i_0].coefficients_0 = a_3.coefficients_0;
        atoms_0[i_0].adjoint_0 = a_3.adjoint_0;
    }
    return;
}

fn invalidAtmNbrDims_0() -> bool
{
    var n_2 : u32 = params_0.counts0_0.x;
    var atm_images_0 : u32 = params_0.images_0.z;
    var all_images_1 : u32 = params_0.images_0.w;
    var c6_mode_0 : u32 = params_0.flags_0.x;
    var atm_cap_0 : u32 = params_0.flags_0.y;
    var _S16 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_1 : u32 = _S16.x;
    var _S17 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_1 : u32 = _S17.x;
    var _S18 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 16);
    var factors_len_0 : u32 = _S18.x;
    var _S19 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_vecs_0), 16);
    var vecs_len_0 : u32 = _S19.x;
    var _S20 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_meta_0), 4);
    var nbr_meta_len_0 : u32 = _S20.x;
    var planes_0 : u32;
    if(c6_mode_0 == u32(1))
    {
        planes_0 = u32(2);
    }
    else
    {
        planes_0 = u32(1);
    }
    var _S21 : u32 = max(n_2, u32(1));
    var rows_0 : u32 = params_0.batch_0.y;
    var _S22 : u32 = max(atm_cap_0, u32(1));
    var _S23 : u32 = (((((((((u32(n_2 == u32(0)) | (((u32(c6_mode_0 != u32(1)) & (u32(c6_mode_0 != u32(2)))))))) | (u32(atm_images_0 == u32(0))))) | (u32(atm_cap_0 == u32(0))))) | (u32(atm_images_0 > all_images_1)))) | (u32(n_2 > atoms_len_1)));
    var _S24 : u32 = factors_len_0 / planes_0;
    var _S25 : u32 = _S24 / _S21;
    var _S26 : u32 = (((((_S23 | (u32(n_2 > _S25)))) | (u32((params_0.batch_0.x) >= n_2)))) | (u32(all_images_1 > (meta_len_1 - min(n_2, meta_len_1)))));
    var _S27 : u32 = vecs_len_0 / u32(3) / _S22;
    var _S28 : u32 = (((((_S26 | (u32(rows_0 > _S27)))) | (u32(rows_0 == u32(0))))) | (u32(rows_0 > nbr_meta_len_0)));
    var _S29 : u32 = (nbr_meta_len_0 - min(rows_0, nbr_meta_len_0)) / _S22;
    return ((_S28 | (u32(rows_0 > _S29)))) != u32(0);
}

var<workgroup> wg_count_0 : atomic<u32>;

fn switchValue_0( r_0 : f32,  cutoff_0 : f32,  width_0 : f32) -> vec2<f32>
{
    if(r_0 > cutoff_0)
    {
        return vec2<f32>(0.0f, 0.0f);
    }
    var _S30 : bool;
    if(width_0 == 0.0f)
    {
        _S30 = true;
    }
    else
    {
        _S30 = r_0 <= (cutoff_0 - width_0);
    }
    if(_S30)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var x_4 : f32 = (cutoff_0 - r_0) / width_0;
    var x2_0 : f32 = x_4 * x_4;
    var _S31 : f32 = 1.0f - x_4;
    return vec2<f32>(x2_0 * x_4 * (10.0f + x_4 * (-15.0f + 6.0f * x_4)), -30.0f * x2_0 * _S31 * _S31 / width_0);
}

fn screenedDistance_0( r_1 : f32,  rdamp_0 : f32) -> vec2<f32>
{
    var arg_0 : f32 = - params_0.atm_0.x * (r_1 - params_0.atm_0.y * rdamp_0);
    var offset_0 : f32 = params_0.pair_0.z * rdamp_0 + params_0.pair_0.w;
    return vec2<f32>(r_1 + offset_0 * (0.5f * (1.0f + portableErf_0(arg_0))), 1.0f + offset_0 * (- params_0.atm_0.x * 0.564189612865448f * exp(- arg_0 * arg_0)));
}

@compute
@workgroup_size(64, 1, 1)
fn d4_periodic_atm_neighbors_main(@builtin(workgroup_id) gid_1 : vec3<u32>, @builtin(local_invocation_id) tid_1 : vec3<u32>)
{
    var _S32 : bool = invalidAtmNbrDims_0();
    if(_S32)
    {
        if((tid_1.x) == u32(0))
        {
            var _S33 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var n_3 : u32 = params_0.counts0_0.x;
    var atm_images_1 : u32 = params_0.images_0.z;
    var c6_mode_1 : u32 = params_0.flags_0.x;
    var atm_cap_1 : u32 = params_0.flags_0.y;
    var row_0 : u32 = gid_1.x + gid_1.y * params_0.flags_0.w;
    var i_1 : u32 = params_0.batch_0.x + row_0;
    var valid_i_1 : bool;
    if(row_0 >= (params_0.batch_0.y))
    {
        valid_i_1 = true;
    }
    else
    {
        valid_i_1 = i_1 >= n_3;
    }
    if(valid_i_1)
    {
        return;
    }
    var lane_2 : u32 = tid_1.x;
    var _S34 : bool = lane_2 == u32(0);
    if(_S34)
    {
        atomicStore(&(wg_count_0), u32(0));
    }
    workgroupBarrier();
    var ai_0 : Atom_std430_0 = atoms_0[i_1];
    if(isFinite4_0(atoms_0[i_1].position_0))
    {
        valid_i_1 = isFinite4_0(ai_0.descriptor_0);
    }
    else
    {
        valid_i_1 = false;
    }
    if(valid_i_1)
    {
        valid_i_1 = (ai_0.descriptor_0.z) > 0.0f;
    }
    else
    {
        valid_i_1 = false;
    }
    var _S35 : bool;
    if(!valid_i_1)
    {
        _S35 = _S34;
    }
    else
    {
        _S35 = false;
    }
    if(_S35)
    {
        var _S36 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    if(valid_i_1)
    {
        var _S37 : vec3<f32> = ai_0.position_0.xyz;
        var _S38 : f32 = sqrt(3.0f * ai_0.descriptor_0.z);
        var atm_cutoff_0 : f32 = params_0.cutoffs_0.z;
        var _S39 : f32 = atm_cutoff_0 * atm_cutoff_0;
        var _S40 : f32 = params_0.widths_0.y;
        var _S41 : bool = (params_0.cutoffs_0.w) == 1.0f;
        var _S42 : f32 = params_0.atm_0.w * 0.3333333432674408f;
        var _S43 : f32 = params_0.pair_0.z;
        var _S44 : f32 = params_0.pair_0.w;
        var _S45 : u32;
        if(c6_mode_1 == u32(1))
        {
            _S45 = n_3 * n_3;
        }
        else
        {
            _S45 = u32(0);
        }
        var _S46 : bool = c6_mode_1 == u32(2);
        var _S47 : u32 = n_3 * atm_images_1;
        var _S48 : u32 = row_0 * atm_cap_1;
        var site_1 : u32 = lane_2;
        for(;;)
        {
            if(site_1 < _S47)
            {
            }
            else
            {
                break;
            }
            var t_2 : u32 = site_1 / n_3;
            var j_1 : u32 = site_1 - t_2 * n_3;
            if(j_1 == i_1)
            {
                valid_i_1 = t_2 == u32(0);
            }
            else
            {
                valid_i_1 = false;
            }
            if(valid_i_1)
            {
                site_1 = site_1 + u32(64);
                continue;
            }
            var rij_0 : vec3<f32> = _S37 - atoms_0[j_1].position_0.xyz - metadata_0[n_3 + t_2].xyz;
            var r2_1 : f32 = dot(rij_0, rij_0);
            if(!isFinite1_0(r2_1))
            {
                var _S49 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                site_1 = site_1 + u32(64);
                continue;
            }
            if(r2_1 > _S39)
            {
                _S35 = true;
            }
            else
            {
                _S35 = r2_1 < 0.00009999999747379f;
            }
            if(_S35)
            {
                site_1 = site_1 + u32(64);
                continue;
            }
            var r4r2_j_0 : f32 = atoms_0[j_1].descriptor_0.z;
            var _S50 : bool;
            if(!isFinite1_0(r4r2_j_0))
            {
                _S50 = true;
            }
            else
            {
                _S50 = r4r2_j_0 <= 0.0f;
            }
            if(_S50)
            {
                var _S51 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                site_1 = site_1 + u32(64);
                continue;
            }
            var cij_0 : vec4<f32> = factors_0[_S45 + i_1 * n_3 + j_1];
            var _S52 : bool;
            if(!isFinite4_0(cij_0))
            {
                _S52 = true;
            }
            else
            {
                _S52 = (cij_0.x) < 0.0f;
            }
            if(_S52)
            {
                var _S53 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                site_1 = site_1 + u32(64);
                continue;
            }
            var _S54 : f32 = cij_0.x;
            if(_S54 == 0.0f)
            {
                site_1 = site_1 + u32(64);
                continue;
            }
            var ir_0 : f32 = rsqrt_0(r2_1);
            var r_2 : f32 = r2_1 * ir_0;
            var sw_0 : vec2<f32>;
            if(_S40 > 0.0f)
            {
                sw_0 = switchValue_0(r_2, atm_cutoff_0, _S40);
            }
            else
            {
                sw_0 = vec2<f32>(1.0f, 0.0f);
            }
            var _S55 : f32 = sw_0.x;
            if(_S55 == 0.0f)
            {
                site_1 = site_1 + u32(64);
                continue;
            }
            var s_r4r2_j_0 : f32 = sqrt(r4r2_j_0);
            var rdij_0 : f32 = _S38 * s_r4r2_j_0;
            var inv_cij_0 : f32 = 1.0f / _S54;
            var t_or_edge_0 : f32;
            var dq_or_deriv_0 : f32;
            if(_S41)
            {
                var d_ij_0 : vec2<f32> = screenedDistance_0(r_2, rdij_0);
                var _S56 : f32 = d_ij_0.x;
                if(_S56 <= 0.0f)
                {
                    var _S57 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                    site_1 = site_1 + u32(64);
                    continue;
                }
                var ratio_0 : f32 = r_2 / _S56;
                var _S58 : f32 = 3.0f * (1.0f - ratio_0 * d_ij_0.y);
                t_or_edge_0 = ratio_0 * ratio_0 * ratio_0;
                dq_or_deriv_0 = _S58;
            }
            else
            {
                var _S59 : f32 = pow((_S43 * rdij_0 + _S44) * ir_0, _S42);
                if(_S46)
                {
                    t_or_edge_0 = cij_0.w * inv_cij_0;
                }
                else
                {
                    t_or_edge_0 = 0.0f;
                }
                var _S60 : f32 = t_or_edge_0;
                t_or_edge_0 = _S59;
                dq_or_deriv_0 = _S60;
            }
            var slot_0 : u32 = atomicAdd(&(wg_count_0), u32(1));
            if(slot_0 < atm_cap_1)
            {
                var out_idx_0 : u32 = _S48 + slot_0;
                var vbase_0 : u32 = u32(3) * out_idx_0;
                atm_nbr_vecs_0[vbase_0] = vec4<f32>(rij_0, r2_1);
                atm_nbr_vecs_0[vbase_0 + u32(1)] = vec4<f32>(ir_0, t_or_edge_0, sqrt(_S54), _S55);
                atm_nbr_vecs_0[vbase_0 + u32(2)] = vec4<f32>(r_2 * sw_0.y, cij_0.y * inv_cij_0, dq_or_deriv_0, s_r4r2_j_0);
                atm_nbr_meta_0[params_0.batch_0.y + out_idx_0] = j_1;
            }
            site_1 = site_1 + u32(64);
        }
    }
    workgroupBarrier();
    if(_S34)
    {
        var final_count_0 : u32 = atomicLoad(&(wg_count_0));
        atm_nbr_meta_0[row_0] = final_count_0;
        if(final_count_0 > atm_cap_1)
        {
            var _S61 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
        }
    }
    return;
}

fn invalidPairAtmDims_0() -> bool
{
    var n_4 : u32 = params_0.counts0_0.x;
    var pair_images_0 : u32 = params_0.images_0.y;
    var atm_images_2 : u32 = params_0.images_0.z;
    var all_images_2 : u32 = params_0.images_0.w;
    var c6_mode_2 : u32 = params_0.flags_0.x;
    var atm_cap_2 : u32 = params_0.flags_0.y;
    var atm_enabled_0 : u32 = (u32((params_0.atm_0.z) != 0.0f) & (u32(atm_images_2 > u32(0))));
    var _S62 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_2 : u32 = _S62.x;
    var _S63 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_2 : u32 = _S63.x;
    var _S64 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 16);
    var factors_len_1 : u32 = _S64.x;
    var _S65 : vec2<u32> = vec2<u32>(arrayLength(&direct_0), 128);
    var direct_len_0 : u32 = _S65.x;
    var _S66 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_vecs_0), 16);
    var vecs_len_1 : u32 = _S66.x;
    var _S67 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_meta_0), 4);
    var nbr_meta_len_1 : u32 = _S67.x;
    var planes_1 : u32;
    if(c6_mode_2 == u32(1))
    {
        planes_1 = u32(2);
    }
    else
    {
        planes_1 = u32(1);
    }
    var _S68 : u32 = max(n_4, u32(1));
    var rows_1 : u32 = params_0.batch_0.y;
    var _S69 : u32 = max(atm_cap_2, u32(1));
    var bad_mode_0 : u32 = (u32(c6_mode_2 != u32(1)) & (u32(c6_mode_2 != u32(2))));
    var _S70 : u32 = u32(atm_cap_2 == u32(0));
    var _S71 : u32 = vecs_len_1 / u32(3) / _S69;
    var _S72 : u32 = (((((_S70 | (u32(rows_1 > _S71)))) | (u32(rows_1 == u32(0))))) | (u32(rows_1 > nbr_meta_len_1)));
    var _S73 : u32 = (nbr_meta_len_1 - min(rows_1, nbr_meta_len_1)) / _S69;
    var bad_atm_0 : u32 = (atm_enabled_0 & (((_S72 | (u32(rows_1 > _S73))))));
    var _S74 : u32 = (((((((((((u32(n_4 == u32(0)) | (bad_mode_0))) | (u32(pair_images_0 == u32(0))))) | (u32(pair_images_0 > all_images_2)))) | (u32(atm_images_2 > all_images_2)))) | (u32(n_4 > atoms_len_2)))) | (u32(n_4 > (direct_len_0 / u32(2)))));
    var _S75 : u32 = factors_len_1 / planes_1;
    var _S76 : u32 = _S75 / _S68;
    return ((((((((_S74 | (u32(n_4 > _S76)))) | (u32((params_0.batch_0.x) >= n_4)))) | (u32(all_images_2 > (meta_len_2 - min(n_4, meta_len_2)))))) | (bad_atm_0))) != u32(0);
}

fn zeroOwned_0() -> Owned_0
{
    var z_0 : Owned_0;
    var _S77 : vec4<f32> = vec4<f32>(0.0f);
    z_0.gi_1 = _S77;
    z_0.extra_0 = _S77;
    z_0.sigma0_1 = _S77;
    z_0.sigma1_1 = _S77;
    z_0.sigma2_1 = _S77;
    return z_0;
}

struct Expansion_0
{
     hi_1 : Owned_0,
     lo_1 : Owned_0,
};

fn zeroExpansion_0() -> Expansion_0
{
    var e_0 : Expansion_0;
    var _S78 : Owned_0 = zeroOwned_0();
    e_0.hi_1 = _S78;
    e_0.lo_1 = _S78;
    return e_0;
}

fn pairKernelOverR_0( r2_2 : f32,  rdamp_1 : f32,  rrij_0 : f32,  screened_0 : bool,  pair_s6_0 : f32,  pair_s8_0 : f32,  pair_a1_0 : f32,  pair_a2_0 : f32,  pair_cutoff_0 : f32,  pair_width_0 : f32,  pair_inner2_0 : f32,  bad_0 : ptr<function, bool>) -> vec2<f32>
{
    (*bad_0) = false;
    var _S79 : bool;
    if(screened_0)
    {
        var ir_1 : f32 = rsqrt_0(r2_2);
        var r_3 : f32 = r2_2 * ir_1;
        var d_1 : vec2<f32> = screenedDistance_0(r_3, rdamp_1);
        var _S80 : f32 = d_1.x;
        if(_S80 <= 0.0f)
        {
            (*bad_0) = true;
            return vec2<f32>(0.0f, 0.0f);
        }
        var inv_0 : f32 = 1.0f / _S80;
        var inv2_0 : f32 = inv_0 * inv_0;
        var inv6_0 : f32 = inv2_0 * inv2_0 * inv2_0;
        var e6_0 : f32 = pair_s6_0 * inv6_0;
        var e8_0 : f32 = pair_s8_0 * rrij_0 * (inv6_0 * inv2_0);
        var value_2 : f32 = e6_0 + e8_0;
        var radial_0 : f32 = d_1.y * inv_0 * (-6.0f * e6_0 - 8.0f * e8_0);
        if(pair_width_0 > 0.0f)
        {
            _S79 = r2_2 > pair_inner2_0;
        }
        else
        {
            _S79 = false;
        }
        if(_S79)
        {
            var sw_1 : vec2<f32> = switchValue_0(r_3, pair_cutoff_0, pair_width_0);
            var _S81 : f32 = sw_1.x;
            return vec2<f32>(value_2 * _S81, (radial_0 * _S81 + value_2 * sw_1.y) * ir_1);
        }
        return vec2<f32>(value_2, radial_0 * ir_1);
    }
    else
    {
        var r0_0 : f32 = pair_a1_0 * rdamp_1 + pair_a2_0;
        var r02_0 : f32 = r0_0 * r0_0;
        var r4_0 : f32 = r2_2 * r2_2;
        var r6_0 : f32 = r4_0 * r2_2;
        var r06_0 : f32 = r02_0 * r02_0 * r02_0;
        var t6_0 : f32 = 1.0f / (r6_0 + r06_0);
        var t8_0 : f32 = 1.0f / (r6_0 * r2_2 + r06_0 * r02_0);
        var e6_1 : f32 = pair_s6_0 * t6_0;
        var e8_1 : f32 = pair_s8_0 * rrij_0 * t8_0;
        var value_3 : f32 = e6_1 + e8_1;
        var radial_over_r_0 : f32 = -6.0f * (e6_1 * t6_0) * r4_0 - 8.0f * (e8_1 * t8_0) * r6_0;
        if(pair_width_0 > 0.0f)
        {
            _S79 = r2_2 > pair_inner2_0;
        }
        else
        {
            _S79 = false;
        }
        if(_S79)
        {
            var ir_2 : f32 = rsqrt_0(r2_2);
            var sw_2 : vec2<f32> = switchValue_0(r2_2 * ir_2, pair_cutoff_0, pair_width_0);
            var _S82 : f32 = sw_2.x;
            return vec2<f32>(value_3 * _S82, radial_over_r_0 * _S82 + value_3 * sw_2.y * ir_2);
        }
        return vec2<f32>(value_3, radial_over_r_0);
    }
}

struct D4Sum4_0
{
     hi_2 : vec4<f32>,
     lo_2 : vec4<f32>,
};

fn D4Sum4_x24init_0( hi_3 : vec4<f32>,  lo_3 : vec4<f32>) -> D4Sum4_0
{
    var _S83 : D4Sum4_0;
    _S83.hi_2 = hi_3;
    _S83.lo_2 = lo_3;
    return _S83;
}

fn d4_round4_0( value_4 : vec4<f32>,  zero_4 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_4))) ^ (vec4<u32>(zero_4, zero_4, zero_4, zero_4))))));
}

fn d4_add4_0( a_4 : D4Sum4_0,  value_5 : vec4<f32>,  compensated_3 : bool,  zero_5 : u32) -> D4Sum4_0
{
    var out_1 : D4Sum4_0;
    if(!compensated_3)
    {
        out_1.hi_2 = a_4.hi_2 + value_5;
        out_1.lo_2 = vec4<f32>(0.0f);
        return out_1;
    }
    var b_2 : vec4<f32> = d4_round4_0(value_5, zero_5);
    var s_1 : vec4<f32> = d4_round4_0(a_4.hi_2 + b_2, zero_5);
    var order_1 : vec4<bool> = (abs(a_4.hi_2)) >= (abs(b_2));
    var residual_1 : vec4<f32> = d4_round4_0(d4_round4_0(select(b_2, a_4.hi_2, order_1) - s_1, zero_5) + select(a_4.hi_2, b_2, order_1), zero_5);
    out_1.hi_2 = s_1;
    out_1.lo_2 = d4_round4_0(a_4.lo_2 + residual_1, zero_5);
    return out_1;
}

fn accumulateOwned_0( a_5 : Expansion_0,  b_3 : Owned_0,  compensated_4 : bool,  computeSigma_0 : bool,  zero_6 : u32) -> Expansion_0
{
    var _S84 : Expansion_0 = a_5;
    if(!compensated_4)
    {
        _S84.hi_1.gi_1 = _S84.hi_1.gi_1 + b_3.gi_1;
        _S84.hi_1.extra_0 = _S84.hi_1.extra_0 + b_3.extra_0;
        if(computeSigma_0)
        {
            _S84.hi_1.sigma0_1 = _S84.hi_1.sigma0_1 + b_3.sigma0_1;
            _S84.hi_1.sigma1_1 = _S84.hi_1.sigma1_1 + b_3.sigma1_1;
            _S84.hi_1.sigma2_1 = _S84.hi_1.sigma2_1 + b_3.sigma2_1;
        }
        return _S84;
    }
    var p0_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S84.hi_1.gi_1, _S84.lo_1.gi_1), b_3.gi_1, true, zero_6);
    var p1_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S84.hi_1.extra_0, _S84.lo_1.extra_0), b_3.extra_0, true, zero_6);
    var out_2 : Expansion_0;
    out_2.hi_1.gi_1 = p0_0.hi_2;
    out_2.lo_1.gi_1 = p0_0.lo_2;
    out_2.hi_1.extra_0 = p1_0.hi_2;
    out_2.lo_1.extra_0 = p1_0.lo_2;
    if(computeSigma_0)
    {
        var p2_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S84.hi_1.sigma0_1, _S84.lo_1.sigma0_1), b_3.sigma0_1, true, zero_6);
        var p3_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S84.hi_1.sigma1_1, _S84.lo_1.sigma1_1), b_3.sigma1_1, true, zero_6);
        var p4_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S84.hi_1.sigma2_1, _S84.lo_1.sigma2_1), b_3.sigma2_1, true, zero_6);
        out_2.hi_1.sigma0_1 = p2_0.hi_2;
        out_2.lo_1.sigma0_1 = p2_0.lo_2;
        out_2.hi_1.sigma1_1 = p3_0.hi_2;
        out_2.lo_1.sigma1_1 = p3_0.lo_2;
        out_2.hi_1.sigma2_1 = p4_0.hi_2;
        out_2.lo_1.sigma2_1 = p4_0.lo_2;
    }
    else
    {
        var _S85 : vec4<f32> = vec4<f32>(0.0f);
        out_2.hi_1.sigma0_1 = _S85;
        out_2.lo_1.sigma0_1 = _S85;
        out_2.hi_1.sigma1_1 = _S85;
        out_2.lo_1.sigma1_1 = _S85;
        out_2.hi_1.sigma2_1 = _S85;
        out_2.lo_1.sigma2_1 = _S85;
    }
    return out_2;
}

var<workgroup> partial_lo_0 : array<Owned_0, i32(64)>;

fn Expansion_x24init_0( hi_4 : Owned_0,  lo_4 : Owned_0) -> Expansion_0
{
    var _S86 : Expansion_0;
    _S86.hi_1 = hi_4;
    _S86.lo_1 = lo_4;
    return _S86;
}

fn reduceOwnedStep_0( lane_3 : u32,  stride_1 : u32,  compensated_5 : bool,  computeSigma_1 : bool,  zero_7 : u32)
{
    if(lane_3 < stride_1)
    {
        if(compensated_5)
        {
            var _S87 : u32 = lane_3 + stride_1;
            var total_1 : Expansion_0 = accumulateOwned_0(accumulateOwned_0(Expansion_x24init_0(partial_hi_0[lane_3], partial_lo_0[lane_3]), partial_hi_0[_S87], true, computeSigma_1, zero_7), partial_lo_0[_S87], true, computeSigma_1, zero_7);
            partial_hi_0[lane_3] = total_1.hi_1;
            partial_lo_0[lane_3] = total_1.lo_1;
        }
        else
        {
            var a_6 : Owned_0 = partial_hi_0[lane_3];
            var b_4 : Owned_0 = partial_hi_0[lane_3 + stride_1];
            a_6.gi_1 = a_6.gi_1 + partial_hi_0[lane_3 + stride_1].gi_1;
            a_6.extra_0 = a_6.extra_0 + partial_hi_0[lane_3 + stride_1].extra_0;
            if(computeSigma_1)
            {
                a_6.sigma0_1 = a_6.sigma0_1 + b_4.sigma0_1;
                a_6.sigma1_1 = a_6.sigma1_1 + b_4.sigma1_1;
                a_6.sigma2_1 = a_6.sigma2_1 + b_4.sigma2_1;
            }
            partial_hi_0[lane_3] = a_6;
        }
    }
    workgroupBarrier();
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

fn expandOwned_0( v_1 : Owned_0) -> Response_0
{
    var r_4 : Response_0;
    r_4.gi_0 = v_1.gi_1;
    r_4.gj_0 = vec4<f32>(0.0f, 0.0f, 0.0f, v_1.extra_0.x);
    r_4.gk_0 = vec4<f32>(0.0f, 0.0f, 0.0f, v_1.extra_0.y);
    r_4.sigma0_0 = v_1.sigma0_1;
    r_4.sigma1_0 = v_1.sigma1_1;
    r_4.sigma2_0 = v_1.sigma2_1;
    r_4.cn_0 = vec4<f32>(v_1.extra_0.z, 0.0f, 0.0f, 0.0f);
    r_4.q_0 = vec4<f32>(v_1.extra_0.w, 0.0f, 0.0f, 0.0f);
    return r_4;
}

fn storeDirect_0( index_0 : u32,  v_2 : Response_0)
{
    var _S88 : bool;
    if(isFinite4_0(v_2.gi_0))
    {
        _S88 = isFinite4_0(v_2.gj_0);
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = isFinite4_0(v_2.gk_0);
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = isFinite4_0(v_2.sigma0_0);
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = isFinite4_0(v_2.sigma1_0);
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = isFinite4_0(v_2.sigma2_0);
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = isFinite4_0(v_2.cn_0);
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = isFinite4_0(v_2.q_0);
    }
    else
    {
        _S88 = false;
    }
    if(!_S88)
    {
        var _S89 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    direct_0[index_0].gi_0 = v_2.gi_0;
    direct_0[index_0].gj_0 = v_2.gj_0;
    direct_0[index_0].gk_0 = v_2.gk_0;
    direct_0[index_0].sigma0_0 = v_2.sigma0_0;
    direct_0[index_0].sigma1_0 = v_2.sigma1_0;
    direct_0[index_0].sigma2_0 = v_2.sigma2_0;
    direct_0[index_0].cn_0 = v_2.cn_0;
    direct_0[index_0].q_0 = v_2.q_0;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn d4_periodic_pair_atm_main(@builtin(workgroup_id) gid_2 : vec3<u32>, @builtin(local_invocation_id) tid_2 : vec3<u32>)
{
    var _S90 : bool = invalidPairAtmDims_0();
    if(_S90)
    {
        if((tid_2.x) == u32(0))
        {
            var _S91 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var n_5 : u32 = params_0.counts0_0.x;
    var pair_images_1 : u32 = params_0.images_0.y;
    var atm_images_3 : u32 = params_0.images_0.z;
    var c6_mode_3 : u32 = params_0.flags_0.x;
    var atm_cap_3 : u32 = params_0.flags_0.y;
    var computeSigma_2 : bool = (params_0.flags_0.z) != u32(0);
    var compensated_6 : bool = (params_0.counts0_0.z) != u32(0);
    var zero_8 : u32 = params_0.counts0_0.w;
    var atm_enabled_1 : bool;
    if((params_0.atm_0.z) != 0.0f)
    {
        atm_enabled_1 = atm_images_3 > u32(0);
    }
    else
    {
        atm_enabled_1 = false;
    }
    var row_1 : u32 = gid_2.x + gid_2.y * params_0.flags_0.w;
    var i_2 : u32 = params_0.batch_0.x + row_1;
    var valid_i_2 : bool;
    if(row_1 >= (params_0.batch_0.y))
    {
        valid_i_2 = true;
    }
    else
    {
        valid_i_2 = i_2 >= n_5;
    }
    if(valid_i_2)
    {
        return;
    }
    var lane_4 : u32 = tid_2.x;
    var ai_1 : Atom_std430_0 = atoms_0[i_2];
    if(isFinite4_0(atoms_0[i_2].position_0))
    {
        valid_i_2 = isFinite4_0(ai_1.descriptor_0);
    }
    else
    {
        valid_i_2 = false;
    }
    if(valid_i_2)
    {
        valid_i_2 = (ai_1.descriptor_0.z) > 0.0f;
    }
    else
    {
        valid_i_2 = false;
    }
    var _S92 : bool;
    if(!valid_i_2)
    {
        _S92 = lane_4 == u32(0);
    }
    else
    {
        _S92 = false;
    }
    if(_S92)
    {
        var _S93 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    var _S94 : Expansion_0 = zeroExpansion_0();
    var sum_0 : Expansion_0;
    if(valid_i_2)
    {
        var _S95 : vec3<f32> = ai_1.position_0.xyz;
        var _S96 : f32 = 3.0f * ai_1.descriptor_0.z;
        var _S97 : bool = (params_0.cutoffs_0.w) == 1.0f;
        var pair_cutoff_1 : f32 = params_0.cutoffs_0.y;
        var _S98 : f32 = pair_cutoff_1 * pair_cutoff_1;
        var pair_width_1 : f32 = params_0.widths_0.x;
        var _S99 : f32 = max(0.0f, pair_cutoff_1 - pair_width_1);
        var _S100 : f32 = _S99 * _S99;
        var _S101 : f32 = params_0.pair_0.x;
        var _S102 : f32 = params_0.pair_0.y;
        var _S103 : f32 = params_0.pair_0.z;
        var _S104 : f32 = params_0.pair_0.w;
        var _S105 : u32 = n_5 * pair_images_1;
        sum_0 = _S94;
        var site_2 : u32 = lane_4;
        for(;;)
        {
            if(site_2 < _S105)
            {
            }
            else
            {
                break;
            }
            var t_3 : u32 = site_2 / n_5;
            var j_2 : u32 = site_2 - t_3 * n_5;
            if(j_2 == i_2)
            {
                valid_i_2 = t_3 == u32(0);
            }
            else
            {
                valid_i_2 = false;
            }
            if(valid_i_2)
            {
                site_2 = site_2 + u32(64);
                continue;
            }
            var rij_1 : vec3<f32> = _S95 - atoms_0[j_2].position_0.xyz - metadata_0[n_5 + t_3].xyz;
            var a_7 : f32 = dot(rij_1, rij_1);
            if(!isFinite1_0(a_7))
            {
                var _S106 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                site_2 = site_2 + u32(64);
                continue;
            }
            if(a_7 > _S98)
            {
                _S92 = true;
            }
            else
            {
                _S92 = a_7 < 0.00009999999747379f;
            }
            if(_S92)
            {
                site_2 = site_2 + u32(64);
                continue;
            }
            var desc_j_0 : vec4<f32> = atoms_0[j_2].descriptor_0;
            var _S107 : bool;
            if(!isFinite4_0(atoms_0[j_2].descriptor_0))
            {
                _S107 = true;
            }
            else
            {
                _S107 = (desc_j_0.z) <= 0.0f;
            }
            if(_S107)
            {
                var _S108 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                site_2 = site_2 + u32(64);
                continue;
            }
            var cij_1 : vec4<f32> = factors_0[i_2 * n_5 + j_2];
            var _S109 : bool;
            if(!isFinite4_0(cij_1))
            {
                _S109 = true;
            }
            else
            {
                _S109 = (cij_1.x) < 0.0f;
            }
            if(_S109)
            {
                var _S110 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                site_2 = site_2 + u32(64);
                continue;
            }
            var rrij_1 : f32 = _S96 * desc_j_0.z;
            var rdij_1 : f32 = sqrt(rrij_1);
            var bad_1 : bool = false;
            var kernel_0 : vec2<f32> = pairKernelOverR_0(a_7, rdij_1, rrij_1, _S97, _S101, _S102, _S103, _S104, pair_cutoff_1, pair_width_1, _S100, &(bad_1));
            if(bad_1)
            {
                var _S111 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                site_2 = site_2 + u32(64);
                continue;
            }
            var _S112 : f32 = cij_1.x;
            var g_0 : vec3<f32> = vec3<f32>((- _S112 * kernel_0.y)) * rij_1;
            var _S113 : f32 = kernel_0.x;
            var e_half_0 : f32 = -0.5f * _S112 * _S113;
            var contrib_0 : Owned_0;
            var _S114 : vec3<f32>;
            if(i_2 != j_2)
            {
                _S114 = g_0;
            }
            else
            {
                _S114 = vec3<f32>(0.0f);
            }
            contrib_0.gi_1 = vec4<f32>(_S114, e_half_0);
            var _S115 : f32 = - _S113;
            contrib_0.extra_0 = vec4<f32>(e_half_0, 0.0f, _S115 * cij_1.y, _S115 * cij_1.w);
            if(computeSigma_2)
            {
                contrib_0.sigma0_1 = vec4<f32>(vec3<f32>((0.5f * g_0.x)) * rij_1, 0.0f);
                contrib_0.sigma1_1 = vec4<f32>(vec3<f32>((0.5f * g_0.y)) * rij_1, 0.0f);
                contrib_0.sigma2_1 = vec4<f32>(vec3<f32>((0.5f * g_0.z)) * rij_1, 0.0f);
            }
            else
            {
                var _S116 : vec4<f32> = vec4<f32>(0.0f);
                contrib_0.sigma0_1 = _S116;
                contrib_0.sigma1_1 = _S116;
                contrib_0.sigma2_1 = _S116;
            }
            sum_0 = accumulateOwned_0(sum_0, contrib_0, compensated_6, computeSigma_2, zero_8);
            site_2 = site_2 + u32(64);
        }
        if(atm_enabled_1)
        {
            var _S117 : u32 = min(atm_nbr_meta_0[row_1], atm_cap_3);
            if(c6_mode_3 == u32(1))
            {
                site_2 = n_5 * n_5;
            }
            else
            {
                site_2 = u32(0);
            }
            var _S118 : bool = c6_mode_3 == u32(2);
            var atm_cutoff_1 : f32 = params_0.cutoffs_0.z;
            var _S119 : f32 = atm_cutoff_1 * atm_cutoff_1;
            var atm_width_0 : f32 = params_0.widths_0.y;
            var _S120 : f32 = max(0.0f, atm_cutoff_1 - atm_width_0);
            var _S121 : f32 = _S120 * _S120;
            var _S122 : f32 = params_0.atm_0.z;
            var atm_alp_0 : f32 = params_0.atm_0.w;
            var _S123 : f32 = 2.0f * atm_alp_0;
            var _S124 : f32 = atm_alp_0 * 0.3333333432674408f;
            var _S125 : u32 = row_1 * atm_cap_3;
            var m1_0 : u32 = lane_4;
            for(;;)
            {
                if(m1_0 < _S117)
                {
                }
                else
                {
                    break;
                }
                var idx1_0 : u32 = _S125 + m1_0;
                var vbase1_0 : u32 = u32(3) * idx1_0;
                var _S126 : vec3<f32> = atm_nbr_vecs_0[vbase1_0].xyz;
                var _S127 : f32 = atm_nbr_vecs_0[vbase1_0].w;
                var ir_ij_0 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(1)].x;
                var _S128 : f32 = ir_ij_0 * ir_ij_0;
                var t_or_edge_ij_0 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(1)].y;
                var sc6_s9_ij_0 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(1)].z * _S122;
                var _S129 : f32 = sc6_s9_ij_0 * t_or_edge_ij_0;
                var _S130 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(1)].w;
                var _S131 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(2)].x;
                var _S132 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(2)].y;
                var dq_or_deriv_ij_0 : f32 = atm_nbr_vecs_0[vbase1_0 + u32(2)].z;
                var s3_r4r2_j_0 : f32 = 1.73205077648162842f * atm_nbr_vecs_0[vbase1_0 + u32(2)].w;
                var _S133 : f32 = _S103 * s3_r4r2_j_0;
                var j_3 : u32 = atm_nbr_meta_0[params_0.batch_0.y + idx1_0];
                var dq_ij_0 : f32;
                if(_S118)
                {
                    if(_S97)
                    {
                        var cij_live_0 : vec4<f32> = factors_0[site_2 + i_2 * n_5 + j_3];
                        dq_ij_0 = cij_live_0.w / cij_live_0.x;
                    }
                    else
                    {
                        dq_ij_0 = dq_or_deriv_ij_0;
                    }
                }
                else
                {
                    dq_ij_0 = 0.0f;
                }
                var sum_1 : Expansion_0 = sum_0;
                var m2_0 : u32 = u32(0);
                for(;;)
                {
                    if(m2_0 < m1_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var idx2_0 : u32 = _S125 + m2_0;
                    var vbase2_0 : u32 = u32(3) * idx2_0;
                    var v2_0 : vec4<f32> = atm_nbr_vecs_0[vbase2_0];
                    var rik_0 : vec3<f32> = atm_nbr_vecs_0[vbase2_0].xyz;
                    var rjk_0 : vec3<f32> = rik_0 - _S126;
                    var c_0 : f32 = dot(rjk_0, rjk_0);
                    if(!isFinite1_0(c_0))
                    {
                        var _S134 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    if(c_0 > _S119)
                    {
                        atm_enabled_1 = true;
                    }
                    else
                    {
                        atm_enabled_1 = c_0 < 0.00009999999747379f;
                    }
                    if(atm_enabled_1)
                    {
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var k_0 : u32 = atm_nbr_meta_0[params_0.batch_0.y + idx2_0];
                    var cjk_0 : vec4<f32> = factors_0[site_2 + j_3 * n_5 + atm_nbr_meta_0[params_0.batch_0.y + idx2_0]];
                    if(!isFinite4_0(cjk_0))
                    {
                        valid_i_2 = true;
                    }
                    else
                    {
                        valid_i_2 = (cjk_0.x) < 0.0f;
                    }
                    if(valid_i_2)
                    {
                        var _S135 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var _S136 : f32 = cjk_0.x;
                    if(_S136 == 0.0f)
                    {
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var b_5 : f32 = v2_0.w;
                    var ir_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(1)].x;
                    var ir2_ik_0 : f32 = ir_ik_0 * ir_ik_0;
                    var t_or_edge_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(1)].y;
                    var sc6_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(1)].z;
                    var sw_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(1)].w;
                    var r_dsw_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(2)].x;
                    var dcn_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(2)].y;
                    var dq_or_deriv_ik_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(2)].z;
                    var s_r4r2_k_0 : f32 = atm_nbr_vecs_0[vbase2_0 + u32(2)].w;
                    var ir_jk_0 : f32 = rsqrt_0(c_0);
                    var ir2_jk_0 : f32 = ir_jk_0 * ir_jk_0;
                    var ir1_0 : f32 = ir_ij_0 * ir_ik_0 * ir_jk_0;
                    var ir2_0 : f32 = ir1_0 * ir1_0;
                    var ir3_0 : f32 = ir2_0 * ir1_0;
                    var angf_0 : f32 = 0.375f * ir2_0 * ir3_0;
                    var x_5 : f32 = _S127 + c_0 - b_5;
                    var y_0 : f32 = _S127 - c_0 + b_5;
                    var z_1 : f32 = - _S127 + c_0 + b_5;
                    var yz_0 : f32 = y_0 * z_1;
                    var xz_0 : f32 = x_5 * z_1;
                    var xy_0 : f32 = x_5 * y_0;
                    var t5_0 : f32 = angf_0 * (x_5 * yz_0);
                    var ang_0 : f32 = t5_0 + ir3_0;
                    var base_la_0 : f32 = 3.0f * ang_0 + 2.0f * t5_0;
                    var sum_p_0 : f32 = yz_0 + xz_0 + xy_0;
                    var two_angf_0 : f32 = 2.0f * angf_0;
                    var la_x_0 : f32 = two_angf_0 * _S127 * (sum_p_0 - 2.0f * xy_0) - base_la_0;
                    var la_y_0 : f32 = two_angf_0 * b_5 * (sum_p_0 - 2.0f * yz_0) - base_la_0;
                    var la_z_0 : f32;
                    if(computeSigma_2)
                    {
                        la_z_0 = two_angf_0 * c_0 * (sum_p_0 - 2.0f * xz_0) - base_la_0;
                    }
                    else
                    {
                        la_z_0 = 0.0f;
                    }
                    var sc6_jk_0 : f32 = sqrt(_S136);
                    var djk_0 : f32;
                    var c9_f0_0 : f32;
                    var ang_sc_x_0 : f32;
                    var ang_sc_y_0 : f32;
                    var ang_sc_z_0 : f32;
                    if(_S97)
                    {
                        var djk_1 : f32 = c_0 * ir_jk_0;
                        var d_jk_0 : vec2<f32> = screenedDistance_0(djk_1, s3_r4r2_j_0 * s_r4r2_k_0);
                        var _S137 : f32 = d_jk_0.x;
                        if(_S137 <= 0.0f)
                        {
                            var _S138 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            m2_0 = m2_0 + u32(1);
                            continue;
                        }
                        var ratio_jk_0 : f32 = djk_1 / _S137;
                        var edge_jk_0 : f32 = ratio_jk_0 * ratio_jk_0 * ratio_jk_0;
                        if(computeSigma_2)
                        {
                            djk_0 = 3.0f * (1.0f - ratio_jk_0 * d_jk_0.y);
                        }
                        else
                        {
                            djk_0 = 0.0f;
                        }
                        var _S139 : f32 = _S129 * sc6_ik_0 * (sc6_jk_0 * (t_or_edge_ik_0 * edge_jk_0));
                        var _S140 : f32 = ang_0 * dq_or_deriv_ij_0;
                        var _S141 : f32 = ang_0 * dq_or_deriv_ik_0;
                        if(computeSigma_2)
                        {
                            c9_f0_0 = ang_0 * djk_0;
                        }
                        else
                        {
                            c9_f0_0 = 0.0f;
                        }
                        var _S142 : f32 = c9_f0_0;
                        djk_0 = djk_1;
                        c9_f0_0 = _S139;
                        ang_sc_x_0 = _S140;
                        ang_sc_y_0 = _S141;
                        ang_sc_z_0 = _S142;
                    }
                    else
                    {
                        var power_0 : f32 = t_or_edge_ij_0 * t_or_edge_ik_0 * pow((_S133 * s_r4r2_k_0 + _S104) * ir_jk_0, _S124);
                        var base_0 : f32 = 1.0f / (1.0f + 6.0f * power_0);
                        var _S143 : f32 = sc6_s9_ij_0 * sc6_ik_0 * sc6_jk_0 * base_0;
                        var ang_sc_0 : f32 = ang_0 * (_S123 * power_0 * base_0);
                        djk_0 = 0.0f;
                        c9_f0_0 = _S143;
                        ang_sc_x_0 = ang_sc_0;
                        ang_sc_y_0 = ang_sc_0;
                        ang_sc_z_0 = ang_sc_0;
                    }
                    var energy_0 : f32;
                    var rad_x_0 : f32;
                    var rad_y_0 : f32;
                    var rad_z_0 : f32;
                    if(atm_width_0 > 0.0f)
                    {
                        const _S144 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
                        var sw2_0 : vec2<f32>;
                        if(c_0 > _S121)
                        {
                            if(!_S97)
                            {
                                energy_0 = c_0 * ir_jk_0;
                            }
                            else
                            {
                                energy_0 = djk_0;
                            }
                            var sw2_1 : vec2<f32> = switchValue_0(energy_0, atm_cutoff_1, atm_width_0);
                            if((sw2_1.x) == 0.0f)
                            {
                                m2_0 = m2_0 + u32(1);
                                continue;
                            }
                            sw2_0 = sw2_1;
                        }
                        else
                        {
                            sw2_0 = _S144;
                            energy_0 = djk_0;
                        }
                        var sw_01_0 : f32 = _S130 * sw_ik_0;
                        var _S145 : f32 = sw2_0.x;
                        var c9_f0_prod_0 : f32 = c9_f0_0 * (sw_01_0 * _S145);
                        var c9_f0_ang_0 : f32 = c9_f0_0 * ang_0;
                        var _S146 : f32 = c9_f0_prod_0 * ang_0;
                        var _S147 : f32 = (c9_f0_prod_0 * (la_x_0 + ang_sc_x_0) + c9_f0_ang_0 * (_S131 * (sw_ik_0 * _S145))) * _S128;
                        var _S148 : f32 = (c9_f0_prod_0 * (la_y_0 + ang_sc_y_0) + c9_f0_ang_0 * (r_dsw_ik_0 * (_S130 * _S145))) * ir2_ik_0;
                        if(computeSigma_2)
                        {
                            rad_x_0 = (c9_f0_prod_0 * (la_z_0 + ang_sc_z_0) + c9_f0_ang_0 * (energy_0 * sw2_0.y * sw_01_0)) * ir2_jk_0;
                        }
                        else
                        {
                            rad_x_0 = 0.0f;
                        }
                        var _S149 : f32 = rad_x_0;
                        energy_0 = _S146;
                        rad_x_0 = _S147;
                        rad_y_0 = _S148;
                        rad_z_0 = _S149;
                    }
                    else
                    {
                        var _S150 : f32 = c9_f0_0 * ang_0;
                        var _S151 : f32 = c9_f0_0 * (la_x_0 + ang_sc_x_0) * _S128;
                        var _S152 : f32 = c9_f0_0 * (la_y_0 + ang_sc_y_0) * ir2_ik_0;
                        if(computeSigma_2)
                        {
                            energy_0 = c9_f0_0 * (la_z_0 + ang_sc_z_0) * ir2_jk_0;
                        }
                        else
                        {
                            energy_0 = 0.0f;
                        }
                        var _S153 : f32 = energy_0;
                        energy_0 = _S150;
                        rad_x_0 = _S151;
                        rad_y_0 = _S152;
                        rad_z_0 = _S153;
                    }
                    var e_owned_0 : f32 = 0.3333333432674408f * energy_0;
                    var gij_0 : vec3<f32> = vec3<f32>(rad_x_0) * _S126;
                    var gik_0 : vec3<f32> = vec3<f32>(rad_y_0) * rik_0;
                    var _S154 : f32 = 0.5f * energy_0;
                    var cn_i_0 : f32 = _S154 * (_S132 + dcn_ik_0);
                    var q_i_0 : f32;
                    if(_S118)
                    {
                        if(_S97)
                        {
                            var cik_live_0 : vec4<f32> = factors_0[site_2 + i_2 * n_5 + k_0];
                            q_i_0 = cik_live_0.w / cik_live_0.x;
                        }
                        else
                        {
                            q_i_0 = dq_or_deriv_ik_0;
                        }
                        q_i_0 = _S154 * (dq_ij_0 + q_i_0);
                    }
                    else
                    {
                        q_i_0 = 0.0f;
                    }
                    var contrib_1 : Owned_0;
                    contrib_1.gi_1 = vec4<f32>(gij_0 + gik_0, e_owned_0);
                    contrib_1.extra_0 = vec4<f32>(0.0f, e_owned_0, cn_i_0, q_i_0);
                    if(computeSigma_2)
                    {
                        var gjk_0 : vec3<f32> = vec3<f32>(rad_z_0) * rjk_0;
                        var _S155 : vec3<f32> = vec3<f32>(0.3333333432674408f);
                        contrib_1.sigma0_1 = vec4<f32>(_S155 * (vec3<f32>(gij_0.x) * _S126 + vec3<f32>(gik_0.x) * rik_0 + vec3<f32>(gjk_0.x) * rjk_0), 0.0f);
                        contrib_1.sigma1_1 = vec4<f32>(_S155 * (vec3<f32>(gij_0.y) * _S126 + vec3<f32>(gik_0.y) * rik_0 + vec3<f32>(gjk_0.y) * rjk_0), 0.0f);
                        contrib_1.sigma2_1 = vec4<f32>(_S155 * (vec3<f32>(gij_0.z) * _S126 + vec3<f32>(gik_0.z) * rik_0 + vec3<f32>(gjk_0.z) * rjk_0), 0.0f);
                    }
                    else
                    {
                        var _S156 : vec4<f32> = vec4<f32>(0.0f);
                        contrib_1.sigma0_1 = _S156;
                        contrib_1.sigma1_1 = _S156;
                        contrib_1.sigma2_1 = _S156;
                    }
                    sum_1 = accumulateOwned_0(sum_1, contrib_1, compensated_6, computeSigma_2, zero_8);
                    m2_0 = m2_0 + u32(1);
                }
                var m1_1 : u32 = m1_0 + u32(64);
                sum_0 = sum_1;
                m1_0 = m1_1;
            }
        }
    }
    else
    {
        sum_0 = _S94;
    }
    partial_hi_0[lane_4] = sum_0.hi_1;
    if(compensated_6)
    {
        partial_lo_0[lane_4] = sum_0.lo_1;
    }
    workgroupBarrier();
    reduceOwnedStep_0(lane_4, u32(32), compensated_6, computeSigma_2, zero_8);
    reduceOwnedStep_0(lane_4, u32(16), compensated_6, computeSigma_2, zero_8);
    reduceOwnedStep_0(lane_4, u32(8), compensated_6, computeSigma_2, zero_8);
    reduceOwnedStep_0(lane_4, u32(4), compensated_6, computeSigma_2, zero_8);
    reduceOwnedStep_0(lane_4, u32(2), compensated_6, computeSigma_2, zero_8);
    reduceOwnedStep_0(lane_4, u32(1), compensated_6, computeSigma_2, zero_8);
    if(lane_4 == u32(0))
    {
        storeDirect_0(i_2, expandOwned_0(partial_hi_0[i32(0)]));
        var _S157 : u32 = n_5 + i_2;
        var _S158 : Owned_0;
        if(compensated_6)
        {
            _S158 = partial_lo_0[i32(0)];
        }
        else
        {
            _S158 = zeroOwned_0();
        }
        storeDirect_0(_S157, expandOwned_0(_S158));
    }
    return;
}

fn invalidCnChainDims_0() -> bool
{
    var n_6 : u32 = params_0.counts0_0.x;
    var cn_images_2 : u32 = params_0.images_0.x;
    var all_images_3 : u32 = params_0.images_0.w;
    var _S159 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_3 : u32 = _S159.x;
    var _S160 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    var pos_len_1 : u32 = _S160.x;
    var _S161 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_3 : u32 = _S161.x;
    var _S162 : vec2<u32> = vec2<u32>(arrayLength(&direct_0), 128);
    var direct_len_1 : u32 = _S162.x;
    var _S163 : vec2<u32> = vec2<u32>(arrayLength(&result_0), 128);
    return ((((((((((((((((u32(n_6 == u32(0)) | (u32(cn_images_2 == u32(0))))) | (u32(cn_images_2 > all_images_3)))) | (u32(n_6 > atoms_len_3)))) | (u32(n_6 > pos_len_1)))) | (u32(n_6 > meta_len_3)))) | (u32(n_6 > (direct_len_1 / u32(2)))))) | (u32((n_6 + u32(1)) > (_S163.x / u32(2)))))) | (u32(all_images_3 > (meta_len_3 - min(n_6, meta_len_3)))))) != u32(0);
}

fn zeroResponse_0() -> Response_0
{
    var r_5 : Response_0;
    var _S164 : vec4<f32> = vec4<f32>(0.0f);
    r_5.gi_0 = _S164;
    r_5.gj_0 = _S164;
    r_5.gk_0 = _S164;
    r_5.sigma0_0 = _S164;
    r_5.sigma1_0 = _S164;
    r_5.sigma2_0 = _S164;
    r_5.cn_0 = _S164;
    r_5.q_0 = _S164;
    return r_5;
}

fn accumulateChain_0( a_8 : Expansion_0,  b_6 : Owned_0,  compensated_7 : bool,  computeSigma_3 : bool,  zero_9 : u32) -> Expansion_0
{
    var _S165 : Expansion_0 = a_8;
    if(!compensated_7)
    {
        _S165.hi_1.gi_1 = _S165.hi_1.gi_1 + b_6.gi_1;
        if(computeSigma_3)
        {
            _S165.hi_1.sigma0_1 = _S165.hi_1.sigma0_1 + b_6.sigma0_1;
            _S165.hi_1.sigma1_1 = _S165.hi_1.sigma1_1 + b_6.sigma1_1;
            _S165.hi_1.sigma2_1 = _S165.hi_1.sigma2_1 + b_6.sigma2_1;
        }
        return _S165;
    }
    var p0_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S165.hi_1.gi_1, _S165.lo_1.gi_1), b_6.gi_1, true, zero_9);
    var out_3 : Expansion_0;
    out_3.hi_1.gi_1 = p0_1.hi_2;
    out_3.lo_1.gi_1 = p0_1.lo_2;
    var _S166 : vec4<f32> = vec4<f32>(0.0f);
    out_3.hi_1.extra_0 = _S166;
    out_3.lo_1.extra_0 = _S166;
    if(computeSigma_3)
    {
        var p2_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S165.hi_1.sigma0_1, _S165.lo_1.sigma0_1), b_6.sigma0_1, true, zero_9);
        var p3_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S165.hi_1.sigma1_1, _S165.lo_1.sigma1_1), b_6.sigma1_1, true, zero_9);
        var p4_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(_S165.hi_1.sigma2_1, _S165.lo_1.sigma2_1), b_6.sigma2_1, true, zero_9);
        out_3.hi_1.sigma0_1 = p2_1.hi_2;
        out_3.lo_1.sigma0_1 = p2_1.lo_2;
        out_3.hi_1.sigma1_1 = p3_1.hi_2;
        out_3.lo_1.sigma1_1 = p3_1.lo_2;
        out_3.hi_1.sigma2_1 = p4_1.hi_2;
        out_3.lo_1.sigma2_1 = p4_1.lo_2;
    }
    else
    {
        out_3.hi_1.sigma0_1 = _S166;
        out_3.lo_1.sigma0_1 = _S166;
        out_3.hi_1.sigma1_1 = _S166;
        out_3.lo_1.sigma1_1 = _S166;
        out_3.hi_1.sigma2_1 = _S166;
        out_3.lo_1.sigma2_1 = _S166;
    }
    return out_3;
}

fn reduceChainStep_0( lane_5 : u32,  stride_2 : u32,  compensated_8 : bool,  computeSigma_4 : bool,  zero_10 : u32)
{
    if(lane_5 < stride_2)
    {
        if(compensated_8)
        {
            var _S167 : u32 = lane_5 + stride_2;
            var total_2 : Expansion_0 = accumulateChain_0(accumulateChain_0(Expansion_x24init_0(partial_hi_0[lane_5], partial_lo_0[lane_5]), partial_hi_0[_S167], true, computeSigma_4, zero_10), partial_lo_0[_S167], true, computeSigma_4, zero_10);
            partial_hi_0[lane_5] = total_2.hi_1;
            partial_lo_0[lane_5] = total_2.lo_1;
        }
        else
        {
            var a_9 : Owned_0 = partial_hi_0[lane_5];
            var b_7 : Owned_0 = partial_hi_0[lane_5 + stride_2];
            a_9.gi_1 = a_9.gi_1 + partial_hi_0[lane_5 + stride_2].gi_1;
            if(computeSigma_4)
            {
                a_9.sigma0_1 = a_9.sigma0_1 + b_7.sigma0_1;
                a_9.sigma1_1 = a_9.sigma1_1 + b_7.sigma1_1;
                a_9.sigma2_1 = a_9.sigma2_1 + b_7.sigma2_1;
            }
            partial_hi_0[lane_5] = a_9;
        }
    }
    workgroupBarrier();
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn d4_periodic_cn_chain_main(@builtin(workgroup_id) gid_3 : vec3<u32>, @builtin(local_invocation_id) tid_3 : vec3<u32>)
{
    var _S168 : bool = invalidCnChainDims_0();
    if(_S168)
    {
        if((tid_3.x) == u32(0))
        {
            var _S169 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var n_7 : u32 = params_0.counts0_0.x;
    var cn_images_3 : u32 = params_0.images_0.x;
    var i_3 : u32 = gid_3.x + gid_3.y * params_0.flags_0.w;
    if(i_3 >= n_7)
    {
        return;
    }
    var lane_6 : u32 = tid_3.x;
    var _S170 : u32 = params_0.counts0_0.y;
    var compensated_9 : bool = (params_0.counts0_0.z) != u32(0);
    var zero_11 : u32 = params_0.counts0_0.w;
    var computeSigma_5 : bool = (params_0.flags_0.z) != u32(0);
    var _S171 : f32 = params_0.cutoffs_0.x * params_0.cutoffs_0.x;
    var h_0 : Response_0;
    h_0.gi_0 = direct_0[i_3].gi_0;
    h_0.gj_0 = direct_0[i_3].gj_0;
    h_0.gk_0 = direct_0[i_3].gk_0;
    h_0.sigma0_0 = direct_0[i_3].sigma0_0;
    h_0.sigma1_0 = direct_0[i_3].sigma1_0;
    h_0.sigma2_0 = direct_0[i_3].sigma2_0;
    h_0.cn_0 = direct_0[i_3].cn_0;
    h_0.q_0 = direct_0[i_3].q_0;
    var l_0 : Response_0;
    var _S172 : Response_0;
    if(compensated_9)
    {
        _S172.gi_0 = direct_0[n_7 + i_3].gi_0;
        _S172.gj_0 = direct_0[n_7 + i_3].gj_0;
        _S172.gk_0 = direct_0[n_7 + i_3].gk_0;
        _S172.sigma0_0 = direct_0[n_7 + i_3].sigma0_0;
        _S172.sigma1_0 = direct_0[n_7 + i_3].sigma1_0;
        _S172.sigma2_0 = direct_0[n_7 + i_3].sigma2_0;
        _S172.cn_0 = direct_0[n_7 + i_3].cn_0;
        _S172.q_0 = direct_0[n_7 + i_3].q_0;
    }
    else
    {
        _S172 = zeroResponse_0();
    }
    l_0 = _S172;
    var _S173 : f32;
    if(compensated_9)
    {
        _S173 = h_0.cn_0.x + l_0.cn_0.x;
    }
    else
    {
        _S173 = h_0.cn_0.x;
    }
    var _S174 : vec3<f32> = positions_0[i_3].xyz;
    var _S175 : vec2<f32> = metadata_0[i_3].xy;
    var _S176 : u32 = n_7 * cn_images_3;
    var delta_0 : Expansion_0 = zeroExpansion_0();
    var site_3 : u32 = lane_6;
    for(;;)
    {
        if(site_3 < _S176)
        {
        }
        else
        {
            break;
        }
        var t_4 : u32 = site_3 / n_7;
        var j_4 : u32 = site_3 - t_4 * n_7;
        var _S177 : bool;
        if(j_4 == i_3)
        {
            _S177 = t_4 == u32(0);
        }
        else
        {
            _S177 = false;
        }
        if(_S177)
        {
            site_3 = site_3 + u32(64);
            continue;
        }
        var v_3 : vec3<f32> = _S174 - positions_0[j_4].xyz - metadata_0[n_7 + t_4].xyz;
        var r2_3 : f32 = dot(v_3, v_3);
        var _S178 : bool;
        if(r2_3 < 0.00009999999747379f)
        {
            _S178 = true;
        }
        else
        {
            _S178 = r2_3 > _S171;
        }
        if(_S178)
        {
            site_3 = site_3 + u32(64);
            continue;
        }
        var ir_3 : f32 = rsqrt_0(r2_3);
        var r_6 : f32 = r2_3 * ir_3;
        var cj_0 : f32;
        if(compensated_9)
        {
            cj_0 = direct_0[j_4].cn_0.x + direct_0[n_7 + j_4].cn_0.x;
        }
        else
        {
            cj_0 = direct_0[j_4].cn_0.x;
        }
        var meta_j_1 : vec2<f32> = metadata_0[j_4].xy;
        var k_inv_rc_0 : f32 = 7.5f * (1.0f / (_S175.x + meta_j_1.x));
        var arg_1 : f32 = 7.5f - r_6 * k_inv_rc_0;
        var grad_0 : vec3<f32> = vec3<f32>(((_S173 + cj_0) * (- cnEnFactor_0(_S175.y, meta_j_1.y, _S170) * 0.564189612865448f * k_inv_rc_0 * exp(- arg_1 * arg_1) * ir_3))) * v_3;
        var term_0 : Owned_0 = zeroOwned_0();
        if(i_3 != j_4)
        {
            term_0.gi_1 = vec4<f32>(grad_0, 0.0f);
        }
        if(computeSigma_5)
        {
            term_0.sigma0_1 = vec4<f32>(vec3<f32>((0.5f * grad_0.x)) * v_3, 0.0f);
            term_0.sigma1_1 = vec4<f32>(vec3<f32>((0.5f * grad_0.y)) * v_3, 0.0f);
            term_0.sigma2_1 = vec4<f32>(vec3<f32>((0.5f * grad_0.z)) * v_3, 0.0f);
        }
        delta_0 = accumulateChain_0(delta_0, term_0, compensated_9, computeSigma_5, zero_11);
        site_3 = site_3 + u32(64);
    }
    partial_hi_0[lane_6] = delta_0.hi_1;
    if(compensated_9)
    {
        partial_lo_0[lane_6] = delta_0.lo_1;
    }
    workgroupBarrier();
    reduceChainStep_0(lane_6, u32(32), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(16), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(8), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(4), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(2), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(1), compensated_9, computeSigma_5, zero_11);
    if(lane_6 == u32(0))
    {
        if(compensated_9)
        {
            var g_1 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.gi_0, l_0.gi_0), partial_hi_0[i32(0)].gi_1, true, zero_11), partial_lo_0[i32(0)].gi_1, true, zero_11);
            h_0.gi_0 = g_1.hi_2;
            l_0.gi_0 = g_1.lo_2;
            if(computeSigma_5)
            {
                var s0_0 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.sigma0_0, l_0.sigma0_0), partial_hi_0[i32(0)].sigma0_1, true, zero_11), partial_lo_0[i32(0)].sigma0_1, true, zero_11);
                var s1_0 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.sigma1_0, l_0.sigma1_0), partial_hi_0[i32(0)].sigma1_1, true, zero_11), partial_lo_0[i32(0)].sigma1_1, true, zero_11);
                var s2_0 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.sigma2_0, l_0.sigma2_0), partial_hi_0[i32(0)].sigma2_1, true, zero_11), partial_lo_0[i32(0)].sigma2_1, true, zero_11);
                h_0.sigma0_0 = s0_0.hi_2;
                l_0.sigma0_0 = s0_0.lo_2;
                h_0.sigma1_0 = s1_0.hi_2;
                l_0.sigma1_0 = s1_0.lo_2;
                h_0.sigma2_0 = s2_0.hi_2;
                l_0.sigma2_0 = s2_0.lo_2;
            }
            else
            {
                var _S179 : vec4<f32> = vec4<f32>(0.0f);
                h_0.sigma0_0 = _S179;
                l_0.sigma0_0 = _S179;
                h_0.sigma1_0 = _S179;
                l_0.sigma1_0 = _S179;
                h_0.sigma2_0 = _S179;
                l_0.sigma2_0 = _S179;
            }
        }
        else
        {
            h_0.gi_0 = h_0.gi_0 + partial_hi_0[i32(0)].gi_1;
            if(computeSigma_5)
            {
                h_0.sigma0_0 = h_0.sigma0_0 + partial_hi_0[i32(0)].sigma0_1;
                h_0.sigma1_0 = h_0.sigma1_0 + partial_hi_0[i32(0)].sigma1_1;
                h_0.sigma2_0 = h_0.sigma2_0 + partial_hi_0[i32(0)].sigma2_1;
            }
            else
            {
                var _S180 : vec4<f32> = vec4<f32>(0.0f);
                h_0.sigma0_0 = _S180;
                h_0.sigma1_0 = _S180;
                h_0.sigma2_0 = _S180;
            }
        }
        h_0.cn_0[i32(2)] = atoms_0[i_3].descriptor_0.x;
        l_0.cn_0[i32(2)] = 0.0f;
        result_0[u32(2) + i_3].gi_0 = h_0.gi_0;
        result_0[u32(2) + i_3].gj_0 = h_0.gj_0;
        result_0[u32(2) + i_3].gk_0 = h_0.gk_0;
        result_0[u32(2) + i_3].sigma0_0 = h_0.sigma0_0;
        result_0[u32(2) + i_3].sigma1_0 = h_0.sigma1_0;
        result_0[u32(2) + i_3].sigma2_0 = h_0.sigma2_0;
        result_0[u32(2) + i_3].cn_0 = h_0.cn_0;
        result_0[u32(2) + i_3].q_0 = h_0.q_0;
        result_0[u32(2) + n_7 + i_3].gi_0 = l_0.gi_0;
        result_0[u32(2) + n_7 + i_3].gj_0 = l_0.gj_0;
        result_0[u32(2) + n_7 + i_3].gk_0 = l_0.gk_0;
        result_0[u32(2) + n_7 + i_3].sigma0_0 = l_0.sigma0_0;
        result_0[u32(2) + n_7 + i_3].sigma1_0 = l_0.sigma1_0;
        result_0[u32(2) + n_7 + i_3].sigma2_0 = l_0.sigma2_0;
        result_0[u32(2) + n_7 + i_3].cn_0 = l_0.cn_0;
        result_0[u32(2) + n_7 + i_3].q_0 = l_0.q_0;
    }
    return;
}
