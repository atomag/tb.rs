struct PeriodicParams_std140_0
{
    @align(16) counts0_0 : vec4<u32>,
    @align(16) images_0 : vec4<u32>,
    @align(16) flags_0 : vec4<u32>,
    @align(16) cutoffs_0 : vec4<f32>,
    @align(16) pair_0 : vec4<f32>,
    @align(16) atm_0 : vec4<f32>,
    @align(16) widths_0 : vec4<f32>,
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

@binding(9) @group(0) var<storage, read_write> atm_nbr_vecs_0 : array<vec4<f32>>;

@binding(10) @group(0) var<storage, read_write> atm_nbr_meta_0 : array<u32>;

@binding(8) @group(0) var<storage, read> factors_0 : array<vec4<f32>>;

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
    return ((((((((((((((u32(n_0 == u32(0)) | (u32(cn_images_0 == u32(0))))) | (u32(cn_images_0 > all_images_0)))) | (u32(n_0 > atoms_len_0)))) | (u32(n_0 > pos_len_0)))) | (u32(n_0 > meta_len_0)))) | (u32(n_0 > (_S4.x))))) | (u32(all_images_0 > ((meta_len_0 - min(n_0, meta_len_0)) / u32(2)))))) != u32(0);
}

fn isFinite4_0( x_0 : vec4<f32>) -> bool
{
    const mask_0 : vec4<u32> = vec4<u32>(u32(2139095040), u32(2139095040), u32(2139095040), u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (mask_0))) != mask_0)));
}

fn isFinite1_0( x_1 : f32) -> bool
{
    return (((bitcast<u32>((x_1))) & (u32(2139095040)))) != u32(2139095040);
}

fn cnEnFactor_0( en_i_0 : f32,  en_j_0 : f32,  chargeLaw_0 : u32) -> f32
{
    if(chargeLaw_0 == u32(3))
    {
        return 1.0f;
    }
    var d_0 : f32 = abs(en_i_0 - en_j_0) + 19.08856964111328125f;
    return 4.10450983047485352f * exp(- d_0 * d_0 / 254.555328369140625f);
}

fn portableErf_0( x_2 : f32) -> f32
{
    var a_0 : f32 = abs(x_2);
    if(a_0 == 0.0f)
    {
        return 0.0f;
    }
    var t_0 : f32 = 1.0f / (1.0f + 0.32759109139442444f * a_0);
    var res_0 : f32 = 1.0f - t_0 * (0.25482958555221558f + t_0 * (-0.2844967246055603f + t_0 * (1.42141377925872803f + t_0 * (-1.45315206050872803f + t_0 * 1.06140542030334473f)))) * exp(- a_0 * a_0);
    var _S5 : f32;
    if(x_2 < 0.0f)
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
        var a_2 : vec2<f32> = partial_hi_0[lane_0].gi_1.xy;
        var b_1 : vec2<f32> = partial_hi_0[lane_0 + stride_0].gi_1.xy;
        var acc_0 : D4Sum1_0;
        acc_0.hi_0 = a_2.x;
        acc_0.lo_0 = a_2.y;
        acc_0 = d4_add1_0(d4_add1_0(acc_0, b_1.x, compensated_1, zero_2), b_1.y, compensated_1, zero_2);
        partial_hi_0[lane_0].gi_1 = vec4<f32>(acc_0.hi_0, acc_0.lo_0, 0.0f, 0.0f);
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
            var rc_0 : f32 = meta_i_0.x + meta_j_0.x;
            cn_sum_0 = d4_add1_0(cn_sum_0, 0.5f * cnEnFactor_0(meta_i_0.y, meta_j_0.y, _S8) * (1.0f + portableErf_0(-7.5f * (sqrt(r2_0) - rc_0) / rc_0)), compensated_2, zero_3);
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
        a_3.descriptor_0 = vec4<f32>(total_0.x + total_0.y, chg_i_0, meta_i_0.z, 0.0f);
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
    var atm_cap_0 : u32 = params_0.flags_0.y;
    var _S15 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_1 : u32 = _S15.x;
    var _S16 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_1 : u32 = _S16.x;
    var _S17 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_vecs_0), 16);
    var vecs_len_0 : u32 = _S17.x;
    var _S18 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_meta_0), 4);
    var _S19 : u32 = n_2 * atm_cap_0;
    return ((((((((((((((u32(n_2 == u32(0)) | (u32(atm_images_0 == u32(0))))) | (u32(atm_cap_0 == u32(0))))) | (u32(atm_images_0 > all_images_1)))) | (u32(n_2 > atoms_len_1)))) | (u32(all_images_1 > ((meta_len_1 - min(n_2, meta_len_1)) / u32(2)))))) | (u32(_S19 > vecs_len_0)))) | (u32((n_2 + _S19) > (_S18.x))))) != u32(0);
}

var<workgroup> wg_count_0 : atomic<u32>;

@compute
@workgroup_size(64, 1, 1)
fn d4_periodic_atm_neighbors_main(@builtin(workgroup_id) gid_1 : vec3<u32>, @builtin(local_invocation_id) tid_1 : vec3<u32>)
{
    var _S20 : bool = invalidAtmNbrDims_0();
    if(_S20)
    {
        if((tid_1.x) == u32(0))
        {
            var _S21 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var n_3 : u32 = params_0.counts0_0.x;
    var atm_images_1 : u32 = params_0.images_0.z;
    var atm_cap_1 : u32 = params_0.flags_0.y;
    var i_1 : u32 = gid_1.x + gid_1.y * params_0.flags_0.w;
    if(i_1 >= n_3)
    {
        return;
    }
    var lane_2 : u32 = tid_1.x;
    var _S22 : bool = lane_2 == u32(0);
    if(_S22)
    {
        atomicStore(&(wg_count_0), u32(0));
    }
    workgroupBarrier();
    var _S23 : vec3<f32> = atoms_0[i_1].position_0.xyz;
    var _S24 : f32 = params_0.cutoffs_0.z * params_0.cutoffs_0.z;
    var _S25 : u32 = n_3 * atm_images_1;
    var _S26 : u32 = i_1 * atm_cap_1;
    var site_1 : u32 = lane_2;
    for(;;)
    {
        if(site_1 < _S25)
        {
        }
        else
        {
            break;
        }
        var t_2 : u32 = site_1 / n_3;
        var j_1 : u32 = site_1 - t_2 * n_3;
        var _S27 : bool;
        if(j_1 == i_1)
        {
            _S27 = t_2 == u32(0);
        }
        else
        {
            _S27 = false;
        }
        if(_S27)
        {
            site_1 = site_1 + u32(64);
            continue;
        }
        var rij_0 : vec3<f32> = _S23 - atoms_0[j_1].position_0.xyz - metadata_0[n_3 + t_2].xyz;
        var r2_1 : f32 = dot(rij_0, rij_0);
        if(!isFinite1_0(r2_1))
        {
            var _S28 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            site_1 = site_1 + u32(64);
            continue;
        }
        var _S29 : bool;
        if(r2_1 > _S24)
        {
            _S29 = true;
        }
        else
        {
            _S29 = r2_1 < 0.00009999999747379f;
        }
        if(_S29)
        {
            site_1 = site_1 + u32(64);
            continue;
        }
        var slot_0 : u32 = atomicAdd(&(wg_count_0), u32(1));
        if(slot_0 < atm_cap_1)
        {
            var out_idx_0 : u32 = _S26 + slot_0;
            atm_nbr_vecs_0[out_idx_0] = vec4<f32>(rij_0, r2_1);
            atm_nbr_meta_0[n_3 + out_idx_0] = j_1;
        }
        site_1 = site_1 + u32(64);
    }
    workgroupBarrier();
    if(_S22)
    {
        var final_count_0 : u32 = atomicLoad(&(wg_count_0));
        atm_nbr_meta_0[i_1] = final_count_0;
        if(final_count_0 > atm_cap_1)
        {
            var _S30 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
        }
    }
    return;
}

fn invalidPairAtmDims_0() -> bool
{
    var n_4 : u32 = params_0.counts0_0.x;
    var pair_images_0 : u32 = params_0.images_0.y;
    var all_images_2 : u32 = params_0.images_0.w;
    var c6_mode_0 : u32 = params_0.flags_0.x;
    var atm_cap_2 : u32 = params_0.flags_0.y;
    var atm_enabled_0 : u32 = (u32((params_0.atm_0.z) != 0.0f) & (u32((params_0.images_0.z) > u32(0))));
    var _S31 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_2 : u32 = _S31.x;
    var _S32 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_2 : u32 = _S32.x;
    var _S33 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 16);
    var factors_len_0 : u32 = _S33.x;
    var _S34 : vec2<u32> = vec2<u32>(arrayLength(&direct_0), 128);
    var direct_len_0 : u32 = _S34.x;
    var _S35 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_vecs_0), 16);
    var vecs_len_1 : u32 = _S35.x;
    var _S36 : vec2<u32> = vec2<u32>(arrayLength(&atm_nbr_meta_0), 4);
    var nbr_meta_len_0 : u32 = _S36.x;
    var planes_0 : u32;
    if(c6_mode_0 == u32(1))
    {
        planes_0 = u32(2);
    }
    else
    {
        planes_0 = u32(1);
    }
    var _S37 : u32 = max(n_4, u32(1));
    var _S38 : u32 = n_4 * atm_cap_2;
    var bad_atm_0 : u32 = (atm_enabled_0 & (((((u32(atm_cap_2 == u32(0)) | (u32(_S38 > vecs_len_1)))) | (u32((n_4 + _S38) > nbr_meta_len_0))))));
    var _S39 : u32 = (((((((((u32(n_4 == u32(0)) | (((u32(c6_mode_0 != u32(1)) & (u32(c6_mode_0 != u32(2)))))))) | (u32(pair_images_0 == u32(0))))) | (u32(pair_images_0 > all_images_2)))) | (u32(n_4 > atoms_len_2)))) | (u32(n_4 > (direct_len_0 / u32(2)))));
    var _S40 : u32 = factors_len_0 / planes_0;
    var _S41 : u32 = _S40 / _S37;
    return ((((((_S39 | (u32(n_4 > _S41)))) | (u32(all_images_2 > ((meta_len_2 - min(n_4, meta_len_2)) / u32(2)))))) | (bad_atm_0))) != u32(0);
}

fn zeroOwned_0() -> Owned_0
{
    var z_0 : Owned_0;
    var _S42 : vec4<f32> = vec4<f32>(0.0f);
    z_0.gi_1 = _S42;
    z_0.extra_0 = _S42;
    z_0.sigma0_1 = _S42;
    z_0.sigma1_1 = _S42;
    z_0.sigma2_1 = _S42;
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
    var _S43 : Owned_0 = zeroOwned_0();
    e_0.hi_1 = _S43;
    e_0.lo_1 = _S43;
    return e_0;
}

fn screenedDistance_0( r_0 : f32,  rdamp_0 : f32) -> vec2<f32>
{
    var arg_0 : f32 = - params_0.atm_0.x * (r_0 - params_0.atm_0.y * rdamp_0);
    var offset_0 : f32 = params_0.pair_0.z * rdamp_0 + params_0.pair_0.w;
    return vec2<f32>(r_0 + offset_0 * (0.5f * (1.0f + portableErf_0(arg_0))), 1.0f + offset_0 * (- params_0.atm_0.x / 1.7724539041519165f * exp(- arg_0 * arg_0)));
}

fn switchValue_0( r_1 : f32,  cutoff_0 : f32,  width_0 : f32) -> vec2<f32>
{
    if(r_1 > cutoff_0)
    {
        return vec2<f32>(0.0f, 0.0f);
    }
    var _S44 : bool;
    if(width_0 == 0.0f)
    {
        _S44 = true;
    }
    else
    {
        _S44 = r_1 <= (cutoff_0 - width_0);
    }
    if(_S44)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var x_3 : f32 = (cutoff_0 - r_1) / width_0;
    var x2_0 : f32 = x_3 * x_3;
    var _S45 : f32 = 1.0f - x_3;
    return vec2<f32>(x2_0 * x_3 * (10.0f + x_3 * (-15.0f + 6.0f * x_3)), -30.0f * x2_0 * _S45 * _S45 / width_0);
}

fn pairKernel_0( r_2 : f32,  rdamp_1 : f32,  r2_2 : f32,  bad_0 : ptr<function, bool>) -> vec2<f32>
{
    (*bad_0) = false;
    var rrij_0 : f32 = rdamp_1 * rdamp_1;
    var value_2 : f32;
    var radial_0 : f32;
    if((params_0.cutoffs_0.w) == 1.0f)
    {
        var d_1 : vec2<f32> = screenedDistance_0(r_2, rdamp_1);
        var _S46 : f32 = d_1.x;
        if(_S46 <= 0.0f)
        {
            (*bad_0) = true;
            return vec2<f32>(0.0f, 0.0f);
        }
        var inv_0 : f32 = 1.0f / _S46;
        var inv2_0 : f32 = inv_0 * inv_0;
        var inv6_0 : f32 = inv2_0 * inv2_0 * inv2_0;
        var inv8_0 : f32 = inv6_0 * inv2_0;
        var _S47 : f32 = d_1.y * inv_0 * (-6.0f * params_0.pair_0.x * inv6_0 - 8.0f * params_0.pair_0.y * rrij_0 * inv8_0);
        value_2 = params_0.pair_0.x * inv6_0 + params_0.pair_0.y * rrij_0 * inv8_0;
        radial_0 = _S47;
    }
    else
    {
        var r0_0 : f32 = params_0.pair_0.z * rdamp_1 + params_0.pair_0.w;
        var r02_0 : f32 = r0_0 * r0_0;
        var r6_0 : f32 = r2_2 * r2_2 * r2_2;
        var r06_0 : f32 = r02_0 * r02_0 * r02_0;
        var t6_0 : f32 = 1.0f / (r6_0 + r06_0);
        var t8_0 : f32 = 1.0f / (r6_0 * r2_2 + r06_0 * r02_0);
        var _S48 : f32 = -6.0f * params_0.pair_0.x * r2_2 * r2_2 * r_2 * t6_0 * t6_0 - 8.0f * params_0.pair_0.y * rrij_0 * r6_0 * r_2 * t8_0 * t8_0;
        value_2 = params_0.pair_0.x * t6_0 + params_0.pair_0.y * rrij_0 * t8_0;
        radial_0 = _S48;
    }
    if((params_0.widths_0.x) > 0.0f)
    {
        var sw_0 : vec2<f32> = switchValue_0(r_2, params_0.cutoffs_0.y, params_0.widths_0.x);
        var _S49 : f32 = sw_0.x;
        return vec2<f32>(value_2 * _S49, radial_0 * _S49 + value_2 * sw_0.y);
    }
    return vec2<f32>(value_2, radial_0);
}

struct D4Sum4_0
{
     hi_2 : vec4<f32>,
     lo_2 : vec4<f32>,
};

fn D4Sum4_x24init_0( hi_3 : vec4<f32>,  lo_3 : vec4<f32>) -> D4Sum4_0
{
    var _S50 : D4Sum4_0;
    _S50.hi_2 = hi_3;
    _S50.lo_2 = lo_3;
    return _S50;
}

fn d4_round4_0( value_3 : vec4<f32>,  zero_4 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_3))) ^ (vec4<u32>(zero_4, zero_4, zero_4, zero_4))))));
}

fn d4_add4_0( a_4 : D4Sum4_0,  value_4 : vec4<f32>,  compensated_3 : bool,  zero_5 : u32) -> D4Sum4_0
{
    var out_1 : D4Sum4_0;
    if(!compensated_3)
    {
        out_1.hi_2 = a_4.hi_2 + value_4;
        out_1.lo_2 = vec4<f32>(0.0f);
        return out_1;
    }
    var b_2 : vec4<f32> = d4_round4_0(value_4, zero_5);
    var s_1 : vec4<f32> = d4_round4_0(a_4.hi_2 + b_2, zero_5);
    var order_1 : vec4<bool> = (abs(a_4.hi_2)) >= (abs(b_2));
    var residual_1 : vec4<f32> = d4_round4_0(d4_round4_0(select(b_2, a_4.hi_2, order_1) - s_1, zero_5) + select(a_4.hi_2, b_2, order_1), zero_5);
    out_1.hi_2 = s_1;
    out_1.lo_2 = d4_round4_0(a_4.lo_2 + residual_1, zero_5);
    return out_1;
}

fn accumulateOwned_0( a_5 : Expansion_0,  b_3 : Owned_0,  compensated_4 : bool,  computeSigma_0 : bool,  zero_6 : u32) -> Expansion_0
{
    var p0_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_5.hi_1.gi_1, a_5.lo_1.gi_1), b_3.gi_1, compensated_4, zero_6);
    var p1_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_5.hi_1.extra_0, a_5.lo_1.extra_0), b_3.extra_0, compensated_4, zero_6);
    var out_2 : Expansion_0;
    out_2.hi_1.gi_1 = p0_0.hi_2;
    out_2.lo_1.gi_1 = p0_0.lo_2;
    out_2.hi_1.extra_0 = p1_0.hi_2;
    out_2.lo_1.extra_0 = p1_0.lo_2;
    if(computeSigma_0)
    {
        var p2_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_5.hi_1.sigma0_1, a_5.lo_1.sigma0_1), b_3.sigma0_1, compensated_4, zero_6);
        var p3_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_5.hi_1.sigma1_1, a_5.lo_1.sigma1_1), b_3.sigma1_1, compensated_4, zero_6);
        var p4_0 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_5.hi_1.sigma2_1, a_5.lo_1.sigma2_1), b_3.sigma2_1, compensated_4, zero_6);
        out_2.hi_1.sigma0_1 = p2_0.hi_2;
        out_2.lo_1.sigma0_1 = p2_0.lo_2;
        out_2.hi_1.sigma1_1 = p3_0.hi_2;
        out_2.lo_1.sigma1_1 = p3_0.lo_2;
        out_2.hi_1.sigma2_1 = p4_0.hi_2;
        out_2.lo_1.sigma2_1 = p4_0.lo_2;
    }
    else
    {
        var _S51 : vec4<f32> = vec4<f32>(0.0f);
        out_2.hi_1.sigma0_1 = _S51;
        out_2.lo_1.sigma0_1 = _S51;
        out_2.hi_1.sigma1_1 = _S51;
        out_2.lo_1.sigma1_1 = _S51;
        out_2.hi_1.sigma2_1 = _S51;
        out_2.lo_1.sigma2_1 = _S51;
    }
    return out_2;
}

var<workgroup> partial_lo_0 : array<Owned_0, i32(64)>;

fn Expansion_x24init_0( hi_4 : Owned_0,  lo_4 : Owned_0) -> Expansion_0
{
    var _S52 : Expansion_0;
    _S52.hi_1 = hi_4;
    _S52.lo_1 = lo_4;
    return _S52;
}

fn reduceOwnedStep_0( lane_3 : u32,  stride_1 : u32,  compensated_5 : bool,  computeSigma_1 : bool,  zero_7 : u32)
{
    if(lane_3 < stride_1)
    {
        var _S53 : u32 = lane_3 + stride_1;
        var total_1 : Expansion_0 = accumulateOwned_0(accumulateOwned_0(Expansion_x24init_0(partial_hi_0[lane_3], partial_lo_0[lane_3]), partial_hi_0[_S53], compensated_5, computeSigma_1, zero_7), partial_lo_0[_S53], compensated_5, computeSigma_1, zero_7);
        partial_hi_0[lane_3] = total_1.hi_1;
        partial_lo_0[lane_3] = total_1.lo_1;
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
    var r_3 : Response_0;
    r_3.gi_0 = v_1.gi_1;
    r_3.gj_0 = vec4<f32>(0.0f, 0.0f, 0.0f, v_1.extra_0.x);
    r_3.gk_0 = vec4<f32>(0.0f, 0.0f, 0.0f, v_1.extra_0.y);
    r_3.sigma0_0 = v_1.sigma0_1;
    r_3.sigma1_0 = v_1.sigma1_1;
    r_3.sigma2_0 = v_1.sigma2_1;
    r_3.cn_0 = vec4<f32>(v_1.extra_0.z, 0.0f, 0.0f, 0.0f);
    r_3.q_0 = vec4<f32>(v_1.extra_0.w, 0.0f, 0.0f, 0.0f);
    return r_3;
}

fn storeDirect_0( index_0 : u32,  v_2 : Response_0)
{
    var _S54 : bool;
    if(isFinite4_0(v_2.gi_0))
    {
        _S54 = isFinite4_0(v_2.gj_0);
    }
    else
    {
        _S54 = false;
    }
    if(_S54)
    {
        _S54 = isFinite4_0(v_2.gk_0);
    }
    else
    {
        _S54 = false;
    }
    if(_S54)
    {
        _S54 = isFinite4_0(v_2.sigma0_0);
    }
    else
    {
        _S54 = false;
    }
    if(_S54)
    {
        _S54 = isFinite4_0(v_2.sigma1_0);
    }
    else
    {
        _S54 = false;
    }
    if(_S54)
    {
        _S54 = isFinite4_0(v_2.sigma2_0);
    }
    else
    {
        _S54 = false;
    }
    if(_S54)
    {
        _S54 = isFinite4_0(v_2.cn_0);
    }
    else
    {
        _S54 = false;
    }
    if(_S54)
    {
        _S54 = isFinite4_0(v_2.q_0);
    }
    else
    {
        _S54 = false;
    }
    if(!_S54)
    {
        var _S55 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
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
    var _S56 : bool;
    var _S57 : bool;
    var log_damping_0 : vec3<f32>;
    var _S58 : bool = invalidPairAtmDims_0();
    if(_S58)
    {
        if((tid_2.x) == u32(0))
        {
            var _S59 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var n_5 : u32 = params_0.counts0_0.x;
    var pair_images_1 : u32 = params_0.images_0.y;
    var atm_images_2 : u32 = params_0.images_0.z;
    var c6_mode_1 : u32 = params_0.flags_0.x;
    var atm_cap_3 : u32 = params_0.flags_0.y;
    var computeSigma_2 : bool = (params_0.flags_0.z) != u32(0);
    var compensated_6 : bool = (params_0.counts0_0.z) != u32(0);
    var zero_8 : u32 = params_0.counts0_0.w;
    var atm_enabled_1 : bool;
    if((params_0.atm_0.z) != 0.0f)
    {
        atm_enabled_1 = atm_images_2 > u32(0);
    }
    else
    {
        atm_enabled_1 = false;
    }
    var i_2 : u32 = gid_2.x + gid_2.y * params_0.flags_0.w;
    if(i_2 >= n_5)
    {
        return;
    }
    var lane_4 : u32 = tid_2.x;
    var ai_0 : Atom_std430_0 = atoms_0[i_2];
    var valid_i_1 : bool;
    if(isFinite4_0(atoms_0[i_2].position_0))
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
    var _S60 : bool;
    if(!valid_i_1)
    {
        _S60 = lane_4 == u32(0);
    }
    else
    {
        _S60 = false;
    }
    if(_S60)
    {
        var _S61 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    var _S62 : Expansion_0 = zeroExpansion_0();
    var sum_0 : Expansion_0;
    if(valid_i_1)
    {
        var _S63 : vec3<f32> = ai_0.position_0.xyz;
        var _S64 : f32 = ai_0.descriptor_0.z;
        var _S65 : f32 = params_0.cutoffs_0.y * params_0.cutoffs_0.y;
        var _S66 : u32 = n_5 * pair_images_1;
        sum_0 = _S62;
        var site_2 : u32 = lane_4;
        for(;;)
        {
            if(site_2 < _S66)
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
                valid_i_1 = t_3 == u32(0);
            }
            else
            {
                valid_i_1 = false;
            }
            if(valid_i_1)
            {
                site_2 = site_2 + u32(64);
                continue;
            }
            var rij_1 : vec3<f32> = _S63 - atoms_0[j_2].position_0.xyz - metadata_0[n_5 + t_3].xyz;
            var a_6 : f32 = dot(rij_1, rij_1);
            if(!isFinite1_0(a_6))
            {
                var _S67 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                site_2 = site_2 + u32(64);
                continue;
            }
            if(a_6 > _S65)
            {
                _S60 = true;
            }
            else
            {
                _S60 = a_6 < 0.00009999999747379f;
            }
            if(_S60)
            {
                site_2 = site_2 + u32(64);
                continue;
            }
            var desc_j_0 : vec4<f32> = atoms_0[j_2].descriptor_0;
            if(!isFinite4_0(atoms_0[j_2].descriptor_0))
            {
                _S56 = true;
            }
            else
            {
                _S56 = (desc_j_0.z) <= 0.0f;
            }
            if(_S56)
            {
                var _S68 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                site_2 = site_2 + u32(64);
                continue;
            }
            var cij_0 : vec4<f32> = factors_0[i_2 * n_5 + j_2];
            if(!isFinite4_0(cij_0))
            {
                _S57 = true;
            }
            else
            {
                _S57 = (cij_0.x) < 0.0f;
            }
            if(_S57)
            {
                var _S69 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                site_2 = site_2 + u32(64);
                continue;
            }
            var dij_0 : f32 = sqrt(a_6);
            var rdij_0 : f32 = sqrt(3.0f * _S64 * desc_j_0.z);
            var bad_1 : bool = false;
            var kernel_0 : vec2<f32> = pairKernel_0(dij_0, rdij_0, a_6, &(bad_1));
            if(bad_1)
            {
                var _S70 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                site_2 = site_2 + u32(64);
                continue;
            }
            var _S71 : f32 = cij_0.x;
            var g_0 : vec3<f32> = vec3<f32>((- _S71 * (kernel_0.y / dij_0))) * rij_1;
            var _S72 : f32 = kernel_0.x;
            var e_half_0 : f32 = -0.5f * _S71 * _S72;
            var contrib_0 : Owned_0;
            if(i_2 != j_2)
            {
                log_damping_0 = g_0;
            }
            else
            {
                log_damping_0 = vec3<f32>(0.0f);
            }
            contrib_0.gi_1 = vec4<f32>(log_damping_0, e_half_0);
            var _S73 : f32 = - _S72;
            contrib_0.extra_0 = vec4<f32>(e_half_0, 0.0f, _S73 * cij_0.y, _S73 * cij_0.w);
            if(computeSigma_2)
            {
                contrib_0.sigma0_1 = vec4<f32>(vec3<f32>((0.5f * g_0.x)) * rij_1, 0.0f);
                contrib_0.sigma1_1 = vec4<f32>(vec3<f32>((0.5f * g_0.y)) * rij_1, 0.0f);
                contrib_0.sigma2_1 = vec4<f32>(vec3<f32>((0.5f * g_0.z)) * rij_1, 0.0f);
            }
            else
            {
                var _S74 : vec4<f32> = vec4<f32>(0.0f);
                contrib_0.sigma0_1 = _S74;
                contrib_0.sigma1_1 = _S74;
                contrib_0.sigma2_1 = _S74;
            }
            sum_0 = accumulateOwned_0(sum_0, contrib_0, compensated_6, computeSigma_2, zero_8);
            site_2 = site_2 + u32(64);
        }
        if(atm_enabled_1)
        {
            var _S75 : u32 = min(atm_nbr_meta_0[i_2], atm_cap_3);
            if(c6_mode_1 == u32(1))
            {
                site_2 = n_5 * n_5;
            }
            else
            {
                site_2 = u32(0);
            }
            var _S76 : bool = c6_mode_1 == u32(2);
            var atm_cutoff_0 : f32 = params_0.cutoffs_0.z;
            var _S77 : f32 = atm_cutoff_0 * atm_cutoff_0;
            var _S78 : f32 = params_0.widths_0.y;
            var _S79 : bool = (params_0.cutoffs_0.w) == 1.0f;
            var _S80 : f32 = params_0.atm_0.z;
            var atm_alp_0 : f32 = params_0.atm_0.w;
            var _S81 : f32 = atm_alp_0 * 0.3333333432674408f;
            var _S82 : f32 = params_0.pair_0.z;
            var _S83 : f32 = params_0.pair_0.w;
            var _S84 : u32 = i_2 * atm_cap_3;
            var m1_0 : u32 = lane_4;
            for(;;)
            {
                if(m1_0 < _S75)
                {
                }
                else
                {
                    break;
                }
                var _S85 : vec3<f32> = atm_nbr_vecs_0[_S84 + m1_0].xyz;
                var a_7 : f32 = atm_nbr_vecs_0[_S84 + m1_0].w;
                var _S86 : u32 = n_5 + _S84;
                var j_3 : u32 = atm_nbr_meta_0[_S86 + m1_0];
                var r4r2_j_0 : f32 = atoms_0[atm_nbr_meta_0[_S86 + m1_0]].descriptor_0.z;
                if(!isFinite1_0(r4r2_j_0))
                {
                    atm_enabled_1 = true;
                }
                else
                {
                    atm_enabled_1 = r4r2_j_0 <= 0.0f;
                }
                if(atm_enabled_1)
                {
                    var _S87 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                    m1_0 = m1_0 + u32(64);
                    continue;
                }
                var _S88 : u32 = site_2 + i_2 * n_5;
                var cij_1 : vec4<f32> = factors_0[_S88 + j_3];
                if(!isFinite4_0(cij_1))
                {
                    valid_i_1 = true;
                }
                else
                {
                    valid_i_1 = (cij_1.x) < 0.0f;
                }
                if(valid_i_1)
                {
                    var _S89 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                    m1_0 = m1_0 + u32(64);
                    continue;
                }
                var _S90 : f32 = cij_1.x;
                if(_S90 == 0.0f)
                {
                    m1_0 = m1_0 + u32(64);
                    continue;
                }
                var dij_1 : f32 = sqrt(a_7);
                var _S91 : f32 = 3.0f * _S64;
                var rdij_1 : f32 = sqrt(_S91 * r4r2_j_0);
                var _S92 : f32 = sqrt(_S90);
                var inv_cij_0 : f32 = 1.0f / _S90;
                var _S93 : f32 = cij_1.y * inv_cij_0;
                var _S94 : f32;
                if(_S76)
                {
                    _S94 = cij_1.w * inv_cij_0;
                }
                else
                {
                    _S94 = 0.0f;
                }
                var _S95 : f32 = _S82 * rdij_1 + _S83;
                var edge_ij_0 : f32;
                var deriv_ij_0 : f32;
                if(_S79)
                {
                    var d_ij_0 : vec2<f32> = screenedDistance_0(dij_1, rdij_1);
                    var _S96 : f32 = d_ij_0.x;
                    if(_S96 <= 0.0f)
                    {
                        var _S97 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                        m1_0 = m1_0 + u32(64);
                        continue;
                    }
                    var ratio_ij_0 : f32 = dij_1 / _S96;
                    var _S98 : f32 = 3.0f * (1.0f - dij_1 * d_ij_0.y / _S96);
                    edge_ij_0 = ratio_ij_0 * ratio_ij_0 * ratio_ij_0;
                    deriv_ij_0 = _S98;
                }
                else
                {
                    edge_ij_0 = 0.0f;
                    deriv_ij_0 = 0.0f;
                }
                var _S99 : bool = _S78 > 0.0f;
                var _S100 : vec2<f32>;
                if(_S99)
                {
                    _S100 = switchValue_0(dij_1, atm_cutoff_0, _S78);
                }
                else
                {
                    _S100 = vec2<f32>(1.0f, 0.0f);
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
                    var rik_0 : vec3<f32> = atm_nbr_vecs_0[_S84 + m2_0].xyz;
                    var b_4 : f32 = atm_nbr_vecs_0[_S84 + m2_0].w;
                    var rjk_0 : vec3<f32> = rik_0 - _S85;
                    var c_0 : f32 = dot(rjk_0, rjk_0);
                    if(!isFinite1_0(c_0))
                    {
                        var _S101 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    if(c_0 > _S77)
                    {
                        _S60 = true;
                    }
                    else
                    {
                        _S60 = c_0 < 0.00009999999747379f;
                    }
                    if(_S60)
                    {
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var k_0 : u32 = atm_nbr_meta_0[_S86 + m2_0];
                    var cik_0 : vec4<f32> = factors_0[_S88 + atm_nbr_meta_0[_S86 + m2_0]];
                    var cjk_0 : vec4<f32> = factors_0[site_2 + j_3 * n_5 + atm_nbr_meta_0[_S86 + m2_0]];
                    if(!isFinite4_0(cik_0))
                    {
                        _S56 = true;
                    }
                    else
                    {
                        _S56 = !isFinite4_0(cjk_0);
                    }
                    if(_S56)
                    {
                        _S57 = true;
                    }
                    else
                    {
                        _S57 = (cik_0.x) < 0.0f;
                    }
                    var _S102 : bool;
                    if(_S57)
                    {
                        _S102 = true;
                    }
                    else
                    {
                        _S102 = (cjk_0.x) < 0.0f;
                    }
                    if(_S102)
                    {
                        var _S103 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var _S104 : f32 = cik_0.x;
                    var _S105 : bool;
                    if(_S104 == 0.0f)
                    {
                        _S105 = true;
                    }
                    else
                    {
                        _S105 = (cjk_0.x) == 0.0f;
                    }
                    if(_S105)
                    {
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var r4r2_k_0 : f32 = atoms_0[k_0].descriptor_0.z;
                    var _S106 : bool;
                    if(!isFinite1_0(r4r2_k_0))
                    {
                        _S106 = true;
                    }
                    else
                    {
                        _S106 = r4r2_k_0 <= 0.0f;
                    }
                    if(_S106)
                    {
                        var _S107 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        m2_0 = m2_0 + u32(1);
                        continue;
                    }
                    var dik_0 : f32 = sqrt(b_4);
                    var djk_0 : f32 = sqrt(c_0);
                    var rdik_0 : f32 = sqrt(_S91 * r4r2_k_0);
                    var rdjk_0 : f32 = sqrt(3.0f * r4r2_j_0 * r4r2_k_0);
                    var abc_0 : f32 = a_7 * b_4 * c_0;
                    var rprod_0 : f32 = sqrt(abc_0);
                    var inv3_0 : f32 = 1.0f / (abc_0 * rprod_0);
                    var inv5_0 : f32 = inv3_0 / abc_0;
                    var x_4 : f32 = a_7 + c_0 - b_4;
                    var y_0 : f32 = a_7 - c_0 + b_4;
                    var z_1 : f32 = - a_7 + c_0 + b_4;
                    var _S108 : f32 = x_4 * y_0;
                    var xyz_0 : f32 = _S108 * z_1;
                    var angle_0 : f32 = 0.375f * xyz_0 * inv5_0 + inv3_0;
                    var base_la_0 : f32 = 1.875f * xyz_0 * inv5_0 + 3.0f * inv3_0;
                    var _S109 : f32 = y_0 * z_1;
                    var _S110 : f32 = x_4 * z_1;
                    var la_x_0 : f32 = 0.75f * a_7 * (_S109 + _S110 - _S108) * inv5_0 - base_la_0;
                    var la_y_0 : f32 = 0.75f * b_4 * (- y_0 * z_1 + _S110 + _S108) * inv5_0 - base_la_0;
                    var la_z_0 : f32;
                    if(computeSigma_2)
                    {
                        la_z_0 = 0.75f * c_0 * (_S109 - _S110 + _S108) * inv5_0 - base_la_0;
                    }
                    else
                    {
                        la_z_0 = 0.0f;
                    }
                    var damping_0 : f32;
                    if(_S79)
                    {
                        var d_ik_0 : vec2<f32> = screenedDistance_0(dik_0, rdik_0);
                        var d_jk_0 : vec2<f32> = screenedDistance_0(djk_0, rdjk_0);
                        var _S111 : f32 = d_ik_0.x;
                        var _S112 : bool;
                        if(_S111 <= 0.0f)
                        {
                            _S112 = true;
                        }
                        else
                        {
                            _S112 = (d_jk_0.x) <= 0.0f;
                        }
                        if(_S112)
                        {
                            var _S113 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            m2_0 = m2_0 + u32(1);
                            continue;
                        }
                        var ratio_ik_0 : f32 = dik_0 / _S111;
                        var _S114 : f32 = d_jk_0.x;
                        var ratio_jk_0 : f32 = djk_0 / _S114;
                        var damping_1 : f32 = _S80 * edge_ij_0 * (ratio_ik_0 * ratio_ik_0 * ratio_ik_0) * (ratio_jk_0 * ratio_jk_0 * ratio_jk_0);
                        log_damping_0 = vec3<f32>(damping_1) * vec3<f32>(deriv_ij_0, 3.0f * (1.0f - dik_0 * d_ik_0.y / _S111), 3.0f * (1.0f - djk_0 * d_jk_0.y / _S114));
                        damping_0 = damping_1;
                    }
                    else
                    {
                        var power_0 : f32 = pow(_S95 * (_S82 * rdik_0 + _S83) * (_S82 * rdjk_0 + _S83) / rprod_0, _S81);
                        var base_0 : f32 = 1.0f / (1.0f + 6.0f * power_0);
                        var _S115 : f32 = _S80 * base_0;
                        var ld_0 : f32 = 2.0f * _S80 * atm_alp_0 * power_0 * base_0 * base_0;
                        log_damping_0 = vec3<f32>(ld_0, ld_0, ld_0);
                        damping_0 = _S115;
                    }
                    var damping_2 : f32;
                    var log_damping_1 : vec3<f32>;
                    if(_S99)
                    {
                        var sw1_0 : vec2<f32> = switchValue_0(dik_0, atm_cutoff_0, _S78);
                        var sw2_0 : vec2<f32> = switchValue_0(djk_0, atm_cutoff_0, _S78);
                        var _S116 : f32 = _S100.x;
                        var _S117 : f32 = sw1_0.x;
                        var _S118 : f32 = _S116 * _S117;
                        var _S119 : f32 = sw2_0.x;
                        var prod_0 : f32 = _S118 * _S119;
                        var damping_3 : f32 = damping_0 * prod_0;
                        log_damping_1 = log_damping_0 * vec3<f32>(prod_0) + vec3<f32>(damping_0) * vec3<f32>(dij_1, dik_0, djk_0) * vec3<f32>(_S100.y, sw1_0.y, sw2_0.y) * vec3<f32>(_S117 * _S119, _S116 * _S119, _S118);
                        damping_2 = damping_3;
                    }
                    else
                    {
                        log_damping_1 = log_damping_0;
                        damping_2 = damping_0;
                    }
                    var c9_0 : f32 = _S92 * sqrt(_S104) * sqrt(cjk_0.x);
                    var energy_0 : f32 = c9_0 * angle_0 * damping_2;
                    var e_owned_0 : f32 = 0.3333333432674408f * energy_0;
                    var gij_0 : vec3<f32> = vec3<f32>((c9_0 * (la_x_0 * damping_2 + angle_0 * log_damping_1.x) / a_7)) * _S85;
                    var gik_0 : vec3<f32> = vec3<f32>((c9_0 * (la_y_0 * damping_2 + angle_0 * log_damping_1.y) / b_4)) * rik_0;
                    var inv_cik_0 : f32 = 1.0f / _S104;
                    var _S120 : f32 = 0.5f * energy_0;
                    var cn_i_0 : f32 = _S120 * (_S93 + cik_0.y * inv_cik_0);
                    var q_i_0 : f32;
                    if(_S76)
                    {
                        q_i_0 = _S120 * (_S94 + cik_0.w * inv_cik_0);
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
                        var gjk_0 : vec3<f32> = vec3<f32>((c9_0 * (la_z_0 * damping_2 + angle_0 * log_damping_1.z) / c_0)) * rjk_0;
                        var _S121 : vec3<f32> = vec3<f32>(0.3333333432674408f);
                        contrib_1.sigma0_1 = vec4<f32>(_S121 * (vec3<f32>(gij_0.x) * _S85 + vec3<f32>(gik_0.x) * rik_0 + vec3<f32>(gjk_0.x) * rjk_0), 0.0f);
                        contrib_1.sigma1_1 = vec4<f32>(_S121 * (vec3<f32>(gij_0.y) * _S85 + vec3<f32>(gik_0.y) * rik_0 + vec3<f32>(gjk_0.y) * rjk_0), 0.0f);
                        contrib_1.sigma2_1 = vec4<f32>(_S121 * (vec3<f32>(gij_0.z) * _S85 + vec3<f32>(gik_0.z) * rik_0 + vec3<f32>(gjk_0.z) * rjk_0), 0.0f);
                    }
                    else
                    {
                        var _S122 : vec4<f32> = vec4<f32>(0.0f);
                        contrib_1.sigma0_1 = _S122;
                        contrib_1.sigma1_1 = _S122;
                        contrib_1.sigma2_1 = _S122;
                    }
                    sum_1 = accumulateOwned_0(sum_1, contrib_1, compensated_6, computeSigma_2, zero_8);
                    m2_0 = m2_0 + u32(1);
                }
                sum_0 = sum_1;
                m1_0 = m1_0 + u32(64);
            }
        }
    }
    else
    {
        sum_0 = _S62;
    }
    partial_hi_0[lane_4] = sum_0.hi_1;
    partial_lo_0[lane_4] = sum_0.lo_1;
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
        storeDirect_0(n_5 + i_2, expandOwned_0(partial_lo_0[i32(0)]));
    }
    return;
}

fn invalidCnChainDims_0() -> bool
{
    var n_6 : u32 = params_0.counts0_0.x;
    var cn_images_2 : u32 = params_0.images_0.x;
    var all_images_3 : u32 = params_0.images_0.w;
    var _S123 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    var atoms_len_3 : u32 = _S123.x;
    var _S124 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    var pos_len_1 : u32 = _S124.x;
    var _S125 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    var meta_len_3 : u32 = _S125.x;
    var _S126 : vec2<u32> = vec2<u32>(arrayLength(&direct_0), 128);
    var direct_len_1 : u32 = _S126.x;
    var _S127 : vec2<u32> = vec2<u32>(arrayLength(&result_0), 128);
    return ((((((((((((((((u32(n_6 == u32(0)) | (u32(cn_images_2 == u32(0))))) | (u32(cn_images_2 > all_images_3)))) | (u32(n_6 > atoms_len_3)))) | (u32(n_6 > pos_len_1)))) | (u32(n_6 > meta_len_3)))) | (u32(n_6 > (direct_len_1 / u32(2)))))) | (u32((n_6 + u32(1)) > (_S127.x / u32(2)))))) | (u32(all_images_3 > ((meta_len_3 - min(n_6, meta_len_3)) / u32(2)))))) != u32(0);
}

fn accumulateChain_0( a_8 : Expansion_0,  b_5 : Owned_0,  compensated_7 : bool,  computeSigma_3 : bool,  zero_9 : u32) -> Expansion_0
{
    var p0_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_8.hi_1.gi_1, a_8.lo_1.gi_1), b_5.gi_1, compensated_7, zero_9);
    var out_3 : Expansion_0;
    out_3.hi_1.gi_1 = p0_1.hi_2;
    out_3.lo_1.gi_1 = p0_1.lo_2;
    var _S128 : vec4<f32> = vec4<f32>(0.0f);
    out_3.hi_1.extra_0 = _S128;
    out_3.lo_1.extra_0 = _S128;
    if(computeSigma_3)
    {
        var p2_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_8.hi_1.sigma0_1, a_8.lo_1.sigma0_1), b_5.sigma0_1, compensated_7, zero_9);
        var p3_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_8.hi_1.sigma1_1, a_8.lo_1.sigma1_1), b_5.sigma1_1, compensated_7, zero_9);
        var p4_1 : D4Sum4_0 = d4_add4_0(D4Sum4_x24init_0(a_8.hi_1.sigma2_1, a_8.lo_1.sigma2_1), b_5.sigma2_1, compensated_7, zero_9);
        out_3.hi_1.sigma0_1 = p2_1.hi_2;
        out_3.lo_1.sigma0_1 = p2_1.lo_2;
        out_3.hi_1.sigma1_1 = p3_1.hi_2;
        out_3.lo_1.sigma1_1 = p3_1.lo_2;
        out_3.hi_1.sigma2_1 = p4_1.hi_2;
        out_3.lo_1.sigma2_1 = p4_1.lo_2;
    }
    else
    {
        out_3.hi_1.sigma0_1 = _S128;
        out_3.lo_1.sigma0_1 = _S128;
        out_3.hi_1.sigma1_1 = _S128;
        out_3.lo_1.sigma1_1 = _S128;
        out_3.hi_1.sigma2_1 = _S128;
        out_3.lo_1.sigma2_1 = _S128;
    }
    return out_3;
}

fn reduceChainStep_0( lane_5 : u32,  stride_2 : u32,  compensated_8 : bool,  computeSigma_4 : bool,  zero_10 : u32)
{
    if(lane_5 < stride_2)
    {
        var _S129 : u32 = lane_5 + stride_2;
        var total_2 : Expansion_0 = accumulateChain_0(accumulateChain_0(Expansion_x24init_0(partial_hi_0[lane_5], partial_lo_0[lane_5]), partial_hi_0[_S129], compensated_8, computeSigma_4, zero_10), partial_lo_0[_S129], compensated_8, computeSigma_4, zero_10);
        partial_hi_0[lane_5] = total_2.hi_1;
        partial_lo_0[lane_5] = total_2.lo_1;
    }
    workgroupBarrier();
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn d4_periodic_cn_chain_main(@builtin(workgroup_id) gid_3 : vec3<u32>, @builtin(local_invocation_id) tid_3 : vec3<u32>)
{
    var _S130 : bool = invalidCnChainDims_0();
    if(_S130)
    {
        if((tid_3.x) == u32(0))
        {
            var _S131 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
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
    var _S132 : u32 = params_0.counts0_0.y;
    var compensated_9 : bool = (params_0.counts0_0.z) != u32(0);
    var zero_11 : u32 = params_0.counts0_0.w;
    var computeSigma_5 : bool = (params_0.flags_0.z) != u32(0);
    var _S133 : f32 = params_0.cutoffs_0.x * params_0.cutoffs_0.x;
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
    l_0.gi_0 = direct_0[n_7 + i_3].gi_0;
    l_0.gj_0 = direct_0[n_7 + i_3].gj_0;
    l_0.gk_0 = direct_0[n_7 + i_3].gk_0;
    l_0.sigma0_0 = direct_0[n_7 + i_3].sigma0_0;
    l_0.sigma1_0 = direct_0[n_7 + i_3].sigma1_0;
    l_0.sigma2_0 = direct_0[n_7 + i_3].sigma2_0;
    l_0.cn_0 = direct_0[n_7 + i_3].cn_0;
    l_0.q_0 = direct_0[n_7 + i_3].q_0;
    var _S134 : f32 = h_0.cn_0.x + l_0.cn_0.x;
    var _S135 : vec3<f32> = positions_0[i_3].xyz;
    var _S136 : vec2<f32> = metadata_0[i_3].xy;
    var _S137 : u32 = n_7 * cn_images_3;
    var delta_0 : Expansion_0 = zeroExpansion_0();
    var site_3 : u32 = lane_6;
    for(;;)
    {
        if(site_3 < _S137)
        {
        }
        else
        {
            break;
        }
        var t_4 : u32 = site_3 / n_7;
        var j_4 : u32 = site_3 - t_4 * n_7;
        var _S138 : bool;
        if(j_4 == i_3)
        {
            _S138 = t_4 == u32(0);
        }
        else
        {
            _S138 = false;
        }
        if(_S138)
        {
            site_3 = site_3 + u32(64);
            continue;
        }
        var v_3 : vec3<f32> = _S135 - positions_0[j_4].xyz - metadata_0[n_7 + t_4].xyz;
        var r2_3 : f32 = dot(v_3, v_3);
        var _S139 : bool;
        if(r2_3 < 0.00009999999747379f)
        {
            _S139 = true;
        }
        else
        {
            _S139 = r2_3 > _S133;
        }
        if(_S139)
        {
            site_3 = site_3 + u32(64);
            continue;
        }
        var r_4 : f32 = sqrt(r2_3);
        var meta_j_1 : vec2<f32> = metadata_0[j_4].xy;
        var rc_1 : f32 = _S136.x + meta_j_1.x;
        var arg_1 : f32 = -7.5f * (r_4 - rc_1) / rc_1;
        var grad_0 : vec3<f32> = vec3<f32>(((_S134 + (direct_0[j_4].cn_0.x + direct_0[n_7 + j_4].cn_0.x)) * (- cnEnFactor_0(_S136.y, meta_j_1.y, _S132) * 7.5f / (rc_1 * 1.7724539041519165f) * exp(- arg_1 * arg_1) / r_4))) * v_3;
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
    partial_lo_0[lane_6] = delta_0.lo_1;
    workgroupBarrier();
    reduceChainStep_0(lane_6, u32(32), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(16), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(8), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(4), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(2), compensated_9, computeSigma_5, zero_11);
    reduceChainStep_0(lane_6, u32(1), compensated_9, computeSigma_5, zero_11);
    if(lane_6 == u32(0))
    {
        var g_1 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.gi_0, l_0.gi_0), partial_hi_0[i32(0)].gi_1, compensated_9, zero_11), partial_lo_0[i32(0)].gi_1, compensated_9, zero_11);
        h_0.gi_0 = g_1.hi_2;
        l_0.gi_0 = g_1.lo_2;
        if(computeSigma_5)
        {
            var s0_0 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.sigma0_0, l_0.sigma0_0), partial_hi_0[i32(0)].sigma0_1, compensated_9, zero_11), partial_lo_0[i32(0)].sigma0_1, compensated_9, zero_11);
            var s1_0 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.sigma1_0, l_0.sigma1_0), partial_hi_0[i32(0)].sigma1_1, compensated_9, zero_11), partial_lo_0[i32(0)].sigma1_1, compensated_9, zero_11);
            var s2_0 : D4Sum4_0 = d4_add4_0(d4_add4_0(D4Sum4_x24init_0(h_0.sigma2_0, l_0.sigma2_0), partial_hi_0[i32(0)].sigma2_1, compensated_9, zero_11), partial_lo_0[i32(0)].sigma2_1, compensated_9, zero_11);
            h_0.sigma0_0 = s0_0.hi_2;
            l_0.sigma0_0 = s0_0.lo_2;
            h_0.sigma1_0 = s1_0.hi_2;
            l_0.sigma1_0 = s1_0.lo_2;
            h_0.sigma2_0 = s2_0.hi_2;
            l_0.sigma2_0 = s2_0.lo_2;
        }
        else
        {
            var _S140 : vec4<f32> = vec4<f32>(0.0f);
            h_0.sigma0_0 = _S140;
            l_0.sigma0_0 = _S140;
            h_0.sigma1_0 = _S140;
            l_0.sigma1_0 = _S140;
            h_0.sigma2_0 = _S140;
            l_0.sigma2_0 = _S140;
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

