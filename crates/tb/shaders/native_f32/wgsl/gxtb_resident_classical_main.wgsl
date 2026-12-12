// Generated from Slang source `gxtb_resident_classical_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ClassicalParams_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) damping_0 : vec4<f32>,
    @align(16) screening_0 : vec4<f32>,
    @align(16) cutoff_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : ClassicalParams_std140_0;
@binding(3) @group(0) var<storage, read> increments_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> atoms_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read_write> atom_words_0 : array<u32>;

@binding(2) @group(0) var<storage, read> c6_0 : array<f32>;

@binding(5) @group(0) var<storage, read> electronic_energy_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read_write> final_energy_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read> periodic_records_0 : array<vec4<f32>>;

var<workgroup> neighbor_scan_0 : array<u32, i32(64)>;

struct AtmFactors_0
{
     angular_0 : f32,
     damping_1 : f32,
     c9_0 : f32,
     accepted_0 : u32,
};

fn AtmFactors_x24init_0( angular_1 : f32,  damping_2 : f32,  c9_1 : f32,  accepted_1 : u32) -> AtmFactors_0
{
    var _S1 : AtmFactors_0;
    _S1.angular_0 = angular_1;
    _S1.damping_1 = damping_2;
    _S1.c9_0 = c9_1;
    _S1.accepted_0 = accepted_1;
    return _S1;
}

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S2 : f32 = abs(value_0);
    if(_S2 == 0.0f)
    {
        return 0.0f;
    }
    var _S3 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S2);
    var _S4 : f32 = 1.0f - _S3 * (0.25482958555221558f + _S3 * (-0.2844967246055603f + _S3 * (1.42141377925872803f + _S3 * (-1.45315206050872803f + _S3 * 1.06140542030334473f)))) * exp(- _S2 * _S2);
    return select(- _S4, _S4, value_0 >= 0.0f);
}

fn screened_edge_0( distance_0 : f32,  reference_0 : f32) -> f32
{
    var _S5 : f32 = distance_0 / (distance_0 + (params_0.damping_0.z * reference_0 + params_0.damping_0.w) * (0.5f * (1.0f + portable_erf_0(- params_0.screening_0.x * (distance_0 - params_0.screening_0.y * reference_0)))));
    return _S5 * _S5 * _S5;
}

fn cutoff_switch_0( distance_1 : f32) -> f32
{
    var _S6 : f32 = params_0.cutoff_0.y;
    var _S7 : bool;
    if(_S6 == 0.0f)
    {
        _S7 = true;
    }
    else
    {
        _S7 = distance_1 <= (params_0.cutoff_0.x - _S6);
    }
    if(_S7)
    {
        return 1.0f;
    }
    if(distance_1 >= (params_0.cutoff_0.x))
    {
        return 0.0f;
    }
    var _S8 : f32 = (params_0.cutoff_0.x - distance_1) / _S6;
    return _S8 * _S8 * _S8 * (10.0f + _S8 * (-15.0f + 6.0f * _S8));
}

fn atm_triangle_factors_0( atom_0 : u32,  j_0 : u32,  k_0 : u32) -> AtmFactors_0
{
    var _S9 : u32 = params_0.counts_0.x;
    var _S10 : u32 = max(atom_0, max(j_0, k_0));
    var _S11 : u32 = min(atom_0, min(j_0, k_0));
    var _S12 : u32 = atom_0 + j_0 + k_0 - _S10 - _S11;
    var _S13 : vec3<f32> = atoms_0[_S12].xyz - atoms_0[_S10].xyz;
    var _S14 : vec3<f32> = atoms_0[_S11].xyz - atoms_0[_S10].xyz;
    var _S15 : vec3<f32> = atoms_0[_S11].xyz - atoms_0[_S12].xyz;
    var _S16 : f32 = dot(_S13, _S13);
    var _S17 : f32 = dot(_S14, _S14);
    var _S18 : f32 = dot(_S15, _S15);
    var _S19 : bool;
    if((min(_S16, min(_S17, _S18))) < 2.22044604925031308e-16f)
    {
        _S19 = true;
    }
    else
    {
        _S19 = (max(_S16, max(_S17, _S18))) > (params_0.damping_0.x);
    }
    if(_S19)
    {
        return AtmFactors_x24init_0(0.0f, 0.0f, 0.0f, u32(0));
    }
    var _S20 : f32 = sqrt(3.0f * atoms_0[_S12].w * atoms_0[_S10].w);
    var _S21 : f32 = sqrt(3.0f * atoms_0[_S11].w * atoms_0[_S10].w);
    var _S22 : f32 = sqrt(3.0f * atoms_0[_S11].w * atoms_0[_S12].w);
    var _S23 : f32 = _S16 * _S17 * _S18;
    var _S24 : f32 = sqrt(_S23);
    var _S25 : f32 = _S23 * _S24;
    var _S26 : f32 = _S25 * _S23;
    var damping_3 : f32;
    if((params_0.screening_0.w) != 0.0f)
    {
        damping_3 = params_0.damping_0.y * screened_edge_0(sqrt(_S16), _S20) * screened_edge_0(sqrt(_S17), _S21) * screened_edge_0(sqrt(_S18), _S22);
    }
    else
    {
        damping_3 = params_0.damping_0.y / (1.0f + 6.0f * pow((params_0.damping_0.z * _S20 + params_0.damping_0.w) * (params_0.damping_0.z * _S21 + params_0.damping_0.w) * (params_0.damping_0.z * _S22 + params_0.damping_0.w) / _S24, params_0.screening_0.z));
    }
    var _S27 : u32 = _S11 * _S9;
    return AtmFactors_x24init_0(0.375f * (_S16 + _S18 - _S17) * (_S16 - _S18 + _S17) * (- _S16 + _S18 + _S17) / _S26 + 1.0f / _S25, damping_3 * (cutoff_switch_0(sqrt(_S16)) * cutoff_switch_0(sqrt(_S17)) * cutoff_switch_0(sqrt(_S18))), sqrt(abs(c6_0[_S12 * _S9 + _S10] * c6_0[_S27 + _S10] * c6_0[_S27 + _S12])), u32(1));
}

var<workgroup> triangle_angular_0 : array<f32, i32(64)>;

var<workgroup> triangle_damping_0 : array<f32, i32(64)>;

var<workgroup> triangle_c9_0 : array<f32, i32(64)>;

var<workgroup> triangle_accepted_0 : array<u32, i32(64)>;

fn rounded_0( value_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_1))) ^ ((params_0.counts_0.y))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S28 : f32 = rounded_0(a_0 + b_0);
    var _S29 : f32 = rounded_0(_S28 - a_0);
    return vec2<f32>(_S28, rounded_0(rounded_0(a_0 - rounded_0(_S28 - _S29)) + rounded_0(b_0 - _S29)));
}

fn add_ds_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S30 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S30.x, rounded_0(rounded_0(_S30.y + a_1.y) + b_1.y));
}

fn store_atom_energy_0( atom_1 : u32,  value_2 : vec2<f32>)
{
    var _S31 : vec2<u32> = (bitcast<vec2<u32>>((value_2)));
    var _S32 : u32 = u32(2) * atom_1;
    atom_words_0[_S32] = _S31.x;
    atom_words_0[_S32 + u32(1)] = _S31.y;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_resident_classical_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var present_0 : u32;
    var offset_0 : u32;
    var _S33 : u32 = group_0.x;
    var _S34 : u32 = local_0.x;
    var _S35 : u32 = params_0.counts_0.x;
    if(_S33 >= _S35)
    {
        return;
    }
    var _S36 : vec2<f32> = increments_0[_S33];
    var _S37 : bool;
    if(_S35 >= u32(3))
    {
        _S37 = (params_0.damping_0.y) != 0.0f;
    }
    else
    {
        _S37 = false;
    }
    var energy_0 : vec2<f32>;
    if(_S37)
    {
        var _S38 : u32 = u32(2) * _S35 + _S33 * _S35;
        var _S39 : f32 = params_0.damping_0.x * 1.00000095367431641f;
        var base_0 : u32 = u32(0);
        var degree_0 : u32 = u32(0);
        for(;;)
        {
            if(base_0 < _S35)
            {
            }
            else
            {
                break;
            }
            var _S40 : u32 = base_0 + _S34;
            if(_S40 < _S35)
            {
                _S37 = _S40 != _S33;
            }
            else
            {
                _S37 = false;
            }
            if(_S37)
            {
                var _S41 : vec3<f32> = atoms_0[min(_S33, _S40)].xyz - atoms_0[max(_S33, _S40)].xyz;
                if(!((dot(_S41, _S41)) > _S39))
                {
                    present_0 = u32(1);
                }
                else
                {
                    present_0 = u32(0);
                }
            }
            else
            {
                present_0 = u32(0);
            }
            neighbor_scan_0[_S34] = present_0;
            workgroupBarrier();
            offset_0 = u32(1);
            for(;;)
            {
                if(offset_0 < u32(64))
                {
                }
                else
                {
                    break;
                }
                var _S42 : u32 = neighbor_scan_0[_S34];
                var previous_0 : u32;
                if(_S34 >= offset_0)
                {
                    previous_0 = neighbor_scan_0[_S34 - offset_0];
                }
                else
                {
                    previous_0 = u32(0);
                }
                workgroupBarrier();
                neighbor_scan_0[_S34] = _S42 + previous_0;
                workgroupBarrier();
                offset_0 = offset_0 * u32(2);
            }
            var _S43 : u32 = neighbor_scan_0[_S34];
            if(present_0 != u32(0))
            {
                atom_words_0[_S38 + degree_0 + _S43 - u32(1)] = _S40;
            }
            var _S44 : u32 = (workgroupUniformLoad(&(neighbor_scan_0[u32(63)])));
            var degree_1 : u32 = degree_0 + _S44;
            base_0 = base_0 + u32(64);
            degree_0 = degree_1;
        }
        storageBarrier();
        var energy_1 : vec2<f32> = _S36;
        present_0 = u32(1);
        for(;;)
        {
            if(present_0 < degree_0)
            {
            }
            else
            {
                break;
            }
            var _S45 : u32 = atom_words_0[_S38 + present_0];
            var energy_2 : vec2<f32> = energy_1;
            base_0 = u32(0);
            for(;;)
            {
                if(base_0 < present_0)
                {
                }
                else
                {
                    break;
                }
                var _S46 : u32 = base_0 + _S34;
                var _S47 : AtmFactors_0 = AtmFactors_x24init_0(0.0f, 0.0f, 0.0f, u32(0));
                var factors_0 : AtmFactors_0;
                if(_S46 < present_0)
                {
                    factors_0 = atm_triangle_factors_0(_S33, _S45, atom_words_0[_S38 + _S46]);
                }
                else
                {
                    factors_0 = _S47;
                }
                triangle_angular_0[_S34] = factors_0.angular_0;
                triangle_damping_0[_S34] = factors_0.damping_1;
                triangle_c9_0[_S34] = factors_0.c9_0;
                triangle_accepted_0[_S34] = factors_0.accepted_0;
                workgroupBarrier();
                if(_S34 == u32(0))
                {
                    var _S48 : u32 = min(u32(64), present_0 - base_0);
                    energy_0 = energy_2;
                    offset_0 = u32(0);
                    for(;;)
                    {
                        if(offset_0 < _S48)
                        {
                        }
                        else
                        {
                            break;
                        }
                        if((triangle_accepted_0[offset_0]) != u32(0))
                        {
                            energy_0 = add_ds_0(energy_0, vec2<f32>(triangle_angular_0[offset_0] * triangle_damping_0[offset_0] * triangle_c9_0[offset_0] / 3.0f, 0.0f));
                        }
                        offset_0 = offset_0 + u32(1);
                    }
                }
                else
                {
                    energy_0 = energy_2;
                }
                workgroupBarrier();
                var base_1 : u32 = base_0 + u32(64);
                energy_2 = energy_0;
                base_0 = base_1;
            }
            var local_j_0 : u32 = present_0 + u32(1);
            energy_1 = energy_2;
            present_0 = local_j_0;
        }
        energy_0 = energy_1;
    }
    else
    {
        energy_0 = _S36;
    }
    if(_S34 == u32(0))
    {
        store_atom_energy_0(_S33, energy_0);
    }
    return;
}

fn load_atom_energy_0( atom_2 : u32) -> vec2<f32>
{
    var _S49 : u32 = u32(2) * atom_2;
    return (bitcast<vec2<f32>>((vec2<u32>(atom_words_0[_S49], atom_words_0[_S49 + u32(1)]))));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(256)>;

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_final_energy_main(@builtin(local_invocation_id) local_1 : vec3<u32>)
{
    var _S50 : u32 = local_1.x;
    var _S51 : vec2<f32> = vec2<f32>(0.0f);
    var value_3 : vec2<f32>;
    if(_S50 < (params_0.counts_0.x))
    {
        value_3 = load_atom_energy_0(_S50);
    }
    else
    {
        value_3 = _S51;
    }
    var atom_3 : u32 = _S50 + u32(256);
    for(;;)
    {
        if(atom_3 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S52 : vec2<f32> = add_ds_0(value_3, load_atom_energy_0(atom_3));
        var atom_4 : u32 = atom_3 + u32(256);
        value_3 = _S52;
        atom_3 = atom_4;
    }
    partial_0[_S50] = value_3;
    workgroupBarrier();
    var stride_0 : u32 = u32(128);
    for(;;)
    {
        if(stride_0 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S50 < stride_0)
        {
            partial_0[_S50] = add_ds_0(partial_0[_S50], partial_0[_S50 + stride_0]);
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(_S50 == u32(0))
    {
        final_energy_0[i32(0)] = vec4<f32>(partial_0[i32(0)], add_ds_0(partial_0[i32(0)], electronic_energy_0[i32(0)]));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_energy_main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S53 : u32 = params_0.counts_0.x;
    var _S54 : u32 = id_0.x;
    if(_S54 >= _S53)
    {
        return;
    }
    store_atom_energy_0(_S54, add_ds_0(increments_0[_S54], vec2<f32>(periodic_records_0[u32(8) * _S54 + u32(2)].w, periodic_records_0[u32(8) * (_S53 + _S54) + u32(2)].w)));
    return;
}
