// Generated from Slang source `gxtb_resident_mulliken_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct SeedParams_std140_0
{
    @align(16) atoms_0 : u32,
    @align(4) eeqbc_0 : u32,
    @align(8) magnetic_0 : u32,
    @align(4) reserved_0 : u32,
};

@binding(9) @group(0) var<uniform> seed_0 : SeedParams_std140_0;
@binding(10) @group(0) var<storage, read> eeq_states_0 : array<vec4<f32>>;

@binding(12) @group(0) var<storage, read> moments_0 : array<f32>;

struct AtomMullikenState_std430_0
{
    @align(16) charge_magnet_0 : vec4<f32>,
    @align(16) dipole_charge_0 : vec4<f32>,
    @align(16) dipole_magnet_0 : vec4<f32>,
    @align(16) quadrupole_charge0_0 : vec4<f32>,
    @align(16) quadrupole_charge1_0 : vec4<f32>,
    @align(16) quadrupole_magnet0_0 : vec4<f32>,
    @align(16) quadrupole_magnet1_0 : vec4<f32>,
};

@binding(8) @group(0) var<storage, read_write> atom_state_0 : array<AtomMullikenState_std430_0>;

@binding(11) @group(0) var<storage, read> laws_0 : array<vec4<u32>>;

@binding(6) @group(0) var<storage, read> reference_atom_0 : array<f32>;

@binding(5) @group(0) var<storage, read> reference_shell_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> shell_state_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> integrals_0 : array<array<f32, i32(10)>>;

struct MullikenParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) atom_count_0 : u32,
    @align(4) nspin_0 : u32,
    @align(16) rounding_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : MullikenParams_std140_0;
@binding(4) @group(0) var<storage, read> ao_owners_0 : array<vec2<u32>>;

@binding(1) @group(0) var<storage, read> density0_0 : array<f32>;

@binding(2) @group(0) var<storage, read> density1_0 : array<f32>;

struct AtomMullikenState_0
{
     charge_magnet_0 : vec4<f32>,
     dipole_charge_0 : vec4<f32>,
     dipole_magnet_0 : vec4<f32>,
     quadrupole_charge0_0 : vec4<f32>,
     quadrupole_charge1_0 : vec4<f32>,
     quadrupole_magnet0_0 : vec4<f32>,
     quadrupole_magnet1_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_molecular_seed_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S1 : u32 = gid_0.x;
    if(_S1 >= (seed_0.atoms_0))
    {
        return;
    }
    var _S2 : f32 = select(0.0f, eeq_states_0[u32(4) * _S1 + u32(2)].z, (seed_0.eeqbc_0) != u32(0));
    var _S3 : f32 = select(0.0f, - moments_0[_S1], (seed_0.magnetic_0) != u32(0));
    var _S4 : vec4<f32> = vec4<f32>(0.0f);
    var state_0 : AtomMullikenState_0;
    state_0.charge_magnet_0 = _S4;
    state_0.dipole_charge_0 = _S4;
    state_0.dipole_magnet_0 = _S4;
    state_0.quadrupole_charge0_0 = _S4;
    state_0.quadrupole_charge1_0 = _S4;
    state_0.quadrupole_magnet0_0 = _S4;
    state_0.quadrupole_magnet1_0 = _S4;
    state_0.charge_magnet_0 = vec4<f32>(_S2, _S3, 0.0f, 0.0f);
    atom_state_0[_S1].charge_magnet_0 = state_0.charge_magnet_0;
    atom_state_0[_S1].dipole_charge_0 = state_0.dipole_charge_0;
    atom_state_0[_S1].dipole_magnet_0 = state_0.dipole_magnet_0;
    atom_state_0[_S1].quadrupole_charge0_0 = state_0.quadrupole_charge0_0;
    atom_state_0[_S1].quadrupole_charge1_0 = state_0.quadrupole_charge1_0;
    atom_state_0[_S1].quadrupole_magnet0_0 = state_0.quadrupole_magnet0_0;
    atom_state_0[_S1].quadrupole_magnet1_0 = state_0.quadrupole_magnet1_0;
    var _S5 : vec2<u32> = laws_0[u32(2) * _S1].xy;
    var _S6 : f32 = reference_atom_0[_S1];
    var k_0 : u32 = u32(0);
    for(;;)
    {
        if(k_0 < (_S5.y))
        {
        }
        else
        {
            break;
        }
        var _S7 : u32 = _S5.x + k_0;
        var weight_0 : f32;
        if(_S6 != 0.0f)
        {
            weight_0 = reference_shell_0[_S7] / _S6;
        }
        else
        {
            weight_0 = 0.0f;
        }
        shell_state_0[_S7] = vec4<f32>(vec2<f32>(weight_0) * state_0.charge_magnet_0.xy, 0.0f, 0.0f);
        k_0 = k_0 + u32(1);
    }
    return;
}

fn integrals_length_0() -> u32
{
    var _S8 : vec2<u32> = vec2<u32>(arrayLength(&integrals_0), 40);
    return _S8.x;
}

fn tile_start_0( row_0 : u32,  col_0 : u32,  side_0 : u32) -> u32
{
    var _S9 : u32 = ((row_0 >> (u32(4)))) * side_0 + ((col_0 >> (u32(4))));
    return (bitcast<u32>((integrals_0[u32(1) + _S9 / u32(10)][_S9 % u32(10)])));
}

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.rounding_0.x))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S10 : f32 = rounded_0(a_0 + b_0);
    var _S11 : f32 = rounded_0(_S10 - a_0);
    return vec2<f32>(_S10, rounded_0(rounded_0(a_0 - rounded_0(_S10 - _S11)) + rounded_0(b_0 - _S11)));
}

fn add_ds_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S12 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S12.x, rounded_0(rounded_0(_S12.y + a_1.y) + b_1.y));
}

fn add_product_0( sum_0 : vec2<f32>,  p_0 : f32,  s_0 : f32) -> vec2<f32>
{
    var _S13 : f32 = rounded_0(p_0 * s_0);
    return add_ds_0(sum_0, vec2<f32>(_S13, fma(p_0, s_0, - _S13)));
}

fn spin_product_0( sum_1 : vec4<f32>,  p0_0 : f32,  p1_0 : f32,  value_1 : f32) -> vec4<f32>
{
    var second_0 : vec2<f32> = sum_1.zw;
    var second_1 : vec2<f32>;
    if((params_0.nspin_0) == u32(2))
    {
        second_1 = add_product_0(second_0, p1_0, value_1);
    }
    else
    {
        second_1 = second_0;
    }
    return vec4<f32>(add_product_0(sum_1.xy, p0_0, value_1), second_1);
}

var<workgroup> work_0 : array<vec4<f32>, i32(640)>;

fn merge_spin_0( a_2 : vec4<f32>,  b_2 : vec4<f32>) -> vec4<f32>
{
    return vec4<f32>(add_ds_0(a_2.xy, b_2.xy), add_ds_0(a_2.zw, b_2.zw));
}

fn moment_0( channel_0 : u32) -> vec2<f32>
{
    var _S14 : vec2<f32> = work_0[channel_0 * u32(64)].xy;
    var _S15 : vec2<f32> = work_0[channel_0 * u32(64)].zw;
    var _S16 : vec2<f32> = add_ds_0(_S14, _S15);
    var _S17 : vec2<f32> = add_ds_0((vec2<f32>(0) - _S14), _S15);
    return vec2<f32>(- (_S16.x + _S16.y), select(0.0f, _S17.x + _S17.y, (params_0.nspin_0) == u32(2)));
}

fn fortran_quadrupole_0( q0_0 : vec4<f32>,  q1_0 : vec2<f32>,  _S18 : ptr<function, array<vec4<f32>, i32(2)>>)
{
    var _S19 : vec4<f32> = vec4<f32>(q1_0.x, q1_0.y, 0.0f, 0.0f);
    (*_S18)[i32(0)] = vec4<f32>(q0_0.x, q0_0.y, q0_0.w, q0_0.z);
    (*_S18)[i32(1)] = _S19;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_resident_mulliken_indexed_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var c_0 : u32;
    var _S20 : u32 = group_0.x;
    var _S21 : bool = (integrals_length_0()) == (params_0.n_0 * params_0.n_0);
    var _S22 : u32 = select((bitcast<u32>((integrals_0[i32(0)][i32(0)]))), u32(0), _S21);
    var _S23 : vec2<u32> = ao_owners_0[_S20];
    var _S24 : vec2<u32> = ao_owners_0[_S20 + u32(1)];
    var slot_0 : u32;
    var nu_0 : u32;
    var has_tile_0 : bool;
    if(_S20 < (params_0.shell_count_0))
    {
        var _S25 : u32 = _S23.x;
        var population_0 : vec4<f32> = vec4<f32>(0.0f);
        slot_0 = _S25;
        for(;;)
        {
            if(slot_0 < (_S24.x))
            {
            }
            else
            {
                break;
            }
            var _S26 : u32 = ao_owners_0[slot_0].x;
            nu_0 = lane_0;
            for(;;)
            {
                if(nu_0 < (params_0.n_0))
                {
                }
                else
                {
                    break;
                }
                var _S27 : u32 = _S26 * params_0.n_0 + nu_0;
                var value_2 : f32;
                if(_S21)
                {
                    value_2 = integrals_0[nu_0 * params_0.n_0 + _S26][i32(0)];
                }
                else
                {
                    var _S28 : u32 = tile_start_0(nu_0, _S26, _S22);
                    if(_S28 != u32(0))
                    {
                        value_2 = integrals_0[_S28 + ((nu_0 & (u32(15)))) * u32(16) + ((_S26 & (u32(15))))][i32(0)];
                    }
                    else
                    {
                        value_2 = 0.0f;
                    }
                }
                var _S29 : bool = value_2 != 0.0f;
                var _S30 : f32 = select(0.0f, density0_0[_S27], _S29);
                if(_S29)
                {
                    has_tile_0 = (params_0.nspin_0) == u32(2);
                }
                else
                {
                    has_tile_0 = false;
                }
                var _S31 : vec4<f32> = spin_product_0(population_0, _S30, select(0.0f, density1_0[_S27], has_tile_0), value_2);
                var nu_1 : u32 = nu_0 + u32(64);
                population_0 = _S31;
                nu_0 = nu_1;
            }
            slot_0 = slot_0 + u32(1);
        }
        work_0[lane_0] = population_0;
        workgroupBarrier();
        nu_0 = u32(32);
        for(;;)
        {
            if(nu_0 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(lane_0 < nu_0)
            {
                work_0[lane_0] = merge_spin_0(work_0[lane_0], work_0[lane_0 + nu_0]);
            }
            workgroupBarrier();
            nu_0 = nu_0 / u32(2);
        }
        if(lane_0 == u32(0))
        {
            var _S32 : vec2<f32> = work_0[i32(0)].xy;
            var _S33 : vec2<f32> = work_0[i32(0)].zw;
            var _S34 : vec2<f32> = add_ds_0(vec2<f32>(reference_shell_0[_S20], 0.0f), (vec2<f32>(0) - add_ds_0(_S32, _S33)));
            var _S35 : vec2<f32> = add_ds_0((vec2<f32>(0) - _S32), _S33);
            shell_state_0[_S20] = vec4<f32>(_S34.x + _S34.y, select(0.0f, _S35.x + _S35.y, (params_0.nspin_0) == u32(2)), 0.0f, 0.0f);
        }
    }
    workgroupBarrier();
    if(_S20 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S36 : vec4<f32> = vec4<f32>(0.0f);
    var sums_0 : array<vec4<f32>, i32(10)>;
    sums_0[i32(0)] = _S36;
    sums_0[i32(1)] = _S36;
    sums_0[i32(2)] = _S36;
    sums_0[i32(3)] = _S36;
    sums_0[i32(4)] = _S36;
    sums_0[i32(5)] = _S36;
    sums_0[i32(6)] = _S36;
    sums_0[i32(7)] = _S36;
    sums_0[i32(8)] = _S36;
    sums_0[i32(9)] = _S36;
    slot_0 = _S23.y;
    for(;;)
    {
        if(slot_0 < (_S24.y))
        {
        }
        else
        {
            break;
        }
        var _S37 : u32 = ao_owners_0[slot_0].y;
        nu_0 = lane_0;
        for(;;)
        {
            if(nu_0 < (params_0.n_0))
            {
            }
            else
            {
                break;
            }
            var values_0 : array<f32, i32(10)>;
            if(_S21)
            {
                var _S38 : array<f32, i32(10)> = integrals_0[nu_0 * params_0.n_0 + _S37];
                has_tile_0 = true;
                values_0 = _S38;
            }
            else
            {
                var _S39 : u32 = tile_start_0(nu_0, _S37, _S22);
                var _S40 : bool = _S39 == u32(0);
                if(_S40)
                {
                    values_0[i32(0)] = 0.0f;
                    values_0[i32(1)] = 0.0f;
                    values_0[i32(2)] = 0.0f;
                    values_0[i32(3)] = 0.0f;
                    values_0[i32(4)] = 0.0f;
                    values_0[i32(5)] = 0.0f;
                    values_0[i32(6)] = 0.0f;
                    values_0[i32(7)] = 0.0f;
                    values_0[i32(8)] = 0.0f;
                    values_0[i32(9)] = 0.0f;
                }
                else
                {
                    values_0 = integrals_0[_S39 + ((nu_0 & (u32(15)))) * u32(16) + ((_S37 & (u32(15))))];
                }
                has_tile_0 = !_S40;
            }
            var _S41 : f32 = select(0.0f, density0_0[_S37 * params_0.n_0 + nu_0], has_tile_0);
            var _S42 : bool;
            if(has_tile_0)
            {
                _S42 = (params_0.nspin_0) == u32(2);
            }
            else
            {
                _S42 = false;
            }
            var _S43 : f32 = select(0.0f, density1_0[_S37 * params_0.n_0 + nu_0], _S42);
            c_0 = u32(0);
            for(;;)
            {
                if(c_0 < u32(10))
                {
                }
                else
                {
                    break;
                }
                sums_0[c_0] = spin_product_0(sums_0[c_0], _S41, _S43, values_0[c_0]);
                c_0 = c_0 + u32(1);
            }
            nu_0 = nu_0 + u32(64);
        }
        slot_0 = slot_0 + u32(1);
    }
    nu_0 = u32(0);
    for(;;)
    {
        if(nu_0 < u32(10))
        {
        }
        else
        {
            break;
        }
        work_0[nu_0 * u32(64) + lane_0] = sums_0[nu_0];
        nu_0 = nu_0 + u32(1);
    }
    workgroupBarrier();
    c_0 = u32(32);
    for(;;)
    {
        if(c_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < c_0)
        {
            nu_0 = u32(0);
            for(;;)
            {
                if(nu_0 < u32(10))
                {
                }
                else
                {
                    break;
                }
                var _S44 : u32 = nu_0 * u32(64) + lane_0;
                work_0[_S44] = merge_spin_0(work_0[_S44], work_0[_S44 + c_0]);
                nu_0 = nu_0 + u32(1);
            }
        }
        workgroupBarrier();
        c_0 = c_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var _S45 : vec2<f32> = work_0[i32(0)].xy;
        var _S46 : vec2<f32> = work_0[i32(0)].zw;
        var _S47 : vec2<f32> = add_ds_0(vec2<f32>(reference_atom_0[_S20], 0.0f), (vec2<f32>(0) - add_ds_0(_S45, _S46)));
        var _S48 : vec2<f32> = add_ds_0((vec2<f32>(0) - _S45), _S46);
        var out_value_0 : AtomMullikenState_0;
        out_value_0.charge_magnet_0 = _S36;
        out_value_0.dipole_charge_0 = _S36;
        out_value_0.dipole_magnet_0 = _S36;
        out_value_0.quadrupole_charge0_0 = _S36;
        out_value_0.quadrupole_charge1_0 = _S36;
        out_value_0.quadrupole_magnet0_0 = _S36;
        out_value_0.quadrupole_magnet1_0 = _S36;
        out_value_0.charge_magnet_0 = vec4<f32>(_S47.x + _S47.y, select(0.0f, _S48.x + _S48.y, (params_0.nspin_0) == u32(2)), 0.0f, 0.0f);
        var qc0_0 : vec4<f32> = _S36;
        var _S49 : vec2<f32> = vec2<f32>(0.0f);
        var qc1_0 : vec2<f32> = _S49;
        var qm0_0 : vec4<f32> = _S36;
        var qm1_0 : vec2<f32> = _S49;
        nu_0 = u32(1);
        for(;;)
        {
            if(nu_0 < u32(10))
            {
            }
            else
            {
                break;
            }
            var _S50 : vec2<f32> = moment_0(nu_0);
            if(nu_0 < u32(4))
            {
                var _S51 : u32 = nu_0 - u32(1);
                out_value_0.dipole_charge_0[_S51] = _S50.x;
                out_value_0.dipole_magnet_0[_S51] = _S50.y;
            }
            else
            {
                if(nu_0 < u32(8))
                {
                    var _S52 : u32 = nu_0 - u32(4);
                    qc0_0[_S52] = _S50.x;
                    qm0_0[_S52] = _S50.y;
                }
                else
                {
                    var _S53 : u32 = nu_0 - u32(8);
                    qc1_0[_S53] = _S50.x;
                    qm1_0[_S53] = _S50.y;
                }
            }
            nu_0 = nu_0 + u32(1);
        }
        var _S54 : array<vec4<f32>, i32(2)>;
        fortran_quadrupole_0(qc0_0, qc1_0, &(_S54));
        var _S55 : array<vec4<f32>, i32(2)>;
        fortran_quadrupole_0(qm0_0, qm1_0, &(_S55));
        out_value_0.quadrupole_charge0_0 = _S54[i32(0)];
        out_value_0.quadrupole_charge1_0 = _S54[i32(1)];
        out_value_0.quadrupole_magnet0_0 = _S55[i32(0)];
        out_value_0.quadrupole_magnet1_0 = _S55[i32(1)];
        atom_state_0[_S20].charge_magnet_0 = out_value_0.charge_magnet_0;
        atom_state_0[_S20].dipole_charge_0 = out_value_0.dipole_charge_0;
        atom_state_0[_S20].dipole_magnet_0 = out_value_0.dipole_magnet_0;
        atom_state_0[_S20].quadrupole_charge0_0 = out_value_0.quadrupole_charge0_0;
        atom_state_0[_S20].quadrupole_charge1_0 = out_value_0.quadrupole_charge1_0;
        atom_state_0[_S20].quadrupole_magnet0_0 = out_value_0.quadrupole_magnet0_0;
        atom_state_0[_S20].quadrupole_magnet1_0 = out_value_0.quadrupole_magnet1_0;
    }
    return;
}
