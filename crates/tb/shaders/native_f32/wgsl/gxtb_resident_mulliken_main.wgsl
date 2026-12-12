// Generated from Slang source `gxtb_resident_mulliken_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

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

@binding(5) @group(0) var<storage, read> reference_shell_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> shell_state_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read> reference_atom_0 : array<f32>;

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

fn integrals_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&integrals_0), 40);
    return _S1.x;
}

var<workgroup> owner_min_0 : atomic<u32>;

var<workgroup> owner_max_0 : atomic<u32>;

fn tile_start_0( row_0 : u32,  col_0 : u32,  side_0 : u32) -> u32
{
    var _S2 : u32 = ((row_0 >> (u32(4)))) * side_0 + ((col_0 >> (u32(4))));
    return (bitcast<u32>((integrals_0[u32(1) + _S2 / u32(10)][_S2 % u32(10)])));
}

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.rounding_0.x))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S3 : f32 = rounded_0(a_0 + b_0);
    var _S4 : f32 = rounded_0(_S3 - a_0);
    return vec2<f32>(_S3, rounded_0(rounded_0(a_0 - rounded_0(_S3 - _S4)) + rounded_0(b_0 - _S4)));
}

fn add_ds_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S5 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S5.x, rounded_0(rounded_0(_S5.y + a_1.y) + b_1.y));
}

fn add_product_0( sum_0 : vec2<f32>,  p_0 : f32,  s_0 : f32) -> vec2<f32>
{
    var _S6 : f32 = rounded_0(p_0 * s_0);
    return add_ds_0(sum_0, vec2<f32>(_S6, fma(p_0, s_0, - _S6)));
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
    var _S7 : vec2<f32> = work_0[channel_0 * u32(64)].xy;
    var _S8 : vec2<f32> = work_0[channel_0 * u32(64)].zw;
    var _S9 : vec2<f32> = add_ds_0(_S7, _S8);
    var _S10 : vec2<f32> = add_ds_0((vec2<f32>(0) - _S7), _S8);
    return vec2<f32>(- (_S9.x + _S9.y), select(0.0f, _S10.x + _S10.y, (params_0.nspin_0) == u32(2)));
}

fn fortran_quadrupole_0( q0_0 : vec4<f32>,  q1_0 : vec2<f32>,  _S11 : ptr<function, array<vec4<f32>, i32(2)>>)
{
    var _S12 : vec4<f32> = vec4<f32>(q1_0.x, q1_0.y, 0.0f, 0.0f);
    (*_S11)[i32(0)] = vec4<f32>(q0_0.x, q0_0.y, q0_0.w, q0_0.z);
    (*_S11)[i32(1)] = _S12;
    return;
}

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
fn gxtb_resident_mulliken_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var c_0 : u32;
    var _S13 : u32 = group_0.x;
    var _S14 : bool = (integrals_length_0()) == (params_0.n_0 * params_0.n_0);
    var _S15 : u32 = select((bitcast<u32>((integrals_0[i32(0)][i32(0)]))), u32(0), _S14);
    var atom_min_0 : u32;
    var atom_max_0 : u32;
    var mu_0 : u32;
    var nu_0 : u32;
    var has_tile_0 : bool;
    if(_S13 < (params_0.shell_count_0))
    {
        var _S16 : bool = lane_0 == u32(0);
        if(_S16)
        {
            atomicStore(&(owner_min_0), params_0.n_0);
            atomicStore(&(owner_max_0), u32(0));
        }
        workgroupBarrier();
        atom_min_0 = params_0.n_0;
        atom_max_0 = u32(0);
        mu_0 = lane_0;
        for(;;)
        {
            if(mu_0 < (params_0.n_0))
            {
            }
            else
            {
                break;
            }
            if((ao_owners_0[mu_0].x) == _S13)
            {
                var _S17 : u32 = max(atom_max_0, mu_0 + u32(1));
                atom_min_0 = min(atom_min_0, mu_0);
                atom_max_0 = _S17;
            }
            mu_0 = mu_0 + u32(64);
        }
        if(atom_min_0 < atom_max_0)
        {
            var _S18 : u32 = atomicMin(&(owner_min_0), atom_min_0);
            var _S19 : u32 = atomicMax(&(owner_max_0), atom_max_0);
        }
        workgroupBarrier();
        var _S20 : u32 = atomicLoad(&(owner_min_0));
        var _S21 : u32 = atomicLoad(&(owner_max_0));
        var population_0 : vec4<f32> = vec4<f32>(0.0f);
        mu_0 = _S20;
        for(;;)
        {
            if(mu_0 < _S21)
            {
            }
            else
            {
                break;
            }
            if((ao_owners_0[mu_0].x) != _S13)
            {
                mu_0 = mu_0 + u32(1);
                continue;
            }
            var population_1 : vec4<f32> = population_0;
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
                var _S22 : u32 = mu_0 * params_0.n_0 + nu_0;
                var value_2 : f32;
                if(_S14)
                {
                    value_2 = integrals_0[nu_0 * params_0.n_0 + mu_0][i32(0)];
                }
                else
                {
                    var _S23 : u32 = tile_start_0(nu_0, mu_0, _S15);
                    if(_S23 != u32(0))
                    {
                        value_2 = integrals_0[_S23 + ((nu_0 & (u32(15)))) * u32(16) + ((mu_0 & (u32(15))))][i32(0)];
                    }
                    else
                    {
                        value_2 = 0.0f;
                    }
                }
                var _S24 : bool = value_2 != 0.0f;
                var _S25 : f32 = select(0.0f, density0_0[_S22], _S24);
                if(_S24)
                {
                    has_tile_0 = (params_0.nspin_0) == u32(2);
                }
                else
                {
                    has_tile_0 = false;
                }
                var _S26 : vec4<f32> = spin_product_0(population_1, _S25, select(0.0f, density1_0[_S22], has_tile_0), value_2);
                var nu_1 : u32 = nu_0 + u32(64);
                population_1 = _S26;
                nu_0 = nu_1;
            }
            population_0 = population_1;
            mu_0 = mu_0 + u32(1);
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
        if(_S16)
        {
            var _S27 : vec2<f32> = work_0[i32(0)].xy;
            var _S28 : vec2<f32> = work_0[i32(0)].zw;
            var _S29 : vec2<f32> = add_ds_0(vec2<f32>(reference_shell_0[_S13], 0.0f), (vec2<f32>(0) - add_ds_0(_S27, _S28)));
            var _S30 : vec2<f32> = add_ds_0((vec2<f32>(0) - _S27), _S28);
            shell_state_0[_S13] = vec4<f32>(_S29.x + _S29.y, select(0.0f, _S30.x + _S30.y, (params_0.nspin_0) == u32(2)), 0.0f, 0.0f);
        }
    }
    workgroupBarrier();
    if(_S13 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S31 : bool = lane_0 == u32(0);
    if(_S31)
    {
        atomicStore(&(owner_min_0), params_0.n_0);
        atomicStore(&(owner_max_0), u32(0));
    }
    workgroupBarrier();
    atom_min_0 = params_0.n_0;
    atom_max_0 = u32(0);
    mu_0 = lane_0;
    for(;;)
    {
        if(mu_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        if((ao_owners_0[mu_0].y) == _S13)
        {
            var _S32 : u32 = max(atom_max_0, mu_0 + u32(1));
            atom_min_0 = min(atom_min_0, mu_0);
            atom_max_0 = _S32;
        }
        mu_0 = mu_0 + u32(64);
    }
    if(atom_min_0 < atom_max_0)
    {
        var _S33 : u32 = atomicMin(&(owner_min_0), atom_min_0);
        var _S34 : u32 = atomicMax(&(owner_max_0), atom_max_0);
    }
    workgroupBarrier();
    var _S35 : u32 = atomicLoad(&(owner_min_0));
    var _S36 : u32 = atomicLoad(&(owner_max_0));
    var _S37 : vec4<f32> = vec4<f32>(0.0f);
    var sums_0 : array<vec4<f32>, i32(10)>;
    sums_0[i32(0)] = _S37;
    sums_0[i32(1)] = _S37;
    sums_0[i32(2)] = _S37;
    sums_0[i32(3)] = _S37;
    sums_0[i32(4)] = _S37;
    sums_0[i32(5)] = _S37;
    sums_0[i32(6)] = _S37;
    sums_0[i32(7)] = _S37;
    sums_0[i32(8)] = _S37;
    sums_0[i32(9)] = _S37;
    mu_0 = _S35;
    for(;;)
    {
        if(mu_0 < _S36)
        {
        }
        else
        {
            break;
        }
        if((ao_owners_0[mu_0].y) != _S13)
        {
            mu_0 = mu_0 + u32(1);
            continue;
        }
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
            if(_S14)
            {
                var _S38 : array<f32, i32(10)> = integrals_0[nu_0 * params_0.n_0 + mu_0];
                has_tile_0 = true;
                values_0 = _S38;
            }
            else
            {
                var _S39 : u32 = tile_start_0(nu_0, mu_0, _S15);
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
                    values_0 = integrals_0[_S39 + ((nu_0 & (u32(15)))) * u32(16) + ((mu_0 & (u32(15))))];
                }
                has_tile_0 = !_S40;
            }
            var _S41 : f32 = select(0.0f, density0_0[mu_0 * params_0.n_0 + nu_0], has_tile_0);
            var _S42 : bool;
            if(has_tile_0)
            {
                _S42 = (params_0.nspin_0) == u32(2);
            }
            else
            {
                _S42 = false;
            }
            var _S43 : f32 = select(0.0f, density1_0[mu_0 * params_0.n_0 + nu_0], _S42);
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
        mu_0 = mu_0 + u32(1);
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
    if(_S31)
    {
        var _S45 : vec2<f32> = work_0[i32(0)].xy;
        var _S46 : vec2<f32> = work_0[i32(0)].zw;
        var _S47 : vec2<f32> = add_ds_0(vec2<f32>(reference_atom_0[_S13], 0.0f), (vec2<f32>(0) - add_ds_0(_S45, _S46)));
        var _S48 : vec2<f32> = add_ds_0((vec2<f32>(0) - _S45), _S46);
        var out_value_0 : AtomMullikenState_0;
        out_value_0.charge_magnet_0 = _S37;
        out_value_0.dipole_charge_0 = _S37;
        out_value_0.dipole_magnet_0 = _S37;
        out_value_0.quadrupole_charge0_0 = _S37;
        out_value_0.quadrupole_charge1_0 = _S37;
        out_value_0.quadrupole_magnet0_0 = _S37;
        out_value_0.quadrupole_magnet1_0 = _S37;
        out_value_0.charge_magnet_0 = vec4<f32>(_S47.x + _S47.y, select(0.0f, _S48.x + _S48.y, (params_0.nspin_0) == u32(2)), 0.0f, 0.0f);
        var qc0_0 : vec4<f32> = _S37;
        var _S49 : vec2<f32> = vec2<f32>(0.0f);
        var qc1_0 : vec2<f32> = _S49;
        var qm0_0 : vec4<f32> = _S37;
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
        atom_state_0[_S13].charge_magnet_0 = out_value_0.charge_magnet_0;
        atom_state_0[_S13].dipole_charge_0 = out_value_0.dipole_charge_0;
        atom_state_0[_S13].dipole_magnet_0 = out_value_0.dipole_magnet_0;
        atom_state_0[_S13].quadrupole_charge0_0 = out_value_0.quadrupole_charge0_0;
        atom_state_0[_S13].quadrupole_charge1_0 = out_value_0.quadrupole_charge1_0;
        atom_state_0[_S13].quadrupole_magnet0_0 = out_value_0.quadrupole_magnet0_0;
        atom_state_0[_S13].quadrupole_magnet1_0 = out_value_0.quadrupole_magnet1_0;
    }
    return;
}
