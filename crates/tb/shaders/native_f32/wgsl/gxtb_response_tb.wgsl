// Generated from Slang source `gxtb_response_tb.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) ewald_0 : vec4<u32>,
    @align(16) tb3_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
    @align(16) switches_0 : vec4<f32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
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

@binding(5) @group(0) var<storage, read_write> output_0 : array<Response_std430_0>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Task_std430_0
{
    @align(16) shell_ws_0 : vec4<u32>,
};

@binding(3) @group(0) var<storage, read> tasks_0 : array<Task_std430_0>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

struct Shell_std430_0
{
    @align(16) owner_0 : vec4<u32>,
    @align(16) charge_0 : vec4<f32>,
    @align(16) hardness_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(4) @group(0) var<storage, read> images_0 : array<vec4<i32>>;

fn output_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 128);
    return _S1.x;
}

fn tasks_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&tasks_0), 16);
    return _S2.x;
}

fn atoms_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S3.x;
}

fn shells_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&shells_0), 48);
    return _S4.x;
}

fn images_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&images_0), 16);
    return _S5.x;
}

fn range_ok_0( first_0 : u32,  count_0 : u32) -> bool
{
    var _S6 : bool;
    if(first_0 <= (params_0.counts_0.w))
    {
        _S6 = count_0 <= (params_0.counts_0.w - first_0);
    }
    else
    {
        _S6 = false;
    }
    return _S6;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S7 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S7))) != _S7)));
}

fn portable_erf_0( x_1 : f32) -> f32
{
    var _S8 : f32 = abs(x_1);
    if(_S8 == 0.0f)
    {
        return 0.0f;
    }
    var _S9 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S8);
    return f32((i32(sign((x_1))))) * (1.0f - _S9 * (0.25482958555221558f + _S9 * (-0.2844967246055603f + _S9 * (1.42141377925872803f + _S9 * (-1.45315206050872803f + _S9 * 1.06140542030334473f)))) * exp(- _S8 * _S8));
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

fn store_0( index_0 : u32,  v_0 : Response_0)
{
    var _S10 : bool;
    if(finite4_0(v_0.gi_0))
    {
        _S10 = finite4_0(v_0.gj_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(v_0.gk_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(v_0.sigma0_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(v_0.sigma1_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(v_0.sigma2_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(v_0.cn_0);
    }
    else
    {
        _S10 = false;
    }
    if(_S10)
    {
        _S10 = finite4_0(v_0.q_0);
    }
    else
    {
        _S10 = false;
    }
    if(!_S10)
    {
        var _S11 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    output_0[index_0].gi_0 = v_0.gi_0;
    output_0[index_0].gj_0 = v_0.gj_0;
    output_0[index_0].gk_0 = v_0.gk_0;
    output_0[index_0].sigma0_0 = v_0.sigma0_0;
    output_0[index_0].sigma1_0 = v_0.sigma1_0;
    output_0[index_0].sigma2_0 = v_0.sigma2_0;
    output_0[index_0].cn_0 = v_0.cn_0;
    output_0[index_0].q_0 = v_0.q_0;
    return;
}

fn translation_0( index_1 : u32) -> vec3<f32>
{
    var _S12 : vec3<f32> = vec3<f32>(images_0[index_1].xyz);
    return vec3<f32>(_S12.x) * params_0.cell0_0.xyz + vec3<f32>(_S12.y) * params_0.cell1_0.xyz + vec3<f32>(_S12.z) * params_0.cell2_0.xyz;
}

struct Accumulator_0
{
     sums_0 : array<vec4<f32>, i32(5)>,
     corrections_0 : array<vec4<f32>, i32(5)>,
};

fn accumulate_0( a_0 : ptr<function, Accumulator_0>,  slot_0 : u32,  value_0 : vec4<f32>)
{
    var _S13 : vec4<f32> = value_0 - (*a_0).corrections_0[slot_0];
    var _S14 : vec4<f32> = (*a_0).sums_0[slot_0] + _S13;
    (*a_0).corrections_0[slot_0] = _S14 - (*a_0).sums_0[slot_0] - _S13;
    (*a_0).sums_0[slot_0] = _S14;
    return;
}

fn accumulate_1( a_1 : ptr<function, Accumulator_0>,  slot_1 : u32,  value_1 : vec4<f32>)
{
    var _S15 : vec4<f32> = value_1 - (*a_1).corrections_0[slot_1];
    var _S16 : vec4<f32> = (*a_1).sums_0[slot_1] + _S15;
    (*a_1).corrections_0[slot_1] = _S16 - (*a_1).sums_0[slot_1] - _S15;
    (*a_1).sums_0[slot_1] = _S16;
    return;
}

fn add_radial_0( a_2 : ptr<function, Accumulator_0>,  r_0 : vec3<f32>,  energy_0 : f32,  radial_over_r_0 : f32,  du_0 : vec2<f32>)
{
    var _S17 : vec3<f32> = vec3<f32>(radial_over_r_0) * r_0;
    accumulate_1(&((*a_2)), u32(0), vec4<f32>(_S17, energy_0));
    accumulate_1(&((*a_2)), u32(1), vec4<f32>(vec3<f32>(_S17.x) * r_0, 0.0f));
    accumulate_1(&((*a_2)), u32(2), vec4<f32>(vec3<f32>(_S17.y) * r_0, 0.0f));
    accumulate_1(&((*a_2)), u32(3), vec4<f32>(vec3<f32>(_S17.z) * r_0, 0.0f));
    accumulate_1(&((*a_2)), u32(4), vec4<f32>(du_0, 0.0f, 0.0f));
    return;
}

fn smooth_cutoff_0( r_1 : f32) -> vec2<f32>
{
    var _S18 : f32 = params_0.values_0.y;
    if(r_1 < (_S18 - 1.0f))
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    if(r_1 > _S18)
    {
        return vec2<f32>(0.0f);
    }
    var _S19 : f32 = r_1 - _S18 + 1.0f;
    var _S20 : f32 = _S19 * _S19;
    var _S21 : f32 = 1.0f - _S19;
    return vec2<f32>(1.0f + _S20 * _S19 * (-10.0f + _S19 * (15.0f - 6.0f * _S19)), -30.0f * _S20 * _S21 * _S21);
}

fn evaluate_0( index_2 : u32,  kind_0 : u32)
{
    if(index_2 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S22 : u32 = output_length_0();
    if(index_2 >= _S22)
    {
        var _S23 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S24 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S24;
    result_0.gj_0 = _S24;
    result_0.gk_0 = _S24;
    result_0.sigma0_0 = _S24;
    result_0.sigma1_0 = _S24;
    result_0.sigma2_0 = _S24;
    result_0.cn_0 = _S24;
    result_0.q_0 = _S24;
    output_0[index_2].gi_0 = _S24;
    output_0[index_2].gj_0 = _S24;
    output_0[index_2].gk_0 = _S24;
    output_0[index_2].sigma0_0 = _S24;
    output_0[index_2].sigma1_0 = _S24;
    output_0[index_2].sigma2_0 = _S24;
    output_0[index_2].cn_0 = _S24;
    output_0[index_2].q_0 = _S24;
    var _S25 : u32 = tasks_length_0();
    var _S26 : bool;
    if((params_0.tb3_0.z) > _S25)
    {
        _S26 = true;
    }
    else
    {
        _S26 = index_2 > (u32(4294967295) - params_0.tb3_0.z);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (params_0.counts_0.y) > (atoms_length_0());
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (params_0.counts_0.z) > (shells_length_0());
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (params_0.counts_0.w) > (images_length_0());
    }
    if(_S26)
    {
        var _S27 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S28 : u32 = params_0.tb3_0.z + index_2;
    if(_S28 >= _S25)
    {
        var _S29 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S30 : Task_std430_0 = tasks_0[_S28];
    var _S31 : u32 = _S30.shell_ws_0.x;
    if(_S31 >= (params_0.counts_0.z))
    {
        _S26 = true;
    }
    else
    {
        _S26 = (_S30.shell_ws_0.y) >= (params_0.counts_0.z);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !range_ok_0(_S30.shell_ws_0.z, _S30.shell_ws_0.w);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !range_ok_0(params_0.ewald_0.x, params_0.ewald_0.y);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !range_ok_0(params_0.ewald_0.z, params_0.ewald_0.w);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !range_ok_0(params_0.tb3_0.x, params_0.tb3_0.y);
    }
    if(_S26)
    {
        var _S32 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S33 : Shell_std430_0 = shells_0[_S31];
    var _S34 : u32 = _S30.shell_ws_0.y;
    var _S35 : Shell_std430_0 = shells_0[_S34];
    var _S36 : u32 = _S33.owner_0.x;
    var _S37 : u32 = _S35.owner_0.x;
    if(_S36 >= (params_0.counts_0.y))
    {
        _S26 = true;
    }
    else
    {
        _S26 = _S37 >= (params_0.counts_0.y);
    }
    if(_S26)
    {
        var _S38 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S39 : Atom_std430_0 = atoms_0[_S36];
    var _S40 : Atom_std430_0 = atoms_0[_S37];
    if(!finite4_0(_S39.position_0))
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S40.position_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S39.descriptor_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S40.descriptor_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S33.charge_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S35.charge_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S33.hardness_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(_S35.hardness_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(params_0.values_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(params_0.switches_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(params_0.cell0_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(params_0.cell1_0);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = !finite4_0(params_0.cell2_0);
    }
    if(_S26)
    {
        var _S41 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    if((params_0.values_0.w) <= 0.0f)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (_S39.descriptor_0.x + params_0.values_0.w) <= 0.0f;
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (_S40.descriptor_0.x + params_0.values_0.w) <= 0.0f;
    }
    if(_S26)
    {
        var _S42 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    var _S43 : vec2<f32> = sqrt(vec2<f32>(_S39.descriptor_0.x, _S40.descriptor_0.x) + vec2<f32>(params_0.values_0.w));
    if(kind_0 == u32(2))
    {
        var _S44 : f32 = _S39.descriptor_0.y;
        var _S45 : f32 = params_0.switches_0.y;
        var _S46 : f32 = params_0.switches_0.z;
        var _S47 : f32 = _S33.charge_0.x * (1.0f + 0.5f * params_0.switches_0.x * (portable_erf_0((_S44 - _S45) * _S46) + portable_erf_0((_S44 + _S45) * _S46))) * _S33.charge_0.z;
        var _S48 : f32 = _S33.charge_0.w;
        var _S49 : f32 = _S43.x;
        result_0.gi_0[i32(3)] = _S47 * (1.0f + _S48 * (_S49 - params_0.switches_0.w));
        result_0.cn_0[i32(0)] = _S47 * _S48 * 0.5f / _S49;
        store_0(index_2, result_0);
        return;
    }
    var _S50 : f32 = _S33.hardness_0.x;
    var _S51 : f32 = _S33.hardness_0.y;
    var _S52 : f32 = _S50 * (1.0f + _S51 * (_S43.x - params_0.switches_0.w));
    var _S53 : f32 = _S35.hardness_0.x;
    var _S54 : f32 = _S35.hardness_0.y;
    var _S55 : f32 = _S53 * (1.0f + _S54 * (_S43.y - params_0.switches_0.w));
    if(_S52 <= 0.0f)
    {
        _S26 = true;
    }
    else
    {
        _S26 = _S55 <= 0.0f;
    }
    if(_S26)
    {
        var _S56 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    var _S57 : vec2<f32> = vec2<f32>(_S50 * _S51, _S53 * _S54) * vec2<f32>(0.5f) / _S43;
    var _S58 : f32 = 0.5f * (1.0f / _S52 + 1.0f / _S55);
    var _S59 : f32 = 1.0f / _S58;
    var _S60 : bool = _S36 == _S37;
    var _S61 : vec3<f32> = vec3<f32>(0.0f);
    var _S62 : vec3<f32> = select(_S39.position_0.xyz - _S40.position_0.xyz, _S61, _S60);
    var _S63 : array<vec4<f32>, i32(5)> = array<vec4<f32>, i32(5)>(_S24, _S24, _S24, _S24, _S24);
    var a_3 : Accumulator_0;
    a_3.sums_0 = _S63;
    a_3.corrections_0 = _S63;
    var factor_0 : f32;
    var central_reference_factor_0 : f32;
    var image_0 : u32;
    if(kind_0 == u32(1))
    {
        var _S64 : f32 = _S33.charge_0.x;
        var _S65 : f32 = _S33.hardness_0.z * _S64 * _S64 * _S35.charge_0.x / 3.0f;
        image_0 = u32(0);
        for(;;)
        {
            if(image_0 < (params_0.tb3_0.y))
            {
            }
            else
            {
                break;
            }
            if((images_0[params_0.tb3_0.x + image_0].w) < i32(0))
            {
                image_0 = image_0 + u32(1);
                continue;
            }
            var _S66 : vec3<f32> = _S62 - translation_0(params_0.tb3_0.x + image_0);
            var _S67 : f32 = dot(_S66, _S66);
            if(_S67 <= 1.00000001954148138e-24f)
            {
                if(_S60)
                {
                    var _S68 : f32 = _S58 * _S58;
                    add_radial_0(&(a_3), _S66, -0.20933274924755096f / _S68, 0.0f, vec2<f32>((-0.20933274924755096f / (_S68 * _S58))) * vec2<f32>(1.0f / (_S52 * _S52), 1.0f / (_S55 * _S55)));
                }
            }
            else
            {
                var _S69 : f32 = sqrt(_S67);
                var _S70 : f32 = _S58 * _S69;
                var _S71 : f32 = exp(-1.29999995231628418f * _S70);
                var _S72 : f32 = (1.0f - 2.59999990463256836f * _S70 + 0.84499990940093994f * _S70 * _S70) * _S71;
                add_radial_0(&(a_3), _S66, 2.29999995231628418f * _S70 * (1.0f - 0.64999997615814209f * _S70) * _S71, 2.29999995231628418f * _S58 * _S72 / _S69, vec2<f32>((-1.14999997615814209f * _S69 * _S72)) * vec2<f32>(1.0f / (_S52 * _S52), 1.0f / (_S55 * _S55)));
            }
            image_0 = image_0 + u32(1);
        }
        factor_0 = _S65;
        central_reference_factor_0 = 0.0f;
    }
    else
    {
        var _S73 : u32 = _S30.shell_ws_0.w;
        if(_S73 == u32(0))
        {
            _S26 = true;
        }
        else
        {
            _S26 = (params_0.values_0.x) <= 0.0f;
        }
        if(_S26)
        {
            _S26 = true;
        }
        else
        {
            _S26 = (params_0.values_0.y) <= 1.0f;
        }
        if(_S26)
        {
            _S26 = true;
        }
        else
        {
            _S26 = (params_0.values_0.z) < 0.0f;
        }
        if(_S26)
        {
            var _S74 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var _S75 : f32 = dot(params_0.cell0_0.xyz, cross(params_0.cell1_0.xyz, params_0.cell2_0.xyz));
        var _S76 : f32 = abs(_S75);
        if(!finite4_0(vec4<f32>(_S76)))
        {
            _S26 = true;
        }
        else
        {
            _S26 = _S76 <= 1.49011611938476562e-08f;
        }
        if(_S26)
        {
            var _S77 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var _S78 : vec3<f32> = vec3<f32>((6.28318548202514648f / _S75)) * cross(params_0.cell1_0.xyz, params_0.cell2_0.xyz);
        var _S79 : vec3<f32> = vec3<f32>((6.28318548202514648f / _S75)) * cross(params_0.cell2_0.xyz, params_0.cell0_0.xyz);
        var _S80 : vec3<f32> = vec3<f32>((6.28318548202514648f / _S75)) * cross(params_0.cell0_0.xyz, params_0.cell1_0.xyz);
        var _S81 : f32 = params_0.values_0.x;
        var _S82 : f32 = params_0.values_0.z;
        var _S83 : f32 = 1.0f / f32(_S73);
        var _S84 : f32 = _S52 + _S55;
        var _S85 : vec2<f32> = vec2<f32>((2.0f / (_S84 * _S84))) * vec2<f32>(_S55 * _S55, _S52 * _S52);
        var _S86 : f32 = select(1.0f, 0.5f, _S31 == _S34);
        var _S87 : f32 = _S33.charge_0.x;
        var _S88 : f32 = _S35.charge_0.x;
        var _S89 : f32 = _S86 * (_S87 * _S35.charge_0.y + _S88 * _S33.charge_0.y);
        var _S90 : f32 = _S86 * _S87 * _S88 + _S89;
        if(_S60)
        {
            factor_0 = _S89;
        }
        else
        {
            factor_0 = 0.0f;
        }
        var ws_0 : u32 = u32(0);
        for(;;)
        {
            if(ws_0 < _S73)
            {
            }
            else
            {
                break;
            }
            var _S91 : vec3<f32> = _S62 - translation_0(_S30.shell_ws_0.z + ws_0);
            image_0 = u32(0);
            for(;;)
            {
                if(image_0 < (params_0.ewald_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S92 : vec3<f32> = _S91 + translation_0(params_0.ewald_0.x + image_0);
                var _S93 : f32 = dot(_S92, _S92);
                if(_S93 < 2.22044604925031308e-16f)
                {
                    image_0 = image_0 + u32(1);
                    continue;
                }
                var _S94 : f32 = sqrt(_S93);
                var _S95 : f32 = 1.0f / _S94;
                var _S96 : vec2<f32> = smooth_cutoff_0(_S94);
                var _S97 : f32 = exp(- _S82 * _S94) / _S59;
                var _S98 : f32 = 1.0f / (_S94 + _S97);
                var _S99 : f32 = _S96.x;
                var _S100 : f32 = _S99 * _S98;
                var _S101 : f32 = (1.0f - _S99) * _S95;
                var _S102 : f32 = portable_erf_0(_S81 * _S94) * _S95;
                var _S103 : f32 = _S100 * _S98;
                add_radial_0(&(a_3), _S92, _S83 * (_S100 + _S101 - _S102), _S83 * (_S96.y * (_S98 - _S95) - _S103 * (1.0f - _S82 * _S97) - _S101 * _S95 - 2.0f * _S81 / 1.7724539041519165f * exp(- _S81 * _S81 * _S93) * _S95 + _S102 * _S95) * _S95, vec2<f32>(_S83) * (vec2<f32>((_S103 * _S97 / _S59)) * _S85));
                image_0 = image_0 + u32(1);
            }
            var image_1 : u32 = u32(0);
            for(;;)
            {
                if(image_1 < (params_0.ewald_0.w))
                {
                }
                else
                {
                    break;
                }
                var _S104 : vec3<f32> = vec3<f32>(images_0[params_0.ewald_0.z + image_1].xyz);
                var _S105 : vec3<f32> = vec3<f32>(_S104.x) * _S78 + vec3<f32>(_S104.y) * _S79 + vec3<f32>(_S104.z) * _S80;
                var _S106 : f32 = dot(_S105, _S105);
                if(_S106 < 1.49011611938476562e-08f)
                {
                    image_1 = image_1 + u32(1);
                    continue;
                }
                var _S107 : f32 = dot(_S91, _S105);
                var _S108 : f32 = _S81 * _S81;
                var _S109 : f32 = _S83 * 4.0f * 3.14159274101257324f / _S76 * exp(-0.25f * _S106 / _S108) / _S106;
                var _S110 : f32 = _S109 * cos(_S107);
                accumulate_0(&(a_3), u32(0), vec4<f32>(vec3<f32>((- _S109 * sin(_S107))) * _S105, _S110));
                var _S111 : f32 = _S110 * (2.0f / _S106 + 0.5f / _S108);
                accumulate_0(&(a_3), u32(1), vec4<f32>(vec3<f32>((_S111 * _S105.x)) * _S105 - vec3<f32>(_S110, 0.0f, 0.0f), 0.0f));
                accumulate_0(&(a_3), u32(2), vec4<f32>(vec3<f32>((_S111 * _S105.y)) * _S105 - vec3<f32>(0.0f, _S110, 0.0f), 0.0f));
                accumulate_0(&(a_3), u32(3), vec4<f32>(vec3<f32>((_S111 * _S105.z)) * _S105 - vec3<f32>(0.0f, 0.0f, _S110), 0.0f));
                image_1 = image_1 + u32(1);
            }
            if(_S60)
            {
                add_radial_0(&(a_3), _S61, _S83 * (_S59 - 2.0f * _S81 / 1.7724539041519165f), 0.0f, vec2<f32>(_S83) * _S85);
            }
            ws_0 = ws_0 + u32(1);
        }
        var _S112 : f32 = factor_0;
        factor_0 = _S90;
        central_reference_factor_0 = _S112;
    }
    var _S113 : vec4<f32> = vec4<f32>(factor_0) * (a_3.sums_0[i32(0)] - a_3.corrections_0[i32(0)]);
    if(_S36 != _S37)
    {
        result_0.gi_0 = _S113;
        result_0.gj_0 = vec4<f32>((vec3<f32>(0) - _S113.xyz), 0.0f);
    }
    else
    {
        result_0.gi_0[i32(3)] = _S113.w;
    }
    result_0.sigma0_0 = vec4<f32>(factor_0) * (a_3.sums_0[i32(1)] - a_3.corrections_0[i32(1)]);
    result_0.sigma1_0 = vec4<f32>(factor_0) * (a_3.sums_0[i32(2)] - a_3.corrections_0[i32(2)]);
    result_0.sigma2_0 = vec4<f32>(factor_0) * (a_3.sums_0[i32(3)] - a_3.corrections_0[i32(3)]);
    result_0.cn_0 = vec4<f32>(vec2<f32>(factor_0) * _S57 * (a_3.sums_0[i32(4)] - a_3.corrections_0[i32(4)]).xy, 0.0f, 0.0f);
    if(central_reference_factor_0 != 0.0f)
    {
        var _S114 : f32 = _S52 + _S55;
        var _S115 : vec2<f32> = vec2<f32>((2.0f / (_S114 * _S114))) * vec2<f32>(_S55 * _S55, _S52 * _S52);
        result_0.gi_0[i32(3)] = result_0.gi_0[i32(3)] - central_reference_factor_0 * _S59;
        result_0.cn_0[i32(0)] = result_0.cn_0[i32(0)] - central_reference_factor_0 * _S57.x * _S115.x;
        result_0.cn_0[i32(1)] = result_0.cn_0[i32(1)] - central_reference_factor_0 * _S57.y * _S115.y;
    }
    store_0(index_2, result_0);
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_tb12_main( _S116 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    evaluate_0(gid_0.x + gid_0.y * _S116.grid_0.x * u32(64), u32(0));
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_tb3_main( _S117 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    evaluate_0(gid_1.x + gid_1.y * _S117.grid_1.x * u32(64), u32(1));
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_tb1_onsite_main( _S118 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    evaluate_0(gid_2.x + gid_2.y * _S118.grid_2.x * u32(64), u32(2));
    return;
}
