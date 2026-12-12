// GPU terminal certificate/refinement state machine. Nothing is accepted from
// cycle counts alone, and failed/exhausted/nonfinite states never revive SCF.
struct Params {counts:vec4<u32>, thresholds:vec4<f32>};
struct Control {flags:vec4<u32>,latch:vec4<u32>,energy:vec4<f32>,diagnostics:vec4<f32>};
struct Certificate {flags:vec4<u32>,residuals:vec4<f32>,quality:vec4<f32>};
struct Dispatch {x:u32,y:u32,z:u32};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read_write> control:Control;
@group(0) @binding(2) var<storage,read_write> certificate:Certificate;
@group(0) @binding(3) var<storage,read> partials:array<f32>;
@group(0) @binding(4) var<storage,read> dispatch_template:array<Dispatch>;
@group(0) @binding(5) var<storage,read_write> work:array<Dispatch>;
@group(0) @binding(6) var<storage,read> total_energy:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read> eigenvalues:array<f32>;
@group(0) @binding(8) var<storage,read_write> secant_state:vec4<f32>;
var<workgroup> values:array<vec4<f32>,256>;
var<workgroup> run_shared:u32;
fn rounded(v:f32)->f32 {return bitcast<f32>(bitcast<u32>(v)^params.counts.w);}
fn ts(a:f32,b:f32)->vec2<f32>{
    let s=rounded(a+b);let z=rounded(s-a);
    return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn combine(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{
    let s=ts(a.z,b.z);let sum=ts(s.x,rounded(rounded(s.y+a.w)+b.w));
    return vec4<f32>(min(3.402823466e38,rounded(a.x+b.x)),max(a.y,b.y),sum);
}
fn finite(v:f32)->bool {return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
fn write_work(enabled:bool,lane:u32) {
    for(var i=lane;i<params.counts.y;i+=256u){
        var d=Dispatch(0u,0u,0u); if enabled {d=dispatch_template[i];} work[i]=d;
    }
}
@compute @workgroup_size(256)
fn spectral_terminal_start_main(@builtin(local_invocation_index) lane:u32) {
    let enabled=control.flags.z!=0u && control.flags.w==0u;
    if lane==0u {
        certificate.flags=vec4<u32>(select(0u,1u,enabled),0u,0u,0u);
        certificate.residuals=vec4<f32>(0.0);certificate.quality=vec4<f32>(0.0);
        secant_state=vec4<f32>(1.0,0.0,0.0,0.0);
    }
    write_work(enabled,lane);
}
// Phase 0 certifies physical occupied-virtual stationarity without changing gauge.
// Phase 1 runs only after a density-changing correction and also validates metric
// normalization and electron count.
@compute @workgroup_size(256)
fn spectral_terminal_check_main(@builtin(local_invocation_index) lane:u32) {
    if lane==0u {run_shared=select(0u,1u,certificate.flags.x!=0u
        && (params.thresholds.w==0.0 || certificate.flags.z!=0u));}
    if workgroupUniformLoad(&run_shared)==0u {write_work(false,lane);return;}
    var value=vec4<f32>(0.0);
    for(var i=lane;i<params.counts.x;i+=256u){
        var entry=vec4<f32>(partials[4u*i],partials[4u*i+1u],partials[4u*i+2u],partials[4u*i+3u]);
        if !finite(entry.x) || !finite(entry.y) || !finite(entry.z) || !finite(entry.w) {
            entry=vec4<f32>(3.402823466e38,3.402823466e38,0.0,0.0);
        }
        value=combine(value,entry);
    }
    values[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride{values[lane]=combine(values[lane],values[lane+stride]);}workgroupBarrier();
    }
    if lane==0u {
        let residual=select(sqrt(max(values[0].x,0.0)),3.402823466e38,
            !finite(values[0].x) || values[0].x<0.0 || values[0].x>=3.402823466e38);
        run_shared=0u;
        if params.thresholds.w==0.0 {
            certificate.residuals.x=residual;
            certificate.residuals.y=residual;
            certificate.residuals.z=0.0;
            if residual>=3.402823466e38 {certificate.flags.w=1u;}
            let run=certificate.flags.w==0u && residual>params.thresholds.x && certificate.flags.y<params.counts.z;
            certificate.flags.z=select(0u,1u,run);
            run_shared=certificate.flags.z;
            control.flags.x=select(0u,1u,run);
        } else {
            certificate.flags.y+=1u;
            certificate.residuals.y=residual;
            let delta=ts(values[0].z,-2.0*params.thresholds.z);
            let electron_error=abs(rounded(delta.x+rounded(delta.y+values[0].w)));
            certificate.quality=vec4<f32>(values[0].y,values[0].zw,electron_error);
            if residual>=3.402823466e38 {certificate.flags.w=1u;}
            // A virtual correction below half an ulp can leave a finite metric
            // defect. Only an outstanding stationarity step may replace it.
            // The invariant kernel uses the largest f32 for invalid inputs.
            let refine=residual>params.thresholds.x && certificate.flags.y<params.counts.z;
            let metric=values[0].y;
            if !finite(metric) || metric>=3.402823466e38 || !finite(electron_error)
                || electron_error>5e-5 {
                certificate.flags.w=2u;
            } else if metric>1e-6 {
                // The padded row length bounds n. Require ||C^T S C - I||_inf < 1
                // for local metric repair on the next stationarity step.
                if !refine || !(16.0*sqrt(f32(params.counts.x))*metric < 1.0) {
                    certificate.flags.w=2u;
                }
            }
            let run=certificate.flags.w==0u && refine;
            certificate.flags.z=select(0u,1u,run);
            run_shared=certificate.flags.z;
            control.flags.x=select(0u,1u,run);
        }
    }
    workgroupBarrier();
    write_work(run_shared!=0u,lane);
}
@compute @workgroup_size(1)
fn spectral_terminal_accept_main() {
    if certificate.flags.x==0u {return;}
    let energy=total_energy[0];
    var highest_occupied=-3.402823466e38;var lowest_virtual=3.402823466e38;
    var levels_finite=true;
    for(var i=0u;i<arrayLength(&eigenvalues);i+=1u){
        let e=eigenvalues[i];levels_finite=levels_finite && finite(e);
        if i<u32(params.thresholds.z) {highest_occupied=max(highest_occupied,e);}
        else {lowest_virtual=min(lowest_virtual,e);}
    }
    let quality_valid=certificate.flags.y==0u
        || (certificate.quality.x<=1e-6 && certificate.quality.w<=5e-5);
    let valid=certificate.flags.w==0u && certificate.residuals.y<=params.thresholds.x
        && quality_valid && finite(energy.x) && finite(energy.y) && levels_finite
        && highest_occupied<=lowest_virtual;
    control.flags.x=0u;
    control.flags.z=select(0u,1u,valid);
    if !valid {
        control.flags.w=5u;
        if certificate.flags.w==0u {certificate.flags.w=3u;}
    }
    if certificate.flags.y!=0u {
        let delta=ts(energy.x,-control.energy.z);
        let lo=rounded(rounded(delta.y+energy.y)-control.energy.w);
        control.energy.x=energy.x;control.energy.y=energy.y;
        control.diagnostics.x=abs(rounded(delta.x+lo));
        control.diagnostics.z=energy.x;control.diagnostics.w=energy.y;
    }
    control.latch.w=certificate.flags.y;
    certificate.residuals.w=secant_state.x;
}
