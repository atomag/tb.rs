// Canonical publication is a stronger contract than occupied-virtual stationarity.
struct Params { counts:vec4<u32>, thresholds:vec4<f32> };
struct Control { flags:vec4<u32>, latch:vec4<u32>, energy:vec4<f32>, diagnostics:vec4<f32> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read_write> control:Control;
@group(0) @binding(2) var<storage,read> partials:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> levels:array<f32>;
struct Certificate { flags:vec4<u32>, residuals:vec4<f32>, quality:vec4<f32> };
@group(0) @binding(4) var<storage,read_write> certificate:Certificate;
var<workgroup> values:array<vec4<f32>,256>;
fn rounded(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^params.counts.w);}
fn ts(a:f32,b:f32)->vec2<f32>{let s=rounded(a+b);let z=rounded(s-a);return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));}
fn finite(v:f32)->bool{return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
fn combine(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{
    let h=ts(a.z,b.z);let s=ts(h.x,rounded(rounded(h.y+a.w)+b.w));
    return vec4<f32>(max(a.x,b.x),max(a.y,b.y),s);
}
@compute @workgroup_size(256)
fn spectral_canonical_check_main(@builtin(local_invocation_index) lane:u32) {
    var value=vec4<f32>(0.0);
    for(var i=lane;i<params.counts.x;i+=256u) {
        var p=partials[i];
        if !finite(p.x)||!finite(p.y)||!finite(p.z)||!finite(p.w){p=vec4<f32>(3.402823466e38,3.402823466e38,0.0,0.0);}
        value=combine(value,p);
    }
    values[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride{values[lane]=combine(values[lane],values[lane+stride]);}workgroupBarrier();
    }
    if lane==0u {
        certificate.residuals.z=values[0].x;
        let e=ts(values[0].z,-2.0*params.thresholds.z);
        let count_error=abs(rounded(e.x+rounded(e.y+values[0].w)));
        var valid=values[0].x<=2e-5 && values[0].y<=2e-6 && count_error<=5e-5;
        for(var i=0u;i<arrayLength(&levels);i+=1u){
            valid=valid && finite(levels[i]);
            if i>0u {valid=valid && levels[i-1u]<=levels[i];}
        }
        if !valid {control.flags.z=0u;if control.flags.w==0u{control.flags.w=6u;}}
    }
}
