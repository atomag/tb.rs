struct Terms { high:vec4<f32>, low:vec4<f32> }
struct Atom { charge_cn:vec4<f32>, k:vec4<f32> }
@group(0) @binding(0) var<uniform> dims:vec4<u32>;
@group(0) @binding(1) var<storage,read> atoms:array<Atom>;
@group(0) @binding(2) var<storage,read> shells:array<vec4<u32>>;
@group(0) @binding(3) var<storage,read> templates:array<vec2<u32>>;
@group(0) @binding(4) var<storage,read> grams:array<Terms>;
@group(0) @binding(5) var<storage,read> raw:array<Terms>;
@group(0) @binding(6) var<storage,read_write> forward:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> response:array<vec4<f32>>;
@group(0) @binding(8) var<storage,read_write> status:atomic<u32>;
fn pround(value:f32)->f32 { return bitcast<f32>(bitcast<u32>(value)^dims.w); }
// @include common/periodic_twofold.wgslinc
fn finite(value:vec4<f32>)->bool {
    return all((bitcast<vec4<u32>>(value)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));
}
@compute @workgroup_size(64)
fn gxtb_periodic_basis_main(@builtin(global_invocation_id) id:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>) {
    let index=id.x+id.y*grid.x*64u;
    if index>=dims.x || atomicLoad(&status)!=0u {return;}
    let shell=shells[index];
    let slot=templates[index];
    let atom=atoms[shell.w];
    let c=atom.charge_cn;
    let k=atom.k;
    let q=vec2<f32>(k.x*(c.x-k.y*c.x*c.x)+k.z*(sqrt(c.y+1.0e-12)-1.0e-6)+k.w*c.y*c.z,0.0);
    let gram=grams[slot.y];
    let cc=vec2<f32>(gram.high.x,gram.low.x);
    let cd=vec2<f32>(gram.high.y,gram.low.y);
    let dd=vec2<f32>(gram.high.z,gram.low.z);
    let slope=padd(cd,pmul(q,dd));
    let norm2=padd(cc,pmul(q,padd(cd,slope)));
    if !(norm2.x>0.0) {atomicOr(&status,8u);return;}
    let norm=pinv(psqrt(norm2));
    let dnorm=-pmul(norm,pmul(slope,pinv(norm2)));
    for(var offset=0u;offset<shell.y;offset++) {
        let source=raw[slot.x+offset];
        let charge=vec2<f32>(source.high.z,source.low.z);
        let coeff=padd(vec2<f32>(source.high.y,source.low.y),pmul(q,charge));
        let value=pmul(norm,coeff);
        let deriv=padd(pmul(dnorm,coeff),pmul(norm,charge));
        if !finite(vec4<f32>(value,deriv)) {atomicOr(&status,8u);return;}
        forward[shell.x+offset]=vec4<f32>(source.high.x,value.x,source.low.x,value.y);
        response[shell.x+offset]=vec4<f32>(source.high.x,value.x,deriv.x,0.0);
    }
}
