// SI78/80: derivative of Tr(P B W B^T), with translated overlap summed in B.
// Gaussian derivatives are supplied by the device integral recurrence.
struct Params {counts:vec4<u32>,offsets:vec4<u32>,cell0:vec4<f32>,cell1:vec4<f32>,cell2:vec4<f32>,};
struct Jet {g:vec4<f32>,q:vec4<f32>,};
struct Pair {info:vec4<u32>,image_scale:vec4<i32>,};
struct Shell {indices:vec4<u32>,}; // owner, AO/aux offset, spherical count, reserved
struct Response {gi:vec4<f32>,gj:vec4<f32>,gk:vec4<f32>,sigma0:vec4<f32>,sigma1:vec4<f32>,sigma2:vec4<f32>,cn:vec4<f32>,q:vec4<f32>,};
@group(0) @binding(0) var<uniform> params:Params; // nao,naux,pairs,jet stride; P offset,0,0,0
@group(0) @binding(1) var<storage,read> density:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> overlap:array<f32>;
@group(0) @binding(3) var<storage,read> weights:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> projected:array<f32>;
@group(0) @binding(5) var<storage,read> jets:array<Jet>;
@group(0) @binding(6) var<storage,read> pairs:array<Pair>;
@group(0) @binding(7) var<storage,read> shells:array<Shell>;
@group(0) @binding(8) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(9) var<storage,read_write> output:array<Response>;
@compute @workgroup_size(64)
fn gxtb_response_acp_project_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let index=id.x+id.y*grid.x*64u;if index>=params.counts.x*params.counts.y{return;}
    let row=index/params.counts.y;let aux=index%params.counts.y;var sum=0.0;var error=0.0;
    for(var col=0u;col<params.counts.x;col+=1u){let p=density[params.offsets.x+row*params.counts.x+col];let y=(p.x+p.y)*overlap[col*params.counts.y+aux]-error;let t=sum+y;error=(t-sum)-y;sum=t;}
    projected[index]=sum-error;
}
@compute @workgroup_size(64)
fn gxtb_response_acp_contract_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let index=id.x+id.y*grid.x*64u;if index>=params.counts.z{return;}
    let pair=pairs[index];if pair.info.z==0xffffffffu {var zero:Response;output[index]=zero;return;}let row=shells[pair.info.x].indices;let col=shells[pair.info.y].indices;
    let image=vec3<f32>(pair.image_scale.xyz);
    let r=positions[col.x].xyz-positions[row.x].xyz-params.cell0.xyz*image.x-params.cell1.xyz*image.y-params.cell2.xyz*image.z;
    var result:Response;var g=vec3<f32>(0.0);var ge=vec3<f32>(0.0);var cn=0.0;var ce=0.0;var basis=0.0;var be=0.0;
    for(var i=0u;i<row.z;i+=1u){for(var a=0u;a<col.z;a+=1u){
        let mu=row.y+i;let aux=col.y+a;let pb=projected[mu*params.counts.y+aux];let w=weights[aux];
        let jet=jets[index*params.counts.w+19u*(i*col.z+a)];
        let gy=2.0*pb*w.x*jet.g.yzw-ge;let gt=g+gy;ge=(gt-g)-gy;g=gt;
        let by=2.0*pb*w.x*jet.q.y-be;let bt=basis+by;be=(bt-basis)-by;basis=bt;
        let cy=pb*w.y*jet.g.x-ce;let ct=cn+cy;ce=(ct-cn)-cy;cn=ct;
    }}
    g-=ge;basis-=be;cn-=ce;
    result.gi=vec4<f32>(-g,0.0);result.gj=vec4<f32>(g,0.0);
    result.sigma0=vec4<f32>(g.x*r,0.0);result.sigma1=vec4<f32>(g.y*r,0.0);result.sigma2=vec4<f32>(g.z*r,0.0);
    result.cn=vec4<f32>(0.0,cn,0.0,0.0);result.q=vec4<f32>(basis,0.0,0.0,0.0);output[index]=result;
}
