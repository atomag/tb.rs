// Canonical direct WGSL source: revgxtb_dispatch_gate.wgsl
// Scheduling only. The established BFGS kernel owns numerical acceptance.
struct Shape { count:u32, mode:u32, max_iterations:u32, allow_budget_result:u32, }
@group(0) @binding(0) var<uniform> shape:Shape;
@group(0) @binding(1) var<storage,read_write> control:array<u32>;
@group(0) @binding(2) var<storage,read> sizes:array<u32>;
@group(0) @binding(3) var<storage,read_write> indirect:array<u32>;
@compute @workgroup_size(1)
fn revgxtb_dispatch_gate_main(){
    let exhausted=control[1]>=shape.max_iterations;
    let exhausted_accepted=control[0]==1u && exhausted;
    if shape.mode==0u && exhausted_accepted {
        control[0]=select(6u,3u,shape.allow_budget_result!=0u);
    }
    let enabled=(shape.mode==0u && control[0]==1u && !exhausted)
        || (shape.mode==1u && control[0]==0u && !exhausted);
    for(var k=0u;k<shape.count;k+=1u) {
        indirect[3u*k]=select(0u,sizes[3u*k],enabled);
        indirect[3u*k+1u]=select(0u,sizes[3u*k+1u],enabled);
        indirect[3u*k+2u]=select(0u,sizes[3u*k+2u],enabled);
    }
}
