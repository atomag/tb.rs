// SPDX-License-Identifier: LGPL-3.0-or-later
// Pivoted resident LU and normal/transpose RHS solves for EEQBC response.
// Row-major PA=LU. Encode copy, pivot/update for k=0..n, then two solve passes.
// Separate RHS passes prevent concurrent component stores to a shared vec4.
// Every pivot is selected on device; host encodes the known extent only.
// Pivot is one 64-lane workgroup; the Schur update is a 2D parallel dispatch.
// General nonsymmetric matrices are supported so the transpose contract is tested.
// Explicit KKT mode validates A=[B,1;1^T,0]. For either solve, subtracting
// c from every atomic RHS and restoring c to the multiplier is exact:
// A*[0,...,0,c]^T = [c,...,c,0]^T, also for A^T. This removes the large
// common RHS before cancellation-prone triangular solves; original A/b and
// their residual thresholds remain unchanged.
struct Params {counts:vec4<u32>,values:vec4<f32>,}; // n,k,transpose,preserve-primal; absolute pivot floor,residual tolerance,relative pivot floor,KKT gauge mode (0/1)
struct State {descriptor:vec4<f32>,chain:vec4<f32>,solve:vec4<f32>,adjoints:vec4<f32>,};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> matrix:array<f32>;
@group(0) @binding(2) var<storage,read_write> factors:array<f32>;
@group(0) @binding(3) var<storage,read_write> pivots:array<u32>;
@group(0) @binding(4) var<storage,read_write> states:array<State>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
var<workgroup> maxima:array<f32,64>;
var<workgroup> indices:array<u32,64>;
var<workgroup> chosen:u32;
var<workgroup> scratch:array<f32,64>;
fn finite(x:f32)->bool {return (bitcast<u32>(x)&0x7f800000u)!=0x7f800000u;}
fn valid()->bool {
    let n=params.counts.x;
    return n>0u&&n<=arrayLength(&states)&&n<=arrayLength(&pivots)&&n<=arrayLength(&matrix)/n&&n<=arrayLength(&factors)/n
        &&params.values.x>0.0&&params.values.y>0.0&&finite(params.values.x)&&finite(params.values.y)
        &&(params.values.w==0.0||(params.values.w==1.0&&n>=2u));
}
fn solution(i:u32,transpose:bool)->f32 {if transpose {return states[i].solve.w;}return states[i].solve.z;}
fn write_solution(i:u32,transpose:bool,x:f32) {if transpose {states[i].solve.w=x;} else {states[i].solve.z=x;}}
@compute @workgroup_size(64,1,1)
fn gxtb_response_lu_copy_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    if !valid() {atomicOr(&status,1u);return;}let n=params.counts.x;let i=gid.x+gid.y*grid.x*64u;if i>=n*n {return;}
    let value=matrix[i];if !finite(value) {atomicOr(&status,4u);}factors[i]=value;
    if i<n {
        pivots[i]=i;if params.counts.w==0u {states[i].solve.z=0.0;}states[i].solve.w=0.0;
        if params.values.w==1.0 {
            if i+1u<n {
                if matrix[i*n+n-1u]!=1.0||matrix[(n-1u)*n+i]!=1.0 {atomicOr(&status,2u);}
            } else if matrix[n*n-1u]!=0.0 {atomicOr(&status,2u);}
        }
    }
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_lu_pivot_main(@builtin(local_invocation_index) lane:u32) {
    if !valid() {atomicOr(&status,1u);return;}let n=params.counts.x;let k=params.counts.y;
    if k>=n {atomicOr(&status,1u);return;}
    var maximum=-1.0;var selected=k;
    for(var row=k+lane;row<n;row+=64u) {
        let a=abs(factors[row*n+k]);if a>maximum {maximum=a;selected=row;}
    }
    maxima[lane]=maximum;indices[lane]=selected;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {let other=lane+stride;
            if maxima[other]>maxima[lane]||(maxima[other]==maxima[lane]&&indices[other]<indices[lane]) {maxima[lane]=maxima[other];indices[lane]=indices[other];}
        }
        workgroupBarrier();
    }
    if lane==0u {
        chosen=indices[0];pivots[k]=chosen;
        var column_scale=0.0;
        for(var row=0u;row<n;row+=1u) {column_scale=max(column_scale,abs(matrix[row*n+k]));}
        if !finite(maxima[0])||maxima[0]<=max(params.values.x,params.values.z*column_scale) {atomicOr(&status,16u);}
    }
    workgroupBarrier();
    if atomicLoad(&status)==0u {
        for(var col=lane;col<n;col+=64u) {let a=factors[k*n+col];factors[k*n+col]=factors[chosen*n+col];factors[chosen*n+col]=a;}
    }
    storageBarrier();workgroupBarrier();
    if atomicLoad(&status)==0u {
        let pivot=factors[k*n+k];for(var row=k+1u+lane;row<n;row+=64u) {factors[row*n+k]/=pivot;}
    }
}
@compute @workgroup_size(8,8,1)
fn gxtb_response_lu_update_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    if !valid() {atomicOr(&status,1u);return;}let n=params.counts.x;let k=params.counts.y;
    if gid.x>=n||gid.y>=n||gid.x<=k||gid.y<=k||atomicLoad(&status)!=0u {return;}
    let index=gid.y*n+gid.x;factors[index]-=factors[gid.y*n+k]*factors[k*n+gid.x];
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_lu_solve_main(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3<u32>) {
    if !valid() {atomicOr(&status,1u);return;}let n=params.counts.x;let transpose=params.counts.z==1u;
    if group.x>=1u {return;}
    var rhs_gauge=0.0;
    if params.values.w==1.0 {rhs_gauge=select(states[0].solve.x,states[0].solve.y,transpose);}
    for(var row=lane;row<n;row+=64u) {
        var b=select(states[row].solve.x,states[row].solve.y,transpose);
        if params.values.w==1.0&&row+1u<n {b-=rhs_gauge;}
        write_solution(row,transpose,b);
    }
    storageBarrier();workgroupBarrier();
    if !transpose && lane==0u {
        for(var k=0u;k<n;k+=1u) {let p=pivots[k];if p>=n {atomicOr(&status,1u);continue;}
            let b=solution(k,false);write_solution(k,false,solution(p,false));write_solution(p,false,b);
        }
    }
    storageBarrier();workgroupBarrier();
    // Forward L or U^T solve. Reductions and storage barriers are unconditional.
    for(var row=0u;row<n;row+=1u) {
        var sum=0.0;var error=0.0;
        for(var col=lane;col<row;col+=64u) {
            let coefficient=select(factors[row*n+col],factors[col*n+row],transpose);
            let value=coefficient*solution(col,transpose)-error;let next=sum+value;error=(next-sum)-value;sum=next;
        }
        scratch[lane]=sum-error;workgroupBarrier();
        for(var stride=32u;stride>0u;stride/=2u) {if lane<stride {scratch[lane]+=scratch[lane+stride];}workgroupBarrier();}
        if lane==0u {let diag=select(1.0,factors[row*n+row],transpose);write_solution(row,transpose,(solution(row,transpose)-scratch[0])/diag);}
        storageBarrier();workgroupBarrier();
    }
    // Backward U or L^T solve.
    for(var step=0u;step<n;step+=1u) {
        let row=n-1u-step;var sum=0.0;var error=0.0;
        for(var col=row+1u+lane;col<n;col+=64u) {
            let coefficient=select(factors[row*n+col],factors[col*n+row],transpose);
            let value=coefficient*solution(col,transpose)-error;let next=sum+value;error=(next-sum)-value;sum=next;
        }
        scratch[lane]=sum-error;workgroupBarrier();
        for(var stride=32u;stride>0u;stride/=2u) {if lane<stride {scratch[lane]+=scratch[lane+stride];}workgroupBarrier();}
        if lane==0u {let diag=select(factors[row*n+row],1.0,transpose);write_solution(row,transpose,(solution(row,transpose)-scratch[0])/diag);}
        storageBarrier();workgroupBarrier();
    }
    if transpose && lane==0u {
        for(var step=0u;step<n;step+=1u) {let k=n-1u-step;let p=pivots[k];if p>=n {continue;}
            let b=solution(k,true);write_solution(k,true,solution(p,true));write_solution(p,true,b);
        }
    }
    storageBarrier();workgroupBarrier();
    if params.values.w==1.0&&lane==0u {
        write_solution(n-1u,transpose,solution(n-1u,transpose)+rhs_gauge);
    }
    storageBarrier();workgroupBarrier();
    for(var row=lane;row<n;row+=64u) {
        var sum=0.0;var error=0.0;var norm=0.0;
        for(var col=0u;col<n;col+=1u) {
            let a=select(matrix[row*n+col],matrix[col*n+row],transpose);let value=a*solution(col,transpose);
            let y=value-error;let t=sum+y;error=(t-sum)-y;sum=t;norm+=abs(value);
        }
        let b=select(states[row].solve.x,states[row].solve.y,transpose);
        let absolute_residual=abs(sum-error-b);
        let residual=max(absolute_residual/(norm+abs(b)+1.0e-20),absolute_residual/(1.0+abs(b)));
        if transpose {states[row].adjoints.w=residual;} else {states[row].adjoints.z=residual;}
        if !finite(residual)||!finite(solution(row,transpose))||residual>params.values.y {atomicOr(&status,32u);}
    }
}
