// SPDX-License-Identifier: LGPL-3.0-or-later
// Four-history inverse multisecant for the density-dependent orbital root K=0.
// s is the actually applied OV rotation; y=K_previous-K_current. Solve
// (Y^T Y + lambda I) gamma=Y^T K, then d=K+(S-Y)gamma. A scalar positive
// inverse cannot represent simultaneous stiff and negative response modes.
// Only OV rotations enter the history. The frame changes have no first-order
// OV connection ([OV,OV] is block diagonal) within the existing trust radius.
// Header scalar matches spectral_terminal_control's first vec4. Resetting its
// history-valid lane invalidates the entire history without a matrix upload.
struct Params {n:u32,m:u32,occupied:u32,cols:u32,floor:f32,zero:f32,r1:f32,r2:f32};
struct History {
    scalar:vec4<f32>, // base inverse, valid, coefficient maximum, regularizer
    counts:vec4<u32>, // valid secants, next ring slot, reserved
    weights:vec4<f32>,
    data:array<f32>, // K_previous, four s planes, four y planes
};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> h:array<f32>;
@group(0) @binding(2) var<storage,read_write> direction:array<f32>;
@group(0) @binding(4) var<storage,read_write> history:History;
// 128 lanes * 20 scalars = 10 KiB, below the baseline workgroup-storage limit.
var<workgroup> gram:array<vec4<f32>,640>;
fn finite4(x:vec4<f32>)->bool {
    return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));
}
@compute @workgroup_size(256)
fn spectral_terminal_multisecant_tangent_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    let index=gid.x;let square=params.n*params.n;
    if index>=square {return;}
    let i=index/params.n;let j=index%params.n;
    let di=h[i*params.n+i];let dj=h[j*params.n+j];let gap=dj-di;
    let eta=0.0013810679*(1.0+max(abs(di),abs(dj)));
    let hij=0.5*(h[index]+h[j*params.n+i]);
    // The secant needs the full change in K. Clipping two residuals at the
    // same bound erases their difference. Only the applied rotation is bounded.
    var k=hij*gap/(gap*gap+eta*eta);
    if i==j || (i<params.occupied)==(j<params.occupied) {k=0.0;}
    if history.scalar.y!=0.0 {
        let slot=history.counts.y%4u;
        history.data[(1u+slot)*square+index]=-0.5*direction[index];
        history.data[(5u+slot)*square+index]=history.data[index]-k;
    } else {
        for(var slot=0u;slot<4u;slot+=1u) {
            history.data[(1u+slot)*square+index]=0.0;
            history.data[(5u+slot)*square+index]=0.0;
        }
    }
    history.data[index]=k;
}
@compute @workgroup_size(128)
fn spectral_terminal_multisecant_reduce_main(@builtin(local_invocation_index) lane:u32) {
    let square=params.n*params.n;
    let initialized=history.scalar.y!=0.0;
    let count=select(0u,min(history.counts.x+1u,4u),initialized);
    var sums:array<vec4<f32>,5>;var errors:array<vec4<f32>,5>;
    for(var index=lane;index<square;index+=128u) {
        var y=vec4<f32>(0.0);
        for(var col=0u;col<count;col+=1u) {y[col]=history.data[(5u+col)*square+index];}
        for(var row=0u;row<5u;row+=1u) {
            var factor=history.data[index];if row<4u {factor=y[row];}
            let adjusted=factor*y-errors[row];let next=sums[row]+adjusted;
            errors[row]=(next-sums[row])-adjusted;sums[row]=next;
        }
    }
    for(var row=0u;row<5u;row+=1u) {gram[row*128u+lane]=sums[row]-errors[row];}
    workgroupBarrier();
    for(var stride=64u;stride>0u;stride/=2u) {
        if lane<stride {
            for(var row=0u;row<5u;row+=1u) {gram[row*128u+lane]+=gram[row*128u+lane+stride];}
        }
        workgroupBarrier();
    }
    if lane==0u {
        var a:array<vec4<f32>,4>;var rhs=gram[512u];var scale=0.0;
        for(var row=0u;row<4u;row+=1u) {a[row]=gram[row*128u];scale=max(scale,a[row][row]);}
        // Relative Tikhonov damping bounds the condition number when history
        // vectors become collinear near a converged orbital root.
        let regularizer=max(1.0e-6*scale,1.0e-30);
        var valid=finite4(rhs)&&finite4(vec4<f32>(scale));
        for(var row=0u;row<count;row+=1u) {a[row][row]+=regularizer;valid=valid&&finite4(a[row]);}
        for(var k=0u;k<count;k+=1u) {
            var pivot=k;
            for(var row=k+1u;row<count;row+=1u) {if abs(a[row][k])>abs(a[pivot][k]) {pivot=row;}}
            let swapped=a[k];a[k]=a[pivot];a[pivot]=swapped;
            let swapped_rhs=rhs[k];rhs[k]=rhs[pivot];rhs[pivot]=swapped_rhs;
            let diagonal=a[k][k];
            if abs(diagonal)<1.0e-35 || !finite4(vec4<f32>(diagonal)) {valid=false;break;}
            a[k]/=diagonal;rhs[k]/=diagonal;
            for(var row=0u;row<count;row+=1u) {
                if row==k {continue;}
                let factor=a[row][k];a[row]-=factor*a[k];rhs[row]-=factor*rhs[k];
            }
        }
        valid=valid&&finite4(rhs);
        var weights=vec4<f32>(0.0);if valid {weights=rhs;}
        for(var col=count;col<4u;col+=1u) {weights[col]=0.0;}
        let maximum=max(max(abs(weights.x),abs(weights.y)),max(abs(weights.z),abs(weights.w)));
        // Reject a numerically unbounded extrapolation; the unchanged terminal
        // certificate still decides acceptance after the resulting correction.
        if maximum>1.0e4 {weights=vec4<f32>(0.0);}
        let next_slot=select(0u,(history.counts.y+1u)%4u,initialized);
        history.counts=vec4<u32>(count,next_slot,0u,0u);
        history.weights=weights;history.scalar=vec4<f32>(1.0,1.0,maximum,regularizer);
    }
}
@compute @workgroup_size(64)
fn spectral_terminal_multisecant_scale_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let index=gid.y*nwg.x*64u+gid.x;let square=params.n*params.n;if index>=square {return;}
    var step=history.data[index];var correction=0.0;
    for(var col=0u;col<history.counts.x;col+=1u) {
        let value=history.weights[col]*(history.data[(1u+col)*square+index]-history.data[(5u+col)*square+index]);
        let adjusted=value-correction;let next=step+adjusted;correction=(next-step)-adjusted;step=next;
    }
    direction[index]=-2.0*clamp(step-correction,-0.015625,0.015625);
}
