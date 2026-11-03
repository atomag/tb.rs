// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: revgxtb_cayley.wgsl
// Formula owners: wb97mv.rs::bipartite_cayley_occ and bipartite_cayley_pullback.
// @include ../revgxtb/precision.wgslinc
// Occupied count, virtual count, destination gradient offset, rounding mask.
@group(0) @binding(0) var<uniform> p:vec4<u32>;
// Coordinates are row-major (occupied, virtual).
@group(0) @binding(1) var<storage,read> x:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> input_a:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read> input_b:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> scratch:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> inverse:array<vec2<f32>>;
// Row-major [U11; U21], shape (occupied+virtual, occupied).
@group(0) @binding(6) var<storage,read_write> chart:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read_write> gradient:array<vec2<f32>>;
@group(0) @binding(8) var<storage,read_write> status:atomic<u32>;
fn rounding_mask()->u32{return p.w;}
@compute @workgroup_size(1)
fn revgxtb_cayley_cholesky_main(){
    for(var i=0u;i<p.x;i+=1u){for(var j=0u;j<=i;j+=1u){
        var value=scale_ff(ff(input_a[i*p.x+j]),0.25);if i==j{value=add_ff(value,number(1.0));}
        for(var k=0u;k<j;k+=1u){value=sub_ff(value,multiply_ff(ff(scratch[i*p.x+k]),ff(scratch[j*p.x+k])));}
        if i==j{
            if !greater_ff(value,number(0.0)) || !finite_ff(value){atomicOr(&status,1u);return;}
            scratch[i*p.x+j]=words(sqrt_ff(value));
        }else{scratch[i*p.x+j]=words(divide_ff(value,ff(scratch[j*p.x+j])));}
    }}
}
@compute @workgroup_size(64)
fn revgxtb_cayley_inverse_main(@builtin(global_invocation_id) id:vec3<u32>){
    let col=id.x;if col>=p.x || atomicLoad(&status)!=0u{return;}
    for(var row=0u;row<p.x;row+=1u){
        var value=number(select(0.0,1.0,row==col));
        for(var k=0u;k<row;k+=1u){value=sub_ff(value,multiply_ff(ff(scratch[row*p.x+k]),ff(inverse[k*p.x+col])));}
        inverse[row*p.x+col]=words(divide_ff(value,ff(scratch[row*p.x+row])));
    }
    for(var step=0u;step<p.x;step+=1u){let row=p.x-1u-step;var value=ff(inverse[row*p.x+col]);
        for(var k=row+1u;k<p.x;k+=1u){value=sub_ff(value,multiply_ff(ff(scratch[k*p.x+row]),ff(inverse[k*p.x+col])));}
        value=divide_ff(value,ff(scratch[row*p.x+row]));inverse[row*p.x+col]=words(value);
        if !finite_ff(value){atomicOr(&status,2u);}
    }
}
@compute @workgroup_size(64)
fn revgxtb_cayley_chart_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=id.x;if q>=(p.x+p.y)*p.x{return;}let row=q/p.x;let col=q%p.x;
    var value=number(0.0);
    if atomicLoad(&status)==0u{
        if row<p.x{value=scale_ff(ff(inverse[row*p.x+col]),2.0);if row==col{value=sub_ff(value,number(1.0));}}
        else{let a=row-p.x;for(var i=0u;i<p.x;i+=1u){value=add_ff(value,multiply_ff(ff(x[i*p.y+a]),ff(inverse[i*p.x+col])));}}
    }
    chart[q]=words(value);
}
@compute @workgroup_size(1)
fn revgxtb_cayley_rank_main(){
    if atomicLoad(&status)!=0u{return;}
    var norm2=number(0.0);for(var q=0u;q<p.x*p.y;q+=1u){norm2=add_ff(norm2,square_ff(ff(x[q])));}
    if greater_ff(FloatFloat(3.9000000953674316,-9.5367433061710476e-8),norm2){return;}
    // U11 is symmetric. Its squared eigenvalues equal those of U11^T U11.
    for(var q=0u;q<p.x*p.x;q+=1u){scratch[q]=chart[q];}
    for(var sweep=0u;sweep<96u;sweep+=1u){var largest=0.0;
        for(var a=0u;a<p.x;a+=1u){for(var b=a+1u;b<p.x;b+=1u){
            let off=ff(scratch[a*p.x+b]);largest=max(largest,abs(off.hi));if abs(off.hi)<1e-25{continue;}
            let difference=sub_ff(ff(scratch[b*p.x+b]),ff(scratch[a*p.x+a]));
            let root=sqrt_ff(add_ff(square_ff(difference),scale_ff(square_ff(off),4.0)));var t=number(1.0);
            if difference.hi!=0.0 || difference.lo!=0.0 {var signed_root=root;if difference.hi<0.0 || (difference.hi==0.0 && difference.lo<0.0){signed_root=negate_ff(root);}
                t=divide_ff(scale_ff(off,2.0),add_ff(difference,signed_root));}
            let cosine=divide_ff(number(1.0),sqrt_ff(add_ff(number(1.0),square_ff(t))));let sine=multiply_ff(t,cosine);
            scratch[a*p.x+a]=words(sub_ff(ff(scratch[a*p.x+a]),multiply_ff(t,off)));
            scratch[b*p.x+b]=words(add_ff(ff(scratch[b*p.x+b]),multiply_ff(t,off)));
            scratch[a*p.x+b]=vec2<f32>(0.0);scratch[b*p.x+a]=vec2<f32>(0.0);
            for(var k=0u;k<p.x;k+=1u){if k!=a && k!=b{
                let ka=ff(scratch[k*p.x+a]);let kb=ff(scratch[k*p.x+b]);
                let va=sub_ff(multiply_ff(cosine,ka),multiply_ff(sine,kb));let vb=add_ff(multiply_ff(sine,ka),multiply_ff(cosine,kb));
                scratch[k*p.x+a]=words(va);scratch[a*p.x+k]=words(va);scratch[k*p.x+b]=words(vb);scratch[b*p.x+k]=words(vb);
            }}
        }}
        if largest<1e-24{break;}
    }
    for(var i=0u;i<p.x;i+=1u){let eigenvalue=square_ff(ff(scratch[i*p.x+i]));
        if !finite_ff(eigenvalue) || greater_equal_ff(FloatFloat(1.000000013351432e-10,-1.3351431923585892e-18),eigenvalue){atomicOr(&status,4u);}}
}
// input_a is the stacked [M1;M2] in row-major (occupied+virtual, occupied).
@compute @workgroup_size(64)
fn revgxtb_cayley_rhs_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=id.x;if q>=p.x*p.x{return;}let i=q/p.x;let j=q%p.x;var sum=number(0.0);
    for(var a=0u;a<p.y;a+=1u){sum=add_ff(sum,multiply_ff(ff(x[i*p.y+a]),ff(input_a[(p.x+a)*p.x+j])));}
    scratch[q]=words(add_ff(ff(input_a[q]),scale_ff(sum,0.5)));
}
// input_b is W1, scratch is B*W1. Output order matches CPU coordinates i*v+a.
@compute @workgroup_size(64)
fn revgxtb_cayley_pullback_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=id.x;if q>=p.x*p.y{return;}let i=q/p.y;let a=q%p.y;var sum=number(0.0);
    for(var j=0u;j<p.x;j+=1u){
        let w2=sub_ff(ff(input_a[(p.x+a)*p.x+j]),scale_ff(ff(scratch[a*p.x+j]),0.5));
        let term=sub_ff(multiply_ff(w2,ff(inverse[i*p.x+j])),scale_ff(multiply_ff(ff(chart[(p.x+a)*p.x+j]),ff(input_b[i*p.x+j])),0.5));
        sum=add_ff(sum,term);
    }
    gradient[p.z+q]=words(scale_ff(sum,4.0));
}
