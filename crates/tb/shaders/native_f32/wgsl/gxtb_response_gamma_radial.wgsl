// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: gxtb_response_gamma_radial.wgsl
// Formula owners: exchange/periodic/truncated.rs::Radial and ::mfx.
// SI149 kernel and fixed-radius C2 Hermite continuation; all derivatives on GPU.
// @include ../../../../algebra/shaders/float_float_rounded.wgslinc
struct Law { poly0:vec2<f32>,poly1:vec2<f32>,poly2:vec2<f32>,beta:vec2<f32>,hardness:vec2<f32>, }
@group(0) @binding(0) var<uniform> p:vec4<u32>;
@group(0) @binding(1) var<storage,read> geometry:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> tasks:array<vec4<u32>>;
@group(0) @binding(3) var<storage,read> adjoint:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> records:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(6) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> displacement:array<vec2<f32>>;
@group(0) @binding(8) var<storage,read_write> pair_base:array<vec2<f32>>;
@group(0) @binding(9) var<storage,read_write> slope_over_r:array<vec2<f32>>;
@group(0) @binding(10) var<storage,read> laws:array<Law>;
@group(0) @binding(11) var<storage,read> shells:array<vec4<u32>>;
fn rounding_mask()->u32 {return p.w;}
fn scalar(index:u32)->FloatFloat {return ff(geometry[index]);}

// Isolated SI149 and BO correction. p = (shell count, local extent, atom count, zero).
@group(0) @binding(12) var<storage,read_write> charge_slope:array<f32>;
@group(0) @binding(13) var<storage,read_write> rotation_slope:array<f32>;

fn molecular_hardness(x:FloatFloat, y:FloatFloat, a:u32, b:u32) -> FloatFloat {
    if a == b { return multiply_ff(x,scalar(7u)); }
    // The released SI150 table contains only geometric and harmonic means.
    let xi = max_ff(scalar(a+1u),scalar(b+1u));
    let product = multiply_ff(x,y);
    var average = number(0.0);
    if xi.hi == 1.0 { average = sqrt_ff(product); }
    else { average = divide_ff(scale_ff(product,2.0),add_ff(x,y)); }
    let angular = sqrt_ff(multiply_ff(scalar(a+2u),scalar(b+2u)));
    return multiply_ff(average,angular);
}

fn molecular_onsite(s:u32, t:u32, a:u32, b:u32, owner:vec4<u32>) -> FloatFloat {
    let local = shells[s].y;
    let other = shells[t].y;
    let prefactor = multiply_ff(scalar(2u),scalar(a+4u+other));
    let derivative = scale_ff(prefactor,-0.5);
    let lhs = multiply_ff(derivative,scalar(a+3u));
    let rhs = multiply_ff(derivative,scalar(b+3u));
    let offset = (local*p.y+other)*p.x;
    for (var k=0u; k<owner.y; k++) {
        var value = number(0.0);
        if k == local { value = lhs; }
        if k == other { value = add_ff(value,rhs); }
        charge_slope[offset+owner.x+k] = round_ff(value);
    }
    if s == t {
        // A spherical shell contains 2*l+1 AOs. The s shell has no rotation.
        var norm = number(0.0);
        if shells[s].w > 1u { norm = rational(1.0,2.0*f32(shells[s].w)); }
        slope_over_r[s] = vec2<f32>(round_ff(scalar(a+3u)),round_ff(norm));
        let rotation = round_ff(multiply_ff(add_ff(lhs,rhs),norm));
        for (var k=0u; k<owner.y; k++) {
            rotation_slope[local*p.x+owner.x+k] = select(0.0,rotation,k==local);
        }
    }
    return prefactor;
}

@compute @workgroup_size(64)
fn gxtb_molecular_exchange_main(@builtin(global_invocation_id) gid:vec3<u32>,
                                @builtin(num_workgroups) groups:vec3<u32>) {
    let index = gid.x + gid.y*groups.x*64u;
    let i = index/p.z;
    let j = index%p.z;
    if i>=p.z || j>i { return; }
    let left = tasks[i];
    let right = tasks[j];
    let ai = 8u+4u*i;
    let aj = 8u+4u*j;
    let shell_base = 8u+4u*p.z;
    let row = 1u+p.z+2u*i;
    let col = 1u+p.z+2u*j;
    var r2 = number(0.0);
    for (var axis=0u; axis<3u; axis++) {
        let x = FloatFloat(positions[row][axis],positions[row+1u][axis]);
        let y = FloatFloat(positions[col][axis],positions[col+1u][axis]);
        r2 = add_ff(r2,square_ff(sub_ff(x,y)));
    }
    let r = sqrt_ff(r2);
    var inv_r = number(0.0);
    if greater_ff(r2,number(1e-24)) { inv_r = divide_ff(number(1.0),r); }
    var bo = number(0.0);
    var bo_slope = number(0.0);
    var numerator = scalar(2u);
    var dn = number(0.0);
    var beta = number(0.0);
    var screening = number(1.0);
    if i != j {
        let high = max(left.z,right.z);
        let radius = scalar(shell_base+8u*p.x+high*(high+1u)/2u+min(left.z,right.z));
        let mean = scale_ff(add_ff(scalar(ai+1u),scalar(aj+1u)),0.5);
        let r0 = multiply_ff(multiply_ff(radius,scalar(0u)),mean);
        if !finite_ff(r0) || r0.hi<=0.0 { atomicOr(&status,16u); return; }
        let strength = scale_ff(add_ff(scalar(ai+2u),scalar(aj+2u)),0.5);
        let crad = sqrt_ff(multiply_ff(scalar(ai+3u),scalar(aj+3u)));
        let width = divide_ff(scalar(1u),r0);
        let arg = multiply_ff(sub_ff(crad,r),width);
        var erf_arg = erf_ff_positive(abs_ff(arg));
        if arg.hi<0.0 { erf_arg = negate_ff(erf_arg); }
        bo = multiply_ff(scale_ff(strength,0.5),add_scalar_ff(erf_arg,1.0));
        let dbo = multiply_ff(multiply_ff(scale_ff(strength,-0.5),scalar(4u)),width);
        bo_slope = multiply_ff(multiply_ff(dbo,exp_ff(negate_ff(square_ff(arg)))),inv_r);
        let omega_r = multiply_ff(scalar(3u),r);
        let tail = sub_ff(number(1.0),scalar(2u));
        numerator = add_ff(scalar(2u),multiply_ff(tail,erf_ff_positive(omega_r)));
        dn = multiply_ff(multiply_ff(multiply_ff(tail,scalar(4u)),scalar(3u)),exp_ff(negate_ff(square_ff(omega_r))));
        beta = add_ff(scalar(5u),multiply_ff(scalar(6u),r0));
        // Keep the exponential bounded for either sign of the screening law.
        screening = exp_ff(negate_ff(abs_ff(multiply_ff(beta,r))));
    }
    for (var s=left.x; s<left.x+left.y; s++) {
        let a = shell_base+8u*s;
        let x = multiply_ff(scalar(ai),scalar(a));
        for (var t=right.x; t<right.x+right.y; t++) {
            let b = shell_base+8u*t;
            let y = multiply_ff(scalar(aj),scalar(b));
            var prefactor = number(0.0);
            if i==j { prefactor = molecular_onsite(s,t,a,b,left); }
            if s<t { continue; }
            if x.hi<=0.0 || y.hi<=0.0 { atomicOr(&status,16u); return; }
            let h = molecular_hardness(x,y,a,b);
            // D = r + exp(-beta*r)/h. Carry 1/D as u/(r*u+v).
            var u = h;
            var v = screening;
            if beta.hi<0.0 { u = multiply_ff(h,screening); v = number(1.0); }
            let denominator = add_ff(multiply_ff(r,u),v);
            let gamma_value = divide_ff(multiply_ff(numerator,u),denominator);
            var second = prefactor;
            if i!=j {
                let dd = sub_ff(u,multiply_ff(beta,v));
                let dg = divide_ff(sub_ff(multiply_ff(dn,u),multiply_ff(gamma_value,dd)),denominator);
                let slope = multiply_ff(dg,inv_r);
                if !finite_ff(slope) || !finite_ff(bo_slope) { atomicOr(&status,16u); return; }
                pair_base[s*p.x+t] = vec2<f32>(round_ff(slope),round_ff(bo_slope));
                second = sub_ff(gamma_value,scale_ff(bo,4.0));
            }
            if !finite_ff(gamma_value) || !finite_ff(second) { atomicOr(&status,16u); return; }
            // Upper triangle holds Gamma and either onsite alpha*Lambda0 or Gamma-4*BO.
            pair_base[t*p.x+s] = vec2<f32>(round_ff(gamma_value),round_ff(second));
        }
    }
}
struct Jet {value:FloatFloat, first:FloatFloat, second:FloatFloat,}
fn radial(r:FloatFloat,beta:FloatFloat,hardness:FloatFloat)->Jet {
    let alpha=scalar(2u);let omega=scalar(3u);let omr=multiply_ff(omega,r);
    let tail=sub_ff(number(1.0),alpha);
    let a=add_ff(alpha,multiply_ff(tail,erf_ff_positive(omr)));
    let da=multiply_ff(multiply_ff(multiply_ff(tail,scalar(4u)),omega),exp_ff(negate_ff(square_ff(omr))));
    let dda=scale_ff(multiply_ff(multiply_ff(square_ff(omega),r),da),-2.0);
    let q=divide_ff(exp_ff(negate_ff(multiply_ff(beta,r))),hardness);
    let d=add_ff(r,q);let dd=sub_ff(number(1.0),multiply_ff(beta,q));
    let value=divide_ff(a,d);
    let first=divide_ff(sub_ff(da,multiply_ff(value,dd)),d);
    let second=divide_ff(sub_ff(sub_ff(dda,scale_ff(multiply_ff(dd,first),2.0)),
        multiply_ff(multiply_ff(square_ff(beta),q),value)),d);
    return Jet(value,first,second);
}
@compute @workgroup_size(64)
fn gxtb_gamma_image_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let pair=gid.x+gid.y*groups.x*64u;
    let n=p.z;if pair>=n*n {return;}
    let i=pair/n;let j=pair%n;if j>i {return;}
    let row=1u+n+2u*i;let col=1u+n+2u*j;
    var delta:array<FloatFloat,3>;
    var fractional:array<FloatFloat,3>;
    for(var a=0u;a<3u;a++) {
        delta[a]=sub_ff(FloatFloat(positions[row][a],positions[row+1u][a]),FloatFloat(positions[col][a],positions[col+1u][a]));
    }
    for(var a=0u;a<3u;a++) {
        var f=number(0.0);
        for(var b=0u;b<3u;b++) {f=add_ff(f,multiply_ff(scalar(14u+3u*a+b),delta[b]));}
        if !finite_ff(f)||abs(f.hi)>=1099511627776.0 {atomicOr(&status,16u);return;}
        let rest=add_scalar_ff(f,-round(f.hi));fractional[a]=add_scalar_ff(rest,-round(round_ff(rest)));
    }
    for(var a=0u;a<3u;a++) {
        var v=number(0.0);
        for(var b=0u;b<3u;b++) {v=add_ff(v,multiply_ff(scalar(5u+3u*b+a),fractional[b]));}
        delta[a]=v;
    }
    var found=false;
    let offset=4u*pair;
    displacement[offset+3u]=vec2<f32>(-1.0,0.0);
    for(var pos=23u;pos<arrayLength(&geometry);pos+=3u) {
        var length2=number(0.0);var v:array<FloatFloat,3>;
        for(var a=0u;a<3u;a++) {
            v[a]=sub_ff(delta[a],scalar(pos+a));length2=add_ff(length2,square_ff(v[a]));
        }
        if !greater_ff(square_ff(scalar(1u)),length2) {continue;}
        let r=sqrt_ff(length2);
        if found || (i!=j && greater_ff(number(1e-12),r)) {atomicOr(&status,16u);return;}
        found=true;
        for(var a=0u;a<3u;a++) {displacement[offset+a]=words(v[a]);}
        displacement[offset+3u]=words(r);
    }
}
@compute @workgroup_size(64)
fn gxtb_gamma_pair_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let k=gid.x+gid.y*groups.x*64u;if k>=p.x {return;}
    let task=tasks[k];
    let law=laws[task.z];
    let r=ff(displacement[4u*(shells[task.x].x*p.z+shells[task.y].x)+3u]);
    var value=number(0.0);var slope=number(0.0);
    if r.hi>=0.0 {
        if greater_equal_ff(scalar(0u),r) {
            let jet=radial(r,ff(law.beta),ff(law.hardness));value=jet.value;slope=jet.first;
        } else {
            let width=sub_ff(scalar(1u),scalar(0u));let y=divide_ff(sub_ff(scalar(1u),r),width);
            let a=ff(law.poly0);let b=ff(law.poly1);let c=ff(law.poly2);
            value=multiply_ff(multiply_ff(y,square_ff(y)),add_ff(a,multiply_ff(y,add_ff(b,multiply_ff(y,c)))));
            let derivative=add_ff(scale_ff(a,3.0),multiply_ff(y,add_ff(scale_ff(b,4.0),scale_ff(multiply_ff(y,c),5.0))));
            slope=negate_ff(divide_ff(multiply_ff(square_ff(y),derivative),width));
        }
    }
    if !finite_ff(value)||!finite_ff(slope) {atomicOr(&status,16u);return;}
    let packed=vec2<f32>(round_ff(value));
    pair_base[task.w*task.x+task.y]=packed;pair_base[task.w*task.y+task.x]=packed;
    var factor=number(0.0);if r.hi>0.0 {factor=divide_ff(slope,r);}
    slope_over_r[k]=words(factor);
}
@compute @workgroup_size(64)
fn gxtb_gamma_radial_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let k=gid.x+gid.y*groups.x*64u;if k>=p.x {return;}
    let task=tasks[k];let left=shells[task.x];let right=shells[task.y];let offset=4u*(left.x*p.z+right.x);
    var v:array<FloatFloat,3>;
    for(var a=0u;a<3u;a++) {v[a]=ff(displacement[offset+a]);}
    var weight=number(0.0);
    for(var mu=left.y;mu<left.z;mu+=1u) {
        for(var nu=right.y;nu<right.z;nu+=1u) {
            weight=add_ff(weight,add_ff(ff(adjoint[mu*p.y+nu]),ff(adjoint[nu*p.y+mu])));
        }
    }
    let factor=multiply_ff(weight,ff(slope_over_r[k]));
    if !finite_ff(factor) {atomicOr(&status,16u);}
    for(var a=0u;a<3u;a+=1u) {
        let g=multiply_ff(factor,v[a]);
        records[15u*k+a]=words(g);records[15u*k+3u+a]=words(negate_ff(g));
        for(var b=0u;b<3u;b+=1u) {records[15u*k+6u+3u*a+b]=words(multiply_ff(g,v[b]));}
    }
}
