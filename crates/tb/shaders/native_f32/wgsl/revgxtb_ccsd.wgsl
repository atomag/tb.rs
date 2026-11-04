// SPDX-License-Identifier: MPL-2.0
// Canonical direct WGSL source: revgxtb_ccsd.wgsl
// Adapted from qc.rs/shaders/wgsl/molecular/ccsd/iterate.wgsl.
// Same restricted equations as crates/tb-revgxtb/src/ccsd.rs and PySCF rccsd/rintermediates.
// @include ../revgxtb/ccsd_params.wgslinc
// @include ../revgxtb/precision.wgslinc
// @include ../revgxtb/ccsd_shared.wgslinc
@compute @workgroup_size(64)
fn revgxtb_ccsd_initialize_main(@builtin(global_invocation_id) id:vec3<u32>) {
    let q=linear_id(id); if q>=p.alen { return; }
    if q<p.n1 { let i=q/p.v; let a=q%p.v; n_set(q,divide_ff(f(i,p.o+a),gap(i,a,false))); }
    else { let x=q-p.n1; let b=x%p.v; let a=(x/p.v)%p.v; let j=(x/(p.v*p.v))%p.o; let i=x/(p.o*p.v*p.v);
        n_set(q,divide_ff(g_ovov(i,a,j,b),add_ff(gap(i,a,false),gap(j,b,false)))); }
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_tau_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if stopped() { return; } let q=linear_id(id); if q>=p.n2 { return; }
    let b=q%p.v; let a=(q/p.v)%p.v; let j=(q/(p.v*p.v))%p.o; let i=q/(p.o*p.v*p.v);
    tau[q]=words(madd(t2(i,j,a,b),t1(i,a),t1(j,b)));
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_f_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if stopped() { return; } let q=linear_id(id);
    if q<p.o*p.o {
        let k=q/p.o; let i=q%p.o; var x=f(k,i);
        for(var l=0u;l<p.o;l+=1u){for(var c=0u;c<p.v;c+=1u){for(var d=0u;d<p.v;d+=1u){x=madd(x,theta(k,c,l,d),tau_at(i,l,c,d));}}}
        if k==i { x=sub_ff(x,e_at(p.eps+i)); } w_set(p.foo+q,x);
        for(var c=0u;c<p.v;c+=1u){x=madd(x,f(k,p.o+c),t1(i,c));}
        for(var l=0u;l<p.o;l+=1u){for(var c=0u;c<p.v;c+=1u){x=madd(x,sub_ff(scale_ff(g_ovoo(l,c,k,i),2.0),g_ovoo(k,c,l,i)),t1(l,c));}}
        w_set(p.loo+q,x);
    }
    if q<p.v*p.v {
        let a=q/p.v; let c=q%p.v; var x=f(p.o+a,p.o+c);
        for(var k=0u;k<p.o;k+=1u){for(var l=0u;l<p.o;l+=1u){for(var d=0u;d<p.v;d+=1u){x=msub(x,theta(k,c,l,d),tau_at(k,l,a,d));}}}
        if a==c {x=sub_ff(x,add_ff(e_at(p.eps+p.o+a),ff(p.shift)));} w_set(p.fvv+q,x);
        for(var k=0u;k<p.o;k+=1u){x=msub(x,f(k,p.o+c),t1(k,a));for(var d=0u;d<p.v;d+=1u){
            x=madd(x,sub_ff(scale_ff(g_ovvv(k,d,a,c),2.0),g_ovvv(k,c,a,d)),t1(k,d));}}
        w_set(p.lvv+q,x);
    }
    if q<p.n1 {
        let k=q/p.v; let c=q%p.v; var x=f(k,p.o+c);
        for(var l=0u;l<p.o;l+=1u){for(var d=0u;d<p.v;d+=1u){x=madd(x,theta(k,c,l,d),t1(l,d));}}
        w_set(p.fov+q,x);
    }
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_w_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if stopped() { return; } let q=linear_id(id);
    if q<p.o*p.o*p.o*p.o {
        let j=q%p.o; let i=(q/p.o)%p.o; let l=(q/(p.o*p.o))%p.o; let k=q/(p.o*p.o*p.o);
        var x=g_oooo(k,i,l,j);
        for(var c=0u;c<p.v;c+=1u){x=madd(x,g_ovoo(l,c,k,i),t1(j,c));x=madd(x,g_ovoo(k,c,l,j),t1(i,c));
            for(var d=0u;d<p.v;d+=1u){x=madd(x,g_ovov(k,c,l,d),tau_at(i,j,c,d));}}
        w_set(p.woooo+q,x);
    }
    if q<p.n2 {
        let c=q%p.v; let i=(q/p.v)%p.o; let k=(q/(p.v*p.o))%p.o; let a=q/(p.v*p.o*p.o);
        var x=g_ovvo(k,c,a,i); var y=g_oovv(k,i,a,c);
        for(var d=0u;d<p.v;d+=1u){x=madd(x,g_ovvv(k,c,a,d),t1(i,d));y=madd(y,g_ovvv(k,d,a,c),t1(i,d));}
        for(var l=0u;l<p.o;l+=1u){
            x=msub(x,g_ovoo(k,c,l,i),t1(l,a));y=msub(y,g_ovoo(l,c,k,i),t1(l,a));
            for(var d=0u;d<p.v;d+=1u){let g=g_ovov(l,d,k,c);let h=g_ovov(l,c,k,d);
                let half=scale_ff(t2(i,l,d,a),0.5);let prod=multiply_ff(t1(i,d),t1(l,a));
                x=msub(x,g,add_ff(half,prod));x=madd(x,sub_ff(g,scale_ff(h,0.5)),t2(i,l,a,d));y=msub(y,h,add_ff(half,prod));}}
        w_set(p.wvoov+q,x);w_set(p.wvovo+q,y);
    }
}
// The two factored virtual ladder actions, without an explicit Wvvvv tensor.
@compute @workgroup_size(64)
fn revgxtb_ccsd_ladder_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if stopped() { return; } let q=linear_id(id);
    if q<p.n2 {
        let b=q%p.v;let a=(q/p.v)%p.v;let j=(q/(p.v*p.v))%p.o;let i=q/(p.o*p.v*p.v);var x=number(0.0);
        for(var c=0u;c<p.v;c+=1u){for(var d=0u;d<p.v;d+=1u){x=madd(x,tau_at(i,j,c,d),g_vvvv(a,c,b,d));}}
        virtual_action[q]=words(x);
    }
    if q<p.o*p.o*p.o*p.v {
        let b=q%p.v;let k=(q/p.v)%p.o;let j=(q/(p.v*p.o))%p.o;let i=q/(p.o*p.o*p.v);var x=number(0.0);
        for(var c=0u;c<p.v;c+=1u){for(var d=0u;d<p.v;d+=1u){x=madd(x,tau_at(i,j,c,d),g_ovvv(k,c,b,d));}}
        ovvv_action[q]=words(x);
    }
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_singles_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if stopped() { return; } let q=linear_id(id);if q>=p.n1{return;}let i=q/p.v;let a=q%p.v;var x=f(i,p.o+a);
    for(var c=0u;c<p.v;c+=1u){x=madd(x,w_at(p.fvv+a*p.v+c),t1(i,c));}
    for(var k=0u;k<p.o;k+=1u){x=msub(x,w_at(p.foo+k*p.o+i),t1(k,a));
        for(var c=0u;c<p.v;c+=1u){let prod=multiply_ff(t1(k,a),t1(i,c));x=msub(x,scale_ff(f(k,p.o+c),2.0),prod);
            let mixed=add_ff(sub_ff(scale_ff(t2(k,i,c,a),2.0),t2(i,k,c,a)),prod);
            x=madd(x,w_at(p.fov+k*p.v+c),mixed);x=madd(x,sub_ff(scale_ff(g_ovvo(k,c,a,i),2.0),g_oovv(k,i,a,c)),t1(k,c));
            for(var d=0u;d<p.v;d+=1u){x=madd(x,sub_ff(scale_ff(g_ovvv(k,d,a,c),2.0),g_ovvv(k,c,a,d)),tau_at(i,k,c,d));}
            for(var l=0u;l<p.o;l+=1u){x=madd(x,sub_ff(g_ovoo(k,c,l,i),scale_ff(g_ovoo(l,c,k,i),2.0)),tau_at(k,l,a,c));}}}
    n_set(q,divide_ff(x,gap(i,a,true)));
}
fn doubles_side(i:u32,j:u32,a:u32,b:u32)->FloatFloat {
    var x=number(0.0);
    for(var c=0u;c<p.v;c+=1u){x=madd(x,g_ovvv(i,a,c,b),t1(j,c));x=madd(x,w_at(p.lvv+a*p.v+c),t2(i,j,c,b));}
    for(var k=0u;k<p.o;k+=1u){x=msub(x,g_ovoo(i,a,j,k),t1(k,b));x=msub(x,w_at(p.loo+k*p.o+i),t2(k,j,a,b));
        let y=((i*p.o+j)*p.o+k)*p.v+b;x=msub(x,t1(k,a),ff(ovvv_action[y]));
        for(var c=0u;c<p.v;c+=1u){x=msub(x,g_oovv(k,i,b,c),multiply_ff(t1(k,a),t1(j,c)));
            x=msub(x,g_ovvo(k,c,a,i),multiply_ff(t1(j,c),t1(k,b)));
            x=madd(x,sub_ff(scale_ff(voov(a,k,i,c),2.0),vovo(a,k,i,c)),t2(k,j,c,b));
            x=msub(x,voov(a,k,i,c),t2(k,j,b,c));x=msub(x,vovo(b,k,i,c),t2(k,j,a,c));}}
    return x;
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_doubles_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if stopped(){return;}let q=linear_id(id);if q>=p.n2{return;}
    let b=q%p.v;let a=(q/p.v)%p.v;let j=(q/(p.v*p.v))%p.o;let i=q/(p.o*p.v*p.v);
    if i*p.v+a<j*p.v+b{return;}
    var x=add_ff(g_ovov(i,a,j,b),ff(virtual_action[q]));x=add_ff(x,add_ff(doubles_side(i,j,a,b),doubles_side(j,i,b,a)));
    for(var k=0u;k<p.o;k+=1u){for(var l=0u;l<p.o;l+=1u){x=madd(x,w_at(p.woooo+((k*p.o+l)*p.o+i)*p.o+j),tau_at(k,l,a,b));}}
    x=divide_ff(x,add_ff(gap(i,a,true),gap(j,b,true)));n_set(p.n1+q,x);
    if i*p.v+a!=j*p.v+b{n_set(p.n1+t2_index(j,i,b,a),x);}
}
