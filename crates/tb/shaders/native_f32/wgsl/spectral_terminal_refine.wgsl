// Near-stationary orbital Newton correction. For H=C^T F C and d=diag(H),
// the linearized off-diagonal equation is H_ij+(d_i-d_j)K_ij=0.
// Tikhonov regularization at the f32 sqrt-epsilon scale avoids amplifying
// nearly-degenerate numerical noise. Metric retraction and an independent
// physical residual certificate are required; this is not a global eigensolver.
struct Params {
    n:u32, m:u32, inner:u32, cols:u32,
    diagonal_floor:f32, reserved0:f32, reserved1:f32, reserved2:f32,
};
struct ScfControl { flags:vec4<u32>, latch:vec4<u32>, energy:vec4<f32>, diagnostics:vec4<f32> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> h:array<f32>;
@group(0) @binding(2) var<storage,read_write> tangent:array<f32>;
@group(0) @binding(3) var<storage,read_write> eigenvalues:array<f32>;
@group(0) @binding(4) var<storage,read_write> control:ScfControl;
@group(0) @binding(5) var<storage,read> total_energy:array<vec2<f32>>;
@compute @workgroup_size(64)
fn spectral_terminal_tangent_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    let index=gid.x; if index>=params.n*params.n { return; }
    let i=index/params.n; let j=index%params.n;
    let di=h[i*params.n+i]; let dj=h[j*params.n+j];
    let gap=dj-di;
    // 4*sqrt(f32::EPSILON), in units of the local spectral scale.
    let regularizer=0.0013810679*(1.0+max(abs(di),abs(dj)));
    let hij=0.5*(h[index]+h[j*params.n+i]);
    let changes_occupation=(i<params.inner)!=(j<params.inner);
    var k=clamp(hij*gap/(gap*gap+regularizer*regularizer),-0.015625,0.015625);
    if i==j || !changes_occupation {k=0.0;}
    // Only occupied-virtual rotations change P. Reuse the compensated
    // C*(I-E/2) kernel with E=-2K for that physical tangent.
    tangent[index]=-2.0*k;
}
@compute @workgroup_size(64)
fn spectral_terminal_diagonal_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x; if i<params.n { eigenvalues[i]=h[i*params.n+i]; }
}
@compute @workgroup_size(1)
fn spectral_terminal_begin_main() {
    if control.flags.z!=0u && control.flags.w==0u { control.flags.x=1u; }
}
@compute @workgroup_size(1)
fn spectral_terminal_finish_main() {
    if control.flags.z!=0u && control.flags.w==0u {
        let current=total_energy[0];
        control.energy.x=current.x; control.energy.y=current.y;
        control.diagnostics.z=current.x; control.diagnostics.w=current.y;
        control.diagnostics.x=abs((current.x-control.energy.z)+(current.y-control.energy.w));
        control.flags.x=0u;
    }
}
