// @include ../../../../algebra/shaders/float_float_rounded.wgslinc
@group(0) @binding(0) var<uniform> dims:vec4<u32>;
@group(0) @binding(1) var<storage,read> geometry:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> translations:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> membership:array<u32>;
@group(0) @binding(4) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(5) var<storage,read> lattice_indices:array<vec4<i32>>;
@group(0) @binding(6) var<storage,read_write> packed_images:array<vec4<i32>>;
@group(0) @binding(7) var<storage,read_write> tasks:array<u32>;
fn rounding_mask()->u32 {return dims.w;}
@compute @workgroup_size(64)
fn gxtb_ws_membership_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let pair=id.x+id.y*grid.x*64u;let n=dims.x;let images=dims.y;
    if pair>=n*n {return;}
    let left=1u+n+2u*(pair/n);let right=1u+n+2u*(pair%n);
    var delta:array<FloatFloat,3>;
    for(var a=0u;a<3u;a++) {
        delta[a]=sub_ff(FloatFloat(geometry[left][a],geometry[left+1u][a]),FloatFloat(geometry[right][a],geometry[right+1u][a]));
        if !finite_ff(delta[a]) {atomicOr(&status,4u);return;}
    }
    let row=pair*(images+1u);var count=0u;
    var minimum=number(0.0);var last=number(0.0);var previous=0u;
    let threshold=FloatFloat(1e-8,6.077471e-17);let tolerance=FloatFloat(0.01,2.2351742e-10);
    loop {
        var best=number(3.402823466e38);var selected=images;
        for(var candidate=0u;candidate<images;candidate++) {
            let hi=translations[2u*candidate];let lo=translations[2u*candidate+1u];
            var distance=number(0.0);
            for(var a=0u;a<3u;a++) {distance=add_ff(distance,square_ff(sub_ff(delta[a],FloatFloat(hi[a],lo[a]))));}
            if greater_ff(threshold,distance) {continue;}
            if count!=0u && (greater_ff(last,distance) || (!greater_ff(distance,last) && candidate<=previous)) {continue;}
            if greater_ff(best,distance) {best=distance;selected=candidate;}
        }
        if selected==images {break;}
        if count==0u {minimum=best;} else if greater_ff(sub_ff(best,minimum),tolerance) {break;}
        membership[row+1u+count]=selected;
        count++;previous=selected;last=best;
    }
    membership[row]=count;
    if count==0u {atomicOr(&status,2u);}
}
@compute @workgroup_size(64)
fn gxtb_ws_images_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let pair=id.x+id.y*grid.x*64u;if pair>=dims.x {return;}
    let row=pair*(dims.y+1u);
    for(var k=0u;k<membership[row];k++) {packed_images[dims.z+pair*dims.y+k]=lattice_indices[membership[row+1u+k]];}
}
@compute @workgroup_size(64)
fn gxtb_ws_counts_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=id.x+id.y*grid.x*64u;let slot=index*dims.z;
    if slot>=arrayLength(&tasks) {return;}
    let pair=(tasks[slot+2u]-dims.x)/dims.y;
    tasks[slot+3u]=membership[pair*(dims.y+1u)];
}
@group(0) @binding(8) var<storage,read> laws:array<vec4<f32>>;
@group(0) @binding(9) var<storage,read_write> tb_data:array<f32>;
@group(0) @binding(10) var<storage,read_write> aes_data:array<f32>;
@group(0) @binding(11) var<storage,read_write> shell_data:array<f32>;
@compute @workgroup_size(64)
fn gxtb_periodic_potential_inputs_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=id.x+id.y*grid.x*64u;let n=dims.x;
    if index<n {
        let pos=1u+n+2u*index;
        let atom=geometry[pos]+geometry[pos+1u];
        if atom.w<0.0 || any((bitcast<vec4<u32>>(atom)&vec4<u32>(0x7f800000u))==vec4<u32>(0x7f800000u)) {atomicOr(&status,4u);return;}
        for(var a=0u;a<3u;a++) {tb_data[4u*index+a]=atom[a];aes_data[4u*index+a]=atom[a];}
        aes_data[dims.z+index]=1.0+laws[index].x*(sqrt(atom.w+1e-12)-1e-6);
    }
    if index>=dims.y {return;}
    let law=laws[n+index];let atom=bitcast<u32>(laws[n+dims.y+index].x);
    let slot=1u+n+2u*atom;let cn=geometry[slot].w+geometry[slot+1u].w;
    let factor=sqrt(cn+1e-12)-1e-6;
    let hardness=law.z*(1.0+law.w*factor);
    if !(hardness>0.0) {atomicOr(&status,2u);return;}
    tb_data[dims.w+index]=hardness;
    shell_data[index]=law.x*(1.0+law.y*factor);
}
