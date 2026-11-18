// Canonical direct WGSL source: gxtb_h1_anisotropy_field_main.wgsl
// Separately named released-binary g-xTB static-H1 field kernel.
// Host-prepared CSR adjacency preserves pair/image ownership and reduction order.

const ERF_P: f32 = 0.3275911;
const ERF_A1: f32 = 0.254829592;
const ERF_A2: f32 = -0.284496736;
const ERF_A3: f32 = 1.421413741;
const ERF_A4: f32 = -1.453152027;
const ERF_A5: f32 = 1.061405429;

struct H1FieldParams {
    atom_count: u32,
    term_count: u32,
    pair_count: u32,
    reserved0: u32,
    steepness: f32,
    reserved1: f32,
    reserved2: f32,
    reserved3: f32,
};

struct H1FieldPair {
    atoms: vec2<u32>,
    scale_reference: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: H1FieldParams;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> term_pairs: array<u32>;
@group(0) @binding(3) var<storage, read> pairs: array<H1FieldPair>;
@group(0) @binding(4) var<storage, read> pair_geometry: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> field: array<vec4<f32>>;

fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if magnitude == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5)))
    );
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    if value < 0.0 {
        return -result;
    }
    return result;
}

@compute @workgroup_size(64)
fn gxtb_periodic_h1_anisotropy_field_main(@builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>) {
    let atom = id.x + id.y * groups.x * 64u;
    if atom >= params.atom_count { return; }
    var sum = vec3<f32>(0.0);
    var correction = vec3<f32>(0.0);
    for (var other = 0u; other < params.atom_count; other++) {
        if other == atom { continue; }
        let first = max(atom, other);
        let second = min(atom, other);
        let coeff = pairs[offsets[first] * params.pair_count + offsets[second]].scale_reference;
        let first_slot = 1u + params.atom_count + 2u * first;
        let second_slot = 1u + params.atom_count + 2u * second;
        let delta_hi = field[first_slot].xyz - field[second_slot].xyz;
        let delta_lo = field[first_slot + 1u].xyz - field[second_slot + 1u].xyz;
        for (var image = 0u; image < params.term_count; image++) {
            if pair_geometry[2u * image].w < 0.0 { continue; }
            let delta = (delta_hi - pair_geometry[2u * image].xyz)
                + (delta_lo - pair_geometry[2u * image + 1u].xyz);
            let squared = dot(delta, delta);
            if squared <= params.reserved2 || squared > params.reserved1 { continue; }
            let count = 0.5 * (1.0 + portable_erf(-params.steepness * (sqrt(squared) - coeff.y)));
            let contribution = select(1.0, -1.0, first == atom) * coeff.x * count * delta;
            let adjusted = contribution - correction;
            let next = sum + adjusted;
            correction = (next - sum) - adjusted;
            sum = next;
        }
    }
    field[1u + atom] = vec4<f32>(sum, 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_h1_anisotropy_field_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let atom = invocation.x;
    if atom >= params.atom_count {
        return;
    }
    var value = vec3<f32>(0.0);
    var term_index = offsets[atom];
    let end = offsets[atom + 1u];
    while term_index < end {
        let pair_index = term_pairs[term_index];
        let pair = pairs[pair_index];
        let displacement = pair_geometry[pair_index].xyz;
        let distance = sqrt(dot(displacement, displacement));
        let argument = -params.steepness * (distance - pair.scale_reference.y);
        let count = 0.5 * (1.0 + portable_erf(argument));
        let sign = select(1.0, -1.0, pair.atoms.x == atom);
        let signed_prefactor = sign * pair.scale_reference.x * count;
        value = fma(vec3<f32>(signed_prefactor), displacement, value);
        term_index += 1u;
    }
    field[atom] = vec4<f32>(value, 0.0);
}
struct Response { grad:vec4<f32>, sigma:array<vec4<f32>,3> }
@group(0) @binding(6) var<storage,read> adjoints:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read_write> records:array<Response>;
@group(0) @binding(8) var<uniform> layout_offset:vec4<u32>;
@group(0) @binding(9) var<storage,read_write> status:atomic<u32>;
var<workgroup> partial:array<Response,64>;
fn adjoint(atom:u32)->vec3<f32> {
    var result=vec3<f32>(0.0);
    for(var axis=0u;axis<3u;axis++) {
        let term=adjoints[layout_offset.x+3u*atom+axis];
        result[axis]=term.x+term.y;
    }
    return result;
}
fn finite(value:vec4<f32>)->bool {
    return all((bitcast<vec4<u32>>(value)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));
}
@compute @workgroup_size(64)
fn gxtb_periodic_h1_field_gradient_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32) {
    let owner=group.x+group.y*grid.x;
    if owner>=params.atom_count {return;}
    var result:Response;
    for(var other=0u;other<params.atom_count;other++) {
        if owner==other {continue;}
        let first=max(owner,other);let second=min(owner,other);
        let left=1u+params.atom_count+2u*first;
        let right=1u+params.atom_count+2u*second;
        let high=field[left].xyz-field[right].xyz;
        let low=field[left+1u].xyz-field[right+1u].xyz;
        let coeff=pairs[offsets[first]*params.pair_count+offsets[second]].scale_reference;
        let adj=adjoint(second)-adjoint(first);
        for(var image=lane;image<params.term_count;image+=64u) {
            if pair_geometry[2u * image].w < 0.0 { continue; }
            let delta=(high-pair_geometry[2u*image].xyz)+(low-pair_geometry[2u*image+1u].xyz);
            let r2=dot(delta,delta);
            if r2<=params.reserved2 || r2>params.reserved1 {continue;}
            let distance=sqrt(r2);
            let argument=params.steepness*(distance-coeff.y);
            let count=0.5*(1.0+portable_erf(-argument));
            let slope=-params.steepness*exp(-argument*argument)/1.772453850905516;
            let grad=coeff.x*(count*adj+slope*dot(adj,delta)/distance*delta);
            result.grad+=vec4<f32>(select(-grad,grad,owner==first),0.0);
            if owner==first {
                for(var axis=0u;axis<3u;axis++) {result.sigma[axis]+=vec4<f32>(grad[axis]*delta,0.0);}
            }
        }
    }
    partial[lane]=result;
    workgroupBarrier();
    for(var stride=32u;stride!=0u;stride/=2u) {
        if lane<stride {
            partial[lane].grad+=partial[lane+stride].grad;
            for(var axis=0u;axis<3u;axis++) {partial[lane].sigma[axis]+=partial[lane+stride].sigma[axis];}
        }
        workgroupBarrier();
    }
    if lane==0u {
        let value=partial[0];
        if !finite(value.grad)||!finite(value.sigma[0])||!finite(value.sigma[1])||!finite(value.sigma[2]) {
            atomicOr(&status,8u);return;
        }
        records[owner]=value;
    }
}
