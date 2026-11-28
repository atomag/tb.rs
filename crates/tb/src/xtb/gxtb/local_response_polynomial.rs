//! Finite-occupation invariant energy and its exact density derivatives.
//! Coefficients are external atom-only residual data. This module has no fitted
//! built-in table. The operator inherits the density/overlap chain rule in
//! local_response.rs.
use super::Block;

// Coordinates: charge s/p populations followed by spin s/p populations.
const POWERS: [[u8;4];18] = [
    [1,0,0,0],[0,1,0,0], [2,0,0,0],[1,1,0,0],[0,2,0,0],
    [3,0,0,0],[2,1,0,0],[1,2,0,0],[0,3,0,0],
    [0,0,2,0],[0,0,1,1],[0,0,0,2],
    [1,0,2,0],[1,0,1,1],[1,0,0,2],
    [0,1,2,0],[0,1,1,1],[0,1,0,2],
];
type Tensor = [[f64;3];3];

fn dot(a:&[f64;3],b:&[f64;3])->f64 { a.iter().zip(b).map(|(a,b)|a*b).sum() }
fn contract(a:&Tensor,b:&Tensor)->f64 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(a,b)|a*b).sum()
}
fn apply(a:&Tensor,b:&[f64;3])->[f64;3] {
    std::array::from_fn(|i|dot(&a[i],b))
}
fn product(a:&Tensor,b:&Tensor)->Tensor {
    std::array::from_fn(|i|std::array::from_fn(|j|(0..3).map(|k|a[i][k]*b[k][j]).sum()))
}
fn traceless_add(v:&mut Block,a:&Tensor,scale:f64) {
    let trace=(a[0][0]+a[1][1]+a[2][2])/3.0;
    for i in 0..3 { for j in 0..3 {
        v[i+1][j+1]+=scale*(a[i][j]-if i==j {trace}else{0.0});
    }}
}
fn vector_add(v:&mut Block,a:&[f64;3],scale:f64) {
    for i in 0..3 {v[0][i+1]+=scale*a[i];v[i+1][0]+=scale*a[i];}
}

/// Return derivatives with respect to charge/spin symmetric blocks and energy.
/// Off-diagonal entries use Tr(V dD), so vector derivatives carry a factor 1/2.
pub(super) fn evaluate(c:&Block,s:&Block,k:&[f64;40])->([Block;2],f64) {
    let pc=c[1][1]+c[2][2]+c[3][3];let ps=s[1][1]+s[2][2]+s[3][3];
    let x=[c[0][0],pc,s[0][0],ps];let powers=x.map(|v|[1.0,v,v*v,v*v*v]);
    let dc=[c[0][1],c[0][2],c[0][3]];let ds=[s[0][1],s[0][2],s[0][3]];
    let qc:Tensor=std::array::from_fn(|i|std::array::from_fn(|j|c[i+1][j+1]-if i==j {pc/3.0}else{0.0}));
    let qs:Tensor=std::array::from_fn(|i|std::array::from_fn(|j|s[i+1][j+1]-if i==j {ps/3.0}else{0.0}));
    let mut v=[[[0.0;4];4];2];let mut gx=[0.0;4];let mut e=k[0];
    for (term,exps) in POWERS.iter().enumerate() {
        let a=k[term+1];
        let value=(0..4).map(|i|powers[i][exps[i] as usize]).product::<f64>();
        e+=a*value;
        for j in 0..4 {if exps[j]>0 {
            let d=(0..4).map(|i|powers[i][(exps[i]-u8::from(i==j)) as usize]).product::<f64>();
            gx[j]+=a*f64::from(exps[j])*d;
        }}
    }
    let inv=[dot(&dc,&dc),contract(&qc,&qc),dot(&ds,&ds),contract(&qs,&qs)];
    let mut angular=[0.0;4];
    for i in 0..4 {
        let base=19+3*i;let a=k[base]+k[base+1]*x[0]+k[base+2]*x[1];
        e+=a*inv[i];gx[0]+=k[base+1]*inv[i];gx[1]+=k[base+2]*inv[i];angular[i]=a;
    }
    vector_add(&mut v[0],&dc,angular[0]);vector_add(&mut v[1],&ds,angular[2]);
    traceless_add(&mut v[0],&qc,2.0*angular[1]);traceless_add(&mut v[1],&qs,2.0*angular[3]);
    let mix=[dot(&dc,&ds),contract(&qc,&qs)];
    let ad=k[31]*x[2]+k[32]*x[3];let aq=k[33]*x[2]+k[34]*x[3];
    e+=ad*mix[0]+aq*mix[1];gx[2]+=k[31]*mix[0]+k[33]*mix[1];gx[3]+=k[32]*mix[0]+k[34]*mix[1];
    vector_add(&mut v[0],&ds,0.5*ad);vector_add(&mut v[1],&dc,0.5*ad);
    traceless_add(&mut v[0],&qs,aq);traceless_add(&mut v[1],&qc,aq);
    let qcdc=apply(&qc,&dc);let qsds=apply(&qs,&ds);let qcds=apply(&qc,&ds);
    let qc2=product(&qc,&qc);let qs2=product(&qs,&qs);
    e+=k[35]*dot(&dc,&qcdc)+k[36]*dot(&dc,&qsds)+k[37]*dot(&ds,&qcds)
        +k[38]*contract(&qc2,&qc)+k[39]*contract(&qc,&qs2);
    vector_add(&mut v[0],&qcdc,k[35]);vector_add(&mut v[0],&qsds,0.5*k[36]);
    vector_add(&mut v[1],&apply(&qs,&dc),0.5*k[36]);vector_add(&mut v[1],&qcds,k[37]);
    let outer_cc=std::array::from_fn(|i|std::array::from_fn(|j|dc[i]*dc[j]));
    let outer_ss=std::array::from_fn(|i|std::array::from_fn(|j|ds[i]*ds[j]));
    let outer_cs=std::array::from_fn(|i|std::array::from_fn(|j|0.5*(dc[i]*ds[j]+ds[i]*dc[j])));
    traceless_add(&mut v[0],&outer_cc,k[35]);traceless_add(&mut v[1],&outer_cs,k[36]);
    traceless_add(&mut v[0],&outer_ss,k[37]);traceless_add(&mut v[0],&qc2,3.0*k[38]);
    traceless_add(&mut v[0],&qs2,k[39]);
    let cross=product(&qc,&qs);let sym=std::array::from_fn(|i|std::array::from_fn(|j|cross[i][j]+cross[j][i]));
    traceless_add(&mut v[1],&sym,k[39]);
    v[0][0][0]+=gx[0];v[1][0][0]+=gx[2];
    for i in 1..4 {v[0][i][i]+=gx[1];v[1][i][i]+=gx[3];}
    (v,e)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_invariant_potentials_integrate_to_their_scalars() {
        let charge: Block = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                0.1 * ((i + j + 1) as f64).sin() + if i == j { 0.7 } else { 0.0 }
            })
        });
        let spin: Block =
            std::array::from_fn(|i| std::array::from_fn(|j| 0.08 * ((i + j + 2) as f64).cos()));
        let direction: Block =
            std::array::from_fn(|i| std::array::from_fn(|j| 0.1 * ((i * j + 1) as f64).cos()));

        for term in 0..40 {
            let mut coefficients = [0.0; 40];
            coefficients[term] = 0.1;
            let (_, energy) = evaluate(&charge, &spin, &coefficients);
            for channel in 0..2 {
                let evaluate_at = |distance: f64| {
                    let mut state = [charge, spin];
                    for (row, tangent) in state[channel].iter_mut().zip(direction) {
                        for (value, delta) in row.iter_mut().zip(tangent) {
                            *value += distance * delta;
                        }
                    }
                    evaluate(&state[0], &state[1], &coefficients)
                };
                // The potential is quadratic along this line. Two Gauss points integrate it exactly.
                let offset = 0.5 / 3.0_f64.sqrt();
                let integral: f64 = [0.5 - offset, 0.5 + offset]
                    .into_iter()
                    .map(|distance| {
                        let (potential, _) = evaluate_at(distance);
                        potential[channel]
                            .iter()
                            .flatten()
                            .zip(direction.iter().flatten())
                            .map(|(value, delta)| 0.5 * value * delta)
                            .sum::<f64>()
                    })
                    .sum();
                assert!((evaluate_at(1.0).1 - energy - integral).abs() < 1e-13, "term {term}");
            }
            let reversed_spin = spin.map(|row| row.map(|value| -value));
            assert!((evaluate(&charge, &reversed_spin, &coefficients).1 - energy).abs() < 1e-14);
        }
    }
}
