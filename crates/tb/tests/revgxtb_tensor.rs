//! Independent polynomial and finite-difference checks of the tensor-train core.
use tb::xtb::revgxtb::{TensorCore,TensorTrain};

fn train() -> TensorTrain {
    // E(t)=0.7 t0^3 t1^2 -0.3 t0 t1 t2 +0.2 t2^4.
    let mut a=vec![0.;5*3];let mut b=vec![0.;5*3*3];let mut c=vec![0.;5*3];
    a[3]=0.7*0.75;a[9]=0.7*0.25;a[4]=-0.3;a[2]=0.2;
    b[0]=0.5;b[18]=0.5;b[9+4]=1.;b[8]=1.;
    c[0]=1.;c[3+1]=1.;c[2]=3./8.;c[6+2]=4./8.;c[12+2]=1./8.;
    TensorTrain::new(vec![TensorCore::new(1,3,5,a).unwrap(),TensorCore::new(3,3,5,b).unwrap(),
        TensorCore::new(3,1,5,c).unwrap()],vec![0.4,0.2,-0.1],vec![0.5,0.7,1.2]).unwrap()
}
fn analytic(x:&[f64;3])->(f64,[f64;3],[[f64;3];3]) {
    let scales=[0.5,0.7,1.2];let [a,b,c]=[(x[0]-0.4)/scales[0],(x[1]-0.2)/scales[1],(x[2]+0.1)/scales[2]];
    let e=0.7*a.powi(3)*b*b-0.3*a*b*c+0.2*c.powi(4);
    let mut g=[2.1*a*a*b*b-0.3*b*c,1.4*a.powi(3)*b-0.3*a*c,-0.3*a*b+0.8*c.powi(3)];
    let mut h=[[4.2*a*b*b,4.2*a*a*b-0.3*c,-0.3*b],
        [4.2*a*a*b-0.3*c,1.4*a.powi(3),-0.3*a],[-0.3*b,-0.3*a,2.4*c*c]];
    for i in 0..3 {g[i]/=scales[i];for j in 0..3 {h[i][j]/=scales[i]*scales[j];}}
    (e,g,h)
}
#[test]
fn tensor_energy_gradient_and_hessian_match_independent_polynomial() {
    let model=train();let mut work=vec![0.;model.workspace_len()];
    for k in 0..25 {
        let x=[0.4+0.45*(k as f64+0.2).sin(),0.2+0.63*(k as f64+0.5).cos(),-0.1+1.08*(k as f64+0.7).sin()];
        let d=[0.23,-0.14,0.31];let mut g=[0.;3];let mut hv=[0.;3];
        let e=model.evaluate_into(&x,&d,&mut work,&mut g,&mut hv).unwrap();let (er,gr,hr)=analytic(&x);
        assert!((e-er).abs()<2e-14);
        for i in 0..3 {assert!((g[i]-gr[i]).abs()<2e-13);
            assert!((hv[i]-(0..3).map(|j|hr[i][j]*d[j]).sum::<f64>()).abs()<2e-12);}
    }
}
#[test]
fn tensor_directional_derivatives_finite_difference() {
    let m=train();let x=[0.63,-0.17,0.28];let d=[0.21,-0.12,0.13];let h=2e-5;
    let mut w=vec![0.;m.workspace_len()];let mut g=[0.;3];let mut hv=[0.;3];
    m.evaluate_into(&x,&d,&mut w,&mut g,&mut hv).unwrap();
    let plus=std::array::from_fn::<_,3,_>(|i|x[i]+h*d[i]);let minus=std::array::from_fn::<_,3,_>(|i|x[i]-h*d[i]);
    let mut gp=[0.;3];let mut gm=[0.;3];let mut unused=[0.;3];
    let ep=m.evaluate_into(&plus,&[0.;3],&mut w,&mut gp,&mut unused).unwrap();
    let em=m.evaluate_into(&minus,&[0.;3],&mut w,&mut gm,&mut unused).unwrap();
    assert!(((ep-em)/(2.*h)-g.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).abs()<1e-9);
    for i in 0..3 {assert!(((gp[i]-gm[i])/(2.*h)-hv[i]).abs()<1e-9);}
}
#[test]
fn tensor_cube_chart_chain_rule_and_empty_occupation_are_finite() {
    let m=train().with_cube_root_coordinates(0.001).unwrap();
    let x=[0.13,0.31,0.27];let d=[0.11,-0.07,0.09];let step=1e-5;
    let mut w=vec![0.;m.workspace_len()];let mut g=[0.;3];let mut hv=[0.;3];
    m.evaluate_into(&x,&d,&mut w,&mut g,&mut hv).unwrap();
    let plus=std::array::from_fn::<_,3,_>(|i|x[i]+step*d[i]);
    let minus=std::array::from_fn::<_,3,_>(|i|x[i]-step*d[i]);
    let mut gp=[0.;3];let mut gm=[0.;3];let mut scratch=[0.;3];
    let ep=m.evaluate_into(&plus,&d,&mut w,&mut gp,&mut scratch).unwrap();
    let em=m.evaluate_into(&minus,&d,&mut w,&mut gm,&mut scratch).unwrap();
    assert!(((ep-em)/(2.*step)-g.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).abs()<2e-9);
    for i in 0..3 {assert!(((gp[i]-gm[i])/(2.*step)-hv[i]).abs()<2e-8);}
    let edge=[-0.1,-0.5,-1.3];
    let e=m.evaluate_into(&edge,&d,&mut w,&mut g,&mut hv).unwrap();
    assert!(e.is_finite() && g.iter().chain(&hv).all(|v|v.is_finite()));
    assert!(train().with_cube_root_coordinates(0.).is_err());
}
#[test]
fn tensor_domain_shape_and_nonfinite_are_errors() {
    assert!(TensorCore::new(0,1,1,vec![]).is_err());assert!(TensorCore::new(1,33,1,vec![0.;33]).is_err());
    assert!(TensorCore::new(1,1,1,vec![f64::NAN]).is_err());
    assert!(TensorTrain::new(vec![],vec![],vec![]).is_err());
    let a=TensorCore::new(1,2,1,vec![1.;2]).unwrap();let b=TensorCore::new(3,1,1,vec![1.;3]).unwrap();
    assert!(TensorTrain::new(vec![a,b],vec![0.;2],vec![1.;2]).is_err());
    let m=train();let mut w=vec![0.;m.workspace_len()];let mut g=[0.;3];let mut h=[0.;3];
    assert!(m.evaluate_into(&[5.,0.,0.],&[0.;3],&mut w,&mut g,&mut h).is_err());
    assert!(m.evaluate_into(&[0.;3],&[f64::NAN;3],&mut w,&mut g,&mut h).is_err());
    assert!(m.evaluate_into(&[0.;3],&[0.;3],&mut [],&mut g,&mut h).is_err());
    let overflow=TensorTrain::new(vec![TensorCore::new(1,1,1,vec![f64::MAX]).unwrap(),
        TensorCore::new(1,1,1,vec![f64::MAX]).unwrap()],vec![0.;2],vec![1.;2]).unwrap();
    let mut w=vec![0.;overflow.workspace_len()];
    assert!(overflow.evaluate_into(&[0.;2],&[0.;2],&mut w,&mut [0.;2],&mut [0.;2]).is_err());
}
