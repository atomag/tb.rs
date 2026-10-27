//! Finite cyclic-translation orbital space for explicit physics audits.
//! A k/-k pair is represented by real/imaginary orbitals with equal integer
//! occupations. Allowed anti-Hermitian rotations commute with translations.
//! See PySCF pbc k2gamma and symmetry-restricted gen_g_hop; this only changes
//! the variational space, never the finite BvK physical energy/Fock operator.
use super::*;
use nalgebra::Complex;

fn hermitian_spectrum(h:&DMatrix<Complex<f64>>)->(Vec<f64>,DMatrix<Complex<f64>>) {
    let m=h.nrows();assert_eq!(h.ncols(),m);assert!((h-h.adjoint()).norm()<1e-10);
    // [Re H,-Im H; Im H,Re H] is real symmetric. Each complex eigenvector
    // appears as two real vectors related by multiplication by i.
    let real=Array2::from_shape_fn((2*m,2*m),|(i,j)|match(i<m,j<m){
        (true,true)|(false,false)=>h[(i%m,j%m)].re,
        (true,false)=>-h[(i,j-m)].im,(false,true)=>h[(i-m,j)].im});
    let(e,u)=solve_generalized_eigenvalue_with_solver(&real,&Array2::eye(2*m),ScfEigensolver::Sygvd).unwrap();
    let mut q=Vec::<Vec<Complex<f64>>>::new();let mut values=Vec::new();
    for rank in 0..2*m {
        let mut v=(0..m).map(|i|Complex::new(u[[i,rank]],u[[m+i,rank]])).collect::<Vec<_>>();
        for _ in 0..2 {for old in &q {
            let dot=old.iter().zip(&v).map(|(a,b)|a.conj()*b).sum::<Complex<f64>>();
            for (x,&y) in v.iter_mut().zip(old){*x-=dot*y;}
        }}
        let norm=v.iter().map(|x|x.norm_sqr()).sum::<f64>().sqrt();
        if norm<1e-7 {continue;}
        for x in &mut v {*x/=norm;}q.push(v);values.push(e[rank]);
        if q.len()==m {break;}
    }
    assert_eq!(q.len(),m);
    let v=DMatrix::from_fn(m,m,|i,j|q[j][i]);
    let d=DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(m,values.iter().map(|&x|Complex::new(x,0.))));
    assert!((h*&v-&v*d).norm()<1e-10,"embedded Hermitian residual");
    assert!((&v.adjoint()*&v-DMatrix::identity(m,m)).norm()<1e-10);
    (values,v)
}

pub(super) struct CellGroup {
    pub mesh:[usize;3],
    pub cells:Vec<[usize;3]>,
    pub aos:Vec<Vec<usize>>,
}
impl CellGroup {
    pub fn new(reference:&Structure,actual:&Structure,basis:&BasisSet)->Self {
        let r=reference.lattice.as_ref().unwrap().vectors;let inv=r.try_inverse().unwrap();
        let relation=inv*actual.lattice.as_ref().unwrap().vectors;
        let mesh=std::array::from_fn(|a| {let v=relation[(a,a)];assert!(v>=1.0 && (v-v.round()).abs()<1e-8);v.round() as usize});
        for i in 0..3 {for j in 0..3 {if i!=j {assert!(relation[(i,j)].abs()<1e-8);}}}
        let cells=(0..mesh[0]).flat_map(|x|(0..mesh[1]).flat_map(move|y|(0..mesh[2]).map(move|z|[x,y,z]))).collect::<Vec<_>>();
        assert_eq!(actual.natoms,cells.len()*reference.natoms);
        let mut atoms=vec![usize::MAX;actual.natoms];
        for (i,p) in actual.positions.iter().enumerate() {
            let mut matched=None;
            for j in 0..reference.natoms {
                if actual.elements[i]!=reference.elements[j]{continue;}
                let f=inv*(p-reference.positions[j]);let q=f.map(|x|x.round());
                if (r*(f-q)).norm()<1e-7 {
                    assert!(matched.is_none());
                    let xyz:[usize;3]=std::array::from_fn(|a|(q[a] as i64).rem_euclid(mesh[a] as i64) as usize);
                    matched=Some((((xyz[0]*mesh[1]+xyz[1])*mesh[2]+xyz[2])*reference.natoms+j,i));
                }
            }
            let (slot,iat)=matched.unwrap();assert_eq!(atoms[slot],usize::MAX);atoms[slot]=iat;
        }
        let mut aa=vec![Vec::new();actual.natoms];
        for i in 0..basis.nao(){aa[basis.sh2at[basis.ao2sh[i]]].push(i);}
        let aos=atoms.chunks_exact(reference.natoms).map(|cs|cs.iter().flat_map(|&i|aa[i].iter().copied()).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(aos.iter().all(|x|x.len()==aos[0].len()));
        Self{mesh,cells,aos}
    }
    pub fn index(&self,p:[usize;3])->usize {(p[0]*self.mesh[1]+p[1])*self.mesh[2]+p[2]}
    fn add(&self,a:[usize;3],b:[usize;3])->usize {self.index(std::array::from_fn(|i|(a[i]+b[i])%self.mesh[i]))}
    pub fn maps(&self)->[Vec<usize>;3] {
        std::array::from_fn(|axis| {
            let mut out=vec![0;self.cells.len()*self.aos[0].len()];let mut shift=[0;3];shift[axis]=1;
            for (c,&position) in self.cells.iter().enumerate(){let other=self.add(position,shift);
                for (&a,&b) in self.aos[c].iter().zip(&self.aos[other]){out[a]=b;}
            }out
        })
    }
    fn blocks(&self,a:&Array2<f64>)->Vec<Array2<f64>> {
        let m=self.aos[0].len();let count=self.cells.len();
        self.cells.iter().map(|&shift| {
            let mut block=Array2::zeros((m,m));
            for (r,&position) in self.cells.iter().enumerate(){let t=self.add(position,shift);
                for i in 0..m {for j in 0..m {block[[i,j]]+=a[[self.aos[r][i],self.aos[t][j]]]/count as f64;}}
            }block
        }).collect()
    }
    fn character(&self,k:[usize;3],r:[usize;3])->Complex<f64> {
        let phase=std::f64::consts::TAU*(0..3).map(|a|k[a] as f64*r[a] as f64/self.mesh[a] as f64).sum::<f64>();
        Complex::new(phase.cos(),phase.sin())
    }
    fn sector(&self,blocks:&[Array2<f64>],k:[usize;3])->DMatrix<Complex<f64>> {
        let m=self.aos[0].len();let mut out=DMatrix::zeros(m,m);
        for (b,&r) in blocks.iter().zip(&self.cells){let phase=self.character(k,r);
            for i in 0..m {for j in 0..m {out[(i,j)]+=phase*b[[i,j]];}}
        }out
    }
}
struct Band { value:f64, columns:Vec<usize>, sector:usize }
pub(super) struct TranslationSlater {
    pub c:Array2<f64>,
    pub occupations:Array1<f64>,
    bands:Vec<Band>,
    pub one_body_occupation_penalty:f64,
}
impl TranslationSlater {
    pub fn from_operator(group:&CellGroup,s:&Array2<f64>,f:&Array2<f64>,occupied:usize)->Self {
        let sb=group.blocks(s);let fb=group.blocks(f);
        let m=group.aos[0].len();let count=group.cells.len();let n=m*count;
        assert!(occupied>0 && occupied<n);
        let mut c=Array2::zeros((n,n));let mut bands=Vec::new();let mut offset=0;
        for (kid,&k) in group.cells.iter().enumerate() {
            let negative=group.index(std::array::from_fn(|a|(group.mesh[a]-k[a])%group.mesh[a]));
            if kid>negative {continue;}
            let sk=group.sector(&sb,k);let fk=group.sector(&fb,k);
            assert!((&sk-sk.adjoint()).norm()<1e-9 && (&fk-fk.adjoint()).norm()<1e-9);
            let (values,vectors)=if kid==negative {
                let sr=Array2::from_shape_fn((m,m),|(i,j)|sk[(i,j)].re);
                let fr=Array2::from_shape_fn((m,m),|(i,j)|fk[(i,j)].re);
                let (values,v)=solve_generalized_eigenvalue_with_solver(&fr,&sr,ScfEigensolver::Sygvd).unwrap();
                (values.to_vec(),DMatrix::from_fn(m,m,|i,j|Complex::new(v[[i,j]],0.)))
            } else {
                let lower=sk.clone().cholesky().expect("positive Bloch overlap").l();
                let inv=lower.try_inverse().unwrap();let h=&inv*&fk*inv.adjoint();
                let (ev,v)=hermitian_spectrum(&((&h+h.adjoint())*Complex::new(0.5,0.)));
                (ev,inv.adjoint()*v)
            };
            let err=(&fk*&vectors-&sk*&vectors*DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(m,values.iter().map(|&v|Complex::new(v,0.))))).norm();
            assert!(err<1e-10,"Bloch eigenpair residual {err:e}");
            let mult=if kid==negative {1}else{2};
            for b in 0..m {
                let columns=if mult==1 {vec![offset+b]}else{vec![offset+b,offset+m+b]};
                for (cell,&position) in group.cells.iter().enumerate(){let phase=group.character(k,position);
                    for mu in 0..m {let z=phase*vectors[(mu,b)]*(mult as f64/count as f64).sqrt();
                        c[[group.aos[cell][mu],columns[0]]]=z.re;
                        if mult==2 {c[[group.aos[cell][mu],columns[1]]]=z.im;}
                    }
                }
                bands.push(Band{value:values[b],columns,sector:kid});
            }
            offset+=mult*m;
        }
        assert_eq!(offset,n);assert!(norm_matrix(&(c.t().dot(s).dot(&c)-Array2::<f64>::eye(n)))<1e-9);
        // Choose the minimum frozen one-body energy under pure real k/-k
        // paired occupation and exact total count. A split pair is reported
        // as a constrained-occupation penalty; it is never silently smeared.
        let width=occupied+1;let mut cost=vec![f64::INFINITY;width];cost[0]=0.;
        let mut takes=vec![false;bands.len()*width];
        for (i,b) in bands.iter().enumerate(){let d=b.columns.len();let old=cost.clone();
            for filled in d..=occupied {let candidate=old[filled-d]+b.value*d as f64;
                if candidate<old[filled] {cost[filled]=candidate;takes[i*width+filled]=true;}else{cost[filled]=old[filled];}
            }
        }
        let mut occ=Array1::zeros(n);let mut left=occupied;
        for i in (0..bands.len()).rev(){if takes[i*width+left]{for &j in &bands[i].columns{occ[j]=2.;}left-=bands[i].columns.len();}}
        assert_eq!(left,0);assert_eq!(occ.sum(),2.*occupied as f64);
        let mut all=bands.iter().flat_map(|b|std::iter::repeat_n(b.value,b.columns.len())).collect::<Vec<_>>();
        all.sort_by(f64::total_cmp);let penalty=cost[occupied]-all[..occupied].iter().sum::<f64>();
        assert!(penalty>=-1e-10);
        Self{c,occupations:occ,bands,one_body_occupation_penalty:penalty}
    }
    pub fn density(&self)->Array2<f64>{let mut cf=self.c.clone();for(mut col,&f)in cf.columns_mut().into_iter().zip(&self.occupations){col*=f;}cf.dot(&self.c.t())}
    pub fn modes(&self,frame:&Frame)->Vec<Vec<(usize,f64)>> {
        let n=self.c.nrows();let mut index=vec![usize::MAX;n*n];
        for (a,d) in frame.directions.iter().enumerate(){index[d.i*n+d.j]=a;}
        let pair=|target:usize,source:usize,w:f64| {let(i,j,v)=if source<target{(source,target,w)}else{(target,source,-w)};
            let id=index[i*n+j];assert_ne!(id,usize::MAX);(id,v)};
        let mut modes=Vec::new();
        for i in &self.bands {if self.occupations[i.columns[0]]==0.{continue;}
            for a in &self.bands {if a.sector!=i.sector || self.occupations[a.columns[0]]!=0.{continue;}
                assert_eq!(i.columns.len(),a.columns.len());
                if i.columns.len()==1 {modes.push(vec![pair(a.columns[0],i.columns[0],1.)]);}
                else {let w=std::f64::consts::FRAC_1_SQRT_2;
                    modes.push(vec![pair(a.columns[0],i.columns[0],w),pair(a.columns[1],i.columns[1],w)]);
                    modes.push(vec![pair(a.columns[1],i.columns[0],w),pair(a.columns[0],i.columns[1],-w)]);
                }
            }
        }modes
    }
}
pub(super) fn lift(x:&[f64],modes:&[Vec<(usize,f64)>],size:usize)->Vec<f64> {
    assert_eq!(x.len(),modes.len());let mut y=vec![0.;size];
    for(&v,m)in x.iter().zip(modes){for &(i,w) in m {y[i]+=v*w;}}y
}
pub(super) fn restrict(x:&[f64],modes:&[Vec<(usize,f64)>])->Vec<f64> {
    modes.iter().map(|m|m.iter().map(|&(i,w)|x[i]*w).sum()).collect()
}

#[test]
fn hermitian_embedding_recovers_complex_spectrum_and_degeneracy() {
    let mut h=DMatrix::<Complex<f64>>::zeros(4,4);
    h[(0,0)]=Complex::new(2.,0.);h[(1,1)]=Complex::new(3.,0.);
    h[(0,1)]=Complex::new(0.,1.);h[(1,0)]=Complex::new(0.,-1.);
    h[(2,2)]=Complex::new(1.,0.);h[(3,3)]=Complex::new(1.,0.);
    let (values,_)=hermitian_spectrum(&h);
    let expected=[1.,1.,(5.-5.0_f64.sqrt())/2.,(5.+5.0_f64.sqrt())/2.];
    for (a,b) in values.iter().zip(expected){assert!((a-b).abs()<1e-12);}
}

#[test]
fn translation_slater_preserves_nonorthogonal_metric() {
    let group=CellGroup{mesh:[3,1,1],cells:vec![[0,0,0],[1,0,0],[2,0,0]],
        aos:vec![vec![0,1],vec![2,3],vec![4,5]]};
    let s=Array2::from_shape_fn((6,6),|(i,j)|if i==j{1.3}else if i%2==j%2{0.08}else{0.025});
    let f=Array2::from_shape_fn((6,6),|(i,j)|if i==j{if i%2==0{-0.7}else{0.8}}else if i%2==j%2{-0.07}else{0.04});
    let slater=TranslationSlater::from_operator(&group,&s,&f,3);let p=slater.density();
    assert!(((&p*&s.t()).sum()-6.).abs()<1e-12);
    assert!(norm_matrix(&(p.dot(&s).dot(&p)-&p*2.))<1e-12);
    let frame=Frame::from_slater(vec![slater.c.clone()],vec![slater.occupations.clone()],vec![p],&s,&[f]).unwrap();
    let modes=slater.modes(&frame);
    let x=(0..modes.len()).map(|i|0.03*(i+1)as f64).collect::<Vec<_>>();
    let full=lift(&x,&modes,frame.directions.len());let(c,p)=frame.rotated(&full,0.4).unwrap();
    assert!(norm_matrix(&(c[0].t().dot(&s).dot(&c[0])-Array2::<f64>::eye(6)))<1e-12);
    assert!(norm_matrix(&(p[0].dot(&s).dot(&p[0])-&p[0]*2.))<1e-12);
    for map in group.maps(){assert!(max_abs(&(shifted(&p[0],&map)-&p[0]))<1e-12);}
}

#[test]
fn paired_translation_rotations_preserve_pure_density_and_metric() {
    let cells=vec![[0,0,0],[1,0,0],[2,0,0]];let aos=vec![vec![0,1],vec![2,3],vec![4,5]];
    let group=CellGroup{mesh:[3,1,1],cells,aos};let s=Array2::<f64>::eye(6);
    let f=Array2::from_shape_fn((6,6),|(i,j)|if i==j {if i%2==0 {-1.}else{1.}}else if i%2==j%2{-0.1}else{0.03});
    let slater=TranslationSlater::from_operator(&group,&s,&f,3);
    let p=slater.density();let frame=Frame::from_slater(vec![slater.c.clone()],vec![slater.occupations.clone()],vec![p.clone()],&s,&[f]).unwrap();
    let modes=slater.modes(&frame);assert!(modes.len()>=3);
    let x=(0..modes.len()).map(|i|0.1*((i+1)as f64).sin()).collect::<Vec<_>>();
    let full=lift(&x,&modes,frame.directions.len());assert!((norm(&full)-norm(&x)).abs()<1e-12);
    let(c,p)=frame.rotated(&full,0.2).unwrap();
    assert!(norm_matrix(&(c[0].t().dot(&s).dot(&c[0])-Array2::<f64>::eye(6)))<1e-12);
    assert!(norm_matrix(&(p[0].dot(&s).dot(&p[0])-&p[0]*2.))<1e-12);
    for map in group.maps(){assert!(max_abs(&(shifted(&p[0],&map)-&p[0]))<1e-12);}
}
