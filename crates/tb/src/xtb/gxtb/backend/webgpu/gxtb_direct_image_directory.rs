use super::*;
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct Group {
    shells_atoms:[u32;4],
    range_mode:[u32;4],
    limits:[f32;4],
    extra:[f32;4],
}
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct Image {
    shift:[i32;4],
    high:[f32;4],
    low:[f32;4],
}
pub(super) struct Domain {
    norm:[f64;3],
    images:Vec<Image>,
    groups:Vec<Group>,
    pub(super) extent:usize,
}
pub(super) struct Directory {
    groups:wgpu::Buffer,
    images:wgpu::Buffer,
    selected:wgpu::Buffer,
}
fn split(x:f64)->[f32;2] {
    let high=x as f32;[high,(x-f64::from(high)) as f32]
}
impl Domain {
    pub(super) fn new(cell:&Matrix3<f64>,indices:impl IntoIterator<Item=[i32;3]>)->Result<Self> {
        let inverse=cell.try_inverse().ok_or_else(||Error::InvalidInput("singular integral image cell".into()))?;
        let mut images=Vec::new();
        for index in indices {
            let shift=cell*Vector3::from(index.map(f64::from));
            let high=std::array::from_fn(|a|if a<3 {split(shift[a])[0]} else {0.0});
            let low=std::array::from_fn(|a|if a<3 {split(shift[a])[1]} else {0.0});
            images.push(Image{shift:[index[0],index[1],index[2],0],high,low});
        }
        Ok(Self{norm:std::array::from_fn(|a|inverse.row(a).norm()),images,groups:Vec::new(),extent:0})
    }
    pub(super) fn push(&mut self,shells:[usize;2],atoms:[usize;2],lower:f64,upper:f64,mode:u32,
        multiplicity:f32,scale:f32,central:bool)->Result<()> {
        if !upper.is_finite()||upper<0.0 {return Err(Error::InvalidInput("invalid shell product support".into()));}
        let capacity=if central {1} else if atoms[0]==atoms[1] {
            self.images.iter().filter(|v|{
                let r2=(0..3).map(|a|(f64::from(v.high[a])+f64::from(v.low[a])).powi(2)).sum::<f64>();
                r2>=lower*(1.0-1e-12)&&r2<=upper*(1.0+1e-12)
            }).count()
        } else {
            self.norm.iter().fold(1usize,|total,norm|total.saturating_mul((2.0*upper.sqrt()*norm*(1.0+1e-12)).floor() as usize+1)).min(self.images.len())
        };
        if capacity==0 {return Ok(());}
        let start=self.extent;self.extent=start.checked_add(capacity).ok_or_else(||Error::InvalidInput("integral image directory overflows".into()))?;
        let hi=split(upper);let lo=split(lower);
        self.groups.push(Group{shells_atoms:[u32n(shells[0])?,u32n(shells[1])?,u32n(atoms[0])?,u32n(atoms[1])?],
            range_mode:[u32n(start)?,u32n(self.extent)?,mode,multiplicity.to_bits()],limits:[hi[0],hi[1],lo[0],lo[1]],
            extra:[scale,if central {1.0} else {0.0},0.0,0.0]});
        Ok(())
    }
    pub(super) fn owner_runs(&self, first: usize, count: usize)
        -> impl Iterator<Item = (u32, u32, [usize; 2])> + '_
    {
        let slot = self.groups.partition_point(|g| g.range_mode[1] as usize <= first);
        let end = first + count;
        self.groups[slot..].iter()
            .take_while(move |g| (g.range_mode[0] as usize) < end)
            .map(move |g| {
                let start = (g.range_mode[0] as usize).max(first) - first;
                let stop = (g.range_mode[1] as usize).min(end) - first;
                (start as u32, stop as u32, [g.shells_atoms[2] as usize, g.shells_atoms[3] as usize])
            })
    }
    pub(super) fn record(&self,build:&mut Recorder<'_>,geometry:&wgpu::Buffer,nat:usize)->Result<Directory> {
        if self.extent as u64*4>u64::from(build.context.device.limits().max_storage_buffer_binding_size) {
            return Err(Error::InvalidInput("integral image directory exceeds device capacity".into()));
        }
        let images=build.storage("integral cell image table",&self.images)?;
        let groups=build.storage("integral shell pair groups",&self.groups)?;
        let selected=build.output::<u32>("integral active image slots",self.extent)?;
        let params=build.uniform("integral screening extents",&[0,0,u32n(nat)?,0]);
        let status=build.status.clone();
        build.invocations("gxtb_response_image_screen_main",&[(0,&params),(1,&groups),(2,&images),(4,&status),(5,geometry),(6,&selected)],self.groups.len())?;
        Ok(Directory{groups,images,selected})
    }
}
impl Directory {
    pub(super) fn window(&self,build:&mut Recorder<'_>,first:usize,count:usize,pairs:&wgpu::Buffer)->Result<()> {
        let params=build.uniform("integral pair window",&[u32n(first)?,u32n(count)?,0,0]);
        let status=build.status.clone();
        build.invocations("gxtb_response_h0_topology_main",&[(0,&params),(1,&self.groups),(2,&self.images),(3,pairs),(4,&status),(6,&self.selected)],count)
    }
}
