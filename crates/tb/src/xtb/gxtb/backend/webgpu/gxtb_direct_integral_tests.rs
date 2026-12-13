//! Analytic integral-jet acceptance, independent maintained f64 CGTO owners.
use super::*;
use crate::basis::r#type::Cgto;
use crate::integral::multipole_grad::multipole_grad_cgto_gxtb_ordered;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IntegralParams {
    counts: [u32; 4],
    values: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
// Logical oracle record, including host-side observation offsets.
struct IntegralPair {
    indices: [u32; 4],
    image: [i32; 4],
    mode: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResponsePair {
    info: [u32; 4],
    image_scale: [i32; 4],
}
const CART_STRIDE: usize = 19 * 100;
const SPH_STRIDE: usize = 19 * 49;
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Jet {
    g: [f32; 4],
    q: [f32; 4],
}
struct IntegralFixture {
    params: IntegralParams,
    positions: Vec<[f32; 4]>,
    shells: Vec<[u32; 4]>,
    primitives: Vec<[f32; 4]>,
    pairs: Vec<IntegralPair>,
    cart_count: usize,
    sph_count: usize,
}
impl IntegralFixture {
    fn new() -> Self {
        let mut f = Self {
            params: IntegralParams {
                counts: [0; 4],
                values: [25.0, 0.0, 0.0, 0.0],
                cell: [
                    [4.3, 0.2, -0.1, 0.0],
                    [0.3, 4.7, 0.15, 0.0],
                    [-0.2, 0.11, 5.2, 0.0],
                ],
            },
            positions: vec![[0.13, -0.17, 0.31, 0.0], [1.31, 0.63, -0.45, 0.0]],
            shells: Vec::new(),
            primitives: Vec::new(),
            pairs: Vec::new(),
            cart_count: 0,
            sph_count: 0,
        };
        for atom in 0..2 {
            for l in 0..4 {
                let first = f.primitives.len();
                for p in 0..3 {
                    f.primitives.push([
                        0.61 + 0.43 * p as f32 + 0.11 * l as f32 + 0.07 * atom as f32,
                        0.21 - 0.15 * p as f32,
                        0.023 + 0.011 * p as f32,
                        0.0,
                    ]);
                }
                f.shells.push([atom, first as u32, 3, l]);
            }
        }
        for image in [[0; 4], [1, -1, 0, 0]] {
            for row in 0..4 {
                for col in 4..8 {
                    let lr = f.shells[row][3] as usize;
                    let lc = f.shells[col][3] as usize;
                    f.pairs.push(IntegralPair {
                        mode: 0,
                        indices: [
                            row as u32,
                            col as u32,
                            f.cart_count as u32,
                            f.sph_count as u32,
                        ],
                        image,
                    });
                    f.cart_count += 19 * (lr + 1) * (lr + 2) / 2 * (lc + 1) * (lc + 2) / 2;
                    f.sph_count += 19 * (2 * lr + 1) * (2 * lc + 1);
                }
            }
        }
        // Central onsite and a same-atom image remain genuine integral tasks.
        for image in [[0; 4], [1, 0, 0, 0]] {
            f.pairs.push(IntegralPair {
                mode: 0,
                indices: [2, 2, f.cart_count as u32, f.sph_count as u32],
                image,
            });
            f.cart_count += 19 * 36;
            f.sph_count += 19 * 25;
        }
        f.params.counts = [
            f.pairs.len() as u32,
            f.shells.len() as u32,
            f.positions.len() as u32,
            f.primitives.len() as u32,
        ];
        f.params.values[1] = CART_STRIDE as f32;
        f.params.values[2] = SPH_STRIDE as f32;
        for (index, pair) in f.pairs.iter_mut().enumerate() {
            pair.indices[2] = (index * CART_STRIDE) as u32;
            pair.indices[3] = (index * SPH_STRIDE) as u32;
        }
        f.cart_count = f.pairs.len() * CART_STRIDE;
        f.sph_count = f.pairs.len() * SPH_STRIDE;
        f
    }
    fn cgto(&self, index: usize, derivative: bool) -> Cgto {
        let s = self.shells[index];
        let p = &self.primitives[s[1] as usize..(s[1] + s[2]) as usize];
        Cgto {
            angular: s[3] as usize,
            nprim: p.len(),
            exponents: p.iter().map(|p| f64::from(p[0])).collect(),
            coefficients: p
                .iter()
                .map(|p| f64::from(p[if derivative { 2 } else { 1 }]))
                .collect(),
            gamma: 0.0,
        }
    }
    fn displacement(&self, p: IntegralPair) -> [f64; 3] {
        let i = self.shells[p.indices[1] as usize][0] as usize;
        let j = self.shells[p.indices[0] as usize][0] as usize;
        std::array::from_fn(|c| {
            f64::from(self.positions[i][c])
                - f64::from(self.positions[j][c])
                - (0..3)
                    .map(|a| f64::from(self.params.cell[a][c]) * f64::from(p.image[a]))
                    .sum::<f64>()
        })
    }
}
struct IntegralGraph<'a> {
    context: &'a WebGpuContext,
    spherical: wgpu::Buffer,
    status: wgpu::Buffer,
    steps: [Step; 2],
    _keep: Vec<wgpu::Buffer>,
    count: usize,
}
impl<'a> IntegralGraph<'a> {
    fn new(context: &'a WebGpuContext, f: &IntegralFixture) -> Self {
        let params = context.create_uniform("integral jet params", &f.params);
        let positions = context
            .create_output::<[f32; 4]>("integral jet coordinates", f.positions.len())
            .unwrap();
        context.write_buffer(&positions, 0, bytemuck::cast_slice(&f.positions));
        let primitives = context
            .create_output::<[f32; 4]>("integral jet prepared primitives", f.primitives.len())
            .unwrap();
        context.write_buffer(&primitives, 0, bytemuck::cast_slice(&f.primitives));
        let shells = context
            .create_storage("integral jet shell metadata", &f.shells)
            .unwrap();
        let packed_pairs = f
            .pairs
            .iter()
            .map(|pair| ResponsePair {
                info: [pair.indices[0], pair.indices[1], pair.mode, 0],
                image_scale: pair.image,
            })
            .collect::<Vec<_>>();
        assert_eq!(size_of::<ResponsePair>(), 32);
        let pairs = context
            .create_storage("integral jet pair topology", &packed_pairs)
            .unwrap();
        let cart = context
            .create_output::<Jet>("bounded integral Cartesian jets", f.cart_count)
            .unwrap();
        let spherical = context
            .create_output::<Jet>("bounded integral spherical jets", f.sph_count + 1)
            .unwrap();
        let mut poison = vec![
            Jet {
                g: [123.25; 4],
                q: [123.25; 4]
            };
            f.sph_count + 1
        ];
        let role = f.params.values[3];
        let width = if role == 1.0 || role == 3.0 { 1 } else { 19 };
        for (k, pair) in f.pairs.iter().enumerate() {
            let count = width
                * (2 * f.shells[pair.indices[0] as usize][3] as usize + 1)
                * (2 * f.shells[pair.indices[1] as usize][3] as usize + 1);
            let first = k * f.params.values[2] as usize;
            poison[first..first + count].fill(Jet {
                g: [f32::NAN; 4],
                q: [f32::NAN; 4],
            });
        }
        context.write_buffer(&spherical, 0, bytemuck::cast_slice(&poison));
        let status = context
            .create_output::<u32>("integral jet status", 1)
            .unwrap();
        let bindings = [
            (0, &params),
            (1, &positions),
            (2, &shells),
            (3, &primitives),
            (4, &pairs),
            (5, &cart),
            (6, &spherical),
            (7, &status),
        ];
        let steps = [
            ("gxtb_response_integral_cartesian_packed_main", f.cart_count),
            ("gxtb_response_integral_spherical_packed_main", f.sph_count),
        ]
        .map(|(entry, jets)| {
            // Limit row width to exercise two-dimensional grids and row padding.
            let groups = (jets / width).div_ceil(64) as u32;
            let x = groups.min(2);
            shader_step(context, entry, &bindings, [x, groups.div_ceil(x), 1])
        });
        Self {
            context,
            spherical,
            status,
            steps,
            _keep: vec![params, shells, pairs, cart, positions, primitives],
            count: f.sph_count,
        }
    }
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for s in &self.steps {
            s.encode(self.context, encoder);
        }
    }
    fn run(&self) -> (Vec<Jet>, u32) {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.status, 0, None);
        self.encode(&mut encoder);
        self.context
            .begin_readback_many(
                encoder,
                &[(&self.spherical, (self.count + 1) * 32), (&self.status, 4)],
                "integral jet acceptance readback",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<Jet>(s[0], self.count + 1, "integral jets")?.to_vec(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "integral status")?[0],
                ))
            })
            .unwrap()
    }
}
fn reference_values(
    f: &IntegralFixture,
    p: IntegralPair,
    r: [f64; 3],
    derivative: Option<bool>,
) -> Vec<f64> {
    let row = f.cgto(p.indices[0] as usize, derivative == Some(false));
    let col = f.cgto(p.indices[1] as usize, derivative == Some(true));
    let r2 = r.iter().map(|v| v * v).sum::<f64>();
    let (s, dj, qj, _, _, _, _, _) =
        multipole_grad_cgto_gxtb_ordered(&row, &col, r2, &r, f64::from(f.params.values[0]));
    let mut out = vec![0.0; s.len() * 19];
    for a in 0..s.nrows() {
        for b in 0..s.ncols() {
            let base = 19 * (a * s.ncols() + b);
            out[base] = s[[a, b]];
            let mut di = [0.0; 3];
            for c in 0..3 {
                out[base + 10 + c] = dj[c][[a, b]];
                di[c] = dj[c][[a, b]] - r[c] * s[[a, b]];
                out[base + 1 + c] = di[c];
            }
            let axes = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];
            let rdotd = (0..3).map(|c| r[c] * dj[c][[a, b]]).sum::<f64>();
            for (c, &(x, y)) in axes.iter().enumerate() {
                let internal = [0, 1, 3, 2, 4, 5][c];
                let q = qj[internal][[a, b]]
                    - 1.5 * (r[x] * dj[y][[a, b]] + r[y] * dj[x][[a, b]] - r[x] * r[y] * s[[a, b]])
                    + if x == y {
                        rdotd - 0.5 * r2 * s[[a, b]]
                    } else {
                        0.0
                    };
                out[base + 4 + c] = q;
                out[base + 13 + c] = qj[internal][[a, b]];
            }
        }
    }
    out
}

fn reference_gradients(f: &IntegralFixture, p: IntegralPair, r: [f64; 3]) -> Vec<[f64; 3]> {
    let row = f.cgto(p.indices[0] as usize, false);
    let col = f.cgto(p.indices[1] as usize, false);
    let radius2 = r.iter().map(|value| value * value).sum();
    let (s, _, _, ds, ddi, ddj, dqi, dqj) =
        multipole_grad_cgto_gxtb_ordered(&row, &col, radius2, &r, f64::from(f.params.values[0]));
    let mut gradients = vec![[0.0; 3]; s.len() * 19];
    for ((row, col), _) in s.indexed_iter() {
        let offset = 19 * (row * s.ncols() + col);
        for axis in 0..3 {
            gradients[offset][axis] = ds[axis][[row, col]];
            for mu in 0..3 {
                gradients[offset + 1 + mu][axis] = ddi[axis][mu][[row, col]];
                gradients[offset + 10 + mu][axis] = ddj[axis][mu][[row, col]];
            }
            for (mu, index) in [0, 1, 3, 2, 4, 5].into_iter().enumerate() {
                gradients[offset + 4 + mu][axis] = dqi[axis][index][[row, col]];
                gradients[offset + 13 + mu][axis] = dqj[axis][index][[row, col]];
            }
        }
    }
    gradients
}

#[test]
fn direct_wgsl_integral_jets_match_spdf_cpu_values_gradients_and_basis_derivatives() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = IntegralFixture::new();
    let graph = IntegralGraph::new(&context, &f);
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    let mut maxv = 0.0_f64;
    let mut maxg = 0.0_f64;
    let mut maxq = 0.0_f64;
    for &pair in &f.pairs {
        let r = f.displacement(pair);
        let values = reference_values(&f, pair, r, None);
        let qi = reference_values(&f, pair, r, Some(true));
        let qj = reference_values(&f, pair, r, Some(false));
        let offset = pair.indices[3] as usize;
        let row = f.cgto(pair.indices[0] as usize, false);
        let col = f.cgto(pair.indices[1] as usize, false);
        let gradients = reference_gradients(&f, pair, r);
        for c in 0..values.len() {
            let jet = actual[offset + c];
            let e = (f64::from(jet.g[0]) - values[c]).abs();
            maxv = maxv.max(e);
            assert!(
                e < 1e-6 + 8e-6 * values[c].abs(),
                "value rowl={} coll={} channel={} actual={} expected={}",
                row.angular,
                col.angular,
                c % 19,
                jet.g[0],
                values[c]
            );
            for (axis, expected) in [qi[c], qj[c]].into_iter().enumerate() {
                let error = (f64::from(jet.q[axis]) - expected).abs();
                maxq = maxq.max(error);
                assert!(error < 1e-6 + 8e-6 * expected.abs());
            }
            let ch = c % 19;
            for axis in 0..3 {
                let expected = gradients[c][axis];
                let error = (f64::from(jet.g[axis + 1]) - expected).abs();
                maxg = maxg.max(error);
                assert!(
                    error < 2e-6 + 1e-5 * expected.abs(),
                    "gradient l={}/{} channel={ch} axis={axis} gpu={} expected={expected}",
                    row.angular,
                    col.angular,
                    jet.g[axis + 1]
                );
            }
        }
    }
    assert_eq!(
        actual[f.sph_count],
        Jet {
            g: [123.25; 4],
            q: [123.25; 4]
        }
    );
    assert!(actual[..f.sph_count].iter().any(|j| j.g[1].abs() > 0.01));
    let before = context.telemetry.snapshot();
    let (repeat, status) = graph.run();
    assert_eq!(status, 0);
    assert_eq!(repeat, actual);
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    eprintln!(
        "DIRECT_WGSL integral_jets pairs={} values={maxv:e} gradients={maxg:e} basis={maxq:e}",
        f.pairs.len()
    );
    // Compare the compact overlap and selective normal paths to the full
    // oracle above. Skipped pairs must leave the poisoned destination intact.
    // The eight s/p pairs occupy 72 slots. The last p/p pair spans two groups.
    let oracle_pairs = f.pairs.clone();
    let guard = actual[f.sph_count];
    for (role, max_l) in [(1, 3), (2, 3), (3, 3), (2, 1), (3, 1)] {
        f.pairs = oracle_pairs
            .iter()
            .copied()
            .filter(|p| {
                p.indices[..2]
                    .iter()
                    .all(|&i| f.shells[i as usize][3] <= max_l)
            })
            .collect();
        f.params.counts[0] = f.pairs.len() as u32;
        let width = if role == 2 { 19 } else { 1 };
        let l = max_l as usize;
        let cart_stride = ((l + 1) * (l + 2) / 2).pow(2) * width;
        let sph_stride = (2 * l + 1).pow(2) * width;
        f.params.values = [25.0, cart_stride as f32, sph_stride as f32, role as f32];
        f.cart_count = f.pairs.len() * cart_stride;
        f.sph_count = f.pairs.len() * sph_stride;
        for (k, pair) in f.pairs.iter_mut().enumerate() {
            pair.mode = if role == 3 { 0 } else { [1, 2, 16, 7, u32::MAX][k % 5] };
        }
        let (result, code) = IntegralGraph::new(&context, &f).run();
        assert_eq!(code, 0);
        for (k, pair) in f.pairs.iter().enumerate() {
            let live = match role {
                1 => matches!(pair.mode, 1 | 7),
                2 => matches!(pair.mode, 2 | 16 | 7),
                _ => true,
            };
            let size = |i: u32| 2 * f.shells[i as usize][3] as usize + 1;
            let elements = size(pair.indices[0]) * size(pair.indices[1]);
            let block = &result[k * sph_stride..(k + 1) * sph_stride];
            for j in 0..elements {
                let jets = &block[j * width..(j + 1) * width];
                if live {
                    let first = pair.indices[3] as usize + j * 19;
                    assert_eq!(jets, &actual[first..first + width]);
                } else {
                    assert!(jets.iter().all(|jet| jet.g[0].is_nan()));
                }
            }
            assert!(block[elements * width..].iter().all(|&jet| jet == guard));
        }
        assert_eq!(result[f.sph_count], guard);
    }
    super::super::super::physical::assert_molecular_windows(&context).unwrap();
    assert_field_strain(&context).unwrap();
}

// The same single image can represent either boundary. Only the periodic
// field derivative contributes strain. The integral derivative is separate.
fn assert_field_strain(context: &WebGpuContext) -> Result<()> {
    let params = context.create_uniform("field test parameters",
        &[[2u32, 1, 1, 0], [1.0f32.to_bits(), 625.0f32.to_bits(), 0, 0]]);
    let species = context.create_storage("field test species", &[0u32; 2])?;
    let pairs = context.create_storage("field test pair", &[[0.0f32, 0.0, 1.0, 3.75]])?;
    let shifts = context.create_storage("field test image", &[[0.0f32; 4]; 2])?;
    let mut words = [[0.0f32; 4]; 7];
    words[0][0] = 2.0;
    words[5] = [1.0, 2.0, 3.0, 0.0];
    let field = context.create_storage("field test coordinates", &words)?;
    let mut weights = [[0.0f32; 2]; 6];
    weights[1][0] = 1.0;
    let adj = context.create_storage("field test adjoints", &weights)?;
    let status = context.create_output::<u32>("field test status", 1)?;
    let records = context.create_output::<[f32; 16]>("field test response", 2)?;
    let evaluate = |finite: u32| {
        let layout = context.create_uniform("field test layout", &[0, finite, 0, 0]);
        let step = shader_step(context, "gxtb_periodic_h1_field_gradient_main", &[
            (0, &params), (1, &species), (3, &pairs), (4, &shifts), (5, &field),
            (6, &adj), (7, &records), (8, &layout), (9, &status),
        ], [2, 1, 1]);
        let mut encoder = context.device.create_command_encoder(&Default::default());
        step.encode(context, &mut encoder);
        context.submit(encoder.finish());
        context.readback::<[f32; 16]>(&records, 2, "field response")
    };
    let periodic = evaluate(0)?;
    let molecule = evaluate(1)?;
    assert_eq!(context.readback::<u32>(&status, 1, "field status")?, [0]);
    for atom in 0..2 {
        assert_eq!(&molecule[atom][..3], &periodic[atom][..3]);
        assert_eq!(&molecule[atom][4..], &[0.0; 12]);
    }
    for a in 0..3 {
        assert_ne!(molecule[1][a], 0.0);
        assert_eq!(molecule[0][a], -molecule[1][a]);
        for b in 0..3 { assert_ne!(periodic[1][4 + 4 * a + b], 0.0); }
    }
    Ok(())
}
