//! Append-only HDF5 frames use sparse result rows and one final commit column.

use crate::{
    archive,
    hdf5::{File, FileBuilder, GroupBuilder, SwmrWriter},
    invalid,
    results::{self, Results},
    Result, Structure,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const SCHEMA: &str = "atomio-trajectory-v1";
const META_CHUNK: usize = 4096;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Frame {
    pub structure: Structure,
    pub results: Results,
    /// Adapter metadata excludes coordinates, cell vectors, and velocities.
    pub metadata: serde_json::Value,
    pub velocities: Option<Vec<f64>>,
    pub step: u64,
    pub time_fs: Option<f64>,
}

impl Frame {
    pub fn validate(&self) -> Result<()> {
        self.structure.validate()?;
        results::validate(&self.results, self.structure.positions.len())?;
        if self.time_fs.is_some_and(|v| !v.is_finite())
            || self.velocities.as_ref().is_some_and(|v| {
                v.len() != 3 * self.structure.positions.len() || v.iter().any(|x| !x.is_finite())
            })
        {
            return Err(invalid("invalid frame time or velocities"));
        }
        Ok(())
    }
}

fn column(group: &mut GroupBuilder, name: &str, shape: &[u64], integer: bool, chunk_rows: u64) {
    let mut dims = vec![0];
    dims.extend_from_slice(shape);
    let mut maximum = dims.clone();
    maximum[0] = u64::MAX;
    let mut chunks = dims.clone();
    chunks[0] = chunk_rows;
    let dataset = group.create_dataset(name);
    if integer {
        dataset.with_u64_data(&[]);
    } else {
        dataset.with_f64_data(&[]);
    }
    dataset
        .with_shape(&dims)
        .with_maxshape(&maximum)
        .with_chunks(&chunks);
}

pub struct Writer {
    path: PathBuf,
    writer: SwmrWriter,
    numbers: Vec<u64>,
    count: u64,
    metadata_len: u64,
    previous_metadata: Vec<u8>,
    previous_range: [u64; 2],
}

impl Writer {
    pub fn create(path: &Path, first: &Frame) -> Result<Self> {
        Self::create_with_snapshot(path, first, None)
    }

    pub fn create_with_snapshot(
        path: &Path,
        first: &Frame,
        snapshot: Option<&[u8]>,
    ) -> Result<Self> {
        first.validate()?;
        archive::atomic_update(path, |temporary| {
            let mut file = FileBuilder::new();
            let mut group = file.create_group("trajectory");
            group
                .create_dataset("schema")
                .with_vlen_strings(&[SCHEMA])
                .with_shape(&[]);
            group
                .create_dataset("atomic_numbers")
                .with_u64_data(&first.structure.atomic_numbers)
                .with_shape(&[first.structure.atomic_numbers.len() as u64]);
            let n = first.structure.positions.len() as u64;
            column(&mut group, "positions", &[n, 3], false, 1);
            column(&mut group, "cell", &[3, 3], false, 1);
            column(&mut group, "pbc", &[3], true, 1);
            column(&mut group, "charge", &[], false, 1);
            column(&mut group, "unpaired", &[], true, 1);
            column(&mut group, "step", &[], true, 1);
            column(&mut group, "time_fs", &[], false, 1);
            column(&mut group, "has_time", &[], true, 1);
            column(&mut group, "metadata_ranges", &[2], true, 1);
            // Metadata is a byte stream with page-sized chunks and exact per-frame ranges.
            let bytes = group.create_dataset("metadata_bytes");
            bytes
                .with_u8_data(&[])
                .with_shape(&[0])
                .with_maxshape(&[u64::MAX])
                .with_chunks(&[META_CHUNK as u64]);
            let mut properties = group.create_group("results");
            let mut definitions = results::definitions(n as usize);
            definitions.push(("velocities", vec![n as usize, 3], "bohr/atomic_time"));
            for (name, shape, unit) in definitions {
                let mut property = properties.create_group(name);
                property
                    .create_dataset("unit")
                    .with_vlen_strings(&[unit])
                    .with_shape(&[]);
                column(&mut property, "frame_index", &[], true, 1);
                column(
                    &mut property,
                    "values",
                    &shape.iter().map(|&n| n as u64).collect::<Vec<_>>(),
                    false,
                    1,
                );
                properties.add_group(property.finish());
            }
            group.add_group(properties.finish());
            // The committed frame count is the length of this column, published last.
            column(&mut group, "committed", &[], true, 1);
            file.add_group(group.finish());
            file.write(temporary)?;
            let mut edit = crate::hdf5::EditSession::open(temporary)?;
            edit.create_group("atomli");
            edit.create_dataset("atomli/schema")
                .with_vlen_strings(&[archive::SCHEMA])
                .with_shape(&[]);
            first.structure.stage(&mut edit)?;
            if let Some(snapshot) = snapshot {
                edit.create_dataset("atomli/atoms_snapshot")
                    .with_u8_data(snapshot)
                    .with_shape(&[snapshot.len() as u64]);
            }
            edit.commit()?;
            Ok(())
        })?;
        Self::append(path)
    }

    pub fn append(path: &Path) -> Result<Self> {
        let file = File::open_streaming(path)?;
        if crate::string(&file, "trajectory/schema")? != SCHEMA {
            return Err(invalid("unsupported HDF5 trajectory schema"));
        }
        let count = file.dataset("trajectory/committed")?.shape()?[0];
        // An incomplete tail needs explicit recovery; appending past it could misalign columns.
        for name in [
            "positions",
            "cell",
            "pbc",
            "charge",
            "unpaired",
            "step",
            "time_fs",
            "has_time",
            "metadata_ranges",
        ] {
            if file.dataset(&format!("trajectory/{name}"))?.shape()?[0] != count {
                return Err(invalid("trajectory contains an incomplete tail; read its committed prefix before recovery"));
            }
        }
        let numbers = file.dataset("trajectory/atomic_numbers")?.read_u64()?;
        let mut definitions = results::definitions(numbers.len());
        definitions.push(("velocities", vec![numbers.len(), 3], "bohr/atomic_time"));
        for (name, _, _) in definitions {
            let prefix = format!("trajectory/results/{name}");
            let indices = file.dataset(&format!("{prefix}/frame_index"))?.read_u64()?;
            let rows = file.dataset(&format!("{prefix}/values"))?.shape()?[0];
            if rows != indices.len() as u64
                || indices.iter().any(|&index| index >= count)
                || indices.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err(invalid("trajectory contains an incomplete sparse result tail; recover its committed prefix before append"));
            }
        }
        let metadata_len = file.dataset("trajectory/metadata_bytes")?.shape()?[0];
        drop(file);
        Ok(Self {
            path: path.into(),
            writer: SwmrWriter::open(path)?,
            numbers,
            count,
            metadata_len,
            previous_metadata: Vec::new(),
            previous_range: [0, 0],
        })
    }

    pub fn write(&mut self, frames: &[Frame]) -> Result<()> {
        let mut columns: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut metadata = Vec::new();
        let add_f64 = |columns: &mut BTreeMap<String, Vec<u8>>, name: &str, values: &[f64]| {
            let dest = columns.entry(format!("trajectory/{name}")).or_default();
            for &value in values {
                dest.extend_from_slice(&value.to_le_bytes());
            }
        };
        let add_u64 = |columns: &mut BTreeMap<String, Vec<u8>>, name: &str, values: &[u64]| {
            let dest = columns.entry(format!("trajectory/{name}")).or_default();
            for &value in values {
                dest.extend_from_slice(&value.to_le_bytes());
            }
        };
        let mut previous = self.previous_metadata.clone();
        let mut range = self.previous_range;
        for (offset, frame) in frames.iter().enumerate() {
            frame.validate()?;
            if frame.structure.atomic_numbers != self.numbers {
                return Err(invalid("HDF5 trajectory requires fixed atom identities"));
            }
            let index = self.count + offset as u64;
            add_f64(
                &mut columns,
                "positions",
                &frame
                    .structure
                    .positions
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            );
            add_f64(
                &mut columns,
                "cell",
                &frame
                    .structure
                    .cell
                    .unwrap_or([[0.; 3]; 3])
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>(),
            );
            add_u64(
                &mut columns,
                "pbc",
                &frame.structure.periodic.map(u64::from),
            );
            add_f64(&mut columns, "charge", &[frame.structure.charge]);
            add_u64(&mut columns, "unpaired", &[frame.structure.unpaired]);
            add_u64(&mut columns, "step", &[frame.step]);
            add_f64(&mut columns, "time_fs", &[frame.time_fs.unwrap_or(0.)]);
            add_u64(
                &mut columns,
                "has_time",
                &[u64::from(frame.time_fs.is_some())],
            );
            let methods: BTreeMap<_, _> = frame
                .results
                .iter()
                .map(|(name, value)| (name, &value.method))
                .collect();
            let encoded = serde_json::to_vec(
                &serde_json::json!({"adapter": frame.metadata, "methods": methods}),
            )?;
            if encoded != previous {
                range = [
                    self.metadata_len + metadata.len() as u64,
                    encoded.len() as u64,
                ];
                metadata.extend_from_slice(&encoded);
                previous = encoded;
            }
            add_u64(&mut columns, "metadata_ranges", &range);
            for (name, array) in &frame.results {
                add_f64(
                    &mut columns,
                    &format!("results/{name}/values"),
                    &array.values,
                );
                add_u64(
                    &mut columns,
                    &format!("results/{name}/frame_index"),
                    &[index],
                );
            }
            if let Some(velocities) = &frame.velocities {
                add_f64(&mut columns, "results/velocities/values", velocities);
                add_u64(&mut columns, "results/velocities/frame_index", &[index]);
            }
        }
        if !metadata.is_empty() {
            metadata.resize(metadata.len().div_ceil(META_CHUNK) * META_CHUNK, 0);
            columns.insert("trajectory/metadata_bytes".into(), metadata);
        }
        let committed: Vec<u8> = (self.count..self.count + frames.len() as u64)
            .flat_map(u64::to_le_bytes)
            .collect();
        let mut batch: Vec<(&str, &[u8])> = columns
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        batch.push(("trajectory/committed", &committed));
        self.writer.append_batch(&batch)?;
        self.metadata_len += columns
            .get("trajectory/metadata_bytes")
            .map_or(0, |v| v.len() as u64);
        self.previous_metadata = previous;
        self.previous_range = range;
        self.count += frames.len() as u64;
        Ok(())
    }

    pub fn len(&self) -> u64 {
        self.count
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn close(self) -> Result<()> {
        self.writer.close().map_err(Into::into)
    }
}

pub fn read(path: &Path) -> Result<Vec<Frame>> {
    let file = File::open_streaming(path)?;
    if crate::string(&file, "trajectory/schema")? != SCHEMA {
        return Err(invalid("unsupported HDF5 trajectory schema"));
    }
    let count = usize::try_from(file.dataset("trajectory/committed")?.shape()?[0])?;
    let numbers = file.dataset("trajectory/atomic_numbers")?.read_u64()?;
    let n = numbers.len();
    let real = |name: &str| -> Result<Vec<f64>> {
        Ok(file.dataset(&format!("trajectory/{name}"))?.read_f64()?)
    };
    let integer = |name: &str| -> Result<Vec<u64>> {
        Ok(file.dataset(&format!("trajectory/{name}"))?.read_u64()?)
    };
    let positions = real("positions")?;
    let cells = real("cell")?;
    let charges = real("charge")?;
    let pbc = integer("pbc")?;
    let spins = integer("unpaired")?;
    let steps = integer("step")?;
    let times = real("time_fs")?;
    let has_time = integer("has_time")?;
    let ranges = integer("metadata_ranges")?;
    let bytes = file.dataset("trajectory/metadata_bytes")?.read_u8()?;
    if positions.len() < count * n * 3
        || cells.len() < count * 9
        || pbc.len() < count * 3
        || [
            charges.len(),
            spins.len(),
            steps.len(),
            times.len(),
            has_time.len(),
        ]
        .iter()
        .any(|&v| v < count)
        || ranges.len() < 2 * count
    {
        return Err(invalid("truncated trajectory frame columns"));
    }
    let mut frames = Vec::with_capacity(count);
    let mut methods = Vec::with_capacity(count);
    for i in 0..count {
        let start = usize::try_from(ranges[2 * i])?;
        let length = usize::try_from(ranges[2 * i + 1])?;
        let encoded = bytes
            .get(
                start
                    ..start
                        .checked_add(length)
                        .ok_or_else(|| invalid("metadata range overflows"))?,
            )
            .ok_or_else(|| invalid("truncated frame metadata"))?;
        let metadata: serde_json::Value = serde_json::from_slice(encoded)?;
        methods.push(metadata["methods"].clone());
        let cell = std::array::from_fn(|a| std::array::from_fn(|b| cells[9 * i + 3 * a + b]));
        frames.push(Frame {
            structure: Structure {
                atomic_numbers: numbers.clone(),
                positions: (0..n)
                    .map(|a| std::array::from_fn(|b| positions[(i * n + a) * 3 + b]))
                    .collect(),
                cell: Some(cell),
                periodic: std::array::from_fn(|a| pbc[3 * i + a] != 0),
                charge: charges[i],
                unpaired: spins[i],
            },
            results: Results::new(),
            metadata: metadata["adapter"].clone(),
            velocities: None,
            step: steps[i],
            time_fs: (has_time[i] != 0).then_some(times[i]),
        });
    }
    let mut definitions = results::definitions(n);
    definitions.push(("velocities", vec![n, 3], "bohr/atomic_time"));
    for (name, shape, unit) in definitions {
        let prefix = format!("trajectory/results/{name}");
        if crate::string(&file, &format!("{prefix}/unit"))? != unit {
            return Err(invalid("incompatible result units"));
        }
        let indices = file.dataset(&format!("{prefix}/frame_index"))?.read_u64()?;
        let values = file.dataset(&format!("{prefix}/values"))?.read_f64()?;
        let stride = shape.iter().product::<usize>();
        for (row, &index) in indices.iter().enumerate() {
            let index = usize::try_from(index)?;
            if index >= count {
                continue;
            }
            let value = values
                .get(row * stride..(row + 1) * stride)
                .ok_or_else(|| invalid("truncated result rows"))?
                .to_vec();
            if name == "velocities" {
                frames[index].velocities = Some(value);
            } else {
                frames[index].results.insert(
                    name.into(),
                    results::Array {
                        shape: shape.clone(),
                        values: value,
                        method: methods[index][name]
                            .as_str()
                            .unwrap_or("unspecified")
                            .into(),
                    },
                );
            }
        }
    }
    for frame in &frames {
        frame.validate()?;
    }
    Ok(frames)
}
