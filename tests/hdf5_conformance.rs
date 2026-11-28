// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic coverage of dtype conversion and HDF5 format limits.

#![cfg(feature = "hdf5")]

mod common;
use common::{assert_err, write_then};
use hdf5::types::{FixedUnicode, VarLenUnicode};
use nir_rs::io::{self, DEFAULT_NIR_VERSION};
use nir_rs::types::{MetadataValue, Tensor};
use nir_rs::{NirError, NirGraph, NirNode};
use tempfile::TempDir;

#[test]
fn bool_tensor_round_trips_at_graph_equality() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("bool.nir");
    let mut graph = NirGraph::new();
    graph.version = Some(DEFAULT_NIR_VERSION.into());
    graph.metadata.insert(
        "mask".into(),
        MetadataValue::Tensor(Tensor::from_bool([2, 2], vec![true, false, false, true]).unwrap()),
    );

    io::write(&path, &graph).unwrap();
    assert_eq!(io::read(&path).unwrap(), graph);
}

#[test]
fn u64_tensor_converts_losslessly_or_reports_the_offending_value() {
    let dir = TempDir::new().unwrap();
    let largest = i64::MAX as u64;
    let path = write_then(&dir, "u64.nir", |file| {
        file.group("node")
            .unwrap()
            .create_group("metadata")
            .unwrap()
            .new_dataset_builder()
            .with_data(&[0u64, largest])
            .create("counts")
            .unwrap();
    });

    let graph = io::read(&path).unwrap();
    assert_eq!(
        graph.metadata["counts"],
        MetadataValue::Tensor(Tensor::from_i64([2], vec![0, i64::MAX]).unwrap()),
    );

    let outside = largest + 1;
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        file.dataset("node/metadata/counts")
            .unwrap()
            .write_raw(&[0, outside])
            .unwrap();
    }
    assert_err(
        io::read(&path),
        NirError::InvalidTensor,
        &[
            "counts",
            &format!("u64 value {outside} does not fit in i64"),
        ],
    );
}

fn fixed_version<const N: usize>(dir: &TempDir, contents: &str) -> std::path::PathBuf {
    write_then(dir, &format!("fixed-utf8-{N}.nir"), |file| {
        file.unlink("version").unwrap();
        file.new_dataset::<FixedUnicode<N>>()
            .shape(())
            .create("version")
            .unwrap()
            .write_scalar(&contents.parse::<FixedUnicode<N>>().unwrap())
            .unwrap();
    })
}

#[test]
fn fixed_unicode_versions_preserve_utf8_and_enforce_the_width_limit() {
    let dir = TempDir::new().unwrap();
    // Exercise the payload byte boundaries as well as the storage widths.
    let version_64 = format!("1.0.8-{}", "β".repeat(29));
    let version_65 = format!("{version_64}z");
    let version_4096 = format!("1.0.8-{}", "β".repeat(2045));
    for (path, expected) in [
        (fixed_version::<64>(&dir, &version_64), version_64.as_str()),
        (fixed_version::<65>(&dir, &version_65), version_65.as_str()),
        (
            fixed_version::<4096>(&dir, &version_4096),
            version_4096.as_str(),
        ),
    ] {
        assert_eq!(io::read_version(&path).unwrap(), expected);
        assert_eq!(io::read(&path).unwrap().version.as_deref(), Some(expected));
    }

    let wide = fixed_version::<4097>(&dir, "1.0.8-β");
    let needles = &["version", "4097 bytes", "maximum of 4096"];
    assert_err(io::read_version(&wide), NirError::Io, needles);
    assert_err(io::read(&wide), NirError::Io, needles);
}

#[test]
fn read_and_write_enforce_the_same_total_graph_count_limit() {
    const MAX_GRAPHS: usize = 1024;
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("graph-count.nir");
    let mut graph = NirGraph::new();
    // The bound counts graph objects (including the root), not depth. Siblings
    // exercise the same limit with only one level of nesting.
    for n in 1..MAX_GRAPHS {
        graph
            .insert_node(format!("child{n:04}"), NirNode::Graph(Box::default()))
            .unwrap();
    }
    io::write(&path, &graph).unwrap();
    assert_eq!(io::read(&path).unwrap().len(), MAX_GRAPHS - 1);

    graph
        .insert_node("overflow", NirNode::Graph(Box::default()))
        .unwrap();
    // A valid graph cannot be staged in a nonexistent parent. The over-limit
    // graph must still return its own error, proving it is rejected first.
    let excess = dir.path().join("missing-parent").join("excess.nir");
    assert_err(io::write(&excess, &NirGraph::default()), NirError::Io, &[]);
    let needles = &["more than 1024 nested NIRGraph groups"];
    assert_err(io::write(&excess, &graph), NirError::InvalidGraph, needles);

    // Add a single independent, well-formed empty subgraph in HDF5, since
    // nir-rs correctly refuses to produce files above the shared ceiling.
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let group = file.create_group("node/nodes/overflow").unwrap();
        group.create_group("nodes").unwrap();
        group
            .new_dataset::<VarLenUnicode>()
            .shape(())
            .create("type")
            .unwrap()
            .write_scalar(&"NIRGraph".parse::<VarLenUnicode>().unwrap())
            .unwrap();
        group
            .new_dataset::<VarLenUnicode>()
            .shape([0, 2])
            .create("edges")
            .unwrap();
    }
    assert_err(io::read(&path), NirError::InvalidGraph, needles);
}
