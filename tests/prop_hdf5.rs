// SPDX-License-Identifier: MIT OR Apache-2.0

//! Property tests at the HDF5 write → read boundary (graph-level fidelity).
//!
//! Structured generation only — no blind byte mutation of HDF5 containers.
//! Hostile layout cases stay in `hdf5_untrusted.rs`. Requires `--features hdf5`.

#![cfg(feature = "hdf5")]

#[path = "common/property_graph.rs"]
mod property_graph;

use nir_rs::io::wire::{WIRE_TYPES, check_link_name};
use nir_rs::io::{DEFAULT_NIR_VERSION, ReadOptions, WriteOptions};
use nir_rs::nodes::{Input, Linear, Output};
use nir_rs::types::{MetadataValue, Tensor, TensorData};
use nir_rs::{NirGraph, NirNode};
use proptest::prelude::*;
use tempfile::TempDir;

/// Writers fill absent `NirGraph::version` with [`DEFAULT_NIR_VERSION`].
fn with_default_version(mut graph: NirGraph) -> NirGraph {
    if graph.version.is_none() {
        graph.version = Some(DEFAULT_NIR_VERSION.into());
    }
    graph
}

fn input(shape: Vec<usize>) -> NirNode {
    NirNode::Input(Input {
        shape,
        metadata: Default::default(),
    })
}

fn output(shape: Vec<usize>) -> NirNode {
    NirNode::Output(Output {
        shape,
        metadata: Default::default(),
    })
}

struct FloatBits {
    single: [u32; 4],
    double: [u64; 4],
}

fn insert_special_float_metadata(graph: &mut NirGraph, nan_payload: u16) -> FloatBits {
    let bits = FloatBits {
        single: [
            0x7fc0_0000 | u32::from(nan_payload),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            (-0.0f32).to_bits(),
        ],
        double: [
            0x7ff8_0000_0000_0000 | u64::from(nan_payload),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            (-0.0f64).to_bits(),
        ],
    };
    graph.metadata.insert(
        "special_f32".into(),
        MetadataValue::Tensor(Tensor::from_f32([2, 2], bits.single.map(f32::from_bits)).unwrap()),
    );
    graph.metadata.insert(
        "special_f64".into(),
        MetadataValue::Tensor(Tensor::from_f64([2, 2], bits.double.map(f64::from_bits)).unwrap()),
    );
    bits
}

/// Check the non-finite tensor words before comparing the remaining graph.
fn compare_special_float_metadata(
    graph: &mut NirGraph,
    decoded: &mut NirGraph,
    bits: FloatBits,
) -> Result<(), TestCaseError> {
    for key in ["special_f32", "special_f64"] {
        graph.metadata.remove(key).unwrap();
        let Some(MetadataValue::Tensor(tensor)) = decoded.metadata.remove(key) else {
            return Err(TestCaseError::fail(format!("missing special tensor {key}")));
        };
        prop_assert_eq!(tensor.shape(), &[2, 2]);
        match (key, tensor.data()) {
            ("special_f32", TensorData::F32(values)) => {
                prop_assert_eq!(
                    values
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    bits.single
                );
            }
            ("special_f64", TensorData::F64(values)) => {
                prop_assert_eq!(
                    values
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    bits.double
                );
            }
            _ => prop_assert!(false, "unexpected dtype at {key}: {:?}", tensor.dtype()),
        }
    }
    Ok(())
}

fn invalid_wire_graph(
    mut graph: NirGraph,
    bad: String,
    target: u8,
    part: &str,
) -> (NirGraph, WriteOptions, &'static str) {
    let mut opts = WriteOptions::default();
    let field = match target {
        0 => {
            graph.insert_node(bad, input(vec![1])).unwrap();
            "node name"
        }
        1 => {
            graph.metadata.insert(bad, MetadataValue::Bool(true));
            "metadata key"
        }
        // Disable optional structure validation so edge encoding specifically
        // rejects the NUL instead of reporting an unknown endpoint.
        2 => {
            graph.add_edge(format!("{part}\0source"), "output");
            opts = opts.with_validation(false);
            "edge source"
        }
        _ => {
            graph.add_edge("input", format!("{part}\0destination"));
            opts = opts.with_validation(false);
            "edge destination"
        }
    };
    (graph, opts, field)
}

/// Always exercise the exceptional words, even when running just one property case.
#[test]
fn special_float_metadata_preserves_bits() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("float-bits.nir");
    let mut graph = NirGraph::default();
    let expected = insert_special_float_metadata(&mut graph, 0x1234);

    nir_rs::io::write(&path, &graph).unwrap();
    let mut decoded = nir_rs::io::read(&path).unwrap();
    compare_special_float_metadata(&mut graph, &mut decoded, expected).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Small valid graphs survive write → read at graph equality.
    #[test]
    fn valid_io_chain_round_trips(
        width in 1usize..4,
        compress in prop::option::of(0u8..5),
    ) {
        let mut g = NirGraph::new();
        g.insert_node("input", input(vec![width])).unwrap();
        g.insert_node("output", output(vec![width])).unwrap();
        g.add_edge("input", "output");
        g.validate_structure().unwrap();

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("prop.nir");
        let opts = WriteOptions::default().with_compression(compress);
        nir_rs::io::write_with(&path, &g, &opts).unwrap();
        let decoded = nir_rs::io::read(&path).unwrap();
        assert_eq!(decoded.nodes.len(), g.nodes.len());
        assert_eq!(decoded.edges, g.edges);
        decoded.validate_structure().unwrap();
    }

    /// Linear + Input/Output with a small weight matrix round-trips values.
    #[test]
    fn linear_weight_values_round_trip(
        rows in 1usize..3,
        cols in 1usize..3,
        seed in any::<u16>(),
    ) {
        let n = rows * cols;
        let data: Vec<f32> = (0..n)
            .map(|i| ((seed as u32).wrapping_add(i as u32) % 50) as f32 * 0.1)
            .collect();
        let weight = Tensor::from_f32([rows, cols], data).unwrap();

        let mut g = NirGraph::new();
        g.insert_node("input", input(vec![cols])).unwrap();
        g.insert_node(
            "lin",
            NirNode::Linear(Linear {
                weight,
                metadata: Default::default(),
            }),
        )
        .unwrap();
        g.insert_node("output", output(vec![rows])).unwrap();
        g.add_edge("input", "lin");
        g.add_edge("lin", "output");

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("lin.nir");
        nir_rs::io::write(&path, &g).unwrap();
        let decoded = nir_rs::io::read(&path).unwrap();
        assert_eq!(decoded, with_default_version(g));
    }

    /// Every case covers the entire wire vocabulary, with a small generated
    /// graph plus optional exceptional floats checked without `PartialEq`.
    #[test]
    fn all_wire_families_round_trip(
        case in property_graph::graph_cases(),
        compress in prop::option::of(0u8..5),
        nan_payload in 1u16..=u16::MAX,
        include_special in any::<bool>(),
    ) {
        use std::collections::BTreeSet;

        let mut graph = with_default_version(case.graph());
        graph.validate_structure().unwrap();
        graph.validate_parameters().unwrap();
        let wire_types: BTreeSet<_> = graph.nodes.values().map(NirNode::type_name).collect();
        prop_assert_eq!(wire_types, BTreeSet::from(WIRE_TYPES));

        let special = include_special.then(|| insert_special_float_metadata(&mut graph, nan_payload));

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("wire-graph.nir");
        nir_rs::io::write_with(&path, &graph, &WriteOptions::default().with_compression(compress)).unwrap();
        let mut decoded = nir_rs::io::read(&path).unwrap();
        decoded.validate_structure().unwrap();

        if let Some(bits) = special {
            compare_special_float_metadata(&mut graph, &mut decoded, bits)?;
        }

        prop_assert_eq!(&decoded.version, &graph.version);
        prop_assert_eq!(&decoded.metadata, &graph.metadata);
        prop_assert_eq!(&decoded.edges, &graph.edges);
        prop_assert_eq!(decoded.len(), graph.len());
        for (name, node) in &graph.nodes {
            prop_assert_eq!(decoded.get(name), Some(node), "node {}", name);
        }
    }

    /// Illegal names and edge strings fail before staging and never clobber.
    #[test]
    fn illegal_wire_name_does_not_clobber_destination(
        bad in prop_oneof![
            Just(String::new()),
            Just("a/b".into()),
            Just(".".into()),
            Just("..".into()),
            Just("x\0y".into()),
        ],
        target in 0u8..4,
        part in "[a-z]{1,4}",
    ) {
        assert!(check_link_name("node or metadata name", &bad).is_err());

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("keep.nir");

        // Seed a good file at the destination.
        let mut good = NirGraph::new();
        good.insert_node("input", input(vec![1])).unwrap();
        good.insert_node("output", output(vec![1])).unwrap();
        good.add_edge("input", "output");
        nir_rs::io::write(&path, &good).unwrap();
        let before = std::fs::read(&path).unwrap();

        // Unlike the existing destination, this path fails immediately if
        // staging is attempted. It distinguishes preflight from cleanup.
        let missing_parent = dir.path().join("missing-parent").join("keep.nir");
        let staging_error = nir_rs::io::write(&missing_parent, &good).unwrap_err();
        prop_assert!(matches!(staging_error, nir_rs::NirError::Io(_)));

        let (bad_graph, opts, field) = invalid_wire_graph(good, bad, target, &part);
        for destination in [&path, &missing_parent] {
            let err = nir_rs::io::write_with(destination, &bad_graph, &opts).unwrap_err();
            prop_assert!(
                matches!(&err, nir_rs::NirError::InvalidGraph(_)) && err.to_string().contains(field),
                "expected preflight error for {field} at {destination:?}, got {err:?}"
            );
        }
        let after = std::fs::read(&path).unwrap();
        assert_eq!(before, after, "destination must be unchanged after preflight reject");
    }

    /// Nested subgraphs charge the same node/edge budgets as the root.
    #[test]
    fn read_limit_nested_counts_are_global(
        inner_nodes in 1usize..4,
        extra_root in 0usize..3,
    ) {
        let mut inner = NirGraph::new();
        for i in 0..inner_nodes {
            inner.insert_node(format!("i{i}"), input(vec![1])).unwrap();
        }
        for i in 0..inner_nodes.saturating_sub(1) {
            inner.add_edge(format!("i{i}"), format!("i{}", i + 1));
        }

        let mut outer = NirGraph::new();
        outer
            .insert_node("sub", NirNode::Graph(Box::new(inner)))
            .unwrap();
        for i in 0..extra_root {
            outer.insert_node(format!("r{i}"), output(vec![1])).unwrap();
            outer.add_edge("sub", format!("r{i}"));
        }

        let total_nodes = 1 + inner_nodes + extra_root;
        let total_edges = inner_nodes.saturating_sub(1) + extra_root;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nested.nir");
        nir_rs::io::write(&path, &outer).unwrap();

        let ok = ReadOptions::default()
            .with_max_nodes(Some(total_nodes))
            .with_max_edges(Some(total_edges))
            .with_max_nested_graphs(Some(2));
        nir_rs::io::read_with(&path, &ok).unwrap();

        let is_count_limit = |err: &nir_rs::NirError| {
            matches!(err, nir_rs::NirError::ReadCountLimitExceeded { .. })
        };

        if total_nodes > 0 {
            let err = nir_rs::io::read_with(
                &path,
                &ReadOptions::default().with_max_nodes(Some(total_nodes - 1)),
            )
            .unwrap_err();
            prop_assert!(is_count_limit(&err), "nodes: {err:?}");
        }
        if total_edges > 0 {
            let err = nir_rs::io::read_with(
                &path,
                &ReadOptions::default().with_max_edges(Some(total_edges - 1)),
            )
            .unwrap_err();
            prop_assert!(is_count_limit(&err), "edges: {err:?}");
        }
        let err = nir_rs::io::read_with(
            &path,
            &ReadOptions::default().with_max_nested_graphs(Some(1)),
        )
        .unwrap_err();
        prop_assert!(is_count_limit(&err), "graphs: {err:?}");
    }
}
