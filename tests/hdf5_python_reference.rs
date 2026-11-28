// SPDX-License-Identifier: MIT OR Apache-2.0

//! Check the offline fixtures written by the pinned Python reference writer.

#[cfg(feature = "hdf5")]
use nir_rs::io::{read, read_version, write};
#[cfg(feature = "hdf5")]
use nir_rs::nodes::Padding;
#[cfg(feature = "hdf5")]
use nir_rs::types::Tensor;
#[cfg(feature = "hdf5")]
use nir_rs::{NirGraph, NirNode};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
#[cfg(feature = "hdf5")]
use tempfile::TempDir;

const FIXTURE_ROOT: &str = "tests/fixtures/python-1.0.8";
const WIRE_VERSION: &str = "1.0.8";

struct Fixture {
    name: &'static str,
    chain: &'static [(&'static str, &'static str)],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "neuron_chain.nir",
        chain: &[
            ("input", "Input"),
            ("scale", "Scale"),
            ("delay", "Delay"),
            ("threshold", "Threshold"),
            ("i", "I"),
            ("li", "LI"),
            ("cubali", "CubaLI"),
            ("output", "Output"),
        ],
    },
    Fixture {
        name: "conv1d_same.nir",
        chain: &[
            ("input", "Input"),
            ("conv1d", "Conv1d"),
            ("output", "Output"),
        ],
    },
    Fixture {
        name: "avg_pool2d.nir",
        chain: &[
            ("input", "Input"),
            ("avgpool2d", "AvgPool2d"),
            ("output", "Output"),
        ],
    },
];

// The manifest uses single-line values; this is not a general TOML parser.
fn manifest_field<'a>(record: &'a str, key: &str) -> &'a str {
    record
        .lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(name, value)| (name.trim() == key).then(|| value.trim()))
        .unwrap_or_else(|| panic!("missing {key} in fixture manifest record: {record}"))
}

#[test]
fn python_reference_manifest_matches_committed_fixtures() {
    let dir = Path::new(FIXTURE_ROOT);
    let manifest = fs::read_to_string(dir.join("MANIFEST.toml")).unwrap();
    let (header, entries) = manifest
        .split_once("[[fixture]]")
        .expect("MANIFEST.toml must contain fixture entries");
    let wire_version: String =
        serde_json::from_str(manifest_field(header, "wire_version")).unwrap();
    assert_eq!(wire_version, WIRE_VERSION, "MANIFEST.toml wire_version");
    let mut records = entries.split("[[fixture]]");
    for fixture in FIXTURES {
        let name = fixture.name;
        let record = records
            .next()
            .unwrap_or_else(|| panic!("{name} missing from MANIFEST.toml"));
        let file: String = serde_json::from_str(manifest_field(record, "file")).unwrap();
        assert_eq!(file, name);
        let digest: String = serde_json::from_str(manifest_field(record, "sha256")).unwrap();
        let bytes = fs::read(dir.join(name)).unwrap_or_else(|e| panic!("reading {name}: {e}"));
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            digest,
            "{name} SHA-256 does not match MANIFEST.toml"
        );
        let node_count: usize = manifest_field(record, "node_count").parse().unwrap();
        let edge_count: usize = manifest_field(record, "edge_count").parse().unwrap();
        assert_eq!(node_count, fixture.chain.len(), "{name} node count");
        assert_eq!(edge_count, fixture.chain.len() - 1, "{name} edge count");
        let covers: Vec<String> = serde_json::from_str(manifest_field(record, "covers")).unwrap();
        let types: Vec<_> = fixture.chain.iter().map(|(_, ty)| *ty).collect();
        assert_eq!(covers, types, "{name} covered node types");
    }
    assert!(
        records.next().is_none(),
        "unexpected fixture manifest entry"
    );
}

#[cfg(feature = "hdf5")]
fn load(name: &str) -> NirGraph {
    let path = Path::new(FIXTURE_ROOT).join(name);
    assert_eq!(read_version(&path).unwrap(), WIRE_VERSION, "{name}");
    let graph = read(path).unwrap_or_else(|e| panic!("reading {name}: {e}"));
    assert_eq!(graph.version.as_deref(), Some(WIRE_VERSION), "{name}");
    graph
}

#[cfg(feature = "hdf5")]
#[test]
fn python_reference_graphs_load_and_round_trip() {
    let dir = TempDir::new().unwrap();

    for fixture in FIXTURES {
        let graph = load(fixture.name);
        graph.validate_structure().unwrap();
        graph.validate_parameters().unwrap();
        graph.check_types().unwrap();
        assert_eq!(graph.nodes.len(), fixture.chain.len(), "{}", fixture.name);
        for (name, expected) in fixture.chain {
            assert_eq!(graph.get(name).map(NirNode::type_name), Some(*expected));
        }
        let edges: Vec<_> = fixture
            .chain
            .windows(2)
            .map(|nodes| (nodes[0].0.to_owned(), nodes[1].0.to_owned()))
            .collect();
        assert_eq!(graph.edges, edges, "{}", fixture.name);

        let rewritten = dir.path().join(fixture.name);
        write(&rewritten, &graph).unwrap();
        let decoded = read(&rewritten).unwrap();
        assert_eq!(decoded, graph, "{}", fixture.name);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn python_reference_neuron_dynamics_match_the_written_values() {
    let graph = load("neuron_chain.nir");
    let Some(NirNode::Li(li)) = graph.get("li") else {
        panic!("expected Python-written LI");
    };
    let Some(NirNode::CubaLi(cuba)) = graph.get("cubali") else {
        panic!("expected Python-written CubaLI");
    };
    let f32_pair = |values| Tensor::from_f32([2], values).unwrap();
    // Check the first decode against Python values, not another Rust decode.
    assert_eq!(li.tau, f32_pair([0.01, 0.02]), "LI.tau");
    assert_eq!(cuba.tau_syn, f32_pair([0.003, 0.004]), "CubaLI.tau_syn");
    assert_eq!(cuba.tau_mem, f32_pair([0.01, 0.02]), "CubaLI.tau_mem");
    assert_eq!(cuba.w_in, Some(f32_pair([0.75, 1.25])), "CubaLI.w_in");
}

#[cfg(feature = "hdf5")]
#[test]
fn python_reference_conv1d_uses_symbolic_padding() {
    let graph = load("conv1d_same.nir");
    let Some(NirNode::Conv1d(conv)) = graph.get("conv1d") else {
        panic!("expected Python-written Conv1d");
    };
    assert_eq!(conv.padding, Padding::Same);
    assert_eq!(conv.weight.shape(), [1, 1, 3]);
    assert_eq!(conv.input_shape, Some(4));
    assert_eq!(conv.stride, [1]);
    assert_eq!(conv.dilation, [1]);
}

#[cfg(feature = "hdf5")]
#[test]
fn python_reference_avg_pool2d_preserves_axis_strides() {
    let graph = load("avg_pool2d.nir");
    let Some(NirNode::AvgPool2d(pool)) = graph.get("avgpool2d") else {
        panic!("expected Python-written AvgPool2d");
    };
    assert_eq!(pool.stride, Tensor::from_i64([2], [1, 2]).unwrap());
}
