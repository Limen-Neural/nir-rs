// SPDX-License-Identifier: MIT OR Apache-2.0

//! Check the offline fixtures written by the pinned Python reference writer.

#![cfg(feature = "hdf5")]

use nir_rs::io::{read, read_version, write};
use nir_rs::nodes::Padding;
use nir_rs::{NirGraph, NirNode};
use std::path::PathBuf;
use tempfile::TempDir;

const FIXTURE_ROOT: &str = "tests/fixtures/python-1.0.8";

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

fn load(name: &str) -> NirGraph {
    let path = PathBuf::from(FIXTURE_ROOT).join(name);
    assert_eq!(read_version(&path).unwrap(), "1.0.8", "{name}");
    let graph = read(path).unwrap_or_else(|e| panic!("reading {name}: {e}"));
    assert_eq!(graph.version.as_deref(), Some("1.0.8"), "{name}");
    graph
}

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

#[test]
fn python_reference_conv1d_uses_symbolic_padding() {
    let graph = load("conv1d_same.nir");
    let Some(NirNode::Conv1d(conv)) = graph.get("conv1d") else {
        panic!("expected Python-written Conv1d");
    };
    assert_eq!(conv.padding, Padding::Same);
    assert_eq!(conv.weight.shape(), [1, 1, 3]);
    assert_eq!(conv.input_shape, Some(4));
}
