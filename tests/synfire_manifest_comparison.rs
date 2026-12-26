// SPDX-License-Identifier: MIT OR Apache-2.0

//! Offline drift detection with invented bytes and in-memory graphs.

mod common;

use common::synfire_manifest::{SynfireRecord, check_topology, read_manifest};
use nir_rs::nodes::Input;
use nir_rs::{NirGraph, NirNode};
use std::fs;
use tempfile::TempDir;

fn fixture() -> SynfireRecord {
    read_manifest(
        r#"
[[fixture]]
synfire_model = "example/toy"
synfire_version = "0.0.1"
status = "supported"
file = "toy.nir"
sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
node_count = 1
edge_count = 0
node_types = ["Input:1"]
"#
        .lines(),
    )
    .pop()
    .unwrap()
}

fn toy_graph() -> NirGraph {
    let mut graph = NirGraph::new();
    graph
        .insert_node(
            "input",
            NirNode::Input(Input {
                shape: vec![1],
                metadata: nir_rs::types::MetadataMap::default(),
            }),
        )
        .unwrap();
    graph
}

#[test]
fn unchanged_artifact_matches_manifest() {
    let rec = fixture();
    let dir = TempDir::new().unwrap();
    let path = dir.path().join(rec.file.as_ref().unwrap());
    fs::write(&path, b"abc").unwrap();
    let digest = rec.check_sha256(dir.path()).unwrap();
    assert_eq!(Some(digest.as_str()), rec.sha256.as_deref());
    check_topology(&rec, &toy_graph()).unwrap();
}

#[test]
fn changed_bytes_report_digest_mismatch() {
    let rec = fixture();
    let dir = TempDir::new().unwrap();
    let path = dir.path().join(rec.file.as_ref().unwrap());
    fs::write(&path, b"abd").unwrap();
    let expected = rec.sha256.as_deref().unwrap();
    let err = rec.check_sha256(dir.path()).unwrap_err();
    assert!(err.starts_with("SHA-256 mismatch:"));
    assert!(err.contains(expected));
}

#[test]
fn missing_artifact_reports_read_failure() {
    let rec = fixture();
    let dir = TempDir::new().unwrap();
    let path = dir.path().join(rec.file.as_ref().unwrap());
    let err = rec.check_sha256(dir.path()).unwrap_err();
    assert!(err.starts_with(&format!("reading {}:", path.display())));
}

#[test]
fn topology_drift_reports_the_changed_field() {
    let graph = toy_graph();
    let mut rec = fixture();
    rec.node_count = Some(2);
    assert!(
        check_topology(&rec, &graph)
            .unwrap_err()
            .starts_with("node_count mismatch:")
    );
    rec.node_count = Some(1);
    rec.edge_count = Some(1);
    assert!(
        check_topology(&rec, &graph)
            .unwrap_err()
            .starts_with("edge_count mismatch:")
    );
    rec.edge_count = Some(0);
    rec.node_types = vec!["Output:1".to_owned()];
    assert!(
        check_topology(&rec, &graph)
            .unwrap_err()
            .starts_with("node_types inventory mismatch:")
    );
}
