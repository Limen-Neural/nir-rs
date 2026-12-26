// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hand-written reader + helpers for `tests/fixtures/synfire/MANIFEST.toml`.
//!
//! The Synfire manifest is the provenance source of truth for the vendored
//! registry corpus (see GitHub #43 / LIM-1085). It is deliberately parsed by
//! a small hand-written reader rather than a TOML crate: `AGENTS.md` forbids
//! adding dependencies, so this mirrors the `quoted_value` line-parser idiom
//! from `tests/hf_fixture_checksums.rs`.
//!
//! The manifest records provenance and observations from the committed bytes.
//! The helpers compare local checksums and in-memory graph topology without
//! loading HDF5 or contacting the registry.

use nir_rs::error::NirError;
use nir_rs::graph::NirGraph;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

/// One `[[fixture]]` block from the manifest.
///
/// String keys that every record carries (`synfire_model`, `synfire_version`,
/// `status`) are non-optional; the rest are optional because the four-way
/// classification scheme (supported / unsupported-valid / malformed /
/// inaccessible) populates different subsets. All five current fixtures are
/// `supported`, but the optional error/evidence fields exist so a future
/// re-pull can record a regression without a schema change.
#[derive(Debug, Clone, Default)]
pub struct SynfireRecord {
    /// `<org>/<model>` registry identifier (e.g. `pabogdan/lifneuron`).
    pub synfire_model: String,
    /// Registry release string (e.g. `1.0.0`).
    pub synfire_version: String,
    /// Classification: `supported`, `unsupported-valid`, `malformed`, or
    /// `inaccessible`.
    pub status: String,
    /// Vendored file name relative to the fixture dir (committed models only).
    pub file: Option<String>,
    /// SHA-256 of the committed bytes (committed models only).
    pub sha256: Option<String>,
    /// Embedded `/version` string observed on load.
    pub nir_version: Option<String>,
    /// Observed node count.
    pub node_count: Option<usize>,
    /// Observed edge count.
    pub edge_count: Option<usize>,
    /// Sorted `"<WireType>:<count>"` inventory of the root graph.
    pub node_types: Vec<String>,
    /// Names of nested subgraphs, if any (none in the current corpus).
    pub nested: Vec<String>,
    /// Sorted inventory of each nested subgraph, if any.
    pub nested_node_types: Vec<String>,
    /// Retrieval date (UTC).
    pub retrieved: Option<String>,
    /// Declared license identifier.
    pub license: Option<String>,
    /// Where the license was declared (e.g. `nir-card.json`).
    pub license_source: Option<String>,
    /// Classification error class for non-`supported` records.
    pub error_class: Option<String>,
    /// Substring expected in the read/validate error (unsupported-valid /
    /// malformed).
    pub error_fragment: Option<String>,
    /// Evidence recorded for an `unsupported-valid` classification.
    pub evidence: Option<String>,
    /// Reason recorded for an `inaccessible` classification.
    pub reason: Option<String>,
    /// Follow-up issue references for non-`supported` records.
    pub follow_up: Vec<String>,
}

/// Unquote a single `"value"` scalar.
///
/// Not a full TOML parser: it only understands one double-quoted value.
fn string(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or_else(|| panic!("expected a double-quoted value, got {value:?}"))
        .to_owned()
}

/// Parse a single-line `["a", "b", ...]` list of double-quoted items.
///
/// Returns an empty vec for `[]`. Only handles the single-line array form the
/// manifest uses.
fn list(key: &str, value: &str) -> Vec<String> {
    let inner = value
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| panic!("key {key} is not a single-line list: {value:?}"))
        .trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|item| {
            item.trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or_else(|| panic!("list item {item:?} for key {key} is not double-quoted"))
                .to_owned()
        })
        .collect()
}

/// Apply a single `key = value` manifest line to the record under construction.
///
/// Dispatches on the exact key, so shared prefixes (`license_source` vs
/// `license`, `nested_node_types` vs `nested`) need no precedence order.
/// Unrecognized keys (`registry_url`, `producer`, `covers`, `auth_required`,
/// ...) are provenance-only and left untouched.
fn apply_field(rec: &mut SynfireRecord, line: &str) {
    let Some((key, value)) = line.split_once(" = ") else {
        return;
    };
    match key {
        "synfire_model" => rec.synfire_model = string(value),
        "synfire_version" => rec.synfire_version = string(value),
        "status" => rec.status = string(value),
        "file" => rec.file = Some(string(value)),
        "sha256" => rec.sha256 = Some(string(value)),
        "nir_version" => rec.nir_version = Some(string(value)),
        "retrieved" => rec.retrieved = Some(string(value)),
        "license_source" => rec.license_source = Some(string(value)),
        "license" => rec.license = Some(string(value)),
        "error_class" => rec.error_class = Some(string(value)),
        "error_fragment" => rec.error_fragment = Some(string(value)),
        "evidence" => rec.evidence = Some(string(value)),
        "reason" => rec.reason = Some(string(value)),
        "node_count" => rec.node_count = value.parse().ok(),
        "edge_count" => rec.edge_count = value.parse().ok(),
        "node_types" => rec.node_types = list(key, value),
        "nested_node_types" => rec.nested_node_types = list(key, value),
        "nested" => rec.nested = list(key, value),
        "follow_up" => rec.follow_up = list(key, value),
        _ => {}
    }
}

/// Parse the manifest text into one [`SynfireRecord`] per `[[fixture]]` block.
///
/// This is not a general TOML parser: it splits on `[[fixture]]` header lines
/// and reads one `key = value` pair per line inside each block. File-level
/// keys above the first `[[fixture]]` header are ignored.
#[must_use]
pub fn read_manifest(lines: std::str::Lines<'_>) -> Vec<SynfireRecord> {
    let mut records = Vec::new();
    let mut current: Option<SynfireRecord> = None;

    for line in lines {
        let trimmed = line.trim();
        if trimmed == "[[fixture]]" {
            if let Some(rec) = current.take() {
                records.push(rec);
            }
            current = Some(SynfireRecord::default());
            continue;
        }
        let Some(rec) = current.as_mut() else {
            // Still in the file-level header; skip.
            continue;
        };
        apply_field(rec, trimmed);
    }
    if let Some(rec) = current.take() {
        records.push(rec);
    }
    records
}

/// Human label prefixing every Synfire test assertion:
/// `"<org>/<model>:<version> [<status>]"`.
///
/// `synfire_model` already holds `<org>/<model>`.
#[must_use]
pub fn label(rec: &SynfireRecord) -> String {
    format!(
        "{}:{} [{}]",
        rec.synfire_model, rec.synfire_version, rec.status
    )
}

/// Stable variant name for a [`NirError`], for error-class assertions.
///
/// Matches every variant explicitly so a future enum change is a visible diff
/// here. `NirError` is `#[non_exhaustive]` outside its crate, so a wildcard arm
/// is required to compile; it panics rather than inventing a name, which keeps
/// the mapping honest if a new variant ever reaches a test.
#[must_use]
pub fn nir_error_variant_name(err: &NirError) -> &'static str {
    match err {
        NirError::Unimplemented(_) => "Unimplemented",
        NirError::UnknownNodeType(_) => "UnknownNodeType",
        NirError::DuplicateNode(_) => "DuplicateNode",
        NirError::MissingNode(_) => "MissingNode",
        NirError::DuplicateEdge(_, _) => "DuplicateEdge",
        NirError::InvalidGraph(_) => "InvalidGraph",
        NirError::UnsupportedVersion(_) => "UnsupportedVersion",
        NirError::IncompatibleVersion { .. } => "IncompatibleVersion",
        NirError::MissingField(_) => "MissingField",
        NirError::InvalidTensor(_) => "InvalidTensor",
        NirError::InvalidNodeParameters { .. } => "InvalidNodeParameters",
        NirError::ReadLimitExceeded { .. } => "ReadLimitExceeded",
        NirError::ReadCountLimitExceeded { .. } => "ReadCountLimitExceeded",
        NirError::Io(_) => "Io",
        other => panic!("unmapped NirError variant: {other:?}"),
    }
}

/// Sorted `"<WireType>:<count>"` inventory of a graph's nodes.
///
/// Uses [`nir_rs::NirNode::type_name`] as the wire mapping and counts every
/// node in the graph. The sum of the `:<count>` values therefore equals
/// `graph.nodes.len()`, which the checksum test cross-checks against the
/// manifest `node_count`.
#[must_use]
pub fn inventory(graph: &NirGraph) -> Vec<String> {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for node in graph.nodes.values() {
        *counts.entry(node.type_name()).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(ty, count)| format!("{ty}:{count}"))
        .collect()
}

/// Format the SHA-256 of fixture bytes as lowercase hexadecimal.
fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl SynfireRecord {
    /// Return the local artifact's digest after verifying it against the manifest.
    pub fn check_sha256(&self, dir: &Path) -> Result<String, String> {
        let file = self.file.as_deref().ok_or("missing file key")?;
        let expected = self.sha256.as_deref().ok_or("missing sha256 key")?;
        let path = dir.join(file);
        let bytes = fs::read(&path).map_err(|err| format!("reading {}: {err}", path.display()))?;
        let actual = sha256_hex(&bytes);
        if actual != expected {
            return Err(format!(
                "SHA-256 mismatch: expected {expected}, got {actual}"
            ));
        }
        Ok(actual)
    }
}

/// Compare the observed root topology with the pinned manifest facts.
pub fn check_topology(rec: &SynfireRecord, graph: &NirGraph) -> Result<(), String> {
    let nodes = graph.nodes.len();
    if rec.node_count != Some(nodes) {
        return Err(format!(
            "node_count mismatch: expected {:?}, got {nodes}",
            rec.node_count
        ));
    }
    let edges = graph.edges.len();
    if rec.edge_count != Some(edges) {
        return Err(format!(
            "edge_count mismatch: expected {:?}, got {edges}",
            rec.edge_count
        ));
    }
    let types = inventory(graph);
    if rec.node_types != types {
        return Err(format!(
            "node_types inventory mismatch: expected {:?}, got {types:?}",
            rec.node_types
        ));
    }
    Ok(())
}
