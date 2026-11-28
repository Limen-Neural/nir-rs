// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decoding of HDF5 `.nir` files into [`NirGraph`].
//!
//! Mirrors upstream `nir/serialization.py` (`read` / `hdf2dict`) and the
//! `from_dict` of each node dataclass. Reading is deliberately permissive: the
//! graph is returned as the file describes it, without running
//! [`NirGraph::validate_structure`] or [`NirGraph::validate_parameters`] —
//! callers decide whether a structurally odd or locally-invalid file is a
//! problem.
//!
//! The only normalization performed is documented on [`super::read`]: element
//! types are widened losslessly into [`DType`](crate::DType), and absent
//! optional fields are filled with the upstream Python defaults.
//!
//! [`read_node`] is a flat dispatch table over the wire `type` string; the
//! per-type functions below it own one node kind each.

use super::ReadOptions;
use super::wire::{self, KEY_EDGES, KEY_METADATA, KEY_NODE, KEY_NODES, KEY_TYPE, KEY_VERSION};
use crate::error::{NirError, ReadLimitResource, Result};
use crate::graph::NirGraph;
use crate::nodes::{
    Affine, AvgPool2d, Conv1d, Conv2d, CubaLi, CubaLif, Delay, Flatten, I, If, Input, Li, Lif,
    Linear, NirNode, Output, Padding, Scale, SumPool2d, Threshold,
};
use crate::types::{MetadataMap, MetadataValue, Tensor, TensorData};
use hdf5::plist::{DatasetCreate, dataset_create::Layout};
use hdf5::types::{
    FixedAscii, FixedUnicode, FloatSize, IntSize, TypeDescriptor as Td, VarLenAscii, VarLenUnicode,
};
use hdf5::{Dataset, File, Group, LocationToken};
use std::cell::Cell;
use std::path::Path;

/// Total `NIRGraph` groups decoded from one file, counting the root.
///
/// Bounds total work rather than depth, which covers both failure modes: an
/// unbounded chain would overflow the stack, and hard-link aliases could
/// re-expand a shared subtree exponentially. The writer enforces the same
/// bound, so nesting alone never makes this crate emit a file it would then
/// refuse to read.
pub(super) const MAX_NESTED_GRAPHS: usize = 1024;

/// Monotonic decoded-allocation and collection ledger shared by one read.
struct ReadBudget {
    limit: Option<usize>,
    used: Cell<usize>,
    nodes: CountLedger,
    edges: CountLedger,
    graphs: CountLedger,
}

/// One optional count budget with checked, monotonic charging.
struct CountLedger {
    limit: Option<usize>,
    used: Cell<usize>,
}

impl CountLedger {
    fn new(limit: Option<usize>) -> Self {
        Self {
            limit,
            used: Cell::new(0),
        }
    }

    fn charge(
        &self,
        resource: ReadLimitResource,
        context: &str,
        requested: Option<usize>,
    ) -> Result<()> {
        let Some(limit) = self.limit else {
            return Ok(());
        };
        let used = self.used.get();
        let Some(requested) = requested else {
            return Err(NirError::ReadCountLimitExceeded {
                resource,
                context: context.to_owned(),
                limit,
                used,
                requested: usize::MAX,
            });
        };
        let Some(next) = used.checked_add(requested) else {
            return Err(NirError::ReadCountLimitExceeded {
                resource,
                context: context.to_owned(),
                limit,
                used,
                requested,
            });
        };
        if next > limit {
            return Err(NirError::ReadCountLimitExceeded {
                resource,
                context: context.to_owned(),
                limit,
                used,
                requested,
            });
        }
        self.used.set(next);
        Ok(())
    }
}

impl ReadBudget {
    fn new(opts: &ReadOptions) -> Self {
        Self {
            limit: opts.max_bytes,
            used: Cell::new(0),
            nodes: CountLedger::new(opts.max_nodes),
            edges: CountLedger::new(opts.max_edges),
            graphs: CountLedger::new(opts.max_nested_graphs),
        }
    }

    fn charge_nodes(&self, context: &str, requested: Option<usize>) -> Result<()> {
        self.nodes
            .charge(ReadLimitResource::Nodes, context, requested)
    }

    fn charge_edges(&self, context: &str, requested: Option<usize>) -> Result<()> {
        self.edges
            .charge(ReadLimitResource::Edges, context, requested)
    }

    fn charge_graph(&self, context: &str) -> Result<()> {
        self.graphs
            .charge(ReadLimitResource::NestedGraphs, context, Some(1))
    }

    /// Charge before allocation. Overflow is reported through the same
    /// structured limit error because no finite `usize` budget can admit it.
    fn charge(&self, context: &str, requested: Option<usize>) -> Result<()> {
        let Some(limit) = self.limit else {
            return Ok(());
        };
        let used = self.used.get();
        let Some(requested) = requested else {
            return Err(NirError::ReadLimitExceeded {
                context: context.to_owned(),
                limit,
                used,
                requested: usize::MAX,
            });
        };
        let Some(next) = used.checked_add(requested) else {
            return Err(NirError::ReadLimitExceeded {
                context: context.to_owned(),
                limit,
                used,
                requested,
            });
        };
        if next > limit {
            return Err(NirError::ReadLimitExceeded {
                context: context.to_owned(),
                limit,
                used,
                requested,
            });
        }
        self.used.set(next);
        Ok(())
    }

    /// Dry-run check for a charge that must fit before an expensive operation.
    fn would_fit(&self, context: &str, requested: Option<usize>) -> Result<()> {
        let Some(limit) = self.limit else {
            return Ok(());
        };
        let used = self.used.get();
        let Some(requested) = requested else {
            return Err(NirError::ReadLimitExceeded {
                context: context.to_owned(),
                limit,
                used,
                requested: usize::MAX,
            });
        };
        let Some(next) = used.checked_add(requested) else {
            return Err(NirError::ReadLimitExceeded {
                context: context.to_owned(),
                limit,
                used,
                requested,
            });
        };
        if next > limit {
            return Err(NirError::ReadLimitExceeded {
                context: context.to_owned(),
                limit,
                used,
                requested,
            });
        }
        Ok(())
    }
}

/// Requested capacities for fixed-length strings, smallest first.
const FIXED_STRING_CAPS: [usize; 3] = [64, 256, 4096];

// The ladder is spelled out again in the `read_fixed!` calls inside
// `read_strings_unchecked`, because the macro needs literals. Pin them here so
// a change to one side fails the build rather than silently mischarging the guard.
const _: () = assert!(
    FIXED_STRING_CAPS[0] == 64 && FIXED_STRING_CAPS[1] == 256 && FIXED_STRING_CAPS[2] == 4096,
    "FIXED_STRING_CAPS and the read_fixed! rungs in read_strings_unchecked must match"
);

/// Read a whole `.nir` file.
pub(super) fn read(path: &Path, opts: &ReadOptions) -> Result<NirGraph> {
    let budget = ReadBudget::new(opts);
    let file = open(path)?;
    // Check the file root before following `/node` or `/version`: opening an
    // external link is what leaves the container, so the check has to happen
    // on the link, not on the group it resolves to.
    validate_group_links(&file, "/")?;
    // Envelope first: an incompatible `/version` must not allocate node
    // tensors. Shared with [`read_version`] so the two cannot disagree.
    let version = load_version(&file, &budget)?;
    super::version::enforce_version_policy(version.as_deref(), &opts.version_policy)?;
    let root = file.group(KEY_NODE).map_err(|_| {
        NirError::MissingField(format!(
            "/{KEY_NODE} (not a NIR graph file: {})",
            path.display()
        ))
    })?;

    // `/node`'s own members must be cleared before any of them is opened.
    // `read_graph_body` validates this group too, but only after the `type`
    // read below — and by then HDF5 would already have opened and read an
    // external `/node/type`, which is the access the policy forbids. Failing
    // afterwards is not the same as not looking.
    validate_group_links(&root, &format!("/{KEY_NODE}"))?;

    // `/node` is a serialized NIRGraph. Checking its type is what separates a
    // NIR file from unrelated HDF5 that happens to have a `node` group.
    let root_type = read_string_scalar(
        &root
            .dataset(KEY_TYPE)
            .map_err(|_| NirError::MissingField(format!("/{KEY_NODE}/{KEY_TYPE}")))?,
        KEY_NODE,
        &budget,
    )?;
    if root_type != "NIRGraph" {
        return Err(NirError::InvalidGraph(format!(
            "/{KEY_NODE} must be a NIRGraph, found {root_type:?}"
        )));
    }

    let mut graph = read_graph_body(&root, &format!("/{KEY_NODE}"), &mut Vec::new(), &budget)?;
    graph.metadata = read_metadata(&root, &budget)?;
    graph.version = version;
    Ok(graph)
}

/// `/version` as a dataset, or [`None`] when the link is absent.
///
/// Shared by [`read`] and [`read_version`] so the two cannot disagree about
/// which error a *malformed* `/version` produces — a link that exists but is
/// not a dataset is [`NirError::Io`] either way. They differ only in whether
/// absence is an error, which is each caller's own decision. Same split as
/// [`NodeReader::optional`] / [`NodeReader::required`] for node fields.
fn version_dataset(file: &File) -> Result<Option<Dataset>> {
    if !file.link_exists(KEY_VERSION) {
        return Ok(None);
    }
    file.dataset(KEY_VERSION).map(Some).map_err(|e| {
        NirError::Io(format!(
            "/{KEY_VERSION}: expected a dataset, found another link kind: {e}"
        ))
    })
}

/// Decode `/version` when present. Absence is [`None`], not an error.
fn load_version(file: &File, budget: &ReadBudget) -> Result<Option<String>> {
    match version_dataset(file)? {
        Some(ds) => Ok(Some(read_string_scalar(&ds, KEY_VERSION, budget)?)),
        None => Ok(None),
    }
}

/// Read only `/version`.
pub(super) fn read_version(path: &Path, opts: &ReadOptions) -> Result<String> {
    let budget = ReadBudget::new(opts);
    let file = open(path)?;
    validate_group_links(&file, "/")?;
    let version = load_version(&file, &budget)?;
    super::version::enforce_version_policy(version.as_deref(), &opts.version_policy)?;
    version.ok_or_else(|| NirError::MissingField(format!("/{KEY_VERSION}")))
}

fn open(path: &Path) -> Result<File> {
    File::open(path).map_err(|e| NirError::Io(format!("cannot open {}: {e}", path.display())))
}

// ---------------------------------------------------------------------------
// Graph structure
// ---------------------------------------------------------------------------

/// Read a graph's `nodes` and `edges`, leaving metadata to the caller.
///
/// Split out because a nested `NIRGraph` node and the root graph share this
/// body but source their metadata from different places. `context` is the
/// group's path, used to say *which* graph a missing key belongs to.
///
/// Both keys are **required**, matching upstream `NIRGraph.from_dict`, which
/// asserts their presence even for an empty graph. Defaulting a missing
/// `edges` to "no connections" would turn a truncated file into a silently
/// disconnected model.
fn read_graph_body(
    group: &Group,
    context: &str,
    visited: &mut Vec<LocationToken>,
    budget: &ReadBudget,
) -> Result<NirGraph> {
    let token = group.loc_info()?.token;
    if visited.contains(&token) {
        return Err(NirError::InvalidGraph(format!(
            "{context}: nested NIRGraph group is already being decoded (hard-link cycle or alias)"
        )));
    }
    // Optional caller budget first so a tight `max_nested_graphs` reports a
    // structured count error. The hard cap below stays `InvalidGraph` when no
    // budget is set, matching the historical default-read failure mode.
    budget.charge_graph(context)?;
    // A deep but *acyclic* chain gives every level a unique token, so the
    // alias check above cannot stop it; unbounded recursion would abort the
    // process.
    if visited.len() >= MAX_NESTED_GRAPHS {
        return Err(NirError::InvalidGraph(format!(
            "{context}: more than {MAX_NESTED_GRAPHS} nested NIRGraph groups"
        )));
    }
    // Kept for the whole read, not popped on exit. Popping would allow a
    // "diamond" of hard-links to the same subgraph, and two aliases per level
    // re-expand the shared subtree, so a few dozen groups can decode into
    // exponentially many graphs and exhaust memory. Every graph object is
    // therefore decoded at most once per file, and cannot multiply work
    // past the global collection budget.
    visited.push(token);
    read_graph_body_inner(group, context, visited, budget)
}

fn read_graph_body_inner(
    group: &Group,
    context: &str,
    visited: &mut Vec<LocationToken>,
    budget: &ReadBudget,
) -> Result<NirGraph> {
    let mut graph = NirGraph::new();

    validate_group_links(group, context)?;

    let nodes = group
        .group(KEY_NODES)
        .map_err(|_| NirError::MissingField(format!("{context}/{KEY_NODES}")))?;
    let nodes_ctx = format!("{context}/{KEY_NODES}");
    // Charge from HDF5 group metadata before walking or collecting names, so a
    // hostile file cannot spend the walk (or a `Vec<String>` of link names)
    // while staying under `max_bytes`.
    budget.charge_nodes(&nodes_ctx, group_nlinks(&nodes, &nodes_ctx)?)?;
    validate_group_links(&nodes, &nodes_ctx)?;

    // HDF5 iterates links in name order; sorting makes that explicit and
    // keeps repeated reads of the same file identical.
    let mut names = nodes.member_names()?;
    names.sort();
    if let Ok(n) = usize::try_from(nodes.len()) {
        graph.nodes.reserve(n);
    }
    for name in names {
        let node_group = nodes
            .group(&name)
            .map_err(|e| NirError::Io(format!("node {name:?} is not a group: {e}")))?;
        validate_group_links(&node_group, &name)?;
        let node = read_node(&node_group, &name, context, visited, budget)?;
        graph.insert_node(name, node)?;
    }

    let edges = group
        .dataset(KEY_EDGES)
        .map_err(|_| NirError::MissingField(format!("{context}/{KEY_EDGES}")))?;
    graph.edges = read_edges(&edges, &format!("{context}/{KEY_EDGES}"), budget)?;

    Ok(graph)
}

fn read_edges(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<Vec<(String, String)>> {
    validate_dataset_security(ds, context)?;
    // h5py encodes an empty edge list as a zero-length dataset whose element
    // type is float, not string; treat any empty dataset as "no edges".
    if dataset_element_count(ds, context, budget)? == 0 {
        return Ok(Vec::new());
    }
    let shape = ds.shape();
    if shape.len() != 2 || shape[1] != 2 {
        return Err(NirError::InvalidGraph(format!(
            "{context} must have shape (E, 2), found {shape:?}"
        )));
    }
    // Charge the edge count from the dataspace before decoding strings or
    // allocating the pair vector.
    let edge_count = shape[0];
    budget.charge_edges(context, Some(edge_count))?;
    // Already validated above; skip the second property-list walk.
    let flat = read_strings_unchecked(ds, context, budget)?;
    // `collect` into `Vec<(String, String)>` allocates a second header buffer
    // while `flat` is still live; charge it before building the pairs so a
    // hostile high-cardinality short-string edges dataset cannot slip under
    // the budget at the boundary.
    budget.charge(
        context,
        edge_count.checked_mul(std::mem::size_of::<(String, String)>()),
    )?;
    let mut strings = flat.into_iter();
    Ok(std::iter::from_fn(|| Some((strings.next()?, strings.next()?))).collect())
}

// ---------------------------------------------------------------------------
// Node dispatch
// ---------------------------------------------------------------------------

fn read_node(
    group: &Group,
    name: &str,
    parent_path: &str,
    visited: &mut Vec<LocationToken>,
    budget: &ReadBudget,
) -> Result<NirNode> {
    let type_ds = group
        .dataset(KEY_TYPE)
        .map_err(|_| NirError::MissingField(format!("{name}.{KEY_TYPE}")))?;
    let ty = read_string_scalar(&type_ds, name, budget)?;
    // Nested graphs must hit the graph-count budget before `read_metadata`.
    // Metadata lives in an unbounded sibling group; decoding it first would
    // let a rejected subgraph spend the allocation budget (or allocator)
    // while the caller only opted into count limits.
    let node = if ty == "NIRGraph" {
        read_graph_node(group, name, parent_path, visited, budget)?
    } else {
        read_leaf_node(group, name, &ty, budget)?
    };
    debug_assert!(
        wire::is_wire_type(node.type_name()),
        "decoded a node whose type is not in WIRE_TYPES"
    );
    Ok(node)
}

fn read_graph_node(
    group: &Group,
    name: &str,
    parent_path: &str,
    visited: &mut Vec<LocationToken>,
    budget: &ReadBudget,
) -> Result<NirNode> {
    let nested_path = format!("{parent_path}/{KEY_NODES}/{name}");
    let mut sub = read_graph_body(group, &nested_path, visited, budget)?;
    sub.metadata = read_metadata(group, budget)?;
    Ok(NirNode::Graph(Box::new(sub)))
}

fn read_leaf_node(group: &Group, name: &str, ty: &str, budget: &ReadBudget) -> Result<NirNode> {
    let metadata = read_metadata(group, budget)?;
    let r = NodeReader {
        group,
        name,
        budget,
    };
    match ty {
        "Input" | "Output" | "Affine" | "Linear" | "Scale" => read_map_leaf(&r, ty, metadata),
        "Conv1d" | "Conv2d" => read_conv_leaf(&r, ty, metadata),
        "CubaLI" | "CubaLIF" | "I" | "IF" | "LI" | "LIF" => read_neuron_leaf(&r, ty, metadata),
        "SumPool2d" | "AvgPool2d" | "Delay" | "Flatten" | "Threshold" => {
            read_window_leaf(&r, ty, metadata)
        }
        other => Err(NirError::UnknownNodeType(other.to_owned())),
    }
}

fn read_map_leaf(r: &NodeReader, ty: &str, metadata: MetadataMap) -> Result<NirNode> {
    match ty {
        "Input" => Ok(NirNode::Input(read_input(r, metadata)?)),
        "Output" => Ok(NirNode::Output(read_output(r, metadata)?)),
        "Affine" => Ok(NirNode::Affine(read_affine(r, metadata)?)),
        "Linear" => Ok(NirNode::Linear(read_linear(r, metadata)?)),
        "Scale" => Ok(NirNode::Scale(read_scale(r, metadata)?)),
        other => Err(NirError::UnknownNodeType(other.to_owned())),
    }
}

fn read_conv_leaf(r: &NodeReader, ty: &str, metadata: MetadataMap) -> Result<NirNode> {
    match ty {
        "Conv1d" => Ok(NirNode::Conv1d(read_conv1d(r, metadata)?)),
        "Conv2d" => Ok(NirNode::Conv2d(read_conv2d(r, metadata)?)),
        other => Err(NirError::UnknownNodeType(other.to_owned())),
    }
}

fn read_neuron_leaf(r: &NodeReader, ty: &str, metadata: MetadataMap) -> Result<NirNode> {
    match ty {
        "CubaLI" => Ok(NirNode::CubaLi(read_cuba_li(r, metadata)?)),
        "CubaLIF" => Ok(NirNode::CubaLif(read_cuba_lif(r, metadata)?)),
        "I" => Ok(NirNode::I(read_i(r, metadata)?)),
        "IF" => Ok(NirNode::If(read_if(r, metadata)?)),
        "LI" => Ok(NirNode::Li(read_li(r, metadata)?)),
        "LIF" => Ok(NirNode::Lif(read_lif(r, metadata)?)),
        other => Err(NirError::UnknownNodeType(other.to_owned())),
    }
}

fn read_window_leaf(r: &NodeReader, ty: &str, metadata: MetadataMap) -> Result<NirNode> {
    match ty {
        "SumPool2d" => Ok(NirNode::SumPool2d(read_sum_pool2d(r, metadata)?)),
        "AvgPool2d" => Ok(NirNode::AvgPool2d(read_avg_pool2d(r, metadata)?)),
        "Delay" => Ok(NirNode::Delay(read_delay(r, metadata)?)),
        "Flatten" => Ok(NirNode::Flatten(read_flatten(r, metadata)?)),
        "Threshold" => Ok(NirNode::Threshold(read_threshold(r, metadata)?)),
        other => Err(NirError::UnknownNodeType(other.to_owned())),
    }
}

// ---------------------------------------------------------------------------
// Ports and linear maps
// ---------------------------------------------------------------------------

fn read_input(r: &NodeReader, metadata: MetadataMap) -> Result<Input> {
    Ok(Input {
        shape: r.usizes("shape")?,
        metadata,
    })
}

fn read_output(r: &NodeReader, metadata: MetadataMap) -> Result<Output> {
    Ok(Output {
        shape: r.usizes("shape")?,
        metadata,
    })
}

fn read_affine(r: &NodeReader, metadata: MetadataMap) -> Result<Affine> {
    Ok(Affine {
        weight: r.tensor("weight")?,
        bias: r.tensor("bias")?,
        metadata,
    })
}

fn read_linear(r: &NodeReader, metadata: MetadataMap) -> Result<Linear> {
    Ok(Linear {
        weight: r.tensor("weight")?,
        metadata,
    })
}

fn read_scale(r: &NodeReader, metadata: MetadataMap) -> Result<Scale> {
    Ok(Scale {
        scale: r.tensor("scale")?,
        metadata,
    })
}

// ---------------------------------------------------------------------------
// Convolutions
// ---------------------------------------------------------------------------

/// The field set `Conv1d` and `Conv2d` share on the wire — everything except
/// `input_shape`, whose arity differs between the two and so stays with the
/// per-type readers below.
struct ConvGeometry {
    weight: Tensor,
    stride: Vec<i64>,
    padding: Padding,
    dilation: Vec<i64>,
    groups: i64,
    bias: Tensor,
}

impl ConvGeometry {
    fn read(r: &NodeReader) -> Result<Self> {
        Ok(Self {
            weight: r.tensor("weight")?,
            stride: r.ints("stride")?,
            padding: r.padding()?,
            dilation: r.ints("dilation")?,
            groups: r.int_scalar("groups")?,
            bias: r.tensor("bias")?,
        })
    }

    fn into_conv1d(self, input_shape: Option<usize>, metadata: MetadataMap) -> Conv1d {
        let Self {
            weight,
            stride,
            padding,
            dilation,
            groups,
            bias,
        } = self;
        Conv1d {
            weight,
            stride,
            padding,
            dilation,
            groups,
            bias,
            input_shape,
            metadata,
        }
    }

    fn into_conv2d(self, input_shape: Option<Vec<usize>>, metadata: MetadataMap) -> Conv2d {
        Conv2d {
            weight: self.weight,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            input_shape,
            metadata,
        }
    }
}

fn read_conv1d(r: &NodeReader, metadata: MetadataMap) -> Result<Conv1d> {
    // Upstream `Conv1d.input_shape` is a bare `int`.
    Ok(ConvGeometry::read(r)?.into_conv1d(r.opt_dim("input_shape")?, metadata))
}

fn read_conv2d(r: &NodeReader, metadata: MetadataMap) -> Result<Conv2d> {
    // Upstream `Conv2d.input_shape` is a `(N_x, N_y)` tuple.
    Ok(ConvGeometry::read(r)?.into_conv2d(r.opt_usizes("input_shape")?, metadata))
}

// ---------------------------------------------------------------------------
// Neuron models
// ---------------------------------------------------------------------------

/// `v_threshold` together with the reset potential, defaulted as Python does.
fn threshold_and_reset(r: &NodeReader) -> Result<(Tensor, Option<Tensor>)> {
    let v_threshold = r.tensor("v_threshold")?;
    let v_reset = r.v_reset(&v_threshold)?;
    Ok((v_threshold, v_reset))
}

/// The `tau` / `r` / `v_leak` membrane-dynamics group `LI` and `LIF` share.
struct LeakDynamics {
    tau: Tensor,
    r: Tensor,
    v_leak: Tensor,
}

impl LeakDynamics {
    fn read(r: &NodeReader) -> Result<Self> {
        Ok(Self {
            tau: r.tensor("tau")?,
            r: r.tensor("r")?,
            v_leak: r.tensor("v_leak")?,
        })
    }

    fn into_li(self, metadata: MetadataMap) -> Li {
        let Self { tau, r, v_leak } = self;
        Li {
            tau,
            r,
            v_leak,
            metadata,
        }
    }

    fn into_lif(self, v_threshold: Tensor, v_reset: Option<Tensor>, metadata: MetadataMap) -> Lif {
        let Self { tau, r, v_leak } = self;
        Lif {
            tau,
            r,
            v_leak,
            v_reset,
            v_threshold,
            metadata,
        }
    }
}

/// The `tau_syn` / `tau_mem` / `r` / `w_in` / `v_leak` group `CubaLI` and
/// `CubaLIF` share, with `w_in` carrying its Python default.
struct CubaDynamics {
    tau_syn: Tensor,
    tau_mem: Tensor,
    r: Tensor,
    w_in: Option<Tensor>,
    v_leak: Tensor,
}

impl CubaDynamics {
    fn read(r: &NodeReader) -> Result<Self> {
        let v_leak = r.tensor("v_leak")?;
        Ok(Self {
            tau_syn: r.tensor("tau_syn")?,
            tau_mem: r.tensor("tau_mem")?,
            r: r.tensor("r")?,
            w_in: r.w_in(&v_leak)?,
            v_leak,
        })
    }

    fn into_li(self, metadata: MetadataMap) -> CubaLi {
        let Self {
            tau_syn,
            tau_mem,
            r,
            w_in,
            v_leak,
        } = self;
        CubaLi {
            tau_syn,
            tau_mem,
            r,
            w_in,
            v_leak,
            metadata,
        }
    }

    fn into_lif(
        self,
        v_threshold: Tensor,
        v_reset: Option<Tensor>,
        metadata: MetadataMap,
    ) -> CubaLif {
        let Self {
            tau_syn,
            tau_mem,
            r,
            w_in,
            v_leak,
        } = self;
        CubaLif {
            tau_syn,
            tau_mem,
            r,
            v_reset,
            w_in,
            v_leak,
            v_threshold,
            metadata,
        }
    }
}

fn read_cuba_li(r: &NodeReader, metadata: MetadataMap) -> Result<CubaLi> {
    Ok(CubaDynamics::read(r)?.into_li(metadata))
}

fn read_cuba_lif(r: &NodeReader, metadata: MetadataMap) -> Result<CubaLif> {
    let (v_threshold, v_reset) = threshold_and_reset(r)?;
    Ok(CubaDynamics::read(r)?.into_lif(v_threshold, v_reset, metadata))
}

fn read_i(r: &NodeReader, metadata: MetadataMap) -> Result<I> {
    Ok(I {
        r: r.tensor("r")?,
        metadata,
    })
}

fn read_if(r: &NodeReader, metadata: MetadataMap) -> Result<If> {
    let (v_threshold, v_reset) = threshold_and_reset(r)?;
    Ok(If {
        r: r.tensor("r")?,
        v_reset,
        v_threshold,
        metadata,
    })
}

fn read_li(r: &NodeReader, metadata: MetadataMap) -> Result<Li> {
    Ok(LeakDynamics::read(r)?.into_li(metadata))
}

fn read_lif(r: &NodeReader, metadata: MetadataMap) -> Result<Lif> {
    let (v_threshold, v_reset) = threshold_and_reset(r)?;
    Ok(LeakDynamics::read(r)?.into_lif(v_threshold, v_reset, metadata))
}

// ---------------------------------------------------------------------------
// Pooling and the remaining leaf nodes
// ---------------------------------------------------------------------------

/// `SumPool2d` and `AvgPool2d` carry an identical field set.
fn read_pool_window(r: &NodeReader) -> Result<(Tensor, Tensor, Tensor)> {
    Ok((
        r.tensor("kernel_size")?,
        r.tensor("stride")?,
        r.tensor("padding")?,
    ))
}

fn read_sum_pool2d(r: &NodeReader, metadata: MetadataMap) -> Result<SumPool2d> {
    let (kernel_size, stride, padding) = read_pool_window(r)?;
    Ok(SumPool2d {
        kernel_size,
        stride,
        padding,
        metadata,
    })
}

fn read_avg_pool2d(r: &NodeReader, metadata: MetadataMap) -> Result<AvgPool2d> {
    let (kernel_size, stride, padding) = read_pool_window(r)?;
    Ok(AvgPool2d {
        kernel_size,
        stride,
        padding,
        metadata,
    })
}

fn read_delay(r: &NodeReader, metadata: MetadataMap) -> Result<Delay> {
    Ok(Delay {
        delay: r.tensor("delay")?,
        metadata,
    })
}

fn read_flatten(r: &NodeReader, metadata: MetadataMap) -> Result<Flatten> {
    Ok(Flatten {
        // Upstream's dataclass defaults are start_dim = 1, end_dim = -1.
        start_dim: r.opt_int_scalar("start_dim")?.unwrap_or(1),
        end_dim: r.opt_int_scalar("end_dim")?.unwrap_or(-1),
        // Flatten stores its input shape under the key `input_type`.
        input_type: r.opt_usizes("input_type")?,
        metadata,
    })
}

fn read_threshold(r: &NodeReader, metadata: MetadataMap) -> Result<Threshold> {
    Ok(Threshold {
        threshold: r.tensor("threshold")?,
        metadata,
    })
}

// ---------------------------------------------------------------------------
// Field access
// ---------------------------------------------------------------------------

/// A node's HDF5 group paired with its name.
///
/// Bundling the two means each accessor takes only a field name, and every
/// error message can say which node it came from without the caller repeating
/// itself.
struct NodeReader<'a> {
    group: &'a Group,
    name: &'a str,
    budget: &'a ReadBudget,
}

impl NodeReader<'_> {
    /// `node.field`, the prefix every error message from this node uses.
    fn context(&self, field: &str) -> String {
        format!("{}.{field}", self.name)
    }

    /// The dataset for an optional field, or [`None`] when it is absent.
    ///
    /// A link that *exists* but is not a dataset is an error rather than an
    /// absent field: treating a malformed `v_reset` group as "not there" would
    /// silently synthesize a default and change the model.
    fn optional(&self, field: &str) -> Result<Option<Dataset>> {
        if !self.group.link_exists(field) {
            return Ok(None);
        }
        self.group.dataset(field).map(Some).map_err(|e| {
            NirError::Io(format!(
                "{}: expected a dataset, found another link kind: {e}",
                self.context(field)
            ))
        })
    }

    fn required(&self, field: &str) -> Result<Dataset> {
        self.optional(field)?
            .ok_or_else(|| NirError::MissingField(self.context(field)))
    }

    fn tensor(&self, field: &str) -> Result<Tensor> {
        read_tensor(&self.required(field)?, &self.context(field), self.budget)
    }

    fn opt_tensor(&self, field: &str) -> Result<Option<Tensor>> {
        match self.optional(field)? {
            Some(ds) => read_tensor(&ds, &self.context(field), self.budget).map(Some),
            None => Ok(None),
        }
    }

    fn ints(&self, field: &str) -> Result<Vec<i64>> {
        read_ints(&self.required(field)?, &self.context(field), self.budget)
    }

    fn opt_ints(&self, field: &str) -> Result<Option<Vec<i64>>> {
        match self.optional(field)? {
            Some(ds) => read_ints(&ds, &self.context(field), self.budget).map(Some),
            None => Ok(None),
        }
    }

    fn int_scalar(&self, field: &str) -> Result<i64> {
        single_int(self.ints(field)?, &self.context(field))
    }

    fn opt_int_scalar(&self, field: &str) -> Result<Option<i64>> {
        match self.opt_ints(field)? {
            Some(values) => single_int(values, &self.context(field)).map(Some),
            None => Ok(None),
        }
    }

    fn usizes(&self, field: &str) -> Result<Vec<usize>> {
        to_usizes(self.ints(field)?, &self.context(field), self.budget)
    }

    fn opt_usizes(&self, field: &str) -> Result<Option<Vec<usize>>> {
        match self.opt_ints(field)? {
            Some(values) => to_usizes(values, &self.context(field), self.budget).map(Some),
            None => Ok(None),
        }
    }

    /// A single non-negative extent, for `Conv1d.input_shape`.
    fn opt_dim(&self, field: &str) -> Result<Option<usize>> {
        let Some(values) = self.opt_usizes(field)? else {
            return Ok(None);
        };
        match values.as_slice() {
            [only] => Ok(Some(*only)),
            other => Err(NirError::InvalidTensor(format!(
                "{}: expected a single extent, found {} values",
                self.context(field),
                other.len()
            ))),
        }
    }

    /// `padding` is an integer extent list, or the string `"same"` / `"valid"`.
    fn padding(&self) -> Result<Padding> {
        let ds = self.required("padding")?;
        if is_string(&ds)? {
            wire::padding_from_wire_str(&read_string_scalar(&ds, self.name, self.budget)?)
        } else {
            Ok(Padding::Explicit(read_ints(
                &ds,
                &self.context("padding"),
                self.budget,
            )?))
        }
    }

    /// `v_reset`, defaulting to `zeros_like(v_threshold)` as Python does.
    fn v_reset(&self, v_threshold: &Tensor) -> Result<Option<Tensor>> {
        match self.opt_tensor("v_reset")? {
            Some(tensor) => Ok(Some(tensor)),
            None => {
                self.budget.charge(
                    &self.context("v_reset (synthesized)"),
                    v_threshold
                        .data()
                        .len()
                        .checked_mul(v_threshold.dtype().size_of()),
                )?;
                Ok(Some(v_threshold.zeros_like()))
            }
        }
    }

    /// `w_in`, defaulting to `ones_like(v_leak)` as Python does.
    fn w_in(&self, v_leak: &Tensor) -> Result<Option<Tensor>> {
        match self.opt_tensor("w_in")? {
            Some(tensor) => Ok(Some(tensor)),
            None => {
                self.budget.charge(
                    &self.context("w_in (synthesized)"),
                    v_leak.data().len().checked_mul(v_leak.dtype().size_of()),
                )?;
                Ok(Some(v_leak.ones_like()))
            }
        }
    }
}

fn to_usizes(values: Vec<i64>, context: &str, budget: &ReadBudget) -> Result<Vec<usize>> {
    // `values` is still alive while `collect` allocates the `Vec<usize>`, so
    // charge the destination buffer before conversion to keep the budget
    // accurate. The `u64` -> `i64` path in `read_tensor` already charges both
    // buffers; this mirrors that for `usize` extents.
    budget.charge(context, values.len().checked_mul(size_of::<usize>()))?;
    values
        .into_iter()
        .map(|v| {
            usize::try_from(v).map_err(|_| {
                NirError::InvalidTensor(format!("{context}: negative axis length {v}"))
            })
        })
        .collect()
}

fn single_int(values: Vec<i64>, context: &str) -> Result<i64> {
    match values.as_slice() {
        [only] => Ok(*only),
        other => Err(NirError::InvalidTensor(format!(
            "{context}: expected a single integer, found {} values",
            other.len()
        ))),
    }
}

// ---------------------------------------------------------------------------
// Security validation (reject external links and VDS)
// ---------------------------------------------------------------------------

/// Number of links in `group`, from `H5Gget_info`, without collecting names.
///
/// `None` means the count does not fit in `usize`; callers treat that as over
/// any finite count budget.
fn group_nlinks(group: &Group, context: &str) -> Result<Option<usize>> {
    let mut info = hdf5_sys::h5g::H5G_info_t::default();
    let status = hdf5::sync::sync(|| {
        // SAFETY: `group` keeps a live HDF5 identifier for this call; `&mut info`
        // is a valid output pointer; no ownership is transferred; the hdf5-metno
        // global lock is held by `sync`.
        unsafe { hdf5_sys::h5g::H5Gget_info(group.id(), &mut info) }
    });
    hdf5::h5check(status)
        .map_err(|e| NirError::Io(format!("{context}: cannot count group members: {e}")))?;
    Ok(usize::try_from(info.nlinks).ok())
}

/// Validate that a group does not contain external or soft links before traversing it.
///
/// Checks each member link to ensure it's a hard link only. Soft links can
/// resolve to external links, so both are rejected.
fn validate_group_links(group: &Group, context: &str) -> Result<()> {
    let bad_link = group
        .iter_visit_default(
            None,
            |_group, name, info, found: &mut Option<(String, &'static str)>| match info.link_type {
                hdf5::LinkType::External => {
                    *found = Some((name.to_owned(), "external"));
                    false
                }
                hdf5::LinkType::Soft => {
                    *found = Some((name.to_owned(), "soft"));
                    false
                }
                hdf5::LinkType::Hard => true,
            },
        )
        .map_err(|e| NirError::Io(format!("{context}: cannot inspect group links: {e}")))?;
    if let Some((name, kind)) = bad_link {
        return Err(NirError::InvalidGraph(format!(
            "{context}: {kind} link '{name}' is not allowed"
        )));
    }
    Ok(())
}

/// Validate that a dataset does not use disallowed storage layouts or filters.
///
/// Rejects external storage (H5D_EXTERNAL) and virtual (VDS) layouts, so a
/// dataset's raw data can only come from inside the `.nir` file itself. Fails
/// closed when the dataset creation property list cannot be read.
fn validate_dataset_security(ds: &Dataset, context: &str) -> Result<()> {
    let dcpl = ds.dcpl().map_err(|e| {
        NirError::Io(format!(
            "{context}: cannot read dataset creation property list: {e}"
        ))
    })?;

    let external = dcpl.external();
    if !external.is_empty() {
        return Err(NirError::InvalidGraph(format!(
            "{context}: external storage is not allowed ({} external file(s))",
            external.len()
        )));
    }

    if !matches!(
        ds.layout(),
        Layout::Compact | Layout::Contiguous | Layout::Chunked
    ) {
        return Err(NirError::InvalidGraph(format!(
            "{context}: virtual dataset layouts are not allowed"
        )));
    }

    validate_dataset_filters(&dcpl, context)
}

/// Reject unsupported filters after a bounded check of their raw metadata.
fn validate_dataset_filters(dcpl: &DatasetCreate, context: &str) -> Result<()> {
    preflight_filter_headers(dcpl, context)?;

    // Use the fallible API: `filters()` turns an unreadable pipeline into an
    // empty list, which would incorrectly treat it as unfiltered data.
    dcpl.get_filters().map(|_| ()).map_err(|e| {
        NirError::InvalidGraph(format!("{context}: cannot inspect dataset filters: {e}"))
    })
}

/// Check raw IDs and parameter counts before hdf5-metno parses filter data.
fn preflight_filter_headers(dcpl: &DatasetCreate, context: &str) -> Result<()> {
    // hdf5-metno 0.14.1's filter decoder holds 32 client-data values but
    // slices by the *reported* value count. A crafted pipeline with 33 values
    // would otherwise panic before the allowlist could reject it.
    let filter_count = hdf5::sync::sync(|| {
        // SAFETY: `dcpl` owns a live property-list ID; no ownership is
        // transferred, and `sync` holds the hdf5-metno global lock.
        // nosemgrep: unsafe-usage -- required to preflight the wrapper's fixed-size buffer
        unsafe { hdf5_sys::h5p::H5Pget_nfilters(dcpl.id()) }
    });
    let filter_count = hdf5::h5check(filter_count)
        .map_err(|e| NirError::InvalidGraph(format!("{context}: filter count: {e}")))?;
    if filter_count > hdf5_sys::h5z::H5Z_MAX_NFILTERS as i32 {
        return Err(NirError::InvalidGraph(format!(
            "{context}: too many HDF5 filters ({filter_count})"
        )));
    }
    for index in 0..filter_count {
        let (filter_id, parameter_count) = filter_header_at(dcpl, index as u32, context)?;
        if !matches!(
            filter_id,
            hdf5_sys::h5z::H5Z_FILTER_DEFLATE
                | hdf5_sys::h5z::H5Z_FILTER_SHUFFLE
                | hdf5_sys::h5z::H5Z_FILTER_FLETCHER32
        ) {
            let name = if filter_id == hdf5_sys::h5z::H5Z_FILTER_NBIT {
                "NBit"
            } else {
                "other/unknown"
            };
            return Err(NirError::InvalidGraph(format!(
                "{context}: HDF5 filter id {filter_id} ({name}) is not allowed"
            )));
        }
        if parameter_count > 32 {
            return Err(NirError::InvalidGraph(format!(
                "{context}: HDF5 filter id {filter_id} has {parameter_count} parameters; at most 32 are allowed"
            )));
        }
    }

    Ok(())
}

/// Query one ID and its full parameter count without allocating filter data.
fn filter_header_at(dcpl: &DatasetCreate, index: u32, context: &str) -> Result<(i32, usize)> {
    let mut flags = 0;
    let mut parameter_count = 0;
    let filter_id = hdf5::sync::sync(|| {
        // SAFETY: `dcpl` owns a live property-list ID. `flags` and
        // `parameter_count` are valid output pointers; zero capacity and
        // null data/name pointers ask only for the filter ID and count.
        // `sync` holds the hdf5-metno global lock for the call.
        unsafe {
            hdf5_sys::h5p::H5Pget_filter2(
                dcpl.id(),
                index,
                &mut flags,
                &mut parameter_count,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        }
    });
    let filter_id = hdf5::h5check(filter_id)
        .map_err(|e| NirError::InvalidGraph(format!("{context}: filter metadata: {e}")))?;
    Ok((filter_id, parameter_count))
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

fn read_metadata(group: &Group, budget: &ReadBudget) -> Result<MetadataMap> {
    // Absent is fine (empty map). A present link of the wrong kind — e.g. a
    // dataset named `metadata` — is an error, not silent data loss.
    if !group.link_exists(KEY_METADATA) {
        return Ok(MetadataMap::new());
    }
    let md = group.group(KEY_METADATA).map_err(|e| {
        NirError::Io(format!(
            "{KEY_METADATA}: expected a group, found another link kind: {e}"
        ))
    })?;
    validate_group_links(&md, KEY_METADATA)?;
    let mut out = MetadataMap::new();
    for key in md.member_names()? {
        let ds = md.dataset(&key).map_err(|e| {
            NirError::Io(format!(
                "metadata {key:?} must be a dataset, not a group: {e}"
            ))
        })?;
        let value = read_metadata_value(&ds, &key, budget)?;
        out.insert(key, value);
    }
    Ok(out)
}

/// Decode a string-typed metadata dataset.
///
/// Security is already checked by the caller; what is left is arity. A
/// rank-1 string dataset is a Python `list[str]` — reading it as one string
/// would fail the whole file, and [`Tensor`] holds no strings, so it needs
/// [`MetadataValue::StringList`].
///
/// The split is on **rank, not element count**: rank 0 is `String`, rank 1 is
/// `StringList` even when it holds one element. That is what h5py emits —
/// a scalar `str` is shape `()`, a `list[str]` is shape `[n]` — and it makes
/// the round-trip exact, since a one-element `StringList` would otherwise be
/// written as `[1]` and read back as `String`. Counting elements instead
/// would collapse the two.
///
/// The looser size-based rule in [`read_string_scalar`] is deliberate and
/// stays: `/version`, node `type` and symbolic `padding` accept a single
/// element at any rank, because producers disagree on whether a lone string
/// is `()` or `[1]`. Metadata is the one place where the distinction carries
/// meaning, so it is the one place that reads rank.
///
/// Rank 2+ is a `list[list[str]]`, which `StringList` cannot hold: decoding
/// one would drop the nesting and write it back as rank-1, a silent reshape.
/// Refusing loses nothing, since such a file did not load before `StringList`
/// existed either — it just failed with a message about the wrong problem.
fn read_string_metadata(
    ds: &Dataset,
    key: &str,
    context: &str,
    budget: &ReadBudget,
) -> Result<MetadataValue> {
    match ds.shape().as_slice() {
        [] => Ok(MetadataValue::String(read_string_scalar_validated(
            ds, key, budget,
        )?)),
        [_] => Ok(MetadataValue::StringList(read_strings_unchecked(
            ds, context, budget,
        )?)),
        shape => Err(NirError::InvalidTensor(format!(
            "{context}: string metadata must be scalar or rank-1, found shape {shape:?}"
        ))),
    }
}

fn read_metadata_value(ds: &Dataset, key: &str, budget: &ReadBudget) -> Result<MetadataValue> {
    validate_dataset_security(ds, &format!("{KEY_METADATA}.{key}"))?;
    let scalar = ds.shape().is_empty();
    let context = format!("{KEY_METADATA}.{key}");
    let value = match ds.dtype()?.to_descriptor()? {
        Td::VarLenUnicode | Td::VarLenAscii | Td::FixedAscii(_) | Td::FixedUnicode(_) => {
            read_string_metadata(ds, key, &context, budget)?
        }
        Td::Boolean if scalar => {
            budget.charge(&context, Some(size_of::<bool>()))?;
            MetadataValue::Bool(ds.read_scalar::<bool>()?)
        }
        Td::Float(_) if scalar => {
            budget.charge(&context, Some(size_of::<f64>()))?;
            MetadataValue::F64(ds.read_scalar::<f64>()?)
        }
        Td::Integer(_) if scalar => {
            budget.charge(&context, Some(size_of::<i64>()))?;
            MetadataValue::I64(ds.read_scalar::<i64>()?)
        }
        Td::Unsigned(IntSize::U8) if scalar => {
            // Same checked conversion as tensor `u64` payloads — HDF5's own
            // i64 cast can saturate above i64::MAX.
            budget.charge(&context, Some(size_of::<i64>()))?;
            let v = ds.read_scalar::<u64>()?;
            MetadataValue::I64(i64::try_from(v).map_err(|_| {
                NirError::InvalidTensor(format!("{context}: u64 value {v} does not fit in i64"))
            })?)
        }
        Td::Unsigned(IntSize::U1 | IntSize::U2 | IntSize::U4) if scalar => {
            budget.charge(&context, Some(size_of::<i64>()))?;
            MetadataValue::I64(ds.read_scalar::<i64>()?)
        }
        _ => MetadataValue::Tensor(read_tensor(ds, &context, budget)?),
    };
    Ok(value)
}

// ---------------------------------------------------------------------------
// Typed dataset decoding
// ---------------------------------------------------------------------------

/// Decode a numeric dataset, preserving its on-disk element type.
///
/// Narrower integers widen into [`DType::I64`](crate::DType::I64); floats keep
/// their width so an `f32` file never silently becomes `f64` (or worse, the
/// reverse). Anything else is rejected rather than guessed at.
fn read_tensor(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<Tensor> {
    validate_dataset_security(ds, context)?;
    let descriptor = ds.dtype()?.to_descriptor()?;
    let data = match descriptor {
        Td::Float(FloatSize::U4) => {
            charge_elements(budget, ds, context, size_of::<f32>())?;
            TensorData::F32(ds.read_raw::<f32>()?)
        }
        Td::Float(FloatSize::U8) => {
            charge_elements(budget, ds, context, size_of::<f64>())?;
            TensorData::F64(ds.read_raw::<f64>()?)
        }
        Td::Integer(_) | Td::Unsigned(IntSize::U1 | IntSize::U2 | IntSize::U4) => {
            charge_elements(budget, ds, context, size_of::<i64>())?;
            TensorData::I64(ds.read_raw::<i64>()?)
        }
        Td::Unsigned(IntSize::U8) => {
            let count = dataset_element_count(ds, context, budget)?;
            charge_allocation(
                budget,
                context,
                checked_sum([
                    allocation_bytes(count, size_of::<u64>()),
                    allocation_bytes(count, size_of::<i64>()),
                ]),
            )?;
            TensorData::I64(read_u64_as_i64(ds, context)?)
        }
        Td::Boolean => {
            charge_elements(budget, ds, context, size_of::<bool>())?;
            TensorData::Bool(ds.read_raw::<bool>()?)
        }
        other => {
            return Err(NirError::InvalidTensor(format!(
                "{context}: element type {other} has no NIR dtype"
            )));
        }
    };
    Tensor::new(ds.shape(), data)
}

fn charge_elements(
    budget: &ReadBudget,
    ds: &Dataset,
    context: &str,
    decoded_width: usize,
) -> Result<()> {
    let count = dataset_element_count(ds, context, budget)?;
    charge_allocation(budget, context, allocation_bytes(count, decoded_width))
}

/// Each buffer must fit Rust's object-size limit even when its byte count
/// fits usize. Combined budget charges may still exceed isize::MAX.
fn allocation_bytes(count: usize, width: usize) -> Option<usize> {
    count
        .checked_mul(width)
        .filter(|&bytes| bytes <= isize::MAX as usize)
}

/// Charge a computed allocation size, preserving bounded and unbounded errors.
fn charge_allocation(budget: &ReadBudget, context: &str, requested: Option<usize>) -> Result<()> {
    budget.charge(context, requested)?;
    requested
        .map(|_| ())
        .ok_or_else(|| allocation_size_overflow(context))
}

/// Check a computed allocation size without updating the budget ledger.
fn check_allocation(budget: &ReadBudget, context: &str, requested: Option<usize>) -> Result<()> {
    budget.would_fit(context, requested)?;
    requested
        .map(|_| ())
        .ok_or_else(|| allocation_size_overflow(context))
}

fn allocation_size_overflow(context: &str) -> NirError {
    NirError::InvalidTensor(format!(
        "{context}: decoded allocation size overflows usize or exceeds Rust's object-size limit"
    ))
}

/// Compute a dataset's element count without `Dataset::size`, whose unchecked
/// product can panic in debug builds or wrap in release builds.
fn dataset_element_count(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<usize> {
    let space = ds.space()?;
    // NULL and scalar dataspaces both have rank zero, but only the scalar
    // contains one element. Preserve NULL edge lists as empty.
    if space.is_null() {
        return Ok(0);
    }
    let mut shape = vec![0; space.ndim()];
    let status = hdf5::sync::sync(|| {
        // SAFETY: `space` owns a live dataspace ID and cannot change rank.
        // `shape` has one hsize_t slot per dimension, so HDF5 can write all
        // extents without narrowing them. A null maxdims pointer requests
        // no maximum extents. No ownership is transferred and `sync` holds
        // the hdf5-metno global lock throughout the call.
        unsafe {
            hdf5_sys::h5s::H5Sget_simple_extent_dims(
                space.id(),
                shape.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
    });
    hdf5::h5check(status)?;
    let count = checked_shape_product(&shape);
    let Some(count) = count else {
        // A bounded read reports the impossible allocation through its normal
        // structured budget error. An unbounded read still fails closed below.
        budget.would_fit(context, None)?;
        return Err(dataset_extent_overflow(context, &shape));
    };
    Ok(count)
}

/// Return the mathematical product when it fits in `usize`.
///
/// A zero extent makes the product zero regardless of the other extents, so
/// detect it before multiplication that could otherwise overflow first.
fn checked_shape_product(shape: &[hdf5_sys::h5::hsize_t]) -> Option<usize> {
    // Convert every extent before applying the zero shortcut: a true zero
    // must not hide an unrepresentable dimension on 32-bit hosts.
    let shape: Vec<usize> = shape
        .iter()
        .map(|&extent| usize::try_from(extent).ok())
        .collect::<Option<_>>()?;
    if shape.contains(&0) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
}

fn dataset_extent_overflow(context: &str, shape: &[hdf5_sys::h5::hsize_t]) -> NirError {
    NirError::InvalidTensor(format!(
        "{context}: dataset shape product overflows usize (shape={shape:?})"
    ))
}

/// `u64` is the one integer width that does not fit losslessly in `i64`.
fn read_u64_as_i64(ds: &Dataset, context: &str) -> Result<Vec<i64>> {
    ds.read_raw::<u64>()?
        .into_iter()
        .map(|v| {
            i64::try_from(v).map_err(|_| {
                NirError::InvalidTensor(format!("{context}: u64 value {v} does not fit in i64"))
            })
        })
        .collect()
}

fn read_ints(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<Vec<i64>> {
    // `into_data` rather than cloning out of `data()`: the decoded buffer is
    // handed over instead of duplicated, so peak use on this path is one copy
    // rather than two.
    match read_tensor(ds, context, budget)?.into_data() {
        TensorData::I64(values) => Ok(values),
        other => Err(NirError::InvalidTensor(format!(
            "{context}: expected integer data, found {:?}",
            other.dtype()
        ))),
    }
}

fn is_string(ds: &Dataset) -> Result<bool> {
    Ok(matches!(
        ds.dtype()?.to_descriptor()?,
        Td::VarLenUnicode | Td::VarLenAscii | Td::FixedAscii(_) | Td::FixedUnicode(_)
    ))
}

fn read_string_scalar(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<String> {
    validate_dataset_security(ds, context)?;
    read_string_scalar_validated(ds, context, budget)
}

/// Cardinality check + decode for a string dataset that has already passed
/// [`validate_dataset_security`].
fn read_string_scalar_validated(
    ds: &Dataset,
    context: &str,
    budget: &ReadBudget,
) -> Result<String> {
    let size = dataset_element_count(ds, context, budget)?;
    if size != 1 {
        return Err(NirError::Io(format!(
            "{context}: expected a single string, found {size} elements"
        )));
    }
    let mut values = read_strings_unchecked(ds, context, budget)?;
    match values.len() {
        1 => Ok(values.remove(0)),
        n => Err(NirError::Io(format!(
            "{context}: expected a single string, found {n}"
        ))),
    }
}

/// Decode a string dataset without re-running [`validate_dataset_security`].
///
/// Callers that already inspected the property list (edges, scalar strings)
/// use this so the HDF5 walk is not repeated for the same dataset. The sole
/// entry points that still need a validating wrapper are
/// [`read_string_scalar`] and the edges path, both of which call
/// `validate_dataset_security` themselves first.
fn read_strings_unchecked(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<Vec<String>> {
    charge_strings(ds, context, budget)?;

    macro_rules! read_fixed {
        ($ty:ident, $width:expr, $($cap:literal),+) => {
            $(if $width <= $cap {
                return Ok(ds
                    .read_raw::<$ty<$cap>>()?
                    .iter()
                    .map(ToString::to_string)
                    .collect());
            })+
        };
    }

    match ds.dtype()?.to_descriptor()? {
        Td::VarLenUnicode => Ok(ds
            .read_raw::<VarLenUnicode>()?
            .iter()
            .map(ToString::to_string)
            .collect()),
        Td::VarLenAscii => Ok(ds
            .read_raw::<VarLenAscii>()?
            .iter()
            .map(ToString::to_string)
            .collect()),
        Td::FixedAscii(width) => {
            // Rungs must match `FIXED_STRING_CAPS`, which is what
            // `decoded_element_bytes` charges the size guard for.
            read_fixed!(FixedAscii, width, 64, 256, 4096);
            Err(too_wide(context, width))
        }
        Td::FixedUnicode(width) => {
            // Rungs must match `FIXED_STRING_CAPS` — see above.
            read_fixed!(FixedUnicode, width, 64, 256, 4096);
            Err(too_wide(context, width))
        }
        other => Err(NirError::Io(format!(
            "{context}: expected a string dataset, found {other}"
        ))),
    }
}

/// Charge every allocation performed while decoding a string dataset.
fn charge_strings(ds: &Dataset, context: &str, budget: &ReadBudget) -> Result<()> {
    let count = dataset_element_count(ds, context, budget)?;
    let headers = allocation_bytes(count, size_of::<String>());
    match ds.dtype()?.to_descriptor()? {
        Td::VarLenUnicode => {
            let descriptors = allocation_bytes(count, size_of::<VarLenUnicode>());
            // Reject enormous declared counts before asking HDF5 to size the
            // heap, since the VLEN sizing call itself must traverse the data.
            let min = checked_sum([descriptors, headers]);
            check_allocation(budget, context, min)?;
            if budget.limit.is_none() {
                return Ok(());
            }
            let payload = allocation_bytes(vlen_payload_bytes(ds, context)?, 1);
            charge_allocation(
                budget,
                context,
                checked_sum([descriptors, payload, headers, payload]),
            )
        }
        Td::VarLenAscii => {
            let descriptors = allocation_bytes(count, size_of::<VarLenAscii>());
            let min = checked_sum([descriptors, headers]);
            check_allocation(budget, context, min)?;
            if budget.limit.is_none() {
                return Ok(());
            }
            let payload = allocation_bytes(vlen_payload_bytes(ds, context)?, 1);
            charge_allocation(
                budget,
                context,
                checked_sum([descriptors, payload, headers, payload]),
            )
        }
        Td::FixedAscii(width) | Td::FixedUnicode(width) => {
            let Some(capacity) = FIXED_STRING_CAPS.iter().copied().find(|cap| width <= *cap) else {
                return Ok(());
            };
            charge_allocation(
                budget,
                context,
                checked_sum([
                    allocation_bytes(count, capacity),
                    headers,
                    allocation_bytes(count, width),
                ]),
            )
        }
        _ => Ok(()),
    }
}

fn checked_sum<const N: usize>(parts: [Option<usize>; N]) -> Option<usize> {
    parts
        .into_iter()
        .try_fold(0usize, |sum, part| sum.checked_add(part?))
}

/// Ask HDF5 how many heap bytes a VLEN dataset will allocate during `H5Dread`.
#[allow(deprecated)]
fn vlen_payload_bytes(ds: &Dataset, context: &str) -> Result<usize> {
    // `H5Dvlen_get_buf_size` aborts on scalar VLEN across multiple HDF5
    // releases, including the 1.10 series in CI. The containing file size is
    // a safe upper bound for a single in-container scalar heap payload;
    // external storage and VDS have already been rejected.
    if ds.shape().is_empty() {
        return usize::try_from(ds.file()?.size()).map_err(|_| {
            NirError::Io(format!(
                "{context}: containing file size does not fit usize"
            ))
        });
    }

    let dtype = ds.dtype()?;
    let space = ds.space()?;
    let mut bytes: hdf5_sys::h5::hsize_t = 0;
    let status = hdf5::sync::sync(|| {
        // SAFETY: `ds`, `dtype`, and `space` keep live borrowed HDF5 IDs for
        // this call; `&mut bytes` is a valid output pointer, no ownership is
        // transferred, and the hdf5-metno global lock is held by `sync`.
        unsafe { hdf5_sys::h5d::H5Dvlen_get_buf_size(ds.id(), dtype.id(), space.id(), &mut bytes) }
    });
    hdf5::h5check(status).map_err(|e| {
        NirError::Io(format!(
            "{context}: cannot determine variable-length string allocation: {e}"
        ))
    })?;
    usize::try_from(bytes).map_err(|_| {
        NirError::Io(format!(
            "{context}: variable-length string allocation does not fit usize"
        ))
    })
}

fn too_wide(context: &str, width: usize) -> NirError {
    NirError::Io(format!(
        "{context}: fixed-length string of {width} bytes exceeds the supported maximum of 4096"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn count_samples() -> impl Strategy<Value = usize> {
        prop_oneof![
            Just(0usize),
            Just(1usize),
            Just(usize::MAX),
            Just(usize::MAX - 1),
            0usize..4096,
        ]
    }

    fn assert_count_limit(err: NirError, expected: (ReadLimitResource, &str, usize, usize, usize)) {
        match err {
            NirError::ReadCountLimitExceeded {
                resource,
                context,
                limit,
                used,
                requested,
            } => assert_eq!(
                (resource, context.as_str(), limit, used, requested),
                expected
            ),
            other => panic!("expected ReadCountLimitExceeded, got {other:?}"),
        }
    }

    #[test]
    fn read_limit_count_overflow_is_a_structured_error() {
        let budget = ReadBudget::new(&ReadOptions::default().with_max_nodes(Some(usize::MAX)));
        budget.nodes.used.set(usize::MAX);
        let err = budget.charge_nodes("/node/nodes", Some(1)).unwrap_err();
        assert_count_limit(
            err,
            (
                ReadLimitResource::Nodes,
                "/node/nodes",
                usize::MAX,
                usize::MAX,
                1,
            ),
        );
    }

    #[test]
    fn read_limit_count_overflowing_request_is_rejected() {
        let budget = ReadBudget::new(&ReadOptions::default().with_max_edges(Some(1)));
        let err = budget.charge_edges("/node/edges", None).unwrap_err();
        match err {
            NirError::ReadCountLimitExceeded {
                resource: ReadLimitResource::Edges,
                requested,
                ..
            } => assert_eq!(requested, usize::MAX),
            other => panic!("expected ReadCountLimitExceeded, got {other:?}"),
        }
    }

    #[test]
    fn read_limit_exact_count_succeeds_and_next_fails() {
        let budget = ReadBudget::new(&ReadOptions::default().with_max_nested_graphs(Some(2)));
        budget.charge_graph("/node").unwrap();
        budget.charge_graph("sub").unwrap();
        let err = budget.charge_graph("too_deep").unwrap_err();
        assert_count_limit(err, (ReadLimitResource::NestedGraphs, "too_deep", 2, 2, 1));
    }

    #[test]
    fn checked_shape_product_preserves_scalar_and_zero_extent_semantics() {
        assert_eq!(checked_shape_product(&[]), Some(1));
        assert_eq!(checked_shape_product(&[usize::MAX as u64, 2, 0]), Some(0));
        assert_eq!(checked_shape_product(&[usize::MAX as u64, 2]), None);
    }

    #[test]
    fn byte_budget_overflow_errors_preserve_charges() {
        let budget = ReadBudget::new(&ReadOptions::default().with_max_bytes(Some(usize::MAX)));
        budget.charge("previous charge", Some(1)).unwrap();

        for requested in [None, Some(usize::MAX)] {
            let err = NirError::ReadLimitExceeded {
                context: "next charge".into(),
                limit: usize::MAX,
                used: 1,
                requested: usize::MAX,
            };
            assert_eq!(budget.would_fit("next charge", requested), Err(err.clone()));
            assert_eq!(budget.charge("next charge", requested), Err(err));
            assert_eq!(budget.used.get(), 1);
        }

        budget
            .would_fit("final charge", Some(usize::MAX - 1))
            .unwrap();
        assert_eq!(budget.used.get(), 1, "a dry run must not charge");
        budget.charge("final charge", Some(usize::MAX - 1)).unwrap();
        assert_eq!(budget.used.get(), usize::MAX);
    }

    #[test]
    fn default_w_in_charges_the_synthesized_payload() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = File::create(dir.path().join("default-w-in.nir")).unwrap();
        let group = file.create_group("integrator").unwrap();
        let leak = Tensor::from_f32([2], vec![2.0, 3.0]).unwrap();
        let expected = Tensor::from_f32([2], vec![1.0, 1.0]).unwrap();
        let bytes = 2 * size_of::<f32>();
        let short = ReadBudget::new(&ReadOptions::default().with_max_bytes(Some(bytes - 1)));
        let exact = ReadBudget::new(&ReadOptions::default().with_max_bytes(Some(bytes)));

        let reader = |budget| NodeReader {
            group: &group,
            name: "integrator",
            budget,
        };
        assert_eq!(
            reader(&short).w_in(&leak),
            Err(NirError::ReadLimitExceeded {
                context: "integrator.w_in (synthesized)".into(),
                limit: bytes - 1,
                used: 0,
                requested: bytes,
            }),
        );
        assert_eq!(reader(&exact).w_in(&leak), Ok(Some(expected)));
        assert_eq!(exact.used.get(), bytes);
    }

    #[test]
    fn raw_extents_are_not_truncated_to_pointer_width() {
        let extent = 1_u64 << 32;
        #[cfg(target_pointer_width = "32")]
        {
            assert_eq!(checked_shape_product(&[extent]), None);
            assert_eq!(checked_shape_product(&[extent, 0]), None);
        }
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(checked_shape_product(&[extent]), Some(4_294_967_296));
            assert_eq!(checked_shape_product(&[extent, 0]), Some(0));
        }
    }

    #[test]
    fn allocation_layout_limit_applies_to_each_buffer_not_the_charge_sum() {
        let max = isize::MAX as usize;
        assert_eq!(allocation_bytes(max, 1), Some(max));
        assert_eq!(allocation_bytes(max + 1, 1), None);
        assert_eq!(allocation_bytes(max / 8, 8), Some(max - 7));
        assert_eq!(allocation_bytes(max / 8 + 1, 8), None);
        assert_eq!(allocation_bytes(usize::MAX, 2), None);
        assert_eq!(allocation_bytes(0, 8), Some(0));

        let total = checked_sum([allocation_bytes(max, 1), allocation_bytes(max, 1)]);
        assert_eq!(total, Some(usize::MAX - 1));
        let budget = ReadBudget::new(&ReadOptions::default().with_max_bytes(Some(usize::MAX)));
        charge_allocation(&budget, "two buffers", total).unwrap();
        assert_eq!(budget.used.get(), usize::MAX - 1);
    }

    #[test]
    fn allocation_overflow_fails_closed_with_and_without_a_byte_limit() {
        let dual_buffer = size_of::<u64>().checked_add(size_of::<i64>());
        let u64_request = dual_buffer.and_then(|width| usize::MAX.checked_mul(width));
        assert_eq!(u64_request, None);

        let unbounded = ReadBudget::new(&ReadOptions::default());
        assert!(matches!(
            charge_allocation(&unbounded, "u64", u64_request),
            Err(NirError::InvalidTensor(_))
        ));

        let bounded = ReadBudget::new(&ReadOptions::default().with_max_bytes(Some(usize::MAX)));
        assert!(matches!(
            charge_allocation(&bounded, "u64", u64_request),
            Err(NirError::ReadLimitExceeded { .. })
        ));

        let string_request = checked_sum([Some(usize::MAX), Some(size_of::<String>())]);
        assert_eq!(string_request, None);
        assert!(matches!(
            check_allocation(&unbounded, "strings", string_request),
            Err(NirError::InvalidTensor(_))
        ));
        assert!(matches!(
            check_allocation(&bounded, "strings", string_request),
            Err(NirError::ReadLimitExceeded { .. })
        ));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn read_limit_count_charge_matches_checked_add(
            used in count_samples(),
            requested in count_samples(),
            limit in count_samples(),
        ) {
            let budget = ReadBudget::new(&ReadOptions::default().with_max_nodes(Some(limit)));
            budget.nodes.used.set(used);
            let result = budget.charge_nodes("ctx", Some(requested));
            match used.checked_add(requested) {
                None => {
                    prop_assert!(result.is_err());
                    prop_assert_eq!(budget.nodes.used.get(), used);
                }
                Some(next) if next > limit => {
                    prop_assert!(result.is_err());
                    prop_assert_eq!(budget.nodes.used.get(), used);
                }
                Some(next) => {
                    prop_assert!(result.is_ok());
                    prop_assert_eq!(budget.nodes.used.get(), next);
                }
            }
        }
    }
}
