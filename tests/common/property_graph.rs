// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small, shrinkable graph cases shared by the JSON and HDF5 property tests.

use nir_rs::nodes::{
    Affine, AvgPool2d, Conv1d, Conv2d, CubaLi, CubaLif, Delay, Flatten, I, If, Input, Li, Lif,
    Linear, Output, Padding, Scale, SumPool2d, Threshold,
};
use nir_rs::types::{MetadataMap, MetadataValue, Tensor};
use nir_rs::{NirGraph, NirNode};
use proptest::prelude::*;

/// Shrinking works on this small description rather than on an entire graph.
#[derive(Debug)]
pub(crate) struct GraphCase {
    width: usize,
    seed: i16,
    depth: usize,
    suffix: String,
    padding: u8,
    declared_extents: bool,
}

pub(crate) fn graph_cases() -> impl Strategy<Value = GraphCase> {
    (
        1usize..4,
        -32i16..=32,
        1usize..4,
        "[a-z0-9]{0,4}",
        0u8..3,
        any::<bool>(),
    )
        .prop_map(
            |(width, seed, depth, suffix, padding, declared_extents)| GraphCase {
                width,
                seed,
                depth,
                suffix,
                padding,
                declared_extents,
            },
        )
}

impl GraphCase {
    /// Finite parameters and metadata only: JSON does not preserve non-finites.
    pub(crate) fn graph(&self) -> NirGraph {
        let mut graph = NirGraph::default();
        for node in self
            .transform_nodes()
            .into_iter()
            .chain(self.dynamics_nodes())
            .chain(self.utility_nodes())
        {
            graph
                .insert_node(node.type_name().to_ascii_lowercase(), node)
                .unwrap();
        }

        // The graph is structurally valid; shape inference across these
        // unrelated node families is intentionally outside this test.
        let sub = format!("sub-{}", self.suffix);
        graph
            .insert_node(&sub, NirNode::Graph(Box::new(self.nested_graph())))
            .unwrap();
        graph.add_edge("input", &sub);
        graph.add_edge(&sub, "output");
        graph.metadata = self.graph_metadata();
        graph
    }

    fn tensor(&self, shape: &[usize], offset: f32) -> Tensor {
        let elems = shape.iter().product::<usize>();
        let values: Vec<_> = (0..elems)
            .map(|i| offset + f32::from(self.seed) / 8.0 + i as f32)
            .collect();
        Tensor::from_f32(shape, values).unwrap()
    }

    fn signal(&self, offset: f32) -> Tensor {
        self.tensor(&[self.width], offset)
    }

    fn padding(&self, rank: usize) -> Padding {
        match self.padding {
            0 => Padding::Same,
            1 => Padding::Valid,
            _ => Padding::Explicit(vec![i64::from(self.seed).rem_euclid(2); rank]),
        }
    }

    fn node_metadata(&self) -> MetadataMap {
        MetadataMap::from([("source".into(), MetadataValue::I64(self.seed.into()))])
    }

    fn transform_nodes(&self) -> [NirNode; 7] {
        let n = self.width;
        [
            NirNode::Affine(Affine {
                weight: self.tensor(&[n, n], 0.0),
                bias: self.signal(8.0),
                metadata: self.node_metadata(),
            }),
            NirNode::Linear(Linear {
                weight: self.tensor(&[n, n], 0.0),
                metadata: self.node_metadata(),
            }),
            NirNode::Scale(Scale {
                scale: self.signal(1.0),
                metadata: self.node_metadata(),
            }),
            NirNode::Conv1d(Conv1d {
                weight: self.tensor(&[n, n, 2], 0.0),
                stride: vec![1],
                padding: self.padding(1),
                dilation: vec![2],
                groups: 1,
                bias: self.signal(8.0),
                input_shape: self.declared_extents.then_some(n + 2),
                metadata: self.node_metadata(),
            }),
            NirNode::Conv2d(Conv2d {
                weight: self.tensor(&[n, n, 1, 2], 0.0),
                stride: vec![1, 2],
                padding: self.padding(2),
                dilation: vec![2, 1],
                groups: 1,
                bias: self.signal(8.0),
                input_shape: self.declared_extents.then_some(vec![n + 1, n + 2]),
                metadata: self.node_metadata(),
            }),
            NirNode::Delay(Delay {
                delay: self.tensor(&[n, 0], 0.0),
                metadata: self.node_metadata(),
            }),
            NirNode::Flatten(Flatten {
                start_dim: 1,
                end_dim: -1,
                input_type: self.declared_extents.then_some(vec![n, n + 1]),
                metadata: self.node_metadata(),
            }),
        ]
    }

    fn dynamics_nodes(&self) -> [NirNode; 6] {
        // Use distinct offsets for same-shaped fields so swapping fields
        // changes the decoded graph even in the smallest shrunk case.
        [
            NirNode::CubaLi(CubaLi {
                tau_syn: self.signal(8.0),
                tau_mem: self.signal(16.0),
                r: self.signal(24.0),
                v_leak: self.signal(-24.0),
                w_in: Some(self.signal(40.0)),
                metadata: self.node_metadata(),
            }),
            NirNode::CubaLif(CubaLif {
                tau_syn: self.signal(8.0),
                tau_mem: self.signal(16.0),
                r: self.signal(24.0),
                v_leak: self.signal(-24.0),
                v_threshold: self.signal(32.0),
                v_reset: Some(self.signal(-16.0)),
                w_in: Some(self.signal(40.0)),
                metadata: self.node_metadata(),
            }),
            NirNode::I(I {
                r: self.signal(24.0),
                metadata: self.node_metadata(),
            }),
            NirNode::If(If {
                r: self.signal(24.0),
                v_threshold: self.signal(32.0),
                v_reset: Some(self.signal(-16.0)),
                metadata: self.node_metadata(),
            }),
            NirNode::Li(Li {
                tau: self.signal(8.0),
                r: self.signal(24.0),
                v_leak: self.signal(-24.0),
                metadata: self.node_metadata(),
            }),
            NirNode::Lif(Lif {
                tau: self.signal(8.0),
                r: self.signal(24.0),
                v_leak: self.signal(-24.0),
                v_threshold: self.signal(32.0),
                v_reset: Some(self.signal(-16.0)),
                metadata: self.node_metadata(),
            }),
        ]
    }

    fn utility_nodes(&self) -> [NirNode; 5] {
        let extents = |values: [i64; 2]| Tensor::from_i64([2], values).unwrap();
        [
            NirNode::Input(Input {
                shape: vec![self.width],
                metadata: self.node_metadata(),
            }),
            NirNode::Output(Output {
                shape: vec![self.width],
                metadata: self.node_metadata(),
            }),
            NirNode::SumPool2d(SumPool2d {
                kernel_size: extents([2, 1]),
                stride: extents([1, 2]),
                padding: extents([0, 1]),
                metadata: self.node_metadata(),
            }),
            NirNode::AvgPool2d(AvgPool2d {
                kernel_size: extents([1, 2]),
                stride: extents([2, 1]),
                padding: extents([1, 0]),
                metadata: self.node_metadata(),
            }),
            NirNode::Threshold(Threshold {
                threshold: self.tensor(&[], 0.0),
                metadata: self.node_metadata(),
            }),
        ]
    }

    fn nested_graph(&self) -> NirGraph {
        let mut nested = NirGraph::default();
        nested
            .insert_node(
                "in",
                NirNode::Input(Input {
                    shape: vec![self.width],
                    metadata: self.node_metadata(),
                }),
            )
            .unwrap();
        nested
            .insert_node(
                "out",
                NirNode::Output(Output {
                    shape: vec![self.width],
                    metadata: self.node_metadata(),
                }),
            )
            .unwrap();
        nested.add_edge("in", "out");
        nested.metadata = self.node_metadata();

        for level in 1..self.depth {
            let mut outer = NirGraph::default();
            outer
                .insert_node(
                    format!("layer{level}-{}", self.suffix),
                    NirNode::Graph(Box::new(nested)),
                )
                .unwrap();
            nested = outer;
        }
        nested
    }

    fn graph_metadata(&self) -> MetadataMap {
        let n = self.width;
        let mask: Vec<_> = (0..n)
            .map(|i| (self.seed.unsigned_abs() as usize + i).is_multiple_of(2))
            .collect();
        MetadataMap::from([
            (
                "label".into(),
                MetadataValue::String(format!("Case β-{}", self.suffix)),
            ),
            (
                "labels".into(),
                MetadataValue::StringList((0..n).map(|i| format!("tag{i}")).collect()),
            ),
            (
                "gain".into(),
                MetadataValue::F64(f64::from(self.seed) / 8.0),
            ),
            ("enabled".into(), MetadataValue::Bool(self.declared_extents)),
            (
                "mask".into(),
                MetadataValue::Tensor(Tensor::from_bool([n], mask).unwrap()),
            ),
        ])
    }
}
