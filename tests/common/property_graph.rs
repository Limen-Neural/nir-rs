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
        let n = self.width;
        let real = |shape: &[usize]| {
            let elems = shape.iter().product::<usize>();
            let values: Vec<_> = (0..elems)
                .map(|i| f32::from(self.seed) / 8.0 + i as f32)
                .collect();
            Tensor::from_f32(shape, values).unwrap()
        };
        let vec = || real(&[n]);
        let endpoints = || vec![n];
        let padding = |rank| match self.padding {
            0 => Padding::Same,
            1 => Padding::Valid,
            _ => Padding::Explicit(vec![i64::from(self.seed).rem_euclid(2); rank]),
        };
        let metadata =
            || MetadataMap::from([("source".into(), MetadataValue::I64(self.seed.into()))]);
        let extents = |values: [i64; 2]| Tensor::from_i64([2], values.to_vec()).unwrap();
        let entries = [
            NirNode::Input(Input {
                shape: endpoints(),
                metadata: metadata(),
            }),
            NirNode::Affine(Affine {
                weight: real(&[n, n]),
                bias: vec(),
                metadata: metadata(),
            }),
            NirNode::Linear(Linear {
                weight: real(&[n, n]),
                metadata: metadata(),
            }),
            NirNode::Scale(Scale {
                scale: vec(),
                metadata: metadata(),
            }),
            NirNode::Conv1d(Conv1d {
                weight: real(&[n, n, 2]),
                stride: vec![1],
                padding: padding(1),
                dilation: vec![1],
                groups: 1,
                bias: vec(),
                input_shape: self.declared_extents.then_some(n + 2),
                metadata: metadata(),
            }),
            NirNode::Conv2d(Conv2d {
                weight: real(&[n, n, 1, 2]),
                stride: vec![1, 1],
                padding: padding(2),
                dilation: vec![1, 1],
                groups: 1,
                bias: vec(),
                input_shape: self.declared_extents.then_some(vec![n + 1, n + 2]),
                metadata: metadata(),
            }),
            NirNode::CubaLi(CubaLi {
                tau_syn: vec(),
                tau_mem: vec(),
                r: vec(),
                v_leak: vec(),
                w_in: Some(vec()),
                metadata: metadata(),
            }),
            NirNode::CubaLif(CubaLif {
                tau_syn: vec(),
                tau_mem: vec(),
                r: vec(),
                v_leak: vec(),
                v_threshold: vec(),
                v_reset: Some(vec()),
                w_in: Some(vec()),
                metadata: metadata(),
            }),
            NirNode::Delay(Delay {
                delay: real(&[n, 0]),
                metadata: metadata(),
            }),
            NirNode::Flatten(Flatten {
                start_dim: 1,
                end_dim: -1,
                input_type: self.declared_extents.then_some(vec![n, n + 1]),
                metadata: metadata(),
            }),
            NirNode::I(I {
                r: vec(),
                metadata: metadata(),
            }),
            NirNode::If(If {
                r: vec(),
                v_threshold: vec(),
                v_reset: Some(vec()),
                metadata: metadata(),
            }),
            NirNode::Li(Li {
                tau: vec(),
                r: vec(),
                v_leak: vec(),
                metadata: metadata(),
            }),
            NirNode::Lif(Lif {
                tau: vec(),
                r: vec(),
                v_leak: vec(),
                v_threshold: vec(),
                v_reset: Some(vec()),
                metadata: metadata(),
            }),
            NirNode::SumPool2d(SumPool2d {
                kernel_size: extents([2, 1]),
                stride: extents([2, 1]),
                padding: extents([0, 1]),
                metadata: metadata(),
            }),
            NirNode::AvgPool2d(AvgPool2d {
                kernel_size: extents([1, 2]),
                stride: extents([1, 2]),
                padding: extents([1, 0]),
                metadata: metadata(),
            }),
            NirNode::Threshold(Threshold {
                threshold: real(&[]),
                metadata: metadata(),
            }),
            NirNode::Output(Output {
                shape: endpoints(),
                metadata: metadata(),
            }),
        ];

        let mut graph = NirGraph::new();
        for node in entries {
            graph
                .insert_node(node.type_name().to_ascii_lowercase(), node)
                .unwrap();
        }

        // The graph is structurally valid; shape inference across these
        // unrelated node families is intentionally outside this test.
        let mut nested = NirGraph::new();
        nested
            .insert_node(
                "in",
                NirNode::Input(Input {
                    shape: endpoints(),
                    metadata: metadata(),
                }),
            )
            .unwrap();
        nested
            .insert_node(
                "out",
                NirNode::Output(Output {
                    shape: endpoints(),
                    metadata: metadata(),
                }),
            )
            .unwrap();
        nested.add_edge("in", "out");
        nested.metadata = metadata();
        for level in 1..self.depth {
            let mut outer = NirGraph::new();
            outer
                .insert_node(
                    format!("layer{level}-{}", self.suffix),
                    NirNode::Graph(Box::new(nested)),
                )
                .unwrap();
            nested = outer;
        }
        let sub = format!("sub-{}", self.suffix);
        graph
            .insert_node(&sub, NirNode::Graph(Box::new(nested)))
            .unwrap();
        graph.add_edge("input", &sub);
        graph.add_edge(&sub, "output");

        let mask: Vec<_> = (0..n)
            .map(|i| (self.seed.unsigned_abs() as usize + i).is_multiple_of(2))
            .collect();
        graph.metadata = MetadataMap::from([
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
        ]);
        graph
    }
}
