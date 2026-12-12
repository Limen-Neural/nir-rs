// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone bridge for the opt-in Python oracle; not a root Cargo target.

use nir_rs::io::{self, WriteOptions};
use nir_rs::nodes::{
    AvgPool2d, Conv1d, CubaLi, Delay, I, Input, Li, Output, Padding, Scale, Threshold,
};
use nir_rs::types::Tensor;
use nir_rs::{NirGraph, NirNode};
use serde_json::{Value, json};
use std::{env, error::Error, ffi::OsString, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn f(values: [f32; 2]) -> Tensor {
    Tensor::from_f32([2], values).unwrap()
}

fn ints(values: [i64; 2]) -> Tensor {
    Tensor::from_i64([2], values).unwrap()
}

fn neuron_front() -> Vec<(&'static str, NirNode)> {
    let m = Default::default;
    vec![
        (
            "n_input",
            NirNode::Input(Input {
                shape: vec![2],
                metadata: m(),
            }),
        ),
        (
            "n_scale",
            NirNode::Scale(Scale {
                scale: f([0.5, 2.0]),
                metadata: m(),
            }),
        ),
        (
            "n_delay",
            NirNode::Delay(Delay {
                delay: f([0.001, 0.002]),
                metadata: m(),
            }),
        ),
        (
            "n_threshold",
            NirNode::Threshold(Threshold {
                threshold: f([0.25, 0.75]),
                metadata: m(),
            }),
        ),
    ]
}

fn neuron_back() -> Vec<(&'static str, NirNode)> {
    let m = Default::default;
    vec![
        (
            "n_i",
            NirNode::I(I {
                r: f([1.0, 2.0]),
                metadata: m(),
            }),
        ),
        (
            "n_li",
            NirNode::Li(Li {
                tau: f([0.01, 0.02]),
                r: f([1.5, 2.5]),
                v_leak: f([-0.1, -0.2]),
                metadata: m(),
            }),
        ),
        (
            "n_cubali",
            NirNode::CubaLi(CubaLi {
                tau_syn: f([0.003, 0.004]),
                tau_mem: f([0.01, 0.02]),
                r: f([1.0, 2.0]),
                v_leak: f([-0.3, -0.4]),
                w_in: Some(f([0.75, 1.25])),
                metadata: m(),
            }),
        ),
        (
            "n_output",
            NirNode::Output(Output {
                shape: vec![2],
                metadata: m(),
            }),
        ),
    ]
}

fn convolution() -> Vec<(&'static str, NirNode)> {
    let m = Default::default;
    vec![
        (
            "c_input",
            NirNode::Input(Input {
                shape: vec![1, 4],
                metadata: m(),
            }),
        ),
        (
            "c_conv1d",
            NirNode::Conv1d(Conv1d {
                weight: Tensor::from_f32([1, 1, 3], [0.25, 0.5, 0.25]).unwrap(),
                stride: vec![1],
                padding: Padding::Same,
                dilation: vec![1],
                groups: 1,
                bias: Tensor::from_f32([1], [0.0]).unwrap(),
                input_shape: Some(4),
                metadata: m(),
            }),
        ),
        (
            "c_output",
            NirNode::Output(Output {
                shape: vec![1, 4],
                metadata: m(),
            }),
        ),
    ]
}

fn pooling() -> Vec<(&'static str, NirNode)> {
    let m = Default::default;
    vec![
        (
            "p_input",
            NirNode::Input(Input {
                shape: vec![1, 4, 4],
                metadata: m(),
            }),
        ),
        (
            "p_avgpool2d",
            NirNode::AvgPool2d(AvgPool2d {
                kernel_size: ints([2, 2]),
                stride: ints([1, 2]),
                padding: ints([0, 0]),
                metadata: m(),
            }),
        ),
        (
            "p_output",
            NirNode::Output(Output {
                shape: vec![1, 3, 2],
                metadata: m(),
            }),
        ),
    ]
}

// Independent Rust constructors: compare the first Python decode to these
// expected fields, and write these graphs without reading any Python fixture.
fn synthetic() -> NirGraph {
    let mut g = NirGraph::new();
    g.version = Some("1.0.8".into());
    let nodes = neuron_front()
        .into_iter()
        .chain(neuron_back())
        .chain(convolution())
        .chain(pooling());
    for (name, node) in nodes {
        g.insert_node(name, node).unwrap();
    }
    for chain in [
        &[
            "n_input",
            "n_scale",
            "n_delay",
            "n_threshold",
            "n_i",
            "n_li",
            "n_cubali",
            "n_output",
        ][..],
        &["c_input", "c_conv1d", "c_output"],
        &["p_input", "p_avgpool2d", "p_output"],
    ] {
        for pair in chain.windows(2) {
            g.add_edge(pair[0], pair[1]);
        }
    }
    g
}

fn outcome(result: nir_rs::Result<()>) -> Value {
    match result {
        Ok(()) => json!({"ok": true, "detail": ""}),
        Err(e) => json!({"ok": false, "detail": e.to_string()}),
    }
}

fn generate(path: &Path) -> Result<()> {
    let graph = synthetic();
    graph.validate_structure()?;
    graph.validate_parameters()?;
    graph.check_types()?;
    io::write(path, &graph)?;
    Ok(())
}

fn inspect(path: &Path) -> Result<()> {
    let graph = io::read(path)?;
    println!(
        "{}",
        json!({
            "version": io::read_version(path)?,
            "hdf5": hdf5::library_version(),
            "validate_structure": outcome(graph.validate_structure()),
            "validate_parameters": outcome(graph.validate_parameters()),
            "check_types": outcome(graph.check_types()),
        })
    );
    Ok(())
}

fn rewrite(path: &Path, output: &Path, validation: &std::ffi::OsStr) -> Result<()> {
    // The explicit opt-out is used for the paper graphs with unresolved edges.
    let validate = match validation.to_str() {
        Some("validate") => true,
        Some("no-validate") => false,
        _ => return Err("expected validate/no-validate".into()),
    };
    let graph = io::read(path)?;
    io::write_with(
        output,
        &graph,
        &WriteOptions::default().with_validation(validate),
    )?;
    let decoded = io::read(output)?;
    assert_eq!(decoded, graph, "Rust rewrite lost graph fields");
    Ok(())
}

fn assert_synthetic(path: &Path) -> Result<()> {
    let graph = io::read(path)?;
    assert_eq!(
        graph,
        synthetic(),
        "first decode differs from independent expected fields"
    );
    Ok(())
}

fn main() -> Result<()> {
    // Preserve OS-native paths and discard argv[0], which the caller controls.
    // nosemgrep: rust.lang.security.args-os.args-os
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [command, path] => {
            let path: &Path = Path::new(path);
            match command.to_str() {
                Some("generate") => generate(path),
                Some("inspect") => inspect(path),
                Some("assert-synthetic") => assert_synthetic(path),
                _ => Err("expected inspect/generate/assert-synthetic PATH".into()),
            }
        }
        [command, path, output, validation] if command == "rewrite" => {
            let path: &Path = Path::new(path);
            let output: &Path = Path::new(output);
            rewrite(path, output, validation)
        }
        _ => Err("expected inspect/generate/assert-synthetic PATH or rewrite INPUT OUTPUT validate/no-validate".into()),
    }
}
