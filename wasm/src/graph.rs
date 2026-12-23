use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::kernels::{conv1d_f32, conv_transpose1d_f32, gemm_op, lstm_bidirectional_f32, matmul_f32};
use crate::ops::{arith_f32_into, compute_reshape_dims, compute_unsqueeze_dims, eval_op, read_i64_into, Rng};
use crate::proto::{parse_model, DataType, NodeProto};
use crate::quant::QuantWeight;
use crate::tensor::{copy_slice, f16_to_f32, BufferPool, Tensor, TensorData};
use kitten_kernels::{leaky_relu_raw, pow_scalar_raw, unary_f32_raw};

const CACHE_QW_MAX_NUMEL: usize = 524_288;

struct StringInterner {
    names: Vec<String>,
    slots: Vec<u32>,
}

fn fnv1a(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl StringInterner {
    fn new() -> Self {
        Self {
            names: Vec::new(),
            slots: vec![u32::MAX; 64],
        }
    }

    fn rehash(&mut self) {
        let new_cap = self.slots.len() * 2;
        let mask = new_cap - 1;
        let mut new_slots = vec![u32::MAX; new_cap];
        for (id, name) in self.names.iter().enumerate() {
            let mut pos = (fnv1a(name) as usize) & mask;
            while new_slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = id as u32;
        }
        self.slots = new_slots;
    }

    fn lookup(&self, name: &str) -> (usize, Option<usize>) {
        let mask = self.slots.len() - 1;
        let mut pos = (fnv1a(name) as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                return (pos, None);
            }
            let id = slot as usize;
            if self.names[id] == name {
                return (pos, Some(id));
            }
            pos = (pos + 1) & mask;
        }
    }

    fn get(&self, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        self.lookup(name).1
    }

    fn intern(&mut self, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        if (self.names.len() + 1) * 2 > self.slots.len() {
            self.rehash();
        }
        let (pos, found) = self.lookup(name);
        if let Some(id) = found {
            return Some(id);
        }
        let id = self.names.len();
        self.names.push(name.to_owned());
        self.slots[pos] = id as u32;
        Some(id)
    }
}

enum NodeOp {
    MatMul,
    Gemm {
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
    Conv1d {
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        group: usize,
    },
    ConvTranspose1d {
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        output_padding: usize,
        group: usize,
    },
    Lstm {
        hidden_size: usize,
    },
    Gather {
        axis: i64,
    },
    Reshape {
        allowzero: bool,
    },
    Unsqueeze {
        axes_attr: Option<Vec<i64>>,
    },
    Generic,
}

struct CompiledNode {
    op: NodeOp,
    node: NodeProto,
    inputs: Vec<Option<usize>>,
    outputs: Vec<Option<usize>>,
}

enum WeightSrc {
    Value,
    Static,
    ScratchW,
    ScratchR,
}

struct ExecState {
    static_tensors: Vec<Option<Tensor>>,
    quant_weights: Vec<Option<QuantWeight>>,
    values: Vec<Option<Tensor>>,
    use_count: Vec<usize>,
    last_use: Vec<Option<usize>>,
    cache_during_run: Vec<bool>,
    is_graph_output: Vec<bool>,
    scratch_w: Vec<f32>,
    scratch_r: Vec<f32>,
    temps: Vec<(usize, Tensor)>,
}

pub struct Model {
    nodes: Vec<CompiledNode>,
    state: ExecState,
    pool: BufferPool,
    input_ids: [usize; 3],
    output_ids: Vec<usize>,
    output_names: Vec<String>,
    waveform_out_idx: usize,
    durations_out_idx: usize,
}

fn parse_pair_pads(pads: Option<&[i64]>) -> Result<(usize, usize), &'static str> {
    match pads {
        None | Some([]) => Ok((0, 0)),
        Some([l, r]) if *l >= 0 && *r >= 0 => Ok((*l as usize, *r as usize)),
        _ => Err("bad pads"),
    }
}

fn parse_single_pos(vals: Option<&[i64]>, default: usize) -> Result<usize, &'static str> {
    match vals {
        None | Some([]) => Ok(default),
        Some([v]) if *v >= 1 => Ok(*v as usize),
        _ => Err("bad conv attr"),
    }
}

fn parse_conv_common(node: &NodeProto) -> Result<(usize, usize, usize, usize, usize), &'static str> {
    if let Some(ap) = node.attr_str("auto_pad") {
        if ap != "NOTSET" && ap != "VALID" {
            return Err("bad auto_pad");
        }
    }
    let stride = parse_single_pos(node.attr_ints("strides"), 1)?;
    let (pad_left, pad_right) = parse_pair_pads(node.attr_ints("pads"))?;
    let dilation = parse_single_pos(node.attr_ints("dilations"), 1)?;
    let group_raw = node.attr_int("group").unwrap_or(1);
    if group_raw < 1 {
        return Err("bad group");
    }
    Ok((stride, pad_left, pad_right, dilation, group_raw as usize))
}

#[inline(never)]
fn compile_op(node: &NodeProto) -> Result<NodeOp, &'static str> {
    match node.op_type.as_str() {
        "MatMul" => Ok(NodeOp::MatMul),
        "Gemm" => Ok(NodeOp::Gemm {
            alpha: node.attr_float("alpha").unwrap_or(1.0),
            beta: node.attr_float("beta").unwrap_or(1.0),
            trans_a: node.attr_int("transA").unwrap_or(0) != 0,
            trans_b: node.attr_int("transB").unwrap_or(0) != 0,
        }),
        "Conv" => {
            let (stride, pad_left, pad_right, dilation, group) = parse_conv_common(node)?;
            Ok(NodeOp::Conv1d { stride, pad_left, pad_right, dilation, group })
        }
        "ConvTranspose" => {
            if node.attr_ints("output_shape").is_some() {
                return Err("bad output_shape");
            }
            let (stride, pad_left, pad_right, dilation, group) = parse_conv_common(node)?;
            let output_padding = match node.attr_ints("output_padding") {
                None | Some([]) => 0,
                Some([v]) if *v >= 0 => *v as usize,
                _ => return Err("bad output_padding"),
            };
            Ok(NodeOp::ConvTranspose1d {
                stride, pad_left, pad_right, dilation, output_padding, group,
            })
        }
        "LSTM" => {
            if node.attr_str("direction").unwrap_or("forward") != "bidirectional"
                || node.attr_int("layout").unwrap_or(0) != 0
                || node.attr_int("input_forget").unwrap_or(0) != 0
                || node.attr_float("clip").is_some()
                || node.inputs.get(7).is_some_and(|s| !s.is_empty())
            {
                return Err("unsupported LSTM");
            }
            let hs = node.attr_int("hidden_size").ok_or("no hidden_size")?;
            if hs < 1 {
                return Err("bad hidden_size");
            }
            Ok(NodeOp::Lstm {
                hidden_size: hs as usize,
            })
        }
        "Gather" => Ok(NodeOp::Gather {
            axis: node.attr_int("axis").unwrap_or(0),
        }),
        "Reshape" => Ok(NodeOp::Reshape {
            allowzero: node.attr_int("allowzero").unwrap_or(0) != 0,
        }),
        "Unsqueeze" => Ok(NodeOp::Unsqueeze {
            axes_attr: node.attr_ints("axes").map(|s| s.to_vec()),
        }),
        _ => Ok(NodeOp::Generic),
    }
}

fn recompute_ref_counts(
    nodes: &[CompiledNode],
    removed: &[bool],
    is_graph_output: &[bool],
    num_tensors: usize,
) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut counts = vec![0usize; num_tensors];
    let mut sole_consumer = vec![None; num_tensors];
    for (idx, rn) in nodes.iter().enumerate() {
        if removed[idx] {
            continue;
        }
        for &opt_tid in &rn.inputs {
            if let Some(tid) = opt_tid {
                counts[tid] += 1;
                sole_consumer[tid] = if counts[tid] == 1 && !is_graph_output[tid] {
                    Some(idx)
                } else {
                    None
                };
            }
        }
    }
    for (tid, &is_out) in is_graph_output.iter().enumerate() {
        if is_out {
            counts[tid] += 1;
            sole_consumer[tid] = None;
        }
    }
    (counts, sole_consumer)
}

fn release_static_ref(
    tid: usize,
    ref_counts: &mut [usize],
    static_tensors: &mut [Option<Tensor>],
    is_graph_output: &[bool],
) {
    if ref_counts[tid] > 0 {
        ref_counts[tid] -= 1;
        if ref_counts[tid] == 0 && !is_graph_output[tid] {
            static_tensors[tid] = None;
        }
    }
}

#[inline(never)]
fn fold_static_ops(
    nodes: &[CompiledNode],
    removed: &mut [bool],
    static_tensors: &mut [Option<Tensor>],
    quant_weights: &mut [Option<QuantWeight>],
    is_graph_output: &[bool],
    num_tensors: usize,
) -> Result<(), &'static str> {
    for (idx, rn) in nodes.iter().enumerate() {
        if rn.node.op_type == "Constant" {
            let tp = rn.node.attr_tensor("value").ok_or("missing Constant value")?;
            if let Some(Some(out_tid)) = rn.outputs.first() {
                static_tensors[*out_tid] = Some(Tensor::from_proto(tp)?);
            }
            removed[idx] = true;
        }
    }

    let (mut ref_counts, sole_consumer) =
        recompute_ref_counts(nodes, removed, is_graph_output, num_tensors);

    for idx in 0..nodes.len() {
        if removed[idx] || nodes[idx].node.op_type != "DequantizeLinear" {
            continue;
        }
        let rn = &nodes[idx];
        let (Some(Some(x_tid)), Some(Some(scale_tid)), Some(Some(dq_out_tid))) =
            (rn.inputs.first(), rn.inputs.get(1), rn.outputs.first())
        else {
            continue;
        };
        let (x_tid, scale_tid, dq_out_tid) = (*x_tid, *scale_tid, *dq_out_tid);
        let zp_tid = rn.inputs.get(2).copied().flatten();

        let (Some(x_t), Some(s_t)) = (&static_tensors[x_tid], &static_tensors[scale_tid]) else {
            continue;
        };
        if !matches!(x_t.dtype(), DataType::Int4 | DataType::Int8) {
            continue;
        }
        let zp_t = match zp_tid {
            Some(id) => match &static_tensors[id] {
                Some(t) => Some(t),
                None => continue,
            },
            None => None,
        };

        let axis = rn
            .node
            .attr_int("axis")
            .unwrap_or_else(|| if x_t.rank() <= 1 { 0 } else { 1 });
        let block_size = match rn.node.attr_int("block_size") {
            Some(v) if v < 0 => return Err("bad block_size"),
            Some(0) | None => None,
            Some(v) => Some(v as usize),
        };

        let cast_consumer = sole_consumer[dq_out_tid].and_then(|c_idx| {
            if removed[c_idx] {
                return None;
            }
            let cn = &nodes[c_idx];
            if cn.node.op_type == "Cast"
                && cn.node.attr_int("to") == Some(1)
                && cn.inputs.first().copied().flatten() == Some(dq_out_tid)
                && cn.outputs.len() == 1
            {
                cn.outputs[0].map(|out_tid| (c_idx, out_tid))
            } else {
                None
            }
        });

        if cast_consumer.is_some() || s_t.dtype() == DataType::Float {
            let can_move = ref_counts[x_tid] == 1
                && !is_graph_output[x_tid]
                && ref_counts[scale_tid] == 1
                && !is_graph_output[scale_tid]
                && zp_tid.is_none_or(|z| ref_counts[z] == 1 && !is_graph_output[z]);
            let (xt, st, zt) = if can_move {
                ref_counts[x_tid] = 0;
                ref_counts[scale_tid] = 0;
                if let Some(zid) = zp_tid {
                    ref_counts[zid] = 0;
                }
                (
                    static_tensors[x_tid].take().ok_or("missing tensor")?,
                    static_tensors[scale_tid].take().ok_or("missing tensor")?,
                    zp_tid.and_then(|zid| static_tensors[zid].take()),
                )
            } else {
                let res = (x_t.clone(), s_t.clone(), zp_t.cloned());
                release_static_ref(x_tid, &mut ref_counts, static_tensors, is_graph_output);
                release_static_ref(scale_tid, &mut ref_counts, static_tensors, is_graph_output);
                if let Some(zid) = zp_tid {
                    release_static_ref(zid, &mut ref_counts, static_tensors, is_graph_output);
                }
                res
            };
            let qw = QuantWeight::from_tensors_owned(xt, st, zt, axis, block_size)?;
            if let Some((c_idx, cast_out_tid)) = cast_consumer {
                quant_weights[cast_out_tid] = Some(qw);
                removed[c_idx] = true;
            } else {
                quant_weights[dq_out_tid] = Some(qw);
            }
            removed[idx] = true;
        }
    }

    for idx in 0..nodes.len() {
        if removed[idx] || nodes[idx].node.op_type != "Cast" {
            continue;
        }
        if nodes[idx].node.attr_int("to") != Some(1) {
            continue;
        }
        let rn = &nodes[idx];
        let (Some(Some(in_tid)), true, Some(Some(out_tid))) =
            (rn.inputs.first(), rn.outputs.len() == 1, rn.outputs.first())
        else {
            continue;
        };
        let (in_tid, out_tid) = (*in_tid, *out_tid);
        if let Some(t) = &static_tensors[in_tid] {
            if t.dtype() == DataType::Float16 {
                let f32_vec: Vec<f32> = t.f16_slice()?.iter().map(|&b| f16_to_f32(b)).collect();
                static_tensors[out_tid] = Some(Tensor {
                    dims: t.dims.clone(),
                    data: TensorData::F32(f32_vec),
                });
                removed[idx] = true;
                release_static_ref(in_tid, &mut ref_counts, static_tensors, is_graph_output);
            }
        }
    }
    Ok(())
}

fn find_named_id(
    names: &[String],
    interner: &StringInterner,
    target: &str,
) -> Result<usize, &'static str> {
    if !names.iter().any(|n| n == target) {
        return Err("missing input");
    }
    interner.get(target).ok_or("missing input")
}

fn find_output_idx(
    output_names: &[String],
    candidates: &[&str],
    fallback_idx: usize,
) -> Result<usize, &'static str> {
    for target in candidates {
        if let Some(pos) = output_names.iter().position(|n| n == *target) {
            return Ok(pos);
        }
    }
    if fallback_idx < output_names.len() {
        Ok(fallback_idx)
    } else {
        Err("missing output")
    }
}

impl Model {
    #[inline(never)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let model = parse_model(bytes)?;
        let graph = model.graph;

        let mut interner = StringInterner::new();
        for name in &graph.inputs {
            interner.intern(name);
        }
        for tp in &graph.initializers {
            if tp.name.is_empty() {
                return Err("bad initializer");
            }
            interner.intern(&tp.name);
        }

        let mut nodes = Vec::with_capacity(graph.nodes.len());
        for node in graph.nodes {
            let inputs = node.inputs.iter().map(|n| interner.intern(n)).collect();
            let outputs = node.outputs.iter().map(|n| interner.intern(n)).collect();
            nodes.push(CompiledNode {
                op: NodeOp::Generic,
                node,
                inputs,
                outputs,
            });
        }

        let mut output_ids = Vec::with_capacity(graph.outputs.len());
        let mut output_names = Vec::with_capacity(graph.outputs.len());
        for name in graph.outputs {
            let tid = interner.intern(&name).ok_or("bad output")?;
            output_ids.push(tid);
            output_names.push(name);
        }
        let num_tensors = interner.names.len();

        let input_ids = [
            find_named_id(&graph.inputs, &interner, "input_ids")?,
            find_named_id(&graph.inputs, &interner, "style")?,
            find_named_id(&graph.inputs, &interner, "speed")?,
        ];

        let mut is_graph_output = vec![false; num_tensors];
        for &tid in &output_ids {
            is_graph_output[tid] = true;
        }

        let waveform_out_idx = find_output_idx(&output_names, &["waveform"], 0)?;
        let durations_out_idx = find_output_idx(&output_names, &["durations", "duration"], 1)?;

        let mut static_tensors: Vec<Option<Tensor>> = (0..num_tensors).map(|_| None).collect();
        for tp in graph.initializers {
            let tid = interner.get(&tp.name).ok_or("bad initializer")?;
            static_tensors[tid] = Some(Tensor::from_proto_owned(tp)?);
        }

        let mut removed = vec![false; nodes.len()];
        let mut quant_weights: Vec<Option<QuantWeight>> = (0..num_tensors).map(|_| None).collect();
        fold_static_ops(
            &nodes,
            &mut removed,
            &mut static_tensors,
            &mut quant_weights,
            &is_graph_output,
            num_tensors,
        )?;

        let mut idx = 0usize;
        nodes.retain(|_| {
            let keep = !removed[idx];
            idx += 1;
            keep
        });
        for cn in &mut nodes {
            cn.op = compile_op(&cn.node)?;
        }

        let mut use_count = vec![0usize; num_tensors];
        let mut last_use: Vec<Option<usize>> = vec![None; num_tensors];
        for (node_idx, cn) in nodes.iter().enumerate() {
            for &opt_tid in &cn.inputs {
                if let Some(tid) = opt_tid {
                    use_count[tid] += 1;
                    last_use[tid] = Some(node_idx);
                }
            }
        }

        let mut cache_during_run = vec![false; num_tensors];
        for tid in 0..num_tensors {
            if use_count[tid] == 0 && !is_graph_output[tid] {
                static_tensors[tid] = None;
            } else if use_count[tid] > 1 {
                if let Some(qw) = &quant_weights[tid] {
                    if qw.numel() <= CACHE_QW_MAX_NUMEL {
                        cache_during_run[tid] = true;
                    }
                }
            }
        }

        let values = vec![None; num_tensors];

        Ok(Self {
            nodes,
            state: ExecState {
                static_tensors,
                quant_weights,
                values,
                use_count,
                last_use,
                cache_during_run,
                is_graph_output,
                scratch_w: Vec::new(),
                scratch_r: Vec::new(),
                temps: Vec::new(),
            },
            pool: BufferPool::new(),
            input_ids,
            output_ids,
            output_names,
            waveform_out_idx,
            durations_out_idx,
        })
    }

    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    pub fn recycle_f32(&mut self, buf: Vec<f32>) {
        self.pool.recycle_f32(buf);
    }

    #[inline(never)]
    pub fn run(
        &mut self,
        input_ids: &[i64],
        style: &[f32],
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<i64>), &'static str> {
        self.state.recycle_all_values(&mut self.pool);
        let res = self.run_inner(input_ids, style, speed, seed);
        self.state.recycle_all_values(&mut self.pool);
        res
    }

    fn run_inner(
        &mut self,
        input_ids: &[i64],
        style: &[f32],
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<i64>), &'static str> {
        let st = &mut self.state;
        let pool = &mut self.pool;
        st.values[self.input_ids[0]] = Some(Tensor {
            dims: vec![1, input_ids.len()],
            data: TensorData::I64(input_ids.to_vec()),
        });
        let mut style_buf = pool.take_f32(style.len());
        copy_slice(&mut style_buf, style);
        st.values[self.input_ids[1]] = Some(Tensor {
            dims: vec![1, style.len()],
            data: TensorData::F32(style_buf),
        });
        let mut speed_buf = pool.take_f32(1);
        speed_buf[0] = speed;
        st.values[self.input_ids[2]] = Some(Tensor {
            dims: vec![1],
            data: TensorData::F32(speed_buf),
        });

        let mut rng = Rng::new(seed);

        for (node_idx, cn) in self.nodes.iter().enumerate() {
            if let NodeOp::Lstm { hidden_size } = &cn.op {
                st.exec_lstm(cn, *hidden_size, pool)?;
            } else {
                let out = st.exec_single(cn, node_idx, &mut rng, pool);
                st.recycle_temps(pool);
                st.store_output(cn.outputs.first().copied().flatten(), out?, pool);
            }

            for &opt_tid in &cn.inputs {
                if let Some(tid) = opt_tid {
                    if !st.is_graph_output[tid] && st.last_use[tid] == Some(node_idx) {
                        if let Some(t) = st.values[tid].take() {
                            pool.recycle_tensor(t);
                        }
                    }
                }
            }
        }

        let waveform = st
            .take_output_tensor(self.output_ids[self.waveform_out_idx], pool)?
            .into_f32_vec()?;
        let durations_t = st.take_output_tensor(self.output_ids[self.durations_out_idx], pool)?;
        let durations = match durations_t.data {
            TensorData::I64(v) => v,
            TensorData::I32(v) => v.into_iter().map(|x| x as i64).collect(),
            _ => return Err("bad durations dtype"),
        };

        Ok((waveform, durations))
    }
}

fn dims_fit_in(sub: &[usize], sup: &[usize]) -> bool {
    sub.len() <= sup.len()
        && sub.iter().rev().zip(sup.iter().rev()).all(|(&a, &b)| a == b || a == 1)
}

impl ExecState {
    fn recycle_all_values(&mut self, pool: &mut BufferPool) {
        self.recycle_temps(pool);
        for slot in &mut self.values {
            if let Some(t) = slot.take() {
                pool.recycle_tensor(t);
            }
        }
    }

    #[inline(never)]
    fn prepare_inputs(&mut self, tids: &[Option<usize>], pool: &mut BufferPool) {
        for &opt_tid in tids {
            let Some(tid) = opt_tid else { continue };
            if self.cache_during_run[tid] && self.values[tid].is_none() {
                if let Some(qw) = &self.quant_weights[tid] {
                    self.values[tid] = Some(qw.dequantize_to_tensor(pool));
                }
            }
            if self.values[tid].is_none()
                && self.static_tensors[tid].is_none()
                && !self.temps.iter().any(|(id, _)| *id == tid)
            {
                if let Some(qw) = &self.quant_weights[tid] {
                    self.temps.push((tid, qw.dequantize_to_tensor(pool)));
                }
            }
        }
    }

    #[inline(never)]
    fn resolve(&self, tid: usize) -> Result<&Tensor, &'static str> {
        if let Some(t) = &self.values[tid] {
            return Ok(t);
        }
        if let Some(t) = &self.static_tensors[tid] {
            return Ok(t);
        }
        if let Some((_, t)) = self.temps.iter().find(|(id, _)| *id == tid) {
            return Ok(t);
        }
        Err("missing tensor")
    }

    #[inline(never)]
    fn opt_tensor(&self, opt_tid: Option<usize>) -> Result<Option<&Tensor>, &'static str> {
        match opt_tid {
            Some(id) => Ok(Some(self.resolve(id)?)),
            None => Ok(None),
        }
    }

    #[inline(never)]
    fn opt_f32(&self, opt_tid: Option<usize>) -> Result<Option<&[f32]>, &'static str> {
        match opt_tid {
            Some(id) => Ok(Some(self.resolve(id)?.f32_slice()?)),
            None => Ok(None),
        }
    }

    #[inline(never)]
    fn recycle_temps(&mut self, pool: &mut BufferPool) {
        for (_, t) in self.temps.drain(..) {
            pool.recycle_tensor(t);
        }
    }

    #[inline(never)]
    fn prepare_weight(
        &mut self,
        tid: usize,
        use_scratch_r: bool,
        pool: &mut BufferPool,
    ) -> Result<WeightSrc, &'static str> {
        if self.values[tid].is_some() {
            return Ok(WeightSrc::Value);
        }
        if self.static_tensors[tid].is_some() {
            return Ok(WeightSrc::Static);
        }
        if let Some(qw) = &self.quant_weights[tid] {
            if self.cache_during_run[tid] {
                self.values[tid] = Some(qw.dequantize_to_tensor(pool));
                return Ok(WeightSrc::Value);
            }
            let dst = if use_scratch_r { &mut self.scratch_r } else { &mut self.scratch_w };
            let total = qw.numel();
            if dst.len() < total {
                dst.resize(total, 0.0);
            }
            qw.dequantize_into_slice(&mut dst[..total]);
            return Ok(if use_scratch_r { WeightSrc::ScratchR } else { WeightSrc::ScratchW });
        }
        Err("missing weight")
    }

    #[inline(never)]
    fn read_weight(&self, src: WeightSrc, tid: usize) -> Result<(&[usize], &[f32]), &'static str> {
        let t = match src {
            WeightSrc::Value => self.values[tid].as_ref(),
            WeightSrc::Static => self.static_tensors[tid].as_ref(),
            WeightSrc::ScratchW | WeightSrc::ScratchR => {
                let qw = self.quant_weights[tid].as_ref().ok_or("missing weight")?;
                let data = match src {
                    WeightSrc::ScratchW => &self.scratch_w,
                    _ => &self.scratch_r,
                };
                return Ok((&qw.dims, data.get(..qw.numel()).ok_or("missing weight")?));
            }
        };
        let t = t.ok_or("missing weight")?;
        Ok((&t.dims, t.f32_slice()?))
    }

    #[inline(never)]
    fn store_output(&mut self, out_tid: Option<usize>, tensor: Tensor, pool: &mut BufferPool) {
        match out_tid {
            Some(tid) if self.use_count[tid] > 0 || self.is_graph_output[tid] => {
                if let Some(prev) = self.values[tid].replace(tensor) {
                    pool.recycle_tensor(prev);
                }
            }
            _ => pool.recycle_tensor(tensor),
        }
    }

    fn take_output_tensor(&mut self, tid: usize, pool: &mut BufferPool) -> Result<Tensor, &'static str> {
        if let Some(t) = self.values[tid].take() {
            return Ok(t);
        }
        if let Some(t) = &self.static_tensors[tid] {
            return Ok(t.clone());
        }
        if let Some(qw) = &self.quant_weights[tid] {
            return Ok(qw.dequantize_to_tensor(pool));
        }
        Err("missing output")
    }

    #[inline(never)]
    fn exec_lstm(
        &mut self,
        cn: &CompiledNode,
        hidden_size: usize,
        pool: &mut BufferPool,
    ) -> Result<(), &'static str> {
        let x_tid = req_tid(&cn.inputs, 0)?;
        let w_tid = req_tid(&cn.inputs, 1)?;
        let r_tid = req_tid(&cn.inputs, 2)?;
        let b_tid = cn.inputs.get(3).copied().flatten();
        let sl_tid = cn.inputs.get(4).copied().flatten();
        let ih_tid = cn.inputs.get(5).copied().flatten();
        let ic_tid = cn.inputs.get(6).copied().flatten();

        self.prepare_inputs(&[Some(x_tid), b_tid, sl_tid, ih_tid, ic_tid], pool);
        let w_src = self.prepare_weight(w_tid, false, pool)?;
        let r_src = self.prepare_weight(r_tid, true, pool)?;

        let res = (|| {
            let x_t = self.resolve(x_tid)?;
            if let Some(id) = sl_tid {
                let sl_t = self.resolve(id)?;
                let seq_len = x_t.dims.first().copied().unwrap_or(0) as i64;
                if sl_t.as_i64_cow()?.iter().any(|&v| v != seq_len) {
                    return Err("bad sequence_lens");
                }
            }
            let b_slice = self.opt_f32(b_tid)?;
            let ih_t = self.opt_tensor(ih_tid)?;
            let ic_t = self.opt_tensor(ic_tid)?;
            let (_, w_data) = self.read_weight(w_src, w_tid)?;
            let (_, r_data) = self.read_weight(r_src, r_tid)?;
            lstm_bidirectional_f32(x_t, w_data, r_data, b_slice, ih_t, ic_t, hidden_size, pool)
        })();
        self.recycle_temps(pool);
        let (y, yh, yc) = res?;
        for (i, out_t) in [y, yh, yc].into_iter().enumerate() {
            self.store_output(cn.outputs.get(i).copied().flatten(), out_t, pool);
        }
        Ok(())
    }

    #[inline(never)]
    fn prepare_weighted_op(
        &mut self,
        cn: &CompiledNode,
        has_third: bool,
        pool: &mut BufferPool,
    ) -> Result<(usize, usize, Option<usize>, WeightSrc), &'static str> {
        let a_tid = req_tid(&cn.inputs, 0)?;
        let b_tid = req_tid(&cn.inputs, 1)?;
        let c_tid = if has_third { cn.inputs.get(2).copied().flatten() } else { None };
        self.prepare_inputs(&[Some(a_tid), c_tid], pool);
        let b_src = self.prepare_weight(b_tid, false, pool)?;
        Ok((a_tid, b_tid, c_tid, b_src))
    }

    #[inline(never)]
    fn exec_single(
        &mut self,
        cn: &CompiledNode,
        node_idx: usize,
        rng: &mut Rng,
        pool: &mut BufferPool,
    ) -> Result<Tensor, &'static str> {
        match &cn.op {
            NodeOp::MatMul => {
                let (a_tid, b_tid, _, b_src) = self.prepare_weighted_op(cn, false, pool)?;
                let a_t = self.resolve(a_tid)?;
                let (b_dims, b_data) = self.read_weight(b_src, b_tid)?;
                matmul_f32(a_t, b_dims, b_data, pool)
            }
            NodeOp::Gemm { alpha, beta, trans_a, trans_b } => {
                let (a_tid, b_tid, c_tid, b_src) = self.prepare_weighted_op(cn, true, pool)?;
                let a_t = self.resolve(a_tid)?;
                let c_t = self.opt_tensor(c_tid)?;
                let (b_dims, b_data) = self.read_weight(b_src, b_tid)?;
                gemm_op(a_t, b_dims, b_data, c_t, *alpha, *beta, *trans_a, *trans_b, pool)
            }
            NodeOp::Conv1d { stride, pad_left, pad_right, dilation, group } => {
                let (x_tid, w_tid, b_tid, w_src) = self.prepare_weighted_op(cn, true, pool)?;
                let x_t = self.resolve(x_tid)?;
                let bias = self.opt_f32(b_tid)?;
                let (w_dims, w_data) = self.read_weight(w_src, w_tid)?;
                conv1d_f32(x_t, w_dims, w_data, bias, *stride, *pad_left, *pad_right, *dilation, *group, pool)
            }
            NodeOp::ConvTranspose1d { stride, pad_left, pad_right, dilation, output_padding, group } => {
                let (x_tid, w_tid, b_tid, w_src) = self.prepare_weighted_op(cn, true, pool)?;
                let x_t = self.resolve(x_tid)?;
                let bias = self.opt_f32(b_tid)?;
                let (w_dims, w_data) = self.read_weight(w_src, w_tid)?;
                conv_transpose1d_f32(x_t, w_dims, w_data, bias, *stride, *pad_left, *pad_right, *dilation, *output_padding, *group, pool)
            }
            NodeOp::Gather { axis } => {
                let data_tid = req_tid(&cn.inputs, 0)?;
                let idx_tid = req_tid(&cn.inputs, 1)?;
                if *axis == 0
                    && self.values[data_tid].is_none()
                    && self.static_tensors[data_tid].is_none()
                    && self.quant_weights[data_tid].is_some()
                {
                    self.prepare_inputs(&[Some(idx_tid)], pool);
                    let idx_t = self.resolve(idx_tid)?;
                    let qw = self.quant_weights[data_tid].as_ref().ok_or("missing weight")?;
                    return qw.gather_axis0(idx_t, pool);
                }
                self.exec_generic(cn, pool, rng)
            }
            NodeOp::Reshape { allowzero } => {
                let in_tid = req_tid(&cn.inputs, 0)?;
                let shape_tid = req_tid(&cn.inputs, 1)?;
                if self.can_move(in_tid, node_idx) && in_tid != shape_tid {
                    self.prepare_inputs(&[Some(shape_tid)], pool);
                    let mut raw_shape = [0i64; 8];
                    let m = read_i64_into(self.resolve(shape_tid)?, &mut raw_shape)?;
                    if let Some(data_t) = &self.values[in_tid] {
                        let out_dims = compute_reshape_dims(&data_t.dims, data_t.numel(), &raw_shape[..m], *allowzero)?;
                        if let Some(mut moved) = self.values[in_tid].take() {
                            moved.dims = out_dims;
                            return Ok(moved);
                        }
                    }
                }
                self.exec_generic(cn, pool, rng)
            }
            NodeOp::Unsqueeze { axes_attr } => {
                let in_tid = req_tid(&cn.inputs, 0)?;
                let axes_tid = cn.inputs.get(1).copied().flatten();
                if self.can_move(in_tid, node_idx) && axes_tid != Some(in_tid) {
                    let mut ax_buf = [0i64; 8];
                    let out_dims = if let Some(ax_id) = axes_tid {
                        self.prepare_inputs(&[Some(ax_id)], pool);
                        let m = read_i64_into(self.resolve(ax_id)?, &mut ax_buf)?;
                        let data_t = self.values[in_tid].as_ref().ok_or("missing tensor")?;
                        compute_unsqueeze_dims(&data_t.dims, &ax_buf[..m])?
                    } else if let Some(a) = axes_attr {
                        let data_t = self.values[in_tid].as_ref().ok_or("missing tensor")?;
                        compute_unsqueeze_dims(&data_t.dims, a)?
                    } else {
                        return Err("missing axes");
                    };
                    if let Some(mut moved) = self.values[in_tid].take() {
                        moved.dims = out_dims;
                        return Ok(moved);
                    }
                }
                self.exec_generic(cn, pool, rng)
            }
            NodeOp::Generic | NodeOp::Lstm { .. } => {
                if let Some(t) = self.try_exec_inplace(cn, node_idx, pool)? {
                    return Ok(t);
                }
                self.exec_generic(cn, pool, rng)
            }
        }
    }

    fn take_movable_f32(&mut self, tid: usize, node_idx: usize) -> Option<Tensor> {
        if self.can_move(tid, node_idx)
            && matches!(self.values[tid], Some(Tensor { data: TensorData::F32(_), .. }))
        {
            return self.values[tid].take();
        }
        None
    }

    #[inline(never)]
    fn try_exec_inplace(
        &mut self,
        cn: &CompiledNode,
        node_idx: usize,
        pool: &mut BufferPool,
    ) -> Result<Option<Tensor>, &'static str> {
        let op = cn.node.op_type.as_str();
        let unary_id = match op {
            "Sin" => Some(0u8),
            "Cos" => Some(1),
            "Exp" => Some(2),
            "Tanh" => Some(3),
            "Sigmoid" => Some(4),
            "Sqrt" => Some(5),
            "Reciprocal" => Some(6),
            "Floor" => Some(7),
            "Round" => Some(8),
            _ => None,
        };
        if let Some(uid) = unary_id {
            let in_tid = req_tid(&cn.inputs, 0)?;
            if let Some(mut moved) = self.take_movable_f32(in_tid, node_idx) {
                if let TensorData::F32(ref mut v) = moved.data {
                    unsafe { unary_f32_raw(uid, v.as_ptr(), v.as_mut_ptr(), v.len()); }
                }
                return Ok(Some(moved));
            }
            return Ok(None);
        }
        if op == "LeakyRelu" {
            let in_tid = req_tid(&cn.inputs, 0)?;
            let alpha = cn.node.attr_float("alpha").unwrap_or(0.01);
            if let Some(mut moved) = self.take_movable_f32(in_tid, node_idx) {
                if let TensorData::F32(ref mut v) = moved.data {
                    unsafe { leaky_relu_raw(v.as_ptr(), alpha, v.as_mut_ptr(), v.len()); }
                }
                return Ok(Some(moved));
            }
            return Ok(None);
        }
        if op == "Pow" {
            let a_tid = req_tid(&cn.inputs, 0)?;
            let b_tid = req_tid(&cn.inputs, 1)?;
            if a_tid != b_tid && self.can_move(a_tid, node_idx) {
                self.prepare_inputs(&[Some(b_tid)], pool);
                let a_rank = self.values[a_tid].as_ref().map_or(0, Tensor::rank);
                let e_opt = {
                    let bt = self.resolve(b_tid)?;
                    (bt.numel() == 1 && bt.rank() <= a_rank).then(|| match &bt.data {
                        TensorData::F32(v) => Some(v[0]),
                        TensorData::F64(v) => Some(v[0] as f32),
                        TensorData::I64(v) => Some(v[0] as f32),
                        TensorData::I32(v) => Some(v[0] as f32),
                        _ => None,
                    }).flatten()
                };
                if let Some(e) = e_opt {
                    if let Some(mut moved) = self.take_movable_f32(a_tid, node_idx) {
                        if let TensorData::F32(ref mut v) = moved.data {
                            unsafe { pow_scalar_raw(v.as_ptr(), e, v.as_mut_ptr(), v.len()); }
                        }
                        return Ok(Some(moved));
                    }
                }
            }
            return Ok(None);
        }
        let bin_id = match op {
            "Add" => Some(0u8),
            "Sub" => Some(1),
            "Mul" => Some(2),
            "Div" => Some(3),
            _ => None,
        };
        if let Some(bid) = bin_id {
            let a_tid = req_tid(&cn.inputs, 0)?;
            let b_tid = req_tid(&cn.inputs, 1)?;
            let a_move = a_tid != b_tid && self.can_move(a_tid, node_idx);
            let b_move = a_tid != b_tid && self.can_move(b_tid, node_idx);
            if a_move || b_move {
                self.prepare_inputs(&[Some(a_tid), Some(b_tid)], pool);
                let (move_a, move_b) = {
                    let at = self.resolve(a_tid)?;
                    let bt = self.resolve(b_tid)?;
                    if at.dtype() == DataType::Float && bt.dtype() == DataType::Float && at.rank().max(bt.rank()) <= 8 {
                        let ma = a_move && dims_fit_in(&bt.dims, &at.dims);
                        let mb = !ma && b_move && dims_fit_in(&at.dims, &bt.dims);
                        (ma, mb)
                    } else {
                        (false, false)
                    }
                };
                if move_a || move_b {
                    let (m_tid, o_tid) = if move_a { (a_tid, b_tid) } else { (b_tid, a_tid) };
                    let mut moved = self.values[m_tid].take().unwrap();
                    let o_t = self.resolve(o_tid)?;
                    let o_s = o_t.f32_slice()?;
                    if let TensorData::F32(ref mut m_s) = moved.data {
                        let n = m_s.len();
                        let (ap, ad, al, bp, bd, bl) = if move_a {
                            (m_s.as_ptr(), &moved.dims, n, o_s.as_ptr(), &o_t.dims, o_s.len())
                        } else {
                            (o_s.as_ptr(), &o_t.dims, o_s.len(), m_s.as_ptr(), &moved.dims, n)
                        };
                        unsafe { arith_f32_into(bid, ap, ad, al, bp, bd, bl, m_s.as_mut_ptr(), &moved.dims, n); }
                    }
                    return Ok(Some(moved));
                }
            }
        }
        Ok(None)
    }

    fn exec_generic(
        &mut self,
        cn: &CompiledNode,
        pool: &mut BufferPool,
        rng: &mut Rng,
    ) -> Result<Tensor, &'static str> {
        self.prepare_inputs(&cn.inputs, pool);
        let mut arg_refs: Vec<Option<&Tensor>> = Vec::with_capacity(cn.inputs.len());
        for &opt_tid in &cn.inputs {
            arg_refs.push(match opt_tid {
                None => None,
                Some(tid) => Some(self.resolve(tid)?),
            });
        }
        eval_op(&cn.node, &arg_refs, pool, rng)
    }

    fn can_move(&self, tid: usize, node_idx: usize) -> bool {
        self.values[tid].is_some()
            && !self.is_graph_output[tid]
            && self.last_use[tid] == Some(node_idx)
    }
}

fn req_tid(inputs: &[Option<usize>], idx: usize) -> Result<usize, &'static str> {
    inputs.get(idx).copied().flatten().ok_or("missing input")
}
