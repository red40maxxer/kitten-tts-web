use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Float = 1,
    Int8 = 3,
    Int32 = 6,
    Int64 = 7,
    Bool = 9,
    Float16 = 10,
    Double = 11,
    Int4 = 22,
}

impl DataType {
    pub fn from_i32(v: i32) -> Result<Self, &'static str> {
        match v {
            1 => Ok(Self::Float),
            3 => Ok(Self::Int8),
            6 => Ok(Self::Int32),
            7 => Ok(Self::Int64),
            9 => Ok(Self::Bool),
            10 => Ok(Self::Float16),
            11 => Ok(Self::Double),
            22 => Ok(Self::Int4),
            _ => Err("bad dtype"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorProto {
    pub name: String,
    pub dims: Vec<usize>,
    pub data_type: DataType,
    pub raw_data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub enum AttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(TensorProto),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone)]
pub struct NodeProto {
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, AttrValue)>,
}

impl NodeProto {
    fn attr(&self, name: &str) -> Option<&AttrValue> {
        self.attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    pub fn attr_int(&self, name: &str) -> Option<i64> {
        match self.attr(name)? {
            AttrValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn attr_float(&self, name: &str) -> Option<f32> {
        match self.attr(name)? {
            AttrValue::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub fn attr_str(&self, name: &str) -> Option<&str> {
        match self.attr(name)? {
            AttrValue::String(v) => Some(v.as_str()),
            _ => None,
        }
    }

    pub fn attr_ints(&self, name: &str) -> Option<&[i64]> {
        match self.attr(name)? {
            AttrValue::Ints(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn attr_floats(&self, name: &str) -> Option<&[f32]> {
        match self.attr(name)? {
            AttrValue::Floats(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn attr_tensor(&self, name: &str) -> Option<&TensorProto> {
        match self.attr(name)? {
            AttrValue::Tensor(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GraphProto {
    pub nodes: Vec<NodeProto>,
    pub initializers: Vec<TensorProto>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ModelProto {
    pub opset_version: i64,
    pub graph: GraphProto,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(len).ok_or("pb len overflow")?;
        let slice = self.data.get(self.pos..end).ok_or("pb EOF")?;
        self.pos = end;
        Ok(slice)
    }

    #[inline(never)]
    fn read_varint(&mut self) -> Result<u64, &'static str> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *self.data.get(self.pos).ok_or("pb EOF")?;
            self.pos += 1;
            if shift == 63 && b > 1 {
                return Err("varint overflow");
            }
            out |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift >= 64 {
                return Err("varint overflow");
            }
        }
    }

    #[inline(never)]
    fn read_tag(&mut self) -> Result<(u32, u8), &'static str> {
        let tag = self.read_varint()?;
        let wire_type = (tag & 0x07) as u8;
        let field_num = u32::try_from(tag >> 3)
            .ok()
            .filter(|&n| n != 0)
            .ok_or("bad pb field")?;
        Ok((field_num, wire_type))
    }

    fn read_fixed32(&mut self) -> Result<u32, &'static str> {
        let c = self.take(4)?;
        Ok(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }

    fn read_fixed64(&mut self) -> Result<u64, &'static str> {
        let c = self.take(8)?;
        Ok(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
    }

    fn read_f32(&mut self) -> Result<f32, &'static str> {
        Ok(f32::from_bits(self.read_fixed32()?))
    }

    fn read_f64(&mut self) -> Result<f64, &'static str> {
        Ok(f64::from_bits(self.read_fixed64()?))
    }

    #[inline(never)]
    fn read_bytes(&mut self) -> Result<&'a [u8], &'static str> {
        let len = usize::try_from(self.read_varint()?).map_err(|_| "pb len overflow")?;
        self.take(len)
    }

    #[inline(never)]
    fn read_string(&mut self) -> Result<String, &'static str> {
        let bytes = self.read_bytes()?;
        core::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| "bad UTF-8")
    }

    #[inline(never)]
    fn read_repeated_varint(&mut self, wire_type: u8, out: &mut Vec<u64>) -> Result<(), &'static str> {
        match wire_type {
            0 => out.push(self.read_varint()?),
            2 => {
                let mut sub = Reader::new(self.read_bytes()?);
                while !sub.is_empty() {
                    out.push(sub.read_varint()?);
                }
            }
            _ => return Err("bad wire type"),
        }
        Ok(())
    }

    #[inline(never)]
    fn read_repeated_f32(&mut self, wire_type: u8, out: &mut Vec<f32>) -> Result<(), &'static str> {
        match wire_type {
            5 => out.push(self.read_f32()?),
            2 => {
                let bytes = self.read_bytes()?;
                if bytes.len() % 4 != 0 {
                    return Err("bad float len");
                }
                for c in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*c));
                }
            }
            _ => return Err("bad wire type"),
        }
        Ok(())
    }

    fn read_repeated_f64(&mut self, wire_type: u8, out: &mut Vec<f64>) -> Result<(), &'static str> {
        match wire_type {
            1 => out.push(self.read_f64()?),
            2 => {
                let bytes = self.read_bytes()?;
                if bytes.len() % 8 != 0 {
                    return Err("bad double len");
                }
                for c in bytes.as_chunks::<8>().0 {
                    out.push(f64::from_le_bytes(*c));
                }
            }
            _ => return Err("bad wire type"),
        }
        Ok(())
    }

    fn expect_wire(wire_type: u8, expected: u8) -> Result<(), &'static str> {
        if wire_type == expected {
            Ok(())
        } else {
            Err("bad wire type")
        }
    }

    #[inline(never)]
    fn read_bytes_wire(&mut self, wire_type: u8) -> Result<&'a [u8], &'static str> {
        Self::expect_wire(wire_type, 2)?;
        self.read_bytes()
    }

    #[inline(never)]
    fn read_string_wire(&mut self, wire_type: u8) -> Result<String, &'static str> {
        Self::expect_wire(wire_type, 2)?;
        self.read_string()
    }

    #[inline(never)]
    fn read_varint_wire(&mut self, wire_type: u8) -> Result<u64, &'static str> {
        Self::expect_wire(wire_type, 0)?;
        self.read_varint()
    }

    #[inline(never)]
    fn skip_field(&mut self, wire_type: u8) -> Result<(), &'static str> {
        match wire_type {
            0 => {
                self.read_varint()?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                self.read_bytes()?;
            }
            5 => {
                self.take(4)?;
            }
            _ => return Err("bad wire type"),
        }
        Ok(())
    }
}

pub fn parse_model(bytes: &[u8]) -> Result<ModelProto, &'static str> {
    let mut r = Reader::new(bytes);
    let mut opset_version = 0i64;
    let mut graph = None;

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            7 => graph = Some(parse_graph(r.read_bytes_wire(wire)?)?),
            8 => {
                let (domain, version) = parse_opset_import(r.read_bytes_wire(wire)?)?;
                if domain.is_empty() || domain == "ai.onnx" {
                    opset_version = version;
                }
            }
            _ => r.skip_field(wire)?,
        }
    }

    Ok(ModelProto {
        opset_version,
        graph: graph.ok_or("missing graph")?,
    })
}

fn parse_opset_import(bytes: &[u8]) -> Result<(String, i64), &'static str> {
    let mut r = Reader::new(bytes);
    let mut domain = String::new();
    let mut version = 0i64;

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => domain = r.read_string_wire(wire)?,
            2 => version = r.read_varint_wire(wire)? as i64,
            _ => r.skip_field(wire)?,
        }
    }

    Ok((domain, version))
}

fn parse_graph(bytes: &[u8]) -> Result<GraphProto, &'static str> {
    let mut r = Reader::new(bytes);
    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => nodes.push(parse_node(r.read_bytes_wire(wire)?)?),
            5 => initializers.push(parse_tensor(r.read_bytes_wire(wire)?)?),
            11 => inputs.push(parse_value_info_name(r.read_bytes_wire(wire)?)?),
            12 => outputs.push(parse_value_info_name(r.read_bytes_wire(wire)?)?),
            _ => r.skip_field(wire)?,
        }
    }

    Ok(GraphProto {
        nodes,
        initializers,
        inputs,
        outputs,
    })
}

fn parse_value_info_name(bytes: &[u8]) -> Result<String, &'static str> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => name = r.read_string_wire(wire)?,
            _ => r.skip_field(wire)?,
        }
    }

    Ok(name)
}

#[inline(never)]
fn parse_node(bytes: &[u8]) -> Result<NodeProto, &'static str> {
    let mut r = Reader::new(bytes);
    let mut op_type = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attrs = Vec::new();

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => inputs.push(r.read_string_wire(wire)?),
            2 => outputs.push(r.read_string_wire(wire)?),
            4 => op_type = r.read_string_wire(wire)?,
            5 => {
                if let Some(attr) = parse_attr(r.read_bytes_wire(wire)?)? {
                    attrs.push(attr);
                }
            }
            _ => r.skip_field(wire)?,
        }
    }

    Ok(NodeProto {
        op_type,
        inputs,
        outputs,
        attrs,
    })
}

fn bytes_to_utf8(raw: &[u8]) -> Result<String, &'static str> {
    core::str::from_utf8(raw)
        .map(str::to_owned)
        .map_err(|_| "bad UTF-8")
}

#[inline(never)]
fn parse_attr(bytes: &[u8]) -> Result<Option<(String, AttrValue)>, &'static str> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    let mut attr_type: Option<u64> = None;
    let mut f_val: Option<f32> = None;
    let mut i_val: Option<i64> = None;
    let mut s_val: Option<&[u8]> = None;
    let mut t_val: Option<TensorProto> = None;
    let mut floats = Vec::new();
    let mut ints_raw = Vec::new();

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => name = r.read_string_wire(wire)?,
            2 => {
                Reader::expect_wire(wire, 5)?;
                f_val = Some(r.read_f32()?);
            }
            3 => i_val = Some(r.read_varint_wire(wire)? as i64),
            4 => s_val = Some(r.read_bytes_wire(wire)?),
            5 => t_val = Some(parse_tensor(r.read_bytes_wire(wire)?)?),
            7 => r.read_repeated_f32(wire, &mut floats)?,
            8 => r.read_repeated_varint(wire, &mut ints_raw)?,
            20 => attr_type = Some(r.read_varint_wire(wire)?),
            _ => r.skip_field(wire)?,
        }
    }

    let effective = match attr_type {
        Some(0) | None => {
            if f_val.is_some() { 1 }
            else if i_val.is_some() { 2 }
            else if s_val.is_some() { 3 }
            else if t_val.is_some() { 4 }
            else if !floats.is_empty() { 6 }
            else if !ints_raw.is_empty() { 7 }
            else { return Ok(None); }
        }
        Some(t) => t,
    };

    let value = match effective {
        1 => AttrValue::Float(f_val.unwrap_or(0.0)),
        2 => AttrValue::Int(i_val.unwrap_or(0)),
        3 => AttrValue::String(bytes_to_utf8(s_val.unwrap_or(&[]))?),
        4 => AttrValue::Tensor(t_val.ok_or("missing attr tensor")?),
        6 => AttrValue::Floats(floats),
        7 => AttrValue::Ints(ints_raw.into_iter().map(|v| v as i64).collect()),
        _ => return Ok(None),
    };

    Ok(Some((name, value)))
}

#[cfg(target_endian = "little")]
fn push_le_raw(dst: &mut Vec<u8>, ptr: *const u8, byte_len: usize) {
    let bytes = unsafe { core::slice::from_raw_parts(ptr, byte_len) };
    dst.extend_from_slice(bytes);
}

#[cfg(target_endian = "little")]
#[inline]
fn push_le_bytes<T>(dst: &mut Vec<u8>, src: &[T]) {
    push_le_raw(dst, src.as_ptr() as *const u8, core::mem::size_of_val(src));
}

#[cfg(not(target_endian = "little"))]
fn push_le_bytes<T>(dst: &mut Vec<u8>, src: &[T]) {
    let es = core::mem::size_of::<T>();
    let bytes = unsafe { core::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * es) };
    for c in bytes.chunks_exact(es) {
        for &b in c.iter().rev() {
            dst.push(b);
        }
    }
}

#[inline(never)]
fn parse_tensor(bytes: &[u8]) -> Result<TensorProto, &'static str> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    let mut dims_raw = Vec::new();
    let mut data_type_raw = 0i32;
    let mut raw_data = Vec::new();
    let mut float_data = Vec::new();
    let mut int32_data_raw = Vec::new();
    let mut u64_data = Vec::new();
    let mut double_data = Vec::new();

    while !r.is_empty() {
        let (field, wire) = r.read_tag()?;
        match field {
            1 => r.read_repeated_varint(wire, &mut dims_raw)?,
            2 => data_type_raw = r.read_varint_wire(wire)? as i32,
            4 => r.read_repeated_f32(wire, &mut float_data)?,
            5 => r.read_repeated_varint(wire, &mut int32_data_raw)?,
            7 | 11 => r.read_repeated_varint(wire, &mut u64_data)?,
            8 => name = r.read_string_wire(wire)?,
            9 => raw_data = r.read_bytes_wire(wire)?.to_vec(),
            10 => r.read_repeated_f64(wire, &mut double_data)?,
            _ => r.skip_field(wire)?,
        }
    }

    let data_type = DataType::from_i32(data_type_raw)?;
    let mut dims = Vec::with_capacity(dims_raw.len());
    for d in dims_raw {
        dims.push(usize::try_from(d as i64).map_err(|_| "bad dim")?);
    }

    if raw_data.is_empty() {
        if !float_data.is_empty() {
            push_le_bytes(&mut raw_data, &float_data);
        } else if !int32_data_raw.is_empty() {
            if data_type == DataType::Int4 {
                let numel = dims
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul)
                    .ok_or("shape overflow")?;
                if int32_data_raw.len() == numel.div_ceil(2) {
                    raw_data.extend(int32_data_raw.into_iter().map(|v| v as u8));
                } else {
                    raw_data.reserve(int32_data_raw.len().div_ceil(2));
                    for pair in int32_data_raw.chunks(2) {
                        let lo = (pair[0] as u8) & 0x0F;
                        let hi = pair.get(1).map_or(0, |&v| ((v as u8) & 0x0F) << 4);
                        raw_data.push(lo | hi);
                    }
                }
            } else {
                let eb = match data_type {
                    DataType::Int8 | DataType::Bool => 1,
                    DataType::Float16 => 2,
                    _ => 4,
                };
                raw_data.reserve(int32_data_raw.len() * eb);
                for v in int32_data_raw {
                    raw_data.extend_from_slice(&(v as i32).to_le_bytes()[..eb]);
                }
            }
        } else if !u64_data.is_empty() {
            push_le_bytes(&mut raw_data, &u64_data);
        } else if !double_data.is_empty() {
            push_le_bytes(&mut raw_data, &double_data);
        }
    }

    Ok(TensorProto {
        name,
        dims,
        data_type,
        raw_data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn parse_cached_models() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../test/.cache");
        let cases = [
            ("kitten-tts-2-pico/kitten_tts_2_pico_en_int4.onnx", 21),
            ("kitten-tts-2-pico/kitten_tts_2_pico_en.onnx", 17),
            ("kitten-tts-2-nano/kitten_tts_2_nano_en_int4.onnx", 21),
            ("kitten-tts-2-nano/kitten_tts_2_nano_en.onnx", 17),
        ];

        for (rel, expected_opset) in cases {
            let path = base.join(rel);
            if !path.exists() {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read model");
            let model = parse_model(&bytes).unwrap_or_else(|e| panic!("failed {rel}: {e}"));
            assert_eq!(model.opset_version, expected_opset, "{rel}");
            assert!(!model.graph.nodes.is_empty(), "{rel}: no nodes");
            assert!(!model.graph.initializers.is_empty(), "{rel}: no initializers");
            assert_eq!(
                model.graph.inputs,
                vec!["input_ids", "style", "speed"],
                "{rel}: inputs"
            );
            assert_eq!(
                model.graph.outputs,
                vec!["waveform", "durations"],
                "{rel}: outputs"
            );
        }
    }
}
