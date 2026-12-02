//! `vulcan requant`: rewrite a GGUF with its 2-D Q4_K / Q6_K / Q4_0 matrices as
//! Q8_0, so the Q8_0 kernel can be checked on a model that already runs.

use crate::gguf::{GgmlType, Gguf};
use crate::repack::dequantize_row;
use anyhow::{Context, Result};
use half::f16;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

fn quantize_q8_0(x: &[f32], out: &mut Vec<u8>) {
    for blk in x.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = f16::from_f32(amax / 127.0);
        let inv = if d.to_f32() == 0.0 { 0.0 } else { 1.0 / d.to_f32() };
        out.extend_from_slice(&d.to_le_bytes());
        out.extend(blk.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
}

pub fn requant(input: &Path, output: &Path) -> Result<()> {
    let g = Gguf::open(input)?;
    let align = g.alignment();
    // new type and size of every tensor, offsets re-laid in file order
    let mut infos: Vec<(GgmlType, usize)> = Vec::new();
    let mut offset = 0usize;
    let mut offsets = Vec::new();
    for t in &g.tensors {
        let convert = t.dims.len() == 2 && t.dims[0] % 256 == 0 && matches!(t.ty, GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q4_0);
        let ty = if convert { GgmlType::Q8_0 } else { t.ty };
        let (be, bb) = ty.block();
        let size = t.n_elems() as usize / be * bb;
        offsets.push(offset);
        offset = (offset + size).div_ceil(align) * align;
        infos.push((ty, size));
    }
    let mut w = BufWriter::new(std::fs::File::create(output).with_context(|| output.display().to_string())?);
    let ty_id = |t: GgmlType| -> u32 {
        match t {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4_K => 12,
            GgmlType::Q6_K => 14,
            GgmlType::BF16 => 30,
            GgmlType::Other(o) => o,
            _ => 0,
        }
    };
    w.write_all(b"GGUF")?;
    w.write_all(&3u32.to_le_bytes())?;
    w.write_all(&(g.tensors.len() as u64).to_le_bytes())?;
    w.write_all(&(g.meta.len() as u64).to_le_bytes())?;
    w.write_all(g.raw_kv())?;
    for (t, ((ty, _), off)) in g.tensors.iter().zip(infos.iter().zip(&offsets)) {
        w.write_all(&(t.name.len() as u64).to_le_bytes())?;
        w.write_all(t.name.as_bytes())?;
        w.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for d in &t.dims {
            w.write_all(&d.to_le_bytes())?;
        }
        w.write_all(&ty_id(*ty).to_le_bytes())?;
        w.write_all(&(*off as u64).to_le_bytes())?;
    }
    let pad = |w: &mut BufWriter<std::fs::File>| -> Result<()> {
        let pos = w.stream_position()? as usize;
        w.write_all(&vec![0u8; pos.div_ceil(align) * align - pos])?;
        Ok(())
    };
    pad(&mut w)?;
    for (t, (ty, size)) in g.tensors.iter().zip(&infos) {
        let src = g.read(t)?;
        if *ty == t.ty {
            w.write_all(&src)?;
        } else {
            let cols = t.dims[0] as usize;
            let rb = src.len() / t.dims[1] as usize;
            let mut out = Vec::with_capacity(*size);
            let mut row = vec![0f32; cols];
            for r in src.chunks_exact(rb) {
                dequantize_row(t.ty, r, &mut row)?;
                quantize_q8_0(&row, &mut out);
            }
            w.write_all(&out)?;
        }
        pad(&mut w)?;
    }
    w.flush()?;
    println!("wrote {}", output.display());
    Ok(())
}
