//! Blocked activation for a chain of pointwise convolutions.
//!
//! Each panel is the B operand of a 16×16 matmul, stored as bf16 with K grouped
//! in pairs. One row is 16 spatial columns × 2 bf16 = 64 bytes, and sixteen
//! rows are one AMX tile: `tileloadd` with stride 64 reads them. K is padded to
//! a multiple of 32 so that load stays inside the panel. The f32 bias is added
//! after the product, not as a fused kernel epilogue.

use tract_data::internal::*;

use crate::ace::format::{bf16_to_f32, f32_to_bf16_rne};
use crate::ace::mmm::ace_mmm_f32_bf16_16x16;
use crate::ace::packers::PackedAceBf16K2;
use crate::frame::mmm::DynKernel;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::FusedKerSpec;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::OutputStoreKer;
use crate::frame::mmm::PackedExoticFact;

/// Rows in one AMX tile.
pub const TILE_ROWS: usize = 16;
/// Bytes in one tile row. Sixteen f32 columns, or sixteen pairs of bf16.
pub const TILE_ROW_BYTES: usize = 64;
/// `tileloadd` of B consumes 32 K (sixteen K-pairs) per tile.
const K_TILE: usize = 32;

/// Pad `k` up to a whole number of B tiles.
pub fn k_pad(k: usize) -> usize {
    k.next_multiple_of(K_TILE)
}

fn n_panels(spatial: usize) -> usize {
    spatial.div_ceil(TILE_ROWS)
}

fn panel_bytes(k_padded: usize) -> usize {
    k_padded * TILE_ROWS * 2
}

/// u16 index of channel `c`, spatial `s` inside a K-pair panel.
fn k2_index(k_padded: usize, c: usize, s: usize) -> usize {
    let panel = s / TILE_ROWS;
    let n_local = s % TILE_ROWS;
    let pair = c / 2;
    let ki = c % 2;
    panel * k_padded * TILE_ROWS + pair * TILE_ROWS * 2 + ki + n_local * 2
}

fn store_bf16(bytes: &mut [u8], index: usize, value: f32) {
    let off = index * 2;
    bytes[off..off + 2].copy_from_slice(&f32_to_bf16_rne(value).to_ne_bytes());
}

fn load_bf16(bytes: &[u8], index: usize) -> f32 {
    let off = index * 2;
    bf16_to_f32(u16::from_ne_bytes([bytes[off], bytes[off + 1]]))
}

fn bias_at(bias: &[f32], c: usize, oc: usize) -> TractResult<f32> {
    match bias.len() {
        0 => Ok(0.0),
        1 => Ok(bias[0]),
        n if n == oc => Ok(bias[c]),
        n => bail!("bias has {n} values, expected 0, 1, or {oc}"),
    }
}

fn eager(value: Box<dyn MMMInputValue>) -> TractResult<EagerPackedInput> {
    Ok(value
        .downcast_ref::<EagerPackedInput>()
        .context("bf16 K2 pack did not produce an eager panel")?
        .clone())
}

/// Pack an NCHW activation (channel-major, spatial contiguous) as blocked B tiles.
///
/// Channels past `channels` and spatial columns past `spatial` in the last tile
/// are zero, which is what the 16-wide kernel reads.
pub fn pack_nchw_f32(
    data: &[f32],
    channels: usize,
    spatial: usize,
) -> TractResult<EagerPackedInput> {
    ensure!(data.len() == channels * spatial, "NCHW activation length");
    let kp = k_pad(channels);
    let mut plain = vec![0f32; kp * spatial];
    for c in 0..channels {
        let row = c * spatial;
        plain[row..row + spatial].copy_from_slice(&data[row..row + spatial]);
    }
    let plain = Tensor::from_shape(&[kp, spatial], &plain)?;
    eager(PackedAceBf16K2::new(TILE_ROWS).prepare_one(&plain, 0, 1)?)
}

/// Expand a blocked activation back to channel-major NCHW f32, dropping tile padding.
pub fn unpack_blocked_f32(
    packed: &EagerPackedInput,
    channels: usize,
    spatial: usize,
) -> TractResult<Vec<f32>> {
    ensure!(packed.k() == k_pad(channels));
    ensure!(packed.mn() == spatial);
    let bytes = packed.packed.as_bytes();
    let kp = k_pad(channels);
    let mut out = vec![0f32; channels * spatial];
    for c in 0..channels {
        for s in 0..spatial {
            out[c * spatial + s] = load_bf16(bytes, k2_index(kp, c, s));
        }
    }
    Ok(out)
}

fn kernel() -> &'static DynKernel<16, 16, f32> {
    #[cfg(all(target_arch = "x86_64", tract_amx_bf16))]
    {
        let amx = &crate::x86_64::mmm::avx512amx_mmm_f32_16x16;
        if amx.built && crate::x86_64::amx_bf16::has_amx_bf16() {
            return amx;
        }
    }
    &ace_mmm_f32_bf16_16x16
}

/// Pointwise product `weights[oc, ic] × activation[ic, spatial] + bias`.
///
/// `input` is a blocked activation (or the pack of an NCHW tensor). The result
/// is the same layout, so the next convolution passes it to `tileloadd` as B
/// with no further pack. Bias is applied to the f32 tile after the kernel
/// returns.
pub fn eval_pointwise_blocked(
    input: &dyn MMMInputValue,
    weights: &[f32],
    ic: usize,
    oc: usize,
    spatial: usize,
    bias: &[f32],
) -> TractResult<EagerPackedInput> {
    let kp_in = k_pad(ic);
    let kp_out = k_pad(oc);
    ensure!(weights.len() == oc * ic, "weights are [oc, ic]");
    ensure!(input.k() == kp_in, "blocked activation K is {}, expected {kp_in}", input.k());
    ensure!(input.mn() == spatial, "blocked activation N is {}, expected {spatial}", input.mn());
    ensure!(input.format().r() == TILE_ROWS);
    let _ = bias_at(bias, 0, oc)?;

    let ker = kernel();
    ensure!(ker.packings.len() > 1, "{} has no bf16 packing", ker.name);
    let mut w = vec![0f32; oc * kp_in];
    for o in 0..oc {
        w[o * kp_in..o * kp_in + ic].copy_from_slice(&weights[o * ic..(o + 1) * ic]);
    }
    let w = Tensor::from_shape(&[oc, kp_in], &w)?;
    let packed_a = ker.packings[1].0.prepare_one(&w, 1, 0)?;

    let panels = n_panels(spatial);
    let mut bytes = vec![0u8; panels * panel_bytes(kp_out)];
    let m_tiles = oc.div_ceil(TILE_ROWS);
    let mut acc = [[0f32; TILE_ROWS]; TILE_ROWS];
    for down in 0..m_tiles {
        let pa = packed_a.panel_bytes(down, None)?;
        for right in 0..panels {
            let pb = input.panel_bytes(right, None)?;
            let store = OutputStoreKer {
                ptr: acc.as_mut_ptr() as *mut u8,
                row_byte_stride: TILE_ROW_BYTES as isize,
                col_byte_stride: 4,
                item_size: 4,
            };
            let ops = [
                FusedKerSpec::Clear,
                FusedKerSpec::AddMatMul { k: kp_in, pa, pb, packing: 1 },
                FusedKerSpec::Store(store),
                FusedKerSpec::Done,
            ];
            let err = unsafe { (ker.kernel)(&ops) };
            ensure!(err == 0, "{} returned {err}", ker.name);
            let c0 = down * TILE_ROWS;
            let s0 = right * TILE_ROWS;
            for (local_m, row) in acc.iter().enumerate() {
                let c = c0 + local_m;
                if c >= oc {
                    break;
                }
                let b = bias_at(bias, c, oc)?;
                for (local_n, value) in row.iter().enumerate() {
                    let s = s0 + local_n;
                    if s >= spatial {
                        break;
                    }
                    store_bf16(&mut bytes, k2_index(kp_out, c, s), *value + b);
                }
            }
        }
    }

    let blob = Blob::from_bytes(&bytes)?;
    Ok(EagerPackedInput {
        fact: PackedExoticFact {
            format: Box::new(PackedAceBf16K2::new(TILE_ROWS)),
            mn: spatial.to_dim(),
            k: kp_out,
        },
        packed: std::sync::Arc::new(blob),
        panel_bytes: panel_bytes(kp_out),
        mn: spatial,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16_rne(x))
    }

    fn values(n: usize, salt: usize) -> Vec<f32> {
        const TABLE: [f32; 8] = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];
        (0..n).map(|i| TABLE[(i + salt) % TABLE.len()]).collect()
    }

    fn reference(
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        ic: usize,
        oc: usize,
        spatial: usize,
    ) -> Vec<f32> {
        let mut out = vec![0f32; oc * spatial];
        for o in 0..oc {
            let b = match bias.len() {
                0 => 0.0,
                1 => bias[0],
                _ => bias[o],
            };
            for s in 0..spatial {
                let mut acc = 0f32;
                for i in 0..ic {
                    acc += bf16(x[i * spatial + s]) * bf16(w[o * ic + i]);
                }
                out[o * spatial + s] = bf16(acc + b);
            }
        }
        out
    }

    fn check(ic: usize, oc: usize, spatial: usize) {
        let x = values(ic * spatial, 1);
        let w = values(oc * ic, 3);
        let bias = values(oc, 5);
        let packed = pack_nchw_f32(&x, ic, spatial).unwrap();
        let got = eval_pointwise_blocked(&packed, &w, ic, oc, spatial, &bias).unwrap();
        let out = unpack_blocked_f32(&got, oc, spatial).unwrap();
        let want = reference(&x, &w, &bias, ic, oc, spatial);
        assert_eq!(out, want, "ic={ic} oc={oc} spatial={spatial}");
    }

    #[test]
    fn pointwise_blocked_matches_bf16_reference() {
        check(4, 8, 15);
        check(16, 16, 16);
        check(16, 20, 20);
    }

    #[test]
    fn second_pointwise_reads_the_blocked_panel() {
        let ic = 8;
        let mid = 12;
        let oc = 4;
        let spatial = 18;
        let x = values(ic * spatial, 2);
        let w1 = values(mid * ic, 4);
        let b1 = values(mid, 1);
        let w2 = values(oc * mid, 7);
        let b2 = values(oc, 3);
        let first = eval_pointwise_blocked(
            &pack_nchw_f32(&x, ic, spatial).unwrap(),
            &w1,
            ic,
            mid,
            spatial,
            &b1,
        )
        .unwrap();
        let second = eval_pointwise_blocked(&first, &w2, mid, oc, spatial, &b2).unwrap();
        let got = unpack_blocked_f32(&second, oc, spatial).unwrap();
        let y1 = reference(&x, &w1, &b1, ic, mid, spatial);
        let want = reference(&y1, &w2, &b2, mid, oc, spatial);
        assert_eq!(got, want);
    }
}
