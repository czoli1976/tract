//! Panel packers for an f32 matmul lowered through AMX `tdpbf16ps`.
//!
//! A is 16×32 bf16: each panel is 16 rows and `K` padded to a multiple of 32,
//! so one `tileloadd` of 64 bytes at stride `K_padded * 2` is one tile. B is
//! the transposed 32×16 tile: each block of 32 K by 16 columns is stored as
//! sixteen rows of bf16 pairs `(B[k_even, n], B[k_odd, n])`, the image
//! `tileloadd` with stride 64 feeds the B operand. Neither format is
//! registered on a kernel.

use tract_data::internal::*;

use crate::WeightType;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::PackedExoticFact;
use crate::frame::mmm::PackedMatrixStorage;
use crate::x86_64::amx_bf16::f32_to_bf16_rne;
use crate::x86_64::amx_bf16::truncate_to_bf16;

const PANEL: usize = 16;
const TILE_K: usize = 32;
const ALIGN: usize = 64;

fn k_padded(k: usize) -> usize {
    k.div_ceil(TILE_K) * TILE_K
}

fn panel_bytes(k: usize) -> usize {
    k_padded(k) * PANEL * 2
}

/// A side of the `tdpbf16ps` panel: 16 rows of bf16, `K` padded to a multiple of 32.
///
/// Row `m` of a panel is `K_padded` contiguous bf16, converted from f32 at pack
/// time with round-to-nearest-even ([`f32_to_bf16_rne`]). Element `(m, k)` of
/// the unpacked matrix lands at u16 index `m * K_padded + k`. Positions past
/// `M` or `K` are zero. Valid input is an f32 matrix; `k_axis` and `mn_axis`
/// name its reduction and row axes.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct PackedAmxPanelA;

/// B side of the `tdpbf16ps` panel: each 32×16 block stored transposed.
///
/// A block is 32 values of `K` by 16 columns. In the panel it occupies 1024
/// bytes, sixteen rows of 32 bf16. Row `k/2` holds the pair
/// `(B[k_even, n], B[k_odd, n])` at bf16 slots `2*n` and `2*n+1`. That is the
/// B operand of `tdpbf16ps` (`tsrc2.row[k/2].bf16[2*n + k%2] = B[k, n]`).
/// `K` is padded to a multiple of 32 and `N` to a multiple of 16; the tail is
/// zero. Source f32 is converted with [`f32_to_bf16_rne`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct PackedAmxPanelB;

fn a_at(kp: usize, lane: usize, k: usize) -> usize {
    lane * kp + k
}

fn b_at(kp: usize, lane: usize, k: usize) -> usize {
    debug_assert!(k < kp && lane < PANEL);
    (k / 2) * (PANEL * 2) + lane * 2 + (k % 2)
}

fn pack_panels<F>(
    format: &F,
    t: &TensorView,
    k_axis: usize,
    mn_axis: usize,
    place: fn(usize, usize, usize) -> usize,
) -> TractResult<Box<dyn MMMInputValue>>
where
    F: MMMInputFormat + Clone,
{
    ensure!(t.datum_type() == f32::datum_type(), "{format} packs f32, got {:?}", t.datum_type());
    ensure!(
        k_axis != mn_axis && k_axis < t.rank() && mn_axis < t.rank(),
        "{format}: k_axis {k_axis} and mn_axis {mn_axis} are not two axes of rank {}",
        t.rank()
    );
    let k = t.shape()[k_axis];
    let mn = t.shape()[mn_axis];
    let kp = k_padded(k);
    let pl = panel_bytes(k);
    let panels = mn.div_ceil(PANEL);
    let bytes =
        panels.checked_mul(pl).context("AMX panel pack is larger than addressable memory")?;
    let mut packed = vec![0u8; bytes];
    let mut coords = vec![0usize; t.rank()];
    for p in 0..panels {
        let lanes = PANEL.min(mn - p * PANEL);
        let mn0 = p * PANEL;
        let panel = p * pl;
        for lane in 0..lanes {
            coords[mn_axis] = mn0 + lane;
            for kk in 0..k {
                coords[k_axis] = kk;
                let bf = f32_to_bf16_rne(*t.at::<f32>(&coords)?);
                let at = panel + place(kp, lane, kk) * 2;
                packed[at..at + 2].copy_from_slice(&bf.to_le_bytes());
            }
        }
    }
    let blob = Blob::from_bytes_alignment(&packed, ALIGN)?;
    Ok(Box::new(EagerPackedInput {
        fact: PackedExoticFact { format: Box::new(format.clone()), mn: mn.to_dim(), k },
        packed: blob.into(),
        panel_bytes: pl,
        mn,
    }))
}

fn panel_mem(k: TDim, mn: TDim) -> TDim {
    mn.divceil(PANEL) * k.divceil(TILE_K) * panel_bytes(TILE_K)
}

impl std::fmt::Display for PackedAmxPanelA {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "AmxPanelA[{PANEL}x{TILE_K}]")
    }
}

impl std::fmt::Display for PackedAmxPanelB {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "AmxPanelB[{TILE_K}x{PANEL}]")
    }
}

impl MMMInputFormat for PackedAmxPanelA {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        Ok(PackedMatrixStorage::new(self.prepare_one(t, k_axis, mn_axis)?)
            .into_tensor(t.datum_type()))
    }
    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        pack_panels(self, t, k_axis, mn_axis, a_at)
    }
    fn precursor(&self) -> WeightType {
        WeightType::Plain(f32::datum_type())
    }
    fn simulate_precision_loss(&self, tensor: Tensor) -> TractResult<Tensor> {
        truncate_to_bf16(tensor)
    }
    fn r(&self) -> usize {
        PANEL
    }
    fn k_alignment(&self) -> usize {
        TILE_K
    }
    fn merge_with<'o, 'a: 'o, 'b: 'o>(
        &'a self,
        o: &'b dyn MMMInputFormat,
    ) -> Option<&'o dyn MMMInputFormat> {
        o.downcast_ref::<PackedAmxPanelA>().map(|_| self as _)
    }
    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        panel_mem(k, mn)
    }
    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("no f16 extract")
    }
    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("no f32 extract")
    }
}

impl MMMInputFormat for PackedAmxPanelB {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        Ok(PackedMatrixStorage::new(self.prepare_one(t, k_axis, mn_axis)?)
            .into_tensor(t.datum_type()))
    }
    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        pack_panels(self, t, k_axis, mn_axis, b_at)
    }
    fn precursor(&self) -> WeightType {
        WeightType::Plain(f32::datum_type())
    }
    fn simulate_precision_loss(&self, tensor: Tensor) -> TractResult<Tensor> {
        truncate_to_bf16(tensor)
    }
    fn r(&self) -> usize {
        PANEL
    }
    fn k_alignment(&self) -> usize {
        TILE_K
    }
    fn merge_with<'o, 'a: 'o, 'b: 'o>(
        &'a self,
        o: &'b dyn MMMInputFormat,
    ) -> Option<&'o dyn MMMInputFormat> {
        o.downcast_ref::<PackedAmxPanelB>().map(|_| self as _)
    }
    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        panel_mem(k, mn)
    }
    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("no f16 extract")
    }
    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("no f32 extract")
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::frame::mmm::input_store::view_check::view_matches_tensor;
    use crate::x86_64::amx_bf16::PackedAmxBf16A;
    use crate::x86_64::amx_bf16::PackedBf16K2;

    fn packed_bytes(v: &dyn MMMInputValue) -> Vec<u8> {
        v.downcast_ref::<EagerPackedInput>().expect("eager packed panel").packed.as_bytes().to_vec()
    }

    fn u16_at(bytes: &[u8], index: usize) -> u16 {
        u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]])
    }

    #[test]
    fn panel_views_match_tensors() -> TractResult<()> {
        view_matches_tensor(&PackedAmxPanelA, 64, 48)?;
        view_matches_tensor(&PackedAmxPanelA, 5, 7)?;
        view_matches_tensor(&PackedAmxPanelB, 64, 48)?;
        view_matches_tensor(&PackedAmxPanelB, 5, 7)
    }

    #[test]
    fn panel_a_is_16x32_rows() -> TractResult<()> {
        let k = 5;
        let m = 3;
        let mut t = Tensor::zero::<f32>(&[k, m])?;
        {
            let mut plain = t.try_as_plain_ram_mut()?;
            let s = plain.as_slice_mut::<f32>()?;
            for kk in 0..k {
                for mm in 0..m {
                    s[kk * m + mm] = (mm * 16 + kk + 1) as f32;
                }
            }
        }
        let got = packed_bytes(&*PackedAmxPanelA.prepare_one(&t, 0, 1)?);
        let same = packed_bytes(&*PackedAmxBf16A::new(16).prepare_one(&t, 0, 1)?);
        assert_eq!(got, same);
        assert_eq!(got.len(), panel_bytes(k));
        let kp = k_padded(k);
        for kk in 0..k {
            for mm in 0..m {
                let want = f32_to_bf16_rne((mm * 16 + kk + 1) as f32);
                assert_eq!(u16_at(&got, a_at(kp, mm, kk)), want);
            }
        }
        assert_eq!(u16_at(&got, a_at(kp, 3, 0)), 0);
        assert_eq!(u16_at(&got, a_at(kp, 0, 5)), 0);
        assert!(PackedAmxPanelA.merge_with(&PackedAmxBf16A::new(16)).is_none());
        Ok(())
    }

    #[test]
    fn panel_b_is_transposed_32x16() -> TractResult<()> {
        let k = 5;
        let n = 3;
        let mut t = Tensor::zero::<f32>(&[k, n])?;
        {
            let mut plain = t.try_as_plain_ram_mut()?;
            let s = plain.as_slice_mut::<f32>()?;
            for kk in 0..k {
                for nn in 0..n {
                    s[kk * n + nn] = (nn * 16 + kk + 1) as f32;
                }
            }
            s[0] = f32::NAN;
            s[n + 1] = f32::NEG_INFINITY;
            s[4 * n + 2] = 0.1;
        }
        let got = packed_bytes(&*PackedAmxPanelB.prepare_one(&t, 0, 1)?);
        let live = packed_bytes(&*PackedBf16K2::new(16).prepare_one(&t, 0, 1)?);
        assert!(got.len() > live.len());
        assert_eq!(&got[..live.len()], &live[..]);
        assert!(got[live.len()..].iter().all(|b| *b == 0));
        assert_eq!(got.len(), panel_bytes(k));
        let kp = k_padded(k);
        assert_eq!(u16_at(&got, b_at(kp, 2, 3)), f32_to_bf16_rne((2 * 16 + 3 + 1) as f32));
        assert_eq!(u16_at(&got, b_at(kp, 2, 4)), f32_to_bf16_rne(0.1));
        assert_eq!(u16_at(&got, b_at(kp, 1, 1)), f32_to_bf16_rne(f32::NEG_INFINITY));
        assert_eq!(u16_at(&got, b_at(kp, 0, 0)), f32_to_bf16_rne(f32::NAN));
        assert_eq!(u16_at(&got, b_at(kp, 3, 0)), 0);
        assert_eq!(u16_at(&got, b_at(kp, 0, 6)), 0);
        assert!(PackedAmxPanelB.merge_with(&PackedBf16K2::new(16)).is_none());
        assert_eq!(PackedAmxPanelB.mem_size(k.to_dim(), n.to_dim()).to_usize()?, panel_bytes(k));
        Ok(())
    }

    #[test]
    #[cfg(tract_amx_bf16)]
    fn f32_kernel_still_uses_the_live_packers() {
        use crate::frame::mmm::MatMatMulKer;
        let kernel = &*crate::x86_64::mmm::avx512amx_mmm_f32_16x16;
        let packings = MatMatMulKer::packings(kernel);
        assert_eq!(packings.len(), 2);
        assert_eq!(packings[1].0.to_string(), "AmxBf16A[16]");
        assert_eq!(packings[1].1.to_string(), "Bf16K2[16]");
        assert_eq!(kernel.name(), "avx512amx_mmm_f32_16x16");
    }
}
