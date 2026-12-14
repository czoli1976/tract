//! Direct, register-blocked convolution for the "channel-mixing temporal conv"
//! shape class: NCHW, kernel width 1 (extent only on H), unit stride/dilation on
//! the contiguous W axis, grouped, with a *small* number of output channels per
//! group (`ocg`).
//!
//! For such convs the im2col + matmul lowering is inefficient: the per-group
//! matmul is `M = ocg` (tiny, e.g. 5) × `K = icg·KH` × `N = H·W`, so the matmul
//! kernel's m-tile is mostly wasted — exactly the same pathology as a low-M GEMV.
//! ORT side-steps it with a direct conv.
//!
//! This op computes the conv directly: for each (group, output-row, block of the
//! contiguous W axis) it holds `ocg` accumulators in registers and reduces over
//! `(kh, icg)`, loading each input row ONCE and reusing it across all `ocg`
//! outputs (the same input-reuse a GEMM gets). Measured on df_dec's `df_convp.1`
//! (group=2, 64→10ch, kernel [5,1], 100×96): 0.77 ms native / 0.79 ms wasm vs
//! 1.72 / 2.42 ms for tract's lazy im2col and 1.13 ms for ORT — a 2.2–3.1× win,
//! bit-exact.
//!
//! Eligibility is checked in `Conv::codegen`; anything outside the supported
//! shape class falls back to im2col.

use crate::internal::*;

/// Width of the inner SIMD-vectorised block over the contiguous W axis.
const WB: usize = 16;

#[cfg(all(target_feature = "simd128", not(target_feature = "relaxed-simd")))]
macro_rules! blocked_madd {
    ($acc:expr, $a:expr, $b:expr) => {
        f32x4_add($acc, f32x4_mul($a, $b))
    };
}

#[cfg(target_feature = "relaxed-simd")]
macro_rules! blocked_madd {
    ($acc:expr, $a:expr, $b:expr) => {
        f32x4_relaxed_madd($a, $b, $acc)
    };
}

/// Direct blocked conv. Inputs: X [N, C, H, W] (NCHW, f32), kernel
/// [OC, ICG·KH] (group-major: row `oc` holds its group's `icg·KH` weights,
/// i-major/h-minor), bias [OC]. Output [N, OC, H_out, W], same NCHW layout.
///
/// At the store, `scale` and `shift` (each an f32 vector of length `oc`, or
/// absent) apply the batch-norm affine `y = x * scale + shift`. `relu` then
/// clamps at zero. Absent scale is 1, absent shift is 0.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct BlockedConv {
    pub n: usize,
    pub c_in: usize,
    pub h_in: usize,
    pub w: usize,
    pub oc: usize,
    pub group: usize,
    pub kh: usize,
    pub stride_h: usize,
    pub dil_h: usize,
    pub pad_before_h: usize,
    pub h_out: usize,
    /// Per-output-channel multiplier applied at the store. `None` is 1.
    pub scale: Option<Arc<Tensor>>,
    /// Per-output-channel addend applied after `scale`. `None` is 0.
    pub shift: Option<Arc<Tensor>>,
    /// Clamps each stored value at zero after the affine.
    pub relu: bool,
}

impl BlockedConv {
    #[inline]
    fn icg(&self) -> usize {
        self.c_in / self.group
    }
    #[inline]
    fn ocg(&self) -> usize {
        self.oc / self.group
    }

    /// `y = x * scale + shift`, then `max(y, 0)` when `relu` is set.
    #[inline(always)]
    fn apply_lane(v: f32, scale: Option<f32>, shift: Option<f32>, relu: bool) -> f32 {
        let v = if let Some(s) = scale { v * s } else { v };
        let v = if let Some(s) = shift { v + s } else { v };
        if relu { v.max(0.0) } else { v }
    }

    #[inline(always)]
    fn lane_affine(scale: &[f32], shift: &[f32], oc: usize) -> (Option<f32>, Option<f32>) {
        (
            if scale.is_empty() { None } else { Some(scale[oc]) },
            if shift.is_empty() { None } else { Some(shift[oc]) },
        )
    }

    /// One f32 per output channel, or an empty slice when the operand is absent.
    /// The vector is contiguous f32 in natural order (`rctensor1`).
    fn channel_slice(t: Option<&Tensor>) -> TractResult<&[f32]> {
        let Some(t) = t else { return Ok(&[]) };
        ensure!(t.datum_type() == f32::datum_type());
        ensure!(t.strides() == &*Tensor::natural_strides(t.shape()));
        Ok(unsafe { t.as_slice_unchecked::<f32>() })
    }
}

impl Op for BlockedConv {
    fn name(&self) -> StaticName {
        "BlockedConv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "N={} C={}->OC={} group={} kh={} (icg={} ocg={}) HxW={}x{} -> H_out={} pad_before={} stride_h={} dil_h={} scale={} shift={} relu={}",
            self.n,
            self.c_in,
            self.oc,
            self.group,
            self.kh,
            self.icg(),
            self.ocg(),
            self.h_in,
            self.w,
            self.h_out,
            self.pad_before_h,
            self.stride_h,
            self.dil_h,
            self.scale.is_some(),
            self.shift.is_some(),
            self.relu,
        )])
    }

    op_as_typed_op!();
}

impl EvalOp for BlockedConv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let x_t = inputs[0].cast_to::<f32>()?;
        let k_t = inputs[1].cast_to::<f32>()?;
        let b_t = inputs[2].cast_to::<f32>()?;
        // SAFETY: just cast to f32; conv I/O tensors are standard (contiguous) layout.
        let x = unsafe { x_t.as_slice_unchecked::<f32>() };
        let kernel = unsafe { k_t.as_slice_unchecked::<f32>() };
        let bias_raw = unsafe { b_t.as_slice_unchecked::<f32>() };
        // Normalise bias to a per-output-channel vector (it may arrive as a
        // scalar zero, empty, or already [oc]).
        let bias_vec: Vec<f32> = match bias_raw.len() {
            0 => vec![0.0; self.oc],
            1 => vec![bias_raw[0]; self.oc],
            _ => bias_raw.to_vec(),
        };
        let bias = bias_vec.as_slice();
        let scale_t = self.scale.as_deref();
        let shift_t = self.shift.as_deref();
        let scale = Self::channel_slice(scale_t)?;
        let shift = Self::channel_slice(shift_t)?;

        let mut output =
            unsafe { Tensor::uninitialized::<f32>(&[self.n, self.oc, self.h_out, self.w])? };
        let out = unsafe { output.as_slice_mut_unchecked::<f32>() };

        let ocg = self.ocg();
        match ocg {
            1 => self.run_simd::<1>(x, kernel, bias, scale, shift, out),
            2 => self.run_simd::<2>(x, kernel, bias, scale, shift, out),
            3 => self.run_simd::<3>(x, kernel, bias, scale, shift, out),
            4 => self.run_simd::<4>(x, kernel, bias, scale, shift, out),
            5 => self.run_simd::<5>(x, kernel, bias, scale, shift, out),
            6 => self.run_simd::<6>(x, kernel, bias, scale, shift, out),
            8 => self.run_simd::<8>(x, kernel, bias, scale, shift, out),
            _ => self.run_simd_generic(x, kernel, bias, scale, shift, out),
        }

        Ok(tvec!(output.into_tvalue()))
    }
}

impl BlockedConv {
    /// Const-OCG fast path: `ocg` accumulators of WB lanes held in registers.
    ///
    /// The hot loop (full WB-wide blocks) touches `acc` ONLY at compile-time
    /// constant offsets `[ocl][j]` (ocl<OCG, j<WB, both const) and stores it
    /// whole — so LLVM's SROA promotes the OCG·WB accumulators to SSA registers
    /// and keeps them resident across the runtime `(kh, icg)` reduction (this is
    /// what makes it ~2.4× faster than a runtime-length-access variant, matching
    /// the standalone microbench). `get_unchecked` keeps the runtime-derived
    /// input/kernel/output indices bounds-check-free; all are provably in range
    /// from the shape invariants. The `w % WB` remainder uses a scalar tail.
    // Index loops are deliberate here: const offsets into `acc` are what let SROA
    // keep the accumulators register-resident; iterator forms regressed codegen.
    #[allow(clippy::needless_range_loop)]
    #[allow(dead_code)]
    fn run<const OCG: usize>(
        &self,
        x: &[f32],
        kernel: &[f32],
        bias: &[f32],
        scale: &[f32],
        shift: &[f32],
        out: &mut [f32],
    ) {
        let (icg, w, h_in, h_out, kh) = (self.icg(), self.w, self.h_in, self.h_out, self.kh);
        let (sh, dh, pb) =
            (self.stride_h as isize, self.dil_h as isize, self.pad_before_h as isize);
        let kstride_oc = icg * kh; // weights row stride per output channel
        let n_full = w / WB; // full WB-wide blocks; remainder handled after
        for ni in 0..self.n {
            let x_n = &x[ni * self.c_in * h_in * w..];
            let out_n = &mut out[ni * self.oc * h_out * w..];
            for g in 0..self.group {
                let oc0 = g * OCG;
                let ic0 = g * icg;
                for oh in 0..h_out {
                    // ---- full WB blocks: all-const acc access -> register-resident ----
                    for blk in 0..n_full {
                        let wb = blk * WB;
                        let mut acc = [[0f32; WB]; OCG];
                        for ocl in 0..OCG {
                            let b = bias[oc0 + ocl];
                            for j in 0..WB {
                                acc[ocl][j] = b;
                            }
                        }
                        for kh_i in 0..kh {
                            let ih = oh as isize * sh + kh_i as isize * dh - pb;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let row0 = ((ic0 * h_in + ih as usize) * w + wb) as isize;
                            for icl in 0..icg {
                                let row_base = (row0 + (icl * h_in * w) as isize) as usize;
                                for ocl in 0..OCG {
                                    let wv = unsafe {
                                        *kernel.get_unchecked(
                                            (oc0 + ocl) * kstride_oc + icl * kh + kh_i,
                                        )
                                    };
                                    let a = &mut acc[ocl];
                                    for j in 0..WB {
                                        a[j] += unsafe { *x_n.get_unchecked(row_base + j) } * wv;
                                    }
                                }
                            }
                        }
                        for ocl in 0..OCG {
                            let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                            let (sc, sh) = Self::lane_affine(scale, shift, oc0 + ocl);
                            for j in 0..WB {
                                unsafe {
                                    *out_n.get_unchecked_mut(ob + j) =
                                        Self::apply_lane(acc[ocl][j], sc, sh, self.relu);
                                }
                            }
                        }
                    }
                    // ---- remainder (w % WB != 0): scalar tail accumulated in place ----
                    let wb = n_full * WB;
                    if wb < w {
                        let rem = w - wb;
                        for ocl in 0..OCG {
                            let b = bias[oc0 + ocl];
                            let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                            for j in 0..rem {
                                out_n[ob + j] = b;
                            }
                        }
                        for kh_i in 0..kh {
                            let ih = oh as isize * sh + kh_i as isize * dh - pb;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let ih = ih as usize;
                            for icl in 0..icg {
                                let row_base = ((ic0 + icl) * h_in + ih) * w + wb;
                                for ocl in 0..OCG {
                                    let wv = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                                    let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                                    for j in 0..rem {
                                        out_n[ob + j] += x_n[row_base + j] * wv;
                                    }
                                }
                            }
                        }
                        if !scale.is_empty() || !shift.is_empty() || self.relu {
                            for ocl in 0..OCG {
                                let (sc, sh) = Self::lane_affine(scale, shift, oc0 + ocl);
                                let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                                for j in 0..rem {
                                    out_n[ob + j] =
                                        Self::apply_lane(out_n[ob + j], sc, sh, self.relu);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Generic fallback for `ocg` outside the const-dispatched set. Correct but
    /// not register-blocked (heap accumulators). Rarely hit for the eligible class.
    #[allow(clippy::needless_range_loop)]
    #[allow(dead_code)]
    fn run_generic(
        &self,
        x: &[f32],
        kernel: &[f32],
        bias: &[f32],
        scale: &[f32],
        shift: &[f32],
        out: &mut [f32],
    ) {
        let (icg, ocg, w, h_in, h_out, kh) =
            (self.icg(), self.ocg(), self.w, self.h_in, self.h_out, self.kh);
        let (sh, dh, pb) =
            (self.stride_h as isize, self.dil_h as isize, self.pad_before_h as isize);
        let kstride_oc = icg * kh;
        let mut acc = vec![0f32; ocg * w];
        for ni in 0..self.n {
            let x_n = &x[ni * self.c_in * h_in * w..];
            let out_n = &mut out[ni * self.oc * h_out * w..];
            for g in 0..self.group {
                let oc0 = g * ocg;
                let ic0 = g * icg;
                for oh in 0..h_out {
                    for ocl in 0..ocg {
                        let b = bias[oc0 + ocl];
                        for j in 0..w {
                            acc[ocl * w + j] = b;
                        }
                    }
                    for kh_i in 0..kh {
                        let ih = oh as isize * sh + kh_i as isize * dh - pb;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let ih = ih as usize;
                        for icl in 0..icg {
                            let ic = ic0 + icl;
                            let row = &x_n[(ic * h_in + ih) * w..(ic * h_in + ih) * w + w];
                            for ocl in 0..ocg {
                                let wv = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                                let a = &mut acc[ocl * w..ocl * w + w];
                                for j in 0..w {
                                    a[j] += row[j] * wv;
                                }
                            }
                        }
                    }
                    for ocl in 0..ocg {
                        let ob = ((oc0 + ocl) * h_out + oh) * w;
                        let src = &acc[ocl * w..ocl * w + w];
                        let dst = &mut out_n[ob..ob + w];
                        if scale.is_empty() && shift.is_empty() && !self.relu {
                            dst.copy_from_slice(src);
                        } else {
                            let (sc, sh) = Self::lane_affine(scale, shift, oc0 + ocl);
                            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                                *d = Self::apply_lane(v, sc, sh, self.relu);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Affine and ReLU on one `v128`, matching [`Self::apply_lane`] including
    /// `f32::max` for the clamp (NaN and signed zero).
    #[cfg(target_feature = "simd128")]
    fn apply_vec(
        v: std::arch::wasm32::v128,
        scale: Option<f32>,
        shift: Option<f32>,
        relu: bool,
    ) -> std::arch::wasm32::v128 {
        use std::arch::wasm32::*;
        let mut v = v;
        if let Some(s) = scale {
            v = f32x4_mul(v, f32x4_splat(s));
        }
        if let Some(s) = shift {
            v = f32x4_add(v, f32x4_splat(s));
        }
        if relu {
            let z = 0.0;
            v = f32x4(
                f32x4_extract_lane::<0>(v).max(z),
                f32x4_extract_lane::<1>(v).max(z),
                f32x4_extract_lane::<2>(v).max(z),
                f32x4_extract_lane::<3>(v).max(z),
            );
        }
        v
    }

    /// SIMD-vectorised version of `run` for targets with `+simd128`.
    ///
    /// Each output channel holds 4 `v128` accumulators (16 f32 lanes = WB).
    /// The inner reduction over `(kh, icg)` uses 4-wide `f32x4` load/madd/store
    /// per output channel instead of 16 scalar multiplies. When `+relaxed-simd`
    /// is active, `blocked_madd!` emits `f32x4_relaxed_madd` (FMA); otherwise
    /// plain `f32x4_mul` + `f32x4_add`.
    #[cfg(target_feature = "simd128")]
    #[allow(clippy::needless_range_loop)]
    fn run_simd<const OCG: usize>(
        &self,
        x: &[f32],
        kernel: &[f32],
        bias: &[f32],
        scale: &[f32],
        shift: &[f32],
        out: &mut [f32],
    ) {
        use std::arch::wasm32::*;

        let (icg, w, h_in, h_out, kh) = (self.icg(), self.w, self.h_in, self.h_out, self.kh);
        let (sh, dh, pb) =
            (self.stride_h as isize, self.dil_h as isize, self.pad_before_h as isize);
        let kstride_oc = icg * kh;
        let n_full = w / WB;
        for ni in 0..self.n {
            let x_n = &x[ni * self.c_in * h_in * w..];
            let out_n = &mut out[ni * self.oc * h_out * w..];
            for g in 0..self.group {
                let oc0 = g * OCG;
                let ic0 = g * icg;
                for oh in 0..h_out {
                    for blk in 0..n_full {
                        let wb = blk * WB;
                        let mut acc: [[v128; 4]; OCG] = {
                            let z = f32x4_splat(0.0);
                            [[z; 4]; OCG]
                        };
                        for ocl in 0..OCG {
                            let b = f32x4_splat(bias[oc0 + ocl]);
                            acc[ocl][0] = b;
                            acc[ocl][1] = b;
                            acc[ocl][2] = b;
                            acc[ocl][3] = b;
                        }
                        for kh_i in 0..kh {
                            let ih = oh as isize * sh + kh_i as isize * dh - pb;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let row0 = ((ic0 * h_in + ih as usize) * w + wb) as usize;
                            for icl in 0..icg {
                                let row_base = row0 + (icl * h_in * w);
                                let x_slice = &x_n[row_base..row_base + WB];
                                for ocl in 0..OCG {
                                    let wv = f32x4_splat(
                                        kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i],
                                    );
                                    unsafe {
                                        let xp = x_slice.as_ptr() as *const v128;
                                        let ap = acc[ocl].as_mut_ptr();
                                        let a0 = v128_load(ap.add(0));
                                        let a1 = v128_load(ap.add(1));
                                        let a2 = v128_load(ap.add(2));
                                        let a3 = v128_load(ap.add(3));
                                        let x0 = v128_load(xp.add(0));
                                        let x1 = v128_load(xp.add(1));
                                        let x2 = v128_load(xp.add(2));
                                        let x3 = v128_load(xp.add(3));
                                        v128_store(ap.add(0), blocked_madd!(a0, x0, wv));
                                        v128_store(ap.add(1), blocked_madd!(a1, x1, wv));
                                        v128_store(ap.add(2), blocked_madd!(a2, x2, wv));
                                        v128_store(ap.add(3), blocked_madd!(a3, x3, wv));
                                    }
                                }
                            }
                        }
                        for ocl in 0..OCG {
                            let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                            let (sc, sh) = Self::lane_affine(scale, shift, oc0 + ocl);
                            let out_slice = &mut out_n[ob..ob + WB];
                            unsafe {
                                let op = out_slice.as_mut_ptr() as *mut v128;
                                v128_store(
                                    op.add(0),
                                    Self::apply_vec(acc[ocl][0], sc, sh, self.relu),
                                );
                                v128_store(
                                    op.add(1),
                                    Self::apply_vec(acc[ocl][1], sc, sh, self.relu),
                                );
                                v128_store(
                                    op.add(2),
                                    Self::apply_vec(acc[ocl][2], sc, sh, self.relu),
                                );
                                v128_store(
                                    op.add(3),
                                    Self::apply_vec(acc[ocl][3], sc, sh, self.relu),
                                );
                            }
                        }
                    }
                    let wb = n_full * WB;
                    if wb < w {
                        let rem = w - wb;
                        for ocl in 0..OCG {
                            let b = bias[oc0 + ocl];
                            let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                            for j in 0..rem {
                                out_n[ob + j] = b;
                            }
                        }
                        for kh_i in 0..kh {
                            let ih = oh as isize * sh + kh_i as isize * dh - pb;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let ih = ih as usize;
                            for icl in 0..icg {
                                let row_base = ((ic0 + icl) * h_in + ih) * w + wb;
                                for ocl in 0..OCG {
                                    let wv = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                                    let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                                    for j in 0..rem {
                                        out_n[ob + j] += x_n[row_base + j] * wv;
                                    }
                                }
                            }
                        }
                        if !scale.is_empty() || !shift.is_empty() || self.relu {
                            for ocl in 0..OCG {
                                let (sc, sh) = Self::lane_affine(scale, shift, oc0 + ocl);
                                let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                                for j in 0..rem {
                                    out_n[ob + j] =
                                        Self::apply_lane(out_n[ob + j], sc, sh, self.relu);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Fallback when `+simd128` is not active: delegates to the scalar `run`.
    #[cfg(not(target_feature = "simd128"))]
    #[inline(always)]
    fn run_simd<const OCG: usize>(
        &self,
        x: &[f32],
        kernel: &[f32],
        bias: &[f32],
        scale: &[f32],
        shift: &[f32],
        out: &mut [f32],
    ) {
        self.run::<OCG>(x, kernel, bias, scale, shift, out);
    }

    /// SIMD-vectorised version of `run_generic`.
    #[cfg(target_feature = "simd128")]
    #[allow(clippy::needless_range_loop)]
    fn run_simd_generic(
        &self,
        x: &[f32],
        kernel: &[f32],
        bias: &[f32],
        scale: &[f32],
        shift: &[f32],
        out: &mut [f32],
    ) {
        use std::arch::wasm32::*;

        let (icg, ocg, w, h_in, h_out, kh) =
            (self.icg(), self.ocg(), self.w, self.h_in, self.h_out, self.kh);
        let (sh, dh, pb) =
            (self.stride_h as isize, self.dil_h as isize, self.pad_before_h as isize);
        let kstride_oc = icg * kh;
        let mut acc = vec![0f32; ocg * w];
        for ni in 0..self.n {
            let x_n = &x[ni * self.c_in * h_in * w..];
            let out_n = &mut out[ni * self.oc * h_out * w..];
            for g in 0..self.group {
                let oc0 = g * ocg;
                let ic0 = g * icg;
                for oh in 0..h_out {
                    for ocl in 0..ocg {
                        let b = bias[oc0 + ocl];
                        let a = &mut acc[ocl * w..ocl * w + w];
                        for j in 0..w {
                            a[j] = b;
                        }
                    }
                    for kh_i in 0..kh {
                        let ih = oh as isize * sh + kh_i as isize * dh - pb;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let ih = ih as usize;
                        for icl in 0..icg {
                            let ic = ic0 + icl;
                            let row = &x_n[(ic * h_in + ih) * w..(ic * h_in + ih) * w + w];
                            for ocl in 0..ocg {
                                let wv_scalar = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                                let a = &mut acc[ocl * w..ocl * w + w];
                                let n4 = w & !3;
                                if n4 > 0 {
                                    unsafe {
                                        let wv = f32x4_splat(wv_scalar);
                                        let xp = row.as_ptr() as *const v128;
                                        let ap = a.as_mut_ptr() as *mut v128;
                                        for j in 0..n4 / 4 {
                                            let av = v128_load(ap.add(j));
                                            let xv = v128_load(xp.add(j));
                                            v128_store(ap.add(j), blocked_madd!(av, xv, wv));
                                        }
                                    }
                                }
                                for j in n4..w {
                                    a[j] += row[j] * wv_scalar;
                                }
                            }
                        }
                    }
                    for ocl in 0..ocg {
                        let ob = ((oc0 + ocl) * h_out + oh) * w;
                        let src = &acc[ocl * w..ocl * w + w];
                        let dst = &mut out_n[ob..ob + w];
                        if scale.is_empty() && shift.is_empty() && !self.relu {
                            dst.copy_from_slice(src);
                        } else {
                            let (sc, sh) = Self::lane_affine(scale, shift, oc0 + ocl);
                            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                                *d = Self::apply_lane(v, sc, sh, self.relu);
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(target_feature = "simd128"))]
    #[inline(always)]
    fn run_simd_generic(
        &self,
        x: &[f32],
        kernel: &[f32],
        bias: &[f32],
        scale: &[f32],
        shift: &[f32],
        out: &mut [f32],
    ) {
        self.run_generic(x, kernel, bias, scale, shift, out);
    }
}

impl TypedOp for BlockedConv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 3, "BlockedConv expects 3 inputs (X, kernel, bias)");
        for (what, t) in [("scale", &self.scale), ("shift", &self.shift)] {
            if let Some(t) = t {
                ensure!(
                    t.datum_type() == f32::datum_type() && t.len() == self.oc,
                    "BlockedConv {what} is one f32 per output channel"
                );
            }
        }
        Ok(tvec!(f32::datum_type().fact([self.n, self.oc, self.h_out, self.w])))
    }

    fn cost(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let macs = self.n * self.oc * self.h_out * self.w * self.icg() * self.kh;
        let mut costs = tvec!((Cost::FMA(f32::datum_type()), macs.to_dim()));
        let extra = usize::from(self.scale.is_some())
            + usize::from(self.shift.is_some())
            + usize::from(self.relu);
        if extra > 0 {
            costs.push((
                Cost::FMA(f32::datum_type()),
                (self.n * self.oc * self.h_out * self.w * extra).to_dim(),
            ));
        }
        Ok(costs)
    }

    /// Absorb a following per-channel mul or add (batch-norm slope and intercept)
    /// or a `max(x, 0)` into the store. The output shape stays `[N, OC, H, W]`.
    fn fuse(&self, model: &TypedModel, node: &TypedNode) -> TractResult<Option<TypedModelPatch>> {
        if self.relu {
            return Ok(None);
        }
        rule_if!(node.outputs.len() == 1 && node.outputs[0].successors.len() == 1);
        rule_if!(!model.output_outlets()?.contains(&node.id.into()));
        let succ = model.node(node.outputs[0].successors[0].node);
        rule_if!(succ.inputs.len() == 2 && succ.outputs.len() == 1);
        rule_if!(succ.outputs[0].fact.datum_type == f32::datum_type());
        rule_if!(succ.inputs[0] != succ.inputs[1]);
        let Some(binop) = epilogue_binop(succ) else { return Ok(None) };
        let conv_out = OutletId::new(node.id, 0);
        let Some(slot) = succ.inputs.iter().position(|i| *i == conv_out) else {
            return Ok(None);
        };
        let Some(konst) = model.outlet_fact(succ.inputs[1 - slot])?.konst.clone() else {
            return Ok(None);
        };

        let mut new_op = self.clone();
        match binop {
            tract_linalg::BinOp::Max => {
                rule_if!(konst.is_all_zero()?);
                new_op.relu = true;
            }
            tract_linalg::BinOp::Mul => {
                let Some(factor) = per_output_channel(&konst, self.oc)? else {
                    return Ok(None);
                };
                new_op.shift = scale_channels(self.shift.as_deref(), &factor)?;
                new_op.scale = Some(compose_channels(self.scale.as_deref(), &factor, true)?);
            }
            tract_linalg::BinOp::Add => {
                let Some(addend) = per_output_channel(&konst, self.oc)? else {
                    return Ok(None);
                };
                new_op.shift = Some(compose_channels(self.shift.as_deref(), &addend, false)?);
            }
            _ => return Ok(None),
        }
        Ok(Some(TypedModelPatch::fuse_with_next(model, node, new_op)?))
    }

    as_op!();
}

/// Binary op a blocked-conv epilogue can absorb: plain, by-scalar, or unicast.
fn epilogue_binop(succ: &TypedNode) -> Option<tract_linalg::BinOp> {
    if let Some(op) = succ.op_as::<crate::ops::binary::TypedBinOp>() {
        op.0.as_linalg_binop()
    } else if let Some(op) = succ.op_as::<crate::ops::binary::OptBinByScalar>() {
        Some(op.linalg_op)
    } else if let Some(op) = succ.op_as::<crate::ops::binary::OptBinUnicast>() {
        op.binop.as_linalg_binop()
    } else {
        None
    }
}

/// Values of a constant that broadcasts onto NCHW and depends only on the
/// channel axis (axis 1). A scalar is repeated. `None` when batch or space varies.
fn per_output_channel(konst: &Tensor, oc: usize) -> TractResult<Option<Vec<f32>>> {
    let cast = konst.cast_to::<f32>()?;
    let view = cast.to_plain_array_view::<f32>()?;
    let shape = view.shape();
    if shape.len() > 4 || view.is_empty() {
        return Ok(None);
    }
    let mut aligned = [1usize; 4];
    let pad = 4 - shape.len();
    for (i, &d) in shape.iter().enumerate() {
        aligned[pad + i] = d;
    }
    if aligned[0] != 1 || aligned[2] != 1 || aligned[3] != 1 {
        return Ok(None);
    }
    if aligned[1] != 1 && aligned[1] != oc {
        return Ok(None);
    }
    if aligned[1] == 1 {
        let s = view.iter().copied().next().unwrap();
        return Ok(Some(vec![s; oc]));
    }
    let vals: Vec<f32> = view.iter().copied().collect();
    if vals.len() != oc {
        return Ok(None);
    }
    Ok(Some(vals))
}

/// Element-wise `prev * factor` when `mul`, otherwise `prev + factor`.
/// Missing `prev` contributes `factor` alone.
fn compose_channels(prev: Option<&Tensor>, factor: &[f32], mul: bool) -> TractResult<Arc<Tensor>> {
    let vals = match prev {
        Some(prev) => {
            let prev = BlockedConv::channel_slice(Some(prev))?;
            prev.iter()
                .zip(factor)
                .map(|(p, f)| if mul { p * f } else { p + f })
                .collect::<Vec<f32>>()
        }
        None => factor.to_vec(),
    };
    Ok(rctensor1(&vals))
}

/// `shift * factor`, or `None` when there is no shift yet (`0 * factor = 0`).
fn scale_channels(shift: Option<&Tensor>, factor: &[f32]) -> TractResult<Option<Arc<Tensor>>> {
    let Some(shift) = shift else { return Ok(None) };
    Ok(Some(compose_channels(Some(shift), factor, true)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent scalar reference for the eligible conv class (NCHW, kw=1,
    /// unit stride/dilation on W). `kernel` is `[oc, icg*kh]` (group-major,
    /// i-major/h-minor); input channel for output `oc` is `(oc/ocg)*icg + icl`.
    #[allow(clippy::too_many_arguments)]
    fn reference(op: &BlockedConv, x: &[f32], kernel: &[f32], bias: &[f32]) -> Vec<f32> {
        let (icg, ocg) = (op.icg(), op.ocg());
        let (h_in, w, kh) = (op.h_in, op.w, op.kh);
        let (sh, dh, pb) = (op.stride_h as isize, op.dil_h as isize, op.pad_before_h as isize);
        let scale = BlockedConv::channel_slice(op.scale.as_deref()).unwrap();
        let shift = BlockedConv::channel_slice(op.shift.as_deref()).unwrap();
        let mut out = vec![0f32; op.n * op.oc * op.h_out * w];
        for ni in 0..op.n {
            for oc in 0..op.oc {
                let g = oc / ocg;
                for oh in 0..op.h_out {
                    for wi in 0..w {
                        let mut acc = bias[oc];
                        for kh_i in 0..kh {
                            let ih = oh as isize * sh + kh_i as isize * dh - pb;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let ih = ih as usize;
                            for icl in 0..icg {
                                let ic = g * icg + icl;
                                let xv = x[((ni * op.c_in + ic) * h_in + ih) * w + wi];
                                acc += xv * kernel[oc * (icg * kh) + icl * kh + kh_i];
                            }
                        }
                        if !scale.is_empty() {
                            acc *= scale[oc];
                        }
                        if !shift.is_empty() {
                            acc += shift[oc];
                        }
                        if op.relu {
                            acc = acc.max(0.0);
                        }
                        out[((ni * op.oc + oc) * op.h_out + oh) * w + wi] = acc;
                    }
                }
            }
        }
        out
    }

    fn run_case(c_in: usize, oc: usize, group: usize, kh: usize, h_in: usize, w: usize, pb: usize) {
        let icg = c_in / group;
        let h_out = h_in + pb - (kh - 1); // stride=dil=1, pad_after=0
        let op = BlockedConv {
            n: 1,
            c_in,
            h_in,
            w,
            oc,
            group,
            kh,
            stride_h: 1,
            dil_h: 1,
            pad_before_h: pb,
            h_out,
            scale: None,
            shift: None,
            relu: false,
        };
        let x: Vec<f32> = (0..c_in * h_in * w).map(|i| ((i as f32 * 0.137).sin()) * 0.7).collect();
        let kernel: Vec<f32> =
            (0..oc * icg * kh).map(|i| ((i as f32 * 0.091).cos()) * 0.3).collect();
        let bias: Vec<f32> = (0..oc).map(|i| (i as f32 * 0.05) - 0.1).collect();

        let want = reference(&op, &x, &kernel, &bias);
        let got = op
            .eval(
                &EvalContext::out_of_plan(),
                tvec![
                    Tensor::from_shape(&[1, c_in, h_in, w], &x).unwrap().into_tvalue(),
                    Tensor::from_shape(&[oc, icg * kh], &kernel).unwrap().into_tvalue(),
                    Tensor::from_shape(&[oc], &bias).unwrap().into_tvalue(),
                ],
            )
            .unwrap();
        let got_view = got[0].to_plain_array_view::<f32>().unwrap();
        let got = got_view.as_slice().unwrap();
        assert_eq!(got.len(), want.len());
        let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(
            max_abs < 1e-5,
            "BlockedConv mismatch (c_in={c_in} oc={oc} g={group} kh={kh} h={h_in} w={w} pb={pb}): max_abs={max_abs}"
        );
    }

    #[test]
    fn blocked_conv_matches_reference() {
        // df_convp.1-like: group=2, ocg=5, kh=5, causal pad, w multiple of WB.
        run_case(64, 10, 2, 5, 12, 96, 4);
        // full block + remainder (w=20 = 16 + 4), ocg=2.
        run_case(4, 4, 2, 3, 5, 20, 1);
        // remainder-only (w=5 < WB), ocg=3.
        run_case(8, 6, 2, 4, 7, 5, 2);
        // group=1, ocg=3, no padding.
        run_case(6, 3, 1, 3, 8, 33, 0);
        // ocg=1 edge.
        run_case(4, 2, 2, 2, 6, 17, 1);
        // ocg=7: outside the const-dispatched set, exercises the generic path.
        run_case(14, 14, 2, 3, 6, 20, 1);
    }

    fn eval_epilogue(op: &BlockedConv, x: &[f32], kernel: &[f32], bias: &[f32]) -> Vec<f32> {
        let got = op
            .eval(
                &EvalContext::out_of_plan(),
                tvec![
                    Tensor::from_shape(&[op.n, op.c_in, op.h_in, op.w], x).unwrap().into_tvalue(),
                    Tensor::from_shape(&[op.oc, op.icg() * op.kh], kernel).unwrap().into_tvalue(),
                    Tensor::from_shape(&[op.oc], bias).unwrap().into_tvalue(),
                ],
            )
            .unwrap();
        got[0].to_plain_array_view::<f32>().unwrap().as_slice().unwrap().to_vec()
    }

    #[test]
    fn epilogue_matches_reference() {
        // Remainder width, two batches, const ocg, so both the block and the tail
        // apply scale, shift and relu. Bias is negative so the clamp bites.
        let oc = 4;
        let op = BlockedConv {
            n: 2,
            c_in: 4,
            h_in: 5,
            w: 20,
            oc,
            group: 2,
            kh: 3,
            stride_h: 1,
            dil_h: 1,
            pad_before_h: 1,
            h_out: 4,
            scale: Some(rctensor1(&[0.5f32, -1.25, 2.0, 0.25])),
            shift: Some(rctensor1(&[-0.3f32, 0.1, -4.0, 0.05])),
            relu: true,
        };
        let len = op.n * op.c_in * op.h_in * op.w;
        let x: Vec<f32> = (0..len).map(|i| ((i as f32 * 0.137).sin()) * 0.7).collect();
        let kernel: Vec<f32> =
            (0..oc * op.icg() * op.kh).map(|i| ((i as f32 * 0.091).cos()) * 0.3).collect();
        let bias: Vec<f32> = (0..oc).map(|i| -0.2 - i as f32 * 0.05).collect();
        let want = reference(&op, &x, &kernel, &bias);
        let got = eval_epilogue(&op, &x, &kernel, &bias);
        let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_abs < 1e-5, "epilogue mismatch max_abs={max_abs}");
        assert!(got.contains(&0.0), "relu did not clamp");
        assert!(got.iter().any(|v| *v > 0.0));

        // Generic ocg path, same affine.
        let op = BlockedConv {
            oc: 14,
            c_in: 14,
            group: 2,
            scale: Some(rctensor1(&(0..14).map(|i| 0.15 * (i as f32 - 6.0)).collect::<Vec<_>>())),
            shift: Some(rctensor1(&(0..14).map(|i| -0.4 + 0.07 * i as f32).collect::<Vec<_>>())),
            ..op
        };
        let kernel: Vec<f32> =
            (0..op.oc * op.icg() * op.kh).map(|i| ((i as f32 * 0.091).cos()) * 0.3).collect();
        let bias: Vec<f32> = (0..op.oc).map(|i| -0.2 - i as f32 * 0.05).collect();
        let x: Vec<f32> = (0..op.n * op.c_in * op.h_in * op.w)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.7)
            .collect();
        let want = reference(&op, &x, &kernel, &bias);
        let got = eval_epilogue(&op, &x, &kernel, &bias);
        let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_abs < 1e-5, "generic epilogue mismatch max_abs={max_abs}");
    }

    /// Conv followed by the batch-norm affine (constant on the left, as BatchNorm
    /// wires it) and `max(x, 0)`. After codegen the binary ops are gone and the
    /// store carries them. Output shape stays NCHW.
    fn assert_fused(c_in: usize, oc: usize, group: usize, h_in: usize, w: usize) {
        let kh = 3;
        let pb = 1;
        let h_out = h_in + pb - (kh - 1);
        let icg = c_in / group;
        let op = BlockedConv {
            n: 1,
            c_in,
            h_in,
            w,
            oc,
            group,
            kh,
            stride_h: 1,
            dil_h: 1,
            pad_before_h: pb,
            h_out,
            scale: None,
            shift: None,
            relu: false,
        };
        let slope: Vec<f32> = (0..oc).map(|i| 0.4 + 0.15 * i as f32).collect();
        let intercept: Vec<f32> = (0..oc).map(|i| -0.8 + 0.2 * i as f32).collect();
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, c_in, h_in, w])).unwrap();
        let k = model
            .add_const(
                "k",
                Tensor::from_shape(
                    &[oc, icg * kh],
                    &(0..oc * icg * kh).map(|i| (i as f32) * 0.01 - 0.2).collect::<Vec<_>>(),
                )
                .unwrap(),
            )
            .unwrap();
        let b = model
            .add_const(
                "b",
                Tensor::from_shape(
                    &[oc],
                    &(0..oc).map(|i| -0.3 - 0.02 * i as f32).collect::<Vec<_>>(),
                )
                .unwrap(),
            )
            .unwrap();
        let conv = model.wire_node("conv", op, &[x, k, b]).unwrap()[0];
        let slope_t =
            model.add_const("slope", Tensor::from_shape(&[1, oc, 1, 1], &slope).unwrap()).unwrap();
        let mul = model.wire_node("mul", crate::ops::math::mul(), &[slope_t, conv]).unwrap()[0];
        let inter_t = model
            .add_const("inter", Tensor::from_shape(&[1, oc, 1, 1], &intercept).unwrap())
            .unwrap();
        let add = model.wire_node("add", crate::ops::math::add(), &[inter_t, mul]).unwrap()[0];
        let zero =
            model.add_const("zero", Tensor::from_shape(&[1, 1, 1, 1], &[0f32]).unwrap()).unwrap();
        let relu = model.wire_node("relu", crate::ops::math::max(), &[zero, add]).unwrap()[0];
        model.select_output_outlets(&[relu]).unwrap();

        let input = Tensor::from_shape(
            &[1, c_in, h_in, w],
            &(0..c_in * h_in * w).map(|i| ((i as f32) * 0.07).sin()).collect::<Vec<_>>(),
        )
        .unwrap();
        let want = model.clone().into_runnable().unwrap().run(tvec!(input.clone().into())).unwrap();

        crate::optim::Optimizer::codegen().optimize(&mut model).unwrap();
        let blocked: Vec<_> = model.nodes.iter().filter(|n| n.op_is::<BlockedConv>()).collect();
        assert_eq!(blocked.len(), 1);
        let fused = blocked[0].op_as::<BlockedConv>().unwrap();
        assert!(fused.relu);
        assert_eq!(BlockedConv::channel_slice(fused.scale.as_deref()).unwrap(), slope.as_slice());
        assert_eq!(
            BlockedConv::channel_slice(fused.shift.as_deref()).unwrap(),
            intercept.as_slice()
        );
        assert_eq!(blocked[0].outputs[0].fact.shape.as_concrete().unwrap(), &[1, oc, h_out, w]);
        assert!(model.nodes.iter().all(|n| {
            !n.op_is::<crate::ops::binary::TypedBinOp>()
                && !n.op_is::<crate::ops::binary::OptBinByScalar>()
                && !n.op_is::<crate::ops::binary::OptBinUnicast>()
        }));

        let got = model.into_runnable().unwrap().run(tvec!(input.into())).unwrap();
        let got = got[0].to_plain_array_view::<f32>().unwrap();
        let got = got.as_slice().unwrap();
        let want = want[0].to_plain_array_view::<f32>().unwrap();
        let want = want.as_slice().unwrap();
        let max_abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(
            max_abs < 1e-5,
            "fused epilogue mismatch c_in={c_in} oc={oc} g={group} h={h_in} w={w} max_abs={max_abs}"
        );
    }

    #[test]
    fn fuses_batch_norm_and_relu() {
        // Large enough that codegen lowers the affine to OptBinByScalar.
        assert_fused(4, 4, 2, 5, 20);
        // Small enough that the affine stays a TypedBinOp. ocg=7 uses the generic kernel.
        assert_fused(14, 14, 2, 4, 4);
    }

    #[test]
    fn leaves_a_spatial_add_outside() {
        let op = BlockedConv {
            n: 1,
            c_in: 4,
            h_in: 5,
            w: 20,
            oc: 4,
            group: 2,
            kh: 3,
            stride_h: 1,
            dil_h: 1,
            pad_before_h: 1,
            h_out: 4,
            scale: None,
            shift: None,
            relu: false,
        };
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 4, 5, 20])).unwrap();
        let k = model.add_const("k", Tensor::zero::<f32>(&[4, 2 * 3]).unwrap()).unwrap();
        let b = model.add_const("b", Tensor::zero::<f32>(&[4]).unwrap()).unwrap();
        let conv = model.wire_node("conv", op, &[x, k, b]).unwrap()[0];
        let spatial = model
            .add_const(
                "spatial",
                Tensor::from_shape(&[1, 1, 4, 20], &(0..80).map(|i| i as f32).collect::<Vec<_>>())
                    .unwrap(),
            )
            .unwrap();
        let add = model.wire_node("add", crate::ops::math::add(), &[conv, spatial]).unwrap()[0];
        model.select_output_outlets(&[add]).unwrap();
        crate::optim::Optimizer::codegen().optimize(&mut model).unwrap();
        let fused = model
            .nodes
            .iter()
            .find(|n| n.op_is::<BlockedConv>())
            .unwrap()
            .op_as::<BlockedConv>()
            .unwrap();
        assert!(fused.shift.is_none());
        assert!(!fused.relu);
        assert!(model.nodes.iter().any(|n| {
            n.op_is::<crate::ops::binary::TypedBinOp>()
                || n.op_is::<crate::ops::binary::OptBinByScalar>()
                || n.op_is::<crate::ops::binary::OptBinUnicast>()
        }));
    }
}
