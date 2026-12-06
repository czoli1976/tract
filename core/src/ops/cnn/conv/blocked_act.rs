//! Pointwise convolutions that hand each other a blocked activation.
//!
//! A run of 1×1 NCHW convolutions stores its activation as 16×64-byte tiles
//! ([`tract_linalg::blocked_act`]) so the next convolution can `tileloadd` it.
//! The f32 bias stays outside the kernel. [`BlockedToNchw`] is wired only where
//! the run ends, which is the graph output when nothing else consumes it.
//! Off unless `TRACT_ENABLE_BLOCKED_ACTIVATION` is set.

use tract_linalg::ace::packers::PackedAceBf16K2;
use tract_linalg::blocked_act::{self, k_pad};
use tract_linalg::mmm::{EagerPackedInput, MMMInputValue, PackedExoticFact, PackedMatrixStorage};

use crate::internal::*;
use crate::ops::nn::DataFormat;

use super::{Conv, KernelFormat};

crate::declare_knob!(
    scopable TRACT_ENABLE_BLOCKED_ACTIVATION,
    bool,
    false,
    "Store pointwise-convolution activations as 16x64-byte tiles for the next convolution's tileloadd. Bf16, off by default."
);

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct PointwiseBlocked {
    pub c_in: usize,
    pub c_out: usize,
    pub hw: TVec<usize>,
    /// The activation is already the previous convolution's blocked output.
    pub input_blocked: bool,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct BlockedToNchw {
    pub c: usize,
    pub hw: TVec<usize>,
}

fn flat_f32(tensor: &Tensor) -> TractResult<Vec<f32>> {
    Ok(tensor.to_plain_array_view::<f32>()?.iter().copied().collect())
}

fn spatial(hw: &[usize]) -> usize {
    hw.iter().product()
}

fn nchw_shape(c: usize, hw: &[usize]) -> TVec<usize> {
    let mut shape = tvec![1, c];
    shape.extend(hw.iter().copied());
    shape
}

fn nchw_fact(c: usize, hw: &[usize]) -> TypedFact {
    f32::fact(nchw_shape(c, hw))
}

impl Op for PointwiseBlocked {
    fn name(&self) -> StaticName {
        "PointwiseBlocked".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "C {}->{} hw {:?} blocked-input:{} tile {}x{} bytes",
            self.c_in,
            self.c_out,
            self.hw,
            self.input_blocked,
            blocked_act::TILE_ROWS,
            blocked_act::TILE_ROW_BYTES,
        )])
    }

    op_as_typed_op!();
}

impl EvalOp for PointwiseBlocked {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let spatial = spatial(&self.hw);
        let w = flat_f32(&inputs[1])?;
        let bias = flat_f32(&inputs[2])?;
        let owned;
        let activation: &dyn MMMInputValue = if self.input_blocked {
            let storage = inputs[0]
                .storage_as::<PackedMatrixStorage>()
                .context("blocked activation has no packed storage")?;
            owned = storage
                .value()
                .downcast_ref::<EagerPackedInput>()
                .context("blocked activation is not a packed panel")?
                .clone();
            &owned
        } else {
            let x = flat_f32(&inputs[0])?;
            ensure!(x.len() == self.c_in * spatial, "NCHW activation length");
            owned = blocked_act::pack_nchw_f32(&x, self.c_in, spatial)?;
            &owned
        };
        let packed = blocked_act::eval_pointwise_blocked(
            activation, &w, self.c_in, self.c_out, spatial, &bias,
        )?;
        let tensor = Tensor::from_storage(
            f32::datum_type(),
            &nchw_shape(self.c_out, &self.hw),
            PackedMatrixStorage::new(Box::new(packed)),
        );
        Ok(tvec!(tensor.into_tvalue()))
    }
}

impl TypedOp for PointwiseBlocked {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 3);
        if self.input_blocked {
            let packed = inputs[0]
                .exotic_fact()
                .and_then(|f| f.downcast_ref::<PackedExoticFact>())
                .context("pointwise blocked input is not a packed activation")?;
            ensure!(packed.k == k_pad(self.c_in));
            ensure!(packed.mn == spatial(&self.hw).to_dim());
        } else {
            ensure!(inputs[0].datum_type == f32::datum_type());
            ensure!(inputs[0].shape == nchw_fact(self.c_in, &self.hw).shape);
        }
        ensure!(inputs[1].datum_type == f32::datum_type() && !inputs[1].is_exotic());
        ensure!(inputs[2].datum_type == f32::datum_type() && !inputs[2].is_exotic());
        let fact = nchw_fact(self.c_out, &self.hw).with_exotic_fact(PackedExoticFact {
            format: Box::new(PackedAceBf16K2::new(blocked_act::TILE_ROWS)),
            mn: spatial(&self.hw).to_dim(),
            k: k_pad(self.c_out),
        });
        Ok(tvec!(fact))
    }

    as_op!();
}

impl Op for BlockedToNchw {
    fn name(&self) -> StaticName {
        "BlockedToNchw".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("C {} hw {:?} to NCHW", self.c, self.hw)])
    }

    op_as_typed_op!();
}

impl EvalOp for BlockedToNchw {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let storage = inputs[0]
            .storage_as::<PackedMatrixStorage>()
            .context("blocked activation has no packed storage")?;
        let packed = storage
            .value()
            .downcast_ref::<EagerPackedInput>()
            .context("blocked activation is not a packed panel")?;
        let flat = blocked_act::unpack_blocked_f32(packed, self.c, spatial(&self.hw))?;
        let tensor = Tensor::from_shape(&nchw_shape(self.c, &self.hw), &flat)?;
        Ok(tvec!(tensor.into_tvalue()))
    }
}

impl TypedOp for BlockedToNchw {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 1);
        ensure!(inputs[0].is_exotic());
        Ok(tvec!(nchw_fact(self.c, &self.hw)))
    }

    as_op!();
}

struct Geom {
    c_in: usize,
    c_out: usize,
    hw: TVec<usize>,
}

fn eligible(model: &TypedModel, node: &TypedNode) -> TractResult<Option<Geom>> {
    let Some(conv) = node.op_as::<Conv>() else { return Ok(None) };
    if conv.q_params.is_some() || conv.group != 1 || conv.kernel_fmt != KernelFormat::OIHW {
        return Ok(None);
    }
    let spec = &conv.pool_spec;
    if spec.data_format != DataFormat::NCHW || spec.rank() == 0 {
        return Ok(None);
    }
    if spec.kernel_shape.iter().any(|k| *k != 1) {
        return Ok(None);
    }
    let unit = |axes: &Option<TVec<usize>>| {
        axes.as_ref().map(|s| s.iter().all(|v| *v == 1)).unwrap_or(true)
    };
    if !unit(&spec.strides) || !unit(&spec.dilations) {
        return Ok(None);
    }
    if !(0..spec.rank()).all(|ax| spec.padding.valid_dim(ax, true)) {
        return Ok(None);
    }
    let x = model.outlet_fact(node.inputs[0])?;
    if x.datum_type != f32::datum_type() || x.is_exotic() {
        return Ok(None);
    }
    let Some(shape) = x.shape.as_concrete() else { return Ok(None) };
    if shape.len() != spec.rank() + 2 || shape[0] != 1 || shape[1] != conv.input_channels() {
        return Ok(None);
    }
    let w = model.outlet_fact(node.inputs[1])?;
    let b = model.outlet_fact(node.inputs[2])?;
    if w.is_exotic()
        || b.is_exotic()
        || w.datum_type != f32::datum_type()
        || b.datum_type != f32::datum_type()
    {
        return Ok(None);
    }
    Ok(Some(Geom {
        c_in: conv.input_channels(),
        c_out: conv.output_channels(),
        hw: shape[2..].into(),
    }))
}

/// Replace a run of at least two pointwise convolutions with blocked activations.
pub fn blocked_chain(model: &TypedModel, node: &TypedNode) -> TractResult<Option<TypedModelPatch>> {
    if !TRACT_ENABLE_BLOCKED_ACTIVATION.get() {
        return Ok(None);
    }
    let Some(head) = eligible(model, node)? else { return Ok(None) };
    let prec = model.node(node.inputs[0].node);
    if eligible(model, prec)?.is_some() {
        return Ok(None);
    }
    let mut ids = vec![node.id];
    let mut geoms = vec![head];
    loop {
        let cur = model.node(*ids.last().unwrap());
        let succs = &cur.outputs[0].successors;
        if succs.len() != 1 || succs[0].slot != 0 {
            break;
        }
        let succ = model.node(succs[0].node);
        if succ.inputs[0] != OutletId::new(cur.id, 0) {
            break;
        }
        let Some(geom) = eligible(model, succ)? else { break };
        if geom.c_in != geoms.last().unwrap().c_out || geom.hw != geoms.last().unwrap().hw {
            break;
        }
        ids.push(succ.id);
        geoms.push(geom);
    }
    if ids.len() < 2 {
        return Ok(None);
    }

    let mut patch = TypedModelPatch::new("blocked-activation");
    let mut wire = patch.tap_model(model, model.node(ids[0]).inputs[0])?;
    for (i, id) in ids.iter().enumerate() {
        let src = model.node(*id);
        let geom = &geoms[i];
        let kernel = patch.tap_model(model, src.inputs[1])?;
        let bias = patch.tap_model(model, src.inputs[2])?;
        let op = PointwiseBlocked {
            c_in: geom.c_in,
            c_out: geom.c_out,
            hw: geom.hw.clone(),
            input_blocked: i > 0,
        };
        wire = patch.wire_node(&src.name, op, &[wire, kernel, bias])?[0];
    }
    let last = geoms.last().unwrap();
    let last_node = model.node(*ids.last().unwrap());
    wire = patch.wire_node(
        format!("{}.to_nchw", last_node.name),
        BlockedToNchw { c: last.c_out, hw: last.hw.clone() },
        &[wire],
    )?[0];
    patch.shunt_outside(model, OutletId::new(last_node.id, 0), wire)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::PaddingSpec::Valid;
    use crate::ops::cnn::PoolSpec;
    use tract_linalg::ace::format::{bf16_to_f32, f32_to_bf16_rne};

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
            let b = bias[o];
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

    fn pointwise(c_in: usize, c_out: usize) -> Conv {
        Conv {
            pool_spec: PoolSpec {
                data_format: DataFormat::NCHW,
                kernel_shape: tvec![1, 1],
                padding: Valid,
                dilations: None,
                strides: None,
                input_channels: c_in,
                output_channels: c_out,
            },
            kernel_fmt: KernelFormat::OIHW,
            group: 1,
            q_params: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn model(
        ic: usize,
        mid: usize,
        oc: usize,
        h: usize,
        w: usize,
        w1: &[f32],
        b1: &[f32],
        w2: &[f32],
        b2: &[f32],
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact(tvec![1, ic, h, w]))?;
        let k1 = model.add_const("k1", Tensor::from_shape(&[mid, ic, 1, 1], w1)?)?;
        let bias1 = model.add_const("b1", Tensor::from_shape(&[mid], b1)?)?;
        let h1 = model.wire_node("c1", pointwise(ic, mid), &[x, k1, bias1])?[0];
        let k2 = model.add_const("k2", Tensor::from_shape(&[oc, mid, 1, 1], w2)?)?;
        let bias2 = model.add_const("b2", Tensor::from_shape(&[oc], b2)?)?;
        let h2 = model.wire_node("c2", pointwise(mid, oc), &[h1, k2, bias2])?;
        model.select_output_outlets(&h2)?;
        Ok(model)
    }

    #[test]
    fn blocked_chain_matches_bf16_and_reorders_once() -> TractResult<()> {
        let (ic, mid, oc, h, w) = (4, 8, 4, 3, 5);
        let spatial = h * w;
        let x = values(ic * spatial, 1);
        let w1 = values(mid * ic, 3);
        let b1 = values(mid, 5);
        let w2 = values(oc * mid, 2);
        let b2 = values(oc, 7);
        let model = model(ic, mid, oc, h, w, &w1, &b1, &w2, &b2)?;
        let scope =
            tract_data::knobs::KnobScope::new([("TRACT_ENABLE_BLOCKED_ACTIVATION", "true")])?;
        let opt = scope.enter(|| model.clone().into_optimized())?;
        let blocked: Vec<_> =
            opt.nodes().iter().filter(|n| n.op_is::<PointwiseBlocked>()).map(|n| n.id).collect();
        assert_eq!(blocked.len(), 2);
        let mid_node = opt.node(blocked[0]).outputs[0].successors[0].node;
        assert!(opt.node(mid_node).op_is::<PointwiseBlocked>());
        let exit = opt.node(mid_node).outputs[0].successors[0].node;
        assert!(opt.node(exit).op_is::<BlockedToNchw>());
        assert!(opt.nodes().iter().all(|n| !n.op_is::<Conv>()));

        let input = Tensor::from_shape(&[1, ic, h, w], &x)?;
        let got = opt.into_runnable()?.run(tvec!(input.into_tvalue()))?;
        let y1 = reference(&x, &w1, &b1, ic, mid, spatial);
        let want = reference(&y1, &w2, &b2, mid, oc, spatial);
        let got = got[0].to_plain_array_view::<f32>()?;
        assert_eq!(got.as_slice().unwrap(), want.as_slice());
        Ok(())
    }

    #[test]
    fn knob_off_leaves_the_convs() -> TractResult<()> {
        let model =
            model(4, 8, 4, 3, 5, &values(32, 1), &values(8, 2), &values(32, 3), &values(4, 4))?;
        let opt = model.into_optimized()?;
        assert!(opt.nodes().iter().all(|n| !n.op_is::<PointwiseBlocked>()));
        assert!(opt.nodes().iter().all(|n| !n.op_is::<BlockedToNchw>()));
        Ok(())
    }
}
