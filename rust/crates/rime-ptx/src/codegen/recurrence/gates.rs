//! The gates of a recurrence's step, formed where they are read: where its decay and write gate come from
//! (`StepGates`), the gate law of their pre-activations (`GateLaw`, Dew's `gate_law`), and its emission, one owner
//! for every launch that forms them in its registers (the staged decode step, the chunked forms).

use crate::codegen::reduction::ReductionIoDType;

/// Where a step's decay and write gate come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepGates {
    /// Formed before the launch: `g`, the base-2 log decay (`F32 [rows, S, Hv]`, a key dimension's `[rows, S,
    /// Hv, Dk]`), and `beta`, the write gate (`F32 [rows, S, Hv]`).
    Given,
    /// Formed in the launch from their pre-activations by the gate law (`GateLaw`): `gate` (`[rows, S, Hv]`, a
    /// key dimension's `[rows, S, Hv, Dk]`, in the law's dtype), `log_a` (`F32 [Hv]`), `gbias` (`F32 [Hv]`, a key
    /// dimension's `[Hv, Dk]`) and, a sigmoid write gate's, `beta`'s pre-activation (`[rows, S, Hv]`, in the law's
    /// dtype).
    Law(GateLaw),
    /// A rated decay (Mamba-2's): `rate` (`F32 [Hv]`, at most zero) times the write gate `beta` (`F32 [rows, S,
    /// Hv]`), the decay's log a head's.
    Rated,
}

impl StepGates {
    /// Whether the launch reads a `beta` operand where it writes through a gate: all but a law whose write gate
    /// is its step.
    pub const fn reads_beta(self) -> bool {
        !matches!(self, StepGates::Law(GateLaw { write_step: true, .. }))
    }

    /// How many operands the launch forms its decay and write gate from: a law's pre-activation, `log_a` and
    /// bias, or a given decay or rate, where it decays (`decayed`); a write gate where it writes through one
    /// (`writes`) and reads it (`reads_beta`).
    pub const fn operands(self, decayed: bool, writes: bool) -> usize {
        let decay = if !decayed {
            0
        } else if matches!(self, StepGates::Law(_)) {
            3
        } else {
            1
        };
        decay + (writes && self.reads_beta()) as usize
    }

    /// The kernel name's tag of the gates' form.
    pub(crate) fn tag(self) -> String {
        match self {
            StepGates::Given => String::new(),
            StepGates::Rated => "rated".into(),
            StepGates::Law(law) => {
                let mut tag = String::from("gl");
                if let Some(bound) = law.bound_bits {
                    tag.push_str(&format!("b{bound:08x}"));
                }
                if let Some(lower) = law.lower_bits {
                    tag.push_str(&format!("lo{lower:08x}"));
                }
                if let Some(upper) = law.upper_bits {
                    tag.push_str(&format!("hi{upper:08x}"));
                }
                if law.write_step {
                    tag.push_str("ws");
                }
                tag.push_str(&format!("d{}", law.dtype.tag()));
                tag
            }
        }
    }
}

/// The gate law (Dew's `gate_law`): the log decay `-exp(log_a) softplus(gate + gbias)`, the softplus step held
/// within its limits where given (Mamba-2's `dt_limit`, either end open), or `bound sigmoid(exp(log_a) (gate +
/// gbias))` where bounded (Kimi's, a negative bound, its step unclipped); the write gate `sigmoid(beta)`, or the
/// step itself (Mamba-2's `dt`). The softplus is `max(x, 0) + log1p(exp(-|x|))`, exact to its working precision
/// over the whole range (torch's `x` past 20, which it rounds to). The pre-activations are read in `dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateLaw {
    /// The bound's bits, a bounded decay's.
    pub bound_bits: Option<u32>,
    /// The step's lower limit's bits, where it has one.
    pub lower_bits: Option<u32>,
    /// The step's upper limit's bits, where it has one.
    pub upper_bits: Option<u32>,
    /// Whether the write gate is the step.
    pub write_step: bool,
    /// The pre-activations' dtype (`gate`, a sigmoid write gate's `beta`): the tokens' or another (a projection
    /// kept in fp32).
    pub dtype: ReductionIoDType,
}

impl GateLaw {
    /// Whether its options state a law: a bound negative, its step unclipped and its write gate a sigmoid's; a
    /// limit finite, the lower no greater than the upper.
    pub fn check(&self) -> Result<(), String> {
        let (bound, lower, upper) = (
            self.bound_bits.map(f32::from_bits),
            self.lower_bits.map(f32::from_bits),
            self.upper_bits.map(f32::from_bits),
        );
        if let Some(bound) = bound
            && (!(bound < 0.0 && bound.is_finite()) || lower.is_some() || upper.is_some() || self.write_step)
        {
            return Err(format!(
                "a bounded decay's bound is negative, its step unclipped and its write gate a sigmoid's, not bound \
                 {bound}, limits {lower:?} to {upper:?}, write_step {}",
                self.write_step
            ));
        }
        let finite = |limit: Option<f32>| limit.is_none_or(f32::is_finite);
        if !finite(lower) || !finite(upper) || lower.zip(upper).is_some_and(|(lo, hi)| lo > hi) {
            return Err(format!("a step's limits are finite, the lower no greater, not {lower:?} to {upper:?}"));
        }
        Ok(())
    }
}

impl StepGates {
    /// The gates a call's options state (its form `given`, `law` or `rated`, and a law's options: its `bound`,
    /// the `lower` and `upper` limits of its step, `write_step` and its pre-activations' `dtype`, the `tokens'`
    /// where none), the one reading of them every entry takes (the XLA plan's attributes, the Python emitter's
    /// arguments); or why they state none: a given or rated decay takes none of a law's options; a bound is
    /// negative, its step unclipped and its write gate a sigmoid's; a limit is finite, the lower no greater.
    pub fn from_options(
        form: &str,
        bound: Option<f32>,
        lower: Option<f32>,
        upper: Option<f32>,
        write_step: bool,
        dtype: Option<ReductionIoDType>,
        tokens: ReductionIoDType,
    ) -> Result<Self, String> {
        let lawful = bound.is_some() || lower.is_some() || upper.is_some() || write_step || dtype.is_some();
        match form {
            "given" | "rated" if lawful => Err(format!("{form} gates take none of a law's options")),
            "given" => Ok(StepGates::Given),
            "rated" => Ok(StepGates::Rated),
            "law" => {
                let law = GateLaw {
                    bound_bits: bound.map(f32::to_bits),
                    lower_bits: lower.map(f32::to_bits),
                    upper_bits: upper.map(f32::to_bits),
                    write_step,
                    dtype: dtype.unwrap_or(tokens),
                };
                law.check().map(|()| StepGates::Law(law))
            }
            other => Err(format!("gates {other:?}: given, law or rated")),
        }
    }
}

/// `log2(e)`, a natural exponent's `2^(x log2 e)`.
pub(crate) const LOG2_E_BITS: u32 = 0x3fb8_aa3b;

/// `ln(2)`, a base-2 logarithm's natural one.
pub(crate) const LN_2_BITS: u32 = 0x3f31_7218;

/// `value = sigmoid(value)`, `1 / (1 + exp(-value))`, through one `ex2` and one reciprocal.
pub(crate) fn emit_sigmoid(body: &mut Vec<String>, value: &str, ex2: &str) {
    body.push(format!("mul.f32 %f_gl, {value}, 0f{:08x};", (-std::f32::consts::LOG2_E).to_bits()));
    body.push(format!("{ex2} %f_gl, %f_gl;"));
    body.push("add.f32 %f_gl, %f_gl, 0f3f800000;".into());
    body.push(format!("rcp.approx.f32 {value}, %f_gl;"));
}

/// `dst = softplus(src)`, `max(src, 0) + log1p(y)`, `y = exp(-|src|)` in (0, 1]: `log1p(y)` is `y` where `1 + y`
/// rounds to one, else `log(1 + y) y / ((1 + y) - 1)`, the rounding of `1 + y` cancelled (Goldberg), so a step
/// `exp(src)` far below one (Mamba-2's `dt` at `src = -17`) is held to its precision, never zero. Through
/// `%f_gl`, `%f_lu`, `%f_du` and `%p_gl` (`GATE_LAW_F32`); `dst` another register than `src`.
pub(crate) fn emit_softplus(body: &mut Vec<String>, src: &str, dst: &str, ex2: &str) {
    body.push(format!("abs.f32 %f_gl, {src};"));
    body.push(format!("mul.f32 %f_gl, %f_gl, 0f{:08x};", (-std::f32::consts::LOG2_E).to_bits()));
    body.push(format!("{ex2} %f_gl, %f_gl;"));
    body.push("add.f32 %f_lu, %f_gl, 0f3f800000;".into());
    body.push("sub.f32 %f_du, %f_lu, 0f3f800000;".into());
    body.push("lg2.approx.f32 %f_lu, %f_lu;".into());
    body.push(format!("mul.f32 %f_lu, %f_lu, 0f{LN_2_BITS:08x};"));
    body.push("setp.eq.f32 %p_gl, %f_du, 0f00000000;".into());
    body.push("@!%p_gl div.approx.f32 %f_du, %f_gl, %f_du;".into());
    body.push("@!%p_gl mul.f32 %f_gl, %f_lu, %f_du;".into());
    body.push(format!("max.f32 {dst}, {src}, 0f00000000;"));
    body.push(format!("add.f32 {dst}, {dst}, %f_gl;"));
}

/// The f32 registers the gate law's emission takes (`emit_log2_decay`, `emit_gate_law`, `emit_sigmoid`), which a
/// launch forming its gates declares; `%f_rate` the head's rate it reads (`exp(log_a)`), `%f_step` the step.
/// Its predicate register is `%p_gl`.
pub(crate) const GATE_LAW_F32: [&str; 5] = ["%f_gl", "%f_lu", "%f_du", "%f_step", "%f_rate"];

/// The gate law (`GateLaw`) of the pre-activation `pre` (`gate + gbias`) at the head's rate `%f_rate` (`exp(log_a)`):
/// the decay `exp(log decay)` into `decay` (`emit_log2_decay`, exponentiated).
pub(crate) fn emit_gate_law(body: &mut Vec<String>, law: GateLaw, pre: &str, decay: &str, ex2: &str) {
    emit_log2_decay(body, law, pre, ex2);
    body.push(format!("{ex2} {decay}, %f_gl;"));
}

/// The gate law's base-2 log decay of the pre-activation `pre` at the head's rate `%f_rate` into `%f_gl`, and the
/// softplus step into `%f_step` where the law takes one: the chunked forms' cumulative sum's terms.
pub(crate) fn emit_log2_decay(body: &mut Vec<String>, law: GateLaw, pre: &str, ex2: &str) {
    match law.bound_bits {
        Some(bound) => {
            body.push(format!("mul.f32 %f_step, %f_rate, {pre};"));
            emit_sigmoid(body, "%f_step", ex2);
            body.push(format!("mul.f32 %f_gl, %f_step, 0f{bound:08x};"));
        }
        None => {
            emit_softplus(body, pre, "%f_step", ex2);
            if let Some(lower) = law.lower_bits {
                body.push(format!("max.f32 %f_step, %f_step, 0f{lower:08x};"));
            }
            if let Some(upper) = law.upper_bits {
                body.push(format!("min.f32 %f_step, %f_step, 0f{upper:08x};"));
            }
            body.push("mul.f32 %f_gl, %f_rate, %f_step;".into());
            body.push("neg.f32 %f_gl, %f_gl;".into());
        }
    }
    body.push(format!("mul.f32 %f_gl, %f_gl, 0f{LOG2_E_BITS:08x};"));
}

