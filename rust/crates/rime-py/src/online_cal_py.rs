//! PyO3 `abi3-py312` bindings for online silicon calibration profiles, `nvgpu-lean` top-finalist
//! oracle Bayesian fusion (`rime_facts::online_cal`), and the physics-bounded pure-Rust
//! Graph/Schedule IR neural ranker (`rime_facts::neural_ranker`).

use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use rime_facts::neural_ranker::{
    GraphScheduleRanker, MpLayerWeights, NeuralRankerConfig, RankedGraphExample, ScheduleGraph,
};
use rime_facts::online_cal::{
    NodeSiliconProfile, OracleTiming, SerializedDerivedFields, SiliconProbeReading,
    refine_finalists_with_oracle,
};

use crate::facts_py::{PyCandidateSelection, PyResidualEstimate};
use crate::errors::val_err;

const ALLOWED_GRAPH_KEYS: &[&str] = &["node_features", "edges", "global_features"];

/// Reads a Python `Mapping[str, Any]` (`dict`, `types.MappingProxyType`, or any
/// `collections.abc.Mapping`) while rejecting non-mappings and unknown keys.
fn parse_mapping<'py>(
    obj: &Bound<'py, PyAny>,
    allowed: &[&str],
    kind: &str,
) -> PyResult<BTreeMap<String, Bound<'py, PyAny>>> {
    let mut map = BTreeMap::new();
    if let Ok(dict) = obj.downcast::<PyDict>() {
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            if !allowed.contains(&key.as_str()) {
                return Err(val_err(format!("unknown {kind} key {key:?}")));
            }
            map.insert(key, v);
        }
        return Ok(map);
    }
    let py = obj.py();
    let mapping_abc = py.import("collections.abc")?.getattr("Mapping")?;
    if !obj.is_instance(&mapping_abc)? {
        return Err(val_err(format!("{kind} expected a Mapping")));
    }
    for pair in obj.call_method0("items")?.try_iter()? {
        let pair = pair?;
        let mut elems = Vec::with_capacity(2);
        for e in pair.try_iter()? {
            elems.push(e?);
        }
        if elems.len() != 2 {
            return Err(val_err(format!(
                "{kind}.items() must yield (key, value) pairs"
            )));
        }
        let key: String = elems[0].extract()?;
        if !allowed.contains(&key.as_str()) {
            return Err(val_err(format!("unknown {kind} key {key:?}")));
        }
        map.insert(key, elems.pop().unwrap());
    }
    Ok(map)
}

fn map_req<'a, 'py>(
    map: &'a BTreeMap<String, Bound<'py, PyAny>>,
    key: &str,
    kind: &str,
) -> PyResult<&'a Bound<'py, PyAny>> {
    map.get(key)
        .ok_or_else(|| val_err(format!("{kind} mapping missing '{key}'")))
}

pub(crate) fn parse_graph(obj: &Bound<'_, PyAny>) -> PyResult<ScheduleGraph> {
    let m = parse_mapping(obj, ALLOWED_GRAPH_KEYS, "ScheduleGraph")?;
    let node_features: Vec<Vec<f64>> = map_req(&m, "node_features", "ScheduleGraph")?.extract()?;
    let edges: Vec<(usize, usize)> = match m.get("edges") {
        Some(v) if !v.is_none() => v.extract()?,
        _ => Vec::new(),
    };
    let global_features: Vec<f64> = match m.get("global_features") {
        Some(v) if !v.is_none() => v.extract()?,
        _ => Vec::new(),
    };
    Ok(ScheduleGraph {
        node_features,
        edges,
        global_features,
    })
}

#[pyclass(name = "NodeSiliconProfile", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyNodeSiliconProfile {
    pub inner: NodeSiliconProfile,
}

#[pymethods]
impl PyNodeSiliconProfile {
    #[new]
    fn new(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_dict(data)
    }

    /// Run a planner with node-specific pricing. The optional batched
    /// oracle receives only legal, admitted alternatives, in prior order.
    #[pyo3(signature = (plan, *, oracle=None, finalists=None))]
    fn plan_with_profile(
        &self, py: Python<'_>, plan: Py<PyAny>, oracle: Option<Py<PyAny>>, finalists: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        use std::num::NonZeroUsize;
        use std::sync::{Arc, Mutex};
        use rime_facts::quote::{PlanningContext, TimingOracle};
        let error = Arc::new(Mutex::new(None));
        let oracle = match (oracle, finalists.and_then(NonZeroUsize::new)) {
            (None, None) if finalists.is_none() => None,
            (Some(callback), Some(count)) => {
                let failure = error.clone();
                let time: Arc<TimingOracle> = Arc::new(move |candidates| {
                    Python::with_gil(|py| -> PyResult<_> {
                        let requests = PyList::empty(py);
                        for candidate in candidates {
                            let item = PyDict::new(py);
                            item.set_item("family", candidate.family)?;
                            item.set_item("dimensions", &candidate.dimensions)?;
                            item.set_item("tile", &candidate.tile)?;
                            item.set_item("launch_count", candidate.launch_count)?;
                            requests.append(item)?;
                        }
                        let timings: Vec<Option<(u64, f64, f64)>> =
                            callback.bind(py).call1((requests,))?.extract()?;
                        Ok(oracle_timings(timings))
                    }).map_err(|err| {
                        let message = err.to_string();
                        *failure.lock().expect("oracle error lock") = Some(err);
                        rime_facts::bounds::BoundsError::InvalidModel(message)
                    })
                });
                Some((count, time))
            }
            _ => return Err(val_err("supply an oracle together with a positive finalist count")),
        };
        let context = PlanningContext::new(self.inner.clone(), oracle);
        let result = context.run(|| plan.call0(py));
        if let Some(err) = error.lock().expect("oracle error lock").take() {
            return Err(err);
        }
        result
    }

    #[staticmethod]
    fn catalog(sku: &str) -> PyResult<Self> {
        let inner = NodeSiliconProfile::catalog(sku).map_err(val_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (sku, sm_clock_mhz, dram_bytes_per_s=None, l2_bytes_per_s=None, tensor16_flops_per_s=None, launch_gap_seconds=None))]
    fn from_probe(
        sku: String,
        sm_clock_mhz: f64,
        dram_bytes_per_s: Option<f64>,
        l2_bytes_per_s: Option<f64>,
        tensor16_flops_per_s: Option<f64>,
        launch_gap_seconds: Option<f64>,
    ) -> PyResult<Self> {
        let reading = SiliconProbeReading {
            sku,
            sm_clock_mhz,
            dram_bytes_per_s,
            l2_bytes_per_s,
            tensor16_flops_per_s,
            launch_gap_seconds,
        };
        let inner = NodeSiliconProfile::from_probe(&reading).map_err(val_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn is_valid_sm_clock(sku: &str, sm_clock_mhz: f64) -> bool {
        NodeSiliconProfile::is_valid_sm_clock(sku, sm_clock_mhz)
    }

    #[staticmethod]
    #[pyo3(signature = (sku, *, sm_clock_mhz=None, base=None, dram_bytes_per_s=None, l2_bytes_per_s=None, tensor16_flops_per_s=None, launch_gap_seconds=None))]
    #[allow(clippy::too_many_arguments)]
    fn from_validated_probe(
        sku: &str,
        sm_clock_mhz: Option<f64>,
        base: Option<PyRef<'_, PyNodeSiliconProfile>>,
        dram_bytes_per_s: Option<f64>,
        l2_bytes_per_s: Option<f64>,
        tensor16_flops_per_s: Option<f64>,
        launch_gap_seconds: Option<f64>,
    ) -> PyResult<(Self, BTreeMap<String, String>)> {
        let (inner, rejected) = NodeSiliconProfile::from_validated_probe(
            sku,
            sm_clock_mhz,
            base.as_deref().map(|b| &b.inner),
            dram_bytes_per_s,
            l2_bytes_per_s,
            tensor16_flops_per_s,
            launch_gap_seconds,
        )
        .map_err(val_err)?;
        Ok((Self { inner }, rejected))
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("sku", self.inner.sku())?;
        if let Some(reference) = self.inner.l2_reference() {
            d.set_item("l2_reference", reference)?;
        }
        d.set_item("spec_clock_mhz", self.inner.spec_clock_mhz())?;
        d.set_item("measured_clock_mhz", self.inner.measured_clock_mhz())?;
        d.set_item("clock_scale", self.inner.clock_scale())?;
        d.set_item("dram_scale", self.inner.dram_scale())?;
        d.set_item("l2_scale", self.inner.l2_scale())?;
        d.set_item("tensor_scale", self.inner.tensor_scale())?;
        d.set_item("launch_gap_seconds", self.inner.launch_gap_seconds())?;
        d.set_item("spec_launch_gap_seconds", self.inner.spec_launch_gap_seconds())?;
        Ok(d)
    }

    #[staticmethod]
    fn from_dict(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        const ALLOWED: &[&str] = &[
            "sku",
            "l2_reference",
            "spec_clock_mhz",
            "measured_clock_mhz",
            "clock_scale",
            "dram_scale",
            "l2_scale",
            "tensor_scale",
            "launch_gap_seconds",
            "spec_launch_gap_seconds",
        ];
        let m = parse_mapping(data, ALLOWED, "NodeSiliconProfile")?;
        let sku: String = map_req(&m, "sku", "NodeSiliconProfile")?.extract()?;
        let measured_clock_mhz: f64 =
            map_req(&m, "measured_clock_mhz", "NodeSiliconProfile")?.extract()?;
        let dram_scale: f64 = map_req(&m, "dram_scale", "NodeSiliconProfile")?.extract()?;
        let l2_scale: f64 = map_req(&m, "l2_scale", "NodeSiliconProfile")?.extract()?;
        let tensor_scale: f64 = map_req(&m, "tensor_scale", "NodeSiliconProfile")?.extract()?;
        let launch_gap_seconds: f64 =
            map_req(&m, "launch_gap_seconds", "NodeSiliconProfile")?.extract()?;

        let opt_f64 = |k: &str| -> PyResult<Option<f64>> {
            match m.get(k) {
                Some(v) if !v.is_none() => Ok(Some(v.extract()?)),
                _ => Ok(None),
            }
        };
        let derived = SerializedDerivedFields {
            spec_clock_mhz: opt_f64("spec_clock_mhz")?,
            clock_scale: opt_f64("clock_scale")?,
            spec_launch_gap_seconds: opt_f64("spec_launch_gap_seconds")?,
        };
        let mut inner = NodeSiliconProfile::from_serialized(
            &sku,
            measured_clock_mhz,
            dram_scale,
            l2_scale,
            tensor_scale,
            launch_gap_seconds,
            derived,
        )
        .map_err(val_err)?;
        if let Some(reference) = opt_f64("l2_reference")? {
            inner = inner.with_l2_reference(reference).map_err(val_err)?;
        }
        Ok(Self { inner })
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyNodeSiliconProfile>();
        let payload = self.to_dict(py)?;
        (cls, (payload,)).into_pyobject(py)
    }

    #[getter] fn sku(&self) -> &str { self.inner.sku() }
    #[getter] fn spec_clock_mhz(&self) -> f64 { self.inner.spec_clock_mhz() }
    #[getter] fn measured_clock_mhz(&self) -> f64 { self.inner.measured_clock_mhz() }
    #[getter] fn clock_scale(&self) -> f64 { self.inner.clock_scale() }
    #[getter] fn dram_scale(&self) -> f64 { self.inner.dram_scale() }
    #[getter] fn l2_scale(&self) -> f64 { self.inner.l2_scale() }
    #[getter] fn tensor_scale(&self) -> f64 { self.inner.tensor_scale() }
    #[getter] fn launch_gap_seconds(&self) -> f64 { self.inner.launch_gap_seconds() }
    #[getter] fn spec_launch_gap_seconds(&self) -> f64 { self.inner.spec_launch_gap_seconds() }

    fn runtime_multiplier_for_features(&self, features: Vec<f64>) -> PyResult<f64> {
        self.inner
            .runtime_multiplier_for_features(&features)
            .map_err(val_err)
    }

    #[pyo3(signature = (estimate, features=None, launch_count=1))]
    fn adjust_estimate(
        &self,
        estimate: PyRef<'_, PyResidualEstimate>,
        features: Option<Vec<f64>>,
        launch_count: u64,
    ) -> PyResult<PyResidualEstimate> {
        let out = self
            .inner
            .adjust_estimate(&estimate.inner, features.as_deref(), launch_count)
            .map_err(val_err)?;
        Ok(PyResidualEstimate { inner: out })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyNodeSiliconProfile>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

fn oracle_timings(timings: Vec<Option<(u64, f64, f64)>>) -> Vec<Option<OracleTiming>> {
    timings.into_iter().map(|opt| {
        opt.map(|(cycles, sim_clock_mhz, log_sigma)| OracleTiming { cycles, sim_clock_mhz, log_sigma })
    }).collect()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (priors, oracle_timings, profile=None, candidate_features=None, launch_counts=None, min_prob_best=0.05, num_draws=512, seed=0))]
fn facts_refine_finalists_with_oracle(
    priors: Vec<Option<PyResidualEstimate>>,
    oracle_timings: Vec<Option<(u64, f64, f64)>>,
    profile: Option<PyRef<'_, PyNodeSiliconProfile>>,
    candidate_features: Option<Vec<Option<Vec<f64>>>>,
    launch_counts: Option<Vec<u64>>,
    min_prob_best: f64,
    num_draws: usize,
    seed: u64,
) -> PyResult<(Vec<PyResidualEstimate>, PyCandidateSelection)> {
    let prior_vals: Vec<_> = priors.into_iter().map(|opt| opt.map(|p| p.inner)).collect();
    let oracles = self::oracle_timings(oracle_timings);
    let feat_slices: Option<Vec<Option<&[f64]>>> = candidate_features
        .as_ref()
        .map(|fs| fs.iter().map(|opt| opt.as_deref()).collect());
    let (fused, sel) = refine_finalists_with_oracle(
        &prior_vals,
        &oracles,
        profile.as_deref().map(|p| &p.inner),
        feat_slices.as_deref(),
        launch_counts.as_deref(),
        min_prob_best,
        num_draws,
        seed,
    )
    .map_err(val_err)?;
    Ok((
        fused
            .into_iter()
            .map(|inner| PyResidualEstimate { inner })
            .collect(),
        PyCandidateSelection { inner: sel },
    ))
}

#[pyclass(name = "GraphScheduleRanker", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyGraphScheduleRanker {
    pub inner: GraphScheduleRanker,
}

fn ranker_to_pydict<'py>(
    py: Python<'py>,
    r: &GraphScheduleRanker,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("node_dim", r.node_dim)?;
    d.set_item("global_dim", r.global_dim)?;
    d.set_item("hidden_dim", r.hidden_dim)?;
    d.set_item("max_abs_log_residual", r.max_abs_log_residual)?;
    d.set_item("w_in", r.w_in.clone())?;
    d.set_item("b_in", r.b_in.clone())?;
    let layers = PyList::empty(py);
    for l in &r.mp_layers {
        let ld = PyDict::new(py);
        ld.set_item("w_self", l.w_self.clone())?;
        ld.set_item("w_in_msg", l.w_in_msg.clone())?;
        ld.set_item("w_out_msg", l.w_out_msg.clone())?;
        ld.set_item("bias", l.bias.clone())?;
        ld.set_item("rms_gamma", l.rms_gamma.clone())?;
        layers.append(ld)?;
    }
    d.set_item("mp_layers", layers)?;
    d.set_item("w_attn", r.w_attn.clone())?;
    d.set_item("b_attn", r.b_attn)?;
    d.set_item("w_head", r.w_head.clone())?;
    d.set_item("b_head", r.b_head.clone())?;
    d.set_item("w_out", r.w_out.clone())?;
    d.set_item("b_out", r.b_out)?;
    Ok(d)
}

fn ranker_from_pymapping(obj: &Bound<'_, PyAny>) -> PyResult<GraphScheduleRanker> {
    const ALLOWED: &[&str] = &[
        "node_dim",
        "global_dim",
        "hidden_dim",
        "max_abs_log_residual",
        "w_in",
        "b_in",
        "mp_layers",
        "w_attn",
        "b_attn",
        "w_head",
        "b_head",
        "w_out",
        "b_out",
    ];
    let m = parse_mapping(obj, ALLOWED, "GraphScheduleRanker")?;
    const LAYER_ALLOWED: &[&str] = &["w_self", "w_in_msg", "w_out_msg", "bias", "rms_gamma"];
    let mut mp_layers = Vec::new();
    for item in map_req(&m, "mp_layers", "GraphScheduleRanker")?.try_iter()? {
        let item = item?;
        let lm = parse_mapping(&item, LAYER_ALLOWED, "mp_layer")?;
        mp_layers.push(MpLayerWeights {
            w_self: map_req(&lm, "w_self", "mp_layer")?.extract()?,
            w_in_msg: map_req(&lm, "w_in_msg", "mp_layer")?.extract()?,
            w_out_msg: map_req(&lm, "w_out_msg", "mp_layer")?.extract()?,
            bias: map_req(&lm, "bias", "mp_layer")?.extract()?,
            rms_gamma: map_req(&lm, "rms_gamma", "mp_layer")?.extract()?,
        });
    }
    let ranker = GraphScheduleRanker {
        node_dim: map_req(&m, "node_dim", "GraphScheduleRanker")?.extract()?,
        global_dim: map_req(&m, "global_dim", "GraphScheduleRanker")?.extract()?,
        hidden_dim: map_req(&m, "hidden_dim", "GraphScheduleRanker")?.extract()?,
        max_abs_log_residual: map_req(&m, "max_abs_log_residual", "GraphScheduleRanker")?
            .extract()?,
        w_in: map_req(&m, "w_in", "GraphScheduleRanker")?.extract()?,
        b_in: map_req(&m, "b_in", "GraphScheduleRanker")?.extract()?,
        mp_layers,
        w_attn: map_req(&m, "w_attn", "GraphScheduleRanker")?.extract()?,
        b_attn: map_req(&m, "b_attn", "GraphScheduleRanker")?.extract()?,
        w_head: map_req(&m, "w_head", "GraphScheduleRanker")?.extract()?,
        b_head: map_req(&m, "b_head", "GraphScheduleRanker")?.extract()?,
        w_out: map_req(&m, "w_out", "GraphScheduleRanker")?.extract()?,
        b_out: map_req(&m, "b_out", "GraphScheduleRanker")?.extract()?,
    };
    ranker.validate().map_err(val_err)?;
    Ok(ranker)
}

#[pymethods]
impl PyGraphScheduleRanker {
    #[new]
    fn new(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_dict(data)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        examples,
        hidden_dim=64,
        num_mp_layers=2,
        max_abs_log_residual=1.5,
        learning_rate=3e-3,
        weight_decay=1e-4,
        epochs=120,
        listwise_weight=1.0,
        listwise_temperature=0.25,
        seed=0
    ))]
    fn fit_listwise(
        py: Python<'_>,
        examples: &Bound<'_, PyAny>,
        hidden_dim: usize,
        num_mp_layers: usize,
        max_abs_log_residual: f64,
        learning_rate: f64,
        weight_decay: f64,
        epochs: usize,
        listwise_weight: f64,
        listwise_temperature: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let mut parsed = Vec::new();
        for item in examples.try_iter()? {
            let item = item?;
            let mut elems = Vec::with_capacity(4);
            for field in item.try_iter()? {
                elems.push(field?);
            }
            if !(3..=4).contains(&elems.len()) {
                return Err(val_err(format!(
                    "each example must be (graph, base_log_seconds, target_log_residual[, group_id]), got len {}",
                    elems.len()
                )));
            }
            let graph = parse_graph(&elems[0])?;
            let base_log_seconds: f64 = elems[1].extract()?;
            let target_log_residual: f64 = elems[2].extract()?;
            let group_id: Option<String> = if elems.len() == 4 {
                elems[3].extract()?
            } else {
                None
            };
            parsed.push(RankedGraphExample {
                graph,
                base_log_seconds,
                target_log_residual,
                group_id,
            });
        }
        let cfg = NeuralRankerConfig {
            hidden_dim,
            num_mp_layers,
            max_abs_log_residual,
            learning_rate,
            weight_decay,
            epochs,
            listwise_weight,
            listwise_temperature,
            seed,
        };
        let inner = py
            .allow_threads(move || GraphScheduleRanker::fit_listwise(&parsed, &cfg))
            .map_err(val_err)?;
        Ok(Self { inner })
    }

    #[getter] fn node_dim(&self) -> usize { self.inner.node_dim }
    #[getter] fn global_dim(&self) -> usize { self.inner.global_dim }
    #[getter] fn hidden_dim(&self) -> usize { self.inner.hidden_dim }
    #[getter] fn max_abs_log_residual(&self) -> f64 { self.inner.max_abs_log_residual }
    #[getter] fn param_count(&self) -> usize { self.inner.param_count() }

    fn predict_log_residual(&self, graph: &Bound<'_, PyAny>) -> PyResult<f64> {
        let g = parse_graph(graph)?;
        self.inner.predict_log_residual(&g).map_err(val_err)
    }

    fn rank_candidates(
        &self,
        candidates: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(usize, f64, f64)>> {
        let mut parsed = Vec::new();
        for item in candidates.try_iter()? {
            let item = item?;
            let mut elems = Vec::with_capacity(2);
            for field in item.try_iter()? {
                elems.push(field?);
            }
            if elems.len() != 2 {
                return Err(val_err(format!(
                    "each candidate must be (graph, base_log_seconds), got len {}",
                    elems.len()
                )));
            }
            let graph = parse_graph(&elems[0])?;
            let base_log_seconds: f64 = elems[1].extract()?;
            parsed.push((graph, base_log_seconds));
        }
        self.inner.rank_candidates(&parsed).map_err(val_err)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = GraphScheduleRanker::from_bytes(data).map_err(val_err)?;
        Ok(Self { inner })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        ranker_to_pydict(py, &self.inner)
    }

    #[staticmethod]
    fn from_dict(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: ranker_from_pymapping(data)?,
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyGraphScheduleRanker>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyGraphScheduleRanker>();
        let payload = ranker_to_pydict(py, &self.inner)?;
        (cls, (payload,)).into_pyobject(py)
    }
}

pub(crate) fn register_online_cal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNodeSiliconProfile>()?;
    m.add_class::<PyGraphScheduleRanker>()?;
    m.add_function(wrap_pyfunction!(facts_refine_finalists_with_oracle, m)?)?;
    Ok(())
}
