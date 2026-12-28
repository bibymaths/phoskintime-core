//! The core in WebAssembly: [`instantiate`] a `phoskintime-core-model/1` document and run requests on the
//! [`Engine`] (batched cases, sample scans, rest states; [`fit`] fits a problem; the JavaScript host `web/host` runs it in workers). Built for `wasm32-unknown-unknown` with wasm-bindgen (`build.sh`), in two builds: `simd128`
//! (pkt-kernels' f64x2 kernels serve 2 lanes; with the feature `simd128-wide` also 4 and 8) and scalar. The logic is in [`engine`], plain Rust that also
//! builds and is tested natively.
//!
//! # In the workspace
//!
//! Uses `pkt-kernels`, `pkt-sim`, `pkt-problem` and `pkt-fit`. No other workspace crate uses it. The feature `simd128-wide` enables the 4- and
//! 8-lane simd128 kernels of `pkt-kernels`; `PKT_WASM_FEATURES` in `build.sh` passes it to both builds.

pub mod engine;
pub mod fit;
pub mod scan;

use wasm_bindgen::prelude::*;

/// A fit problem. See [`fit`].
#[wasm_bindgen]
pub struct FitProblem(fit::FitProblem);

/// Load a `phoskintime-core` problem document (JSON text).
#[wasm_bindgen(js_name = loadProblem)]
pub fn load_problem(problem_json: &str) -> Result<FitProblem, JsError> {
    fit::FitProblem::new(problem_json).map(FitProblem).map_err(|e| JsError::new(&e))
}

#[wasm_bindgen]
impl FitProblem {
    /// The number of estimated parameters.
    #[wasm_bindgen(js_name = nX)]
    pub fn n_x(&self) -> usize {
        self.0.n_x()
    }

    /// One fit from `x0`; options and result as JSON text. See [`fit::FitProblem::fit_start`].
    #[wasm_bindgen(js_name = fitStart)]
    pub fn fit_start(&self, x0: &[f64], options_json: &str) -> Result<String, JsError> {
        self.0.fit_start(x0, options_json).map_err(|e| JsError::new(&e))
    }
}

/// A compiled model.
#[wasm_bindgen]
pub struct Engine(engine::Engine);

/// Compile a model document (JSON text).
#[wasm_bindgen]
pub fn instantiate(model_json: &str) -> Result<Engine, JsError> {
    engine::Engine::new(model_json).map(Engine).map_err(|e| JsError::new(&e))
}

#[wasm_bindgen]
impl Engine {
    /// Run a request (JSON text); the result as JSON text. See [`engine::Engine::simulate`].
    pub fn simulate(&self, request_json: &str) -> Result<String, JsError> {
        self.0.simulate(request_json).map_err(|e| JsError::new(&e))
    }

    /// Scan a sample matrix (row-major). See [`scan`].
    pub fn scan(&self, request_json: &str, samples: &[f64]) -> Result<ScanOutput, JsError> {
        self.0.scan(request_json, samples).map(ScanOutput).map_err(|e| JsError::new(&e))
    }

    /// A rest state, request and result as JSON text. See [`engine::Engine::steady_state`].
    #[wasm_bindgen(js_name = steadyState)]
    pub fn steady_state(&self, request_json: &str) -> Result<String, JsError> {
        self.0.steady_state(request_json).map_err(|e| JsError::new(&e))
    }

    /// The model's ids as JSON text. See [`engine::Engine::ids`].
    pub fn ids(&self) -> String {
        self.0.ids()
    }
}

/// The numbers of a scan ([`scan::ScanOut`]); the arrays are copies.
#[wasm_bindgen]
pub struct ScanOutput(scan::ScanOut);

#[wasm_bindgen]
impl ScanOutput {
    #[wasm_bindgen(getter)]
    pub fn values(&self) -> Vec<f64> {
        self.0.values.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn reduced(&self) -> Vec<f64> {
        self.0.reduced.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn pooled(&self) -> Vec<f64> {
        self.0.pooled.clone()
    }

    /// Per sample why it failed or null, as JSON text.
    #[wasm_bindgen(getter)]
    pub fn failed(&self) -> String {
        serde_json::Value::from(self.0.failed.clone()).to_string()
    }
}

/// Quantiles over the samples that did not fail. See [`scan::quantiles`].
#[wasm_bindgen]
pub fn quantiles(values: &[f64], failed: &[u8], n_times: usize, n_kept: usize, qs: &[f64]) -> Result<Vec<f64>, JsError> {
    scan::quantiles(values, failed, n_times, n_kept, qs).map_err(|e| JsError::new(&e))
}
