//! The core in WebAssembly: [`instantiate`] a `phoskintime-core-model/1` document and run requests on the
//! [`Engine`]. Built for `wasm32-unknown-unknown` with wasm-bindgen (`build.sh`), in two builds: `simd128`
//! (pkt-kernels' f64x2 kernels serve 2 lanes; with the feature `simd128-wide` also 4 and 8) and scalar. The logic is in [`engine`], plain Rust that also
//! builds and is tested natively.
//!
//! # In the workspace
//!
//! Uses `pkt-kernels` and `pkt-sim`. No other workspace crate uses it. The feature `simd128-wide` enables the 4- and
//! 8-lane simd128 kernels of `pkt-kernels`; `PKT_WASM_FEATURES` in `build.sh` passes it to both builds.

pub mod engine;

use wasm_bindgen::prelude::*;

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

    /// The model's ids as JSON text. See [`engine::Engine::ids`].
    pub fn ids(&self) -> String {
        self.0.ids()
    }
}
