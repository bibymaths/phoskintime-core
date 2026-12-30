//! The panel and app types. Every struct refuses unknown fields; optional fields that are not set are not written.

use pkt_model::expr::Expr;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The limits of a bundle. Those shared with sbmlsim-web (which `pktbundle/1` replaces) have its values.
pub mod limits {
    /// Largest end time of a panel.
    pub const MAX_END: f64 = 1e6;
    /// Output times of a panel.
    pub const MAX_POINTS: usize = 2000;
    /// Curves of a panel.
    pub const MAX_CURVES: usize = 16;
    /// Knobs of a panel.
    pub const MAX_KNOBS: usize = 16;
    /// Choices of a choice knob, and slider positions of a range knob.
    pub const MAX_CHOICES: usize = 64;
    /// Values of a page's scan.
    pub const MAX_SCAN_VALUES: usize = 16;
    /// Parameter sets one band uses.
    pub const MAX_DRAWS: usize = 256;
    /// Timed changes of a scenario.
    pub const MAX_CHANGES: usize = 1000;
    /// Size of the figure's SVG text.
    pub const MAX_FIGURE_BYTES: usize = 512 * 1024;
    /// Pages of an app.
    pub const MAX_PAGES: usize = 1024;
    /// Panels of an app.
    pub const MAX_PANELS: usize = 4096;
    /// Data series of a panel.
    pub const MAX_SERIES: usize = 64;
    /// Scenarios, and variants.
    pub const MAX_SCENARIOS: usize = 64;
    /// Stored parameter sets.
    pub const MAX_DRAW_ROWS: usize = 4096;
    /// Parameters of a stored parameter set.
    pub const MAX_DRAW_NAMES: usize = 4096;
    /// Rows of one dataset.
    pub const MAX_DATA_ROWS: usize = 200_000;
    /// Columns of one dataset.
    pub const MAX_COLUMNS: usize = 64;
    /// Characters of a title, label or unit.
    pub const MAX_TEXT: usize = 512;
    /// Characters of an id.
    pub const MAX_ID: usize = 128;
    /// Size of `bundle.json` and of one model document.
    pub const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// The app of a bundle: what the front end shows.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct App {
    /// Heading of the page.
    pub title: String,
    /// Line under the heading.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subtitle: String,
    /// The model variants a reader switches between; the first is shown first. At least one.
    pub variants: Vec<Variant>,
    /// Named sets of constants and timed changes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<Scenario>,
    /// Joint parameter sets the bands are drawn from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<Draws>,
    /// Tables of observations, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub datasets: BTreeMap<String, Dataset>,
    /// The pages, in the order shown. At least one.
    pub pages: Vec<Page>,
    /// The panels the pages show.
    pub panels: Vec<Panel>,
    /// A drawing whose parts select panels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub figure: Option<Figure>,
    /// Settings of the solver; left out: the core's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<Solver>,
}

/// One model variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    /// Id.
    pub id: String,
    /// As shown.
    pub label: String,
    /// The name of the model document (a key of the models given to the writer).
    pub model: String,
}

/// A named set of constants and timed changes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// Id.
    pub id: String,
    /// As shown.
    pub label: String,
    /// Constants the scenario sets; a knob of the same id moves to the value.
    #[serde(default)]
    pub constants: BTreeMap<String, f64>,
    /// `[time, {constant: value}]`, in time order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<(f64, BTreeMap<String, f64>)>,
}

/// Joint parameter sets, one row per set.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Draws {
    /// The constants, in the order of a row.
    pub names: Vec<String>,
    /// The sets.
    pub rows: Vec<Vec<f64>>,
}

/// A table of observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    /// Column names.
    pub columns: Vec<String>,
    /// Rows of numbers, strings or null.
    pub rows: Vec<Vec<serde_json::Value>>,
}

/// A page: some panels, and what the page does with them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Page {
    /// Id.
    pub id: String,
    /// As shown.
    pub title: String,
    /// Panel ids.
    pub panels: Vec<String>,
    /// One curve per value of a knob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scan: Option<Scan>,
    /// Show the app's figure on this page.
    #[serde(default, skip_serializing_if = "is_false")]
    pub figure: bool,
}

/// A scan of one knob.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scan {
    /// The knob; every panel of the page has it.
    pub knob: String,
    /// Its values.
    pub values: Vec<f64>,
    /// Whether the page opens with the scan running.
    #[serde(default, skip_serializing_if = "is_false")]
    pub on: bool,
}

/// One plot: curves over time, with knobs and data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    /// Id.
    pub id: String,
    /// Heading.
    pub title: String,
    /// Line under the heading.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subtitle: String,
    /// Label of the time axis.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub x_label: String,
    /// Label of the value axis.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub y_label: String,
    /// The outputs drawn.
    pub curves: Vec<Curve>,
    /// Times, band and derived targets.
    pub simulation: Simulation,
    /// Observations drawn with the curves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<Series>,
    /// What a reader can set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub knobs: Vec<Knob>,
}

/// One output of the model over time, delivered as `factor * value + offset`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    /// A selection of the model: a state, constant, assignment, reaction or discrete variable.
    pub id: String,
    /// Legend entry.
    pub label: String,
    /// Scale of the conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor: Option<f64>,
    /// Shift of the conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<f64>,
    /// Unit of the delivered values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// The run of a panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Simulation {
    /// First output time (the integration starts at 0).
    #[serde(default)]
    pub start: f64,
    /// Last output time.
    pub end: f64,
    /// Number of output times: `start + (end - start) * i / (points - 1)`, the last one `end`.
    pub points: usize,
    /// A band from the stored parameter sets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// `{constant: formula}`: the constant is computed by the engine from the knobs. The constant's own name in
    /// its formula is its value in the model document (or in a drawn parameter set, or a scenario).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub derived: BTreeMap<String, Expr>,
}

/// A band: the `(1 - level) / 2` and `1 - (1 - level) / 2` quantiles of the draws at every output time.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Uncertainty {
    /// Parameter sets used (evenly spread over the stored ones; all of them when fewer are stored).
    pub max_draws: usize,
    /// Level of the band, between 0 and 1.
    pub level: f64,
}

/// An observed series: the rows of a dataset that `sel` selects.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Series {
    /// Id.
    pub id: String,
    /// Legend entry.
    pub label: String,
    /// The dataset.
    pub dataset: String,
    /// Column of the times.
    pub x: String,
    /// Column of the values, in the unit of the delivered curve.
    pub y: String,
    /// Column of the error (drawn as `y +- error`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// `{column: text}` the rows must have (a number cell matches the number the text reads as).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sel: BTreeMap<String, String>,
    /// The curve the series belongs under.
    pub curve: String,
}

/// A knob: its id is a constant of the model, or an input of the panel's derived formulas.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Knob {
    /// Id.
    pub id: String,
    /// As shown.
    pub label: String,
    /// Value it starts at.
    pub default: f64,
    /// Slider or select.
    #[serde(default)]
    pub kind: KnobKind,
    /// Smallest value of a range knob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    /// Largest value of a range knob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// Positions of the slider; left out: continuous.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
    /// Logarithmic slider (`min > 0`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub log: bool,
    /// Choices of a choice knob.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Choice>,
    /// Unit of the values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// The kind of a knob.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KnobKind {
    /// Bounds and a slider.
    #[default]
    Range,
    /// A list of values.
    Choice,
}

/// One choice.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    /// As shown.
    pub label: String,
    /// The value.
    pub value: f64,
}

/// An SVG whose elements with `data-k` select panels.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Figure {
    /// The SVG text. The front end draws only plain shapes and text of it (no script, style, link or image).
    pub svg: String,
    /// Caption.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    /// `{key path: panel ids}`; the key path is the `data-k` values from the outside in, joined by `/`.
    #[serde(default)]
    pub panels: BTreeMap<String, Vec<String>>,
}

/// Solver settings of every run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solver {
    /// Relative tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtol: Option<f64>,
    /// Absolute tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atol: Option<f64>,
    /// Method name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
}
