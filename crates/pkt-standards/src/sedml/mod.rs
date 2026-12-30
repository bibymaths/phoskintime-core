//! SED-ML Level 1 Version 3 and 4: the document, its reader and its writer.
//!
//! Covered: models with `changeAttribute`, `computeChange`, `addXML`, `changeXML`, `removeXML`; `uniformTimeCourse`,
//! `oneStep`, `steadyState`; `task` and `repeatedTask` (uniform, vector and functional ranges, `setValue`, nested);
//! data generators (MathML); `report`, `plot2D`, `plot3D`. Level 1 Version 4's styles, axes and legends are kept as
//! written (nothing is drawn here). Refused by name: data descriptions, parameter estimation tasks, analyses, figures,
//! data ranges, dimension reductions in variables and every element or attribute not listed.
//!
//! `notes`, `annotation`, styles, axes and new XML are kept as the text of the document.

mod read;
mod write;

pub use read::read;
pub use write::write;

use serde::{Deserialize, Serialize};

/// The attributes and children every SED-ML element may have.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Base {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metaid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub level: u8,
    pub version: u8,
    /// The namespace declarations of the root besides SED-ML's own (the prefixes of XPath targets).
    #[serde(default)]
    pub namespaces: Vec<(String, String)>,
    #[serde(flatten)]
    pub base: Base,
    /// `listOfStyles` (Version 4), as text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub styles: Option<String>,
    #[serde(default)]
    pub models: Vec<Model>,
    #[serde(default)]
    pub simulations: Vec<Simulation>,
    #[serde(default)]
    pub tasks: Vec<Task>,
    #[serde(default)]
    pub data_generators: Vec<DataGenerator>,
    #[serde(default)]
    pub outputs: Vec<Output>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    #[serde(flatten)]
    pub base: Base,
    pub language: Option<String>,
    pub source: String,
    #[serde(default)]
    pub changes: Vec<Change>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Variable {
    #[serde(flatten)]
    pub base: Base,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Parameter {
    #[serde(flatten)]
    pub base: Base,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Change {
    ChangeAttribute {
        #[serde(flatten)]
        base: Base,
        target: String,
        new_value: String,
    },
    ComputeChange {
        #[serde(flatten)]
        base: Base,
        target: String,
        #[serde(default)]
        variables: Vec<Variable>,
        #[serde(default)]
        parameters: Vec<Parameter>,
        math: String,
    },
    AddXml {
        #[serde(flatten)]
        base: Base,
        target: String,
        xml: String,
    },
    ChangeXml {
        #[serde(flatten)]
        base: Base,
        target: String,
        xml: String,
    },
    RemoveXml {
        #[serde(flatten)]
        base: Base,
        target: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlgorithmParameter {
    #[serde(flatten)]
    pub base: Base,
    pub kisao: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Algorithm {
    #[serde(flatten)]
    pub base: Base,
    pub kisao: String,
    #[serde(default)]
    pub parameters: Vec<AlgorithmParameter>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum SimulationKind {
    UniformTimeCourse { initial_time: f64, output_start_time: f64, output_end_time: f64, steps: u64 },
    OneStep { step: f64 },
    SteadyState,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Simulation {
    #[serde(flatten)]
    pub base: Base,
    pub algorithm: Algorithm,
    #[serde(flatten)]
    pub kind: SimulationKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Range {
    Uniform {
        #[serde(flatten)]
        base: Base,
        start: f64,
        end: f64,
        steps: u64,
        log: bool,
    },
    Vector {
        #[serde(flatten)]
        base: Base,
        values: Vec<f64>,
    },
    Functional {
        #[serde(flatten)]
        base: Base,
        range: String,
        #[serde(default)]
        variables: Vec<Variable>,
        #[serde(default)]
        parameters: Vec<Parameter>,
        math: String,
    },
}

impl Range {
    pub fn id(&self) -> &str {
        let (Range::Uniform { base, .. } | Range::Vector { base, .. } | Range::Functional { base, .. }) = self;
        base.id.as_deref().unwrap_or("")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SetValue {
    #[serde(flatten)]
    pub base: Base,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<String>,
    #[serde(default)]
    pub variables: Vec<Variable>,
    #[serde(default)]
    pub parameters: Vec<Parameter>,
    pub math: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubTask {
    #[serde(flatten)]
    pub base: Base,
    pub task: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Task {
    Task {
        #[serde(flatten)]
        base: Base,
        model: String,
        simulation: String,
    },
    RepeatedTask {
        #[serde(flatten)]
        base: Base,
        range: String,
        reset_model: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concatenate: Option<bool>,
        #[serde(default)]
        ranges: Vec<Range>,
        #[serde(default)]
        changes: Vec<SetValue>,
        subtasks: Vec<SubTask>,
    },
}

impl Task {
    pub fn base(&self) -> &Base {
        let (Task::Task { base, .. } | Task::RepeatedTask { base, .. }) = self;
        base
    }

    pub fn id(&self) -> &str {
        self.base().id.as_deref().unwrap_or("")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataGenerator {
    #[serde(flatten)]
    pub base: Base,
    #[serde(default)]
    pub variables: Vec<Variable>,
    #[serde(default)]
    pub parameters: Vec<Parameter>,
    pub math: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataSet {
    #[serde(flatten)]
    pub base: Base,
    pub label: String,
    pub data: String,
}

/// A curve or (Version 4) a shaded area.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Curve {
    #[serde(flatten)]
    pub base: Base,
    pub shaded_area: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_x: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_y: Option<bool>,
    pub x: String,
    /// The curve's data; for a shaded area its lower bound.
    pub y: String,
    /// The upper bound of a shaded area.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_to: Option<String>,
    /// Version 4: `order`, `style`, `yAxis`, `type`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visual: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Surface {
    #[serde(flatten)]
    pub base: Base,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_x: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_y: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z: Option<bool>,
    pub x: String,
    pub y: String,
    pub z: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visual: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Output {
    Report {
        #[serde(flatten)]
        base: Base,
        datasets: Vec<DataSet>,
    },
    Plot2D {
        #[serde(flatten)]
        base: Base,
        curves: Vec<Curve>,
        /// Version 4: `height`, `width`, `legend`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        visual: Vec<(String, String)>,
        /// Version 4: `xAxis`, `yAxis`, `rightYAxis`, as text.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        axes: Vec<String>,
    },
    Plot3D {
        #[serde(flatten)]
        base: Base,
        surfaces: Vec<Surface>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        visual: Vec<(String, String)>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        axes: Vec<String>,
    },
}

impl Output {
    pub fn base(&self) -> &Base {
        let (Output::Report { base, .. } | Output::Plot2D { base, .. } | Output::Plot3D { base, .. }) = self;
        base
    }
}

/// The namespace of a level and version.
pub(crate) fn namespace(version: u8) -> String {
    format!("http://sed-ml.org/sed-ml/level1/version{version}")
}
