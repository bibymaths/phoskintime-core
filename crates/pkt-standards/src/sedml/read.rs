//! The SED-ML reader: strict, every element and attribute it does not know is refused by name.

use roxmltree::Node;

use super::*;
use crate::{invalid, unsupported, xml, Error};

const XSI: &str = "http://www.w3.org/2001/XMLSchema-instance";
const XMLNS_XML: &str = "http://www.w3.org/XML/1998/namespace";
const MATHML: &str = "http://www.w3.org/1998/Math/MathML";

struct Reader<'a> {
    text: &'a str,
    namespace: String,
    version: u8,
}

fn at(n: Node) -> String {
    match n.attribute("id") {
        Some(id) => format!("<{}> {id}", n.tag_name().name()),
        None => format!("<{}>", n.tag_name().name()),
    }
}

fn need<'a>(n: Node<'a, '_>, k: &str) -> Result<&'a str, Error> {
    n.attribute(k).ok_or_else(|| invalid(format!("{}: missing attribute '{k}'", at(n))))
}

fn number(n: Node, k: &str) -> Result<f64, Error> {
    let v = need(n, k)?;
    match v.trim().parse::<f64>() {
        Ok(x) if x.is_finite() => Ok(x),
        _ => Err(invalid(format!("{}: {k}='{v}' is not a finite number", at(n)))),
    }
}

fn whole(n: Node, k: &str) -> Result<u64, Error> {
    let v = need(n, k)?;
    v.trim().parse::<u64>().map_err(|_| invalid(format!("{}: {k}='{v}' is not a whole number", at(n))))
}

fn boolean(n: Node, k: &str) -> Result<Option<bool>, Error> {
    match n.attribute(k).map(str::trim) {
        None => Ok(None),
        Some("true" | "1") => Ok(Some(true)),
        Some("false" | "0") => Ok(Some(false)),
        Some(o) => Err(invalid(format!("{}: {k}='{o}' is not a boolean", at(n)))),
    }
}

impl Reader<'_> {
    fn raw(&self, n: Node) -> String {
        self.text[n.range()].to_string()
    }

    /// The element's attributes are among `attrs` and the common ones; children outside `children` are refused.
    fn check(&self, n: Node, attrs: &[&str], children: &[&str]) -> Result<(), Error> {
        for a in n.attributes() {
            match a.namespace() {
                Some(XSI | XMLNS_XML) => continue,
                None if ["metaid", "id", "name"].contains(&a.name()) || attrs.contains(&a.name()) => continue,
                _ => return Err(unsupported(format!("attribute '{}' on <{}>", a.name(), n.tag_name().name()), at(n))),
            }
        }
        for c in n.children().filter(|c| c.is_element()) {
            let name = c.tag_name().name();
            let math = name == "math" && c.tag_name().namespace() == Some(MATHML) && children.contains(&"math");
            let ours = c.tag_name().namespace() == Some(&self.namespace)
                && (children.contains(&name) || name == "notes" || name == "annotation");
            if !(math || ours) {
                return Err(unsupported(format!("element <{name}> in <{}>", n.tag_name().name()), at(n)));
            }
        }
        let has_text = n.children().any(|c| c.is_text() && !c.text().unwrap_or("").trim().is_empty());
        if has_text && !["notes", "annotation", "value", "newXML"].contains(&n.tag_name().name()) {
            return Err(unsupported(format!("text in <{}>", n.tag_name().name()), at(n)));
        }
        Ok(())
    }

    fn base(&self, n: Node) -> Base {
        let child = |name| n.children().find(|c| c.tag_name().name() == name && c.is_element()).map(|c| self.raw(c));
        Base {
            metaid: n.attribute("metaid").map(String::from),
            id: n.attribute("id").map(String::from),
            name: n.attribute("name").map(String::from),
            notes: child("notes"),
            annotation: child("annotation"),
        }
    }

    fn child<'b, 'i>(&self, n: Node<'b, 'i>, name: &str) -> Result<Option<Node<'b, 'i>>, Error> {
        let mut it = n.children().filter(|c| c.is_element() && c.tag_name().name() == name);
        let first = it.next();
        if it.next().is_some() {
            return Err(invalid(format!("{}: two <{name}>", at(n))));
        }
        Ok(first)
    }

    /// The items of the list `list` under `n`, each of a name in `items`.
    fn list<'b, 'i>(&self, n: Node<'b, 'i>, list: &str, items: &[&str]) -> Result<Vec<Node<'b, 'i>>, Error> {
        let Some(l) = self.child(n, list)? else { return Ok(Vec::new()) };
        self.check(l, &[], items)?;
        Ok(l.children().filter(|c| c.is_element() && items.contains(&c.tag_name().name())).collect())
    }

    /// The `<math>` of `n` as a fragment that stands on its own: the namespaces in scope declared on the element.
    fn math(&self, n: Node) -> Result<String, Error> {
        let m = self.child(n, "math")?.ok_or_else(|| invalid(format!("{}: no <math>", at(n))))?;
        let mut text = self.raw(m);
        let name_end = text.find(|c: char| c.is_whitespace() || c == '>' || c == '/').unwrap_or(text.len());
        let tag = text[..xml::tag_end(&text, 0)].to_string();
        for ns in m.namespaces() {
            let attribute = match ns.name() {
                Some("xml") => continue,
                Some(p) => format!("xmlns:{p}"),
                None => "xmlns".into(),
            };
            if !tag.split_whitespace().any(|w| w.split('=').next() == Some(&attribute)) {
                text.insert_str(name_end, &format!(" {attribute}=\"{}\"", xml::escape(ns.uri())));
            }
        }
        Ok(text)
    }

    fn variable(&self, n: Node) -> Result<Variable, Error> {
        self.check(n, &["target", "symbol", "taskReference", "modelReference"], &[])?;
        Ok(Variable {
            base: self.base(n),
            target: n.attribute("target").map(String::from),
            symbol: n.attribute("symbol").map(String::from),
            task: n.attribute("taskReference").map(String::from),
            model: n.attribute("modelReference").map(String::from),
        })
    }

    fn variables(&self, n: Node) -> Result<Vec<Variable>, Error> {
        self.list(n, "listOfVariables", &["variable"])?.into_iter().map(|v| self.variable(v)).collect()
    }

    fn parameters(&self, n: Node) -> Result<Vec<Parameter>, Error> {
        self.list(n, "listOfParameters", &["parameter"])?
            .into_iter()
            .map(|p| {
                self.check(p, &["value"], &[])?;
                Ok(Parameter { base: self.base(p), value: number(p, "value")? })
            })
            .collect()
    }

    /// The content of the `<newXML>` of a change.
    fn new_xml(&self, n: Node) -> Result<String, Error> {
        let x = self.child(n, "newXML")?.ok_or_else(|| invalid(format!("{}: no <newXML>", at(n))))?;
        let text = self.raw(x);
        let start = xml::tag_end(&text, 0);
        let end = text.rfind("</").unwrap_or(start);
        Ok(if start > end { String::new() } else { text[start..end].to_string() })
    }

    fn change(&self, n: Node) -> Result<Change, Error> {
        let kind = n.tag_name().name();
        let target = need(n, "target")?.to_string();
        let base = self.base(n);
        Ok(match kind {
            "changeAttribute" => {
                self.check(n, &["target", "newValue"], &[])?;
                Change::ChangeAttribute { base, target, new_value: need(n, "newValue")?.to_string() }
            }
            "computeChange" => {
                self.check(n, &["target"], &["listOfVariables", "listOfParameters", "math"])?;
                Change::ComputeChange { base, target, variables: self.variables(n)?, parameters: self.parameters(n)?, math: self.math(n)? }
            }
            "addXML" => {
                self.check(n, &["target"], &["newXML"])?;
                Change::AddXml { base, target, xml: self.new_xml(n)? }
            }
            "changeXML" => {
                self.check(n, &["target"], &["newXML"])?;
                Change::ChangeXml { base, target, xml: self.new_xml(n)? }
            }
            _ => {
                self.check(n, &["target"], &[])?;
                Change::RemoveXml { base, target }
            }
        })
    }

    fn model(&self, n: Node) -> Result<Model, Error> {
        self.check(n, &["language", "source"], &["listOfChanges"])?;
        let kinds = ["changeAttribute", "computeChange", "addXML", "changeXML", "removeXML"];
        Ok(Model {
            base: self.base(n),
            language: n.attribute("language").map(String::from),
            source: need(n, "source")?.to_string(),
            changes: self.list(n, "listOfChanges", &kinds)?.into_iter().map(|c| self.change(c)).collect::<Result<_, _>>()?,
        })
    }

    fn algorithm(&self, sim: Node) -> Result<Algorithm, Error> {
        let n = self.child(sim, "algorithm")?.ok_or_else(|| invalid(format!("{}: no <algorithm>", at(sim))))?;
        self.check(n, &["kisaoID"], &["listOfAlgorithmParameters"])?;
        let parameters = self
            .list(n, "listOfAlgorithmParameters", &["algorithmParameter"])?
            .into_iter()
            .map(|p| {
                self.check(p, &["kisaoID", "value"], &[])?;
                Ok(AlgorithmParameter { base: self.base(p), kisao: need(p, "kisaoID")?.into(), value: need(p, "value")?.into() })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Algorithm { base: self.base(n), kisao: need(n, "kisaoID")?.into(), parameters })
    }

    /// Level 1 Version 3 counts `numberOfPoints`, Version 4 `numberOfSteps`: the intervals in both. A Version 4
    /// document with Version 3's name (the specification's examples) is read as libSEDML reads it.
    fn points(&self, n: Node) -> &'static str {
        if self.version == 3 || !n.has_attribute("numberOfSteps") && n.has_attribute("numberOfPoints") {
            "numberOfPoints"
        } else {
            "numberOfSteps"
        }
    }

    fn simulation(&self, n: Node) -> Result<Simulation, Error> {
        let kind = match n.tag_name().name() {
            "uniformTimeCourse" => {
                let points = self.points(n);
                self.check(n, &["initialTime", "outputStartTime", "outputEndTime", points], &["algorithm"])?;
                SimulationKind::UniformTimeCourse {
                    initial_time: number(n, "initialTime")?,
                    output_start_time: number(n, "outputStartTime")?,
                    output_end_time: number(n, "outputEndTime")?,
                    steps: whole(n, points)?,
                }
            }
            "oneStep" => {
                self.check(n, &["step"], &["algorithm"])?;
                SimulationKind::OneStep { step: number(n, "step")? }
            }
            _ => {
                self.check(n, &[], &["algorithm"])?;
                SimulationKind::SteadyState
            }
        };
        Ok(Simulation { base: self.base(n), algorithm: self.algorithm(n)?, kind })
    }

    fn range(&self, n: Node) -> Result<Range, Error> {
        Ok(match n.tag_name().name() {
            "uniformRange" => {
                let points = self.points(n);
                self.check(n, &["start", "end", points, "type"], &[])?;
                let log = match n.attribute("type") {
                    None | Some("linear") => false,
                    Some("log") => true,
                    Some(o) => return Err(unsupported(format!("uniformRange type '{o}'"), at(n))),
                };
                Range::Uniform { base: self.base(n), start: number(n, "start")?, end: number(n, "end")?, steps: whole(n, points)?, log }
            }
            "vectorRange" => {
                self.check(n, &[], &["value"])?;
                let values = n
                    .children()
                    .filter(|c| c.is_element() && c.tag_name().name() == "value")
                    .map(|v| {
                        let t = v.text().unwrap_or("").trim();
                        t.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| invalid(format!("{}: value '{t}'", at(n))))
                    })
                    .collect::<Result<_, _>>()?;
                Range::Vector { base: self.base(n), values }
            }
            _ => {
                self.check(n, &["range"], &["listOfVariables", "listOfParameters", "math"])?;
                Range::Functional {
                    base: self.base(n),
                    range: need(n, "range")?.into(),
                    variables: self.variables(n)?,
                    parameters: self.parameters(n)?,
                    math: self.math(n)?,
                }
            }
        })
    }

    fn set_value(&self, n: Node) -> Result<SetValue, Error> {
        self.check(n, &["target", "symbol", "modelReference", "range"], &["listOfVariables", "listOfParameters", "math"])?;
        Ok(SetValue {
            base: self.base(n),
            target: need(n, "target")?.into(),
            symbol: n.attribute("symbol").map(String::from),
            model: need(n, "modelReference")?.into(),
            range: n.attribute("range").map(String::from),
            variables: self.variables(n)?,
            parameters: self.parameters(n)?,
            math: self.math(n)?,
        })
    }

    fn task(&self, n: Node) -> Result<Task, Error> {
        if n.tag_name().name() == "task" {
            self.check(n, &["modelReference", "simulationReference"], &[])?;
            return Ok(Task::Task { base: self.base(n), model: need(n, "modelReference")?.into(), simulation: need(n, "simulationReference")?.into() });
        }
        let attrs: &[&str] = if self.version == 4 { &["range", "resetModel", "concatenate"] } else { &["range", "resetModel"] };
        self.check(n, attrs, &["listOfRanges", "listOfChanges", "listOfSubTasks"])?;
        let ranges = self
            .list(n, "listOfRanges", &["uniformRange", "vectorRange", "functionalRange"])?
            .into_iter()
            .map(|r| self.range(r))
            .collect::<Result<_, _>>()?;
        let changes = self.list(n, "listOfChanges", &["setValue"])?.into_iter().map(|c| self.set_value(c)).collect::<Result<_, _>>()?;
        let subtasks = self
            .list(n, "listOfSubTasks", &["subTask"])?
            .into_iter()
            .map(|s| {
                self.check(s, &["task", "order"], &[])?;
                let order = s.attribute("order").map(|o| o.trim().parse().map_err(|_| invalid(format!("{}: order '{o}'", at(s))))).transpose()?;
                Ok(SubTask { base: self.base(s), task: need(s, "task")?.into(), order })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Task::RepeatedTask {
            base: self.base(n),
            range: need(n, "range")?.into(),
            reset_model: boolean(n, "resetModel")?.ok_or_else(|| invalid(format!("{}: missing attribute 'resetModel'", at(n))))?,
            concatenate: boolean(n, "concatenate")?,
            ranges,
            changes,
            subtasks,
        })
    }

    fn data_generator(&self, n: Node) -> Result<DataGenerator, Error> {
        self.check(n, &[], &["listOfVariables", "listOfParameters", "math"])?;
        Ok(DataGenerator { base: self.base(n), variables: self.variables(n)?, parameters: self.parameters(n)?, math: self.math(n)? })
    }

    fn visual(&self, n: Node, keys: &[&str]) -> Vec<(String, String)> {
        keys.iter().filter_map(|k| n.attribute(*k).map(|v| (k.to_string(), v.to_string()))).collect()
    }

    fn curve(&self, c: Node) -> Result<Curve, Error> {
        let area = c.tag_name().name() == "shadedArea";
        let extra: &[&str] = if self.version == 4 { &["order", "style", "yAxis", "type"] } else { &[] };
        let data: &[&str] = if area { &["xDataReference", "yDataReferenceFrom", "yDataReferenceTo"] } else { &["xDataReference", "yDataReference"] };
        let attrs = [data, &["logX", "logY"], extra].concat();
        self.check(c, &attrs, &[])?;
        Ok(Curve {
            base: self.base(c),
            shaded_area: area,
            log_x: boolean(c, "logX")?,
            log_y: boolean(c, "logY")?,
            x: need(c, "xDataReference")?.into(),
            y: need(c, data[1])?.into(),
            y_to: if area { Some(need(c, data[2])?.into()) } else { None },
            visual: self.visual(c, extra),
        })
    }

    fn surface(&self, s: Node) -> Result<Surface, Error> {
        let extra: &[&str] = if self.version == 4 { &["order", "style", "type"] } else { &[] };
        let attrs = [&["logX", "logY", "logZ", "xDataReference", "yDataReference", "zDataReference"], extra].concat();
        self.check(s, &attrs, &[])?;
        Ok(Surface {
            base: self.base(s),
            log_x: boolean(s, "logX")?,
            log_y: boolean(s, "logY")?,
            log_z: boolean(s, "logZ")?,
            x: need(s, "xDataReference")?.into(),
            y: need(s, "yDataReference")?.into(),
            z: need(s, "zDataReference")?.into(),
            visual: self.visual(s, extra),
        })
    }

    fn output(&self, n: Node) -> Result<Output, Error> {
        let v4 = self.version == 4;
        let kind = n.tag_name().name();
        if kind == "report" {
            self.check(n, &[], &["listOfDataSets"])?;
            let datasets = self
                .list(n, "listOfDataSets", &["dataSet"])?
                .into_iter()
                .map(|d| {
                    self.check(d, &["label", "dataReference"], &[])?;
                    Ok(DataSet { base: self.base(d), label: need(d, "label")?.into(), data: need(d, "dataReference")?.into() })
                })
                .collect::<Result<_, Error>>()?;
            return Ok(Output::Report { base: self.base(n), datasets });
        }
        let three = kind == "plot3D";
        let lists: &[&str] = match (three, v4) {
            (false, false) => &["listOfCurves"],
            (false, true) => &["listOfCurves", "xAxis", "yAxis", "rightYAxis"],
            (true, false) => &["listOfSurfaces"],
            (true, true) => &["listOfSurfaces", "xAxis", "yAxis", "zAxis"],
        };
        let plot_attrs: &[&str] = if v4 { &["legend", "height", "width"] } else { &[] };
        self.check(n, plot_attrs, lists)?;
        let axes = n.children().filter(|c| c.is_element() && c.tag_name().name().ends_with("Axis")).map(|c| self.raw(c)).collect();
        let visual = self.visual(n, plot_attrs);
        let base = self.base(n);
        if three {
            let surfaces = self.list(n, "listOfSurfaces", &["surface"])?.into_iter().map(|s| self.surface(s)).collect::<Result<_, _>>()?;
            return Ok(Output::Plot3D { base, surfaces, visual, axes });
        }
        let items: &[&str] = if v4 { &["curve", "shadedArea"] } else { &["curve"] };
        let curves = self.list(n, "listOfCurves", items)?.into_iter().map(|c| self.curve(c)).collect::<Result<_, _>>()?;
        Ok(Output::Plot2D { base, curves, visual, axes })
    }
}

/// Read a SED-ML Level 1 Version 3 or 4 document.
pub fn read(text: &str) -> Result<Document, Error> {
    let doc = xml::parse(text)?;
    let root = doc.root_element();
    if root.tag_name().name() != "sedML" {
        return Err(invalid("not a SED-ML document (the root is not <sedML>)"));
    }
    let level = need(root, "level")?.trim();
    let version = need(root, "version")?.trim();
    let version: u8 = match (level, version) {
        ("1", "3") => 3,
        ("1", "4") => 4,
        _ => return Err(unsupported(format!("SED-ML Level {level} Version {version} (Level 1 Version 3 and 4 are read)"), "")),
    };
    let ns = namespace(version);
    if root.tag_name().namespace() != Some(&ns) {
        return Err(invalid(format!("the namespace of <sedML> is not {ns}")));
    }
    let r = Reader { text, namespace: ns.clone(), version };
    let mut children = vec!["listOfModels", "listOfSimulations", "listOfTasks", "listOfDataGenerators", "listOfOutputs"];
    if version == 4 {
        children.push("listOfStyles");
    }
    r.check(root, &["level", "version"], &children)?;
    let namespaces = root
        .namespaces()
        .filter(|n| n.uri() != ns && n.uri() != XMLNS_XML)
        .map(|n| (n.name().unwrap_or("").to_string(), n.uri().to_string()))
        .collect();
    let styles = r.child(root, "listOfStyles")?.map(|s| r.raw(s));
    let models = r.list(root, "listOfModels", &["model"])?.into_iter().map(|n| r.model(n)).collect::<Result<_, _>>()?;
    let simulations = r
        .list(root, "listOfSimulations", &["uniformTimeCourse", "oneStep", "steadyState"])?
        .into_iter()
        .map(|n| r.simulation(n))
        .collect::<Result<_, _>>()?;
    let tasks = r.list(root, "listOfTasks", &["task", "repeatedTask"])?.into_iter().map(|n| r.task(n)).collect::<Result<_, _>>()?;
    let data_generators = r
        .list(root, "listOfDataGenerators", &["dataGenerator"])?
        .into_iter()
        .map(|n| r.data_generator(n))
        .collect::<Result<_, _>>()?;
    let outputs = r
        .list(root, "listOfOutputs", &["report", "plot2D", "plot3D"])?
        .into_iter()
        .map(|n| r.output(n))
        .collect::<Result<_, _>>()?;
    let out = Document { level: 1, version, namespaces, base: r.base(root), styles, models, simulations, tasks, data_generators, outputs };
    ids_unique(&out)?;
    Ok(out)
}

/// The ids of models, simulations, tasks, data generators and outputs are present and differ.
fn ids_unique(d: &Document) -> Result<(), Error> {
    let mut seen = std::collections::HashSet::new();
    let bases = d
        .models
        .iter()
        .map(|m| &m.base)
        .chain(d.simulations.iter().map(|s| &s.base))
        .chain(d.tasks.iter().map(Task::base))
        .chain(d.data_generators.iter().map(|g| &g.base))
        .chain(d.outputs.iter().map(Output::base));
    for b in bases {
        let id = b.id.as_deref().ok_or_else(|| invalid("a model, simulation, task, data generator or output without id"))?;
        if !seen.insert(id) {
            return Err(invalid(format!("the id '{id}' is used twice")));
        }
    }
    Ok(())
}
