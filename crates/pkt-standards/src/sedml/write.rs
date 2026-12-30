//! The SED-ML writer. A document read by [`super::read`] writes to one that reads back equal.

use super::*;
use crate::xml::Writer;
use crate::{invalid, unsupported, Error};

type Attrs = Vec<(&'static str, String)>;

fn base_attrs(b: &Base) -> Attrs {
    let mut a = Vec::new();
    for (k, v) in [("metaid", &b.metaid), ("id", &b.id), ("name", &b.name)] {
        if let Some(v) = v {
            a.push((k, v.clone()));
        }
    }
    a
}

/// Writes `tag` with `base` and `extra`; `body` writes the children, if `has` says there are any.
fn element(w: &mut Writer, tag: &str, base: &Base, extra: Attrs, has: bool, body: impl FnOnce(&mut Writer) -> Result<(), Error>) -> Result<(), Error> {
    let mut a = base_attrs(base);
    a.extend(extra);
    if !has && base.notes.is_none() && base.annotation.is_none() {
        w.empty(tag, &a);
        return Ok(());
    }
    w.open(tag, &a);
    for raw in [&base.notes, &base.annotation].into_iter().flatten() {
        w.raw(raw);
    }
    body(w)?;
    w.close();
    Ok(())
}

fn list<T>(w: &mut Writer, tag: &str, items: &[T], mut f: impl FnMut(&mut Writer, &T) -> Result<(), Error>) -> Result<(), Error> {
    if items.is_empty() {
        return Ok(());
    }
    w.open::<&str>(tag, &[]);
    for i in items {
        f(w, i)?;
    }
    w.close();
    Ok(())
}

fn num(x: f64) -> Result<String, Error> {
    if x.is_finite() {
        Ok(format!("{x:?}"))
    } else {
        Err(invalid(format!("{x} is not a finite number")))
    }
}

fn variable(w: &mut Writer, v: &Variable) -> Result<(), Error> {
    let mut a = Vec::new();
    for (k, x) in [("target", &v.target), ("symbol", &v.symbol), ("taskReference", &v.task), ("modelReference", &v.model)] {
        if let Some(x) = x {
            a.push((k, x.clone()));
        }
    }
    element(w, "variable", &v.base, a, false, |_| Ok(()))
}

fn parameter(w: &mut Writer, p: &Parameter) -> Result<(), Error> {
    element(w, "parameter", &p.base, vec![("value", num(p.value)?)], false, |_| Ok(()))
}

fn math_block(w: &mut Writer, variables: &[Variable], parameters: &[Parameter], math: &str) -> Result<(), Error> {
    list(w, "listOfVariables", variables, variable)?;
    list(w, "listOfParameters", parameters, parameter)?;
    w.raw(math);
    Ok(())
}

fn v4_only(version: u8, what: &str) -> Result<(), Error> {
    if version == 3 {
        return Err(unsupported(format!("{what} in Level 1 Version 3"), ""));
    }
    Ok(())
}

fn visual(v: &[(String, String)], version: u8) -> Result<Attrs, Error> {
    v.iter()
        .map(|(k, x)| {
            let k = ["order", "style", "yAxis", "type", "legend", "height", "width"]
                .into_iter()
                .find(|n| n == k)
                .ok_or_else(|| unsupported(format!("attribute '{k}'"), "plot"))?;
            v4_only(version, &format!("attribute '{k}'"))?;
            Ok((k, x.clone()))
        })
        .collect()
}

fn opt_bool(a: &mut Attrs, k: &'static str, v: Option<bool>) {
    if let Some(v) = v {
        a.push((k, v.to_string()));
    }
}

fn change(w: &mut Writer, c: &Change) -> Result<(), Error> {
    match c {
        Change::ChangeAttribute { base, target, new_value } => {
            element(w, "changeAttribute", base, vec![("target", target.clone()), ("newValue", new_value.clone())], false, |_| Ok(()))
        }
        Change::ComputeChange { base, target, variables, parameters, math } => {
            element(w, "computeChange", base, vec![("target", target.clone())], true, |w| math_block(w, variables, parameters, math))
        }
        Change::AddXml { base, target, xml } | Change::ChangeXml { base, target, xml } => {
            let tag = if matches!(c, Change::AddXml { .. }) { "addXML" } else { "changeXML" };
            element(w, tag, base, vec![("target", target.clone())], true, |w| {
                w.raw(&format!("<newXML>{xml}</newXML>"));
                Ok(())
            })
        }
        Change::RemoveXml { base, target } => element(w, "removeXML", base, vec![("target", target.clone())], false, |_| Ok(())),
    }
}

fn repeated(w: &mut Writer, points: &'static str, ranges: &[Range], changes: &[SetValue], subtasks: &[SubTask]) -> Result<(), Error> {
    list(w, "listOfRanges", ranges, |w, r| match r {
        Range::Uniform { base, start, end, steps, log } => {
            let a = vec![("start", num(*start)?), ("end", num(*end)?), (points, steps.to_string()), ("type", if *log { "log" } else { "linear" }.into())];
            element(w, "uniformRange", base, a, false, |_| Ok(()))
        }
        Range::Vector { base, values } => element(w, "vectorRange", base, Vec::new(), true, |w| {
            for v in values {
                w.leaf::<&str>("value", &[], &num(*v)?);
            }
            Ok(())
        }),
        Range::Functional { base, range, variables, parameters, math } => {
            element(w, "functionalRange", base, vec![("range", range.clone())], true, |w| math_block(w, variables, parameters, math))
        }
    })?;
    list(w, "listOfChanges", changes, |w, c| {
        let mut a = vec![("target", c.target.clone()), ("modelReference", c.model.clone())];
        if let Some(s) = &c.symbol {
            a.push(("symbol", s.clone()));
        }
        if let Some(r) = &c.range {
            a.push(("range", r.clone()));
        }
        element(w, "setValue", &c.base, a, true, |w| math_block(w, &c.variables, &c.parameters, &c.math))
    })?;
    list(w, "listOfSubTasks", subtasks, |w, s| {
        let mut a = vec![("task", s.task.clone())];
        if let Some(o) = s.order {
            a.push(("order", o.to_string()));
        }
        element(w, "subTask", &s.base, a, false, |_| Ok(()))
    })
}

fn output(w: &mut Writer, version: u8, o: &Output) -> Result<(), Error> {
    match o {
        Output::Report { base, datasets } => element(w, "report", base, Vec::new(), !datasets.is_empty(), |w| {
            list(w, "listOfDataSets", datasets, |w, d| {
                element(w, "dataSet", &d.base, vec![("label", d.label.clone()), ("dataReference", d.data.clone())], false, |_| Ok(()))
            })
        }),
        Output::Plot2D { base, curves, visual: v, axes } => {
            if !axes.is_empty() {
                v4_only(version, "plot axes")?;
            }
            element(w, "plot2D", base, visual(v, version)?, !curves.is_empty() || !axes.is_empty(), |w| {
                for a in axes {
                    w.raw(a);
                }
                list(w, "listOfCurves", curves, |w, c| {
                    let mut a = Vec::new();
                    opt_bool(&mut a, "logX", c.log_x);
                    opt_bool(&mut a, "logY", c.log_y);
                    a.push(("xDataReference", c.x.clone()));
                    let tag = if c.shaded_area {
                        v4_only(version, "shadedArea")?;
                        a.push(("yDataReferenceFrom", c.y.clone()));
                        a.push(("yDataReferenceTo", c.y_to.clone().unwrap_or_default()));
                        "shadedArea"
                    } else {
                        a.push(("yDataReference", c.y.clone()));
                        "curve"
                    };
                    a.extend(visual(&c.visual, version)?);
                    element(w, tag, &c.base, a, false, |_| Ok(()))
                })
            })
        }
        Output::Plot3D { base, surfaces, visual: v, axes } => {
            if !axes.is_empty() {
                v4_only(version, "plot axes")?;
            }
            element(w, "plot3D", base, visual(v, version)?, !surfaces.is_empty() || !axes.is_empty(), |w| {
                for a in axes {
                    w.raw(a);
                }
                list(w, "listOfSurfaces", surfaces, |w, s| {
                    let mut a = Vec::new();
                    opt_bool(&mut a, "logX", s.log_x);
                    opt_bool(&mut a, "logY", s.log_y);
                    opt_bool(&mut a, "logZ", s.log_z);
                    a.extend([("xDataReference", s.x.clone()), ("yDataReference", s.y.clone()), ("zDataReference", s.z.clone())]);
                    a.extend(visual(&s.visual, version)?);
                    element(w, "surface", &s.base, a, false, |_| Ok(()))
                })
            })
        }
    }
}

/// The text of `doc` in SED-ML Level 1 Version `version` (3 or 4), refusing what that version cannot say.
pub fn write(doc: &Document, version: u8) -> Result<String, Error> {
    if !(3..=4).contains(&version) {
        return Err(unsupported(format!("writing Level 1 Version {version} (3 and 4 are written)"), ""));
    }
    let points = if version == 3 { "numberOfPoints" } else { "numberOfSteps" };
    let mut w = Writer::new();
    let mut root: Vec<(String, String)> = vec![("xmlns".into(), namespace(version))];
    for (prefix, uri) in &doc.namespaces {
        if !prefix.is_empty() {
            root.push((format!("xmlns:{prefix}"), uri.clone()));
        }
    }
    root.push(("level".into(), "1".into()));
    root.push(("version".into(), version.to_string()));
    root.extend(base_attrs(&doc.base).into_iter().map(|(k, v)| (k.to_string(), v)));
    w.open("sedML", &root);
    for raw in [&doc.base.notes, &doc.base.annotation].into_iter().flatten() {
        w.raw(raw);
    }
    if let Some(s) = &doc.styles {
        v4_only(version, "listOfStyles")?;
        w.raw(s);
    }
    list(&mut w, "listOfModels", &doc.models, |w, m| {
        let mut a = Vec::new();
        if let Some(l) = &m.language {
            a.push(("language", l.clone()));
        }
        a.push(("source", m.source.clone()));
        element(w, "model", &m.base, a, !m.changes.is_empty(), |w| list(w, "listOfChanges", &m.changes, change))
    })?;
    list(&mut w, "listOfSimulations", &doc.simulations, |w, s| {
        let (tag, a) = match &s.kind {
            SimulationKind::UniformTimeCourse { initial_time, output_start_time, output_end_time, steps } => (
                "uniformTimeCourse",
                vec![
                    ("initialTime", num(*initial_time)?),
                    ("outputStartTime", num(*output_start_time)?),
                    ("outputEndTime", num(*output_end_time)?),
                    (points, steps.to_string()),
                ],
            ),
            SimulationKind::OneStep { step } => ("oneStep", vec![("step", num(*step)?)]),
            SimulationKind::SteadyState => ("steadyState", Vec::new()),
        };
        element(w, tag, &s.base, a, true, |w| {
            let al = &s.algorithm;
            element(w, "algorithm", &al.base, vec![("kisaoID", al.kisao.clone())], !al.parameters.is_empty(), |w| {
                list(w, "listOfAlgorithmParameters", &al.parameters, |w, p| {
                    element(w, "algorithmParameter", &p.base, vec![("kisaoID", p.kisao.clone()), ("value", p.value.clone())], false, |_| Ok(()))
                })
            })
        })
    })?;
    list(&mut w, "listOfTasks", &doc.tasks, |w, t| match t {
        Task::Task { base, model, simulation } => {
            element(w, "task", base, vec![("modelReference", model.clone()), ("simulationReference", simulation.clone())], false, |_| Ok(()))
        }
        Task::RepeatedTask { base, range, reset_model, concatenate, ranges, changes, subtasks } => {
            let mut a = vec![("range", range.clone()), ("resetModel", reset_model.to_string())];
            if let Some(c) = concatenate {
                v4_only(version, "attribute 'concatenate'")?;
                a.push(("concatenate", c.to_string()));
            }
            element(w, "repeatedTask", base, a, true, |w| repeated(w, points, ranges, changes, subtasks))
        }
    })?;
    list(&mut w, "listOfDataGenerators", &doc.data_generators, |w, g| {
        element(w, "dataGenerator", &g.base, Vec::new(), true, |w| math_block(w, &g.variables, &g.parameters, &g.math))
    })?;
    list(&mut w, "listOfOutputs", &doc.outputs, |w, o| output(w, version, o))?;
    w.close();
    Ok(w.finish())
}
