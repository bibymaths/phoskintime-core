//! The engine of one SED-ML document: models, tasks, data generators, tables.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use pktcore::steady::RestLimits;
use pktcore::{Compiled, Model, SimOptions};

use super::edit::{self, Edit};
use super::math::{Math, Value};
use super::{algorithm, Column, Curve, Options, Source, Table};
use crate::sedml::{self, Document, Output, Range, SetValue, SimulationKind, Task, Variable};
use crate::{invalid, unsupported, Error};

const TIME: &str = "urn:sedml:symbol:time";
/// The most values one task may record, and the most runs of a repeated task's subtasks.
const MAX_POINTS: usize = 20_000_000;

/// A model text compiled.
struct Prepared {
    xml: String,
    model: Model,
    compiled: Compiled,
}

impl Prepared {
    fn new(xml: String) -> Result<Prepared, Error> {
        let json = pkt_sbml::json::dumps(&pkt_sbml::from_sbml(&xml)?);
        let model = Model::from_json(&json)?;
        let compiled = Compiled::new(&model)?;
        Ok(Prepared { xml, model, compiled })
    }

    fn register(&self, id: &str) -> Result<u32, Error> {
        self.compiled.reg_of(id).ok_or_else(|| unsupported(format!("variable '{id}' (not a value of the compiled model)"), "variable"))
    }

    /// Values of this model are given by a rule, not by its attributes.
    fn computed(&self, id: &str) -> bool {
        self.model.initial_assignments.iter().chain(&self.model.assignments).any(|a| a.target == id)
    }
}

/// Where a model stands between the runs of a task.
#[derive(Clone, Default)]
struct State {
    /// `setValue` changes, one per target.
    overrides: Vec<(String, f64)>,
    /// The states at the end of the last run.
    y: Option<HashMap<String, f64>>,
    time: f64,
}

type Context = HashMap<String, State>;

/// What a task recorded: per variable its values, and the points of every run.
#[derive(Default)]
struct Data {
    traces: HashMap<String, Vec<f64>>,
    runs: Vec<usize>,
}

/// A variable a task records: its key (the target, or time) and the variable.
type Wanted = Vec<(String, Variable)>;

pub(super) struct Engine<'a> {
    doc: &'a Document,
    source: Source<'a>,
    options: &'a Options,
    namespaces: HashMap<String, String>,
    bases: HashMap<String, Rc<String>>,
    prepared: HashMap<(String, Vec<(String, u64)>), Rc<Prepared>>,
    data: HashMap<String, Result<Rc<Data>, Error>>,
    runs: usize,
}

fn key(v: &Variable) -> Result<String, Error> {
    match (&v.target, v.symbol.as_deref()) {
        (Some(t), None) => Ok(t.clone()),
        (None, Some(TIME)) => Ok(TIME.into()),
        (None, Some(other)) => Err(unsupported(format!("symbol '{other}'"), "variable")),
        _ => Err(invalid("a variable needs a target or a symbol, not both")),
    }
}

fn id_of(b: &sedml::Base) -> &str {
    b.id.as_deref().unwrap_or("")
}

impl<'a> Engine<'a> {
    pub fn new(doc: &'a Document, source: Source<'a>, options: &'a Options) -> Result<Engine<'a>, Error> {
        let namespaces = doc.namespaces.iter().cloned().collect();
        let engine = Engine { doc, source, options, namespaces, bases: HashMap::new(), prepared: HashMap::new(), data: HashMap::new(), runs: 0 };
        if !options.keep_going {
            // every algorithm a task names, before anything runs
            for t in &doc.tasks {
                if let Task::Task { simulation, .. } = t {
                    let sim = engine.simulation(simulation)?;
                    match sim.kind {
                        SimulationKind::SteadyState => drop(algorithm::steady(&sim.algorithm, options)?),
                        _ => drop(algorithm::time_course(&sim.algorithm, options)?),
                    }
                }
            }
        }
        Ok(engine)
    }

    fn simulation(&self, id: &str) -> Result<&'a sedml::Simulation, Error> {
        self.doc.simulations.iter().find(|s| id_of(&s.base) == id).ok_or_else(|| invalid(format!("no simulation '{id}'")))
    }

    fn task(&self, id: &str) -> Result<&'a Task, Error> {
        self.doc.tasks.iter().find(|t| t.id() == id).ok_or_else(|| invalid(format!("no task '{id}'")))
    }

    /// The text of the model `id` with its changes.
    fn base(&mut self, id: &str, stack: &mut Vec<String>) -> Result<Rc<String>, Error> {
        if let Some(x) = self.bases.get(id) {
            return Ok(x.clone());
        }
        if stack.iter().any(|s| s == id) {
            return Err(invalid(format!("model '{id}' is built from itself")));
        }
        let doc = self.doc;
        let model = doc.models.iter().find(|m| id_of(&m.base) == id).ok_or_else(|| invalid(format!("no model '{id}'")))?;
        if let Some(l) = model.language.as_deref() {
            if l != "urn:sedml:language:sbml" && !l.starts_with("urn:sedml:language:sbml.") {
                return Err(unsupported(format!("model language '{l}' (SBML is run)"), format!("model {id}")));
            }
        }
        stack.push(id.to_string());
        let source = model.source.as_str();
        let reference = source.strip_prefix('#').unwrap_or(source);
        let mut xml = if doc.models.iter().any(|m| id_of(&m.base) == reference) {
            self.base(reference, stack)?.to_string()
        } else if source.starts_with("urn:") || source.contains("://") {
            return Err(unsupported(format!("model source '{source}' (nothing is fetched)"), format!("model {id}")));
        } else {
            self.source.read(source)?
        };
        for change in &model.changes {
            use sedml::Change as C;
            let ns = &self.namespaces;
            xml = match change {
                C::ChangeAttribute { target, new_value, .. } => edit::apply(&xml, target, ns, &Edit::Attribute(new_value), None, None)?,
                C::AddXml { target, xml: new, .. } => edit::apply(&xml, target, ns, &Edit::Add(new), None, None)?,
                C::ChangeXml { target, xml: new, .. } => edit::apply(&xml, target, ns, &Edit::Replace(new), None, None)?,
                C::RemoveXml { target, .. } => edit::apply(&xml, target, ns, &Edit::Remove, None, None)?,
                C::ComputeChange { target, variables, parameters, math, .. } => {
                    let mut symbols: HashMap<String, Value> =
                        parameters.iter().map(|p| (id_of(&p.base).to_string(), Value::Scalar(p.value))).collect();
                    for v in variables {
                        let text = match v.model.as_deref() {
                            Some(m) if m != id => self.base(m, stack)?.to_string(),
                            _ => xml.clone(),
                        };
                        let value = self.value_in(&Prepared::new(text)?, &State::default(), v)?;
                        symbols.insert(id_of(&v.base).to_string(), Value::Scalar(value));
                    }
                    let value = Math::parse(math)?.scalar(&symbols)?;
                    self.set(&xml, target, value)?
                }
            };
        }
        stack.pop();
        let xml = Rc::new(xml);
        self.bases.insert(id.to_string(), xml.clone());
        Ok(xml)
    }

    /// `xml` with the value of what `target` selects set to `value`.
    fn set(&self, xml: &str, target: &str, value: f64) -> Result<String, Error> {
        let s = edit::symbol(xml, target, &self.namespaces)?;
        let (attribute, remove) = match (&s.attribute, s.kind) {
            (Some(a), _) => (a.clone(), None),
            (None, "parameter") => ("value".into(), None),
            (None, "compartment") => ("size".into(), None),
            (None, "species") if s.substance_units => ("initialAmount".into(), Some("initialConcentration")),
            (None, "species") => ("initialConcentration".into(), Some("initialAmount")),
            (None, kind) => return Err(unsupported(format!("setting the value of a {kind}"), target)),
        };
        let text = if value == f64::INFINITY {
            "INF".to_string()
        } else if value == f64::NEG_INFINITY {
            "-INF".to_string()
        } else {
            format!("{value:?}")
        };
        edit::apply(xml, target, &self.namespaces, &Edit::Attribute(&text), Some(&attribute), remove)
    }

    fn prepare(&mut self, model: &str, overrides: &[(String, f64)]) -> Result<Rc<Prepared>, Error> {
        let key = (model.to_string(), overrides.iter().map(|(t, v)| (t.clone(), v.to_bits())).collect::<Vec<_>>());
        if let Some(p) = self.prepared.get(&key) {
            return Ok(p.clone());
        }
        let mut xml = self.base(model, &mut Vec::new())?.to_string();
        for (target, value) in overrides {
            xml = self.set(&xml, target, *value)?;
        }
        let p = Rc::new(Prepared::new(xml)?);
        // a scan makes many models: keep a few
        if self.prepared.len() >= 64 {
            self.prepared.clear();
        }
        self.prepared.insert(key, p.clone());
        Ok(p)
    }

    /// The states of `p` to start from (`None`: the model's own start).
    fn start(&self, p: &Prepared, state: &State) -> Result<Option<Vec<[f64; 1]>>, Error> {
        let Some(y) = &state.y else { return Ok(None) };
        let carried = |what: &str| unsupported(format!("states carried over (resetModel=\"false\") in a model with {what}"), "repeatedTask");
        if !p.model.events.is_empty() {
            return Err(carried("events"));
        }
        if p.model.initial_assignments.iter().any(|a| !p.compiled.state_ids.contains(&a.target)) {
            return Err(carried("initial assignments to parameters"));
        }
        p.compiled
            .state_ids
            .iter()
            .map(|id| y.get(id).map(|&v| [v]).ok_or_else(|| carried(&format!("a new state '{id}'"))))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// The value of `variable` in the model as it stands.
    fn value_in(&mut self, p: &Prepared, state: &State, variable: &Variable) -> Result<f64, Error> {
        if key(variable)? == TIME {
            return Ok(state.time);
        }
        let s = edit::symbol(&p.xml, variable.target.as_deref().unwrap_or(""), &self.namespaces)?;
        let register = [p.register(&s.id)?];
        let t = state.time;
        let y0 = self.start(p, state)?;
        let options = SimOptions { t0: t, ..SimOptions::default() };
        let method = if p.compiled.has_algebraic_rules() { pktcore::rk::Method::Bdf } else { options.method };
        let r = p.compiled.simulate_changes_from::<1>(None, &[], y0.as_deref(), &[t], &register, &SimOptions { method, ..options })?;
        Ok(r.values[0][0][0])
    }

    /// One run of a simulation, its values appended to `data`.
    fn simulate(&mut self, model: &str, simulation: &str, state: &mut State, wanted: &Wanted, data: &mut Data) -> Result<(), Error> {
        let sim = self.simulation(simulation)?;
        let p = self.prepare(model, &state.overrides)?;
        let mut registers = Vec::new();
        let mut traced = Vec::new();
        for (k, v) in wanted {
            if k != TIME {
                let s = edit::symbol(&p.xml, v.target.as_deref().unwrap_or(""), &self.namespaces)?;
                registers.push(p.register(&s.id)?);
                traced.push(k.clone());
            }
        }
        let n_wanted = registers.len();
        registers.extend_from_slice(&p.compiled.state_regs);
        let y0 = self.start(&p, state)?;
        let (times, rows): (Vec<f64>, Vec<Vec<f64>>) = match sim.kind {
            SimulationKind::SteadyState => {
                if wanted.iter().any(|(k, _)| k == TIME) {
                    return Err(unsupported("the time of a steady state", "variable"));
                }
                let tol = algorithm::steady(&sim.algorithm, self.options)?;
                let limits = RestLimits { max_time: None, wall_time: None, max_simulated_time: None, cancel: None };
                let out = p.compiled.steady_state_at::<1>(None, 0.0, y0.as_deref(), tol, &limits)?;
                // SED-ML's steady state is a root of the rates, stable or not (the core's `accepted` also asks for
                // stability, which KINSOL and NLEQ2 do not)
                if !out.info.rate_ok[0] || out.info.min_state[0] < -tol.max(1e-9) {
                    let why = out.info.reason[0].clone().unwrap_or_default();
                    return Err(Error::Solve(format!("{simulation}: no steady state found: {why}")));
                }
                let v = p.compiled.values_from::<1>(None, 0.0, 0.0, &out.y, &registers, None)?;
                (vec![0.0], vec![v.iter().map(|v| v[0]).collect()])
            }
            ref kind => {
                let mut options = algorithm::time_course(&sim.algorithm, self.options)?;
                let times = match *kind {
                    SimulationKind::UniformTimeCourse { initial_time, output_start_time, output_end_time, steps } => {
                        if !(initial_time <= output_start_time && output_start_time <= output_end_time) {
                            return Err(invalid(format!("{simulation}: initialTime <= outputStartTime <= outputEndTime")));
                        }
                        if steps as usize >= MAX_POINTS {
                            return Err(unsupported(format!("more than {MAX_POINTS} output points"), simulation));
                        }
                        options.t0 = initial_time;
                        let span = output_end_time - output_start_time;
                        (0..=steps)
                            .map(|i| if i == steps { output_end_time } else { output_start_time + span * i as f64 / steps as f64 })
                            .collect()
                    }
                    SimulationKind::OneStep { step } => {
                        if !(step > 0.0) {
                            return Err(invalid(format!("{simulation}: step must be > 0")));
                        }
                        options.t0 = state.time;
                        vec![state.time, state.time + step]
                    }
                    SimulationKind::SteadyState => unreachable!(),
                };
                let r = p.compiled.simulate_changes_from::<1>(None, &[], y0.as_deref(), &times, &registers, &options)?;
                if let Some(e) = &r.lane_errors[0] {
                    return Err(Error::Solve(format!("{simulation}: {e}")));
                }
                state.time = *times.last().expect("a time");
                (times, r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect())
            }
        };
        let last = rows.last().expect("a row");
        state.y = Some(p.compiled.state_ids.iter().cloned().zip(last[n_wanted..].iter().copied()).collect());
        for (i, k) in traced.iter().enumerate() {
            data.traces.entry(k.clone()).or_default().extend(rows.iter().map(|r| r[i]));
        }
        if wanted.iter().any(|(k, _)| k == TIME) {
            data.traces.entry(TIME.into()).or_default().extend_from_slice(&times);
        }
        data.runs.push(times.len());
        if data.runs.iter().sum::<usize>().saturating_mul(wanted.len().max(1)) > MAX_POINTS {
            return Err(unsupported(format!("a task recording more than {MAX_POINTS} values"), simulation));
        }
        Ok(())
    }

    /// The values of every range at iteration `i`.
    fn ranges(&mut self, ranges: &[Range], i: usize, context: &mut Context, model: Option<&str>) -> Result<HashMap<String, Value>, Error> {
        let mut values: HashMap<String, Value> = HashMap::new();
        for r in ranges {
            let v = match r {
                Range::Uniform { start, end, steps, log, .. } => {
                    if i as u64 > *steps {
                        continue;
                    }
                    let f = if *steps == 0 { 0.0 } else { i as f64 / *steps as f64 };
                    if *log {
                        if !(*start > 0.0 && *end > 0.0) {
                            return Err(invalid(format!("range '{}': a log range needs positive ends", r.id())));
                        }
                        (start.ln() + (end.ln() - start.ln()) * f).exp()
                    } else {
                        start + (end - start) * f
                    }
                }
                Range::Vector { values: v, .. } => match v.get(i) {
                    Some(&x) => x,
                    None => continue,
                },
                Range::Functional { .. } => continue,
            };
            values.insert(r.id().to_string(), Value::Scalar(v));
        }
        // functional ranges, in the order given: each may use those before it
        for r in ranges {
            if let Range::Functional { range, variables, parameters, math, .. } = r {
                let mut symbols = values.clone();
                if !values.contains_key(range) {
                    return Err(invalid(format!("range '{}': '{range}' has no value at index {i}", r.id())));
                }
                self.symbols(&mut symbols, variables, parameters, context, model)?;
                let v = Math::parse(math)?.scalar(&symbols)?;
                values.insert(r.id().to_string(), Value::Scalar(v));
            }
        }
        Ok(values)
    }

    fn symbols(
        &mut self,
        into: &mut HashMap<String, Value>,
        variables: &[Variable],
        parameters: &[sedml::Parameter],
        context: &mut Context,
        model: Option<&str>,
    ) -> Result<(), Error> {
        for p in parameters {
            into.insert(id_of(&p.base).into(), Value::Scalar(p.value));
        }
        for v in variables {
            let model = v.model.as_deref().or(model).ok_or_else(|| invalid("a variable without modelReference"))?;
            let state = context.entry(model.to_string()).or_default().clone();
            let p = self.prepare(model, &state.overrides)?;
            let value = self.value_in(&p, &state, v)?;
            into.insert(id_of(&v.base).into(), Value::Scalar(value));
        }
        Ok(())
    }

    fn set_value(&mut self, change: &SetValue, ranges: &HashMap<String, Value>, context: &mut Context) -> Result<(), Error> {
        if change.symbol.is_some() {
            return Err(unsupported("setValue of a symbol", id_of(&change.base)));
        }
        let mut symbols = ranges.clone();
        self.symbols(&mut symbols, &change.variables, &change.parameters, context, Some(&change.model))?;
        let value = Math::parse(&change.math)?.scalar(&symbols)?;
        let state = context.entry(change.model.clone()).or_default().clone();
        let p = self.prepare(&change.model, &state.overrides)?;
        let s = edit::symbol(&p.xml, &change.target, &self.namespaces)?;
        if p.computed(&s.id) {
            return Err(unsupported("setValue of a value an assignment gives", &change.target));
        }
        let state = context.get_mut(&change.model).expect("the model's state");
        state.overrides.retain(|o| o.0 != change.target);
        state.overrides.push((change.target.clone(), value));
        if let Some(y) = &mut state.y {
            let wrong_units = s.kind == "species"
                && match s.attribute.as_deref() {
                    Some("initialAmount") => !s.substance_units,
                    Some("initialConcentration") => s.substance_units,
                    _ => false,
                };
            if wrong_units || s.kind == "compartment" {
                return Err(unsupported(format!("setValue of a {} while states are carried over", s.kind), &change.target));
            }
            if let Some(entry) = y.get_mut(&s.id) {
                *entry = value;
            }
        }
        Ok(())
    }

    fn run_task(&mut self, id: &str, context: &mut Context, wanted: &Wanted, data: &mut Data, stack: &mut Vec<String>) -> Result<(), Error> {
        if stack.iter().any(|s| s == id) {
            return Err(invalid(format!("task '{id}' repeats itself")));
        }
        match self.task(id)? {
            Task::Task { model, simulation, .. } => {
                self.runs += 1;
                if self.runs > MAX_POINTS / 100 {
                    return Err(unsupported(format!("more than {} simulation runs", MAX_POINTS / 100), id));
                }
                let mut state = context.remove(model).unwrap_or_default();
                let result = self.simulate(model, simulation, &mut state, wanted, data);
                context.insert(model.clone(), state);
                result
            }
            Task::RepeatedTask { range, reset_model, ranges, changes, subtasks, .. } => {
                stack.push(id.to_string());
                let main = ranges.iter().find(|r| r.id() == range).ok_or_else(|| invalid(format!("{id}: no range '{range}'")))?;
                let length = |r: &Range| match r {
                    Range::Uniform { steps, .. } => Some((*steps as usize).saturating_add(1)),
                    Range::Vector { values, .. } => Some(values.len()),
                    Range::Functional { .. } => None,
                };
                let n = match main {
                    Range::Functional { range: of, .. } => ranges.iter().find(|r| r.id() == of).and_then(length),
                    r => length(r),
                }
                .ok_or_else(|| unsupported("a main range that is functional of a functional range", id))?;
                if n > MAX_POINTS / 100 {
                    return Err(unsupported(format!("more than {} iterations", MAX_POINTS / 100), id));
                }
                let mut order: Vec<&sedml::SubTask> = subtasks.iter().collect();
                order.sort_by_key(|s| s.order.unwrap_or(i64::MAX));
                // the model the functional ranges' variables default to
                let model = changes.first().map(|c| c.model.as_str());
                let entry = context.clone();
                for i in 0..n {
                    if *reset_model {
                        *context = entry.clone();
                        for state in context.values_mut() {
                            state.y = None;
                            state.time = 0.0;
                        }
                    }
                    let values = self.ranges(ranges, i, context, model)?;
                    for change in changes {
                        if change.range.as_ref().is_some_and(|r| !values.contains_key(r)) {
                            return Err(invalid(format!("{id}: a setValue range without a value at index {i}")));
                        }
                        self.set_value(change, &values, context)?;
                    }
                    for s in &order {
                        self.run_task(&s.task, context, wanted, data, stack)?;
                    }
                }
                stack.pop();
                Ok(())
            }
        }
    }

    /// Every variable any data generator takes from `task`.
    fn wanted(&self, task: &str) -> Result<Wanted, Error> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for v in self.doc.data_generators.iter().flat_map(|g| &g.variables).filter(|v| v.task.as_deref() == Some(task)) {
            let k = key(v)?;
            if seen.insert(k.clone()) {
                out.push((k, v.clone()));
            }
        }
        Ok(out)
    }

    fn data(&mut self, task: &str) -> Result<Rc<Data>, Error> {
        if let Some(d) = self.data.get(task) {
            return d.clone();
        }
        let result = self.wanted(task).and_then(|wanted| {
            let mut data = Data::default();
            self.run_task(task, &mut Context::new(), &wanted, &mut data, &mut Vec::new())?;
            Ok(Rc::new(data))
        });
        self.data.insert(task.to_string(), result.clone());
        result
    }

    /// A data generator's values and how they split into runs.
    fn generator(&mut self, id: &str) -> Result<(Vec<f64>, Vec<usize>, Option<String>), Error> {
        let doc = self.doc;
        let g = doc.data_generators.iter().find(|g| id_of(&g.base) == id).ok_or_else(|| invalid(format!("no data generator '{id}'")))?;
        let mut symbols: HashMap<String, Value> = g.parameters.iter().map(|p| (id_of(&p.base).into(), Value::Scalar(p.value))).collect();
        let mut shape = None;
        for v in &g.variables {
            let task = v.task.as_deref().ok_or_else(|| unsupported("a data generator variable without taskReference", id))?;
            let data = self.data(task)?;
            let k = key(v)?;
            let values = data.traces.get(&k).cloned().unwrap_or_default();
            symbols.insert(id_of(&v.base).into(), Value::Vector(values));
            let repeated = matches!(self.task(task)?, Task::RepeatedTask { .. });
            let total: usize = data.runs.iter().sum();
            let even = data.runs.windows(2).all(|w| w[0] == w[1]);
            shape.get_or_insert_with(|| if repeated && even && !data.runs.is_empty() { vec![data.runs.len(), data.runs[0]] } else { vec![total] });
        }
        let values = match Math::parse(&g.math)?.eval(&symbols)? {
            Value::Vector(v) => v,
            Value::Scalar(x) => vec![x],
        };
        let shape = match shape {
            Some(s) if s.iter().product::<usize>() == values.len() => s,
            _ => vec![values.len()],
        };
        Ok((values, shape, g.base.name.clone()))
    }

    pub fn table(&mut self, output: &Output, location: &str) -> Result<Table, Error> {
        let base = output.base();
        let mut columns: Vec<Column> = Vec::new();
        let mut curves = Vec::new();
        let mut shape: Option<Vec<usize>> = None;
        // a plot's columns are its data generators, each once
        let plot_column = |engine: &mut Self, id: &str, columns: &mut Vec<Column>, shape: &mut Option<Vec<usize>>| -> Result<(), Error> {
            if !columns.iter().any(|c| c.id == id) {
                let (values, s, name) = engine.generator(id)?;
                shape.get_or_insert(s);
                columns.push(Column { id: id.into(), label: name.unwrap_or_else(|| id.into()), values });
            }
            Ok(())
        };
        let kind = match output {
            Output::Report { datasets, .. } => {
                for d in datasets {
                    let (values, s, _) = self.generator(&d.data)?;
                    shape.get_or_insert(s);
                    columns.push(Column { id: id_of(&d.base).into(), label: d.label.clone(), values });
                }
                "report"
            }
            Output::Plot2D { curves: list, .. } => {
                for c in list {
                    for id in [Some(&c.x), Some(&c.y), c.y_to.as_ref()].into_iter().flatten() {
                        plot_column(self, id, &mut columns, &mut shape)?;
                    }
                    curves.push(Curve { id: id_of(&c.base).into(), x: c.x.clone(), y: c.y.clone(), z: c.y_to.clone() });
                }
                "plot2D"
            }
            Output::Plot3D { surfaces, .. } => {
                for s in surfaces {
                    for id in [&s.x, &s.y, &s.z] {
                        plot_column(self, id, &mut columns, &mut shape)?;
                    }
                    curves.push(Curve { id: id_of(&s.base).into(), x: s.x.clone(), y: s.y.clone(), z: Some(s.z.clone()) });
                }
                "plot3D"
            }
        };
        Ok(Table {
            sedml: location.into(),
            id: id_of(base).into(),
            name: base.name.clone(),
            kind,
            columns,
            curves,
            shape: shape.unwrap_or_else(|| vec![0]),
        })
    }
}
