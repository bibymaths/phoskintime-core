# The steady-state start in SBML

A core model with `steady_state` starts from a rest state that the engine computes from the states' initial values
(the guess). SBML has no construct for this. The writer (`pkt_sbml::write`, every level and version) does two things:

1. It computes the rest state with the core's own search (`Compiled::rest_state_at`, the model's constants, t0 = 0)
   and writes it as the species' initial amounts (or the parameters' values), in the shortest digits that read back to
   the same number. Another tool therefore reads a model that starts at rest. Without an accepted rest state the model
   is refused (`a steady_state start without an accepted rest state`).
2. It records the start in the model's `<annotation>`, from which `pkt-sbml` restores the model exactly.

```xml
<annotation>
<steadyState xmlns="urn:phoskintime-core:steady-state:1" tHold="0.0" tol="1e-8">
<guess symbol="A" value="4.0"/>
<guess symbol="B"/>
<initialAssignment symbol="B" index="1" math="[&quot;*&quot;,0.0,&quot;A&quot;]"/>
</steadyState>
</annotation>
```

| Field | Meaning |
|---|---|
| `tHold` | `steady_state.t_hold`: the model time every reference to time is read at during the rest search |
| `tol` | `steady_state.tol`: the acceptance tolerance of the rest state |
| `guess` | one per state: `symbol`, and `value`, the state's `initial` in the core model (absent: null) |
| `initialAssignment` | an initial assignment that sets a state, left out of SBML's list (it would override the rest value): `symbol` (its target), `index` (its place in the core model's `initial_assignments`), `math` (the core format's expression, as JSON) |

Initial assignments that set anything else are written as SBML initial assignments; another tool evaluates them from
the written rest values.

The rest values hold for the parameter values in the document. A tool that changes a parameter gets no new rest state;
`pkt-sbml` computes it again, from the guess. The Python reader (`phoskintime_core/sbml_import.py`) does not read the
annotation: it starts from the written values.
