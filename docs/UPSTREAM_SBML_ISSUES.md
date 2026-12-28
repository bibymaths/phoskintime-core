# Upstream issues and PRs relevant to phoskintime-core (survey of 2026-12-28)

## Summary

- References in use: libSBML 5.22.0 (released 2026-12-02), libroadrunner 2.12.0 (2026-12-08), SBML Test Suite 3.5.0.
- libSBML 5.22.0 has open bugs that equal-verdict or equal-output checks would copy: multi-21407, unit derivation (3 bugs), deep-math stack overflow, `file://` percent-encoding, `ASTNode::derivative`.
- libroadrunner 2.12.0 is not a clean oracle. Equality triggers and ceil/floor fixes landed after the release, and it has open bugs on close roots, chatter, initial step and very short intervals.
- Test Suite 3.5.0 is behind `develop`: case 01511 was changed after the release.
- AMICI has many open event, equilibration and adjoint bugs. Gradient disagreements in those areas must be judged against finite differences, not against AMICI alone.
- Scope of reading: titles of the open and recently closed-unmerged items in the listed repositories (closed issues by title too for libsbml, sbml-test-suite, sbml-specifications and roadrunner), then bodies and last comments of the candidates, truncated. Reproducers were rerun against libSBML 5.22.0 on 2026-12-28 where a row names one (see each row); other rows were not reproduced. "State" is the state on GitHub, not a check of which release contains a fix. libsbml-utils.js and vue3-sbml-converter had no open items; vue3-sbml-validator only a readme PR.

Rows are sorted by importance.

## A. Specification ambiguities and errata

| Ref | State | Problem | Why it matters | Recommendation |
|---|---|---|---|---|
| sbml-specifications#2 (PR #408) | open | Core describes events relative to t=0; start time may differ. Editors' discussion: read "t=0" as the initial time. | Events, delays, initialValue with t0 != 0 | Treat t0 as the simulation start everywhere; test t0 > 0 and t0 < 0. |
| sbml-specifications#344 | closed, accepted | rateOf before the initial time is 0. | delay(rateOf(x), d) with t-d < t0 | Return 0; test. |
| sbml-specifications#428 | open | avogadro csymbol keeps the L3 value, not the 2019 SI value. | Test Suite agreement | Use 6.02214179e23; pin with a test. |
| sbml-specifications#363 | open | L3V2 p.84 wording on persistent and priority re-evaluation. Reply: after each executed event, re-evaluate priorities of the pending ones. | Event queue order | Re-evaluate priorities and non-persistent triggers after every execution. |
| sbml-specifications#368 | open | "Extensive" and "intensive" reversed in the rate-rule text. | Reader of the spec may scale the wrong way | Follow the formulas, not the two words. |
| sbml-specifications#361 | closed, released | Rules 10202-10208 allow packages with required="true" to add MathML. | distrib, arrays math | Validator must not flag package csymbols under 10202-10208. |
| sbml-specifications#351 | closed, released | Compartment unit rules 20507-20509 relaxation was unclear. | Unit verdicts | Implement the released L3V1R2/L3V2R2 text; record any libSBML difference. |
| sbml-specifications#360 | closed, released | bvar holds exactly one ci (rule 20308 area). | Reader strictness | Fail-test a bvar with 0 or 2 children. |
| sbml-specifications#347 | closed, released | min/max are allowed; only the zero-argument form is discouraged, with no defined meaning. | Evaluator | Reject or report zero-argument min/max; do not invent a value silently. |
| sbml-specifications#356 | closed, released | Attribute namespace rules for package elements (prefixed or not) were contradictory. | Reader and writer of packages | Follow the clarified text; round-trip both accepted forms, write one. |
| sbml-specifications#358, libsbml#494 | open / closed | id and name on L3V1-package objects inside L3V2 documents. libSBML now writes them for any package version in L3V2. | Round trip loses ids otherwise | Keep and write id/name on package elements in L3V2. |
| sbml-specifications#403 (libsbml#242, #244) | closed, spec fixed | fbc v3 final text has reaction2; rules updated (20603, 20650). | fbc reader and validator | Use the final fbc v3 text, not drafts. |
| sbml-specifications#410, #411, #373 | open | Render has two different rules numbered 22104; wrong class name in render text. | Rule-id equality | Follow libSBML ids for these two and record the duplicate. |
| sbml-specifications#392 | closed | spatial-21350 downgraded from must to warning, only for equal dimensions. | Verdict severity | Low priority (spatial). |
| sbml-specifications#331 | open | Layout Dimensions "must be positive" has no rule; is 0 positive? | Layout validator | Do not add an error that libSBML lacks; note it. |
| sbml-specifications#429 | open | No RelaxNG for fbc v3. | Schema-based tests | Do not rely on RNG for fbc v3. |

## B. libSBML validator and converter bugs

Open in 5.22.0 means: record as a known difference and follow the spec. Closed before 2026-12-02 should be in 5.22.0; confirm when a difference shows.

| Ref | State | Problem | Why it matters | Recommendation |
|---|---|---|---|---|
| libsbml#529 (PR #541) | open; no reproducer | Unit derivation of repeated function calls depends on heap state. | 105xx verdicts are non-deterministic | Known difference; derive units without address-keyed caches; test f(S,S)*f(C,C). |
| libsbml#530 (PR #540) | open; no reproducer | S^n with a local-parameter n gives NaN exponent. | False unit verdicts | Resolve local parameters; known difference. |
| libsbml#539 | open; no reproducer | multi-21407 not reported when listOfSpeciesFeatureValues is absent. | False negative | Report it; known difference. |
| libsbml#522 (roadrunner#1437, jsbml#331) | open | Stack overflow on deeply nested or very wide math (n-ary plus becomes a deep tree) and on recursive lambda. Reproduced in 5.22.0: SIGSEGV at nesting 1e4. | Crash in our reader or evaluator too if recursive | n-ary nodes, depth limit or explicit stack; test 10^5-term sum and 10^5 nesting. |
| libsbml#489 | closed; fixed in 5.22.0, not reproduced | Recursive functionDefinition crashed checkConsistency and expansion instead of 20303. | Cycle handling | Test direct and mutual recursion; also comp external cycles (jsbml#331). |
| libsbml#524 | closed 12-01; fixed in 5.22.0, not reproduced | Evaluator read log with any base as log10; expandInitialAssignments wrote wrong values. | Converter oracle | Test log base 2 through our converter. |
| libsbml#491 | closed; fixed in 5.22.0, not reproduced | Evaluator used a rate rule as the value of its variable. | expandInitialAssignments | A rate-rule target's value is its initial value; test. |
| libsbml#299 | closed; fixed in 5.22.0, not reproduced | Function expansion substituted arguments one by one (capture). | Inlining of functionDefinitions | Simultaneous substitution; test f(x,y)=x-y called as f(y,x). |
| libsbml#327 | closed; fixed in 5.22.0, not reproduced | Undefined function called inside another function not reported. | False negative | Fail-test it. |
| libsbml#325 | closed | comp documents skipped checks that appear after flattening. | Verdict order for comp | Test case 01161 before and after flattening. |
| libsbml#483 | closed; no reproducer | 20906 missed the cycle: hOSU species with initialConcentration used to size its own compartment. | Initial-value cycle | Include the implicit amount-concentration dependency in cycle detection. |
| libsbml#492 (jsbml#326) | closed | distrib value spelt coeffientOfVariation; spec spelling was refused. | Reader | Read both spellings, write the spec one. |
| libsbml#493, #495, #494, #257, #256, #244, #429 | closed | Writer/reader round-trip losses: fbc v3 key-value pairs (speciesReference, namespace, metaid), fbc:strict written twice on comp:modelDefinition, comp ids dropped. | Differential round-trip against libSBML | One round-trip test per item; assert the output re-reads. |
| libsbml#417 | closed; no reproducer | L2 layout annotation plus L3 layout gives an invalid document after conversion. | L2 to L3 converter | Test L2-layout conversion and write one layout form. |
| libsbml#231 (ts#85) | open | L2 to L3 conversion should set hasOnlySubstanceUnits=true for species in 0-D compartments. Reproducer: Test Suite 00048 (reproduces). | Converter changes semantics | Set it; known difference. |
| libsbml#316 | closed; no reproducer | L2 to L3 conversion failed with duplicate XML attribute. | Converter | Re-read every converter output in tests. |
| libsbml#531 (PR #537) | open | External model references with %20 not resolved. | comp flattening | Percent-decode file URIs; test a path with a space. |
| (not reported upstream; owner 2026-12-28: record only) | libSBML 5.22, validator | OverDeterminedCheck (10601) builds the equation/variable graph and searches for a matching that can leave an equation unmatched where a maximum matching matches it, so an overdetermined model is not reported. Reproducer: `crates/pkt-sbml/tests/fixtures/validate/10601-fail-04-l3v2.xml`; 255 of 4000 random models (replayed; the count was not re-run in the 2026-12-28 check). | 10601 verdicts differ | The core uses a maximum matching (Hopcroft-Karp); the gate lists it as "differing (unconfirmed)" with the reproducer. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, units converter: the initial amount of a species that is not hasOnlySubstanceUnits is multiplied by its compartment's size. Reproducer: Test Suite 01342 l2v4, initialAmount 2 mole in size 2 litre written as 4. | Converter output differs; listed as differing (unconfirmed) | Convert the amount with the substance's factor. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, fbc v3 to v1: the species charge is written as 0 (charge 2.5 becomes 0; the reproducer has one charged species, so writing every charge as 0 is not shown), and version 3's variableType is kept. Reproducer: `data/references/libsbml/src/sbml/packages/fbc/extension/test/test-data/fbc_examplev3.xml`, charge 2.5 written as 0. | Converter output differs; listed as differing (unconfirmed) | Write the charge. |
| (not reported upstream; partly reproduced 2026-12-28) | open | libSBML 5.22, fbc v3 to v1: content only version 3 has is written under the version 1 namespace. The reproducer has no user-defined constraints; its quadratic objective is kept, charge 2.5 becomes 0, and the output has Error findings 20623, 2020606 and 2020611. Reproducer: `data/references/libsbml/src/sbml/packages/fbc/extension/test/test-data/fbc_example2_v3.xml`. | Converter output differs; listed as differing (unconfirmed) | Refuse by name. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, expanding an initial assignment to a species of a zero-dimensional compartment writes an initial concentration (rule 20604). Reproducer: Test Suite 00489 l2v4, species S1. | Converter output differs; listed as differing (unconfirmed) | Write the initial amount. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, replaceReactions writes an invalid document: species reference ids and rule variables are left pointing at removed reactions. Reproducer: Test Suite 01419 l3v1. | Converter output differs; listed as differing (unconfirmed) | Refuse the invalid output. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, inferUnits: a global parameter gets units from a kinetic law whose local parameter hides it. Reproducer: Test Suite 00565 l2v3, parameter k. | Converter output differs; listed as differing (unconfirmed) | Infer nothing from that law. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, inferUnits: a fractional exponent is truncated in Level 2 (root(2, time) declared as second^0). Reproducer: Test Suite 00955 l2v4, parameter P29. | Converter output differs; listed as differing (unconfirmed) | Leave the parameter without units. |
| (not reported upstream; reproduced 2026-12-28) | open | libSBML 5.22, inferUnits infers nothing in Level 1 models. Reproducer: Test Suite 00051 l1v2. | Converter output differs; listed as differing (unconfirmed) | Declare the units the math gives. |
| (not reported upstream; partly reproduced 2026-12-28) | open | libSBML 5.22, fbc to cobra: in this fbc v1 file, unbounded reactions get LOWER_BOUND = INF and UPPER_BOUND with no value. Reproducer: `data/references/libsbml/src/sbml/packages/fbc/extension/test/test-data/fbc_example1.xml`. | Converter output differs; known departure (owner 2026-12-28, ACCEPTANCE X3) | Write the bounds, -INF and INF where there are none. |
| (not reported upstream; partly reproduced 2026-12-28) | open | libSBML 5.22, convert layout rewrites layout and render content: a default backgroundColor appears (it comes from the read, not the converter), and layout moves into annotation. Loss of line-ending group attributes was not observed. Reproducer: `data/references/libsbml/src/sbml/packages/render/validator/test/test-data/general-constraints/1320303-pass-00-01.xml`. | Converter output differs; listed as differing (unconfirmed) | Keep the source's content. |
| (not reported upstream; unconfirmed) | open | libSBML 5.22, fbc to cobra disables only fbc versions 1 and 2, so a version 3 model keeps its fbc content in the Level 2 document. Reproducer: `data/references/libsbml/src/sbml/packages/fbc/extension/test/test-data/fbc_examplev3.xml`. | Converter output differs; known departure (owner 2026-12-28, ACCEPTANCE X3) | Convert version 3 too. |
| (not reported upstream; unconfirmed) | open | libSBML 5.22, fbc to cobra: FLUX_VALUE is declared dimensionless, so every Level 2 law breaks 10541, and a species' notes are written over by the formula notes. | Converter output differs; known departure (owner 2026-12-28, ACCEPTANCE X3) | Declare no units; add to the notes. |
| (not reported upstream; unconfirmed) | open | libSBML 5.22, fbc to cobra and convert layout write the Level 3 comp or layout elements into the Level 2 document. | Converter output differs; known departure (owner 2026-12-28, ACCEPTANCE X3) | Refuse by name. |
| libsbml#68 | open; no reproducer | stripUnflattenablePackages and abortIfUnflattenable differ for unknown and unflattenable packages. | comp flattening options | Test all option combinations against 5.22.0. |
| libsbml#228 | closed; no reproducer | comp: replacing a volume that has an assignment rule gave a poor error. | Flattening diagnostics | Low; test replaced element that carries a rule or initial assignment. |
| libsbml#402, #458, #461, #462, #183, #453 | open (#453 closed); no reproducer | ODE-to-reaction converter does not recover the network; reversible reactions, compartment ODEs and boundary species mishandled. | Rate-rule converter parity | Check semantic equivalence by simulation, not byte equality with libSBML. |
| libsbml#510, #509, #508 | open; #509 no reproducer | ASTNode::derivative: #510 chain rule is correct in 5.22.0 (not reproduced); #509 unknown derivative treated as 0 (no reproducer); #508 malformed quotient reproduced (d/dx of x/(x+1)). | Only if anything compares symbolic derivatives to libSBML | Never use it as a reference; finite differences. |
| libsbml#385, #378 | closed | Unit findings differ between checkConsistency and the strict check, in severity too. | Severity is part of our verdict | Test both modes separately. |
| libsbml#365, #286 | closed / open | No unit inference for distrib csymbols; functions with more than 2 parameters block unit inference. | Warnings we may not reproduce if we infer more | Decide: match libSBML's "cannot check", or record the difference. |
| libsbml#374, #505 (PR #506, #507 unmerged) | closed | Assignment-cycle check and comp validation had super-linear cost. | Performance of our validator | Linear dependency graph; test a long rule chain and many modelDefinitions. |
| libsbml#452 | open | Subnormal doubles accepted or refused depending on parser; only the XML reader was tested, and subnormals become NaN there. | Number parsing | Accept subnormals; test 2.1e-314. |
| libsbml#213 | closed | Entity expansion (billion laughs). Reproduced in 5.22.0: entities expanded. | Untrusted input | Refuse DTD entity expansion; test. |
| libsbml#289, #490 | closed; #490 fixed in 5.22.0, not reproduced | Date offsets beyond 11:59 rejected; speciesReference name validated as SId. | Verdicts | Test both. |

## C. SBML Test Suite errata

| Ref | State | Problem | Why it matters | Recommendation |
|---|---|---|---|---|
| sbml-test-suite commit d6dcd2cc (roadrunner#1358) | after 3.5.0 | Case 01511 output grid too coarse to test its delayed persistent event. | 3.5.0 is weaker than develop on it | Run the develop version of 01511 as well. |
| roadrunner#1282 | closed | Case 00028 and others pass only with a stiff or only with a non-stiff solver. | False failures with one solver setting | Tighten tolerances below the case's comparison bounds; never treat bounds as solver tolerances (ts#35). |
| sbml-test-suite#106 | open | No test for stoichiometry ids of boundary species used in math. | Easy to drop | Add own case. |
| sbml-test-suite#105 | open | 01274, 01279, 01497 lack the BoolNumericSwap tag. | Tag-based filtering | Select by content, not tag only. |
| sbml-test-suite#85 | closed | L3 size-zero compartment cases (e.g. 00048) were ambiguous without hOSU. | L2 to L3 handling | Covered by libsbml#231. |
| sbml-test-suite#72 | closed, tests added | Ids named INF, NaN, time, pi etc. are legal and differ from the MathML constants. | L3 formula writer/parser | Never round-trip math through infix for evaluation; run these cases. |
| sbml-test-suite#98, #49, #39, #70 | closed, fixed in 3.4/3.5 | Past errata (1787, 01395, 1281, L1V2 negative stoichiometry). | Only with older suite copies | Pin 3.5.0. |

## D. Simulator semantics pitfalls

| Ref | State | Problem | Why it matters | Recommendation |
|---|---|---|---|---|
| AMICI#3508, #2707, #2912, #2724 | open | > and < treated as >= and <=; != and piecewise roots wrong at t0. A BioModels dose is lost. | Core correctness | Keep strictness; tests for trigger exactly at threshold at t0 and held at threshold. |
| roadrunner#1498, AMICI#3800 (PR roadrunner#1503) | rr closed after 2.12.0; AMICI open | time == c triggers silently missed. | Reference 2.12.0 misses them | Treat equality roots explicitly or diagnose; known difference with 2.12.0. |
| roadrunner#1499 (PR #1503) | closed after 2.12.0 | ceil/floor jumps not root-tracked; 14% error on case 00197. | Silent error; reference affected | Add roots for floor, ceil, rem, quotient; do not use 2.12.0 as oracle there. |
| roadrunner#1429 | closed | Trigger true only inside one step never fires with boolean roots. | Root design | Root on each relational leaf; test window trigger 0.5 < X < 0.8. |
| roadrunner#1504, #1505 | open | Roots closer than rtol dropped; chattering never returns despite max steps. | Event loop robustness | Separate event tolerance from rtol; global cap on events and steps; test both. |
| roadrunner#1508, #1430, #1364 | #1508 open | Values depend on the output grid; one-ulp time errors; process-global root tolerance. | Determinism of objective and FD gradients | Test: same values at shared times for any grid and after any earlier run. |
| roadrunner#1506, #1445, #1460, #1381-#1384, #1362 | #1506 open | Edge cases at end time: very short intervals, events at or near the end, delayed events pending across reset, restart state. | Pre-equilibration and segmented periods | Tests for zero/ulp-length segments, event exactly at segment end, reset clears queue. |
| AMICI#3789, #2062 | open | Event or parameter changes a rule-defined compartment; concentrations rescaled wrongly. | Amount conservation (L3V2 4.6.8) | hOSU=false species conserve amount when the size changes by event, also via rule chains; several targets rescale once. |
| AMICI#3624, #3625, #3682, #3702, #3713, #3758 | open | Initial assignments re-evaluated over time, ignoring assignment or algebraic rules, or wrong after pre-equilibration; compartment chains fail. | Initialisation graph | One dependency-ordered evaluation of initial assignments, assignment and algebraic rules at t0 only; one test per case. |
| roadrunner#1319, #1436 | closed | initialConcentration lost with rule-sized compartment; exponential compile time on initial-assignment chains. | Same | Test; topological order with shared subexpressions. |
| AMICI#3796, #3307 | open | Priorities ignored between time and state triggers at one time; NaN priority equals no priority. | Event order | One queue for all triggers at the same time; define NaN priority. |
| roadrunner#857, AMICI#3567, #3568 | open | Events at t0 with delay or time csymbol and nonzero start; re-firing or missed roots after presimulation or an event that leaves a root at 0. | PEtab periods | Carry trigger state across segments; test. |
| AMICI#3514 | open | Trigger times rounded to about 8 digits by symbolic solving. | Explicit trigger times | Keep full double precision. |
| AMICI#3752, #3714 | open | Equilibration reports success for nonexistent sensitivities or a far-from-steady Newton point. | Our steady-state and fit path | Check residual and nonnegativity; converge sensitivities separately; report failure. |
| AMICI#3724, #3646, #3770, #3711, #3461, #3780 | open | Adjoint gradients wrong or failing with equilibration (slow modes, singular Jacobian, events, reinitialisation, DAE). | Gradient reference | In these cases judge against finite differences. |
| AMICI#3668, #3710, #3712, #3768, #3766 | open | Wrong sensitivities for simultaneous events, conservation-law coefficients depending on parameters, DAE initial values, event observables. | Gradient correctness | Per-root event-time sensitivities; test each against FD. |
| roadrunner#958, #652 | open | Jacobian wrong or refused with mixed rate rules and reactions. | Jacobian oracle | Do not use rr's Jacobian for such models. |
| roadrunner#1317, #1318, #1345 | closed | Time-dependent assignment rules stale in SSA; CVODE per-state tolerances applied in wrong order. | Ordering of vector atol | Test per-state atol with rate rules plus species. |
| AMICI#3804, #3629 | open | Model ids collide with internal symbols; event-assigned parameters silently stop being estimable or fixable. | Name hygiene, PEtab | Index internals separately from ids; error instead of silent drop. |

## E. PEtab

| Ref | State | Problem | Why it matters | Recommendation |
|---|---|---|---|---|
| PEtab#688 | open | v2: a measurement at a change time sees the state after the change (spec text); no way to ask for before. | Off-by-one-side objective | Implement "after"; test; watch the thread. |
| PEtab#591 | open | Bounds versus priors (truncate and renormalise, or not) unspecified. | Posterior values differ between tools | Match the current spec/libpetab choice and document it. |
| petab-benchmark-problems#333 (PEtab#402, #680) | open | v1 priors on log-scaled parameters cannot be re-encoded in v2 without changing objective or posterior. | v1 vs v2 equivalence gates | Compare each version with its own reference; do not require equality for these four problems. |
| petab-benchmark-problems#278, #343 (PR, closed), #344, #181; AMICI#3503 | #278, #181, #344 open; #343 closed unmerged | Committed simulation tables and a reference llh are stale (Chen, Fujita, Sneyd, Zheng = the measurements, Perelson). | Our benchmark gate | Never use simulations.tsv as truth; simulate with the reference. |
| petab-benchmark-problems#323, #322, #175, #183, #342 | open | Data or model faults: Perelson digitised data (PR pending), Chen sd, Crauste finite-time blow-up, huge Hill-coefficient bounds. | Fit failures that are not ours | Record; pin the collection commit. |
| petab-benchmark-problems#17 | open | Log-normal llh differs from normal on log values by 1/y. | llh comparisons | Include the Jacobian term; test. |
| PEtab#513, #539, #541, #542 | open | Condition values for rate-rule or assignment targets, parameter references and NaN under-specified in v1. | Importer behaviour | Rate-rule target: reinitialise; parameter reference: initial value; NaN: keep model value; document. |
| libpetab-python#632, #647 | open | Validator accepts assignment-rule targets as condition targets; algebraic-rule parameters treated as estimable. | Spec violation not to copy | Reject both. |
| AMICI#2418, libpetab-python#519, AMICI#3626 | open | Condition override referring to a parameter with an initial assignment crashes. | Importer | Evaluate, or give a clear error; test. |
| PEtab#626 | open | Simulation start and end time not spelled out. | Time-triggered events | Start at the first experiment period time, else the model's t0 (0); document. |
| libpetab-python#607 | open | Truncated priors far in the tail give NaN. | Numerics | Log-space CDF difference; test. |
| libpetab-python#653, #594 (PRs #668-#670) | open | Duplicate columns silently accepted; reserved words as ids. | Table reader | Reject both. |
| PEtab#689, #522; libpetab-python#549, #553 | open | BNGL species naming; formula grammar issues; nan/zoo written as math. | Math parser | Own grammar per spec; ids beta, gamma are plain symbols; never write nan/zoo. |

## Worth acting on now

1. Depth-safe math handling (libsbml#522, roadrunner#1437): 10^5-term sum, 10^5 nesting.
2. Cycle detection for recursive functions and comp external references (libsbml#489, jsbml#331).
3. Known-difference list for 5.22.0: libsbml#529, #530, #539, #531.
4. Simultaneous argument substitution in function inlining (libsbml#299).
5. Converter evaluator tests: log base, rate-rule targets (libsbml#524, #491).
6. Implicit amount/concentration edges in initial-value cycle detection (libsbml#483).
7. Round-trip tests for fbc v3, comp ids and strict, distrib spelling, layout (libsbml#493, #494, #495, #492, #417).
8. L2 to L3: hOSU=true for 0-D compartments (libsbml#231).
9. Strict vs non-strict triggers at threshold, including t0 (AMICI#3508, #2707).
10. Equality triggers and floor/ceil/rem/quotient roots; mark 2.12.0 as not an oracle there (roadrunner#1498, #1499).
11. Window triggers inside one step; close roots; chatter cap (roadrunner#1429, #1504, #1505).
12. Output-grid and run-history independence test (roadrunner#1508, #1364, #1430).
13. Segment edges: ulp-length intervals, events at segment end, trigger state across periods (roadrunner#1506, #1445; AMICI#3567, #3568).
14. Amount conservation under rule-defined compartment changes (AMICI#3789).
15. Single t0 initialisation graph (AMICI#3624, #3625, #3682, #3702).
16. One priority queue across trigger kinds, re-evaluated after each execution (AMICI#3796, sbml-specifications#363).
17. rateOf before t0 is 0; avogadro 6.02214179e23; t0 need not be 0 (sbml-specifications#344, #428, #2).
18. Steady state: residual check, no silent success (AMICI#3714, #3752).
19. Gradient gates: FD as arbiter for equilibration, event and DAE cases (AMICI#3724, #3646, #3668, #3712).
20. PEtab v2: after-change evaluation at period boundaries (PEtab#688).
21. PEtab validator rejects algebraic condition targets, algebraic-rule estimands, duplicate columns (libpetab-python#632, #647, #653).
22. Do not use committed benchmark simulations.tsv or reference llh as truth; pin the collection commit (petab-benchmark-problems#278, AMICI#3503).
23. Run the develop version of Test Suite case 01511; add a boundary-stoichiometry-id case (sbml-test-suite#106).
24. Refuse XML entity expansion (libsbml#213).
