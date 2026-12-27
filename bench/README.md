# bench/

- `baseline_scipy.py`: the G4 baseline. `fit_matrix.sh`, `fit_matrix_summary.py`, `run_step1.sh`, `sim_methods.py`:
  method and optimizer benchmarks on the gate problems.
- `synth_problem.py`, `scale_run.py`: the scale benchmarks below.

## Scale benchmarks (invented problems)

`synth_problem.py` writes an invented PhosKinTime-shaped `phoskintime-core-problem/1` (kinases, proteins with mRNA
and phosphosites, kinase feedbacks and transcriptional feedbacks; ln-scale parameters with bounds and weak priors;
measurements simulated with scipy and noise added) from a seed, plus start files for `pktcore-fit fit
--sbmlsim-runs`. Nothing comes from `data/`. Generated problems go under `runs/` (ignored), never into git.

The sizes of the scale plan in `PROGRESS.md` (seed 1):

```sh
for cfg in "s30 6 3 60" "s150 33 12 300" "s500 110 45 800" "s1500 345 120 1500"; do set -- $cfg
  python3 bench/synth_problem.py --proteins $2 --kinases $3 --estimate $4 --seed 1 \
      --out runs/scale/$1.json --runs-dir runs/scale/$1_runs --starts 3
done
```

(28 states x 60 parameters, 152 x 300, 495 x 800, 1493 x 1500; the generator prints states, observables, residual
rows and the strongly connected blocks.) Then, with `B=target-scale/release/pktcore-fit`, each command pinned to one
CPU, median of 3 and the peak RSS by `scale_run.py`:

```sh
R="python3 bench/scale_run.py --cpu 6 --reps 3"
$R --out runs/scale/res/s500_eval.json -- $B eval runs/scale/s500.json                     # setup + one evaluation
$R --out runs/scale/res/s500_jac.json  -- $B jaccheck runs/scale/s500.json --cols __none__ # one Jacobian, no FD columns
$R --reps 1 --out runs/scale/res/s500_timing.json -- $B timing runs/scale/s500.json --methods kencarp5 --widths 8,16 --reps 3
$R --out runs/scale/res/s500_fit.json -- $B fit runs/scale/s500.json --sbmlsim-runs runs/scale/s500_runs \
    --only 0 --threads 1 --max-nfev 20                                                     # one start, capped
```

Structure (load time, blocks by size, direction colours, lane width and sweeps) and, with `SCALE_DUMP_JAC=<dir>`,
the least-squares Jacobian at the nominal x for `pkt-trf`'s `bench_factor --jac`:

```sh
cargo build --release -p phoskintime-core --features jit --example scale_stats
SCALE_DUMP_JAC=runs/scale/jac target-scale/release/examples/scale_stats runs/scale/s500.json
cargo build --release -p pkt-trf --example bench_factor
target-scale/release/examples/bench_factor --reps 3 --jac runs/scale/jac/s500.jac
```

At the true parameters the core's data cost is about the noise level (`n_measurements x 0.02` for the default
`--noise 0.01` against the declared 0.05): a check that the generated rates and the core's agree.
