# Bifurcation gate, the external reference: BifurcationKit.jl 0.5.6 (Julia 1.13.5; environment pinned in
# gates/julia-bif/Project.toml + Manifest.toml) on invented models with known special points (no data).
#
#   julia --project=gates/julia-bif gates/bif_reference.jl <out.json>
#
# Per case: BifurcationKit's special points (type, parameters, state, the bisection interval), and for folds and
# Hopf points also BifurcationKit's own Newton refinement of the point (newton_fold / newton_hopf from the
# located point, start_with_eigen = true), which gates/bif_compare.py takes as the reference location where it
# exists. Whether the branch's parameter turns at the point: BifurcationKit 0.5.6 labels folds :bp (design section
# 7.3 saw it in one dimension; the catalytic oscillator shows it in three), and a :bp that turns is a fold. The settings are BifurcationKit's tightest: tol 1e-14, bisection to 1e-16, 60 steps.
#
# Codimension-2 refinement, fixed from BifurcationKit 0.5.6's source before the run that uses it, never tuned to the
# comparison (ACCEPTANCE.md, owner decision of 2026-12-28):
#   - detect_codim2_bifurcation = 2: the codimension-2 events are located by bisection, at the tightest event
#     settings (tol_param_bisection_event = 1e-16, dsmin_bisection = 1e-16, 60 steps, 30 inversions).
#   - PALC(tangent = Bordered()) on the two-parameter curves: the cusp's test function is the second parameter's
#     component of the continuation tangent (codim2/MinAugFold.jl, test_bt_cusp), so the tangent's accuracy sets the
#     cusp's; Bordered() solves for it from the Jacobian, the default Secant() differences the last two points.
#   - Bogdanov-Takens points are Newton-refined by BifurcationKit's minimally augmented BT problem (newton_bt,
#     start_with_eigen = true). 0.5.6 has no Newton problem for cusp or Bautin points: bisection is all it offers.
# The cases must match CASES in gates/bif_compare.py (same equations, starts and ranges).
using BifurcationKit, LinearAlgebra, Printf
const BK = BifurcationKit

# ---- a minimal JSON writer (the pinned environment has no JSON package) ----
js(x::Nothing) = "null"
js(x::Bool) = x ? "true" : "false"
js(x::Integer) = string(x)
js(x::Real) = isfinite(x) ? repr(Float64(x)) : "null"
js(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
js(x::Symbol) = js(String(x))
js(x::AbstractVector) = "[" * join(js.(x), ",") * "]"
js(x::NamedTuple) = "{" * join([js(String(k)) * ":" * js(v) for (k, v) in pairs(x)], ",") * "}"
js(x::Dict) = "{" * join([js(String(k)) * ":" * js(v) for (k, v) in x], ",") * "}"

newton_tight = NewtonPar(tol = 1e-14, max_iterations = 50)
opts(pmin, pmax; kw...) = ContinuationPar(; p_min = pmin, p_max = pmax, ds = 0.005, dsmax = 0.02, dsmin = 1e-10, max_steps = 2000,
    detect_bifurcation = 3, detect_fold = true, nev = 4, n_inversion = 8, max_bisection_steps = 60, dsmin_bisection = 1e-16,
    tol_bisection_eigenvalue = 1e-16, newton_options = newton_tight, kw...)

function polish(F, u, p)
    u = copy(u)
    for _ in 1:100
        r = F(u, p)
        J = BK.ForwardDiff.jacobian(z -> F(z, p), u)
        du = J \ r
        u .-= du
        norm(du) < 1e-15 && break
    end
    u
end

function refine(br, i)
    sp = br.specialpoint[i]
    sp.type in (:fold, :hopf, :bp) || return nothing
    try
        sol = BK.newton(br, i; options = newton_tight, start_with_eigen = true)
        BK.converged(sol) || return nothing
        x = sol.u
        if sp.type == :hopf
            return (parameter = x.p[1], omega = x.p[2], state = collect(x.u))
        else
            return (parameter = x.p, state = collect(x.u))
        end
    catch e
        return (error = sprint(showerror, e),)
    end
end

function codim1(name, F, u0, par, lens, pname, pmin, pmax; dir = 1)
    prob = BifurcationProblem(F, polish(F, u0, par), par, lens)
    br = continuation(prob, PALC(), opts(pmin, pmax; ds = dir * 0.005); bothside = false, normC = norminf)
    pts = []
    for (i, sp) in enumerate(br.specialpoint)
        sp.type == :endpoint && (push!(pts, (type = "endpoint", parameter = sp.param)); continue)
        turns = nothing
        if sp.idx > 1 && sp.idx < length(br)
            a, b = br.param[sp.idx - 1] - sp.param, br.param[min(sp.idx + 1, length(br))] - sp.param
            turns = sign(a) == sign(b)
        end
        nf = nothing
        if sp.type == :hopf
            try
                h = get_normal_form(br, i)
                nf = (omega = h.ω, b_re = real(h.nf.b), b_im = imag(h.nf.b), l1_from_b = real(h.nf.b) / h.ω)
            catch e
                nf = (error = sprint(showerror, e),)
            end
        end
        push!(pts, (type = String(sp.type), parameter = sp.param, interval = collect(sp.interval), state = collect(sp.x),
            turns = turns, refined = refine(br, i), normal_form = nf))
    end
    println(rpad(name, 12), join(["$(p.type)@$(round(p.parameter, sigdigits = 12))" for p in pts], "  "))
    (case = name, kind = "equilibria", parameter = pname, points = pts, steps = length(br))
end

function refine_bt(br, i, pname, p2name)
    br.specialpoint[i].type == :bt || return nothing
    try
        sol = BK.newton_bt(br, i; options = newton_tight, start_with_eigen = true)
        BK.converged(sol) || return nothing
        bt = sol.u
        return (parameter = getproperty(bt.params, Symbol(pname)), second = getproperty(bt.params, Symbol(p2name)), state = collect(bt.x0))
    catch e
        return (error = sprint(showerror, e),)
    end
end

function codim2(name, F, u0, par, lens, lens2, pname, p2name, pmin, pmax, curve; dir = 1, max_steps = 2000)
    prob = BifurcationProblem(F, polish(F, u0, par), par, lens)
    br = continuation(prob, PALC(), opts(pmin, pmax; ds = dir * 0.005, detect_bifurcation = 3); normC = norminf)
    want = curve == :fold ? (:fold, :bp) : (:hopf,)
    i = findfirst(sp -> sp.type in want, br.specialpoint)
    i === nothing && return (case = name, kind = "curve", error = "no seed")
    o2 = ContinuationPar(opts(-1e3, 1e3); ds = 0.005, dsmax = 0.02, max_steps = max_steps, detect_bifurcation = 1, n_inversion = 30,
        tol_param_bisection_event = 1e-16)
    brc = try
        continuation(br, i, lens2, o2; alg = PALC(tangent = Bordered()), start_with_eigen = true, detect_codim2_bifurcation = 2, update_minaug_every_step = 1,
            bothside = true, normC = norminf, bdlinsolver = MatrixBLS())
    catch e
        println(rpad(name, 12), "error: ", sprint(showerror, e)[1:min(end, 200)])
        return (case = name, kind = "curve", error = sprint(showerror, e)[1:min(end, 500)])
    end
    seed = (parameter = br.specialpoint[i].param, second = getproperty(par, Symbol(p2name)))
    pts = []
    for (j, sp) in enumerate(brc.specialpoint)
        ps = sp.printsol
        push!(pts, (type = String(sp.type), parameter = getproperty(ps, Symbol(pname)), second = getproperty(ps, Symbol(p2name)),
            state = collect(sp.x isa AbstractVector ? sp.x : sp.x.u), step = sp.step, refined = refine_bt(brc, j, pname, p2name)))
    end
    println(rpad(name, 12), join(["$(p.type)@($(round(p.parameter, sigdigits = 10)), $(round(p.second, sigdigits = 10)))" for p in pts], "  "))
    (case = name, kind = "curve", curve = String(curve), parameter = pname, second = p2name, seed = seed, points = pts, steps = length(brc))
end

# ---- the cases (as CASES in gates/bif_compare.py) ----
cubic(u, p) = [p.l + u[1] - u[1]^3]
schlogl(u, p) = [3u[1]^2 - u[1]^3 - 2u[1] + p.b]
bruss(u, p) = [p.A - (p.B + 1) * u[1] + u[1]^2 * u[2], p.B * u[1] - u[1]^2 * u[2]]
toggle(u, p) = [p.a / (1 + u[2]^2) - u[1], p.a / (1 + u[1]^2) - u[2]]
selkov(u, p) = [-u[1] + p.a * u[2] + u[1]^2 * u[2], p.b - p.a * u[2] - u[1]^2 * u[2]]
function catalytic(u, p)
    x, y, s = u
    z = 1 - x - y - s
    [2p.q1 * z^2 - 2p.q5 * x^2 - p.q3 * x * y, p.q2 * z - p.q6 * y - p.q3 * x * y, p.q4 * z - p.k * p.q4 * s]
end
# Edelstein-type, reduced by hand: C = T - E
edel(u, p) = [p.a + u[1]^2 - p.k * u[1] * u[2], -p.k * u[1] * u[2] + p.kc * (p.T - u[2])]
cusp(u, p) = [p.l1 + p.l2 * u[1] - u[1]^3]
bt(u, p) = [u[2], p.b1 + p.b2 * u[2] + u[1]^2 + p.s * u[1] * u[2]]

s_toggle = let s = 0.7; for _ in 1:100; s -= (s^3 + s - 1) / (3s^2 + 1); end; s end
x_schlogl = let x = -0.2; for _ in 1:100; x -= (3x^2 - x^3 - 2x - 0.5) / (6x - 3x^2 - 2); end; x end
cat_par = (q1 = 2.5, q2 = 2.204678, q3 = 10.0, q4 = 0.0675, q5 = 1.0, q6 = 0.1, k = 0.4)
cat_u0 = [0.001137, 0.891483, 0.062345]
edel_u0 = let X = 0.03; for _ in 1:100; f = 0.1 / X + 0.1 + X + X^2 - 3; X -= f / (-0.1 / X^2 + 1 + 2X); end; [X, (0.1 + X^2) / X] end

println("BifurcationKit ", pkgversion(BifurcationKit), "  Julia ", VERSION)
results = [
    codim1("cubic", cubic, [-1.3247179572447460], (l = -1.0,), (@optic _.l), "l", -1.0, 1.0),
    codim1("schlogl", schlogl, [x_schlogl], (b = -0.5,), (@optic _.b), "b", -0.5, 0.5),
    codim1("bruss", bruss, [1.0, 1.0], (A = 1.0, B = 1.0), (@optic _.B), "B", 1.0, 3.0),
    codim1("toggle", toggle, [s_toggle, s_toggle], (a = 1.0,), (@optic _.a), "a", 1.0, 3.0),
    codim1("selkov", selkov, [0.1, 0.1 / (0.08 + 0.01)], (a = 0.08, b = 0.1), (@optic _.b), "b", 0.1, 1.2),
    codim1("catalytic", catalytic, cat_u0, cat_par, (@optic _.q2), "q2", 0.8, 2.3; dir = -1),
    codim1("edelstein", edel, edel_u0, (a = 0.1, k = 1.0, kc = 1.0, T = 3.0), (@optic _.T), "T", 0.5, 3.0; dir = -1),
    codim2("cusp", cusp, [-1.3247179572447460], (l1 = -1.0, l2 = 1.0), (@optic _.l1), (@optic _.l2), "l1", "l2", -1.0, 1.0, :fold),
    codim2("bt", bt, [-1.0, 0.0], (b1 = -1.0, b2 = 0.5, s = 0.7), (@optic _.b1), (@optic _.b2), "b1", "b2", -1.0, 1.0, :fold; max_steps = 300),
    codim2("cat_fold", catalytic, cat_u0, cat_par, (@optic _.q2), (@optic _.k), "q2", "k", 0.8, 2.3, :fold; dir = -1, max_steps = 600),
    codim2("cat_hopf", catalytic, cat_u0, cat_par, (@optic _.q2), (@optic _.k), "q2", "k", 0.8, 2.3, :hopf; dir = -1, max_steps = 600),
]
out = (reference = "BifurcationKit $(pkgversion(BifurcationKit))", julia = string(VERSION), cases = results)
open(ARGS[1], "w") do io
    write(io, js(out), "\n")
end
println("done")
