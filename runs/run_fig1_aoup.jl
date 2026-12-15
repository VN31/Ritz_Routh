####################################################################################
# runs/run_fig1_aoup.jl — FIGURE 1 of the paper: the harmonic AOUP, the exact benchmark.
#
#  (a) JOINT instantons (extended Markovian) in the (x,η) plane: r=τ=1,
#      (−1,0) -> (1,η_f) for η_f ∈ {−0.3, 0, +0.3}, over the drift field,
#      against the analytic orbits (relaxation + uphill flow Ã).
#  (b) MARGINAL instantons (non-Markovian): x: 0 -> 1 at τ=1, r ∈ {1, 1/3},
#      η endpoints free -> arrival on the nullcline η = r·x (stars).
#  (c) stationary distribution: P_st ∝ e^{−S_NM/2ε} from the computed actions
#      (dots) against the exact Gaussian law, 3 pairs (r,τ), ε=0.2.
#
#  Every solve prints its gap to the EXACT solution (that is this figure's role:
#  the paper presents it as "recovered to arbitrary precision").
#  Data -> data/fig1_aoup.jls ; REPLOT=1 to replot without solving.
#  Figure -> figs/fig1_aoup.png (+ .pdf).
####################################################################################
include(joinpath(@__DIR__, "..", "env.jl"))
include(joinpath(@__DIR__, "..", "core", "core.jl"))
include(joinpath(@__DIR__, "..", "models", "aoup_harmonic.jl"))
using Plots, LaTeXStrings, Serialization
gr(); default(fontfamily = "Computer Modern", framestyle = :box, grid = false,
              legendfontsize = 8, guidefontsize = 12, tickfontsize = 9)

const DATA = joinpath(@__DIR__, "..", "data", "fig1_aoup.jls")
const FIGS = joinpath(@__DIR__, "..", "figs")
const REPLOT = get(ENV, "REPLOT", "") == "1"

# analytic uphill orbit towards zf (for overlays) + relaxation
function orbit(r, τ, zf; dt = 1e-3, z0 = 1e-4)
    Ã = Atilde(r, τ); E = exp(-Ã .* dt)
    zs = [float.(collect(zf))]
    while norm(zs[end]) > z0 && length(zs) < 10^6
        push!(zs, E * zs[end])
    end
    reverse!(zs)
    (getindex.(zs, 1), getindex.(zs, 2))
end
relax(r, x0; T = 12.0, m = 300) = ([x0 * exp(-r * t) for t in range(0, T, m)], zeros(m))

# ── computations ──────────────────────────────────────────────────────────────
if !REPLOT
    res = Dict{Symbol, Any}()
    par = par_default()                                  # λmin=1e-3
    # (a) joints, r=τ=1: SIMPLE path (no arrival loop) -> n=24 is enough, like
    # non-degenerate Maier–Stein. Two passes: (1) rough out at gtol=1e-5;
    # (2) polish at gtol=1e-7 with the preconditioner FROZEN (pfreq=Inf: near the
    # fixed point L no longer moves, freezing it is free). Steps (0.4, 1.0),
    # CONSTANT across the passes (verified best on all particle anchors).
    n = 24; ops = build_ops(n)
    solve2(ηf; init) = begin
        s = aoup_joint(1.0, 1.0; xa = -1.0, xb = 1.0, ηa = 0.0, ηb = ηf)
        r1 = solve(ops, s, par; precond = :dense, mand = 6, ηx = 0.4, ηp = 1.0,
                   nsteps = 4000, gtol = 1e-5, patience = 200, init = init)
        solve(ops, s, par; precond = :dense, mand = 6, ηx = 0.4, ηp = 1.0,
              nsteps = 4000, gtol = 1e-7, patience = 200, pfreq = Inf,
              init = (r1.αx, r1.αη, r1.βp))
    end
    sj = Dict{Float64, Any}()
    sj[0.0] = solve2(0.0; init = nothing)
    for ηf in (-0.3, 0.3)
        sj[ηf] = solve2(ηf; init = (sj[0.0].αx, sj[0.0].αη, sj[0.0].βp))
    end
    for ηf in (-0.3, 0.0, 0.3)
        Sx = S_exact(1.0, 1.0, [1.0, ηf])                # the downhill (−1,0)->(0,0) is free
        @printf("(a) η_f=%+.1f : S=%.5f  exact=%.5f  (gap %.1e)  R=%.1e  conv=%s\n",
                ηf, sj[ηf].Sphys, Sx, abs(sj[ηf].Sphys - Sx) / Sx, sj[ηf].R, sj[ηf].conv)
    end
    res[:joint] = Dict(ηf => (αx = sj[ηf].αx, αη = sj[ηf].αη, S = sj[ηf].Sphys) for ηf in keys(sj))
    res[:joint_n] = n

    # (b) marginals, τ=1, r ∈ {1, 1/3}
    nm = 28; opsm = build_ops(nm)
    marg = Dict{Float64, Any}()
    for r in (1.0, 1/3)
        rr = solve(opsm, aoup_marginal(r, 1.0; xa = 0.0, xb = 1.0), par;
                   precond = :dense, mand = 6, ηx = 0.4, ηp = 1.0,
                   nsteps = 30000, gtol = 1e-7, patience = 6000)
        Sx = r * (1 + r * 1.0)
        @printf("(b) r=%.3f : S_NM=%.6f  exact=%.6f  η_f=%.4f (nullcline %.4f)\n",
                r, rr.Sphys, Sx, rr.αη[end, 1], r * 1.0)
        marg[r] = (αx = rr.αx, αη = rr.αη, S = rr.Sphys)
    end
    res[:marg] = marg; res[:marg_n] = nm

    # (c) S_NM(x_f) for three pairs (r,τ), x_f ∈ {0.3, 0.6, 0.9, 1.2}
    xfs = (0.3, 0.6, 0.9, 1.2)
    pts = Dict{Tuple{Float64, Float64}, Vector{Float64}}()
    for (r, τ) in ((1.0, 0.5), (1.0, 2.0), (1/3, 1.0))
        Ss = Float64[]
        st = nothing
        for xf in xfs                                    # continuation in x_f
            rr = solve(opsm, aoup_marginal(r, τ; xa = 0.0, xb = xf), par;
                       precond = :dense, mand = 6, ηx = 0.4, ηp = 1.0,
                       nsteps = 30000, gtol = 1e-7, patience = 6000,
                       init = st)
            st = (rr.αx, rr.αη, rr.βp)
            push!(Ss, rr.Sphys)
            @printf("(c) r=%.3f τ=%.1f x_f=%.1f : S=%.6f  exact=%.6f\n",
                    r, τ, xf, rr.Sphys, r * (1 + r * τ) * xf^2)
        end
        pts[(r, τ)] = Ss
    end
    res[:stat] = pts; res[:xfs] = collect(xfs)
    serialize(DATA, res)
    println("data -> $DATA")
end

# ── figure ────────────────────────────────────────────────────────────────────
res = deserialize(DATA)

# (a) (x,η) plane + drift field + analytics
ops = build_ops(res[:joint_n])
sf = collect(range(-1, 1, 400)); Bf = interp_matrix(ops.u, sf)
pa = plot(xlabel = L"x", ylabel = L"\eta", xlims = (-1.35, 1.6), ylims = (-0.45, 1.7),
          legend = :topleft, aspect_ratio = :equal)
for x in range(-1.3, 1.55, 15), η in range(-0.4, 1.65, 11)     # drift (grey arrows)
    u = η - x; v = -η; nn = hypot(u, v) + 1e-9
    plot!(pa, [x, x + 0.09u / nn], [η, η + 0.09v / nn], c = RGB(0.72, 0.72, 0.72),
          lw = 0.8, label = false)
end
cols = Dict(-0.3 => :seagreen, 0.0 => :navy, 0.3 => :darkorange)
for ηf in (-0.3, 0.0, 0.3)
    st = res[:joint][ηf]
    plot!(pa, Bf * st.αx[:, 1], Bf * st.αη[:, 1], lw = 2.6, c = cols[ηf],
          label = L"\eta_f=%$(ηf)")
    xe, ηe = orbit(1.0, 1.0, [1.0, ηf])
    plot!(pa, xe, ηe, lw = 1.3, ls = :dash, c = :black, label = (ηf == -0.3 ? "analytic" : false))
end
xr, ηr = relax(1.0, -1.0)
plot!(pa, xr, ηr, lw = 1.3, ls = :dash, c = :black, label = false)
scatter!(pa, [0.0], [0.0], c = :red, ms = 6, label = false)
scatter!(pa, [-1.0, 1.0], [0.0, 0.0], c = :black, ms = 4, label = false)
annotate!(pa, -1.2, 1.6, text("(a)", 10))

# (b) marginals + nullclines + arrival stars
opsm = build_ops(res[:marg_n]); Bm = interp_matrix(opsm.u, sf)
pb = plot(xlabel = L"x", ylabel = L"\eta", legend = :topleft,
          xlims = (-0.05, 1.1), ylims = (-0.05, 1.5))
for (c, r) in ((:navy, 1.0), (:darkorange, 1/3))
    st = res[:marg][r]
    rlab = r == 1.0 ? "1" : "1/3"
    plot!(pb, Bm * st.αx[:, 1], Bm * st.αη[:, 1], lw = 2.6, c = c, label = L"r=%$rlab")
    xe, ηe = orbit(r, 1.0, [1.0, r])
    plot!(pb, xe, ηe, lw = 1.3, ls = :dash, c = :black, label = (r == 1.0 ? "analytic" : false))
    plot!(pb, [0, 1.08], r .* [0, 1.08], ls = :dot, c = c, alpha = 0.7, label = false)
    scatter!(pb, [1.0], [r], c = c, m = :star5, ms = 9, msw = 0.6, label = false)
end
scatter!(pb, [0.0], [0.0], c = :red, ms = 5, label = false)
annotate!(pb, 1.04, 1.43, text("(b)", 10))

# (c) P_st(x): exact law vs instanton points
ε = 0.2
pc = plot(xlabel = L"x", ylabel = L"P_{\mathrm{st}}(x)", yscale = :log10,
          legend = :topright, ylims = (1e-6, 5))
colsP = Dict((1.0, 0.5) => :blue, (1.0, 2.0) => :darkorange, (1/3, 1.0) => :green)
xg = collect(range(-1.45, 1.45, 400))
for ((r, τ), Ss) in res[:stat]
    k = r * (1 + r * τ); Nn = sqrt(k / (2π * ε))
    rlab = r == 1.0 ? "1" : "1/3"
    plot!(pc, xg, Nn .* exp.(-k .* xg .^ 2 ./ (2ε)), lw = 2, c = colsP[(r, τ)],
          label = L"r=%$rlab,\ \tau=%$(τ)")
    Pn = Nn .* exp.(-Ss ./ (2ε))
    scatter!(pc, res[:xfs], Pn, c = colsP[(r, τ)], ms = 5, msw = 0.5, label = false)
    scatter!(pc, -res[:xfs], Pn, c = colsP[(r, τ)], ms = 5, msw = 0.5, label = false)
end
scatter!(pc, [NaN], [NaN], c = :black, ms = 5, label = "instanton")
annotate!(pc, -1.32, 1.8, text("(c)", 10))

lay = @layout [a{0.42w} b{0.29w} c{0.29w}]
fig = plot(pa, pb, pc, layout = lay, size = (1560, 460), dpi = 300,
           left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
savefig(fig, joinpath(FIGS, "fig1_aoup.png"))
savefig(fig, joinpath(FIGS, "fig1_aoup.pdf"))
println("figure -> figs/fig1_aoup.png (+ .pdf)")
