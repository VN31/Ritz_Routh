# core/gda.jl — the loop: gradient descent–ascent (GDA) on the saddle point.
#
# The instanton is min over (x,η), max over p. The simplest flow whose fixed points
# are the saddle points of S:
#     ẋ,η̇ = −∇_{x,η} S     (descent, IMEX preconditioned)
#     ṗ    = +∇_p S         (ascent, explicit "Uzawa")
# The ρ augmentation makes this saddle locally attractive (a proper min–max); the
# preconditioner handles the stiffness; Anderson accelerates.
#
# Three clocks not to confuse: t (physical time, eliminated by λ), s ∈ [−1,1]
# (path parameter, the nodes), θ (ALGORITHMIC time, the iterations below).

# free nodes by mode. x: always Dirichlet at both ends. η: pinned (joint) or free
# (marginal). p: all rows, never a BC.
free_x(ops) = 2:ops.n
free_η(ops, sys) = ismarg(sys) ? (1:ops.N) : (2:ops.n)

function setbc!(αx, αη, sys, N)
    for k in 1:sys.dx; αx[1, k] = sys.xa[k]; αx[N, k] = sys.xb[k]; end
    ismarg(sys) && return                       # marginal: η endpoints free
    for k in 1:sys.dη; αη[1, k] = sys.ηa[k]; αη[N, k] = sys.ηb[k]; end
end

# default init: x linear ramp between BCs; η small Gaussian bump (NEVER η≡0, which
# sits exactly on the noise degeneracy); p=0.
function init_default(ops, sys; A = 0.5, width = 0.6)
    N = ops.N
    αx = zeros(N, sys.dx); αη = zeros(N, sys.dη); βp = zeros(N, sys.dx)
    t = (ops.u .+ 1) ./ 2
    for k in 1:sys.dx; αx[:, k] = sys.xa[k] .+ (sys.xb[k] - sys.xa[k]) .* t; end
    for k in 1:sys.dη
        αη[:, k] = sys.ηa[k] .+ (sys.ηb[k] - sys.ηa[k]) .* t .+ A .* exp.(-(ops.u ./ width) .^ 2)
    end
    setbc!(αx, αη, sys, N)
    (αx, αη, βp)
end

"""
    solve(ops, sys, par; ηx, ηp, precond, mand, nsteps, gtol, Stol, patience,
          pfreq, init, verbose)

Returns (; αx, αη, βp, S, Sphys, g, R, iters, rebuilds, conv, hist); `hist` = (S, g)
per iteration. `precond` ∈ (:none, :dense). Keeps the BEST iterate in gradient.
`rebuilds` = number of preconditioner rebuilds actually done. `pfreq=Inf` ->
preconditioner built once then FROZEN (a polishing pass).

`pfreq` = preconditioner rebuild cadence (GN blocks + LU), every pfreq iterations.
Why 10 is a good default — three forces:
  • COST (measured, AOUP n=28/56): one rebuild = column-by-column complex-step
    Jacobians ≈ 12–30 × the cost of ONE gradient (≈ (nx+nη) residual sweeps vs 5
    for the gradient); the LU and the apply M\\g are negligible (≤ 0.2 gradient).
    So pfreq=1 -> each iteration costs ~13–31 gradients (unusable); pfreq=10 -> ~2–4;
    pfreq=50 -> ~1.2. It is the ASSEMBLY that costs, never the "inversion".
  • STALENESS: a stale M NEVER moves the fixed point (exact gradient on the RHS), it
    only degrades the rate. The state moves fast early (transient) then crawls:
    pfreq=10 protects the transient. We EXPLOIT this with TWO PASSES rather than an
    auto-freeze (fragile: one tiny transient step would freeze L at a bad state):
    pass 1 pfreq=10 to rough out, pass 2 pfreq=Inf (L frozen at pass-1's good point,
    fresh Anderson) to polish — free, a frozen M does not move the fixed point.
  • ANDERSON: acceleration assumes a STABLE fixed-point map z→Φ(z); changing M
    changes Φ. pfreq (10) ≳ Anderson memory (m=6) keeps Φ nearly constant over the
    secant window. (A SHARP change of Φ — reparam, new ηx (M = I+ηx·L holds it!) —
    would need an Anderson reset.)
"""
function solve(ops, sys, par; ηx = 0.3, ηp = 0.25, precond = :dense, mand = 6,
               nsteps = 40000, gtol = 1e-5, Stol = 1e-9, patience = 2000,
               pfreq = 10, init = nothing, verbose = false, printevery = 2000)
    N = ops.N
    Ix = free_x(ops); Iη = free_η(ops, sys)
    αx, αη, βp = init === nothing ? init_default(ops, sys) : deepcopy(init)
    setbc!(αx, αη, sys, N)

    nx = length(Ix) * sys.dx; nη = length(Iη) * sys.dη
    pack() = vcat(vec(αx[Ix, :]), vec(αη[Iη, :]), vec(βp))
    function unpack!(z)
        αx[Ix, :] = reshape(z[1:nx], length(Ix), sys.dx)
        αη[Iη, :] = reshape(z[nx+1:nx+nη], length(Iη), sys.dη)
        βp[:, :]  = reshape(z[nx+nη+1:end], N, sys.dx)
    end

    aa = anderson(mand)
    # Mx, Mη = the LU factorisations of the two preconditioner blocks, M = I + ηx·L
    # (one per field: x and η). Applied by pc_apply(M,g) = M\g (2 triangular solves).
    # `nothing` = not built yet (lazy init on iteration 1, refreshed every pfreq);
    # stays `nothing` if precond=:none -> pc_apply returns g as-is (bare descent).
    Mx = Mη = nothing
    hist = (S = Float64[], g = Float64[])
    best = (g = Inf, αx = copy(αx), αη = copy(αη), βp = copy(βp), S = NaN)
    glast = NaN; conv = :maxiter; stall = 0; Sprev = NaN
    nbuild = 0                                      # number of preconditioner rebuilds

    for k in 1:nsteps
        # ── gradient (+ NaN guard) ────────────────────────────────────────────
        gx, gη, gp = grads(αx, αη, βp, ops, sys, par)
        glast = sqrt(norm(gx[Ix, :])^2 + norm(gη[Iη, :])^2 + norm(gp)^2)
        all(isfinite, gx) && all(isfinite, gη) && all(isfinite, gp) || (conv = :nan; break)

        # ── update the preconditioner: every pfreq iterations (pfreq=Inf -> once,
        #    at k=1: FROZEN preconditioner, e.g. a polishing pass). ──────────────
        (k - 1) % pfreq == 0 &&
            ((Mx, Mη) = build_precond(precond, αx, αη, βp, ops, sys, par, ηx, Ix, Iη); nbuild += 1)

        # ── optimisation step: IMEX descent (x,η), ascent (p), Anderson ───────
        z = pack()                                     # state BEFORE the step (flat vector)
        αx[Ix, :] .-= ηx .* reshape(pc_apply(Mx, vec(gx[Ix, :])), length(Ix), sys.dx)   # preconditioned descent
        αη[Iη, :] .-= ηx .* reshape(pc_apply(Mη, vec(gη[Iη, :])), length(Iη), sys.dη)
        βp .+= ηp .* gp                                                                 # explicit ascent
        znew = pack()                                  # state AFTER = Φ(z), the fixed-point map
        unpack!(mix!(aa, z, znew))                     # Anderson: correct via the last m pairs (z,Φ(z))
        setbc!(αx, αη, sys, N)
        all(isfinite, αx) && maximum(abs, αx) < 1e3 || (conv = :blowup; break)

        # ── save state: histories + best iterate (in g) ──────────────────────
        S = objective(αx, αη, βp, ops, sys, par)
        push!(hist.S, sys.γ * S); push!(hist.g, glast)
        glast < best.g && (best = (g = glast, αx = copy(αx), αη = copy(αη), βp = copy(βp), S = S))
        verbose && (k == 1 || k % printevery == 0) &&
            @printf("  %6d  S=%.7f  g=%.2e\n", k, sys.γ * S, glast)

        # ── stop? gradient under tolerance, or action on a plateau ────────────
        glast < gtol && (conv = :gtol; break)
        if k % 100 == 0
            !isnan(Sprev) && abs(S - Sprev) < Stol && (stall += 1; stall ≥ patience ÷ 100 && (conv = :plateau; break))
            abs(S - Sprev) ≥ Stol && (stall = 0); Sprev = S
        end
    end

    (αx, αη, βp) = (best.αx, best.αη, best.βp)
    (; αx, αη, βp, S = best.S, Sphys = sys.γ * best.S, g = best.g,
       R = cresid(αx, αη, βp, ops, sys, par), iters = length(hist.g), rebuilds = nbuild, conv, hist)
end
