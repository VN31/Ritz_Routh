# models/aoup_harmonic.jl — the AOUP in a harmonic trap: THE exact test bench.
#
# Physics:  ẋ = −r x + η ,   τ η̇ = −η + sqrt(2ε) ξ .   Everything is known in closed
# form (paper appendix "Analytical solutions"), so we validate each solver piece
# without ever debugging physics and method at the same time.
#
# CODE TIME MAP (t_phys = τ · t_code, the "rescaled" map):
#   f⁻_code = τ(−r x + η),  f⁺_code = −η  (OU rate = 1),  S_phys = τ · S_code.
# Point: the OM block keeps O(1) stiffness whatever τ is.
# The multiplier follows: p_code = (1/τ) ∂x S_phys  (checked by anchor T1).

aoup_joint(r, τ; xa, xb, ηa, ηb) = (; dx = 1, dη = 1, r, τ, γ = τ, marginal = false,
    fminus = (x, η) -> [τ * (-r * x[1] + η[1])],
    fplus  = (x, η) -> [-η[1]],
    xa = [xa], xb = [xb], ηa = [ηa], ηb = [ηb])

# marginal (non-Markovian): x pinned xa→xb, η endpoints FREE, initial weight τη_i²
# (code bw=1 since γ=τ). Anchor: S_NM(x_f)=r(1+rτ)x_f² (=2 at r=τ=x_f=1), arrival on
# the nullcline η=r x_f.
aoup_marginal(r, τ; xa, xb) = (; dx = 1, dη = 1, r, τ, γ = τ, marginal = true, bw = 1.0,
    fminus = (x, η) -> [τ * (-r * x[1] + η[1])],
    fplus  = (x, η) -> [-η[1]],
    xa = [xa], xb = [xb], ηa = [0.0], ηb = [0.0]) # η BC init to 0, but free at the ends in the solver

# optimal noise at arrival (node s=+1): should land on the nullcline η=r·x_f
diagnostics_nullcline(ops, sys, r) = (; ηf = r.αη[end, 1], ηcible = sys.r * sys.xb[1])

# ── exact solutions ────────────────────────────────────────────────────────────
# joint quasipotential: S_phys(z) = zᵀ Σ⁻¹ z, z = (x, η)
Siginv(r, τ) = [r*(1+r*τ)^2    -r*τ*(1+r*τ);
                -r*τ*(1+r*τ)    τ*(1+r*τ)]
S_exact(r, τ, z) = z' * Siginv(r, τ) * z

# UPHILL flow ż = Ã z (eigenvalues r and 1/τ: the two growing modes; Ã ≠ −A: the
# system is irreversible, the uphill path is NOT the reversed relaxation)
Atilde(r, τ) = [-r              1.0;
                -2r*(1+r*τ)/τ   (1+2r*τ)/τ]

# exact multiplier in code units: p = Π_x/τ = (2 Σ⁻¹ z)_x / τ
p_exact_code(r, τ, z) = (2 / τ) * (Siginv(r, τ) * z)[1]

# ── exact paths sampled on the LGL nodes ──────────────────────────────────────
# Uphill: z(t) = e^{Ãt} z_f, t ≤ 0, marched backward until |z| < z0norm, nodes
# placed at ~constant arc. TWO method points:
#   • the on-shell action is reparametrisation invariant: any smooth node placement
#     ALONG the orbit gives the same action;
#   • but the nodal VALUES must be exact: spectral differentiation amplifies nodal
#     noise as O(n²), so linearly interpolating a polyline (error ~1e-6) ruins x'
#     (~1e-3) and thus the residual Cq. The polyline is therefore only used to build
#     the arc -> time map; each node is then evaluated EXACTLY by z_j = e^{Ã t_j} z_f.
# Also returns z0 (actual start) for the exact offset S(z_f) − S(z0).
function uphill_on_lgl(r, τ, zf, ops; z0norm = 0.05, dt = 2e-4)
    Ã = Atilde(r, τ)
    E = exp(-Ã .* dt)                        # one EXACT backward time step
    zs = [float.(collect(zf))]
    while sqrt(dotc(zs[end], zs[end])) > z0norm
        push!(zs, E * zs[end])
        length(zs) > 10^7 && error("uphill too long: lower dt or z0norm")
    end
    K = length(zs)
    reverse!(zs)                              # order z0 -> zf; t at point k: −(K−k)·dt
    ℓ = zeros(K)                              # cumulative arc length (map ℓ -> t)
    for k in 2:K
        d = zs[k] .- zs[k-1]
        ℓ[k] = ℓ[k-1] + sqrt(dotc(d, d))
    end
    N = ops.N
    αx = zeros(N, 1); αη = zeros(N, 1); βp = zeros(N, 1)
    for (j, u) in enumerate(ops.u)
        tgt = ℓ[end] * (u + 1) / 2            # target arc at node j
        k = clamp(searchsortedlast(ℓ, tgt), 1, K - 1)
        θ = (tgt - ℓ[k]) / max(ℓ[k+1] - ℓ[k], 1e-300)
        tj = -(K - (k + θ)) * dt              # corresponding time (approximate map)
        z = exp(Ã .* tj) * zs[end]            # ... but EXACT point on the orbit
        αx[j, 1] = z[1]; αη[j, 1] = z[2]
        βp[j, 1] = p_exact_code(r, τ, z)
    end
    αx[1, 1] = zs[1][1]; αη[1, 1] = zs[1][2]  # start = exact z0 (consistent with the offset)
    (αx, αη, βp, zs[1])
end

# Downhill: pure relaxation from (−1, 0): η ≡ 0, p ≡ 0, x goes from −1 to −δ in a
# straight line (the arc IS the x coordinate). Its action must be ≈ 0: this tests
# the mechanism "the penalty ρ|f⁻|² keeps λ* finite on the free segments".
function relax_on_lgl(r, ops; δ = 1e-3)
    N = ops.N
    αx = zeros(N, 1); αη = zeros(N, 1); βp = zeros(N, 1)
    for (j, u) in enumerate(ops.u)
        αx[j, 1] = -1 + (u + 1) / 2 * (1 - δ)
    end
    (αx, αη, βp)
end
