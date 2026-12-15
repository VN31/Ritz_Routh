# core/action.jl — the augmented action density, the action, and diagnostics.
#
# A MODEL is a NamedTuple `sys` with (at least):
#   dx, dη               dimensions of the constrained block x and noisy block η
#   fminus(x,η) -> vec   f⁻: deterministic dynamics (constraint  ẋ = f⁻)
#   fplus(x,η)  -> vec   f⁺: drift of the noisy block (OM cost  ½|η̇ − f⁺|²)
#   xa, xb, ηa, ηb       Dirichlet data at s = ∓1
#   γ                    conversion factor S_phys = γ · S_code (time map)
#
# The STATE is three nodal arrays (rows = LGL nodes, columns = components):
#   αx (N×dx)  constrained path, rows 1 and N pinned by the BCs
#   αη (N×dη)  noisy path
#   βp (N×dx)  multiplier p (all rows free, never a BC)
#
# ROUTHIAN density per quadrature node (paper, on-shell augmented Routhian):
#   Routhnode = [ ½|Cη|² + p·Cq + (ρ/2)|Cq|² ] / λ ,
#   Cη = λη' − f⁺  (Onsager–Machlup residual),  Cq = λx' − f⁻  (constraint residual),
#   λ = λ*(W,G) recomputed INSIDE the density -> any derivative of the density
#   carries the chain ∂λ*/∂state automatically: nothing to differentiate by hand.

# non-conjugating inner product: compatible with the complex-step gradient
# (dot() conjugates -> breaks analyticity; S(z + ih e) must stay holomorphic).
# Explicit loop: sum(a.*b) would allocate a temporary on EVERY call (6 per
# Routhnode) — here zero allocation.
function dotc(a, b)
    s = zero(promote_type(eltype(a), eltype(b)))
    @inbounds for i in eachindex(a, b)
        s += a[i] * b[i]
    end
    s
end

# ── NOISE METRIC b⁺ (multiplicative noise) ────────────────────────────────────
# Paper notation: the noisy block carries the metric b⁺ (the diffusion-tensor
# weight, pseudo-inverse of the covariance on the forced directions) that weighs
# norms: |v|²_{b⁺} = vᵀ b⁺ v. ADDITIVE noise <=> b⁺ = Id (default).
# Interface: the model OPTIONALLY provides sys.Gsqrt(x,η,v) -> (b⁺)^{1/2}·v (the
# ROOT, not b⁺); we use it everywhere via |v|²_{b⁺} = |Gsqrt·v|². One entry point
# -> action and preconditioner stay consistent, and for a multiplicative b⁺(x,η)
# the chain ∂b⁺/∂z rides along in the complex-step (like λ*). Gsqrt must be
# ANALYTIC (the scalar √s₀·v case is trivial).
gsqrt(sys, x, η, v) = haskey(sys, :Gsqrt) ? sys.Gsqrt(x, η, v) : v

# the density at one quadrature node; x, η, x', η', p = vectors at that node
function Routhnode(x, η, xp, ηp, p, sys, par)
    fm = sys.fminus(x, η)
    fp = sys.fplus(x, η)
    ρ = 1 / par.ε
    sfp = gsqrt(sys, x, η, fp)                    # b⁺^{1/2}·f⁺
    sηp = gsqrt(sys, x, η, ηp)                    # b⁺^{1/2}·η'
    W = dotc(sfp, sfp) + ρ * dotc(fm, fm) - 2 * dotc(p, fm)   # |f⁺|²_b⁺ + ρ|f⁻|² − 2p·f⁻
    G = dotc(sηp, sηp) + ρ * dotc(xp, xp)                     # |η'|²_b⁺ + ρ|x'|²
    λ = reparam(W, G, par)
    Cη = λ .* ηp .- fp
    Cq = λ .* xp .- fm
    sCη = gsqrt(sys, x, η, Cη)
    (0.5 * dotc(sCη, sCη) + dotc(p, Cq) + 0.5 * ρ * dotc(Cq, Cq)) / λ   # ½|Cη|²_b⁺ + p·Cq + ρ/2|Cq|²
end

# nodal state -> (x, η, x', η', p) on the quadrature grid (nq×d arrays)
fields(αx, αη, βp, ops) = (ops.B * αx, ops.B * αη, ops.Ds * αx, ops.Ds * αη, ops.B * βp)

# action in code units: S_code = Σ_i w_i · dens_i  (physical: S_phys = sys.γ · S_code)
function action(αx, αη, βp, ops, sys, par)
    X, H, Xp, Hp, P = fields(αx, αη, βp, ops)
    S = 0.0
    @views for i in 1:ops.nq
        S += ops.w[i] * real(Routhnode(X[i, :], H[i, :], Xp[i, :], Hp[i, :], P[i, :], sys, par))
    end
    S
end

# ── MARGINAL mode (non-Markovian problem) ─────────────────────────────────────
# Only x is observed: the η endpoints are FREE (they become unknowns), and the
# bath's initial state, drawn from its stationary law, adds the weight bw·η(−1)²
# to the objective (code units; physical = γ·bw·η_i², see notes_aoup_exact.tex §7:
# for the AOUP in the rescaled map, bw=1 ⟺ the weight τη_i²).
ismarg(sys) = get(sys, :marginal, false)
bwcode(sys) = get(sys, :bw, 1.0)

# the objective actually optimised = path action + optional endpoint weight
objective(αx, αη, βp, ops, sys, par) =
    action(αx, αη, βp, ops, sys, par) + (ismarg(sys) ? bwcode(sys) * αη[1, 1]^2 : 0.0)

# λ*(s) at the quadrature points (for diagnostics)
function lamnodes(αx, αη, βp, ops, sys, par)
    X, H, Xp, Hp, P = fields(αx, αη, βp, ops)
    ρ = 1 / par.ε
    λ = zeros(ops.nq)
    @views for i in 1:ops.nq
        x = X[i, :]; η = H[i, :]
        fm = sys.fminus(x, η); fp = sys.fplus(x, η)
        sfp = gsqrt(sys, x, η, fp); sηp = gsqrt(sys, x, η, Hp[i, :])
        W = dotc(sfp, sfp) + ρ * dotc(fm, fm) - 2 * dotc(P[i, :], fm)
        G = dotc(sηp, sηp) + ρ * dotc(Xp[i, :], Xp[i, :])
        λ[i] = reparam(W, G, par)
    end
    λ
end

# ── numerical parameters (ε = penalty/augmentation; λmin,λmax,q,δ = reparam).
#    ρ = 1/ε = 20 for ALL systems in the paper. Only λmin is problem-dependent:
#    1e-3 = default (horizon T≤2/λmin long enough for paths to linger near fixed
#    points); going lower needs raising n BY CONTINUATION (else resolution
#    starvation). For real-time mode, pass realtime=true and T. ──────────────────
par_default(; kw...) = merge((; ε = 0.05, λmin = 1e-3, λmax = 50.0, q = 6.0,
                               δW = 1e-8, δG = 1e-12), (; kw...))

# STRONG constraint residual R = max |λx' − f⁻|: THE physical certificate.
# (Stationarity in p only kills the projections of Cq onto the basis — the WEAK
# residual; R measures what the resolution has not yet captured, and should fall
# spectrally with n.)
function cresid(αx, αη, βp, ops, sys, par)
    X, H, Xp, _, _ = fields(αx, αη, βp, ops)
    λ = lamnodes(αx, αη, βp, ops, sys, par)
    R = 0.0
    @views for i in 1:ops.nq
        R = max(R, maximum(abs.(λ[i] .* Xp[i, :] .- sys.fminus(X[i, :], H[i, :]))))
    end
    R
end

# the standard certificate, printed by every run: action, strong residual, λ range
# (is the clip active?), physical horizon T* = ∫ ds/λ.
function certificat(αx, αη, βp, ops, sys, par; label = "")
    λ = lamnodes(αx, αη, βp, ops, sys, par)
    S = objective(αx, αη, βp, ops, sys, par)
    (; label, Scode = S, Sphys = sys.γ * S,
       R = cresid(αx, αη, βp, ops, sys, par),
       λlo = minimum(λ), λhi = maximum(λ),
       floor_actif = minimum(λ) < 1.15 * par.λmin,
       Tstar = sum(ops.w ./ λ))
end
