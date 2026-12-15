# core/precond.jl — the IMEX preconditioner (dense). Why it exists:
#
# The (x,η) descent is a diffusion in s whose stiffest mode (the finest polynomial
# structure) relaxes at rate ~ρ·λ·n⁴. A stable EXPLICIT step needs ηx < 2/(that
# rate): vanishingly small -> millions of iterations (we SEE it at step 4). IMEX
# remedy: treat the stiff part implicitly.
#
# A backward-Euler descent step on the linearised stiff block L reads
#     (I + ηx L) z⁺ = (I + ηx L) z − ηx ∇S(z)     <=>    z⁺ = z − ηx (I+ηx L)⁻¹ ∇S(z),
# i.e. a descent PRECONDITIONED by M = I + ηx L. Two consequences:
#   • backward-Euler is A-stable -> the step is no longer limited by L;
#   • the EXACT gradient is on the RHS -> the fixed point ∇S=0 is untouched whatever
#     L is. So L can be a convenient APPROXIMATION of the stiff part.
#
# WHICH L? The residual curvature at frozen λ, EXACTLY the appendix formula of the
# paper (Eq. "preconditioned GDA step", 𝒦±). At frozen λ the residuals are LINEAR
# in the state -> L is known in closed form; only the LOCAL drift Jacobians
# J̄ = ∂f/∂state (small d×d per node) are model-dependent. With the 4 blocks
# J̄^±_± = ∂f^{±}/∂(x or η) and Ω = w/λ:
#
#   L_η (noisy block)      = (λDs − ∂f⁺/∂η·B)ᵀ Ωb⁺ (λDs − ∂f⁺/∂η·B)      [noise cost]
#                            + ρ (∂f⁻/∂η·B)ᵀ Ω (∂f⁻/∂η·B)                [constraint response]
#   L_x (constrained block)= (∂f⁺/∂x·B)ᵀ Ωb⁺ (∂f⁺/∂x·B)                   [noise response]
#                            + ρ (λDs − ∂f⁻/∂x·B)ᵀ Ω (λDs − ∂f⁻/∂x·B)    [penalty]
#
# Each term is (operator)ᵀΩ(operator) -> L positive definite by construction (a
# valid descent metric). The CROSS terms (constraint response in L_η, noise
# response in L_x) are kept for fidelity to the paper. What is STIFF in λDs − J̄B:
# the spectral derivative λDs (~λ·n⁴: two λ from the square (λDs)², one 1/λ from
# Ω=w/λ -> net λ¹; ‖Ds‖~n²) and the Laplacian in J̄ for fields (Dk²); the O(1)
# reaction is not (dropping it = the :stiff variant, longer freezing; kept here).
#
# The Jacobians J̄: PROVIDED by the model if present (sys.dfm_dx, dfm_dη, dfp_dx,
# dfp_dη: (x,η)->matrix), ELSE complex-step of the drift (generic).
#
# "inversion" = LU factorisation ONCE, then two triangular solves per apply (M \ g).
# We never form an inverse explicitly.

# local Jacobian of a drift f w.r.t. `arg` (:x/:η), by complex-step of the drift
# alone (fallback). Returns a (length(f) × d) matrix.
function drift_jac_cs(f, x, η, arg, d)
    m = length(f(x, η)); J = zeros(m, d)
    if arg === :x
        xc = complex(x)
        for b in 1:d; xc[b] += 1e-30im; J[:, b] = imag.(f(xc, η)) .* 1e30; xc[b] = x[b]; end
    else
        ηc = complex(η)
        for b in 1:d; ηc[b] += 1e-30im; J[:, b] = imag.(f(x, ηc)) .* 1e30; ηc[b] = η[b]; end
    end
    J
end
# model Jacobian if provided (key `key`), else complex-step
localjac(sys, key, f, x, η, arg, d) =
    haskey(sys, key) ? getproperty(sys, key)(x, η) : drift_jac_cs(f, x, η, arg, d)

# linearised operator C (nq·dr × N·dc), COMPONENT-OUTER / node-inner order
# (= that of vec(α[I,:]) and of pack):
#   C(comp a,node i ; comp b,node j) = [withλ & a==b] λ_i Ds[i,j] − J̄_i[a,b] B[i,j]
function lin_operator(λ̄, jacs, ops, dr, dc; withλ = true)
    nq, N = ops.nq, ops.N
    C = zeros(nq * dr, N * dc)
    for i in 1:nq, a in 1:dr, b in 1:dc
        r = (a - 1) * nq + i
        for j in 1:N
            C[r, (b - 1) * N + j] = (withλ && a == b ? λ̄[i] * ops.Ds[i, j] : 0.0) -
                                    jacs[i][a, b] * ops.B[i, j]
        end
    end
    C
end

# apply the FROZEN metric root b⁺^{1/2}(node) to the rows of an OM operator (dr=dη
# residual, component-outer order): Cm = b⁺^{1/2}·C per node. Makes L metric-aware
# via (b⁺^{1/2}C)ᵀΩ(b⁺^{1/2}C) = Σ_i Ω_i Cᵢᵀb⁺ᵢCᵢ (scalar Ω_i commutes with b⁺_i).
# Without Gsqrt (additive noise, b⁺=Id): returns C unchanged.
function metric_rows(C, sys, X, H, ops, dη)
    haskey(sys, :Gsqrt) || return C
    Cm = copy(C)
    for i in 1:ops.nq, col in 1:size(C, 2)
        v = [C[(a - 1) * ops.nq + i, col] for a in 1:dη]
        sv = gsqrt(sys, X[i, :], H[i, :], v)
        for a in 1:dη; Cm[(a - 1) * ops.nq + i, col] = sv[a]; end
    end
    Cm
end

# global (component-outer) indices of the interior nodes I for a field of dim d
idx_interior(I, d, N) = [(k - 1) * N + j for k in 1:d for j in I]

# build and factorise M = I + ηx L block by block (paper formula). (nothing,nothing)
# if :none (bare explicit GDA). Noise metric b⁺ included FROZEN (via metric_rows;
# = Id if the model has no Gsqrt, additive noise).
function build_precond(kind::Symbol, αx, αη, βp, ops, sys, par, ηx, Ix, Iη)
    kind === :none && return (nothing, nothing)
    λ̄ = lamnodes(αx, αη, βp, ops, sys, par); Ω = ops.w ./ λ̄; ρ = 1 / par.ε
    X, H = ops.B * αx, ops.B * αη
    dx, dη = sys.dx, sys.dη
    # 4 local Jacobians per node (model or complex-step)
    jpη = [localjac(sys, :dfp_dη, sys.fplus,  X[i, :], H[i, :], :η, dη) for i in 1:ops.nq]  # dη×dη
    jmη = [localjac(sys, :dfm_dη, sys.fminus, X[i, :], H[i, :], :η, dη) for i in 1:ops.nq]  # dx×dη
    jpx = [localjac(sys, :dfp_dx, sys.fplus,  X[i, :], H[i, :], :x, dx) for i in 1:ops.nq]  # dη×dx
    jmx = [localjac(sys, :dfm_dx, sys.fminus, X[i, :], H[i, :], :x, dx) for i in 1:ops.nq]  # dx×dx
    Cη  = lin_operator(λ̄, jpη, ops, dη, dη; withλ = true)    # ∂Cη/∂η  (OM)
    Mmη = lin_operator(λ̄, jmη, ops, dx, dη; withλ = false)   # ∂Cq/∂η  (cross, constraint)
    Mpx = lin_operator(λ̄, jpx, ops, dη, dx; withλ = false)   # ∂Cη/∂x  (cross, OM)
    Cq  = lin_operator(λ̄, jmx, ops, dx, dx; withλ = true)    # ∂Cq/∂x  (penalty)
    Cη  = metric_rows(Cη,  sys, X, H, ops, dη)               # frozen b⁺^{1/2} on the
    Mpx = metric_rows(Mpx, sys, X, H, ops, dη)               # OM residual rows (dη)
    Wη = Diagonal(repeat(Ω, dη)); Wx = Diagonal(repeat(Ω, dx))
    Lη = Cη' * Wη * Cη .+ ρ .* (Mmη' * Wx * Mmη)             # noise + constraint response
    Lx = Mpx' * Wη * Mpx .+ ρ .* (Cq' * Wx * Cq)             # noise response + penalty
    ix = idx_interior(Ix, dx, ops.N); iη = idx_interior(Iη, dη, ops.N)
    Mx = lu(Matrix(1.0I, length(ix), length(ix)) .+ ηx .* Lx[ix, ix])
    Mη = lu(Matrix(1.0I, length(iη), length(iη)) .+ ηx .* Lη[iη, iη])
    (Mx, Mη)
end

# ── MODEL-PROVIDED preconditioner (fields: :fourier etc.) ─────────────────────
# The model passes precond = (; prep, apply_x, apply_η): prep(state…) -> P
# (assembly + factorisations), apply_*(P, flat_g) -> direction. The GDA loop does
# not change a line: dispatch does the work.
function build_precond(kind::NamedTuple, αx, αη, βp, ops, sys, par, ηx, Ix, Iη)
    P = kind.prep(αx, αη, βp, ops, sys, par, ηx)
    ((; apply = g -> kind.apply_x(P, g)), (; apply = g -> kind.apply_η(P, g)))
end

# apply M⁻¹: identity (:none), LU (two triangular solves), or custom
pc_apply(M::Nothing, g) = g
pc_apply(M::NamedTuple, g) = M.apply(g)
pc_apply(M, g) = M \ g
