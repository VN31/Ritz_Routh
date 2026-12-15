# core/spectral.jl — spectral infrastructure. Two grids:
#
#   NODAL grid       : N = n+1 Legendre–Gauss–Lobatto (LGL) points on [-1,1].
#                      The unknowns live here (nodal value = Ritz coefficient).
#                      Endpoints included -> Dirichlet = overwrite first/last row.
#   QUADRATURE grid  : nq = 4n+1 interior Gauss–Legendre points, where the action
#                      is evaluated. No unknown lives here — it is just a quadrature
#                      rule. We over-integrate (x4) because the integrand holds the
#                      squared nonlinear drifts and λ(s), which are non-polynomial;
#                      with 4n+1 points everything polynomial is exact, only the
#                      (spectrally small) error from λ(s) remains.
#
# Library policy: nodes and weights come from FastGaussQuadrature (standard, O(n),
# machine precision — we don't re-code that). The matrices Du and B stay in-house:
# no small standard package gives them as-is, and they are 40 lines of textbook.
#
# Three constant matrices, built once (build_ops):
#   Du (N×N)   : spectral derivative on LGL nodes (exact for deg ≤ n)
#   B  (nq×N)  : interpolation nodal values -> Gauss points
#   Ds = B*Du  : nodal values -> derivative d/ds at Gauss points
# The rest of the solver only sees the discretisation through (B, Ds, w).
#
# CONVENTION (fixed everywhere): n = polynomial DEGREE (the argument we pick),
# N = n+1 nodes, nq = 4n+1 quadrature points.

using FastGaussQuadrature   # gausslobatto(N) -> LGL nodes, gausslegendre(nq) -> Gauss

# (Pn(x), Pn-1(x)) by Bonnet's recurrence — used by the derivative matrix.
# Type-generic: accepts complex x (needed later for the complex-step gradient).
function legendre_pn(n::Int, x)
    n == 0 && return (one(x), zero(x))
    n == 1 && return (x, one(x))
    p0, p1 = one(x), x
    for k in 2:n
        p0, p1 = p1, ((2k - 1) * x * p1 - (k - 1) * p0) / k
    end
    (p1, p0)
end

# Derivative matrix: (Du·f)_i = p'(u_i), p = interpolating polynomial of deg ≤ n.
# Closed LGL off-diagonal, Du_ij = Pn(u_i)/(Pn(u_j)(u_i−u_j)); the diagonal is set
# by "row sum = 0" (derivative of a constant is 0), more stable than the direct
# formula; corners are exactly ∓n(n+1)/4.
function lgl_diff_matrix(u::Vector{Float64})
    N = length(u); n = N - 1
    Pn = [legendre_pn(n, u[j])[1] for j in 1:N]
    D = zeros(N, N)
    for i in 1:N, j in 1:N
        i == j && continue
        D[i, j] = Pn[i] / (Pn[j] * (u[i] - u[j]))
    end
    for i in 1:N
        D[i, i] = -sum(D[i, j] for j in 1:N if j != i)
    end
    D[1, 1] = -n * (n + 1) / 4.0
    D[N, N] =  n * (n + 1) / 4.0
    D
end

# Barycentric interpolation (the stable form of Lagrange, Berrut–Trefethen):
#   p(x) = Σ_j [ω_j/(x−x_j)] f_j / Σ_j [ω_j/(x−x_j)],  ω_j = 1/Π_{k≠j}(x_j−x_k).
# The ω_j are computed in log space (the raw product overflows Float64 for N ≳ 700,
# nodes packed as 1/n²); only their RATIOS matter, so we rescale by the max — the
# "partition function" trick of pulling out the largest term.
# NB: for special node families there are CLOSED forms avoiding any product —
# Chebyshev: ω_j = (−1)^j (halved at ends), as PyRitz (Kikuchi et al.) does; LGL:
# ω_j ∝ (−1)^j √(w_j) (Wang–Xiang 2012). We keep the generic version: it works for
# ANY nodes. If x lands on a node (to 1e-13), the row is the canonical vector.
function interp_matrix(xf::Vector{Float64}, xt::Vector{Float64})
    N = length(xf); M = length(xt)
    logw = zeros(N); sgn = ones(N)
    for j in 1:N, k in 1:N
        k == j && continue
        d = xf[j] - xf[k]
        logw[j] -= log(abs(d)); sgn[j] *= sign(d)
    end
    logw .-= maximum(logw)
    ω = sgn .* exp.(logw)
    B = zeros(M, N)
    for i in 1:M
        xi = xt[i]
        hit = findfirst(k -> abs(xi - xf[k]) < 1e-13, 1:N)
        if hit !== nothing
            B[i, hit] = 1.0
        else
            d = ω ./ (xi .- xf)
            B[i, :] = d ./ sum(d)
        end
    end
    B
end

# All constant matrices of one resolution. Fields:
#   u (N) LGL nodes | Du (N×N) | sg (nq) Gauss nodes | w (nq) weights
#   B (nq×N) interpolation | Ds (nq×N) derivative at Gauss points
function build_ops(n::Int; nq::Int = 4n + 1)
    u, _  = gausslobatto(n + 1)          # N = n+1 LGL nodes (library)
    sg, w = gausslegendre(nq)            # Gauss quadrature (library)
    Du = lgl_diff_matrix(u)
    B = interp_matrix(u, sg)
    (; u, Du, sg, w, B, Ds = B * Du, n, N = n + 1, nq)
end
