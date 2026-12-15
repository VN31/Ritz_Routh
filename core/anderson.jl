# core/anderson.jl — Anderson acceleration on the GDA fixed-point map.
#
# Idea: one (preconditioned) GDA iteration is a map z → Φ(z), with residual
# f = Φ(z) − z. The plain iteration converges at the rate of the spectral radius of
# Φ'; Anderson keeps the last m (residuals, iterates) and takes THE combination of
# recent iterates that best cancels the residual:
#     min_γ ‖ f_k − ΔF γ ‖²,   then   z ← Φ(z_k) − ΔZ γ .
# It is a multisecant quasi-Newton with no Jacobian and no merit function — which
# is why it works on a min–max problem (L-BFGS assumes an SPD model and a descent:
# it breaks at a saddle point).
#
# Two guards, each needed in practice:
#   • Tikhonov δ = tik·tr(ΔFᵀΔF)/m: along soft modes (plateaus) the columns of ΔF
#     go nearly collinear, the small matrix is nearly singular, and extrapolation
#     would amplify noise;
#   • cap: the correction is bounded to cap × the raw step (no giant steps).

mutable struct Anderson
    m::Int
    tik::Float64
    cap::Float64
    Fh::Vector{Vector{Float64}}
    Zh::Vector{Vector{Float64}}
end
anderson(m; tik = 1e-8, cap = 10.0) = Anderson(m, tik, cap, Vector{Float64}[], Vector{Float64}[])
reset!(aa::Anderson) = (empty!(aa.Fh); empty!(aa.Zh); aa)

# z = current iterate (before the step), znew = Φ(z); returns the corrected iterate
function mix!(aa::Anderson, z, znew)
    aa.m == 0 && return znew
    f = znew .- z
    push!(aa.Fh, f); push!(aa.Zh, znew)
    length(aa.Fh) > aa.m + 1 && (popfirst!(aa.Fh); popfirst!(aa.Zh))
    mk = length(aa.Fh) - 1
    mk < 1 && return znew
    dF = hcat((aa.Fh[i+1] .- aa.Fh[i] for i in 1:mk)...)
    dZ = hcat((aa.Zh[i+1] .- aa.Zh[i] for i in 1:mk)...)
    G = dF' * dF
    δ = aa.tik * tr(G) / mk
    γ = (G .+ δ .* Matrix(1.0I, mk, mk)) \ (dF' * f)
    corr = dZ * γ
    nc = norm(corr); nf = norm(f)
    nc > aa.cap * nf && (corr .*= aa.cap * nf / nc)
    znew .- corr
end
