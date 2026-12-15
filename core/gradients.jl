# core/gradients.jl — THE reference gradient: complex-step, node by node.
#
# The trick: for a real-analytic f, f(a+ih) = f(a) + ih f'(a) + O(h²), so
#     f'(a) = Im f(a+ih)/h,  EXACT to roundoff (no subtraction of nearby values,
# unlike finite differences which lose half the digits). We take h = 1e-30: h² =
# 1e-60 falls out of Float64.
#
# Two conditions, already wired upstream: everything is ANALYTIC (smooth clips,
# non-conjugating dotc, no hard max/abs) and Routhnode accepts complex arguments
# (generic types throughout).
#
# Ritz chain: differentiate the density w.r.t. its 5 local inputs (x, η, x', η', p)
# at each quadrature node, then
#     g = Bᵀ(w·∂R/∂val) + Dsᵀ(w·∂R/∂derivative).
# The chains ∂λ*/∂state and ∂𝒢/∂state ride along AUTOMATICALLY (λ* and Gsqrt are
# computed inside Routhnode): no hand differentiation, no bug.
#
# In-place perturbation, hoisted buffers: the 5 real and 5 complex copies are
# allocated ONCE outside the node loop; per node just copyto!; per component
# perturb one entry (+= ih), read, restore. Zero allocation per node in THIS
# function (Routhnode still allocates via the model interface — negligible for
# particles; fields will use the ANALYTIC gradient anyway, see header).
#
# Division of labour (= the paper's): complex-step for SMALL problems (particles —
# simple, machine-exact, O(nq·d²) and who cares), hand-written analytic gradient
# for the BIG ones (fields — O(nq·Nx) instead of O(nq·Nx²)), ALWAYS validated
# against the complex-step (honesty test).

const _IH = 1e-30im

"""
    grads(αx, αη, βp, ops, sys, par) -> (gx, gη, gp)

Ritz gradients of the OBJECTIVE (action + optional marginal endpoint weight) w.r.t.
ALL nodal values (N×d arrays). The solver then picks which rows are free (BCs).
"""
function grads(αx, αη, βp, ops, sys, par)
    X, H, Xp, Hp, P = fields(αx, αη, βp, ops)
    nq = ops.nq; dx = sys.dx; dη = sys.dη; w = ops.w
    dX = zeros(nq, dx); dXp = zeros(nq, dx); dP = zeros(nq, dx)
    dH = zeros(nq, dη); dHp = zeros(nq, dη)
    # per-node buffers, allocated ONCE
    x  = zeros(dx); xp  = zeros(dx); p  = zeros(dx)
    η  = zeros(dη); ηp  = zeros(dη)
    xc = zeros(ComplexF64, dx); xpc = zeros(ComplexF64, dx); pc = zeros(ComplexF64, dx)
    ηc = zeros(ComplexF64, dη); ηpc = zeros(ComplexF64, dη)
    @views for i in 1:nq
        copyto!(x, X[i, :]);  copyto!(xp, Xp[i, :]); copyto!(p, P[i, :])
        copyto!(η, H[i, :]);  copyto!(ηp, Hp[i, :])
        copyto!(xc, x); copyto!(xpc, xp); copyto!(pc, p)
        copyto!(ηc, η); copyto!(ηpc, ηp)
        for k in 1:dx
            xc[k]  += _IH; dX[i, k]  = imag(Routhnode(xc, η, xp, ηp, p, sys, par)) * 1e30; xc[k]  = x[k]
            xpc[k] += _IH; dXp[i, k] = imag(Routhnode(x, η, xpc, ηp, p, sys, par)) * 1e30; xpc[k] = xp[k]
            pc[k]  += _IH; dP[i, k]  = imag(Routhnode(x, η, xp, ηp, pc, sys, par)) * 1e30; pc[k]  = p[k]
        end
        for k in 1:dη
            ηc[k]  += _IH; dH[i, k]  = imag(Routhnode(x, ηc, xp, ηp, p, sys, par)) * 1e30; ηc[k]  = η[k]
            ηpc[k] += _IH; dHp[i, k] = imag(Routhnode(x, η, xp, ηpc, p, sys, par)) * 1e30; ηpc[k] = ηp[k]
        end
    end
    gx = ops.B' * (w .* dX) .+ ops.Ds' * (w .* dXp)
    gη = ops.B' * (w .* dH) .+ ops.Ds' * (w .* dHp)
    gp = ops.B' * (w .* dP)
    ismarg(sys) && (gη[1, 1] += 2 * bwcode(sys) * αη[1, 1])   # d/dη_i of the endpoint weight
    (gx, gη, gp)
end
