function _constraint_data(n::Int, fixed_dofs, prescribed)
    mask = falses(n)
    values = zeros(n)
    for dof in fixed_dofs
        d = Int(dof)
        1 <= d <= n || throw(BoundsError(mask, d))
        mask[d] = true
    end
    for (dof, value) in prescribed
        dof isa Integer || throw(ArgumentError("prescribed DOF keys must be integers"))
        d = Int(dof)
        1 <= d <= n || throw(BoundsError(mask, d))
        isfinite(value) || throw(ArgumentError("prescribed displacements must be finite"))
        mask[d] && throw(ArgumentError("DOF $d cannot be both fixed and prescribed"))
        mask[d] = true
        values[d] = Float64(value)
    end
    return mask, values
end

"""
    solve_static(K, f; fixed_dofs = Int[], prescribed = Dict(), solver = UMFPACKSolver())

Solve `K * u = f` with zero-valued `fixed_dofs` and optionally nonzero `prescribed`
DOF values. Returns `(; u, reactions, K)`, where `reactions = K * u - f`. An
`ArgumentError` is thrown when the constrained system is singular or the solution does
not satisfy it to a relative residual of `check`.
"""
function solve_static(K::SparseMatrixCSC{Float64,Int}, f::AbstractVector{<:Real};
                      fixed_dofs = Int[], prescribed = Dict{Int,Float64}(),
                      solver = FFS.UMFPACKSolver(), check::Real = 1.0e-6)
    n = size(K, 1)
    size(K, 2) == n || throw(DimensionMismatch("stiffness matrix must be square"))
    length(f) == n || throw(DimensionMismatch("load vector has the wrong length"))
    mask, values = _constraint_data(n, fixed_dofs, prescribed)
    fixed = findall(mask)
    free = findall(d -> !mask[d], 1:n)
    isempty(free) && throw(ArgumentError("the model has no free DOFs"))

    u = values
    rhs = collect(Float64, f[free])
    if !isempty(fixed)
        rhs .-= K[free, fixed] * u[fixed]
    end
    x = zeros(length(free))
    Kff = K[free, free]
    try
        FFS.linsolve!(solver, x, Kff, rhs)
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.ZeroPivotException || rethrow()
        throw(ArgumentError("the constrained stiffness matrix is singular: the supports do not restrain all rigid-body modes, or the model is a mechanism"))
    end
    all(isfinite, x) || throw(ArgumentError("the static solution is not finite: the supports do not restrain all rigid-body modes, or the model is a mechanism"))
    scale = max(norm(rhs), norm(Kff * x))
    scale > 0 && norm(Kff * x - rhs) > check * scale &&
        throw(ArgumentError("the static solution does not satisfy the equations (relative residual $(norm(Kff * x - rhs) / scale)): the supports do not restrain all rigid-body modes, or the model is a mechanism"))
    u[free] .= x
    reactions = K * u - f
    return (; u, reactions, K)
end

"""
    solve_static(model::ShellModel, f; fixed_nodes = Int[], fixed_dofs = Int[], kwargs...)

Assemble and solve a linear static shell model. Every DOF of each `fixed_nodes`
entry is restrained; `fixed_dofs` and `prescribed` accept global DOF numbers.
The supports must restrain all six rigid-body modes; an `ArgumentError` names the
ones left free.
"""
function solve_static(model::ShellModel, f::AbstractVector{<:Real};
                      fixed_nodes = Int[], fixed_dofs = Int[], prescribed = Dict{Int,Float64}(),
                      solver = FFS.UMFPACKSolver(), Cs = nothing,
                      drilling::Symbol = :hughes_brezzi, drilling_gamma::Real = 1.0)
    dofs = _fixed_dofs(model, fixed_nodes, fixed_dofs)
    K = assemble_stiffness(model; Cs, drilling, drilling_gamma)
    check_rigid_body_modes(model, K, vcat(dofs, collect(Int, keys(prescribed))))
    return solve_static(K, f; fixed_dofs = dofs, prescribed, solver)
end

"all DOFs of `fixed_nodes` together with `fixed_dofs`, without duplicates"
function _fixed_dofs(model::ShellModel, fixed_nodes, fixed_dofs)
    dofs = fixed_dofs isa Integer ? [Int(fixed_dofs)] : collect(Int, fixed_dofs)
    for node in fixed_nodes
        1 <= node <= size(model.nd, 2) || throw(BoundsError(model.nd, (:, node)))
        all(d -> d != 0, view(model.nd, :, node)) || throw(ArgumentError("node $node has no shell DOFs"))
        append!(dofs, view(model.nd, :, node))
    end
    return unique!(dofs)
end

const RIGID_BODY_MODES = ("translation x", "translation y", "translation z", "rotation about x", "rotation about y", "rotation about z")

"""
    rigid_body_modes(model::ShellModel) -> ndofs × 6 matrix

The three unit translations and the three unit rotations about the origin of the model,
as DOF vectors.
"""
function rigid_body_modes(model::ShellModel)
    R = zeros(ndofs(model.dh), 6)
    for node in axes(model.nd, 2)
        all(d -> d != 0, view(model.nd, :, node)) || continue
        x = model.grid.nodes[node].x
        for k in 1:3
            R[model.nd[k, node], k] = 1.0
            e = Vec{3}(ntuple(i -> i == k ? 1.0 : 0.0, 3))
            r = e × x
            for i in 1:3
                R[model.nd[i, node], 3 + k] = r[i]
            end
            R[model.nd[3 + k, node], 3 + k] = 1.0
        end
    end
    return R
end

"""
    check_rigid_body_modes(model, K, constrained; tol = 1e-8)

Throw an `ArgumentError` naming the rigid-body modes (or combinations of them) that the
`constrained` DOFs leave free, judged from the stiffness `K` projected onto the modes that
the constraints do not touch.
"""
function check_rigid_body_modes(model::ShellModel, K::SparseMatrixCSC, constrained; tol::Real = 1.0e-8)
    R = rigid_body_modes(model)
    mask = falses(size(R, 1))
    for d in constrained
        mask[d] = true
    end
    R[mask, :] .= 0.0
    scale = [norm(view(R, :, k)) for k in 1:6]
    kept = findall(>(0), scale)                      # a mode with every DOF constrained cannot be free
    isempty(kept) && return nothing
    R = R[:, kept] ./ scale[kept]'
    G = Symmetric(R' * (K * R))
    e = eigen(G)
    reference = max(maximum(abs, e.values), maximum(abs, nonzeros(K)))
    null = e.vectors[:, findall(λ -> abs(λ) <= tol * reference, e.values)]
    size(null, 2) == 0 && return nothing
    # name every mode with a large component in the free subspace
    names = [RIGID_BODY_MODES[kept[k]] for k in eachindex(kept) if norm(view(null, k, :)) > 0.1]
    throw(ArgumentError("the supports leave rigid-body motion free: " * join(names, ", ")))
end
