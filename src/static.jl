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
        mask[d] = true
        values[d] = Float64(value)
    end
    return mask, values
end

"""
    solve_static(K, f; fixed_dofs = Int[], prescribed = Dict(), solver = UMFPACKSolver())

Solve `K * u = f` with zero-valued `fixed_dofs` and optionally nonzero `prescribed`
DOF values. Returns `(; u, reactions, K)`, where `reactions = K * u - f`.
"""
function solve_static(K::SparseMatrixCSC{Float64,Int}, f::AbstractVector{<:Real};
                      fixed_dofs = Int[], prescribed = Dict{Int,Float64}(),
                      solver = FFS.UMFPACKSolver())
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
    FFS.linsolve!(solver, x, K[free, free], rhs)
    u[free] .= x
    reactions = K * u - f
    return (; u, reactions, K)
end

"""
    solve_static(model::ShellModel, f; fixed_nodes = Int[], fixed_dofs = Int[], kwargs...)

Assemble and solve a linear static shell model. Every DOF of each `fixed_nodes`
entry is restrained; `fixed_dofs` and `prescribed` accept global DOF numbers.
The supports must restrain all rigid-body modes.
"""
function solve_static(model::ShellModel, f::AbstractVector{<:Real};
                      fixed_nodes = Int[], fixed_dofs = Int[], prescribed = Dict{Int,Float64}(),
                      solver = FFS.UMFPACKSolver(), Cs = nothing,
                      drilling::Symbol = :hughes_brezzi, drilling_gamma::Real = 1.0)
    dofs = collect(Int, fixed_dofs)
    for node in fixed_nodes
        1 <= node <= size(model.nd, 2) || throw(BoundsError(model.nd, (:, node)))
        all(d -> d != 0, view(model.nd, :, node)) || throw(ArgumentError("node $node has no shell DOFs"))
        append!(dofs, view(model.nd, :, node))
    end
    K = assemble_stiffness(model; Cs, drilling, drilling_gamma)
    return solve_static(K, f; fixed_dofs = dofs, prescribed, solver)
end
