"""Base type for residual/tangent contributions to an incremental model."""
abstract type AbstractContribution end

function add_residual! end
function add_tangent! end
function pattern_entries end

pattern_entries(::AbstractContribution) = Tuple{Int,Int}[]

"append a contribution's tangent pattern as row and column vectors (specialize to avoid `pattern_entries`)"
function _append_pattern!(I::Vector{Int}, J::Vector{Int}, c::AbstractContribution)
    for entry in pattern_entries(c)
        push!(I, Int(entry[1])); push!(J, Int(entry[2]))
    end
    return nothing
end
commit_contribution!(c::AbstractContribution, u::AbstractVector, t) = c
restore_contribution!(c::AbstractContribution) = c
save_contribution(c::AbstractContribution) = nothing
load_contribution!(c::AbstractContribution, state) = c

"""A SurfaceContact pair, tuple of pairs, or vector of pairs used as a contribution."""
mutable struct ContactContribution{P} <: AbstractContribution
    pairs::P
end

ContactContribution(pairs::SC.ContactPair) = ContactContribution((pairs,))

"""Construct a contact contribution from one pair or a collection of pairs."""
contact_contribution(pairs) = ContactContribution(pairs)

function add_residual!(r::AbstractVector, c::ContactContribution, u::AbstractVector, t)
    SC.contact_residual!(r, c.pairs, u)
    return r
end

function add_tangent!(K::SparseMatrixCSC, r::AbstractVector, c::ContactContribution, u::AbstractVector, t)
    Kc = SC.contact_residual_and_tangent!(r, c.pairs, u)
    _add_existing!(K, Kc)
    return K
end

function commit_contribution!(c::ContactContribution, u::AbstractVector, t)
    SC.update_contact!(c.pairs, u)
    return c
end

# A snapshot holds the trial/committed history, search state and (for a rigid master) its
# position; `load_contribution!` writes it back into the caller's own pair objects.
function _contact_snapshot(c::SC.ContactPair)
    s = c.state
    master = c.master isa SC.AbstractRigidSurface ? c.master.x0 : nothing
    return (; stick_facet = copy(s.stick_facet), stick_ξ = copy(s.stick_ξ), stick_x = copy(s.stick_x),
            trial_facet = copy(s.trial_facet), trial_ξ = copy(s.trial_ξ), trial_x = copy(s.trial_x),
            status = copy(s.status), facet = copy(s.facet), gap = copy(s.gap), normal = copy(s.normal),
            normal_force = copy(s.normal_force), friction_force = copy(s.friction_force),
            candidates = map(copy, c.candidates), evaluations = c.evaluations, master)
end

function _load_contact!(c::SC.ContactPair, snapshot)
    s = c.state
    length(snapshot.stick_facet) == length(c.slaves) ||
        throw(ArgumentError("contact snapshot has the wrong number of slave nodes"))
    for name in (:stick_facet, :stick_ξ, :stick_x, :trial_facet, :trial_ξ, :trial_x,
                 :status, :facet, :gap, :normal, :normal_force, :friction_force)
        copyto!(getfield(s, name), getfield(snapshot, name))
    end
    for (dst, src) in zip(c.candidates, snapshot.candidates)
        resize!(dst, length(src))
        copyto!(dst, src)
    end
    c.evaluations = snapshot.evaluations
    snapshot.master === nothing || (c.master.x0 = snapshot.master)
    return c
end

function _restore_contact!(c::SC.ContactPair)
    s = c.state
    copyto!(s.trial_facet, s.stick_facet)
    copyto!(s.trial_ξ, s.stick_ξ)
    copyto!(s.trial_x, s.stick_x)
    c.evaluations = 0  # force a fresh candidate search at the next evaluation
    return c
end
_restore_contact!(pairs) = (foreach(_restore_contact!, pairs); pairs)

# A failed increment discards trial friction/search data, not the committed history.
restore_contribution!(c::ContactContribution) = (_restore_contact!(c.pairs); c)
save_contribution(c::ContactContribution) = map(_contact_snapshot, c.pairs)

function load_contribution!(c::ContactContribution, state)
    length(state) == length(c.pairs) || throw(ArgumentError("contact snapshot has the wrong number of pairs"))
    foreach(_load_contact!, c.pairs, state)
    return c
end

"""
    contact_pattern_entries(pairs)

Conservative fixed sparsity entries for SurfaceContact. Every slave is coupled to
every master node in both row and column directions. The full block covers later
contact-search changes and friction-stick history on a different master facet,
including cross-facet tangent entries. This can be expensive for large surfaces;
callers with a known bounded contact search can supply a smaller explicit
`extra_entries` union to `incremental_problem` and verify it for their model.
"""
function contact_pattern_entries(pairs)
    ps = pairs isa SC.ContactPair ? (pairs,) : pairs
    entries = Tuple{Int,Int}[]
    for c in ps
        dim = size(c.dofs, 1)
        if c.master isa SC.ContactSurface
            master_dofs = [c.dofs[i, m] for m in c.master.nodes for i in 1:dim if c.dofs[i, m] > 0]
            nm = length(master_dofs)
            sizehint!(entries, length(entries) + nm^2 + length(c.slaves) * dim * (2nm + dim))
            # the master block is the same for every slave: build it once
            _push_block!(entries, master_dofs, master_dofs)
            for s in c.slaves
                ds = [c.dofs[i, s] for i in 1:dim if c.dofs[i, s] > 0]
                _push_block!(entries, ds, ds)
                _push_block!(entries, ds, master_dofs)
                _push_block!(entries, master_dofs, ds)
            end
        else
            for s in c.slaves
                ds = [c.dofs[i, s] for i in 1:dim if c.dofs[i, s] > 0]
                _push_block!(entries, ds, ds)
            end
        end
    end
    return unique!(entries)
end

function _push_block!(entries, rows, cols)
    for j in cols, i in rows
        push!(entries, (i, j))
    end
    return entries
end

pattern_entries(c::ContactContribution) = contact_pattern_entries(c.pairs)

function _entry_index(K::SparseMatrixCSC, i::Int, j::Int)
    rows = rowvals(K)
    range = nzrange(K, j)
    pos = searchsortedfirst(view(rows, range), i)
    return pos <= length(range) && rows[range[pos]] == i ? range[pos] : 0
end

function _add_entry!(K::SparseMatrixCSC, i::Int, j::Int, v::Real)
    p = _entry_index(K, i, j)
    p == 0 && throw(ArgumentError("tangent entry ($i, $j) is absent from the incremental sparsity pattern; preallocate the union of structural and contribution entries"))
    nonzeros(K)[p] += v
    return K
end

function _add_existing!(K::SparseMatrixCSC, Kc::SparseMatrixCSC)
    size(K) == size(Kc) || throw(DimensionMismatch("contribution tangent has the wrong size"))
    crows = rowvals(Kc)
    cvals = nonzeros(Kc)
    for j in axes(Kc, 2), qc in nzrange(Kc, j)
        v = cvals[qc]
        iszero(v) && continue
        _add_entry!(K, crows[qc], j, v)
    end
    return K
end

function _require_entry(K::SparseMatrixCSC, i::Int, j::Int)
    _entry_index(K, i, j) == 0 && throw(ArgumentError("tangent entry ($i, $j) is absent from the incremental sparsity pattern"))
    return nothing
end

function _constrain!(K::SparseMatrixCSC, r::AbstractVector, constrained::Vector{Int})
    isempty(constrained) && return K, r
    n = size(K, 1)
    for d in constrained
        _require_entry(K, d, d)
    end
    mask = falses(n)
    mask[constrained] .= true
    rows = rowvals(K)
    vals = nonzeros(K)
    for j in 1:n, q in nzrange(K, j)
        i = rows[q]
        if mask[i] || mask[j]
            vals[q] = i == j ? 1.0 : 0.0
        end
    end
    r[constrained] .= 0.0
    return K, r
end

function _union_pattern(K::SparseMatrixCSC{Float64,Int}, Ie::Vector{Int}, Je::Vector{Int})
    n = size(K, 1)
    size(K, 2) == n || throw(DimensionMismatch("K must be square"))
    length(Ie) == length(Je) || throw(DimensionMismatch("pattern rows and columns differ in length"))
    for (i, j) in zip(Ie, Je)
        1 <= i <= n && 1 <= j <= n || throw(BoundsError(K, (i, j)))
    end
    # Preserve stored zeros as well as numerical nonzeros: they are part of the pattern.
    # Every constrained DOF needs an explicit diagonal, including DOFs with no
    # structural stiffness; adding all diagonals also makes the pattern deterministic.
    nk = nnz(K); ne = length(Ie)
    I = Vector{Int}(undef, nk + ne + n); J = similar(I); V = zeros(nk + ne + n)
    rows = rowvals(K); vals = nonzeros(K)
    for j in 1:n, q in nzrange(K, j)
        I[q] = rows[q]; J[q] = j; V[q] = vals[q]
    end
    copyto!(I, nk + 1, Ie, 1, ne); copyto!(J, nk + 1, Je, 1, ne)
    for d in 1:n
        I[nk + ne + d] = d; J[nk + ne + d] = d
    end
    return sparse(I, J, V, n, n)
end

"""
Callable that writes the constraints of an incremental problem into `u`: the caller's
`prescribe!` first, then zero at `fixed` and the `values` (constants or functions of `t`)
at the prescribed DOFs. Kept as a struct so that the solver can see what was prescribed.
"""
struct Prescriber{F}
    base::F
    fixed::Vector{Int}
    values::Dict{Int,Any}
end

function (p::Prescriber)(u, t)
    p.base(u, t)
    u[p.fixed] .= 0.0
    for (d, value) in p.values
        u[d] = _prescribed_value(value, t)
    end
    return u
end

function _prescribed_value(value, t)
    v = value isa Real ? value : value(t)
    v isa Real && isfinite(v) || throw(ArgumentError("prescribed displacements must be finite real values"))
    return Float64(v)
end

"""
    incremental_problem(; K, residual!, tangent!, contributions = (), fixed_dofs = Int[], kwargs...)
    incremental_problem(model::ShellModel; residual!, tangent!, kwargs...)

Build a FastFEASolver.IncrementalProblem. The caller's callbacks define the base
internal-minus-external residual and tangent. Each contribution adds its residual
and tangent, and constrained DOFs receive zero residual and identity rows/columns.
`fixed_dofs` are zero constraints; `prescribed` is an optional dictionary of DOF =>
constant displacement or a function `t -> displacement`. The matrix is rebuilt as
the union of its existing entries, all contribution `pattern_entries`,
`extra_entries`, and all diagonal entries.

`reactions`, an optional zero vector of length `size(K, 1)`, is overwritten after every
converged increment with the support reactions (internal minus external force) at the
constrained DOFs, so a solver `callback` can record them.

Optional `prescribe!`, `commit!`, `restore!`, `save_state`, `load_state!`, `pattern`,
and `force_scale` callbacks follow FastFEASolver's API. Contribution snapshots are
included with the base state when one is requested. The base tangent callback must
fill both `K` and `r`; contribution tangent callbacks add to them.
"""
function incremental_problem(; K, residual!, tangent!, contributions = (), fixed_dofs = Int[],
                             prescribed = Dict{Int,Float64}(), extra_entries = (),
                             prescribe! = nothing, commit! = nothing, restore! = nothing,
                             save_state = nothing, load_state! = nothing,
                             pattern = () -> 0, force_scale = nothing, reactions = nothing)
    K isa SparseMatrixCSC{Float64,Int} ||
        throw(ArgumentError("K must be a SparseMatrixCSC{Float64,Int}"))
    size(K, 1) == size(K, 2) || throw(DimensionMismatch("K must be square"))
    n = size(K, 1)
    contributions = contributions isa AbstractContribution ? (contributions,) : Tuple(contributions)
    all(c -> c isa AbstractContribution, contributions) ||
        throw(ArgumentError("every contribution must subtype AbstractContribution"))
    fixed = fixed_dofs isa Integer ? [Int(fixed_dofs)] : unique(collect(Int, fixed_dofs))
    values = Dict{Int,Any}()
    for (dof, value) in prescribed
        dof isa Integer || throw(ArgumentError("prescribed DOF keys must be integers"))
        d = Int(dof)
        value isa Real && !isfinite(value) && throw(ArgumentError("prescribed displacements must be finite"))
        values[d] = value
    end
    isempty(intersect(fixed, collect(keys(values)))) ||
        throw(ArgumentError("a DOF cannot be both fixed and prescribed"))
    constrained = sort!(unique(vcat(fixed, collect(keys(values)))))
    for d in constrained
        1 <= d <= n || throw(BoundsError(K, (d, :)))
    end
    (save_state === nothing) == (load_state! === nothing) ||
        throw(ArgumentError("give both save_state and load_state!, or neither"))

    reactions === nothing || length(reactions) == n ||
        throw(DimensionMismatch("reactions must have one entry per DOF"))
    trial_reactions = zeros(length(constrained))    # residual at the supports, before it is zeroed

    I = Int[]; J = Int[]
    for entry in extra_entries
        push!(I, Int(entry[1])); push!(J, Int(entry[2]))
    end
    for c in contributions
        _append_pattern!(I, J, c)
    end
    K = _union_pattern(K, I, J)
    fill!(nonzeros(K), 0.0)

    base_prescribe = prescribe! === nothing ? (u, t) -> u : prescribe!
    base_commit = commit! === nothing ? (u, t) -> nothing : commit!
    base_restore = restore! === nothing ? () -> nothing : restore!

    prescribe_wrapper = Prescriber(base_prescribe, fixed, values)
    function residual_wrapper(r, u, t)
        residual!(r, u, t)
        for c in contributions
            add_residual!(r, c, u, t)
        end
        trial_reactions .= view(r, constrained)
        r[constrained] .= 0.0
        return r
    end
    function tangent_wrapper(Kw, r, u, t)
        tangent!(Kw, r, u, t)
        for c in contributions
            add_tangent!(Kw, r, c, u, t)
        end
        trial_reactions .= view(r, constrained)
        _constrain!(Kw, r, constrained)
        return nothing
    end
    function commit_wrapper(u, t)
        # The solver commits the state it evaluated last, so these belong to (u, t).
        if reactions !== nothing
            fill!(reactions, 0.0)
            reactions[constrained] .= trial_reactions
        end
        base_commit(u, t)
        for c in contributions
            commit_contribution!(c, u, t)
        end
        return nothing
    end
    function restore_wrapper()
        for c in Iterators.reverse(contributions)
            restore_contribution!(c)
        end
        base_restore()
        return nothing
    end

    has_state = save_state !== nothing || !isempty(contributions)
    save_callback = nothing
    load_callback = nothing
    if has_state
        save_callback = function ()
            base = save_state === nothing ? nothing : save_state()
            return (; base, contributions = map(save_contribution, contributions))
        end
        load_callback = function (state)
            save_state === nothing || load_state!(state.base)
            for (c, contribution_state) in zip(contributions, state.contributions)
                load_contribution!(c, contribution_state)
            end
            return nothing
        end
    end

    return FFS.IncrementalProblem(; K, residual! = residual_wrapper, tangent! = tangent_wrapper,
        prescribe! = prescribe_wrapper, commit! = commit_wrapper, restore! = restore_wrapper,
        save_state = save_callback, load_state! = load_callback, pattern, force_scale)
end

function incremental_problem(model::ShellModel; residual!, tangent!, contributions = (),
                             K = nothing, fixed_nodes = Int[], fixed_dofs = Int[], kwargs...)
    baseK = K === nothing ? allocate_matrix(model.dh) : K
    size(baseK) == (ndofs(model.dh), ndofs(model.dh)) ||
        throw(DimensionMismatch("K does not match the ShellModel DOFs"))
    return incremental_problem(; K = baseK, residual! = residual!, tangent! = tangent!,
                               contributions = contributions, fixed_dofs = _fixed_dofs(model, fixed_nodes, fixed_dofs),
                               kwargs...)
end

"""
    solve_incremental(problem; control = LoadControl(), kwargs...)

Run a FastFEASolver incremental problem, forwarding all solver keywords. Under
`DisplacementControl` the load factor is an unknown and the solver never calls
`prescribe!`, so a problem with nonzero `prescribed` displacements is refused.
"""
function solve_incremental(problem::FFS.IncrementalProblem; control = FFS.LoadControl(), u0 = nothing, kwargs...)
    p = problem.prescribe!
    if control isa FFS.DisplacementControl && p isa Prescriber
        moving = [d for (d, v) in p.values if !(v isa Real && iszero(v))]
        isempty(moving) ||
            throw(ArgumentError("DisplacementControl ignores prescribed displacements (DOFs $(sort!(moving))); use LoadControl, or drive the structure through the control DOF"))
        if u0 !== nothing
            all(d -> iszero(u0[d]), p.fixed) && all(d -> iszero(u0[d]), keys(p.values)) ||
                throw(ArgumentError("u0 must be zero at the fixed and prescribed DOFs under DisplacementControl"))
        end
    end
    return FFS.solve!(problem; control, u0, kwargs...)
end
