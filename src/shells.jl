# Nonlinear shell contributions built from the element packages' own PlasticShellModel.
# A local subgrid is used for each cell type/material/thickness group because each
# package model has one section and one cell formulation.

struct ShellGroup{M}
    cells::Vector{Int}
    model::M
    dofs::Vector{Int}                 # local DOF -> global DOF
    K::SparseMatrixCSC{Float64,Int}
    f::Vector{Float64}
    u::Vector{Float64}
end

"""
Mutable nonlinear shell contribution. `last_u` caches the latest full local assembly
so a residual evaluation immediately followed by a tangent evaluation at the same
state does not assemble the shells twice. Shell packages still compute a tangent
for residual-only line-search evaluations; their public API has no cheaper residual.
"""
mutable struct ShellContribution{G} <: AbstractContribution
    groups::G
    last_u::Vector{Float64}
    cache_valid::Bool
end

function _single_shell_dofhandler(grid::Grid, kind::Symbol)
    dh = DofHandler(grid)
    shape = kind == :quad ? RefQuadrilateral : RefTriangle
    add!(dh, :u, Lagrange{shape,1}()^3)
    add!(dh, :θ, Lagrange{shape,1}()^3)
    close!(dh)
    return dh
end

function _local_shell_group(model::ShellModel, cells::Vector{Int}, kind::Symbol,
                            section, Cs, drilling, drilling_gamma, corotational::Bool)
    cells_global = model.grid.cells
    used_set = Set{Int}()
    for c in cells, node in cells_global[c].nodes
        push!(used_set, node)
    end
    used = sort!(collect(used_set))
    local_id = Dict(node => i for (i, node) in enumerate(used))
    nodes = [model.grid.nodes[node] for node in used]
    local_cells = if kind == :quad
        [Quadrilateral(ntuple(a -> local_id[cells_global[c].nodes[a]], 4)) for c in cells]
    else
        [Triangle(ntuple(a -> local_id[cells_global[c].nodes[a]], 3)) for c in cells]
    end
    local_grid = Grid(local_cells, nodes)
    local_dh = _single_shell_dofhandler(local_grid, kind)
    local_model = if kind == :quad
        Cs === nothing ? QSF.PlasticShellModel(local_dh, section; drilling, drilling_gamma, corotational) :
                         QSF.PlasticShellModel(local_dh, section; Cs, drilling, drilling_gamma, corotational)
    else
        Cs === nothing ? TSF.PlasticShellModel(local_dh, section; drilling, drilling_gamma, corotational) :
                         TSF.PlasticShellModel(local_dh, section; Cs, drilling, drilling_gamma, corotational)
    end

    local_nd = _node_dofs(local_dh, local_grid)
    dofs = zeros(Int, ndofs(local_dh))
    for local_node in eachindex(used), k in 1:6
        local_dof = local_nd[k, local_node]
        global_dof = model.nd[k, used[local_node]]
        local_dof > 0 && global_dof > 0 || error("could not map local shell DOFs to the global model")
        dofs[local_dof] = global_dof
    end
    all(d -> d > 0, dofs) || error("not all local shell DOFs were mapped")
    K = allocate_matrix(local_dh)
    return ShellGroup(cells, local_model, dofs, K, zeros(length(dofs)), zeros(length(dofs)))
end

function _material_key(m::Material)
    h = m.hardening
    return (m.E, m.ν, h === nothing ? nothing : (Tuple(h.εp), Tuple(h.σ)))
end

"""
    shell_contribution(model::ShellModel; nlayers = 5, rule = :gauss,
                       Cs = nothing, drilling = :hughes_brezzi, drilling_gamma = 1.0,
                       corotational = true, chunks = Threads.nthreads(), min_chunk = 64)

Create geometrically nonlinear, elastic-plastic quad/tri shell contributions. Cells
are grouped by formulation, material and thickness; each group reuses the corresponding
package's `PlasticShellModel`. A material with `hardening = nothing` is elastic;
`HardeningCurve(σy)` gives elastic-perfectly plastic behavior. `Cs = nothing` selects
the formulation's own default.

With `corotational = true` both element types use the corotational formulation of their
package: rotations of any size are handled and the nodal rotation DOFs are rotation vectors.
With `false` they use the total Lagrangian formulation in the initial element frame, valid for
moderate rotations.

Each group is split into up to `chunks` pieces of at least `min_chunk` cells, which are
assembled on separate threads (start Julia with `-t`, and keep BLAS to one thread with
`FastFEASolver.configure_threads()`). Results, snapshots and the sparsity pattern do not
depend on the split.
"""
function shell_contribution(model::ShellModel; nlayers::Int = 5, rule::Symbol = :gauss,
                            Cs = nothing, drilling::Symbol = :hughes_brezzi,
                            drilling_gamma::Real = 1.0, corotational::Bool = true,
                            chunks::Integer = Threads.nthreads(), min_chunk::Integer = 64)
    nlayers > 0 || throw(ArgumentError("nlayers must be positive"))
    chunks >= 1 || throw(ArgumentError("chunks must be positive"))
    min_chunk >= 1 || throw(ArgumentError("min_chunk must be positive"))
    group_cells = Dict{Any,Vector{Int}}()
    group_kinds = Dict{Any,Symbol}()
    order = Any[]
    for c in 1:getncells(model.grid)
        cell = model.grid.cells[c]
        kind = cell isa Quadrilateral ? :quad : cell isa Triangle ? :tri :
               throw(ArgumentError("ShellModel supports only Triangle and Quadrilateral cells"))
        key = (kind, _material_key(model.materials[c]), model.thickness[c])
        if !haskey(group_cells, key)
            group_cells[key] = Int[]
            group_kinds[key] = kind
            push!(order, key)
        end
        push!(group_cells[key], c)
    end

    groups = ShellGroup[]
    for key in order
        cells = group_cells[key]
        first_cell = first(cells)
        kind = group_kinds[key]
        section = shell_section(model.materials[first_cell], model.thickness[first_cell], Val(kind); nlayers, rule)
        nparts = clamp(length(cells) ÷ Int(min_chunk), 1, Int(chunks))
        for part in Iterators.partition(cells, cld(length(cells), nparts))
            push!(groups, _local_shell_group(model, collect(part), kind, section, Cs, drilling, drilling_gamma, corotational))
        end
    end
    return ShellContribution(groups, zeros(ndofs(model.dh)), false)
end

function pattern_entries(c::ShellContribution)
    I = Int[]; J = Int[]
    _append_pattern!(I, J, c)
    return collect(zip(I, J))
end

# The global pattern straight from the local matrices, without a vector of tuples.
function _append_pattern!(I::Vector{Int}, J::Vector{Int}, c::ShellContribution)
    total = length(I) + sum(g -> nnz(g.K), c.groups)
    sizehint!(I, total); sizehint!(J, total)
    for g in c.groups
        rows = rowvals(g.K)
        for j in axes(g.K, 2), q in nzrange(g.K, j)
            push!(I, g.dofs[rows[q]]); push!(J, g.dofs[j])
        end
    end
    return nothing
end

function _assemble_local!(g::ShellGroup, u)
    for i in eachindex(g.dofs)
        g.u[i] = u[g.dofs[i]]
    end
    _assemble_package!(g.model, g.K, g.f, g.u)
    return g
end

_assemble_package!(model::QSF.PlasticShellModel, K, f, u) = QSF.assemble_internal!(K, f, model, u)
_assemble_package!(model::TSF.PlasticShellModel, K, f, u) = TSF.assemble_internal!(K, f, model, u)
_commit_package!(model::QSF.PlasticShellModel) = QSF.commit!(model)
_commit_package!(model::TSF.PlasticShellModel) = TSF.commit!(model)
_restore_package!(model::QSF.PlasticShellModel) = QSF.restore!(model)
_restore_package!(model::TSF.PlasticShellModel) = TSF.restore!(model)

function _evaluate_shells!(c::ShellContribution, u::AbstractVector)
    length(u) == length(c.last_u) || throw(DimensionMismatch("displacement vector has the wrong length"))
    if c.cache_valid && c.last_u == u
        return c
    end
    if Threads.nthreads() > 1 && length(c.groups) > 1
        # every group has its own local model, matrices and workspace
        Threads.@sync for g in c.groups
            Threads.@spawn _assemble_local!(g, u)
        end
    else
        for g in c.groups
            _assemble_local!(g, u)
        end
    end
    copyto!(c.last_u, u)
    c.cache_valid = true
    return c
end

function add_residual!(r::AbstractVector, c::ShellContribution, u::AbstractVector, t)
    length(r) == length(u) || throw(DimensionMismatch("residual and displacement vectors have different lengths"))
    _evaluate_shells!(c, u)
    for g in c.groups, i in eachindex(g.dofs)
        r[g.dofs[i]] += g.f[i]
    end
    return r
end

function _add_mapped!(K::SparseMatrixCSC, localK::SparseMatrixCSC, dofs::Vector{Int})
    rows = rowvals(localK)
    vals = nonzeros(localK)
    for j in axes(localK, 2), q in nzrange(localK, j)
        v = vals[q]
        iszero(v) && continue
        _add_entry!(K, dofs[rows[q]], dofs[j], v)
    end
    return K
end

function add_tangent!(K::SparseMatrixCSC, r::AbstractVector, c::ShellContribution,
                      u::AbstractVector, t)
    length(r) == length(u) || throw(DimensionMismatch("residual and displacement vectors have different lengths"))
    _evaluate_shells!(c, u)
    for g in c.groups
        for i in eachindex(g.dofs)
            r[g.dofs[i]] += g.f[i]
        end
        _add_mapped!(K, g.K, g.dofs)
    end
    return K
end

function commit_contribution!(c::ShellContribution, u::AbstractVector, t)
    _evaluate_shells!(c, u)
    for g in c.groups
        _commit_package!(g.model)
    end
    c.cache_valid = false
    return c
end

function restore_contribution!(c::ShellContribution)
    for g in c.groups
        _restore_package!(g.model)
    end
    c.cache_valid = false
    return c
end

# Only the committed element history is state: the layer states and, for the quadrilateral,
# the bubble DOFs with their stored linearization. Frames, gradients, elastic matrices and
# workspaces are shared. Loading a snapshot also resets the trial values to the committed ones.
const QUAD_HISTORY = (:α_c, :d_last_c, :rα_c, :Kαd_c, :Kαα_inv_c)
const QUAD_TRIAL = (:α, :d_last, :rα, :Kαd, :Kαα_inv)

_element_snapshot(el::TSF.TriShellElementData) = (; states = copy(el.states))
_element_snapshot(el::QSF.QuadShellElementData) =
    (; states = copy(el.states), history = map(name -> copy(getfield(el, name)), QUAD_HISTORY))

function _load_element!(el::TSF.TriShellElementData, s)
    copyto!(el.states, s.states)
    copyto!(el.pending, s.states)
    return el
end
function _load_element!(el::QSF.QuadShellElementData, s)
    copyto!(el.states, s.states)
    copyto!(el.pending, s.states)
    for (committed, trial, saved) in zip(QUAD_HISTORY, QUAD_TRIAL, s.history)
        copyto!(getfield(el, committed), saved)
        copyto!(getfield(el, trial), saved)
    end
    return el
end

save_contribution(c::ShellContribution) = [map(_element_snapshot, g.model.elements) for g in c.groups]

function load_contribution!(c::ShellContribution, state)
    length(state) == length(c.groups) || throw(ArgumentError("shell snapshot has the wrong number of groups"))
    for (g, saved) in zip(c.groups, state)
        length(saved) == length(g.model.elements) || throw(ArgumentError("shell snapshot has the wrong number of elements"))
        all(s -> length(s.states) == length(first(g.model.elements).states), saved) ||
            throw(ArgumentError("shell snapshot has the wrong number of layer states"))
        foreach(_load_element!, g.model.elements, saved)
    end
    c.cache_valid = false
    return c
end

_section_results(model::QSF.PlasticShellModel, u) = QSF.element_results(model, u)
# The triangle has one result per cell; the quadrilateral one per quadrature point.
_section_results(model::TSF.PlasticShellModel, u) = [[r] for r in TSF.element_results(model, u)]
_von_mises(σ) = sqrt(max(σ[1]^2 - σ[1] * σ[2] + σ[2]^2 + 3σ[3]^2, 0.0))

"""
    shell_results(c::ShellContribution, u) -> (; sections, von_mises, plastic_strain)

Stress results of the committed state of a nonlinear analysis at its converged
displacements `u`; call it from a solver `callback` or after the solve. All three are
indexed by cell of the `ShellModel` grid: `sections` holds the element package's
section results at every quadrature point (`N`, `M`, `εm`, `κ`, `ε̄p`, `σ_layers`, in the
cell's local frame), `von_mises` and `plastic_strain` the largest layer value in the cell.
"""
function shell_results(c::ShellContribution, u::AbstractVector)
    length(u) == length(c.last_u) || throw(DimensionMismatch("displacement vector has the wrong length"))
    ncells = sum(g -> length(g.cells), c.groups)
    sections = Vector{Any}(undef, ncells)
    von_mises = zeros(ncells)
    plastic_strain = zeros(ncells)
    for g in c.groups
        for (cell, points) in zip(g.cells, _section_results(g.model, u[g.dofs]))
            sections[cell] = points
            von_mises[cell] = maximum(p -> maximum(_von_mises, p.σ_layers), points)
            plastic_strain[cell] = maximum(p -> p.ε̄p, points)
        end
    end
    return (; sections, von_mises, plastic_strain)
end
