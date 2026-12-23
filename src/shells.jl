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
                            section, Cs, drilling, drilling_gamma)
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
        Cs === nothing ? QSF.PlasticShellModel(local_dh, section; drilling, drilling_gamma) :
                         QSF.PlasticShellModel(local_dh, section; Cs, drilling, drilling_gamma)
    else
        Cs === nothing ? TSF.PlasticShellModel(local_dh, section; drilling, drilling_gamma) :
                         TSF.PlasticShellModel(local_dh, section; Cs, drilling, drilling_gamma)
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
                       Cs = nothing, drilling = :hughes_brezzi, drilling_gamma = 1.0)

Create geometrically nonlinear, elastic-plastic quad/tri shell contributions. Cells
are grouped by formulation, material and thickness; each group reuses the corresponding
package's `PlasticShellModel`. A material with `hardening = nothing` is elastic;
`HardeningCurve(σy)` gives elastic-perfectly plastic behavior. `Cs = nothing` selects
the formulation's own default.
"""
function shell_contribution(model::ShellModel; nlayers::Int = 5, rule::Symbol = :gauss,
                            Cs = nothing, drilling::Symbol = :hughes_brezzi,
                            drilling_gamma::Real = 1.0)
    nlayers > 0 || throw(ArgumentError("nlayers must be positive"))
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
        push!(groups, _local_shell_group(model, cells, kind, section, Cs, drilling, drilling_gamma))
    end
    return ShellContribution(groups, zeros(ndofs(model.dh)), false)
end

function pattern_entries(c::ShellContribution)
    entries = Tuple{Int,Int}[]
    for g in c.groups
        rows = rowvals(g.K)
        for j in axes(g.K, 2), q in nzrange(g.K, j)
            push!(entries, (g.dofs[rows[q]], g.dofs[j]))
        end
    end
    return entries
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
    for g in c.groups
        _assemble_local!(g, u)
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

# Only element history is state; grids, DOF maps and workspaces remain shared.
save_contribution(c::ShellContribution) = [deepcopy(g.model.elements) for g in c.groups]

function load_contribution!(c::ShellContribution, state)
    length(state) == length(c.groups) || throw(ArgumentError("shell snapshot has the wrong number of groups"))
    for (g, saved) in zip(c.groups, state)
        length(saved) == length(g.model.elements) || throw(ArgumentError("shell snapshot has the wrong number of elements"))
        copyto!(g.model.elements, deepcopy(saved))
    end
    c.cache_valid = false
    return c
end
