"""
    ShellModel(grid, materials, thickness)
    ShellModel(grid, material, thickness)

A three-dimensional Ferrite grid of linear triangles and/or quadrilaterals with six
DOFs per attached node: three translations `:u` followed by three rotations `:θ`.
`materials` and `thickness` contain one entry per cell.
"""
struct ShellModel
    grid::Grid
    dh::DofHandler
    materials::Vector{Material}
    thickness::Vector{Float64}
    nd::Matrix{Int}
end

function shell_dofhandler(grid::Grid)
    Ferrite.getspatialdim(grid) == 3 || throw(ArgumentError("ShellModel requires a three-dimensional grid"))
    quad = findall(cell -> cell isa Quadrilateral, grid.cells)
    tri = findall(cell -> cell isa Triangle, grid.cells)
    length(quad) + length(tri) == getncells(grid) ||
        throw(ArgumentError("ShellModel supports only Triangle and Quadrilateral cells"))
    isempty(quad) && isempty(tri) && throw(ArgumentError("the grid has no shell cells"))

    dh = DofHandler(grid)
    for (ids, shape) in ((quad, RefQuadrilateral), (tri, RefTriangle))
        isempty(ids) && continue
        sdh = SubDofHandler(dh, Set(ids))
        add!(sdh, :u, Lagrange{shape,1}()^3)
        add!(sdh, :θ, Lagrange{shape,1}()^3)
    end
    close!(dh)
    return dh
end

function _node_dofs(dh::DofHandler, grid::Grid)
    nd = zeros(Int, 6, getnnodes(grid))
    for sdh in dh.subdofhandlers
        ru = dof_range(sdh, :u)
        rθ = dof_range(sdh, :θ)
        for cell in CellIterator(sdh)
            cd = celldofs(cell)
            for (a, node) in enumerate(cell.nodes), k in 1:3
                nd[k, node] = cd[ru[3(a - 1) + k]]
                nd[3 + k, node] = cd[rθ[3(a - 1) + k]]
            end
        end
    end
    return nd
end

function ShellModel(grid::Grid, materials::AbstractVector{<:Material}, thickness::AbstractVector{<:Real})
    ncells = getncells(grid)
    length(materials) == ncells || throw(ArgumentError("one material is required per cell"))
    length(thickness) == ncells || throw(ArgumentError("one thickness is required per cell"))
    all(t -> isfinite(t) && t > 0, thickness) ||
        throw(ArgumentError("all shell thicknesses must be finite and positive"))
    dh = shell_dofhandler(grid)
    return ShellModel(grid, dh, collect(Material, materials), collect(Float64, thickness), _node_dofs(dh, grid))
end

ShellModel(grid::Grid, material::Material, thickness::Real) =
    ShellModel(grid, fill(material, getncells(grid)), fill(Float64(thickness), getncells(grid)))
ShellModel(grid::Grid, material::Material, thickness::AbstractVector{<:Real}) =
    ShellModel(grid, fill(material, getncells(grid)), thickness)
ShellModel(grid::Grid, materials::AbstractVector{<:Material}, thickness::Real) =
    ShellModel(grid, materials, fill(Float64(thickness), getncells(grid)))

"""Return the 6 × nnodes global-DOF table; unused grid nodes have zero entries."""
node_dofs(model::ShellModel) = model.nd

"""Return a 3 × nnodes matrix of translational displacements."""
function nodal_displacements(model::ShellModel, u::AbstractVector)
    length(u) == ndofs(model.dh) || throw(DimensionMismatch("displacement vector has the wrong length"))
    out = zeros(Float64, 3, size(model.nd, 2))
    for node in axes(model.nd, 2)
        all(d -> d != 0, view(model.nd, 1:3, node)) || continue
        for k in 1:3
            out[k, node] = u[model.nd[k, node]]
        end
    end
    return out
end

const TRI_QR1 = QuadratureRule{RefTriangle}(1)
const TRI_QR3 = QuadratureRule{RefTriangle}(2)
const QUAD_QRM = QuadratureRule{RefQuadrilateral}(2)
const QUAD_QRB = QuadratureRule{RefQuadrilateral}(3)
const TRI_FIELD_ORDER = [1, 2, 3, 7, 8, 9, 13, 14, 15, 4, 5, 6, 10, 11, 12, 16, 17, 18]

"""
    element_stiffness(x, E, ν, t; Cs = nothing, drilling = :hughes_brezzi, drilling_gamma = 1.0)

Global-axis elastic stiffness of one three-node or four-node shell element in
Ferrite field order. `Cs = nothing` selects each element package's own default.
"""
function element_stiffness(x, E::Real, ν::Real, t::Real; Cs = nothing,
                           drilling::Symbol = :hughes_brezzi, drilling_gamma::Real = 1.0)
    isfinite(E) && E > 0 || throw(ArgumentError("E must be finite and positive"))
    isfinite(ν) && 0 <= ν < 0.5 || throw(ArgumentError("ν must satisfy 0 <= ν < 0.5"))
    isfinite(t) && t > 0 || throw(ArgumentError("shell thickness must be finite and positive"))
    if length(x) == 3
        cs = Cs === nothing ? TSF.DEFAULT_SHEAR_RELAXATION : Cs
        T = TSF.calculation_rotation_matrix(x)
        xl = TSF.global_nodal_coords_to_planar_coords(x, T)
        k = TSF.local_elastic_stiffness_matrix!(TRI_QR1, TRI_QR3, TSF.IP3(), TSF.IP6(), E, ν, t, xl;
                                                Cs = cs, drilling, drilling_gamma)
        Te = TSF.rotation_matrix_for_element_stiffness_drilling(T)
        return (Te * k * Te')[TRI_FIELD_ORDER, TRI_FIELD_ORDER]
    elseif length(x) == 4
        cs = Cs === nothing ? QSF.DEFAULT_SHEAR_RELAXATION : Cs
        T = QSF.calculation_rotation_matrix(x)
        xl = QSF.global_nodal_coords_to_planar_coords(x, T)
        k = QSF.local_elastic_stiffness_matrix!(QUAD_QRM, QUAD_QRB, QSF.IP4(), QSF.IP6(), E, ν, t, xl;
                                                Cs = cs, drilling, drilling_gamma)
        Te = QSF.rotation_matrix_for_element_stiffness_drilling(T)
        return (Te * k * Te')[QSF.FIELD_ORDER_24, QSF.FIELD_ORDER_24]
    end
    throw(ArgumentError("a shell element needs three or four node coordinates"))
end

element_stiffness(x, m::Material, t::Real; kwargs...) = element_stiffness(x, m.E, m.ν, t; kwargs...)

"""Assemble the linear elastic stiffness of every cell in a ShellModel."""
function assemble_stiffness(model::ShellModel; kwargs...)
    K = allocate_matrix(model.dh)
    assembler = start_assemble(K)
    for sdh in model.dh.subdofhandlers, cell in CellIterator(sdh)
        c = cellid(cell)
        ke = element_stiffness(getcoordinates(cell), model.materials[c], model.thickness[c]; kwargs...)
        assemble!(assembler, celldofs(cell), ke)
    end
    return K
end

"""Add a nodal force and optional moment to a global load vector."""
function add_nodal_load!(f::AbstractVector, model::ShellModel, node::Integer,
                         force::AbstractVector{<:Real}; moment = nothing)
    1 <= node <= size(model.nd, 2) || throw(BoundsError(model.nd, (:, node)))
    all(d -> d != 0, view(model.nd, :, node)) || throw(ArgumentError("node $node has no shell DOFs"))
    length(force) == 3 || throw(DimensionMismatch("force must have three components"))
    moment === nothing || length(moment) == 3 || throw(DimensionMismatch("moment must have three components"))
    length(f) == ndofs(model.dh) || throw(DimensionMismatch("load vector has the wrong length"))
    for k in 1:3
        f[model.nd[k, node]] += force[k]
        moment === nothing || (f[model.nd[3 + k, node]] += moment[k])
    end
    return f
end
