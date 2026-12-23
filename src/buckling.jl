# Linear (eigenvalue) buckling: K φ = λ (-Kg) φ, with the geometric stiffness Kg of the
# prebuckling membrane forces of a linear static solution. The element geometric
# stiffness matrices are those of the shell packages.

# Membrane stiffness of the displacement functions (nodes first, then any bubbles) and
# the resulting nodal-to-all-functions map, so that the prebuckling membrane strain
# includes the condensed incompatible modes and is free of parasitic shear.
function _membrane_recovery(Dm, cv, nnode::Int)
    n = getnbasefunctions(cv)
    ke = QSF.calculate_element_membrane_stiffness_matrix(Dm, cv)
    m = 2nnode
    n == nnode && return Matrix{Float64}(I, m, m)
    return vcat(Matrix{Float64}(I, m, m), -(ke[m+1:2n, m+1:2n] \ ke[m+1:2n, 1:m]))
end

function _membrane_force(Dm, cv, a, q)
    ε = zeros(3)
    for i in 1:getnbasefunctions(cv)
        dN = shape_gradient(cv, q, i)
        ε[1] += dN[1] * a[2i-1]
        ε[2] += dN[2] * a[2i]
        ε[3] += dN[2] * a[2i-1] + dN[1] * a[2i]
    end
    return Dm * ε
end

struct _GeometricCache{M,G}
    cv_m::M      # displacement functions used for the membrane strain
    cv_g::G      # corner functions used by the element geometric stiffness
end
_quad_geometric_cache() = _GeometricCache(CellValues(QUAD_QRM, QSF.IP6(), QSF.IP4()),
                                          CellValues(QUAD_QRM, QSF.IP4(), QSF.IP4()))
_tri_geometric_cache() = _GeometricCache(CellValues(TRI_QR1, TSF.IP3(), TSF.IP3()),
                                         CellValues(TRI_QR1, TSF.IP3(), TSF.IP3()))

"local frame and planar coordinates, local membrane forces N (3 × nq) of one cell for nodal translations `ug`"
function _cell_membrane_forces!(cache::_GeometricCache, x, m::Material, t::Real, ug, pkg)
    nnode = length(x)
    T = pkg.calculation_rotation_matrix(x)
    xl = pkg.global_nodal_coords_to_planar_coords(x, T)
    reinit!(cache.cv_m, xl)
    Dm = pkg.calculate_membrane_constitutive_matrix(m.E, m.ν, t)
    d = zeros(2nnode)
    for i in 1:nnode, c in 1:2
        d[2(i-1)+c] = sum(T[k, c] * ug[3(i-1)+k] for k in 1:3)
    end
    a = _membrane_recovery(Dm, cache.cv_m, nnode) * d
    nq = getnquadpoints(cache.cv_m)
    N = zeros(3, nq)
    for q in 1:nq
        N[:, q] .= _membrane_force(Dm, cache.cv_m, a, q)
    end
    return T, xl, N
end

const _KEEP_15 = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

function _element_geometric_stiffness(cache, xl, T, N, pkg)
    reinit!(cache.cv_g, xl)
    if length(xl) == 4
        kg = QSF.calculate_element_geometric_stiffness_matrix(cache.cv_g, N[1, :], N[2, :], N[3, :])
        k = zeros(24, 24)
        k[QSF.MAP_20_TO_24, QSF.MAP_20_TO_24] = kg
        order = QSF.FIELD_ORDER_24
    else
        kg = TSF.calculate_element_geometric_stiffness_matrix(cache.cv_g, N[1, :], N[2, :], N[3, :], T)
        k = zeros(18, 18)
        k[_KEEP_15, _KEEP_15] = kg
        order = TRI_FIELD_ORDER
    end
    Te = pkg.rotation_matrix_for_element_stiffness_drilling(T)
    return (Te * k * Te')[order, order]
end

function _each_membrane_cell(f, model::ShellModel, u::AbstractVector)
    length(u) == ndofs(model.dh) || throw(DimensionMismatch("displacement vector has the wrong length"))
    for sdh in model.dh.subdofhandlers
        quad = getcelltype(sdh) <: Quadrilateral
        cache = quad ? _quad_geometric_cache() : _tri_geometric_cache()
        pkg = quad ? QSF : TSF
        ru = dof_range(sdh, :u)
        for cell in CellIterator(sdh)
            c = cellid(cell)
            T, xl, N = _cell_membrane_forces!(cache, getcoordinates(cell), model.materials[c],
                                              model.thickness[c], u[celldofs(cell)[ru]], pkg)
            f(cell, c, cache, T, xl, N, pkg)
        end
    end
    return nothing
end

"""
    membrane_forces(model::ShellModel, u) -> 3 × ncells matrix

Linear elastic membrane forces per unit length `[Nx, Ny, Nxy]` (tension positive), averaged
over the quadrature points of each cell, in that cell's local frame.
"""
function membrane_forces(model::ShellModel, u::AbstractVector)
    out = zeros(3, getncells(model.grid))
    _each_membrane_cell(model, u) do _, c, _, _, _, N, _
        out[:, c] .= vec(sum(N; dims = 2)) ./ size(N, 2)
    end
    return out
end

"""
    geometric_stiffness(model::ShellModel, u)

Assemble the geometric stiffness of the linear elastic membrane forces at displacements `u`.
"""
function geometric_stiffness(model::ShellModel, u::AbstractVector)
    Kg = allocate_matrix(model.dh)
    assembler = start_assemble(Kg)
    _each_membrane_cell(model, u) do cell, _, cache, T, xl, N, pkg
        assemble!(assembler, celldofs(cell), _element_geometric_stiffness(cache, xl, T, N, pkg))
    end
    return Kg
end

# K-orthonormal basis of the columns of W, dropping directions that are numerically dependent.
function _k_orthonormalize(W, K)
    s = [sqrt(max(dot(w, K * w), 0.0)) for w in eachcol(W)]
    keep = findall(>(0), s)
    isempty(keep) && return W[:, keep]
    W = W[:, keep] ./ s[keep]'
    e = eigen(Symmetric(W' * (K * W)))
    good = findall(>(1.0e-12), e.values)
    return W * (e.vectors[:, good] ./ sqrt.(e.values[good])')
end

# Block Lanczos with full reorthogonalization in the A inner product for the largest
# μ of -Kg φ = μ A φ, from the starting block `X`. Returns the leading values and vectors
# and whether they converged within `maxdim` basis vectors. A block method resolves
# repeated buckling loads.
function _block_lanczos(K, A, F, Kg, X, nmodes::Int; tol, maxdim::Int)
    n = size(A, 1)
    block = _k_orthonormalize(X, A)
    Q = zeros(n, 0); H = zeros(0, 0); GQ = zeros(n, 0)
    while true
        G = -(Kg * block)
        H = [H Q'*G; G'*Q block'*G]
        Q = hcat(Q, block); GQ = hcat(GQ, G)
        e = eigen(Symmetric((H + H') / 2))
        idx = reverse(eachindex(e.values))[1:min(nmodes, length(e.values))]
        idx = filter(i -> e.values[i] > 1.0e-12 * maximum(abs, e.values), idx)
        μ = e.values[idx]
        φ = Q * e.vectors[:, idx]
        Aφ = A * φ
        R = GQ * e.vectors[:, idx] - Aφ .* μ'
        # R / μ is the residual of the unshifted problem, so it is measured against K φ
        Kφ = K * φ
        residual = [norm(R[:, i]) / (μ[i] * norm(Kφ[:, i])) for i in eachindex(μ)]
        converged = length(idx) == nmodes && all(<=(tol), residual)
        @debug "block Lanczos" size(Q, 2) μ residual
        (converged || size(Q, 2) >= n) && return μ, φ, true
        block = F \ G
        for _ in 1:2
            block -= Q * (Q' * (A * block))
        end
        block = _k_orthonormalize(block, A)
        block -= Q * (Q' * (A * block))
        size(block, 2) == 0 && return μ, φ, true         # invariant subspace: nothing more to find
        size(Q, 2) + size(block, 2) > maxdim && return μ, φ, false
    end
end

function _try_cholesky(A)
    try
        return cholesky(Symmetric(A))
    catch e
        e isa PosDefException || rethrow()
        return nothing
    end
end

# Lowest positive λ of K φ = λ (-Kg) φ. Closely spaced loads converge slowly about zero, so
# an unconverged run is restarted about a shift s below the lowest load, where
# (K + s Kg) φ = (λ - s) (-Kg) φ is still positive definite and better separated.
function _buckling_eigen(K, Kg, nmodes::Int; tol, maxdim::Int, maxrestarts::Int = 8)
    n = size(K, 1)
    F = _try_cholesky(K)
    F === nothing &&
        throw(ArgumentError("the supported elastic stiffness is not positive definite; restrain all rigid-body modes"))
    A = K; shift = 0.0
    p = min(nmodes + 2, n)
    X = [sin(1.7i * j + j^2) for i in 1:n, j in 1:p]
    for restart in 0:maxrestarts
        μ, φ, converged = _block_lanczos(K, A, F, Kg, X, nmodes; tol, maxdim = min(maxdim, n))
        isempty(μ) && return Float64[], φ, Float64[]     # the reference load has no positive buckling factor
        factors = shift .+ 1 ./ μ
        if converged
            Kφ = K * φ
            Gφ = Kg * φ
            residuals = [norm(Kφ[:, i] + factors[i] * Gφ[:, i]) / norm(Kφ[:, i]) for i in eachindex(factors)]
            return factors, φ, residuals
        end
        restart == maxrestarts && break
        # Ritz values bound the lowest load from above; back off until K + s Kg is positive definite.
        gap = 0.95 * (factors[1] - shift)
        while true
            As = K + (shift + gap) * Kg
            Fs = _try_cholesky(As)
            Fs === nothing || (A = As; F = Fs; shift += gap; break)
            gap /= 2
            gap > 1.0e-6 * factors[1] || error("no usable shift was found below the lowest buckling load")
        end
        X = hcat(φ, X[:, 1:max(p - size(φ, 2), 1)])
    end
    error("the buckling loads did not converge; raise maxdim or tol, or request fewer modes")
end

"""
    solve_buckling(model::ShellModel, f; nmodes = 5, fixed_nodes = Int[], fixed_dofs = Int[],
                   prescribed = Dict(), tol = 1e-7, maxdim = 120, kwargs...)

Linear eigenvalue buckling of an elastic shell model. The reference load `f` and
`prescribed` displacements are applied in a linear static analysis, and the lowest positive
load factors of `(K + λ Kg) φ = 0` are returned:

- `factors`: buckling load factors `λ`, ascending; the critical load is `λ * f`;
- `modes`: one full DOF vector per column, scaled to a largest nodal translation of one;
- `residuals`: relative eigenpair residuals;
- `u`, `reactions`, `K`, `Kg`: the reference static solution and matrices.

Supports are the same in the static and buckling problems. Loads that only cause buckling
when reversed (negative factors) are not returned; the result is empty if there is no
positive factor. Hardening is ignored. `maxdim` is the number of Lanczos vectors kept before a shifted
restart. `kwargs` (`solver`, `Cs`, `drilling`, `drilling_gamma`) are
passed to `solve_static`.
"""
function solve_buckling(model::ShellModel, f::AbstractVector{<:Real}; nmodes::Integer = 5,
                        fixed_nodes = Int[], fixed_dofs = Int[], prescribed = Dict{Int,Float64}(),
                        tol::Real = 1.0e-7, maxdim::Integer = 120, kwargs...)
    nmodes >= 1 || throw(ArgumentError("nmodes must be positive"))
    static = solve_static(model, f; fixed_nodes, fixed_dofs, prescribed, kwargs...)
    n = length(static.u)
    Kg = geometric_stiffness(model, static.u)
    mask, _ = _constraint_data(n, fixed_dofs, prescribed)
    for node in fixed_nodes
        mask[model.nd[:, node]] .= true
    end
    free = findall(!, mask)
    factors, φ, residuals = _buckling_eigen(static.K[free, free], Kg[free, free], min(Int(nmodes), length(free));
                                            tol, maxdim = max(Int(maxdim), 4(Int(nmodes) + 2)))
    modes = zeros(n, length(factors))
    modes[free, :] .= φ
    for mode in eachcol(modes)
        d = nodal_displacements(model, mode)
        node = argmax(vec(sum(abs2, d; dims = 1)))
        # the sign is arbitrary: make the largest component of the largest translation positive
        k = argmax(abs.(d[:, node]))
        mode ./= sign(d[k, node]) * norm(d[:, node])
    end
    return (; factors, modes, residuals, static.u, static.reactions, static.K, Kg)
end

"""
    imperfect_model(model::ShellModel, shape, amplitude) -> ShellModel

Copy of `model` with its nodes moved by `amplitude` times the translations of the DOF vector
`shape`, e.g. a mode of [`solve_buckling`](@ref) as the initial geometric imperfection of a
nonlinear collapse analysis. DOF numbers are unchanged.
"""
function imperfect_model(model::ShellModel, shape::AbstractVector, amplitude::Real)
    d = nodal_displacements(model, shape)
    g = model.grid
    nodes = [Node(node.x + amplitude * Vec{3}((d[1, i], d[2, i], d[3, i]))) for (i, node) in enumerate(g.nodes)]
    grid = Grid(copy(g.cells), nodes; cellsets = copy(g.cellsets), nodesets = copy(g.nodesets),
                facetsets = copy(g.facetsets))
    return ShellModel(grid, model.materials, model.thickness)
end
