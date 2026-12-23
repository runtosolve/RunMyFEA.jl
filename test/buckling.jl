# Linear buckling, imperfections, incremental reactions and shell stress results.
using Test, RunMyFEA, Ferrite, LinearAlgebra, SparseArrays

function plate_mesh(nx, ny, a, b, kind)
    id(i, j) = j * (nx + 1) + i + 1
    nodes = [Node((a * i / nx, b * j / ny, 0.0)) for j in 0:ny for i in 0:nx]
    cells = Union{Quadrilateral, Triangle}[]
    for j in 0:(ny - 1), i in 0:(nx - 1)
        c = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))
        if kind == :tri || (kind == :mixed && i < nx ÷ 2)
            push!(cells, Triangle(c[[1, 2, 3]]), Triangle(c[[1, 3, 4]]))
        else
            push!(cells, Quadrilateral(c))
        end
    end
    return Grid(cells, nodes), id
end

# Simply supported a × b plate, unit axial compressive stress when `sign = 1`.
function compressed_plate(kind; aspect = 1, n = 16, b = 100.0, t = 1.0, sign = 1.0)
    nx = aspect * n
    grid, id = plate_mesh(nx, n, aspect * b, b, kind)
    model = ShellModel(grid, Material(200_000.0, 0.3), t)
    nd = node_dofs(model)
    f = zeros(ndofs(model.dh))
    for j in 0:n
        w = sign * (j in (0, n) ? 0.5 : 1.0) * t * b / n
        add_nodal_load!(f, model, id(nx, j), [-w, 0.0, 0.0])
        add_nodal_load!(f, model, id(0, j), [w, 0.0, 0.0])
    end
    edges = [id(i, j) for i in 0:nx for j in 0:n if i in (0, nx) || j in (0, n)]
    fixed = vcat(nd[3, edges], [nd[1, id(nx ÷ 2, j)] for j in 0:n], [nd[2, id(i, n ÷ 2)] for i in 0:nx])
    σe = π^2 * 200_000.0 * t^2 / (12 * (1 - 0.3^2) * b^2)
    return model, f, fixed, σe
end

@testset "Plate buckling" begin
    for kind in (:quad, :tri, :mixed)
        model, f, fixed, σe = compressed_plate(kind)
        s = solve_buckling(model, f; fixed_dofs = fixed, nmodes = 3)
        # k = (m + 1/m)² for one transverse half-wave
        @test s.factors ./ σe ≈ [4.0, 6.25, 100 / 9] rtol = 0.05
        @test maximum(s.residuals) < 1.0e-6
        N = membrane_forces(model, s.u)                              # invariants: cell frames differ
        @test all(((Nx, Ny, Nxy),) -> Nx + Ny ≈ -1.0 && abs(Nx * Ny - Nxy^2) < 1.0e-8, eachcol(N))
        @test norm(s.Kg - s.Kg') <= 1.0e-10 * norm(s.Kg)
        for mode in eachcol(s.modes)
            @test maximum(norm, eachcol(nodal_displacements(model, mode))) ≈ 1.0
            @test all(iszero, mode[fixed])
        end
    end
    model, f, fixed, σe = compressed_plate(:quad; aspect = 3)
    s = solve_buckling(model, f; fixed_dofs = fixed, nmodes = 4)
    @test s.factors ./ σe ≈ [4.0, 4.3403, 4.6944, 5.1378] rtol = 0.03       # m = 3, 4, 2, 5
    shifted = solve_buckling(model, f; fixed_dofs = fixed, nmodes = 4, maxdim = 24)
    @test shifted.factors ≈ s.factors rtol = 1.0e-6                          # shifted restarts
    @test_throws ArgumentError solve_buckling(model, f; fixed_dofs = fixed, nmodes = 0)

    model, f, fixed, _ = compressed_plate(:quad; sign = -1.0)
    @test isempty(solve_buckling(model, f; fixed_dofs = fixed).factors)      # tension only
end

@testset "Repeated buckling loads" begin
    # Two equal, unconnected plates: every load occurs twice.
    g, _ = plate_mesh(6, 6, 100.0, 100.0, :quad)
    nn = getnnodes(g)
    nodes = vcat(g.nodes, [Node(n.x + Vec{3}((0.0, 0.0, 50.0))) for n in g.nodes])
    cells = vcat(Quadrilateral[c for c in g.cells], [Quadrilateral(c.nodes .+ nn) for c in g.cells])
    model = ShellModel(Grid(cells, nodes), Material(200_000.0, 0.3), 1.0)
    nd = node_dofs(model)
    edge = [i for (i, n) in enumerate(nodes) if n.x[1] in (0.0, 100.0) || n.x[2] in (0.0, 100.0)]
    left = [i for i in edge if nodes[i].x[1] == 0.0]
    right = [i for i in edge if nodes[i].x[1] == 100.0]
    s = solve_buckling(model, zeros(ndofs(model.dh)); nmodes = 4, prescribed = Dict(d => -0.01 for d in nd[1, right]),
                       fixed_dofs = vcat(nd[3, edge], nd[1, left], nd[2, [1, nn + 1]]))
    @test s.factors[1] ≈ s.factors[2] rtol = 1.0e-6
    @test s.factors[3] ≈ s.factors[4] rtol = 1.0e-6
    @test rank(s.modes[:, 1:2]; rtol = 1.0e-3) == 2
end

@testset "Imperfect model" begin
    model, _, _, _ = compressed_plate(:mixed; n = 4)
    shape = zeros(ndofs(model.dh))
    shape[node_dofs(model)[3, 7]] = 1.0
    moved = imperfect_model(model, shape, 0.25)
    @test moved.grid.nodes[7].x - model.grid.nodes[7].x ≈ Vec{3}((0.0, 0.0, 0.25))
    @test moved.grid.nodes[8].x == model.grid.nodes[8].x
    @test node_dofs(moved) == node_dofs(model)
end

@testset "Incremental reactions and shell results" begin
    for kind in (:quad, :tri, :mixed)
        E, ν, t, σy, b = 1000.0, 0.3, 0.1, 5.0, 1.0
        grid, id = plate_mesh(2, 2, 1.0, b, kind)
        model = ShellModel(grid, Material(E, ν; hardening = HardeningCurve(σy)), t)
        nd = node_dofs(model)
        left, right = [id(0, j) for j in 0:2], [id(2, j) for j in 0:2]
        shells = shell_contribution(model)
        reactions = zeros(ndofs(model.dh))
        history = Float64[]
        problem = incremental_problem(model; residual! = (r, u, s) -> fill!(r, 0.0),
            tangent! = (K, r, u, s) -> (fill!(nonzeros(K), 0.0); fill!(r, 0.0); nothing),
            contributions = (shells,), fixed_dofs = vcat(vec(nd[3:6, :]), nd[1, left], nd[2, 1]), reactions,
            prescribed = Dict(d => (s -> 0.02s) for d in nd[1, right]))
        out = solve_incremental(problem; steps = StepControl(Δt = 0.1, Δt_max = 0.1),
                                callback = (s, u) -> (push!(history, sum(reactions[nd[1, right]])); nothing))
        @test out.converged
        @test history[1] ≈ E * 0.002 * b * t rtol = 0.01                    # elastic first step
        @test history[end] ≈ σy * b * t rtol = 0.03                         # perfectly plastic plateau
        @test sum(reactions[nd[1, left]]) ≈ -history[end] rtol = 1.0e-5
        results = shell_results(shells, out.u)
        @test length(results.sections) == getncells(grid)
        @test all(isapprox.(results.von_mises, σy; rtol = 1.0e-6))
        @test all(>(0.01), results.plastic_strain)
    end
    model, _, _, _ = compressed_plate(:quad; n = 2)
    @test_throws DimensionMismatch incremental_problem(model; residual! = (r, u, t) -> r,
        tangent! = (K, r, u, t) -> nothing, reactions = zeros(3))
end
