# Supports, displacement control, snapshot handles and the contact pattern.
using Test, RunMyFEA, Ferrite, LinearAlgebra, SparseArrays
import FastFEASolver as FFS
import SurfaceContact as SC

function quad_plate(nx, ny)
    id(i, j) = j * (nx + 1) + i + 1
    nodes = [Node((1.0i / nx, 1.0j / ny, 0.0)) for j in 0:ny for i in 0:nx]
    cells = [Quadrilateral((id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))) for j in 0:ny-1 for i in 0:nx-1]
    return Grid(cells, nodes), id
end

@testset "Static supports" begin
    grid, id = quad_plate(2, 2)
    model = ShellModel(grid, Material(1000.0, 0.3), 0.1)
    nd = node_dofs(model)
    f = zeros(ndofs(model.dh))
    add_nodal_load!(f, model, id(2, 1), [1.0, 0.0, 0.0])
    @test_throws ArgumentError solve_static(model, f)                           # nothing restrained
    err = try solve_static(model, f; fixed_dofs = vec(nd[3:6, :])); nothing catch e; e end
    @test err isa ArgumentError && occursin("translation x", err.msg) && occursin("translation y", err.msg)
    err = try solve_static(model, f; fixed_dofs = vec(nd[[1, 2, 4, 5, 6], :])); nothing catch e; e end
    @test err isa ArgumentError && occursin("translation z", err.msg) && !occursin("rotation about z", err.msg)
    @test solve_static(model, f; fixed_nodes = [id(0, 0)], fixed_dofs = nd[2, id(0, 2)]).u[nd[1, id(2, 1)]] > 0
    @test size(rigid_body_modes(model)) == (ndofs(model.dh), 6)
    K = assemble_stiffness(model)
    @test norm(K * rigid_body_modes(model)) < 1.0e-8 * norm(K)
    @test_throws ArgumentError solve_static(model, f; fixed_nodes = [1], fixed_dofs = [nd[1, 1]], prescribed = Dict(nd[1, 1] => 0.1))

    K3 = sparse([1, 2, 3], [1, 2, 3], [2.0, 3.0, 0.0], 3, 3)                   # DOF 3 is a mechanism
    @test_throws ArgumentError solve_static(K3, [1.0, 1.0, 1.0]; fixed_dofs = [1])
    @test solve_static(K3, [1.0, 1.0, 0.0]; fixed_dofs = [1, 3]).u ≈ [0.0, 1 / 3, 0.0]
    @test_throws ArgumentError solve_static(K3, zeros(3); fixed_dofs = [1], prescribed = Dict(1 => 0.5))
end

@testset "DisplacementControl refuses prescribed displacements" begin
    K = sparse([1, 2, 3], [1, 2, 3], [2.0, 4.0, 5.0], 3, 3)
    residual!(r, u, t) = (r .= [2u[1] - 5t, 4u[2], 5u[3]]; r)
    tangent!(K, r, u, t) = (fill!(nonzeros(K), 0.0); K[1, 1] = 2.0; K[2, 2] = 4.0; K[3, 3] = 5.0; residual!(r, u, t); nothing)
    moving = incremental_problem(; K, residual!, tangent!, fixed_dofs = [2], prescribed = Dict(3 => t -> 0.3t))
    @test moving.prescribe! isa RunMyFEA.Prescriber
    @test_throws ArgumentError solve_incremental(moving; control = DisplacementControl(1))
    @test solve_incremental(moving).u ≈ [2.5, 0.0, 0.3]
    still = incremental_problem(; K, residual!, tangent!, fixed_dofs = [2], prescribed = Dict(3 => 0.0))
    @test_throws ArgumentError solve_incremental(still; control = DisplacementControl(1), u0 = [0.0, 0.1, 0.0])
    out = solve_incremental(still; control = DisplacementControl(1), steps = StepControl(Δt = 0.5, Δt_max = 0.5, t_end = 1.0))
    @test out.converged && out.u ≈ [1.0, 0.0, 0.0] && out.t[end] ≈ 0.4
end

@testset "Snapshot handles stay current" begin
    grid, id = quad_plate(1, 1)
    model = ShellModel(grid, Material(1000.0, 0.3), 0.1)
    nd = node_dofs(model)
    zero_r!(r, u, t) = fill!(r, 0.0)
    zero_t!(K, r, u, t) = (fill!(nonzeros(K), 0.0); fill!(r, 0.0); nothing)
    n = ndofs(model.dh)

    sphere = SC.RigidSphere((0.0, 0.0, -1.0), 1.0)
    pair = SC.ContactPair(model.dh, [1, 2], sphere; kn = 10.0, kt = 10.0, μ = 0.3)
    contact = contact_contribution(pair)
    problem = incremental_problem(model; residual! = zero_r!, tangent! = zero_t!, contributions = (contact,))
    pressed = zeros(n); pressed[nd[3, 1]] = -0.1
    problem.residual!(zeros(n), pressed, 0.0)
    commit_contribution!(contact, pressed, 0.0)
    snapshot = problem.save_state()
    SC.move!(sphere, (0.0, 0.0, -1.5))
    slid = copy(pressed); slid[nd[1, 1]] = 0.2
    problem.residual!(zeros(n), slid, 0.0)
    problem.load_state!(snapshot)
    @test contact.pairs[1] === pair                                             # the caller's object
    @test sphere.x0 == SC.Vec{3}((0.0, 0.0, -1.0))
    @test pair.evaluations == 2                                                 # commit evaluates once more
    @test SC.contact_normal_forces(pair) ≈ [1.0, 0.0]
    @test pair.state.stick_facet == [1, 1]                                      # an open node tracks its projection
    problem.residual!(zeros(n), pressed, 0.0)
    @test SC.contact_normal_forces(pair) ≈ [1.0, 0.0]

    # deformable master: the candidate lists are part of the snapshot
    grid2 = Grid([Triangle((1, 2, 3)), Triangle((4, 5, 6))],
                 [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0)), Node((0.0, 1.0, 0.0)),
                  Node((0.2, 0.2, 0.3)), Node((1.2, 0.2, 0.3)), Node((0.2, 1.2, 0.3))])
    model2 = ShellModel(grid2, Material(1000.0, 0.3), 0.1)
    pair2 = SC.ContactPair(model2.dh, [4], SC.shell_surface(grid2, [1]); kn = 1.0, margin = 1.0, search_every = 5)
    contact2 = contact_contribution(pair2)
    SC.contact_residual!(zeros(ndofs(model2.dh)), pair2, zeros(ndofs(model2.dh)))
    saved = save_contribution(contact2)
    candidates = copy(pair2.candidates[1])
    empty!(pair2.candidates[1]); pair2.evaluations = 7
    load_contribution!(contact2, saved)
    @test pair2.candidates[1] == candidates && pair2.evaluations == 1
    @test_throws ArgumentError load_contribution!(contact2, [saved[1], saved[1]])

    HAS_CONNECTORS || return
    Δ = [0.001, 0.01, 0.02, 0.04]; F = [10.0, 50.0, 40.0, 20.0]
    r = (0.7625445, 0.0766523, 0.06933533); z = (0.0, 0.0, 0.0, 0.0, 0.0)
    inputs = P4.Inputs(Float64[], "energy", Δ..., (-).(Δ)..., F..., (-).(F)..., r..., r..., z..., z..., z..., 0.0)
    set = DC.ConnectorSet([DC.Connector((1, 2), (3, 4), inputs)])
    connector = set.connectors[1]
    connectors = connector_contribution(set)
    cp = incremental_problem(; K = spzeros(4, 4), residual! = zero_r!, tangent! = zero_t!, contributions = (connectors,))
    u = [0.0, 0.0, 0.005, 0.0]
    cp.residual!(zeros(4), u, 0.0)
    commit_contribution!(connectors, u, 0.0)
    force = DC.connector_forces(set)
    snapshot = cp.save_state()
    u2 = [0.0, 0.0, 0.03, 0.0]
    cp.residual!(zeros(4), u2, 0.0)
    commit_contribution!(connectors, u2, 0.0)
    @test DC.connector_forces(set) != force
    cp.load_state!(snapshot)
    @test connectors.sets[1] === set && set.connectors[1] === connector
    @test DC.connector_forces(set) == force
    @test connector.p4.Cstrain ≈ 0.005
end

@testset "Shell snapshots hold only history" begin
    grid, id = quad_plate(2, 1)
    model = ShellModel(grid, Material(1000.0, 0.3; hardening = HardeningCurve(5.0)), 0.1)
    shells = shell_contribution(model; nlayers = 3)
    el = shells.groups[1].model.elements[1]
    snapshot = save_contribution(shells)
    @test Base.summarysize(snapshot) < 0.2 * Base.summarysize(shells.groups[1].model.elements)
    nd = node_dofs(model)
    u = zeros(ndofs(model.dh))
    for node in 1:getnnodes(grid)
        u[nd[1, node]] = 0.02 * grid.nodes[node].x[1]
    end
    problem = incremental_problem(model; residual! = (r, u, t) -> fill!(r, 0.0),
        tangent! = (K, r, u, t) -> (fill!(nonzeros(K), 0.0); fill!(r, 0.0); nothing), contributions = (shells,))
    problem.tangent!(problem.K, zeros(length(u)), u, 0.0)
    commit_contribution!(shells, u, 0.0)
    later = save_contribution(shells)
    problem.tangent!(problem.K, zeros(length(u)), 2u, 0.0)
    load_contribution!(shells, snapshot)
    @test all(s.ε̄p == 0 for s in el.states) && all(s.ε̄p == 0 for s in el.pending)
    @test iszero(el.α) && iszero(el.α_c) && iszero(el.d_last)
    load_contribution!(shells, later)
    @test el.α == el.α_c && el.d_last == el.d_last_c && any(s.ε̄p > 0 for s in el.states)
    @test_throws ArgumentError load_contribution!(shells, [snapshot[1][1:1]])
end

@testset "Contact pattern" begin
    grid, id = quad_plate(3, 3)
    model = ShellModel(grid, Material(1000.0, 0.3), 0.1)
    master = SC.shell_surface(grid, [1, 2, 5])
    pair = SC.ContactPair(model.dh, [11, 12, 16], master; kn = 1.0)
    entries = contact_pattern_entries(pair)
    @test allunique(entries)
    dofs = SC.nodal_dofs(model.dh)
    expected = Set{Tuple{Int,Int}}()
    for s in (11, 12, 16), a in (s, master.nodes...), b in (s, master.nodes...), i in 1:3, j in 1:3
        push!(expected, (dofs[i, a], dofs[j, b]))
    end
    @test Set(entries) == expected
    rigid = SC.ContactPair(model.dh, [11, 12], SC.RigidPlane((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)); kn = 1.0)
    @test length(contact_pattern_entries((pair, rigid))) == length(expected)   # slave blocks already present
    @test Set(contact_pattern_entries(rigid)) == Set((dofs[i, s], dofs[j, s]) for s in (11, 12) for i in 1:3 for j in 1:3)
end

@testset "Chunked shell groups" begin
    grid, id = quad_plate(12, 12)
    thickness = [0.1 + 0.05 * (c > 72) for c in 1:getncells(grid)]
    model = ShellModel(grid, Material(1000.0, 0.3; hardening = HardeningCurve(5.0)), thickness)
    one = shell_contribution(model; nlayers = 3, chunks = 1)
    split = shell_contribution(model; nlayers = 3, chunks = 3, min_chunk = 10)
    @test length(one.groups) == 2 && length(split.groups) == 6
    @test sort(reduce(vcat, g.cells for g in split.groups)) == 1:getncells(grid)
    @test Set(pattern_entries(one)) == Set(pattern_entries(split))
    n = ndofs(model.dh)
    u = [1.0e-3 * sin(0.3i) for i in 1:n]
    K1 = spzeros(n, n); r1 = zeros(n)
    K2 = spzeros(n, n); r2 = zeros(n)
    p1 = incremental_problem(model; residual! = (r, u, t) -> fill!(r, 0.0),
        tangent! = (K, r, u, t) -> (fill!(nonzeros(K), 0.0); fill!(r, 0.0); nothing), contributions = (one,))
    p2 = incremental_problem(model; residual! = (r, u, t) -> fill!(r, 0.0),
        tangent! = (K, r, u, t) -> (fill!(nonzeros(K), 0.0); fill!(r, 0.0); nothing), contributions = (split,))
    p1.tangent!(p1.K, r1, u, 0.0); p2.tangent!(p2.K, r2, u, 0.0)
    @test r1 ≈ r2 && p1.K ≈ p2.K
    commit_contribution!(one, u, 0.0); commit_contribution!(split, u, 0.0)
    s1 = shell_results(one, u); s2 = shell_results(split, u)
    @test s1.von_mises ≈ s2.von_mises && s1.plastic_strain ≈ s2.plastic_strain
    saved = save_contribution(split)
    @test length(saved) == 6
    load_contribution!(split, saved)
    @test_throws ArgumentError shell_contribution(model; chunks = 0)
end

@testset "fixed_nodes in incremental problems" begin
    grid, id = quad_plate(1, 1)
    model = ShellModel(grid, Material(1000.0, 0.3), 0.1)
    nd = node_dofs(model)
    problem = incremental_problem(model; residual! = (r, u, t) -> fill!(r, 0.0),
        tangent! = (K, r, u, t) -> (fill!(nonzeros(K), 0.0); fill!(r, 0.0); nothing),
        contributions = (shell_contribution(model),), fixed_nodes = [1, 2], fixed_dofs = [nd[3, 3], nd[3, 3]])
    u = ones(ndofs(model.dh))
    problem.prescribe!(u, 1.0)
    @test all(iszero, u[vec(nd[:, 1:2])]) && iszero(u[nd[3, 3]]) && u[nd[1, 3]] == 1.0
end
