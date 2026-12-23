using Test, RunMyFEA, Ferrite, LinearAlgebra, SparseArrays
import FastFEASolver as FFS
import QuadShellFiniteElement as QSF
import TriShellFiniteElement as TSF
import SurfaceContact as SC
import StressStrainCurves as SSC
# The extension packages are optional: their test sets are skipped when they cannot be loaded.
const HAS_CONNECTORS = try
    @eval import DingConnector as DC
    @eval import Pinching4Model as P4
    true
catch e
    @warn "DingConnector tests skipped" exception = (e, catch_backtrace())
    false
end
const HAS_VIEWER = try
    @eval import ShowMeFEA as SMF
    true
catch e
    @warn "ShowMeFEA tests skipped" exception = (e, catch_backtrace())
    false
end

zero_residual!(r, u, t) = fill!(r, 0.0)
function zero_tangent!(K, r, u, t)
    fill!(nonzeros(K), 0.0)
    fill!(r, 0.0)
    return nothing
end

shell_problem(model, contribution) = incremental_problem(model;
    residual! = zero_residual!, tangent! = zero_tangent!, contributions = (contribution,))

function mixed_grid()
    nodes = [
        Node((0.0, 0.0, 0.0)), Node((0.5, 0.0, 0.0)),
        Node((0.5, 1.0, 0.0)), Node((0.0, 1.0, 0.0)),
        Node((1.0, 0.0, 0.0)), Node((1.0, 1.0, 0.0)),
    ]
    cells = [Quadrilateral((1, 2, 3, 4)), Triangle((2, 5, 6)), Triangle((2, 6, 3))]
    return Grid(cells, nodes)
end

function single_shell_grid(kind)
    if kind == :tri
        nodes = [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0)), Node((0.0, 1.0, 0.0))]
        return Grid([Triangle((1, 2, 3))], nodes)
    elseif kind == :quad
        nodes = [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0)),
                 Node((1.0, 1.0, 0.0)), Node((0.0, 1.0, 0.0))]
        return Grid([Quadrilateral((1, 2, 3, 4))], nodes)
    end
    throw(ArgumentError("unknown shell kind $kind"))
end

function spring_residual!(r, u, t)
    r[1] = 2u[1] + 3u[1]^3 - 5t
    r[2] = 4u[2]
    r[3] = 5u[3]
    return r
end

function spring_tangent!(K, r, u, t)
    fill!(nonzeros(K), 0.0)
    K[1, 1] = 2 + 9u[1]^2
    K[2, 2] = 4.0
    K[3, 3] = 5.0
    spring_residual!(r, u, t)
    return nothing
end

function constraint_tangent!(K, r, u, t)
    fill!(nonzeros(K), 0.0)
    K[1, 1] = 4.0; K[1, 2] = 1.0
    K[2, 1] = 1.0; K[2, 2] = 3.0; K[2, 3] = 1.0
    K[3, 2] = 1.0; K[3, 3] = 2.0
    r[1] = u[1] + u[2]
    r[2] = u[1] + 2u[2] + u[3]
    r[3] = u[2] + u[3]
    return nothing
end

function p4_inputs()
    Δ = [0.001, 0.01, 0.02, 0.04]
    F = [10.0, 50.0, 40.0, 20.0]
    r = (0.7625445, 0.0766523, 0.06933533)
    z = (0.0, 0.0, 0.0, 0.0, 0.0)
    return P4.Inputs(Float64[], "energy", Δ..., (-).(Δ)..., F..., (-).(F)...,
                     r..., r..., z..., z..., z..., 0.0)
end

@testset "Material and hardening tables" begin
    m = Material(1000.0, 0.3)
    @test m.E == 1000.0 && m.ν == 0.3 && m.density == 0.0
    @test m.hardening === nothing
    @test_throws ArgumentError Material(0.0, 0.3)
    @test_throws ArgumentError Material(1000.0, 0.5)
    @test_throws ArgumentError Material(1000.0, 0.3; density = -1.0)
    @test_throws ArgumentError Material(1000.0, 0.3; hardening = 200.0)
    @test_throws ArgumentError HardeningCurve([0.1], [200.0])
    @test_throws ArgumentError HardeningCurve([0.0, 0.0], [200.0, 300.0])
    @test_throws ArgumentError HardeningCurve([0.0], [Inf])
    @test HardeningCurve(200.0).εp == [0.0]

    for kind in (:quad, :tri)
        section = shell_section(m, 0.2, kind; nlayers = 3)
        @test section.t == 0.2
        @test sum(section.w) ≈ 0.2
        @test isinf(only(section.mat.hardening.σ))
    end
    plastic = Material(1000.0, 0.3; hardening = HardeningCurve([0.0, 0.01], [200.0, 250.0]))
    @test shell_section(plastic, 0.1, Val(:quad)).mat.hardening.σ == [200.0, 250.0]
    @test shell_section(plastic, 0.1, Val(:tri)).mat.hardening.εp == [0.0, 0.01]
    @test_throws ArgumentError shell_section(m, -0.1, :quad)
    @test_throws ArgumentError shell_section(m, 0.1, :beam)
end

@testset "StressStrainCurves conversion" begin
    E = 200_000.0
    fy = 250.0
    ε = [0.0, 0.00125, 0.005, 0.02, 0.05, 0.1]
    curve = SSC.YunGardner2017(E, fy, 400.0, 0.01, 0.1, ε)
    hardening = hardening_curve(curve, E, fy)
    true_strain = log1p.(ε)
    true_stress = collect(curve.σ) .* (1 .+ ε)
    plastic_strain = true_strain .- true_stress ./ E
    keep = findall(i -> plastic_strain[i] > 1.0e-10 && true_stress[i] > 0, eachindex(ε))
    @test hardening.εp ≈ vcat(0.0, plastic_strain[keep])
    @test hardening.σ ≈ vcat(fy, true_stress[keep])
    @test all(diff(hardening.εp) .> 0)
    @test_throws ArgumentError hardening_curve(curve, 0.0, fy)
    @test_throws ArgumentError hardening_curve(curve, E, fy; tol = -1.0)
end

@testset "Mixed shell DOFs, assembly, and linear statics" begin
    grid = mixed_grid()
    E = 1000.0; ν = 0.3; thickness = 0.1; stress = 10.0
    model = ShellModel(grid, Material(E, ν), thickness)
    nd = node_dofs(model)
    n = ndofs(model.dh)
    @test n == 6getnnodes(grid)
    @test size(nd) == (6, getnnodes(grid))
    @test all(d -> d > 0, nd)
    @test sort(vec(nd)) == collect(1:n)  # quad/tri shared nodes have one DOF set

    K = assemble_stiffness(model)
    @test size(K) == (n, n)
    @test all(isfinite, nonzeros(K))
    @test norm(K - K') <= 1.0e-10 * norm(K)
    for component in 1:3
        translation = zeros(n)
        for node in 1:getnnodes(grid)
            translation[nd[component, node]] = 1.0
        end
        @test norm(K * translation) < 1.0e-8
    end

    f = zeros(n)
    resultant = stress * thickness
    add_nodal_load!(f, model, 5, [resultant / 2, 0.0, 0.0])
    add_nodal_load!(f, model, 6, [resultant / 2, 0.0, 0.0])
    fixed = unique(vcat(vec(nd[3:6, :]), nd[1, [1, 4]], nd[2, 1]))
    solution = solve_static(model, f; fixed_dofs = fixed)
    expected = zeros(n)
    for node in 1:getnnodes(grid)
        x = grid.nodes[node].x
        expected[nd[1, node]] = stress / E * x[1]
        expected[nd[2, node]] = -ν * stress / E * x[2]
    end
    @test norm(solution.u - expected) < 1.0e-10  # analytic plane-stress patch
    free = setdiff(1:n, fixed)
    @test norm(solution.reactions[free]) < 1.0e-9
    for component in 1:3
        dofs = nd[component, :]
        @test abs(sum(solution.reactions[dofs]) + sum(f[dofs])) < 1.0e-9
    end

    with_moment = zeros(n)
    add_nodal_load!(with_moment, model, 2, [1.0, 2.0, 3.0]; moment = [4.0, 5.0, 6.0])
    @test with_moment[nd[1:3, 2]] == [1.0, 2.0, 3.0]
    @test with_moment[nd[4:6, 2]] == [4.0, 5.0, 6.0]

    K3 = sparse([1, 2, 3], [1, 2, 3], [2.0, 3.0, 4.0], 3, 3)
    prescribed = solve_static(K3, [0.0, 0.0, 6.0]; fixed_dofs = [1], prescribed = Dict(2 => 0.5))
    @test prescribed.u ≈ [0.0, 0.5, 1.5]
    @test prescribed.reactions ≈ [0.0, 1.5, 0.0]
    @test_throws ArgumentError solve_static(K3, zeros(3); fixed_dofs = [1, 2, 3])
end

@testset "Nonlinear mixed-shell assembly" begin
    model = ShellModel(mixed_grid(), Material(1000.0, 0.3), 0.1)
    contribution = shell_contribution(model; nlayers = 2)
    @test length(contribution.groups) == 2  # one quad group and one tri group
    problem = shell_problem(model, contribution)
    n = ndofs(model.dh)
    u = zeros(n)
    r = zeros(n)
    problem.tangent!(problem.K, r, u, 0.0)
    @test norm(r) < 1e-10          # exact zero up to rounding, which differs between CPUs
    linearK = assemble_stiffness(model)
    @test norm(problem.K - linearK) <= 1.0e-9 * norm(linearK)

    u = [1.0e-4 * sin(1.7i) for i in 1:n]
    problem.tangent!(problem.K, r, u, 0.0)
    tangent_residual = copy(r)
    @test all(isfinite, nonzeros(problem.K))
    residual1 = zeros(n); problem.residual!(residual1, u, 0.0)
    residual2 = zeros(n); problem.residual!(residual2, u, 0.0)
    @test residual1 ≈ tangent_residual  # cached evaluation is not assembled twice
    @test residual2 ≈ residual1
end

@testset "Triangle nonlinear tangent finite difference" begin
    model = ShellModel(single_shell_grid(:tri), Material(1000.0, 0.3), 0.1)
    contribution = shell_contribution(model; nlayers = 2)
    problem = shell_problem(model, contribution)
    n = ndofs(model.dh)
    u0 = [1.0e-4 * sin(1.7i) for i in 1:n]
    r = zeros(n)
    problem.tangent!(problem.K, r, u0, 0.0)
    tangent = copy(problem.K)
    h = 1.0e-6
    worst = 0.0
    for j in 1:n
        restore_contribution!(contribution)
        up = copy(u0); up[j] += h
        rp = zeros(n); problem.residual!(rp, up, 0.0)
        restore_contribution!(contribution)
        um = copy(u0); um[j] -= h
        rm = zeros(n); problem.residual!(rm, um, 0.0)
        finite_difference = (rp - rm) / (2h)
        worst = max(worst, norm(finite_difference - tangent[:, j]) / max(1.0, norm(finite_difference)))
    end
    restore_contribution!(contribution)
    @test worst < 1.0e-6
end

@testset "Shell plastic commit, restore, and snapshots" begin
    for kind in (:tri, :quad)
        grid = single_shell_grid(kind)
        material = Material(1000.0, 0.3; hardening = HardeningCurve(5.0))
        model = ShellModel(grid, material, 0.1)
        contribution = shell_contribution(model; nlayers = 2)
        problem = shell_problem(model, contribution)
        nd = node_dofs(model)
        u = zeros(ndofs(model.dh))
        for node in 1:getnnodes(grid)
            u[nd[1, node]] = 0.02 * grid.nodes[node].x[1]
        end
        r = zeros(length(u))
        problem.tangent!(problem.K, r, u, 0.0)
        element = contribution.groups[1].model.elements[1]
        @test maximum(s.ε̄p for s in element.pending) > 0.0
        @test all(s.ε̄p == 0.0 for s in element.states)
        @test all(isfinite, nonzeros(problem.K))

        restore_contribution!(contribution)
        @test all(s.ε̄p == 0.0 for s in element.pending)
        problem.tangent!(problem.K, r, u, 0.0)
        commit_contribution!(contribution, u, 0.0)
        @test all(s.ε̄p > 0.0 for s in element.states)
        saved = save_contribution(contribution)
        saved_element = saved[1][1]

        problem.tangent!(problem.K, r, 2u, 0.0)
        @test maximum(s.ε̄p for s in element.pending) > maximum(s.ε̄p for s in element.states)
        load_contribution!(contribution, saved)
        element = contribution.groups[1].model.elements[1]
        @test [s.ε̄p for s in element.states] == [s.ε̄p for s in saved_element.states]
        @test [s.ε̄p for s in element.pending] == [s.ε̄p for s in saved_element.states]  # trial reset to committed
        @test !contribution.cache_valid
    end
end

@testset "FastFEASolver adapter and constraints" begin
    K = sparse([1, 2, 3], [1, 2, 3], [2.0, 4.0, 5.0], 3, 3)
    problem = incremental_problem(; K, residual! = spring_residual!, tangent! = spring_tangent!,
        fixed_dofs = [2], prescribed = Dict(3 => t -> 0.3t))
    result = solve_incremental(problem; steps = StepControl(;
        Δt = 0.25, Δt_min = 1.0e-6, Δt_max = 0.25, t_end = 1.0), rtol = 1.0e-10, atol = 1.0e-12)
    @test result.converged
    @test result.t ≈ [0.0, 0.25, 0.5, 0.75, 1.0]
    @test norm(result.u - [1.0, 0.0, 0.3]) < 1.0e-8  # 2u + 3u³ = 5 at u = 1
    @test problem.K[2, 2] == 1.0 && problem.K[3, 3] == 1.0

    Kc = sparse([1, 1, 2, 2, 2, 3, 3], [1, 2, 1, 2, 3, 2, 3],
                [4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0], 3, 3)
    constrained = incremental_problem(; K = Kc, residual! = zero_residual!,
        tangent! = constraint_tangent!, fixed_dofs = [2], prescribed = Dict(3 => t -> 0.3t))
    u = [0.7, 9.0, 9.0]
    constrained.prescribe!(u, 2.0)
    @test u == [0.7, 0.0, 0.6]
    r = zeros(3)
    constrained.tangent!(constrained.K, r, u, 2.0)
    @test constrained.K[1, 1] == 4.0
    @test constrained.K[2, 2] == 1.0 && constrained.K[3, 3] == 1.0
    @test constrained.K[1, 2] == 0.0 && constrained.K[2, 1] == 0.0
    @test constrained.K[2, 3] == 0.0 && constrained.K[3, 2] == 0.0
    @test r[1] ≈ 0.7 && r[2] == 0.0 && r[3] == 0.0

    history = Ref(2.0)
    K1 = sparse([1], [1], [1.0], 1, 1)
    stateful = incremental_problem(; K = K1, residual! = zero_residual!, tangent! = zero_tangent!,
        save_state = () -> history[], load_state! = value -> (history[] = value))
    snapshot = stateful.save_state()
    @test snapshot.base == 2.0 && isempty(snapshot.contributions)
    history[] = 9.0
    stateful.load_state!(snapshot)
    @test history[] == 2.0
    @test_throws ArgumentError incremental_problem(; K = K1, residual! = zero_residual!,
        tangent! = zero_tangent!, save_state = () -> 0.0)
end

@testset "SurfaceContact residual, tangent, pattern, and history" begin
    grid = Grid([Triangle((1, 2, 3))],
                [Node((0.0, 0.0)), Node((1.0, 0.0)), Node((0.0, 1.0))])
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefTriangle, 1}()^2)
    close!(dh)
    dofs = SC.nodal_dofs(dh)
    n = ndofs(dh)
    pair_direct = SC.ContactPair(dh, [1], SC.RigidPlane((0.0, -0.1), (0.0, 1.0)); kn = 10.0, kt = 10.0, μ = 0.1)
    pair = SC.ContactPair(dh, [1], SC.RigidPlane((0.0, -0.1), (0.0, 1.0)); kn = 10.0, kt = 10.0, μ = 0.1)
    u = zeros(n)
    u[dofs[1, 1]] = 0.05
    u[dofs[2, 1]] = -0.2
    direct_r = zeros(n)
    direct_K = SC.contact_residual_and_tangent!(direct_r, pair_direct, u)

    contribution = contact_contribution(pair)
    problem = incremental_problem(; K = spzeros(n, n), residual! = zero_residual!,
        tangent! = zero_tangent!, contributions = (contribution,))
    r = zeros(n)
    problem.tangent!(problem.K, r, u, 0.0)
    @test r ≈ direct_r
    @test problem.K ≈ direct_K
    @test length(Set(contact_pattern_entries(pair))) == 4

    commit_contribution!(contribution, u, 0.0)
    stick_x = copy(pair.state.stick_x)
    stick_facet = copy(pair.state.stick_facet)
    u2 = copy(u); u2[dofs[1, 1]] = 1.0
    problem.residual!(zeros(n), u2, 0.0)
    @test pair.state.trial_x != stick_x
    restore_contribution!(contribution)
    @test pair.state.trial_x == stick_x
    @test pair.state.trial_facet == stick_facet

    commit_contribution!(contribution, u, 0.0)
    expected_stick = copy(pair.state.stick_x)
    expected_trial = copy(pair.state.trial_x)
    snapshot = problem.save_state()
    @test snapshot.base === nothing
    problem.residual!(zeros(n), u2, 0.0)
    problem.load_state!(snapshot)
    restored = contribution.pairs[1]
    @test restored.state.stick_x == expected_stick
    @test restored.state.trial_x == expected_trial
    @test_throws ArgumentError add_tangent!(spzeros(n, n), zeros(n), contribution, u, 0.0)
end

@testset "Contact pattern covers different current and stick facets" begin
    nodes = [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0)), Node((0.0, 1.0, 0.0)),
             Node((1.0, 1.0, 0.0)), Node((3.0, 0.0, 0.0)), Node((4.0, 0.0, 0.0)),
             Node((3.0, 1.0, 0.0))]
    cells = [Triangle((1, 2, 3)), Triangle((2, 4, 3)), Triangle((5, 6, 7))]
    grid = Grid(cells, nodes)
    model = ShellModel(grid, Material(1000.0, 0.3), 0.1)
    master = SC.shell_surface(grid, [1, 2])
    pair = SC.ContactPair(model.dh, [5], master; kn = 1.0, margin = 10.0, search_every = 3)
    u0 = zeros(ndofs(model.dh))
    SC.contact_residual!(zeros(length(u0)), pair, u0)
    @test pair.evaluations == 1
    @test any(candidates -> !isempty(candidates), pair.candidates)
    empty!(pair.candidates[1])
    restore_contribution!(contact_contribution(pair))
    @test pair.evaluations == 0
    SC.contact_residual!(zeros(length(u0)), pair, u0)
    @test !isempty(pair.candidates[1])  # restore forces a fresh search when search_every > 1

    entries = Set(contact_pattern_entries(pair))
    dofs = SC.nodal_dofs(model.dh)
    missing = Tuple{Int, Int}[]
    for a in (5, master.nodes...), b in (5, master.nodes...), i in 1:3, j in 1:3
        entry = (dofs[i, a], dofs[j, b])
        entry in entries || push!(missing, entry)
    end
    @test isempty(missing)
end

HAS_CONNECTORS && @testset "DingConnector extension" begin
    @test Base.get_extension(RunMyFEA, :RunMyFEADingConnectorExt) !== nothing
    direct_set = DC.ConnectorSet([DC.Connector((1, 2), (3, 4), p4_inputs())])
    adapted_set = DC.ConnectorSet([DC.Connector((1, 2), (3, 4), p4_inputs())])
    contribution = connector_contribution(adapted_set)
    @test length(Set(pattern_entries(contribution))) == 16
    problem = incremental_problem(; K = spzeros(4, 4), residual! = zero_residual!,
        tangent! = zero_tangent!, contributions = (contribution,))
    u = [0.0, 0.0, 0.005, 0.0]
    direct_r = zeros(4)
    direct_K = DC.connector_residual_and_tangent!(direct_r, direct_set, u)
    r = zeros(4)
    problem.tangent!(problem.K, r, u, 0.0)
    @test r ≈ direct_r
    @test problem.K ≈ direct_K

    commit_contribution!(contribution, u, 0.0)
    DC.commit_connectors!(direct_set, u)
    expected_deformation = DC.connector_deformations(direct_set)
    expected_force = DC.connector_forces(direct_set)
    snapshot = problem.save_state()
    u2 = [0.0, 0.0, -0.003, 0.002]
    problem.residual!(zeros(4), u2, 0.0)
    problem.load_state!(snapshot)
    @test DC.connector_deformations(contribution.sets[1]) == expected_deformation
    @test DC.connector_forces(contribution.sets[1]) == expected_force

    baseline = zeros(4); problem.residual!(baseline, u, 0.0)
    problem.residual!(zeros(4), u2, 0.0)
    restore_contribution!(contribution)
    repeated = zeros(4); problem.residual!(repeated, u, 0.0)
    @test repeated ≈ baseline  # a discarded connector trial leaves committed history unchanged
    @test_throws ArgumentError add_tangent!(spzeros(4, 4), zeros(4), contribution, u, 0.0)
end

HAS_VIEWER && @testset "ShowMeFEA extension" begin
    @test Base.get_extension(RunMyFEA, :RunMyFEAShowMeFEAExt) !== nothing
    model = ShellModel(mixed_grid(), Material(1000.0, 0.3), 0.1)
    n = ndofs(model.dh)
    nd = node_dofs(model)
    u = zeros(n)
    for node in 1:getnnodes(model.grid)
        u[nd[1, node]] = 0.01 * model.grid.nodes[node].x[1]
    end
    viewer = viewer_model(model; name = "patch", up = :y)
    @test viewer.up == :y
    @test length(viewer.parts) == 1
    @test sum(length(part.conn) for part in viewer.parts) == getncells(model.grid)
    @test viewer.parts[1].thickness == model.thickness

    frame0 = viewer_frame(model, zeros(n); fields = Dict(:mag => zeros(3)), label = "zero")
    frame1 = viewer_frame(model, u; fields = Dict(:mag => [1.0, 2.0, 3.0]), label = "load")
    @test size(frame0.disp) == (3, getnnodes(model.grid))
    @test frame1.disp ≈ nodal_displacements(model, u)
    data = viewer_data(model, [frame0, frame1]; fields = [SMF.FieldDef(:mag, "magnitude")])
    @test SMF.nframes(data) == 2
    @test size(data.disp) == (3, getnnodes(model.grid), 2)
    @test data.labels == ["zero", "load"]
end

include("buckling.jl")
include("fixes.jl")
