# Pinched cylinder with end diaphragms, the classical shell obstacle-course benchmark
# (Belytschko et al. 1985): displacement under the unit load = 1.8248e-5.
include("common.jl")

R, L, t, E, ν = 300.0, 600.0, 3.0, 3.0e6, 0.3
function pinched(nc, nz)
    grid, id = sweep_grid((i, j) -> (R * cospi(2i / nc), L * j / nz, R * sinpi(2i / nc)), nc, nz; closed = true)
    model = ShellModel(grid, Material(E, ν), t)
    nd = node_dofs(model)
    f = zeros(ndofs(model.dh))
    top, bottom = id(nc ÷ 4, nz ÷ 2), id(3nc ÷ 4, nz ÷ 2)
    add_nodal_load!(f, model, top, [0.0, 0.0, -1.0])
    add_nodal_load!(f, model, bottom, [0.0, 0.0, 1.0])
    ends = [id(i, j) for i in 0:(nc - 1) for j in (0, nz)]
    fixed = vcat(vec(nd[[1, 3], ends]), nd[2, id(0, nz ÷ 2)])
    solution = solve_static(model, f; fixed_dofs = fixed)
    return model, solution, -solution.u[nd[3, top]]
end

reference = 1.8248e-5
for n in (8, 16, 32)                                    # elements per side of one octant
    println("octant mesh $n × $n: w / reference = ", round(pinched(4n, 2n)[3] / reference; digits = 4))
end
model, solution, w = pinched(128, 64)
@assert isapprox(w, reference; rtol = 0.05)

d = nodal_displacements(model, solution.u)
frame = viewer_frame(model, solution.u; fields = Dict(:u => magnitude(d)), label = "Unit load")
viz = viewer_data(model, [frame]; fields = [SMF.FieldDef(:u, "Displacement")])
SMF.render_image(joinpath(ASSETS, "pinched_cylinder.png"), viz; scale = 5.0e6, size = (1100, 900), title = "Pinched cylinder")
SMF.export_viewer(joinpath(mkpath(VIEWERS), "pinched_cylinder.html"), viz; title = "Pinched cylinder")
