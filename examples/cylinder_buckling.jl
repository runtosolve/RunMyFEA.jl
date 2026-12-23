# Axially compressed thin cylinder: classical diamond/ring buckling with many nearly equal
# buckling loads. Classical stress: E t / (R √(3(1 - ν²))) ≈ 0.605 E t / R.
include("common.jl")

R, L, t = 100.0, 150.0, 1.0
E, ν = 200_000.0, 0.3
nc, nz = 132, 36
grid, id = sweep_grid((i, j) -> (R * cospi(2i / nc), R * sinpi(2i / nc), L * j / nz), nc, nz; closed = true)
model = ShellModel(grid, Material(E, ν), t)
nd = node_dofs(model)

# Unit compressive stress; radial/tangential translation held at both ends, axial at the bottom.
f = zeros(ndofs(model.dh))
for i in 0:(nc - 1)
    add_nodal_load!(f, model, id(i, nz), [0.0, 0.0, -2π * R * t / nc])
end
bottom, top = [id(i, 0) for i in 0:(nc - 1)], [id(i, nz) for i in 0:(nc - 1)]
fixed = vcat(vec(nd[1:3, bottom]), vec(nd[1:2, top]))
solution = solve_buckling(model, f; fixed_dofs = fixed, nmodes = 6)

classical = E * t / (R * sqrt(3 * (1 - ν^2)))
println("σcr = ", round.(solution.factors; digits = 1), "  classical = ", round(classical; digits = 1))
@assert isapprox(solution.factors[1], classical; rtol = 0.1)

viz = buckling_viewer(model, solution; label = σ -> "σcr = $(round(σ; digits = 1)) MPa")
SMF.render_image(joinpath(ASSETS, "cylinder_buckling.png"), viz; mode = 1, scale = 9.0, size = (1100, 900), title = "Axially compressed cylinder")
SMF.export_viewer(joinpath(mkpath(VIEWERS), "cylinder_buckling.html"), viz; title = "Cylinder buckling")
