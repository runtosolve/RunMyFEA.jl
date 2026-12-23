# A clamped steel sheet pressed onto a rigid sphere: contact, plasticity and large
# deflections, then springback on unloading. N, mm, MPa.
include("common.jl")
import SurfaceContact as SC

W, t, n = 200.0, 1.0, 32
E, ν, fy = 200_000.0, 0.3, 250.0
R, depth = 40.0, 12.0
grid, id = sweep_grid((i, j) -> (W * (i / n - 0.5), W * (j / n - 0.5), 0.0), n, n)
model = ShellModel(grid, Material(E, ν; hardening = HardeningCurve([0.0, 0.2], [fy, 400.0])), t)
nd = node_dofs(model)
edge = [id(i, j) for i in 0:n for j in 0:n if i in (0, n) || j in (0, n)]
inner = setdiff(1:getnnodes(grid), edge)

# The sphere touches the sheet from below; the clamped edges are pushed down by `depth` and come back.
sphere = SC.RigidSphere((0.0, 0.0, -R), R)
contact = contact_contribution(SC.ContactPair(model.dh, inner, sphere; kn = 2.0e3))
shells = shell_contribution(model)
push_down(s) = depth * (s <= 1 ? s : 2 - s)
reactions = zeros(ndofs(model.dh))
problem = incremental_problem(model; residual! = (r, u, s) -> fill!(r, 0.0),
                              tangent! = (K, r, u, s) -> (fill!(K.nzval, 0.0); fill!(r, 0.0); nothing),
                              contributions = (shells, contact), fixed_dofs = vec(nd[[1, 2, 4, 5, 6], edge]), reactions,
                              prescribed = Dict(d => (s -> -push_down(s)) for d in nd[3, edge]))

zero_fields() = Dict(:vm => zeros(getncells(grid)), :ep => zeros(getncells(grid)))
frames = [viewer_frame(model, zeros(ndofs(model.dh)); fields = zero_fields(), label = "0.0 mm")]
history = [(0.0, 0.0)]
function record(s, u)
    force = -sum(reactions[nd[3, edge]]) / 1000
    push!(history, (push_down(s), force))
    result = shell_results(shells, u)
    relative = copy(u)                                   # displacement relative to the edges
    relative[nd[3, :]] .+= push_down(s)
    push!(frames, viewer_frame(model, relative; fields = Dict(:vm => result.von_mises, :ep => result.plastic_strain),
                               label = "$(round(push_down(s); digits = 1)) mm", info = "F = $(round(force; digits = 1)) kN"))
    return nothing
end
output = solve_incremental(problem; steps = StepControl(Δt = 0.02, Δt_max = 0.05, Δt_min = 1e-6, t_end = 2.0, breakpoints = [1.0]),
                           callback = record, maxiter = 40, diverge_after = 3)   # springback releases the contact springs at once
δ, F = first.(history), last.(history)
println("converged = ", output.converged, " (", output.reason, "), steps = ", length(F) - 1, ", Fmax = ", round(maximum(F); digits = 2), " kN, max plastic strain = ", round(maximum(frames[end].fields[:ep]); digits = 4))
@assert output.converged

chart = SMF.Chart("Force vs. indentation"; xlabel = "indentation (mm)", ylabel = "F (kN)", curves = [SMF.curve(δ, F)], marker = (x = δ, y = F))
viz = viewer_data(model, frames; fields = [SMF.FieldDef(:vm, "von Mises stress"; unit = "MPa"), SMF.FieldDef(:ep, "Equivalent plastic strain")],
                  charts = [chart], max_frames = length(frames))
SMF.export_viewer(joinpath(mkpath(VIEWERS), "sphere_dent.html"), viz; title = "Sheet pressed onto a sphere")
mktempdir() do dir
    ks = unique(round.(Int, range(1, length(frames); length = 18)))
    pngs = [SMF.render_image(joinpath(dir, "f$(lpad(k, 3, '0')).png"), viz, k; scale = 3.0, size = (1100, 600), px_per_unit = 1, charts = true, elevation = 0.2) for k in ks]
    make_gif(joinpath(ASSETS, "sphere_dent.gif"), pngs; delay = 14)
end
