# Lipped channel column: elastic buckling, then elastic-plastic collapse with the first
# buckling mode as the initial imperfection. Fixed ends, prescribed end shortening. N, mm, MPa.
include("common.jl")

H, B, D, t, L = 100.0, 50.0, 15.0, 1.2, 400.0
E, ν, fy = 203_000.0, 0.3, 350.0

# Section midline: lip, flange, web, flange, lip.
corners = [(B, D), (B, 0.0), (0.0, 0.0), (0.0, H), (B, H), (B, H - D)]
divisions = [2, 6, 12, 6, 2]
section = [corners[1]]
for (k, n) in enumerate(divisions), s in 1:n
    push!(section, corners[k] .+ (s / n) .* (corners[k + 1] .- corners[k]))
end
ns, nz = length(section) - 1, 48
grid, id = sweep_grid((i, j) -> (section[i + 1]..., L * j / nz), ns, nz)
model = ShellModel(grid, Material(E, ν; hardening = HardeningCurve([0.0, 0.1], [fy, 1.2fy])), t)
nd = node_dofs(model)
bottom, top = [id(i, 0) for i in 0:ns], [id(i, nz) for i in 0:ns]
fixed = vcat(vec(nd[:, bottom]), vec(nd[[1, 2, 4, 5, 6], top]))
axial = nd[3, top]

# --- Elastic buckling under a unit end shortening ---------------------------------------------
no_load = zeros(ndofs(model.dh))
buckling = solve_buckling(model, no_load; fixed_dofs = fixed, prescribed = Dict(d => -1.0 for d in axial), nmodes = 4)
P1 = -sum(buckling.reactions[axial])                     # axial force at unit shortening
Pcr = buckling.factors .* P1
println("Pcr (kN) = ", round.(Pcr ./ 1000; digits = 1))
viz = buckling_viewer(model, buckling; label = λ -> "Pcr = $(round(λ * P1 / 1000; digits = 1)) kN")
SMF.render_image(joinpath(ASSETS, "channel_buckling.png"), viz; mode = 1, scale = 10.0, size = (1100, 900), azimuth = -0.6, title = "Lipped channel column: first buckling mode")
SMF.export_viewer(joinpath(mkpath(VIEWERS), "channel_buckling.html"), viz; title = "Lipped channel buckling")

# --- Collapse of the imperfect column -----------------------------------------------------------
column = imperfect_model(model, buckling.modes[:, 1], 0.34t)
shells = shell_contribution(column)
reactions = zeros(ndofs(column.dh))
shortening = 2.0
problem = incremental_problem(column; residual! = (r, u, s) -> fill!(r, 0.0),
                              tangent! = (K, r, u, s) -> (fill!(K.nzval, 0.0); fill!(r, 0.0); nothing),
                              contributions = (shells,), fixed_dofs = fixed, reactions,
                              prescribed = Dict(d => (s -> -shortening * s) for d in axial))
history = [(0.0, 0.0)]
frames = [viewer_frame(column, no_load; fields = Dict(:vm => zeros(getncells(grid)), :ep => zeros(getncells(grid))), label = "0")]
function record(s, u)
    P = -sum(reactions[axial]) / 1000
    push!(history, (shortening * s, P))
    result = shell_results(shells, u)
    push!(frames, viewer_frame(column, u; fields = Dict(:vm => result.von_mises, :ep => result.plastic_strain),
                               label = "$(round(shortening * s; digits = 2)) mm", info = "P = $(round(P; digits = 1)) kN"))
    return nothing
end
output = solve_incremental(problem; steps = StepControl(Δt = 0.02, Δt_max = 0.025, Δt_min = 1e-6), callback = record)
δ, P = first.(history), last.(history)
Py = fy * t * sum(norm(section[i + 1] .- section[i]) for i in 1:ns) / 1000
println("converged = ", output.converged, ", steps = ", length(P) - 1, ", Pmax = ", round(maximum(P); digits = 1), " kN, squash load = ", round(Py; digits = 1), " kN")
@assert output.converged && maximum(P) < Py

chart = SMF.Chart("Load vs. end shortening"; xlabel = "shortening (mm)", ylabel = "P (kN)", curves = [SMF.curve(δ, P)],
                  hlines = [SMF.hline(Pcr[1] / 1000; label = "elastic buckling"), SMF.hline(Py; label = "squash load", color = :gray50)], marker = (x = δ, y = P))
viz = viewer_data(column, frames; fields = [SMF.FieldDef(:vm, "von Mises stress"; unit = "MPa", max = fy),
                                          SMF.FieldDef(:ep, "Equivalent plastic strain")], charts = [chart], max_frames = length(frames))
SMF.export_viewer(joinpath(VIEWERS, "channel_collapse.html"), viz; title = "Lipped channel collapse")
mktempdir() do dir
    ks = unique(round.(Int, range(1, length(frames); length = 24)))
    pngs = [SMF.render_image(joinpath(dir, "f$(lpad(k, 3, '0')).png"), viz, k; scale = 3.0, size = (1100, 640), px_per_unit = 1, azimuth = -0.6, charts = true) for k in ks]
    make_gif(joinpath(ASSETS, "channel_collapse.gif"), pngs; delay = 14)
end
