# Shared by the examples: structured quadrilateral meshes and rendering.
using RunMyFEA, Ferrite, LinearAlgebra
import ShowMeFEA as SMF

const ASSETS = normpath(joinpath(@__DIR__, "..", "docs", "assets"))
const VIEWERS = joinpath(@__DIR__, "viewers")

"""
    sweep_grid(point, nξ, nη; closed = false) -> grid, id

Quadrilateral mesh with nodes at `point(i, j)`, `i = 0:nξ`, `j = 0:nη`. `id(i, j)` is the node
number. `closed = true` joins `i = nξ` to `i = 0` (a tube).
"""
function sweep_grid(point, nξ, nη; closed = false)
    ni = closed ? nξ : nξ + 1
    id(i, j) = j * ni + (closed ? mod(i, nξ) : i) + 1
    nodes = [Node(Float64.(point(i, j))) for j in 0:nη for i in 0:(ni - 1)]
    cells = [Quadrilateral((id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))) for j in 0:(nη - 1) for i in 0:(nξ - 1)]
    return Grid(cells, nodes), id
end

magnitude(d) = vec(sqrt.(sum(abs2, d; dims = 1)))

"viewer data of a buckling solution: undeformed frame plus one selectable mode per factor"
function buckling_viewer(model, solution; label = λ -> "λ = $(round(λ; sigdigits = 4))", up = :z)
    modes = [SMF.Mode("Mode $i", nodal_displacements(model, solution.modes[:, i]); info = label(λ))
             for (i, λ) in enumerate(solution.factors)]
    d = nodal_displacements(model, solution.u)
    frame = viewer_frame(model, solution.u; fields = Dict(:u => magnitude(d)), label = "Reference load")
    fields = [SMF.FieldDef(:u, "Displacement")]
    return SMF.VizData(viewer_model(model; up), [frame]; fields, modes)
end

"join PNG frames into an animated GIF with ImageMagick"
function make_gif(path, pngs; delay = 8, width = 900)
    run(`magick -delay $delay $pngs -delay 120 $(last(pngs)) -loop 0 -resize $(width)x +dither -colors 128 -layers Optimize $path`)
    return path
end
