# RunMyFEA.jl

Finite-element analysis of shell structures in Julia: linear statics, linear buckling, and geometrically and materially nonlinear incremental analysis with contact and fastener connectors, on Ferrite meshes of triangles and quadrilaterals.

![Collapse of a lipped channel column: von Mises stress and load-shortening curve](docs/assets/channel_collapse.gif)

*A thin-walled column buckles, yields and collapses: linear buckling, imperfection and nonlinear analysis in [one script](examples/channel_column.jl).*

| Cylinder buckling | Channel buckling | Pinched cylinder |
|:---:|:---:|:---:|
| ![Buckling mode of an axially compressed cylinder](docs/assets/cylinder_buckling.png) | ![First buckling mode of a lipped channel](docs/assets/channel_buckling.png) | ![Displacements of the pinched cylinder benchmark](docs/assets/pinched_cylinder.png) |

The pictures are Makie renderings made with [ShowMeFEA](https://github.com/runtosolve/ShowMeFEA.jl); the same data also become [interactive Bonito viewers](#interactive-viewers).

## Capabilities

- Meshes of linear triangles, quadrilaterals, or both, with six DOFs per node: three translations (`:u`) and three rotations (`:θ`).
- Linear static analysis with nodal forces and moments, supports, prescribed displacements and reactions.
- Linear buckling loads and modes, including closely spaced and repeated loads, and mode-shaped imperfections.
- Corotational elastic-plastic shells for rotations of any size, with layered J2 plasticity and piecewise-linear hardening.
- Node-to-surface contact with friction and Pinching4 fastener connectors as contributions to the same incremental problem.
- Adaptive incremental Newton solution with line search, cut-backs, step-back recovery, displacement control and checkpoints.
- Von Mises stress and plastic strain per cell, support reactions after every increment, threaded assembly.
- Makie pictures and standalone Bonito viewers through ShowMeFEA.

## Built on validated packages

RunMyFEA adds no element formulations, material models or solvers of its own. It connects packages that each carry their own benchmark suite, so a RunMyFEA model inherits their verification:

| Package | Provides | Verified against |
|:--|:--|:--|
| [QuadShellFiniteElement](https://github.com/runtosolve/QuadShellFiniteElement.jl) | Four-node shell, corotational, layered J2 plasticity | Element matrices against an independent MATLAB implementation; the SSRC 2025 thin-plate bending and column-buckling benchmarks; plate buckling `k = 4.0` and `10.07`; membrane patch tests; consistent tangents; strips following the hardening curve; the elastica of a cantilever (Mattiasson 1981) and a strip rolled into a semicircle |
| [TriShellFiniteElement](https://github.com/runtosolve/TriShellFiniteElement.jl) | Three-node shell, corotational, with the same material model | Plate buckling `k = 4.0` and `10.07`; orientation invariance; consistent tangents; elastic-plastic bending and compression; the elastica and the semicircle benchmarks |
| [FastFEASolver](https://github.com/runtosolve/FastFEASolver.jl) | Incremental Newton solver, line search, cut-backs, step-back recovery, displacement control, checkpoints, sparse direct solvers | Nonlinear chains with exact answers; snap-through under displacement control; cyclic plastic paths; checkpoint, resume and replay |
| [SurfaceContact](https://github.com/runtosolve/SurfaceContact.jl) | Node-to-surface penalty contact with Coulomb friction, rigid and deformable masters | Contact patch tests in 2D and 3D; Hertz contact; stick-slip cycles; oblique sliding on rigid and deformable surfaces |
| [DingConnector](https://github.com/runtosolve/DingConnector.jl) | Pinching4 fastener springs with cyclic damage | Backbone and tangent checks; load-reversal paths; trial states that leave no trace when discarded |
| [StressStrainCurves](https://github.com/runtosolve/StressStrainCurves.jl) | Engineering stress-strain curves for steel and aluminium | Published calibrations |
| [Ferrite](https://github.com/Ferrite-FEM/Ferrite.jl) | Meshes, DOF handling, sparse assembly | The Ferrite test suite |

RunMyFEA's own tests then check the combination: that mixed meshes share DOFs correctly, that the assembled tangents equal the linear stiffness in the linear limit and match finite differences, and that plate buckling, plastic plateaus and reactions come out right end to end.

## Installation

RunMyFEA requires Julia 1.12 or newer (the version TriShellFiniteElement declares). Add the RunToSolve registry next to General, then install the package and the two direct dependencies the examples use:

```julia
using Pkg
Pkg.Registry.add("General")
Pkg.Registry.add(RegistrySpec(url = "https://github.com/runtosolve/RunToSolveJuliaRegistry"))
Pkg.add(["RunMyFEA", "Ferrite", "StressStrainCurves"])
```

`SurfaceContact`, `DingConnector` and `ShowMeFEA` are optional: add the ones you need to the same environment and import them to activate the contact, connector and viewer extensions.

## Linear statics

A single quadrilateral under a uniform in-plane edge load:

```julia
using RunMyFEA, Ferrite

grid = Grid(
    [Quadrilateral((1, 2, 3, 4))],
    [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0)),
     Node((1.0, 1.0, 0.0)), Node((0.0, 1.0, 0.0))],
)

E, ν, thickness, stress = 1000.0, 0.3, 0.1, 10.0
model = ShellModel(grid, Material(E, ν), thickness)
nd = node_dofs(model)          # 6 × nnodes table of global DOFs
f = zeros(ndofs(model.dh))

# Unit height: total edge load = stress * thickness * height.
add_nodal_load!(f, model, 2, [stress * thickness / 2, 0.0, 0.0])
add_nodal_load!(f, model, 3, [stress * thickness / 2, 0.0, 0.0])

# Restrain out-of-plane/rotational DOFs, ux on the left edge, and uy at node 1.
fixed = unique(vcat(vec(nd[3:6, :]), nd[1, [1, 4]], nd[2, 1]))
solution = solve_static(model, f; fixed_dofs = fixed)

@assert solution.u[nd[1, 2]] ≈ stress / E
@assert solution.u[nd[2, 3]] ≈ -ν * stress / E

solution.u         # displacements
solution.reactions # K * u - f
```

`fixed_nodes` restrains every DOF at the given nodes; `fixed_dofs` and `prescribed` take global DOF numbers. The solver refuses a model whose supports leave a rigid-body mode free, and names it.

## Linear buckling

`solve_buckling` solves the linear static problem for a reference load, forms the geometric stiffness of its membrane forces, and returns the lowest positive load factors of `(K + λ Kg) φ = 0`. A simply supported plate in uniform compression has the exact buckling coefficient `k = 4`:

```julia
n, b, t = 16, 100.0, 1.0
node(i, j) = j * (n + 1) + i + 1
plate = Grid(
    [Quadrilateral((node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))) for j in 0:n-1 for i in 0:n-1],
    [Node((b * i / n, b * j / n, 0.0)) for j in 0:n for i in 0:n],
)
plate_model = ShellModel(plate, Material(200_000.0, 0.3), t)
dofs = node_dofs(plate_model)

# Unit compressive stress on the edges x = 0 and x = b.
load = zeros(ndofs(plate_model.dh))
for j in 0:n
    F = t * b / n * (j in (0, n) ? 0.5 : 1.0)
    add_nodal_load!(load, plate_model, node(0, j), [F, 0.0, 0.0])
    add_nodal_load!(load, plate_model, node(n, j), [-F, 0.0, 0.0])
end
edges = [node(i, j) for i in 0:n for j in 0:n if i in (0, n) || j in (0, n)]
supports = vcat(dofs[3, edges], [dofs[1, node(n ÷ 2, j)] for j in 0:n], [dofs[2, node(i, n ÷ 2)] for i in 0:n])

buckling = solve_buckling(plate_model, load; fixed_dofs = supports, nmodes = 3)
k = buckling.factors .* 12 * (1 - 0.3^2) * b^2 / (π^2 * 200_000.0 * t^2)
@assert isapprox(k[1], 4.0; rtol = 0.02)

buckling.factors # load factors, ascending
buckling.modes   # one DOF vector per column, largest translation = 1
```

The reference load can also be given as `prescribed` displacements. `imperfect_model(model, buckling.modes[:, 1], amplitude)` moves the nodes by a scaled mode for a nonlinear collapse analysis.

## Materials and meshes

`ShellModel` takes one material and thickness for the whole grid or one entry per cell; triangles and quadrilaterals share nodes and DOFs. `Material(E, ν; hardening)` is elastic when `hardening = nothing`, elastic-perfectly plastic with `HardeningCurve(σy)`, and follows a piecewise-linear true yield stress against equivalent plastic strain with `HardeningCurve(εp, σ)`. A `StressStrainCurves` engineering curve converts to such a table:

```julia
import StressStrainCurves as SSC

E, fy = 200_000.0, 250.0
ε = [0.0, 0.00125, 0.005, 0.02, 0.05, 0.1]
curve = SSC.YunGardner2017(E, fy, 400.0, 0.01, 0.1, ε)
material = Material(E, 0.3; hardening = hardening_curve(curve, E, fy))
```

## Nonlinear incremental analysis

Continuing from the linear example, `shell_contribution` turns the shells into a contribution to the incremental residual and tangent; the base callbacks supply the external load:

```julia
import SparseArrays: nonzeros

shells = shell_contribution(model; nlayers = 5)

base_residual!(r, u, t) = (r .= -t .* f)           # internal − external
function base_tangent!(K, r, u, t)
    fill!(nonzeros(K), 0.0)
    base_residual!(r, u, t)
    return nothing
end

problem = incremental_problem(
    model;
    residual! = base_residual!,
    tangent! = base_tangent!,
    contributions = (shells,),
    fixed_dofs = fixed,
)
output = solve_incremental(
    problem;
    steps = StepControl(Δt = 0.25, Δt_max = 0.25, t_end = 1.0),
    linsolve = UMFPACKSolver(),
)
@assert output.converged

results = shell_results(shells, output.u)
results.von_mises       # largest layer value in each cell
results.plastic_strain
```

`prescribed = Dict(dof => value)` accepts constants or functions of the pseudo-time `t`; `DisplacementControl` drives one DOF instead. Pass `reactions = zeros(ndofs(model.dh))` to `incremental_problem` to have the support reactions written there after every converged increment, where a solver `callback = (t, u) -> ...` can record them. Contributions keep their history (layer states, friction stick points, connector damage) out of trial evaluations: FastFEASolver commits it after a converged increment, restores it after a failed one, and includes it in checkpoints and step-back recovery.

### Rotations of any size

Both shell formulations are corotational by default (`shell_contribution(model; corotational = true)`): each element is evaluated on the deformational displacements measured in a frame that follows it, and the nodal rotation DOFs are rotation vectors, so the only limit is that no nodal rotation vector reaches 2π. For an elastic cantilever under tip loads of `PL²/EI = 1`, `2` and `5` (tip rotations of 26°, 45° and 70°) the tip deflection, shortening and rotation are within 0.3% of the elastica with 20 quadrilaterals along the length; a strip rolled into a semicircle by an end moment is within 2% with quadrilaterals and exact with triangles. `corotational = false` selects the total-Lagrangian elements in the initial element frame, which are accurate for moderate rotations only (1% error at a 7° tip rotation, 10% at 26°).

### Threads

`shell_contribution` splits every material/thickness group into up to `chunks = Threads.nthreads()` pieces that are assembled on separate threads. Start Julia with `julia -t 8` and call `FastFEASolver.configure_threads()` once so that BLAS does not compete for the cores. On a 10,000-element quadrilateral mesh (61,206 DOFs) one corotational tangent assembly took 0.44 s on one thread and 0.15 s on four; the total-Lagrangian elements are about 20% faster.

## Contact and connectors

Import the optional packages to activate their extensions; the element packages export clashing names, so import everything qualified:

```julia
import SurfaceContact as SC
import DingConnector as DC

# pair is an SC.ContactPair; connector_set is a DC.ConnectorSet.
contact = contact_contribution(pair)
connectors = connector_contribution(connector_set; track = true)
# contributions = (shells, contact, connectors)
```

A contact contribution accepts one pair, a tuple or a vector. Its tangent pattern couples every slave to every master node, so that contact search changes and friction history on different master facets never hit a missing sparsity entry; the pattern grows with the square of the master surface (8.3 million entries, built in about a second, for a 961-node surface in contact with itself).

## Examples

The scripts in [`examples`](examples) each check or report a result, then write the pictures above and an interactive viewer.

| Script | Shows | Result |
|:--|:--|:--|
| [`cylinder_buckling.jl`](examples/cylinder_buckling.jl) | Closely spaced and repeated buckling loads | 4% below the classical `0.605 E t / R` |
| [`channel_column.jl`](examples/channel_column.jl) | Buckling, imperfection, elastic-plastic collapse | Load-shortening curve through the peak |
| [`pinched_cylinder.jl`](examples/pinched_cylinder.jl) | Classical linear benchmark | Displacement within 5% of the reference |
| [`sphere_dent.jl`](examples/sphere_dent.jl) | Contact, plasticity, springback | Permanent dent and force-indentation loop |

![A steel sheet pressed onto a rigid sphere, then released](docs/assets/sphere_dent.gif)

Run them in an environment that also contains `Ferrite`, `SurfaceContact` and `ShowMeFEA`; the animations need ImageMagick (`magick`):

```sh
julia -t 4 --project=/path/to/environment examples/cylinder_buckling.jl
```

## Interactive viewers

Each example writes a standalone Bonito/WGLMakie page to `examples/viewers`. Open it in a browser, without Julia, to orbit the model, step through the load history, change the contour field and switch between buckling modes. `ShowMeFEA.serve_viewer(data)` serves the same viewer live from Julia.

With `ShowMeFEA` imported, `viewer_model`, `viewer_frame` and `viewer_data` build the viewer data from a model and its displacement vectors:

```julia
import ShowMeFEA as SMF
using LinearAlgebra: norm

displacements = nodal_displacements(model, solution.u)     # 3 × nnodes
magnitude = [norm(view(displacements, :, node)) for node in axes(displacements, 2)]
frame = viewer_frame(model, solution.u; fields = Dict(:mag => magnitude), label = "final")
data = viewer_data(model, [frame]; fields = [SMF.FieldDef(:mag, "Displacement magnitude")])
```

## Testing

```julia
using Pkg
Pkg.test("RunMyFEA")
```

The suite covers material conversion, mixed-shell DOFs and static patches, plate buckling against exact solutions, repeated buckling loads, nonlinear assembly and tangents, plastic history, reactions and stresses, constraints, contact, connectors and viewer data. The `DingConnector` and `ShowMeFEA` test sets run when those packages can be loaded and are skipped with a warning otherwise; `DingConnector` lives in a private repository and is therefore not a test dependency. The GitHub workflow in `.github/workflows/CI.yml` runs the suite with two threads on Julia 1.12 and the latest release.
