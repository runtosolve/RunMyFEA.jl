# RunMyFEA.jl

RunMyFEA is a general-purpose finite-element analysis (FEA) solution for shell structures. It provides a unified Julia workflow for assembling models, applying loads and constraints, solving linear and nonlinear analyses, predicting buckling loads, and extracting displacements, reactions, stresses, and visualization data.

![Collapse of a lipped channel column: von Mises stress and load-shortening curve](docs/assets/channel_collapse.gif)

*A thin-walled column buckles, yields and collapses: linear buckling, imperfection and nonlinear analysis in [one script](examples/channel_column.jl).*

| Cylinder buckling | Channel buckling | Pinched cylinder |
|:---:|:---:|:---:|
| ![Buckling mode of an axially compressed cylinder](docs/assets/cylinder_buckling.png) | ![First buckling mode of a lipped channel](docs/assets/channel_buckling.png) | ![Displacements of the pinched cylinder benchmark](docs/assets/pinched_cylinder.png) |

The pictures are Makie renderings made with [ShowMeFEA](https://github.com/runtosolve/ShowMeFEA.jl); the same data also become [interactive Bonito viewers](#interactive-viewers).

It combines Ferrite meshes, triangle and quadrilateral shell elements, material hardening, contact and connector contributions, and adaptive incremental solution through `FastFEASolver`.

## FEA capabilities

- Three-dimensional meshes containing linear triangles, quadrilaterals, or both.
- Six DOFs per attached node: three translations (`:u`) followed by three rotations (`:θ`).
- Linear elastic stiffness assembly, nodal forces and moments, supports, prescribed displacements, and reactions.
- Linear buckling loads and modes, including closely spaced and repeated loads, and mode-shaped imperfections.
- Geometrically nonlinear, elastic-plastic shells through `QuadShellFiniteElement` and `TriShellFiniteElement`.
- `SurfaceContact` pairs and optional `DingConnector` sets as incremental residual/tangent contributions.
- Adaptive incremental solution through `FastFEASolver`.
- Optional `ShowMeFEA` model, frame, and visualization-data adapters.

Application-specific geometry, MPC elimination, and specimen logic can remain in project codes while RunMyFEA handles the core analysis workflow.

## Built on validated packages

RunMyFEA adds no element formulations, material models or solvers of its own. It connects packages that each carry their own benchmark suite, so a RunMyFEA model inherits their verification:

| Package | Provides | Verified against |
|:--|:--|:--|
| [QuadShellFiniteElement](https://github.com/runtosolve/QuadShellFiniteElement.jl) | Four-node shell, corotational for large rotations, layered J2 plasticity | Element matrices against an independent MATLAB implementation; the SSRC 2025 thin-plate bending and column-buckling benchmarks; plate buckling `k = 4.0` and `10.07`; membrane patch tests; consistent tangents; strips following the hardening curve; the elastica of a cantilever (Mattiasson 1981) and a strip rolled into a semicircle |
| [TriShellFiniteElement](https://github.com/runtosolve/TriShellFiniteElement.jl) | Three-node shell, corotational, with the same material model | Plate buckling `k = 4.0` and `10.07`; orientation invariance; consistent tangents; elastic-plastic bending and compression; the elastica and the semicircle benchmarks |
| [FastFEASolver](https://github.com/runtosolve/FastFEASolver.jl) | Incremental Newton solver, line search, cut-backs, step-back recovery, displacement control, checkpoints, sparse direct solvers | Nonlinear chains with exact answers; snap-through under displacement control; cyclic plastic paths; checkpoint, resume and replay |
| [SurfaceContact](https://github.com/runtosolve/SurfaceContact.jl) | Node-to-surface penalty contact with Coulomb friction, rigid and deformable masters | Contact patch tests in 2D and 3D; Hertz contact; stick-slip cycles; oblique sliding on rigid and deformable surfaces |
| [DingConnector](https://github.com/runtosolve/DingConnector.jl) | Pinching4 fastener springs with cyclic damage | Backbone and tangent checks; load-reversal paths; trial states that leave no trace when discarded |
| [StressStrainCurves](https://github.com/runtosolve/StressStrainCurves.jl) | Engineering stress-strain curves for steel and aluminium | Published calibrations |
| [Ferrite](https://github.com/Ferrite-FEM/Ferrite.jl) | Meshes, DOF handling, sparse assembly | The Ferrite test suite |

RunMyFEA's own tests then check the combination: that mixed meshes share DOFs correctly, that the assembled tangents equal the linear stiffness in the linear limit and match finite differences, and that plate buckling, plastic plateaus and reactions come out right end to end.

## Installation

RunMyFEA requires Julia 1.10 or newer. (The registered version is 0.1.0; buckling, stress results, reactions, threading and the corotational shells are in the 0.2.0 checkout, which needs QuadShellFiniteElement 0.4 and TriShellFiniteElement 0.6, until those are registered.) Add the General and RunToSolve registries, then install the registered package. `General` is already present in most Julia installations; adding it again is a no-op.

```julia
using Pkg

Pkg.Registry.add("General")
Pkg.Registry.add(RegistrySpec(
    url = "https://github.com/runtosolve/RunToSolveJuliaRegistry",
))
Pkg.add("RunMyFEA")

# Direct dependencies used by the examples.
Pkg.add("Ferrite")
Pkg.add("StressStrainCurves")
```

For a local RunMyFEA checkout, replace `Pkg.add("RunMyFEA")` with:

```julia
using Pkg
Pkg.develop(path = "/path/to/RunMyFEA")
```

Ensure that compatible RunToSolve dependencies, including `SurfaceContact 0.2`, are also available. `DingConnector` and `ShowMeFEA` are weak dependencies; install them explicitly before importing their optional extensions (`Pkg.add(url = "https://github.com/runtosolve/ShowMeFEA.jl")`). Visualization is not required for solver-only work.

## Quick start: a linear static patch

This end-to-end example builds a single-quadrilateral model, applies a uniform in-plane edge load, solves a linear static analysis, and returns displacements and reactions. Each node has three translational and three rotational DOFs.

```julia
using RunMyFEA, Ferrite

grid = Grid(
    [Quadrilateral((1, 2, 3, 4))],
    [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0)),
     Node((1.0, 1.0, 0.0)), Node((0.0, 1.0, 0.0))],
)

E, ν, thickness, stress = 1000.0, 0.3, 0.1, 10.0
model = ShellModel(grid, Material(E, ν), thickness)
nd = node_dofs(model)
f = zeros(ndofs(model.dh))

# Unit height: total edge load = stress * thickness * height.
add_nodal_load!(f, model, 2, [stress * thickness / 2, 0.0, 0.0])
add_nodal_load!(f, model, 3, [stress * thickness / 2, 0.0, 0.0])

# Restrain out-of-plane/rotational DOFs, ux on the left edge, and uy at node 1.
fixed = unique(vcat(vec(nd[3:6, :]), nd[1, [1, 4]], nd[2, 1]))
solution = solve_static(model, f; fixed_dofs = fixed)

@assert solution.u[nd[1, 2]] ≈ stress / E
@assert solution.u[nd[2, 3]] ≈ -ν * stress / E

solution.u         # final displacement vector
solution.reactions # K * u - f
solution.K         # assembled elastic stiffness
```

`fixed_nodes` restrains every DOF at selected nodes; `fixed_dofs` and `prescribed` accept individual global DOF numbers, and a DOF cannot be both. The solver checks that the supports restrain all six rigid-body modes and names the free ones in an `ArgumentError`; a singular or poorly satisfied system is also refused rather than returned.

## Linear buckling

`solve_buckling` solves the linear static problem for a reference load, forms the geometric stiffness of its membrane forces, and returns the lowest positive load factors of `(K + λ Kg) φ = 0`. This simply supported plate in uniform compression has the exact buckling coefficient `k = 4`:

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

buckling.factors # load factors, ascending (here the critical stresses)
buckling.modes   # one DOF vector per column, largest translation = 1
```

The reference load can also be given as `prescribed` displacements. Triangles, quadrilaterals and mixed meshes are supported. Analyses are elastic; `imperfect_model(model, buckling.modes[:, 1], amplitude)` moves the nodes by a scaled mode for a nonlinear collapse analysis.

## Mixed meshes, materials, and hardening

A `ShellModel` accepts either one material and thickness for the whole grid or one entry per cell. Shared nodes have one global DOF set across triangle and quadrilateral formulations.

- `node_dofs(model)` returns the 6-by-`nnodes` global-DOF table. Unused grid nodes have zero entries.
- `nodal_displacements(model, u)` returns a 3-by-`nnodes` translation matrix.
- `Material(E, ν; density = 0.0, hardening = nothing)` stores common section input. Linear assembly uses only `E` and `ν`.

For nonlinear sections, `hardening = nothing` selects elastic behavior, `HardeningCurve(σy)` selects elastic-perfectly plastic behavior, and `HardeningCurve(εp, σ)` defines a piecewise-linear true yield-stress table at equivalent plastic strain.

A monotonic engineering curve from `StressStrainCurves` can be converted explicitly:

```julia
import StressStrainCurves as SSC

E, fy = 200_000.0, 250.0
ε = [0.0, 0.00125, 0.005, 0.02, 0.05, 0.1]
curve = SSC.YunGardner2017(E, fy, 400.0, 0.01, 0.1, ε)
hardening = hardening_curve(curve, E, fy)
material = Material(E, 0.3; hardening)
```

The conversion uses `log(1 + ε)` for true strain and `σ * (1 + ε)` for true stress. Equivalent plastic strain is approximated by `true_strain - true_stress / E`; the caller supplies initial yield `fy`. Check the converted table against the intended material calibration.

## Nonlinear incremental analysis

Continuing from the quick-start example, `shell_contribution` groups cells by formulation, material, and thickness. Each group reuses the appropriate package's `PlasticShellModel` on a local subgrid and maps its DOFs back to the global model.

```julia
import SparseArrays: nonzeros

shells = shell_contribution(model; nlayers = 5, rule = :gauss)

# Base residual = base internal force - external force.
# This example has no base internal force and a proportional nodal load f.
base_residual!(r, u, t) = (r .= -t .* f)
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
output.u # final displacement vector
output.t # pseudo-time of each converged increment

results = shell_results(shells, output.u)
results.von_mises      # largest layer value in each cell
results.plastic_strain
```

Pass `reactions = zeros(ndofs(model.dh))` to `incremental_problem` to have the support reactions written there after every converged increment, where a solver `callback = (t, u) -> ...` can record them.

Both shell formulations are corotational by default (`shell_contribution(model; corotational = true)`): each element is evaluated on the small deformational displacements measured in a frame that follows it, the nodal rotation DOFs are rotation vectors, and rotations of any size are handled as long as no nodal rotation vector reaches 2π. For an elastic cantilever under a tip load of `PL²/EI = 1`, `2` and `5` (tip rotations of 26°, 45° and 70°) the tip deflection, shortening and rotation are within 0.3% of the elastica with 20 quadrilaterals along the length; a strip rolled into a semicircle by an end moment is within 2% with quadrilaterals and exact with triangles. With `corotational = false` the elements use their total Lagrangian formulation in the initial element frame, Green-Lagrange membrane strains with curvatures linear in the rotations, which is accurate for moderate rotations only (1% error at a 7° tip rotation, 10% at 26°).

The keyword names include `!`; the spaces in `residual! = ...` and `tangent! = ...` are significant Julia syntax.

### Callback and state rules

- Base `residual!(r, u, t)` must fill `r` with the internal-minus-external residual.
- Base `tangent!(K, r, u, t)` must fill both `K` and `r`. Contributions then add their residual and tangent.
- Contributions declare every possible tangent entry through `pattern_entries`. RunMyFEA forms the union of the base pattern, contribution patterns, `extra_entries`, and all diagonal entries. A missing entry throws an `ArgumentError`.
- `fixed_nodes` and `fixed_dofs` are zero constraints. `prescribed = Dict(dof => value)` accepts a constant or a function `t -> value`. Under `DisplacementControl` the solver never applies prescribed values, so `solve_incremental` refuses a problem that has nonzero ones.
- Trial evaluations do not commit history. FastFEASolver calls the contribution commit hook after a converged increment and the restore hook after a failed increment.
- Optional base `save_state` and `load_state!` callbacks must be supplied together. Contribution snapshots are included automatically for step-back recovery and checkpoints. They hold only history (layer states, bubble DOFs, friction stick points, contact search state, connector states) and are loaded back into the caller's own pair, connector-set and shell objects, so handles kept outside the contribution stay current.

The shell dependencies compute a tangent during every full assembly, even when a line search requests only a residual. `ShellContribution` caches a full assembly at the latest displacement vector so an immediately repeated evaluation at the same state is not assembled twice.

### Threads and size

`shell_contribution` splits every material/thickness group into up to `chunks = Threads.nthreads()` pieces that are assembled on separate threads. Start Julia with `julia -t 8` and call `FastFEASolver.configure_threads()` once so that BLAS does not compete for the cores. On a 10,000-element quadrilateral mesh (61,206 DOFs) one corotational tangent assembly took 0.44 s on one thread and 0.15 s on four (the total-Lagrangian elements, `corotational = false`, are about 20% faster). Cells are grouped by formulation, material and thickness, so a model with many distinct thicknesses has many groups; that costs setup time, not solution time. Building the incremental problem for that mesh allocates about 10 times the size of the tangent matrix, transiently.

## Contact and connectors

Import the optional packages to activate their extensions. Element packages export conflicting names, so qualified imports are recommended:

```julia
import SurfaceContact as SC
import DingConnector as DC
import QuadShellFiniteElement as QSF
import TriShellFiniteElement as TSF
import FastFEASolver as FFS

# pair is an SC.ContactPair; connector_set is a DC.ConnectorSet.
contact = contact_contribution(pair)
connectors = connector_contribution(connector_set; track = true)

# Add them to an incremental problem:
# contributions = (shells, contact, connectors)
```

A contact contribution accepts one pair, a tuple, or a vector. The default contact pattern couples every slave to every master node in both directions, covering contact-search changes and friction-stick history on different master facets. Its size grows with the square of the master surface (8.3 million entries, built in about a second, for a 961-node surface in contact with itself); use a smaller `extra_entries` union only when the possible tangent entries have been verified for the model.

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
julia --project=/path/to/environment examples/cylinder_buckling.jl
```

## Interactive viewers

Each example writes a standalone Bonito/WGLMakie page to `examples/viewers`. Open it in a browser, without Julia, to orbit the model, step through the load history, change the contour field and switch between buckling modes. `ShowMeFEA.serve_viewer(data)` serves the same viewer live from Julia.

## ShowMeFEA adapters

With `ShowMeFEA` imported, RunMyFEA can construct viewer models, frames, and `VizData`:

```julia
import ShowMeFEA as SMF
using LinearAlgebra: norm

viewer = viewer_model(model)
displacements = nodal_displacements(model, solution.u)
magnitude = [norm(view(displacements, :, node)) for node in axes(displacements, 2)]
frame = viewer_frame(
    model, solution.u;
    fields = Dict(:mag => magnitude),
    label = "final",
)
data = viewer_data(
    model, [frame];
    fields = [SMF.FieldDef(:mag, "Displacement magnitude")],
)
```

These adapters construct viewer data; they do not start a server or render a window. The extension currently opts out of precompilation because the upstream `ShowMeFEA`/`Makie` combination can overwrite a `deepcopy` method during extension precompilation.

## Testing and verification

Run the package suite with `Pkg.test("RunMyFEA")`. The `DingConnector` test set runs only from an environment that also holds `DingConnector` and `Pinching4Model` (for example a development environment with the package and those two added), since `DingConnector` lives in a private repository and is therefore not a test dependency; the `DingConnector` and `ShowMeFEA` test sets are skipped with a warning when those packages cannot be loaded. The GitHub workflow in `.github/workflows/CI.yml` runs the suite with two threads on Julia 1.10 and the latest release.

```julia
using Pkg
Pkg.test("RunMyFEA")
```

The tests cover material conversion, mixed-shell DOFs and static patches, plate buckling against exact solutions, repeated buckling loads, nonlinear assembly and tangents, plastic history, reactions and stresses, constraints, contact, connectors, and ShowMeFEA data construction.
