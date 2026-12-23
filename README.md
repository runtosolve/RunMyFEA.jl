# RunMyFEA.jl

RunMyFEA is a general-purpose finite-element analysis (FEA) solution for shell structures of all sizes, from small to large. It provides a unified Julia workflow for assembling models, applying loads and constraints, solving linear and nonlinear analyses, and extracting displacements, reactions, and visualization data.

It combines Ferrite meshes, triangle and quadrilateral shell elements, material hardening, contact and connector contributions, and adaptive incremental solution through `FastFEASolver`.

## FEA capabilities

- Three-dimensional meshes containing linear triangles, quadrilaterals, or both.
- Six DOFs per attached node: three translations (`:u`) followed by three rotations (`:θ`).
- Linear elastic stiffness assembly, nodal forces and moments, supports, prescribed displacements, and reactions.
- Geometrically nonlinear, elastic-plastic shells through `QuadShellFiniteElement` and `TriShellFiniteElement`.
- `SurfaceContact` pairs and optional `DingConnector` sets as incremental residual/tangent contributions.
- Adaptive incremental solution through `FastFEASolver`.
- Optional `ShowMeFEA` model, frame, and visualization-data adapters.

Application-specific geometry, MPC elimination, and specimen logic can remain in project codes while RunMyFEA handles the core analysis workflow.

## Installation

RunMyFEA requires Julia 1.10 or newer. Add the General and RunToSolve registries, then install the registered package. `General` is already present in most Julia installations; adding it again is a no-op.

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

Ensure that compatible RunToSolve dependencies, including `SurfaceContact 0.2`, are also available. `DingConnector` and `ShowMeFEA` are weak dependencies; install them explicitly before importing their optional extensions. Visualization is not required for solver-only work.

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

The supports must restrain all rigid-body modes. `fixed_nodes` can restrain every DOF at selected nodes; `fixed_dofs` and `prescribed` accept individual global DOF numbers.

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
```

The keyword names include `!`; the spaces in `residual! = ...` and `tangent! = ...` are significant Julia syntax.

### Callback and state rules

- Base `residual!(r, u, t)` must fill `r` with the internal-minus-external residual.
- Base `tangent!(K, r, u, t)` must fill both `K` and `r`. Contributions then add their residual and tangent.
- Contributions declare every possible tangent entry through `pattern_entries`. RunMyFEA forms the union of the base pattern, contribution patterns, `extra_entries`, and all diagonal entries. A missing entry throws an `ArgumentError`.
- `fixed_dofs` are zero constraints. `prescribed = Dict(dof => value)` accepts a constant or a function `t -> value`.
- Trial evaluations do not commit history. FastFEASolver calls the contribution commit hook after a converged increment and the restore hook after a failed increment.
- Optional base `save_state` and `load_state!` callbacks must be supplied together. Contribution snapshots are included automatically for step-back recovery and checkpoints.

The shell dependencies compute a tangent during every full assembly, even when a line search requests only a residual. `ShellContribution` caches a full assembly at the latest displacement vector so an immediately repeated evaluation at the same state is not assembled twice.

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

A contact contribution accepts one pair, a tuple, or a vector. The default contact pattern couples every slave to every master node in both directions, covering contact-search changes and friction-stick history on different master facets. This can be expensive for large surfaces. Use a smaller `extra_entries` union only when the possible tangent entries have been verified for the model.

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

Run the package suite from an environment containing the test dependencies:

```julia
using Pkg
Pkg.test("RunMyFEA")
```

The 116 checks cover material conversion, mixed-shell DOFs and static patches, nonlinear assembly and tangents, plastic history, constraints, contact, connectors, and ShowMeFEA data construction.

Current development-checkout verification used Julia 1.13.4 and Ferrite 1.7.0 at `13e6fb5a5`:

- RunMyFEA: 116/116 checks passed.
- QuadShellFiniteElement: 329/329 checks passed.
- TriShellFiniteElement: 288/288 checks passed.
- DingConnector: 432/432 checks passed.

The connector tests used the local `Pinching4Model` checkout with the `Real`-array compatibility fix. These results do not validate every registry-resolved dependency combination.

## Current limits

- Agreement with production-scale project analyses and experimental validation has not been established.
- Dynamics, eigenvalue buckling, automatic pressure/load assembly, and general solid elements are not provided.
- Performance and memory use of conservative contact patterns on large surfaces have not been established.
- ShowMeFEA data construction is tested; rendering is not.

Use consistent units and validate each new model class before relying on it for design.
