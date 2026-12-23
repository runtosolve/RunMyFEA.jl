# RunMyFEA

RunMyFEA is RunToSolve's shared model layer for small and medium shell finite-element models. It combines:

- mixed linear triangle/quadrilateral meshes in `Ferrite`;
- elastic static assembly, nodal loads, supports, prescribed displacements, and reactions;
- the geometrically nonlinear elastic-plastic shell formulations in `QuadShellFiniteElement` and `TriShellFiniteElement`;
- `SurfaceContact` pairs and optional `DingConnector` sets as incremental residual/tangent contributions;
- incremental solution through `FastFEASolver`;
- optional `ShowMeFEA` model/frame adapters.

This is an initial reusable foundation, not a validated general-purpose FEA solver. Project-specific geometry, MPC elimination, and Verco/Terrasmart specimen logic deliberately remain in project codes.

## Installation

RunMyFEA has not been registered. From a Julia environment containing the RunToSolve dependencies, develop a local checkout:

```julia
using Pkg
Pkg.develop(path = "/path/to/RunMyFEA")
```

The RunToSolve registry can be added with:

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/runtosolve/RunToSolveJuliaRegistry"))
```

`DingConnector` and `ShowMeFEA` are weak dependencies. Their adapters load only when the corresponding package is imported, so visualization is not required for solver-only work.

## Linear static example

The following single-quadrilateral patch has six DOFs per node: three translations `:u` followed by three rotations `:θ`.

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

# Isolate the in-plane patch: restrain out-of-plane/rotational DOFs,
# ux on the left edge, and uy at node 1.
fixed = unique(vcat(vec(nd[3:6, :]), nd[1, [1, 4]], nd[2, 1]))
solution = solve_static(model, f; fixed_dofs = fixed)

solution.u         # displacement vector
solution.reactions # K * u - f
solution.K         # assembled elastic stiffness
```

For this patch, the right-edge displacement is `stress / E` in x and the top-edge contraction is `-ν * stress / E` in y. The test suite checks the corresponding mixed quad/triangle patch against that analytic result.

A mixed mesh uses the same interface. Materials and thicknesses can be one value per cell:

```julia
cells = [Quadrilateral((1, 2, 3, 4)), Triangle((2, 5, 6)), Triangle((2, 6, 3))]
# grid = Grid(cells, nodes)  # 3D nodes; quad and tri share nodes 2 and 3
# model = ShellModel(grid, [material_a, material_b, material_b], [0.1, 0.2, 0.2])
```

Shared nodes have one global DOF set across formulations. `node_dofs(model)` returns the 6-by-`nnodes` global DOF table; unused grid nodes have zero entries. `nodal_displacements(model, u)` returns a 3-by-`nnodes` translation matrix.

## Materials and hardening

`Material(E, ν; density = 0.0, hardening = nothing)` stores common section input. Linear assembly uses only `E` and `ν`.

For nonlinear sections:

- `hardening = nothing` is elastic;
- `HardeningCurve(σy)` is elastic-perfectly plastic;
- `HardeningCurve(εp, σ)` is a piecewise-linear true yield-stress table at equivalent plastic strain.

A monotonic engineering curve from `StressStrainCurves` can be converted explicitly:

```julia
import StressStrainCurves as SSC

E, fy = 200_000.0, 250.0
ε = [0.0, 0.00125, 0.005, 0.02, 0.05, 0.1]
curve = SSC.YunGardner2017(E, fy, 400.0, 0.01, 0.1, ε)
hardening = hardening_curve(curve, E, fy)
material = Material(E, 0.3; hardening)
```

The conversion uses `log(1 + ε)` for true strain, `σ * (1 + ε)` for true stress, and approximates equivalent plastic strain by `true_strain - true_stress / E`. The caller supplies initial yield `fy`; check the converted table against the intended material calibration.

## Nonlinear incremental analysis

`shell_contribution` groups cells by formulation, material, and thickness. Each group reuses the corresponding package's `PlasticShellModel` on a local subgrid and maps its DOFs back to the mixed global model.

```julia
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

output = solve_incremental(problem;
    steps = StepControl(Δt = 0.01, Δt_max = 0.05, t_end = 1.0),
    linsolve = UMFPACKSolver(),
)
```

The keyword names include `!`; the spaces in `residual! = ...` and `tangent! = ...` are significant Julia syntax.

### Callback and state rules

- Base `residual!(r, u, t)` must **fill** `r` with internal-minus-external residual.
- Base `tangent!(K, r, u, t)` must **fill both** `K` and `r`. Contributions then add their residual and tangent.
- Contributions must declare every possible tangent entry through `pattern_entries`. RunMyFEA forms the union of the base pattern, contribution patterns, `extra_entries`, and all diagonal entries. A missing entry throws an `ArgumentError` instead of silently changing the matrix pattern.
- `fixed_dofs` are zero constraints. `prescribed = Dict(dof => value)` accepts a constant or a function `t -> value`. Constrained residuals are zeroed and their matrix rows/columns are replaced by identity rows/columns.
- Trial evaluations do not commit history. FastFEASolver calls the contribution commit hook after a converged increment and the restore hook after a failed increment.
- Optional base `save_state` and `load_state!` callbacks must be supplied together. Contribution snapshots are included automatically for step-back recovery and checkpoints.

The shell packages currently compute a tangent during every full assembly, even when the line search requests only a residual. `ShellContribution` caches a full local assembly at the latest displacement vector so an immediately following residual/tangent evaluation at the same state is not assembled twice; residual-only evaluation is therefore not necessarily cheaper.

## Contact and connectors

Use qualified imports because the element packages export conflicting names:

```julia
import SurfaceContact as SC
import DingConnector as DC
import QuadShellFiniteElement as QSF
import TriShellFiniteElement as TSF
import FastFEASolver as FFS
```

A `SurfaceContact.ContactPair`, tuple of pairs, or vector of pairs can be wrapped directly:

```julia
contact = contact_contribution(pair)
problem = incremental_problem(
    model;
    residual! = base_residual!,
    tangent! = base_tangent!,
    contributions = (shells, contact),
    fixed_dofs = fixed,
)
```

The default contact pattern couples every slave to every master node in both directions. This covers contact-search changes and friction-stick history on a different master facet, including cross-facet tangent entries. It can be expensive for large surfaces. A project with a verified bounded contact search can provide a smaller `extra_entries` union, but it must test that all possible tangent entries are present.

With `DingConnector` imported, a `ConnectorSet` or collection of sets is also a contribution:

```julia
connectors = connector_contribution(connector_set; track = true)
# contributions = (shells, contact, connectors)
```

## ShowMeFEA adapters

With `ShowMeFEA` imported:

```julia
import ShowMeFEA as SMF

viewer = viewer_model(model)
frame = viewer_frame(model, output.u; fields = Dict(:mag => element_values), label = "final")
data = viewer_data(model, [frame];
    fields = [SMF.FieldDef(:mag, "Result magnitude")])
```

`viewer_model` forwards the grid and per-cell thicknesses. `viewer_frame` extracts translations with `nodal_displacements`. Frame fields and `VizData` options follow `ShowMeFEA`'s API. These adapters construct viewer data; they do not start a server or render a window.

The viewer extension currently opts out of precompilation because the upstream `ShowMeFEA`/`Makie` combination can overwrite a `deepcopy` method during extension precompilation. Runtime adapter tests pass, although that upstream warning can still appear when `ShowMeFEA` loads.

## Verification and current limits

`Pkg.test("RunMyFEA")` runs 116 checks. The suite covers:

- material/table validation and `StressStrainCurves` conversion;
- mixed quad/triangle DOF sharing, matrix symmetry, rigid translations, and an analytic plane-stress static patch;
- nonlinear zero-state tangent equality with linear assembly and triangle tangent finite differences;
- plastic commit, restore, and snapshots for both shell formulations;
- an analytic nonlinear spring through `FastFEASolver`, prescribed DOFs, and constraint rows/columns;
- contact and connector residuals/tangents against direct package calls, fixed-pattern failures, cross-facet patterns, history restoration, and contact-search reset after cutback;
- `ShowMeFEA` model, frame, and `VizData` construction.

Verified with Julia 1.13.4 and Ferrite 1.7.0 using the local RunToSolve shell/contact/solver packages. The connector tests used the local `Pinching4Model` checkout with the `Real`-array compatibility fix.

Not yet established:

- agreement with production-scale Verco/Terrasmart analyses or experimental validation;
- dynamics, eigenvalue buckling, automatic load/pressure assembly, or general solid elements;
- performance and memory use of conservative contact patterns on large surfaces;
- rendering through `ShowMeFEA` (only data construction is tested).

Use consistent units and validate each new class of model against a benchmark or an existing project run before relying on it for design.
