"""
RunMyFEA provides a shared Ferrite.jl model layer for shell elements, linear buckling,
contact and connector contributions, and incremental solution through FastFEASolver.
"""
module RunMyFEA

using Ferrite, LinearAlgebra, SparseArrays
import FastFEASolver as FFS
import QuadShellFiniteElement as QSF
import StressStrainCurves as SSC
import SurfaceContact as SC
import TriShellFiniteElement as TSF

export Material, HardeningCurve, hardening_curve, shell_section
export ShellModel, shell_dofhandler, node_dofs, nodal_displacements
export element_stiffness, assemble_stiffness, add_nodal_load!, solve_static
export rigid_body_modes, check_rigid_body_modes
export solve_buckling, geometric_stiffness, membrane_forces, imperfect_model
export AbstractContribution, ContactContribution, ShellContribution
export contact_contribution, contact_pattern_entries, shell_contribution, shell_results
export add_residual!, add_tangent!, commit_contribution!, restore_contribution!
export save_contribution, load_contribution!, pattern_entries
export incremental_problem, solve_incremental
export StepControl, LoadControl, DisplacementControl, UMFPACKSolver, CholmodSolver, MKLPardiso

export connector_contribution, viewer_model, viewer_frame, viewer_data

const StepControl = FFS.StepControl
const LoadControl = FFS.LoadControl
const DisplacementControl = FFS.DisplacementControl
const UMFPACKSolver = FFS.UMFPACKSolver
const CholmodSolver = FFS.CholmodSolver
const MKLPardiso = FFS.MKLPardiso

"""Construct a connector contribution when DingConnector is loaded."""
function connector_contribution end

"""Construct a ShowMeFEA model when ShowMeFEA is loaded."""
function viewer_model end

"""Construct a ShowMeFEA frame when ShowMeFEA is loaded."""
function viewer_frame end

"""Construct ShowMeFEA visualization data when ShowMeFEA is loaded."""
function viewer_data end

include("materials.jl")
include("model.jl")
include("static.jl")
include("buckling.jl")
include("incremental.jl")
include("shells.jl")

end # module
