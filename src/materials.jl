"""
    HardeningCurve(εp, σ)
    HardeningCurve(σy)

A piecewise-linear true yield-stress table at equivalent plastic strain. The first
plastic strain must be zero and subsequent values must be strictly increasing.
"""
struct HardeningCurve
    εp::Vector{Float64}
    σ::Vector{Float64}
    function HardeningCurve(εp, σ)
        length(εp) == length(σ) && !isempty(εp) ||
            throw(ArgumentError("plastic strain and stress tables must have the same nonzero length"))
        all(isfinite, εp) && all(isfinite, σ) ||
            throw(ArgumentError("hardening tables must contain only finite values"))
        εp[1] == 0 || throw(ArgumentError("the first plastic strain must be zero"))
        all(diff(εp) .> 0) || throw(ArgumentError("plastic strains must be strictly increasing"))
        all(x -> x > 0, σ) || throw(ArgumentError("yield stresses must be positive"))
        return new(collect(Float64, εp), collect(Float64, σ))
    end
end

HardeningCurve(σy::Real) = HardeningCurve([0.0], [σy])

"""
    Material(E, ν; density = 0.0, hardening = nothing)

Elastic properties shared by the shell formulations. `density` and `hardening` are
optional; linear stiffness assembly uses only `E` and `ν`. For nonlinear sections,
`hardening = nothing` is elastic and `HardeningCurve(σy)` is elastic-perfectly plastic.
"""
struct Material
    E::Float64
    ν::Float64
    density::Float64
    hardening::Union{Nothing,HardeningCurve}
    function Material(E, ν, density, hardening)
        isfinite(E) && E > 0 || throw(ArgumentError("E must be finite and positive"))
        isfinite(ν) && 0 <= ν < 0.5 || throw(ArgumentError("ν must satisfy 0 <= ν < 0.5"))
        isfinite(density) && density >= 0 || throw(ArgumentError("density must be finite and nonnegative"))
        hardening === nothing || hardening isa HardeningCurve ||
            throw(ArgumentError("hardening must be nothing or a HardeningCurve"))
        return new(Float64(E), Float64(ν), Float64(density), hardening)
    end
end

Material(E::Real, ν::Real; density::Real = 0.0, hardening = nothing) =
    Material(E, ν, density, hardening)

"""
    hardening_curve(curve::StressStrainModel, E, σy; tol = 1e-10)

Convert a monotonic engineering stress-strain curve from StressStrainCurves to a
shell hardening table. `σy` is the initial yield stress supplied by the caller.
True strain is `log(1 + ε)` and true stress is `σ * (1 + ε)`; equivalent plastic
strain is approximated by `true_strain - true_stress / E`. Points at or below `tol`
plastic strain are omitted after the initial `(0, σy)` point.
"""
function hardening_curve(curve::SSC.StressStrainModel, E::Real, σy::Real; tol::Real = 1.0e-10)
    isfinite(E) && E > 0 || throw(ArgumentError("E must be finite and positive"))
    isfinite(σy) && σy > 0 || throw(ArgumentError("σy must be finite and positive"))
    isfinite(tol) && tol >= 0 || throw(ArgumentError("tol must be finite and nonnegative"))
    ε = Float64.(collect(curve.ϵ))
    σ = Float64.(collect(curve.σ))
    length(ε) == length(σ) && length(ε) >= 2 ||
        throw(ArgumentError("the stress-strain curve needs at least two paired points"))
    all(isfinite, ε) && all(isfinite, σ) ||
        throw(ArgumentError("the stress-strain curve must contain only finite values"))
    all(x -> x > -1, ε) || throw(ArgumentError("engineering strains must be greater than -1"))
    all(x -> x >= 0, σ) || throw(ArgumentError("engineering stresses must be nonnegative"))

    true_strain = log1p.(ε)
    true_stress = σ .* (1 .+ ε)
    plastic_strain = true_strain .- true_stress ./ E
    keep = findall(i -> plastic_strain[i] > tol && true_stress[i] > 0, eachindex(plastic_strain))
    isempty(keep) && throw(ArgumentError("the curve has no point above the plastic-strain tolerance"))
    return HardeningCurve(vcat(0.0, plastic_strain[keep]), vcat(Float64(σy), true_stress[keep]))
end

function _check_thickness(t::Real)
    isfinite(t) && t > 0 || throw(ArgumentError("shell thickness must be finite and positive"))
    return Float64(t)
end

"""Construct a QuadShellFiniteElement layered section from a RunMyFEA material."""
function shell_section(m::Material, t::Real, ::Val{:quad}; nlayers::Int = 5, rule::Symbol = :gauss)
    mat = m.hardening === nothing ? QSF.J2PlaneStress(m.E, m.ν, Inf) :
          QSF.J2PlaneStress(m.E, m.ν, QSF.IsotropicHardening(m.hardening.εp, m.hardening.σ))
    return QSF.ShellSection(mat, _check_thickness(t); nlayers, rule)
end

"""Construct a TriShellFiniteElement layered section from a RunMyFEA material."""
function shell_section(m::Material, t::Real, ::Val{:tri}; nlayers::Int = 5, rule::Symbol = :gauss)
    mat = m.hardening === nothing ? TSF.J2PlaneStress(m.E, m.ν, Inf) :
          TSF.J2PlaneStress(m.E, m.ν, TSF.IsotropicHardening(m.hardening.εp, m.hardening.σ))
    return TSF.ShellSection(mat, _check_thickness(t); nlayers, rule)
end

function shell_section(m::Material, t::Real, element::Symbol; kwargs...)
    element == :quad && return shell_section(m, t, Val(:quad); kwargs...)
    element == :tri && return shell_section(m, t, Val(:tri); kwargs...)
    throw(ArgumentError("element must be :quad or :tri, got $element"))
end
