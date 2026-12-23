module RunMyFEAShowMeFEAExt

# ShowMeFEA's Makie dependencies currently overwrite a method during precompilation.
__precompile__(false)

using RunMyFEA
import ShowMeFEA as SMF

function RunMyFEA.viewer_model(model::RunMyFEA.ShellModel; kwargs...)
    return SMF.ShellModel(model.grid; thickness = model.thickness, kwargs...)
end

function RunMyFEA.viewer_frame(model::RunMyFEA.ShellModel, u::AbstractVector; kwargs...)
    return SMF.Frame(RunMyFEA.nodal_displacements(model, u); kwargs...)
end

function RunMyFEA.viewer_data(model::RunMyFEA.ShellModel, frames; fields, kwargs...)
    return SMF.VizData(RunMyFEA.viewer_model(model), frames; fields, kwargs...)
end

end # module
