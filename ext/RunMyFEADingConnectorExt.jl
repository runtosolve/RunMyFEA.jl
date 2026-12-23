module RunMyFEADingConnectorExt

using RunMyFEA
import DingConnector as DC

"""A DingConnector set (or collection of sets) as an incremental contribution."""
mutable struct ConnectorContribution{S} <: RunMyFEA.AbstractContribution
    sets::S
    track::Bool
end

function RunMyFEA.connector_contribution(set::DC.ConnectorSet; track::Bool = false)
    return ConnectorContribution((set,), track)
end

function RunMyFEA.connector_contribution(sets::Union{Tuple,AbstractVector}; track::Bool = false)
    all(s -> s isa DC.ConnectorSet, sets) || throw(ArgumentError("expected DingConnector.ConnectorSet objects"))
    return ConnectorContribution(Tuple(sets), track)
end

function RunMyFEA.pattern_entries(c::ConnectorContribution)
    entries = Tuple{Int,Int}[]
    for set in c.sets
        append!(entries, DC.connector_dof_pairs(set))
    end
    return entries
end

function RunMyFEA.add_residual!(r::AbstractVector, c::ConnectorContribution, u::AbstractVector, t)
    for set in c.sets
        DC.connector_residual!(r, set, u)
    end
    return r
end

function RunMyFEA.add_tangent!(K, r::AbstractVector, c::ConnectorContribution, u::AbstractVector, t)
    for set in c.sets
        DC.connector_residual_and_tangent!(K, r, set, u)
    end
    return K
end

function RunMyFEA.commit_contribution!(c::ConnectorContribution, u::AbstractVector, t)
    for set in c.sets
        DC.commit_connectors!(set, u; track = c.track)
    end
    return c
end

# Pinching4 trial! starts from committed state and restores its work variables on
# every evaluation, so an uncommitted connector trial needs no destructive reset.
RunMyFEA.restore_contribution!(c::ConnectorContribution) = c
RunMyFEA.save_contribution(c::ConnectorContribution) = deepcopy(c.sets)
RunMyFEA.load_contribution!(c::ConnectorContribution, state) = (c.sets = deepcopy(state); c)

end # module
