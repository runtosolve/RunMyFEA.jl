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
# Snapshots are deep copies of the sets; loading writes them back field by field into the
# caller's own connector objects, so handles kept outside the contribution stay current.
RunMyFEA.save_contribution(c::ConnectorContribution) = deepcopy(c.sets)

function RunMyFEA.load_contribution!(c::ConnectorContribution, state)
    length(state) == length(c.sets) || throw(ArgumentError("connector snapshot has the wrong number of sets"))
    for (set, saved) in zip(c.sets, state)
        length(set.connectors) == length(saved.connectors) ||
            throw(ArgumentError("connector snapshot has the wrong number of connectors"))
        foreach(_copy_fields!, set.connectors, saved.connectors)
    end
    return c
end

function _copy_fields!(dst::T, src::T) where {T}
    for name in fieldnames(T)
        v = getfield(src, name)
        if v isa AbstractArray
            setfield!(dst, name, copy(v))
        elseif ismutable(v) && !(v isa AbstractString)
            _copy_fields!(getfield(dst, name), v)
        else
            setfield!(dst, name, v)
        end
    end
    return dst
end

end # module
