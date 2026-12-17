struct PropagatorConfig
    zono_storage :: ZonotopeStorage
    free_generator_id :: Int64
    N :: GeminiNetwork
    N1 :: Network{LayerIdT1,NShapeIn1,NShapeOut1}
    N2 :: Network{LayerIdT2,NShapeIn2,NShapeOut2}
    function PropagatorConfig(
        zono_storage :: ZonotopeStorage,
        free_generator_id :: Int64,
        N :: GeminiNetwork,
        N1 :: Network{LayerIdT1,NShapeIn1,NShapeOut1},
        N2 :: Network{LayerIdT2,NShapeIn2,NShapeOut2},
    ) where {LayerIdT1,NShapeIn1,NShapeOut1,LayerIdT2,NShapeIn2,NShapeOut2}
        new(zono_storage, free_generator_id, N, N1, N2)
    end
end

# Enum for results of propagation:
# - UNSAT: Property is never violated
# -   SAT: Concrete counterexample found
# - UNKNOWN: Propagation was inconclusive
@enum PropagationStatus UNSAT SAT UNKNOWN
struct PropagationResult
    status :: PropagationStatus
    counterexample :: Union{Nothing, Dict{LayerIdT, Array{Float32}}}
    function PropagationResult(status :: PropagationStatus, counterexample :: Union{Nothing, Dict{LayerIdT, Array{Float32}}})
        new(status, counterexample)
    end
end

struct PropagatorPropertyConfig
    property_check :: Function
    exec_depth :: Int64
    function PropagatorPropertyConfig(property_check :: Function, exec_depth :: Int64=-1)
        new(property_check, exec_depth)
    end
end

function run_propagation(
    task :: VerificationTask,
    prop_state :: PropState,
    N :: GeminiNetwork)
    prepare_prop_state!(prop_state, task)
    prop_state = propagate!(N,prop_state)
    return prop_state
end

function setup_propagator(
    N,
    N1,
    N2,
    task)
    prop_state = PropState(true, -1)
    try
        run_propagation(task, prop_state, N)
    catch PropagationInfeasibleException
        @info "Infeasible problem during construction of PropagatorConfig. Returning nothing."
        return nothing
    end
    return PropagatorConfig(
        prop_state.zono_storage,
        prop_state.free_generator_id,
        N,
        N1,
        N2
    )
end

function run_task!(
    prop_config :: PropagatorConfig,
    task :: VerificationTask,
    prop :: PropagatorPropertyConfig)
    # Setup propagation state
    prop_state = PropState(false, prop.exec_depth)
    prop_state.zono_storage = prop_config.zono_storage
    prop_state.free_generator_id = prop_config.free_generator_id
    # Run propagation
    try
        run_propagation(task, prop_state, prop_config.N)
    catch e
        if e isa PropagationInfeasibleException
            # Problem is infeasible, return UNSAT with no counterexample
            return PropagationResult(UNSAT, nothing)
        else
            rethrow(e)
        end
    end
    # TODO(steuber): Check property violation and return appropriate result
end
