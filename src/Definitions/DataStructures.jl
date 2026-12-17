struct TaskBounds
    bounds_cache :: Dict{Int, BoundsCache}
    function TaskBounds()
        return new(Dict{Int, BoundsCache}())
    end
end

abstract type AbstractInput end

struct EquivalenceInput <: AbstractInput
    middle :: Vector{Float64}
    distance :: Vector{Float64}
    distance_indices :: Vector{Int}
end

struct RobustnessInput <: AbstractInput
    primary_input :: EquivalenceInput
    secondary1_input :: EquivalenceInput
    secondary2_input :: EquivalenceInput
end


struct VerificationTask
    input_definition :: AbstractInput
    verification_status
    distance_bound :: Float64
    work_share :: Float64
    task_bounds :: TaskBounds
    function VerificationTask(input_definition :: AbstractInput,
                              verification_status,
                              distance_bound :: Float64,
                              work_share :: Float64)
        return new(input_definition,
                    verification_status,
                    distance_bound,
                    work_share,
                    TaskBounds()
                )
    end
    function VerificationTask(input_definition :: AbstractInput,
                              verification_status,
                              distance_bound :: Float64,
                              work_share :: Float64,
                              task_bounds :: TaskBounds)
        return new(input_definition,
                    verification_status,
                    distance_bound,
                    work_share,
                    task_bounds
                )
    end
end