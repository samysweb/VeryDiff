

mutable struct PropState
    first :: Bool
    zono_storage :: ZonotopeStorage
    free_generator_id :: Int64
    task_bounds :: TaskBounds
    exec_depth :: Int64
    function PropState(first :: Bool, exec_depth :: Int64=-1)
        return new(first,
                    ZonotopeStorage(Vector{Zonotope}()),
                    -1,
                    TaskBounds(),
                    exec_depth
                    )
    end
end

function reset_ps!(PS :: PropState)
    PS.first = false
end

function first_pass(PS :: PropState) :: Bool
    return PS.first
end

"""
Retrieves the CachedZonotope references at the given indices from the PropState's ZonotopeStorage.
Expects that all indices are valid (i.e., positions are no longer filled with `nothing`).
"""
function get_zonos_at_pos(idxs :: Vector{Int64}, PS :: PropState) :: Vector{CachedZonotope}
    return convert(Vector{CachedZonotope}, @view PS.zono_storage.zonotopes[idxs])
end

function get_zonotope(Z :: CachedZonotope) :: DiffZonotope
    return Z.zonotope
end

function configure_first_usage!(layer_idx :: Int64, Zs :: Vector{CachedZonotope})
    for Z in Zs
        if isnothing(Z.first_usage)
            Z.first_usage = layer_idx
        end
    end
end
"""
Setup the generator and index vectors for the zonotope storage
"""
function init_zonotope_storage_common()
    z1_generators = Vector{Matrix{Float64}}()
    z1_generator_ids = SortedVector{Int64}()
    z2_generators = Vector{Matrix{Float64}}()
    z2_generator_ids = SortedVector{Int64}()
    diff_generators = Vector{Matrix{Float64}}()
    diff_generator_ids = SortedVector{Int64}()
    return z1_generators, z1_generator_ids, z2_generators, z2_generator_ids, diff_generators, diff_generator_ids
end

"""
Given an equivalence input:
    Sets up the generator and index vectors for the zonotope storage, and returns the allocated center vector.
"""
function setup_one_zonotope!(
    generators :: Vector{Matrix{Float64}},
    generator_ids :: SortedVector{Int64},
    id :: Int64,
    input :: EquivalenceInput;
    alloc_center :: Bool=true)
    push!(generators, zeros(Float64, size(input.middle,1), length(input.distance_indices))) 
    push!(generator_ids, id)
    if alloc_center
        c = zeros(Float64, size(input.middle,1))
    else
        c = nothing
    end
    return c
end

function init_zonotope_storage!(PS :: PropState, input :: EquivalenceInput)
    var_count = length(input.distance_indices)
    free_generator_id = 2
    # Setup generator blocks and their IDs for both Z₁ and Z₂
    z1_generators,
    z1_generator_ids,
    z2_generators,
    z2_generator_ids,
    diff_generators,
    diff_generator_ids = init_zonotope_storage_common()

    z1_center = setup_one_zonotope!(z1_generators, z1_generator_ids, 1, input)
    z2_center = setup_one_zonotope!(z2_generators, z2_generator_ids, 1, input)
    zd_center = zeros(Float64, size(input.middle,1))


    influence1 = nothing
    influence2 = nothing
    if VeryDiff.NEW_HEURISTIC[]
        influence1 = Vector{Matrix{Float64}}()
        influence2 = Vector{Matrix{Float64}}()
        # The influence matrices have shape <total epsilon dimension> x <number of generators in zonotope>
        push!(influence1, Matrix(1.0I, var_count, size(z1_generators[1],2)))
        push!(influence2, Matrix(1.0I, var_count, size(z2_generators[1],2)))
    end
    push!(PS.zono_storage.zonotopes,
        CachedZonotope(
            DiffZonotope(
                Zonotope(z1_generators, z1_center, influence1, z1_generator_ids, nothing),
                Zonotope(z2_generators, z2_center, influence2, z2_generator_ids, nothing),
                Zonotope(diff_generators, zd_center, nothing, diff_generator_ids, nothing)
            ),
            0, # First usage is the input layer itself => Noone is allowed to take over owned generators
        )
    )
    PS.zono_storage.zonotopes[1].zonotope = PS.zono_storage.zonotopes[1].zonotope_proto
    PS.free_generator_id = free_generator_id
end

function init_zonotope_storage!(PS :: PropState, input :: RobustnessInput)
    var_count = length(input.distance_indices)
    free_generator_id = 4
    # Setup generator blocks and their IDs for both Z₁ and Z₂
    z1_generators,
    z1_generator_ids,
    z2_generators,
    z2_generator_ids,
    diff_generators,
    diff_generator_ids = init_zonotope_storage_common()

    z1_center = setup_one_zonotope!(z1_generators, z1_generator_ids, 1, input.primary_input)
    z2_center = setup_one_zonotope!(z2_generators, z2_generator_ids, 1, input.primary_input)
    
    setup_one_zonotope!(
        z1_generators, z1_generator_ids, 2,
        input.secondary1_input; alloc_center=false)
    var_count += size(input.secondary1_input.distance,1)
    setup_one_zonotope!(
        z2_generators, z2_generator_ids, 3,
        input.secondary2_input; alloc_center=false)
    var_count += size(input.secondary2_input.distance,1)

    zd_center = setup_one_zonotope!(
        diff_generators, diff_generator_ids, 2,
        input.secondary1_input)
    setup_one_zonotope!(
        diff_generators, diff_generator_ids, 3,
        input.secondary2_input; alloc_center=false)

    influence1 = nothing
    influence2 = nothing
    if VeryDiff.NEW_HEURISTIC[]
        influence1 = Vector{Matrix{Float64}}()
        influence2 = Vector{Matrix{Float64}}()
        push!(influence1, Matrix(1.0I, var_count, size(z1_generators[1],2)))
        push!(influence2, Matrix(1.0I, var_count, size(z2_generators[1],2)))
        offset = size(z1_generators[1],2)
        avg_gen1_1 = mean(abs.(input.primary_input.distance))
        avg_gen1_2 = mean(abs.(input.secondary1_input.distance))
        push!(influence1, zeros(var_count, size(z1_generators[2],2)))
        for i in 1:size(z1_generators[2],2)
            influence1[2][i+offset,i] = (avg_gen1_1/avg_gen1_2)
        end
        avg_gen2_2 = mean(abs.(input.secondary2_input.distance))
        offset += size(z1_generators[2],2)
        push!(influence2, zeros(var_count, size(z2_generators[2],2)))
        for i in 1:size(z2_generators[2],2)
            influence2[2][i+offset,i] = (avg_gen1_1/avg_gen2_2)
        end
    end
    push!(PS.zono_storage.zonotopes,
        CachedZonotope(
            DiffZonotope(
                Zonotope(z1_generators, z1_center, influence1, z1_generator_ids, nothing),
                Zonotope(z2_generators, z2_center, influence2, z2_generator_ids, nothing),
                Zonotope(diff_generators, zd_center, nothing, diff_generator_ids, nothing)
            ),
            0, # First usage is the input layer itself => Noone is allowed to take over owned generators
        )
    )
    PS.zono_storage.zonotopes[1].zonotope = PS.zono_storage.zonotopes[1].zonotope_proto
    PS.free_generator_id = free_generator_id
end

function prepare_input_zono(Zin :: DiffZonotope, input :: EquivalenceInput)# Fill in generators and centers
    generator1_common = Zin.Z₁.Gs[1]
    generator1_common .= 0.0
    generator2_common = Zin.Z₂.Gs[1]
    generator2_common .= 0.0
    #@inbounds 
    for (i, idx) in enumerate(input.distance_indices)
        generator1_common[idx,i] = input.distance[i]
        generator2_common[idx,i] = input.distance[i]
    end

    Zin.Z₁.c .= input.middle
    Zin.Z₂.c .= input.middle
    Zin.∂Z.c .= 0.0
end

function prepare_input_zono(Zin :: DiffZonotope, input :: RobustnessInput)# Fill in generators and centers
    prepare_input_zono(Zin, input.primary_input)

    generator1_secondary = Zin.Z₁.Gs[2]
    generator1_secondary .= 0.0
    generator1_diff = Zin.∂Z.Gs[1]
    generator1_diff .= 0.0
    
    for (i, idx) in enumerate(input.secondary1_input.distance_indices)
        generator1_secondary[idx,i] = input.secondary1_input.distance[i]
        generator1_diff[idx,i] = input.secondary1_input.distance[i]
    end

    generator2_secondary = Zin.Z₂.Gs[2]
    generator2_secondary .= 0.0
    generator2_diff = Zin.∂Z.Gs[2]
    generator2_diff .= 0.0
    
    for (i, idx) in enumerate(input.secondary2_input.distance_indices)
        generator2_secondary[idx,i] = input.secondary2_input.distance[i]
        generator2_diff[idx,i] = -input.secondary2_input.distance[i]
    end

    Zin.Z₁.c .+= input.secondary1_input.middle
    Zin.Z₂.c .+= input.secondary2_input.middle

    Zin.∂Z.c .+= input.secondary1_input.middle
    Zin.∂Z.c .-= input.secondary2_input.middle
end

function prepare_prop_state!(PS :: PropState, task :: VerificationTask)
    if length(PS.zono_storage.zonotopes) == 0
        @assert isone(task.work_share) "Zonotope storage must be initialized by the main task"
        init_zonotope_storage!(PS, task.input_definition)
    end
    @assert length(PS.zono_storage.zonotopes) > 0 "Zonotope storage should have been initialized"
    Zin = PS.zono_storage.zonotopes[1].zonotope
    prepare_input_zono(Zin, task.input_definition)
    PS.task_bounds = task.task_bounds
end

function zonos_initialized(PS :: PropState, output_positions :: Vector{Int64}) :: Bool
    return length(PS.zono_storage) >= maximum(output_positions) && all(!isnothing(PS.zono_storage.zonotopes[pos]) for pos in output_positions)
end

function get_free_generator_id!(PS :: PropState) :: Int64
    @assert PS.free_generator_id >= 2 "Free generator ID not initialized"
    id = PS.free_generator_id
    PS.free_generator_id += 1
    return id
end