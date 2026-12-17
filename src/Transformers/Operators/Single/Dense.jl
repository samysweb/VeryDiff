function propagate_layer!(ZoutRefVec :: Vector{Zonotope}, L :: ONNXLinear{S1}, inputs :: Vector{Zonotope}) where {S1}
    @assert length(inputs) == 1 "Dense layer should have exactly one input"
    @assert length(ZoutRefVec) == 1 "Dense layer should have exactly one output"
    ZoutRef = ZoutRefVec[1]
    Zin = inputs[1]
    return propagate_layer!(ZoutRef, L, Zin)
end

function propagate_layer!(ZoutRef :: Zonotope, L :: ONNXLinear{S1}, Zin :: Zonotope) where {S1}
    # Zout must have exactly the same ids as Zin
    # @assert all(ZoutRef.generator_ids .== Zin.generator_ids) "Zonotope generator IDs do not match during Dense propagation!"
    for i in 1:length(Zin.Gs)
        mul!(ZoutRef.Gs[i], L.dense.weight, Zin.Gs[i])
    end
    mul!(ZoutRef.c, L.dense.weight, Zin.c)
    ZoutRef.c .+= L.dense.bias
end