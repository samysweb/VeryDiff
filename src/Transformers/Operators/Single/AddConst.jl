function propagate_layer!(ZoutRef :: Zonotope, L :: ONNXAddConst{S1}, Zin :: Zonotope) where {S1}
    # Zout must have exactly the same ids as Zin
    # @assert all(ZoutRef.generator_ids .== Zin.generator_ids) "Zonotope generator IDs do not match during Dense propagation!"
    for i in 1:length(Zin.Gs)
        ZoutRef.Gs[i] .= Zin.Gs[i]
    end
    ZoutRef.c .= Zin.c .+ L.c
end