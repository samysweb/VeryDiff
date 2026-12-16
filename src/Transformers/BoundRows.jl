# TODO: Read every line
# Bound rows: linear constraints on the shared noise symbols, collected during one propagation.
#
# All zonotopes of one propagation are affine functions of the same noise symbols ε ∈ [-1, 1]^m. Generator blocks
# have ids, and a block only gets new columns, so column c of block b is the same symbol at every layer. For each
# concrete input there is one ε that reproduces the values of all layers at the same time (the witness).
#
# A cached bound of a ReLU input is sound for every concrete input. Thus, if z_j = c + g·ε is the zonotope row of
# that ReLU input and u_j is its cached upper bound, then c + g·ε ≤ u_j holds at the witness of every concrete
# input. This row carries information when u_j < c + ‖g‖₁, i.e. when the cache is tighter than the zonotope
# (inherited caches, seeded bounds, earlier tightening). Lower bounds give rows in the same way.
#
# A row a·ε ≤ β tightens the bounds of a later unit u = c + g·ε by weak duality. For each λ ≥ 0:
#     u = c + (g − λa)·ε + λ(a·ε) ≤ c + ‖g − λa‖₁ + λβ.
# Any λ ≥ 0 gives a sound bound; the best λ is found exactly by a walk over sorted break points.
#
# Use: `BOUND_ROWS[] = K` (K > 0) makes `propagate!` keep the (at most) K rows with the largest relative gap per
# ReLU layer and use them to tighten the cached bounds of all later ReLU layers before their transformer runs.
# Off by default.

"""
    BoundRow(Z, terms, rhs)

The linear constraint Σ coefficient · variable ≤ rhs on the input `Z` of a ReLU layer.

`terms` holds (variable, neuron, coefficient) with variable 1 = Z₁, 2 = Z₂, 3 = ∂Z.
`Z` is a reference to the zonotope (not a copy!)
"""
struct BoundRow
    Z::DiffZonotope
    terms::Vector{Tuple{Int,Int,Float64}}
    rhs::Float64
end

bound_row_variable(Z::DiffZonotope, v::Int) = v == 1 ? Z.Z₁ : v == 2 ? Z.Z₂ : Z.∂Z

"""
Given a list of zonotopes over the same generator block IDs,
compute the column offset of each generator block ID and the total number of noise symbols.
"""
function generator_layout(Zs)
    width = Dict{Int,Int}()
    # Collect maximal width of generator blocks over all zonotopes in the list.
    for Z in Zs
        for (b, id) in enumerate(Z.generator_ids)
            width[id] = max(get(width, id, 0), size(Z.Gs[b], 2))
        end
    end
    # Compute offsets as prefix sum over the widths
    # m stores the total number of generator symbols (columns) in the layout.
    offset = Dict{Int,Int}()
    m = 0
    for id in sort(collect(keys(width)))
        offset[id] = m
        m += width[id]
    end
    return offset, m
end

"""
Given a zonotope Z, a row index j, an offset layout (mapping generator block IDs to column offsets) and the total number of columns m:
Return
- the row's center (first component)
- the row's generator coefficients (second component) as a vector of length m, where each generator block's coefficients are placed according to the offset layout.
"""
function noise_row(Z::Zonotope, j::Int, offset, m::Int)
    g = zeros(m)
    for (b, id) in enumerate(Z.generator_ids)
        G = Z.Gs[b] # get block
        o = offset[id] # get offset
        # fill coefficients in slice of g
        @inbounds for col in 1:size(G, 2)
            g[o + col] += G[j, col]
        end
    end
    return Z.c[j], g
end

"""
Sum[term] term.coef * Z[term.var][term.neuron] <= rhs
Returns:
- Coefficients aligned with offset layout of generator blocks (first component)
- Right-hand side adjusted by sum of centers from zonotopes (second component)
"""
function row_vector(r::BoundRow, offset, m::Int)
    a = zeros(m)
    c = 0.0
    for (v, j, coef) in r.terms
        curZ = bound_row_variable(r.Z, v)
        cj, gj = noise_row(curZ, j, offset, m)
        c += coef * cj
        a .+= coef .* gj
    end
    return a, r.rhs - c
end

"""
    dual_one_row(g, a, β)

min over λ ≥ 0 of ‖g − λa‖₁ + λβ.
Written out, the function can be stated as follows:
    sum[i] |g[i] - λ a[i]| + λ β
- The function is obviously piece-wise linear.
- Since |⋅| is convex, linear functions are convex and their summation and composition is convex,
the overall function is convex in λ.
- The function has break points at λ = g[i] / a[i] (since then one of the absolute values switches from positive to negative).
- The slope at λ=0 is  
        β - sum[i] sign(g[i])⋅a[i] with sign(0) = −sign(a[i])
  (the inner term reduces to g[i] and we apply the chain rule)
- We are looking for the minimum of the function, which is either at λ=0 (if the slope is non-negative) or at a break point where the slope switches from negative to non-negative.
- A break point for a[i] increases the slope by 2|a[i]| (switching from -|a[i]| to +|a[i]|).
We walk the sorted break points until the slope is not negative.
"""
function dual_one_row(g::Vector{Float64}, a::Vector{Float64}, β::Float64)
    base = sum(abs, g)
    if !isfinite(β)
        # degenerate case: constraint is inactive, so λ = 0 is optimal
        # ensure β is positive infinity
        @assert β > 0
        return base
    end
    slope = β
    breaks = Tuple{Float64,Float64}[]
    for i in eachindex(a)
        ai = a[i]
        if ai == 0.0
            # No break point
            continue
        end
        l = g[i] / ai
        if l > 0
            # Break point is above λ=0, so it will change the slope at some point.
            # l>0 so g and a have same sign:
            # a[i]·sign(g[i]) = |a[i]|
            slope -= abs(ai)
            push!(breaks, (l, abs(ai)))
        else
            # Break point is at or below λ=0, so it will not change the slope at any λ≥0 and we can modify the slope accordingly.
            slope += abs(ai)
        end
    end
    if slope >= 0
        # λ = 0 is optimal: the row does not help
        return base
    end
    sort!(breaks; by=first)
    λ = 0.0
    for (l, w) in breaks
        λ = l
        slope += 2w
        if slope >= 0
            break
        end
    end
    if slope < 0
        # λ = ∞ is optimal: the row is unbounded and the bound is -∞
        return -Inf
    else
        return min(base, sum(abs, g .- λ .* a) + λ * β)
    end
end

"""
Set an uninitialised cache to the fresh bounds of `Zin`;
intersect an initialised one with them.
"""
function intersect_with_fresh!(bc::BoundsCache, Zin::DiffZonotope)
    b₁ = zono_bounds(Zin.Z₁)
    b₂ = zono_bounds(Zin.Z₂)
    ∂b = zono_bounds(Zin.∂Z)
    if !bc.initialized
        bc.lower₁ = b₁[:, 1]; bc.upper₁ = b₁[:, 2]
        bc.lower₂ = b₂[:, 1]; bc.upper₂ = b₂[:, 2]
        bc.∂lower = ∂b[:, 1]; bc.∂upper = ∂b[:, 2]
        bc.initialized = true
    else
        bc.lower₁ .= max.(bc.lower₁, b₁[:, 1])
        bc.upper₁ .= min.(bc.upper₁, b₁[:, 2])
        bc.lower₂ .= max.(bc.lower₂, b₂[:, 1])
        bc.upper₂ .= min.(bc.upper₂, b₂[:, 2])
        bc.∂lower .= max.(bc.∂lower, ∂b[:, 1])
        bc.∂upper .= min.(bc.∂upper, ∂b[:, 2])
    end
end

"""
    dual_tighten!(bc, Zin, rows)

Tighten the cached Z₁, Z₂ and ∂Z bounds of the ReLU layer with input `Zin` with each row of `rows` (one row at a
time, the best row per bound). The cache is first intersected with the fresh bounds of `Zin`.

Returns true if the bounds are feasible, false if they are infeasible.
If false is returned, the cache may only be partially tightened.
"""
function dual_tighten!(bc::BoundsCache, Zin::DiffZonotope, rows::Vector{BoundRow})
    # Compute tightest bounds
    intersect_with_fresh!(bc, Zin)
    if isempty(rows)
        return true
    end
    # Collect zonotopes referenced by linear constraints
    Zs = Zonotope[Zin.Z₁, Zin.Z₂, Zin.∂Z]
    for r in rows
        append!(Zs, (r.Z.Z₁, r.Z.Z₂, r.Z.∂Z))
    end
    # Compute layout of generator blocks over all zonotopes
    offset, m = generator_layout(Zs)
    vecs = [row_vector(r, offset, m) for r in rows]
    # Compute bounds for all zonotopes
    for (Z, lo, hi) in (
        (Zin.Z₁, bc.lower₁, bc.upper₁),
        (Zin.Z₂, bc.lower₂, bc.upper₂),
        (Zin.∂Z, bc.∂lower, bc.∂upper))
        for j in eachindex(lo) # For each row
            c, g = noise_row(Z, j, offset, m)
            ng = .-g
            ub = Inf; lb = -Inf
            for (a, β) in vecs
                # Constraint α⋅ϵ ≤ β
                # Upper bound max g⋅ϵ + c subject to α⋅ϵ ≤ β
                # For any λ ≥ 0:
                #   g⋅ϵ + c = g⋅ϵ + c + λ(α⋅ϵ) - λ(α⋅ϵ)
                # = (g - λ α)⋅ϵ + c + λ(α⋅ϵ)
                # ≤ (g - λ α)⋅ϵ + c + λ β (due to constraint)
                # ≤ ‖g - λ α‖₁ + c + λ β (due to box)
                # = c + ‖g - λ α‖₁ + λ β
                # The best λ ≥ 0 is found by dual_one_row.
                # Any λ is valid so we are seeking to minimize ‖g - λ α‖₁ + λ β to get
                # the tightest upper bound.
                ub = min(ub, c + dual_one_row(g, a, β))
                # Constraint α⋅ϵ ≤ β
                # Lower bound min g⋅ϵ + c subject to α⋅ϵ ≤ β
                # Rephrase as - max -g⋅ϵ - c subject to α⋅ϵ ≤ β
                # For any λ ≥ 0:
                #   -g⋅ϵ - c = -g⋅ϵ - c + λ(α⋅ϵ) - λ(α⋅ϵ)
                # = (-g - λ α)⋅ϵ - c + λ(α⋅ϵ)
                # ≤ (-g - λ α)⋅ϵ - c + λ β (due to constraint)
                # ≤ ‖-g - λ α‖₁ - c + λ β (due to box)
                # = -c + ‖-g - λ α‖₁ + λ β
                # Inverting the sign gives
                # c - (‖-g - λ α‖₁ + λ β)
                # The best λ ≥ 0 is found by dual_one_row.
                lb = max(lb, c - dual_one_row(ng, a, β))
            end
            # We now have two valid upper bounds
            # -> Choose the tighter one
            if isfinite(ub)
                hi[j] = min(hi[j], ub)
                # TODO(steuber):
                # For floating point soundness, this requires modification
            end
            if isfinite(lb)
                lo[j] = max(lo[j], lb)
                # TODO(steuber):
                # For floating point soundness, this requires modification
            end
            if lo[j] > hi[j]
                return false
            end
        end
    end
    return true
end

"""
    infeasible_rows(rows; rtol=1e-9)

Test whether the rows have no common solution in the noise box, one row and pairs of rows at a time.
One row a·ε ≤ β: infeasible if min over the box of a·ε = −‖a‖₁ is > β.
Two rows: infeasible if min a₁·ε over {box, a₂·ε ≤ β₂} is > β₁. By weak duality, for each λ ≥ 0
    min a₁·ε ≥ −(‖−a₁ − λa₂‖₁ + λβ₂),
so the test is −dual_one_row(−a₁, a₂, β₂) > β₁ (a Farkas certificate with two multipliers 1 and λ).
Return nothing, or (i, j) with the indices of the rows (j = i for a single row).
"""
function infeasible_rows(rows::Vector{BoundRow})
    # TODO(steuber): Floating point soundness needs a margin for comparisons
    isempty(rows) && return nothing
    Zs = Zonotope[]
    for r in rows
        append!(Zs, (r.Z.Z₁, r.Z.Z₂, r.Z.∂Z))
    end
    offset, m = generator_layout(Zs)
    vecs = [row_vector(r, offset, m) for r in rows]
    # Check each row individually
    for (i, (a, β)) in enumerate(vecs)
        if !isfinite(β)
            # Degenerate case: constraint is inactive, so it cannot be infeasible
            continue
        end
        if β < -sum(abs, a)
            # row i is infeasible by itself
            return (i, i)
        end
    end
    # Check each pair of rows
    for (i, (a₁, β₁)) in enumerate(vecs)
        for (j, (a₂, β₂)) in enumerate(vecs)
            if j <= i || !isfinite(β₁) || !isfinite(β₂)
                continue
            end
            # Let's consider the constraint  a₁·ε ≤ β₁:
            # If a₂·ε ≤ β₂ induces that β₁ < a₁·ε,
            # then the two constraints are infeasible together.
            # For any λ ≥ 0, we have:
            #   a₁·ε ≥ a₁·ε + λ(a₂·ε - β₂) (since a₂·ε ≤ β₂ -> λ(a₂·ε - β₂) ≤ 0)
            # = (a₁ + λ a₂)·ε - λ β₂
            # ≥ -‖a₁ + λ a₂‖₁ - λ β₂ (since ε ∈ [-1, 1]^m)
            # = -(‖a₁ + λ a₂‖₁ + λ β₂)
            # = -(‖-a₁ - λ a₂‖₁ + λ β₂) (since ‖x‖₁ = ‖-x‖₁)
            # We can choose any λ ≥ 0 to maximize the right-hand side, which gives the tightest lower bound on a₁·ε via -dual_one_row(.-a₁, a₂, β₂) (with dual_one_row minimizing).
            optimal_val = -dual_one_row(.-a₁, a₂, β₂)
            if isfinite(optimal_val) && β₁ < optimal_val
                return (i, j)
            end
        end
    end
    return nothing
end

"""
    collect_bound_rows!(rows, bc, Zin, K, rtol)

Append to `rows` the cached bounds of the ReLU layer with input `Zin` that are tighter than the zonotope's own
bounds. The gap of a bound is its distance to the zonotope bound, relative to the width of the zonotope interval.
Only bounds with gap > `rtol` are candidates; the `K` largest gaps are kept (ties: variable, neuron, upper first).
"""
function collect_bound_rows!(rows::Vector{BoundRow}, bc::BoundsCache, Zin::DiffZonotope, K::Int, rtol::Float64)
    if K <= 0 || !bc.initialized
        # Row collection not active
        return rows
    end
    # Collect candidates (gap, variable, neuron, upper, bound)
    candidates = Tuple{Float64,Int,Int,Bool,Float64}[]
    for (v, lo, hi) in ((1, bc.lower₁, bc.upper₁), (2, bc.lower₂, bc.upper₂), (3, bc.∂lower, bc.∂upper))
        zb = zono_bounds(bound_row_variable(Zin, v))
        for j in eachindex(lo)
            w = zb[j, 2] - zb[j, 1]
            if w <= 1e-9
                # Absurdly small interval: skip this row
                continue
            end
            gap_up = (zb[j, 2] - hi[j]) / w
            if isfinite(hi[j]) && gap_up > rtol
                push!(candidates, (gap_up, v, j, true, hi[j]))
            end
            gap_lo = (lo[j] - zb[j, 1]) / w
            if isfinite(lo[j]) && gap_lo > rtol
                push!(candidates, (gap_lo, v, j, false, lo[j]))
            end
        end
    end
    # Sort candidates by gap (descending), variable, neuron, upper first
    sort!(candidates; by = x -> (-x[1], x[2], x[3], !x[4]))
    for (_, v, j, upper, b) in Iterators.take(candidates, K)
        if upper
            push!(rows, BoundRow(Zin, [(v, j, 1.0)], b))
        else
            push!(rows, BoundRow(Zin, [(v, j, -1.0)], -b))
        end
    end
    return rows
end
