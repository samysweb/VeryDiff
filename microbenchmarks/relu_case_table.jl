# Standalone comparison: current ReLU ∂Z update vs. case-table + branchless kernel + executor.
# Only the ∂Z part of the diff-ReLU transformer is benchmarked (the Z₁/Z₂ single-network
# propagation and bounds caching are identical in both and excluded).
using BenchmarkTools, Random, StructArrays

const DIM = 784
const NUM_GENS = 1000
Random.seed!(42)

# ---------------------------------------------------------------- shared math (copied)
range_(l, u) = u - l
α(l, u)   = -l / range_(l, u)
∂λ(l, u)  = clamp(u / range_(l, u), 0.0, 1.0)
μ(l, u)   = 0.5 * α(l, u) * u
∂μ(l, u)  = 0.5 * max(-l, u)
∂ν(l, u)  = ∂λ(l, u) * max(0.0, -l)

# ---------------------------------------------------------------- current implementation (copied)
macro simd_bool_expr(N, expr)
    idx = gensym(:i)
    rewrite(e) = e isa Symbol ? :($e[$idx]) :
                 e isa Expr ? Expr(e.head, e.args[1], map(rewrite, e.args[2:end])...) : e
    loop_expr = rewrite(expr)
    res = gensym(:res)
    esc(quote
        local $res = BitVector(undef, $N)
        @inbounds @simd for $idx = 1:$N
            $res[$idx] = $loop_expr
        end
        $res
    end)
end

function get_selectors(lower₁, upper₁, lower₂, upper₂, ∂lower, ∂upper)
    dim = length(lower₁)
    zero_diff = @simd_bool_expr dim ((∂upper == 0.0) & (∂lower == 0.0))
    check = copy(zero_diff)
    upper₁_leq0 = @simd_bool_expr dim (upper₁ <= 0.0)
    lower₁_geq0 = @simd_bool_expr dim (lower₁ >= 0.0)
    upper₂_leq0 = @simd_bool_expr dim (upper₂ <= 0.0)
    lower₂_geq0 = @simd_bool_expr dim (lower₂ >= 0.0)
    neg_neg = @simd_bool_expr dim ((upper₁_leq0) .& (upper₂_leq0) .& .!check); check .|= neg_neg
    neg_pos = @simd_bool_expr dim ((upper₁_leq0) .& (lower₂_geq0) .& .!check); check .|= neg_pos
    pos_neg = @simd_bool_expr dim ((lower₁_geq0) .& (upper₂_leq0) .& .!check); check .|= pos_neg
    pos_pos = @simd_bool_expr dim ((lower₁_geq0) .& (lower₂_geq0) .& .!check); check .|= pos_pos
    any_neg = @simd_bool_expr dim ((.!lower₁_geq0) .& (.!upper₁_leq0) .& (upper₂_leq0) .& .!check); check .|= any_neg
    neg_any = @simd_bool_expr dim ((upper₁_leq0) .& (.!lower₂_geq0) .& (.!upper₂_leq0) .& .!check); check .|= neg_any
    any_pos = @simd_bool_expr dim ((.!lower₁_geq0) .& (.!upper₁_leq0) .& (lower₂_geq0) .& .!check); check .|= any_pos
    pos_any = @simd_bool_expr dim ((lower₁_geq0) .& (.!lower₂_geq0) .& (.!upper₂_leq0) .& .!check); check .|= pos_any
    any_any = @simd_bool_expr dim ((.!lower₁_geq0) .& (.!upper₁_leq0) .& (.!lower₂_geq0) .& (.!upper₂_leq0) .& .!check); check .|= any_any
    @assert all(check)
    return (zero_diff, neg_neg, neg_pos, pos_neg, pos_pos, any_neg, neg_any, any_pos, pos_any, any_any)
end

macro generatorUpdateLoop(op, outGs, indices, inGs, rows, factor=:(nothing))
    colVar = gensym(:cols)
    assigned_expr = :(@view $(esc(inGs))[i][$(esc(rows)), 1:$colVar])
    if factor !== :(nothing)
        assigned_expr = :($(esc(factor)) .* $assigned_expr)
    end
    op_symbol = op isa QuoteNode ? op.value : op
    return quote
        @inbounds for (i, idx) in enumerate($(esc(indices)))
            $colVar = size($(esc(inGs))[i], 2)
            $(Expr(op_symbol, :($(esc(outGs))[idx][$(esc(rows)), 1:$colVar]), assigned_expr))
        end
    end
end
updateGenerators!(o, ix, g, rows)       = @generatorUpdateLoop(:(.=), o, ix, g, rows)
updateGeneratorsMul!(o, ix, g, m, rows) = @generatorUpdateLoop(:(.=), o, ix, g, rows, m)
updateGeneratorsAdd!(o, ix, g, rows)    = @generatorUpdateLoop(:(.+=), o, ix, g, rows)

# Mirrors the `if VeryDiff.USE_DIFFZONO[]` block of the diff-ReLU transformer.
function relu_current!(out, inp, b)
    (; l₁, u₁, l₂, u₂, ∂l, ∂u) = b
    (zero_diff, neg_neg, neg_pos, pos_neg, pos_pos, any_neg, neg_any, any_pos, pos_any, any_any) =
        get_selectors(l₁, u₁, l₂, u₂, ∂l, ∂u)
    dim = length(any_neg)
    â₁_pos = @simd_bool_expr dim (any_neg | pos_neg)
    a₁_pos = any_pos
    â₂_pos = @simd_bool_expr dim (neg_any | neg_pos)
    a₂_pos = pos_any
    ∂a_pos_∂λ = any_any
    ∂a_pos_1 = @simd_bool_expr dim (any_pos | pos_any)
    ∂a_pos_1_assign = pos_pos

    out.c .= 0.0
    selector = @simd_bool_expr dim (neg_neg | zero_diff)
    for g in out.Gs
        g[selector, :] .= 0.0
    end
    cur_α₁ = .-α.((@view l₁[a₁_pos]), (@view u₁[a₁_pos]))
    updateGeneratorsMul!(out.Gs, inp.pre₁, inp.Zin₁.Gs, cur_α₁, a₁_pos)
    out.c[a₁_pos] .= cur_α₁ .* (@view inp.Zin₁.c[a₁_pos])
    updateGenerators!(out.Gs, inp.post₁, inp.Zout₁.Gs, â₁_pos)
    out.c[â₁_pos] .= (@view inp.Zout₁.c[â₁_pos])
    cur_α₂ = α.((@view l₂[a₂_pos]), (@view u₂[a₂_pos]))
    updateGeneratorsMul!(out.Gs, inp.pre₂, inp.Zin₂.Gs, cur_α₂, a₂_pos)
    out.c[a₂_pos] .= cur_α₂ .* (@view inp.Zin₂.c[a₂_pos])
    updateGeneratorsMul!(out.Gs, inp.post₂, inp.Zout₂.Gs, -1.0, â₂_pos)
    out.c[â₂_pos] .= .-(@view inp.Zout₂.c[â₂_pos])
    updateGeneratorsAdd!(out.Gs, inp.∂pre, inp.Zin∂.Gs, ∂a_pos_1)
    out.c[∂a_pos_1] .+= (@view inp.Zin∂.c[∂a_pos_1])
    updateGenerators!(out.Gs, inp.∂pre, inp.Zin∂.Gs, ∂a_pos_1_assign)
    out.c[∂a_pos_1_assign] .= (@view inp.Zin∂.c[∂a_pos_1_assign])
    cur_∂λ = ∂λ.((@view ∂l[any_any]), (@view ∂u[any_any]))
    updateGeneratorsMul!(out.Gs, inp.∂pre, inp.Zin∂.Gs, cur_∂λ, ∂a_pos_∂λ)
    out.c[∂a_pos_∂λ] .= cur_∂λ .* (@view inp.Zin∂.c[∂a_pos_∂λ])

    c_pos = findall(@simd_bool_expr dim (any_any | any_pos | pos_any))
    A = out.Gs[inp.owned]
    @inbounds for i in 1:length(c_pos)
        row = c_pos[i]
        col = inp.∂old_gen + i
        if any_any[row]
            A[row, col] = ∂μ(∂l[row], ∂u[row])
        elseif any_pos[row]
            A[row, col] = μ(l₁[row], u₁[row])
        else
            A[row, col] = μ(l₂[row], u₂[row])
        end
    end
    out.c .+= ifelse.(any_any, ∂ν.(∂l, ∂u) .- ∂μ.(∂l, ∂u),
                ifelse.(any_pos, μ.(l₁, u₁),
                    ifelse.(pos_any, .-μ.(l₂, u₂), 0.0)))
    return out
end

# ---------------------------------------------------------------- proposed implementation
@enum Phase::UInt8 ZERO_DIFF NEG_NEG NEG_POS POS_NEG POS_POS ANY_NEG NEG_ANY ANY_POS POS_ANY ANY_ANY

# Same priority order as get_selectors; one fused, branch-free loop.
function classify_phases!(ph::Vector{Phase}, b)
    (; l₁, u₁, l₂, u₂, ∂l, ∂u) = b
    @inbounds @simd for i in eachindex(ph)
        n₁ = u₁[i] <= 0.0; p₁ = l₁[i] >= 0.0; a₁ = !n₁ & !p₁
        n₂ = u₂[i] <= 0.0; p₂ = l₂[i] >= 0.0; a₂ = !n₂ & !p₂
        code = ifelse((∂u[i] == 0.0) & (∂l[i] == 0.0), ZERO_DIFF,
               ifelse(n₁ & n₂, NEG_NEG, ifelse(n₁ & p₂, NEG_POS, ifelse(p₁ & n₂, POS_NEG,
               ifelse(p₁ & p₂, POS_POS, ifelse(a₁ & n₂, ANY_NEG, ifelse(n₁ & a₂, NEG_ANY,
               ifelse(a₁ & p₂, ANY_POS, ifelse(p₁ & a₂, POS_ANY, ANY_ANY)))))))))
        ph[i] = code
    end
    return ph
end

struct RowCoeffs
    x₁::Float64; y₁::Float64; x₂::Float64; y₂::Float64; ∂x::Float64
    gen::Float64; bias::Float64
end
RowCoeffs(; x₁=0., y₁=0., x₂=0., y₂=0., ∂x=0., gen=0., bias=0.) = RowCoeffs(x₁, y₁, x₂, y₂, ∂x, gen, bias)

# ---- @branchless: also emits <name>_branchless with the if/elseif chain turned into ifelse
strip_block(e) = (e isa Expr && e.head == :block) ? only(filter(x -> !(x isa LineNumberNode), e.args)) : e
function returned_value(blk)
    v = strip_block(blk)
    return (v isa Expr && v.head == :return) ? v.args[1] : v
end
is_error_branch(e) = e isa Expr && e.head == :block && (v = strip_block(e); v isa Expr && v.head == :call && v.args[1] == :error)
no_shortcircuit(ex) = (ex isa Expr && ex.head in (:||, :&&)) ?
    Expr(:call, ex.head == :|| ? :| : :&, map(no_shortcircuit, ex.args)...) : ex
function to_ifelse(ex)
    cond = no_shortcircuit(strip_block(ex.args[1]))
    val = returned_value(ex.args[2])
    if length(ex.args) == 2 || is_error_branch(ex.args[3])
        return val
    end
    rest = ex.args[3]
    rest_val = rest.head == :elseif ? to_ifelse(rest) : returned_value(rest)
    return :(ifelse($cond, $val, $rest_val))
end
macro branchless(fdef)
    sig, body = fdef.args
    chain = only(filter(e -> e isa Expr && e.head == :if, body.args))
    fast_sig = copy(sig)
    fast_sig.args[1] = Symbol(sig.args[1], :_branchless)
    ref  = Expr(:function, sig, body)
    fast = Expr(:function, fast_sig, Expr(:block, to_ifelse(chain)))
    esc(Expr(:block, :(@inline $ref), :(@inline $fast)))
end

# ---- the case table
@branchless function relu_diff_row(p::Phase, l₁, u₁, l₂, u₂, ∂l, ∂u)
    if p == NEG_NEG || p == ZERO_DIFF
        return RowCoeffs()
    elseif p == ANY_NEG || p == POS_NEG
        return RowCoeffs(y₁ = 1.0)
    elseif p == NEG_ANY || p == NEG_POS
        return RowCoeffs(y₂ = -1.0)
    elseif p == POS_POS
        return RowCoeffs(∂x = 1.0)
    elseif p == ANY_POS
        return RowCoeffs(x₁ = -α(l₁, u₁), ∂x = 1.0, gen = μ(l₁, u₁), bias = μ(l₁, u₁))
    elseif p == POS_ANY
        return RowCoeffs(x₂ = α(l₂, u₂), ∂x = 1.0, gen = μ(l₂, u₂), bias = -μ(l₂, u₂))
    elseif p == ANY_ANY
        return RowCoeffs(∂x = ∂λ(∂l, ∂u), gen = ∂μ(∂l, ∂u), bias = ∂ν(∂l, ∂u) - ∂μ(∂l, ∂u))
    else
        error("Unhandled ReLU phase: $p")
    end
end

function relu_diff_coeffs!(C::StructVector{RowCoeffs}, ph::Vector{Phase}, b)
    (; l₁, u₁, l₂, u₂, ∂l, ∂u) = b
    @inbounds @simd for i in eachindex(ph)
        C[i] = relu_diff_row_branchless(ph[i], l₁[i], u₁[i], l₂[i], u₂[i], ∂l[i], ∂u[i])
    end
    return C
end

# ---- generic executor (output assumed zeroed by get_zonotope!)
struct DiagTerm{S}
    coeff::Vector{Float64}
    src::S
    idx::Vector{Int}      # output block index for each source block
end

function add_term!(out, t::DiagTerm)
    rows = t.coeff .!= 0.0
    any(rows) || return
    cr = t.coeff[rows]
    @inbounds for (j, i) in enumerate(t.idx)
        G = t.src.Gs[j]
        cols = size(G, 2)
        @views out.Gs[i][rows, 1:cols] .+= cr .* G[rows, :]
    end
    @views out.c[rows] .+= cr .* t.src.c[rows]
end

# Loop variant: gathers row indices once, then plain column-major loops (no temporaries).
function add_term_loop!(out, t::DiagTerm)
    rowidx = findall(!=(0.0), t.coeff)
    isempty(rowidx) && return
    coeff = t.coeff
    @inbounds for (j, i) in enumerate(t.idx)
        G = t.src.Gs[j]; O = out.Gs[i]
        for col in 1:size(G, 2)
            @simd for r in rowidx
                O[r, col] += coeff[r] * G[r, col]
            end
        end
    end
    @inbounds for r in rowidx
        out.c[r] += coeff[r] * t.src.c[r]
    end
end

function add_new_generators!(out, gen::Vector{Float64}, owned::Int, first_col::Int)
    A = out.Gs[owned]
    col = first_col
    @inbounds for row in eachindex(gen)
        if gen[row] != 0.0
            A[row, col] = gen[row]
            col += 1
        end
    end
end

function apply_affine!(out, terms::Tuple, gen, bias, owned, first_col; loop=false)
    out.c .+= bias
    loop ? foreach(t -> add_term_loop!(out, t), terms) : foreach(t -> add_term!(out, t), terms)
    add_new_generators!(out, gen, owned, first_col)
    return out
end

# ---- fused dense executor: every output column is written exactly once (no prior zeroing needed).
# Per column, all contributing source columns are combined while the output column stays in L1.
function fused_block!(O::Matrix{Float64}, contribs::Vector{Tuple{Vector{Float64},Matrix{Float64}}})
    n = size(O, 1)
    @inbounds for col in 1:size(O, 2)
        written = false
        for (c, G) in contribs
            col > size(G, 2) && continue
            if written
                @simd for r in 1:n
                    O[r, col] += c[r] * G[r, col]
                end
            else
                @simd for r in 1:n
                    O[r, col] = c[r] * G[r, col]
                end
                written = true
            end
        end
        if !written
            @simd for r in 1:n
                O[r, col] = 0.0
            end
        end
    end
    return O
end

function apply_affine_fused!(out, terms::Tuple, gen, bias, owned, first_col)
    for i in eachindex(out.Gs)
        contribs = Tuple{Vector{Float64},Matrix{Float64}}[]
        for t in terms, (j, ii) in enumerate(t.idx)
            ii == i && push!(contribs, (t.coeff, t.src.Gs[j]))
        end
        fused_block!(out.Gs[i], contribs)
    end
    out.c .= bias
    for t in terms
        out.c .+= t.coeff .* t.src.c
    end
    add_new_generators!(out, gen, owned, first_col)
    return out
end

# ---- hybrid executor: fused over the block's active rows only, plus zeroing of its dead rows.
# Every element is still written exactly once, so no prior zeroing is needed.
function hybrid_block!(O::Matrix{Float64}, contribs::Vector{Tuple{Vector{Float64},Matrix{Float64}}},
                       active::Vector{Int}, dead::Vector{Int})
    n = size(O, 1)
    @inbounds for col in 1:size(O, 2)
        written = false
        for (c, G) in contribs
            col > size(G, 2) && continue
            if written
                @simd for r in active
                    O[r, col] += c[r] * G[r, col]
                end
            else
                @simd for r in active
                    O[r, col] = c[r] * G[r, col]
                end
                written = true
            end
        end
        if written
            @simd for r in dead
                O[r, col] = 0.0
            end
        else
            @simd for r in 1:n
                O[r, col] = 0.0
            end
        end
    end
    return O
end

function apply_affine_hybrid!(out, terms::Tuple, gen, bias, owned, first_col)
    n = length(out.c)
    for i in eachindex(out.Gs)
        contribs = Tuple{Vector{Float64},Matrix{Float64}}[]
        for t in terms, (j, ii) in enumerate(t.idx)
            ii == i && push!(contribs, (t.coeff, t.src.Gs[j]))
        end
        mask = falses(n)
        for (c, _) in contribs
            mask .|= c .!= 0.0
        end
        hybrid_block!(out.Gs[i], contribs, findall(mask), findall(!, mask))
    end
    out.c .= bias
    for t in terms
        out.c .+= t.coeff .* t.src.c
    end
    add_new_generators!(out, gen, owned, first_col)
    return out
end

function relu_hybrid!(out, inp, b, ph::Vector{Phase}, C::StructVector{RowCoeffs})
    classify_phases!(ph, b)
    relu_diff_coeffs!(C, ph, b)
    apply_affine_hybrid!(out, relu_terms(C, inp), C.gen, C.bias, inp.owned, inp.∂old_gen + 1)
end

relu_terms(C, inp) = (DiagTerm(C.x₁, inp.Zin₁, inp.pre₁),
                      DiagTerm(C.y₁, inp.Zout₁, inp.post₁),
                      DiagTerm(C.x₂, inp.Zin₂, inp.pre₂),
                      DiagTerm(C.y₂, inp.Zout₂, inp.post₂),
                      DiagTerm(C.∂x, inp.Zin∂, inp.∂pre))

function relu_proposed!(out, inp, b, ph::Vector{Phase}, C::StructVector{RowCoeffs}; loop=false)
    classify_phases!(ph, b)
    relu_diff_coeffs!(C, ph, b)
    apply_affine!(out, relu_terms(C, inp), C.gen, C.bias, inp.owned, inp.∂old_gen + 1; loop)
end

function relu_fused!(out, inp, b, ph::Vector{Phase}, C::StructVector{RowCoeffs})
    classify_phases!(ph, b)
    relu_diff_coeffs!(C, ph, b)
    apply_affine_fused!(out, relu_terms(C, inp), C.gen, C.bias, inp.owned, inp.∂old_gen + 1)
end

# ---------------------------------------------------------------- setup
struct Z
    Gs::Vector{Matrix{Float64}}
    c::Vector{Float64}
end

# stable_neg: fraction of rows forced to NEG_NEG (dead in both networks)
function make_bounds(dim; stable_neg=0.0)
    l₁ = randn(dim); u₁ = l₁ .+ abs.(randn(dim))
    l₂ = randn(dim); u₂ = l₂ .+ abs.(randn(dim))
    dead = rand(dim) .< stable_neg
    dead[1:10] .= false
    u₁[dead] .= .-abs.(randn(count(dead))); l₁[dead] .= u₁[dead] .- abs.(randn(count(dead)))
    u₂[dead] .= .-abs.(randn(count(dead))); l₂[dead] .= u₂[dead] .- abs.(randn(count(dead)))
    ∂l = randn(dim); ∂u = ∂l .+ abs.(randn(dim))
    ∂l[1:10] .= 0.0; ∂u[1:10] .= 0.0          # a few zero_diff rows
    return (; l₁, u₁, l₂, u₂, ∂l, ∂u)
end

function make_inputs(dim, ng, b)
    new₁ = count((b.l₁ .< 0) .& (b.u₁ .> 0))
    new₂ = count((b.l₂ .< 0) .& (b.u₂ .> 0))
    Zin₁ = Z([randn(dim, ng)], randn(dim))
    Zin₂ = Z([randn(dim, ng)], randn(dim))
    Zout₁ = Z([randn(dim, ng + new₁)], randn(dim))   # result of single-network ReLU
    Zout₂ = Z([randn(dim, ng + new₂)], randn(dim))
    Zin∂ = Z([randn(dim, ng), randn(dim, ng), randn(dim, ng)], randn(dim))
    ∂new = count(((b.l₁ .< 0) .& (b.u₁ .> 0)) .| ((b.l₂ .< 0) .& (b.u₂ .> 0)) .&
                 .!((b.∂l .== 0) .& (b.∂u .== 0)))   # any_any | any_pos | pos_any (upper bound)
    out_widths = [ng + new₁, ng + new₂, ng + ∂new]  # ∂Z blocks: id(Z₁), id(Z₂), owned
    return (; Zin₁, Zin₂, Zout₁, Zout₂, Zin∂,
              pre₁=[1], post₁=[1], pre₂=[2], post₂=[2], ∂pre=[1, 2, 3],
              owned=3, ∂old_gen=ng, out_widths)
end

fresh_out(inp, dim) = Z([zeros(dim, w) for w in inp.out_widths], zeros(dim))   # as get_zonotope!
garbage_out(inp, dim) = Z([fill(NaN, dim, w) for w in inp.out_widths], fill(NaN, dim))
function zero_out!(o)   # what get_zonotope! does on every call
    foreach(g -> fill!(g, 0.0), o.Gs)
    fill!(o.c, 0.0)
    return o
end

# ---------------------------------------------------------------- run
const B = make_bounds(DIM)
const INP = make_inputs(DIM, NUM_GENS, B)

function check_equal()
    o1 = relu_current!(fresh_out(INP, DIM), INP, B)
    o2 = relu_proposed!(fresh_out(INP, DIM), INP, B, Vector{Phase}(undef, DIM),
                        StructVector{RowCoeffs}(undef, DIM))
    o3 = relu_proposed!(fresh_out(INP, DIM), INP, B, Vector{Phase}(undef, DIM),
                        StructVector{RowCoeffs}(undef, DIM); loop=true)
    println("loop executor Gs max diff: ", maximum(maximum(abs.(g1 .- g2)) for (g1, g2) in zip(o1.Gs, o3.Gs)))
    # fused executor starts from NaN garbage: any element it fails to write shows up as NaN
    o4 = relu_fused!(garbage_out(INP, DIM), INP, B, Vector{Phase}(undef, DIM),
                     StructVector{RowCoeffs}(undef, DIM))
    println("fused executor (from NaN output) Gs max diff: ",
            maximum(maximum(abs.(g1 .- g2)) for (g1, g2) in zip(o1.Gs, o4.Gs)),
            ", c max diff: ", maximum(abs.(o1.c .- o4.c)))
    # reference (branchy) table vs. branchless kernel
    ph = classify_phases!(Vector{Phase}(undef, DIM), B)
    ref = relu_diff_row.(ph, B.l₁, B.u₁, B.l₂, B.u₂, B.∂l, B.∂u)
    fast = relu_diff_row_branchless.(ph, B.l₁, B.u₁, B.l₂, B.u₂, B.∂l, B.∂u)
    sel = get_selectors(B.l₁, B.u₁, B.l₂, B.u₂, B.∂l, B.∂u)
    phase_ok = all(sel[Int(p) + 1][i] for (i, p) in enumerate(ph))
    println("phases match get_selectors: ", phase_ok)
    println("reference table == branchless: ", ref == fast)
    println("output c max diff:  ", maximum(abs.(o1.c .- o2.c)))
    println("output Gs max diff: ", maximum(maximum(abs.(g1 .- g2)) for (g1, g2) in zip(o1.Gs, o2.Gs)))
    println("phase counts: ", Dict(p => count(==(p), ph) for p in instances(Phase)))
end

function bench()
    ph = Vector{Phase}(undef, DIM)
    C = StructVector{RowCoeffs}(undef, DIM)
    println("\n-- full ∂Z update (output zeroing excluded, as done by get_zonotope! in both)")
    for _ in 1:2
    print("current:  "); @btime relu_current!(o, $INP, $B) setup=(o = fresh_out($INP, DIM)) evals=1
    print("proposed (broadcast executor): "); @btime relu_proposed!(o, $INP, $B, $ph, $C) setup=(o = fresh_out($INP, DIM)) evals=1
    print("proposed (loop executor):      "); @btime relu_proposed!(o, $INP, $B, $ph, $C; loop=true) setup=(o = fresh_out($INP, DIM)) evals=1
    end

    println("\n-- full ∂Z update INCLUDING the zeroing get_zonotope! does (fused needs none)")
    for _ in 1:2
    print("current + zeroing:        "); @btime relu_current!(zero_out!(o), $INP, $B) setup=(o = garbage_out($INP, DIM)) evals=1
    print("loop executor + zeroing:  "); @btime relu_proposed!(zero_out!(o), $INP, $B, $ph, $C; loop=true) setup=(o = garbage_out($INP, DIM)) evals=1
    print("fused executor:           "); @btime relu_fused!(o, $INP, $B, $ph, $C) setup=(o = garbage_out($INP, DIM)) evals=1
    end

    println("\n-- coefficient/selector part only")
    print("current get_selectors:            "); @btime get_selectors($B.l₁, $B.u₁, $B.l₂, $B.u₂, $B.∂l, $B.∂u)
    print("proposed classify + coeff kernel: "); @btime relu_diff_coeffs!($C, classify_phases!($ph, $B), $B)
    print("  branchy reference broadcast:    "); @btime relu_diff_row.($ph, $B.l₁, $B.u₁, $B.l₂, $B.u₂, $B.∂l, $B.∂u)
    nothing
end

function sweep_stable(; fracs=(0.0, 0.25, 0.5, 0.75, 0.9, 0.97))
    println("\n-- sweep over fraction of NEG_NEG rows (times include zeroing where needed; min of samples)")
    println(rpad("NEG_NEG", 9), rpad("current+zero", 14), rpad("loop+zero", 12), rpad("loop(no zero)", 15), rpad("fused", 10), rpad("hybrid", 10), "fused/hybrid == current")
    for f in fracs
        b = make_bounds(DIM; stable_neg=f)
        inp = make_inputs(DIM, NUM_GENS, b)
        ph = Vector{Phase}(undef, DIM); C = StructVector{RowCoeffs}(undef, DIM)
        ref = relu_current!(fresh_out(inp, DIM), inp, b)
        fu = relu_fused!(garbage_out(inp, DIM), inp, b, ph, C)
        hy = relu_hybrid!(garbage_out(inp, DIM), inp, b, ph, C)
        same(o) = all(g1 == g2 for (g1, g2) in zip(ref.Gs, o.Gs)) && maximum(abs.(ref.c .- o.c)) < 1e-12
        ok = same(fu) && same(hy)
        t_cur  = @belapsed relu_current!(zero_out!(o), $inp, $b) setup=(o = garbage_out($inp, DIM)) evals=1
        t_loop = @belapsed relu_proposed!(zero_out!(o), $inp, $b, $ph, $C; loop=true) setup=(o = garbage_out($inp, DIM)) evals=1
        t_lnz  = @belapsed relu_proposed!(o, $inp, $b, $ph, $C; loop=true) setup=(o = fresh_out($inp, DIM)) evals=1
        t_fus  = @belapsed relu_fused!(o, $inp, $b, $ph, $C) setup=(o = garbage_out($inp, DIM)) evals=1
        t_hyb  = @belapsed relu_hybrid!(o, $inp, $b, $ph, $C) setup=(o = garbage_out($inp, DIM)) evals=1
        ms(t) = rpad(string(round(t * 1e3; digits=2), " ms"), 12)
        frac = round(count(==(NEG_NEG), classify_phases!(ph, b)) / DIM; digits=2)
        println(rpad(string(frac), 9), rpad(ms(t_cur), 14), rpad(ms(t_loop), 12), rpad(ms(t_lnz), 15), rpad(ms(t_fus), 10), rpad(ms(t_hyb), 10), ok)
    end
end

check_equal()
bench()
sweep_stable()

# Usage: needs BenchmarkTools and StructArrays (standalone, does not load VeryDiff):
#   julia -O3 --project=<env with BenchmarkTools+StructArrays> microbenchmarks/relu_case_table.jl
#
# Results (shared 4-core container, DIM=784, NUM_GENS=1000, two runs each; timings noisy ±30%):
# -- full ∂Z update (output zeroing excluded)
# current:                         8.2 / 8.6 ms   (177 allocations: 4.52 MiB)
# proposed (broadcast executor):   8.7 / 9.9 ms   (203 allocations: 14.05 MiB)
# proposed (loop executor):        3.8 / 6.2 ms   (26 allocations: 8.51 KiB)
# -- full ∂Z update INCLUDING the zeroing get_zonotope! does (fused executor needs none)
# current + zeroing:              10.5 / 10.2 ms  (177 allocations: 4.52 MiB)
# loop executor + zeroing:         6.9 / 7.1 ms   (26 allocations: 8.51 KiB)
# fused executor:                  4.1 / 4.8 ms   (6 allocations: 576 bytes)
# -- coefficient/selector part only
# current get_selectors:              19.8 μs (45 allocations: 2.81 KiB)
# proposed classify + coeff kernel:    3.1 μs (0 allocations: 0 bytes)
#   branchy reference broadcast:       2.3 μs (3 allocations: 42.95 KiB)
# All variants produce identical ∂Z (fused checked starting from a NaN-filled output).
#
# Sweep over the fraction of NEG_NEG rows (min times; zeroing included where the variant needs it).
# NOTE: on the shared container, repeated runs varied up to ~2x (fused: 2.5–5 ms at any fraction),
# so only the trends are reliable. Rerun on a quiet machine before deciding.
# NEG_NEG  current+zero  loop+zero   loop(no zero)  fused
# 0.06     9.92 ms       7.06 ms     6.08 ms        4.79 ms
# 0.27     8.81 ms       4.35 ms     2.92 ms        2.75 ms
# 0.51     7.53 ms       3.38 ms     2.35 ms        2.85 ms
# 0.78     5.22 ms       2.47 ms     1.62 ms        2.67 ms
# 0.9      3.26 ms       1.52 ms     0.73 ms        2.52 ms
# 0.96     1.97 ms       1.07 ms     0.31 ms        2.48 ms
#
# Sweep incl. hybrid executor (fused over active rows + zeroing of dead rows), two runs (forward/reverse):
# NEG_NEG  current+zero  loop+zero   loop(no zero)  fused          hybrid
# ~0.05    9.5 ms        4.7–6.8 ms  3.3–5.1 ms     3.1–3.4 ms     4.7–7.1 ms
# ~0.30    9.1–9.6 ms    4.6–5.6 ms  2.9–5.2 ms     3.3–3.8 ms     4.9–6.8 ms
# 0.51     7.2–7.7 ms    3.5 ms      2.4 ms         2.6–4.7 ms     4.6–6.4 ms
# 0.78     5.0–5.3 ms    2.5–2.6 ms  1.6 ms         2.6 ms         3.3–3.8 ms
# 0.90     2.8–3.3 ms    1.4–1.5 ms  0.6–0.7 ms     2.4–2.5 ms     2.6 ms
# 0.96     1.9–2.0 ms    1.0–1.1 ms  0.2–0.3 ms     2.5 ms         1.6–1.8 ms
# Conclusion: hybrid loses everywhere (indexed active-row passes are slower than contiguous ones;
# indexed dead-row zeroing costs about as much as a memset). Best: fused below ~50% dead rows,
# loop executor + fill! above. "loop(no zero)" is only a lower bound (assumes pre-zeroed output).
