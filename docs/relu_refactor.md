# Refactoring the Diff-ReLU transformer, step by step

This document describes a refactor of the differential ReLU transformer
(`propagate_layer!` for `DiffLayer{ONNXRelu,ONNXRelu,ONNXRelu}` in
`src/Transformers/Diff_Transformers.jl`). The goal is readability of the
soundness-critical parts without losing performance. The same structure is meant
to carry over to the Dense and AddConst transformers afterwards.

Code in this document is a sketch: names and signatures are proposals, not
tested code. The performance claims come from `microbenchmarks/relu_case_table.jl`.

## Contents

0. [Principles](#0-principles)
1. [Conventions](#1-conventions)
2. [Step 1: Bounds and sign classification](#step-1-bounds-and-sign-classification)
3. [Step 2: The relaxation table](#step-2-the-relaxation-table)
4. [Step 3: Choosing a relaxation per row](#step-3-choosing-a-relaxation-per-row)
5. [Step 4: From relaxations to coefficient vectors](#step-4-from-relaxations-to-coefficient-vectors)
6. [Step 5: Allocation](#step-5-allocation)
7. [Step 6: The executor](#step-6-the-executor)
8. [Step 7: The assembled transformer](#step-7-the-assembled-transformer)
9. [Step 8: Tests](#step-8-tests)
10. [Migration order](#migration-order)
11. [Open questions](#open-questions)

---

## 0. Principles

The current transformer mixes four concerns in about 200 lines:

| Concern | Soundness critical? | New home |
|---|---|---|
| The relaxation math (coefficients per case) | **yes** | relaxation table (Step 2) |
| Which relaxation a row uses (phases, fallback flags) | only through preconditions | chooser (Step 3) |
| Generator-block bookkeeping (ids, sizes, indices) | yes, but generic | allocation + executor (Steps 5, 6) |
| Memory (caches, zeroing, views) | yes, but generic | executor (Step 6) |

Rules:

- **Soundness lives in one small table.** Each relaxation is a few lines with a
  written precondition. Everything else either can't affect soundness (the chooser)
  or is generic and shared by every transformer (the executor).
- **No metaprogramming.** A plain broadcast of the scalar table was as fast as a
  macro-generated branchless kernel (2.4 µs vs 3.1 µs at 784 rows); the coefficient
  computation is about 0.05% of the transformer's runtime.
- **Performance is the executor's job.** It's written and tuned once, not in each
  transformer.

## 1. Conventions

Write these at the top of the transformer file:

- **Difference:** `∂ = N₁ − N₂`. The ∂Z input bounds `d = z₁ − z₂`, and the
  ∂Z output bounds `y₁ − y₂` with `yᵢ = ReLU(zᵢ)`. This follows from the docstring
  of `narrower_d_based` (`any_pos: ∂ = diff + relaxed ReLU(z1) − z1`).
- **Sources** a ∂Z output row may depend on:

  | Name | Meaning |
  |---|---|
  | `Zin₁`, `Zin₂` | pre-activation zonotopes of network 1 and 2 (`z₁`, `z₂`) |
  | `Zout₁`, `Zout₂` | ReLU outputs of the single networks (`y₁`, `y₂`), already relaxed |
  | `Zin∂` | input difference zonotope (`d`) |

- **Generator blocks:** each zonotope is a list of generator matrices with
  `generator_ids`. ∂Z shares blocks with Z₁ and Z₂ (same ids), so terms from
  different sources that write to the same id are added up. Only the executor
  (Step 6) deals with this.

## Step 1: Bounds and sign classification

Move the bounds-cache update out of the transformer and return a per-row bounds view.

```julia
struct RowBounds          # scalars for one row
    l₁::Float64; u₁::Float64
    l₂::Float64; u₂::Float64
    ∂l::Float64; ∂u::Float64
end

# Intersects the fresh bounds with the cache; returns (cached, fresh) as ReluBounds,
# a struct of six vectors with a getindex(::ReluBounds, i)::RowBounds.
cached, fresh = update_bounds!(bounds_cache, Zin)
```

Classify each network separately instead of ten combined phases:

```julia
@enum Sign NEG POS ANY

function sign_of(l, u)
    if u <= 0.0
        return NEG
    elseif l >= 0.0
        return POS
    else
        return ANY
    end
end
```

The pair `(sign_of(l₁, u₁), sign_of(l₂, u₂))` replaces `get_selectors`. Rows whose
difference is exactly zero (`∂l == ∂u == 0`) aren't a relaxation case: they get the
`ZERO` relaxation in Step 3 directly.

## Step 2: The relaxation table

Each relaxation says, for one output row:

```
∂y ∈ Zin₁·a + Zout₁·b + Zin₂·c + Zout₂·e + Zin∂·f + [err[1], err[2]]
```

The coefficients are named after their sources, and the error term is an
**interval**, not a generator/bias pair:

```julia
struct Relax
    Zin₁::Float64; Zout₁::Float64
    Zin₂::Float64; Zout₂::Float64
    Zin∂::Float64
    err::Tuple{Float64,Float64}   # ∂y − (linear part) ∈ [err[1], err[2]]
end
Relax(; Zin₁=0.0, Zout₁=0.0, Zin₂=0.0, Zout₂=0.0, Zin∂=0.0, err=(0.0, 0.0)) =
    Relax(Zin₁, Zout₁, Zin₂, Zout₂, Zin∂, err)
```

One function per relaxation, each with its precondition next to it:

```julia
@enum RelaxKind ZERO PASS_DIFF COPY_Y1 COPY_Y2 ONE_SIDED_1 ONE_SIDED_2 DIFF_BASED

α(l, u) = -l / (u - l)              # 1 − λ, with λ = u / (u − l)

"""
Precondition of each relaxation. The chooser may only pick a relaxation whose
precondition holds; this is the entire soundness obligation of the chooser.
"""
function applicable(kind::RelaxKind, r::RowBounds)
    if kind == ZERO            # both dead, or z₁ == z₂
        return (r.u₁ <= 0.0 && r.u₂ <= 0.0) || (r.∂l == 0.0 && r.∂u == 0.0)
    elseif kind == PASS_DIFF   # both active: y₁ − y₂ = z₁ − z₂ = d
        return r.l₁ >= 0.0 && r.l₂ >= 0.0
    elseif kind == COPY_Y1     # network 2 dead: ∂ = y₁
        return r.u₂ <= 0.0
    elseif kind == COPY_Y2     # network 1 dead: ∂ = −y₂
        return r.u₁ <= 0.0
    elseif kind == ONE_SIDED_1 # network 2 active, network 1 unstable
        return r.l₂ >= 0.0 && r.l₁ < 0.0 < r.u₁
    elseif kind == ONE_SIDED_2 # network 1 active, network 2 unstable
        return r.l₁ >= 0.0 && r.l₂ < 0.0 < r.u₂
    elseif kind == DIFF_BASED  # only uses the bounds of d
        return r.∂l < r.∂u
    else
        error("Unknown relaxation kind: $kind")
    end
end

function relax(kind::RelaxKind, r::RowBounds)
    if kind == ZERO
        return Relax()
    elseif kind == PASS_DIFF
        return Relax(Zin∂ = 1.0)
    elseif kind == COPY_Y1
        return Relax(Zout₁ = 1.0)
    elseif kind == COPY_Y2
        return Relax(Zout₂ = -1.0)
    elseif kind == ONE_SIDED_1
        # y₁ − y₂ = ReLU(z₁) − z₁ + d,  ReLU(z₁) − z₁ ∈ −α₁·z₁ + [0, α₁·u₁]
        a = α(r.l₁, r.u₁)
        return Relax(Zin₁ = -a, Zin∂ = 1.0, err = (0.0, a * r.u₁))
    elseif kind == ONE_SIDED_2
        # y₁ − y₂ = z₂ − ReLU(z₂) + d,  z₂ − ReLU(z₂) ∈ α₂·z₂ + [−α₂·u₂, 0]
        a = α(r.l₂, r.u₂)
        return Relax(Zin₂ = a, Zin∂ = 1.0, err = (-a * r.u₂, 0.0))
    elseif kind == DIFF_BASED
        λ = clamp(r.∂u / (r.∂u - r.∂l), 0.0, 1.0)
        ν = λ * max(0.0, -r.∂l)
        return Relax(Zin∂ = λ, err = (ν - max(-r.∂l, r.∂u), ν))
    else
        error("Unknown relaxation kind: $kind")
    end
end
```

Compared with the current code, the error intervals are equivalent:
`[0, α₁u₁] = μ₁ ± μ₁`, `[−α₂u₂, 0] = −μ₂ ± μ₂`, and
`[∂ν − 2∂μ, ∂ν] = (∂ν − ∂μ) ± ∂μ`.

## Step 3: Choosing a relaxation per row

The chooser decides which sound relaxation to use. It contains all of the precision
heuristics and all of the flags, and it **can't break soundness** as long as it only
returns applicable relaxations.

```julia
struct ReluPolicy
    one_sided_fallback::Bool   # was VeryDiff.ONE_SIDED_DIFF_FALLBACK[]
    narrower::Bool             # was VeryDiff.NARROWER_DIFF_FALLBACK[]
end

function default_kind(r::RowBounds)
    if r.∂l == 0.0 && r.∂u == 0.0
        return ZERO
    end
    s = (sign_of(r.l₁, r.u₁), sign_of(r.l₂, r.u₂))
    if s == (NEG, NEG)
        return ZERO
    elseif s == (POS, POS)
        return PASS_DIFF
    elseif s in ((ANY, NEG), (POS, NEG))
        return COPY_Y1
    elseif s in ((NEG, ANY), (NEG, POS))
        return COPY_Y2
    elseif s == (ANY, POS)
        return ONE_SIDED_1
    elseif s == (POS, ANY)
        return ONE_SIDED_2
    else  # (ANY, ANY)
        return DIFF_BASED
    end
end

# Exactly one network unstable: any_neg, neg_any, any_pos, pos_any in the old naming.
# (Not pos_neg/neg_pos, even though they share COPY_Y1/COPY_Y2: the current fallback
# doesn't move those, and init_layer! reserves no columns for them.)
function is_one_sided(r::RowBounds)
    unstable₁ = sign_of(r.l₁, r.u₁) == ANY
    unstable₂ = sign_of(r.l₂, r.u₂) == ANY
    return unstable₁ != unstable₂
end

function choose(policy::ReluPolicy, cached::RowBounds, fresh::RowBounds, row_radius)
    kind = default_kind(cached)
    if is_one_sided(cached) && applicable(DIFF_BASED, cached)
        if policy.narrower
            if row_radius(DIFF_BASED) < row_radius(kind)
                kind = DIFF_BASED
            end
        elseif policy.one_sided_fallback && default_kind(fresh) == DIFF_BASED
            kind = DIFF_BASED
        end
    end
    @debug_assert applicable(kind, cached)
    return kind
end
```

**Generic radius instead of `narrower_d_based`.** Today, `narrower_d_based`
restates the radius of every relaxation by hand. Here the radius of a candidate is
computed from its `Relax` value: combine the coefficient-weighted row `j` of every
source in the shared generator layout, take the 1-norm, and add `(err[2] − err[1]) / 2`.
That handles the cancellation between `Zin∂` and `Zin₁` (`‖g_d − α₁ g_z1‖₁`)
automatically and can never drift out of sync with the table. It requires `Zout₁`
and `Zout₂` to be computed before choosing (Step 7 does that); they don't depend on
the choice.

## Step 4: From relaxations to coefficient vectors

One broadcast turns the choices into a struct of vectors (`StructArrays.jl`,
or six plain vectors kept in the layer cache):

```julia
R = relax.(kinds, rows)                       # StructVector{Relax}
gen  = (getindex.(R.err, 2) .- getindex.(R.err, 1)) ./ 2   # new generator per row
bias = (getindex.(R.err, 2) .+ getindex.(R.err, 1)) ./ 2
```

## Step 5: Allocation

Generator sizes follow from the chosen kinds; nobody computes them by hand:

- ∂Z blocks shared with Z₁/Z₂/Zin∂ get the width of their widest source.
- The owned ∂Z block gets one new column per row with `gen != 0`.

**Allocation contract**, checked in one place:

```julia
@assert count(!=(0.0), gen) <= preallocated_new_columns(ZoutRef)
    "init_layer! reserved too few ∂ columns for the chosen relaxations"
```

That replaces the comments that today connect `init_layer!` (which reserves
`count(any_neg) + count(neg_any)` extra columns under `ONE_SIDED_DIFF_FALLBACK`)
and the transformer.

`get_zonotope!` gets a `zero::Bool` keyword. The ∂Z output is requested with
`zero=false`, because the executor writes every element (Step 6).

## Step 6: The executor

Generic, shared with Dense and AddConst. Input: a tuple of terms
`(coefficient vector, source zonotope)`, the bias and the new-generator coefficients.

```julia
terms = (DiagTerm(R.Zin₁, Zin.Z₁), DiagTerm(R.Zout₁, Zout.Z₁),
         DiagTerm(R.Zin₂, Zin.Z₂), DiagTerm(R.Zout₂, Zout.Z₂),
         DiagTerm(R.Zin∂, Zin.∂Z))
apply_affine!(Zout.∂Z, terms; bias, new_gens = gen)
```

Inside `apply_affine!`:

1. **Resolve blocks:** for each output block, collect the source blocks with the
   same generator id (`intersect_indices`). This is the only place that knows about ids.
2. **Choose a strategy** from the fraction of all-zero rows:
   - **< 50% dead rows → fused:** each output column is written once, in one
     contiguous pass combining all contributing source columns.
   - **≥ 50% dead rows → loop:** `fill!` the output, then for each term add the
     contributions over its active rows only.
3. **Centers:** `c = bias + Σ coeff .* src.c`.
4. **New generators:** row `r` with `gen[r] != 0` gets `gen[r]` in the next free
   column of the owned block.

**Contract:** the executor writes every element of the output, so it never relies
on pre-zeroed memory, and there are no assign-vs-add distinctions.

Measured on the standalone benchmark (784 rows, 1000 generators per block;
timings include the zeroing `get_zonotope!` does today):

| Dead rows | Current | Loop + zeroing | Fused |
|---|---|---|---|
| ~5% | 9.5 ms | 4.7–6.8 ms | **3.1–3.4 ms** |
| ~50% | 7.2–7.7 ms | **3.5 ms** | 2.6–4.7 ms |
| ~96% | 1.9–2.0 ms | **1.0–1.1 ms** | 2.5 ms |

The 50% threshold is from a noisy shared machine; calibrate it on a quiet one.

## Step 7: The assembled transformer

```julia
function propagate_layer!(ZoutRefVec, Ls::DiffLayer{ONNXRelu{S1},ONNXRelu{S2},ONNXRelu{S3}},
                          inputs; bounds_cache, policy::ReluPolicy) where {S1,S2,S3}
    Zin = only(inputs)
    cached, fresh = update_bounds!(bounds_cache, Zin)

    # Single networks first: independent of the ∂ relaxation
    Zout = get_zonotope!(only(ZoutRefVec), output_sizes(Zin, cached); zero_∂ = false)
    propagate_layer!(Zout.Z₁, get_layer1(Ls), Zin.Z₁; lower = cached.l₁, upper = cached.u₁)
    propagate_layer!(Zout.Z₂, get_layer2(Ls), Zin.Z₂; lower = cached.l₂, upper = cached.u₂)

    if VeryDiff.USE_DIFFZONO[]
        kinds = [choose(policy, cached[i], fresh[i], row_radius(Zin, Zout, cached[i], i))
                 for i in eachindex(cached)]
        R = StructVector(relax.(kinds, rows(cached)))
        gen, bias = error_terms(R)
        check_allocation(only(ZoutRefVec), gen)
        apply_affine!(Zout.∂Z, relu_terms(R, Zin, Zout); bias, new_gens = gen)
    end
end
```

The transformer has no transformer-specific math, no index bookkeeping and no flags
left in it.

## Step 8: Tests

1. **Each relaxation is sound under its precondition** (scalar, no zonotopes):
   for random bounds satisfying `applicable(kind, r)`, sample `z₁, z₂` with
   `d = z₁ − z₂` inside the bounds and check
   `relu(z₁) − relu(z₂) − linear_part ∈ [err[1], err[2]]`.
   For `COPY_Y1`/`COPY_Y2`, `y` is a relaxed value: sample it from the single
   ReLU relaxation's interval.
2. **The chooser only picks applicable relaxations:** random bounds, both flags,
   assert `applicable(choose(...), cached)`.
3. **The table covers every case:** `default_kind` returns an applicable kind for
   every sign pair, and `relax` never hits its error branch.
4. **Executor coverage:** fill the output with `NaN`, run, assert no `NaN` remains.
5. **Equivalence with the old transformer** during migration: same inputs, both
   flags off/on, compare ∂Z (the benchmark already does this for the default path).
6. **End-to-end containment:** random concrete inputs through both networks land
   inside the output DiffZonotope.

## Migration order

1. Add the tests from Step 8 (1–3) against the table alone. No production code changes.
2. Add the executor plus its coverage test; use it in the existing ReLU transformer
   (replacing the `updateGenerators*` calls) and check equivalence.
3. Replace `get_selectors` + inline math with chooser + table.
4. Replace `narrower_d_based` with the generic radius.
5. Move sizing into Step 5 and add `zero=false` to `get_zonotope!`.
6. Port Dense and AddConst onto the executor (needs a full-matrix term using
   `mul!(…, 1.0, 1.0)`).

Each step should leave the old and new outputs identical (up to rounding in the
centers) and be benchmarked against `microbenchmarks/relu_case_table.jl`.

## Open questions

- **`DIFF_BASED` precondition:** the docstring of `narrower_d_based` states the
  difference-based relaxation is sound for all one-sided rows. Is `∂l < ∂u` really
  its only precondition, or does it rely on more?
- **Radius before or after `Zout`:** the generic radius needs `Zout₁`/`Zout₂` rows,
  which changes the current order (today the choice happens before the
  single-network propagation). That's harmless if the single-network transformers
  don't depend on the ∂ choice; worth confirming.
- **Dead-row share in real networks:** measure the phase counts on the MNIST
  benchmarks to see which executor strategy dominates in practice.
