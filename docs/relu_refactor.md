# Refactoring the Diff-ReLU transformer, step by step

This document describes a refactor of the ReLU transformers: the differential one
(`propagate_layer!` for `DiffLayer{ONNXRelu,ONNXRelu,ONNXRelu}` in
`src/Transformers/Diff_Transformers.jl`) and the single-network one
(`src/Transformers/Single_Transformers.jl`). The goals are:

- readability of the soundness-critical parts without losing performance,
- a structure in which the soundness-critical parts can be exported to Isabelle
  and proven sound there.

The same structure is meant to carry over to the Dense and AddConst transformers
and to other activation functions afterwards.

Code in this document is a sketch: names and signatures are proposals, not
tested code. The performance claims come from `microbenchmarks/relu_case_table.jl`.

## Contents

0. [Principles](#0-principles)
1. [Conventions](#1-conventions)
2. [Step 1: Bounds](#step-1-bounds)
3. [Step 2: The relaxation tables](#step-2-the-relaxation-tables)
4. [Step 3: Choosing a relaxation per row](#step-3-choosing-a-relaxation-per-row)
5. [Step 4: From relaxations to coefficient vectors](#step-4-from-relaxations-to-coefficient-vectors)
6. [Step 5: Allocation](#step-5-allocation)
7. [Step 6: The executor](#step-6-the-executor)
8. [Step 7: The assembled transformers](#step-7-the-assembled-transformers)
9. [Step 8: Export to Isabelle](#step-8-export-to-isabelle)
10. [Step 9: Tests](#step-9-tests)
11. [Migration order](#migration-order)
12. [Open questions](#open-questions)

---

## 0. Principles

The current diff transformer mixes four concerns in about 200 lines:

| Concern | Soundness critical? | New home |
|---|---|---|
| The relaxation math (coefficients per case) | **yes** | relaxation tables (Step 2), proven in Isabelle (Step 8) |
| Which relaxation a row uses (phases, fallback flags) | no, as long as it only picks applicable relaxations | chooser (Step 3) |
| Generator-block bookkeeping (ids, sizes, indices) | yes, but generic | allocation + executor (Steps 5, 6) |
| Memory (caches, zeroing, views) | yes, but generic | executor (Step 6) |

Rules:

- **Soundness lives in small tables.** Each relaxation is a few lines with a
  precondition (`applicable`). Everything else either can't affect soundness (the
  chooser) or is generic and shared by every transformer (the executor).
- **Metaprogramming only to record, never to transform.** The `@relaxation_table`
  macro (Step 8) stores the syntax tree of a table for the Isabelle export and
  returns the definitions unchanged. Nothing at runtime is generated. A plain
  broadcast of the scalar table is fast enough: 2.4 µs at 784 rows, about 0.05% of
  the transformer's runtime.
- **Performance is the executor's job.** It's written and tuned once, not in each
  transformer.

## 1. Conventions

Write these at the top of the transformer file:

- **Difference:** `∂ = N₁ − N₂`. The ∂Z input bounds `d = z₁ − z₂`, and the
  ∂Z output bounds `y₁ − y₂` with `yᵢ = σ(zᵢ)` for the activation function `σ`.
  This follows from the docstring of `narrower_d_based`
  (`any_pos: ∂ = diff + relaxed ReLU(z1) − z1`).
- **Sources** a ∂Z output row may depend on:

  | Name | Meaning |
  |---|---|
  | `Zin₁`, `Zin₂` | pre-activation zonotopes of network 1 and 2 (`z₁`, `z₂`) |
  | `Zout₁`, `Zout₂` | activation outputs of the single networks (`y₁`, `y₂`), already relaxed |
  | `Zin∂` | input difference zonotope (`d`) |

- **Slopes:** use `λ` for the slope of a relaxation everywhere. Today, `α` means
  `u/(u−l)` in `Single_Transformers.jl` and `−l/(u−l) = 1 − λ` in
  `Diff_Transformers.jl`; that name goes away.
- **Generator blocks:** each zonotope is a list of generator matrices with
  `generator_ids`. ∂Z shares blocks with Z₁ and Z₂ (same ids), so terms from
  different sources that write to the same id are added up. Only the executor
  (Step 6) deals with this.

## Step 1: Bounds

Move the bounds-cache update out of the transformer and return per-row bounds.

```julia
struct RowBounds          # scalars for one row
    l₁::Float64; u₁::Float64
    l₂::Float64; u₂::Float64
    ∂l::Float64; ∂u::Float64
end

# Intersects the fresh bounds with the cache; returns (cached, fresh), each a struct
# of six vectors with getindex(::ReluBounds, i)::RowBounds.
cached, fresh = update_bounds!(bounds_cache, Zin)
```

There is no separate phase classification any more: `get_selectors` and its ten
bit vectors are replaced by evaluating `applicable` (Step 3).

## Step 2: The relaxation tables

### Shared result types

A relaxation is described by the coefficients of a linear part and an error
**interval**. These types are shared by all activation functions: which sources a
row can depend on doesn't depend on the activation.

```julia
# Single network:   y ∈ Zin · z + [err[1], err[2]]
struct Relax1
    Zin::Float64
    err::Tuple{Float64,Float64}
end

# Differential row: ∂y ∈ Zin₁·z₁ + Zout₁·y₁ + Zin₂·z₂ + Zout₂·y₂ + Zin∂·d + [err[1], err[2]]
struct Relax
    Zin₁::Float64; Zout₁::Float64
    Zin₂::Float64; Zout₂::Float64
    Zin∂::Float64
    err::Tuple{Float64,Float64}
end
Relax(; Zin₁=0.0, Zout₁=0.0, Zin₂=0.0, Zout₂=0.0, Zin∂=0.0, err=(0.0, 0.0)) =
    Relax(Zin₁, Zout₁, Zin₂, Zout₂, Zin∂, err)
```

### The ReLU table

One table per activation function, in its own file (`src/Relaxations/ReLU.jl`),
wrapped in `@relaxation_table` (Step 8). It contains the activation function itself,
the relaxation kinds, `applicable` and `relax`, for both the single-network and the
differential case:

```julia
@relaxation_table ReLU begin

    activation(x) = max(0.0, x)

    # ---------------------------------------------------------------- single network
    @enum Relu1Kind DEAD ACTIVE CROSSING

    function applicable(kind::Relu1Kind, l, u)
        if kind == DEAD
            return u <= 0.0
        elseif kind == ACTIVE
            return l >= 0.0
        elseif kind == CROSSING
            return l < 0.0 && 0.0 < u
        end
    end

    function relax(kind::Relu1Kind, l, u)
        if kind == DEAD
            return Relax1(0.0, (0.0, 0.0))
        elseif kind == ACTIVE
            return Relax1(1.0, (0.0, 0.0))
        elseif kind == CROSSING
            # triangle relaxation: σ(z) − λz is 0 at z = 0 and −λl = (1−λ)u at both ends
            λ = u / (u - l)
            return Relax1(λ, (0.0, -λ * l))
        end
    end

    # ---------------------------------------------------------------- differential
    @enum ReluDiffKind ZERO PASS_DIFF COPY_Y1 COPY_Y2 ONE_SIDED_1 ONE_SIDED_2 DIFF_BASED

    function applicable(kind::ReluDiffKind, r::RowBounds)
        if kind == ZERO            # both dead, or z₁ == z₂
            return (r.u₁ <= 0.0 && r.u₂ <= 0.0) || (r.∂l == 0.0 && r.∂u == 0.0)
        elseif kind == PASS_DIFF   # both active: y₁ − y₂ = z₁ − z₂ = d
            return r.l₁ >= 0.0 && r.l₂ >= 0.0
        elseif kind == COPY_Y1     # network 2 dead: ∂ = y₁
            return r.u₂ <= 0.0
        elseif kind == COPY_Y2     # network 1 dead: ∂ = −y₂
            return r.u₁ <= 0.0
        elseif kind == ONE_SIDED_1 # network 2 active, network 1 unstable
            return r.l₂ >= 0.0 && r.l₁ < 0.0 && 0.0 < r.u₁
        elseif kind == ONE_SIDED_2 # network 1 active, network 2 unstable
            return r.l₁ >= 0.0 && r.l₂ < 0.0 && 0.0 < r.u₂
        elseif kind == DIFF_BASED  # only uses the bounds of d
            return r.∂l <= r.∂u
        end
    end

    function relax(kind::ReluDiffKind, r::RowBounds)
        if kind == ZERO
            return Relax()
        elseif kind == PASS_DIFF
            return Relax(Zin∂ = 1.0)
        elseif kind == COPY_Y1
            return Relax(Zout₁ = 1.0)
        elseif kind == COPY_Y2
            return Relax(Zout₂ = -1.0)
        elseif kind == ONE_SIDED_1
            # y₁ − y₂ = σ(z₁) − z₁ + d,  σ(z₁) − z₁ ∈ −(1−λ₁)·z₁ + [0, (1−λ₁)·u₁]
            a = -r.l₁ / (r.u₁ - r.l₁)
            return Relax(Zin₁ = -a, Zin∂ = 1.0, err = (0.0, a * r.u₁))
        elseif kind == ONE_SIDED_2
            # y₁ − y₂ = z₂ − σ(z₂) + d,  z₂ − σ(z₂) ∈ (1−λ₂)·z₂ + [−(1−λ₂)·u₂, 0]
            a = -r.l₂ / (r.u₂ - r.l₂)
            return Relax(Zin₂ = a, Zin∂ = 1.0, err = (-a * r.u₂, 0.0))
        elseif kind == DIFF_BASED
            λ = diff_slope(r.∂l, r.∂u)
            ν = λ * max(0.0, -r.∂l)
            return Relax(Zin∂ = λ, err = (ν - max(-r.∂l, r.∂u), ν))
        end
    end

    # Slope of the difference-based relaxation. For ∂l == ∂u (d is constant) it is
    # what clamp(±Inf, 0, 1) gives in the current code: 1 for d > 0, 0 for d ≤ 0.
    function diff_slope(∂l, ∂u)
        if ∂l == ∂u
            if ∂u > 0.0
                return 1.0
            else
                return 0.0
            end
        else
            return clamp(∂u / (∂u - ∂l), 0.0, 1.0)
        end
    end
end
```

Notes:

- Every `if` chain dispatches on the kind and covers every enum value; the export
  checks that (Step 8). No `else error(...)` branch is needed.
- The error intervals are equivalent to the current code:
  `[0, α₁u₁] = μ₁ ± μ₁`, `[−α₂u₂, 0] = −μ₂ ± μ₂`,
  `[∂ν − 2∂μ, ∂ν] = (∂ν − ∂μ) ± ∂μ`, and for the single network `[0, −λl] = μ ± μ`.
- **Constant difference (`∂l == ∂u`).** The current code divides by zero there and
  relies on `clamp(±Inf, 0, 1)`. `diff_slope` makes that explicit (λ = 1 for
  `d > 0`, λ = 0 otherwise), so the result is unchanged and no division by zero
  happens. By hand: for `d = c > 0` this gives `∂y ∈ c + [−c, 0] = [0, c]`, for
  `c < 0` it gives `[c, 0]`, both sound. With the precondition `∂l ≤ ∂u`,
  `DIFF_BASED` applies to every row with consistent bounds, which makes totality
  trivial.
- **The activation function is part of the table.** Concrete network evaluation
  (e.g. checking counterexamples) must call exactly this `activation`, otherwise the
  proof is about a function that never runs.

## Step 3: Choosing a relaxation per row

The chooser is **untrusted**: it gets the set of applicable relaxations for a row,
picks one of them, and contains all precision heuristics and all flags. It can't
break soundness, because the set it chooses from is computed by the trusted
`applicable`, and its result is checked against that set.

```julia
struct ReluPolicy
    preference::Vector{ReluDiffKind}   # default order, first applicable wins
    one_sided_fallback::Bool           # was VeryDiff.ONE_SIDED_DIFF_FALLBACK[]
    narrower::Bool                     # was VeryDiff.NARROWER_DIFF_FALLBACK[]
end

const DEFAULT_PREFERENCE = [ZERO, PASS_DIFF, COPY_Y1, COPY_Y2,
                            ONE_SIDED_1, ONE_SIDED_2, DIFF_BASED]

function choose(policy::ReluPolicy, cached::RowBounds, fresh::RowBounds, radius)
    allowed = filter(k -> applicable(k, cached), policy.preference)
    kind = select(policy, allowed, cached, fresh, radius)
    @assert kind in allowed
    return kind
end

function select(policy, allowed, cached, fresh, radius)
    kind = first(allowed)
    if is_one_sided(cached) && DIFF_BASED in allowed
        if policy.narrower
            if radius(DIFF_BASED) < radius(kind)
                kind = DIFF_BASED
            end
        elseif policy.one_sided_fallback && both_unstable(fresh)
            kind = DIFF_BASED
        end
    end
    return kind
end

# Exactly one network unstable: any_neg, neg_any, any_pos, pos_any in the old naming.
# (Not pos_neg/neg_pos: the current fallback doesn't move those, and init_layer!
# reserves no columns for them.)
is_one_sided(r)  = unstable(r.l₁, r.u₁) != unstable(r.l₂, r.u₂)
both_unstable(r) = unstable(r.l₁, r.u₁) && unstable(r.l₂, r.u₂)
unstable(l, u)   = l < 0.0 && 0.0 < u
```

With `DEFAULT_PREFERENCE`, "first applicable" reproduces today's phase mapping.
The only exceptions are degenerate rows where several relaxations apply (e.g.
`l₂ = u₂ = 0`); either choice is sound.

**Cost.** `filter` allocates a vector per row: 43 µs per layer at 784 rows, about
0.5–1% of the ∂Z update. That's acceptable, but avoidable:

> **Bitmask idea.** Evaluate `applicable` for every kind and store the result as a
> `UInt8` bitmask per row (7 kinds fit). `select` receives the mask, and the check
> `kind in allowed` becomes a single bit test. Measured at 3.9 µs per layer with
> no allocations (first-applicable-in-order without the full set: 5.3 µs; today's
> branch-free classification: 0.7 µs).

**Generic radius instead of `narrower_d_based`.** Today, `narrower_d_based`
restates the radius of every relaxation by hand. Here the radius of a candidate is
computed from its `Relax` value: combine the coefficient-weighted row `j` of every
source in the shared generator layout, take the 1-norm, and add `(err[2] − err[1]) / 2`.
That handles the cancellation between `Zin∂` and `Zin₁` (`‖g_d − α₁ g_z1‖₁`)
automatically and can never drift out of sync with the table. It requires `Zout₁`
and `Zout₂` to be computed before choosing (Step 7 does that); they don't depend on
the choice. This is the only expensive part of choosing (O(generators) per one-sided
row), and it already exists today.

The single-network transformer uses the same pattern, with only `DEAD`, `ACTIVE`,
`CROSSING` and no flags.

## Step 4: From relaxations to coefficient vectors

One broadcast turns the choices into a struct of vectors (`StructArrays.jl`,
or plain vectors kept in the layer cache):

```julia
R = relax.(kinds, rows)                                    # StructVector{Relax}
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
and the transformer. `select` must respect this budget; it's a resource constraint,
not a soundness one.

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

## Step 7: The assembled transformers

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

The single-network transformer becomes: choose `Relu1Kind` per row, `relax`, then
the executor with a single term `DiagTerm(R.Zin, Zin)`. The `NEW_HEURISTIC`
influence update moves next to the executor; it only feeds later heuristics and
isn't soundness-relevant.

Neither transformer has any transformer-specific math, index bookkeeping or flags
left in it.

## Step 8: Export to Isabelle

### What is proven

The export generates, per activation function:

- an Isabelle `datatype` for each kind enum,
- the definitions of `activation`, `applicable` and `relax`.

There is **no** extracted `choose`: the chooser is untrusted and only ever returns an
applicable kind (Step 3). The per-table lemmas are:

```isabelle
lemma relu1_sound: "relu1_applicable K l u ⟹ sound1 relu_activation (relu1_relax K l u) l u"
lemma relu1_total: "l ≤ u ⟹ ∃K. relu1_applicable K l u"

lemma relu_diff_sound: "relu_diff_applicable K b ⟹ sound relu_activation (relu_diff_relax K b) b"
lemma relu_diff_total: "dl b ≤ du b ⟹ ∃K. relu_diff_applicable K b"   (* DIFF_BASED *)
```

Together with the runtime check in `choose`, this gives: **for every row, whatever
the bounds, the relaxation used is sound.** Totality isn't needed for soundness, but
without it the theorem would hold vacuously for bounds where no relaxation applies.

### Marking tables: `@relaxation_table`

The macro records the syntax tree of a table under its name and returns the block
unchanged, so the exported code is exactly the code that runs, and there is no
runtime cost:

```julia
const RELAXATION_TABLES = Dict{Symbol,Expr}()

macro relaxation_table(name, block)
    RELAXATION_TABLES[name] = block
    return esc(block)
end
```

A table block may only contain: `@enum` declarations, `activation`, `applicable`,
`relax`, helper functions, comments and docstrings. Julia's dispatch on the kind
enum (`Relu1Kind`, `ReluDiffKind`, later `Sigmoid1Kind`, …) lets every table use the
same function names. Isabelle names are prefixed by the kind:
`ReluDiffKind` → `relu_diff_applicable`, `relu_diff_relax`; helper functions get the
table prefix (`relu_…`).

### Files

| File | Written by | Contents |
|---|---|---|
| `Relaxation_Types.thy` | generated, from `fieldnames(Relax)`, `fieldnames(Relax1)`, `fieldnames(RowBounds)` | records, `zero_relax` |
| `Relaxation_Core.thy` | hand | `sdiv`, `clamp`, `in_bounds`, `sound`, `sound1` |
| `ReLU_Generated.thy` | generated, from `RELAXATION_TABLES[:ReLU]` | datatypes, `relu_activation`, `relu1_*`, `relu_diff_*` |
| `ReLU_Proofs.thy` | hand | the four lemmas above |

The generated files are checked into the repository. CI regenerates them and fails
on any difference, and builds the proofs. If a table changes, its proofs break
instead of something being silently assumed.

### The hand-written core

```isabelle
theory Relaxation_Core imports Relaxation_Types begin

definition sdiv :: "real ⇒ real ⇒ real" where
  "sdiv x y = (if y = 0 then undefined x else x / y)"

definition clamp :: "real ⇒ real ⇒ real ⇒ real" where
  "clamp x lo hi = min hi (max lo x)"

definition in_bounds :: "row_bounds ⇒ real ⇒ real ⇒ bool" where
  "in_bounds b z1 z2 ≡ l1 b ≤ z1 ∧ z1 ≤ u1 b ∧ l2 b ≤ z2 ∧ z2 ≤ u2 b
                     ∧ dl b ≤ z1 - z2 ∧ z1 - z2 ≤ du b"

definition sound1 :: "(real ⇒ real) ⇒ relax1 ⇒ real ⇒ real ⇒ bool" where
  "sound1 σ R l u ≡ ∀z. l ≤ z ∧ z ≤ u ⟶
     (let r = σ z - r1_Zin R * z in fst (r1_err R) ≤ r ∧ r ≤ snd (r1_err R))"

definition sound :: "(real ⇒ real) ⇒ relax ⇒ row_bounds ⇒ bool" where
  "sound σ R b ≡ ∀z1 z2. in_bounds b z1 z2 ⟶
     (let r = σ z1 - σ z2 - (Zin1 R * z1 + Zout1 R * σ z1 + Zin2 R * z2
                             + Zout2 R * σ z2 + Zind R * (z1 - z2))
      in fst (err R) ≤ r ∧ r ≤ snd (err R))"
end
```

- **`sdiv` with `undefined x`:** a proof can't use anything about the value of
  `undefined x`, so a relaxation whose denominator can be zero under its
  precondition generally can't be proven sound. Plain `undefined` would be one fixed
  constant, which would allow proving e.g. `sdiv 1 0 = sdiv 2 0`.
- **`Zout` as `σ z`:** the ∂ row reuses the generators of `Zout₁`, so at the noise
  point where `Zout₁` equals `σ(z₁)`, its term in the ∂ row has exactly that value.
  That argument belongs to the generic zonotope lemma below, not to the tables.

### Translation

A plain Julia script (`tools/isabelle_export.jl`) walks the recorded syntax trees.
It accepts only the constructs below and fails on everything else:

| Julia | Isabelle |
|---|---|
| `@enum K A B C` | `datatype k = A \| B \| C` |
| `if kind == A … elseif kind == B …` (top level of `applicable`/`relax`) | one equation per kind: `"relu_diff_relax A b = …"`; every enum value must be covered |
| `r.l₁`, `r.∂l` | `l1 b`, `dl b` |
| `a = e; rest` | `let a = e in rest` |
| nested `if c … else … end`, both branches ending in `return` | `(if c then … else …)` |
| `+ - *`, unary `-`, `< <= == >= >`, `&& \|\| !` | the same operators, ∧ ∨ ¬ |
| `/` | `sdiv` |
| `max`, `min`, `clamp`, `activation`, helper functions | functions of the same name (prefixed) |
| `Relax(Zin₁ = x, err = (a, b))` | `zero_relax⦇Zin1 := x, err := (a, b)⦈` |
| `Relax1(x, (a, b))` | `⦇r1_Zin = x, r1_err = (a, b)⦈` |
| Float literals | exact rationals of their Float64 value |
| anything else, including macro calls such as `@inbounds` | translation error |

Details the translator must get right:

- **Fully parenthesized output.** Operator precedence differs between Julia and
  Isabelle (e.g. unary minus); emitting every subterm in parentheses avoids that
  whole class of bugs.
- **Identifiers.** Subscripts and `∂` are renamed by a fixed, documented map
  (`l₁` → `l1`, `Zin∂` → `Zind`, `∂l` → `dl`); names reserved in Isabelle
  (`λ`, …) are renamed (`lam`).
- **Defaults of the keyword constructor.** The translator checks that
  `Relax(; …)` really defaults every field to 0, because `zero_relax⦇…⦈` assumes it.
- **`&&` / `||`** short-circuit in Julia, but the tables are pure, so ∧ / ∨ is
  equivalent.

Example of generated output, for the single-network table:

```isabelle
definition relu_activation :: "real ⇒ real" where
  "relu_activation x = max 0 x"

datatype relu1_kind = DEAD | ACTIVE | CROSSING

fun relu1_applicable :: "relu1_kind ⇒ real ⇒ real ⇒ bool" where
  "relu1_applicable DEAD l u = (u ≤ 0)"
| "relu1_applicable ACTIVE l u = (l ≥ 0)"
| "relu1_applicable CROSSING l u = ((l < 0) ∧ (0 < u))"

fun relu1_relax :: "relu1_kind ⇒ real ⇒ real ⇒ relax1" where
  "relu1_relax DEAD l u = ⦇r1_Zin = 0, r1_err = (0, 0)⦈"
| "relu1_relax ACTIVE l u = ⦇r1_Zin = 1, r1_err = (0, 0)⦈"
| "relu1_relax CROSSING l u =
     (let lam = sdiv u (u - l) in ⦇r1_Zin = lam, r1_err = (0, ((- lam) * l))⦈)"
```

### What the proofs do not cover

- **Floating-point rounding.** The proofs are over the reals. NaN and Inf don't
  exist there; the theorem assumes finite bounds.
- **Cancelling undefined terms.** If an `undefined` term cancels out (e.g. `a − a`
  with `a = sdiv 1 0`), the proof goes through with value 0, while Julia computes
  `Inf − Inf = NaN`. Unlikely in tables like these; accepted as a known gap.
- **The generic zonotope lemma:** if every concrete point satisfies the per-row
  relaxation, the zonotope built from it (shared noise symbols, a fresh generator
  for the error interval) contains the result. It also needs the new generators of
  Z₁, Z₂ and ∂Z to be distinct noise symbols. Proven once by hand, not extracted.
- **The executor and allocation:** that the coefficients from `relax` are applied
  correctly. Covered by tests (Step 9).
- **The chooser:** only through the runtime check `kind in allowed`.
- **Redundant guards in the current single-network code** (`clamp` on the slope,
  `0.5·max(−λl, 0, (1−λ)u)`, `abs(γ)`) are identities over the reals and are
  dropped from the table. If they protect against rounding, that has to be
  documented next to the formula, since the proof doesn't cover it.

## Step 9: Tests

### Runtime

1. **Each relaxation is sound under its precondition** (scalar, no zonotopes):
   for random bounds satisfying `applicable(kind, r)`, sample `z₁, z₂` with
   `d = z₁ − z₂` inside the bounds and check
   `σ(z₁) − σ(z₂) − linear_part ∈ [err[1], err[2]]`. Same for the single table.
   These run without Isabelle and catch most mistakes before a proof is attempted.
2. **The chooser only returns applicable relaxations:** random bounds, all flag
   combinations; the `@assert` in `choose` must never fire.
3. **Executor coverage:** fill the output with `NaN`, run, assert no `NaN` remains.
4. **Equivalence with the old transformer** during migration: same inputs, both
   flags off/on, compare ∂Z (the benchmark already does this for the default path).
   Expect differences only in degenerate rows where several relaxations apply and
   the preference order breaks the tie differently (e.g. `l₂ = u₂ = 0`).
5. **End-to-end containment:** random concrete inputs through both networks land
   inside the output DiffZonotope.

### Translation

1. **Golden files:** one small Julia snippet per whitelisted construct, checked
   against the expected Isabelle text.
2. **Rejection tests:** every construct not on the whitelist must fail, including
   macros (`@inbounds`), loops, mutation, a missing enum branch, and a keyword
   constructor with non-zero defaults.
3. **Differential tests:** export the generated functions with Isabelle's code
   generator (exact rational reals) to SML or Haskell, evaluate them on random
   bounds, and compare with Julia:
   - inputs generated as Float64 and converted exactly to rationals,
   - biased toward boundaries (0, `l = u`, `∂l = ∂u`) so every branch is hit,
   - `applicable` compared exactly (it only compares against 0),
   - `relax` compared with a small relative tolerance,
   - inputs where Julia divides by zero: the code generator can't evaluate
     `undefined`, so these only check that Julia produces a non-finite value.
4. **Drift check in CI:** regenerate, compare with the checked-in theories, build
   the proofs.

Isabelle isn't reachable from the cloud environment used so far, so the
differential tests and the proof build need a local machine or CI.

## Migration order

1. Add the runtime tests 1–2 against the tables alone. No production code changes.
2. Add the executor plus its coverage test; use it in the existing ReLU transformer
   (replacing the `updateGenerators*` calls) and check equivalence.
3. Replace `get_selectors` + inline math with chooser + tables (diff and single).
4. Replace `narrower_d_based` with the generic radius.
5. Move sizing into Step 5 and add `zero=false` to `get_zonotope!`.
6. Add `@relaxation_table`, the translator and its golden/rejection tests.
7. Write `Relaxation_Core.thy` and the ReLU proofs; add the differential tests and
   the CI drift check.
8. Port Dense and AddConst onto the executor (needs a full-matrix term using
   `mul!(…, 1.0, 1.0)`).

Each of the steps 2–5 should leave the old and new outputs identical (up to
rounding in the centers and the tie-breaking in degenerate rows) and be benchmarked against
`microbenchmarks/relu_case_table.jl`.

## Open questions

- **`DIFF_BASED` precondition:** the docstring of `narrower_d_based` states the
  difference-based relaxation is sound for all one-sided rows. Is `∂l < ∂u` really
  its only precondition, including the constant-difference case? The Isabelle
  proof will settle this.
- **Radius before or after `Zout`:** the generic radius needs `Zout₁`/`Zout₂` rows,
  which changes the current order (today the choice happens before the
  single-network propagation). Harmless if the single-network transformers don't
  depend on the ∂ choice; worth confirming.
- **Rounding guards** in the single-network ReLU: intentional or not (see Step 8)?
- **Dead-row share in real networks:** measure on the MNIST benchmarks to see which
  executor strategy dominates in practice.
