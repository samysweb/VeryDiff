# Init

include("Init/AddConst.jl")
include("Init/Dense.jl")
include("Init/ReLU.jl")
include("Init/ZeroDense.jl")

# Single Network

include("Common/Init.jl")
include("Single/AddConst.jl")
include("Single/Dense.jl")
include("Single/ReLU.jl")

# Gemini Network

include("Diff/AddConst.jl")
include("Diff/Dense.jl")
include("Diff/ReLU.jl")
include("Diff/ZeroDense.jl")