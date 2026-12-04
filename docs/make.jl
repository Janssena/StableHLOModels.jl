using Documenter
using StableHLOModels

DocMeta.setdocmeta!(StableHLOModels, :DocTestSetup, :(using StableHLOModels); recursive=true)

makedocs(;
    modules = [StableHLOModels],
    sitename = "StableHLOModels.jl",
    authors = "Janssena",
    format = Documenter.HTML(;
        canonical = "https://janssena.github.io/StableHLOModels.jl",
        edit_link = "main",
        prettyurls = get(ENV, "CI", "false") == "true",
        assets = ["assets/custom.css"],
    ),
    pages = [
        "Home" => "index.md",
        "Python models" => "python.md",
        "Compile time" => "compile_time.md",
        "JIT cache" => "jit_cache.md",
        "Many input sizes" => "buckets.md",
        "Compile store" => "compile_store.md",
        "API reference" => "api.md",
    ],
    warnonly = [:missing_docs],
)

deploydocs(;
    repo = "github.com/Janssena/StableHLOModels.jl.git",
    devbranch = "main",
    push_preview = true,
)
