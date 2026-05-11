

models = ["qwen3.5:4b", "codegemma:7b", "codegemma:2b", "granite4:tiny-h"] 

# Test out inference
llm = ChatOllama(
    model=models,
    temperature=0,
    # other params...
)
