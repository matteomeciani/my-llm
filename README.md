# my-llm

Four PyTorch notebooks that train character-level language models on TinyStories.

1. [Bigram](01-bigram.ipynb) predicts the next character from the current one.
2. [MLP](02-mlp.ipynb) uses a fixed window of preceding characters.
3. [Transformer](03-transformer.ipynb) uses causal self-attention.
4. [Multi-head attention](04-multihead_attention.ipynb) combines the query, key, and value projections into one linear layer.

Install the dependencies with `pip install jupyter torch datasets matplotlib`, then open a notebook in Jupyter and run its cells in order. The notebooks fetch TinyStories through Hugging Face Datasets.
