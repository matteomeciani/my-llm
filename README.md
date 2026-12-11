# my-llm

Four PyTorch notebooks that train character-level language models on TinyStories.

1. [Bigram](01-bigram.ipynb) predicts the next character from the current one.
2. [MLP](02-mlp.ipynb) uses a fixed window of preceding characters.
3. [Transformer](03-transformer.ipynb) uses causal self-attention.
4. [Multi-head attention](04-multihead_attention.ipynb) combines the query, key, and value projections into one linear layer.

From the repository directory, run `python -m pip install -r requirements.txt`. Open a notebook in JupyterLab and run its cells in order. The notebooks fetch TinyStories through Hugging Face Datasets.

## Run JupyterLab on the student cluster

From the repository directory on the cluster, request a GPU and start JupyterLab:

```bash
srun -A dphpc --gpus=5060ti:1 --time=01:00:00 --pty bash -l
source ~/venvs/my-llm/bin/activate
hostname
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

From your computer, open an SSH tunnel. Replace `studgpu-node01` with the hostname printed above if it differs.

```bash
ssh -N -L 8889:studgpu-node01:8888 student_cluster
```

Open `http://localhost:8889` and use the token printed by JupyterLab.
