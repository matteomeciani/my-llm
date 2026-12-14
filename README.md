# my-llm

Six PyTorch notebooks that train language models on TinyStories, from character-level prediction to byte pair encoding (BPE).

1. [Bigram](01-bigram.ipynb) predicts the next character from the current one.
2. [MLP](02-mlp.ipynb) uses a fixed window of preceding characters.
3. [Transformer](03-transformer.ipynb) uses causal self-attention.
4. [Multi-head attention](04-multihead_attention.ipynb) combines the query, key, and value projections into one linear layer.
5. [Custom tokenizer](05-my_tokenizer.ipynb) implements a byte-level BPE tokenizer with JSON save and load support and uses it to train the Transformer.
6. [GPT-2 tokenizer](06-tokenizer.ipynb) trains the multi-head Transformer on tokens from `tiktoken`'s GPT-2 tokenizer.

Run these commands from the repository directory to install dependencies and start JupyterLab.

```bash
python -m pip install -r requirements.txt
# For notebooks 05 and 06
python -m pip install numpy tiktoken
jupyter lab
```

Select a Python kernel from the environment where you installed the dependencies and run the notebook cells in order. The notebooks fetch TinyStories through Hugging Face Datasets.

Notebooks 03–06 use `/scratch/users/mmeciani/my-llm` for training logs and checkpoints. Set these paths to a writable directory for your environment. In notebook 04, point the final cells at the log and checkpoint from your run.

Notebook 05 raises an `AttributeError` after training a fresh tokenizer because `tok.eos` is unset. Loading an existing tokenizer JSON with an `eos` field bypasses that error.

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
