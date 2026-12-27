# transformer-scratch

From-scratch PyTorch implementation of the encoder-decoder Transformer from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), with training scripts for English → Italian (`config.py`, `it/`) and English → Kannada (`kn/`, using `ai4bharat/indic-bert`).

## Architecture (`model.py`)

- `InputEmbeddings` — token embeddings scaled by `sqrt(d_model)`
- `PositionalEncoding` — sinusoidal positional encodings registered as a non-trainable buffer
- `LayerNormalization` — custom layer norm with learnable `alpha` and `bias`
- `ResidualConnection` — pre-norm residual wrapper with dropout
- `MultiHeadAttentionBlock` — scaled dot-product attention with masking and `w_q`, `w_k`, `w_v`, `w_o` projections
- `FeedForwardBlock` — two-layer ReLU MLP with dropout
- `EncoderBlock` / `Encoder` and `DecoderBlock` / `Decoder`
- `ProjectionLayer` — linear projection to target vocabulary logits
- `Transformer` & `build_transformer` — assembles the full model with Xavier uniform initialization

## Repository layout

| Path | Description |
|---|---|
| `model.py` | Core Transformer modules and `build_transformer` factory |
| `dataset.py` | `BilingualDataset` and causal masking helpers |
| `config.py` | Default EN → IT training configuration |
| `train.py` | Training and validation loop with optional Hugging Face Hub & W&B integration |
| `it/` | English → Italian training variant and saved tokenizers |
| `kn/` | English → Kannada training variant using `ai4bharat/indic-bert` |

## Default configs

| Setup | Config | `d_model` | `seq_len` | `batch_size` | `lr` | `num_epochs` | Tokenizer |
|---|---|---:|---:|---:|---:|---:|---|
| EN → IT | `config.py` | 512 | 350 | 8 | `1e-4` | 20 | Word-level (`tokenizers`) |
| EN → KN | `kn/config_kn.py` | 128 | 128 | 8 | `1e-4` | 3 | `ai4bharat/indic-bert` |

## Run locally

```bash
pip install -r requirements.txt
python train.py
```

Note: `train.py` calls `huggingface_hub.login(token)` for optional checkpoint uploads — supply your Hugging Face token (or disable the login call) before running.

## License

[MIT](LICENSE)
