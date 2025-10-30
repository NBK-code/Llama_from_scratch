# LLaMA 2 Model From Scratch (PyTorch)

This project implements Meta’s **LLaMA 2 model architecture from scratch in PyTorch**, focusing on inference.

LLaMA builds upon the original Transformer architecture introduced in *“Attention Is All You Need” (Vaswani et al., 2017)*, incorporating several key innovations that make it **faster, more memory-efficient, and more stable** during inference:

- **Rotary Positional Embeddings (RoPE)** — a multiplicative positional encoding scheme that allows efficient extrapolation and relative positional awareness.  
- **KV Cache** — stores key and value tensors during generation to avoid redundant computation in autoregressive decoding.  
- **Grouped / Multi-Query Attention (GQA / MQA)** — shares keys and values across attention heads or head groups, significantly reducing memory bandwidth usage.  
- **RMSNorm** — a simplified normalization variant using root-mean-square statistics instead of mean subtraction, improving numerical stability.  
- **SwiGLU Feed-Forward Network** — a gated activation function (`SiLU` × linear) that enhances expressiveness and training efficiency.

This codebase can directly load official **Meta LLaMA 2 weights** (subject to the [LLaMA 2 Community License Agreement](https://ai.meta.com/resources/models-and-libraries/llama-downloads/)) and run inference locally.

---

## References

1. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 — [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)  
2. Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, Meta AI 2023 — [https://arxiv.org/abs/2302.13971](https://arxiv.org/abs/2302.13971)  
3. Touvron et al., *LLaMA 2: Open Foundation and Fine-Tuned Chat Models*, Meta AI 2023 — [https://arxiv.org/abs/2307.09288](https://arxiv.org/abs/2307.09288)  
4. Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021 — [https://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)  
5. Ainslie et al., *GQA: Training Generalized Multi-Query Attention Models for Efficient Inference*, Google Research 2023 — [https://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)  
6. Zhang & Sennrich, *Root Mean Square Layer Normalization*, 2019 — [https://arxiv.org/abs/1910.07467](https://arxiv.org/abs/1910.07467)  
7. Shazeer, *GLU Variants Improve Transformer*, 2020 — [https://arxiv.org/abs/2002.05202](https://arxiv.org/abs/2002.05202)
8. [Umar Jamil's GitHub Llams repository](https://github.com/hkproj/pytorch-llama/tree/main)
---