# GenesisBlock v3/v3.1 & Total Memory v8

**Decoupling Computation and Memory at 22K Parameters**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25693022.svg)](https://doi.org/10.5281/zenodo.25693022)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danasur579-spec/genesis-v3-micro-lm/blob/main/notebooks/genesis_v31_hardcore_total_memory.ipynb)
[![Paper](https://img.shields.io/badge/Paper-PDF-111111?style=flat)](paper/genesis_v3_micro_lm_research_paper.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555?style=flat)](LICENSE)

An empirical study of architectural separation between a compact neural processor (`21.4K–22.5K` parameters, `≈ 85–90 KB` in `float32`) and a large non-parametric external memory at the byte level (`V = 256`, `O(1)` streaming inference).

---

## Architecture

- **Byte-Level Streaming Core (`V = 256`):** Tied `float32` input–output embeddings, 4-byte causal depthwise convolutions, Value Residual Learning (VRL), and SwiGLU FFN.
- **Dual-Hemisphere Linear Recurrence:**
  - *Left hemisphere:* Stateful Gated Delta Rule with unit-$L_2$ keys supporting damped Householder reflections ($\beta \in (1, 2)$) via exact chunkwise parallel WY training.
  - *Right hemisphere:* Stateful Signed `minGRU` computed with a Hillis–Steele parallel associative prefix scan.
- **Looped Depth & Anti-Collapse Floor (`v3.1`):** 4 weight-tied iterations (`micro_24k_loop4`, `22,495` params) with per-loop offsets and a slow-head decay floor ($\lambda_{\min} = 0.94$, $T_{1/2} \ge 11.2\text{B}$) preventing horizon collapse.
- **Total Memory v8:** Entropy-gated ($H_t \ge \tau$) NumPy-vectorized hierarchical Engram index (`3–12` bytes, `7.13M` contexts, `13.87M` transitions in `175.7 MB` CPU RAM) paired with a `4 KB` episodic Online RAM.

---

## Results (TinyStories)

| Benchmark | Metric | Run 1 (`v3 + v7`, 21.4K) | Run 2 (`v3.1 + v8`, 22.5K) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Compression** | `zlib-9` baseline (BPB ↓) | `2.5182` | `2.4103` | Lossless reference |
| | Val BPB — Core Only (↓) | `1.5227` | `1.5264` | $D = 32$ capacity plateau |
| | Val BPB — Core + LTM + RAM (↓) | `1.4562` | **`1.0790`** | Byte PPL `2.11` |
| **Episodic Recall** | Needle-in-a-Haystack — Core (BPB ↓) | `5.040` | `6.205` | Unseen names (`~200B`) |
| | Needle-in-a-Haystack — +Memory (BPB ↓) | `3.795` | **`1.553`** | `+4.652` BPB gain |
| **Grammar & Logic** | BLiMP-Lite — Core Only (↑) | `80.0%` | **`86.7%`** | Subject–Verb `40% → 80%` |
| | BLiMP-Lite — Core + LTM (↑) | `76.7%` | **`93.3%`** | `4/6` categories at `100%` |
| **State Tracking** | Byte Parity XOR `L=16 / 32` OOD (↑) | `100.0% / 100.0%` | **`99.9% / 99.5%`** | vs. `59.4–70.5%` positive-only |
| | Byte MQAR `6 pairs + noise` (↑) | `66.1%` | **`95.6%`** | Random baseline `10.0%` |

![Comprehensive Benchmark Progression (Run 1 vs. Run 2)](assets/figure4_benchmark_progression.png)

![Emergent Mechanistic Specialization in GenesisBlock v3.1](assets/figure5_mechanistic_specialization.png)

---

## Repository Structure

```text
├── paper/
│   └── genesis_v3_micro_lm_research_paper.pdf     # 11-page technical report
├── notebooks/
│   └── genesis_v31_hardcore_total_memory.ipynb    # Full Run 2 training & benchmark suite
├── assets/                                        # High-resolution English figures (Figs. 2–5)
├── CITATION.cff                                   # Citation & Zenodo metadata
├── requirements.txt                               # Minimal Python dependencies
└── LICENSE                                        # MIT License
```

---

## Reproduction

### Google Colab (recommended)

Open [`genesis_v31_hardcore_total_memory.ipynb`](https://colab.research.google.com/github/danasur579-spec/genesis-v3-micro-lm/blob/main/notebooks/genesis_v31_hardcore_total_memory.ipynb) on a T4 or L4 GPU runtime (`~4–7 min` end-to-end) and uncomment the `pip install` line in the first code cell if `datasets` is not preinstalled.

### Local

```bash
pip install -r requirements.txt
jupyter notebook notebooks/genesis_v31_hardcore_total_memory.ipynb
```

*Trained on `roneneldan/TinyStories` streamed via Hugging Face `datasets` (automatically falls back to TinyShakespeare or clean synthetic stories offline).*

---

## Citation

```bibtex
@misc{sur2026genesisblock,
  author       = {Sur, Daniil},
  title        = {Decoupling Computation and Memory at 22K Parameters: An Empirical Study of Looped Dual-Hemisphere Linear Recurrence (GenesisBlock v3/v3.1) with External Engram Memory},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0.1},
  doi          = {10.5281/zenodo.25693022},
  url          = {https://doi.org/10.5281/zenodo.25693022}
}
```

---

## License

Released under the [MIT License](LICENSE).
