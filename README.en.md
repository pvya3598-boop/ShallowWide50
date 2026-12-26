# ShallowWide50

[Русская версия](README.md)

ShallowWide50 grew out of our experiments with small language models. We wanted to see whether a regular Transformer could train faster if we made it wider and reduced its depth while keeping the parameter count roughly the same.

In R13 and R14, we trained two models with around 50 million parameters. ShallowWide50 has 6 layers and the Dense50 control has 14. Both saw the same 549,990,400 tokens.

## Architecture

| Setting | ShallowWide50 | Dense50 |
|---|---:|---:|
| Parameters | 49,751,808 | 49,691,136 |
| Layers | 6 | 14 |
| Hidden size | 768 | 512 |
| FFN size | 1920 | 1408 |
| Q/KV heads | 12/6 | 8/4 |
| Training context | 256 | 256 |
| Vocabulary | 16,384 | 16,384 |

Both models use RoPE, RMSNorm, SwiGLU, GQA and tied input/output embeddings. ShallowWide50 is not an MoE. It is a standard decoder-only Transformer with a different depth and width. Residual output weights use depth-scaled initialization.

## R13/R14 results

| Metric | ShallowWide50 | Dense50 |
|---|---:|---:|
| Pretraining throughput, tokens/s | 28,686 | 19,569 |
| Pretraining session duration | 5:21:05 | 7:49:48 |
| Validation PPL | 24.121 | 23.285 |
| Test web PPL | 28.912 | 27.974 |
| Test wiki PPL | 17.500 | 17.031 |
| SFT session duration | 42:31 | 1:03:24 |
| Test PPL after SFT | 9.733 | 9.557 |
| Answer token accuracy after SFT | 53.83% | 54.16% |
| Arithmetic after SFT | 14/115 | 11/115 |

ShallowWide50 trained about 1.47x faster, with a similar 1.49x improvement in SFT session time. Dense50 still had slightly better perplexity. We do not claim that these speedups generalize to other model sizes or hardware. Kaggle allocated T4 x2, but the code uses ordinary `cuda` calls with no DDP or DataParallel. These are measurements from particular runs, not proof of two-GPU scaling.

Both models struggle with simple arithmetic, and similar perplexity does not guarantee similar answers. Plain-text perplexity increased substantially after SFT for both models. The 156/156 synthetic context result should not be read as real dialogue performance.

## Code and reproducibility

`core.py` and `train.py` were recovered from the original R10_CPU_AUDIT notebook. Their SHA-256 digests match the checks inside R13/R14. `notebooks/` contains the unmodified Kaggle notebook downloads, with their original outputs. Use the R13/R14 notebooks for those runs, rather than running the older `train.py` as a standalone R13 script.

Quick integrity check: `python verify_originals.py`.

The original runs require R10_CPU_AUDIT outputs, data prepared by R13_01, the original tokenizer and, for SFT, outputs from R13_03 and the corresponding pretraining run. The notebooks check formats and hashes. The archive does not contain the raw corpora, weights or tokenizer file, so it is not a self-contained reproduction.

Pretraining data: FineWeb2-HQ (800,000,338 tokens), Russian Wikipedia (200,000,798 tokens). SFT: ru_turbo_alpaca, ru_turbo_saiga, OpenAssistant/oasst1 and local synthetic tasks. The text datasets are not redistributed here; their terms need separate review.

See [PROVENANCE.md](PROVENANCE.md) for source details and verification limits. No new training was run during recovery.
