# qsa_cute integrated performance

This measurement used the prior QSA API with BF16 output, FP32 output and LSE.

GPU: NVIDIA B300 SXM6 AC. Baseline: FlashInfer cuDNN backend from clean checkout `36dde4a4146e408fdae9f1c945eb4f3763c2324f`, shared with the candidate. Reference commit for the official fixtures: `c15d50bcb39317db9d71ad658131693b67b24183`; this revision was not separately timed. Cold L2, CUPTI full GPU activity span, CUDA graphs, median of seven samples; three dry-run iterations. Compilation and input/reference generation are excluded. All GPU work launched by the API is included; CPU dispatch is excluded.

Five eager warmups precede three dry-run graph replays per sample. Seven paired sample rounds alternate baseline/candidate order within every case, and the executed order is saved with the raw timings. Both sides reuse the same fixed tensors under cold-L2 flushing.

All 26 cases passed. Geometric mean speedup: **3.653523x**; faster: 26/26; range 2.325000x to 10.065956x. Speedup is baseline latency / candidate latency.

| Case | FlashInfer us | Candidate us | Speedup |
|---|---:|---:|---:|
| bitmap_3+5+9_h12_s0.0625 | 9.247 | 3.617 | 2.556539x |
| bitmap_3+5+9_h24_s0.0625 | 8.992 | 3.840 | 2.341667x |
| bitmap_3+5+9_h12_s0 | 8.992 | 3.648 | 2.464912x |
| bitmap_3+5+9_h24_s0 | 8.928 | 3.840 | 2.325000x |
| bitmap_3+5+9_h12_s-0.1 | 9.056 | 3.616 | 2.504425x |
| bitmap_3+5+9_h24_s-0.1 | 8.991 | 3.776 | 2.381091x |
| bitmap_65+129_h12_s0.0625 | 17.632 | 7.008 | 2.515982x |
| bitmap_65+129_h24_s0.0625 | 21.504 | 7.808 | 2.754098x |
| bitmap_65+129_h12_s0 | 17.375 | 7.200 | 2.413194x |
| bitmap_65+129_h24_s0 | 21.120 | 7.840 | 2.693878x |
| bitmap_65+129_h12_s-0.1 | 17.025 | 7.231 | 2.354446x |
| bitmap_65+129_h24_s-0.1 | 20.992 | 7.937 | 2.644828x |
| bitmap_255+257_h12_s0.0625 | 29.408 | 9.888 | 2.974110x |
| bitmap_255+257_h24_s0.0625 | 46.753 | 11.328 | 4.127207x |
| bitmap_255+257_h12_s0 | 29.600 | 9.856 | 3.003247x |
| bitmap_255+257_h24_s0 | 46.368 | 11.328 | 4.093220x |
| bitmap_255+257_h12_s-0.1 | 29.792 | 10.080 | 2.955556x |
| bitmap_255+257_h24_s-0.1 | 46.465 | 11.424 | 4.067314x |
| bitmap_255+258_h12_s0.0625 | 99.200 | 9.855 | 10.065956x |
| bitmap_255+258_h24_s0.0625 | 102.880 | 11.552 | 8.905817x |
| bitmap_255+258_h12_s0 | 99.231 | 10.112 | 9.813192x |
| bitmap_255+258_h24_s0 | 102.848 | 11.265 | 9.129871x |
| bitmap_255+258_h12_s-0.1 | 99.137 | 10.049 | 9.865360x |
| bitmap_255+258_h24_s-0.1 | 103.008 | 11.872 | 8.676550x |
| indexed_3+5+9 | 9.375 | 3.776 | 2.482786x |
| indexed_65+129 | 17.152 | 7.136 | 2.403587x |
