# qsa_ptx integrated performance

GPU: NVIDIA B300 SXM6 AC. Baseline: FlashInfer `c15d50bcb39317db9d71ad658131693b67b24183`. Cold L2, CUPTI full GPU activity span, CUDA graphs, median of seven samples; three dry-run iterations. Compilation and input/reference generation are excluded. All GPU work launched by the API is included; CPU dispatch is excluded.

Five eager warmups precede three dry-run graph replays per sample. Seven paired sample rounds alternate baseline/candidate order within every case, and the executed order is saved with the raw timings. Both sides reuse the same fixed tensors under cold-L2 flushing.

All 26 cases passed. Geometric mean speedup: **3.497075x**; faster: 26/26; range 2.538889x to 8.763292x. Speedup is baseline latency / candidate latency.

| Case | FlashInfer us | Candidate us | Speedup |
|---|---:|---:|---:|
| bitmap_3+5+9_h12_s0.0625 | 8.992 | 3.488 | 2.577982x |
| bitmap_3+5+9_h24_s0.0625 | 9.568 | 3.296 | 2.902913x |
| bitmap_3+5+9_h12_s0 | 8.832 | 3.169 | 2.786999x |
| bitmap_3+5+9_h24_s0 | 9.248 | 3.264 | 2.833333x |
| bitmap_3+5+9_h12_s-0.1 | 8.736 | 3.167 | 2.758446x |
| bitmap_3+5+9_h24_s-0.1 | 9.120 | 3.200 | 2.850000x |
| bitmap_65+129_h12_s0.0625 | 17.600 | 6.272 | 2.806122x |
| bitmap_65+129_h24_s0.0625 | 21.056 | 7.232 | 2.911504x |
| bitmap_65+129_h12_s0 | 17.089 | 6.145 | 2.780960x |
| bitmap_65+129_h24_s0 | 21.249 | 7.456 | 2.849920x |
| bitmap_65+129_h12_s-0.1 | 17.184 | 6.528 | 2.632353x |
| bitmap_65+129_h24_s-0.1 | 20.832 | 7.808 | 2.668033x |
| bitmap_255+257_h12_s0.0625 | 29.664 | 11.519 | 2.575224x |
| bitmap_255+257_h24_s0.0625 | 46.784 | 15.712 | 2.977597x |
| bitmap_255+257_h12_s0 | 29.407 | 11.265 | 2.610475x |
| bitmap_255+257_h24_s0 | 46.368 | 15.296 | 3.031381x |
| bitmap_255+257_h12_s-0.1 | 29.248 | 11.520 | 2.538889x |
| bitmap_255+257_h24_s-0.1 | 46.752 | 15.584 | 3.000000x |
| bitmap_255+258_h12_s0.0625 | 99.073 | 11.680 | 8.482277x |
| bitmap_255+258_h24_s0.0625 | 102.367 | 15.872 | 6.449534x |
| bitmap_255+258_h12_s0 | 99.551 | 11.360 | 8.763292x |
| bitmap_255+258_h24_s0 | 102.304 | 15.712 | 6.511202x |
| bitmap_255+258_h12_s-0.1 | 99.744 | 11.776 | 8.470109x |
| bitmap_255+258_h24_s-0.1 | 102.305 | 15.808 | 6.471723x |
| indexed_3+5+9 | 9.088 | 3.264 | 2.784314x |
| indexed_65+129 | 17.889 | 6.080 | 2.942270x |
