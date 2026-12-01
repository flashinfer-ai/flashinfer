# qsa_ptx integrated performance

GPU: NVIDIA B300 SXM6 AC. Baseline: FlashInfer `c15d50bcb39317db9d71ad658131693b67b24183`. Cold L2, CUPTI full GPU activity span, CUDA graphs, median of seven samples; three dry-run iterations. Compilation and input/reference generation are excluded. All GPU work launched by the API is included; CPU dispatch is excluded.

All 26 cases passed. Geometric mean speedup: **3.591604x**; faster: 26/26; range 2.584158x to 9.049799x. Speedup is baseline latency / candidate latency.

| Case | FlashInfer us | Candidate us | Speedup |
|---|---:|---:|---:|
| bitmap_3+5+9_h12_s0.0625 | 8.352 | 3.232 | 2.584158x |
| bitmap_3+5+9_h24_s0.0625 | 9.088 | 3.296 | 2.757282x |
| bitmap_3+5+9_h12_s0 | 8.608 | 3.200 | 2.690000x |
| bitmap_3+5+9_h24_s0 | 9.280 | 3.232 | 2.871287x |
| bitmap_3+5+9_h12_s-0.1 | 8.768 | 3.104 | 2.824742x |
| bitmap_3+5+9_h24_s-0.1 | 8.768 | 3.136 | 2.795918x |
| bitmap_65+129_h12_s0.0625 | 17.120 | 6.208 | 2.757732x |
| bitmap_65+129_h24_s0.0625 | 20.928 | 7.168 | 2.919643x |
| bitmap_65+129_h12_s0 | 17.248 | 6.016 | 2.867021x |
| bitmap_65+129_h24_s0 | 21.120 | 7.040 | 3.000000x |
| bitmap_65+129_h12_s-0.1 | 16.960 | 6.016 | 2.819149x |
| bitmap_65+129_h24_s-0.1 | 20.832 | 7.489 | 2.781680x |
| bitmap_255+257_h12_s0.0625 | 29.952 | 11.233 | 2.666429x |
| bitmap_255+257_h24_s0.0625 | 46.689 | 15.296 | 3.052367x |
| bitmap_255+257_h12_s0 | 29.472 | 10.720 | 2.749254x |
| bitmap_255+257_h24_s0 | 46.176 | 15.008 | 3.076759x |
| bitmap_255+257_h12_s-0.1 | 29.887 | 11.040 | 2.707156x |
| bitmap_255+257_h24_s-0.1 | 46.688 | 15.136 | 3.084567x |
| bitmap_255+258_h12_s0.0625 | 100.000 | 11.135 | 8.980692x |
| bitmap_255+258_h24_s0.0625 | 104.160 | 15.456 | 6.739130x |
| bitmap_255+258_h12_s0 | 99.041 | 10.944 | 9.049799x |
| bitmap_255+258_h24_s0 | 103.905 | 14.976 | 6.938101x |
| bitmap_255+258_h12_s-0.1 | 100.417 | 11.360 | 8.839525x |
| bitmap_255+258_h24_s-0.1 | 105.314 | 15.200 | 6.928553x |
| indexed_3+5+9 | 9.537 | 3.264 | 2.921875x |
| indexed_65+129 | 17.473 | 5.888 | 2.967561x |
