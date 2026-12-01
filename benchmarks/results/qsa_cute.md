# qsa_cute integrated performance

GPU: NVIDIA B300 SXM6 AC. Baseline: FlashInfer `c15d50bcb39317db9d71ad658131693b67b24183`. Cold L2, CUPTI full GPU activity span, CUDA graphs, median of seven samples; three dry-run iterations. Compilation and input/reference generation are excluded. All GPU work launched by the API is included; CPU dispatch is excluded.

All 26 cases passed. Geometric mean speedup: **3.782884x**; faster: 26/26; range 2.446698x to 10.205687x. Speedup is baseline latency / candidate latency.

| Case | FlashInfer us | Candidate us | Speedup |
|---|---:|---:|---:|
| bitmap_3+5+9_h12_s0.0625 | 8.544 | 3.488 | 2.449541x |
| bitmap_3+5+9_h24_s0.0625 | 8.832 | 3.520 | 2.509091x |
| bitmap_3+5+9_h12_s0 | 8.704 | 3.488 | 2.495413x |
| bitmap_3+5+9_h24_s0 | 8.928 | 3.649 | 2.446698x |
| bitmap_3+5+9_h12_s-0.1 | 8.640 | 3.424 | 2.523364x |
| bitmap_3+5+9_h24_s-0.1 | 8.800 | 3.584 | 2.455357x |
| bitmap_65+129_h12_s0.0625 | 17.184 | 6.688 | 2.569378x |
| bitmap_65+129_h24_s0.0625 | 21.024 | 7.296 | 2.881579x |
| bitmap_65+129_h12_s0 | 17.664 | 6.497 | 2.718793x |
| bitmap_65+129_h24_s0 | 21.216 | 7.424 | 2.857759x |
| bitmap_65+129_h12_s-0.1 | 17.216 | 6.816 | 2.525822x |
| bitmap_65+129_h24_s-0.1 | 20.864 | 7.201 | 2.897375x |
| bitmap_255+257_h12_s0.0625 | 29.952 | 9.824 | 3.048860x |
| bitmap_255+257_h24_s0.0625 | 46.880 | 11.265 | 4.161562x |
| bitmap_255+257_h12_s0 | 29.440 | 9.792 | 3.006536x |
| bitmap_255+257_h24_s0 | 46.016 | 11.200 | 4.108571x |
| bitmap_255+257_h12_s-0.1 | 30.273 | 9.857 | 3.071218x |
| bitmap_255+257_h24_s-0.1 | 46.848 | 11.328 | 4.135593x |
| bitmap_255+258_h12_s0.0625 | 100.480 | 9.856 | 10.194805x |
| bitmap_255+258_h24_s0.0625 | 103.840 | 11.520 | 9.013889x |
| bitmap_255+258_h12_s0 | 99.040 | 9.984 | 9.919872x |
| bitmap_255+258_h24_s0 | 103.489 | 11.200 | 9.240089x |
| bitmap_255+258_h12_s-0.1 | 101.567 | 9.952 | 10.205687x |
| bitmap_255+258_h24_s-0.1 | 104.576 | 11.264 | 9.284091x |
| indexed_3+5+9 | 9.600 | 3.648 | 2.631579x |
| indexed_65+129 | 17.248 | 6.688 | 2.578947x |
