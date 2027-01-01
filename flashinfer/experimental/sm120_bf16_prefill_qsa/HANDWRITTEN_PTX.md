# Hand-written PTX: reasons, evidence, and how to re-check

This file lists every use of inline PTX in this directory. All of them are in the second
half of `primitives.py`.

**Rule** (the same as Firefly's): use CuTe DSL interfaces by default. Hand-write PTX only
when the interface generates wrong code or is more than 1% slower, and only with
reproducible evidence.

**Where this directory stands**: an earlier version also had inline PTX for the bit count,
shuffles, ballots, atomics, plain loads and stores, and all barrier operations. Each of
those now uses its CuTe DSL interface: the output stayed bitwise identical and the time
changed by less than 0.4%. The helpers below are what is left. The ones marked **Open** have
an alternative that has not been measured on its own, and are to be replaced unless the
measurement says otherwise.

| Helper | PTX | Interface | Status | How to re-check |
| --- | --- | --- | --- | --- |
| `copy_async` | `cp.async` with a source size | none known for the source size | **No interface.** The source size turns a row that must not be read into zeros without a branch | Look for a source size in the CuTe DSL `cp.async` operation |
| `sync_warp` | `bar.warp.sync` | none known; `cute.arch.barrier` waits for the whole block | **No interface** | Look for a warp barrier in `cute.arch` |
| `permute_bytes` | `prmt.b32` with a run-time selector | none known | **No interface.** Used as a lookup of four table bytes at once | Look for a byte permute in `cute.arch` |
| `no_speculate` | none: an empty statement with side effects | none known | **No interface.** Stops LLVM from running the rare exact division every time | Remove it and look for a division outside the branch in the PTX |
| `copy_shared_to_global` | `ld.shared.v4` and `st.global.v4` | `cute.arch.load` and `store` with a vector type | **Open** | Replace, compare the output and time |
| `keep_in_register` | `shfl.sync.idx` from a lane to itself | `cute.arch.shuffle_sync` with the lane index | **Open.** The compiler may see through the interface form and rebuild the value at each use | Replace, compare the number of integer instructions in the attention loop, then time |
| `divide_candidate`, `divide_is_exact` | `rcp.approx`, `fma`, `mul.rz` | `/` on FP32 | **Open.** Avoids one branch per division. A quotient that fails the check is divided normally, so the result is the IEEE one either way | Replace both by `/`, compare the output (it must be identical) and time |
