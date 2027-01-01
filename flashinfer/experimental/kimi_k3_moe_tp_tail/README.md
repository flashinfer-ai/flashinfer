# Experimental Kimi-K3 MoE TP tail

This SM120 backend supports TP2, TP4 and TP8. Use the explicit experimental
APIs in `flashinfer.kimi_k3_moe_tp_tail`; no automatic backend opt-in is needed.
CUDA13+, cuda-python and the supported CuTeDSL runtime are required.

## Public lifecycle

Create a workspace collectively, prepare a runner before CUDA Graph capture,
invoke it serially, then destroy the workspace collectively before destroying
the process group. The prepared tensors remain bound to the runner; their
values may change between invocations. Output must not alias inputs.

Save this example as `tail_example.py`, then run
`torchrun --standalone --nproc_per_node=2 tail_example.py` on two peer-accessible SM120 GPUs.

```python
import os
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
import torch
import torch.distributed as dist
from flashinfer.kimi_k3_moe_tp_tail import (
    create_kimi_k3_moe_tp_tail_workspace,
    prepare_kimi_k3_moe_tp_tail,
)

def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    workspace = None
    try:
        assert dist.get_world_size() == 2
        rank = dist.get_rank()
        tokens, latent_size, hidden_size = 1024, 128, 128
        options = dict(device="cuda", dtype=torch.bfloat16)
        routed = torch.full((tokens, latent_size), rank + 1, **options)
        shared = torch.full((tokens, hidden_size), rank + 1, **options)
        gamma = torch.ones(latent_size, **options)
        weight = torch.full((hidden_size, latent_size), 1 / latent_size, **options)
        out = torch.empty_like(shared)
        workspace = create_kimi_k3_moe_tp_tail_workspace(
            dist.group.WORLD, tokens, latent_size, hidden_size,
        )
        runner = prepare_kimi_k3_moe_tp_tail(
            routed, shared, gamma, weight, out, workspace=workspace,
        )
        runner.forward()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.full_like(out, 4), rtol=0.005, atol=0.005)
    finally:
        if workspace is not None:
            workspace.destroy()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

The caller owns BF16 contiguous16-byte-aligned inputs and output. Multiple
runners may share a workspace serially, with separate output bindings.
The first eager forward binds the workspace to that CUDA stream. Subsequent
calls on another eager stream are rejected even after synchronization. For CUDA
Graph capture/replay, order all uses and preserve the workspace's graph lifetime.
Overlapping host threads or graph replays must use different workspaces.

## Paths

- `T < 1024`: Routed FI SM AllReduce, FI RMSNorm, complete BF16 Up overlapping
  Shared FI SM AllReduce, then Add. Inputs remain read-only; chunking is ignored.
- Token-shardable prefill: independent Routed/Shared progress, AddNorm,
  projection/Shared Add and AllGather. TP2 uses fixed128x128x64/S2 UpAdd;
  TP4/8 use cuBLASLt FP32 Up followed by SharedAdd. Whole batches use one chunk.
- A prefill chunk not divisible by TP uses two AllReduces with channel-sharded
  BF16 `addmm_`, consuming local Shared output channels in place. Refill Shared
  after its preceding consumer finishes and before each call or graph replay.

Only chunk size is tunable. `enable_chunking=False` selects whole batch;
a positive `chunk_tokens` fixes the maximum chunk size. With chunking enabled
and size omitted, preparation reuses FI AutoTuner/cache. Inside
`flashinfer.autotune(True)`, whole batch and legal sizes derived from2/3/4 chunks
are compared by max-rank whole-tail P90. Selection is immutable after preparation;
forward and graph replay never allocate GPU resources, compile or tune.

## Implementation ownership

`decode.py` and `prefill.py` own their dataflow scheduling. `tp_comm.py` owns
CUDA-Python IPC allocations, peer mappings, CE transfers, streams/events and
stream memory operations. `kernel_tp_comm.py` implements CuTeDSL flag publication,
waiting, scratch-reuse waits and packed BF16 addition. There is no custom CUDA
C++ extension or native fallback for these transfers. Existing FI SM AllReduce,
RMSNorm and cuBLASLt remain library dependencies.

Stop replay and release all captured graphs referencing a workspace before
collectively destroying that workspace, then destroy the process group. The caller
owns graph retirement; workspace destruction does not invalidate graph objects.
Destruction drains work, closes all peer mappings collectively, and only then
frees local allocations. Counters advance on-device for graph replay. Direct
and Ring communication preserve distinct prepared kernel attributes.

Oversized explicit token-shardable TP2 UpAdd whole/chunk requests report the
supported maximum chunk size. Automatic chunk selection excludes sizes beyond Shared-ready capacity and
uses a legal bounded split on untuned cache misses and skipped tuning.

Tail `eps` must round to a finite positive normal FP32 value, at least
`torch.finfo(torch.float32).tiny`. Subnormal values are rejected.

Error agreement covers local preparation/tuning failures that return to Python
while the devices and process group remain usable. A device fault, a failed
enqueue before peer publication, or rank loss may leave outstanding device waits.
`destroy()` is not a distributed abort operation. Retire the affected distributed
processes rather than reusing their workspaces in those cases.
