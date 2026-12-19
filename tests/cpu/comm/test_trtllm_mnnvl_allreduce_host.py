"""Host checks for MNNVL allocation, Lamport state and dispatch, without a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from flashinfer.comm import mnnvl, trtllm_mnnvl_ar as ar
from flashinfer.utils import has_cuda_cudart

pytestmark = pytest.mark.cpu_only
Strategy = ar.MNNVLAllreduceFusionStrategy
THRESHOLD = ar.MNNVL_ONE_SHOT_THRESHOLD
MAPPING = SimpleNamespace(world_size=2, rank=1, tp_size=2, tp_rank=1)


@pytest.fixture
def driver(monkeypatch):
    """Run the real allocation and remapping logic against fake CUDA addresses."""
    if has_cuda_cudart():
        import cuda.cudart as cudart
    else:
        import cuda.bindings.runtime as cudart

    class HostMemory(mnnvl.SymmDeviceMemory):
        def __del__(self):
            pass  # Fake addresses must never reach the driver after fixture teardown.

    cuda = Mock()
    cuda.cuCtxGetDevice.return_value = 0
    cuda.cuMemGetAllocationGranularity.return_value = 4096
    cuda.cuMulticastGetGranularity.return_value = 65536
    cuda.cuMemAddressReserve.side_effect = [0x10000000, 0x40000000]

    def allocate(comm, device_idx, make_prop):
        handle_type = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        make_prop(handle_type)
        group_size = int(cuda.CUmulticastObjectProp.return_value.numDevices)
        return list(range(1, group_size + 1)), handle_type

    monkeypatch.setattr(mnnvl, "SymmDeviceMemory", HostMemory)
    monkeypatch.setattr(mnnvl, "cuda", cuda)
    monkeypatch.setattr(mnnvl, "checkCudaErrors", lambda result: result)
    monkeypatch.setattr(mnnvl, "is_multicast_supported", lambda _: True)
    monkeypatch.setattr(mnnvl, "allocate_mnnvl_handles", allocate)
    monkeypatch.setattr(mnnvl, "alloc_and_copy_to_cuda", id)
    monkeypatch.setattr(cudart, "cudaSetDevice", lambda _: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tensor = torch.tensor

    def cpu_tensor(data, *, device=None, **kwargs):
        return tensor(data, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    return cuda


@pytest.mark.parametrize("pads", [True, False])
def test_signal_pad_after_multicast_rounding_and_remap(driver, pads):
    comm = Mock()
    memory = mnnvl.SymmDeviceMemory(5001, 2, 1, 0, comm, allocate_signal_pads=pads)
    assert memory.allocation_size == 65536
    assert driver.CUmulticastObjectProp.return_value.size == memory.allocation_size
    offset = memory.allocation_size - memory.SIGNAL_PAD_SIZE
    assert memory.signal_pad_offset == memory.get_usable_buffer_size() == offset
    assert memory.signal_pads == ([p + offset for p in memory.uc_ptrs] if pads else [])
    local = memory.get_unicast_ptr(1)
    memory.lamport_initialize(1, torch.float16)
    driver.cuMemsetD16.assert_called_once_with(local, 0x8000, offset // 2)
    zero = call(local + offset, 0, memory.SIGNAL_PAD_SIZE)
    assert driver.cuMemsetD8.call_args_list == ([zero] if pads else [])
    memory._unmap_and_release_handles()
    memory._create_and_map_handles(comm)
    assert driver.cuMemsetD8.call_args_list == ([zero, zero] if pads else [])


def test_workspace_slices_survive_checkpoint(driver):
    comm = Mock()
    with torch.inference_mode():
        ws = ar.MNNVLAllReduceFusionWorkspace(
            MAPPING,
            max_num_tokens=2048,
            hidden_dim=1024,
            dtype=torch.float16,
            comm_backend=comm,
        )
        main = ws._get_dispatch_buffers(Strategy.TWOSHOT, 2048 * 1024 * 2 * 2)
        small = ws._get_dispatch_buffers(Strategy.ONESHOT, THRESHOLD)
        offset = 3 * ws.buffer_size_bytes
        assert ws.oneshot_buffer_size_bytes == THRESHOLD
        assert offset + 3 * THRESHOLD <= ws.handle.buf_size
        assert main[:3] == (ws.mc_ptr, ws.uc_ptrs_dev, ws.uc_ptr_local)
        assert small[:3] == (
            ws.mc_ptr + offset,
            ws._oneshot_uc_ptrs_tensor.data_ptr(),
            ws.uc_ptr_local + offset,
        )
        assert ws._oneshot_uc_ptrs_tensor.dtype == torch.int64
        assert ws._oneshot_uc_ptrs_tensor.tolist() == [p + offset for p in ws.ptrs]
        assert main[3] is ws.buffer_flags
        assert small[3] is ws.oneshot_buffer_flags
        flag_ptrs = (main[3].data_ptr(), small[3].data_ptr())
        assert flag_ptrs[0] != flag_ptrs[1]
        main[3].fill_(7)
        assert small[3].tolist() == [0, 2, THRESHOLD, 0, 0, 0, 0, 0, 0]
        small[3].fill_(9)

    ws.checkpoint_prepare()
    ws.checkpoint_prepare()
    with pytest.raises(RuntimeError, match="not attached"):
        ws._require_handles_attached()
    ws.checkpoint_restore(comm)
    ws.checkpoint_restore(comm)
    ws._require_handles_attached()
    assert driver.cuMemAddressReserve.call_count == 2  # UC and MC, both reused
    assert (
        driver.cuMemsetD32.call_args_list
        == [call(ws.uc_ptr_local, 0x80000000, ws.handle.buf_size // 4)] * 2
    )
    assert ws._get_dispatch_buffers(Strategy.TWOSHOT, 1)[:3] == main[:3]
    assert ws._get_dispatch_buffers(Strategy.ONESHOT, 1)[:3] == small[:3]
    assert (ws.buffer_flags.data_ptr(), ws.oneshot_buffer_flags.data_ptr()) == flag_ptrs
    for flags, size in ((main[3], ws.buffer_size_bytes), (small[3], THRESHOLD)):
        assert flags.dtype == torch.uint32
        assert flags.tolist() == [0, 2, size, 0, 0, 0, 0, 0, 0]
    ws.destroy()
    ws.destroy()
    assert not hasattr(ws, "_oneshot_uc_ptrs_tensor")
    assert not hasattr(ws, "oneshot_buffer_flags")


def test_small_workspace_shares_flags(driver):
    ws = ar.MNNVLAllReduceFusionWorkspace(
        MAPPING, buffer_size_in_bytes=THRESHOLD, comm_backend=Mock()
    )
    assert ws.handle.mcast_device_memory.buf_size == 3 * THRESHOLD
    assert ws.oneshot_buffer_flags is ws.buffer_flags
    assert ws._get_dispatch_buffers(
        Strategy.ONESHOT, THRESHOLD
    ) == ws._get_dispatch_buffers(Strategy.TWOSHOT, THRESHOLD)
    ws.destroy()


@pytest.mark.parametrize(
    "quant_type",
    [
        None,  # Allreduce only
        ar.MNNVLQuantType.NONE,
        ar.MNNVLQuantType.FP8,
        ar.MNNVLQuantType.NVFP4,
        ar.MNNVLQuantType.DYNAMIC_FP8,
        ar.MNNVLQuantType.MXFP8,
        ar.MNNVLQuantType.PER_TOKEN_GROUP_FP8_PACKED,
    ],
)
def test_dispatch_including_forced_large_oneshot(driver, monkeypatch, quant_type):
    module = Mock()
    monkeypatch.setattr(ar, "get_trtllm_mnnvl_comm_module", lambda: module)
    requested = 8 * THRESHOLD + 1
    ws = ar.MNNVLAllReduceFusionWorkspace(
        MAPPING, buffer_size_in_bytes=requested, comm_backend=Mock()
    )
    assert ws.buffer_size_bytes >= requested
    assert ws.buffer_size_bytes % 32 == 0
    assert ws.handle.mcast_device_memory.buf_size == 3 * (requested + 31 + THRESHOLD)
    for tokens, strategy, oneshot, flags in (
        (2048, Strategy.AUTO, False, ws.buffer_flags),
        (1, Strategy.AUTO, True, ws.oneshot_buffer_flags),
        (256, Strategy.ONESHOT, True, ws.oneshot_buffer_flags),
        (257, Strategy.ONESHOT, True, ws.buffer_flags),
        (1, Strategy.TWOSHOT, False, ws.buffer_flags),
    ):
        x = torch.empty(tokens, 1024, dtype=torch.float16)
        kwargs = dict(workspace=ws, strategy=strategy, launch_with_pdl=True)
        if quant_type is None:
            ar.trtllm_mnnvl_allreduce(x, **kwargs)
        elif quant_type == ar.MNNVLQuantType.NONE:
            ar.trtllm_mnnvl_fused_allreduce_add_rmsnorm(x, x, x[0], **kwargs)
        else:
            if quant_type == ar.MNNVLQuantType.PER_TOKEN_GROUP_FP8_PACKED:
                kwargs["block_quant_group_size"] = 128
            ar.trtllm_mnnvl_fused_allreduce_add_rmsnorm_quant(
                x, x, x[0], quant_type=quant_type, **kwargs
            )
        args = module.trtllm_mnnvl_allreduce_fusion.call_args.args
        assert args[4] is flags
        assert args[8:10] == (True, oneshot)
        if flags is ws.buffer_flags:
            assert args[1:4] == (ws.mc_ptr, ws.uc_ptrs_dev, ws.uc_ptr_local)
        else:
            assert args[1:4] == (
                ws.oneshot_mc_ptr,
                ws.oneshot_uc_ptrs_dev,
                ws.oneshot_uc_ptr_local,
            )
    with pytest.raises(ValueError, match="insufficient"):
        ws._get_dispatch_buffers(Strategy.ONESHOT, ws.buffer_size_bytes + 1)
    ws.destroy()


def test_legacy_workspace_capacity_and_padded_rows(driver, monkeypatch):
    module = Mock()
    monkeypatch.setattr(ar, "get_trtllm_mnnvl_comm_module", lambda: module)
    driver.cuMulticastGetGranularity.return_value = 16 << 20
    mapping64 = SimpleNamespace(world_size=64, rank=0, tp_size=64, tp_rank=0)
    ws, flags, max_num_elements = ar.get_allreduce_mnnvl_workspace(
        mapping64,
        torch.float16,
        comm_backend_for_handle_transfer=Mock(),
        buffer_size_in_bytes=1,
    )
    assert max_num_elements == ws.buffer_size_bytes // (2 * torch.float16.itemsize)
    buffer_M = max_num_elements // 20480
    assert buffer_M < 64
    x = torch.empty(1, 20480, dtype=torch.float16)
    with pytest.raises(ValueError, match="padded number of tokens"):
        ar.trtllm_mnnvl_all_reduce(
            x,
            ws.mc_ptr,
            ws.uc_ptrs_dev,
            buffer_M,
            flags,
            64,
            0,
            True,
            False,
            out=torch.empty_like(x),
        )
    with pytest.raises(ValueError, match="padded number of tokens"):
        ar.trtllm_mnnvl_fused_allreduce_rmsnorm(
            torch.empty_like(x),
            torch.empty_like(x),
            x,
            ws.mc_ptr,
            ws.uc_ptrs_dev,
            ws.uc_ptr_local,
            buffer_M,
            flags,
            64,
            0,
            torch.ones(20480, dtype=torch.float16),
            1e-5,
            torch.empty_like(x),
            False,
        )
    module.trtllm_mnnvl_allreduce_fusion.assert_not_called()
    ws.destroy()


def test_checkpoint_restore_failure_blocks_dispatch_and_allows_retry(driver):
    comm = Mock()
    ws = ar.MNNVLAllReduceFusionWorkspace(
        MAPPING,
        max_num_tokens=2048,
        hidden_dim=1024,
        dtype=torch.float16,
        comm_backend=comm,
    )
    ws.checkpoint_prepare()
    ws.buffer_flags.fill_(7)
    ws.oneshot_buffer_flags.fill_(9)

    orig_init = ws._initialize_protocol
    calls = {"n": 0}

    def flaky_init():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected reset failure")
        orig_init()

    ws._initialize_protocol = flaky_init
    with pytest.raises(RuntimeError, match="injected reset failure"):
        ws.checkpoint_restore(comm)

    # Physical backing is mapped, but protocol reset failed -> dispatch must remain blocked.
    assert ws.handle.mcast_device_memory.mapped
    with pytest.raises(RuntimeError, match="not attached"):
        ws._require_handles_attached()

    # Retry with a fresh backend completes initialization and updates memory.comm_backend.
    recovered = Mock()
    ws.checkpoint_restore(recovered)
    ws._require_handles_attached()
    assert calls["n"] == 2
    assert ws.handle.mcast_device_memory.comm_backend is recovered
    assert ws.buffer_flags.tolist() == [0, 2, ws.buffer_size_bytes, 0, 0, 0, 0, 0, 0]
    assert ws.oneshot_buffer_flags.tolist() == [0, 2, THRESHOLD, 0, 0, 0, 0, 0, 0]
    ws.destroy()


def test_signal_pad_zero_failure_is_retryable_without_remapping(driver):
    comm = Mock()
    memory = mnnvl.SymmDeviceMemory(5001, 2, 1, 0, comm, allocate_signal_pads=True)
    memory._unmap_and_release_handles()
    driver.cuMemMap.reset_mock()

    orig_zero = memory._zero_local_signal_pad
    attempts = {"n": 0}

    def flaky_zero():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("signal pad zero failed")
        orig_zero()

    memory._zero_local_signal_pad = flaky_zero
    with pytest.raises(RuntimeError, match="signal pad zero failed"):
        memory._create_and_map_handles(comm)
    assert memory.mapped
    map_calls_after_first = driver.cuMemMap.call_count

    # Retrying must not re-map already-mapped addresses.
    memory._create_and_map_handles(comm)
    assert driver.cuMemMap.call_count == map_calls_after_first
    assert attempts["n"] == 2


def test_remap_freezes_allocation_size_and_rejects_incompatible_granularity(driver):
    comm = Mock()
    memory = mnnvl.SymmDeviceMemory(5001, 2, 1, 0, comm, allocate_signal_pads=True)
    orig_size = memory.allocation_size
    assert orig_size == 65536

    # Smaller granularity on restore must keep original allocation_size frozen.
    memory._unmap_and_release_handles()
    driver.cuMulticastGetGranularity.return_value = 4096
    memory._create_and_map_handles(comm)
    assert memory.allocation_size == orig_size
    assert driver.CUmulticastObjectProp.return_value.size == orig_size

    # Larger incompatible granularity must fail before touching existing reservations.
    memory._unmap_and_release_handles()
    driver.cuMulticastGetGranularity.return_value = 131072
    with pytest.raises(
        RuntimeError, match="incompatible with reserved allocation size"
    ):
        memory._create_and_map_handles(comm)


def test_allreduce_mhc_post_prenorm_uses_oneshot_dispatch_buffers(driver, monkeypatch):
    from flashinfer.experimental.allreduce_mhc_post_prenorm import backend as mhc

    mapping8 = SimpleNamespace(world_size=8, rank=0, tp_size=8, tp_rank=0)
    ws = ar.MNNVLAllReduceFusionWorkspace(
        mapping8,
        max_num_tokens=2048,
        hidden_dim=4096,
        dtype=torch.bfloat16,
        comm_backend=Mock(),
    )
    assert ws.oneshot_buffer_flags is not ws.buffer_flags

    mod = Mock()
    monkeypatch.setattr(mhc, "is_supported", lambda *args, **kwargs: True)
    monkeypatch.setattr(mhc, "_get_module", lambda allow_build=False: mod)

    x = torch.empty((4, 4096), dtype=torch.bfloat16)
    res = torch.empty((4, 4, 4096), dtype=torch.bfloat16)
    post = torch.empty((4, 4), dtype=torch.float32)
    comb = torch.empty((4, 4, 4), dtype=torch.float32)
    fn = torch.empty((24, 4 * 4096), dtype=torch.float32)

    mhc.run(x, res, post, comb, fn, ws)
    mod.allreduce_mhc_post_prenorm.assert_called_once()
    args = mod.allreduce_mhc_post_prenorm.call_args.args
    assert args[8:11] == (
        ws.oneshot_mc_ptr,
        ws.oneshot_uc_ptr_local,
        ws.oneshot_buffer_flags,
    )

    # 17 tokens * 4096 * 8 * 2 B = 1,114,112 B > 1 MiB threshold -> routes to main region.
    x17 = torch.empty((17, 4096), dtype=torch.bfloat16)
    res17 = torch.empty((17, 4, 4096), dtype=torch.bfloat16)
    post17 = torch.empty((17, 4), dtype=torch.float32)
    comb17 = torch.empty((17, 4, 4), dtype=torch.float32)
    mhc.run(x17, res17, post17, comb17, fn, ws)
    args17 = mod.allreduce_mhc_post_prenorm.call_args.args
    assert args17[8:11] == (ws.mc_ptr, ws.uc_ptr_local, ws.buffer_flags)
    ws.destroy()


def test_partial_init_destroy_is_safe(driver, monkeypatch):
    monkeypatch.setattr(ar.McastGPUBuffer, "get_multicast_ptr", lambda self: 0)
    with pytest.raises(RuntimeError, match="Multicast pointer is null"):
        ar.MNNVLAllReduceFusionWorkspace(
            MAPPING, buffer_size_in_bytes=THRESHOLD, comm_backend=Mock()
        )
