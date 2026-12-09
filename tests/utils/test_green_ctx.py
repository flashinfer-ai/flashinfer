import pytest
import torch

import flashinfer.green_ctx as green_ctx


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize("num_groups", [1, 2, 3])
@pytest.mark.parametrize("min_count", [16, 32])
def test_green_ctx_creation(
    device: str,
    num_groups: int,
    min_count: int,
):
    try:
        streams, resources = green_ctx.split_device_green_ctx(
            torch.device(device), num_groups, min_count
        )

        assert len(resources) == num_groups + 1
        for resource in resources[:-1]:
            sm_count = resource.sm.smCount
            assert sm_count >= min_count
    except RuntimeError as e:
        if (
            "CUDA error code=914" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_TYPE" in str(e)
            or "CUDA error code=915" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION" in str(e)
        ):
            # Get total SM count on the device
            cu_dev = green_ctx.get_cudevice(torch.device(device))
            device_resource = green_ctx.get_device_resource(cu_dev)
            total_sms = device_resource.sm.smCount
            pytest.skip(
                f"Insufficient SMs on device. Total SMs available: {total_sms}, requested: num_groups={num_groups}, min_count={min_count}"
            )
        raise


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize("num_groups", [1, 2, 3])
@pytest.mark.parametrize("min_count", [16, 32])
def test_green_ctx_kernel_execution(
    device: str,
    num_groups: int,
    min_count: int,
):
    try:
        streams, resources = green_ctx.split_device_green_ctx(
            torch.device(device), num_groups, min_count
        )
        num_partitions = num_groups + 1
        assert len(streams) == num_partitions
        assert len(resources) == num_partitions

        for stream in streams:
            with torch.cuda.stream(stream):
                x = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
                y = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
                z = x @ y
                print(z.shape)
    except RuntimeError as e:
        if (
            "CUDA error code=914" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_TYPE" in str(e)
            or "CUDA error code=915" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION" in str(e)
        ):
            # Get total SM count on the device
            cu_dev = green_ctx.get_cudevice(torch.device(device))
            device_resource = green_ctx.get_device_resource(cu_dev)
            total_sms = device_resource.sm.smCount
            pytest.skip(
                f"Insufficient SMs on device. Total SMs available: {total_sms}, requested: num_groups={num_groups}, min_count={min_count}"
            )
        raise


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize(
    "sm_counts",
    [
        [16, 16, 16],
        [8, 16, 24],
        [32],
        [8, 8, 8, 8],
    ],
)
def test_split_device_green_ctx_by_sm_count_creation(
    device: str,
    sm_counts: list,
):
    try:
        streams, resources = green_ctx.split_device_green_ctx_by_sm_count(
            torch.device(device), sm_counts
        )
        num_partitions = len(sm_counts) + 1
        assert len(resources) == num_partitions
        assert len(streams) == num_partitions

        # Check that each partition has the expected SM count
        for i, expected_sm_count in enumerate(sm_counts):
            actual_sm_count = resources[i].sm.smCount
            assert actual_sm_count >= expected_sm_count
    except RuntimeError as e:
        if (
            "CUDA error code=914" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_TYPE" in str(e)
            or "CUDA error code=915" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION" in str(e)
        ):
            # Get total SM count on the device
            cu_dev = green_ctx.get_cudevice(torch.device(device))
            device_resource = green_ctx.get_device_resource(cu_dev)
            total_sms = device_resource.sm.smCount
            pytest.skip(
                f"Insufficient SMs on device. Total SMs available: {total_sms}, requested SM counts: {sm_counts}"
            )
        raise


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize(
    "sm_counts",
    [
        [16, 16, 16],
        [8, 16, 24],
        [32],
    ],
)
def test_split_device_green_ctx_by_sm_count_kernel_execution(
    device: str,
    sm_counts: list,
):
    try:
        streams, resources = green_ctx.split_device_green_ctx_by_sm_count(
            torch.device(device), sm_counts
        )
        num_partitions = len(sm_counts) + 1
        assert len(streams) == num_partitions
        assert len(resources) == num_partitions

        for i, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                x = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
                y = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
                z = x @ y
                print(f"Partition {i}: {z.shape}")
    except RuntimeError as e:
        if (
            "CUDA error code=914" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_TYPE" in str(e)
            or "CUDA error code=915" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION" in str(e)
        ):
            # Get total SM count on the device
            cu_dev = green_ctx.get_cudevice(torch.device(device))
            device_resource = green_ctx.get_device_resource(cu_dev)
            total_sms = device_resource.sm.smCount
            pytest.skip(
                f"Insufficient SMs on device. Total SMs available: {total_sms}, requested SM counts: {sm_counts}"
            )
        raise


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize(
    "sm_counts",
    [
        [1, 2, 3, 4],  # Should be aligned to minimum requirements
        [7, 8, 9, 10],  # Should be aligned to 8 for compute capability 9+
        [15, 16, 17, 18],  # Should be aligned to 8 for compute capability 9+
    ],
)
def test_split_device_green_ctx_by_sm_count_alignment(
    device: str,
    sm_counts: list,
):
    try:
        _, resources = green_ctx.split_device_green_ctx_by_sm_count(
            torch.device(device), sm_counts
        )

        for resource in resources[:-1]:  # Exclude remaining SMs
            sm_count = resource.sm.smCount
            assert sm_count > 0

            min_sm_count, sm_alignment = green_ctx.get_sm_count_constraint(
                *green_ctx.get_compute_capability(torch.device(device))
            )
            assert sm_count >= min_sm_count
            assert sm_count % sm_alignment == 0
    except RuntimeError as e:
        if (
            "CUDA error code=914" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_TYPE" in str(e)
            or "CUDA error code=915" in str(e)
            or "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION" in str(e)
        ):
            # Get total SM count on the device
            cu_dev = green_ctx.get_cudevice(torch.device(device))
            device_resource = green_ctx.get_device_resource(cu_dev)
            total_sms = device_resource.sm.smCount
            pytest.skip(
                f"Insufficient SMs on device. Total SMs available: {total_sms}, requested SM counts: {sm_counts}"
            )
        raise


def _need_locality_domains(dev):
    if green_ctx.get_locality_domain_count(dev) < 2:
        pytest.skip("needs a GPU with at least two locality domains (uGPUs)")


def test_split_device_green_ctx_by_locality_domain():
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    n = green_ctx.get_locality_domain_count(dev)
    total = green_ctx.get_device_resource(green_ctx.get_cudevice(dev)).sm.smCount
    streams, resources = green_ctx.split_device_green_ctx_by_locality_domain(dev)
    assert len(streams) == len(resources) == n
    assert all(r.sm.smCount == total // n for r in resources)
    x = torch.randn(1 << 20, device=dev)
    for s in streams:
        with torch.cuda.stream(s):
            y = x * 2
        s.synchronize()
        torch.testing.assert_close(y, x * 2)


@pytest.mark.parametrize("part_shape", [(1,), (37, 32, 128, 128)])
def test_empty_per_locality_domain(part_shape):
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    n = green_ctx.get_locality_domain_count(dev)
    t = green_ctx.empty_per_locality_domain(part_shape, torch.bfloat16, dev)
    assert t.shape == (n, *part_shape)
    for i in range(n):
        assert t[i].is_contiguous()
    ref = torch.randn(n, *part_shape, device=dev).to(torch.bfloat16)
    t.copy_(ref)
    assert torch.equal(t, ref)
    del t


def test_locality_domain_helpers_accept_unindexed_device():
    _need_locality_domains(torch.device("cuda:0"))
    torch.cuda.set_device(0)
    assert green_ctx.get_locality_domain_count(torch.device("cuda")) >= 2
    t = green_ctx.empty_per_locality_domain(
        (4, 1024), torch.float32, torch.device("cuda")
    )
    t.fill_(1.0)
    assert t.sum().item() == t.numel()


@pytest.mark.gpu_resources(count=2)
def test_split_by_locality_domain_on_non_current_device():
    """Streams of a device other than the current one belong to that device."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    dev = torch.device("cuda:1")
    _need_locality_domains(dev)
    with torch.cuda.device(0):
        streams, _ = green_ctx.split_device_green_ctx_by_locality_domain(dev)
        assert all(s.device == dev for s in streams)
        x = torch.randn(1 << 20, device=dev)
        with torch.cuda.stream(streams[0]):
            y = x * 2
        streams[0].synchronize()
    torch.testing.assert_close(y, x * 2)


def test_empty_per_locality_domain_freed_during_capture():
    """A localized tensor that dies during CUDA graph capture does not synchronize the
    device there (which would invalidate the capture); its release waits until after."""
    import gc

    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    torch.cuda.set_device(0)
    t = green_ctx.empty_per_locality_domain((1 << 20,), torch.float32, dev)
    x = torch.zeros(1, device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.add_(1)
        del t
        gc.collect()
        assert len(green_ctx._deferred_releases) == 1
    graph.replay()
    torch.cuda.synchronize()
    assert x.item() == 1
    t2 = green_ctx.empty_per_locality_domain((16,), torch.float32, dev)
    assert not green_ctx._deferred_releases  # released by the next allocation
    del t2


def test_empty_per_locality_domain_unwinds_on_failure(monkeypatch):
    """A failing driver call after the mappings are made releases them before re-raising."""
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    real = green_ctx.driver
    calls = {"unmap": 0, "release": 0, "free": 0}

    class _Driver:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def cuMemSetAccess(*args):
            raise RuntimeError("injected cuMemSetAccess failure")

        @staticmethod
        def cuMemUnmap(*args):
            calls["unmap"] += 1
            return real.cuMemUnmap(*args)

        @staticmethod
        def cuMemRelease(*args):
            calls["release"] += 1
            return real.cuMemRelease(*args)

        @staticmethod
        def cuMemAddressFree(*args):
            calls["free"] += 1
            return real.cuMemAddressFree(*args)

    monkeypatch.setattr(green_ctx, "driver", _Driver())
    n = green_ctx.get_locality_domain_count(dev)
    with pytest.raises(RuntimeError, match="injected"):
        green_ctx.empty_per_locality_domain((1024,), torch.float32, dev)
    assert calls == {"unmap": n, "release": n, "free": 1}


# 2 MiB part slices: the allocation granularity on the devices this runs on.
@pytest.mark.parametrize(
    "shape,dim", [((4, 4096, 1024), 1), ((4, 4096, 1024), -2), ((2, 2048, 1024), 0)]
)
def test_empty_split_by_locality_domain(shape, dim):
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    n = green_ctx.get_locality_domain_count(dev)
    parts, full = green_ctx.empty_split_by_locality_domain(shape, dim, torch.uint8, dev)
    d = dim % len(shape)
    part_shape = (*shape[:d], shape[d] // n, *shape[d + 1 :])
    assert full.shape == shape and full.is_contiguous()
    assert parts.shape == (n, *part_shape)
    for i in range(n):
        assert parts[i].is_contiguous()
    # Both views are the same memory: parts[i] is slice i of full along dim.
    full.copy_(torch.randint(0, 256, shape, dtype=torch.uint8, device=dev))
    for i in range(n):
        assert torch.equal(parts[i], full.narrow(d, i * part_shape[d], part_shape[d]))
    parts[0].fill_(7)
    assert (full.narrow(d, 0, part_shape[d]) == 7).all()


@pytest.mark.parametrize("shape,dim", [((0, 4096, 1024), 1), ((4, 0, 1024), 1)])
def test_empty_split_by_locality_domain_empty(shape, dim):
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    n = green_ctx.get_locality_domain_count(dev)
    parts, full = green_ctx.empty_split_by_locality_domain(shape, dim, torch.uint8, dev)
    assert full.shape == shape and full.device == dev
    assert parts.shape == (n, *shape[:dim], shape[dim] // n, *shape[dim + 1 :])


def test_empty_split_by_locality_domain_rejects_bad_split():
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    with pytest.raises(ValueError, match="granularity"):
        green_ctx.empty_split_by_locality_domain((4, 64, 128), 1, torch.uint8, dev)
    with pytest.raises(ValueError, match="does not split"):
        green_ctx.empty_split_by_locality_domain((4, 4095, 1024), 1, torch.uint8, dev)
    with pytest.raises(IndexError):
        green_ctx.empty_split_by_locality_domain((4, 4096, 1024), 3, torch.uint8, dev)


def test_empty_split_by_locality_domain_freed_with_both_views():
    """The memory stays while either view lives and is released once both are freed."""
    import gc

    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    torch.cuda.set_device(0)
    shape = (16, 16384, 1024)
    # Load the fill kernel first so module loading is not counted as the allocation.
    torch.zeros(1, dtype=torch.uint8, device=dev).fill_(3)
    gc.collect()
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info(dev)
    parts, full = green_ctx.empty_split_by_locality_domain(shape, 1, torch.uint8, dev)
    full.fill_(3)
    free1, _ = torch.cuda.mem_get_info(dev)
    # Plain ints and bools only: pytest keeps an assert's operands alive in the frame.
    nbytes = full.numel()
    used = free0 - free1
    assert nbytes <= used < 1.5 * nbytes  # one copy, not two
    del full
    gc.collect()
    still_mapped = bool((parts == 3).all())  # through the other view
    assert still_mapped
    del parts
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()  # the comparison above went through the caching allocator
    assert not green_ctx._deferred_releases
    free2, _ = torch.cuda.mem_get_info(dev)
    assert free2 >= free0 - (1 << 21)


def test_empty_split_by_locality_domain_unwinds_on_failure(monkeypatch):
    """A failing driver call after the mappings are made releases them before re-raising."""
    dev = torch.device("cuda:0")
    _need_locality_domains(dev)
    real = green_ctx.driver
    calls = {"unmap": 0, "release": 0, "free": 0}

    class _Driver:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def cuMemSetAccess(*args):
            raise RuntimeError("injected cuMemSetAccess failure")

        @staticmethod
        def cuMemUnmap(*args):
            calls["unmap"] += 1
            return real.cuMemUnmap(*args)

        @staticmethod
        def cuMemRelease(*args):
            calls["release"] += 1
            return real.cuMemRelease(*args)

        @staticmethod
        def cuMemAddressFree(*args):
            calls["free"] += 1
            return real.cuMemAddressFree(*args)

    monkeypatch.setattr(green_ctx, "driver", _Driver())
    n = green_ctx.get_locality_domain_count(dev)
    experts = 3
    with pytest.raises(RuntimeError, match="injected"):
        green_ctx.empty_split_by_locality_domain(
            (experts, 4096, 1024), 1, torch.uint8, dev
        )
    # Each of the n * experts slices is mapped into both views of one address range.
    assert calls == {"unmap": 2 * n * experts, "release": n * experts, "free": 1}
