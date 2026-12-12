# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DLPack storage ownership, including views that drop Python tensor attributes."""

import gc
import importlib.util
import weakref

import pytest
import torch

from flashinfer.comm import dlpack_utils


@pytest.fixture
def cpu_capsules(monkeypatch):
    create = dlpack_utils.create_dlpack_capsule

    def create_cpu(*args, **kwargs):
        wrapper = create(*args, **kwargs)
        wrapper._managed_tensor.dl_tensor.device.device_type = 1
        return wrapper

    monkeypatch.setattr(dlpack_utils, "create_dlpack_capsule", create_cpu)
    return create_cpu


@pytest.mark.parametrize("stride", [16, 32])
@pytest.mark.parametrize("retained", ["view", "cycle", "storage", "dlpack"])
def test_dlpack_owner_survives_dtype_views(cpu_capsules, stride, retained):
    for _ in range(10):
        backing = torch.arange(2 * stride, dtype=torch.uint8)
        owner_ref = weakref.ref(backing)
        tensor = dlpack_utils.pack_strided_memory(
            backing.data_ptr(), 16, stride, 2, torch.uint8, 0, owner=backing
        )
        descriptor_ref = weakref.ref(tensor._capsule_wrapper._managed_tensor)
        expected = backing.view(2, stride)[:, :16].clone().view(torch.int32)
        view = tensor.view(torch.int32)
        del tensor, backing
        gc.collect()
        assert owner_ref() is not None
        assert descriptor_ref() is not None
        torch.testing.assert_close(view, expected)

        if retained == "cycle":
            cycle = [view]
            cycle.append(cycle)
            del view, cycle
        elif retained == "storage":
            storage = view.untyped_storage()
            del view
            gc.collect()
            assert owner_ref() is not None
            del storage
        elif retained == "dlpack":
            other = torch.from_dlpack(view)
            del view
            gc.collect()
            torch.testing.assert_close(other, expected)
            assert owner_ref() is not None
            del other
        else:
            del view
        gc.collect()
        assert owner_ref() is None
        assert descriptor_ref() is None


def test_unconsumed_capsule_releases_owner(cpu_capsules):
    backing = torch.zeros(16, dtype=torch.uint8)
    owner_ref = weakref.ref(backing)
    wrapper = cpu_capsules(backing.data_ptr(), 16, 16, 1, torch.uint8, 0, owner=backing)
    descriptor_ref = weakref.ref(wrapper._managed_tensor)
    capsule = wrapper.capsule
    del backing, wrapper
    gc.collect()
    assert owner_ref() is not None
    assert descriptor_ref() is not None
    del capsule
    gc.collect()
    assert owner_ref() is None
    assert descriptor_ref() is None


def test_failed_consumer_releases_owner(cpu_capsules, monkeypatch):
    refs = []

    def reject(capsule):
        raise RuntimeError("consumer rejected the capsule")

    monkeypatch.setattr(torch.utils.dlpack, "from_dlpack", reject)

    def pack():
        backing = torch.zeros(16, dtype=torch.uint8)
        refs.append(weakref.ref(backing))
        dlpack_utils.pack_strided_memory(
            backing.data_ptr(), 16, 16, 1, torch.uint8, 0, owner=backing
        )

    with pytest.raises(RuntimeError, match="consumer rejected"):
        pack()
    gc.collect()
    assert refs[0]() is None


def test_unconsumed_capsule_retains_destructor():
    spec = importlib.util.spec_from_file_location(
        "dlpack_cleanup_test", dlpack_utils.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backing = torch.zeros(16, dtype=torch.uint8)
    wrapper = module.create_dlpack_capsule(
        backing.data_ptr(), 16, 16, 1, torch.uint8, 0, owner=backing
    )
    callback_ref = weakref.ref(module._delete_capsule)
    owner_ref = weakref.ref(backing)
    capsule = wrapper.capsule
    del wrapper, backing
    module.__dict__.clear()
    gc.collect()
    assert callback_ref() is not None
    del capsule
    gc.collect()
    assert owner_ref() is None
    assert callback_ref() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_dlpack_dtype_view_retains_allocation():
    backing = torch.arange(32, device="cuda", dtype=torch.int32)
    expected = backing.clone()
    owner_ref = weakref.ref(backing)
    tensor = dlpack_utils.pack_strided_memory(
        backing.data_ptr(),
        128,
        128,
        1,
        torch.uint8,
        torch.cuda.current_device(),
        owner=backing,
    )
    view = tensor.view(torch.int32).flatten()
    del backing, tensor
    gc.collect()
    torch.testing.assert_close(view, expected)
    assert owner_ref() is not None
    torch.cuda.synchronize()
    del view
    gc.collect()
    assert owner_ref() is None


@pytest.mark.parametrize("argument", ["a", "b", "out"])
@pytest.mark.parametrize("invalid_kind", ["not_tensor", "rank_one", "rank_three"])
def test_tf32_validator_rejects_non_tensor_and_non_matrix_inputs(
    argument, invalid_kind
):
    """Requires no GPU: type and rank validation precede CUDA validation."""
    from flashinfer.gemm.kernels.utils import validate_tf32_gemm_inputs

    inputs = {
        "a": torch.empty((3, 4), device="cpu", dtype=torch.float32),
        "b": torch.empty((5, 4), device="cpu", dtype=torch.float32).t(),
        "out": torch.empty((3, 5), device="cpu", dtype=torch.float32),
    }
    if invalid_kind == "not_tensor":
        inputs[argument] = object()
        expected_message = "a, b and out must be torch tensors"
    else:
        if invalid_kind == "rank_one":
            inputs[argument] = inputs[argument].reshape(-1)
        else:
            inputs[argument] = inputs[argument].unsqueeze(0)
        expected_message = "TF32 split-K GEMM accepts only 2D tensors"

    with pytest.raises(ValueError) as error:
        validate_tf32_gemm_inputs(**inputs)
    assert str(error.value) == expected_message


def test_tf32_validator_rejects_cpu_operands_without_output():
    """Requires no GPU: otherwise valid CPU operands must be rejected."""
    from flashinfer.gemm.kernels.utils import validate_tf32_gemm_inputs

    left = torch.empty((3, 4), device="cpu", dtype=torch.float32)
    right = torch.empty((5, 4), device="cpu", dtype=torch.float32).t()

    with pytest.raises(ValueError) as error:
        validate_tf32_gemm_inputs(left, right)
    assert str(error.value) == "all tensors must be on the same CUDA device"


@pytest.mark.parametrize(
    "invalid_case,expected_message",
    [
        ("cpu_b", "all tensors must be on the same CUDA device"),
        ("cpu_out", "all tensors must be on the same CUDA device"),
        ("column_major_out", "out must be row-major"),
        (
            "incompatible_k",
            "incompatible shapes: a is (3, 4), b is (8, 5)",
        ),
        ("wrong_output_rows", "out must have shape (3, 5), got (4, 5)"),
        ("wrong_output_columns", "out must have shape (3, 5), got (3, 6)"),
    ],
)
def test_tf32_validator_rejects_invalid_device_layout_and_shapes(
    invalid_case, expected_message
):
    """Requires one CUDA GPU of any architecture; launches no GEMM kernel."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from flashinfer.gemm.kernels.utils import validate_tf32_gemm_inputs

    inputs = {
        "a": torch.empty((3, 4), device="cuda", dtype=torch.float32),
        "b": torch.empty((5, 4), device="cuda", dtype=torch.float32).t(),
        "out": torch.empty((3, 5), device="cuda", dtype=torch.float32),
    }
    assert validate_tf32_gemm_inputs(**inputs) == (3, 5, 4)

    if invalid_case == "cpu_b":
        inputs["b"] = torch.empty(
            (5, 4), device="cpu", dtype=torch.float32
        ).t()
    elif invalid_case == "cpu_out":
        inputs["out"] = torch.empty((3, 5), device="cpu", dtype=torch.float32)
    elif invalid_case == "column_major_out":
        inputs["out"] = torch.empty(
            (5, 3), device="cuda", dtype=torch.float32
        ).t()
        assert inputs["out"].shape == (3, 5)
        assert not inputs["out"].is_contiguous()
    elif invalid_case == "incompatible_k":
        inputs["b"] = torch.empty(
            (5, 8), device="cuda", dtype=torch.float32
        ).t()
    elif invalid_case == "wrong_output_rows":
        inputs["out"] = torch.empty((4, 5), device="cuda", dtype=torch.float32)
    else:
        inputs["out"] = torch.empty((3, 6), device="cuda", dtype=torch.float32)

    with pytest.raises(ValueError) as error:
        validate_tf32_gemm_inputs(**inputs)
    assert str(error.value) == expected_message


@pytest.mark.parametrize("argument", ["a", "b", "out"])
def test_tf32_validator_checks_view_pointer_alignment_for_each_operand(argument):
    """Requires one CUDA GPU of any architecture; validates views without GEMM."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from flashinfer.gemm.kernels.utils import validate_tf32_gemm_inputs

    inputs = {
        "a": torch.empty((3, 4), device="cuda", dtype=torch.float32),
        "b": torch.empty((5, 4), device="cuda", dtype=torch.float32).t(),
        "out": torch.empty((3, 5), device="cuda", dtype=torch.float32),
    }
    storage_shape = (5, 4) if argument == "b" else tuple(inputs[argument].shape)
    element_count = inputs[argument].numel()
    backing = torch.empty(element_count + 4, device="cuda", dtype=torch.float32)
    aligned = backing[4:].view(storage_shape)
    misaligned = backing[1 : element_count + 1].view(storage_shape)
    if argument == "b":
        aligned = aligned.t()
        misaligned = misaligned.t()
        assert aligned.t().is_contiguous()
        assert misaligned.t().is_contiguous()
    else:
        assert aligned.is_contiguous()
        assert misaligned.is_contiguous()

    assert aligned.storage_offset() == 4
    assert misaligned.storage_offset() == 1
    assert aligned.data_ptr() % 16 == 0
    assert misaligned.data_ptr() % 16 == 4
    inputs[argument] = aligned
    assert validate_tf32_gemm_inputs(**inputs) == (3, 5, 4)

    inputs[argument] = misaligned
    with pytest.raises(ValueError) as error:
        validate_tf32_gemm_inputs(**inputs)
    assert str(error.value) == "a, b and out must be 16-byte aligned"

