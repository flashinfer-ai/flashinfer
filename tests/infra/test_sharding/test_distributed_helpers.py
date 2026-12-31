"""Check resource lifetime without importing Torch or requiring GPUs."""

import multiprocessing as mp
from pathlib import Path
import time
from urllib.parse import unquote, urlparse

import pytest

from tests.comm.test_helpers.distributed import file_rendezvous, run_processes


def _write_rendezvous(init_method, rank):
    path = Path(unquote(urlparse(init_method).path))
    assert path.parent.is_dir()
    path.with_name(f"rank-{rank}").write_text("finished")


def _failed_rank(rank):
    if rank == 1:
        raise RuntimeError("intentional rank failure")
    time.sleep(60)


def test_private_rendezvous_survives_workers_and_is_removed_afterward():
    with file_rendezvous() as init_method:
        directory = Path(unquote(urlparse(init_method).path)).parent
        run_processes(_write_rendezvous, [(init_method, rank) for rank in range(2)])
        assert sorted(path.name for path in directory.iterdir()) == ["rank-0", "rank-1"]
    assert not directory.exists()


def test_failed_rank_interrupts_and_reaps_blocked_peer():
    before = {process.pid for process in mp.active_children()}
    started = time.monotonic()
    with pytest.raises(AssertionError, match="rank-1 failed"):
        run_processes(_failed_rank, [(rank,) for rank in range(2)], timeout=30)
    assert time.monotonic() - started < 10
    assert {process.pid for process in mp.active_children()} == before


def _gloo_allreduce(init_method, rank):
    from datetime import timedelta
    import torch
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        value = torch.tensor(rank + 1)
        dist.all_reduce(value)
        assert value.item() == 3
    finally:
        dist.destroy_process_group()


def test_concurrent_file_stores_keep_real_process_groups_separate():
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("torch")

    def group():
        with file_rendezvous() as init_method:
            run_processes(
                _gloo_allreduce, [(init_method, rank) for rank in range(2)], timeout=30
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: group(), range(2)))


def _check_auxiliary_stores(init_method, rank):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.comm.test_helpers.distributed import new_rank_tcp_store

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        first = new_rank_tcp_store()
        second = new_rank_tcp_store()
        assert first.port != second.port
        for store, value in ((first, b"first"), (second, b"second")):
            if rank == 0:
                store.set("same-key", value)
            assert store.get("same-key") == value
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_auxiliary_tcp_stores_share_bound_ports_and_isolate_keys(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    with file_rendezvous() as init_method:
        run_processes(
            _check_auxiliary_stores,
            [(init_method, rank) for rank in range(2)],
            timeout=30,
        )


def _record_migrated_rendezvous(world_size, rank, *arguments):
    import json
    import os

    init_method = next(
        value
        for value in arguments
        if isinstance(value, str) and value.startswith("file://")
    )
    directory = Path(unquote(urlparse(init_method).path)).parent
    assert directory.is_dir()
    assert world_size == 2
    (Path(os.environ["MIGRATED_RENDEZVOUS_RECORDS"]) / str(rank)).write_text(
        json.dumps([init_method, list(arguments)])
    )


@pytest.mark.parametrize(
    "name",
    [
        "test_trtllm_allreduce_fusion",
        "test_allreduce_fusion_moe_unified_api",
        "test_gemma_ar_fusion",
    ],
)
def test_migrated_helpers_keep_private_stores_alive_until_ranks_finish(
    tmp_path, monkeypatch, name
):
    import ast
    import __future__
    import json
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / f"tests/comm/{name}.py").read_text())
    function_name = (
        "test_gemma_rmsnorm_ar_fusion"
        if name == "test_gemma_ar_fusion"
        else "multi_process_parallel"
    )
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    function.decorator_list = []
    module = ast.Module(body=[function], type_ignores=[])
    namespace = dict(
        file_rendezvous=file_rendezvous,
        run_processes=run_processes,
        torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2)),
        _run_gemma_worker=_record_migrated_rendezvous,
    )
    exec(
        compile(
            module,
            str(root / f"tests/comm/{name}.py"),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    monkeypatch.setenv("MIGRATED_RENDEZVOUS_RECORDS", str(tmp_path))
    if name == "test_trtllm_allreduce_fusion":
        namespace[function_name](
            2,
            "dtype",
            128,
            _record_migrated_rendezvous,
            target_args=("payload",),
            gpu_offset=1,
        )
    elif name == "test_allreduce_fusion_moe_unified_api":
        namespace[function_name](
            2, "dtype", _record_migrated_rendezvous, target_args=("payload",)
        )
    else:
        namespace[function_name](2)
    records = [json.loads((tmp_path / str(rank)).read_text()) for rank in range(2)]
    assert records[0] == records[1]
    init_method, arguments = records[0]
    assert not Path(unquote(urlparse(init_method).path)).parent.exists()
    if name == "test_trtllm_allreduce_fusion":
        assert arguments == ["dtype", 128, init_method, "payload", 1]
    elif name == "test_allreduce_fusion_moe_unified_api":
        assert arguments == ["dtype", init_method, "payload"]


@pytest.mark.parametrize("module_mode", [False, True], ids=["path", "module"])
def test_standalone_comm_scripts_can_import_shared_helpers_without_pythonpath(
    tmp_path, module_mode
):
    import ast
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    checked = []
    for path in (root / "tests").rglob("*.py"):
        if path.is_relative_to(root / "tests/experimental"):
            continue
        source = path.read_text()
        if (
            '"__main__"' not in source
            or "from tests.comm.test_helpers.distributed import" not in source
        ):
            continue
        tree = ast.parse(source)
        if not any(
            isinstance(node, ast.If)
            and ast.unparse(node.test) == "__name__ == '__main__'"
            for node in tree.body
        ):
            continue
        # Run the scripts' actual path setup and shared imports from an external
        # cwd, isolating this startup contract from CUDA/package dependencies.
        nodes = [
            node
            for node in tree.body
            if (
                isinstance(node, ast.If) and ast.unparse(node.test) == "not __package__"
            )
            or (
                isinstance(node, ast.Import)
                and all(alias.name == "sys" for alias in node.names)
            )
            or (isinstance(node, ast.ImportFrom) and node.module == "pathlib")
            or (
                isinstance(node, ast.ImportFrom)
                and node.module == "tests.comm.test_helpers.distributed"
            )
        ]
        startup = ast.unparse(ast.Module(body=nodes, type_ignores=[]))
        imports = [
            alias.asname or alias.name
            for node in nodes
            if isinstance(node, ast.ImportFrom)
            and node.module == "tests.comm.test_helpers.distributed"
            for alias in node.names
        ]
        search_root = root if module_mode else path.parent
        package = ".".join(path.relative_to(root).parent.parts) if module_mode else None
        code = (
            f"import sys\nsys.path[0] = {str(search_root)!r}\n"
            f"__file__ = {str(path)!r}\n__package__ = {package!r}\n{startup}\n"
            + "\n".join(f"assert callable({name})" for name in imports)
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, f"{path.name}: {result.stdout}{result.stderr}"
        checked.append(path.name)
    assert "test_quantized_allreduce.py" in checked
    assert "test_trtllm_allreduce_fusion_pdl.py" in checked
    assert "smoke_ft_ep.py" in checked
    assert "smoke_nixl_ep.py" in checked
    assert "test_megamoe_fp4_sm90.py" in checked
    assert "test_moe_ep_sm120_w4a8_nosync_mega.py" in checked
