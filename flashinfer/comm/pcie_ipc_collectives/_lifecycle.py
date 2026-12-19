# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Group coordination and resource retirement shared by PCIe IPC workspaces."""

from typing import Callable, List, Optional, Protocol

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..cuda_ipc import joint_check


def bind_stream(
    device: torch.device, bound: Optional[torch.cuda.Stream], operation: str
) -> Optional[torch.cuda.Stream]:
    """Require ordered execution of the workspace's mutable protocol state.

    Capture records work on a side stream; the caller must order graph replays
    with all other uses of the workspace, just as it must order eager calls.
    """
    if torch.cuda.is_current_stream_capturing():
        return bound
    current = torch.cuda.current_stream(device)
    if bound is not None and current != bound:
        raise RuntimeError(
            f"this workspace is already bound to {bound}, but {operation} was called "
            f"on {current}; use one workspace per stream"
        )
    return current


class _WorkspaceResources(Protocol):
    _handle: Optional[int]
    _ipc_ptrs: Optional[List[int]]

    @property
    def device(self) -> torch.device: ...

    @property
    def group(self) -> ProcessGroup: ...


def release_workspace(
    workspace: _WorkspaceResources,
    *,
    dispose: Optional[Callable[[int], None]],
    free: Callable[..., None],
) -> None:
    """Wait for GPU users and clear ownership after each successful release.

    Clear each owner field only after its release succeeds. In particular, a
    failed peer unmap must not cause a disposed protocol handle to be retried.
    The IPC helper coordinates partial unmapping and updates the pointer list
    in place. Retain it on every rank until the collective free succeeds.
    """
    if workspace._handle is None and workspace._ipc_ptrs is None:
        return
    error = None
    try:
        torch.cuda.synchronize(workspace.device)
        if workspace._handle is not None:
            if dispose is None:
                raise RuntimeError("workspace has no dispose operation")
            dispose(workspace._handle)
            workspace._handle = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    joint_check(
        workspace.group,
        dist.get_world_size(group=workspace.group),
        {"error": error},
        "draining users and disposing the handle",
        collective_name="PCIe IPC workspace release",
    )
    if workspace._ipc_ptrs is not None:
        free(workspace._ipc_ptrs, group=workspace.group)
        workspace._ipc_ptrs = None
