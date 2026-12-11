# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Process-independent launch-argument identities shared by PrimsTS caches."""

import enum
from typing import Any


def _type_key(value: Any) -> Any:
    """JSON-encodable, process-independent form of one compile-time property."""
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}.{value.name}"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_type_key(item) for item in value]
    return repr(value)


def _arg_type_key(value: Any) -> Any:
    """What ``cute.compile`` specializes on for one launch argument.

    A CuTe pointer contributes its ``__cache_key__`` (element type, address
    space and assumed alignment); Python scalars only their type, since they
    become dynamic kernel arguments; tuples their structure.
    """
    cache_key = getattr(value, "__cache_key__", None)
    if cache_key is not None:
        return [type(value).__qualname__, _type_key(cache_key)]
    if isinstance(value, (tuple, list)):
        return [_arg_type_key(item) for item in value]
    return type(value).__qualname__
