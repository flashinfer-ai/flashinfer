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
import pytest

from flashinfer.comm.mapping import Mapping

# Groups for world_size=4, tp_size=2, pp_size=2: tp [0, 1], [2, 3]; pp [0, 2], [1, 3].
RANK_ERROR = "Rank should be an integer between 0 and 3"


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [-1, 4, 5])
def test_constructor_rejects_out_of_range_rank(rank):
    with pytest.raises(ValueError, match=RANK_ERROR):
        Mapping(world_size=4, tp_size=2, pp_size=2, rank=rank)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [-1, 4, 5])
def test_rank_assignment_rejects_out_of_range_rank(rank):
    mapping = Mapping(world_size=4, tp_size=2, pp_size=2, rank=1)
    with pytest.raises(ValueError, match=RANK_ERROR):
        mapping.rank = rank
    assert (mapping.rank, mapping.tp_group, mapping.pp_group) == (1, [0, 1], [1, 3])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "rank, tp_group, pp_group", [(0, [0, 1], [0, 2]), (3, [2, 3], [1, 3])]
)
def test_boundary_ranks_are_accepted(rank, tp_group, pp_group):
    mapping = Mapping(world_size=4, tp_size=2, pp_size=2, rank=rank)
    assert mapping.tp_group == tp_group
    assert mapping.pp_group == pp_group


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [-1, 4])
def test_attention_dp_skips_rank_check(rank):
    mapping = Mapping(
        world_size=4, tp_size=2, pp_size=2, rank=rank, enable_attention_dp=True
    )
    assert mapping.rank == rank
