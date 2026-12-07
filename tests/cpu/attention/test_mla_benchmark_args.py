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

"""CPU tests for BatchMLAPagedAttentionWrapper --sinks and --sparse_mla_top_k CLI support."""

import argparse
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))


def _load_attention_module():
    import routines.attention as attention_mod
    import routines.flashinfer_benchmark_utils as utils_mod

    return attention_mod, utils_mod


def _make_base_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routine", type=str, required=True)
    parser.add_argument("--no_cuda_graph", action="store_true", default=False)
    parser.add_argument("--use_cupti", action="store_true", default=True)
    parser.add_argument("--refcheck", action="store_true", default=False)
    parser.add_argument("--allow_output_mismatch", action="store_true", default=False)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--verbose", "-v", action="count", default=0)
    parser.add_argument("--output_path", type=str, default="/tmp/mla_test.csv")
    parser.add_argument("--num_iters", type=int, default=2)
    parser.add_argument("--dry_run_iters", type=int, default=1)
    parser.add_argument("--autotune_cache", type=str, default=None)
    parser.add_argument("--case_tag", type=str, default="test-case")
    parser.add_argument("--generate_repro_command", action="store_true", default=False)
    parser.add_argument("--repro_command", type=str, default="")
    parser.add_argument("--enable_pdl", action="store_true", default=False)
    return parser


class TestMlaBenchmarkArgs(unittest.TestCase):
    def test_parse_sinks_and_sparse_mla_top_k_flags(self):
        attention_mod, utils_mod = _load_attention_module()
        self.assertIn("sinks", utils_mod.output_column_dict["attention"])
        self.assertIn("sparse_mla_top_k", utils_mod.output_column_dict["attention"])
        for cc in ("10.0", "10.3"):
            self.assertIn(
                "cudnn",
                utils_mod.routine_cc_to_supported_backends[
                    "BatchMLAPagedAttentionWrapper"
                ][cc],
            )

        args = attention_mod.parse_attention_args(
            [
                "--routine",
                "BatchMLAPagedAttentionWrapper",
                "--backends",
                "auto",
                "--batch_size",
                "128",
                "--s_qo",
                "1",
                "--s_kv",
                "16384",
                "--page_size",
                "32",
                "--num_qo_heads",
                "64",
                "--num_kv_heads",
                "1",
                "--head_dim_ckv",
                "512",
                "--head_dim_kpe",
                "64",
                "--q_dtype",
                "bfloat16",
                "--kv_dtype",
                "bfloat16",
                "--sinks",
                "--sparse_mla_top_k",
                "2048",
            ],
            _make_base_parser(),
        )
        self.assertTrue(args.sinks)
        self.assertEqual(args.sparse_mla_top_k, 2048)

        with self.assertRaisesRegex(ValueError, "non-negative"):
            attention_mod.parse_attention_args(
                [
                    "--routine",
                    "BatchMLAPagedAttentionWrapper",
                    "--batch_size",
                    "1",
                    "--s_kv",
                    "1024",
                    "--num_qo_heads",
                    "64",
                    "--num_kv_heads",
                    "1",
                    "--sparse_mla_top_k",
                    "-1",
                ],
                _make_base_parser(),
            )

    def _run_mocked_mla(self, extra_cli):
        attention_mod, _ = _load_attention_module()
        args = attention_mod.parse_attention_args(
            [
                "--routine",
                "BatchMLAPagedAttentionWrapper",
                "--s_qo",
                "1",
                "--page_size",
                "32",
                "--head_dim_ckv",
                "512",
                "--head_dim_kpe",
                "64",
                "--q_dtype",
                "bfloat16",
                "--kv_dtype",
                "bfloat16",
                *extra_cli,
            ],
            _make_base_parser(),
        )
        recorded_calls = []

        def fake_mla(**kwargs):
            recorded_calls.append(kwargs)
            return kwargs["out"]

        def fake_bench(fn, input_args=(), **kwargs):
            fn(*input_args)
            return [0.05, 0.05]

        fake_mla_ns = types.SimpleNamespace(
            trtllm_batch_decode_with_kv_cache_mla=fake_mla,
            BatchMLAPagedAttentionWrapper=mock.MagicMock(),
        )
        fake_fi = types.SimpleNamespace(__version__="0.0.test", mla=fake_mla_ns)

        with (
            mock.patch.object(attention_mod, "flashinfer", fake_fi),
            mock.patch.object(
                attention_mod, "get_device", return_value=torch.device("cpu")
            ),
            mock.patch.object(
                attention_mod,
                "filter_backends_by_compute_capability",
                side_effect=lambda b, r, d: list(b),
            ),
            mock.patch.object(attention_mod, "get_device_sm_count", return_value=148),
            mock.patch.object(
                attention_mod,
                "get_trtllm_gen_multi_ctas_kv_counter_bytes",
                return_value=64,
            ),
            mock.patch.object(attention_mod, "bench_gpu_time", side_effect=fake_bench),
        ):
            res = attention_mod.testBatchMLAPagedAttentionWrapper(args)
        return res, recorded_calls

    def test_sinks_forwards_fp32_tensor_drops_unsupported_and_preserves_dense_nulls(
        self,
    ):
        res, calls = self._run_mocked_mla(
            [
                "--backends",
                "fa2",
                "cudnn",
                "auto",
                "trtllm-native",
                "--batch_size",
                "2",
                "--s_kv",
                "256",
                "--num_qo_heads",
                "128",
                "--num_kv_heads",
                "128",
                "--sinks",
            ]
        )
        self.assertEqual([r["backend"] for r in res], ["auto", "trtllm-native"])
        for row in res:
            self.assertIs(row["sinks"], True)
            self.assertEqual(row["sparse_mla_top_k"], "")
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIsInstance(call["sinks"], torch.Tensor)
            self.assertEqual(call["sinks"].shape, (128,))
            self.assertEqual(call["sinks"].dtype, torch.float32)
            self.assertNotIn("sparse_mla_top_k", call)

    def test_sparse_mla_auto_128_and_127_rows_and_cudnn_dispatch(self):
        for rows in (128, 127):
            res, calls = self._run_mocked_mla(
                [
                    "--backends",
                    "fa2",
                    "cute-dsl",
                    "auto",
                    "cudnn",
                    "trtllm-native",
                    "--batch_size",
                    str(rows),
                    "--s_kv",
                    "512",
                    "--num_qo_heads",
                    "64",
                    "--num_kv_heads",
                    "1",
                    "--sparse_mla_top_k",
                    "64",
                ]
            )
            self.assertEqual(
                [r["backend"] for r in res], ["auto", "cudnn", "trtllm-native"]
            )
            for row in res:
                self.assertEqual(row["sparse_mla_top_k"], 64)
                self.assertEqual(row["sinks"], "")
            self.assertEqual(
                [c["backend"] for c in calls], ["auto", "cudnn", "trtllm-gen"]
            )
            for call in calls:
                self.assertEqual(call["query"].shape, (rows, 1, 64, 576))
                self.assertEqual(call["kv_cache"].shape, (16, 1, 32, 576))
                self.assertEqual(call["block_tables"].shape, (rows, 1, 64))
                self.assertEqual(call["sparse_mla_top_k"], 64)
                self.assertEqual(call["qk_nope_head_dim"], 192)
                self.assertAlmostEqual(call["bmm1_scale"], 1.0 / 16.0)
                self.assertNotIn("sinks", call)

    def test_dense_mode_drops_cudnn_and_keeps_new_columns_null(self):
        res, calls = self._run_mocked_mla(
            [
                "--backends",
                "cudnn",
                "auto",
                "--batch_size",
                "2",
                "--s_kv",
                "128",
                "--num_qo_heads",
                "128",
                "--num_kv_heads",
                "128",
            ]
        )
        self.assertEqual([r["backend"] for r in res], ["auto"])
        self.assertEqual(res[0]["sinks"], "")
        self.assertEqual(res[0]["sparse_mla_top_k"], "")
        self.assertNotIn("sinks", calls[0])
        self.assertNotIn("sparse_mla_top_k", calls[0])
        self.assertEqual(calls[0]["qk_nope_head_dim"], 128)


if __name__ == "__main__":
    unittest.main()
